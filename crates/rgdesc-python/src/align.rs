//! Python entry points for rigid alignment. Options are strings.
#![allow(
    clippy::too_many_arguments,
    reason = "each alignment entry takes one parameter per cloud field"
)]

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rgdesc_core::align::{
    self, AlignError, Anchors, AssignConfig, AssignMethod, AssignSolver, Cell, Center, Cloud, Cost,
    Degenerate, Fit, FitConfig, Guard, IdentityRule, MatchConfig, MatchSource, Motion, Orientation,
    PairMode, Parity, Periodic, Placement, Point, Refine, Residual, RotationSolver, Scale, Score,
    Search, Summation, TieRule,
};

fn value_error(err: AlignError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn expect_string(value: &Bound<'_, PyAny>, key: &str) -> PyResult<String> {
    value
        .extract::<String>()
        .map_err(|_| PyValueError::new_err(format!("{key} must be a string")))
}

fn one_of(key: &str, value: &str, choices: &[&'static str]) -> PyResult<&'static str> {
    let folded = value.trim().to_ascii_lowercase().replace('-', "_");
    choices
        .iter()
        .copied()
        .find(|choice| *choice == folded)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown {key} '{value}'; expected one of {}",
                choices.join(", ")
            ))
        })
}

struct Owned {
    positions: Vec<Point>,
    species: Vec<u32>,
    masses: Vec<f64>,
    cell: Option<Cell>,
}

impl Owned {
    fn cloud(&self) -> Cloud<'_> {
        let mut cloud = Cloud::new(&self.positions);
        if !self.species.is_empty() {
            cloud = cloud.with_species(&self.species);
        }
        if !self.masses.is_empty() {
            cloud = cloud.with_masses(&self.masses);
        }
        if let Some(cell) = self.cell {
            cloud = cloud.with_cell(cell);
        }
        cloud
    }
}

fn positions_of(array: &PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Vec<Point>> {
    let view = array.as_array();
    let (rows, cols) = view.dim();
    if cols != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 3), got ({rows}, {cols})"
        )));
    }
    let mut points = Vec::with_capacity(rows);
    for row in 0..rows {
        points.push([view[[row, 0]], view[[row, 1]], view[[row, 2]]]);
    }
    Ok(points)
}

fn column_of<T: Copy + numpy::Element>(
    array: Option<&PyReadonlyArray1<'_, T>>,
    n: usize,
    name: &str,
) -> PyResult<Vec<T>> {
    let Some(array) = array else {
        return Ok(Vec::new());
    };
    let view = array.as_array();
    if view.len() != n {
        return Err(PyValueError::new_err(format!(
            "{name} has length {} and the positions have {n}",
            view.len()
        )));
    }
    Ok(view.iter().copied().collect())
}

fn cell_of(
    cell: Option<&PyReadonlyArray2<'_, f64>>,
    periodic: Option<[bool; 3]>,
    name: &str,
) -> PyResult<Option<Cell>> {
    let Some(cell) = cell else {
        if periodic.is_some_and(|flags| flags.iter().any(|axis| *axis)) {
            return Err(PyValueError::new_err(format!(
                "{name} has a periodic axis and no cell"
            )));
        }
        return Ok(None);
    };
    let view = cell.as_array();
    if view.dim() != (3, 3) {
        return Err(PyValueError::new_err(format!(
            "{name} cell must have shape (3, 3), got {:?}",
            view.dim()
        )));
    }
    let periodic = periodic.unwrap_or([true, true, true]);
    if periodic == [false, false, false] {
        return Ok(None);
    }
    let vectors = [
        [view[[0, 0]], view[[0, 1]], view[[0, 2]]],
        [view[[1, 0]], view[[1, 1]], view[[1, 2]]],
        [view[[2, 0]], view[[2, 1]], view[[2, 2]]],
    ];
    Cell::new(vectors, periodic).map(Some).map_err(value_error)
}

fn owned_cloud(
    positions: &PyReadonlyArray2<'_, f64>,
    species: Option<&PyReadonlyArray1<'_, u32>>,
    masses: Option<&PyReadonlyArray1<'_, f64>>,
    cell: Option<&PyReadonlyArray2<'_, f64>>,
    periodic: Option<[bool; 3]>,
    name: &str,
) -> PyResult<Owned> {
    let positions = positions_of(positions, name)?;
    let species = column_of(species, positions.len(), &format!("{name} species"))?;
    let masses = column_of(masses, positions.len(), &format!("{name} masses"))?;
    let cell = cell_of(cell, periodic, name)?;
    Ok(Owned {
        positions,
        species,
        masses,
        cell,
    })
}

fn point_of(value: &Bound<'_, PyAny>, key: &str) -> PyResult<Point> {
    let values: Vec<f64> = value
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{key} must be three numbers")))?;
    if values.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{key} must be three numbers"
        )));
    }
    Ok([values[0], values[1], values[2]])
}

fn fit_config(options: Option<&Bound<'_, PyDict>>) -> PyResult<FitConfig> {
    let Some(options) = options else {
        return Ok(FitConfig::new());
    };
    let mut center = Center::Centroid;
    let mut motion_name = "rigid";
    let mut tie_name = "nearest_identity";
    let mut tie_tolerance = 0.0;
    let mut rank_point = 0.0;
    let mut rank_axis = 0.0;
    let mut parity = Parity::Proper;
    let mut scale = Scale::Fixed;
    let mut periodic_name = "translate";
    let mut placement_name = "shift";
    let mut summation = Summation::Compensated;
    let mut residual = Residual::Weighted;
    let mut solver = RotationSolver::Adaptive;
    let mut degenerate = Degenerate::Identity;
    let mut fixed_reference = [0.0; 3];
    let mut fixed_mobile = [0.0; 3];
    for (key, value) in options.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "center" => {
                center = match one_of(
                    "center",
                    &expect_string(&value, "center")?,
                    &["centroid", "origin", "fixed"],
                )? {
                    "origin" => Center::Origin,
                    "fixed" => Center::Fixed {
                        reference: [0.0; 3],
                        mobile: [0.0; 3],
                    },
                    _ => Center::Centroid,
                };
            }
            "motion" => {
                motion_name = one_of(
                    "motion",
                    &expect_string(&value, "motion")?,
                    &["rigid", "translation_only"],
                )?;
            }
            "tie" => {
                tie_name = one_of(
                    "tie",
                    &expect_string(&value, "tie")?,
                    &["nearest_identity", "tolerance", "rank", "arbitrary"],
                )?
            }
            "tie_tolerance" => tie_tolerance = value.extract()?,
            "rank_point" | "point" => rank_point = value.extract()?,
            "rank_axis" | "axis" => rank_axis = value.extract()?,
            "parity" => {
                parity = match one_of(
                    "parity",
                    &expect_string(&value, "parity")?,
                    &["proper", "improper", "either"],
                )? {
                    "improper" => Parity::Improper,
                    "either" => Parity::Either,
                    _ => Parity::Proper,
                };
            }
            "scale" => {
                scale = match one_of(
                    "scale",
                    &expect_string(&value, "scale")?,
                    &["fixed", "least_squares", "symmetric"],
                )? {
                    "least_squares" => Scale::LeastSquares,
                    "symmetric" => Scale::Symmetric,
                    _ => Scale::Fixed,
                };
            }
            "periodic" => {
                periodic_name = one_of(
                    "periodic",
                    &expect_string(&value, "periodic")?,
                    &["translate", "rotate", "ignore"],
                )?;
            }
            "placement" => {
                placement_name = one_of(
                    "placement",
                    &expect_string(&value, "placement")?,
                    &["shift", "nearest_image"],
                )?;
            }
            "summation" => {
                summation = match one_of(
                    "summation",
                    &expect_string(&value, "summation")?,
                    &["compensated", "exact"],
                )? {
                    "exact" => Summation::Exact,
                    _ => Summation::Compensated,
                };
            }
            "residual" => {
                residual = match one_of(
                    "residual",
                    &expect_string(&value, "residual")?,
                    &["weighted", "unweighted"],
                )? {
                    "unweighted" => Residual::Unweighted,
                    _ => Residual::Weighted,
                };
            }
            "solver" => {
                solver = match one_of(
                    "solver",
                    &expect_string(&value, "solver")?,
                    &["spectrum", "adaptive"],
                )? {
                    "spectrum" => RotationSolver::Spectrum,
                    _ => RotationSolver::Adaptive,
                };
            }
            "degenerate" => {
                degenerate = match one_of(
                    "degenerate",
                    &expect_string(&value, "degenerate")?,
                    &["identity", "reject"],
                )? {
                    "reject" => Degenerate::Reject,
                    _ => Degenerate::Identity,
                };
            }
            "fixed_reference" => fixed_reference = point_of(&value, "fixed_reference")?,
            "fixed_mobile" => fixed_mobile = point_of(&value, "fixed_mobile")?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown fit option '{other}'"
                )));
            }
        }
    }
    let tie = match tie_name {
        "tolerance" => TieRule::Tolerance(tie_tolerance),
        "rank" => TieRule::Rank {
            point: rank_point,
            axis: rank_axis,
        },
        "arbitrary" => TieRule::Arbitrary,
        _ => TieRule::NearestIdentity,
    };
    if matches!(center, Center::Fixed { .. }) {
        center = Center::Fixed {
            reference: fixed_reference,
            mobile: fixed_mobile,
        };
    }
    let motion = match motion_name {
        "translation_only" => Motion::TranslationOnly,
        _ => Motion::Rigid,
    };
    let periodic = match periodic_name {
        "rotate" => Periodic::Rotate,
        "ignore" => Periodic::Ignore,
        "translate" => match placement_name {
            "nearest_image" => Periodic::Translate(Placement::NearestImage),
            _ => Periodic::Translate(Placement::Shift),
        },
        _ => Periodic::Translate(Placement::Shift),
    };
    Ok(FitConfig::new()
        .with_center(center)
        .with_motion(motion)
        .with_tie(tie)
        .with_parity(parity)
        .with_scale(scale)
        .with_periodic(periodic)
        .with_summation(summation)
        .with_residual(residual)
        .with_solver(solver)
        .with_degenerate(degenerate))
}

fn matrix_array<'py>(
    py: Python<'py>,
    matrix: [[f64; 3]; 3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let flat = matrix.into_iter().flatten().collect();
    let array = numpy::ndarray::Array2::from_shape_vec((3, 3), flat)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(PyArray2::from_owned_array(py, array))
}

fn vector_array<'py>(py: Python<'py>, point: Point) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, point.to_vec())
}

fn fit_dict<'py>(py: Python<'py>, fit: &Fit) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("rotation", matrix_array(py, fit.rotation)?)?;
    dict.set_item(
        "quaternion",
        PyArray1::from_vec(py, fit.quaternion.to_vec()),
    )?;
    dict.set_item("scale", fit.scale)?;
    dict.set_item("reference_center", vector_array(py, fit.reference_center))?;
    dict.set_item("mobile_center", vector_array(py, fit.mobile_center))?;
    dict.set_item("translation", vector_array(py, fit.translation))?;
    dict.set_item("rmsd", fit.rmsd)?;
    dict.set_item("reflected", fit.reflected)?;
    let (orientation, axis) = match fit.orientation {
        Orientation::Determined => ("determined", [0.0; 3]),
        Orientation::Axis(axis) => ("axis", axis),
        Orientation::Undetermined => ("undetermined", [0.0; 3]),
        Orientation::Fixed => ("fixed", [0.0; 3]),
        _ => ("unknown", [0.0; 3]),
    };
    dict.set_item("orientation", orientation)?;
    dict.set_item("axis", vector_array(py, axis))?;
    Ok(dict)
}

fn fit_from_dict(fit: &Bound<'_, PyDict>) -> PyResult<FitParts> {
    let rotation: Vec<Vec<f64>> = fit
        .get_item("rotation")?
        .ok_or_else(|| PyValueError::new_err("fit is missing rotation"))?
        .extract()?;
    if rotation.len() != 3 || rotation.iter().any(|row| row.len() != 3) {
        return Err(PyValueError::new_err("rotation must have shape (3, 3)"));
    }
    let mut matrix = [[0.0; 3]; 3];
    for row in 0..3 {
        matrix[row].copy_from_slice(&rotation[row]);
    }
    let read = |key: &str| -> PyResult<Point> {
        let value = fit
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("fit is missing {key}")))?;
        point_of(&value, key)
    };
    Ok(FitParts {
        rotation: matrix,
        scale: fit
            .get_item("scale")?
            .ok_or_else(|| PyValueError::new_err("fit is missing scale"))?
            .extract()?,
        reference_center: read("reference_center")?,
        mobile_center: read("mobile_center")?,
    })
}

struct FitParts {
    rotation: [[f64; 3]; 3],
    scale: f64,
    reference_center: Point,
    mobile_center: Point,
}

impl FitParts {
    fn apply(&self, point: Point) -> Point {
        let d = [
            point[0] - self.mobile_center[0],
            point[1] - self.mobile_center[1],
            point[2] - self.mobile_center[2],
        ];
        std::array::from_fn(|column| {
            self.scale
                * (d[0] * self.rotation[0][column]
                    + d[1] * self.rotation[1][column]
                    + d[2] * self.rotation[2][column])
                + self.reference_center[column]
        })
    }
}

fn indices(py: Python<'_>, values: &[usize]) -> PyResult<Py<PyArray1<isize>>> {
    // An unsigned index plus a signed index becomes a floating-point number.
    Ok(PyArray1::from_iter(py, values.iter().copied().map(|index| index as isize)).unbind())
}

/// Fit `mobile` onto `reference`.
#[pyfunction]
#[pyo3(signature = (
    reference,
    mobile,
    species_reference=None,
    species_mobile=None,
    masses_reference=None,
    masses_mobile=None,
    cell_reference=None,
    cell_mobile=None,
    pbc_reference=None,
    pbc_mobile=None,
    options=None
))]
pub fn align_fit(
    py: Python<'_>,
    reference: PyReadonlyArray2<'_, f64>,
    mobile: PyReadonlyArray2<'_, f64>,
    species_reference: Option<PyReadonlyArray1<'_, u32>>,
    species_mobile: Option<PyReadonlyArray1<'_, u32>>,
    masses_reference: Option<PyReadonlyArray1<'_, f64>>,
    masses_mobile: Option<PyReadonlyArray1<'_, f64>>,
    cell_reference: Option<PyReadonlyArray2<'_, f64>>,
    cell_mobile: Option<PyReadonlyArray2<'_, f64>>,
    pbc_reference: Option<[bool; 3]>,
    pbc_mobile: Option<[bool; 3]>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyDict>> {
    let reference = owned_cloud(
        &reference,
        species_reference.as_ref(),
        masses_reference.as_ref(),
        cell_reference.as_ref(),
        pbc_reference,
        "reference",
    )?;
    let mobile = owned_cloud(
        &mobile,
        species_mobile.as_ref(),
        masses_mobile.as_ref(),
        cell_mobile.as_ref(),
        pbc_mobile,
        "mobile",
    )?;
    let config = fit_config(options)?;
    let fit = py
        .allow_threads(|| align::fit(reference.cloud(), mobile.cloud(), &config))
        .map_err(value_error)?;
    Ok(fit_dict(py, &fit)?.unbind())
}

/// Places of the mobile points. `fit` is the mapping returned by [`align_fit`].
#[pyfunction]
pub fn align_apply(
    py: Python<'_>,
    fit: &Bound<'_, PyDict>,
    mobile: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let fit = fit_from_dict(fit)?;
    let points = positions_of(&mobile, "mobile")?;
    let placed = py.allow_threads(|| {
        points
            .iter()
            .copied()
            .map(|point| fit.apply(point))
            .collect::<Vec<_>>()
    });
    let flat: Vec<f64> = placed.into_iter().flatten().collect();
    let rows = flat.len() / 3;
    let array = numpy::ndarray::Array2::from_shape_vec((rows, 3), flat)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(PyArray2::from_owned_array(py, array).unbind())
}

/// RMSD. `mode` is `aligned` or `direct`.
#[pyfunction]
#[pyo3(signature = (
    reference,
    mobile,
    mode="aligned",
    species_reference=None,
    species_mobile=None,
    masses_reference=None,
    masses_mobile=None,
    cell_reference=None,
    cell_mobile=None,
    pbc_reference=None,
    pbc_mobile=None,
    options=None
))]
pub fn align_rmsd(
    py: Python<'_>,
    reference: PyReadonlyArray2<'_, f64>,
    mobile: PyReadonlyArray2<'_, f64>,
    mode: &str,
    species_reference: Option<PyReadonlyArray1<'_, u32>>,
    species_mobile: Option<PyReadonlyArray1<'_, u32>>,
    masses_reference: Option<PyReadonlyArray1<'_, f64>>,
    masses_mobile: Option<PyReadonlyArray1<'_, f64>>,
    cell_reference: Option<PyReadonlyArray2<'_, f64>>,
    cell_mobile: Option<PyReadonlyArray2<'_, f64>>,
    pbc_reference: Option<[bool; 3]>,
    pbc_mobile: Option<[bool; 3]>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<f64> {
    let mode = match one_of("mode", mode, &["aligned", "direct"])? {
        "direct" => PairMode::Direct,
        _ => PairMode::Aligned,
    };
    let reference = owned_cloud(
        &reference,
        species_reference.as_ref(),
        masses_reference.as_ref(),
        cell_reference.as_ref(),
        pbc_reference,
        "reference",
    )?;
    let mobile = owned_cloud(
        &mobile,
        species_mobile.as_ref(),
        masses_mobile.as_ref(),
        cell_mobile.as_ref(),
        pbc_mobile,
        "mobile",
    )?;
    let config = fit_config(options)?;
    py.allow_threads(|| match mode {
        PairMode::Aligned => align::aligned_rmsd(reference.cloud(), mobile.cloud(), &config),
        PairMode::Direct => align::rmsd(reference.cloud(), mobile.cloud(), &config),
        _ => Err(AlignError::Config("unknown mode")),
    })
    .map_err(value_error)
}

fn frames_of(frames: &PyReadonlyArray2<'_, f64>, atoms: usize) -> PyResult<Vec<Vec<Point>>> {
    let view = frames.as_array();
    let (rows, cols) = view.dim();
    // A zero atom count has no stride. An empty batch still reaches the library.
    if cols != 3 || (atoms == 0 && rows != 0) || (atoms > 0 && rows % atoms != 0) {
        return Err(PyValueError::new_err(format!(
            "frames must have shape (n_frames * n_atoms, 3) with {atoms} atoms, got ({rows}, {cols})"
        )));
    }
    if atoms == 0 {
        return Ok(Vec::new());
    }
    let mut owned = Vec::with_capacity(rows / atoms);
    for frame in 0..rows / atoms {
        let mut points = Vec::with_capacity(atoms);
        for atom in 0..atoms {
            let row = frame * atoms + atom;
            points.push([view[[row, 0]], view[[row, 1]], view[[row, 2]]]);
        }
        owned.push(points);
    }
    Ok(owned)
}

/// One fit of each frame onto `reference`. `frames` is packed `(n_frames * n_atoms, 3)`.
#[pyfunction]
#[pyo3(signature = (reference, frames, species=None, masses=None, cell=None, pbc=None, options=None))]
pub fn align_fit_batch(
    py: Python<'_>,
    reference: PyReadonlyArray2<'_, f64>,
    frames: PyReadonlyArray2<'_, f64>,
    species: Option<PyReadonlyArray1<'_, u32>>,
    masses: Option<PyReadonlyArray1<'_, f64>>,
    cell: Option<PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<Py<PyDict>>> {
    let reference = owned_cloud(
        &reference,
        species.as_ref(),
        masses.as_ref(),
        cell.as_ref(),
        pbc,
        "reference",
    )?;
    let frames = frames_of(&frames, reference.positions.len())?;
    let config = fit_config(options)?;
    let fits = py
        .allow_threads(|| {
            let clouds: Vec<Cloud<'_>> = frames
                .iter()
                .map(|frame| {
                    let mut cloud = Cloud::new(frame);
                    if !reference.species.is_empty() {
                        cloud = cloud.with_species(&reference.species);
                    }
                    if !reference.masses.is_empty() {
                        cloud = cloud.with_masses(&reference.masses);
                    }
                    if let Some(cell) = reference.cell {
                        cloud = cloud.with_cell(cell);
                    }
                    cloud
                })
                .collect();
            align::fit_batch(reference.cloud(), &clouds, &config)
        })
        .map_err(value_error)?;
    fits.iter()
        .map(|fit| Ok(fit_dict(py, fit)?.unbind()))
        .collect()
}

/// Row-major RMSD matrix. `mode` is `aligned` or `direct`.
#[pyfunction]
#[pyo3(signature = (frames, n_atoms, mode="aligned", options=None))]
pub fn align_rmsd_matrix(
    py: Python<'_>,
    frames: PyReadonlyArray2<'_, f64>,
    n_atoms: usize,
    mode: &str,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyArray2<f64>>> {
    let mode = match one_of("mode", mode, &["aligned", "direct"])? {
        "direct" => PairMode::Direct,
        _ => PairMode::Aligned,
    };
    let frames = frames_of(&frames, n_atoms)?;
    let config = fit_config(options)?;
    let matrix = py
        .allow_threads(|| {
            let clouds: Vec<Cloud<'_>> = frames
                .iter()
                .map(|frame| Cloud::new(frame.as_slice()))
                .collect();
            align::rmsd_matrix(&clouds, mode, &config)
        })
        .map_err(value_error)?;
    let n = frames.len();
    let array = numpy::ndarray::Array2::from_shape_vec((n, n), matrix)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(PyArray2::from_owned_array(py, array).unbind())
}

fn assign_config(options: Option<&Bound<'_, PyDict>>) -> PyResult<AssignConfig> {
    let Some(options) = options else {
        return Ok(AssignConfig::new());
    };
    let mut method = AssignMethod::Optimal;
    let mut cost = Cost::Squared;
    let mut solver = AssignSolver::ShortestPaths;
    let mut limit = None;
    for (key, value) in options.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "method" => {
                method = match one_of(
                    "method",
                    &expect_string(&value, "method")?,
                    &["optimal", "shortest_distance"],
                )? {
                    "shortest_distance" => AssignMethod::ShortestDistance,
                    _ => AssignMethod::Optimal,
                };
            }
            "cost" => {
                cost = match one_of(
                    "cost",
                    &expect_string(&value, "cost")?,
                    &["squared", "euclidean"],
                )? {
                    "euclidean" => Cost::Euclidean,
                    _ => Cost::Squared,
                };
            }
            "assign_solver" | "solver" => {
                solver = match one_of(
                    "assign_solver",
                    &expect_string(&value, "assign_solver")?,
                    &["shortest_paths", "crossover"],
                )? {
                    "crossover" => AssignSolver::Crossover,
                    _ => AssignSolver::ShortestPaths,
                };
            }
            "limit" => limit = Some(value.extract()?),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown assign option '{other}'"
                )));
            }
        }
    }
    Ok(AssignConfig::new()
        .with_method(method)
        .with_cost(cost)
        .with_solver(solver)
        .with_limit(limit))
}

fn correspondence_dict<'py>(
    py: Python<'py>,
    reference: &[usize],
    mobile: &[usize],
    distances: &[f64],
    total: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("reference", indices(py, reference)?)?;
    dict.set_item("mobile", indices(py, mobile)?)?;
    dict.set_item("distances", PyArray1::from_vec(py, distances.to_vec()))?;
    dict.set_item("total", total)?;
    Ok(dict)
}

/// Pairs of atoms within each species.
#[pyfunction]
#[pyo3(signature = (
    reference, mobile, species_reference=None, species_mobile=None,
    cell_reference=None, cell_mobile=None, pbc_reference=None, pbc_mobile=None, options=None
))]
pub fn align_assign(
    py: Python<'_>,
    reference: PyReadonlyArray2<'_, f64>,
    mobile: PyReadonlyArray2<'_, f64>,
    species_reference: Option<PyReadonlyArray1<'_, u32>>,
    species_mobile: Option<PyReadonlyArray1<'_, u32>>,
    cell_reference: Option<PyReadonlyArray2<'_, f64>>,
    cell_mobile: Option<PyReadonlyArray2<'_, f64>>,
    pbc_reference: Option<[bool; 3]>,
    pbc_mobile: Option<[bool; 3]>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyDict>> {
    let reference = owned_cloud(
        &reference,
        species_reference.as_ref(),
        None,
        cell_reference.as_ref(),
        pbc_reference,
        "reference",
    )?;
    let mobile = owned_cloud(
        &mobile,
        species_mobile.as_ref(),
        None,
        cell_mobile.as_ref(),
        pbc_mobile,
        "mobile",
    )?;
    let config = assign_config(options)?;
    let found = py
        .allow_threads(|| align::assign(reference.cloud(), mobile.cloud(), &config))
        .map_err(value_error)?;
    Ok(correspondence_dict(
        py,
        &found.reference,
        &found.mobile,
        &found.distances,
        found.total,
    )?
    .unbind())
}

/// Whether the clouds hold the same atoms within `tolerance`. `rule` is `optimal` or `index_first`.
#[pyfunction]
#[pyo3(signature = (
    reference, mobile, tolerance, rule="optimal",
    species_reference=None, species_mobile=None,
    cell_reference=None, cell_mobile=None, pbc_reference=None, pbc_mobile=None
))]
pub fn align_identical(
    py: Python<'_>,
    reference: PyReadonlyArray2<'_, f64>,
    mobile: PyReadonlyArray2<'_, f64>,
    tolerance: f64,
    rule: &str,
    species_reference: Option<PyReadonlyArray1<'_, u32>>,
    species_mobile: Option<PyReadonlyArray1<'_, u32>>,
    cell_reference: Option<PyReadonlyArray2<'_, f64>>,
    cell_mobile: Option<PyReadonlyArray2<'_, f64>>,
    pbc_reference: Option<[bool; 3]>,
    pbc_mobile: Option<[bool; 3]>,
) -> PyResult<bool> {
    let rule = match one_of("rule", rule, &["optimal", "index_first"])? {
        "index_first" => IdentityRule::IndexFirst,
        _ => IdentityRule::Optimal,
    };
    let reference = owned_cloud(
        &reference,
        species_reference.as_ref(),
        None,
        cell_reference.as_ref(),
        pbc_reference,
        "reference",
    )?;
    let mobile = owned_cloud(
        &mobile,
        species_mobile.as_ref(),
        None,
        cell_mobile.as_ref(),
        pbc_mobile,
        "mobile",
    )?;
    py.allow_threads(|| align::identical(reference.cloud(), mobile.cloud(), tolerance, rule))
        .map_err(value_error)
}

fn index_list(value: &Bound<'_, PyAny>, key: &str) -> PyResult<Vec<usize>> {
    value
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{key} must be a list of indices")))
}

fn match_config(options: Option<&Bound<'_, PyDict>>) -> PyResult<MatchConfig> {
    let Some(options) = options else {
        return Ok(MatchConfig::new());
    };
    let mut config = MatchConfig::new();
    let mut anchor_reference = Vec::new();
    let mut anchor_mobile = Vec::new();
    let mut anchors = "auto";
    let mut refine_name: Option<&'static str> = None;
    let mut rounds_override: Option<usize> = None;
    for (key, value) in options.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "search" => {
                let search = match one_of(
                    "search",
                    &expect_string(&value, "search")?,
                    &["global", "local", "seeded"],
                )? {
                    "local" => Search::Local,
                    "seeded" => Search::Seeded,
                    _ => Search::Global,
                };
                config = config.with_search(search);
            }
            "kmax" => config = config.with_kmax(value.extract()?),
            "anchors" => {
                anchors = one_of(
                    "anchors",
                    &expect_string(&value, "anchors")?,
                    &["auto", "centroid", "atoms"],
                )?
            }
            "anchor_reference" => anchor_reference = index_list(&value, "anchor_reference")?,
            "anchor_mobile" => anchor_mobile = index_list(&value, "anchor_mobile")?,
            "assignment" => {
                let method = match one_of(
                    "assignment",
                    &expect_string(&value, "assignment")?,
                    &["optimal", "shortest_distance"],
                )? {
                    "shortest_distance" => AssignMethod::ShortestDistance,
                    _ => AssignMethod::Optimal,
                };
                config = config.with_assignment(method);
            }
            "score" => {
                let score = match one_of(
                    "score",
                    &expect_string(&value, "score")?,
                    &["hausdorff", "rmsd"],
                )? {
                    "rmsd" => Score::Rmsd,
                    _ => Score::Hausdorff,
                };
                config = config.with_score(score);
            }
            "refine" => {
                refine_name = Some(one_of(
                    "refine",
                    &expect_string(&value, "refine")?,
                    &["alternate", "once", "none"],
                )?);
            }
            "rounds" => {
                rounds_override =
                    Some(value.extract().map_err(|_| {
                        PyValueError::new_err("rounds must be a non-negative integer")
                    })?);
            }
            "guard" => {
                let guard = match one_of(
                    "guard",
                    &expect_string(&value, "guard")?,
                    &["fixed_order", "off"],
                )? {
                    "off" => Guard::Off,
                    _ => Guard::FixedOrder,
                };
                config = config.with_guard(guard);
            }
            "accept" => config = config.with_accept(Some(value.extract()?)),
            "budget" => config = config.with_budget(Some(value.extract()?)),
            "extra_frames" => {
                let extra: bool = value
                    .extract()
                    .map_err(|_| PyValueError::new_err("extra_frames must be true or false"))?;
                config = config.with_extra_frames(extra);
            }
            "fit" => {
                let nested = value
                    .downcast::<PyDict>()
                    .map_err(|_| PyValueError::new_err("fit must be a mapping of fit options"))?;
                config = config.with_fit(fit_config(Some(nested))?);
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown match option '{other}'"
                )));
            }
        }
    }
    if refine_name.is_some() || rounds_override.is_some() {
        let current = match config.refine {
            Refine::Once => "once",
            Refine::None => "none",
            Refine::Alternate { .. } => "alternate",
            _ => "alternate",
        };
        let name = refine_name.unwrap_or(current);
        let inherited = match config.refine {
            Refine::Alternate { rounds } => rounds,
            _ => 8,
        };
        let rounds = rounds_override.unwrap_or(inherited);
        if matches!(name, "once" | "none") && rounds_override.is_some() {
            return Err(PyValueError::new_err(
                "rounds applies to refine=\"alternate\"",
            ));
        }
        let refine = match name {
            "once" => Refine::Once,
            "none" => Refine::None,
            _ => Refine::Alternate { rounds },
        };
        config = config.with_refine(refine);
    }
    let anchors = match anchors {
        "centroid" => Anchors::Centroid,
        "atoms" => Anchors::Atoms {
            reference: anchor_reference,
            mobile: anchor_mobile,
        },
        _ => Anchors::Auto,
    };
    Ok(config.with_anchors(anchors))
}

/// Match `mobile` onto `reference`.
#[pyfunction]
#[pyo3(signature = (
    reference, mobile, species_reference=None, species_mobile=None,
    masses_reference=None, masses_mobile=None,
    cell_reference=None, cell_mobile=None, pbc_reference=None, pbc_mobile=None, options=None
))]
pub fn align_match(
    py: Python<'_>,
    reference: PyReadonlyArray2<'_, f64>,
    mobile: PyReadonlyArray2<'_, f64>,
    species_reference: Option<PyReadonlyArray1<'_, u32>>,
    species_mobile: Option<PyReadonlyArray1<'_, u32>>,
    masses_reference: Option<PyReadonlyArray1<'_, f64>>,
    masses_mobile: Option<PyReadonlyArray1<'_, f64>>,
    cell_reference: Option<PyReadonlyArray2<'_, f64>>,
    cell_mobile: Option<PyReadonlyArray2<'_, f64>>,
    pbc_reference: Option<[bool; 3]>,
    pbc_mobile: Option<[bool; 3]>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyDict>> {
    let reference = owned_cloud(
        &reference,
        species_reference.as_ref(),
        masses_reference.as_ref(),
        cell_reference.as_ref(),
        pbc_reference,
        "reference",
    )?;
    let mobile = owned_cloud(
        &mobile,
        species_mobile.as_ref(),
        masses_mobile.as_ref(),
        cell_mobile.as_ref(),
        pbc_mobile,
        "mobile",
    )?;
    let config = match_config(options)?;
    let found = py
        .allow_threads(|| align::match_structures(reference.cloud(), mobile.cloud(), &config))
        .map_err(value_error)?;
    let dict = PyDict::new(py);
    dict.set_item("fit", fit_dict(py, &found.fit)?)?;
    dict.set_item(
        "correspondence",
        correspondence_dict(
            py,
            &found.correspondence.reference,
            &found.correspondence.mobile,
            &found.correspondence.distances,
            found.correspondence.total,
        )?,
    )?;
    dict.set_item("hausdorff", found.hausdorff)?;
    dict.set_item("evaluated", found.evaluated)?;
    let source = match found.source {
        MatchSource::Search => "search",
        MatchSource::FixedOrder => "fixed_order",
        _ => "unknown",
    };
    dict.set_item("source", source)?;
    Ok(dict.unbind())
}
