//! Python bindings (`rgdesc._rgdesc`) built with PyO3 0.24 and rust-numpy 0.24.

use ndarray::{Array1, Array2};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rgdesc_conf::{
    ConfError, DescriptorFamily, ResolvedDescriptorConf, from_capnp_bytes, to_capnp_bytes,
};
use rgdesc_core::fast_gemm::{fast_matmul as core_fast_matmul, MatmulBackend};
use rgdesc_core::{
    regularized_pullback, select_active_atoms, AceConfig, AceDescriptor, Aggregation,
    AutoScaleParams, CellSpec, CutoffSmoothing, DescError, Descriptor, InverseDistanceConfig,
    InverseDistanceDescriptor, MorsePairConfig, MorsePairDescriptor, Normalization,
    PairAngularChiralConfig, PairAngularChiralDescriptor, PullbackConfig, PullbackConstraints,
    RadialBasisKind, SoapConfig, SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor,
    SystemView,
};

fn desc_err_to_py(err: DescError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn conf_err_to_py(err: ConfError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn parse_aggregation(s: &str) -> PyResult<Aggregation> {
    match s.trim().to_ascii_lowercase().as_str() {
        "per_atom" | "peratom" => Ok(Aggregation::PerAtom),
        "system_mean" | "systemmean" | "mean" => Ok(Aggregation::SystemMean),
        "system_sum" | "systemsum" | "sum" => Ok(Aggregation::SystemSum),
        "species_mean" | "speciesmean" => Ok(Aggregation::SpeciesMean),
        "species_leftover" | "speciesleftover" => Ok(Aggregation::SpeciesLeftover),
        other => Err(PyValueError::new_err(format!(
            "unknown pooling/aggregation '{other}'; expected one of 'per_atom', 'system_mean', 'system_sum', 'species_mean', 'species_leftover'"
        ))),
    }
}

fn parse_normalization_str(s: &str) -> PyResult<Normalization> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(Normalization::None),
        "l2" | "l2_unit" | "l2unit" => Ok(Normalization::L2Unit),
        "contractive" | "contractive_l2" | "contractivel2" => Ok(Normalization::ContractiveL2),
        other => Err(PyValueError::new_err(format!(
            "unknown normalization '{other}'; expected one of 'none', 'l2', 'l2_unit', 'contractive_l2'"
        ))),
    }
}

fn parse_normalization_any(arg: Option<&Bound<'_, PyAny>>) -> PyResult<Normalization> {
    let Some(obj) = arg else {
        return Ok(Normalization::None);
    };
    if obj.is_none() {
        return Ok(Normalization::None);
    }
    if let Ok(flag) = obj.extract::<bool>() {
        return Ok(if flag {
            Normalization::L2Unit
        } else {
            Normalization::None
        });
    }
    if let Ok(s) = obj.extract::<String>() {
        return parse_normalization_str(&s);
    }
    Err(PyValueError::new_err(
        "normalize must be a bool or one of 'none', 'l2', 'l2_unit', 'contractive_l2'",
    ))
}

fn parse_radial_basis(s: &str) -> PyResult<RadialBasisKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "gto" => Ok(RadialBasisKind::Gto),
        "chebyshev" => Ok(RadialBasisKind::Chebyshev),
        "spherical_bessel" | "sphericalbessel" | "bessel" => Ok(RadialBasisKind::SphericalBessel),
        other => Err(PyValueError::new_err(format!(
            "unknown radial_basis '{other}'; expected one of 'gto', 'chebyshev', 'spherical_bessel'"
        ))),
    }
}

fn parse_smoothing(name: &str, width: f64) -> PyResult<CutoffSmoothing> {
    match name.trim().to_ascii_lowercase().as_str() {
        "shifted_cosine" | "shiftedcosine" | "cosine" => {
            if !width.is_finite() || width < 0.0 {
                return Err(PyValueError::new_err(
                    "smoothing_width must be finite and non-negative",
                ));
            }
            Ok(CutoffSmoothing::ShiftedCosine { width })
        }
        "polynomial_c2" | "polynomialc2" | "poly_c2" | "c2" => {
            if !width.is_finite() || width < 0.0 {
                return Err(PyValueError::new_err(
                    "smoothing_width must be finite and non-negative",
                ));
            }
            Ok(CutoffSmoothing::PolynomialC2 { width })
        }
        "none" | "hard" => Ok(CutoffSmoothing::None),
        other => Err(PyValueError::new_err(format!(
            "unknown smoothing '{other}'; expected one of 'shifted_cosine', 'polynomial_c2', 'none'"
        ))),
    }
}

fn parse_auto_scale_any(arg: Option<&Bound<'_, PyAny>>) -> PyResult<Option<AutoScaleParams>> {
    let Some(obj) = arg else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(flag) = obj.extract::<bool>() {
        return Ok(flag.then(AutoScaleParams::default));
    }
    if let Ok((cutoff_factor, gaussian_factor, smoothing_factor)) =
        obj.extract::<(f64, f64, f64)>()
    {
        return Ok(Some(AutoScaleParams {
            cutoff_factor,
            gaussian_factor,
            smoothing_factor,
        }));
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let defaults = AutoScaleParams::default();
        let cutoff_factor = match dict.get_item("cutoff_factor")? {
            Some(v) => v.extract::<f64>()?,
            None => defaults.cutoff_factor,
        };
        let gaussian_factor = match dict.get_item("gaussian_factor")? {
            Some(v) => v.extract::<f64>()?,
            None => defaults.gaussian_factor,
        };
        let smoothing_factor = match dict.get_item("smoothing_factor")? {
            Some(v) => v.extract::<f64>()?,
            None => defaults.smoothing_factor,
        };
        return Ok(Some(AutoScaleParams {
            cutoff_factor,
            gaussian_factor,
            smoothing_factor,
        }));
    }
    Err(PyValueError::new_err(
        "auto_scale must be a bool, a 3-tuple (cutoff_factor, gaussian_factor, smoothing_factor), or a dict",
    ))
}

/// Owned atomic configuration extracted from NumPy arrays before releasing the GIL.
struct OwnedSystem {
    positions: Vec<[f64; 3]>,
    species: Option<Vec<u32>>,
    cell: CellSpec,
    moving_mask: Option<Vec<bool>>,
}

impl OwnedSystem {
    fn as_view(&self) -> Result<SystemView<'_>, DescError> {
        SystemView::new(
            &self.positions,
            self.species.as_deref(),
            self.cell,
            self.moving_mask.as_deref(),
        )
    }
}

fn extract_system(
    positions: PyReadonlyArray2<'_, f64>,
    atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
    cell: Option<PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
    moving_mask: Option<PyReadonlyArray1<'_, bool>>,
) -> PyResult<OwnedSystem> {
    let pos_view = positions.as_array();
    let (n_atoms, n_cols) = pos_view.dim();
    if n_cols != 3 {
        return Err(PyValueError::new_err(format!(
            "positions must have shape (N, 3), got ({n_atoms}, {n_cols})"
        )));
    }
    let mut pos = Vec::with_capacity(n_atoms);
    for i in 0..n_atoms {
        pos.push([pos_view[[i, 0]], pos_view[[i, 1]], pos_view[[i, 2]]]);
    }

    let species = match atomic_numbers {
        Some(arr) => {
            let v = arr.as_array();
            if v.len() != n_atoms {
                return Err(PyValueError::new_err(format!(
                    "atomic_numbers length {} does not match positions length {n_atoms}",
                    v.len()
                )));
            }
            Some(v.iter().copied().collect())
        }
        None => None,
    };

    let cell_spec = match cell {
        None => {
            if let Some(flags) = pbc
                && (flags[0] || flags[1] || flags[2])
            {
                return Err(PyValueError::new_err(
                    "pbc is enabled on at least one axis, but cell is None",
                ));
            }
            CellSpec::Free
        }
        Some(arr) => {
            let cv = arr.as_array();
            let (r, c) = cv.dim();
            if r != 3 || c != 3 {
                return Err(PyValueError::new_err(format!(
                    "cell must have shape (3, 3), got ({r}, {c})"
                )));
            }
            let periodic = pbc.unwrap_or([true, true, true]);
            if periodic == [false, false, false] {
                CellSpec::Free
            } else {
                let vectors = [
                    [cv[[0, 0]], cv[[0, 1]], cv[[0, 2]]],
                    [cv[[1, 0]], cv[[1, 1]], cv[[1, 2]]],
                    [cv[[2, 0]], cv[[2, 1]], cv[[2, 2]]],
                ];
                let is_ortho = vectors[0][1] == 0.0
                    && vectors[0][2] == 0.0
                    && vectors[1][0] == 0.0
                    && vectors[1][2] == 0.0
                    && vectors[2][0] == 0.0
                    && vectors[2][1] == 0.0
                    && vectors[0][0] > 0.0
                    && vectors[1][1] > 0.0
                    && vectors[2][2] > 0.0;
                if is_ortho {
                    CellSpec::Orthorhombic {
                        lengths: [vectors[0][0], vectors[1][1], vectors[2][2]],
                        periodic,
                    }
                } else {
                    CellSpec::Triclinic { vectors, periodic }
                }
            }
        }
    };

    let moving = match moving_mask {
        Some(arr) => {
            let mv = arr.as_array();
            if mv.len() != n_atoms {
                return Err(PyValueError::new_err(format!(
                    "moving_mask length {} does not match positions length {n_atoms}",
                    mv.len()
                )));
            }
            Some(mv.iter().copied().collect())
        }
        None => None,
    };

    Ok(OwnedSystem {
        positions: pos,
        species,
        cell: cell_spec,
        moving_mask: moving,
    })
}

fn py_array2_to_core(arr: PyReadonlyArray2<'_, f64>) -> Array2<f64> {
    let view = arr.as_array();
    let (nrows, ncols) = view.dim();
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            flat.push(view[[r, c]]);
        }
    }
    Array2::from_shape_vec((nrows, ncols), flat).expect("shape matches allocated length")
}

fn py_array1_to_core(arr: PyReadonlyArray1<'_, f64>) -> Array1<f64> {
    let view = arr.as_array();
    Array1::from_vec(view.iter().copied().collect())
}

fn core_array2_to_py(py: Python<'_>, arr: Array2<f64>) -> PyResult<Py<PyArray2<f64>>> {
    let (nrows, ncols) = arr.dim();
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            flat.push(arr[[r, c]]);
        }
    }
    let np_arr = numpy::ndarray::Array2::from_shape_vec((nrows, ncols), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, np_arr).unbind())
}

enum PlanInner {
    Soap(SoapDescriptor),
    Ace(AceDescriptor),
    InvDist(InverseDistanceDescriptor),
    Morse(MorsePairDescriptor),
    PairAngularChiral(PairAngularChiralDescriptor),
    Steinhardt(SteinhardtDescriptor),
}

impl PlanInner {
    fn as_descriptor(&self) -> &dyn Descriptor {
        match self {
            PlanInner::Soap(d) => d,
            PlanInner::Ace(d) => d,
            PlanInner::InvDist(d) => d,
            PlanInner::Morse(d) => d,
            PlanInner::PairAngularChiral(d) => d,
            PlanInner::Steinhardt(d) => d,
        }
    }
}

/// Immutable compiled descriptor evaluation plan.
#[pyclass(frozen)]
pub struct PyPlan {
    inner: PlanInner,
}

impl PyPlan {
    fn from_resolved_conf(cfg: ResolvedDescriptorConf) -> PyResult<Self> {
        let inner = match cfg.family {
            DescriptorFamily::Soap => {
                PlanInner::Soap(SoapDescriptor::new(cfg.soap).map_err(desc_err_to_py)?)
            }
            DescriptorFamily::AceNu3 => {
                PlanInner::Ace(AceDescriptor::new(cfg.ace).map_err(desc_err_to_py)?)
            }
            DescriptorFamily::InverseDistance => {
                PlanInner::InvDist(InverseDistanceDescriptor::new(cfg.inverse_distance))
            }
            DescriptorFamily::MorsePair => {
                PlanInner::Morse(MorsePairDescriptor::new(cfg.morse).map_err(desc_err_to_py)?)
            }
            DescriptorFamily::Steinhardt => PlanInner::Steinhardt(
                SteinhardtDescriptor::new(cfg.steinhardt).map_err(desc_err_to_py)?,
            ),
        };
        Ok(Self { inner })
    }
}

#[pymethods]
impl PyPlan {
    /// Construct a SOAP power-spectrum descriptor plan.
    #[staticmethod]
    #[pyo3(signature = (
        cutoff = 4.0,
        n_max = 6,
        l_max = 4,
        sigma = 0.3,
        species = None,
        pooling = "system_mean",
        normalize = None,
        auto_scale = None,
        radial_basis = "gto",
        smoothing = "shifted_cosine",
        smoothing_width = 0.5,
        include_l0 = true,
        center_atom_weight = 1.0,
        off_diagonal_sqrt2 = true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn soap(
        cutoff: f64,
        n_max: usize,
        l_max: usize,
        sigma: f64,
        species: Option<Vec<u32>>,
        pooling: &str,
        normalize: Option<Bound<'_, PyAny>>,
        auto_scale: Option<Bound<'_, PyAny>>,
        radial_basis: &str,
        smoothing: &str,
        smoothing_width: f64,
        include_l0: bool,
        center_atom_weight: f64,
        off_diagonal_sqrt2: bool,
    ) -> PyResult<Self> {
        let cfg = SoapConfig {
            cutoff,
            smoothing: parse_smoothing(smoothing, smoothing_width)?,
            gaussian_width: sigma,
            max_radial: n_max,
            max_angular: l_max,
            radial_basis: parse_radial_basis(radial_basis)?,
            include_l0,
            center_atom_weight,
            species_vocab: species.unwrap_or_default(),
            off_diagonal_sqrt2,
            aggregation: parse_aggregation(pooling)?,
            normalization: parse_normalization_any(normalize.as_ref())?,
            auto_scale: parse_auto_scale_any(auto_scale.as_ref())?,
        };
        let desc = SoapDescriptor::new(cfg).map_err(desc_err_to_py)?;
        Ok(Self {
            inner: PlanInner::Soap(desc),
        })
    }

    /// Construct an ACE (nu=3) scalar bispectrum descriptor plan.
    #[staticmethod]
    #[pyo3(signature = (
        cutoff = 4.0,
        n_max = 4,
        l_max = 4,
        sigma = 0.35,
        species = None,
        pooling = "system_mean",
        normalize = None,
        radial_basis = "gto",
        smoothing = "shifted_cosine",
        smoothing_width = 0.5
    ))]
    #[allow(clippy::too_many_arguments)]
    fn ace(
        cutoff: f64,
        n_max: usize,
        l_max: usize,
        sigma: f64,
        species: Option<Vec<u32>>,
        pooling: &str,
        normalize: Option<Bound<'_, PyAny>>,
        radial_basis: &str,
        smoothing: &str,
        smoothing_width: f64,
    ) -> PyResult<Self> {
        let cfg = AceConfig {
            cutoff,
            smoothing: parse_smoothing(smoothing, smoothing_width)?,
            gaussian_width: sigma,
            max_radial: n_max,
            max_angular: l_max,
            radial_basis: parse_radial_basis(radial_basis)?,
            species_vocab: species.unwrap_or_default(),
            aggregation: parse_aggregation(pooling)?,
            normalization: parse_normalization_any(normalize.as_ref())?,
        };
        let desc = AceDescriptor::new(cfg).map_err(desc_err_to_py)?;
        Ok(Self {
            inner: PlanInner::Ace(desc),
        })
    }

    /// Construct an inverse interatomic distance (`1 / sqrt(r^2 + eps)`) descriptor plan.
    #[staticmethod]
    #[pyo3(signature = (eps = 1e-18, include_moving_frozen = true))]
    fn invdist(eps: f64, include_moving_frozen: bool) -> PyResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(PyValueError::new_err(
                "invdist eps must be finite and non-negative",
            ));
        }
        let cfg = InverseDistanceConfig {
            eps,
            include_moving_frozen,
        };
        Ok(Self {
            inner: PlanInner::InvDist(InverseDistanceDescriptor::new(cfg)),
        })
    }

    /// Construct a Zhu-Thompson-Martinez Morse pair coordinate descriptor plan.
    #[staticmethod]
    #[pyo3(signature = (alpha = 1.7, r0 = 1.5, beta = 0.01))]
    fn morse(alpha: f64, r0: f64, beta: f64) -> PyResult<Self> {
        let cfg = MorsePairConfig {
            alpha,
            beta,
            r_eq: r0,
        };
        let desc = MorsePairDescriptor::new(cfg).map_err(desc_err_to_py)?;
        Ok(Self {
            inner: PlanInner::Morse(desc),
        })
    }

    /// Construct a smooth differentiable Steinhardt bond-orientational order parameter plan.
    #[staticmethod]
    #[pyo3(signature = (
        cutoff = 3.5,
        l_values = None,
        averaged_qbar = false,
        pooling = "per_atom",
        normalize = None,
        smoothing = "shifted_cosine",
        smoothing_width = 0.4,
        norm_eps = 1e-16
    ))]
    #[allow(clippy::too_many_arguments)]
    fn steinhardt(
        cutoff: f64,
        l_values: Option<Vec<usize>>,
        averaged_qbar: bool,
        pooling: &str,
        normalize: Option<Bound<'_, PyAny>>,
        smoothing: &str,
        smoothing_width: f64,
        norm_eps: f64,
    ) -> PyResult<Self> {
        let cfg = SteinhardtConfig {
            cutoff,
            smoothing: parse_smoothing(smoothing, smoothing_width)?,
            l_values: l_values.unwrap_or_else(|| vec![4, 6]),
            averaged_qbar,
            norm_eps,
            aggregation: parse_aggregation(pooling)?,
            normalization: parse_normalization_any(normalize.as_ref())?,
        };
        let desc = SteinhardtDescriptor::new(cfg).map_err(desc_err_to_py)?;
        Ok(Self {
            inner: PlanInner::Steinhardt(desc),
        })
    }

    /// Construct a smooth radial pair + 3-body angular + chiral descriptor plan.
    #[staticmethod]
    #[pyo3(signature = (
        cutoff = 4.5,
        n_radial_bins = 12,
        n_angular_bins = 8,
        include_chiral = true,
        smoothing = "shifted_cosine",
        smoothing_width = 0.5
    ))]
    fn pair_angular_chiral(
        cutoff: f64,
        n_radial_bins: usize,
        n_angular_bins: usize,
        include_chiral: bool,
        smoothing: &str,
        smoothing_width: f64,
    ) -> PyResult<Self> {
        let cfg = PairAngularChiralConfig {
            cutoff,
            smoothing: parse_smoothing(smoothing, smoothing_width)?,
            n_radial_bins,
            n_angular_bins,
            include_chiral,
        };
        let desc = PairAngularChiralDescriptor::new(cfg).map_err(desc_err_to_py)?;
        Ok(Self {
            inner: PlanInner::PairAngularChiral(desc),
        })
    }

    /// Decode a framed binary Cap'n Proto `DescriptorPlanConfig` (`schema/rgdesc.capnp`).
    #[staticmethod]
    fn from_capnp(data: &[u8]) -> PyResult<Self> {
        let cfg = from_capnp_bytes(data).map_err(conf_err_to_py)?;
        Self::from_resolved_conf(cfg)
    }

    /// Encode this plan into a framed binary Cap'n Proto `DescriptorPlanConfig`.
    fn to_capnp<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut cfg = ResolvedDescriptorConf::default();
        match &self.inner {
            PlanInner::Soap(d) => {
                cfg.family = DescriptorFamily::Soap;
                cfg.soap = d.config().clone();
            }
            PlanInner::Ace(d) => {
                cfg.family = DescriptorFamily::AceNu3;
                cfg.ace = d.config().clone();
            }
            PlanInner::InvDist(d) => {
                cfg.family = DescriptorFamily::InverseDistance;
                cfg.inverse_distance = d.config().clone();
            }
            PlanInner::Morse(d) => {
                cfg.family = DescriptorFamily::MorsePair;
                cfg.morse = d.config().clone();
            }
            PlanInner::Steinhardt(d) => {
                cfg.family = DescriptorFamily::Steinhardt;
                cfg.steinhardt = d.config().clone();
            }
            PlanInner::PairAngularChiral(_) => {
                return Err(PyValueError::new_err(
                    "pair_angular_chiral is not yet part of rgdesc.capnp",
                ));
            }
        }
        let bytes = to_capnp_bytes(&cfg).map_err(conf_err_to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Descriptor family identifier (e.g. `"soap"`, `"ace_nu3"`, `"steinhardt"`).
    #[getter]
    fn family(&self) -> &str {
        self.inner.as_descriptor().schema().family.as_str()
    }

    /// Canonical SHA-256 hex digest of the descriptor schema.
    fn digest_hex(&self) -> String {
        self.inner.as_descriptor().schema().digest().to_hex()
    }

    /// Canonical JSON representation of the descriptor schema.
    fn schema_json(&self) -> PyResult<String> {
        serde_json::to_string(self.inner.as_descriptor().schema())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Evaluate the descriptor vector `D` for a configuration, releasing the GIL.
    #[pyo3(signature = (positions, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    fn eval(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let out = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                self.inner.as_descriptor().compute(&sys)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Evaluate both the descriptor vector `(D,)` and dense Jacobian `(D, 3 * n_moving)`.
    #[pyo3(signature = (positions, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    fn eval_jacobian(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray2<f64>>)> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let (val, jac) = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                self.inner.as_descriptor().compute_with_jacobian(&sys)
            })
            .map_err(desc_err_to_py)?;
        let py_val = PyArray1::from_vec(py, val).unbind();
        let py_jac = core_array2_to_py(py, jac)?;
        Ok((py_val, py_jac))
    }

    /// Compute the Jacobian-vector product `J @ v` where `v` has length `3 * n_moving`.
    #[pyo3(signature = (positions, v, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    #[allow(clippy::too_many_arguments)]
    fn jvp(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                let desc = self.inner.as_descriptor();
                let d = desc.dim_for_system(&sys)?;
                let mut out = vec![0.0; d];
                desc.jvp(&sys, &v_vec, &mut out)?;
                Ok::<Vec<f64>, DescError>(out)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Compute the vector-Jacobian product `J.T @ u` where `u` has length `D`.
    #[pyo3(signature = (positions, u, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    #[allow(clippy::too_many_arguments)]
    fn vjp(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        u: PyReadonlyArray1<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                let desc = self.inner.as_descriptor();
                let n_dof = 3 * sys.n_moving();
                let mut out = vec![0.0; n_dof];
                desc.vjp(&sys, &u_vec, &mut out)?;
                Ok::<Vec<f64>, DescError>(out)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }
}

/// Solve the constrained weighted Tikhonov Jacobian pullback.
///
/// `frozen_mask` may be either coordinate-level (length `n_dof`) or atom-level
/// (length `n_dof // 3`). Returns `(step, residual, clipped)`.
#[pyfunction]
#[pyo3(signature = (
    jacobian,
    desired,
    weights = None,
    frozen_mask = None,
    remove_translation = true,
    damping = 1e-4,
    trust_radius = 0.25,
    length_scale = 1.0
))]
#[allow(clippy::too_many_arguments)]
fn pullback(
    py: Python<'_>,
    jacobian: PyReadonlyArray2<'_, f64>,
    desired: PyReadonlyArray1<'_, f64>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
    frozen_mask: Option<PyReadonlyArray1<'_, bool>>,
    remove_translation: bool,
    damping: f64,
    trust_radius: f64,
    length_scale: f64,
) -> PyResult<(Py<PyArray1<f64>>, f64, bool)> {
    let jac = py_array2_to_core(jacobian);
    let (d, n_dof) = jac.dim();
    let des = py_array1_to_core(desired);
    let wts = match weights {
        Some(w) => py_array1_to_core(w),
        None => Array1::from_elem(d, 1.0),
    };
    let frozen_coordinates = match frozen_mask {
        None => vec![false; n_dof],
        Some(m) => {
            let mv = m.as_array();
            if mv.len() == n_dof {
                mv.iter().copied().collect()
            } else if n_dof.is_multiple_of(3) && mv.len() == n_dof / 3 {
                let mut expanded = Vec::with_capacity(n_dof);
                for &b in mv.iter() {
                    expanded.push(b);
                    expanded.push(b);
                    expanded.push(b);
                }
                expanded
            } else {
                return Err(PyValueError::new_err(format!(
                    "frozen_mask length {} must equal n_dof ({n_dof}) or n_atoms ({})",
                    mv.len(),
                    n_dof / 3
                )));
            }
        }
    };
    let constraints = PullbackConstraints {
        frozen_coordinates,
        rigid_group_labels: Vec::new(),
        remove_translation,
    };
    let config = PullbackConfig {
        damping,
        trust_radius,
        length_scale,
    };
    let res = py
        .allow_threads(|| {
            regularized_pullback(
                jac.view(),
                des.view(),
                wts.view(),
                None,
                &constraints,
                config,
            )
        })
        .map_err(desc_err_to_py)?;
    Ok((
        PyArray1::from_vec(py, res.step.to_vec()).unbind(),
        res.realized_weighted_residual,
        res.clipped,
    ))
}

/// Detect active/outlier atoms using Wilson-Hilferty cube-root split-MAD z-scores.
///
/// When `per_atom_b` is provided, operates on the per-atom difference `per_atom_b - per_atom_a`.
/// When `per_atom_b` is `None`, operates directly on `per_atom_a`.
/// Returns `(mask, scores)`.
#[pyfunction]
#[pyo3(signature = (per_atom_a, per_atom_b = None, k_sigma = 2.0))]
fn active_atoms(
    py: Python<'_>,
    per_atom_a: PyReadonlyArray2<'_, f64>,
    per_atom_b: Option<PyReadonlyArray2<'_, f64>>,
    k_sigma: f64,
) -> PyResult<(Py<PyArray1<bool>>, Py<PyArray1<f64>>)> {
    let a = py_array2_to_core(per_atom_a);
    let input = match per_atom_b {
        Some(b_arr) => {
            let b = py_array2_to_core(b_arr);
            if a.dim() != b.dim() {
                return Err(PyValueError::new_err(format!(
                    "per_atom_a shape {:?} does not match per_atom_b shape {:?}",
                    a.dim(),
                    b.dim()
                )));
            }
            &b - &a
        }
        None => a,
    };
    let n = input.nrows();
    let report = py
        .allow_threads(|| select_active_atoms(input.view(), k_sigma))
        .map_err(desc_err_to_py)?;
    let mut mask = vec![false; n];
    for idx in report.active_indices {
        if idx < n {
            mask[idx] = true;
        }
    }
    Ok((
        PyArray1::from_vec(py, mask).unbind(),
        PyArray1::from_vec(py, report.robust_z).unbind(),
    ))
}

/// Multiply dense matrices `A @ B` using `rgdesc-core`'s Strassen-Winograd / `faer` GEMM.
#[pyfunction]
#[pyo3(signature = (a, b, strassen = true, crossover = 128, max_depth = 3, prescale = true))]
fn fast_matmul(
    py: Python<'_>,
    a: PyReadonlyArray2<'_, f64>,
    b: PyReadonlyArray2<'_, f64>,
    strassen: bool,
    crossover: usize,
    max_depth: usize,
    prescale: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let a_core = py_array2_to_core(a);
    let b_core = py_array2_to_core(b);
    let backend = if strassen {
        MatmulBackend::StrassenWinograd {
            crossover,
            max_depth,
            power_of_two_prescale: prescale,
        }
    } else {
        MatmulBackend::Standard
    };
    let c = py
        .allow_threads(|| core_fast_matmul(a_core.view(), b_core.view(), backend))
        .map_err(desc_err_to_py)?;
    core_array2_to_py(py, c)
}

/// Return `True` when `rgdesc-core` was compiled with the LLVM Enzyme `autodiff` feature.
#[pyfunction]
fn is_enzyme_enabled() -> bool {
    rgdesc_core::enzyme::is_enzyme_enabled()
}

#[pymodule]
fn _rgdesc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlan>()?;
    m.add_function(wrap_pyfunction!(pullback, m)?)?;
    m.add_function(wrap_pyfunction!(active_atoms, m)?)?;
    m.add_function(wrap_pyfunction!(fast_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(is_enzyme_enabled, m)?)?;
    Ok(())
}
