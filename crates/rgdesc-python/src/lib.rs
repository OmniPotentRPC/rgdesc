//! Python bindings (`rgdesc._rgdesc`) built with PyO3 0.24 and rust-numpy 0.24.

use ndarray::{Array1, Array2, ArrayView1};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rgdesc_conf::{
    ConfError, DescriptorFamily, ResolvedDescriptorConf, from_capnp_bytes, to_capnp_bytes,
};
use rgdesc_core::fast_gemm::{MatmulBackend, fast_matmul as core_fast_matmul};
use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, AutoScaleParams, CellSpec, CutoffSmoothing, DescError,
    Descriptor, GramPrecision, InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig,
    MorsePairDescriptor, Normalization, PairAngularChiralConfig, PairAngularChiralDescriptor,
    PullbackConfig, PullbackConstraints, PullbackMetric as CorePullbackMetric, RadialBasisKind,
    SoapConfig, SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor, SystemView,
    certified_weighted_gram as core_certified_weighted_gram, regularized_pullback,
    select_active_atoms, structure,
};
use std::sync::Arc;

mod align;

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
    if let Ok((cutoff_factor, gaussian_factor, smoothing_factor)) = obj.extract::<(f64, f64, f64)>()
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
    Array2::from_shape_fn(view.dim(), |(r, c)| view[[r, c]])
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

fn flat_square_to_py(py: Python<'_>, k: usize, data: Vec<f64>) -> PyResult<Py<PyArray2<f64>>> {
    let np_arr = numpy::ndarray::Array2::from_shape_vec((k, k), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, np_arr).unbind())
}

/// Arrays of `PyPlan.eval_sparse` in the order of the fields of `rgdesc.SparseEnvironments`.
type SparseArrays = (
    Py<PyArray2<f64>>,
    Py<PyArray1<isize>>,
    Py<PyArray1<u32>>,
    Py<PyArray1<isize>>,
    Py<PyArray1<isize>>,
    Py<PyArray3<f64>>,
);

/// Indices as `numpy.intp`, the type that NumPy itself uses for them. NumPy turns the sum of
/// unsigned and signed indices into floating-point numbers.
fn indices_to_py(py: Python<'_>, indices: Vec<usize>) -> Py<PyArray1<isize>> {
    // The length of an allocation, and so every index into it, is at most `isize::MAX`.
    PyArray1::from_iter(py, indices.into_iter().map(|k| k as isize)).unbind()
}

fn expand_frozen_mask(
    frozen_mask: Option<PyReadonlyArray1<'_, bool>>,
    n_dof: usize,
) -> PyResult<Vec<bool>> {
    match frozen_mask {
        None => Ok(vec![false; n_dof]),
        Some(m) => {
            let mv = m.as_array();
            if mv.len() == n_dof {
                Ok(mv.iter().copied().collect())
            } else if n_dof.is_multiple_of(3) && mv.len() == n_dof / 3 {
                let mut expanded = Vec::with_capacity(n_dof);
                for &b in mv.iter() {
                    expanded.push(b);
                    expanded.push(b);
                    expanded.push(b);
                }
                Ok(expanded)
            } else {
                Err(PyValueError::new_err(format!(
                    "frozen_mask length {} must equal n_dof ({n_dof}) or n_atoms ({})",
                    mv.len(),
                    n_dof / 3
                )))
            }
        }
    }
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
    inner: Arc<PlanInner>,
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
        Ok(Self {
            inner: Arc::new(inner),
        })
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
            inner: Arc::new(PlanInner::Soap(desc)),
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
            inner: Arc::new(PlanInner::Ace(desc)),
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
            inner: Arc::new(PlanInner::InvDist(InverseDistanceDescriptor::new(cfg))),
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
            inner: Arc::new(PlanInner::Morse(desc)),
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
            inner: Arc::new(PlanInner::Steinhardt(desc)),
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
            inner: Arc::new(PlanInner::PairAngularChiral(desc)),
        })
    }

    /// Decode a framed binary Cap'n Proto `RgDescConfig` (`descriptor.capnp` of `rgconf`).
    #[staticmethod]
    fn from_capnp(data: &[u8]) -> PyResult<Self> {
        let cfg = from_capnp_bytes(data).map_err(conf_err_to_py)?;
        Self::from_resolved_conf(cfg)
    }

    /// Encode this plan into a framed binary Cap'n Proto `RgDescConfig`.
    fn to_capnp<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let mut cfg = ResolvedDescriptorConf::default();
        match self.inner.as_ref() {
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
                    "RgDescConfig of rgconf has no family for pair_angular_chiral",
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

    /// Evaluate the features of every atom and their derivatives as sparse blocks (SOAP only).
    #[pyo3(signature = (positions, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    fn eval_sparse(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<SparseArrays> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let packed = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                let env = self.inner.as_descriptor().eval_sparse_environments(&sys)?;
                Ok(env.into_packed())
            })
            .map_err(desc_err_to_py)?;
        let (n_centers, n_blocks) = (packed.center_indices.len(), packed.support.len());
        let d = packed.d_atom;
        Ok((
            PyArray1::from_vec(py, packed.features)
                .reshape([n_centers, d])?
                .unbind(),
            indices_to_py(py, packed.center_indices),
            PyArray1::from_vec(py, packed.center_species).unbind(),
            indices_to_py(py, packed.support_offsets),
            indices_to_py(py, packed.support),
            PyArray1::from_vec(py, packed.blocks)
                .reshape([n_blocks, 3, d])?
                .unbind(),
        ))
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

    /// Return `True` if this descriptor implements exact analytic second-order derivatives.
    fn supports_second_order(&self) -> bool {
        self.inner.as_descriptor().supports_second_order()
    }

    /// Compute the exact analytic second directional derivative `D^2 p(x)[u, v]`.
    #[pyo3(signature = (positions, u, v, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    #[allow(clippy::too_many_arguments)]
    fn directional_second_derivative(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        u: PyReadonlyArray1<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                self.inner
                    .as_descriptor()
                    .compute_directional_second_derivative(&sys, &u_vec, &v_vec)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Compute the exact analytic weighted Hessian-vector product `(D_v J(x))^T w`.
    #[pyo3(signature = (positions, w, v, atomic_numbers = None, cell = None, pbc = None, moving_mask = None))]
    #[allow(clippy::too_many_arguments)]
    fn weighted_hessian_vec(
        &self,
        py: Python<'_>,
        positions: PyReadonlyArray2<'_, f64>,
        w: PyReadonlyArray1<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let w_vec: Vec<f64> = w.as_array().iter().copied().collect();
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                self.inner
                    .as_descriptor()
                    .compute_weighted_hessian_vec(&sys, &w_vec, &v_vec)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }
}

/// Pre-factored constrained Riemannian pullback metric `G_lambda = J_Z^T W J_Z + lambda I_k`
/// at a fixed atomic configuration `x`.
#[pyclass(frozen)]
pub struct PyPullbackMetric {
    plan: Arc<PlanInner>,
    system: OwnedSystem,
    metric: CorePullbackMetric,
}

#[pymethods]
impl PyPullbackMetric {
    /// Pre-factor the constrained pullback metric for `plan` at `positions`.
    ///
    /// Setting `damping == 0.0` (default) selects parameter-free closed-form OAS regularization.
    #[new]
    #[pyo3(signature = (
        plan,
        positions,
        atomic_numbers = None,
        cell = None,
        pbc = None,
        moving_mask = None,
        weights = None,
        frozen_mask = None,
        rigid_group_labels = None,
        remove_translation = false,
        damping = 0.0,
        certified_gram = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        plan: PyRef<'_, PyPlan>,
        positions: PyReadonlyArray2<'_, f64>,
        atomic_numbers: Option<PyReadonlyArray1<'_, u32>>,
        cell: Option<PyReadonlyArray2<'_, f64>>,
        pbc: Option<[bool; 3]>,
        moving_mask: Option<PyReadonlyArray1<'_, bool>>,
        weights: Option<PyReadonlyArray1<'_, f64>>,
        frozen_mask: Option<PyReadonlyArray1<'_, bool>>,
        rigid_group_labels: Option<Vec<u32>>,
        remove_translation: bool,
        damping: f64,
        certified_gram: bool,
    ) -> PyResult<Self> {
        let plan_arc = Arc::clone(&plan.inner);
        drop(plan);

        let owned = extract_system(positions, atomic_numbers, cell, pbc, moving_mask)?;
        let n_moving = match &owned.moving_mask {
            Some(mask) => mask.iter().filter(|&&b| b).count(),
            None => owned.positions.len(),
        };
        let n_dof = 3 * n_moving;
        let frozen_coordinates = expand_frozen_mask(frozen_mask, n_dof)?;
        let weights_opt: Option<Vec<f64>> = weights.map(|w| w.as_array().iter().copied().collect());
        let constraints = PullbackConstraints {
            frozen_coordinates,
            rigid_group_labels: rigid_group_labels.unwrap_or_default(),
            remove_translation,
        };
        let precision = if certified_gram {
            GramPrecision::OzakiCertified
        } else {
            GramPrecision::AdaptiveCompensated
        };

        let metric = py
            .allow_threads(|| {
                let sys = owned.as_view()?;
                let desc = plan_arc.as_descriptor();
                let d = desc.dim_for_system(&sys)?;
                let w_vec = match weights_opt {
                    Some(v) => v,
                    None => vec![1.0_f64; d],
                };
                CorePullbackMetric::from_descriptor_with_precision(
                    desc,
                    &sys,
                    ArrayView1::from(w_vec.as_slice()),
                    &constraints,
                    damping,
                    precision,
                )
            })
            .map_err(desc_err_to_py)?;

        Ok(Self {
            plan: plan_arc,
            system: owned,
            metric,
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.metric.dim()
    }

    #[getter]
    fn n_dof(&self) -> usize {
        self.metric.n_dof()
    }

    #[getter]
    fn free_dim(&self) -> usize {
        self.metric.free_dim()
    }

    #[getter]
    fn eff_damping(&self) -> f64 {
        self.metric.eff_damping()
    }

    #[getter]
    fn oas_rho(&self) -> Option<f64> {
        self.metric.oas_rho()
    }

    #[getter]
    fn trace_gram(&self) -> f64 {
        self.metric.trace_gram()
    }

    #[getter]
    fn jacobian(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        core_array2_to_py(py, self.metric.jacobian().to_owned())
    }

    #[getter]
    fn reduced_jacobian(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        core_array2_to_py(py, self.metric.reduced_jacobian().to_owned())
    }

    #[getter]
    fn gram_lambda(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        flat_square_to_py(
            py,
            self.metric.free_dim(),
            self.metric.gram_lambda().to_vec(),
        )
    }

    #[getter]
    fn values(&self, py: Python<'_>) -> Option<Py<PyArray1<f64>>> {
        self.metric
            .values()
            .map(|v| PyArray1::from_vec(py, v.to_vec()).unbind())
    }

    #[getter]
    fn gram_abs_bound(&self, py: Python<'_>) -> PyResult<Option<Py<PyArray2<f64>>>> {
        match self.metric.gram_abs_bound() {
            Some(bounds) => Ok(Some(flat_square_to_py(
                py,
                self.metric.free_dim(),
                bounds.to_vec(),
            )?)),
            None => Ok(None),
        }
    }

    /// Orthogonally project Cartesian vector `v` onto the horizontal constraint subspace `H`.
    fn project_horizontal(
        &self,
        py: Python<'_>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let out = self
            .metric
            .project_horizontal(&v_vec)
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Exact pullback metric inner product `<u_H, v_H>_{G_lambda}`.
    fn metric_inner(
        &self,
        u: PyReadonlyArray1<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<f64> {
        let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        self.metric
            .metric_inner(&u_vec, &v_vec)
            .map_err(desc_err_to_py)
    }

    /// Overflow-safe pullback metric norm `||v_H||_{G_lambda}`.
    fn metric_norm(&self, v: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        self.metric.metric_norm(&v_vec).map_err(desc_err_to_py)
    }

    /// Exact constrained Riemannian gradient `g_R = Z G_lambda^{-1} Z^T euc_grad`.
    fn riemannian_gradient(
        &self,
        py: Python<'_>,
        euc_grad: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let g_vec: Vec<f64> = euc_grad.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| self.metric.riemannian_gradient(&g_vec))
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Exact Levi-Civita Christoffel symbol contraction `Gamma(x)[u_H, v_H]`.
    fn levi_civita_christoffel(
        &self,
        py: Python<'_>,
        u: PyReadonlyArray1<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .levi_civita_christoffel(self.plan.as_descriptor(), &sys, &u_vec, &v_vec)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Exact second-order geodesic retraction `R_x^{(2)}(v) = x + v_H - 0.5 * Gamma(x)[v_H, v_H]`.
    fn geodesic_retraction(
        &self,
        py: Python<'_>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyDict>> {
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let res = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .geodesic_retraction(self.plan.as_descriptor(), &sys, &v_vec)
            })
            .map_err(desc_err_to_py)?;

        let n_atoms = res.retracted_positions.len();
        let mut pos_flat = Vec::with_capacity(n_atoms * 3);
        for p in &res.retracted_positions {
            pos_flat.extend_from_slice(p);
        }
        let pos_arr = numpy::ndarray::Array2::from_shape_vec((n_atoms, 3), pos_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let dict = PyDict::new(py);
        dict.set_item("step", PyArray1::from_vec(py, res.displacement))?;
        dict.set_item("christoffel", PyArray1::from_vec(py, res.christoffel_term))?;
        dict.set_item(
            "horizontal_velocity",
            PyArray1::from_vec(py, res.horizontal_velocity),
        )?;
        dict.set_item(
            "retracted_positions",
            PyArray2::from_owned_array(py, pos_arr),
        )?;
        dict.set_item("velocity_metric_norm", res.velocity_metric_norm)?;
        dict.set_item("acceleration_metric_norm", res.acceleration_metric_norm)?;
        dict.set_item("acceleration_ratio", res.acceleration_ratio)?;
        Ok(dict.unbind())
    }

    /// Exact first-order Levi-Civita parallel transport `w_H - Gamma(x)[step_v_H, vec_w_H]`.
    fn parallel_transport(
        &self,
        py: Python<'_>,
        step_v: PyReadonlyArray1<'_, f64>,
        vec_w: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let v_vec: Vec<f64> = step_v.as_array().iter().copied().collect();
        let w_vec: Vec<f64> = vec_w.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .parallel_transport(self.plan.as_descriptor(), &sys, &v_vec, &w_vec)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Exact matrix-free Riemannian Hessian-vector product `Hess_{G_lambda} E(x)[v_H]`.
    fn riemannian_hvp(
        &self,
        py: Python<'_>,
        euc_grad: PyReadonlyArray1<'_, f64>,
        euc_hvp: PyReadonlyArray1<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let g_vec: Vec<f64> = euc_grad.as_array().iter().copied().collect();
        let h_vec: Vec<f64> = euc_hvp.as_array().iter().copied().collect();
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let out = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .riemannian_hvp(self.plan.as_descriptor(), &sys, &g_vec, &v_vec, &h_vec)
            })
            .map_err(desc_err_to_py)?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }

    /// Parameter-free directional normal / chart-fold curvature diagnostics along `v`.
    fn normal_curvature(
        &self,
        py: Python<'_>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyDict>> {
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let rep = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .normal_curvature(self.plan.as_descriptor(), &sys, &v_vec)
            })
            .map_err(desc_err_to_py)?;

        let dict = PyDict::new(py);
        dict.set_item("kappa_normal", rep.kappa_normal)?;
        dict.set_item("curvature_radius", rep.curvature_radius)?;
        dict.set_item(
            "geodesic_acceleration_ratio",
            rep.geodesic_acceleration_ratio,
        )?;
        dict.set_item("velocity_metric_norm", rep.velocity_metric_norm)?;
        dict.set_item(
            "second_fundamental_form_norm",
            rep.second_fundamental_form.norm,
        )?;
        dict.set_item("desc_norm", rep.second_fundamental_form.desc_norm)?;
        dict.set_item("reg_norm", rep.second_fundamental_form.reg_norm)?;
        dict.set_item(
            "christoffel",
            PyArray1::from_vec(py, rep.second_fundamental_form.christoffel),
        )?;
        Ok(dict.unbind())
    }

    /// Exact intrinsic Riemannian sectional curvature `K(u, v)` via the Gauss equation.
    fn sectional_curvature(
        &self,
        py: Python<'_>,
        u: PyReadonlyArray1<'_, f64>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyDict>> {
        let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let (rep, kappa_u, kappa_v) = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                let rep = self.metric.sectional_curvature(
                    self.plan.as_descriptor(),
                    &sys,
                    &u_vec,
                    &v_vec,
                )?;
                let nu = self.metric.metric_norm(&u_vec)?;
                let nv = self.metric.metric_norm(&v_vec)?;
                let ku = if nu > 0.0 {
                    (rep.ii_uu.norm / nu) / nu
                } else {
                    0.0
                };
                let kv = if nv > 0.0 {
                    (rep.ii_vv.norm / nv) / nv
                } else {
                    0.0
                };
                Ok::<_, DescError>((rep, ku, kv))
            })
            .map_err(desc_err_to_py)?;

        let dict = PyDict::new(py);
        dict.set_item("sectional_curvature", rep.sectional_curvature)?;
        dict.set_item("riemann_u_v_v_u", rep.riemann_uvvu)?;
        dict.set_item("area_sq", rep.area_sq)?;
        dict.set_item("angle_rad", rep.angle_rad)?;
        dict.set_item("normal_curvature_u", kappa_u)?;
        dict.set_item("normal_curvature_v", kappa_v)?;
        Ok(dict.unbind())
    }

    /// Parameter-free curvature-adaptive second-order geodesic trust-region retraction.
    fn curvature_adaptive_retract(
        &self,
        py: Python<'_>,
        v: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyDict>> {
        let v_vec: Vec<f64> = v.as_array().iter().copied().collect();
        let res = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric.curvature_adaptive_geodesic_retraction(
                    self.plan.as_descriptor(),
                    &sys,
                    &v_vec,
                )
            })
            .map_err(desc_err_to_py)?;

        let n_atoms = res.retraction.retracted_positions.len();
        let mut pos_flat = Vec::with_capacity(n_atoms * 3);
        for p in &res.retraction.retracted_positions {
            pos_flat.extend_from_slice(p);
        }
        let pos_arr = numpy::ndarray::Array2::from_shape_vec((n_atoms, 3), pos_flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let dict = PyDict::new(py);
        dict.set_item(
            "displacement",
            PyArray1::from_vec(py, res.retraction.displacement.clone()),
        )?;
        dict.set_item("step", PyArray1::from_vec(py, res.retraction.displacement))?;
        dict.set_item(
            "christoffel",
            PyArray1::from_vec(py, res.retraction.christoffel_term),
        )?;
        dict.set_item(
            "horizontal_velocity",
            PyArray1::from_vec(py, res.retraction.horizontal_velocity),
        )?;
        dict.set_item(
            "retracted_positions",
            PyArray2::from_owned_array(py, pos_arr),
        )?;
        dict.set_item("step_scale", res.step_scale)?;
        dict.set_item("clipped_by_curvature", res.clipped_by_curvature)?;
        dict.set_item("kappa_normal", res.kappa_normal)?;
        dict.set_item("curvature_radius", res.curvature_radius)?;
        dict.set_item("velocity_metric_norm", res.retraction.velocity_metric_norm)?;
        dict.set_item(
            "acceleration_metric_norm",
            res.retraction.acceleration_metric_norm,
        )?;
        dict.set_item("acceleration_ratio", res.retraction.acceleration_ratio)?;
        Ok(dict.unbind())
    }

    /// Construct an exact `G_lambda`-orthonormal horizontal basis of shape `(free_dim, n_dof)`.
    fn metric_orthonormal_basis(&self, py: Python<'_>) -> PyResult<Py<PyArray2<f64>>> {
        let basis = py
            .allow_threads(|| self.metric.metric_orthonormal_basis())
            .map_err(desc_err_to_py)?;
        let k = basis.len();
        let n_dof = self.metric.n_dof();
        let mut flat = Vec::with_capacity(k * n_dof);
        for row in &basis {
            flat.extend_from_slice(row);
        }
        let np_arr = numpy::ndarray::Array2::from_shape_vec((k, n_dof), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyArray2::from_owned_array(py, np_arr).unbind())
    }

    /// Exact intrinsic directional Ricci curvature along horizontal tangent vector `u_H`.
    fn ricci_curvature(
        &self,
        py: Python<'_>,
        u: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Py<PyDict>> {
        let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
        let rep = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .ricci_curvature(self.plan.as_descriptor(), &sys, &u_vec)
            })
            .map_err(desc_err_to_py)?;

        let dict = PyDict::new(py);
        dict.set_item("ricci_uu", rep.ricci_uu)?;
        dict.set_item("tangent_metric_norm", rep.tangent_metric_norm)?;
        dict.set_item("normalized_ricci", rep.normalized_ricci)?;
        dict.set_item("mean_curvature_norm", rep.mean_curvature_norm)?;
        Ok(dict.unbind())
    }

    /// Exact intrinsic Riemannian scalar curvature `S(x)` via the Gauss equation.
    fn scalar_curvature(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let rep = py
            .allow_threads(|| {
                let sys = self.system.as_view()?;
                self.metric
                    .scalar_curvature(self.plan.as_descriptor(), &sys)
            })
            .map_err(desc_err_to_py)?;

        let dict = PyDict::new(py);
        dict.set_item("scalar_curvature", rep.scalar_curvature)?;
        dict.set_item("mean_curvature_norm", rep.mean_curvature_norm)?;
        dict.set_item("frobenius_ii_sq", rep.frobenius_ii_sq)?;
        dict.set_item("mean_sectional_curvature", rep.mean_sectional_curvature)?;
        dict.set_item("free_dim", rep.free_dim)?;
        Ok(dict.unbind())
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
    let frozen_coordinates = expand_frozen_mask(frozen_mask, n_dof)?;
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

/// Compute the symmetric weighted Gram matrix `J^T W J` using Ozaki Scheme II
/// certified modular arithmetic (`rgsafemath_core::ozaki2_gemm`).
///
/// Returns `(gram, abs_bound, moduli)` where `gram` and `abs_bound` have shape `(k, k)`.
#[pyfunction]
#[pyo3(signature = (jacobian, weights = None))]
fn certified_weighted_gram(
    py: Python<'_>,
    jacobian: PyReadonlyArray2<'_, f64>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>, usize)> {
    let jac = py_array2_to_core(jacobian);
    let d = jac.nrows();
    let wts = match weights {
        Some(w) => py_array1_to_core(w),
        None => Array1::from_elem(d, 1.0),
    };
    let cert = py
        .allow_threads(|| core_certified_weighted_gram(jac.view(), wts.view()))
        .map_err(desc_err_to_py)?;
    let k = cert.dim;
    let bound_vec = cert.abs_bound.unwrap_or_else(|| vec![0.0; k * k]);
    Ok((
        flat_square_to_py(py, k, cert.matrix)?,
        flat_square_to_py(py, k, bound_vec)?,
        cert.moduli,
    ))
}

/// Return `True` when `rgdesc-core` was compiled with the LLVM Enzyme `autodiff` feature.
#[pyfunction]
fn is_enzyme_enabled() -> bool {
    rgdesc_core::enzyme::is_enzyme_enabled()
}

/// Arrays of `common_neighbors` in the order of the fields of `rgdesc.CommonNeighbors`.
type BondArrays = (
    Py<PyArray1<u32>>,
    Py<PyArray1<f64>>,
    Py<PyArray1<isize>>,
    Py<PyArray1<isize>>,
    Py<PyArray2<i32>>,
    Py<PyArray2<i32>>,
);

/// Arrays of `polyhedral_template_matching` in the order of the fields of
/// `rgdesc.TemplateMatches`.
type TemplateArrays = (
    Py<PyArray1<u32>>,
    Py<PyArray1<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<f64>>,
);

/// Classify every atom by the bonds around it, with a cutoff for each atom when none is given.
#[pyfunction]
#[pyo3(signature = (positions, cutoff = None, cell = None, pbc = None))]
fn common_neighbors(
    py: Python<'_>,
    positions: PyReadonlyArray2<'_, f64>,
    cutoff: Option<f64>,
    cell: Option<PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
) -> PyResult<BondArrays> {
    let owned = extract_system(positions, None, cell, pbc, None)?;
    let all = py
        .allow_threads(|| {
            let sys = owned.as_view()?;
            match cutoff {
                Some(cutoff) => structure::common_neighbor_analysis(&sys, cutoff),
                None => structure::adaptive_common_neighbor_analysis(&sys),
            }
        })
        .map_err(desc_err_to_py)?;
    let n_bonds = all.neighbors.len();
    // Bytes would wrap around when a caller combines the numbers of a signature.
    let signatures = all.signatures.as_flattened().iter().copied();
    Ok((
        PyArray1::from_iter(py, all.classes.iter().map(|&c| c as u32)).unbind(),
        PyArray1::from_vec(py, all.cutoffs).unbind(),
        indices_to_py(py, all.offsets),
        indices_to_py(py, all.neighbors),
        PyArray1::from_iter(py, all.shifts.into_iter().flatten())
            .reshape([n_bonds, 3])?
            .unbind(),
        PyArray1::from_iter(py, signatures.map(i32::from))
            .reshape([n_bonds, 3])?
            .unbind(),
    ))
}

/// Compare the neighbours of every atom with ideal structures.
#[pyfunction]
#[pyo3(signature = (positions, rmsd_max, cell = None, pbc = None))]
fn polyhedral_template_matching(
    py: Python<'_>,
    positions: PyReadonlyArray2<'_, f64>,
    rmsd_max: f64,
    cell: Option<PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
) -> PyResult<TemplateArrays> {
    let owned = extract_system(positions, None, cell, pbc, None)?;
    let matched = py
        .allow_threads(|| structure::polyhedral_template_matching(&owned.as_view()?, rmsd_max))
        .map_err(desc_err_to_py)?;
    let atoms = || matched.iter();
    Ok((
        PyArray1::from_iter(py, atoms().map(|m| m.class as u32)).unbind(),
        PyArray1::from_iter(py, atoms().map(|m| m.rmsd)).unbind(),
        PyArray1::from_iter(py, atoms().flat_map(|m| m.quaternion))
            .reshape([matched.len(), 4])?
            .unbind(),
        PyArray1::from_iter(py, atoms().map(|m| m.nearest_distance)).unbind(),
    ))
}

/// Count the rings of three, four and five atoms: `(counts, atoms)`.
#[pyfunction]
#[pyo3(signature = (positions, cutoff, cell = None, pbc = None))]
fn ring_census(
    py: Python<'_>,
    positions: PyReadonlyArray2<'_, f64>,
    cutoff: f64,
    cell: Option<PyReadonlyArray2<'_, f64>>,
    pbc: Option<[bool; 3]>,
) -> PyResult<(Py<PyArray1<isize>>, Py<PyArray2<isize>>)> {
    let owned = extract_system(positions, None, cell, pbc, None)?;
    let census = py
        .allow_threads(|| structure::ring_census(&owned.as_view()?, cutoff))
        .map_err(desc_err_to_py)?;
    let n_atoms = census.atoms.len();
    let atoms = census.atoms.into_iter().flatten();
    Ok((
        indices_to_py(py, census.counts.to_vec()),
        PyArray1::from_iter(py, atoms.map(|k| k as isize))
            .reshape([n_atoms, 3])?
            .unbind(),
    ))
}

#[pymodule]
fn _rgdesc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlan>()?;
    m.add_class::<PyPullbackMetric>()?;
    m.add_function(wrap_pyfunction!(pullback, m)?)?;
    m.add_function(wrap_pyfunction!(certified_weighted_gram, m)?)?;
    m.add_function(wrap_pyfunction!(active_atoms, m)?)?;
    m.add_function(wrap_pyfunction!(fast_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(is_enzyme_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(common_neighbors, m)?)?;
    m.add_function(wrap_pyfunction!(polyhedral_template_matching, m)?)?;
    m.add_function(wrap_pyfunction!(ring_census, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_fit, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_apply, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_rmsd, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_fit_batch, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_rmsd_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_assign, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_identical, m)?)?;
    m.add_function(wrap_pyfunction!(align::align_match, m)?)?;
    Ok(())
}
