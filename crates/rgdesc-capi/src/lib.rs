//! Stable C99/C11 ABI for `rgdesc` differentiable atomistic structural descriptors.
//!
//! All `extern "C"` entry points match `include/rgdesc.h` byte-for-byte, validate
//! ABI version headers and pointer contracts, catch Rust panics across the FFI
//! boundary, and expose thread-local diagnostic messages via [`rgdesc_last_error`].

#![allow(non_camel_case_types, clippy::not_unsafe_ptr_arg_deref)]

use dlpk::sys::{DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLTensor};
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut2};
use rgdesc_conf::{
    ConfError, DescriptorFamily, ResolvedDescriptorConf, build_descriptor, from_capnp_bytes,
    to_capnp_bytes,
};
use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, AutoScaleParams, CellSpec, CutoffSmoothing, DescError,
    Descriptor, InverseDistanceConfig, InverseDistanceDescriptor, MorsePairConfig,
    MorsePairDescriptor, Normalization, PairAngularChiralConfig, PairAngularChiralDescriptor,
    PullbackConfig, PullbackConstraints, PullbackMetric, RadialBasisKind, SoapConfig,
    SoapDescriptor, SteinhardtConfig, SteinhardtDescriptor, SystemView, oas_sample_count,
    regularized_pullback, select_active_atoms,
};
use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CString, c_char, c_int, c_void};
use std::panic::AssertUnwindSafe;

mod align;
mod owned;
mod sparse;
mod structure;

pub use align::{
    rgdesc_align_apply, rgdesc_align_assign, rgdesc_align_fit, rgdesc_align_fit_batch,
    rgdesc_align_identical, rgdesc_align_match, rgdesc_align_rmsd, rgdesc_align_rmsd_matrix,
};
pub use sparse::{rgdesc_eval_sparse, rgdesc_sparse_free, rgdesc_sparse_t};
pub use structure::{
    RGDESC_STRUCTURE_BCC, RGDESC_STRUCTURE_FCC, RGDESC_STRUCTURE_HCP, RGDESC_STRUCTURE_ICOSAHEDRAL,
    RGDESC_STRUCTURE_OTHER, RGDESC_STRUCTURE_SIMPLE_CUBIC, rgdesc_cna_free, rgdesc_cna_t,
    rgdesc_structure_adaptive_cna, rgdesc_structure_cna, rgdesc_structure_ptm,
    rgdesc_structure_rings,
};

/// Major ABI version matching `RGDESC_ABI_MAJOR` in `include/rgdesc_version.h`.
pub const RGDESC_ABI_MAJOR: u32 = 1;
/// Minor ABI version matching `RGDESC_ABI_MINOR` in `include/rgdesc_version.h`.
pub const RGDESC_ABI_MINOR: u32 = 4;

pub const RGDESC_CELL_FREE: u32 = 0;
pub const RGDESC_CELL_ORTHO: u32 = 1;
pub const RGDESC_CELL_TRICLINIC: u32 = 2;

pub const RGDESC_SMOOTHING_SHIFTED_COSINE: u32 = 0;
pub const RGDESC_SMOOTHING_POLYNOMIAL_C2: u32 = 1;
pub const RGDESC_SMOOTHING_NONE: u32 = 2;

pub const RGDESC_RADIAL_GTO: u32 = 0;
pub const RGDESC_RADIAL_CHEBYSHEV: u32 = 1;
pub const RGDESC_RADIAL_SPHERICAL_BESSEL: u32 = 2;

pub const RGDESC_AGG_PER_ATOM: u32 = 0;
pub const RGDESC_AGG_SYSTEM_MEAN: u32 = 1;
pub const RGDESC_AGG_SYSTEM_SUM: u32 = 2;
pub const RGDESC_AGG_SPECIES_MEAN: u32 = 3;
pub const RGDESC_AGG_SPECIES_LEFTOVER: u32 = 4;

pub const RGDESC_NORM_NONE: u32 = 0;
pub const RGDESC_NORM_L2_UNIT: u32 = 1;
pub const RGDESC_NORM_CONTRACTIVE_L2: u32 = 2;

/// Wire ABI version header carried by every config and system struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct rgdesc_version_t {
    pub major: u32,
    pub minor: u32,
}

/// Status codes returned by all `rgdesc` C ABI functions.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum rgdesc_status_t {
    RGDESC_OK = 0,
    RGDESC_ERR_NULL = -1,
    RGDESC_ERR_INVALID_CONFIG = -2,
    RGDESC_ERR_INVALID_GEOMETRY = -3,
    RGDESC_ERR_DIM_MISMATCH = -4,
    RGDESC_ERR_ABI_MISMATCH = -5,
    RGDESC_ERR_SOLVER = -6,
    RGDESC_ERR_PANIC = -7,
}

/// C-compatible borrowed atomic system view matching `rgdesc_system_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_system_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub n_atoms: usize,
    pub positions: *const f64,
    pub atomic_numbers: *const u32,
    pub moving_mask: *const u8,
    pub cell_kind: u32,
    pub cell: [f64; 9],
    pub periodic: [u8; 3],
}

/// C-compatible SOAP configuration matching `rgdesc_soap_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_soap_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub cutoff: f64,
    pub smoothing_kind: u32,
    pub radial_basis: u32,
    pub smoothing_width: f64,
    pub gaussian_width: f64,
    pub max_radial: u32,
    pub max_angular: u32,
    pub include_l0: u8,
    pub off_diagonal_sqrt2: u8,
    pub auto_scale_enabled: u8,
    pub _pad0: [u8; 5],
    pub center_atom_weight: f64,
    pub auto_cutoff_factor: f64,
    pub auto_gaussian_factor: f64,
    pub auto_smoothing_factor: f64,
    pub aggregation: u32,
    pub normalization: u32,
    pub species_vocab: *const u32,
    pub n_species: usize,
}

/// C-compatible ACE (\nu=3) configuration matching `rgdesc_ace_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_ace_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub cutoff: f64,
    pub smoothing_kind: u32,
    pub radial_basis: u32,
    pub smoothing_width: f64,
    pub gaussian_width: f64,
    pub max_radial: u32,
    pub max_angular: u32,
    pub aggregation: u32,
    pub normalization: u32,
    pub species_vocab: *const u32,
    pub n_species: usize,
}

/// C-compatible pair (inverse-distance and Morse) configuration matching `rgdesc_pair_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_pair_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub eps: f64,
    pub alpha: f64,
    pub beta: f64,
    pub r_eq: f64,
    pub include_moving_frozen: u8,
    pub _pad0: [u8; 7],
}

/// C-compatible pair, angular and chiral configuration matching
/// `rgdesc_pair_angular_chiral_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_pair_angular_chiral_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub cutoff: f64,
    pub smoothing_kind: u32,
    pub n_radial_bins: u32,
    pub smoothing_width: f64,
    pub n_angular_bins: u32,
    pub include_chiral: u8,
    pub _pad0: [u8; 3],
}

/// C-compatible Steinhardt configuration matching `rgdesc_steinhardt_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_steinhardt_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub cutoff: f64,
    pub smoothing_kind: u32,
    pub aggregation: u32,
    pub smoothing_width: f64,
    pub norm_eps: f64,
    pub normalization: u32,
    pub averaged_qbar: u8,
    pub _pad0: [u8; 3],
    pub l_values: *const u32,
    pub n_l_values: usize,
}

/// C-compatible constrained Tikhonov pullback configuration matching `rgdesc_pullback_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct rgdesc_pullback_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub damping: f64,
    pub trust_radius: f64,
    pub length_scale: f64,
}

/// C-compatible `struct DLManagedTensor` matching `include/dlpack/dlpack.h` and built on `dlpk::sys::DLTensor`.
#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// Opaque precomputed descriptor plan handle.
pub struct rgdesc_plan_t {
    inner: Box<dyn Descriptor>,
}

/// Opaque pre-factored constrained Riemannian pullback metric handle.
pub struct rgdesc_pullback_metric_t {
    inner: PullbackMetric,
}

type FfiResult<T> = Result<T, (rgdesc_status_t, String)>;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(msg: &str) {
    let sanitized = msg.replace('\0', " ");
    let cstr = CString::new(sanitized).unwrap_or_default();
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cstr;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::default();
    });
}

fn panic_payload_to_string(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn ffi_guard<F>(f: F) -> rgdesc_status_t
where
    F: FnOnce() -> FfiResult<()>,
{
    clear_last_error();
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => rgdesc_status_t::RGDESC_OK,
        Ok(Err((code, msg))) => {
            set_last_error(&msg);
            code
        }
        Err(payload) => {
            let msg = panic_payload_to_string(payload);
            set_last_error(&format!("panic across FFI boundary: {msg}"));
            rgdesc_status_t::RGDESC_ERR_PANIC
        }
    }
}

fn map_core_error(err: DescError) -> (rgdesc_status_t, String) {
    let msg = err.to_string();
    let code = match err {
        DescError::InvalidConfig(_) | DescError::Unsupported(_) => {
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG
        }
        DescError::InvalidGeometry(_) => rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
        DescError::DimensionMismatch { .. } => rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
        DescError::LinearAlgebra(_) => rgdesc_status_t::RGDESC_ERR_SOLVER,
    };
    (code, msg)
}

fn map_conf_error(err: ConfError) -> (rgdesc_status_t, String) {
    match err {
        ConfError::Capnp(e) => (rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG, e.to_string()),
        ConfError::NotInSchema(e) => (rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG, e.to_string()),
        ConfError::Validation(msg) => (rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG, msg),
        ConfError::Core(e) => map_core_error(e),
    }
}

fn check_abi(version: rgdesc_version_t, flags: u64, struct_name: &str) -> FfiResult<()> {
    if version.major != RGDESC_ABI_MAJOR {
        return Err((
            rgdesc_status_t::RGDESC_ERR_ABI_MISMATCH,
            format!(
                "{struct_name}: ABI major version mismatch (expected {}, got {})",
                RGDESC_ABI_MAJOR, version.major
            ),
        ));
    }
    if flags != 0 {
        return Err((
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("{struct_name}: unsupported flags bitmask 0x{flags:x}"),
        ));
    }
    Ok(())
}

fn parse_smoothing(kind: u32, width: f64) -> FfiResult<CutoffSmoothing> {
    match kind {
        RGDESC_SMOOTHING_SHIFTED_COSINE => {
            if !width.is_finite() || width < 0.0 {
                return Err((
                    rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                    "smoothing_width must be finite and non-negative".into(),
                ));
            }
            Ok(CutoffSmoothing::ShiftedCosine { width })
        }
        RGDESC_SMOOTHING_POLYNOMIAL_C2 => {
            if !width.is_finite() || width < 0.0 {
                return Err((
                    rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                    "smoothing_width must be finite and non-negative".into(),
                ));
            }
            Ok(CutoffSmoothing::PolynomialC2 { width })
        }
        RGDESC_SMOOTHING_NONE => Ok(CutoffSmoothing::None),
        other => Err((
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("unknown smoothing_kind {other}"),
        )),
    }
}

fn parse_radial_basis(kind: u32) -> FfiResult<RadialBasisKind> {
    match kind {
        RGDESC_RADIAL_GTO => Ok(RadialBasisKind::Gto),
        RGDESC_RADIAL_CHEBYSHEV => Ok(RadialBasisKind::Chebyshev),
        RGDESC_RADIAL_SPHERICAL_BESSEL => Ok(RadialBasisKind::SphericalBessel),
        other => Err((
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("unknown radial_basis {other}"),
        )),
    }
}

fn parse_aggregation(kind: u32) -> FfiResult<Aggregation> {
    match kind {
        RGDESC_AGG_PER_ATOM => Ok(Aggregation::PerAtom),
        RGDESC_AGG_SYSTEM_MEAN => Ok(Aggregation::SystemMean),
        RGDESC_AGG_SYSTEM_SUM => Ok(Aggregation::SystemSum),
        RGDESC_AGG_SPECIES_MEAN => Ok(Aggregation::SpeciesMean),
        RGDESC_AGG_SPECIES_LEFTOVER => Ok(Aggregation::SpeciesLeftover),
        other => Err((
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("unknown aggregation {other}"),
        )),
    }
}

fn parse_normalization(kind: u32) -> FfiResult<Normalization> {
    match kind {
        RGDESC_NORM_NONE => Ok(Normalization::None),
        RGDESC_NORM_L2_UNIT => Ok(Normalization::L2Unit),
        RGDESC_NORM_CONTRACTIVE_L2 => Ok(Normalization::ContractiveL2),
        other => Err((
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("unknown normalization {other}"),
        )),
    }
}

fn read_species_vocab(ptr: *const u32, len: usize) -> FfiResult<Vec<u32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err((
            rgdesc_status_t::RGDESC_ERR_NULL,
            "species_vocab is NULL with n_species > 0".into(),
        ));
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
}

struct OwnedSystemBuffers {
    positions: Vec<[f64; 3]>,
    species: Option<Vec<u32>>,
    moving_mask: Option<Vec<bool>>,
    cell: CellSpec,
}

impl OwnedSystemBuffers {
    fn from_raw(sys_ptr: *const rgdesc_system_t) -> FfiResult<Self> {
        if sys_ptr.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "sys is NULL".into()));
        }
        let sys = unsafe { &*sys_ptr };
        check_abi(sys.version, sys.flags, "rgdesc_system_t")?;

        let n = sys.n_atoms;
        let positions = if n == 0 {
            Vec::new()
        } else {
            if sys.positions.is_null() {
                return Err((
                    rgdesc_status_t::RGDESC_ERR_NULL,
                    "sys.positions is NULL with n_atoms > 0".into(),
                ));
            }
            let total = n.checked_mul(3).ok_or_else(|| {
                (
                    rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
                    "n_atoms * 3 overflows usize".into(),
                )
            })?;
            let flat = unsafe { std::slice::from_raw_parts(sys.positions, total) };
            let mut pos = Vec::with_capacity(n);
            for i in 0..n {
                let x = flat[3 * i];
                let y = flat[3 * i + 1];
                let z = flat[3 * i + 2];
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
                        format!("non-finite atomic position at atom {i}"),
                    ));
                }
                pos.push([x, y, z]);
            }
            pos
        };

        let species = if sys.atomic_numbers.is_null() {
            None
        } else if n == 0 {
            Some(Vec::new())
        } else {
            Some(unsafe { std::slice::from_raw_parts(sys.atomic_numbers, n) }.to_vec())
        };

        let moving_mask = if sys.moving_mask.is_null() {
            None
        } else if n == 0 {
            Some(Vec::new())
        } else {
            let raw = unsafe { std::slice::from_raw_parts(sys.moving_mask, n) };
            Some(raw.iter().map(|&b| b != 0).collect())
        };

        let periodic = [
            sys.periodic[0] != 0,
            sys.periodic[1] != 0,
            sys.periodic[2] != 0,
        ];
        let cell = match sys.cell_kind {
            RGDESC_CELL_FREE => CellSpec::Free,
            RGDESC_CELL_ORTHO => {
                let c = sys.cell;
                let lengths = if c[4] == 0.0 && c[8] == 0.0 && c[1] > 0.0 && c[2] > 0.0 {
                    [c[0], c[1], c[2]]
                } else {
                    [c[0], c[4], c[8]]
                };
                if lengths.iter().any(|&l| !l.is_finite() || l <= 0.0) {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
                        "orthorhombic cell lengths must be finite and positive".into(),
                    ));
                }
                CellSpec::Orthorhombic { lengths, periodic }
            }
            RGDESC_CELL_TRICLINIC => {
                let c = sys.cell;
                if c.iter().any(|v| !v.is_finite()) {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
                        "triclinic cell matrix contains non-finite values".into(),
                    ));
                }
                let vectors = [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]];
                CellSpec::Triclinic { vectors, periodic }
            }
            other => {
                return Err((
                    rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
                    format!("unknown cell_kind {other}"),
                ));
            }
        };

        Ok(Self {
            positions,
            species,
            moving_mask,
            cell,
        })
    }

    fn as_view(&self) -> FfiResult<SystemView<'_>> {
        SystemView::new(
            &self.positions,
            self.species.as_deref(),
            self.cell,
            self.moving_mask.as_deref(),
        )
        .map_err(map_core_error)
    }
}

fn plan_from_resolved_conf(cfg: ResolvedDescriptorConf) -> FfiResult<Box<dyn Descriptor>> {
    build_descriptor(&cfg).map_err(map_conf_error)
}

fn store_plan(out_plan: *mut *mut rgdesc_plan_t, inner: Box<dyn Descriptor>) -> FfiResult<()> {
    let boxed = Box::new(rgdesc_plan_t { inner });
    unsafe {
        *out_plan = Box::into_raw(boxed);
    }
    Ok(())
}

/// Store null in the output handle `out`, so that it is null after an error.
fn prepare_out<T>(out: *mut *mut T, name: &str) -> FfiResult<()> {
    if out.is_null() {
        return Err((rgdesc_status_t::RGDESC_ERR_NULL, format!("{name} is NULL")));
    }
    unsafe {
        *out = std::ptr::null_mut();
    }
    Ok(())
}

fn borrow_plan<'a>(plan: *const rgdesc_plan_t) -> FfiResult<&'a rgdesc_plan_t> {
    if plan.is_null() {
        return Err((rgdesc_status_t::RGDESC_ERR_NULL, "plan is NULL".into()));
    }
    Ok(unsafe { &*plan })
}

fn borrow_metric<'a>(
    metric: *const rgdesc_pullback_metric_t,
) -> FfiResult<&'a rgdesc_pullback_metric_t> {
    if metric.is_null() {
        return Err((rgdesc_status_t::RGDESC_ERR_NULL, "metric is NULL".into()));
    }
    Ok(unsafe { &*metric })
}

fn read_f64_slice<'a>(ptr: *const f64, len: usize, name: &str) -> FfiResult<&'a [f64]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err((rgdesc_status_t::RGDESC_ERR_NULL, format!("{name} is NULL")));
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn read_f64_slice_mut<'a>(ptr: *mut f64, len: usize, name: &str) -> FfiResult<&'a mut [f64]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err((rgdesc_status_t::RGDESC_ERR_NULL, format!("{name} is NULL")));
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

struct OwnedDlpackContext {
    data: Vec<f64>,
    shape: [i64; 1],
    strides: [i64; 1],
}

unsafe extern "C" fn owned_dlpack_deleter(ptr: *mut DLManagedTensor) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() {
            return;
        }
        let ctx = unsafe { (*ptr).manager_ctx.cast::<OwnedDlpackContext>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(ctx) });
        }
        drop(unsafe { Box::from_raw(ptr) });
    }));
}

fn create_owned_dlpack_1d(values: Vec<f64>) -> *mut DLManagedTensor {
    let len = values.len();
    let ctx_ptr = Box::into_raw(Box::new(OwnedDlpackContext {
        data: values,
        shape: [len as i64],
        strides: [1],
    }));
    let (data_ptr, shape_ptr, strides_ptr) = unsafe {
        let ctx = &mut *ctx_ptr;
        let data_ptr = if len == 0 {
            std::ptr::null_mut()
        } else {
            ctx.data.as_mut_ptr().cast::<c_void>()
        };
        (data_ptr, ctx.shape.as_mut_ptr(), ctx.strides.as_mut_ptr())
    };

    let dl_tensor = DLTensor {
        data: data_ptr,
        device: DLDevice {
            device_type: DLDeviceType::kDLCPU,
            device_id: 0,
        },
        ndim: 1,
        dtype: DLDataType {
            code: DLDataTypeCode::kDLFloat,
            bits: 64,
            lanes: 1,
        },
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset: 0,
    };

    let managed = Box::new(DLManagedTensor {
        dl_tensor,
        manager_ctx: ctx_ptr.cast::<c_void>(),
        deleter: Some(owned_dlpack_deleter),
    });
    Box::into_raw(managed)
}

/// Query the library's compiled ABI version.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_abi_version() -> rgdesc_version_t {
    rgdesc_version_t {
        major: RGDESC_ABI_MAJOR,
        minor: RGDESC_ABI_MINOR,
    }
}

/// Return the thread-local error message from the last `rgdesc_*` call.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Create a SOAP descriptor plan.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_create_soap(
    cfg: *const rgdesc_soap_config_t,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_soap_config_t")?;

        let smoothing = parse_smoothing(c.smoothing_kind, c.smoothing_width)?;
        let radial_basis = parse_radial_basis(c.radial_basis)?;
        let aggregation = parse_aggregation(c.aggregation)?;
        let normalization = parse_normalization(c.normalization)?;
        let species_vocab = read_species_vocab(c.species_vocab, c.n_species)?;

        let auto_scale = if c.auto_scale_enabled != 0 {
            if !c.auto_cutoff_factor.is_finite()
                || c.auto_cutoff_factor <= 0.0
                || !c.auto_gaussian_factor.is_finite()
                || c.auto_gaussian_factor <= 0.0
                || !c.auto_smoothing_factor.is_finite()
                || c.auto_smoothing_factor < 0.0
            {
                return Err((
                    rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                    "auto_scale factors must be finite and positive".into(),
                ));
            }
            Some(AutoScaleParams {
                cutoff_factor: c.auto_cutoff_factor,
                gaussian_factor: c.auto_gaussian_factor,
                smoothing_factor: c.auto_smoothing_factor,
            })
        } else {
            None
        };

        let soap_cfg = SoapConfig {
            cutoff: c.cutoff,
            smoothing,
            gaussian_width: c.gaussian_width,
            max_radial: c.max_radial as usize,
            max_angular: c.max_angular as usize,
            radial_basis,
            include_l0: c.include_l0 != 0,
            center_atom_weight: c.center_atom_weight,
            species_vocab,
            off_diagonal_sqrt2: c.off_diagonal_sqrt2 != 0,
            aggregation,
            normalization,
            auto_scale,
        };
        let desc = SoapDescriptor::new(soap_cfg).map_err(map_core_error)?;
        store_plan(out_plan, Box::new(desc))
    })
}

/// Create an ACE (\nu=3) descriptor plan.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_create_ace(
    cfg: *const rgdesc_ace_config_t,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_ace_config_t")?;

        let smoothing = parse_smoothing(c.smoothing_kind, c.smoothing_width)?;
        let radial_basis = parse_radial_basis(c.radial_basis)?;
        let aggregation = parse_aggregation(c.aggregation)?;
        let normalization = parse_normalization(c.normalization)?;
        let species_vocab = read_species_vocab(c.species_vocab, c.n_species)?;

        let ace_cfg = AceConfig {
            cutoff: c.cutoff,
            smoothing,
            gaussian_width: c.gaussian_width,
            max_radial: c.max_radial as usize,
            max_angular: c.max_angular as usize,
            radial_basis,
            species_vocab,
            aggregation,
            normalization,
        };
        let desc = AceDescriptor::new(ace_cfg).map_err(map_core_error)?;
        store_plan(out_plan, Box::new(desc))
    })
}

/// Create an inverse interatomic distance descriptor plan.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_create_invdist(
    cfg: *const rgdesc_pair_config_t,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_pair_config_t")?;
        if !c.eps.is_finite() || c.eps < 0.0 {
            return Err((
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "invdist eps must be finite and non-negative".into(),
            ));
        }

        let inv_cfg = InverseDistanceConfig {
            eps: c.eps,
            include_moving_frozen: c.include_moving_frozen != 0,
        };
        let desc = InverseDistanceDescriptor::new(inv_cfg);
        store_plan(out_plan, Box::new(desc))
    })
}

/// Create a Morse pair coordinate descriptor plan.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_create_morse(
    cfg: *const rgdesc_pair_config_t,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_pair_config_t")?;
        if !c.alpha.is_finite() || !c.beta.is_finite() {
            return Err((
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "morse alpha and beta must be finite".into(),
            ));
        }

        let morse_cfg = MorsePairConfig {
            alpha: c.alpha,
            beta: c.beta,
            r_eq: c.r_eq,
        };
        let desc = MorsePairDescriptor::new(morse_cfg).map_err(map_core_error)?;
        store_plan(out_plan, Box::new(desc))
    })
}

/// Create a plan for pair, angular and chiral features averaged over the atoms.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_create_pair_angular_chiral(
    cfg: *const rgdesc_pair_angular_chiral_config_t,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_pair_angular_chiral_config_t")?;

        let desc = PairAngularChiralDescriptor::new(PairAngularChiralConfig {
            cutoff: c.cutoff,
            smoothing: parse_smoothing(c.smoothing_kind, c.smoothing_width)?,
            n_radial_bins: c.n_radial_bins as usize,
            n_angular_bins: c.n_angular_bins as usize,
            include_chiral: c.include_chiral != 0,
        })
        .map_err(map_core_error)?;
        store_plan(out_plan, Box::new(desc))
    })
}

/// Create a smooth Steinhardt bond-orientational order parameter descriptor plan.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_create_steinhardt(
    cfg: *const rgdesc_steinhardt_config_t,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_steinhardt_config_t")?;

        if c.n_l_values == 0 {
            return Err((
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "Steinhardt n_l_values must be >= 1".into(),
            ));
        }
        if c.l_values.is_null() {
            return Err((
                rgdesc_status_t::RGDESC_ERR_NULL,
                "Steinhardt l_values is NULL".into(),
            ));
        }
        if !c.norm_eps.is_finite() || c.norm_eps < 0.0 {
            return Err((
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "Steinhardt norm_eps must be finite and non-negative".into(),
            ));
        }

        let smoothing = parse_smoothing(c.smoothing_kind, c.smoothing_width)?;
        let aggregation = parse_aggregation(c.aggregation)?;
        let normalization = parse_normalization(c.normalization)?;
        let l_slice = unsafe { std::slice::from_raw_parts(c.l_values, c.n_l_values) };
        let l_values: Vec<usize> = l_slice.iter().map(|&l| l as usize).collect();

        let st_cfg = SteinhardtConfig {
            cutoff: c.cutoff,
            smoothing,
            l_values,
            averaged_qbar: c.averaged_qbar != 0,
            norm_eps: c.norm_eps,
            aggregation,
            normalization,
        };
        let desc = SteinhardtDescriptor::new(st_cfg).map_err(map_core_error)?;
        store_plan(out_plan, Box::new(desc))
    })
}

/// Create a descriptor plan from a framed binary Cap'n Proto `RgDescConfig` message.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_from_capnp(
    capnp_bytes: *const u8,
    capnp_len: usize,
    out_plan: *mut *mut rgdesc_plan_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_plan, "out_plan")?;
        if capnp_bytes.is_null() || capnp_len == 0 {
            return Err((
                rgdesc_status_t::RGDESC_ERR_NULL,
                "capnp_bytes is NULL or empty".into(),
            ));
        }
        let bytes = unsafe { std::slice::from_raw_parts(capnp_bytes, capnp_len) };
        let conf = from_capnp_bytes(bytes).map_err(map_conf_error)?;
        let inner = plan_from_resolved_conf(conf)?;
        store_plan(out_plan, inner)
    })
}

/// Encode a `rgdesc_soap_config_t` into a framed binary Cap'n Proto `RgDescConfig` message.
///
/// Pass `out_bytes == NULL` to query the required byte length in `*out_len`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_soap_config_to_capnp(
    cfg: *const rgdesc_soap_config_t,
    out_bytes: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if cfg.is_null() || out_len.is_null() {
            return Err((
                rgdesc_status_t::RGDESC_ERR_NULL,
                "cfg or out_len is NULL".into(),
            ));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_soap_config_t")?;
        let smoothing = parse_smoothing(c.smoothing_kind, c.smoothing_width)?;
        let radial_basis = parse_radial_basis(c.radial_basis)?;
        let aggregation = parse_aggregation(c.aggregation)?;
        let normalization = parse_normalization(c.normalization)?;
        let species_vocab = read_species_vocab(c.species_vocab, c.n_species)?;
        let auto_scale = if c.auto_scale_enabled != 0 {
            Some(AutoScaleParams {
                cutoff_factor: c.auto_cutoff_factor,
                gaussian_factor: c.auto_gaussian_factor,
                smoothing_factor: c.auto_smoothing_factor,
            })
        } else {
            None
        };
        let conf = ResolvedDescriptorConf {
            family: DescriptorFamily::Soap,
            soap: SoapConfig {
                cutoff: c.cutoff,
                smoothing,
                radial_basis,
                gaussian_width: c.gaussian_width,
                max_radial: c.max_radial as usize,
                max_angular: c.max_angular as usize,
                include_l0: c.include_l0 != 0,
                off_diagonal_sqrt2: c.off_diagonal_sqrt2 != 0,
                center_atom_weight: c.center_atom_weight,
                species_vocab,
                auto_scale,
                aggregation,
                normalization,
            },
            ..Default::default()
        };
        let encoded = to_capnp_bytes(&conf).map_err(map_conf_error)?;
        unsafe {
            *out_len = encoded.len();
        }
        if out_bytes.is_null() {
            return Ok(());
        }
        if out_cap < encoded.len() {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("out_cap ({out_cap}) < encoded length ({})", encoded.len()),
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(encoded.as_ptr(), out_bytes, encoded.len());
        }
        Ok(())
    })
}

/// Destroy a descriptor plan (`NULL` is a safe no-op).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_destroy(plan: *mut rgdesc_plan_t) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !plan.is_null() {
            drop(unsafe { Box::from_raw(plan) });
        }
    }));
}

/// Query the output descriptor dimension `D` for `sys`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_dim(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    out_dim: *mut usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out_dim.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_dim is NULL".into()));
        }
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let dim = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        unsafe {
            *out_dim = dim;
        }
        Ok(())
    })
}

/// Write the 64-character lowercase SHA-256 hex digest (plus NUL terminator) into `out_hex`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_plan_digest_hex(
    plan: *const rgdesc_plan_t,
    out_hex: *mut c_char,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out_hex.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_hex is NULL".into()));
        }
        let p = borrow_plan(plan)?;
        let hex = p.inner.schema().digest().to_hex();
        let bytes = hex.as_bytes();
        let dst = unsafe { std::slice::from_raw_parts_mut(out_hex.cast::<u8>(), 65) };
        let copy_len = bytes.len().min(64);
        dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
        dst[copy_len] = 0;
        Ok(())
    })
}

/// Evaluate the descriptor vector into `out_desc[0..desc_len]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_eval(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    out_desc: *mut f64,
    desc_len: usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        if desc_len != d {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("desc_len mismatch: expected {d}, got {desc_len}"),
            ));
        }
        let out_slice = if d == 0 {
            &mut []
        } else {
            if out_desc.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_desc is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_desc, d) }
        };
        p.inner.eval(&view, out_slice).map_err(map_core_error)
    })
}

/// Evaluate the descriptor vector and dense row-major Jacobian `[D, 3 * n_moving]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_eval_jacobian(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    out_desc: *mut f64,
    desc_len: usize,
    out_jac: *mut f64,
    jac_len: usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        let n_dof = view.n_moving().checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "3 * n_moving overflows usize".into(),
            )
        })?;
        let jac_expected = d.checked_mul(n_dof).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "d * 3 * n_moving overflows usize".into(),
            )
        })?;

        if desc_len != d {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("desc_len mismatch: expected {d}, got {desc_len}"),
            ));
        }
        if jac_len != jac_expected {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("jac_len mismatch: expected {jac_expected}, got {jac_len}"),
            ));
        }

        let desc_slice = if d == 0 {
            &mut []
        } else {
            if out_desc.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_desc is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_desc, d) }
        };
        let jac_slice = if jac_expected == 0 {
            &mut []
        } else {
            if out_jac.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_jac is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_jac, jac_expected) }
        };

        let mut jac_view = ArrayViewMut2::from_shape((d, n_dof), jac_slice).map_err(|e| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("invalid Jacobian buffer shape: {e}"),
            )
        })?;

        p.inner
            .eval_with_jacobian(&view, desc_slice, &mut jac_view)
            .map_err(map_core_error)
    })
}

/// Evaluate the Jacobian-vector product `out_jvp = J * v_cart`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_jvp(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    v_cart: *const f64,
    v_len: usize,
    out_jvp: *mut f64,
    out_len: usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        let n_dof = view.n_moving().checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "3 * n_moving overflows usize".into(),
            )
        })?;

        if v_len != n_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("v_len mismatch: expected {n_dof}, got {v_len}"),
            ));
        }
        if out_len != d {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("out_len mismatch: expected {d}, got {out_len}"),
            ));
        }

        let v_slice = if n_dof == 0 {
            &[]
        } else {
            if v_cart.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "v_cart is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts(v_cart, n_dof) }
        };
        let out_slice = if d == 0 {
            &mut []
        } else {
            if out_jvp.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_jvp is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_jvp, d) }
        };

        p.inner
            .jvp(&view, v_slice, out_slice)
            .map_err(map_core_error)
    })
}

/// Evaluate the vector-Jacobian product `out_vjp = J^T * u_desc`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_vjp(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    u_desc: *const f64,
    u_len: usize,
    out_vjp: *mut f64,
    out_len: usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        let n_dof = view.n_moving().checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "3 * n_moving overflows usize".into(),
            )
        })?;

        if u_len != d {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("u_len mismatch: expected {d}, got {u_len}"),
            ));
        }
        if out_len != n_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("out_len mismatch: expected {n_dof}, got {out_len}"),
            ));
        }

        let u_slice = if d == 0 {
            &[]
        } else {
            if u_desc.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "u_desc is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts(u_desc, d) }
        };
        let out_slice = if n_dof == 0 {
            &mut []
        } else {
            if out_vjp.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_vjp is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_vjp, n_dof) }
        };

        p.inner
            .vjp(&view, u_slice, out_slice)
            .map_err(map_core_error)
    })
}

/// Solve the constrained weighted Tikhonov Jacobian pullback.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback(
    jacobian: *const f64,
    d: usize,
    n_dof: usize,
    desired: *const f64,
    weights: *const f64,
    frozen_mask: *const u8,
    remove_translation: u8,
    cfg: *const rgdesc_pullback_config_t,
    out_step: *mut f64,
    out_residual: *mut f64,
    out_clipped: *mut u8,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if cfg.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "cfg is NULL".into()));
        }
        let c = unsafe { &*cfg };
        check_abi(c.version, c.flags, "rgdesc_pullback_config_t")?;

        let jac_len = d.checked_mul(n_dof).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "d * n_dof overflows usize".into(),
            )
        })?;

        let jac_slice = if jac_len == 0 {
            &[]
        } else {
            if jacobian.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "jacobian is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts(jacobian, jac_len) }
        };

        let des_slice = if d == 0 {
            &[]
        } else {
            if desired.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "desired is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts(desired, d) }
        };

        let weights_owned: Vec<f64> = if d == 0 {
            Vec::new()
        } else if weights.is_null() {
            vec![1.0; d]
        } else {
            unsafe { std::slice::from_raw_parts(weights, d) }.to_vec()
        };

        let frozen_coordinates: Vec<bool> = if n_dof == 0 {
            Vec::new()
        } else if frozen_mask.is_null() {
            vec![false; n_dof]
        } else {
            unsafe { std::slice::from_raw_parts(frozen_mask, n_dof) }
                .iter()
                .map(|&b| b != 0)
                .collect()
        };

        let step_slice = if n_dof == 0 {
            &mut []
        } else {
            if out_step.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_step is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_step, n_dof) }
        };

        let jac_view = ArrayView2::from_shape((d, n_dof), jac_slice).map_err(|e| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("invalid pullback Jacobian shape: {e}"),
            )
        })?;
        let des_view = ArrayView1::from(des_slice);
        let w_view = ArrayView1::from(weights_owned.as_slice());

        let constraints = PullbackConstraints {
            frozen_coordinates,
            rigid_group_labels: Vec::new(),
            remove_translation: remove_translation != 0,
        };
        let pb_cfg = PullbackConfig {
            damping: c.damping,
            trust_radius: c.trust_radius,
            length_scale: c.length_scale,
        };

        let res = regularized_pullback(jac_view, des_view, w_view, None, &constraints, pb_cfg)
            .map_err(map_core_error)?;

        for (slot, value) in step_slice.iter_mut().zip(res.step.iter()) {
            *slot = *value;
        }
        if !out_residual.is_null() {
            unsafe {
                *out_residual = res.realized_weighted_residual;
            }
        }
        if !out_clipped.is_null() {
            unsafe {
                *out_clipped = u8::from(res.clipped);
            }
        }
        Ok(())
    })
}

/// Detect active atoms using Wilson-Hilferty cube-root split-MAD z-scores.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_active_atoms(
    per_atom_a: *const f64,
    per_atom_b: *const f64,
    n_atoms: usize,
    d_atom: usize,
    k_sigma: f64,
    out_mask: *mut u8,
    out_scores: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if !k_sigma.is_finite() {
            return Err((
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "k_sigma must be finite".into(),
            ));
        }
        let total = n_atoms.checked_mul(d_atom).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "n_atoms * d_atom overflows usize".into(),
            )
        })?;

        let mask_slice = if n_atoms == 0 {
            &mut []
        } else {
            if out_mask.is_null() {
                return Err((rgdesc_status_t::RGDESC_ERR_NULL, "out_mask is NULL".into()));
            }
            unsafe { std::slice::from_raw_parts_mut(out_mask, n_atoms) }
        };

        let scores_slice: Option<&mut [f64]> = if out_scores.is_null() || n_atoms == 0 {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts_mut(out_scores, n_atoms) })
        };

        if n_atoms == 0 || d_atom == 0 {
            mask_slice.fill(0);
            if let Some(scores) = scores_slice {
                scores.fill(0.0);
            }
            return Ok(());
        }

        if per_atom_a.is_null() {
            return Err((
                rgdesc_status_t::RGDESC_ERR_NULL,
                "per_atom_a is NULL".into(),
            ));
        }
        let slice_a = unsafe { std::slice::from_raw_parts(per_atom_a, total) };
        if slice_a.iter().any(|x| !x.is_finite()) {
            return Err((
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "per_atom_a contains non-finite values".into(),
            ));
        }

        let report = if per_atom_b.is_null() {
            let mat = ArrayView2::from_shape((n_atoms, d_atom), slice_a).map_err(|e| {
                (
                    rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                    format!("invalid per_atom shape: {e}"),
                )
            })?;
            select_active_atoms(mat, k_sigma).map_err(map_core_error)?
        } else {
            let slice_b = unsafe { std::slice::from_raw_parts(per_atom_b, total) };
            if slice_b.iter().any(|x| !x.is_finite()) {
                return Err((
                    rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                    "per_atom_b contains non-finite values".into(),
                ));
            }
            let diff: Vec<f64> = slice_a
                .iter()
                .zip(slice_b.iter())
                .map(|(&a, &b)| a - b)
                .collect();
            let mat = Array2::from_shape_vec((n_atoms, d_atom), diff).map_err(|e| {
                (
                    rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                    format!("invalid per_atom diff shape: {e}"),
                )
            })?;
            select_active_atoms(mat.view(), k_sigma).map_err(map_core_error)?
        };

        mask_slice.fill(0);
        for idx in report.active_indices {
            if idx < n_atoms {
                mask_slice[idx] = 1;
            }
        }
        if let Some(scores) = scores_slice {
            for (dst, &src) in scores.iter_mut().zip(report.robust_z.iter()) {
                *dst = src;
            }
        }
        Ok(())
    })
}

/// Evaluate the descriptor vector and export an owning 1-D CPU float64 `DLManagedTensor`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_eval_dlpack(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    out_tensor: *mut *mut DLManagedTensor,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_tensor, "out_tensor")?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let values = p.inner.compute(&view).map_err(map_core_error)?;
        let tensor = create_owned_dlpack_1d(values);
        unsafe {
            *out_tensor = tensor;
        }
        Ok(())
    })
}

/// Return 1 if `plan` implements exact analytic second-order derivatives, 0 otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_supports_second_order(plan: *const rgdesc_plan_t) -> c_int {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if plan.is_null() {
            return 0;
        }
        let p = unsafe { &*plan };
        c_int::from(p.inner.supports_second_order())
    }))
    .unwrap_or_default()
}

/// Evaluate the exact analytic second directional derivative `out = D^2 p(x)[u, v]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_directional_second_derivative(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    u: *const f64,
    v: *const f64,
    n_dof: usize,
    out: *mut f64,
    out_len: usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        let expected_dof = view.n_moving().checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "3 * n_moving overflows usize".into(),
            )
        })?;
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        if out_len != d {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("out_len mismatch: expected {d}, got {out_len}"),
            ));
        }
        let u_slice = read_f64_slice(u, n_dof, "u")?;
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let out_slice = read_f64_slice_mut(out, d, "out")?;

        p.inner
            .directional_second_derivative(&view, u_slice, v_slice, out_slice)
            .map_err(map_core_error)
    })
}

/// Evaluate the exact analytic weighted Hessian-vector product `out = (D_v J(x))^T w`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_weighted_hessian_vec(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    w: *const f64,
    w_len: usize,
    v: *const f64,
    n_dof: usize,
    out: *mut f64,
    out_len: usize,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
        let expected_dof = view.n_moving().checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "3 * n_moving overflows usize".into(),
            )
        })?;
        if w_len != d {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("w_len mismatch: expected {d}, got {w_len}"),
            ));
        }
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        if out_len != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("out_len mismatch: expected {expected_dof}, got {out_len}"),
            ));
        }
        let w_slice = read_f64_slice(w, d, "w")?;
        let v_slice = read_f64_slice(v, expected_dof, "v")?;
        let out_slice = read_f64_slice_mut(out, expected_dof, "out")?;

        p.inner
            .weighted_hessian_vec(&view, w_slice, v_slice, out_slice)
            .map_err(map_core_error)
    })
}

/// Pre-factor the constrained Riemannian pullback metric `G_lambda = J_Z^T W J_Z + lambda I_k`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_create(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    weights: *const f64,
    weights_len: usize,
    frozen_mask: *const u8,
    n_dof: usize,
    remove_translation: u8,
    damping: f64,
    status_out: *mut rgdesc_status_t,
) -> *mut rgdesc_pullback_metric_t {
    clear_last_error();
    let result = std::panic::catch_unwind(AssertUnwindSafe(
        || -> FfiResult<*mut rgdesc_pullback_metric_t> {
            let p = borrow_plan(plan)?;
            let bufs = OwnedSystemBuffers::from_raw(sys)?;
            let view = bufs.as_view()?;
            let d = p.inner.dim_for_system(&view).map_err(map_core_error)?;
            let expected_dof = view.n_moving().checked_mul(3).ok_or_else(|| {
                (
                    rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                    "3 * n_moving overflows usize".into(),
                )
            })?;

            let weights_owned: Vec<f64> = if weights.is_null() {
                if weights_len != 0 && weights_len != d {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                        format!(
                            "weights_len mismatch with NULL weights: expected 0 or {d}, got {weights_len}"
                        ),
                    ));
                }
                vec![1.0; d]
            } else {
                if weights_len != d {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                        format!("weights_len mismatch: expected {d}, got {weights_len}"),
                    ));
                }
                if d == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(weights, d) }.to_vec()
                }
            };

            let frozen_coordinates: Vec<bool> = if frozen_mask.is_null() {
                if n_dof != 0 && n_dof != expected_dof {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                        format!(
                            "n_dof mismatch with NULL frozen_mask: expected 0 or {expected_dof}, got {n_dof}"
                        ),
                    ));
                }
                vec![false; expected_dof]
            } else {
                if n_dof != expected_dof {
                    return Err((
                        rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                        format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
                    ));
                }
                if expected_dof == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(frozen_mask, expected_dof) }
                        .iter()
                        .map(|&b| b != 0)
                        .collect()
                }
            };

            let constraints = PullbackConstraints {
                frozen_coordinates,
                rigid_group_labels: Vec::new(),
                remove_translation: remove_translation != 0,
            };

            let metric = PullbackMetric::from_descriptor(
                p.inner.as_ref(),
                &view,
                ArrayView1::from(weights_owned.as_slice()),
                &constraints,
                damping,
            )
            .map_err(map_core_error)?;

            Ok(Box::into_raw(Box::new(rgdesc_pullback_metric_t {
                inner: metric,
            })))
        },
    ));

    match result {
        Ok(Ok(ptr)) => {
            if !status_out.is_null() {
                unsafe {
                    *status_out = rgdesc_status_t::RGDESC_OK;
                }
            }
            ptr
        }
        Ok(Err((code, msg))) => {
            set_last_error(&msg);
            if !status_out.is_null() {
                unsafe {
                    *status_out = code;
                }
            }
            std::ptr::null_mut()
        }
        Err(payload) => {
            let msg = panic_payload_to_string(payload);
            set_last_error(&format!("panic across FFI boundary: {msg}"));
            if !status_out.is_null() {
                unsafe {
                    *status_out = rgdesc_status_t::RGDESC_ERR_PANIC;
                }
            }
            std::ptr::null_mut()
        }
    }
}

/// Destroy a pullback metric handle (`NULL` is a safe no-op).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_free(metric: *mut rgdesc_pullback_metric_t) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !metric.is_null() {
            drop(unsafe { Box::from_raw(metric) });
        }
    }));
}

/// Return effective Tikhonov damping `lambda > 0` (`0.0` if `metric == NULL`).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_eff_damping(
    metric: *const rgdesc_pullback_metric_t,
) -> f64 {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if metric.is_null() {
            return 0.0;
        }
        unsafe { &*metric }.inner.eff_damping()
    }))
    .unwrap_or(0.0)
}

/// Return closed-form OAS shrinkage coefficient (`NaN` if explicit damping or `metric == NULL`).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_oas_rho(metric: *const rgdesc_pullback_metric_t) -> f64 {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if metric.is_null() {
            return f64::NAN;
        }
        unsafe { &*metric }.inner.oas_rho().unwrap_or(f64::NAN)
    }))
    .unwrap_or(f64::NAN)
}

/// Sample count for OAS shrinkage. `periodic != 0` keeps the active-row count.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_oas_sample_count(
    active_rows: usize,
    n_atoms: usize,
    n_frozen: usize,
    periodic: u8,
) -> usize {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        oas_sample_count(active_rows, n_atoms, n_frozen, periodic != 0)
    }))
    .unwrap_or(0)
}

/// Return unregularized weighted Gram trace `tr(J_Z^T W J_Z)` (`0.0` if `metric == NULL`).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_trace_gram(
    metric: *const rgdesc_pullback_metric_t,
) -> f64 {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if metric.is_null() {
            return 0.0;
        }
        unsafe { &*metric }.inner.trace_gram()
    }))
    .unwrap_or(0.0)
}

/// Return constrained horizontal subspace dimension `k = dim(H)` (`0` if `metric == NULL`).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_free_dim(
    metric: *const rgdesc_pullback_metric_t,
) -> usize {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if metric.is_null() {
            return 0;
        }
        unsafe { &*metric }.inner.free_dim()
    }))
    .unwrap_or(0)
}

/// Return ambient moving Cartesian DOF count `n_dof = 3 * n_moving` (`0` if `metric == NULL`).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_n_dof(metric: *const rgdesc_pullback_metric_t) -> usize {
    std::panic::catch_unwind(AssertUnwindSafe(|| {
        if metric.is_null() {
            return 0;
        }
        unsafe { &*metric }.inner.n_dof()
    }))
    .unwrap_or(0)
}

/// Compute exact pullback metric inner product `<u_H, v_H>_{G_lambda}`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_inner(
    metric: *const rgdesc_pullback_metric_t,
    u: *const f64,
    v: *const f64,
    n_dof: usize,
    inner_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        if inner_out.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "inner_out is NULL".into()));
        }
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let u_slice = read_f64_slice(u, n_dof, "u")?;
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let val = m
            .inner
            .metric_inner(u_slice, v_slice)
            .map_err(map_core_error)?;
        unsafe {
            *inner_out = val;
        }
        Ok(())
    })
}

/// Compute overflow-safe pullback metric norm `||v_H||_{G_lambda}`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_norm(
    metric: *const rgdesc_pullback_metric_t,
    v: *const f64,
    n_dof: usize,
    norm_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        if norm_out.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "norm_out is NULL".into()));
        }
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let val = m.inner.metric_norm(v_slice).map_err(map_core_error)?;
        unsafe {
            *norm_out = val;
        }
        Ok(())
    })
}

/// Compute constrained Riemannian gradient `g_R = Z G_lambda^{-1} Z^T euc_grad`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_riemannian_gradient(
    metric: *const rgdesc_pullback_metric_t,
    euc_grad: *const f64,
    n_dof: usize,
    rgrad_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let g_slice = read_f64_slice(euc_grad, n_dof, "euc_grad")?;
        let out_slice = read_f64_slice_mut(rgrad_out, n_dof, "rgrad_out")?;
        let rgrad = m
            .inner
            .riemannian_gradient(g_slice)
            .map_err(map_core_error)?;
        out_slice.copy_from_slice(&rgrad);
        Ok(())
    })
}

/// Compute exact Levi-Civita Christoffel contraction `gamma_out = Gamma(x)[u_H, v_H]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_christoffel(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    u: *const f64,
    v: *const f64,
    n_dof: usize,
    gamma_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let u_slice = read_f64_slice(u, n_dof, "u")?;
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let out_slice = read_f64_slice_mut(gamma_out, n_dof, "gamma_out")?;
        let gamma = m
            .inner
            .levi_civita_christoffel(p.inner.as_ref(), &view, u_slice, v_slice)
            .map_err(map_core_error)?;
        out_slice.copy_from_slice(&gamma);
        Ok(())
    })
}

/// Compute exact second-order geodesic retraction displacement `step_out = v_H - 0.5 * Gamma[v_H, v_H]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_geodesic_retract(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    v: *const f64,
    n_dof: usize,
    step_out: *mut f64,
    kappa_normal_out: *mut f64,
    accel_ratio_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let out_slice = read_f64_slice_mut(step_out, n_dof, "step_out")?;

        if kappa_normal_out.is_null() {
            let res = m
                .inner
                .geodesic_retraction(p.inner.as_ref(), &view, v_slice)
                .map_err(map_core_error)?;
            out_slice.copy_from_slice(&res.displacement);
            if !accel_ratio_out.is_null() {
                unsafe {
                    *accel_ratio_out = res.acceleration_ratio;
                }
            }
        } else {
            let nc = m
                .inner
                .normal_curvature(p.inner.as_ref(), &view, v_slice)
                .map_err(map_core_error)?;
            let v_h = m
                .inner
                .project_horizontal(v_slice)
                .map_err(map_core_error)?;
            for i in 0..n_dof {
                out_slice[i] = v_h[i] - 0.5 * nc.second_fundamental_form.christoffel[i];
            }
            unsafe {
                *kappa_normal_out = nc.kappa_normal;
            }
            if !accel_ratio_out.is_null() {
                unsafe {
                    *accel_ratio_out = nc.geodesic_acceleration_ratio;
                }
            }
        }
        Ok(())
    })
}

/// Compute exact first-order Levi-Civita parallel transport `out = w_H - Gamma(x)[v_H, w_H]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_parallel_transport(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    v: *const f64,
    w: *const f64,
    n_dof: usize,
    out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let w_slice = read_f64_slice(w, n_dof, "w")?;
        let out_slice = read_f64_slice_mut(out, n_dof, "out")?;
        let pt = m
            .inner
            .parallel_transport(p.inner.as_ref(), &view, v_slice, w_slice)
            .map_err(map_core_error)?;
        out_slice.copy_from_slice(&pt);
        Ok(())
    })
}

/// Compute exact matrix-free Riemannian Hessian-vector product `Hess_{G_lambda} E(x)[v_H]`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_riemannian_hvp(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    euc_grad: *const f64,
    euc_hvp: *const f64,
    v: *const f64,
    n_dof: usize,
    rhvp_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let g_slice = read_f64_slice(euc_grad, n_dof, "euc_grad")?;
        let h_slice = read_f64_slice(euc_hvp, n_dof, "euc_hvp")?;
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let out_slice = read_f64_slice_mut(rhvp_out, n_dof, "rhvp_out")?;
        let rhvp = m
            .inner
            .riemannian_hvp(p.inner.as_ref(), &view, g_slice, v_slice, h_slice)
            .map_err(map_core_error)?;
        out_slice.copy_from_slice(&rhvp);
        Ok(())
    })
}

/// Compute parameter-free directional normal curvature diagnostics along `v`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_normal_curvature(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    v: *const f64,
    n_dof: usize,
    kappa_normal_out: *mut f64,
    curvature_radius_out: *mut f64,
    accel_ratio_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let rep = m
            .inner
            .normal_curvature(p.inner.as_ref(), &view, v_slice)
            .map_err(map_core_error)?;
        if !kappa_normal_out.is_null() {
            unsafe {
                *kappa_normal_out = rep.kappa_normal;
            }
        }
        if !curvature_radius_out.is_null() {
            unsafe {
                *curvature_radius_out = rep.curvature_radius;
            }
        }
        if !accel_ratio_out.is_null() {
            unsafe {
                *accel_ratio_out = rep.geodesic_acceleration_ratio;
            }
        }
        Ok(())
    })
}

/// Compute exact intrinsic Riemannian sectional curvature `K(u, v)` of `span(u_H, v_H)`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_sectional_curvature(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    u: *const f64,
    v: *const f64,
    n_dof: usize,
    k_out: *mut f64,
    riemann_out: *mut f64,
    area_sq_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let u_slice = read_f64_slice(u, n_dof, "u")?;
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let rep = m
            .inner
            .sectional_curvature(p.inner.as_ref(), &view, u_slice, v_slice)
            .map_err(map_core_error)?;
        if !k_out.is_null() {
            unsafe {
                *k_out = rep.sectional_curvature;
            }
        }
        if !riemann_out.is_null() {
            unsafe {
                *riemann_out = rep.riemann_uvvu;
            }
        }
        if !area_sq_out.is_null() {
            unsafe {
                *area_sq_out = rep.area_sq;
            }
        }
        Ok(())
    })
}

/// Compute parameter-free curvature-adaptive second-order geodesic retraction.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_curvature_adaptive_retract(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    v: *const f64,
    n_dof: usize,
    step_out: *mut f64,
    step_scale_out: *mut f64,
    clipped_out: *mut u8,
    kappa_normal_out: *mut f64,
    curvature_radius_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        if n_dof > 0 && step_out.is_null() {
            return Err((rgdesc_status_t::RGDESC_ERR_NULL, "step_out is NULL".into()));
        }
        let v_slice = read_f64_slice(v, n_dof, "v")?;
        let res = m
            .inner
            .curvature_adaptive_geodesic_retraction(p.inner.as_ref(), &view, v_slice)
            .map_err(map_core_error)?;
        let out_slice = read_f64_slice_mut(step_out, n_dof, "step_out")?;
        out_slice.copy_from_slice(&res.retraction.displacement);
        if !step_scale_out.is_null() {
            unsafe {
                *step_scale_out = res.step_scale;
            }
        }
        if !clipped_out.is_null() {
            unsafe {
                *clipped_out = u8::from(res.clipped_by_curvature);
            }
        }
        if !kappa_normal_out.is_null() {
            unsafe {
                *kappa_normal_out = res.kappa_normal;
            }
        }
        if !curvature_radius_out.is_null() {
            unsafe {
                *curvature_radius_out = res.curvature_radius;
            }
        }
        Ok(())
    })
}

/// Compute exact intrinsic directional Ricci curvature along `u_H`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_ricci_curvature(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    u: *const f64,
    n_dof: usize,
    ricci_uu_out: *mut f64,
    normalized_ricci_out: *mut f64,
    mean_curvature_norm_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let expected_dof = m.inner.n_dof();
        if n_dof != expected_dof {
            return Err((
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!("n_dof mismatch: expected {expected_dof}, got {n_dof}"),
            ));
        }
        let u_slice = read_f64_slice(u, n_dof, "u")?;
        let rep = m
            .inner
            .ricci_curvature(p.inner.as_ref(), &view, u_slice)
            .map_err(map_core_error)?;
        if !ricci_uu_out.is_null() {
            unsafe {
                *ricci_uu_out = rep.ricci_uu;
            }
        }
        if !normalized_ricci_out.is_null() {
            unsafe {
                *normalized_ricci_out = rep.normalized_ricci;
            }
        }
        if !mean_curvature_norm_out.is_null() {
            unsafe {
                *mean_curvature_norm_out = rep.mean_curvature_norm;
            }
        }
        Ok(())
    })
}

/// Compute exact intrinsic Riemannian scalar curvature `S(x)`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_pullback_metric_scalar_curvature(
    metric: *const rgdesc_pullback_metric_t,
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    scalar_curvature_out: *mut f64,
    mean_curvature_norm_out: *mut f64,
    frobenius_ii_sq_out: *mut f64,
    mean_sectional_curvature_out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let m = borrow_metric(metric)?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let rep = m
            .inner
            .scalar_curvature(p.inner.as_ref(), &view)
            .map_err(map_core_error)?;
        if !scalar_curvature_out.is_null() {
            unsafe {
                *scalar_curvature_out = rep.scalar_curvature;
            }
        }
        if !mean_curvature_norm_out.is_null() {
            unsafe {
                *mean_curvature_norm_out = rep.mean_curvature_norm;
            }
        }
        if !frobenius_ii_sq_out.is_null() {
            unsafe {
                *frobenius_ii_sq_out = rep.frobenius_ii_sq;
            }
        }
        if !mean_sectional_curvature_out.is_null() {
            unsafe {
                *mean_sectional_curvature_out = rep.mean_sectional_curvature;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    pub(crate) fn default_soap_cfg() -> rgdesc_soap_config_t {
        rgdesc_soap_config_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            cutoff: 4.0,
            smoothing_kind: RGDESC_SMOOTHING_SHIFTED_COSINE,
            radial_basis: RGDESC_RADIAL_GTO,
            smoothing_width: 0.5,
            gaussian_width: 0.35,
            max_radial: 4,
            max_angular: 3,
            include_l0: 1,
            off_diagonal_sqrt2: 1,
            auto_scale_enabled: 0,
            _pad0: [0; 5],
            center_atom_weight: 1.0,
            auto_cutoff_factor: 1.35,
            auto_gaussian_factor: 0.12,
            auto_smoothing_factor: 0.15,
            aggregation: RGDESC_AGG_SYSTEM_MEAN,
            normalization: RGDESC_NORM_CONTRACTIVE_L2,
            species_vocab: std::ptr::null(),
            n_species: 0,
        }
    }

    pub(crate) fn default_pair_cfg() -> rgdesc_pair_config_t {
        rgdesc_pair_config_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            eps: 1e-18,
            alpha: 1.7,
            beta: 0.01,
            r_eq: 1.5,
            include_moving_frozen: 1,
            _pad0: [0; 7],
        }
    }

    pub(crate) fn default_sys(
        pos: &[f64],
        species: Option<&[u32]>,
        mask: Option<&[u8]>,
    ) -> rgdesc_system_t {
        rgdesc_system_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            n_atoms: pos.len() / 3,
            positions: pos.as_ptr(),
            atomic_numbers: species.map_or(std::ptr::null(), |s| s.as_ptr()),
            moving_mask: mask.map_or(std::ptr::null(), |m| m.as_ptr()),
            cell_kind: RGDESC_CELL_FREE,
            cell: [0.0; 9],
            periodic: [0; 3],
        }
    }

    #[test]
    fn oas_sample_count_c_api_matches_core() {
        let cases = [
            (4_000usize, 6usize, 0usize, 0u8, 15usize),
            (15, 6, 0, 0, 15),
            (7, 6, 0, 0, 7),
            (4_000, 6, 2, 0, 14),
            (14, 6, 2, 0, 14),
            (7, 6, 2, 0, 7),
            (4_000, 6, 3, 0, 12),
            (4_000, 6, 1, 0, 15),
            (4_000, 6, 6, 0, 0),
            (4_000, 6, 100, 0, 0),
            (4_000, 6, 0, 1, 4_000),
            (4_000, 6, 2, 1, 4_000),
            (0, 6, 0, 0, 0),
            (9, 1, 0, 0, 9),
            (0, 1, 0, 0, 1),
            (0, 0, 0, 0, 1),
            (0, 1, 0, 1, 0),
        ];
        for (active, atoms, frozen, periodic, expect) in cases {
            let got = rgdesc_oas_sample_count(active, atoms, frozen, periodic);
            assert_eq!(got, expect, "active={active} atoms={atoms} frozen={frozen}");
            assert_eq!(got, oas_sample_count(active, atoms, frozen, periodic != 0));
        }
    }

    #[test]
    fn abi_version_and_error_handling() {
        let ver = rgdesc_abi_version();
        assert_eq!(ver.major, RGDESC_ABI_MAJOR);
        assert_eq!(ver.minor, RGDESC_ABI_MINOR);

        let mut plan: *mut rgdesc_plan_t = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_soap(std::ptr::null(), &mut plan),
            rgdesc_status_t::RGDESC_ERR_NULL
        );
        let err = unsafe { CStr::from_ptr(rgdesc_last_error()) }
            .to_str()
            .unwrap();
        assert!(!err.is_empty());

        let mut bad_cfg = default_soap_cfg();
        bad_cfg.version.major = RGDESC_ABI_MAJOR + 1;
        assert_eq!(
            rgdesc_plan_create_soap(&bad_cfg, &mut plan),
            rgdesc_status_t::RGDESC_ERR_ABI_MISMATCH
        );
        assert!(plan.is_null());

        rgdesc_plan_destroy(std::ptr::null_mut());
    }

    #[test]
    fn soap_eval_jacobian_jvp_vjp_and_dlpack() {
        let pos = [0.0, 0.0, 0.0, 1.15, 0.08, -0.04, -1.02, 0.19, 0.11];
        let species = [6u32, 7, 1];
        let vocab = [1u32, 6, 7];

        let mut cfg = default_soap_cfg();
        cfg.species_vocab = vocab.as_ptr();
        cfg.n_species = vocab.len();

        let mut plan: *mut rgdesc_plan_t = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_soap(&cfg, &mut plan),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(!plan.is_null());

        let mut hex = [0 as c_char; 65];
        assert_eq!(
            rgdesc_plan_digest_hex(plan, hex.as_mut_ptr()),
            rgdesc_status_t::RGDESC_OK
        );
        let hex_str = unsafe { CStr::from_ptr(hex.as_ptr()) }.to_str().unwrap();
        assert_eq!(hex_str.len(), 64);

        let sys = default_sys(&pos, Some(&species), None);
        let mut dim = 0usize;
        assert_eq!(
            rgdesc_plan_dim(plan, &sys, &mut dim),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(dim > 0);

        let mut desc = vec![0.0; dim];
        assert_eq!(
            rgdesc_eval(plan, &sys, desc.as_mut_ptr(), desc.len()),
            rgdesc_status_t::RGDESC_OK
        );

        let n_dof = pos.len();
        let mut desc2 = vec![0.0; dim];
        let mut jac = vec![0.0; dim * n_dof];
        assert_eq!(
            rgdesc_eval_jacobian(
                plan,
                &sys,
                desc2.as_mut_ptr(),
                desc2.len(),
                jac.as_mut_ptr(),
                jac.len(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for (a, b) in desc.iter().zip(desc2.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // JVP/VJP adjoint identity <J v, u> == <v, J^T u>
        let v = [0.12, -0.34, 0.21, -0.15, 0.28, -0.09, 0.07, 0.19, -0.25];
        let u: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.41).cos()).collect();
        let mut jv = vec![0.0; dim];
        let mut jtu = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_jvp(plan, &sys, v.as_ptr(), v.len(), jv.as_mut_ptr(), jv.len()),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_vjp(plan, &sys, u.as_ptr(), u.len(), jtu.as_mut_ptr(), jtu.len()),
            rgdesc_status_t::RGDESC_OK
        );
        let lhs: f64 = jv.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = v.iter().zip(jtu.iter()).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-11 * (1.0 + lhs.abs()));

        // DLPack export parity
        let mut tensor: *mut DLManagedTensor = std::ptr::null_mut();
        assert_eq!(
            rgdesc_eval_dlpack(plan, &sys, &mut tensor),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(!tensor.is_null());
        unsafe {
            let t = &(*tensor).dl_tensor;
            assert_eq!(t.ndim, 1);
            assert_eq!(*t.shape, dim as i64);
            assert_eq!(t.device.device_type, DLDeviceType::kDLCPU);
            assert_eq!(t.dtype.code, DLDataTypeCode::kDLFloat);
            assert_eq!(t.dtype.bits, 64);
            assert_eq!(t.dtype.lanes, 1);
            let data = std::slice::from_raw_parts(t.data.cast::<f64>(), dim);
            for (a, b) in desc.iter().zip(data.iter()) {
                assert!((a - b).abs() < 1e-12);
            }
            if let Some(del) = (*tensor).deleter {
                del(tensor);
            }
        }

        rgdesc_plan_destroy(plan);
    }

    #[test]
    fn ace_pair_steinhardt_and_config_parsers() {
        let pos = [
            0.0, 0.0, 0.0, 1.3, 0.2, -0.1, -0.4, 1.4, 0.5, 0.2, -0.6, 1.5,
        ];
        let mask = [1u8, 1, 1, 0];
        let sys = default_sys(&pos, None, Some(&mask));

        // ACE
        let ace_cfg = rgdesc_ace_config_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            cutoff: 3.5,
            smoothing_kind: RGDESC_SMOOTHING_SHIFTED_COSINE,
            radial_basis: RGDESC_RADIAL_CHEBYSHEV,
            smoothing_width: 0.5,
            gaussian_width: 0.4,
            max_radial: 3,
            max_angular: 3,
            aggregation: RGDESC_AGG_SYSTEM_MEAN,
            normalization: RGDESC_NORM_NONE,
            species_vocab: std::ptr::null(),
            n_species: 0,
        };
        let mut ace_plan = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_ace(&ace_cfg, &mut ace_plan),
            rgdesc_status_t::RGDESC_OK
        );
        let mut d = 0usize;
        assert_eq!(
            rgdesc_plan_dim(ace_plan, &sys, &mut d),
            rgdesc_status_t::RGDESC_OK
        );
        let mut out = vec![0.0; d];
        assert_eq!(
            rgdesc_eval(ace_plan, &sys, out.as_mut_ptr(), d),
            rgdesc_status_t::RGDESC_OK
        );
        rgdesc_plan_destroy(ace_plan);

        // Inverse distance & Morse
        let pair_cfg = default_pair_cfg();
        let mut inv_plan = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_invdist(&pair_cfg, &mut inv_plan),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_plan_dim(inv_plan, &sys, &mut d),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(d, 6);
        rgdesc_plan_destroy(inv_plan);

        let mut morse_plan = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_morse(&pair_cfg, &mut morse_plan),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_plan_dim(morse_plan, &sys, &mut d),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(d, 6);
        rgdesc_plan_destroy(morse_plan);

        // Steinhardt
        let l_vals = [4u32, 6u32];
        let st_cfg = rgdesc_steinhardt_config_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            cutoff: 3.0,
            smoothing_kind: RGDESC_SMOOTHING_SHIFTED_COSINE,
            aggregation: RGDESC_AGG_SYSTEM_MEAN,
            smoothing_width: 0.5,
            norm_eps: 1e-16,
            normalization: RGDESC_NORM_NONE,
            averaged_qbar: 1,
            _pad0: [0; 3],
            l_values: l_vals.as_ptr(),
            n_l_values: l_vals.len(),
        };
        let mut st_plan = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_steinhardt(&st_cfg, &mut st_plan),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_plan_dim(st_plan, &sys, &mut d),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(d, 2);
        rgdesc_plan_destroy(st_plan);

        // Binary Cap'n Proto RgDescConfig round-trip
        let mut conf = ResolvedDescriptorConf::default();
        conf.soap.cutoff = 3.5;
        conf.soap.max_radial = 3;
        conf.soap.max_angular = 2;
        let bytes = to_capnp_bytes(&conf).unwrap();
        let mut capnp_plan = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_from_capnp(bytes.as_ptr(), bytes.len(), &mut capnp_plan),
            rgdesc_status_t::RGDESC_OK
        );
        rgdesc_plan_destroy(capnp_plan);
    }

    #[test]
    fn pair_angular_chiral_plan_gives_the_values_of_the_core() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.3, 0.2, -0.1],
            [-0.4, 1.4, 0.5],
            [0.2, -0.6, 1.5],
        ];
        let mut expected = [0.0; 6 + 4 + 1];
        PairAngularChiralDescriptor::new(PairAngularChiralConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.75 },
            n_radial_bins: 6,
            n_angular_bins: 4,
            include_chiral: true,
        })
        .unwrap()
        .eval(
            &SystemView::new(&positions, None, CellSpec::Free, None).unwrap(),
            &mut expected,
        )
        .unwrap();
        assert!(expected.iter().all(|value| value.abs() > 1e-6));

        let cfg = rgdesc_pair_angular_chiral_config_t {
            version: rgdesc_abi_version(),
            flags: 0,
            cutoff: 3.5,
            smoothing_kind: RGDESC_SMOOTHING_POLYNOMIAL_C2,
            n_radial_bins: 6,
            smoothing_width: 0.75,
            n_angular_bins: 4,
            include_chiral: 1,
            _pad0: [0; 3],
        };
        let sys = default_sys(positions.as_flattened(), None, None);
        let mut plan = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_pair_angular_chiral(&cfg, &mut plan),
            rgdesc_status_t::RGDESC_OK
        );
        let mut dim = 0usize;
        assert_eq!(
            rgdesc_plan_dim(plan, &sys, &mut dim),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(dim, expected.len());
        let mut values = [0.0; 6 + 4 + 1];
        assert_eq!(
            rgdesc_eval(plan, &sys, values.as_mut_ptr(), dim),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(values, expected);
        rgdesc_plan_destroy(plan);

        let mut other_abi = cfg;
        other_abi.version.major += 1;
        let no_radial_bins = rgdesc_pair_angular_chiral_config_t {
            n_radial_bins: 0,
            ..cfg
        };
        for (refused, status) in [
            (std::ptr::null(), rgdesc_status_t::RGDESC_ERR_NULL),
            (
                &raw const other_abi,
                rgdesc_status_t::RGDESC_ERR_ABI_MISMATCH,
            ),
            (
                &raw const no_radial_bins,
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            ),
        ] {
            let mut plan = std::ptr::dangling_mut();
            assert_eq!(
                rgdesc_plan_create_pair_angular_chiral(refused, &mut plan),
                status
            );
            assert!(plan.is_null());
        }
    }

    #[test]
    fn pullback_and_active_atoms() {
        let jac = [
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0,
        ];
        let desired = [0.4, -0.2];
        let frozen = [0u8, 0, 1, 0, 0, 1];
        let pb_cfg = rgdesc_pullback_config_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            damping: 1e-4,
            trust_radius: 10.0,
            length_scale: 1.0,
        };
        let mut step = [0.0; 6];
        let mut residual = 0.0;
        let mut clipped = 1u8;
        assert_eq!(
            rgdesc_pullback(
                jac.as_ptr(),
                2,
                6,
                desired.as_ptr(),
                std::ptr::null(),
                frozen.as_ptr(),
                1,
                &pb_cfg,
                step.as_mut_ptr(),
                &mut residual,
                &mut clipped,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(step[2], 0.0);
        assert_eq!(step[5], 0.0);
        assert!((step[0] + step[3]).abs() < 1e-12);
        assert!((step[1] + step[4]).abs() < 1e-12);
        assert!(residual < 1e-3);
        assert_eq!(clipped, 0);

        // Active atoms (both single-frame and two-frame difference)
        let n_atoms = 20usize;
        let d_atom = 4usize;
        let mut a = vec![0.0; n_atoms * d_atom];
        let mut b = vec![0.0; n_atoms * d_atom];
        for i in 0..19 {
            let eps = (i as f64) * 1e-3;
            a[i * d_atom] = 1.0 + eps;
            a[i * d_atom + 1] = 2.0 - eps;
            b[i * d_atom] = 1.0;
            b[i * d_atom + 1] = 2.0;
        }
        a[19 * d_atom] = 5.0;
        a[19 * d_atom + 1] = 6.0;
        b[19 * d_atom] = 1.0;
        b[19 * d_atom + 1] = 2.0;

        let mut mask = vec![0u8; n_atoms];
        let mut scores = vec![0.0; n_atoms];
        assert_eq!(
            rgdesc_active_atoms(
                a.as_ptr(),
                std::ptr::null(),
                n_atoms,
                d_atom,
                3.0,
                mask.as_mut_ptr(),
                scores.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(mask[19], 1);

        let mut mask_diff = vec![0u8; n_atoms];
        assert_eq!(
            rgdesc_active_atoms(
                a.as_ptr(),
                b.as_ptr(),
                n_atoms,
                d_atom,
                3.0,
                mask_diff.as_mut_ptr(),
                scores.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(mask_diff[19], 1);
    }

    #[test]
    fn second_order_and_pullback_metric_c_abi() {
        let pos = [
            0.0, 0.0, 0.0, //
            1.35, 0.12, -0.08, //
            -0.45, 1.38, 0.31, //
            0.28, -0.52, 1.44,
        ];
        let n_atoms = 4usize;
        let n_dof = 3 * n_atoms;
        let sys = default_sys(&pos, None, None);

        let mut cfg = default_soap_cfg();
        cfg.max_radial = 3;
        cfg.max_angular = 2;
        cfg.normalization = RGDESC_NORM_NONE;

        let mut soap_plan: *mut rgdesc_plan_t = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_soap(&cfg, &mut soap_plan),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(rgdesc_supports_second_order(std::ptr::null()), 0);
        assert_eq!(rgdesc_supports_second_order(soap_plan), 1);

        // Steinhardt implements exact analytic second-order AD (smooth C2 q_l)
        let l_vals = [4u32, 6u32];
        let st_cfg = rgdesc_steinhardt_config_t {
            version: rgdesc_version_t {
                major: RGDESC_ABI_MAJOR,
                minor: RGDESC_ABI_MINOR,
            },
            flags: 0,
            cutoff: 2.8,
            smoothing_kind: RGDESC_SMOOTHING_POLYNOMIAL_C2,
            aggregation: RGDESC_AGG_PER_ATOM,
            smoothing_width: 1.0,
            norm_eps: 1e-16,
            normalization: RGDESC_NORM_NONE,
            averaged_qbar: 0,
            _pad0: [0; 3],
            l_values: l_vals.as_ptr(),
            n_l_values: l_vals.len(),
        };
        let mut st_plan: *mut rgdesc_plan_t = std::ptr::null_mut();
        assert_eq!(
            rgdesc_plan_create_steinhardt(&st_cfg, &mut st_plan),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(rgdesc_supports_second_order(st_plan), 1);

        let mut dim = 0usize;
        assert_eq!(
            rgdesc_plan_dim(soap_plan, &sys, &mut dim),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(dim > 0);

        // Mean-centered tangent vectors so they lie in the zero-translation horizontal subspace
        let center_vec = |raw: [f64; 12]| -> [f64; 12] {
            let mut out = raw;
            for ax in 0..3 {
                let mean = (0..n_atoms).map(|a| raw[3 * a + ax]).sum::<f64>() / (n_atoms as f64);
                for a in 0..n_atoms {
                    out[3 * a + ax] -= mean;
                }
            }
            out
        };
        let u = center_vec([
            0.14, -0.22, 0.09, -0.18, 0.31, -0.11, 0.25, -0.07, 0.16, -0.21, -0.02, -0.14,
        ]);
        let v = center_vec([
            -0.09, 0.17, -0.24, 0.23, -0.13, 0.19, -0.16, 0.28, -0.05, 0.02, -0.32, 0.10,
        ]);
        let w_tan = center_vec([
            0.11, 0.08, -0.15, -0.20, 0.14, 0.22, 0.05, -0.26, 0.09, 0.04, 0.04, -0.16,
        ]);

        // 1. Directional second derivative: Schwarz symmetry + central FD vs JVP
        let mut d2_uv = vec![0.0; dim];
        let mut d2_vu = vec![0.0; dim];
        assert_eq!(
            rgdesc_directional_second_derivative(
                soap_plan,
                &sys,
                u.as_ptr(),
                v.as_ptr(),
                n_dof,
                d2_uv.as_mut_ptr(),
                dim,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_directional_second_derivative(
                soap_plan,
                &sys,
                v.as_ptr(),
                u.as_ptr(),
                n_dof,
                d2_vu.as_mut_ptr(),
                dim,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..dim {
            assert!((d2_uv[i] - d2_vu[i]).abs() < 1e-12 * (1.0 + d2_uv[i].abs()));
        }

        let h = 1e-6_f64;
        let mut pos_p = pos;
        let mut pos_m = pos;
        for i in 0..n_dof {
            pos_p[i] += h * u[i];
            pos_m[i] -= h * u[i];
        }
        let sys_p = default_sys(&pos_p, None, None);
        let sys_m = default_sys(&pos_m, None, None);
        let mut jvp_p = vec![0.0; dim];
        let mut jvp_m = vec![0.0; dim];
        assert_eq!(
            rgdesc_jvp(
                soap_plan,
                &sys_p,
                v.as_ptr(),
                n_dof,
                jvp_p.as_mut_ptr(),
                dim
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_jvp(
                soap_plan,
                &sys_m,
                v.as_ptr(),
                n_dof,
                jvp_m.as_mut_ptr(),
                dim
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..dim {
            let fd = (jvp_p[i] - jvp_m[i]) / (2.0 * h);
            assert!(
                (d2_uv[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "d2 FD mismatch at {i}: analytic={}, fd={fd}",
                d2_uv[i]
            );
        }

        // Steinhardt passes exact second-order AD & PullbackMetric checks
        let eps = f64::EPSILON;
        let tol_dual = eps * 4096.0;
        let tol_solve = eps * 65536.0;
        let tol_fd = 4.0 * eps.cbrt();
        let mut st_dim = 0usize;
        assert_eq!(
            rgdesc_plan_dim(st_plan, &sys, &mut st_dim),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(st_dim, n_atoms * l_vals.len());
        let mut st_d2_uv = vec![0.0; st_dim];
        let mut st_d2_vu = vec![0.0; st_dim];
        assert_eq!(
            rgdesc_directional_second_derivative(
                st_plan,
                &sys,
                u.as_ptr(),
                v.as_ptr(),
                n_dof,
                st_d2_uv.as_mut_ptr(),
                st_dim,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_directional_second_derivative(
                st_plan,
                &sys,
                v.as_ptr(),
                u.as_ptr(),
                n_dof,
                st_d2_vu.as_mut_ptr(),
                st_dim,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..st_dim {
            assert!(st_d2_uv[i].is_finite());
            assert!((st_d2_uv[i] - st_d2_vu[i]).abs() <= tol_dual * (1.0 + st_d2_uv[i].abs()));
        }
        let mut st_jvp_p = vec![0.0; st_dim];
        let mut st_jvp_m = vec![0.0; st_dim];
        assert_eq!(
            rgdesc_jvp(
                st_plan,
                &sys_p,
                v.as_ptr(),
                n_dof,
                st_jvp_p.as_mut_ptr(),
                st_dim
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_jvp(
                st_plan,
                &sys_m,
                v.as_ptr(),
                n_dof,
                st_jvp_m.as_mut_ptr(),
                st_dim
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..st_dim {
            let fd = (st_jvp_p[i] - st_jvp_m[i]) / (2.0 * h);
            assert!((st_d2_uv[i] - fd).abs() <= tol_fd * (1.0 + fd.abs()));
        }
        let st_w: Vec<f64> = (0..st_dim)
            .map(|i| ((i as f64 + 1.0) * 0.41).sin())
            .collect();
        let mut st_hwv = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_weighted_hessian_vec(
                st_plan,
                &sys,
                st_w.as_ptr(),
                st_dim,
                v.as_ptr(),
                n_dof,
                st_hwv.as_mut_ptr(),
                n_dof,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        let st_lhs: f64 = u.iter().zip(st_hwv.iter()).map(|(a, b)| a * b).sum();
        let st_rhs: f64 = st_w.iter().zip(st_d2_uv.iter()).map(|(a, b)| a * b).sum();
        assert!((st_lhs - st_rhs).abs() <= tol_dual * (1.0 + st_lhs.abs()));

        let mut st_metric_status = rgdesc_status_t::RGDESC_ERR_NULL;
        let st_metric = rgdesc_pullback_metric_create(
            st_plan,
            &sys,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            1,
            0.0,
            &mut st_metric_status,
        );
        assert_eq!(st_metric_status, rgdesc_status_t::RGDESC_OK);
        assert!(!st_metric.is_null());
        let mut st_ric_uu = 0.0;
        let mut st_norm_ric = 0.0;
        let mut st_h_ric = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_ricci_curvature(
                st_metric,
                st_plan,
                &sys,
                u.as_ptr(),
                n_dof,
                &mut st_ric_uu,
                &mut st_norm_ric,
                &mut st_h_ric,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        let mut st_scal = 0.0;
        let mut st_h_sc = 0.0;
        let mut st_frob_sq = 0.0;
        let mut st_mean_k = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_scalar_curvature(
                st_metric,
                st_plan,
                &sys,
                &mut st_scal,
                &mut st_h_sc,
                &mut st_frob_sq,
                &mut st_mean_k,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(st_ric_uu.is_finite() && st_norm_ric.is_finite() && st_h_ric >= 0.0);
        assert!(
            st_scal.is_finite() && st_h_sc >= 0.0 && st_frob_sq >= 0.0 && st_mean_k.is_finite()
        );
        assert!((st_h_ric - st_h_sc).abs() <= tol_solve * (1.0 + st_h_sc));
        assert!(
            ((st_h_sc * st_h_sc - st_frob_sq) - st_scal).abs()
                <= tol_solve * (1.0 + st_scal.abs() + st_frob_sq)
        );
        rgdesc_pullback_metric_free(st_metric);
        rgdesc_plan_destroy(st_plan);

        // 2. Weighted Hessian-vector product adjoint duality: <u, H(w, v)> == <w, D^2 p[u, v]>
        let w_desc: Vec<f64> = (0..dim).map(|i| ((i as f64 + 1.0) * 0.37).sin()).collect();
        let mut hwv = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_weighted_hessian_vec(
                soap_plan,
                &sys,
                w_desc.as_ptr(),
                dim,
                v.as_ptr(),
                n_dof,
                hwv.as_mut_ptr(),
                n_dof,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        let lhs: f64 = u.iter().zip(hwv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = w_desc.iter().zip(d2_uv.iter()).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-11 * (1.0 + lhs.abs()));

        // 3. Opaque PullbackMetric with OAS (damping == 0.0) and translation removal
        let mut status = rgdesc_status_t::RGDESC_ERR_NULL;
        let metric = rgdesc_pullback_metric_create(
            soap_plan,
            &sys,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            1,
            0.0,
            &mut status,
        );
        assert_eq!(status, rgdesc_status_t::RGDESC_OK);
        assert!(!metric.is_null());

        let eff_lam = rgdesc_pullback_metric_eff_damping(metric);
        let oas_rho = rgdesc_pullback_metric_oas_rho(metric);
        let tr_g = rgdesc_pullback_metric_trace_gram(metric);
        assert!(eff_lam.is_finite() && eff_lam > 0.0);
        assert!(oas_rho.is_finite() && oas_rho > 0.0 && oas_rho <= 1.0);
        assert!(tr_g.is_finite() && tr_g > 0.0);
        assert_eq!(rgdesc_pullback_metric_free_dim(metric), n_dof - 3);
        assert_eq!(rgdesc_pullback_metric_n_dof(metric), n_dof);

        // Inner product & norm
        let mut ip_vv = 0.0;
        let mut norm_v = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_inner(metric, v.as_ptr(), v.as_ptr(), n_dof, &mut ip_vv),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_pullback_metric_norm(metric, v.as_ptr(), n_dof, &mut norm_v),
            rgdesc_status_t::RGDESC_OK
        );
        assert!((norm_v * norm_v - ip_vv).abs() < 1e-12 * (1.0 + ip_vv));

        // Riemannian gradient identity: <u, g_R>_G == <u, g>_2 for horizontal u
        let euc_grad: Vec<f64> = (0..n_dof)
            .map(|i| ((i as f64 + 1.0) * 0.53).cos())
            .collect();
        let mut rgrad = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_riemannian_gradient(
                metric,
                euc_grad.as_ptr(),
                n_dof,
                rgrad.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        let mut ip_u_rgrad = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_inner(
                metric,
                u.as_ptr(),
                rgrad.as_ptr(),
                n_dof,
                &mut ip_u_rgrad
            ),
            rgdesc_status_t::RGDESC_OK
        );
        let euc_ip: f64 = u.iter().zip(euc_grad.iter()).map(|(a, b)| a * b).sum();
        assert!((ip_u_rgrad - euc_ip).abs() < 1e-11 * (1.0 + euc_ip.abs()));

        // Christoffel symmetry and horizontal constraint preservation
        let mut gamma_uv = vec![0.0; n_dof];
        let mut gamma_vu = vec![0.0; n_dof];
        let mut gamma_vv = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_christoffel(
                metric,
                soap_plan,
                &sys,
                u.as_ptr(),
                v.as_ptr(),
                n_dof,
                gamma_uv.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_pullback_metric_christoffel(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                u.as_ptr(),
                n_dof,
                gamma_vu.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_pullback_metric_christoffel(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                v.as_ptr(),
                n_dof,
                gamma_vv.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..n_dof {
            assert!((gamma_uv[i] - gamma_vu[i]).abs() < 1e-12);
        }
        for ax in 0..3 {
            let net_t: f64 = (0..n_atoms).map(|a| gamma_uv[3 * a + ax]).sum();
            assert!(net_t.abs() < 1e-12);
        }

        // Geodesic retraction & normal curvature parity
        let mut step = vec![0.0; n_dof];
        let mut kappa_retr = -1.0;
        let mut accel_retr = -1.0;
        assert_eq!(
            rgdesc_pullback_metric_geodesic_retract(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                n_dof,
                step.as_mut_ptr(),
                &mut kappa_retr,
                &mut accel_retr,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..n_dof {
            assert!((step[i] - (v[i] - 0.5 * gamma_vv[i])).abs() < 1e-12);
        }
        let mut kappa_nc = -1.0;
        let mut radius_nc = -1.0;
        let mut accel_nc = -1.0;
        assert_eq!(
            rgdesc_pullback_metric_normal_curvature(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                n_dof,
                &mut kappa_nc,
                &mut radius_nc,
                &mut accel_nc,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(kappa_nc >= 0.0 && kappa_nc.is_finite());
        assert!((kappa_retr - kappa_nc).abs() < 1e-13);
        assert!((accel_retr - accel_nc).abs() < 1e-13);
        if kappa_nc > 0.0 {
            assert!((radius_nc - 1.0 / kappa_nc).abs() < 1e-12 * radius_nc);
        }

        // Parallel transport matches w_H - Gamma[v_H, w_H]
        let mut gamma_vw = vec![0.0; n_dof];
        let mut pt = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_christoffel(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                w_tan.as_ptr(),
                n_dof,
                gamma_vw.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_pullback_metric_parallel_transport(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                w_tan.as_ptr(),
                n_dof,
                pt.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..n_dof {
            assert!((pt[i] - (w_tan[i] - gamma_vw[i])).abs() < 1e-12);
        }

        // Riemannian HVP self-adjointness: <u, Hess_G E[v]>_G == <v, Hess_G E[u]>_G
        let apply_sym_hess = |vec_in: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; n_dof];
            for (i, dst) in out.iter_mut().enumerate() {
                for (j, &val) in vec_in.iter().enumerate() {
                    let a_ij = (if i == j { 2.0 } else { 0.0 })
                        + 0.25 * (((i + 1) * (j + 1)) as f64 * 0.43).cos();
                    *dst += a_ij * val;
                }
            }
            out
        };
        let hu = apply_sym_hess(&u);
        let hv = apply_sym_hess(&v);
        let mut rhvp_u = vec![0.0; n_dof];
        let mut rhvp_v = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_riemannian_hvp(
                metric,
                soap_plan,
                &sys,
                euc_grad.as_ptr(),
                hu.as_ptr(),
                u.as_ptr(),
                n_dof,
                rhvp_u.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_pullback_metric_riemannian_hvp(
                metric,
                soap_plan,
                &sys,
                euc_grad.as_ptr(),
                hv.as_ptr(),
                v.as_ptr(),
                n_dof,
                rhvp_v.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        let mut sym_lhs = 0.0;
        let mut sym_rhs = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_inner(metric, u.as_ptr(), rhvp_v.as_ptr(), n_dof, &mut sym_lhs),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(
            rgdesc_pullback_metric_inner(metric, v.as_ptr(), rhvp_u.as_ptr(), n_dof, &mut sym_rhs),
            rgdesc_status_t::RGDESC_OK
        );
        assert!((sym_lhs - sym_rhs).abs() < 1e-11 * (1.0 + sym_lhs.abs()));

        // Sectional curvature: exact K = R / area_sq and 2-plane basis invariance
        let mut k1 = 0.0;
        let mut r1 = 0.0;
        let mut a1 = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_sectional_curvature(
                metric,
                soap_plan,
                &sys,
                u.as_ptr(),
                v.as_ptr(),
                n_dof,
                &mut k1,
                &mut r1,
                &mut a1,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(a1 > 0.0 && k1.is_finite() && r1.is_finite());
        assert!((k1 - r1 / a1).abs() < 1e-12 * (1.0 + k1.abs()));

        let mut u2 = [0.0; 12];
        let mut v2 = [0.0; 12];
        for i in 0..n_dof {
            u2[i] = u[i] + 0.6 * v[i];
            v2[i] = -0.4 * u[i] + 1.3 * v[i];
        }
        let mut k2 = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_sectional_curvature(
                metric,
                soap_plan,
                &sys,
                u2.as_ptr(),
                v2.as_ptr(),
                n_dof,
                &mut k2,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!((k1 - k2).abs() < 1e-11 * (1.0 + k1.abs()));

        // Degenerate collinear vectors fail with RGDESC_ERR_INVALID_GEOMETRY
        assert_eq!(
            rgdesc_pullback_metric_sectional_curvature(
                metric,
                soap_plan,
                &sys,
                u.as_ptr(),
                u.as_ptr(),
                n_dof,
                &mut k2,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY
        );

        // Curvature-adaptive geodesic retraction: unclipped small step, clipped large step, zero step, NULL opts
        let rate = (kappa_nc * norm_v).max(0.5 * accel_nc);
        assert!(rate > eps);
        let s_small = 0.25 / (1.0 + rate);
        let v_small: Vec<f64> = v.iter().map(|&x| s_small * x).collect();
        let mut step_adap = vec![0.0; n_dof];
        let mut step_scale = 0.0;
        let mut clipped_u8 = 1u8;
        let mut kappa_adap = -1.0;
        let mut radius_adap = -1.0;
        assert_eq!(
            rgdesc_pullback_metric_curvature_adaptive_retract(
                metric,
                soap_plan,
                &sys,
                v_small.as_ptr(),
                n_dof,
                step_adap.as_mut_ptr(),
                &mut step_scale,
                &mut clipped_u8,
                &mut kappa_adap,
                &mut radius_adap,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!((step_scale - 1.0).abs() <= tol_dual);
        assert_eq!(clipped_u8, 0);
        assert!((kappa_adap - kappa_nc).abs() <= tol_dual * (1.0 + kappa_nc));
        for i in 0..n_dof {
            let lin = s_small * v[i];
            let quad = 0.5 * s_small * s_small * gamma_vv[i];
            let expected = lin - quad;
            assert!((step_adap[i] - expected).abs() <= tol_solve * (1.0 + lin.abs() + quad.abs()));
        }

        let s_large = 4.0 / rate;
        let v_large: Vec<f64> = v.iter().map(|&x| s_large * x).collect();
        assert_eq!(
            rgdesc_pullback_metric_curvature_adaptive_retract(
                metric,
                soap_plan,
                &sys,
                v_large.as_ptr(),
                n_dof,
                step_adap.as_mut_ptr(),
                &mut step_scale,
                &mut clipped_u8,
                &mut kappa_adap,
                &mut radius_adap,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(clipped_u8, 1);
        assert!(step_scale > 0.0 && step_scale < 1.0);
        assert!((step_scale - 0.25).abs() <= tol_solve);
        let eff_scale = step_scale * s_large;
        assert!(kappa_adap * eff_scale * norm_v <= 1.0 + tol_solve);
        if kappa_adap > eps {
            assert!((radius_adap - 1.0 / kappa_adap).abs() <= tol_dual * (1.0 + radius_adap));
        }
        for i in 0..n_dof {
            let lin = eff_scale * v[i];
            let quad = 0.5 * eff_scale * eff_scale * gamma_vv[i];
            let expected = lin - quad;
            assert!((step_adap[i] - expected).abs() <= tol_solve * (1.0 + lin.abs() + quad.abs()));
        }

        let mut step_adap_null = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_curvature_adaptive_retract(
                metric,
                soap_plan,
                &sys,
                v_large.as_ptr(),
                n_dof,
                step_adap_null.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        for i in 0..n_dof {
            assert!(
                (step_adap[i] - step_adap_null[i]).abs() <= tol_dual * (1.0 + step_adap[i].abs())
            );
        }

        let v_zero = vec![0.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_curvature_adaptive_retract(
                metric,
                soap_plan,
                &sys,
                v_zero.as_ptr(),
                n_dof,
                step_adap.as_mut_ptr(),
                &mut step_scale,
                &mut clipped_u8,
                &mut kappa_adap,
                &mut radius_adap,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!((step_scale - 1.0).abs() <= tol_dual);
        assert_eq!(clipped_u8, 0);
        assert!(kappa_adap.abs() <= tol_dual);
        assert!(radius_adap.is_infinite() && radius_adap.is_sign_positive());
        assert!(step_adap.iter().all(|&x| x.abs() <= tol_dual));

        // Intrinsic Ricci curvature: normalized ratio, quadratic scaling, zero tangent, NULL opts
        let mut ip_uu = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_inner(metric, u.as_ptr(), u.as_ptr(), n_dof, &mut ip_uu),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(ip_uu > 0.0);
        let mut ric_uu = 0.0;
        let mut norm_ric = 0.0;
        let mut h_norm_ric = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_ricci_curvature(
                metric,
                soap_plan,
                &sys,
                u.as_ptr(),
                n_dof,
                &mut ric_uu,
                &mut norm_ric,
                &mut h_norm_ric,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(ric_uu.is_finite() && norm_ric.is_finite() && h_norm_ric.is_finite());
        assert!(h_norm_ric >= 0.0);
        assert!((norm_ric - ric_uu / ip_uu).abs() <= tol_solve * (1.0 + norm_ric.abs()));

        let u_twice: Vec<f64> = u.iter().map(|&x| 2.0 * x).collect();
        let mut ric_2u = 0.0;
        let mut norm_ric_2u = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_ricci_curvature(
                metric,
                soap_plan,
                &sys,
                u_twice.as_ptr(),
                n_dof,
                &mut ric_2u,
                &mut norm_ric_2u,
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!((ric_2u - 4.0 * ric_uu).abs() <= tol_solve * (1.0 + ric_2u.abs()));
        assert!((norm_ric_2u - norm_ric).abs() <= tol_solve * (1.0 + norm_ric.abs()));

        let mut ric_zero = 1.0;
        let mut norm_ric_zero = 1.0;
        assert_eq!(
            rgdesc_pullback_metric_ricci_curvature(
                metric,
                soap_plan,
                &sys,
                v_zero.as_ptr(),
                n_dof,
                &mut ric_zero,
                &mut norm_ric_zero,
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(ric_zero.abs() <= tol_dual && norm_ric_zero.abs() <= tol_dual);
        assert_eq!(
            rgdesc_pullback_metric_ricci_curvature(
                metric,
                soap_plan,
                &sys,
                u.as_ptr(),
                n_dof,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_OK
        );

        // Intrinsic scalar curvature: Gauss identity S == ||H||^2 - ||II||_F^2, mean K, NULL opts
        let mut scal_s = 0.0;
        let mut h_norm_sc = 0.0;
        let mut frob_sq = 0.0;
        let mut mean_k = 0.0;
        assert_eq!(
            rgdesc_pullback_metric_scalar_curvature(
                metric,
                soap_plan,
                &sys,
                &mut scal_s,
                &mut h_norm_sc,
                &mut frob_sq,
                &mut mean_k,
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert!(
            scal_s.is_finite()
                && h_norm_sc.is_finite()
                && h_norm_sc >= 0.0
                && frob_sq.is_finite()
                && frob_sq >= 0.0
                && mean_k.is_finite()
        );
        assert!((h_norm_ric - h_norm_sc).abs() <= tol_solve * (1.0 + h_norm_sc));
        assert!(
            ((h_norm_sc * h_norm_sc - frob_sq) - scal_s).abs()
                <= tol_solve * (1.0 + scal_s.abs() + frob_sq)
        );
        let k_free = rgdesc_pullback_metric_free_dim(metric);
        assert!(k_free >= 2);
        let expected_mean_k = scal_s / ((k_free * (k_free - 1)) as f64);
        assert!((mean_k - expected_mean_k).abs() <= tol_dual * (1.0 + mean_k.abs()));
        assert_eq!(
            rgdesc_pullback_metric_scalar_curvature(
                metric,
                soap_plan,
                &sys,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_OK
        );

        // Error-path validation for the 3 new C ABI functions
        assert_eq!(
            rgdesc_pullback_metric_curvature_adaptive_retract(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                n_dof - 1,
                step_adap.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH
        );
        assert_eq!(
            rgdesc_pullback_metric_curvature_adaptive_retract(
                metric,
                soap_plan,
                &sys,
                v.as_ptr(),
                n_dof,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_ERR_NULL
        );
        assert_eq!(
            rgdesc_pullback_metric_ricci_curvature(
                metric,
                soap_plan,
                &sys,
                u.as_ptr(),
                n_dof - 1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH
        );
        assert_eq!(
            rgdesc_pullback_metric_scalar_curvature(
                std::ptr::null(),
                soap_plan,
                &sys,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            rgdesc_status_t::RGDESC_ERR_NULL
        );

        // Explicit weights, frozen coordinate, and fixed damping
        let custom_w = vec![1.5; dim];
        let mut frozen = vec![0u8; n_dof];
        frozen[2] = 1;
        let metric_fixed = rgdesc_pullback_metric_create(
            soap_plan,
            &sys,
            custom_w.as_ptr(),
            dim,
            frozen.as_ptr(),
            n_dof,
            0,
            0.25,
            &mut status,
        );
        assert_eq!(status, rgdesc_status_t::RGDESC_OK);
        assert!(!metric_fixed.is_null());
        assert!((rgdesc_pullback_metric_eff_damping(metric_fixed) - 0.25).abs() < 1e-15);
        assert!(rgdesc_pullback_metric_oas_rho(metric_fixed).is_nan());
        assert_eq!(rgdesc_pullback_metric_free_dim(metric_fixed), n_dof - 1);
        let mut gamma_f = vec![1.0; n_dof];
        assert_eq!(
            rgdesc_pullback_metric_christoffel(
                metric_fixed,
                soap_plan,
                &sys,
                u.as_ptr(),
                v.as_ptr(),
                n_dof,
                gamma_f.as_mut_ptr(),
            ),
            rgdesc_status_t::RGDESC_OK
        );
        assert_eq!(gamma_f[2], 0.0);

        // Null-handle safety
        assert_eq!(rgdesc_pullback_metric_eff_damping(std::ptr::null()), 0.0);
        assert!(rgdesc_pullback_metric_oas_rho(std::ptr::null()).is_nan());
        assert_eq!(rgdesc_pullback_metric_trace_gram(std::ptr::null()), 0.0);
        assert_eq!(rgdesc_pullback_metric_free_dim(std::ptr::null()), 0);
        assert_eq!(rgdesc_pullback_metric_n_dof(std::ptr::null()), 0);

        rgdesc_pullback_metric_free(metric_fixed);
        rgdesc_pullback_metric_free(metric);
        rgdesc_pullback_metric_free(std::ptr::null_mut());
        rgdesc_plan_destroy(soap_plan);
    }
}
