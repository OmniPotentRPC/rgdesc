//! C ABI for rigid alignment, assignment and structure matching.
//!
//! A rotation is nine doubles in row-major order. Entry `3 * row + column` is the weight of
//! input component `row` in output component `column`: `placed[column] = sum_row x[row] * R[row][column]`.
//! Fortran stores that buffer in column-major order, so `rotation(column + 1, row + 1)` is the
//! same entry.

use crate::{
    FfiResult, RGDESC_ABI_MAJOR, ffi_guard, rgdesc_abi_version, rgdesc_status_t, rgdesc_version_t,
};
use rgdesc_core::align::{
    self, AlignError, Anchors, AssignConfig, AssignMethod, AssignSolver, Cell, Center, Cloud, Cost,
    Degenerate, Fit, FitConfig, Guard, IdentityRule, MatchConfig, MatchSource, Motion, Orientation,
    PairMode, Parity, Periodic, Placement, Point, Refine, Residual, RotationSolver, Scale, Score,
    Search, Summation, TieRule,
};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_cloud_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub n_atoms: usize,
    pub positions: *const f64,
    pub species: *const u32,
    pub masses: *const f64,
    pub cell: *const f64,
    pub periodic: [u8; 3],
    pub _pad: [u8; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_fit_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub center: u32,
    pub motion: u32,
    pub tie: u32,
    pub parity: u32,
    pub scale: u32,
    pub periodic: u32,
    pub summation: u32,
    pub residual: u32,
    pub solver: u32,
    pub degenerate: u32,
    pub tie_tolerance: f64,
    pub rank_point: f64,
    pub rank_axis: f64,
    pub fixed_reference: [f64; 3],
    pub fixed_mobile: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_fit_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub rotation: [f64; 9],
    pub quaternion: [f64; 4],
    pub scale: f64,
    pub reference_center: [f64; 3],
    pub mobile_center: [f64; 3],
    pub translation: [f64; 3],
    pub rmsd: f64,
    pub axis: [f64; 3],
    pub reflected: u8,
    pub orientation: u8,
    pub _pad: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_assign_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub method: u32,
    pub cost: u32,
    pub solver: u32,
    pub has_limit: u32,
    pub limit: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_assign_out_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub reference_index: *mut usize,
    pub mobile_index: *mut usize,
    pub distances: *mut f64,
    pub capacity: usize,
    pub count: usize,
    pub total: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_match_config_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub kmax: f64,
    pub accept: f64,
    pub budget: u64,
    pub search: u32,
    pub anchors: u32,
    pub assignment: u32,
    pub score: u32,
    pub refine: u32,
    pub rounds: u32,
    pub guard: u32,
    pub has_accept: u32,
    pub has_budget: u32,
    pub extra_frames: u32,
    pub anchor_reference: *const usize,
    pub n_anchor_reference: usize,
    pub anchor_mobile: *const usize,
    pub n_anchor_mobile: usize,
    pub fit: rgdesc_align_fit_config_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgdesc_align_match_out_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub fit: rgdesc_align_fit_t,
    pub reference_index: *mut usize,
    pub mobile_index: *mut usize,
    pub distances: *mut f64,
    pub capacity: usize,
    pub count: usize,
    pub hausdorff: f64,
    pub evaluated: usize,
    pub source: u32,
    pub _pad: u32,
}

struct OwnedCloud {
    positions: Vec<Point>,
    species: Vec<u32>,
    masses: Vec<f64>,
    cell: Option<Cell>,
}

impl OwnedCloud {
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

fn fail<T>(code: rgdesc_status_t, message: impl Into<String>) -> FfiResult<T> {
    Err((code, message.into()))
}

fn check_header(version: rgdesc_version_t, flags: u64, name: &str) -> FfiResult<()> {
    if version.major != RGDESC_ABI_MAJOR {
        return fail(
            rgdesc_status_t::RGDESC_ERR_ABI_MISMATCH,
            format!("{name}: ABI major version mismatch"),
        );
    }
    if flags != 0 {
        return fail(
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("{name}: unsupported flags"),
        );
    }
    Ok(())
}

fn map_align(err: AlignError) -> (rgdesc_status_t, String) {
    let message = err.to_string();
    let code = match err {
        AlignError::Shape { .. } => rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
        AlignError::Config(_) => rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
        AlignError::NoMatch | AlignError::Assignment => rgdesc_status_t::RGDESC_ERR_SOLVER,
        _ => rgdesc_status_t::RGDESC_ERR_INVALID_GEOMETRY,
    };
    (code, message)
}

/// # Safety
/// `ptr` is either null or valid for `len` elements.
unsafe fn copy_slice<T: Copy>(ptr: *const T, len: usize) -> FfiResult<Option<Vec<T>>> {
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec(),
    ))
}

fn load_cloud(raw: *const rgdesc_align_cloud_t, name: &str) -> FfiResult<OwnedCloud> {
    if raw.is_null() {
        return Err((rgdesc_status_t::RGDESC_ERR_NULL, format!("{name} is null")));
    }
    let raw = unsafe { &*raw };
    check_header(raw.version, raw.flags, name)?;
    let n = raw.n_atoms;
    let coords = n.checked_mul(3).ok_or_else(|| {
        (
            rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
            format!("{name}: the coordinate count overflows"),
        )
    })?;
    if n > 0 && raw.positions.is_null() {
        return Err((
            rgdesc_status_t::RGDESC_ERR_NULL,
            format!("{name}: positions is null"),
        ));
    }
    let positions = if n == 0 {
        Vec::new()
    } else {
        let flat = unsafe { std::slice::from_raw_parts(raw.positions, coords) };
        flat.as_chunks::<3>()
            .0
            .iter()
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect()
    };
    let species = unsafe { copy_slice(raw.species, n) }?.unwrap_or_default();
    let masses = unsafe { copy_slice(raw.masses, n) }?.unwrap_or_default();
    let cell = if raw.cell.is_null() {
        None
    } else {
        let flat = unsafe { std::slice::from_raw_parts(raw.cell, 9) };
        let vectors = [
            [flat[0], flat[1], flat[2]],
            [flat[3], flat[4], flat[5]],
            [flat[6], flat[7], flat[8]],
        ];
        let periodic = raw.periodic.map(|flag| flag != 0);
        if periodic.iter().any(|axis| *axis) {
            Some(Cell::new(vectors, periodic).map_err(map_align)?)
        } else {
            None
        }
    };
    Ok(OwnedCloud {
        positions,
        species,
        masses,
        cell,
    })
}

fn code_of(value: u32, limit: u32, name: &str) -> FfiResult<u32> {
    if value < limit {
        Ok(value)
    } else {
        Err((
            rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
            format!("unknown {name} {value}"),
        ))
    }
}

fn fit_config(raw: *const rgdesc_align_fit_config_t) -> FfiResult<FitConfig> {
    if raw.is_null() {
        return Ok(FitConfig::new());
    }
    let raw = unsafe { &*raw };
    check_header(raw.version, raw.flags, "fit config")?;
    let center = match code_of(raw.center, 3, "center")? {
        0 => Center::Centroid,
        1 => Center::Origin,
        _ => Center::Fixed {
            reference: raw.fixed_reference,
            mobile: raw.fixed_mobile,
        },
    };
    let motion = match code_of(raw.motion, 2, "motion")? {
        0 => Motion::Rigid,
        _ => Motion::TranslationOnly,
    };
    let tie = match code_of(raw.tie, 4, "tie")? {
        0 => TieRule::NearestIdentity,
        1 => TieRule::Tolerance(raw.tie_tolerance),
        2 => TieRule::Rank {
            point: raw.rank_point,
            axis: raw.rank_axis,
        },
        _ => TieRule::Arbitrary,
    };
    let parity = match code_of(raw.parity, 3, "parity")? {
        0 => Parity::Proper,
        1 => Parity::Improper,
        _ => Parity::Either,
    };
    let scale = match code_of(raw.scale, 3, "scale")? {
        0 => Scale::Fixed,
        1 => Scale::LeastSquares,
        _ => Scale::Symmetric,
    };
    let periodic = match code_of(raw.periodic, 4, "periodic")? {
        0 => Periodic::Translate(Placement::Shift),
        1 => Periodic::Translate(Placement::NearestImage),
        2 => Periodic::Rotate,
        _ => Periodic::Ignore,
    };
    let summation = match code_of(raw.summation, 2, "summation")? {
        0 => Summation::Compensated,
        _ => Summation::Exact,
    };
    let residual = match code_of(raw.residual, 2, "residual")? {
        0 => Residual::Weighted,
        _ => Residual::Unweighted,
    };
    let solver = match code_of(raw.solver, 2, "solver")? {
        0 => RotationSolver::Adaptive,
        _ => RotationSolver::Spectrum,
    };
    let degenerate = match code_of(raw.degenerate, 2, "degenerate")? {
        0 => Degenerate::Identity,
        _ => Degenerate::Reject,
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

fn write_fit(fit: &Fit, out: &mut rgdesc_align_fit_t) {
    *out = rgdesc_align_fit_t {
        version: rgdesc_abi_version(),
        flags: 0,
        rotation: [0.0; 9],
        quaternion: fit.quaternion,
        scale: fit.scale,
        reference_center: fit.reference_center,
        mobile_center: fit.mobile_center,
        translation: fit.translation,
        rmsd: fit.rmsd,
        axis: [0.0; 3],
        reflected: u8::from(fit.reflected),
        orientation: 0,
        _pad: [0; 6],
    };
    for row in 0..3 {
        for column in 0..3 {
            out.rotation[3 * row + column] = fit.rotation[row][column];
        }
    }
    out.orientation = match fit.orientation {
        Orientation::Determined => 0,
        Orientation::Axis(axis) => {
            out.axis = axis;
            1
        }
        Orientation::Undetermined => 2,
        Orientation::Fixed => 3,
        _ => 255,
    };
}

fn assign_config(raw: *const rgdesc_align_assign_config_t) -> FfiResult<AssignConfig> {
    if raw.is_null() {
        return Ok(AssignConfig::new());
    }
    let raw = unsafe { &*raw };
    check_header(raw.version, raw.flags, "assign config")?;
    let method = match code_of(raw.method, 2, "method")? {
        0 => AssignMethod::Optimal,
        _ => AssignMethod::ShortestDistance,
    };
    let cost = match code_of(raw.cost, 2, "cost")? {
        0 => Cost::Squared,
        _ => Cost::Euclidean,
    };
    let solver = match code_of(raw.solver, 2, "solver")? {
        0 => AssignSolver::ShortestPaths,
        _ => AssignSolver::Crossover,
    };
    let limit = (raw.has_limit != 0).then_some(raw.limit);
    Ok(AssignConfig::new()
        .with_method(method)
        .with_cost(cost)
        .with_solver(solver)
        .with_limit(limit))
}

fn match_config(raw: *const rgdesc_align_match_config_t) -> FfiResult<MatchConfig> {
    if raw.is_null() {
        return Ok(MatchConfig::new());
    }
    let raw = unsafe { &*raw };
    check_header(raw.version, raw.flags, "match config")?;
    let search = match code_of(raw.search, 3, "search")? {
        0 => Search::Global,
        1 => Search::Local,
        _ => Search::Seeded,
    };
    // Lists are read only for the atom setting. A stale count on another setting is ignored.
    let anchors = match code_of(raw.anchors, 3, "anchors")? {
        0 => Anchors::Auto,
        1 => Anchors::Centroid,
        _ => {
            let reference = unsafe { copy_slice(raw.anchor_reference, raw.n_anchor_reference) }?;
            let mobile = unsafe { copy_slice(raw.anchor_mobile, raw.n_anchor_mobile) }?;
            Anchors::Atoms {
                reference: reference.unwrap_or_default(),
                mobile: mobile.unwrap_or_default(),
            }
        }
    };
    let assignment = match code_of(raw.assignment, 2, "assignment")? {
        0 => AssignMethod::Optimal,
        _ => AssignMethod::ShortestDistance,
    };
    let score = match code_of(raw.score, 2, "score")? {
        0 => Score::Hausdorff,
        _ => Score::Rmsd,
    };
    let refine = match code_of(raw.refine, 3, "refine")? {
        0 => Refine::Alternate {
            rounds: raw.rounds as usize,
        },
        1 => Refine::Once,
        _ => Refine::None,
    };
    let guard = match code_of(raw.guard, 2, "guard")? {
        0 => Guard::FixedOrder,
        _ => Guard::Off,
    };
    let accept = (raw.has_accept != 0).then_some(raw.accept);
    let budget = if raw.has_budget == 0 {
        None
    } else {
        Some(usize::try_from(raw.budget).map_err(|_| {
            (
                rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG,
                "the budget does not fit in a length".to_string(),
            )
        })?)
    };
    let fit = fit_config(&raw.fit)?;
    Ok(MatchConfig::new()
        .with_search(search)
        .with_kmax(raw.kmax)
        .with_anchors(anchors)
        .with_assignment(assignment)
        .with_score(score)
        .with_refine(refine)
        .with_guard(guard)
        .with_extra_frames(raw.extra_frames != 0)
        .with_accept(accept)
        .with_budget(budget)
        .with_fit(fit))
}

fn write_pairs(
    reference: &[usize],
    mobile: &[usize],
    distances: &[f64],
    out_reference: *mut usize,
    out_mobile: *mut usize,
    out_distances: *mut f64,
    capacity: usize,
) -> FfiResult<usize> {
    let count = reference.len();
    if count > capacity {
        return fail(
            rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
            format!("the correspondence has {count} pairs and the buffer holds {capacity}"),
        );
    }
    if count > 0 && (out_reference.is_null() || out_mobile.is_null() || out_distances.is_null()) {
        return fail(
            rgdesc_status_t::RGDESC_ERR_NULL,
            "a correspondence buffer is null",
        );
    }
    if count > 0 {
        unsafe {
            ptr::copy_nonoverlapping(reference.as_ptr(), out_reference, count);
            ptr::copy_nonoverlapping(mobile.as_ptr(), out_mobile, count);
            ptr::copy_nonoverlapping(distances.as_ptr(), out_distances, count);
        }
    }
    Ok(count)
}

/// Fits `mobile` onto `reference`. A null `config` is the default. The caller owns `out`.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_fit(
    reference: *const rgdesc_align_cloud_t,
    mobile: *const rgdesc_align_cloud_t,
    config: *const rgdesc_align_fit_config_t,
    out: *mut rgdesc_align_fit_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out.is_null() {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "out is null");
        }
        let reference = load_cloud(reference, "reference")?;
        let mobile = load_cloud(mobile, "mobile")?;
        let config = fit_config(config)?;
        let fit = align::fit(reference.cloud(), mobile.cloud(), &config).map_err(map_align)?;
        write_fit(&fit, unsafe { &mut *out });
        Ok(())
    })
}

/// Writes the places of `n_atoms` mobile points. `mobile` and `out` hold `3 * n_atoms` doubles.
///
/// A count of zero does not read `mobile` or write `out`. Either pointer may be null.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_apply(
    fit: *const rgdesc_align_fit_t,
    mobile: *const f64,
    n_atoms: usize,
    out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if fit.is_null() || (n_atoms > 0 && (mobile.is_null() || out.is_null())) {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "a pointer is null");
        }
        let fit = unsafe { &*fit };
        check_header(fit.version, fit.flags, "fit")?;
        if n_atoms == 0 {
            return Ok(());
        }
        let coords = n_atoms.checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "the coordinate count overflows".to_string(),
            )
        })?;
        let flat = unsafe { std::slice::from_raw_parts(mobile, coords) };
        let points: Vec<[f64; 3]> = flat
            .as_chunks::<3>()
            .0
            .iter()
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect();
        let dest = unsafe { std::slice::from_raw_parts_mut(out, points.len() * 3) };
        let rotation = &fit.rotation;
        for (slot, point) in dest.as_chunks_mut::<3>().0.iter_mut().zip(points) {
            let d = [
                point[0] - fit.mobile_center[0],
                point[1] - fit.mobile_center[1],
                point[2] - fit.mobile_center[2],
            ];
            for column in 0..3 {
                let weighted = d[0] * rotation[column]
                    + d[1] * rotation[3 + column]
                    + d[2] * rotation[6 + column];
                slot[column] = fit.scale * weighted + fit.reference_center[column];
            }
        }
        Ok(())
    })
}

/// RMSD of the two clouds. `mode` 0 fits them first and 1 uses the coordinates as given.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_rmsd(
    reference: *const rgdesc_align_cloud_t,
    mobile: *const rgdesc_align_cloud_t,
    config: *const rgdesc_align_fit_config_t,
    mode: u32,
    out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out.is_null() {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "out is null");
        }
        let reference = load_cloud(reference, "reference")?;
        let mobile = load_cloud(mobile, "mobile")?;
        let config = fit_config(config)?;
        let mode = match code_of(mode, 2, "mode")? {
            0 => PairMode::Aligned,
            _ => PairMode::Direct,
        };
        let rmsd = match mode {
            PairMode::Aligned => align::aligned_rmsd(reference.cloud(), mobile.cloud(), &config),
            PairMode::Direct => align::rmsd(reference.cloud(), mobile.cloud(), &config),
            _ => return fail(rgdesc_status_t::RGDESC_ERR_INVALID_CONFIG, "unknown mode"),
        }
        .map_err(map_align)?;
        unsafe { *out = rmsd };
        Ok(())
    })
}

/// Fits every frame onto `reference`. Each frame has `reference->n_atoms` points, `x, y, z`.
///
/// A count of zero does not read `frames` or write `out`. Either pointer may be null.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_fit_batch(
    reference: *const rgdesc_align_cloud_t,
    frames: *const f64,
    n_frames: usize,
    config: *const rgdesc_align_fit_config_t,
    out: *mut rgdesc_align_fit_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if n_frames > 0 && (out.is_null() || frames.is_null()) {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "a pointer is null");
        }
        let reference = load_cloud(reference, "reference")?;
        let config = fit_config(config)?;
        let atoms = reference.positions.len();
        let stride = atoms.checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "the coordinate count overflows".to_string(),
            )
        })?;
        let total = stride.checked_mul(n_frames).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "the frame count overflows".to_string(),
            )
        })?;
        let flat = if total == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(frames, total) }
        };
        let mut owned = Vec::with_capacity(n_frames);
        for frame in 0..n_frames {
            let start = frame * stride;
            let positions: Vec<Point> = flat[start..start + stride]
                .as_chunks::<3>()
                .0
                .iter()
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect();
            owned.push(OwnedCloud {
                positions,
                species: reference.species.clone(),
                masses: reference.masses.clone(),
                cell: reference.cell,
            });
        }
        let clouds: Vec<Cloud<'_>> = owned.iter().map(OwnedCloud::cloud).collect();
        let fits = align::fit_batch(reference.cloud(), &clouds, &config).map_err(map_align)?;
        if n_frames == 0 {
            return Ok(());
        }
        let dest = unsafe { std::slice::from_raw_parts_mut(out, n_frames) };
        for (slot, fit) in dest.iter_mut().zip(fits) {
            write_fit(&fit, slot);
        }
        Ok(())
    })
}

/// Row-major RMSD matrix. `mode` 0 fits each pair and 1 uses the coordinates as given.
///
/// A count of zero does not read `frames` or write `out`. Either pointer may be null.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_rmsd_matrix(
    frames: *const f64,
    n_frames: usize,
    n_atoms: usize,
    config: *const rgdesc_align_fit_config_t,
    mode: u32,
    out: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if n_frames > 0 && (out.is_null() || (n_atoms > 0 && frames.is_null())) {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "a pointer is null");
        }
        let config = fit_config(config)?;
        let mode = match code_of(mode, 2, "mode")? {
            0 => PairMode::Aligned,
            _ => PairMode::Direct,
        };
        let stride = n_atoms.checked_mul(3).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "the coordinate count overflows".to_string(),
            )
        })?;
        let total = stride.checked_mul(n_frames).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "the frame count overflows".to_string(),
            )
        })?;
        let flat = if total == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(frames, total) }
        };
        let mut positions = Vec::with_capacity(n_frames);
        for frame in 0..n_frames {
            let start = frame * stride;
            positions.push(
                flat[start..start + stride]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                    .collect::<Vec<_>>(),
            );
        }
        let clouds: Vec<Cloud<'_>> = positions.iter().map(|frame| Cloud::new(frame)).collect();
        let matrix = align::rmsd_matrix(&clouds, mode, &config).map_err(map_align)?;
        let cells = n_frames.checked_mul(n_frames).ok_or_else(|| {
            (
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                "the matrix count overflows".to_string(),
            )
        })?;
        if cells > 0 {
            unsafe { ptr::copy_nonoverlapping(matrix.as_ptr(), out, cells) };
        }
        Ok(())
    })
}

/// Pairs atoms within each species. The caller sets the buffers and `capacity` on `out`.
///
/// A short buffer sets `count` to the required length and leaves the buffers and `total` unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_assign(
    reference: *const rgdesc_align_cloud_t,
    mobile: *const rgdesc_align_cloud_t,
    config: *const rgdesc_align_assign_config_t,
    out: *mut rgdesc_align_assign_out_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out.is_null() {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "out is null");
        }
        let out = unsafe { &mut *out };
        check_header(out.version, out.flags, "assign out")?;
        let reference = load_cloud(reference, "reference")?;
        let mobile = load_cloud(mobile, "mobile")?;
        let config = assign_config(config)?;
        let found = align::assign(reference.cloud(), mobile.cloud(), &config).map_err(map_align)?;
        let count = found.reference.len();
        if count > out.capacity {
            out.count = count;
            return fail(
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!(
                    "the correspondence has {count} pairs and the buffer holds {}",
                    out.capacity
                ),
            );
        }
        let count = write_pairs(
            &found.reference,
            &found.mobile,
            &found.distances,
            out.reference_index,
            out.mobile_index,
            out.distances,
            out.capacity,
        )?;
        out.count = count;
        out.total = found.total;
        Ok(())
    })
}

/// Whether the clouds hold the same atoms within `tolerance`. `rule` 0 is optimal, 1 is index first.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_identical(
    reference: *const rgdesc_align_cloud_t,
    mobile: *const rgdesc_align_cloud_t,
    tolerance: f64,
    rule: u32,
    out: *mut u8,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out.is_null() {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "out is null");
        }
        let reference = load_cloud(reference, "reference")?;
        let mobile = load_cloud(mobile, "mobile")?;
        let rule = match code_of(rule, 2, "rule")? {
            0 => IdentityRule::Optimal,
            _ => IdentityRule::IndexFirst,
        };
        let same = align::identical(reference.cloud(), mobile.cloud(), tolerance, rule)
            .map_err(map_align)?;
        unsafe { *out = u8::from(same) };
        Ok(())
    })
}

/// Matches `mobile` onto `reference`. A null `config` is the default, including `kmax` 1.8.
///
/// A zeroed config fails the version check. A zeroed `fit` inside a versioned
/// match config fails the fit version check. `kmax` 0, once both versions are
/// valid, is `RGDESC_ERR_INVALID_CONFIG` and is not replaced by 1.8.
/// A short buffer sets `count` to the required length and leaves the fit and the index buffers unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_align_match(
    reference: *const rgdesc_align_cloud_t,
    mobile: *const rgdesc_align_cloud_t,
    config: *const rgdesc_align_match_config_t,
    out: *mut rgdesc_align_match_out_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        if out.is_null() {
            return fail(rgdesc_status_t::RGDESC_ERR_NULL, "out is null");
        }
        let out = unsafe { &mut *out };
        check_header(out.version, out.flags, "match out")?;
        let reference = load_cloud(reference, "reference")?;
        let mobile = load_cloud(mobile, "mobile")?;
        let config = match_config(config)?;
        let found = align::match_structures(reference.cloud(), mobile.cloud(), &config)
            .map_err(map_align)?;
        let count = found.correspondence.reference.len();
        if count > out.capacity {
            out.count = count;
            return fail(
                rgdesc_status_t::RGDESC_ERR_DIM_MISMATCH,
                format!(
                    "the correspondence has {count} pairs and the buffer holds {}",
                    out.capacity
                ),
            );
        }
        write_fit(&found.fit, &mut out.fit);
        let count = write_pairs(
            &found.correspondence.reference,
            &found.correspondence.mobile,
            &found.correspondence.distances,
            out.reference_index,
            out.mobile_index,
            out.distances,
            out.capacity,
        )?;
        out.count = count;
        out.hausdorff = found.hausdorff;
        out.evaluated = found.evaluated;
        out.source = match found.source {
            MatchSource::Search => 0,
            MatchSource::FixedOrder => 1,
            _ => 255,
        };
        Ok(())
    })
}
