//! Rigid fits.

use rgsafemath_core::frameops::{
    frame_centered_covariance, frame_centroid, frame_exact_centroid, frame_exact_sum,
    frame_kinetic, frame_rmsd, frame_rotate, frame_sum,
};
use rgsafemath_core::{ExactTripleAcc, Sum2};

use crate::rotation::{
    OrientationKind, PairPoints, axis_angle_matrix, horn, quaternion_from_columns,
    quaternion_matrix, row_mul, scale_point, solve_covariance, sub, top_quaternion, trace_product,
};
use crate::{
    AlignError, Cell, Center, Cloud, Degenerate, FitConfig, Matrix3, Motion, Parity, Periodic,
    Placement, Point, Quaternion, Residual, Scale, Summation, TieRule,
};

pub(crate) const IDENTITY: Matrix3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// How far the clouds determine the rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Orientation {
    /// One rotation is best.
    Determined,
    /// The spin about this unit axis of the reference frame is free.
    Axis(Point),
    /// Every rotation fits equally. The identity is returned.
    Undetermined,
    /// No rotation was sought.
    Fixed,
}

/// A map of the mobile cloud onto the reference:
/// `placed = scale * ((x - mobile_center) R) + reference_center`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Fit {
    /// `R` in row form. Its determinant is -1 when `reflected`.
    pub rotation: Matrix3,
    /// Right-handed unit quaternion `[w, x, y, z]` of `R`, or of `-R` when
    /// `reflected`. A quarter turn about `z` is `[sqrt(1/2), 0, 0, sqrt(1/2)]`.
    pub quaternion: Quaternion,
    /// Whether the map changes handedness.
    pub reflected: bool,
    /// Uniform scale of the mobile cloud.
    pub scale: f64,
    /// Pivot in the reference.
    pub reference_center: Point,
    /// Pivot in the mobile cloud.
    pub mobile_center: Point,
    /// `reference_center - scale * (mobile_center R)`.
    pub translation: Point,
    /// RMSD after the fit.
    pub rmsd: f64,
    /// How far the rotation is determined.
    pub orientation: Orientation,
}

impl Fit {
    pub(crate) fn identity() -> Self {
        Self {
            rotation: IDENTITY,
            quaternion: [1.0, 0.0, 0.0, 0.0],
            reflected: false,
            scale: 1.0,
            reference_center: [0.0; 3],
            mobile_center: [0.0; 3],
            translation: [0.0; 3],
            rmsd: 0.0,
            orientation: Orientation::Undetermined,
        }
    }

    /// The place of the mobile point `x`.
    #[must_use]
    pub fn apply(&self, x: Point) -> Point {
        let d: Point = std::array::from_fn(|k| x[k] - self.mobile_center[k]);
        let r = &self.rotation;
        std::array::from_fn(|k| {
            self.scale * (d[0] * r[0][k] + d[1] * r[1][k] + d[2] * r[2][k])
                + self.reference_center[k]
        })
    }

    /// Writes the places of `mobile` to `out`.
    ///
    /// # Errors
    ///
    /// [`AlignError::Shape`] when the lengths differ.
    pub fn apply_into(&self, mobile: &[Point], out: &mut [Point]) -> Result<(), AlignError> {
        if mobile.len() != out.len() {
            return Err(AlignError::Shape {
                expected: mobile.len(),
                found: out.len(),
            });
        }
        for (slot, &point) in out.iter_mut().zip(mobile) {
            *slot = self.apply(point);
        }
        Ok(())
    }

    /// Moves `mobile` in place.
    pub fn apply_in_place(&self, mobile: &mut [Point]) {
        for point in mobile {
            *point = self.apply(*point);
        }
    }

    /// The same map for column vectors, the transpose of `rotation`.
    #[must_use]
    pub fn column_rotation(&self) -> Matrix3 {
        std::array::from_fn(|row| std::array::from_fn(|col| self.rotation[col][row]))
    }

    /// Writes the distance of each placed atom from its partner.
    ///
    /// A cell on either cloud measures the minimum image distance.
    /// [`Periodic::Rotate`](crate::Periodic::Rotate) stores the pivots of the
    /// unwrapped mobile cloud, so these distances match [`Fit::rmsd`] when
    /// `mobile` is that unwrapped cloud. [`align_into`] writes the placement
    /// of the original coordinates.
    ///
    /// # Errors
    ///
    /// See [`AlignError`].
    pub fn residuals_into<'a, 'b>(
        &self,
        reference: impl Into<Cloud<'a>>,
        mobile: impl Into<Cloud<'b>>,
        out: &mut [f64],
    ) -> Result<(), AlignError> {
        let reference = reference.into();
        let mobile = mobile.into();
        reference.validate()?;
        mobile.validate()?;
        let count = reference.len();
        if mobile.len() != count {
            return Err(AlignError::Shape {
                expected: count,
                found: mobile.len(),
            });
        }
        if out.len() != count {
            return Err(AlignError::Shape {
                expected: count,
                found: out.len(),
            });
        }
        let cell = reference.cell().or(mobile.cell());
        for (index, slot) in out.iter_mut().enumerate() {
            let placed = self.apply(mobile.positions()[index]);
            let delta = delta(reference.positions()[index], placed, cell, cell.is_some());
            *slot = dot(delta, delta).sqrt();
        }
        Ok(())
    }
}

/// Eigenpairs of the Horn matrix, largest first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spectrum {
    /// Eigenvalues.
    pub values: [f64; 4],
    /// `vectors[k]` is the right-handed quaternion of `values[k]`.
    pub vectors: [[f64; 4]; 4],
}

/// Fits `mobile` onto `reference` with atoms paired by index.
///
/// A periodic option applies only when one of the clouds has a cell. Without
/// a cell the fit is free, including under the default
/// [`Periodic::Translate`](crate::Periodic::Translate).
/// [`Parity::Improper`](crate::Parity::Improper) with
/// [`Motion::TranslationOnly`](crate::Motion::TranslationOnly) is refused.
/// Use [`Motion::Rigid`](crate::Motion::Rigid).
/// [`Parity::Improper`](crate::Parity::Improper) with
/// [`Periodic::Translate`](crate::Periodic::Translate) and a cell is refused.
/// Use [`Periodic::Rotate`](crate::Periodic::Rotate).
///
/// # Examples
///
/// ```
/// use rgdesc_align::{FitConfig, fit};
///
/// let reference = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
/// let mobile = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
/// let fitted = fit(&reference, &mobile, &FitConfig::new())?;
/// assert!(fitted.rmsd < 1e-8);
/// # Ok::<(), rgdesc_align::AlignError>(())
/// ```
///
/// # Errors
///
/// See [`AlignError`].
pub fn fit<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &FitConfig,
) -> Result<Fit, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    refuse_improper_translation(config, reference.cell().or(mobile.cell()).is_some())?;
    assemble_fit(reference, mobile, config)
}

/// Fits `mobile` onto `reference` and writes the placed atoms.
///
/// [`Periodic::Rotate`](crate::Periodic::Rotate) unwraps the mobile cloud
/// before applying the map. The pivots stored on the returned fit are the
/// pivots of that unwrapped cloud. [`Placement::NearestImage`](crate::Placement::NearestImage)
/// then snaps each atom to the image nearest its partner.
/// [`Fit::apply`] keeps the single rigid map and does not repeat either
/// per-atom image.
///
/// # Errors
///
/// See [`AlignError`].
pub fn align_into<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &FitConfig,
    out: &mut [Point],
) -> Result<Fit, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    refuse_improper_translation(config, reference.cell().or(mobile.cell()).is_some())?;
    if mobile.len() != out.len() {
        return Err(AlignError::Shape {
            expected: mobile.len(),
            found: out.len(),
        });
    }
    let fit = assemble_fit(reference, mobile, config)?;
    let cell = reference.cell().or(mobile.cell());
    match (config.periodic, cell) {
        (Periodic::Rotate, Some(cell)) => {
            for (slot, (&reference_point, &mobile_point)) in out
                .iter_mut()
                .zip(reference.positions().iter().zip(mobile.positions()))
            {
                let image = cell.displacement(reference_point, mobile_point);
                *slot = fit.apply(add(reference_point, image));
            }
        }
        (Periodic::Translate(Placement::NearestImage), Some(cell)) => {
            for (slot, (&reference_point, &mobile_point)) in out
                .iter_mut()
                .zip(reference.positions().iter().zip(mobile.positions()))
            {
                let shifted = fit.apply(mobile_point);
                *slot = add(reference_point, cell.displacement(reference_point, shifted));
            }
        }
        _ => fit.apply_into(mobile.positions(), out)?,
    }
    Ok(fit)
}

/// Covariance `H[j][k] = sum w r[j] m[k]` about the pivots of `config`.
///
/// This builds no pose. Parity and motion are not read, so
/// [`Parity::Improper`](crate::Parity::Improper) with a translation is
/// accepted here.
///
/// # Errors
///
/// See [`AlignError`].
pub fn covariance<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &FitConfig,
) -> Result<Matrix3, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    let (weights, count, total) = prepare(&reference, &mobile, config)?;
    if count == 0 || total <= 0.0 {
        return match config.degenerate {
            Degenerate::Identity => Ok([[0.0; 3]; 3]),
            Degenerate::Reject if count == 0 => Err(AlignError::Empty),
            Degenerate::Reject => Err(AlignError::ZeroMass),
        };
    }
    let (reference_center, mobile_center) = finite_points(
        reference.positions(),
        mobile.positions(),
        pivots(
            reference.positions(),
            mobile.positions(),
            weights.as_slice(),
            total,
            config.center,
            config.summation,
        ),
    )?;
    finite_points(
        reference.positions(),
        mobile.positions(),
        covariance_of(
            reference.positions(),
            mobile.positions(),
            weights.as_slice(),
            reference_center,
            mobile_center,
            config.summation,
        ),
    )
}

/// Eigenpairs of the Horn matrix of a covariance.
///
/// # Errors
///
/// See [`AlignError`].
pub fn spectrum(covariance: &Matrix3) -> Result<Spectrum, AlignError> {
    let (values, vectors) = horn(covariance)?;
    Ok(Spectrum { values, vectors })
}

/// The right-handed quaternion closest to the identity among tied eigenpairs.
///
/// `vectors[k]` is the right-handed eigenvector of `values[k]`. A negative or
/// NaN `tie` counts as zero.
///
/// # Errors
///
/// See [`AlignError`].
pub fn quaternion_from_spectrum(
    values: &[f64; 4],
    vectors: &[[f64; 4]; 4],
    tie: f64,
) -> Result<Quaternion, AlignError> {
    quaternion_from_columns(values, vectors, tie)
}

/// The right-handed quaternion of the best proper rotation for a covariance.
///
/// # Errors
///
/// See [`AlignError`].
pub fn rotation_from_covariance(covariance: &Matrix3) -> Result<Quaternion, AlignError> {
    top_quaternion(covariance)
}

/// The row form rotation by `angle` radians about `axis`.
///
/// A positive quarter turn about `z` sends `(1, 0, 0)` to `(0, 1, 0)`.
///
/// # Errors
///
/// See [`AlignError`].
pub fn axis_angle(axis: Point, angle: f64) -> Result<Matrix3, AlignError> {
    axis_angle_matrix(axis, angle)
}

/// The weighted centroid of a cloud.
///
/// # Errors
///
/// See [`AlignError`].
pub fn centroid<'a>(
    cloud: impl Into<Cloud<'a>>,
    summation: Summation,
) -> Result<Point, AlignError> {
    let cloud = cloud.into();
    cloud.validate()?;
    let count = cloud.len();
    if count == 0 {
        return Ok([0.0; 3]);
    }
    let ones = [1.0; 32];
    let owned;
    let weights = match cloud.masses() {
        Some(masses) => masses,
        None if count <= 32 => &ones[..count],
        None => {
            owned = vec![1.0; count];
            &owned
        }
    };
    let total = weight_total(weights, summation)?;
    if total <= 0.0 {
        return Err(AlignError::ZeroMass);
    }
    let sum = weighted_sum(cloud.positions(), weights, summation)?;
    Ok(divide(sum, total))
}

/// RMSD of two clouds as given.
///
/// This builds no pose, so [`Parity::Improper`](crate::Parity::Improper)
/// with a translation is accepted. A cell still selects the minimum image.
///
/// # Errors
///
/// See [`AlignError`].
pub fn rmsd<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &FitConfig,
) -> Result<f64, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    let (weights, count, total) = prepare(&reference, &mobile, config)?;
    if count == 0 {
        return Ok(0.0);
    }
    let cell = active_cell(&reference, &mobile, config.periodic);
    finite_points(
        reference.positions(),
        mobile.positions(),
        root_mean_square(
            reference.positions(),
            mobile.positions(),
            weights.as_slice(),
            total,
            cell,
            cell.is_some(),
            config.residual,
            config.summation,
            |point| point,
        ),
    )
}

fn finite_points<T>(
    reference: &[Point],
    mobile: &[Point],
    result: Result<T, AlignError>,
) -> Result<T, AlignError> {
    match result {
        Err(AlignError::Overflow)
            if reference
                .as_flattened()
                .iter()
                .chain(mobile.as_flattened())
                .any(|value| !value.is_finite()) =>
        {
            Err(AlignError::NotFinite)
        }
        other => other,
    }
}

/// RMSD of `mobile` after its fit onto `reference`.
///
/// # Errors
///
/// See [`AlignError`].
pub fn aligned_rmsd<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &FitConfig,
) -> Result<f64, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    refuse_improper_translation(config, reference.cell().or(mobile.cell()).is_some())?;
    Ok(assemble_fit(reference, mobile, config)?.rmsd)
}

/// The row form rotation of a right-handed quaternion.
///
/// The input is normalised. `[sqrt(1/2), 0, 0, sqrt(1/2)]` and any positive
/// finite multiple of it are a positive quarter turn about `z`, the same map
/// as [`axis_angle`]. Each component is divided by the largest absolute
/// component before the Euclidean norm, so a huge or tiny finite quaternion
/// keeps that map. A zero quaternion returns a matrix of `NaN`. A non-finite
/// component returns a matrix of `NaN`.
#[must_use]
pub fn quaternion_to_matrix(q: Quaternion) -> Matrix3 {
    if q.iter().any(|component| !component.is_finite()) {
        return [[f64::NAN; 3]; 3];
    }
    let largest = q
        .iter()
        .fold(0.0_f64, |largest, component| largest.max(component.abs()));
    if largest == 0.0 {
        return [[f64::NAN; 3]; 3];
    }
    let reduced = q.map(|component| component / largest);
    let square = reduced[0] * reduced[0]
        + reduced[1] * reduced[1]
        + reduced[2] * reduced[2]
        + reduced[3] * reduced[3];
    let scale = square.sqrt().recip();
    quaternion_matrix(reduced.map(|component| component * scale))
}

/// A pure translation cannot change handedness.
///
/// `cell_present` is the same test as the translation branch: a cell on
/// either cloud. [`rmsd`] and [`covariance`] do not call this.
/// [`PairMode::Direct`](crate::PairMode::Direct) does not call this.
/// [`Motion::TranslationOnly`] is named when that option is set.
/// A periodic translation with a cell is named otherwise.
pub(crate) fn refuse_improper_translation(
    config: &FitConfig,
    cell_present: bool,
) -> Result<(), AlignError> {
    if config.parity != Parity::Improper {
        return Ok(());
    }
    if config.motion == Motion::TranslationOnly {
        return Err(AlignError::Config(
            "Parity::Improper with Motion::TranslationOnly; use Motion::Rigid",
        ));
    }
    if cell_present && matches!(config.periodic, Periodic::Translate(_)) {
        return Err(AlignError::Config(
            "Parity::Improper with Periodic::Translate and a cell; use Periodic::Rotate",
        ));
    }
    Ok(())
}

fn assemble_fit<'a, 'b>(
    reference: impl Into<Cloud<'a>>,
    mobile: impl Into<Cloud<'b>>,
    config: &FitConfig,
) -> Result<Fit, AlignError> {
    let reference = reference.into();
    let mobile = mobile.into();
    let (weights, count, total) = prepare(&reference, &mobile, config)?;
    if count == 0 || total <= 0.0 {
        return match config.degenerate {
            Degenerate::Identity => Ok(Fit::identity()),
            Degenerate::Reject if count == 0 => Err(AlignError::Empty),
            Degenerate::Reject => Err(AlignError::ZeroMass),
        };
    }
    let cell = reference.cell().or(mobile.cell());
    solve(
        reference.positions(),
        mobile.positions(),
        weights.as_slice(),
        total,
        cell,
        config,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn solve(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Option<Cell>,
    config: &FitConfig,
    scaled: bool,
) -> Result<Fit, AlignError> {
    match solve_finite(reference, mobile, weights, total, cell, config) {
        Err(AlignError::Overflow) if !scaled => {
            match magnitude_shift(reference, mobile, config, cell) {
                Magnitude::NonFinite => Err(AlignError::NotFinite),
                Magnitude::Shift(shift) => {
                    solve_scaled(reference, mobile, weights, total, cell, config, shift)
                }
                Magnitude::InRange => Err(AlignError::Overflow),
            }
        }
        other => other,
    }
}

enum Magnitude {
    InRange,
    NonFinite,
    Shift(i32),
}

/// Largest exponent left on the unscaled path.
///
/// A product of two such coordinates is at most `2^400`, so the sums that
/// follow stay finite. The fit measures this exponent when a product
/// overflows or a covariance entry sits outside twice the band. The decision
/// uses the largest component.
const SCALE_BAND: i32 = 200;

fn magnitude_shift(
    reference: &[Point],
    mobile: &[Point],
    config: &FitConfig,
    cell: Option<Cell>,
) -> Magnitude {
    let high = largest_exponent(reference, mobile, config, cell);
    if high == i32::MAX {
        return Magnitude::NonFinite;
    }
    if high == i32::MIN || (-SCALE_BAND..=SCALE_BAND).contains(&high) {
        return Magnitude::InRange;
    }
    Magnitude::Shift(-high)
}

fn largest_exponent(
    reference: &[Point],
    mobile: &[Point],
    config: &FitConfig,
    cell: Option<Cell>,
) -> i32 {
    let mut bits = 0_u64;
    absorb(&mut bits, reference.as_flattened());
    absorb(&mut bits, mobile.as_flattened());
    if let Center::Fixed {
        reference: pivot_reference,
        mobile: pivot_mobile,
    } = config.center
    {
        absorb(&mut bits, &pivot_reference);
        absorb(&mut bits, &pivot_mobile);
    }
    if !matches!(config.periodic, Periodic::Ignore)
        && let Some(cell) = cell
    {
        for row in cell.vectors() {
            absorb(&mut bits, &row);
        }
    }
    binary_exponent(f64::from_bits(bits))
}

/// A covariance outside twice [`SCALE_BAND`] is a magnitude the unscaled path drops.
///
/// Nine exponents decide the ordinary path. A product of two coordinates
/// inside the band has exponent at most 400, so an entry outside that range
/// is scaled when the coordinates themselves sit outside the band. A zero
/// covariance still asks for the coordinate exponent, and a cloud inside the
/// band stays unscaled.
fn covariance_needs_scale(
    covariance: &Matrix3,
    reference: &[Point],
    mobile: &[Point],
    config: &FitConfig,
) -> bool {
    let mut peak = 0.0_f64;
    for value in covariance.as_flattened() {
        peak = peak.max(value.abs());
    }
    if peak > 0.0 {
        let exponent = binary_exponent(peak);
        let limit = SCALE_BAND.saturating_mul(2);
        if exponent > -limit && exponent < limit {
            return false;
        }
    }
    matches!(
        magnitude_shift(reference, mobile, config, None),
        Magnitude::Shift(_)
    )
}

fn absorb(bits: &mut u64, values: &[f64]) {
    for value in values {
        *bits = (*bits).max(value.to_bits() & 0x7fff_ffff_ffff_ffff);
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_scaled(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Option<Cell>,
    config: &FitConfig,
    shift: i32,
) -> Result<Fit, AlignError> {
    let count = reference.len();
    let mut reference_stack = [[0.0; 3]; 32];
    let mut mobile_stack = [[0.0; 3]; 32];
    let reference_owned;
    let mobile_owned;
    let (reference, mobile) = if count <= 32 {
        scale_into(reference, shift, &mut reference_stack);
        scale_into(mobile, shift, &mut mobile_stack);
        (&reference_stack[..count], &mobile_stack[..count])
    } else {
        reference_owned = scale_vec(reference, shift);
        mobile_owned = scale_vec(mobile, shift);
        (reference_owned.as_slice(), mobile_owned.as_slice())
    };
    // `Ignore` does not read the cell. Scaling it can push a usable lattice
    // under the minimum determinant and fail a fit that would otherwise succeed.
    let cell = match cell {
        Some(cell) if !matches!(config.periodic, Periodic::Ignore) => {
            Some(scale_cell(cell, shift)?)
        }
        _ => None,
    };
    let config = scale_rank_point(&scale_fixed_center(config, shift), shift);
    let mut fit = solve(reference, mobile, weights, total, cell, &config, true)?;
    fit.reference_center = restore_point(fit.reference_center, shift)?;
    fit.mobile_center = restore_point(fit.mobile_center, shift)?;
    fit.rmsd = restore_length(fit.rmsd, shift)?;
    fit.translation = translation(
        fit.scale,
        &fit.rotation,
        fit.mobile_center,
        fit.reference_center,
    );
    if !fit.translation.iter().copied().all(f64::is_finite) {
        return Err(AlignError::Overflow);
    }
    Ok(fit)
}

/// `H` scales by the square of the coordinate factor, and an absolute
/// singular-value threshold scales with it. The axis ratio is dimensionless.
fn scale_rank_point(config: &FitConfig, shift: i32) -> FitConfig {
    let TieRule::Rank { point, axis } = config.tie else {
        return *config;
    };
    config.with_tie(TieRule::Rank {
        point: mul_pow2(point, shift.saturating_mul(2)),
        axis,
    })
}

fn scale_fixed_center(config: &FitConfig, shift: i32) -> FitConfig {
    match config.center {
        Center::Fixed { reference, mobile } => config.with_center(Center::Fixed {
            reference: scale_point_pow2(reference, shift),
            mobile: scale_point_pow2(mobile, shift),
        }),
        _ => *config,
    }
}

fn restore_point(point: Point, shift: i32) -> Result<Point, AlignError> {
    let restored = scale_point_pow2(point, -shift);
    if restored.iter().copied().all(f64::is_finite) {
        Ok(restored)
    } else {
        Err(AlignError::Overflow)
    }
}

fn restore_length(length: f64, shift: i32) -> Result<f64, AlignError> {
    let restored = mul_pow2(length, -shift);
    if restored.is_finite() {
        Ok(restored)
    } else {
        Err(AlignError::Overflow)
    }
}

fn solve_finite(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Option<Cell>,
    config: &FitConfig,
) -> Result<Fit, AlignError> {
    match (config.periodic, cell) {
        (Periodic::Translate(placement), Some(cell)) => {
            translate(reference, mobile, weights, total, cell, placement, config)
        }
        (Periodic::Rotate, Some(cell)) => {
            let count = reference.len();
            let mut stack = [[0.0; 3]; 32];
            let owned;
            let unwrapped: &[Point] = if count <= 32 {
                for (slot, (&reference_point, &mobile_point)) in stack
                    .iter_mut()
                    .zip(reference.iter().zip(mobile))
                    .take(count)
                {
                    *slot = add(
                        reference_point,
                        cell.displacement(reference_point, mobile_point),
                    );
                }
                &stack[..count]
            } else {
                owned = reference
                    .iter()
                    .zip(mobile)
                    .map(|(&reference_point, &mobile_point)| {
                        add(
                            reference_point,
                            cell.displacement(reference_point, mobile_point),
                        )
                    })
                    .collect::<Vec<_>>();
                &owned
            };
            let mut free = *config;
            free.periodic = Periodic::Ignore;
            solve_finite(reference, unwrapped, weights, total, None, &free)
        }
        _ => match config.motion {
            Motion::TranslationOnly => rigid_translation(reference, mobile, weights, total, config),
            Motion::Rigid => rigid(reference, mobile, weights, total, config),
        },
    }
}

fn translate(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Cell,
    _placement: Placement,
    config: &FitConfig,
) -> Result<Fit, AlignError> {
    let shift = mean_displacement(reference, mobile, weights, total, cell, config.summation)?;
    let reference_center = scale_point(-1.0, shift);
    let mobile_center = [0.0; 3];
    let rotation = IDENTITY;
    let rmsd = root_mean_square(
        reference,
        mobile,
        weights,
        total,
        Some(cell),
        true,
        config.residual,
        config.summation,
        |point| add(point, reference_center),
    )?;
    Ok(pack(
        rotation,
        [1.0, 0.0, 0.0, 0.0],
        false,
        1.0,
        reference_center,
        mobile_center,
        rmsd,
        Orientation::Fixed,
    ))
}

fn rigid_translation(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    config: &FitConfig,
) -> Result<Fit, AlignError> {
    let (reference_center, mobile_center) = pivots(
        reference,
        mobile,
        weights,
        total,
        config.center,
        config.summation,
    )?;
    let covariance = covariance_of(
        reference,
        mobile,
        weights,
        reference_center,
        mobile_center,
        config.summation,
    )?;
    if covariance_needs_scale(&covariance, reference, mobile, config) {
        return Err(AlignError::Overflow);
    }
    let reference_moment = moment(reference, weights, reference_center, config.summation)?;
    let mobile_moment = moment(mobile, weights, mobile_center, config.summation)?;
    let score = covariance[0][0] + covariance[1][1] + covariance[2][2];
    let scale = uniform_scale(config.scale, score, reference_moment, mobile_moment)?;
    let rmsd = placed_rmsd(
        reference,
        mobile,
        weights,
        total,
        None,
        config,
        scale,
        &IDENTITY,
        reference_center,
        mobile_center,
    )?;
    Ok(pack(
        IDENTITY,
        [1.0, 0.0, 0.0, 0.0],
        false,
        scale,
        reference_center,
        mobile_center,
        rmsd,
        Orientation::Fixed,
    ))
}

fn rigid(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    config: &FitConfig,
) -> Result<Fit, AlignError> {
    let (reference_center, mobile_center) = pivots(
        reference,
        mobile,
        weights,
        total,
        config.center,
        config.summation,
    )?;
    let covariance = covariance_of(
        reference,
        mobile,
        weights,
        reference_center,
        mobile_center,
        config.summation,
    )?;
    if covariance_needs_scale(&covariance, reference, mobile, config) {
        return Err(AlignError::Overflow);
    }
    let points = PairPoints {
        reference,
        mobile,
        weights,
        reference_center,
        mobile_center,
    };
    let solved = solve_covariance(
        &covariance,
        points,
        config.tie,
        config.parity,
        config.summation,
        config.solver,
    )?;
    let need_moments = !matches!(config.scale, Scale::Fixed);
    let (reference_moment, mobile_moment) = if need_moments {
        (
            moment(reference, weights, reference_center, config.summation)?,
            moment(mobile, weights, mobile_center, config.summation)?,
        )
    } else {
        (0.0, 0.0)
    };
    let score = if solved.score.is_finite() {
        solved.score
    } else {
        trace_product(&covariance, &solved.rotation)
    };
    let scale = uniform_scale(config.scale, score, reference_moment, mobile_moment)?;
    let rmsd = placed_rmsd(
        reference,
        mobile,
        weights,
        total,
        None,
        config,
        scale,
        &solved.rotation,
        reference_center,
        mobile_center,
    )?;
    Ok(pack(
        solved.rotation,
        solved.quaternion,
        solved.reflected,
        scale,
        reference_center,
        mobile_center,
        rmsd,
        map_orientation(solved.orientation),
    ))
}

#[allow(clippy::too_many_arguments)]
fn placed_rmsd(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Option<Cell>,
    config: &FitConfig,
    scale: f64,
    rotation: &Matrix3,
    reference_center: Point,
    mobile_center: Point,
) -> Result<f64, AlignError> {
    if cell.is_none() && config.summation == Summation::Compensated {
        return placed_kernel(
            reference,
            mobile,
            weights,
            total,
            config.residual,
            scale,
            rotation,
            reference_center,
            mobile_center,
        );
    }
    root_mean_square(
        reference,
        mobile,
        weights,
        total,
        cell,
        false,
        config.residual,
        config.summation,
        |point| {
            let centered = sub(point, mobile_center);
            let turned = row_mul(centered, rotation);
            add(scale_point(scale, turned), reference_center)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn placed_kernel(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    residual: Residual,
    scale: f64,
    rotation: &Matrix3,
    reference_center: Point,
    mobile_center: Point,
) -> Result<f64, AlignError> {
    let n = mobile.len();
    if n <= 32 {
        let mut placed = [[0.0; 3]; 32];
        write_placed(
            mobile,
            rotation,
            scale,
            mobile_center,
            reference_center,
            &mut placed[..n],
        );
        kernel_rmsd(reference, &placed[..n], weights, total, residual)
    } else {
        let mut placed = vec![[0.0; 3]; n];
        write_placed(
            mobile,
            rotation,
            scale,
            mobile_center,
            reference_center,
            &mut placed,
        );
        kernel_rmsd(reference, &placed, weights, total, residual)
    }
}

fn write_placed(
    mobile: &[Point],
    rotation: &Matrix3,
    scale: f64,
    mobile_center: Point,
    reference_center: Point,
    out: &mut [Point],
) {
    if scale.to_bits() == 1.0_f64.to_bits() {
        frame_rotate(mobile, rotation, mobile_center, reference_center, out);
    } else {
        frame_rotate(mobile, rotation, mobile_center, [0.0; 3], out);
        for point in out {
            *point = add(scale_point(scale, *point), reference_center);
        }
    }
}

fn kernel_rmsd(
    reference: &[Point],
    placed: &[Point],
    weights: &[f64],
    total: f64,
    residual: Residual,
) -> Result<f64, AlignError> {
    let rmsd = if residual == Residual::Unweighted || one_weight(weights) {
        frame_rmsd(reference, placed)
    } else {
        weighted_rmsd(reference, placed, weights, total)?
    };
    if rmsd.is_finite() {
        Ok(rmsd)
    } else {
        Err(AlignError::Overflow)
    }
}

fn weighted_rmsd(
    reference: &[Point],
    placed: &[Point],
    weights: &[f64],
    total: f64,
) -> Result<f64, AlignError> {
    if total <= 0.0 || !total.is_finite() {
        return Err(AlignError::Overflow);
    }
    let n = reference.len();
    let square = if n <= 32 {
        let mut diffs = [[0.0; 3]; 32];
        for (slot, (left, right)) in diffs.iter_mut().zip(reference.iter().zip(placed)) {
            *slot = sub(*left, *right);
        }
        2.0 * frame_kinetic(weights, &diffs[..n])
    } else {
        let diffs: Vec<Point> = reference
            .iter()
            .zip(placed)
            .map(|(left, right)| sub(*left, *right))
            .collect();
        2.0 * frame_kinetic(weights, &diffs)
    };
    Ok((square / total).sqrt())
}

fn one_weight(weights: &[f64]) -> bool {
    match weights.first() {
        Some(first) => weights
            .iter()
            .all(|weight| weight.to_bits() == first.to_bits()),
        None => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn pack(
    rotation: Matrix3,
    quaternion: Quaternion,
    reflected: bool,
    scale: f64,
    reference_center: Point,
    mobile_center: Point,
    rmsd: f64,
    orientation: Orientation,
) -> Fit {
    Fit {
        rotation,
        quaternion,
        reflected,
        scale,
        reference_center,
        mobile_center,
        translation: translation(scale, &rotation, mobile_center, reference_center),
        rmsd,
        orientation,
    }
}

fn translation(
    scale: f64,
    rotation: &Matrix3,
    mobile_center: Point,
    reference_center: Point,
) -> Point {
    sub(
        reference_center,
        scale_point(scale, row_mul(mobile_center, rotation)),
    )
}

fn map_orientation(kind: OrientationKind) -> Orientation {
    match kind {
        OrientationKind::Determined => Orientation::Determined,
        OrientationKind::Axis(axis) if axis.iter().copied().all(f64::is_finite) => {
            Orientation::Axis(axis)
        }
        OrientationKind::Axis(_) => Orientation::Undetermined,
        OrientationKind::Undetermined => Orientation::Undetermined,
    }
}

fn prepare(
    reference: &Cloud<'_>,
    mobile: &Cloud<'_>,
    config: &FitConfig,
) -> Result<(Weights, usize, f64), AlignError> {
    reference.validate_shape()?;
    mobile.validate_shape()?;
    let count = reference.len();
    if mobile.len() != count {
        return Err(AlignError::Shape {
            expected: count,
            found: mobile.len(),
        });
    }
    if reference.species().is_some() != mobile.species().is_some() {
        return Err(AlignError::Species);
    }
    let shared = shared_masses(reference.masses(), mobile.masses())?;
    let weights = match shared {
        Some(table) => Weights::copied(table),
        None => Weights::ones(count),
    };
    let total = if count == 0 {
        0.0
    } else {
        weight_total(weights.as_slice(), config.summation)?
    };
    Ok((weights, count, total))
}

fn shared_masses<'a>(
    reference: Option<&'a [f64]>,
    mobile: Option<&'a [f64]>,
) -> Result<Option<&'a [f64]>, AlignError> {
    match (reference, mobile) {
        (Some(left), Some(right)) => {
            let same = left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| left.to_bits() == right.to_bits());
            if same {
                Ok(Some(left))
            } else {
                Err(AlignError::Config("the mass tables differ"))
            }
        }
        (Some(table), None) | (None, Some(table)) => Ok(Some(table)),
        (None, None) => Ok(None),
    }
}

// The stack array keeps a fit of at most 32 atoms off the heap.
#[allow(clippy::large_enum_variant)]
enum Weights {
    Stack([f64; 32], usize),
    Owned(Vec<f64>),
}

impl Weights {
    fn ones(count: usize) -> Self {
        if count <= 32 {
            Self::Stack([1.0; 32], count)
        } else {
            Self::Owned(vec![1.0; count])
        }
    }

    fn copied(table: &[f64]) -> Self {
        if table.len() <= 32 {
            let mut stack = [0.0; 32];
            stack[..table.len()].copy_from_slice(table);
            Self::Stack(stack, table.len())
        } else {
            Self::Owned(table.to_vec())
        }
    }

    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Stack(table, count) => &table[..*count],
            Self::Owned(table) => table,
        }
    }
}

fn weight_total(weights: &[f64], summation: Summation) -> Result<f64, AlignError> {
    let total = match summation {
        Summation::Compensated => frame_sum(weights),
        Summation::Exact => frame_exact_sum(weights),
    };
    if total.is_finite() {
        Ok(total)
    } else {
        Err(AlignError::Overflow)
    }
}

fn pivots(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    center: Center,
    summation: Summation,
) -> Result<(Point, Point), AlignError> {
    match center {
        Center::Origin => Ok(([0.0; 3], [0.0; 3])),
        Center::Fixed { reference, mobile } => {
            if reference
                .iter()
                .chain(mobile.iter())
                .copied()
                .all(f64::is_finite)
            {
                Ok((reference, mobile))
            } else {
                Err(AlignError::NotFinite)
            }
        }
        Center::Centroid => Ok((
            divide(weighted_sum(reference, weights, summation)?, total),
            divide(weighted_sum(mobile, weights, summation)?, total),
        )),
    }
}

fn weighted_sum(
    points: &[Point],
    weights: &[f64],
    summation: Summation,
) -> Result<Point, AlignError> {
    let sum = match summation {
        Summation::Compensated => frame_centroid(points, weights),
        Summation::Exact => frame_exact_centroid(points, weights),
    };
    if sum.iter().copied().all(f64::is_finite) {
        Ok(sum)
    } else {
        Err(AlignError::Overflow)
    }
}

fn divide(sum: Point, total: f64) -> Point {
    scale_point(1.0 / total, sum)
}

fn covariance_of(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    reference_center: Point,
    mobile_center: Point,
    summation: Summation,
) -> Result<Matrix3, AlignError> {
    let matrix = match summation {
        Summation::Compensated => {
            frame_centered_covariance(reference, mobile, weights, reference_center, mobile_center)
        }
        Summation::Exact => {
            exact_covariance(reference, mobile, weights, reference_center, mobile_center)
        }
    };
    if matrix.as_flattened().iter().copied().all(f64::is_finite) {
        Ok(matrix)
    } else {
        Err(AlignError::Overflow)
    }
}

fn exact_covariance(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    reference_center: Point,
    mobile_center: Point,
) -> Matrix3 {
    let mut matrix = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            let mut sum = ExactTripleAcc::new();
            for ((&reference_point, &mobile_point), &weight) in
                reference.iter().zip(mobile).zip(weights)
            {
                sum.add_prod3(
                    weight,
                    reference_point[row] - reference_center[row],
                    mobile_point[col] - mobile_center[col],
                );
            }
            matrix[row][col] = sum.finalize();
        }
    }
    matrix
}

fn moment(
    points: &[Point],
    weights: &[f64],
    center: Point,
    summation: Summation,
) -> Result<f64, AlignError> {
    let value = match summation {
        Summation::Compensated => kinetic_moment(points, weights, center)?,
        Summation::Exact => {
            let mut exact = ExactTripleAcc::new();
            for (point, &weight) in points.iter().zip(weights) {
                let delta = sub(*point, center);
                exact.add_prod3(weight, delta[0], delta[0]);
                exact.add_prod3(weight, delta[1], delta[1]);
                exact.add_prod3(weight, delta[2], delta[2]);
            }
            exact.finalize()
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AlignError::Overflow)
    }
}

fn kinetic_moment(points: &[Point], weights: &[f64], center: Point) -> Result<f64, AlignError> {
    let n = points.len();
    let twice = if n <= 32 {
        let mut centered = [[0.0; 3]; 32];
        for (slot, point) in centered.iter_mut().zip(points) {
            *slot = sub(*point, center);
        }
        2.0 * frame_kinetic(weights, &centered[..n])
    } else {
        let centered: Vec<Point> = points.iter().map(|point| sub(*point, center)).collect();
        2.0 * frame_kinetic(weights, &centered)
    };
    if twice.is_finite() {
        Ok(twice)
    } else {
        Err(AlignError::Overflow)
    }
}

fn uniform_scale(
    scale: Scale,
    score: f64,
    reference_moment: f64,
    mobile_moment: f64,
) -> Result<f64, AlignError> {
    let value = match scale {
        Scale::Fixed => 1.0,
        Scale::LeastSquares => {
            if mobile_moment == 0.0 {
                1.0
            } else {
                score / mobile_moment
            }
        }
        Scale::Symmetric => {
            if mobile_moment == 0.0 {
                1.0
            } else {
                (reference_moment / mobile_moment).sqrt()
            }
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AlignError::Overflow)
    }
}

fn mean_displacement(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Cell,
    summation: Summation,
) -> Result<Point, AlignError> {
    let mut compensated = [Sum2::new(); 3];
    let mut exact = [ExactTripleAcc::new(); 3];
    for ((&reference_point, &mobile_point), &weight) in reference.iter().zip(mobile).zip(weights) {
        let image = cell.displacement(reference_point, mobile_point);
        for axis in 0..3 {
            match summation {
                Summation::Compensated => compensated[axis].add_prod(weight, image[axis]),
                Summation::Exact => exact[axis].add_prod(weight, image[axis]),
            }
        }
    }
    let sum = match summation {
        Summation::Compensated => compensated.map(|sum| sum.value()),
        Summation::Exact => exact.map(|sum| sum.finalize()),
    };
    if !sum.iter().copied().all(f64::is_finite) {
        return Err(AlignError::Overflow);
    }
    Ok(divide(sum, total))
}

#[allow(clippy::too_many_arguments)]
fn root_mean_square(
    reference: &[Point],
    mobile: &[Point],
    weights: &[f64],
    total: f64,
    cell: Option<Cell>,
    minimum_image: bool,
    residual: Residual,
    summation: Summation,
    place: impl Fn(Point) -> Point,
) -> Result<f64, AlignError> {
    let mut weighted = Sum2::new();
    let mut plain = Sum2::new();
    let mut weighted_exact = ExactTripleAcc::new();
    let mut plain_exact = ExactTripleAcc::new();
    for (index, (&reference_point, &mobile_point)) in reference.iter().zip(mobile).enumerate() {
        let placed = place(mobile_point);
        let delta = delta(reference_point, placed, cell, minimum_image);
        let square = dot(delta, delta);
        match summation {
            Summation::Compensated => {
                weighted.add_prod(weights[index], square);
                plain.add(square);
            }
            Summation::Exact => {
                weighted_exact.add_prod(weights[index], square);
                plain_exact.add(square);
            }
        }
    }
    let (weighted, plain) = match summation {
        Summation::Compensated => (weighted.value(), plain.value()),
        Summation::Exact => (weighted_exact.finalize(), plain_exact.finalize()),
    };
    if !weighted.is_finite() || !plain.is_finite() {
        return Err(AlignError::Overflow);
    }
    let mean = match residual {
        Residual::Weighted => {
            if total > 0.0 {
                weighted / total
            } else {
                0.0
            }
        }
        Residual::Unweighted => plain / reference.len() as f64,
    };
    if mean.is_finite() {
        Ok(mean.max(0.0).sqrt())
    } else {
        Err(AlignError::Overflow)
    }
}

fn delta(reference: Point, placed: Point, cell: Option<Cell>, minimum_image: bool) -> Point {
    match cell {
        Some(cell) if minimum_image => cell.displacement(reference, placed),
        _ => sub(placed, reference),
    }
}

fn active_cell<'a>(
    reference: &'a Cloud<'a>,
    mobile: &'a Cloud<'a>,
    periodic: Periodic,
) -> Option<Cell> {
    match periodic {
        Periodic::Ignore => None,
        _ => reference.cell().or(mobile.cell()),
    }
}

fn add(left: Point, right: Point) -> Point {
    std::array::from_fn(|axis| left[axis] + right[axis])
}

fn dot(left: Point, right: Point) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn scale_into(points: &[Point], shift: i32, out: &mut [Point; 32]) {
    for (slot, point) in out.iter_mut().zip(points) {
        *slot = scale_point_pow2(*point, shift);
    }
}

fn scale_vec(points: &[Point], shift: i32) -> Vec<Point> {
    points
        .iter()
        .copied()
        .map(|point| scale_point_pow2(point, shift))
        .collect()
}

fn scale_point_pow2(point: Point, shift: i32) -> Point {
    point.map(|component| mul_pow2(component, shift))
}

fn scale_cell(cell: Cell, shift: i32) -> Result<Cell, AlignError> {
    let vectors = cell
        .vectors()
        .map(|row| row.map(|entry| mul_pow2(entry, shift)));
    if !vectors.as_flattened().iter().copied().all(f64::is_finite) {
        return Err(AlignError::Overflow);
    }
    Cell::new(vectors, cell.periodic()).map_err(|_| AlignError::Overflow)
}

/// Multiply by `2^shift`, splitting the factor so every step is a normal power of two.
fn mul_pow2(mut value: f64, mut shift: i32) -> f64 {
    while shift != 0 && value != 0.0 && value.is_finite() {
        let step = shift.clamp(-900, 900);
        value *= pow2(step);
        shift -= step;
    }
    value
}

fn binary_exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        let fraction = bits & ((1_u64 << 52) - 1);
        if fraction == 0 {
            return i32::MIN;
        }
        let index = 63 - fraction.leading_zeros() as i32;
        return index - 1074;
    }
    if biased == 0x7ff {
        return i32::MAX;
    }
    biased - 1023
}

fn pow2(exponent: i32) -> f64 {
    if !(-1022..=1023).contains(&exponent) {
        return 0.0;
    }
    f64::from_bits(((exponent + 1023) as u64) << 52)
}
