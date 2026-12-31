//! Rotations, tie breaking and the rank rules of a rigid fit.
//!
//! `H[j][k] = sum_i w_i r_i[j] m_i[k]` with the reference first. The solver
//! returns the row form `R` of `placed = m R`. The stored quaternion is
//! right-handed and has a non-negative scalar. `q` and `-q` are the same
//! rotation. `frame_horn_spectrum` and `frame_quaternion_rotation` use the
//! conjugate of this quaternion, so each of those calls conjugates.

use rgsafemath_core::frameops::{
    frame_horn_spectrum, frame_kabsch_rotation, frame_quaternion_rotation, frame_singular_values,
    frame_symmetric_eigen,
};
use rgsafemath_core::{
    ExactTripleAcc, Sum2, gamma, hypot_certified, sincos_certified, unit_roundoff,
};

use crate::{AlignError, Matrix3, Parity, Point, Quaternion, RotationSolver, Summation, TieRule};

pub(crate) const IDENTITY: Matrix3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Relative width of [`TieRule::NearestIdentity`], as in the rigid fit it follows.
const NEAR_TIE: f64 = 1e-3;

/// A solved rotation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Solved {
    pub rotation: Matrix3,
    pub quaternion: Quaternion,
    pub reflected: bool,
    pub orientation: OrientationKind,
    /// `trace(H R)` of the original covariance. The scale divides by this.
    pub score: f64,
}

/// How the rotation was fixed.
#[derive(Clone, Copy, Debug)]
pub(crate) enum OrientationKind {
    Determined,
    Axis(Point),
    Undetermined,
}

pub(crate) fn row_mul(point: Point, rotation: &Matrix3) -> Point {
    std::array::from_fn(|k| {
        point[0] * rotation[0][k] + point[1] * rotation[1][k] + point[2] * rotation[2][k]
    })
}

pub(crate) fn add(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| a[k] + b[k])
}

pub(crate) fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| a[k] - b[k])
}

pub(crate) fn scale_point(scale: f64, point: Point) -> Point {
    point.map(|component| component * scale)
}

pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn norm3(point: Point) -> f64 {
    hypot_certified(hypot_certified(point[0], point[1]), point[2])
}

fn unit3(point: Point) -> Option<Point> {
    let length = norm3(point);
    (length.is_finite() && length > 0.0).then(|| scale_point(1.0 / length, point))
}

pub(crate) fn det3(matrix: &Matrix3) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

fn transpose(matrix: Matrix3) -> Matrix3 {
    std::array::from_fn(|row| std::array::from_fn(|col| matrix[col][row]))
}

fn negate(matrix: Matrix3) -> Matrix3 {
    matrix.map(|row| row.map(|entry| -entry))
}

pub(crate) fn trace_product(covariance: &Matrix3, rotation: &Matrix3) -> f64 {
    let mut score = 0.0;
    for row in 0..3 {
        for col in 0..3 {
            score += covariance[row][col] * rotation[col][row];
        }
    }
    score
}

/// Row form rotation by `angle` about `axis`. A positive quarter turn about `z`
/// sends `(1, 0, 0)` to `(0, 1, 0)`.
pub(crate) fn axis_angle_matrix(axis: Point, angle: f64) -> Result<Matrix3, AlignError> {
    if !axis.iter().copied().all(f64::is_finite) || !angle.is_finite() {
        return Err(AlignError::NotFinite);
    }
    let length = norm3(axis);
    if length <= 0.0 || !length.is_finite() {
        return Err(AlignError::Config("the axis has length zero"));
    }
    let (sine, cosine) = sincos_certified(angle);
    let [rx, ry, rz] = scale_point(1.0 / length, axis);
    let one_minus = 1.0 - cosine;
    Ok([
        [
            one_minus * rx * rx + cosine,
            one_minus * ry * rx + rz * sine,
            one_minus * rz * rx - ry * sine,
        ],
        [
            one_minus * rx * ry - rz * sine,
            one_minus * ry * ry + cosine,
            one_minus * rz * ry + rx * sine,
        ],
        [
            one_minus * rx * rz + ry * sine,
            one_minus * ry * rz - rx * sine,
            one_minus * rz * rz + cosine,
        ],
    ])
}

/// Quaternion of a row form rotation, scalar non-negative.
pub(crate) fn matrix_to_quaternion(rotation: &Matrix3) -> Result<Quaternion, AlignError> {
    if !rotation.as_flattened().iter().copied().all(f64::is_finite) {
        return Err(AlignError::NotFinite);
    }
    let [r00, r01, r02] = rotation[0];
    let [r10, r11, r12] = rotation[1];
    let [r20, r21, r22] = rotation[2];
    let trace = r00 + r11 + r22;
    let quaternion = if trace > 0.0 {
        let scale = (trace + 1.0).sqrt() * 2.0;
        [
            0.25 * scale,
            (r21 - r12) / scale,
            (r02 - r20) / scale,
            (r10 - r01) / scale,
        ]
    } else if r00 > r11 && r00 > r22 {
        let scale = (1.0 + r00 - r11 - r22).sqrt() * 2.0;
        [
            (r21 - r12) / scale,
            0.25 * scale,
            (r01 + r10) / scale,
            (r02 + r20) / scale,
        ]
    } else if r11 > r22 {
        let scale = (1.0 + r11 - r00 - r22).sqrt() * 2.0;
        [
            (r02 - r20) / scale,
            (r01 + r10) / scale,
            0.25 * scale,
            (r12 + r21) / scale,
        ]
    } else {
        let scale = (1.0 + r22 - r00 - r11).sqrt() * 2.0;
        [
            (r10 - r01) / scale,
            (r02 + r20) / scale,
            (r12 + r21) / scale,
            0.25 * scale,
        ]
    };
    unit_quaternion(quaternion)
        .map(conjugate_quaternion)
        .ok_or(AlignError::NotFinite)
}

fn unit_quaternion(quaternion: Quaternion) -> Option<Quaternion> {
    let square = quaternion
        .iter()
        .map(|component| component * component)
        .sum::<f64>();
    let length = square.sqrt();
    if !(length.is_finite() && length > 0.0) {
        return None;
    }
    let signed = if quaternion[0] < 0.0 { -length } else { length };
    Some(quaternion.map(|component| component / signed))
}

fn nonnegative_scalar(mut quaternion: Quaternion) -> Quaternion {
    if quaternion[0] < 0.0 {
        quaternion = quaternion.map(|component| -component);
    }
    quaternion
}

/// `frame_horn_spectrum` and `frame_quaternion_rotation` store the conjugate.
pub(crate) fn conjugate_quaternion(quaternion: Quaternion) -> Quaternion {
    [
        quaternion[0],
        -quaternion[1],
        -quaternion[2],
        -quaternion[3],
    ]
}

pub(crate) fn quaternion_matrix(quaternion: Quaternion) -> Matrix3 {
    frame_quaternion_rotation(conjugate_quaternion(quaternion))
}

/// The columns of a caller spectrum whose eigenvalue is within `tie` of the largest.
///
/// `vectors[k]` is the eigenvector of `values[k]`, in either order. A negative
/// or non-finite `tie` counts as zero. A zero spectrum has no column.
pub(crate) fn largest_columns(
    values: &[f64; 4],
    vectors: &[[f64; 4]; 4],
    tie: f64,
) -> Result<([[f64; 4]; 4], usize), AlignError> {
    let entries = values.iter().chain(vectors.iter().flatten());
    if !entries.copied().all(f64::is_finite) {
        return Err(AlignError::NotFinite);
    }
    let scale = values
        .iter()
        .fold(0.0_f64, |top, value| top.max(value.abs()));
    let mut columns = [[0.0; 4]; 4];
    let mut count = 0;
    if scale > 0.0 {
        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let width = if tie > 0.0 { tie } else { 0.0 };
        for column in 0..4 {
            if top - values[column] <= width * scale {
                columns[count] = vectors[column];
                count += 1;
            }
        }
    }
    Ok((columns, count))
}

/// Unit quaternion closest to the identity in an orthonormal span.
pub(crate) fn nearest_identity(columns: &[[f64; 4]]) -> Result<Quaternion, AlignError> {
    let Some(mut largest) = columns.first().copied() else {
        return Ok([1.0, 0.0, 0.0, 0.0]);
    };
    let mut projection = [0.0; 4];
    for column in columns {
        for (entry, component) in projection.iter_mut().zip(column) {
            *entry += column[0] * component;
        }
        if column[0].abs() > largest[0].abs() {
            largest = *column;
        }
    }
    const SHORTEST: f64 = 1.0e-12;
    unit_quaternion_above(projection, SHORTEST)
        .or_else(|| unit_quaternion_above(largest, 0.0))
        .ok_or(AlignError::NotFinite)
}

fn unit_quaternion_above(vector: Quaternion, shortest: f64) -> Option<Quaternion> {
    let square = vector
        .iter()
        .map(|component| component * component)
        .sum::<f64>();
    let length = square.sqrt();
    let signed = if vector[0] < 0.0 { -length } else { length };
    (length.is_finite() && length > shortest).then(|| vector.map(|component| component / signed))
}

pub(crate) fn quaternion_from_columns(
    values: &[f64; 4],
    vectors: &[[f64; 4]; 4],
    tie: f64,
) -> Result<Quaternion, AlignError> {
    let (columns, count) = largest_columns(values, vectors, tie)?;
    nearest_identity(&columns[..count])
}

/// Proper rotation for `covariance`, and whether the gap rules out every tie.
pub(crate) struct Kabsch {
    pub rotation: Matrix3,
    pub quaternion: Quaternion,
    pub lambda: f64,
}

pub(crate) fn kabsch(covariance: &Matrix3) -> Result<Kabsch, AlignError> {
    let aligned = frame_kabsch_rotation(covariance);
    if !aligned.lambda.is_finite()
        || !aligned
            .rotation
            .as_flattened()
            .iter()
            .copied()
            .all(f64::is_finite)
    {
        return Err(AlignError::Overflow);
    }
    let quaternion = matrix_to_quaternion(&aligned.rotation)?;
    Ok(Kabsch {
        rotation: aligned.rotation,
        quaternion,
        lambda: aligned.lambda,
    })
}

pub(crate) fn horn(covariance: &Matrix3) -> Result<([f64; 4], [[f64; 4]; 4]), AlignError> {
    let solved = frame_horn_spectrum(covariance);
    let finite = solved
        .values
        .iter()
        .chain(solved.vectors.iter().flatten())
        .copied()
        .all(f64::is_finite);
    if !finite {
        return Err(AlignError::NotFinite);
    }
    let vectors = solved.vectors.map(conjugate_quaternion);
    Ok((solved.values, vectors))
}

/// One pair and the pivots already removed inside the refit.
#[derive(Clone, Copy)]
pub(crate) struct PairPoints<'a> {
    pub reference: &'a [Point],
    pub mobile: &'a [Point],
    pub weights: &'a [f64],
    pub reference_center: Point,
    pub mobile_center: Point,
}

/// Select the rotation of a covariance.
///
/// `invert` solves the proper problem of the negated mobile cloud and is used
/// for an improper map. The returned matrix is still the proper `Q`.
pub(crate) fn select_rotation(
    covariance: &Matrix3,
    points: PairPoints<'_>,
    tie: TieRule,
    summation: Summation,
    invert: bool,
) -> Result<(Solved, Quaternion), AlignError> {
    let ranked = rank_case(covariance, points.weights, tie);
    if let Some(special) = ranked {
        return special_solved(covariance, special);
    }
    let (values, vectors) = horn(covariance)?;
    let quaternion = match tie {
        TieRule::Arbitrary | TieRule::Rank { .. } => nonnegative_scalar(vectors[0]),
        TieRule::Tolerance(width) => quaternion_from_columns(&values, &vectors, width)?,
        TieRule::NearestIdentity => {
            let (mut columns, mut count) = largest_columns(&values, &vectors, NEAR_TIE)?;
            if count > 1 {
                count = keep_least_residuals(&mut columns, count, points, summation, invert)?;
            }
            nearest_identity(&columns[..count])?
        }
    };
    let orientation = orientation_of(tie, &values, &vectors);
    let rotation = quaternion_matrix(quaternion);
    let proper = Solved {
        rotation,
        quaternion,
        reflected: false,
        orientation,
        score: trace_product(covariance, &rotation),
    };
    Ok((proper, quaternion))
}

fn orientation_of(tie: TieRule, values: &[f64; 4], vectors: &[[f64; 4]; 4]) -> OrientationKind {
    let scale = values
        .iter()
        .fold(0.0, |top: f64, value| top.max(value.abs()));
    if scale <= 0.0 {
        return OrientationKind::Undetermined;
    }
    let width = match tie {
        TieRule::NearestIdentity => NEAR_TIE,
        TieRule::Tolerance(width) => {
            if width > 0.0 {
                width
            } else {
                0.0
            }
        }
        TieRule::Arbitrary | TieRule::Rank { .. } => 0.0,
    };
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let count = values
        .iter()
        .filter(|value| top - **value <= width * scale)
        .count();
    match count {
        0 | 3.. => OrientationKind::Undetermined,
        1 => OrientationKind::Determined,
        _ => OrientationKind::Axis(axis_of_tied(values, vectors, width)),
    }
}

fn axis_of_tied(values: &[f64; 4], vectors: &[[f64; 4]; 4], width: f64) -> Point {
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scale = values
        .iter()
        .fold(0.0, |top: f64, value| top.max(value.abs()));
    let mut best_scalar = f64::MAX;
    let mut best_vector = [0.0; 3];
    let mut kept = [[0.0; 4]; 4];
    let mut count = 0;
    for (value, vector) in values.iter().zip(vectors) {
        if scale <= 0.0 || top - value > width * scale {
            continue;
        }
        kept[count] = *vector;
        count += 1;
        if vector[0].abs() < best_scalar {
            best_scalar = vector[0].abs();
            best_vector = [vector[1], vector[2], vector[3]];
        }
    }
    if let Some(axis) = unit3(best_vector) {
        return positive_first(axis);
    }
    if count >= 2 {
        let left = [kept[0][1], kept[0][2], kept[0][3]];
        let right = [kept[1][1], kept[1][2], kept[1][3]];
        if let Some(axis) = unit3(cross(left, right)) {
            return positive_first(axis);
        }
    }
    [1.0, 0.0, 0.0]
}

fn positive_first(mut axis: Point) -> Point {
    for component in axis {
        if component > 0.0 {
            return axis;
        }
        if component < 0.0 {
            axis = axis.map(|entry| -entry);
            return axis;
        }
    }
    axis
}

/// Replace the solver term `γ_192 trace` with 32 units of the largest Gram entry.
///
/// `frame_symmetric_eigen` rejects a residual above 32 units of roundoff of
/// the largest absolute entry. Two eigenvalues of one residual can therefore
/// differ by 64 units. The formation term is unchanged: an image is off by
/// `γ_16 |h|`, and the Gram by `2 r e + e^2`.
#[allow(clippy::needless_range_loop)]
fn keep_least_residuals(
    columns: &mut [[f64; 4]; 4],
    count: usize,
    points: PairPoints<'_>,
    summation: Summation,
    invert: bool,
) -> Result<usize, AlignError> {
    let mut squares = Sum2::new();
    let mut compensated = [[Sum2::new(); 4]; 4];
    let mut exact = [[ExactTripleAcc::new(); 4]; 4];
    for ((reference, mobile), &mass) in points
        .reference
        .iter()
        .zip(points.mobile)
        .zip(points.weights)
    {
        // The image `q s - t q` uses `s`, the centred mobile point, and `t`,
        // the centred reference:
        // `(v . (t - s), w (s - t) + v x (s + t))`.
        // An improper map negates the mobile point.
        let mut source = sub(*mobile, points.mobile_center);
        if invert {
            source = scale_point(-1.0, source);
        }
        let target = sub(*reference, points.reference_center);
        let gap = sub(source, target);
        let sum = add(source, target);
        let images = columns.map(|[w, x, y, z]| {
            [
                -(x * gap[0] + y * gap[1] + z * gap[2]),
                w * gap[0] + y * sum[2] - z * sum[1],
                w * gap[1] + z * sum[0] - x * sum[2],
                w * gap[2] + x * sum[1] - y * sum[0],
            ]
        });
        for row in 0..count {
            for col in row..count {
                for (left, right) in images[row].iter().zip(images[col]) {
                    match summation {
                        Summation::Compensated => {
                            compensated[row][col].add_prod(mass * left, right);
                        }
                        Summation::Exact => {
                            exact[row][col].add_prod3(mass, *left, right);
                        }
                    }
                }
            }
        }
        let square = |point: Point| point[0] * point[0] + point[1] * point[1] + point[2] * point[2];
        squares.add_prod(mass, square(source) + square(target));
    }
    let mut gram = [[0.0; 4]; 4];
    for row in 0..count {
        for col in row..count {
            gram[row][col] = match summation {
                Summation::Compensated => compensated[row][col].value(),
                Summation::Exact => exact[row][col].finalize(),
            };
        }
    }
    for row in 1..count {
        for col in 0..row {
            gram[row][col] = gram[col][row];
        }
    }
    let eigen = frame_symmetric_eigen(&gram, count);
    if !eigen.values.iter().take(count).copied().all(f64::is_finite) {
        return Err(AlignError::NotFinite);
    }
    let trace: f64 = (0..count).map(|index| gram[index][index]).sum();
    let mut max_entry = 0.0_f64;
    for row in gram.iter().take(count) {
        for entry in row.iter().take(count) {
            max_entry = max_entry.max(entry.abs());
        }
    }
    let images = gamma(16) * (2.0 * squares.value()).sqrt();
    let formed = images * (2.0 * trace.max(0.0).sqrt() + images);
    let solver = 32.0 * unit_roundoff() * max_entry;
    let bound = 2.0 * (formed + solver);
    let least = eigen.values[count - 1];
    let mut keep = [0; 4];
    let mut left = 0;
    for index in 0..count {
        if eigen.values[index] - least <= bound {
            keep[left] = index;
            left += 1;
        }
    }
    let old = *columns;
    for (slot, &index) in keep.iter().take(left).enumerate() {
        columns[slot] = std::array::from_fn(|component| {
            (0..count)
                .map(|from| old[from][component] * eigen.vectors[index][from])
                .sum()
        });
    }
    Ok(left)
}

enum RankSpecial {
    Undetermined,
    Axis { rotation: Matrix3, axis: Point },
}

fn rank_case(covariance: &Matrix3, weights: &[f64], tie: TieRule) -> Option<RankSpecial> {
    let TieRule::Rank { point, axis } = tie else {
        return None;
    };
    if proved_full_rank(covariance, weights, point, axis) {
        return None;
    }
    let total: f64 = weights.iter().copied().sum();
    let singular = frame_singular_values(covariance);
    if !singular.iter().copied().all(f64::is_finite) {
        return None;
    }
    let scale = if total > 0.0 { total } else { 1.0 };
    let leading = singular[0] / scale;
    if leading <= point {
        return Some(RankSpecial::Undetermined);
    }
    if singular[1] / scale <= axis * leading {
        return Some(RankSpecial::Axis {
            rotation: axis_rotation(covariance),
            axis: reference_axis(covariance),
        });
    }
    None
}

fn special_solved(
    covariance: &Matrix3,
    special: RankSpecial,
) -> Result<(Solved, Quaternion), AlignError> {
    let (rotation, orientation) = match special {
        RankSpecial::Undetermined => (IDENTITY, OrientationKind::Undetermined),
        RankSpecial::Axis { rotation, axis } => (rotation, OrientationKind::Axis(axis)),
    };
    let quaternion = matrix_to_quaternion(&rotation)?;
    let solved = Solved {
        rotation,
        quaternion,
        reflected: false,
        orientation,
        score: trace_product(covariance, &rotation),
    };
    Ok((solved, quaternion))
}

fn eigen_axis(covariance: &Matrix3) -> Point {
    // Scale the covariance before the Gram product. A huge weight would
    // otherwise overflow that product and lose the axis.
    let mut scale = 0.0_f64;
    for row in covariance {
        for entry in row {
            if !entry.is_finite() {
                return [f64::NAN; 3];
            }
            scale = scale.max(entry.abs());
        }
    }
    if scale == 0.0 {
        return [f64::NAN; 3];
    }
    let mut gram = [[0.0; 4]; 4];
    for row in 0..3 {
        for col in 0..3 {
            gram[row][col] = (covariance[row][0] / scale) * (covariance[col][0] / scale)
                + (covariance[row][1] / scale) * (covariance[col][1] / scale)
                + (covariance[row][2] / scale) * (covariance[col][2] / scale);
        }
    }
    let eigen = frame_symmetric_eigen(&gram, 3);
    positive_first([
        eigen.vectors[0][0],
        eigen.vectors[0][1],
        eigen.vectors[0][2],
    ])
}

fn reference_axis(covariance: &Matrix3) -> Point {
    eigen_axis(covariance)
}

fn axis_rotation(covariance: &Matrix3) -> Matrix3 {
    let axis = eigen_axis(covariance);
    let Some(target) = unit3(axis) else {
        return IDENTITY;
    };
    let image = std::array::from_fn(|col| {
        covariance[0][col] * target[0]
            + covariance[1][col] * target[1]
            + covariance[2][col] * target[2]
    });
    let Some(source) = unit3(image) else {
        return IDENTITY;
    };
    row_between(source, target)
}

fn row_between(source: Point, target: Point) -> Matrix3 {
    let turn = cross(source, target);
    let cosine = dot(source, target).clamp(-1.0, 1.0);
    let sine = norm3(turn);
    if sine < 1.0e-12 {
        if cosine > 0.0 {
            return IDENTITY;
        }
        return axis_angle_matrix(perpendicular(source), std::f64::consts::PI).unwrap_or(IDENTITY);
    }
    let skew = skew_matrix(turn);
    let factor = (1.0 - cosine) / (sine * sine);
    let square = matmul(skew, skew);
    let column = add_matrix(add_matrix(IDENTITY, skew), scale_matrix(factor, square));
    transpose(column)
}

fn perpendicular(axis: Point) -> Point {
    let helper = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    unit3(cross(axis, helper)).unwrap_or([0.0, 0.0, 1.0])
}

fn skew_matrix(vector: Point) -> Matrix3 {
    let [x, y, z] = vector;
    [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
}

fn matmul(left: Matrix3, right: Matrix3) -> Matrix3 {
    std::array::from_fn(|row| {
        std::array::from_fn(|col| {
            left[row][0] * right[0][col]
                + left[row][1] * right[1][col]
                + left[row][2] * right[2][col]
        })
    })
}

fn add_matrix(left: Matrix3, right: Matrix3) -> Matrix3 {
    std::array::from_fn(|row| std::array::from_fn(|col| left[row][col] + right[row][col]))
}

fn scale_matrix(scale: f64, matrix: Matrix3) -> Matrix3 {
    matrix.map(|row| row.map(|entry| entry * scale))
}

/// Lower bounds on the singular values of `H`, from `G = H^T H` only.
///
/// `tr(G) <= 3 σ0²` and `p2(G) <= 3 σ0² σ1²`, so `σ1/σ0` is at least
/// `sqrt(p2 / (3 tr²))`. With `σ2 >= 0` the Horn gap is `μ1 - μ2 = 2(σ1 + σ2)`.
/// Dividing by `μ1 <= σ0 + 2 σ1` gives the fraction `2 r / (1 + 2 r)`.
/// A negative `σ2` makes that fraction larger than the gap, so the caller
/// uses it only when `det H >= 0`.
struct Shape {
    ratio: f64,
    sigma0: f64,
    relative_gap: f64,
}

/// Fraction held back so a rounded shape bound stays short of a tie.
const SHAPE_MARGIN: f64 = 1.0e-4;

fn shape_of(covariance: &Matrix3) -> Option<Shape> {
    let mut max_entry = 0.0_f64;
    for row in covariance {
        for entry in row {
            if !entry.is_finite() {
                return None;
            }
            max_entry = max_entry.max(entry.abs());
        }
    }
    if max_entry == 0.0 {
        return None;
    }
    let scaled = covariance.map(|row| row.map(|entry| entry / max_entry));
    let (trace, pairs) = gram_parts(&scaled);
    if !(trace.is_finite() && pairs.is_finite()) || trace <= 0.0 {
        return None;
    }
    let ratio_sq = if pairs > 0.0 {
        pairs / (3.0 * trace * trace)
    } else {
        0.0
    };
    if !ratio_sq.is_finite() {
        return None;
    }
    let ratio = ratio_sq.sqrt();
    let relative_gap = (2.0 * ratio) / (1.0 + 2.0 * ratio);
    let sigma0 = (trace / 3.0).sqrt() * max_entry;
    (relative_gap.is_finite() && sigma0.is_finite()).then_some(Shape {
        ratio,
        sigma0,
        relative_gap,
    })
}

/// Trace and sum of principal 2 by 2 determinants of `H^T H`.
fn gram_parts(covariance: &Matrix3) -> (f64, f64) {
    let product = |left: usize, right: usize| {
        covariance[0][left] * covariance[0][right]
            + covariance[1][left] * covariance[1][right]
            + covariance[2][left] * covariance[2][right]
    };
    let g00 = product(0, 0);
    let g11 = product(1, 1);
    let g22 = product(2, 2);
    let g01 = product(0, 1);
    let g02 = product(0, 2);
    let g12 = product(1, 2);
    let trace = (g00 + g11) + g22;
    let pairs = (g00 * g11 - g01 * g01) + (g00 * g22 - g02 * g02) + (g11 * g22 - g12 * g12);
    (trace, pairs)
}

fn rank_is_full(shape: &Shape, total: f64, point: f64, axis: f64) -> bool {
    if !(point.is_finite() && axis.is_finite()) {
        return false;
    }
    let scale = if total > 0.0 { total } else { 1.0 };
    shape.sigma0 / scale > point.max(0.0).mul_add(2.0, 1.0e-12)
        && shape.ratio > axis.max(0.0).mul_add(2.0, 1.0e-6)
}

fn proved_full_rank(covariance: &Matrix3, weights: &[f64], point: f64, axis: f64) -> bool {
    match shape_of(covariance) {
        Some(shape) => rank_is_full(&shape, weights.iter().copied().sum(), point, axis),
        None => false,
    }
}

/// The improper score leads by more than the parity margin.
///
/// `2 σ2 >= 4 |det H| / tr(H^T H)`. The margin is four times
/// `gamma(32)` times an upper bound of `6 ||H||_F` on the two scores.
fn prefers_improper(covariance: &Matrix3) -> bool {
    let mut max_entry = 0.0_f64;
    for row in covariance {
        for entry in row {
            if !entry.is_finite() {
                return false;
            }
            max_entry = max_entry.max(entry.abs());
        }
    }
    if max_entry == 0.0 {
        return false;
    }
    let scaled = covariance.map(|row| row.map(|entry| entry / max_entry));
    let determinant = det3(&scaled);
    let (trace, _) = gram_parts(&scaled);
    if determinant >= 0.0 || trace <= 0.0 || !determinant.is_finite() || !trace.is_finite() {
        return false;
    }
    let frob = trace.sqrt() * max_entry;
    let gap = 4.0 * (-determinant) * max_entry / trace;
    let margin = gamma(32) * (6.0 * frob).max(1.0e-300);
    gap.is_finite() && gap > margin * 4.0
}

/// Tie width as a fraction of the largest absolute Horn eigenvalue.
///
/// `None` means every eigenvalue is tied, so a Kabsch result is not used.
/// A NaN or negative width counts as zero, matching [`largest_columns`].
fn tie_fraction(tie: TieRule) -> Option<f64> {
    match tie {
        TieRule::NearestIdentity => Some(NEAR_TIE),
        TieRule::Arbitrary => Some(0.0),
        TieRule::Rank { .. } => Some(0.0),
        TieRule::Tolerance(width) => {
            if width.is_nan() || width <= 0.0 {
                Some(0.0)
            } else if width.is_finite() {
                Some(width)
            } else {
                None
            }
        }
    }
}

/// Whether a lower bound on the Horn gap clears the tie, as a fraction of `μ1`.
///
/// The fraction `2 r / (1 + 2 r)` is a lower bound only when `det H >= 0`.
pub(crate) fn gap_clears(covariance: &Matrix3, tie: TieRule, total: f64) -> bool {
    if total <= 0.0 || !total.is_finite() || det3(covariance) < 0.0 {
        return false;
    }
    let Some(shape) = shape_of(covariance) else {
        return false;
    };
    let Some(fraction) = tie_fraction(tie) else {
        return false;
    };
    if let TieRule::Rank { point, axis } = tie
        && !rank_is_full(&shape, total, point, axis)
    {
        return false;
    }
    shape.relative_gap > fraction + SHAPE_MARGIN
}

/// `2 (λ - ||H||_F)` after the Kabsch call, for a covariance whose determinant
/// is not safely positive.
///
/// `σ0 <= ||H||_F`, and `σ0 + σ1 + |σ2| <= sqrt(3) ||H||_F` bounds every
/// absolute eigenvalue. Sixty-four units of roundoff of `|λ| + ||H||_F` come
/// off the gap before it is compared with the tie window.
fn negative_det_clears(covariance: &Matrix3, lambda: f64, tie: TieRule) -> bool {
    let Some(fraction) = tie_fraction(tie) else {
        return false;
    };
    let mut squares = 0.0_f64;
    for entry in covariance.as_flattened() {
        squares += entry * entry;
    }
    if !(squares.is_finite() && squares > 0.0 && lambda.is_finite()) {
        return false;
    }
    let frobenius = squares.sqrt();
    let scale = frobenius * 3.0_f64.sqrt();
    let margin = 64.0 * unit_roundoff() * (lambda.abs() + frobenius);
    let lower = 2.0 * (lambda - frobenius) - margin;
    lower.is_finite() && scale.is_finite() && lower > (fraction + SHAPE_MARGIN) * scale
}

/// `det H` exceeds the rounding of a 3 by 3 determinant, so `σ2` is positive.
fn determinant_is_safely_positive(covariance: &Matrix3) -> bool {
    let mut squares = 0.0_f64;
    for entry in covariance.as_flattened() {
        if !entry.is_finite() {
            return false;
        }
        squares += entry * entry;
    }
    if !(squares.is_finite() && squares > 0.0) {
        return false;
    }
    let frobenius = squares.sqrt();
    let volume = frobenius * frobenius * frobenius;
    let slack = 64.0 * unit_roundoff() * volume;
    let det = det3(covariance);
    slack.is_finite() && slack > 0.0 && det.is_finite() && det > slack
}

/// Kabsch when the bound on the covariance actually solved clears the tie.
///
/// Proper solves `H` and improper solves `-H`. `Parity::Either` solves `-H`
/// only when [`prefers_improper`] is true. A determinant that is not safely
/// positive uses [`negative_det_clears`] after Kabsch.
fn adaptive_rotation(
    covariance: &Matrix3,
    tie: TieRule,
    parity: Parity,
    total: f64,
) -> Option<Solved> {
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let improper = match parity {
        Parity::Improper => true,
        Parity::Proper => false,
        Parity::Either => {
            if prefers_improper(covariance) {
                true
            } else if det3(covariance) < 0.0 {
                return None;
            } else {
                false
            }
        }
    };
    let worked = if improper {
        negate_covariance(covariance)
    } else {
        *covariance
    };
    let solved = if determinant_is_safely_positive(&worked) {
        if !gap_clears(&worked, tie, total) {
            return None;
        }
        kabsch(&worked).ok()?
    } else {
        let solved = kabsch(&worked).ok()?;
        if !negative_det_clears(&worked, solved.lambda, tie) {
            return None;
        }
        solved
    };
    Some(if improper {
        improper_solved(solved)
    } else {
        proper_solved(solved)
    })
}

/// Solve the rotation. Adaptive uses Kabsch when a sound gap bound clears the tie.
pub(crate) fn solve_covariance(
    covariance: &Matrix3,
    points: PairPoints<'_>,
    tie: TieRule,
    parity: Parity,
    summation: Summation,
    solver: RotationSolver,
) -> Result<Solved, AlignError> {
    let total: f64 = points.weights.iter().copied().sum();
    if let Some(special) = rank_case(covariance, points.weights, tie) {
        let (solved, _) = special_solved(covariance, special)?;
        return finish_parity(covariance, points, tie, parity, summation, solved);
    }
    if solver == RotationSolver::Adaptive
        && let Some(solved) = adaptive_rotation(covariance, tie, parity, total)
    {
        return Ok(solved);
    }
    let (proper, _) = select_rotation(covariance, points, tie, summation, false)?;
    finish_parity(covariance, points, tie, parity, summation, proper)
}

fn proper_solved(kabsch: Kabsch) -> Solved {
    Solved {
        rotation: kabsch.rotation,
        quaternion: kabsch.quaternion,
        reflected: false,
        orientation: OrientationKind::Determined,
        score: kabsch.lambda,
    }
}

fn improper_solved(kabsch: Kabsch) -> Solved {
    Solved {
        rotation: negate(kabsch.rotation),
        quaternion: kabsch.quaternion,
        reflected: true,
        orientation: OrientationKind::Determined,
        score: kabsch.lambda,
    }
}

fn finish_parity(
    covariance: &Matrix3,
    points: PairPoints<'_>,
    tie: TieRule,
    parity: Parity,
    summation: Summation,
    proper: Solved,
) -> Result<Solved, AlignError> {
    match parity {
        Parity::Proper => Ok(proper),
        Parity::Improper => {
            let negated = negate_covariance(covariance);
            let (solved, _) = select_rotation(&negated, points, tie, summation, true)?;
            Ok(Solved {
                rotation: negate(solved.rotation),
                quaternion: solved.quaternion,
                reflected: true,
                orientation: solved.orientation,
                score: trace_product(covariance, &negate(solved.rotation)),
            })
        }
        Parity::Either => {
            let negated = negate_covariance(covariance);
            let (solved, _) = select_rotation(&negated, points, tie, summation, true)?;
            let improper = Solved {
                rotation: negate(solved.rotation),
                quaternion: solved.quaternion,
                reflected: true,
                orientation: solved.orientation,
                score: trace_product(covariance, &negate(solved.rotation)),
            };
            Ok(choose_parity(proper, improper))
        }
    }
}

fn choose_parity(proper: Solved, improper: Solved) -> Solved {
    let margin = gamma(32) * (proper.score.abs() + improper.score.abs()).max(1.0e-300);
    if improper.score > proper.score + margin {
        improper
    } else {
        proper
    }
}

fn negate_covariance(covariance: &Matrix3) -> Matrix3 {
    covariance.map(|row| row.map(|entry| -entry))
}

pub(crate) fn top_quaternion(covariance: &Matrix3) -> Result<Quaternion, AlignError> {
    let (values, vectors) = horn(covariance)?;
    let scale = values
        .iter()
        .fold(0.0, |top: f64, value| top.max(value.abs()));
    if scale <= 0.0 {
        return Ok([1.0, 0.0, 0.0, 0.0]);
    }
    Ok(nonnegative_scalar(vectors[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_positive_quarter_turn_about_z_sends_x_to_y() {
        let matrix = axis_angle_matrix([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
        let image = row_mul([1.0, 0.0, 0.0], &matrix);
        assert!((image[0]).abs() < 1.0e-12);
        assert!((image[1] - 1.0).abs() < 1.0e-12);
        assert!((image[2]).abs() < 1.0e-12);
    }

    #[test]
    fn the_quarter_turn_quaternion_matches_the_axis_angle() {
        let half = 0.5_f64.sqrt();
        let quaternion = [half, 0.0, 0.0, half];
        let from_quaternion = quaternion_matrix(quaternion);
        let from_axis = axis_angle_matrix([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2).unwrap();
        for (left, right) in from_quaternion
            .as_flattened()
            .iter()
            .zip(from_axis.as_flattened())
        {
            assert!(
                (left - right).abs() < 1.0e-12,
                "{from_quaternion:?} {from_axis:?}"
            );
        }
        let image = row_mul([1.0, 0.0, 0.0], &from_quaternion);
        assert!((image[0]).abs() < 1.0e-12);
        assert!((image[1] - 1.0).abs() < 1.0e-12);
        assert!((image[2]).abs() < 1.0e-12);
    }

    #[test]
    fn a_quaternion_round_trips_through_its_matrix() {
        let quaternion = [0.5_f64.sqrt(), 0.1, -0.2, 0.3];
        let length = quaternion.iter().map(|c| c * c).sum::<f64>().sqrt();
        let quaternion = nonnegative_scalar(quaternion.map(|c| c / length));
        let matrix = quaternion_matrix(quaternion);
        let back = matrix_to_quaternion(&matrix).unwrap();
        for (left, right) in quaternion.iter().zip(back) {
            assert!((left - right).abs() < 1.0e-12, "{quaternion:?} -> {back:?}");
        }
    }
}
