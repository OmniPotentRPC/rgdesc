//! The cases come from rgmin.
//!
//! Superposition properties of a rigid fit.
//!
//! The samples come from a local linear congruential generator. The stated
//! bounds are unchanged. Angles use `sincos_certified`.

use rgdesc_align::{
    AlignError, Cell, Center, Cloud, FitConfig, Matrix3, Periodic, Placement, Point,
    RotationSolver, Scale, Summation, align_into, covariance, fit, quaternion_from_spectrum,
    spectrum,
};
use rgsafemath_core::frameops::frame_symmetric_eigen;
use rgsafemath_core::{gamma, sincos_certified};

/// Roundings between the clouds and a placed point.
const FIT_ROUNDINGS: usize = 192;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = self.0 >> 11;
        (bits as f64) / ((1_u64 << 53) as f64)
    }

    fn range(&mut self, start: f64, end: f64) -> f64 {
        start + (end - start) * self.f64()
    }
}

fn config() -> FitConfig {
    FitConfig::new().with_periodic(Periodic::Ignore)
}

fn points_of(flat: &[f64]) -> Result<Vec<Point>, AlignError> {
    if !flat.len().is_multiple_of(3) {
        return Err(AlignError::Shape {
            expected: 3 * (flat.len() / 3 + 1),
            found: flat.len(),
        });
    }
    Ok(flat
        .as_chunks::<3>()
        .0
        .iter()
        .map(|triple| [triple[0], triple[1], triple[2]])
        .collect())
}

fn cloud<'a>(points: &'a [Point], masses: Option<&'a [f64]>) -> Cloud<'a> {
    match masses {
        Some(masses) => Cloud::new(points).with_masses(masses),
        None => Cloud::new(points),
    }
}

fn rigid_fit(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
    config: &FitConfig,
) -> Result<rgdesc_align::Fit, AlignError> {
    let source_points = points_of(source)?;
    let target_points = points_of(target)?;
    fit(
        cloud(&target_points, masses),
        cloud(&source_points, masses),
        config,
    )
}

fn rigid_rotation(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<Matrix3, AlignError> {
    Ok(rigid_fit(source, target, masses, &config())?.column_rotation())
}

fn rigid_quaternion(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<[f64; 4], AlignError> {
    Ok(rigid_fit(source, target, masses, &config())?.quaternion)
}

fn rotation_about_origin(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<Matrix3, AlignError> {
    let origin = config().with_center(Center::Origin);
    Ok(rigid_fit(source, target, masses, &origin)?.column_rotation())
}

fn align_rigid(
    mobile: &mut [f64],
    reference: &[f64],
    masses: Option<&[f64]>,
    pbc: [bool; 3],
) -> f64 {
    let mobile_points = points_of(mobile).expect("mobile triples");
    let reference_points = points_of(reference).expect("reference triples");
    let mut fit_config = config();
    let reference_cloud;
    let mobile_cloud;
    if pbc.contains(&true) {
        let cell = Cell::orthorhombic([40.0, 40.0, 40.0], pbc).expect("cell");
        fit_config = fit_config.with_periodic(Periodic::Translate(Placement::Shift));
        reference_cloud = cloud(&reference_points, masses).with_cell(cell);
        mobile_cloud = cloud(&mobile_points, masses).with_cell(cell);
    } else {
        reference_cloud = cloud(&reference_points, masses);
        mobile_cloud = cloud(&mobile_points, masses);
    }
    let mut placed = vec![[0.0; 3]; mobile_points.len()];
    let fit = align_into(reference_cloud, mobile_cloud, &fit_config, &mut placed).expect("fit");
    for (slot, point) in mobile.as_chunks_mut::<3>().0.iter_mut().zip(placed) {
        slot.copy_from_slice(&point);
    }
    fit.rmsd
}

fn random_cloud(rng: &mut Rng, atoms: usize) -> Vec<f64> {
    (0..3 * atoms).map(|_| rng.range(-2.0, 2.0)).collect()
}

fn random_masses(rng: &mut Rng, atoms: usize) -> Vec<f64> {
    (0..atoms).map(|_| rng.range(1.0, 200.0)).collect()
}

fn placed(rotation: &Matrix3, cloud: &[f64]) -> Vec<f64> {
    let place = |point: &[f64; 3]| {
        let point = [point[0], point[1], point[2]];
        rotation.map(|row| row[0] * point[0] + row[1] * point[1] + row[2] * point[2])
    };
    cloud.as_chunks::<3>().0.iter().flat_map(place).collect()
}

fn turned(cloud: &[f64], axis: [f64; 3], angle: f64) -> Vec<f64> {
    let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let k = axis.map(|component| component / length);
    let (sine, cosine) = sincos_certified(angle);
    let turn = |point: &[f64; 3]| {
        let along = (k[0] * point[0] + k[1] * point[1] + k[2] * point[2]) * (1.0 - cosine);
        [
            point[0] * cosine + (k[1] * point[2] - k[2] * point[1]) * sine + k[0] * along,
            point[1] * cosine + (k[2] * point[0] - k[0] * point[2]) * sine + k[1] * along,
            point[2] * cosine + (k[0] * point[1] - k[1] * point[0]) * sine + k[2] * along,
        ]
    };
    cloud.as_chunks::<3>().0.iter().flat_map(turn).collect()
}

fn shifted(cloud: &[f64], shift: [f64; 3]) -> Vec<f64> {
    let mut moved = cloud.to_vec();
    for point in moved.as_chunks_mut::<3>().0.iter_mut() {
        for axis in 0..3 {
            point[axis] += shift[axis];
        }
    }
    moved
}

fn widest(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn mass_of(masses: Option<&[f64]>, atom: usize) -> f64 {
    masses.map_or(1.0, |table| table[atom])
}

fn total_mass(masses: Option<&[f64]>, atoms: usize) -> f64 {
    masses.map_or(atoms as f64, |table| table.iter().sum())
}

fn centred(cloud: &[f64], masses: Option<&[f64]>, total: f64) -> (Vec<f64>, [f64; 3]) {
    let mut sum = [0.0; 3];
    for (atom, point) in cloud.as_chunks::<3>().0.iter().enumerate() {
        let mass = mass_of(masses, atom);
        for axis in 0..3 {
            sum[axis] += mass * point[axis];
        }
    }
    let centre = if total > 0.0 {
        sum.map(|entry| entry / total)
    } else {
        [0.0; 3]
    };
    let mut about = cloud.to_vec();
    for point in about.as_chunks_mut::<3>().0.iter_mut() {
        for axis in 0..3 {
            point[axis] -= centre[axis];
        }
    }
    (about, centre)
}

const IDENTITY: Matrix3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn eigen3(matrix: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut block = [[0.0; 4]; 4];
    for row in 0..3 {
        for col in 0..3 {
            block[row][col] = matrix[row][col];
        }
    }
    let values = frame_symmetric_eigen(&block, 3).values;
    [values[0], values[1], values[2]]
}

fn assert_best(name: &str, source: &[f64], target: &[f64], masses: Option<&[f64]>) {
    let rotation = rigid_rotation(source, target, masses).expect(name);
    let total = total_mass(masses, source.len() / 3);
    let (from, _) = centred(source, masses, total);
    let (to, _) = centred(target, masses, total);
    let y = placed(&rotation, &from);
    let mut moment = [[0.0; 3]; 3];
    let mut size = 0.0;
    for (atom, (point, goal)) in y
        .as_chunks::<3>()
        .0
        .iter()
        .zip(to.as_chunks::<3>().0.iter())
        .enumerate()
    {
        let mass = mass_of(masses, atom);
        for row in 0..3 {
            for col in 0..3 {
                moment[row][col] += mass * point[row] * goal[col];
                size += (mass * point[row] * goal[col]).abs();
            }
        }
    }
    let bound = gamma(FIT_ROUNDINGS + source.len()) * size;
    let torque = [
        moment[1][2] - moment[2][1],
        moment[2][0] - moment[0][2],
        moment[0][1] - moment[1][0],
    ];
    let torque = torque
        .iter()
        .fold(0.0_f64, |top, value| top.max(value.abs()));
    assert!(torque <= bound, "{name}: torque {torque:e} above {bound:e}");
    let trace = moment[0][0] + moment[1][1] + moment[2][2];
    let mut curvature = moment.map(|row| row.map(|entry| -entry));
    for (axis, row) in curvature.iter_mut().enumerate() {
        row[axis] += trace;
    }
    let values = eigen3(&curvature);
    let smallest = values[0].min(values[1]).min(values[2]);
    assert!(
        smallest >= -bound,
        "{name}: curvature {values:?} below -{bound:e}"
    );
    let [a, b, c] = rotation;
    let determinant = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    assert!(
        (determinant - 1.0).abs() <= gamma(64),
        "{name}: determinant {determinant}"
    );
}

#[test]
fn no_turn_lowers_the_residual_of_a_random_fit() {
    let mut rng = Rng::new(17);
    for atoms in 2..40 {
        let source = random_cloud(&mut rng, atoms);
        let target = random_cloud(&mut rng, atoms);
        let masses = random_masses(&mut rng, atoms);
        assert_best(&format!("{atoms} atoms"), &source, &target, None);
        assert_best(&format!("{atoms} masses"), &source, &target, Some(&masses));
        let mirror: Vec<f64> = source.iter().map(|value| -value).collect();
        assert_best(&format!("{atoms} mirrored"), &mirror, &source, None);
    }
}

#[test]
fn alignment_places_a_cloud_as_its_rotation_says() {
    let mut rng = Rng::new(18);
    for atoms in 1..40 {
        let source = random_cloud(&mut rng, atoms);
        let target = random_cloud(&mut rng, atoms);
        let masses = random_masses(&mut rng, atoms);
        for table in [None, Some(masses.as_slice())] {
            let total = total_mass(table, atoms);
            let (about, _) = centred(&source, table, total);
            let (_, centre) = centred(&target, table, total);
            let rotation = rigid_rotation(&source, &target, table).unwrap();
            let goal = shifted(&placed(&rotation, &about), centre);
            let mut aligned = source.clone();
            let distance = align_rigid(&mut aligned, &target, table, [false; 3]);
            let gap = widest(&aligned, &goal);
            assert!(gap <= gamma(8) * 4.0, "{atoms} atoms: {gap:e}");
            let squares: f64 = (0..3 * atoms)
                .map(|i| mass_of(table, i / 3) * (aligned[i] - target[i]).powi(2))
                .sum();
            let expected = (squares / total).sqrt();
            assert!((distance - expected).abs() <= gamma(3 * atoms + 16) * 4.0);
        }
    }
}

#[test]
fn a_shift_does_not_turn_a_cloud_that_leaves_a_rotation_free() {
    let line = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.5, 0.0, 0.0, 4.0, 0.0, 0.0];
    let square = [
        1.0, 1.0, 0.0, 1.0, -1.0, 0.0, -1.0, -1.0, 0.0, -1.0, 1.0, 0.0,
    ];
    let atom = [0.3, -0.4, 0.8];
    for (name, cloud) in [
        ("line", &line[..]),
        ("square", &square[..]),
        ("atom", &atom[..]),
    ] {
        let reference = turned(cloud, [2.0, -1.0, 0.5], 4.0);
        let moved = shifted(&reference, [0.4, -0.7, 0.2]);
        let rotation = rigid_rotation(&moved, &reference, None).unwrap();
        let gap = widest(rotation.as_flattened(), IDENTITY.as_flattened());
        assert!(gap <= gamma(8), "{name}: {rotation:?}");
        let mut aligned = moved;
        align_rigid(&mut aligned, &reference, None, [false; 3]);
        let gap = widest(&aligned, &reference);
        assert!(gap <= gamma(16) * 4.0, "{name} moved by {gap:e}");
    }
}

const SMALL_BENDS: [f64; 9] = [
    1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12, 1.0e-14, 1.0e-16, 0.0,
];

#[test]
fn a_chain_with_a_small_bend_is_turned_about_its_axis() {
    let bound = 3.0 * gamma(FIT_ROUNDINGS);
    for bend in SMALL_BENDS {
        let chain = [-1.5, 0.0, 0.0, 0.0, bend, 0.0, 1.5, 0.0, 0.0];
        let target = turned(&chain, [1.0, 0.0, 0.0], 2.5);
        let rotation = rigid_rotation(&chain, &target, None).unwrap();
        let (source, _) = centred(&chain, None, 3.0);
        let (goal, _) = centred(&target, None, 3.0);
        let off = widest(&placed(&rotation, &source), &goal);
        assert!(off <= bound, "off by {off:e} with a bend of {bend:e}");
    }
}

#[test]
fn a_shifted_chain_with_a_small_bend_keeps_its_atoms() {
    let mut rng = Rng::new(21);
    let bound = 3.0 * gamma(FIT_ROUNDINGS);
    for bend in SMALL_BENDS {
        for _ in 0..200 {
            let chain = [
                -1.5, 0.0, 0.0, -0.5, bend, 0.0, 0.5, 0.0, bend, 1.5, 0.0, 0.0,
            ];
            let axis = std::array::from_fn(|_| rng.range(-1.0, 1.0));
            let reference = turned(&chain, axis, rng.range(0.0, 6.0));
            let shift = std::array::from_fn(|_| rng.range(-1.0, 1.0));
            let mut aligned = shifted(&reference, shift);
            let distance = align_rigid(&mut aligned, &reference, None, [false; 3]);
            let gap = widest(&aligned, &reference);
            assert!(gap <= bound, "off by {gap:e} with a bend of {bend:e}");
            assert!(distance <= bound, "distance {distance:e} at {bend:e}");
        }
    }
}

#[test]
fn a_fit_about_the_origin_leaves_the_clouds_where_they_are() {
    let mut rng = Rng::new(22);
    for atoms in 3..20 {
        let masses = random_masses(&mut rng, atoms);
        let total = total_mass(Some(&masses), atoms);
        let weighted = |cloud: &[f64]| -> Vec<f64> {
            let (about, _) = centred(cloud, Some(&masses), total);
            about
                .iter()
                .enumerate()
                .map(|(index, value)| masses[index / 3].sqrt() * value)
                .collect()
        };
        let source = random_cloud(&mut rng, atoms);
        let target = random_cloud(&mut rng, atoms);
        let (from, to) = (weighted(&source), weighted(&target));
        let about_origin = rotation_about_origin(&from, &to, None).unwrap();
        let with_masses = rigid_rotation(&source, &target, Some(&masses)).unwrap();
        let from_points = points_of(&from).unwrap();
        let to_points = points_of(&to).unwrap();
        let origin = config().with_center(Center::Origin);
        let horn = covariance(cloud(&to_points, None), cloud(&from_points, None), &origin).unwrap();
        let values = spectrum(&horn).unwrap().values;
        let size = |cloud: &[f64]| cloud.iter().map(|value| value * value).sum::<f64>().sqrt();
        let relative = (values[0] - values[1]) / (size(&from) * size(&to));
        let bound = 6.0 * gamma(FIT_ROUNDINGS) / relative;
        let gap = widest(about_origin.as_flattened(), with_masses.as_flattened());
        assert!(gap <= bound, "{atoms} atoms: {gap:e} above {bound:e}");
        let centred_again = rigid_rotation(&from, &to, None).unwrap();
        let other = widest(centred_again.as_flattened(), with_masses.as_flattened());
        assert!(other > 1.0e-6, "{atoms} atoms: {other:e}");
    }
    let point = [1.0, 0.0, 0.0];
    let quarter = rotation_about_origin(&point, &[0.0, 1.0, 0.0], None).unwrap();
    let gap = widest(&placed(&quarter, &point), &[0.0, 1.0, 0.0]);
    assert!(gap <= gamma(FIT_ROUNDINGS), "one point is off by {gap:e}");
    assert!(matches!(
        rotation_about_origin(&point, &[0.0; 6], None),
        Err(AlignError::Shape { .. })
    ));
}

#[test]
fn a_half_turn_is_found_from_either_end() {
    let mut rng = Rng::new(19);
    for atoms in 3..20 {
        let source = random_cloud(&mut rng, atoms);
        let axis = [0.3, -0.8, 0.5];
        let target = turned(&source, axis, std::f64::consts::PI);
        for (from, to) in [(&source, &target), (&target, &source)] {
            let quaternion = rigid_quaternion(from, to, None).unwrap();
            assert!(quaternion[0] >= 0.0);
            let rotation = rigid_rotation(from, to, None).unwrap();
            let (from, _) = centred(from, None, atoms as f64);
            let (to, _) = centred(to, None, atoms as f64);
            let gap = widest(&placed(&rotation, &from), &to);
            assert!(gap <= gamma(FIT_ROUNDINGS) * 64.0, "{atoms} atoms: {gap:e}");
        }
    }
}

#[test]
fn masses_weight_the_fit() {
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let target = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0];
    let weighted = rigid_rotation(&source, &target, Some(&[1.0, 1.0, 0.0])).unwrap();
    let pair = rigid_rotation(&source[..6], &target[..6], None).unwrap();
    let plain = rigid_rotation(&source, &target, None).unwrap();
    let bound = gamma(16);
    let gap = widest(weighted.as_flattened(), pair.as_flattened());
    assert!(gap <= bound, "a massless atom moved the fit by {gap:e}");
    assert!(widest(plain.as_flattened(), pair.as_flattened()) > 0.1);
}

#[test]
fn unusable_input_is_refused_by_name() {
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let refusal = |masses: &[f64]| rigid_rotation(&source, &source, Some(masses)).unwrap_err();
    assert_eq!(refusal(&[1.0, -1.0, 1.0]), AlignError::Mass { index: 1 });
    assert_eq!(
        refusal(&[1.0, 1.0, f64::NAN]),
        AlignError::Mass { index: 2 }
    );
    assert_eq!(refusal(&[1.0, 1.0]), AlignError::Mass { index: 3 });
    assert!(matches!(
        rigid_rotation(&[0.0; 3], &[0.0; 6], None),
        Err(AlignError::Shape { .. })
    ));
    assert_eq!(
        rigid_rotation(&[f64::NAN, 0.0, 0.0], &[0.0; 3], None),
        Err(AlignError::NotFinite)
    );
    assert_eq!(rigid_rotation(&[], &[], None).unwrap(), IDENTITY);
}

#[test]
fn rounding_of_the_residual_does_not_split_a_tie() {
    let source = [
        -0.8980165111456698,
        0.25499511404106096,
        -0.06299199228762993,
        0.10116490312698719,
        0.21743659675634533,
        -0.05824367023320346,
        0.7968516080186826,
        -0.4724317107974062,
        0.12123566252083338,
    ];
    let target = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let quaternion = rigid_quaternion(&source, &target, None).unwrap();
    assert!(quaternion[1].abs() <= gamma(8), "twist {:e}", quaternion[1]);
    let scale = 1.0e-10;
    let rounded =
        |cloud: &[f64]| -> Vec<f64> { cloud.iter().map(|value| (value * scale) / scale).collect() };
    let again = rigid_quaternion(&rounded(&source), &rounded(&target), None).unwrap();
    let gap = widest(&quaternion, &again);
    assert!(
        gap <= gamma(8),
        "one rounding of the input moved it by {gap:e}"
    );
}

fn caller_spectrum(source: &[f64], target: &[f64]) -> ([f64; 4], [[f64; 4]; 4]) {
    let source_points = points_of(source).unwrap();
    let target_points = points_of(target).unwrap();
    let origin = config().with_center(Center::Origin);
    let horn = covariance(
        cloud(&target_points, None),
        cloud(&source_points, None),
        &origin,
    )
    .unwrap();
    let solved = spectrum(&horn).unwrap();
    (solved.values, solved.vectors)
}

#[test]
fn a_spectrum_of_the_caller_gives_the_quaternion_of_the_fit() {
    let mut rng = Rng::new(20);
    let origin = config()
        .with_center(Center::Origin)
        .with_solver(RotationSolver::Spectrum);
    for atoms in 1..12 {
        let (source, _) = centred(&random_cloud(&mut rng, atoms), None, atoms as f64);
        let (target, _) = centred(&random_cloud(&mut rng, atoms), None, atoms as f64);
        let (values, vectors) = caller_spectrum(&source, &target);
        let own = quaternion_from_spectrum(&values, &vectors, 1.0e-10).unwrap();
        let fitted = rigid_fit(&source, &target, None, &origin)
            .unwrap()
            .quaternion;
        let bound = if atoms == 2 {
            gamma(FIT_ROUNDINGS)
        } else {
            0.0
        };
        let gap = widest(&own, &fitted);
        assert!(gap <= bound, "{atoms} atoms: {gap:e}");
    }
    let nothing = [[0.0; 4]; 4];
    assert_eq!(
        quaternion_from_spectrum(&[0.0; 4], &nothing, 0.0),
        Ok([1.0, 0.0, 0.0, 0.0])
    );
    let mut vectors = nothing;
    vectors[2][3] = f64::NAN;
    assert_eq!(
        quaternion_from_spectrum(&[1.0; 4], &vectors, 0.0),
        Err(AlignError::NotFinite)
    );
}

#[test]
fn a_bend_below_the_tie_of_the_caller_does_not_turn_the_chain() {
    let chain = |bend: f64, unit: f64| {
        let cloud = [-0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, bend, 0.0];
        centred(&cloud.map(|value| value * unit), None, 3.0).0
    };
    let bend = 1.0e-11;
    for unit in [1.0e-6, 1.0, 1.0e6] {
        let target = chain(0.6, unit);
        let quaternion = |bend: f64, tie: f64| {
            let (values, vectors) = caller_spectrum(&chain(bend, unit), &target);
            quaternion_from_spectrum(&values, &vectors, tie).unwrap()
        };
        let straight = quaternion(0.0, 1.0e-10);
        for side in [bend, -bend] {
            let gap = widest(&quaternion(side, 1.0e-10), &straight);
            assert!(
                gap <= 0.34 * bend + gamma(FIT_ROUNDINGS),
                "{side:e}: {gap:e}"
            );
        }
        let fitted = rigid_quaternion(&chain(-bend, unit), &target, None).unwrap();
        assert!(fitted[0] < 1.0e-3 && fitted[1].abs() > 0.9, "{fitted:?}");
        for tie in [0.0, -1.0, f64::NAN] {
            let turned = quaternion(-bend, tie);
            assert!(turned[0] < 1.0e-3 && turned[1].abs() > 0.9, "{turned:?}");
        }
    }
}

#[test]
fn align_rotates_a_free_triangle_and_not_a_slab() {
    let reference = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.1, 0.3];
    let mut mobile = reference;
    let angle = 0.7_f64;
    let (sine, cosine) = sincos_certified(angle);
    for index in 0..3 {
        let x = mobile[3 * index];
        let y = mobile[3 * index + 1];
        mobile[3 * index] = cosine * x - sine * y + 0.4;
        mobile[3 * index + 1] = sine * x + cosine * y - 0.2;
        mobile[3 * index + 2] += 0.5;
    }
    let mut free = mobile;
    let rmsd = align_rigid(&mut free, &reference, None, [false; 3]);
    assert!(rmsd < 1e-8, "rmsd {rmsd} mobile {free:?}");
    let mut slab = mobile;
    let before = slab;
    let _ = align_rigid(&mut slab, &reference, None, [true, true, false]);
    let moved = before
        .iter()
        .zip(slab.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>();
    assert!(moved > 0.1, "periodic align left the cloud where it was");
    let mut mobile_centre = [0.0; 3];
    let mut reference_centre = [0.0; 3];
    for index in 0..3 {
        for axis in 0..3 {
            mobile_centre[axis] += slab[3 * index + axis];
            reference_centre[axis] += reference[3 * index + axis];
        }
    }
    for axis in 0..3 {
        assert!((mobile_centre[axis] / 3.0 - reference_centre[axis] / 3.0).abs() < 1e-10);
    }
}

#[test]
fn exact_sums_ignore_a_shared_permutation() {
    let reference = [
        [0.2, -0.4, 0.1],
        [1.3, 0.2, -0.7],
        [-0.4, 0.8, 0.3],
        [0.5, -0.1, 1.2],
    ];
    let mobile = [
        [0.4, 0.9, -0.2],
        [-0.7, 0.3, 0.5],
        [1.1, -0.6, 0.2],
        [0.0, 0.4, -0.9],
    ];
    let order = [2, 0, 3, 1];
    let permute = |points: &[Point; 4]| -> Vec<Point> { order.map(|index| points[index]).to_vec() };
    let exact = config()
        .with_summation(Summation::Exact)
        .with_scale(Scale::LeastSquares);
    let first = fit(Cloud::new(&reference), Cloud::new(&mobile), &exact).unwrap();
    let reference_p = permute(&reference);
    let mobile_p = permute(&mobile);
    let second = fit(Cloud::new(&reference_p), Cloud::new(&mobile_p), &exact).unwrap();
    assert_eq!(first.rotation, second.rotation);
    assert_eq!(first.quaternion, second.quaternion);
    assert_eq!(first.scale, second.scale);
    assert_eq!(first.reference_center, second.reference_center);
    assert_eq!(first.mobile_center, second.mobile_center);
    assert_eq!(first.rmsd.to_bits(), second.rmsd.to_bits());
}
