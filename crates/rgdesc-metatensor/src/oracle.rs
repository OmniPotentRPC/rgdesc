//! Comparison of the SOAP power spectrum of rgdesc with featomic 0.6.0.
//!
//! Both libraries expand Gaussian densities in orthonormalized Gaussian-type orbitals and real
//! spherical harmonics and contract the coefficients over `m`. They differ in the order of the
//! output and in the constants that `conversion_factor` lists. Paths and lines of featomic are
//! those of version 0.6.0.

use crate::{MetatensorError, OracleEntry, OracleParityReport, cosine_similarity};
use featomic::calculators::soap::{Cutoff, Smoothing};
use featomic::calculators::{
    CalculatorBase, Density, DensityKind, PowerSpectrumParameters, SoapPowerSpectrum,
    SoapRadialBasis, SphericalExpansionBasis, TensorProductBasis,
};
use featomic::systems::UnitCell;
use featomic::{CalculationOptions, Calculator, Matrix3, SimpleSystem, System, Vector3D};
use metatensor::{LabelValue, Labels, TensorMap};
use rgdesc_core::{
    Aggregation, CellSpec, CutoffSmoothing, DescError, Normalization, RadialBasisKind, SoapConfig,
    SoapDescriptor, SystemView, build_neighbor_list,
};
use rgsafemath_core::{hypot_certified, pow_certified, sincos_certified};
use std::any::Any;
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::{PI, SQRT_2};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Compare the power spectrum of every atom in `systems` with featomic.
///
/// The comparison is per atom and without normalization, whatever `cfg.aggregation` and
/// `cfg.normalization` say, because featomic has neither.
///
/// # Errors
///
/// `DescError::Unsupported` for settings that featomic cannot express: `auto_scale`, a radial basis
/// other than `Gto`, the switching function `PolynomialC2`, and a switching width above the cutoff.
/// `DescError::InvalidGeometry` when there is no atom to compare. `MetatensorError::Backend` when
/// featomic fails, which includes a Gaussian so narrow that its radial integral overflows, or when
/// a value is not finite.
pub fn power_spectrum_parity(
    cfg: &SoapConfig,
    systems: &[SystemView<'_>],
) -> Result<OracleParityReport, MetatensorError> {
    let mut oracle = Oracle::new(cfg, systems)?;
    let dim = oracle.plan.atom_dim();
    let mut ours = Vec::with_capacity(systems.len());
    for sys in systems {
        let neighbors = build_neighbor_list(sys, cfg.cutoff)?;
        ours.push(oracle.plan.eval_per_atom_with_nl(sys, &neighbors)?);
    }

    let map = oracle.featomic(systems, &Matrix3::one(), CalculationOptions::default())?;
    let mut reference: Vec<Vec<f64>> = systems
        .iter()
        .map(|sys| vec![0.0; sys.n_atoms() * dim])
        .collect();
    for (key, block) in &map {
        let columns = oracle.columns(key, &block.properties())?;
        let values = block.values().to_array();
        for (row, &[system, atom]) in block.samples().iter_fixed_size().enumerate() {
            let out = &mut reference[system.usize()][atom.usize() * dim..];
            for &(property, feature, factor) in &columns {
                out[feature] = factor * values[[row, property]];
            }
        }
    }

    let mut report = oracle.empty_report(&map);
    for (system, sys) in systems.iter().enumerate() {
        for center in 0..sys.n_atoms() {
            let ours: Vec<f64> = ours[system].row(center).to_vec();
            let reference = &reference[system][center * dim..(center + 1) * dim];
            report.add_center(&ours, reference, |k| {
                oracle.entry(sys, system, center, k, None)
            })?;
        }
    }
    Ok(report)
}

/// Compare the derivatives of the power spectrum with respect to the positions with featomic.
///
/// The derivatives of a centre atom with respect to every atom that `moving_mask` leaves free are
/// one row of the report. Settings and errors are those of [`power_spectrum_parity`].
///
/// featomic 0.6.0 returns wrong derivatives for a centre atom that has a neighbour within 5.7
/// degrees of the z axis. For such an atom this function turns the system until no neighbour is
/// there and turns the derivatives back. It returns `MetatensorError::Backend` when it finds no
/// such orientation.
///
/// With `CutoffSmoothing::None` the power spectrum jumps where an atom crosses the cutoff, so there
/// is nothing to compare for an atom exactly at the cutoff.
pub fn power_spectrum_gradient_parity(
    cfg: &SoapConfig,
    systems: &[SystemView<'_>],
) -> Result<OracleParityReport, MetatensorError> {
    let mut oracle = Oracle::new(cfg, systems)?;
    let dim = oracle.plan.atom_dim();

    // `ours[system][center]` and `reference[system][center]` are `[moving atom][xyz][feature]`.
    let mut ours = Vec::with_capacity(systems.len());
    for sys in systems {
        let environments = oracle.plan.eval_sparse_environments(sys)?;
        let mut rows = vec![vec![0.0; 3 * sys.n_moving() * dim]; sys.n_atoms()];
        for (center, row) in rows.iter_mut().enumerate() {
            let block = &environments.jacobian_blocks[center];
            for (slot, &moving) in environments.support[center].iter().enumerate() {
                for xyz in 0..3 {
                    for feature in 0..dim {
                        row[(3 * moving + xyz) * dim + feature] = block[[slot, xyz, feature]];
                    }
                }
            }
        }
        ours.push(rows);
    }

    let moving: Vec<Vec<usize>> = systems.iter().map(SystemView::moving_indices).collect();
    let mut reference: Vec<Vec<Vec<f64>>> = systems
        .iter()
        .map(|sys| vec![vec![0.0; 3 * sys.n_moving() * dim]; sys.n_atoms()])
        .collect();
    let mut report = None;
    let frames = frames();
    let frame_of = frame_of_each_center(&frames, systems, cfg.cutoff)?;
    let used: BTreeSet<usize> = frame_of.iter().flatten().copied().collect();
    for frame in used {
        // featomic computes all atoms every time, although only those of this frame are read. Its
        // position gradients are wrong for selected samples: it numbers the pairs that contain a
        // selected atom and uses the numbers in the list of all pairs, and it stores a pair only
        // when the first atom is selected (`src/calculators/soap/spherical_expansion.rs:188`,
        // `:195-217` and `:499`).
        let options = CalculationOptions {
            gradients: &["positions"],
            ..CalculationOptions::default()
        };
        let map = oracle.featomic(systems, &frames[frame], options)?;
        for (key, block) in &map {
            let columns = oracle.columns(key, &block.properties())?;
            let samples = block.samples();
            let gradient = block
                .gradient("positions")
                .ok_or_else(|| MetatensorError::Backend("featomic returned no gradients".into()))?;
            let values = gradient.values().to_array();
            for (row, &[sample, system, atom]) in gradient.samples().iter_fixed_size().enumerate() {
                let (system, center) = (system.usize(), samples[sample.usize()][1].usize());
                if frame_of[system][center] != frame {
                    continue;
                }
                let Ok(slot) = moving[system].binary_search(&atom.usize()) else {
                    continue;
                };
                let out = &mut reference[system][center];
                for &(property, feature, factor) in &columns {
                    let turned = Vector3D::from([0, 1, 2].map(|xyz| values[[row, xyz, property]]));
                    // A row vector times the matrix is the product with its transpose, the
                    // rotation back.
                    let derivative = turned * frames[frame];
                    for xyz in 0..3 {
                        out[(3 * slot + xyz) * dim + feature] = factor * derivative[xyz];
                    }
                }
            }
        }
        report.get_or_insert_with(|| oracle.empty_report(&map));
    }

    // `Oracle::new` refuses systems without atoms, so there is a frame and a report.
    let mut report = report.ok_or_else(no_atoms)?;
    for (system, sys) in systems.iter().enumerate() {
        for center in 0..sys.n_atoms() {
            report.add_center(&ours[system][center], &reference[system][center], |k| {
                let derivative = (moving[system][k / (3 * dim)], (k / dim) % 3);
                oracle.entry(sys, system, center, k % dim, Some(derivative))
            })?;
        }
    }
    Ok(report)
}

fn no_atoms() -> MetatensorError {
    DescError::InvalidGeometry("there is no atom to compare".into()).into()
}

/// Neighbour species, `l`, `n1` and `n2` of a feature.
type Feature = (u32, u32, usize, usize, usize);

struct Oracle {
    cfg: SoapConfig,
    plan: SoapDescriptor,
    calculator: Calculator,
    /// Labels of the entries of a rgdesc row.
    features: Vec<Feature>,
    /// Inverse of `features`.
    index: HashMap<Feature, usize>,
}

impl Oracle {
    fn new(cfg: &SoapConfig, systems: &[SystemView<'_>]) -> Result<Self, MetatensorError> {
        // The plan comes first: it returns an error where featomic would panic, for example for a
        // singular overlap matrix.
        let plan = SoapDescriptor::new(SoapConfig {
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            ..cfg.clone()
        })?;
        let cfg = plan.config().clone();
        let calculator = featomic_calculator(&cfg)?;
        if systems.iter().all(|sys| sys.n_atoms() == 0) {
            return Err(no_atoms());
        }

        // The loops of `SoapDescriptor::eval_per_atom_with_nl`: channels `(species, n)` with
        // `c1 <= c2`, then `l`.
        let species = match cfg.species_vocab.as_slice() {
            [] => vec![0],
            vocab => vocab.to_vec(),
        };
        let channels: Vec<(u32, usize)> = species
            .iter()
            .flat_map(|&z| (0..cfg.max_radial).map(move |n| (z, n)))
            .collect();
        let l_start = usize::from(!cfg.include_l0);
        let mut features = Vec::with_capacity(plan.atom_dim());
        for (c1, &(z1, n1)) in channels.iter().enumerate() {
            for &(z2, n2) in &channels[c1..] {
                for l in l_start..=cfg.max_angular {
                    features.push((z1, z2, l, n1, n2));
                }
            }
        }
        let index = features.iter().enumerate().map(|(k, &f)| (f, k)).collect();
        Ok(Self {
            cfg,
            plan,
            calculator,
            features,
            index,
        })
    }

    /// The power spectrum that featomic computes for `systems` after the rotation `frame`.
    fn featomic(
        &mut self,
        systems: &[SystemView<'_>],
        frame: &Matrix3,
        options: CalculationOptions<'_>,
    ) -> Result<TensorMap, MetatensorError> {
        let (cfg, calculator) = (&self.cfg, &mut self.calculator);
        // featomic panics for a cell without volume (`src/systems/cell.rs:40`) and when the radial
        // integral overflows (`src/calculators/soap/radial_integral/gto.rs:162-169`).
        let run = AssertUnwindSafe(|| {
            let mut converted = Vec::with_capacity(systems.len());
            for sys in systems {
                converted.push(Box::new(featomic_system(cfg, sys, frame)?) as Box<dyn System>);
            }
            calculator
                .compute(&mut converted, options)
                .map_err(|e| MetatensorError::Backend(e.to_string()))
        });
        catch_unwind(run).unwrap_or_else(|panic| {
            Err(MetatensorError::Backend(format!(
                "featomic panicked: {}",
                panic_message(&*panic)
            )))
        })
    }

    /// `(property, feature, factor)` for the properties of a featomic block that rgdesc stores.
    fn columns(
        &self,
        key: &[LabelValue],
        properties: &Labels,
    ) -> Result<Vec<(usize, usize, f64)>, MetatensorError> {
        let [_, z1, z2] = *key else {
            return Err(MetatensorError::Backend(format!("unexpected key {key:?}")));
        };
        let (z1, z2) = (z1.usize() as u32, z2.usize() as u32);
        let mut columns = Vec::with_capacity(properties.count());
        for (property, &[l, n1, n2]) in properties.iter_fixed_size().enumerate() {
            let (l, n1, n2) = (l.usize(), n1.usize(), n2.usize());
            // For equal species featomic stores (n1, n2) and (n2, n1), which are the same number.
            if (l == 0 && !self.cfg.include_l0) || (z1 == z2 && n1 > n2) {
                continue;
            }
            let label = (z1, z2, l, n1, n2);
            let feature = *self.index.get(&label).ok_or_else(|| {
                MetatensorError::Backend(format!("rgdesc has no feature {label:?}"))
            })?;
            columns.push((
                property,
                feature,
                conversion_factor(&self.cfg, z1 == z2, l, n1, n2),
            ));
        }
        Ok(columns)
    }

    fn empty_report(&self, map: &TensorMap) -> OracleParityReport {
        OracleParityReport {
            rgdesc_dim: self.plan.atom_dim(),
            oracle_dim: map.blocks().iter().map(|b| b.properties().count()).sum(),
            centers: 0,
            cosine_similarity: 1.0,
            max_abs_diff: 0.0,
            max_rel_diff: 0.0,
            worst: None,
        }
    }

    fn entry(
        &self,
        sys: &SystemView<'_>,
        system: usize,
        center: usize,
        feature: usize,
        derivative: Option<(usize, usize)>,
    ) -> OracleEntry {
        let (z1, z2, l, n1, n2) = self.features[feature];
        OracleEntry {
            system,
            center,
            center_species: atom_type(&self.cfg, sys, center),
            neighbor_species: [z1, z2],
            l,
            n1,
            n2,
            derivative,
        }
    }
}

fn panic_message(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("no message")
}

impl OracleParityReport {
    /// Add the row of one centre atom. `entry` names the position `k` of a row.
    fn add_center(
        &mut self,
        ours: &[f64],
        reference: &[f64],
        entry: impl Fn(usize) -> OracleEntry,
    ) -> Result<(), MetatensorError> {
        if let Some(k) = (0..ours.len()).find(|&k| !(ours[k] - reference[k]).is_finite()) {
            return Err(MetatensorError::Backend(format!(
                "not finite: rgdesc {}, featomic {} at {:?}",
                ours[k],
                reference[k],
                entry(k)
            )));
        }
        self.centers += 1;
        let scale = reference.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (k, (a, b)) in ours.iter().zip(reference).enumerate() {
            let diff = (a - b).abs();
            if diff == 0.0 {
                continue;
            }
            self.max_abs_diff = self.max_abs_diff.max(diff);
            // Infinite when the whole reference row is zero.
            let relative = diff / scale;
            if relative > self.max_rel_diff {
                self.max_rel_diff = relative;
                self.worst = Some(entry(k));
            }
        }
        if scale > 0.0 || ours.iter().any(|&x| x != 0.0) {
            let cosine = cosine_similarity(ours, reference)?;
            self.cosine_similarity = self.cosine_similarity.min(cosine);
        }
        Ok(())
    }
}

/// `rgdesc / featomic` for the property `(l, n1, n2)` of a block.
///
/// The radial functions, the spherical harmonics, the switching function and the term of the centre
/// atom are the same in both libraries. Three constants are not:
///
/// - The density. featomic multiplies the Gaussian with `(pi s^2)^(-3/4)`, which normalizes its
///   square (`src/calculators/soap/radial_integral/gto.rs:140-146`). `RadialBasis` multiplies it
///   with `(2 pi s^2)^(-3/2)`, which normalizes the Gaussian itself. A power spectrum contains two
///   densities.
/// - The sign. featomic divides by `(-1)^l sqrt(2 l + 1)`
///   (`src/calculators/soap/power_spectrum.rs:342-348` and `:615`), `SoapDescriptor` by
///   `sqrt(2 l + 1)`.
/// - The weight of an entry that stands for two. For two species featomic stores one of the blocks
///   `(z1, z2)` and `(z2, z1)` and multiplies it with `sqrt(2)`
///   (`src/calculators/soap/power_spectrum.rs:604-612`); for equal species it stores `(n1, n2)` and
///   `(n2, n1)`. rgdesc stores one entry in both cases and multiplies it with `sqrt(2)` when
///   `off_diagonal_sqrt2` is set.
fn conversion_factor(cfg: &SoapConfig, same_species: bool, l: usize, n1: usize, n2: usize) -> f64 {
    let variance = cfg.gaussian_width * cfg.gaussian_width;
    let density = pow_certified(2.0 * PI * variance, -1.5) / pow_certified(PI * variance, -0.75);
    let parity = if l.is_multiple_of(2) { 1.0 } else { -1.0 };
    let ours = if cfg.off_diagonal_sqrt2 && !(same_species && n1 == n2) {
        SQRT_2
    } else {
        1.0
    };
    let theirs = if same_species { 1.0 } else { SQRT_2 };
    density * density * parity * ours / theirs
}

fn featomic_calculator(cfg: &SoapConfig) -> Result<Calculator, MetatensorError> {
    let unsupported = |what: &str| {
        MetatensorError::Core(DescError::Unsupported(format!(
            "featomic has no counterpart for {what}"
        )))
    };
    if cfg.auto_scale.is_some() {
        return Err(unsupported("auto_scale"));
    }
    if cfg.radial_basis != RadialBasisKind::Gto {
        return Err(unsupported("a radial basis other than Gto"));
    }
    let smoothing = match cfg.smoothing {
        CutoffSmoothing::None => Smoothing::Step,
        CutoffSmoothing::ShiftedCosine { width } if width <= 0.0 => Smoothing::Step,
        CutoffSmoothing::ShiftedCosine { width } if width <= cfg.cutoff => {
            Smoothing::ShiftedCosine { width }
        }
        // featomic scales the term of the centre atom with the switching function at zero, rgdesc
        // does not. They are equal up to this width.
        CutoffSmoothing::ShiftedCosine { .. } => {
            return Err(unsupported("a switching width above the cutoff"));
        }
        CutoffSmoothing::PolynomialC2 { .. } => return Err(unsupported("PolynomialC2")),
    };
    let parameters = PowerSpectrumParameters {
        cutoff: Cutoff {
            radius: cfg.cutoff,
            smoothing,
        },
        density: Density {
            kind: DensityKind::Gaussian {
                width: cfg.gaussian_width,
            },
            scaling: None,
            center_atom_weight: cfg.center_atom_weight,
        },
        basis: SphericalExpansionBasis::TensorProduct(TensorProductBasis {
            max_angular: cfg.max_angular,
            radial: SoapRadialBasis::Gto {
                // The index of the last radial function, not their number
                // (`src/calculators/soap/radial_integral/gto.rs:57-60`).
                max_radial: cfg.max_radial - 1,
                radius: None,
            },
            // The analytical integral, without the spline that is the default of featomic.
            spline_accuracy: None,
        }),
    };
    let calculator =
        SoapPowerSpectrum::new(parameters).map_err(|e| MetatensorError::Backend(e.to_string()))?;
    Ok(Calculator::from(
        Box::new(calculator) as Box<dyn CalculatorBase>
    ))
}

/// Species of an atom. Without a vocabulary rgdesc puts all atoms into one channel.
fn atom_type(cfg: &SoapConfig, sys: &SystemView<'_>, atom: usize) -> u32 {
    match sys.species {
        Some(species) if !cfg.species_vocab.is_empty() => species[atom],
        _ => 0,
    }
}

fn featomic_system(
    cfg: &SoapConfig,
    sys: &SystemView<'_>,
    frame: &Matrix3,
) -> Result<SimpleSystem, MetatensorError> {
    let cell = match cell_vectors(sys, cfg.cutoff) {
        Some(vectors) => {
            let turned = vectors.map(|v| *(*frame * Vector3D::from(v)));
            UnitCell::from(Matrix3::new(turned))
        }
        None => UnitCell::infinite(),
    };
    let mut system = SimpleSystem::new(cell);
    for (atom, &position) in sys.positions.iter().enumerate() {
        let species = atom_type(cfg, sys, atom);
        let species = i32::try_from(species).map_err(|_| {
            MetatensorError::Backend(format!("species {species} does not fit into 32 bits"))
        })?;
        system.add_atom(species, *frame * Vector3D::from(position));
    }
    Ok(system)
}

/// The cell of `sys` for featomic, which knows infinite and fully periodic cells only. `None`
/// stands for the infinite one.
///
/// In a slab or a wire each open axis gets a vector that is normal to the periodic ones and longer
/// than the extent of the atoms along it plus the cutoff. No image along it is a neighbour then.
fn cell_vectors(sys: &SystemView<'_>, cutoff: f64) -> Option<[[f64; 3]; 3]> {
    let (mut vectors, periodic) = match sys.cell {
        CellSpec::Free => return None,
        CellSpec::Orthorhombic {
            lengths: [a, b, c],
            periodic,
        } => ([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]], periodic),
        CellSpec::Triclinic { vectors, periodic } => (vectors, periodic),
    };
    let (closed, open): (Vec<usize>, Vec<usize>) = (0..3).partition(|&axis| periodic[axis]);
    let normals = match *closed.as_slice() {
        [] => return None,
        [a] => normals(Vector3D::from(vectors[a]).normalized()).to_vec(),
        [a, b] => vec![(Vector3D::from(vectors[a]) ^ Vector3D::from(vectors[b])).normalized()],
        _ => Vec::new(),
    };
    for (axis, normal) in open.into_iter().zip(normals) {
        let heights = sys.positions.iter().map(|&p| Vector3D::from(p) * normal);
        let (low, high) = heights.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), h| {
            (low.min(h), high.max(h))
        });
        // Without atoms the extent is minus infinity.
        vectors[axis] = *(normal * ((high - low).max(0.0) + 2.0 * cutoff));
    }
    Some(vectors)
}

/// Two unit vectors `v` and `w` with `v ^ w == u` for the unit vector `u`.
fn normals(u: Vector3D) -> [Vector3D; 2] {
    // The coordinate axis with the smallest component along `u` is not parallel to it.
    let axis = (0..3).fold(0, |k, i| if u[i].abs() < u[k].abs() { i } else { k });
    let mut e = Vector3D::zero();
    e[axis] = 1.0;
    let v = (u ^ e).normalized();
    [v, u ^ v]
}

/// A little above the `sin(theta)` up to which featomic uses the wrong recurrence.
const POLE: f64 = 0.11;

/// Rotations that turn directions from everywhere on a half sphere to the z axis, beginning with
/// the z axis itself. Points on a spiral with the golden angle cover the sphere evenly.
fn frames() -> Vec<Matrix3> {
    const COUNT: usize = 256;
    let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
    (0..COUNT)
        .map(|k| {
            let z = 1.0 - k as f64 / COUNT as f64;
            let radius = (1.0 - z * z).sqrt();
            let (sin, cos) = sincos_certified(k as f64 * golden_angle);
            let axis = Vector3D::new(radius * cos, radius * sin, z).normalized();
            let [v, w] = normals(axis);
            Matrix3::new([*v, *w, *axis])
        })
        .collect()
}

/// Index of the first of `frames` in which no neighbour is close to the z axis, by system and
/// centre atom.
///
/// For `sin(theta) <= 0.1` featomic takes `m P_l^m / sin(theta)` in the derivatives of the
/// harmonics from `-(u P_l^(m-1) - v P_l^(m+1)) / (2 cos(theta))` with
/// `u = sqrt((l + m) (l - m + 1))` and `v = sqrt((l - m) (l + m + 1))`
/// (`src/math/spherical_harmonics.rs:291-297`). The recurrence has a plus between the two terms
/// (DLMF 14.10.1), so this is too large by `v P_l^(m+1) / cos(theta)`. The values of the harmonics
/// are not affected. The power spectrum does not change when the system turns and its derivatives
/// turn with it, so another orientation gives the right numbers.
fn frame_of_each_center(
    frames: &[Matrix3],
    systems: &[SystemView<'_>],
    cutoff: f64,
) -> Result<Vec<Vec<usize>>, MetatensorError> {
    let mut chosen = Vec::with_capacity(systems.len());
    for (system, sys) in systems.iter().enumerate() {
        let neighbors = build_neighbor_list(sys, cutoff)?;
        let frame_of = |center: usize| {
            let off_axis = |frame: &Matrix3| {
                neighbors.neighbors_of(center).iter().all(|pair| {
                    let v = *frame * Vector3D::from(pair.vec);
                    hypot_certified(v[0], v[1]) > POLE * pair.dist
                })
            };
            frames.iter().position(off_axis).ok_or_else(|| {
                MetatensorError::Backend(format!(
                    "atom {center} of system {system} has a neighbour near the z axis in all \
                     {} orientations",
                    frames.len()
                ))
            })
        };
        chosen.push((0..sys.n_atoms()).map(frame_of).collect::<Result<_, _>>()?);
    }
    Ok(chosen)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    fn report() -> OracleParityReport {
        OracleParityReport {
            rgdesc_dim: 3,
            oracle_dim: 3,
            centers: 0,
            cosine_similarity: 1.0,
            max_abs_diff: 0.0,
            max_rel_diff: 0.0,
            worst: None,
        }
    }

    fn entry(center: usize, k: usize) -> OracleEntry {
        OracleEntry {
            system: 0,
            center,
            center_species: 1,
            neighbor_species: [1, 1],
            l: k,
            n1: 0,
            n2: 0,
            derivative: None,
        }
    }

    #[test]
    fn a_report_keeps_the_largest_difference_of_all_rows() {
        let mut report = report();
        report
            .add_center(&[1.0, -4.0, 2.0], &[1.0, -4.0, 2.0], |k| entry(0, k))
            .unwrap();
        assert_eq!((report.max_abs_diff, report.max_rel_diff), (0.0, 0.0));
        assert_eq!(report.worst, None);
        assert!((report.cosine_similarity - 1.0).abs() < 1e-15);

        // A small row with a large relative difference and a large row with a small one.
        report
            .add_center(&[0.0, 0.25, 1.0], &[0.0, 0.5, 1.0], |k| entry(1, k))
            .unwrap();
        report
            .add_center(&[100.0, 0.0, 1.0], &[100.0, 0.0, 0.0], |k| entry(2, k))
            .unwrap();
        assert_eq!(report.centers, 3);
        assert_eq!((report.max_abs_diff, report.max_rel_diff), (1.0, 0.25));
        assert_eq!(report.worst, Some(entry(1, 1)));
        let cosine = 1.125 / (1.0625_f64.sqrt() * 1.25_f64.sqrt());
        assert!((report.cosine_similarity - cosine).abs() < 1e-15);
    }

    #[test]
    fn rows_of_zeros() {
        let mut report = report();
        report
            .add_center(&[0.0; 3], &[0.0; 3], |k| entry(0, k))
            .unwrap();
        assert_eq!((report.centers, report.cosine_similarity), (1, 1.0));
        assert_eq!(report.worst, None);

        report
            .add_center(&[0.0, 1e-300, 0.0], &[0.0; 3], |k| entry(1, k))
            .unwrap();
        assert_eq!(report.max_rel_diff, f64::INFINITY);
        assert_eq!(report.cosine_similarity, 0.0);
        assert_eq!(report.worst, Some(entry(1, 1)));
    }

    #[test]
    fn values_that_are_not_finite_are_an_error() {
        for (ours, reference) in [
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::INFINITY, f64::INFINITY),
        ] {
            let result = report().add_center(&[0.0, ours], &[0.0, reference], |k| entry(4, k));
            let message = result.unwrap_err().to_string();
            assert!(message.contains("not finite"), "{message}");
            assert!(message.contains("center: 4"), "{message}");
        }
    }

    #[test]
    fn frames_are_rotations_with_well_separated_axes() {
        let frames = frames();
        assert_eq!(*(frames[0] * Vector3D::new(0.0, 0.0, 1.0)), [0.0, 0.0, 1.0]);
        for frame in &frames {
            let deviation = *frame * frame.transposed() - Matrix3::one();
            assert!(deviation.norm() < 1e-14);
            assert!((frame.determinant() - 1.0).abs() < 1e-14);
        }
        // A neighbour excludes a few frames only, so there is one for dozens of neighbours.
        for axis in &frames {
            let near = |frame: &&Matrix3| {
                let v = **frame * Vector3D::from(axis[2]);
                v[0].hypot(v[1]) <= POLE
            };
            let excluded = frames.iter().filter(near).count();
            assert!(excluded <= 6, "{axis:?}: {excluded}");
        }
    }

    #[test]
    fn a_neighbour_on_every_axis_moves_a_centre_to_another_frame() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5],
        ];
        let systems = [SystemView::new(&positions, None, CellSpec::Free, None).unwrap()];
        let frames = frames();
        let chosen = frame_of_each_center(&frames, &systems, 1.6).unwrap();
        // Atoms 1 and 2 have the neighbour 0 only, which is on the x or y axis.
        let first: Vec<bool> = chosen[0].iter().map(|&frame| frame == 0).collect();
        assert_eq!(first, [false, true, true, false]);
        assert!(frame_of_each_center(&frames[..1], &systems, 1.6).is_err());
    }
}
