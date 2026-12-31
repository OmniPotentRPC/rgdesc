//! Optional bridge converting [`readcon_core::types::ConFrame`] structures into
//! [`OwnedSystem`] / [`SystemView`] and evaluating [`Descriptor`] implementations directly.

use crate::error::DescError;
use crate::system::{CellSpec, SystemView, cell_for_align};
use crate::traits::Descriptor;
use ndarray::Array2;
use readcon_core::helpers::symbol_to_atomic_number;
use readcon_core::types::{AtomDatum, ConFrame, FrameHeader, cell_vectors};
use rgdesc_align::{AlignError, Cloud, Fit, FitConfig, Match, MatchConfig};

/// Owned atomistic configuration extracted from a [`ConFrame`], borrowable as a [`SystemView`].
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedSystem {
    /// Cartesian atomic coordinates in Angstroms (length `N`, matching `frame.atom_data` order).
    pub positions: Vec<[f64; 3]>,
    /// Atomic numbers mapped from CON element symbols (length `N`; `0` for unknown symbols).
    pub atomic_numbers: Vec<u32>,
    /// Periodic boundary cell specification derived from the CON frame header.
    pub cell: CellSpec,
    /// Optional per-atom mobility mask (`true` = moving, `false` = fixed).
    ///
    /// `None` when no atom carries a fixed flag; `Some(mask)` when at least one atom
    /// has a fixed coordinate flag (`!atom.is_fixed()`).
    pub moving_mask: Option<Vec<bool>>,
}

impl OwnedSystem {
    /// Borrow this owned configuration as a zero-copy [`SystemView`].
    pub fn as_view(&self) -> Result<SystemView<'_>, DescError> {
        SystemView::new(
            &self.positions,
            Some(self.atomic_numbers.as_slice()),
            self.cell,
            self.moving_mask.as_deref(),
        )
    }
}

fn cell_from_con_header(header: &FrameHeader) -> Result<CellSpec, DescError> {
    let periodic = header.pbc_effective();
    if periodic == [false, false, false] {
        return Ok(CellSpec::Free);
    }

    if let Some(vectors) = header.lattice_vectors() {
        if vectors.iter().flatten().any(|v| !v.is_finite()) {
            return Err(DescError::InvalidGeometry(
                "CON lattice_vectors contains non-finite entries".into(),
            ));
        }
        if vectors.iter().flatten().all(|&v| v == 0.0) {
            return Ok(CellSpec::Free);
        }
        return Ok(CellSpec::Triclinic { vectors, periodic });
    }

    if header.boxl.iter().all(|&l| l == 0.0) {
        return Ok(CellSpec::Free);
    }
    if !header.boxl.iter().all(|&l| l.is_finite() && l > 0.0) {
        return Err(DescError::InvalidGeometry(
            "CON box lengths must be finite and positive, or all zero for a free cluster".into(),
        ));
    }
    if !header
        .angles
        .iter()
        .all(|&a| a.is_finite() && a > 0.0 && a < 180.0)
    {
        return Err(DescError::InvalidGeometry(
            "CON box angles must lie strictly inside (0, 180) degrees".into(),
        ));
    }
    let vectors = cell_vectors(header.boxl, header.angles);
    if vectors.iter().flatten().any(|v| !v.is_finite()) {
        return Err(DescError::InvalidGeometry(
            "CON box lengths and angles define a singular or invalid triclinic cell".into(),
        ));
    }
    Ok(CellSpec::Triclinic { vectors, periodic })
}

/// Convert a [`ConFrame`] into an [`OwnedSystem`] containing Cartesian coordinates,
/// atomic numbers, a [`CellSpec`] (`Triclinic` for periodic cells or `Free` for
/// non-periodic / zero-box clusters), and an optional mobility mask derived from
/// CON fixed-atom flags.
pub fn system_from_con_frame(frame: &ConFrame) -> Result<OwnedSystem, DescError> {
    let n = frame.atom_data.len();
    let shape = (frame.positions.nrows(), frame.positions.ncols());
    if shape.0 != n || (n > 0 && shape.1 != 3) {
        return Err(DescError::InvalidGeometry(format!(
            "CON positions shape {shape:?} does not match atom_data length {n}"
        )));
    }

    let mut positions = Vec::with_capacity(n);
    let mut atomic_numbers = Vec::with_capacity(n);
    for (i, atom) in frame.atom_data.iter().enumerate() {
        let pos = frame.xyz_at(i);
        if pos.iter().any(|c| !c.is_finite()) {
            return Err(DescError::InvalidGeometry(format!(
                "non-finite Cartesian coordinate on CON atom {i}"
            )));
        }
        positions.push(pos);

        let z_u64 = symbol_to_atomic_number(atom.symbol.trim());
        let z = u32::try_from(z_u64).map_err(|_| {
            DescError::InvalidGeometry(format!("atomic number {z_u64} out of u32 range"))
        })?;
        atomic_numbers.push(z);
    }

    let cell = cell_from_con_header(&frame.header)?;
    let moving_mask = if frame.atom_data.iter().any(AtomDatum::is_fixed) {
        Some(frame.atom_data.iter().map(|a| !a.is_fixed()).collect())
    } else {
        None
    };

    Ok(OwnedSystem {
        positions,
        atomic_numbers,
        cell,
        moving_mask,
    })
}

/// Evaluate `desc` on a [`ConFrame`], returning the descriptor feature vector.
pub fn eval_con_frame(desc: &dyn Descriptor, frame: &ConFrame) -> Result<Vec<f64>, DescError> {
    let owned = system_from_con_frame(frame)?;
    let view = owned.as_view()?;
    desc.compute(&view)
}

/// Evaluate `desc` and its dense Cartesian Jacobian `[D, 3 * n_moving]` on a [`ConFrame`].
pub fn eval_con_frame_with_jacobian(
    desc: &dyn Descriptor,
    frame: &ConFrame,
) -> Result<(Vec<f64>, Array2<f64>), DescError> {
    let owned = system_from_con_frame(frame)?;
    let view = owned.as_view()?;
    desc.compute_with_jacobian(&view)
}

/// Positions, species, masses and cell owned so a [`Cloud`] can borrow them.
#[derive(Debug, Clone, PartialEq)]
pub struct ConCloud {
    positions: Vec<[f64; 3]>,
    species: Vec<u32>,
    masses: Vec<f64>,
    cell: Option<rgdesc_align::Cell>,
}

impl ConCloud {
    /// Copies the atoms of a frame. A missing periodic-boundary key is periodic, as
    /// [`readcon_core::types::FrameHeader::pbc_effective`] already decides.
    ///
    /// # Errors
    ///
    /// The errors of [`system_from_con_frame`], plus a mass that is negative or not finite.
    pub fn from_frame(frame: &ConFrame) -> Result<Self, DescError> {
        let owned = system_from_con_frame(frame)?;
        let count = owned.positions.len();
        if frame.masses.len() != count {
            return Err(DescError::DimensionMismatch {
                expected: count,
                got: frame.masses.len(),
            });
        }
        let masses: Vec<f64> = (0..count)
            .map(|index| frame.masses.get_f64(index))
            .collect();
        if let Some(index) = masses
            .iter()
            .position(|mass| !(mass.is_finite() && *mass >= 0.0))
        {
            return Err(DescError::InvalidGeometry(format!(
                "mass {index} is missing, negative or not finite"
            )));
        }
        let cell = cell_for_align(owned.cell)?;
        Ok(Self {
            positions: owned.positions,
            species: owned.atomic_numbers,
            masses,
            cell,
        })
    }

    /// Borrows the atoms as a cloud. Masses that are all zero are left off, so the fit weighs
    /// every atom equally.
    #[must_use]
    pub fn cloud(&self) -> Cloud<'_> {
        let mut cloud = Cloud::new(&self.positions).with_species(&self.species);
        if self.masses.iter().any(|mass| *mass != 0.0) {
            cloud = cloud.with_masses(&self.masses);
        }
        if let Some(cell) = self.cell {
            cloud = cloud.with_cell(cell);
        }
        cloud
    }
}

fn align_error(err: AlignError) -> DescError {
    match err {
        AlignError::Shape { expected, found } => DescError::DimensionMismatch {
            expected,
            got: found,
        },
        AlignError::Config(message) => DescError::InvalidConfig(message.to_string()),
        AlignError::NoMatch | AlignError::Assignment => DescError::LinearAlgebra(err.to_string()),
        AlignError::Species
        | AlignError::Mass { .. }
        | AlignError::ZeroMass
        | AlignError::Empty
        | AlignError::NotFinite
        | AlignError::Cell
        | AlignError::Coverage
        | AlignError::Overflow => DescError::InvalidGeometry(err.to_string()),
        _ => DescError::Unsupported(err.to_string()),
    }
}

/// Fits the atoms of `mobile` onto `reference`.
///
/// # Errors
///
/// See [`DescError`].
pub fn align_con_frames(
    reference: &ConFrame,
    mobile: &ConFrame,
    config: &FitConfig,
) -> Result<Fit, DescError> {
    let reference = ConCloud::from_frame(reference)?;
    let mobile = ConCloud::from_frame(mobile)?;
    rgdesc_align::fit(reference.cloud(), mobile.cloud(), config).map_err(align_error)
}

/// Matches the atoms of `mobile` onto `reference`.
///
/// # Errors
///
/// See [`DescError`].
pub fn match_con_frames(
    reference: &ConFrame,
    mobile: &ConFrame,
    config: &MatchConfig,
) -> Result<Match, DescError> {
    let reference = ConCloud::from_frame(reference)?;
    let mobile = ConCloud::from_frame(mobile)?;
    rgdesc_align::match_structures(reference.cloud(), mobile.cloud(), config).map_err(align_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair::{MorsePairConfig, MorsePairDescriptor};
    use crate::schema::{Aggregation, Normalization};
    use crate::soap::{SoapConfig, SoapDescriptor};
    use readcon_core::storage_dtype::FloatArray2;

    #[test]
    fn periodic_con_frame_converts_with_fixed_flags_and_evaluates_soap() {
        let mut builder = ConFrame::builder([10.0, 10.0, 10.0], [90.0, 90.0, 90.0]);
        builder
            .add_atom("C", 1.0, 1.0, 1.0, [false, false, false], 0, 12.011)
            .add_atom("N", 2.15, 1.12, 0.95, [false, false, false], 1, 14.007)
            .add_atom("H", 0.55, 2.02, 1.18, [true, true, true], 2, 1.008);
        let frame = builder.build().unwrap();

        let owned = system_from_con_frame(&frame).unwrap();
        assert_eq!(owned.positions.len(), 3);
        assert_eq!(owned.atomic_numbers, [6, 7, 1]);
        assert_eq!(owned.moving_mask, Some(vec![true, true, false]));
        match owned.cell {
            CellSpec::Triclinic { vectors, periodic } => {
                assert_eq!(periodic, [true, true, true]);
                assert!((vectors[0][0] - 10.0).abs() < 1e-12);
                assert!((vectors[1][1] - 10.0).abs() < 1e-12);
                assert!((vectors[2][2] - 10.0).abs() < 1e-12);
            }
            other => panic!("expected Triclinic cell, got {other:?}"),
        }

        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 4.0,
            max_radial: 3,
            max_angular: 2,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::SystemMean,
            normalization: Normalization::ContractiveL2,
            ..Default::default()
        })
        .unwrap();

        let val = eval_con_frame(&soap, &frame).unwrap();
        let (val_j, jac) = eval_con_frame_with_jacobian(&soap, &frame).unwrap();
        assert_eq!(val.len(), val_j.len());
        assert_eq!(jac.nrows(), val.len());
        assert_eq!(jac.ncols(), 6); // 2 mobile atoms * 3 Cartesian coordinates
        for (&a, &b) in val.iter().zip(val_j.iter()) {
            assert!((a - b).abs() < 1e-14);
        }
        assert!(jac.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn free_cluster_and_non_periodic_con_frames_map_to_free_cell() {
        let mut builder = ConFrame::builder([0.0, 0.0, 0.0], [90.0, 90.0, 90.0]);
        builder
            .add_atom("O", 0.0, 0.0, 0.0, [false, false, false], 0, 15.999)
            .add_atom("H", 0.75, 0.58, 0.0, [false, false, false], 1, 1.008)
            .add_atom("H", -0.75, 0.58, 0.0, [false, false, false], 2, 1.008);
        let frame_zero_box = builder.build().unwrap();

        let owned = system_from_con_frame(&frame_zero_box).unwrap();
        assert_eq!(owned.cell, CellSpec::Free);
        assert_eq!(owned.moving_mask, None);
        assert_eq!(owned.atomic_numbers, [8, 1, 1]);

        let morse = MorsePairDescriptor::new(MorsePairConfig::default()).unwrap();
        let (val, jac) = eval_con_frame_with_jacobian(&morse, &frame_zero_box).unwrap();
        assert_eq!(val.len(), 3);
        assert_eq!(jac.dim(), (3, 9));

        let mut pbc_off = ConFrame::builder([12.0, 12.0, 12.0], [90.0, 90.0, 90.0]);
        pbc_off.add_atom("Ar", 0.0, 0.0, 0.0, [false, false, false], 0, 39.948);
        let mut frame_non_periodic = pbc_off.build().unwrap();
        frame_non_periodic.header.set_pbc([false, false, false]);
        let owned_np = system_from_con_frame(&frame_non_periodic).unwrap();
        assert_eq!(owned_np.cell, CellSpec::Free);
        assert_eq!(owned_np.atomic_numbers, [18]);
    }

    #[test]
    fn coordinates_that_do_not_match_the_atom_records_are_refused() {
        let mut builder = ConFrame::builder([10.0, 10.0, 10.0], [90.0, 90.0, 90.0]);
        builder
            .add_atom("C", 1.0, 1.0, 1.0, [false, false, false], 0, 12.011)
            .add_atom("O", 2.1, 1.0, 1.0, [false, false, false], 1, 15.999);
        let frame = builder.build().unwrap();
        assert!(system_from_con_frame(&frame).is_ok());

        let mut extra_record = frame.clone();
        extra_record.atom_data.push(frame.atom_data[0].clone());
        let mut no_coordinates = frame.clone();
        no_coordinates.positions = FloatArray2::zeros_f64(0, 3);
        let mut two_columns = frame;
        two_columns.positions = FloatArray2::zeros_f64(2, 2);
        for (frame, shape) in [
            (extra_record, "(2, 3)"),
            (no_coordinates, "(0, 3)"),
            (two_columns, "(2, 2)"),
        ] {
            match system_from_con_frame(&frame) {
                Err(DescError::InvalidGeometry(message)) => {
                    assert!(message.contains(shape), "{message}");
                }
                other => panic!("expected a refused shape {shape}, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_missing_pbc_key_is_periodic() {
        let mut builder = ConFrame::builder([8.0, 9.0, 10.0], [90.0, 90.0, 90.0]);
        builder.add_atom("He", 1.0, 2.0, 3.0, [false, false, false], 0, 4.003);
        let mut frame = builder.build().unwrap();
        frame.header.metadata.remove("pbc");
        assert_eq!(frame.header.pbc(), None);
        let cloud = ConCloud::from_frame(&frame).unwrap();
        let cell = cloud.cloud().cell().expect("a periodic cell");
        assert_eq!(cell.periodic(), [true, true, true]);
        assert!((cell.vectors()[0][0] - 8.0).abs() < 1e-12);
        assert_eq!(cloud.cloud().species(), Some([2_u32].as_slice()));
        let masses = cloud.cloud().masses().expect("the mass from the builder");
        assert!((masses[0] - 4.003).abs() < 1e-12);
    }

    #[test]
    fn invalid_con_cell_returns_invalid_geometry_error() {
        let mut bad_len = ConFrame::builder([-1.0, 10.0, 10.0], [90.0, 90.0, 90.0]);
        bad_len.add_atom("H", 0.0, 0.0, 0.0, [false, false, false], 0, 1.008);
        let frame_bad_len = bad_len.build().unwrap();
        assert!(matches!(
            system_from_con_frame(&frame_bad_len),
            Err(DescError::InvalidGeometry(_))
        ));

        let mut bad_ang = ConFrame::builder([10.0, 10.0, 10.0], [90.0, 180.0, 90.0]);
        bad_ang.add_atom("H", 0.0, 0.0, 0.0, [false, false, false], 0, 1.008);
        let frame_bad_ang = bad_ang.build().unwrap();
        assert!(matches!(
            system_from_con_frame(&frame_bad_ang),
            Err(DescError::InvalidGeometry(_))
        ));
    }
}
