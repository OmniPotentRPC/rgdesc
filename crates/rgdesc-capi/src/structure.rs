//! Structure classes of atoms, their bonds and their rings.

use crate::owned::{Owning, address};
use crate::{
    OwnedSystemBuffers, ffi_guard, map_core_error, prepare_out, rgdesc_abi_version,
    rgdesc_status_t, rgdesc_system_t, rgdesc_version_t,
};
use rgdesc_core::{
    CommonNeighbors, DescError, SystemView, adaptive_common_neighbor_analysis,
    common_neighbor_analysis, polyhedral_template_matching, ring_census,
};

pub const RGDESC_STRUCTURE_FCC: u32 = 0;
pub const RGDESC_STRUCTURE_HCP: u32 = 1;
pub const RGDESC_STRUCTURE_BCC: u32 = 2;
pub const RGDESC_STRUCTURE_ICOSAHEDRAL: u32 = 3;
pub const RGDESC_STRUCTURE_SIMPLE_CUBIC: u32 = 4;
pub const RGDESC_STRUCTURE_OTHER: u32 = 5;

/// C-compatible classes and bonds of every atom matching `rgdesc_cna_t`.
#[repr(C)]
#[derive(Debug)]
pub struct rgdesc_cna_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub n_atoms: usize,
    pub n_bonds: usize,
    pub classes: *const u32,
    pub cutoffs: *const f64,
    pub offsets: *const usize,
    pub neighbors: *const usize,
    pub shifts: *const i32,
    pub signatures: *const u8,
}

impl Owning for rgdesc_cna_t {
    type Arrays = CommonNeighbors;

    fn pointing_to(arrays: &CommonNeighbors) -> Self {
        Self {
            version: rgdesc_abi_version(),
            flags: 0,
            n_atoms: arrays.classes.len(),
            n_bonds: arrays.neighbors.len(),
            // `StructureClass` is represented by its number.
            classes: address(&arrays.classes).cast(),
            cutoffs: address(&arrays.cutoffs),
            offsets: address(&arrays.offsets),
            neighbors: address(&arrays.neighbors),
            shifts: address(arrays.shifts.as_flattened()),
            signatures: address(arrays.signatures.as_flattened()),
        }
    }
}

/// Common-neighbour analysis with the same cutoff for every atom.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_structure_cna(
    sys: *const rgdesc_system_t,
    cutoff: f64,
    out_cna: *mut *mut rgdesc_cna_t,
) -> rgdesc_status_t {
    analyse(sys, out_cna, |view| common_neighbor_analysis(view, cutoff))
}

/// Common-neighbour analysis with a cutoff from the neighbours of every atom.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_structure_adaptive_cna(
    sys: *const rgdesc_system_t,
    out_cna: *mut *mut rgdesc_cna_t,
) -> rgdesc_status_t {
    analyse(sys, out_cna, adaptive_common_neighbor_analysis)
}

fn analyse(
    sys: *const rgdesc_system_t,
    out_cna: *mut *mut rgdesc_cna_t,
    analysis: impl FnOnce(&SystemView<'_>) -> Result<CommonNeighbors, DescError>,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_cna, "out_cna")?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let all = analysis(&bufs.as_view()?).map_err(map_core_error)?;
        unsafe {
            *out_cna = rgdesc_cna_t::allocate(all);
        }
        Ok(())
    })
}

/// Release the result of a common-neighbour analysis (`NULL` is a safe no-op).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_cna_free(cna: *mut rgdesc_cna_t) {
    rgdesc_cna_t::release(cna);
}

/// Polyhedral template matching.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_structure_ptm(
    sys: *const rgdesc_system_t,
    rmsd_max: f64,
    out_classes: *mut u32,
    out_rmsd: *mut f64,
    out_quaternions: *mut f64,
    out_nearest_distances: *mut f64,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let matched =
            polyhedral_template_matching(&bufs.as_view()?, rmsd_max).map_err(map_core_error)?;
        let atoms = || matched.iter();
        write_rows(out_classes, atoms().map(|m| [m.class as u32]));
        write_rows(out_rmsd, atoms().map(|m| [m.rmsd]));
        write_rows(out_quaternions, atoms().map(|m| m.quaternion));
        write_rows(out_nearest_distances, atoms().map(|m| [m.nearest_distance]));
        Ok(())
    })
}

/// Rings of three, four and five atoms of a cluster.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_structure_rings(
    sys: *const rgdesc_system_t,
    cutoff: f64,
    out_counts: *mut usize,
    out_atoms: *mut u32,
) -> rgdesc_status_t {
    ffi_guard(|| {
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let census = ring_census(&bufs.as_view()?, cutoff).map_err(map_core_error)?;
        write_rows(out_counts, std::iter::once(census.counts));
        write_rows(out_atoms, census.atoms.into_iter());
        Ok(())
    })
}

/// Write one row after the other, or nothing when `out` is null.
fn write_rows<T, const N: usize>(out: *mut T, rows: impl Iterator<Item = [T; N]>) {
    if !out.is_null() {
        for (k, row) in rows.enumerate() {
            unsafe { out.cast::<[T; N]>().add(k).write(row) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::default_sys;
    use crate::{RGDESC_ABI_MAJOR, RGDESC_CELL_TRICLINIC};
    use rgdesc_core::{CellSpec, StructureClass};
    use rgdesc_status_t::{RGDESC_ERR_INVALID_CONFIG, RGDESC_ERR_NULL, RGDESC_OK};
    use std::ptr::{null, null_mut};
    use std::slice::from_raw_parts;

    /// A hexagonal close-packed crystal with the nearest distance 1 and two atoms in its cell.
    const HEXAGONAL: [[f64; 3]; 2] = [[0.0; 3], [0.0, 0.577_350_269_2, 0.816_496_580_9]];
    const VECTORS: [[f64; 3]; 3] = [
        [1.0, 0.0, 0.0],
        [-0.5, 0.866_025_403_8, 0.0],
        [0.0, 0.0, 1.632_993_161_9],
    ];

    fn hexagonal() -> rgdesc_system_t {
        let mut sys = default_sys(HEXAGONAL.as_flattened(), None, None);
        sys.cell_kind = RGDESC_CELL_TRICLINIC;
        sys.cell.copy_from_slice(VECTORS.as_flattened());
        sys.periodic = [1; 3];
        sys
    }

    fn core_view() -> SystemView<'static> {
        let cell = CellSpec::Triclinic {
            vectors: VECTORS,
            periodic: [true; 3],
        };
        SystemView::new(&HEXAGONAL, None, cell, None).unwrap()
    }

    #[test]
    fn the_numbers_of_the_classes_are_those_of_the_core() {
        for (number, class) in [
            (RGDESC_STRUCTURE_FCC, StructureClass::Fcc),
            (RGDESC_STRUCTURE_HCP, StructureClass::Hcp),
            (RGDESC_STRUCTURE_BCC, StructureClass::Bcc),
            (RGDESC_STRUCTURE_ICOSAHEDRAL, StructureClass::Icosahedral),
            (RGDESC_STRUCTURE_SIMPLE_CUBIC, StructureClass::SimpleCubic),
            (RGDESC_STRUCTURE_OTHER, StructureClass::Other),
        ] {
            assert_eq!(number, class as u32);
        }
    }

    #[test]
    fn common_neighbours_are_the_arrays_of_the_core() {
        let sys = hexagonal();
        let (mut fixed, mut adaptive) = (null_mut(), null_mut());
        assert_eq!(rgdesc_structure_cna(&sys, 1.2, &mut fixed), RGDESC_OK);
        assert_eq!(
            rgdesc_structure_adaptive_cna(&sys, &mut adaptive),
            RGDESC_OK
        );
        for (raw, want) in [
            (fixed, common_neighbor_analysis(&core_view(), 1.2)),
            (adaptive, adaptive_common_neighbor_analysis(&core_view())),
        ] {
            let (cna, want) = (unsafe { &*raw }, want.unwrap());
            assert_eq!((cna.version.major, cna.flags), (RGDESC_ABI_MAJOR, 0));
            assert_eq!((cna.n_atoms, cna.n_bonds), (2, 24));
            let classes = unsafe { from_raw_parts(cna.classes, 2) };
            assert_eq!(classes, [RGDESC_STRUCTURE_HCP; 2]);
            assert_eq!(unsafe { from_raw_parts(cna.cutoffs, 2) }, want.cutoffs);
            assert_eq!(unsafe { from_raw_parts(cna.offsets, 3) }, want.offsets);
            assert_eq!(unsafe { from_raw_parts(cna.neighbors, 24) }, want.neighbors);
            let shifts = unsafe { from_raw_parts(cna.shifts, 72) };
            assert_eq!(shifts, want.shifts.as_flattened());
            let signatures = unsafe { from_raw_parts(cna.signatures, 72) };
            assert_eq!(signatures, want.signatures.as_flattened());
            rgdesc_cna_free(raw);
        }
        rgdesc_cna_free(null_mut());
    }

    #[test]
    fn atoms_without_a_bond_have_null_arrays() {
        let pos = [0.0, 0.0, 0.0, 9.0, 0.0, 0.0];
        for (atoms, bondless) in [
            (0, default_sys(&[], None, None)),
            (2, default_sys(&pos, None, None)),
        ] {
            let mut raw = null_mut();
            assert_eq!(rgdesc_structure_cna(&bondless, 1.2, &mut raw), RGDESC_OK);
            let cna = unsafe { &*raw };
            assert_eq!((cna.n_atoms, cna.n_bonds), (atoms, 0));
            assert!(cna.neighbors.is_null() && cna.shifts.is_null() && cna.signatures.is_null());
            assert_eq!(cna.classes.is_null(), atoms == 0);
            assert_eq!(
                unsafe { from_raw_parts(cna.offsets, atoms + 1) },
                vec![0; atoms + 1]
            );
            rgdesc_cna_free(raw);
        }
    }

    #[test]
    fn a_failed_analysis_leaves_null() {
        let sys = hexagonal();
        assert_eq!(rgdesc_structure_cna(&sys, 1.2, null_mut()), RGDESC_ERR_NULL);
        assert_eq!(
            rgdesc_structure_adaptive_cna(&sys, null_mut()),
            RGDESC_ERR_NULL
        );
        let mut raw = std::ptr::dangling_mut();
        assert_eq!(rgdesc_structure_cna(null(), 1.2, &mut raw), RGDESC_ERR_NULL);
        assert!(raw.is_null());
        raw = std::ptr::dangling_mut();
        assert_eq!(
            rgdesc_structure_cna(&sys, -1.0, &mut raw),
            RGDESC_ERR_INVALID_CONFIG
        );
        assert!(raw.is_null());
    }

    #[test]
    fn template_matches_are_those_of_the_core() {
        let sys = hexagonal();
        let (mut classes, mut rmsd) = ([9; 3], [-1.0; 3]);
        let (mut quaternions, mut distances) = ([-9.0; 9], [-1.0; 3]);
        let status = rgdesc_structure_ptm(
            &sys,
            0.1,
            classes.as_mut_ptr(),
            rmsd.as_mut_ptr(),
            quaternions.as_mut_ptr(),
            distances.as_mut_ptr(),
        );
        assert_eq!(status, RGDESC_OK);
        let want = polyhedral_template_matching(&core_view(), 0.1).unwrap();
        assert_eq!(classes, [RGDESC_STRUCTURE_HCP, RGDESC_STRUCTURE_HCP, 9]);
        assert_eq!(rmsd, [want[0].rmsd, want[1].rmsd, -1.0]);
        assert_eq!(quaternions[..4], want[0].quaternion);
        assert_eq!(quaternions[4..8], want[1].quaternion);
        assert_ne!(want[0].quaternion, want[1].quaternion);
        assert_eq!(quaternions[8], -9.0);
        assert_eq!(
            distances,
            [want[0].nearest_distance, want[1].nearest_distance, -1.0]
        );

        // No array is needed, and a limit that is no number is refused.
        let limit =
            |max| rgdesc_structure_ptm(&sys, max, null_mut(), null_mut(), null_mut(), null_mut());
        assert_eq!(limit(0.1), RGDESC_OK);
        assert_eq!(limit(f64::NAN), RGDESC_ERR_INVALID_CONFIG);
    }

    #[test]
    fn rings_are_those_of_the_core() {
        // Two triangles share the edge of the atoms 0 and 2. A square is far away.
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.8, 0.0],
            [-0.5, 0.8, 0.0],
            [9.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
            [9.0, 1.0, 0.0],
        ];
        let sys = default_sys(pos.as_flattened(), None, None);
        let (mut counts, mut atoms) = ([9; 4], [9; 25]);
        let status = rgdesc_structure_rings(&sys, 1.2, counts.as_mut_ptr(), atoms.as_mut_ptr());
        assert_eq!(status, RGDESC_OK);
        assert_eq!(counts, [2, 1, 0, 9]);
        let (rows, rest) = atoms.split_at(24);
        let mut want = [[2, 0, 0], [1, 0, 0], [2, 0, 0], [1, 0, 0]].to_vec();
        want.extend([[0, 1, 0]; 4]);
        assert_eq!(rows, want.as_flattened());
        assert_eq!(rest, [9]);

        assert_eq!(
            rgdesc_structure_rings(&sys, 1.2, null_mut(), null_mut()),
            RGDESC_OK
        );
        let periodic = rgdesc_structure_rings(&hexagonal(), 1.2, counts.as_mut_ptr(), null_mut());
        assert_eq!(periodic, RGDESC_ERR_INVALID_CONFIG);
        assert_eq!(counts, [2, 1, 0, 9]);
    }
}
