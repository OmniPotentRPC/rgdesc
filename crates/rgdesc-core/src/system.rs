//! Zero-copy atomic system view supporting open, orthorhombic, triclinic, and mixed PBC.

use crate::error::DescError;

/// Periodic boundary condition specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellSpec {
    /// Non-periodic open cluster in free space.
    Free,
    /// Orthorhombic box with side lengths `[lx, ly, lz]` and per-axis periodicity.
    Orthorhombic {
        lengths: [f64; 3],
        periodic: [bool; 3],
    },
    /// General triclinic cell with row lattice vectors `[a, b, c]` and per-axis periodicity.
    Triclinic {
        vectors: [[f64; 3]; 3],
        periodic: [bool; 3],
    },
}

/// The align cell of a periodic specification, or none when every axis is open.
pub(crate) fn cell_for_align(spec: CellSpec) -> Result<Option<rgdesc_align::Cell>, DescError> {
    if !spec.is_periodic() {
        return Ok(None);
    }
    let cell = match spec {
        CellSpec::Free => return Ok(None),
        CellSpec::Orthorhombic { lengths, periodic } => {
            rgdesc_align::Cell::orthorhombic(lengths, periodic)
        }
        CellSpec::Triclinic { vectors, periodic } => rgdesc_align::Cell::new(vectors, periodic),
    };
    cell.map(Some)
        .map_err(|_| DescError::InvalidGeometry("the cell is not a valid lattice".into()))
}

impl CellSpec {
    /// `true` when any cell axis is periodic.
    ///
    /// A free cell has a finite list of interatomic distances. An orthorhombic
    /// or triclinic cell whose axes are all open does too. One periodic axis
    /// is enough to make the image list infinite.
    pub fn is_periodic(self) -> bool {
        match self {
            Self::Free => false,
            Self::Orthorhombic { periodic, .. } | Self::Triclinic { periodic, .. } => {
                periodic.iter().any(|&axis| axis)
            }
        }
    }
}

/// Borrowed view of an atomistic configuration.
#[derive(Debug, Clone)]
pub struct SystemView<'a> {
    pub positions: &'a [[f64; 3]],
    pub species: Option<&'a [u32]>,
    pub cell: CellSpec,
    /// Optional mask indicating which atoms are mobile (receive Jacobian columns).
    pub moving_mask: Option<&'a [bool]>,
}

impl<'a> SystemView<'a> {
    pub fn new(
        positions: &'a [[f64; 3]],
        species: Option<&'a [u32]>,
        cell: CellSpec,
        moving_mask: Option<&'a [bool]>,
    ) -> Result<Self, DescError> {
        let n = positions.len();
        if let Some(sp) = species
            && sp.len() != n
        {
            return Err(DescError::DimensionMismatch {
                expected: n,
                got: sp.len(),
            });
        }
        if let Some(mm) = moving_mask
            && mm.len() != n
        {
            return Err(DescError::DimensionMismatch {
                expected: n,
                got: mm.len(),
            });
        }
        Ok(Self {
            positions,
            species,
            cell,
            moving_mask,
        })
    }

    pub fn n_atoms(&self) -> usize {
        self.positions.len()
    }

    pub fn n_moving(&self) -> usize {
        match self.moving_mask {
            None => self.positions.len(),
            Some(m) => m.iter().filter(|&&b| b).count(),
        }
    }

    /// Position of every atom among the moving atoms, `None` for a frozen one.
    pub(crate) fn moving_slots(&self) -> Vec<Option<usize>> {
        let mut slots = vec![None; self.n_atoms()];
        for (slot, atom) in self.moving_indices().into_iter().enumerate() {
            slots[atom] = Some(slot);
        }
        slots
    }

    /// Displacement of every atom for the displacements `moving` of the moving atoms,
    /// three numbers each.
    pub(crate) fn atom_displacements(&self, moving: &[f64]) -> Vec<[f64; 3]> {
        let mut displacements = vec![[0.0; 3]; self.n_atoms()];
        for (atom, d) in self
            .moving_indices()
            .into_iter()
            .zip(moving.as_chunks::<3>().0)
        {
            displacements[atom] = *d;
        }
        displacements
    }

    /// A borrowed cloud of these atoms. Masses are not stored on a view.
    ///
    /// # Errors
    ///
    /// [`DescError::InvalidGeometry`] when a periodic cell is not a lattice.
    pub fn as_cloud(&self) -> Result<rgdesc_align::Cloud<'a>, DescError> {
        let mut cloud = rgdesc_align::Cloud::new(self.positions);
        if let Some(species) = self.species {
            cloud = cloud.with_species(species);
        }
        if let Some(cell) = cell_for_align(self.cell)? {
            cloud = cloud.with_cell(cell);
        }
        Ok(cloud)
    }

    pub fn moving_indices(&self) -> Vec<usize> {
        match self.moving_mask {
            None => (0..self.positions.len()).collect(),
            Some(m) => m
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i))
                .collect(),
        }
    }
}
