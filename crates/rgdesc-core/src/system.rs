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
