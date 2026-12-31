//! Borrowed point clouds and periodic cells.

use minimage::PartialCell;

use crate::{AlignError, Matrix3, Point};

/// A periodic cell whose rows are the lattice vectors.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    vectors: Matrix3,
    periodic: [bool; 3],
    image: PartialCell,
}

impl PartialEq for Cell {
    fn eq(&self, other: &Self) -> bool {
        self.vectors == other.vectors && self.periodic == other.periodic
    }
}

impl Cell {
    /// A cell from its lattice vectors and the periodicity of each.
    ///
    /// # Errors
    ///
    /// [`AlignError::Cell`] when the periodic vectors do not span a lattice.
    pub fn new(vectors: Matrix3, periodic: [bool; 3]) -> Result<Self, AlignError> {
        let image = PartialCell::from_ase(vectors, periodic).map_err(|_| AlignError::Cell)?;
        Ok(Self {
            vectors,
            periodic,
            image,
        })
    }

    /// A cell with edges along the coordinate axes.
    ///
    /// # Errors
    ///
    /// The errors of [`Cell::new`].
    pub fn orthorhombic(lengths: [f64; 3], periodic: [bool; 3]) -> Result<Self, AlignError> {
        let [a, b, c] = lengths;
        Self::new([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]], periodic)
    }

    /// The lattice vectors.
    #[must_use]
    pub fn vectors(&self) -> Matrix3 {
        self.vectors
    }

    /// The periodicity of each lattice vector.
    #[must_use]
    pub fn periodic(&self) -> [bool; 3] {
        self.periodic
    }

    /// Whether any lattice vector is periodic.
    #[must_use]
    pub fn is_periodic(&self) -> bool {
        self.image.periodic_count() > 0
    }

    /// The displacement from `from` to the nearest image of `to`.
    #[must_use]
    pub fn displacement(&self, from: Point, to: Point) -> Point {
        self.image.displacement_euclidean(from, to)
    }

    /// The distance from `from` to the nearest image of `to`.
    #[must_use]
    pub fn distance(&self, from: Point, to: Point) -> f64 {
        self.image.dist2_euclidean(from, to).sqrt()
    }
}

/// Borrowed coordinates with optional species, masses and cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cloud<'a> {
    positions: &'a [Point],
    species: Option<&'a [u32]>,
    masses: Option<&'a [f64]>,
    cell: Option<Cell>,
}

impl<'a> Cloud<'a> {
    /// A cloud of equal weights in free space.
    #[must_use]
    pub fn new(positions: &'a [Point]) -> Self {
        Self {
            positions,
            species: None,
            masses: None,
            cell: None,
        }
    }

    /// A cloud from flat coordinates `x0, y0, z0, x1, ...`.
    ///
    /// # Errors
    ///
    /// [`AlignError::Shape`] when the length is not a multiple of three.
    pub fn from_flat(positions: &'a [f64]) -> Result<Self, AlignError> {
        let (points, rest) = positions.as_chunks::<3>();
        if rest.is_empty() {
            Ok(Self::new(points))
        } else {
            Err(AlignError::Shape {
                expected: 3 * (points.len() + 1),
                found: positions.len(),
            })
        }
    }

    /// Sets one species label per atom.
    #[must_use]
    pub fn with_species(mut self, species: &'a [u32]) -> Self {
        self.species = Some(species);
        self
    }

    /// Sets one mass or weight per atom.
    #[must_use]
    pub fn with_masses(mut self, masses: &'a [f64]) -> Self {
        self.masses = Some(masses);
        self
    }

    /// Sets the periodic cell.
    #[must_use]
    pub fn with_cell(mut self, cell: Cell) -> Self {
        self.cell = cell.is_periodic().then_some(cell);
        self
    }

    /// Number of atoms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the cloud has no atoms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The coordinates.
    #[must_use]
    pub fn positions(&self) -> &'a [Point] {
        self.positions
    }

    /// The species labels.
    #[must_use]
    pub fn species(&self) -> Option<&'a [u32]> {
        self.species
    }

    /// The masses.
    #[must_use]
    pub fn masses(&self) -> Option<&'a [f64]> {
        self.masses
    }

    /// The cell, when one of its axes is periodic.
    #[must_use]
    pub fn cell(&self) -> Option<Cell> {
        self.cell
    }

    /// Checks masses and species lengths.
    pub(crate) fn validate_shape(&self) -> Result<(), AlignError> {
        let count = self.positions.len();
        if let Some(masses) = self.masses {
            if masses.len() != count {
                return Err(AlignError::Mass { index: count });
            }
            let refused = |mass: &f64| !(mass.is_finite() && *mass >= 0.0);
            if let Some(index) = masses.iter().position(refused) {
                return Err(AlignError::Mass { index });
            }
        }
        if self.species.is_some_and(|species| species.len() != count) {
            Err(AlignError::Species)
        } else {
            Ok(())
        }
    }

    /// Checks lengths, coordinates and masses.
    pub(crate) fn validate(&self) -> Result<(), AlignError> {
        self.validate_shape()?;
        if self
            .positions
            .as_flattened()
            .iter()
            .all(|value| value.is_finite())
        {
            Ok(())
        } else {
            Err(AlignError::NotFinite)
        }
    }
}

impl<'a> From<&'a [Point]> for Cloud<'a> {
    fn from(positions: &'a [Point]) -> Self {
        Self::new(positions)
    }
}

impl<'a> From<&'a Vec<Point>> for Cloud<'a> {
    fn from(positions: &'a Vec<Point>) -> Self {
        Self::new(positions)
    }
}

impl<'a, const N: usize> From<&'a [Point; N]> for Cloud<'a> {
    fn from(positions: &'a [Point; N]) -> Self {
        Self::new(positions)
    }
}
