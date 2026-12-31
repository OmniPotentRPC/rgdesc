//! Errors of alignment.

/// Why an alignment, assignment or match was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum AlignError {
    /// Two lengths differ.
    #[error("expected a length of {expected}, found {found}")]
    Shape {
        /// Expected length.
        expected: usize,
        /// Given length.
        found: usize,
    },
    /// A mass is negative or not finite, or the table has another length.
    #[error("mass {index} is missing, negative or not finite")]
    Mass {
        /// Index of the mass, or the atom count when the length differs.
        index: usize,
    },
    /// The masses sum to zero.
    #[error("the masses sum to zero")]
    ZeroMass,
    /// A cloud has no atoms.
    #[error("the cloud has no atoms")]
    Empty,
    /// A coordinate or an intermediate value is not finite.
    #[error("a coordinate or the fit is not finite")]
    NotFinite,
    /// The cell is not a valid lattice.
    #[error("the cell is not a valid lattice")]
    Cell,
    /// Only one cloud has species, or a species table has another length.
    #[error("species must be given for every atom of both clouds or for neither")]
    Species,
    /// An option is out of range or conflicts with another.
    #[error("invalid configuration: {0}")]
    Config(&'static str),
    /// The larger cloud lacks atoms of a species of the smaller.
    #[error("the larger cloud lacks atoms of a species of the smaller cloud")]
    Coverage,
    /// No correspondence was found.
    #[error("no correspondence was found")]
    NoMatch,
    /// The assignment solver failed.
    #[error("the assignment solver failed")]
    Assignment,
    /// The arithmetic left the range of binary64.
    #[error("the arithmetic left the range of binary64")]
    Overflow,
}
