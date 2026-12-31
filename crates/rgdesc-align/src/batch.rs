//! Fits and distances over many frames.

use std::ops::Range;

use crate::fit::{
    aligned_rmsd, centroid, fit as fit_one, refuse_improper_translation, rmsd as rmsd_one,
};
use crate::{AlignError, Center, Cloud, Fit, FitConfig, Periodic, Point};

/// Whether a pair is fitted before its RMSD is taken.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum PairMode {
    /// After the fit.
    #[default]
    Aligned,
    /// As given.
    Direct,
}

/// Fits every frame onto `reference`.
///
/// # Errors
///
/// See [`AlignError`].
pub fn fit_batch<'a>(
    reference: impl Into<Cloud<'a>>,
    frames: &[Cloud<'_>],
    config: &FitConfig,
) -> Result<Vec<Fit>, AlignError> {
    let reference = reference.into();
    refuse_improper_translation(
        config,
        reference.cell().is_some() || frames.iter().any(|frame| frame.cell().is_some()),
    )?;
    let mut clouds = Vec::with_capacity(frames.len() + 1);
    clouds.push(reference);
    clouds.extend_from_slice(frames);
    let centers = frame_centers(&clouds, config)?;
    collect_indexed(frames, |index, frame| {
        let local = with_centers(config, centers.as_deref(), 0, index + 1);
        fit_one(reference, frame, &local)
    })
}

/// RMSD of every frame from `reference`.
///
/// [`PairMode::Aligned`] refuses [`Parity::Improper`](crate::Parity::Improper)
/// with [`Motion::TranslationOnly`](crate::Motion::TranslationOnly), and with
/// [`Periodic::Translate`] when the reference or a frame has a cell.
/// [`PairMode::Direct`] accepts that configuration, as [`crate::rmsd`] does.
///
/// # Errors
///
/// See [`AlignError`].
pub fn rmsd_batch<'a>(
    reference: impl Into<Cloud<'a>>,
    frames: &[Cloud<'_>],
    mode: PairMode,
    config: &FitConfig,
) -> Result<Vec<f64>, AlignError> {
    let reference = reference.into();
    if mode == PairMode::Aligned {
        refuse_improper_translation(
            config,
            reference.cell().is_some() || frames.iter().any(|frame| frame.cell().is_some()),
        )?;
    }
    let centers = match mode {
        PairMode::Aligned => {
            let mut clouds = Vec::with_capacity(frames.len() + 1);
            clouds.push(reference);
            clouds.extend_from_slice(frames);
            frame_centers(&clouds, config)?
        }
        PairMode::Direct => None,
    };
    collect_indexed(frames, |index, frame| {
        let local = with_centers(config, centers.as_deref(), 0, index + 1);
        pair_rmsd(reference, frame, mode, &local)
    })
}

/// Symmetric row major matrix of the RMSD between frames.
///
/// Frame `i` is the reference and frame `j` is mobile for `i < j`. The
/// diagonal is zero.
/// [`PairMode::Aligned`] applies the same improper translation refusal as
/// [`rmsd_batch`]. [`PairMode::Direct`] accepts the configuration.
///
/// # Errors
///
/// See [`AlignError`].
pub fn rmsd_matrix(
    frames: &[Cloud<'_>],
    mode: PairMode,
    config: &FitConfig,
) -> Result<Vec<f64>, AlignError> {
    if mode == PairMode::Aligned {
        refuse_improper_translation(config, frames.iter().any(|frame| frame.cell().is_some()))?;
    }
    let count = frames.len();
    same_length(frames)?;
    let centers = match mode {
        PairMode::Aligned => frame_centers(frames, config)?,
        PairMode::Direct => None,
    };
    let mut matrix = vec![0.0; count * count];
    let pairs = upper_pairs(count);
    let values = collect_pairs(&pairs, |index, other| {
        let local = with_centers(config, centers.as_deref(), index, other);
        pair_rmsd(frames[index], frames[other], mode, &local)
    })?;
    for ((index, other), value) in pairs.iter().zip(values) {
        matrix[index * count + other] = value;
        matrix[other * count + index] = value;
    }
    Ok(matrix)
}

/// Packed upper triangle of [`rmsd_matrix`] for the given rows.
///
/// For each row `i` in `rows`, and each `j` in `i + 1 .. frames.len()`, the
/// entry is the RMSD of frame `j` against frame `i`. An empty range returns
/// an empty vector.
/// [`PairMode::Aligned`] applies the same improper translation refusal as
/// [`rmsd_batch`], including when `rows` is empty.
/// [`PairMode::Direct`] accepts the configuration.
///
/// # Errors
///
/// See [`AlignError`].
pub fn rmsd_upper(
    frames: &[Cloud<'_>],
    rows: Range<usize>,
    mode: PairMode,
    config: &FitConfig,
) -> Result<Vec<f64>, AlignError> {
    if mode == PairMode::Aligned {
        refuse_improper_translation(config, frames.iter().any(|frame| frame.cell().is_some()))?;
    }
    let count = frames.len();
    if rows.start > count || rows.end > count {
        return Err(AlignError::Shape {
            expected: count,
            found: rows.end.max(rows.start),
        });
    }
    same_length(frames)?;
    let centers = match mode {
        PairMode::Aligned => frame_centers(frames, config)?,
        PairMode::Direct => None,
    };
    let mut pairs = Vec::new();
    for index in rows {
        for other in (index + 1)..count {
            pairs.push((index, other));
        }
    }
    collect_pairs(&pairs, |index, other| {
        let local = with_centers(config, centers.as_deref(), index, other);
        pair_rmsd(frames[index], frames[other], mode, &local)
    })
}

fn with_centers(
    config: &FitConfig,
    centers: Option<&[Point]>,
    reference: usize,
    mobile: usize,
) -> FitConfig {
    match centers {
        Some(centers) => config.with_center(Center::Fixed {
            reference: centers[reference],
            mobile: centers[mobile],
        }),
        None => *config,
    }
}

/// Centroids reused across pairs that share one mass table.
///
/// A periodic rotation unwraps the mobile cloud before it is centred, so
/// those pairs keep the ordinary path. A zero total does too: the public
/// centroid refuses it, and the fit decides from [`Degenerate`](crate::Degenerate).
fn frame_centers(
    frames: &[Cloud<'_>],
    config: &FitConfig,
) -> Result<Option<Vec<Point>>, AlignError> {
    if config.center != Center::Centroid || frames.is_empty() || !same_masses(frames) {
        return Ok(None);
    }
    if matches!(config.periodic, Periodic::Rotate | Periodic::Translate(_))
        && frames.iter().any(|frame| frame.cell().is_some())
    {
        return Ok(None);
    }
    let mut centers = Vec::with_capacity(frames.len());
    for frame in frames {
        match centroid(*frame, config.summation) {
            Ok(point) => centers.push(point),
            // A zero total lets the fit apply its degenerate rule. An overflow
            // is a magnitude the centroid cannot hold, and each pair then
            // scales its own coordinates.
            Err(AlignError::ZeroMass | AlignError::Overflow) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    Ok(Some(centers))
}

fn same_masses(frames: &[Cloud<'_>]) -> bool {
    let Some(first) = frames.first() else {
        return true;
    };
    match first.masses() {
        None => frames.iter().skip(1).all(|frame| frame.masses().is_none()),
        Some(_) => frames
            .windows(2)
            .all(|pair| masses_match(pair[0].masses(), pair[1].masses())),
    }
}

fn masses_match(left: Option<&[f64]>, right: Option<&[f64]>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(left, right)| left.to_bits() == right.to_bits())
        }
        _ => false,
    }
}

fn pair_rmsd(
    reference: Cloud<'_>,
    mobile: Cloud<'_>,
    mode: PairMode,
    config: &FitConfig,
) -> Result<f64, AlignError> {
    match mode {
        PairMode::Aligned => aligned_rmsd(reference, mobile, config),
        PairMode::Direct => rmsd_one(reference, mobile, config),
    }
}

fn same_length(frames: &[Cloud<'_>]) -> Result<(), AlignError> {
    let Some(first) = frames.first() else {
        return Ok(());
    };
    let expected = first.len();
    for frame in frames.iter().skip(1) {
        if frame.len() != expected {
            return Err(AlignError::Shape {
                expected,
                found: frame.len(),
            });
        }
    }
    Ok(())
}

fn upper_pairs(count: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::new();
    for index in 0..count {
        for other in (index + 1)..count {
            pairs.push((index, other));
        }
    }
    pairs
}

fn collect_indexed<T>(
    frames: &[Cloud<'_>],
    body: impl Fn(usize, Cloud<'_>) -> Result<T, AlignError> + Sync,
) -> Result<Vec<T>, AlignError>
where
    T: Send,
{
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        frames
            .par_iter()
            .enumerate()
            .map(|(index, &frame)| body(index, frame))
            .collect()
    }
    #[cfg(not(feature = "par"))]
    {
        frames
            .iter()
            .copied()
            .enumerate()
            .map(|(index, frame)| body(index, frame))
            .collect()
    }
}

fn collect_pairs<T>(
    pairs: &[(usize, usize)],
    body: impl Fn(usize, usize) -> Result<T, AlignError> + Sync,
) -> Result<Vec<T>, AlignError>
where
    T: Send,
{
    #[cfg(feature = "par")]
    {
        use rayon::prelude::*;
        pairs
            .par_iter()
            .map(|&(index, other)| body(index, other))
            .collect()
    }
    #[cfg(not(feature = "par"))]
    {
        pairs
            .iter()
            .map(|&(index, other)| body(index, other))
            .collect()
    }
}
