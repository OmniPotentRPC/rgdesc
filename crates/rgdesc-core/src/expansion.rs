//! Spherical expansion of the neighbour density around one centre.
//!
//! The neighbours \(j\) of a centre are expanded in radial functions and real
//! spherical harmonics,
//!
//! \[
//!   c_{nlm} = \sum_j w_j\, h_{nlm}(\mathbf{r}_j), \qquad
//!   h_{nlm}(\mathbf{r}) = R_{nl}(r)\, Y_{lm}(\hat{\mathbf{r}}),
//! \]
//!
//! where \(R_{nl}\) contains the cutoff. [`NeighborExpansion`] adds one neighbour at a
//! time, so the caller keeps its own neighbour list, periodic images and weights
//! \(w_j\). [`SoapDescriptor`](crate::SoapDescriptor) and
//! [`AceDescriptor`](crate::AceDescriptor) are built on it with the radial functions of
//! [`SmoothedBasis`]; any other [`RadialFunctions`] can take their place.

use crate::neighbors::NeighborList;
use crate::spherical::{
    CutoffSmoothing, RadialBasis, n_lm, real_spherical_harmonics_and_grad,
    real_spherical_harmonics_and_grad_jet,
};
use std::ops::Range;

/// Radial functions \(R_{nl}(r)\) of a spherical expansion, cutoff included.
///
/// Every buffer has one entry per function, at index `n * (max_angular() + 1) + l`.
pub trait RadialFunctions {
    /// Number of radial channels \(n_{\max}\).
    fn max_radial(&self) -> usize;

    /// Highest angular momentum \(l_{\max}\).
    fn max_angular(&self) -> usize;

    /// Write \(R_{nl}(r)\) and \(R'_{nl}(r)\) for `r > 0`.
    ///
    /// Returns `false` where all of them are zero. The buffers are then not written.
    fn eval(&self, r: f64, value: &mut [f64], slope: &mut [f64]) -> bool;

    /// Write \(R_{nl}(r)\), \(R'_{nl}(r)\) and \(R''_{nl}(r)\) for `r > 0`.
    ///
    /// Returns `false` where all of them are zero. The buffers are then not written.
    fn eval_with_curvature(
        &self,
        r: f64,
        value: &mut [f64],
        slope: &mut [f64],
        curvature: &mut [f64],
    ) -> bool;
}

/// A [`RadialBasis`] times a [`CutoffSmoothing`] that ends at the cutoff of the basis.
#[derive(Debug, Clone, Copy)]
pub struct SmoothedBasis<'a> {
    /// Radial functions without the cutoff.
    pub basis: &'a RadialBasis,
    /// Switching function of the cutoff.
    pub smoothing: CutoffSmoothing,
}

impl RadialFunctions for SmoothedBasis<'_> {
    fn max_radial(&self) -> usize {
        self.basis.max_radial
    }

    fn max_angular(&self) -> usize {
        self.basis.max_angular
    }

    fn eval(&self, r: f64, value: &mut [f64], slope: &mut [f64]) -> bool {
        let (fc, dfc) = self.smoothing.eval_and_deriv(r, self.basis.cutoff);
        if fc == 0.0 && dfc == 0.0 {
            return false;
        }
        self.basis.eval_and_deriv(r, value, slope);
        for (value, slope) in value.iter_mut().zip(slope) {
            let (g, dg) = (*value, *slope);
            *value = fc * g;
            *slope = dfc * g + fc * dg;
        }
        true
    }

    fn eval_with_curvature(
        &self,
        r: f64,
        value: &mut [f64],
        slope: &mut [f64],
        curvature: &mut [f64],
    ) -> bool {
        let (fc, dfc, d2fc) = self.smoothing.eval_deriv_and_second(r, self.basis.cutoff);
        if fc == 0.0 && dfc == 0.0 && d2fc == 0.0 {
            return false;
        }
        self.basis.eval_deriv_and_second(r, value, slope, curvature);
        for ((value, slope), curvature) in value.iter_mut().zip(slope).zip(curvature) {
            let (g, dg, d2g) = (*value, *slope, *curvature);
            *value = fc * g;
            *slope = dfc * g + fc * dg;
            *curvature = d2fc * g + 2.0 * dfc * dg + fc * d2g;
        }
        true
    }
}

/// Buffers of [`NeighborExpansion::add_with_jet`], one entry per coefficient of a block.
///
/// The first two collect over the neighbours, the last two hold the values of the
/// neighbour that was added last.
#[derive(Debug)]
pub struct ExpansionJet<'a> {
    /// Receives \(w\,h(\mathbf{r})\) in addition to what it holds.
    pub coefficients: &'a mut [f64],
    /// Receives \(w\,\nabla h(\mathbf{r}) \cdot \mathbf{v}\) in addition to what it holds.
    pub coefficients_along: &'a mut [f64],
    /// Set to \(w\,\nabla h(\mathbf{r})\).
    pub gradient: &'a mut [[f64; 3]],
    /// Set to \(w\,\nabla\nabla h(\mathbf{r})\,\mathbf{v}\).
    pub gradient_along: &'a mut [[f64; 3]],
}

/// Contributions of single neighbours to the expansion around one centre.
///
/// The coefficients of the radial channels form a block of
/// [`block_len`](Self::block_len) entries, \(c_{nlm}\) at index
/// `n * n_lm(l_max) + lm_index(l, m)`. Neighbours of several species go to one block each.
///
/// ```
/// use rgdesc_core::{
///     CutoffSmoothing, NeighborExpansion, RadialBasis, RadialBasisKind, SmoothedBasis,
/// };
///
/// let basis = RadialBasis::new(RadialBasisKind::Chebyshev, 3, 2, 4.0, 0.3)?;
/// let mut expansion = NeighborExpansion::new(SmoothedBasis {
///     basis: &basis,
///     smoothing: CutoffSmoothing::ShiftedCosine { width: 0.5 },
/// });
/// let mut coefficients = vec![0.0; expansion.block_len()];
/// assert!(expansion.add([3.0, 0.0, 0.0], 3.0, 1.0, &mut coefficients));
/// assert!(!expansion.add([0.0, 5.0, 0.0], 5.0, 1.0, &mut coefficients));
/// # Ok::<(), rgdesc_core::DescError>(())
/// ```
#[derive(Debug, Clone)]
pub struct NeighborExpansion<R> {
    radial: R,
    value: Vec<f64>,
    slope: Vec<f64>,
    curvature: Vec<f64>,
    ylm: Vec<f64>,
    ylm_grad: Vec<[f64; 3]>,
    ylm_along: Vec<f64>,
    ylm_grad_along: Vec<[f64; 3]>,
    /// `ylm_grad` and `ylm_grad_along` along the first direction of `add_second_order`.
    ylm_projected: [Vec<f64>; 2],
}

impl<R: RadialFunctions> NeighborExpansion<R> {
    /// Expansion in the radial functions `radial`.
    pub fn new(radial: R) -> Self {
        let n_radial = radial.max_radial() * (radial.max_angular() + 1);
        let nlm = n_lm(radial.max_angular());
        Self {
            radial,
            value: vec![0.0; n_radial],
            slope: vec![0.0; n_radial],
            curvature: vec![0.0; n_radial],
            ylm: vec![0.0; nlm],
            ylm_grad: vec![[0.0; 3]; nlm],
            ylm_along: vec![0.0; nlm],
            ylm_grad_along: vec![[0.0; 3]; nlm],
            ylm_projected: [vec![0.0; nlm], vec![0.0; nlm]],
        }
    }

    /// Number of coefficients in the block of one species.
    pub fn block_len(&self) -> usize {
        self.radial.max_radial() * self.ylm.len()
    }

    /// Add `weight` times \(h(\mathbf{r})\) of the neighbour at `displacement` to
    /// `coefficients`.
    ///
    /// `distance` is the length of `displacement` and positive. Returns `false`, and adds
    /// nothing, for a neighbour outside the cutoff.
    pub fn add(
        &mut self,
        displacement: [f64; 3],
        distance: f64,
        weight: f64,
        coefficients: &mut [f64],
    ) -> bool {
        debug_assert_eq!(coefficients.len(), self.block_len());
        if !self.radial.eval(distance, &mut self.value, &mut self.slope) {
            return false;
        }
        let l_max = self.radial.max_angular();
        real_spherical_harmonics_and_grad(displacement, l_max, &mut self.ylm, &mut self.ylm_grad);
        let channels = coefficients.chunks_exact_mut(self.ylm.len());
        for (channel, value) in channels.zip(self.value.chunks_exact(l_max + 1)) {
            for l in 0..=l_max {
                let rad = weight * value[l];
                for lm in l * l..(l + 1) * (l + 1) {
                    channel[lm] += rad * self.ylm[lm];
                }
            }
        }
        true
    }

    /// As [`add`](Self::add), and set `gradient` to `weight` times
    /// \(\nabla h(\mathbf{r})\), the derivative with respect to the displacement.
    ///
    /// `gradient` is not written for a neighbour outside the cutoff.
    pub fn add_with_gradient(
        &mut self,
        displacement: [f64; 3],
        distance: f64,
        weight: f64,
        coefficients: &mut [f64],
        gradient: &mut [[f64; 3]],
    ) -> bool {
        debug_assert_eq!(coefficients.len(), self.block_len());
        debug_assert_eq!(gradient.len(), self.block_len());
        if !self.radial.eval(distance, &mut self.value, &mut self.slope) {
            return false;
        }
        let l_max = self.radial.max_angular();
        real_spherical_harmonics_and_grad(displacement, l_max, &mut self.ylm, &mut self.ylm_grad);
        let unit = unit_vector(displacement, distance);
        let nlm = self.ylm.len();
        for n in 0..self.radial.max_radial() {
            for l in 0..=l_max {
                let rad = weight * self.value[n * (l_max + 1) + l];
                let drad = weight * self.slope[n * (l_max + 1) + l];
                for lm in l * l..(l + 1) * (l + 1) {
                    let y = self.ylm[lm];
                    coefficients[n * nlm + lm] += rad * y;
                    gradient[n * nlm + lm] =
                        product_gradient(rad, drad, unit, y, self.ylm_grad[lm]);
                }
            }
        }
        true
    }

    /// Second-order counterpart of [`add_with_gradient`](Self::add_with_gradient): the
    /// value and the gradient of the neighbour, and the derivative of both along
    /// `direction`, a change \(\mathbf{v}\) of the displacement.
    ///
    /// The buffers of `jet` are not written for a neighbour outside the cutoff.
    pub fn add_with_jet(
        &mut self,
        displacement: [f64; 3],
        distance: f64,
        weight: f64,
        direction: [f64; 3],
        jet: ExpansionJet<'_>,
    ) -> bool {
        debug_assert_eq!(jet.coefficients.len(), self.block_len());
        debug_assert_eq!(jet.coefficients_along.len(), self.block_len());
        debug_assert_eq!(jet.gradient.len(), self.block_len());
        debug_assert_eq!(jet.gradient_along.len(), self.block_len());
        if !self.radial.eval_with_curvature(
            distance,
            &mut self.value,
            &mut self.slope,
            &mut self.curvature,
        ) {
            return false;
        }
        let l_max = self.radial.max_angular();
        real_spherical_harmonics_and_grad_jet(
            displacement,
            direction,
            l_max,
            &mut self.ylm,
            &mut self.ylm_grad,
            &mut self.ylm_along,
            &mut self.ylm_grad_along,
        );
        let inv_r = 1.0 / distance;
        let unit = unit_vector(displacement, distance);
        // Derivatives of the distance and of the unit vector along `direction`.
        let dist_along = dot(unit, direction);
        let unit_along = [0, 1, 2].map(|a| (direction[a] - dist_along * unit[a]) * inv_r);
        let nlm = self.ylm.len();
        for n in 0..self.radial.max_radial() {
            for l in 0..=l_max {
                let rad = weight * self.value[n * (l_max + 1) + l];
                let drad = weight * self.slope[n * (l_max + 1) + l];
                let d2rad = weight * self.curvature[n * (l_max + 1) + l];
                let (of_l, at) = (degree(0, l), degree(n * nlm, l));
                let (y, dy) = (&self.ylm[of_l.clone()], &self.ylm_grad[of_l.clone()]);
                let y_along = &self.ylm_along[of_l.clone()];
                let dy_along = &self.ylm_grad_along[of_l];
                let coefficients = &mut jet.coefficients[at.clone()];
                let coefficients_along = &mut jet.coefficients_along[at.clone()];
                let gradient = &mut jet.gradient[at.clone()];
                let gradient_along = &mut jet.gradient_along[at];
                for m in 0..=2 * l {
                    coefficients[m] += rad * y[m];
                    coefficients_along[m] += drad * dist_along * y[m] + rad * y_along[m];
                    gradient[m] = product_gradient(rad, drad, unit, y[m], dy[m]);
                    // The gradient is drad * y * unit + rad * dy. These are the
                    // derivatives of its factors, sorted by the vector they multiply.
                    let of_unit = d2rad * dist_along * y[m] + drad * y_along[m];
                    let of_unit_along = drad * y[m];
                    let of_dy = drad * dist_along;
                    gradient_along[m] = [0, 1, 2].map(|a| {
                        of_unit * unit[a]
                            + of_unit_along * unit_along[a]
                            + of_dy * dy[m][a]
                            + rad * dy_along[m][a]
                    });
                }
            }
        }
        true
    }

    /// Add a neighbour to the coefficients and to their derivatives along `u`, along `v`
    /// and along both, the order of `blocks`. `u` and `v` are changes of the displacement.
    ///
    /// The sums are those of [`add_with_jet`](Self::add_with_jet) after a projection on
    /// `u`. Here the harmonics are projected once for all radial channels, and the product
    /// rule for \(R(r)\,Y(\hat{\mathbf{r}})\) needs numbers instead of vectors.
    fn add_second_order(
        &mut self,
        displacement: [f64; 3],
        distance: f64,
        [u, v]: [[f64; 3]; 2],
        blocks: [&mut [f64]; 4],
    ) -> bool {
        debug_assert!(blocks.iter().all(|b| b.len() == self.block_len()));
        if !self.radial.eval_with_curvature(
            distance,
            &mut self.value,
            &mut self.slope,
            &mut self.curvature,
        ) {
            return false;
        }
        let l_max = self.radial.max_angular();
        real_spherical_harmonics_and_grad_jet(
            displacement,
            v,
            l_max,
            &mut self.ylm,
            &mut self.ylm_grad,
            &mut self.ylm_along,
            &mut self.ylm_grad_along,
        );
        let [ylm_u, ylm_uv] = &mut self.ylm_projected;
        for lm in 0..ylm_u.len() {
            ylm_u[lm] = dot(self.ylm_grad[lm], u);
            ylm_uv[lm] = dot(self.ylm_grad_along[lm], u);
        }
        // Derivatives of the distance.
        let unit = unit_vector(displacement, distance);
        let (r_u, r_v) = (dot(unit, u), dot(unit, v));
        let r_uv = (dot(u, v) - r_u * r_v) / distance;
        let nlm = self.ylm.len();
        let [c, c_u, c_v, c_uv] = blocks;
        for n in 0..self.radial.max_radial() {
            for l in 0..=l_max {
                let rad = self.value[n * (l_max + 1) + l];
                let drad = self.slope[n * (l_max + 1) + l];
                let d2rad = self.curvature[n * (l_max + 1) + l];
                let (rad_u, rad_v) = (drad * r_u, drad * r_v);
                let rad_uv = d2rad * r_u * r_v + drad * r_uv;
                let (of_l, at) = (degree(0, l), degree(n * nlm, l));
                let (y, y_u) = (&self.ylm[of_l.clone()], &ylm_u[of_l.clone()]);
                let (y_v, y_uv) = (&self.ylm_along[of_l.clone()], &ylm_uv[of_l]);
                let (c, c_u) = (&mut c[at.clone()], &mut c_u[at.clone()]);
                let (c_v, c_uv) = (&mut c_v[at.clone()], &mut c_uv[at]);
                for m in 0..=2 * l {
                    c[m] += rad * y[m];
                    c_u[m] += rad_u * y[m] + rad * y_u[m];
                    c_v[m] += rad_v * y[m] + rad * y_v[m];
                    c_uv[m] += rad_uv * y[m] + rad_u * y_v[m] + rad_v * y_u[m] + rad * y_uv[m];
                }
            }
        }
        true
    }
}

/// Neighbour density around every atom of a neighbour list.
///
/// The coefficients of an atom have one block per species channel.
pub(crate) struct ListExpansion<'a, R> {
    expansion: NeighborExpansion<R>,
    list: &'a NeighborList,
    /// Species channel of every atom.
    species: &'a [usize],
}

/// Derivatives of the coefficients of every atom along displacements `u` and `v` of all
/// atoms.
pub(crate) struct SecondOrderCoefficients {
    pub(crate) along_u: Vec<Vec<f64>>,
    pub(crate) along_v: Vec<Vec<f64>>,
    pub(crate) along_uv: Vec<Vec<f64>>,
}

/// Derivatives of the coefficients of every atom along a displacement `v` of all atoms,
/// and the gradients they are made of.
pub(crate) struct PairJets {
    pub(crate) along: Vec<Vec<f64>>,
    /// Gradient of every pair, empty for a pair that is rigid or outside the cutoff.
    pub(crate) gradients: Vec<Vec<[f64; 3]>>,
    /// Derivative of `gradients` along `v`, empty for the same pairs.
    pub(crate) gradients_along: Vec<Vec<[f64; 3]>>,
}

impl<'a, R: RadialFunctions> ListExpansion<'a, R> {
    pub(crate) fn new(radial: R, list: &'a NeighborList, species: &'a [usize]) -> Self {
        Self {
            expansion: NeighborExpansion::new(radial),
            list,
            species,
        }
    }

    /// Entries of the block that atom `j` contributes to.
    fn block(&self, j: usize) -> Range<usize> {
        let len = self.expansion.block_len();
        self.species[j] * len..(self.species[j] + 1) * len
    }

    /// Add the neighbours of every atom to its `coefficients`.
    pub(crate) fn add(&mut self, coefficients: &mut [Vec<f64>]) {
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            for p in self.list.neighbors_of(i) {
                let block = self.block(p.j);
                self.expansion
                    .add(p.vec, p.dist, 1.0, &mut coefficients[block]);
            }
        }
    }

    /// As [`add`](Self::add), and return the gradient of every pair with respect to its
    /// displacement, zero for a pair outside the cutoff.
    pub(crate) fn add_with_gradients(
        &mut self,
        coefficients: &mut [Vec<f64>],
    ) -> Vec<Vec<[f64; 3]>> {
        let len = self.expansion.block_len();
        let mut gradients = vec![vec![[0.0; 3]; len]; self.list.pairs.len()];
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            for k in self.list.offsets[i]..self.list.offsets[i + 1] {
                let p = self.list.pairs[k];
                let block = self.block(p.j);
                self.expansion.add_with_gradient(
                    p.vec,
                    p.dist,
                    1.0,
                    &mut coefficients[block],
                    &mut gradients[k],
                );
            }
        }
        gradients
    }

    /// As [`add`](Self::add), and return the derivatives of the coefficients along the
    /// displacements `u` and `v` of all atoms.
    pub(crate) fn add_with_second_order(
        &mut self,
        coefficients: &mut [Vec<f64>],
        u: &[[f64; 3]],
        v: &[[f64; 3]],
    ) -> SecondOrderCoefficients {
        let zeros = || coefficients.iter().map(|c| vec![0.0; c.len()]).collect();
        let mut out = SecondOrderCoefficients {
            along_u: zeros(),
            along_v: zeros(),
            along_uv: zeros(),
        };
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            for p in self.list.neighbors_of(i) {
                let block = self.block(p.j);
                self.expansion.add_second_order(
                    p.vec,
                    p.dist,
                    [difference(u[p.j], u[i]), difference(v[p.j], v[i])],
                    [
                        &mut coefficients[block.clone()],
                        &mut out.along_u[i][block.clone()],
                        &mut out.along_v[i][block.clone()],
                        &mut out.along_uv[i][block],
                    ],
                );
            }
        }
        out
    }

    /// As [`add`](Self::add), and return the gradients of the pairs and all derivatives
    /// along the displacement `v` of all atoms.
    ///
    /// A pair is rigid if neither atom is one that `moves`, or if both are images of the
    /// same atom. It contributes to the coefficients only.
    pub(crate) fn add_with_jets(
        &mut self,
        coefficients: &mut [Vec<f64>],
        v: &[[f64; 3]],
        moves: impl Fn(usize) -> bool,
    ) -> PairJets {
        let len = self.expansion.block_len();
        let mut out = PairJets {
            along: coefficients.iter().map(|c| vec![0.0; c.len()]).collect(),
            gradients: vec![Vec::new(); self.list.pairs.len()],
            gradients_along: vec![Vec::new(); self.list.pairs.len()],
        };
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            for k in self.list.offsets[i]..self.list.offsets[i + 1] {
                let p = self.list.pairs[k];
                let block = self.block(p.j);
                if i == p.j || !(moves(i) || moves(p.j)) {
                    self.expansion
                        .add(p.vec, p.dist, 1.0, &mut coefficients[block]);
                    continue;
                }
                let mut gradient = vec![[0.0; 3]; len];
                let mut gradient_along = vec![[0.0; 3]; len];
                let jet = ExpansionJet {
                    coefficients: &mut coefficients[block.clone()],
                    coefficients_along: &mut out.along[i][block],
                    gradient: &mut gradient,
                    gradient_along: &mut gradient_along,
                };
                let direction = difference(v[p.j], v[i]);
                if self
                    .expansion
                    .add_with_jet(p.vec, p.dist, 1.0, direction, jet)
                {
                    out.gradients[k] = gradient;
                    out.gradients_along[k] = gradient_along;
                }
            }
        }
        out
    }
}

/// Entries of the harmonics of degree `l` in the channel that begins at `start`.
fn degree(start: usize, l: usize) -> Range<usize> {
    start + l * l..start + (l + 1) * (l + 1)
}

fn difference(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit_vector(displacement: [f64; 3], distance: f64) -> [f64; 3] {
    let inv_r = 1.0 / distance;
    displacement.map(|x| x * inv_r)
}

/// Gradient of \(R(r)\,Y(\hat{\mathbf{r}})\).
#[inline]
fn product_gradient(rad: f64, drad: f64, unit: [f64; 3], y: f64, dy: [f64; 3]) -> [f64; 3] {
    [
        drad * unit[0] * y + rad * dy[0],
        drad * unit[1] * y + rad * dy[1],
        drad * unit[2] * y + rad * dy[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spherical::RadialBasisKind;
    use rgsafemath_core::unit_roundoff;

    const CUTOFF: f64 = 4.0;
    const L_MAX: usize = 4;

    /// A neighbour in front of the switching range of the cutoff, two in it, and one on
    /// the polar axis.
    const NEIGHBORS: [[f64; 3]; 4] = [
        [0.9, -0.4, 1.3],
        [-1.7, 2.1, 2.4],
        [2.0, 2.0, 2.0],
        [0.0, 0.0, -2.5],
    ];

    /// \(R_{nl}(r) = (r/r_c)^{n+l} (1 - r/r_c)^3\), which depends on both indices and is at
    /// most 1.
    #[derive(Debug, Clone, Copy)]
    struct Monomials;

    impl RadialFunctions for Monomials {
        fn max_radial(&self) -> usize {
            3
        }

        fn max_angular(&self) -> usize {
            L_MAX
        }

        fn eval(&self, r: f64, value: &mut [f64], slope: &mut [f64]) -> bool {
            let mut curvature = vec![0.0; value.len()];
            self.eval_with_curvature(r, value, slope, &mut curvature)
        }

        fn eval_with_curvature(
            &self,
            r: f64,
            value: &mut [f64],
            slope: &mut [f64],
            curvature: &mut [f64],
        ) -> bool {
            let x = r / CUTOFF;
            let q = 1.0 - x;
            if q <= 0.0 {
                return false;
            }
            for n in 0..self.max_radial() {
                for l in 0..=L_MAX {
                    let k = (n + l) as i32;
                    let of_x = [
                        x.powi(k),
                        f64::from(k) * x.powi(k - 1),
                        f64::from(k * (k - 1)) * x.powi(k - 2),
                    ];
                    let at = n * (L_MAX + 1) + l;
                    value[at] = of_x[0] * q * q * q;
                    slope[at] = (of_x[1] * q - 3.0 * of_x[0]) * q * q / CUTOFF;
                    curvature[at] =
                        ((of_x[2] * q - 6.0 * of_x[1]) * q + 6.0 * of_x[0]) * q / (CUTOFF * CUTOFF);
                }
            }
            true
        }
    }

    fn norm(v: [f64; 3]) -> f64 {
        dot(v, v).sqrt()
    }

    /// `v` moved by `step` times `direction`.
    fn moved(v: [f64; 3], step: f64, direction: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|a| v[a] + step * direction[a])
    }

    fn largest(gradient: &[[f64; 3]]) -> f64 {
        gradient
            .iter()
            .flatten()
            .fold(0.0, |max, x| x.abs().max(max))
    }

    /// Coefficients and gradient of one neighbour in the functions of [`Monomials`].
    fn one_neighbor(displacement: [f64; 3]) -> (Vec<f64>, Vec<[f64; 3]>) {
        let mut expansion = NeighborExpansion::new(Monomials);
        let mut coefficients = vec![0.0; expansion.block_len()];
        let mut gradient = vec![[f64::NAN; 3]; expansion.block_len()];
        assert!(expansion.add_with_gradient(
            displacement,
            norm(displacement),
            1.0,
            &mut coefficients,
            &mut gradient,
        ));
        (coefficients, gradient)
    }

    /// Coefficients, their derivative along `direction`, gradient, and the derivative of
    /// the gradient of one neighbour in the functions of [`Monomials`].
    #[allow(clippy::type_complexity)]
    fn one_jet(
        displacement: [f64; 3],
        direction: [f64; 3],
    ) -> (Vec<f64>, Vec<f64>, Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let mut expansion = NeighborExpansion::new(Monomials);
        let len = expansion.block_len();
        let (mut coefficients, mut along) = (vec![0.0; len], vec![0.0; len]);
        let mut gradient = vec![[f64::NAN; 3]; len];
        let mut gradient_along = vec![[f64::NAN; 3]; len];
        assert!(expansion.add_with_jet(
            displacement,
            norm(displacement),
            1.0,
            direction,
            ExpansionJet {
                coefficients: &mut coefficients,
                coefficients_along: &mut along,
                gradient: &mut gradient,
                gradient_along: &mut gradient_along,
            },
        ));
        (coefficients, along, gradient, gradient_along)
    }

    /// Rounding error of an entry whose factors are at most `scale`.
    ///
    /// Up to l = 4 an entry of a jet takes fewer than 500 rounded operations: four levels
    /// of the recurrence of the harmonics with at most 60 operations each, and the radial
    /// function, the normalization and the products with fewer than 100 in total.
    fn rounding(scale: f64) -> f64 {
        500.0 * unit_roundoff() * scale
    }

    /// Check `derivative` against central differences of `f`, whose values are at most
    /// `scale`.
    ///
    /// The truncation error of the difference with step h is \(C h^2 + O(h^4)\), so the
    /// differences with steps h and 2h are three times that error apart. This distance
    /// and the rounding error of the values divided by h bound the deviation.
    fn check_derivative(derivative: f64, f: impl Fn(f64) -> f64, scale: f64, what: &str) {
        let h = 2.0_f64.powi(-13);
        let central = |h: f64| (f(h) - f(-h)) / (2.0 * h);
        let (fine, coarse) = (central(h), central(2.0 * h));
        let bound = (fine - coarse).abs() + rounding(scale) / h;
        let error = (derivative - fine).abs();
        assert!(
            error <= bound,
            "{what}: {derivative} against {fine}, {error:e} > {bound:e}"
        );
    }

    #[test]
    fn a_block_sums_radial_times_cutoff_times_harmonic() {
        let weights = [1.0, -0.5, 2.0, 0.75];
        for kind in [
            RadialBasisKind::Gto,
            RadialBasisKind::Chebyshev,
            RadialBasisKind::SphericalBessel,
        ] {
            let basis = RadialBasis::new(kind, 3, L_MAX, CUTOFF, 0.4).unwrap();
            for smoothing in [
                CutoffSmoothing::ShiftedCosine { width: 0.6 },
                CutoffSmoothing::PolynomialC2 { width: 0.6 },
                CutoffSmoothing::None,
            ] {
                let mut expansion = NeighborExpansion::new(SmoothedBasis {
                    basis: &basis,
                    smoothing,
                });
                let nlm = n_lm(L_MAX);
                assert_eq!(expansion.block_len(), 3 * nlm);
                let mut block = vec![0.0; 3 * nlm];
                let (mut expected, mut size) = (vec![0.0; 3 * nlm], vec![0.0; 3 * nlm]);
                for (displacement, weight) in NEIGHBORS.into_iter().zip(weights) {
                    let r = norm(displacement);
                    assert!(expansion.add(displacement, r, weight, &mut block));
                    let (mut g, mut dg) = (vec![0.0; 3 * (L_MAX + 1)], vec![0.0; 3 * (L_MAX + 1)]);
                    basis.eval_and_deriv(r, &mut g, &mut dg);
                    let (mut y, mut dy) = (vec![0.0; nlm], vec![[0.0; 3]; nlm]);
                    real_spherical_harmonics_and_grad(displacement, L_MAX, &mut y, &mut dy);
                    let fc = smoothing.eval_and_deriv(r, CUTOFF).0;
                    for n in 0..3 {
                        for lm in 0..nlm {
                            let term = y[lm] * g[n * (L_MAX + 1) + lm.isqrt()] * fc * weight;
                            expected[n * nlm + lm] += term;
                            size[n * nlm + lm] += term.abs();
                        }
                    }
                }
                // Three products and at most four sums are rounded on either side.
                for k in 0..block.len() {
                    let bound = 2.0 * 7.0 * unit_roundoff() * size[k];
                    assert!(
                        (block[k] - expected[k]).abs() <= bound,
                        "{kind:?} {smoothing:?} entry {k}: {} against {}",
                        block[k],
                        expected[k]
                    );
                }
            }
        }
    }

    #[test]
    fn a_neighbor_outside_the_cutoff_changes_no_buffer() {
        let basis = RadialBasis::new(RadialBasisKind::Gto, 2, 2, CUTOFF, 0.4).unwrap();
        let mut expansion = NeighborExpansion::new(SmoothedBasis {
            basis: &basis,
            smoothing: CutoffSmoothing::ShiftedCosine { width: 0.6 },
        });
        let len = expansion.block_len();
        let (mut block, mut along) = (vec![0.25; len], vec![0.5; len]);
        let (mut gradient, mut gradient_along) = (vec![[1.0; 3]; len], vec![[2.0; 3]; len]);
        for r in [CUTOFF, 1.5 * CUTOFF] {
            let displacement = [0.0, r, 0.0];
            assert!(!expansion.add(displacement, r, 1.0, &mut block));
            assert!(!expansion.add_with_gradient(displacement, r, 1.0, &mut block, &mut gradient));
            let jet = ExpansionJet {
                coefficients: &mut block,
                coefficients_along: &mut along,
                gradient: &mut gradient,
                gradient_along: &mut gradient_along,
            };
            assert!(!expansion.add_with_jet(displacement, r, 1.0, [1.0, 0.0, 0.0], jet));
        }
        assert!(block.iter().all(|&x| x == 0.25) && along.iter().all(|&x| x == 0.5));
        assert!(gradient.iter().flatten().all(|&x| x == 1.0));
        assert!(gradient_along.iter().flatten().all(|&x| x == 2.0));
    }

    #[test]
    fn a_weight_scales_values_and_derivatives() {
        // A power of two, so that the products are exact.
        let weight = -0.25;
        let direction = [0.3, -0.8, 0.5];
        let mut expansion = NeighborExpansion::new(Monomials);
        let len = expansion.block_len();
        for displacement in NEIGHBORS {
            let (value, along, gradient, gradient_along) = one_jet(displacement, direction);
            let (mut scaled, mut scaled_along) = (vec![0.0; len], vec![0.0; len]);
            let mut scaled_gradient = vec![[0.0; 3]; len];
            let mut scaled_gradient_along = vec![[0.0; 3]; len];
            assert!(expansion.add_with_jet(
                displacement,
                norm(displacement),
                weight,
                direction,
                ExpansionJet {
                    coefficients: &mut scaled,
                    coefficients_along: &mut scaled_along,
                    gradient: &mut scaled_gradient,
                    gradient_along: &mut scaled_gradient_along,
                },
            ));
            for k in 0..len {
                assert_eq!(scaled[k], weight * value[k]);
                assert_eq!(scaled_along[k], weight * along[k]);
                assert_eq!(scaled_gradient[k], gradient[k].map(|x| weight * x));
                assert_eq!(
                    scaled_gradient_along[k],
                    gradient_along[k].map(|x| weight * x)
                );
            }
        }
    }

    #[test]
    fn the_gradient_is_the_derivative_of_the_coefficients() {
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for displacement in NEIGHBORS {
            let (_, gradient) = one_neighbor(displacement);
            for (a, axis) in axes.into_iter().enumerate() {
                for k in 0..gradient.len() {
                    check_derivative(
                        gradient[k][a],
                        |h| one_neighbor(moved(displacement, h, axis)).0[k],
                        1.0,
                        &format!("gradient of entry {k} at {displacement:?}, axis {a}"),
                    );
                }
            }
        }
    }

    #[test]
    fn a_jet_extends_the_gradient_to_second_order() {
        let direction = [0.3, -0.8, 0.5];
        for displacement in NEIGHBORS {
            let (value, gradient) = one_neighbor(displacement);
            let (jet_value, along, jet_gradient, gradient_along) = one_jet(displacement, direction);
            let steep = largest(&gradient).max(1.0);
            for k in 0..value.len() {
                assert!((jet_value[k] - value[k]).abs() <= 2.0 * rounding(1.0));
                assert!((along[k] - dot(gradient[k], direction)).abs() <= 2.0 * rounding(steep));
                for a in 0..3 {
                    assert!((jet_gradient[k][a] - gradient[k][a]).abs() <= 2.0 * rounding(steep));
                    check_derivative(
                        gradient_along[k][a],
                        |h| one_neighbor(moved(displacement, h, direction)).1[k][a],
                        steep,
                        &format!("second derivative of entry {k} at {displacement:?}, axis {a}"),
                    );
                }
            }
        }
    }

    #[test]
    fn the_second_order_sums_are_the_projected_jets() {
        let (u, v) = ([-0.6, 0.1, 0.9], [0.3, -0.8, 0.5]);
        let mut expansion = NeighborExpansion::new(Monomials);
        let len = expansion.block_len();
        for displacement in NEIGHBORS {
            let (value, along, gradient, gradient_along) = one_jet(displacement, v);
            // The sums start at another value, which they keep.
            let mut blocks = [0.5, -1.0, 2.0, 0.25].map(|start| vec![start; len]);
            let [c, c_u, c_v, c_uv] = &mut blocks;
            let out = [&mut c[..], &mut c_u[..], &mut c_v[..], &mut c_uv[..]];
            assert!(expansion.add_second_order(displacement, norm(displacement), [u, v], out));
            let [c, c_u, c_v, c_uv] = blocks;
            let steep = largest(&gradient).max(largest(&gradient_along)).max(1.0);
            for k in 0..len {
                for (sum, expected) in [
                    (c[k] - 0.5, value[k]),
                    (c_u[k] + 1.0, dot(gradient[k], u)),
                    (c_v[k] - 2.0, along[k]),
                    (c_uv[k] - 0.25, dot(gradient_along[k], u)),
                ] {
                    assert!(
                        (sum - expected).abs() <= 2.0 * rounding(3.0 * steep),
                        "entry {k} at {displacement:?}: {sum} against {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn second_derivatives_do_not_depend_on_the_order() {
        let (u, v) = ([0.3, -0.8, 0.5], [-0.6, 0.1, 0.9]);
        for displacement in NEIGHBORS {
            let (_, _, _, along_u) = one_jet(displacement, u);
            let (_, _, _, along_v) = one_jet(displacement, v);
            let scale = largest(&along_u).max(largest(&along_v)).max(1.0);
            for k in 0..along_u.len() {
                let difference = dot(along_v[k], u) - dot(along_u[k], v);
                assert!(
                    difference.abs() <= 2.0 * rounding(3.0 * scale),
                    "entry {k} at {displacement:?}: {difference:e}"
                );
            }
        }
    }
}
