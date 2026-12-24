//! Triangulated convex hull of the neighbours of an atom, and a code for its topology.

use crate::vec3::{cross, dot, sub};
use rgsafemath_core::{exact_sum_sign, two_prod, unit_roundoff};
use std::cmp::Ordering;

/// Number of vertices of the largest template.
pub(super) const MAX_VERTICES: usize = 14;

/// Vertices in the order in which a walk meets them.
pub(super) type Walk = [u8; MAX_VERTICES];

/// The rows of a walk: the numbers of the neighbours of every vertex, each row ended by
/// zero. A sphere with `n` vertices has `6 n - 12` directed edges.
pub(super) type Code = [u8; 7 * MAX_VERTICES - 12];

const NONE: u8 = u8::MAX;

/// Side of the plane through `a`, `b` and `c` on which `d` lies: positive where the three
/// points appear counterclockwise, zero in the plane.
///
/// The answer is exact for the given coordinates. The rounded determinant decides when it
/// exceeds its error, which is at most `(7 + 56 u) u` times the sum of the magnitudes for
/// the unit roundoff `u` (Shewchuk, doi:10.1007/PL00009321).
fn side(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    let [u, v, w] = [a, b, c].map(|p| sub(p, d));
    let volume = dot(u, cross(v, w));
    let [p, q, r] = [u, v, w].map(|x| x.map(f64::abs));
    let magnitude = p[0] * (q[1] * r[2] + q[2] * r[1])
        + p[1] * (q[2] * r[0] + q[0] * r[2])
        + p[2] * (q[0] * r[1] + q[1] * r[0]);
    if volume.abs() > 8.0 * unit_roundoff() * magnitude {
        return if volume < 0.0 { 1 } else { -1 };
    }
    exact_side(a, b, c, d)
}

/// The answer of [`side`] from products of the coordinates that are added without rounding.
fn exact_side(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i8 {
    // (b - a) x (c - a) . (d - a) as four determinants of the points themselves.
    let mut terms = Vec::with_capacity(96);
    for [x, y, z] in [[b, c, d], [a, d, c], [a, b, d], [a, c, b]] {
        for k in 0..3 {
            let (m, n) = ((k + 1) % 3, (k + 2) % 3);
            for (s, t) in [(y[m], z[n]), (-y[n], z[m])] {
                let (product, error) = two_prod(s, t);
                for part in [product, error] {
                    let (product, error) = two_prod(x[k], part);
                    terms.extend([product, error]);
                }
            }
        }
    }
    exact_sum_sign(&terms)
}

/// A sphere cut into triangles.
pub(super) struct Sphere {
    vertices: usize,
    /// `next[a][b]` is the neighbour of `a` that follows its neighbour `b`
    /// counterclockwise, seen from outside.
    next: [[u8; MAX_VERTICES]; MAX_VERTICES],
}

impl Sphere {
    /// `faces` are counterclockwise seen from outside. The surface has to be closed.
    pub(super) fn new(vertices: usize, faces: &[[u8; 3]]) -> Option<Self> {
        let mut next = [[NONE; MAX_VERTICES]; MAX_VERTICES];
        for &[a, b, c] in faces {
            for [a, b, c] in [[a, b, c], [b, c, a], [c, a, b]] {
                let place = &mut next[a as usize][b as usize];
                if *place != NONE {
                    return None;
                }
                *place = c;
            }
        }
        let closed =
            (0..vertices).all(|a| (0..a).all(|b| (next[a][b] == NONE) == (next[b][a] == NONE)));
        closed.then_some(Self { vertices, next })
    }

    /// The convex hull of `points`, unless one of them is not a vertex of it or the origin
    /// is not inside.
    ///
    /// Points that lie in a plane up to rounding give a face of several triangles, and
    /// rounding chooses its diagonals. A point within the face of later points stays a
    /// vertex.
    pub(super) fn hull(points: &[[f64; 3]]) -> Option<Self> {
        let n = points.len() as u8;
        let at = |v: u8| points[v as usize];
        let height = |[a, b, c]: [u8; 3], p| side(at(a), at(b), at(c), p);
        // Four points that are not in one plane.
        let (c, d, turn) = (2..n)
            .flat_map(|c| (c + 1..n).map(move |d| (c, d)))
            .map(|(c, d)| (c, d, height([0, 1, c], at(d))))
            .find(|&(_, _, turn)| turn != 0)?;
        let (a, b) = if turn < 0 { (0, 1) } else { (1, 0) };
        let mut faces = vec![[a, b, c], [b, a, d], [c, b, d], [a, c, d]];
        for p in (2..n).filter(|&p| p != c && p != d) {
            // Faces below the point go, and it is joined to the edge of the gap.
            let mut edges = [[false; MAX_VERTICES]; MAX_VERTICES];
            faces.retain(|&[a, b, c]| {
                let below = height([a, b, c], at(p)) > 0;
                if below {
                    for [a, b] in [[a, b], [b, c], [c, a]] {
                        edges[a as usize][b as usize] = true;
                    }
                }
                !below
            });
            let kept = faces.len();
            for a in 0..n {
                for b in 0..n {
                    if edges[a as usize][b as usize] && !edges[b as usize][a as usize] {
                        faces.push([a, b, p]);
                    }
                }
            }
            if faces.len() == kept {
                return None;
            }
        }
        let every_point = faces.len() + 4 == 2 * points.len();
        let around_origin = faces.iter().all(|&face| height(face, [0.0; 3]) < 0);
        if !every_point || !around_origin {
            return None;
        }
        Self::new(points.len(), &faces)
    }

    /// The neighbour of `a` that follows its neighbour `b` counterclockwise, seen from outside.
    pub(super) fn after(&self, a: u8, b: u8) -> u8 {
        self.next[a as usize][b as usize]
    }

    /// The triangles, counterclockwise seen from outside.
    pub(super) fn faces(&self) -> Vec<[u8; 3]> {
        let mut faces = Vec::new();
        for a in 0..self.vertices as u8 {
            for b in a + 1..self.vertices as u8 {
                let c = self.after(a, b);
                if c != NONE && c > a {
                    faces.push([a, b, c]);
                }
            }
        }
        faces
    }

    /// Code of the sphere, and every walk that gives it.
    ///
    /// Two spheres have the same code exactly when a renumbering of the vertices that keeps
    /// the orientation turns one into the other. A walk starts along an edge and visits the
    /// vertices breadth first, each with its neighbours counterclockwise; the code is the
    /// largest of the lists of numbers. Weinberg (doi:10.1109/TCT.1966.1082573) introduced
    /// such codes for planar graphs. Walks with the same code differ by a symmetry of the
    /// sphere.
    pub(super) fn code(&self) -> (Code, Vec<Walk>) {
        let mut best = [0; _];
        let mut walks = Vec::new();
        for root in 0..self.vertices {
            for first in (0..self.vertices).filter(|&v| self.next[root][v] != NONE) {
                if let Some((code, walk)) = self.walk(root as u8, first as u8, &best) {
                    if code != best {
                        best = code;
                        walks.clear();
                    }
                    walks.push(walk);
                }
            }
        }
        (best, walks)
    }

    /// The walk from `root` towards `first`, unless its list is smaller than `best`.
    fn walk(&self, root: u8, first: u8, best: &Code) -> Option<(Code, Walk)> {
        let mut code = [0; _];
        let mut walk = [root; MAX_VERTICES];
        // Vertices are numbered from one in the order in which they are met.
        let mut number = [0; MAX_VERTICES];
        let mut met_from = [first; MAX_VERTICES];
        number[root as usize] = 1;
        let mut met = 1;
        let mut length = 0;
        let mut larger = false;
        let mut append = |entry: u8| {
            if !larger {
                match entry.cmp(&best[length]) {
                    Ordering::Less => return false,
                    Ordering::Equal => {}
                    Ordering::Greater => larger = true,
                }
            }
            code[length] = entry;
            length += 1;
            true
        };
        for place in 0..self.vertices {
            let a = walk[place] as usize;
            let mut b = met_from[a];
            loop {
                if number[b as usize] == 0 {
                    walk[met] = b;
                    met += 1;
                    number[b as usize] = met as u8;
                    met_from[b as usize] = a as u8;
                }
                if !append(number[b as usize]) {
                    return None;
                }
                b = self.next[a][b as usize];
                if b == met_from[a] {
                    break;
                }
            }
            if !append(0) {
                return None;
            }
        }
        Some((code, walk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::testing::Random;
    use std::collections::HashSet;

    #[test]
    fn the_exact_side_of_a_plane_is_that_of_integer_arithmetic() {
        let mut random = Random::new(7);
        let mut seen = [0; 3];
        for _ in 0..3000 {
            // Four points within a unit of a line that is 2^39 units long.
            let start = [0; 3].map(|_| random.integer(1 << 38));
            let along = [0; 3].map(|_| random.integer(1 << 38));
            let points = [0, 1, 2, -1]
                .map(|step| [0, 1, 2].map(|k| start[k] + step * along[k] + random.integer(2)));
            let [u, v, w] = [1, 2, 3].map(|p| [0, 1, 2].map(|k| points[p][k] - points[0][k]));
            let volume = u[0] * (v[1] * w[2] - v[2] * w[1])
                + u[1] * (v[2] * w[0] - v[0] * w[2])
                + u[2] * (v[0] * w[1] - v[1] * w[0]);
            let want = volume.signum() as i8;
            let [a, b, c, d] = points.map(|p| p.map(|x| x as f64));
            assert_eq!(exact_side(a, b, c, d), want, "{points:?}");
            assert_eq!(exact_side(b, a, c, d), -want, "{points:?}");
            seen[(want + 1) as usize] += 1;
        }
        assert!(seen.iter().all(|&count| count > 50), "{seen:?}");
    }

    #[test]
    fn rounding_does_not_change_the_side_of_a_plane() {
        let mut random = Random::new(11);
        let mut misjudged = 0;
        for k in 0..20_000 {
            // The fourth point is on the plane of the others up to rounding and `height`.
            let [a, b, c] = [0; 3].map(|_| [0; 3].map(|_| random.normal()));
            let (s, t) = (random.normal(), random.normal());
            let height = random.normal() * f64::powi(0.5, 40 + k % 20);
            let d = [0, 1, 2].map(|k| a[k] + s * (b[k] - a[k]) + t * (c[k] - a[k]) + height);
            let want = exact_side(a, b, c, d);
            assert_eq!(side(a, b, c, d), want, "{a:?} {b:?} {c:?} {d:?}");
            let rounded = -dot(sub(a, d), cross(sub(b, d), sub(c, d)));
            misjudged += usize::from(rounded * f64::from(want) <= 0.0);
        }
        assert!(misjudged > 1000, "{misjudged}");
    }

    fn octahedron() -> Vec<[f64; 3]> {
        (0..6)
            .map(|k| {
                let mut p = [0.0; 3];
                p[k / 2] = if k % 2 == 0 { 1.0 } else { -1.0 };
                p
            })
            .collect()
    }

    #[test]
    fn a_hull_needs_every_point_as_a_vertex_and_the_origin_inside() {
        assert!(Sphere::hull(&octahedron()).is_some());
        for place in 0..=6 {
            let mut points = octahedron();
            points.insert(place, [0.1, 0.2, 0.1]);
            assert!(Sphere::hull(&points).is_none(), "{place}");
        }
        // In an edge and in a face of the points in front of it.
        for point in [[0.5, 0.5, 0.0], [0.5, 0.25, 0.25]] {
            let mut points = octahedron();
            points.push(point);
            assert!(Sphere::hull(&points).is_none(), "{point:?}");
        }
        for origin in [[0.2, 0.3, 0.6], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]] {
            let moved: Vec<_> = octahedron().iter().map(|&p| sub(p, origin)).collect();
            assert!(Sphere::hull(&moved).is_none(), "{origin:?}");
        }
        assert!(Sphere::hull(&octahedron()[..3]).is_none());
        let flat: Vec<_> = octahedron()
            .iter()
            .map(|p| [p[0] + p[2], p[1] - p[2], 0.0])
            .collect();
        assert!(Sphere::hull(&flat).is_none());
    }

    #[test]
    fn an_open_surface_and_a_double_edge_are_no_sphere() {
        let faces = [[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]];
        assert!(Sphere::new(4, &faces).is_some());
        assert!(Sphere::new(4, &faces[..3]).is_none());
        assert!(Sphere::new(4, &[faces[0], faces[1], faces[2], faces[2]]).is_none());
    }

    /// Points at a distance of one whose hull is around the origin.
    fn random_hull(random: &mut Random, count: usize) -> (Vec<[f64; 3]>, Sphere) {
        (0..1000)
            .find_map(|_| {
                let points: Vec<_> = (0..count)
                    .map(|_| {
                        let p = [0; 3].map(|_| random.normal());
                        p.map(|x| x / dot(p, p).sqrt())
                    })
                    .collect();
                let sphere = Sphere::hull(&points)?;
                Some((points, sphere))
            })
            .unwrap()
    }

    /// Whether a renumbering of the vertices that keeps the orientation turns `a` into `b`.
    fn isomorphic(a: &Sphere, b: &Sphere) -> bool {
        let edges = |sphere: &Sphere| {
            let mut edges = Vec::new();
            for v in 0..sphere.vertices {
                edges.extend(
                    (0..sphere.vertices)
                        .filter(|&w| sphere.next[v][w] != NONE)
                        .map(|w| [v, w]),
                );
            }
            edges
        };
        // The image of one edge fixes that of every other.
        let start = edges(a)[0];
        edges(b).into_iter().any(|target| {
            let mut image = [None; MAX_VERTICES];
            let mut seen = HashSet::new();
            let mut pending = vec![(start, target)];
            while let Some(([v, w], [x, y])) = pending.pop() {
                if *image[v].get_or_insert(x) != x || *image[w].get_or_insert(y) != y {
                    return false;
                }
                if seen.insert([v, w]) {
                    pending.push(([w, v], [y, x]));
                    let turned = (a.next[v][w] as usize, b.next[x][y] as usize);
                    pending.push(([v, turned.0], [x, turned.1]));
                }
            }
            true
        })
    }

    #[test]
    fn spheres_have_one_code_exactly_when_they_differ_by_the_numbers_of_the_vertices() {
        let mut random = Random::new(3);
        let mut seen = [0; 2];
        for count in [5, 6, 7, 8, 14] {
            let spheres: Vec<_> = (0..20)
                .map(|_| random_hull(&mut random, count).1)
                .map(|sphere| (sphere.code().0, sphere))
                .collect();
            for (k, a) in spheres.iter().enumerate() {
                for b in &spheres[..k] {
                    let same = isomorphic(&a.1, &b.1);
                    assert_eq!(a.0 == b.0, same);
                    seen[usize::from(same)] += 1;
                }
            }
        }
        assert!(seen.iter().all(|&pairs| pairs > 100), "{seen:?}");
    }

    #[test]
    fn walks_with_the_code_name_the_same_points_in_every_order() {
        assert_eq!(Sphere::hull(&octahedron()).unwrap().code().1.len(), 24);
        let mut random = Random::new(5);
        let mut chiral = 0;
        for count in [6, 7, 8, 12, 14].into_iter().cycle().take(50) {
            let (points, sphere) = random_hull(&mut random, count);
            let (code, walks) = sphere.code();
            let mut order: Vec<usize> = (0..count).collect();
            random.shuffle(&mut order);
            let renumbered: Vec<_> = order.iter().map(|&k| points[k]).collect();
            let (other, other_walks) = Sphere::hull(&renumbered).unwrap().code();
            assert_eq!(code, other);
            assert_eq!(walks.len(), other_walks.len());
            let named = |walk: Walk| walk.map(|v| order[v as usize] as u8);
            assert!(other_walks.iter().all(|&walk| walks.contains(&named(walk))));
            let mirrored: Vec<_> = points.iter().map(|p| [-p[0], p[1], p[2]]).collect();
            let mirrored = Sphere::hull(&mirrored).unwrap();
            assert_eq!(mirrored.code().0 == code, isomorphic(&mirrored, &sphere));
            chiral += usize::from(mirrored.code().0 != code);
        }
        assert!((10..40).contains(&chiral), "{chiral}");
    }
}
