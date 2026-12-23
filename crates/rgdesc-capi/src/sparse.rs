//! Per-atom features with sparse derivative blocks in memory that the library owns.

use crate::{
    OwnedSystemBuffers, RGDESC_ABI_MAJOR, RGDESC_ABI_MINOR, borrow_plan, ffi_guard, map_core_error,
    prepare_out, rgdesc_plan_t, rgdesc_status_t, rgdesc_system_t, rgdesc_version_t,
};
use rgdesc_core::SparseAtomEnvironments;
use std::panic::AssertUnwindSafe;

/// C-compatible per-atom features with sparse derivatives matching `rgdesc_sparse_t`.
#[repr(C)]
#[derive(Debug)]
pub struct rgdesc_sparse_t {
    pub version: rgdesc_version_t,
    pub flags: u64,
    pub n_centers: usize,
    pub d_atom: usize,
    pub n_blocks: usize,
    pub features: *const f64,
    pub center_indices: *const usize,
    pub center_species: *const u32,
    pub support_offsets: *const usize,
    pub support: *const usize,
    pub blocks: *const f64,
}

/// `public` together with the arrays that it points to.
///
/// `public` is the first field, so that its address is the address of the allocation.
/// Callers see only `public`; new fields can follow it in a minor version.
#[repr(C)]
struct OwnedSparse {
    public: rgdesc_sparse_t,
    _features: Vec<f64>,
    _center_indices: Vec<usize>,
    _center_species: Vec<u32>,
    _support_offsets: Vec<usize>,
    _support: Vec<usize>,
    _blocks: Vec<f64>,
}

impl OwnedSparse {
    fn new(env: SparseAtomEnvironments) -> Self {
        let (n_centers, d_atom) = env.features.dim();
        let features: Vec<f64> = env.features.into_iter().collect();

        let mut support_offsets = Vec::with_capacity(n_centers + 1);
        support_offsets.push(0);
        let mut support = Vec::new();
        for atoms in env.support {
            support.extend(atoms);
            support_offsets.push(support.len());
        }
        let mut blocks = Vec::with_capacity(support.len() * 3 * d_atom);
        for block in env.jacobian_blocks {
            blocks.extend(block);
        }

        Self {
            public: rgdesc_sparse_t {
                version: rgdesc_version_t {
                    major: RGDESC_ABI_MAJOR,
                    minor: RGDESC_ABI_MINOR,
                },
                flags: 0,
                n_centers,
                d_atom,
                n_blocks: support.len(),
                features: address(&features),
                center_indices: address(&env.center_indices),
                center_species: address(&env.center_species),
                support_offsets: address(&support_offsets),
                support: address(&support),
                blocks: address(&blocks),
            },
            _features: features,
            _center_indices: env.center_indices,
            _center_species: env.center_species,
            _support_offsets: support_offsets,
            _support: support,
            _blocks: blocks,
        }
    }
}

/// Address of the first element, or null for an array without elements.
fn address<T>(values: &[T]) -> *const T {
    if values.is_empty() {
        std::ptr::null()
    } else {
        values.as_ptr()
    }
}

/// Evaluate the features of every atom and their derivatives as sparse blocks.
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_eval_sparse(
    plan: *const rgdesc_plan_t,
    sys: *const rgdesc_system_t,
    out_sparse: *mut *mut rgdesc_sparse_t,
) -> rgdesc_status_t {
    ffi_guard(|| {
        prepare_out(out_sparse, "out_sparse")?;
        let p = borrow_plan(plan)?;
        let bufs = OwnedSystemBuffers::from_raw(sys)?;
        let view = bufs.as_view()?;
        let env = p
            .inner
            .eval_sparse_environments(&view)
            .map_err(map_core_error)?;
        let owned = Box::into_raw(Box::new(OwnedSparse::new(env)));
        unsafe {
            *out_sparse = owned.cast::<rgdesc_sparse_t>();
        }
        Ok(())
    })
}

/// Release the result of [`rgdesc_eval_sparse`] (`NULL` is a safe no-op).
#[unsafe(no_mangle)]
pub extern "C" fn rgdesc_sparse_free(sparse: *mut rgdesc_sparse_t) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if !sparse.is_null() {
            drop(unsafe { Box::from_raw(sparse.cast::<OwnedSparse>()) });
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{default_pair_cfg, default_soap_cfg, default_sys};
    use crate::{
        RGDESC_AGG_PER_ATOM, RGDESC_AGG_SYSTEM_MEAN, rgdesc_eval_jacobian,
        rgdesc_plan_create_morse, rgdesc_plan_create_soap, rgdesc_plan_destroy, rgdesc_plan_dim,
    };
    use rgdesc_status_t::{RGDESC_ERR_INVALID_CONFIG, RGDESC_ERR_NULL, RGDESC_OK};
    use std::ptr::{null, null_mut};
    use std::slice::from_raw_parts;

    fn soap_plan(aggregation: u32) -> *mut rgdesc_plan_t {
        let mut cfg = default_soap_cfg();
        cfg.aggregation = aggregation;
        let mut plan = null_mut();
        assert_eq!(rgdesc_plan_create_soap(&cfg, &mut plan), RGDESC_OK);
        plan
    }

    #[test]
    fn sparse_blocks_fill_the_dense_jacobian_of_all_atoms() {
        // The second atom is frozen, the last one is out of range of all others.
        let pos = [
            0.0, 0.0, 0.0, 1.15, 0.08, -0.04, -1.02, 0.19, 0.11, 0.0, 20.0, 0.0,
        ];
        let species = [6u32, 7, 1, 8];
        let sys = default_sys(&pos, Some(&species), Some(&[1, 0, 1, 1]));
        let (n, n_dof) = (4, 9);

        let dense = soap_plan(RGDESC_AGG_PER_ATOM);
        let mut rows = 0;
        assert_eq!(rgdesc_plan_dim(dense, &sys, &mut rows), RGDESC_OK);
        let mut values = vec![0.0; rows];
        let mut jacobian = vec![0.0; rows * n_dof];
        assert_eq!(
            rgdesc_eval_jacobian(
                dense,
                &sys,
                values.as_mut_ptr(),
                rows,
                jacobian.as_mut_ptr(),
                jacobian.len(),
            ),
            RGDESC_OK
        );

        let plan = soap_plan(RGDESC_AGG_SYSTEM_MEAN);
        let mut raw = null_mut();
        assert_eq!(rgdesc_eval_sparse(plan, &sys, &mut raw), RGDESC_OK);
        let sparse = unsafe { &*raw };
        assert_eq!((sparse.version.major, sparse.flags), (RGDESC_ABI_MAJOR, 0));
        assert_eq!((sparse.n_centers, sparse.d_atom), (n, rows / n));
        let d = sparse.d_atom;
        let offsets = unsafe { from_raw_parts(sparse.support_offsets, n + 1) };
        let support = unsafe { from_raw_parts(sparse.support, sparse.n_blocks) };
        let blocks = unsafe { from_raw_parts(sparse.blocks, sparse.n_blocks * 3 * d) };
        assert_eq!(offsets, [0, 2, 4, 6, 7]);
        assert_eq!(support, [0, 1, 0, 1, 0, 1, 2]);
        assert_eq!(
            unsafe { from_raw_parts(sparse.center_indices, n) },
            [0, 1, 2, 3]
        );
        assert_eq!(unsafe { from_raw_parts(sparse.center_species, n) }, species);
        assert_eq!(unsafe { from_raw_parts(sparse.features, n * d) }, values);

        let mut filled = vec![0.0; rows * n_dof];
        for c in 0..n {
            for b in offsets[c]..offsets[c + 1] {
                for xyz in 0..3 {
                    for f in 0..d {
                        filled[(c * d + f) * n_dof + 3 * support[b] + xyz] =
                            blocks[(3 * b + xyz) * d + f];
                    }
                }
            }
        }
        assert_eq!(filled, jacobian);

        rgdesc_sparse_free(raw);
        rgdesc_plan_destroy(plan);
        rgdesc_plan_destroy(dense);
    }

    #[test]
    fn sparse_result_without_atoms_has_null_arrays() {
        let sys = default_sys(&[], None, None);
        let plan = soap_plan(RGDESC_AGG_SYSTEM_MEAN);
        let mut raw = null_mut();
        assert_eq!(rgdesc_eval_sparse(plan, &sys, &mut raw), RGDESC_OK);
        let sparse = unsafe { &*raw };
        assert_eq!((sparse.n_centers, sparse.n_blocks), (0, 0));
        assert!(sparse.features.is_null() && sparse.support.is_null() && sparse.blocks.is_null());
        assert_eq!(unsafe { *sparse.support_offsets }, 0);
        rgdesc_sparse_free(raw);
        rgdesc_plan_destroy(plan);
    }

    #[test]
    fn sparse_evaluation_leaves_null_after_an_error() {
        let pos = [0.0, 0.0, 0.0, 1.1, 0.0, 0.0];
        let sys = default_sys(&pos, None, None);
        let soap = soap_plan(RGDESC_AGG_SYSTEM_MEAN);
        let mut morse = null_mut();
        assert_eq!(
            rgdesc_plan_create_morse(&default_pair_cfg(), &mut morse),
            RGDESC_OK
        );

        assert_eq!(rgdesc_eval_sparse(soap, &sys, null_mut()), RGDESC_ERR_NULL);
        for (plan, system, expected) in [
            (null(), &raw const sys, RGDESC_ERR_NULL),
            (soap.cast_const(), null(), RGDESC_ERR_NULL),
            (
                morse.cast_const(),
                &raw const sys,
                RGDESC_ERR_INVALID_CONFIG,
            ),
        ] {
            let mut raw = std::ptr::dangling_mut();
            assert_eq!(rgdesc_eval_sparse(plan, system, &mut raw), expected);
            assert!(raw.is_null());
        }

        rgdesc_sparse_free(null_mut());
        rgdesc_plan_destroy(soap);
        rgdesc_plan_destroy(morse);
    }
}
