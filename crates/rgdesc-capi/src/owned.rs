//! Results whose arrays the library owns.

use std::panic::AssertUnwindSafe;

/// A struct of the C interface that points to the arrays of a Rust value.
pub(crate) trait Owning: Sized {
    /// The value that holds the arrays.
    type Arrays;

    /// The struct with the addresses of the arrays, which do not change when `arrays` moves.
    fn pointing_to(arrays: &Self::Arrays) -> Self;

    /// Move the arrays to the heap, together with the struct that points to them.
    fn allocate(arrays: Self::Arrays) -> *mut Self {
        let public = Self::pointing_to(&arrays);
        let owned: Owned<Self> = Owned {
            public,
            _arrays: arrays,
        };
        Box::into_raw(Box::new(owned)).cast()
    }

    /// Release the result of [`Owning::allocate`], or do nothing for null.
    fn release(public: *mut Self) {
        let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
            if !public.is_null() {
                drop(unsafe { Box::from_raw(public.cast::<Owned<Self>>()) });
            }
        }));
    }
}

/// `public` together with the arrays that it points to.
///
/// `public` is the first field, so that its address is the address of the allocation.
/// Callers see only `public`; new fields can follow it in a minor version.
#[repr(C)]
struct Owned<P: Owning> {
    public: P,
    _arrays: P::Arrays,
}

/// Address of the first element, or null for an array without elements.
pub(crate) fn address<T>(values: &[T]) -> *const T {
    if values.is_empty() {
        std::ptr::null()
    } else {
        values.as_ptr()
    }
}
