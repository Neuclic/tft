//! Fixed-capacity, stack-inline vector with zero heap allocation.
//!
//! All `unsafe` code in `tft-sim-core` is strictly isolated to this module.

use core::fmt;
use core::mem::MaybeUninit;
use core::ops::{Deref, DerefMut, Index, IndexMut};
use core::ptr;
use core::slice;

/// Error returned when pushing into a full [`FixedVec`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CapacityError;

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FixedVec capacity exceeded")
    }
}

impl std::error::Error for CapacityError {}

/// A stack-inline fixed-capacity vector backed by `[MaybeUninit<T>; CAP]`.
///
/// Cloning a `FixedVec<T, CAP>` performs zero heap allocations when `T` is inline.
pub struct FixedVec<T, const CAP: usize> {
    data: [MaybeUninit<T>; CAP],
    len: u16,
}

impl<T, const CAP: usize> FixedVec<T, CAP> {
    const ASSERT_CAP: () = assert!(
        CAP <= u16::MAX as usize,
        "FixedVec CAP must be <= u16::MAX"
    );

    /// Creates an empty `FixedVec`.
    #[inline]
    pub const fn new() -> Self {
        let () = Self::ASSERT_CAP;
        Self {
            data: [const { MaybeUninit::uninit() }; CAP],
            len: 0,
        }
    }

    /// Returns the number of initialized elements.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if the vector contains no elements.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the maximum capacity `CAP`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Returns `true` if `len() == CAP`.
    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len as usize == CAP
    }

    /// Returns an immutable slice of the initialized elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // Safety: `0..self.len` are initialized and contiguous.
        unsafe { slice::from_raw_parts(self.data.as_ptr().cast::<T>(), self.len as usize) }
    }

    /// Returns a mutable slice of the initialized elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // Safety: `0..self.len` are initialized and contiguous.
        unsafe { slice::from_raw_parts_mut(self.data.as_mut_ptr().cast::<T>(), self.len as usize) }
    }

    /// Appends `value` if capacity remains, or returns `Err(CapacityError)`.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), CapacityError> {
        let idx = self.len as usize;
        if idx >= CAP {
            return Err(CapacityError);
        }
        // Safety: `idx < CAP` and slot `idx` is uninitialized.
        unsafe {
            self.data.get_unchecked_mut(idx).write(value);
        }
        self.len += 1;
        Ok(())
    }

    /// Removes and returns the last element, or `None` if empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let idx = self.len as usize;
        // Safety: `idx` was initialized and `self.len` was just decremented so it won't double-drop.
        Some(unsafe { self.data.get_unchecked(idx).assume_init_read() })
    }

    /// Removes the element at `index` in O(1) by swapping with the last element.
    ///
    /// # Panics
    /// Panics if `index >= self.len()`.
    #[inline]
    pub fn swap_remove(&mut self, index: usize) -> T {
        let len = self.len as usize;
        assert!(index < len, "swap_remove index {index} out of bounds {len}");
        let last = len - 1;
        // Safety: both `index` and `last` are initialized and `< CAP`.
        unsafe {
            let ptr = self.data.as_mut_ptr().cast::<T>();
            let val = ptr::read(ptr.add(index));
            if index != last {
                ptr::copy_nonoverlapping(ptr.add(last), ptr.add(index), 1);
            }
            self.len = last as u16;
            val
        }
    }

    /// Removes and returns the element at `index`, shifting subsequent elements left.
    ///
    /// # Panics
    /// Panics if `index >= self.len()`.
    #[inline]
    pub fn remove(&mut self, index: usize) -> T {
        let len = self.len as usize;
        assert!(index < len, "remove index {index} out of bounds {len}");
        // Safety: `index < len`, elements `0..len` are initialized.
        unsafe {
            let ptr = self.data.as_mut_ptr().cast::<T>();
            let val = ptr::read(ptr.add(index));
            let count = len - index - 1;
            if count > 0 {
                ptr::copy(ptr.add(index + 1), ptr.add(index), count);
            }
            self.len = (len - 1) as u16;
            val
        }
    }

    /// Retains only the elements specified by the predicate, preserving order.
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&T) -> bool,
    {
        self.retain_mut(|item| f(item));
    }

    /// Retains only the elements specified by the mutable predicate, preserving order.
    pub fn retain_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut T) -> bool,
    {
        struct RetainGuard<'a, T, const CAP: usize> {
            vec: &'a mut FixedVec<T, CAP>,
            original_len: usize,
            read: usize,
            write: usize,
        }

        impl<T, const CAP: usize> Drop for RetainGuard<'_, T, CAP> {
            fn drop(&mut self) {
                let remaining = self.original_len - self.read;
                if remaining > 0 && self.write != self.read {
                    // Safety: `read..original_len` are still initialized and `write <= read`.
                    unsafe {
                        let ptr = self.vec.data.as_mut_ptr().cast::<T>();
                        ptr::copy(ptr.add(self.read), ptr.add(self.write), remaining);
                    }
                }
                self.vec.len = (self.write + remaining) as u16;
            }
        }

        let original_len = self.len as usize;
        // Prevent double-drop if `f` panics before guard finishes.
        self.len = 0;
        let mut guard = RetainGuard {
            vec: self,
            original_len,
            read: 0,
            write: 0,
        };

        while guard.read < guard.original_len {
            let r = guard.read;
            // Safety: `r < original_len` is initialized and not yet moved or dropped.
            let item_ref = unsafe { &mut *guard.vec.data.get_unchecked_mut(r).as_mut_ptr() };
            let keep = f(item_ref);
            // Advance `read` before dropping or moving so panic in `drop_in_place` is safe.
            guard.read += 1;
            if keep {
                if guard.write != r {
                    // Safety: `r` is initialized, `guard.write` is uninitialized/vacant.
                    unsafe {
                        let ptr = guard.vec.data.as_mut_ptr().cast::<T>();
                        ptr::copy_nonoverlapping(ptr.add(r), ptr.add(guard.write), 1);
                    }
                }
                guard.write += 1;
            } else {
                // Safety: `r` is initialized and will not be read again.
                unsafe {
                    ptr::drop_in_place(guard.vec.data.get_unchecked_mut(r).as_mut_ptr());
                }
            }
        }
        drop(guard);
    }

    /// Clears the vector, dropping all initialized elements.
    #[inline]
    pub fn clear(&mut self) {
        let old_len = self.len as usize;
        self.len = 0;
        if old_len > 0 {
            // Safety: `0..old_len` were initialized; `self.len` is already 0 for panic safety.
            unsafe {
                let ptr = self.data.as_mut_ptr().cast::<T>();
                ptr::drop_in_place(ptr::slice_from_raw_parts_mut(ptr, old_len));
            }
        }
    }
}

impl<T, const CAP: usize> Drop for FixedVec<T, CAP> {
    #[inline]
    fn drop(&mut self) {
        self.clear();
    }
}

impl<T: Clone, const CAP: usize> Clone for FixedVec<T, CAP> {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        for item in self.as_slice() {
            // If `item.clone()` panics, `out` already tracks initialized items via `out.len`
            // and drops them cleanly when unwinding.
            let cloned = item.clone();
            let idx = out.len as usize;
            // Safety: `idx < self.len() <= CAP`.
            unsafe {
                out.data.get_unchecked_mut(idx).write(cloned);
            }
            out.len += 1;
        }
        out
    }
}

impl<T, const CAP: usize> Default for FixedVec<T, CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize> Deref for FixedVec<T, CAP> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const CAP: usize> DerefMut for FixedVec<T, CAP> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const CAP: usize> Index<usize> for FixedVec<T, CAP> {
    type Output = T;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<T, const CAP: usize> IndexMut<usize> for FixedVec<T, CAP> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}

impl<T: fmt::Debug, const CAP: usize> fmt::Debug for FixedVec<T, CAP> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<T: PartialEq, const CAP: usize> PartialEq for FixedVec<T, CAP> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq, const CAP: usize> Eq for FixedVec<T, CAP> {}

impl<'a, T, const CAP: usize> IntoIterator for &'a FixedVec<T, CAP> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T, const CAP: usize> IntoIterator for &'a mut FixedVec<T, CAP> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}
