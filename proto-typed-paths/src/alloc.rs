//! mimalloc wrapped with live/peak heap counters, so a phase's peak heap can
//! be read without sampling RSS.

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicIsize, Ordering};

use mimalloc::MiMalloc;

pub struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { MiMalloc.alloc(l) };
        if !p.is_null() {
            bump(l.size() as isize);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { MiMalloc.dealloc(p, l) };
        LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { MiMalloc.alloc_zeroed(l) };
        if !p.is_null() {
            bump(l.size() as isize);
        }
        p
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = unsafe { MiMalloc.realloc(p, l, n) };
        if !q.is_null() {
            LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
            bump(n as isize);
        }
        q
    }
}

#[inline]
fn bump(n: isize) {
    let now = LIVE.fetch_add(n, Ordering::Relaxed) + n;
    let mut peak = PEAK.load(Ordering::Relaxed);
    while now > peak {
        match PEAK.compare_exchange_weak(peak, now, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(p) => peak = p,
        }
    }
}

pub fn live() -> usize {
    LIVE.load(Ordering::Relaxed).max(0) as usize
}

/// Reset the peak to the current live heap; returns the live heap.
pub fn reset_peak() -> usize {
    let l = LIVE.load(Ordering::Relaxed);
    PEAK.store(l, Ordering::Relaxed);
    l.max(0) as usize
}

pub fn peak() -> usize {
    PEAK.load(Ordering::Relaxed).max(0) as usize
}
