//! Minimal work-sharing over threads that stay alive between calls.

use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A call in progress: helpers run `work` until its queue is empty.
struct Call {
    /// Borrowed from the caller, who waits in `parallel` until `running` is 0.
    work: &'static (dyn Fn() + Sync),
    /// Helpers that may still join, and helpers inside `work`.
    seats: usize,
    running: Arc<AtomicUsize>,
}

struct Pool {
    calls: Mutex<Vec<Call>>,
    wake: Condvar,
    /// Counts calls, so that helpers notice a new one without the lock.
    posted: AtomicUsize,
    /// Helpers asleep; changes under the lock only.
    asleep: AtomicUsize,
    helpers: AtomicUsize,
}

static POOL: OnceLock<Pool> = OnceLock::new();

thread_local! {
    static IS_HELPER: Cell<bool> = const { Cell::new(false) };
}

/// How long a helper looks out for more work before it goes to sleep. Training calls again and
/// again with little in between, and waking a thread takes longer than many a call.
const PATIENCE: Duration = Duration::from_micros(100);

fn help(pool: &'static Pool) {
    IS_HELPER.set(true);
    let mut calls = pool.calls.lock().unwrap();
    let mut tired = None;
    loop {
        if let Some(c) = calls.iter_mut().find(|c| c.seats > 0) {
            c.seats -= 1;
            c.running.fetch_add(1, Relaxed); // Under the lock, so the caller cannot miss it.
            let (work, running) = (c.work, c.running.clone());
            drop(calls);
            work();
            running.fetch_sub(1, Release);
            calls = pool.calls.lock().unwrap();
            tired = None;
        } else if *tired.get_or_insert_with(|| Instant::now() + PATIENCE) > Instant::now() {
            let seen = pool.posted.load(Relaxed);
            drop(calls);
            let mut spins = 0u32;
            while pool.posted.load(Relaxed) == seen && (spins % 64 != 0 || tired.unwrap() > Instant::now()) {
                std::hint::spin_loop();
                spins += 1;
            }
            calls = pool.calls.lock().unwrap();
        } else {
            pool.asleep.fetch_add(1, Relaxed);
            calls = pool.wake.wait(calls).unwrap();
            pool.asleep.fetch_sub(1, Relaxed);
            tired = None;
        }
    }
}

struct Slot<T>(UnsafeCell<Option<T>>);
// SAFETY: `parallel` hands every index to exactly one thread.
unsafe impl<T: Send> Sync for Slot<T> {}

/// Run `f` over `items` on up to `threads` threads; results keep the item order.
/// Threads pull items one at a time, so fast cores do more of the work.
pub fn parallel<T: Send, R: Send>(
    items: impl Iterator<Item = T> + Send,
    threads: usize,
    f: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    if threads <= 1 || IS_HELPER.get() {
        return items.map(f).collect();
    }
    let input: Vec<Slot<T>> = items.map(|x| Slot(UnsafeCell::new(Some(x)))).collect();
    let output: Vec<Slot<R>> = input.iter().map(|_| Slot(UnsafeCell::new(None))).collect();
    let next = AtomicUsize::new(0);
    let panic = Mutex::new(None);
    let work = || {
        let run = || loop {
            let i = next.fetch_add(1, Relaxed);
            let Some(item) = input.get(i) else { return };
            // SAFETY: `i` is handed out once, and the caller reads only after all are done.
            unsafe { *output[i].0.get() = Some(f((*item.0.get()).take().unwrap())) };
        };
        if let Err(e) = catch_unwind(AssertUnwindSafe(run)) {
            next.store(input.len(), Relaxed);
            panic.lock().unwrap().get_or_insert(e);
        }
    };
    let seats = (threads - 1).min(input.len().saturating_sub(1));
    let running = Arc::new(AtomicUsize::new(0));
    if seats > 0 {
        let pool = POOL.get_or_init(|| Pool {
            calls: Mutex::new(vec![]),
            wake: Condvar::new(),
            posted: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            helpers: AtomicUsize::new(0),
        });
        let work: &(dyn Fn() + Sync) = &work;
        // SAFETY: the entry is removed below and all helpers have left before `work` ends.
        let work = unsafe { std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(work) };
        let mut calls = pool.calls.lock().unwrap();
        while pool.helpers.load(Relaxed) < seats {
            pool.helpers.fetch_add(1, Relaxed);
            std::thread::spawn(move || help(pool));
        }
        calls.push(Call { work, seats, running: running.clone() });
        pool.posted.fetch_add(1, Relaxed);
        let asleep = pool.asleep.load(Relaxed);
        drop(calls);
        (0..seats.min(asleep)).for_each(|_| pool.wake.notify_one());
    }
    work();
    if seats > 0 {
        let pool = POOL.get().unwrap();
        pool.calls.lock().unwrap().retain(|c| !Arc::ptr_eq(&c.running, &running));
        let mut spins = 0;
        while running.load(Acquire) > 0 {
            spins += 1;
            if spins < 200 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
    if let Some(e) = panic.into_inner().unwrap() {
        resume_unwind(e);
    }
    output.into_iter().map(|x| x.0.into_inner().unwrap()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_order_and_survives_nesting_and_panics() {
        for threads in [1, 2, 7] {
            for n in [0, 1, 3, 100] {
                let out = parallel(0..n, threads, |i| i * i);
                assert_eq!(out, (0..n).map(|i| i * i).collect::<Vec<_>>());
            }
        }
        let nested = parallel(0..20, 4, |i| parallel(0..i, 4, |j| j).len());
        assert_eq!(nested, (0..20).collect::<Vec<_>>());
        let bad = catch_unwind(|| parallel(0..50, 4, |i| assert!(i != 20, "twenty")));
        assert!(bad.is_err());
        let callers: Vec<_> = (0..6)
            .map(|k| std::thread::spawn(move || {
                (0..300).all(|_| parallel(0..9, 3, |i| i + k).iter().sum::<usize>() == 36 + 9 * k)
            }))
            .collect();
        assert!(callers.into_iter().all(|c| c.join().unwrap()));
    }
}
