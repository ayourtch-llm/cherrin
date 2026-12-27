//! A small thread pool for many short parallel steps.
//!
//! Workers spin briefly between steps before sleeping, which keeps the gap between steps to
//! microseconds. A step ends when its work is done: a worker that wakes up too late finds it closed, so
//! nobody waits for threads that the system was slow to start. Nested or concurrent use falls back to
//! running on the calling thread.

use std::{
    any::Any,
    cell::UnsafeCell,
    hint::spin_loop,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Condvar, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering::*},
    },
    thread,
};

/// Roughly 100 microseconds.
const SPINS: usize = 10_000;

type Job = &'static (dyn Fn(usize) + Sync);

/// Set in the gate while workers may join the job. The bits below count the workers in it, and those above
/// number the jobs.
const OPEN: usize = 1 << 16;
const EPOCH: usize = OPEN << 1;

struct Shared {
    /// Which job this is, whether workers may still join it, and how many are in it.
    gate: AtomicUsize,
    /// Written only while the gate is closed and no worker is in.
    job: UnsafeCell<Option<(Job, usize)>>,
    next: AtomicUsize,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: `job` is written before the gate opens, and read only by workers that the gate counts.
unsafe impl Sync for Shared {}

impl Shared {
    fn work(&self, job: Job, count: usize) {
        let result = catch_unwind(AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Relaxed);
                if i >= count {
                    break;
                }
                job(i);
            }
        }));
        if let Err(panic) = result {
            self.next.store(count, Relaxed);
            *self.panic.lock().unwrap() = Some(panic);
        }
    }

    fn wait_for_job(&self, seen: usize) {
        for _ in 0..SPINS {
            if self.gate.load(Acquire) / EPOCH != seen {
                return;
            }
            spin_loop();
        }
        let mut guard = self.lock.lock().unwrap();
        // Sequential consistency: either we see the new job, or `run` sees this sleeper.
        self.sleepers.fetch_add(1, SeqCst);
        while self.gate.load(SeqCst) / EPOCH == seen {
            guard = self.wake.wait(guard).unwrap();
        }
        self.sleepers.fetch_sub(1, SeqCst);
    }

    fn worker(&self) {
        let mut seen = 0;
        loop {
            self.wait_for_job(seen);
            let mut gate = self.gate.load(Acquire);
            // A worker that wakes up after the work is done finds the gate closed, so `run` needn't wait for it.
            while gate & OPEN != 0 {
                match self.gate.compare_exchange_weak(gate, gate + 1, AcqRel, Acquire) {
                    Ok(_) => {
                        // SAFETY: the job was written before the gate opened, and `run` waits until we leave.
                        let (job, count) = unsafe { (*self.job.get()).expect("a job was set") };
                        self.work(job, count);
                        self.gate.fetch_sub(1, Release);
                        break;
                    }
                    Err(now) => gate = now,
                }
            }
            seen = gate / EPOCH;
        }
    }
}

struct Pool {
    shared: &'static Shared,
    workers: usize,
    running: Mutex<()>,
}

/// `CHERRIN_THREADS`, or the number of performance cores.
fn thread_count() -> usize {
    let requested = std::env::var("CHERRIN_THREADS").ok().and_then(|n| n.parse().ok());
    requested.filter(|&n| n > 0).unwrap_or_else(performance_cores)
}

fn performance_cores() -> usize {
    let all = thread::available_parallelism().map_or(1, |n| n.get());
    if !cfg!(target_os = "macos") {
        return all;
    }
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.perflevel0.physicalcpu"])
        .output();
    output
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok()?.trim().parse().ok())
        .unwrap_or(all)
}

/// How many threads work on a step, the caller included.
pub fn threads() -> usize {
    pool().workers + 1
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            gate: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            next: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            panic: Mutex::new(None),
        }));
        let workers = thread_count() - 1;
        for _ in 0..workers {
            thread::spawn(|| shared.worker());
        }
        Pool {
            shared,
            workers,
            running: Mutex::new(()),
        }
    })
}

/// Call `f` once for each index below `count`, in parallel.
pub fn run(count: usize, f: impl Fn(usize) + Sync) {
    let pool = pool();
    let guard = if count > 1 && pool.workers > 0 {
        pool.running.try_lock().ok()
    } else {
        None
    };
    let Some(guard) = guard else {
        (0..count).for_each(f);
        return;
    };
    let shared = pool.shared;
    let job: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: this function doesn't return until every worker has finished with the job.
    let job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(job) };
    // SAFETY: the gate is closed with no worker in, and `guard` keeps other callers out.
    unsafe { *shared.job.get() = Some((job, count)) };
    shared.next.store(0, Relaxed);
    let gate = shared.gate.load(Relaxed).wrapping_add(EPOCH) | OPEN;
    shared.gate.store(gate, SeqCst);
    let sleepers = shared.sleepers.load(SeqCst);
    if sleepers > 0 {
        let _lock = shared.lock.lock().unwrap();
        // The others would only find the work done.
        if count > sleepers {
            shared.wake.notify_all();
        } else {
            (1..count).for_each(|_| shared.wake.notify_one());
        }
    }
    shared.work(job, count);
    let mut gate = shared.gate.fetch_and(!OPEN, AcqRel);
    while !gate.is_multiple_of(OPEN) {
        spin_loop();
        gate = shared.gate.load(Acquire);
    }
    let panic = shared.panic.lock().unwrap().take();
    drop(guard);
    if let Some(panic) = panic {
        resume_unwind(panic);
    }
}

struct SendPtr<T>(*mut T);
// SAFETY: used only to hand out disjoint elements.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    fn at(&self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
}

/// Call `f` on every item in parallel.
pub fn for_each_mut<T: Send>(items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    let ptr = SendPtr(items.as_mut_ptr());
    // SAFETY: each index is visited once, so the references don't overlap.
    run(items.len(), |i| f(i, unsafe { &mut *ptr.at(i) }));
}

/// Call `f` on disjoint chunks of at most `size` items, in parallel. `f` gets the chunk's first index.
pub fn for_each_chunk_mut<T: Send>(items: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    assert!(size > 0);
    let (len, ptr) = (items.len(), SendPtr(items.as_mut_ptr()));
    run(len.div_ceil(size), |i| {
        let start = i * size;
        let chunk = size.min(len - start);
        // SAFETY: the chunks are disjoint, and `run` returns before `items` does.
        f(start, unsafe { std::slice::from_raw_parts_mut(ptr.at(start), chunk) });
    });
}

/// Whether so few items would leave most threads without work.
fn few(count: usize) -> bool {
    count * 2 <= pool().workers + 1
}

/// [`for_each_mut`] for an `f` with parallel steps of its own. A few items are done one after the other, so that those
/// steps get the pool.
pub fn for_each_mut_nested<T: Send>(items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    if few(items.len()) {
        items.iter_mut().enumerate().for_each(|(i, item)| f(i, item));
    } else {
        for_each_mut(items, f);
    }
}

/// [`map`] for an `f` with parallel steps of its own. A few items are done one after the other, so that those steps
/// get the pool.
pub fn map_nested<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if few(count) {
        (0..count).map(f).collect()
    } else {
        map(count, f)
    }
}

/// Collect `f(0), f(1), ...`, computed in parallel.
pub fn map<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for_each_mut(&mut out, |i, slot| *slot = Some(f(i)));
    out.into_iter().map(|x| x.expect("every index was visited")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visits_every_index_once() {
        for round in 0..2_000 {
            let count = round % 67;
            assert_eq!(
                map(count, |i| i * round),
                (0..count).map(|i| i * round).collect::<Vec<_>>()
            );
        }
        // Long enough for the workers to fall asleep.
        thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(map(100, |i| i).len(), 100);
    }

    /// Workers that are spinning, falling asleep or waking up late all find the right job, or none.
    #[test]
    fn late_workers_skip_finished_jobs() {
        for round in 0..3_000 {
            let count = 2 + round % 29;
            let sum = AtomicUsize::new(0);
            run(count, |i| {
                sum.fetch_add(i + 1, Relaxed);
            });
            assert_eq!(sum.into_inner(), count * (count + 1) / 2);
            // Pauses around the time that workers spin for, so that they are in every state.
            thread::sleep(std::time::Duration::from_micros((round % 7 * 15) as u64));
        }
    }

    #[test]
    fn nested_steps_visit_everything() {
        for count in [0, 1, 3, 40] {
            let inner = |i: usize| map(5, |j| i * j).iter().sum::<usize>();
            assert_eq!(map_nested(count, inner), (0..count).map(|i| i * 10).collect::<Vec<_>>());
            let mut items = vec![0; count];
            for_each_mut_nested(&mut items, |i, item| *item = inner(i));
            assert_eq!(items, (0..count).map(|i| i * 10).collect::<Vec<_>>());
        }
    }

    #[test]
    fn chunks_cover_everything() {
        for len in [0, 1, 15, 16, 17, 100] {
            let mut items = vec![0usize; len];
            for_each_chunk_mut(&mut items, 16, |start, chunk| {
                chunk.iter_mut().enumerate().for_each(|(j, x)| *x = start + j);
            });
            assert_eq!(items, (0..len).collect::<Vec<_>>());
        }
    }

    #[test]
    fn nests_and_survives_panics() {
        assert_eq!(map(20, |i| map(20, |j| i * j).iter().sum::<usize>())[3], 570);
        assert!(catch_unwind(|| run(50, |i| assert!(i != 30))).is_err());
        assert_eq!(map(10, |i| i), (0..10).collect::<Vec<_>>());
    }
}
