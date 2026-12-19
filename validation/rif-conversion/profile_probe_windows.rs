//! Probe injected only into the temporary profiling workspace.
#![allow(unsafe_code)]

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Clone, Copy)]
struct IoCounters {
    read_ops: u64,
    write_ops: u64,
    other_ops: u64,
    read_bytes: u64,
    write_bytes: u64,
    other_bytes: u64,
}

#[repr(C)]
struct FileTime {
    low: u32,
    high: u32,
}

impl FileTime {
    fn ticks(&self) -> u64 {
        (u64::from(self.high) << 32) | u64::from(self.low)
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessIoCounters(process: *mut c_void, counts: *mut IoCounters) -> i32;
    fn GetProcessTimes(
        process: *mut c_void,
        creation: *mut FileTime,
        exit: *mut FileTime,
        kernel: *mut FileTime,
        user: *mut FileTime,
    ) -> i32;
}

#[derive(Clone, Copy)]
struct Sample {
    time: Instant,
    cpu: u64,
    io: IoCounters,
}

impl Sample {
    fn capture() -> Self {
        let mut io = MaybeUninit::uninit();
        let mut creation = MaybeUninit::uninit();
        let mut exit = MaybeUninit::uninit();
        let mut kernel = MaybeUninit::uninit();
        let mut user = MaybeUninit::uninit();
        // SAFETY: The pseudo-handle represents this process. Each distinct
        // writable out parameter has the layout required by the Windows API.
        // The APIs initialize their outputs on success.
        let (io, cpu) = unsafe {
            let process = GetCurrentProcess();
            assert_ne!(GetProcessIoCounters(process, io.as_mut_ptr()), 0);
            assert_ne!(
                GetProcessTimes(
                    process,
                    creation.as_mut_ptr(),
                    exit.as_mut_ptr(),
                    kernel.as_mut_ptr(),
                    user.as_mut_ptr(),
                ),
                0
            );
            (
                io.assume_init(),
                kernel.assume_init().ticks() + user.assume_init().ticks(),
            )
        };
        Self {
            time: Instant::now(),
            cpu,
            io,
        }
    }
}

thread_local! {
    static PREVIOUS: Cell<Option<Sample>> = const { Cell::new(None) };
    static CRC: Cell<(Duration, u64)> = const { Cell::new((Duration::ZERO, 0)) };
}

pub(crate) fn crc(elapsed: Duration, bytes: usize) {
    CRC.with(|crc| {
        let (duration, total) = crc.get();
        crc.set((duration + elapsed, total + bytes as u64));
    });
}

pub(crate) fn mark(phase: &str) {
    let sample = Sample::capture();
    let (crc, crc_bytes) = CRC.with(|crc| crc.replace((Duration::ZERO, 0)));
    if let Some(before) = PREVIOUS.with(|previous| previous.replace(Some(sample))) {
        println!(
            "PROFILE\t{phase}\t{:.6}\t{:.6}\t{}\t{}\t{}\t{}\t{:.6}\t{crc_bytes}",
            sample.time.duration_since(before.time).as_secs_f64(),
            (sample.cpu - before.cpu) as f64 / 10_000_000.0,
            sample.io.read_bytes - before.io.read_bytes,
            sample.io.write_bytes - before.io.write_bytes,
            sample.io.read_ops - before.io.read_ops,
            sample.io.write_ops - before.io.write_ops,
            crc.as_secs_f64(),
        );
    }
}
