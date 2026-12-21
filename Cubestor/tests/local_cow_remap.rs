// Copyright (C) 2026 Tencent. All rights reserved.
// Author: Chengguang Xu <charliecgxu@tencent.com>
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! End-to-end tests for zero-format-change local out-of-place CoW remapping
//! (`[backend] local-cow-remap = true`).

use std::fs::{self, File};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use cubestor::backend::local::{self, LocalBackend};
use cubestor::backend::overlay::OverlayBackend;
use cubestor::check::{self, Role, Target};
use cubestor::core::{Backend, IoFlags};
use cubestor::observe;

const BLOCK_SIZE: usize = 4096;
const FICLONE: libc::c_ulong = 0x4004_9409;
const FS_IOC_FIEMAP: libc::c_ulong = 0xc020_660b;
const FIEMAP_EXTENT_LAST: u32 = 0x0000_0001;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FiemapExtent {
    fe_logical: u64,
    fe_physical: u64,
    fe_length: u64,
    fe_reserved64: [u64; 2],
    fe_flags: u32,
    fe_reserved: [u32; 3],
}

#[repr(C)]
struct FiemapBuf {
    fm_start: u64,
    fm_length: u64,
    fm_flags: u32,
    fm_mapped_extents: u32,
    fm_extent_count: u32,
    fm_reserved: u32,
    extents: [FiemapExtent; 256],
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let base = if Path::new("/work").is_dir() {
            PathBuf::from("/work")
        } else {
            std::env::temp_dir()
        };
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = base.join(format!(
            "cubestor-cow-remap-{tag}-{}-{ts}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn supports_reflink(dir: &Path) -> bool {
    let src = dir.join(".reflink-probe-src");
    let dst = dir.join(".reflink-probe-dst");
    let _ = fs::remove_file(&src);
    let _ = fs::remove_file(&dst);
    fs::write(&src, vec![0x5Au8; 65536]).unwrap();
    let f_src = File::open(&src).unwrap();
    let f_dst = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&dst)
        .unwrap();
    // SAFETY: valid file descriptors for FICLONE ioctl.
    let rc = unsafe { libc::ioctl(f_dst.as_raw_fd(), FICLONE as _, f_src.as_raw_fd()) };
    drop(f_src);
    drop(f_dst);
    let _ = fs::remove_file(&src);
    let _ = fs::remove_file(&dst);
    rc == 0
}

fn count_extents(path: &Path) -> usize {
    let file = File::open(path).unwrap();
    let fd = file.as_raw_fd();
    let mut start = 0u64;
    let mut total = 0usize;
    loop {
        let mut buf = Box::new(FiemapBuf {
            fm_start: start,
            fm_length: u64::MAX - start,
            fm_flags: 0,
            fm_mapped_extents: 0,
            fm_extent_count: 256,
            fm_reserved: 0,
            extents: [FiemapExtent::default(); 256],
        });
        // SAFETY: valid fd and properly sized FiemapBuf.
        let rc = unsafe { libc::ioctl(fd, FS_IOC_FIEMAP as _, &mut *buf as *mut FiemapBuf) };
        if rc != 0 {
            return 0;
        }
        let n = buf.fm_mapped_extents as usize;
        if n == 0 {
            break;
        }
        total += n;
        let last = buf.extents[n - 1];
        if (last.fe_flags & FIEMAP_EXTENT_LAST) != 0 {
            break;
        }
        start = last.fe_logical.saturating_add(last.fe_length);
    }
    total
}

fn pattern_page(tag: u32, page: u64) -> [u8; BLOCK_SIZE] {
    let mut buf = [0u8; BLOCK_SIZE];
    let seed = (tag as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(page.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    for (i, chunk) in buf.chunks_exact_mut(8).enumerate() {
        let v = seed.wrapping_add((i as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    buf
}

fn next_rand(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cubestorcli"))
        .env_remove("CUBESTORCLI_ERROR_FORMAT")
        .args(args)
        .output()
        .unwrap()
}

fn expect_cli_ok(args: &[&str]) {
    let out = cli(args);
    assert!(
        out.status.success(),
        "cli {args:?}\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_file_check_clean(path: &Path) {
    let res = check::check(
        Target::Image {
            path,
            role: Role::File,
        },
        false,
    )
    .unwrap();
    assert!(
        res.issues.is_empty(),
        "check failed for {}:\n{}",
        path.display(),
        res.render()
    );
}

#[test]
fn local_cow_remap_multi_round_ficlone_keeps_extents_low_and_preserves_parents() {
    let root = ScratchDir::new("multi-round");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping reflink extent test: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let run_case = |cow_remap: bool, subdir: &str| -> (usize, u64) {
        let dir = root.path().join(subdir);
        fs::create_dir_all(&dir).unwrap();
        let vol_bytes = 32 * 1024 * 1024u64; // 32 MiB = 16 x 2 MiB bands
        let init_pages = 2048usize; // 8 MiB = 4 x 2 MiB bands

        local::create(&dir, "v0", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();

        let mut expected: Vec<Vec<[u8; BLOCK_SIZE]>> = Vec::new();
        let mut cur_model = vec![[0u8; BLOCK_SIZE]; init_pages];
        {
            let backend = LocalBackend::open(&dir, false).unwrap();
            backend.set_local_cow_remap(cow_remap);
            let sess = backend.open("v0", false).unwrap();
            for p in 0..init_pages {
                let data = pattern_page(0, p as u64);
                sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                    .unwrap();
                cur_model[p] = data;
            }
            sess.flush().unwrap();
        }
        expected.push(cur_model.clone());

        let before = observe::local_cow_metrics_snapshot();
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for round in 1..=5u32 {
            let parent = format!("v{}", round - 1);
            let child = format!("v{round}");
            local::clone(&dir, &parent, &child, 0, false).unwrap();

            let backend = LocalBackend::open(&dir, false).unwrap();
            backend.set_local_cow_remap(cow_remap);
            let sess = backend.open(&child, false).unwrap();

            // 400 scattered 4 KiB full-page overwrites.
            for _ in 0..400 {
                let p = (next_rand(&mut rng) as usize) % init_pages;
                let data = pattern_page(round * 100, p as u64);
                sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                    .unwrap();
                cur_model[p] = data;
            }
            // 32 unaligned partial RMW overwrites.
            for _ in 0..32 {
                let p = (next_rand(&mut rng) as usize) % init_pages;
                let sub_off = 512usize;
                let sub_len = 1024usize;
                let patch = vec![(round as u8).wrapping_mul(37); sub_len];
                sess.pwrite(
                    &patch,
                    (p * BLOCK_SIZE + sub_off) as u64,
                    IoFlags::default(),
                )
                .unwrap();
                cur_model[p][sub_off..sub_off + sub_len].copy_from_slice(&patch);
            }
            // 32 WRITE_ZEROES (with punch=true) across the shared region.
            for _ in 0..32 {
                let p = (next_rand(&mut rng) as usize) % init_pages;
                sess.write_zeroes(
                    (p * BLOCK_SIZE) as u64,
                    BLOCK_SIZE as u32,
                    IoFlags::default(),
                )
                .unwrap();
                cur_model[p] = [0u8; BLOCK_SIZE];
            }
            sess.flush().unwrap();
            drop(sess);
            drop(backend);

            expected.push(cur_model.clone());

            // Check image integrity cleanly with zero orphan alloc bits.
            assert_file_check_clean(&dir.join(&child));
        }
        let after = observe::local_cow_metrics_snapshot();

        // Verify EVERY generation v0..v5 byte-for-byte.
        let backend = LocalBackend::open(&dir, false).unwrap();
        for (gen, model) in expected.iter().enumerate() {
            let name = format!("v{gen}");
            let sess = backend.open(&name, true).unwrap();
            let mut got = vec![0u8; BLOCK_SIZE];
            for (p, exp) in model.iter().enumerate() {
                sess.pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
                    .unwrap();
                assert_eq!(
                    got.as_slice(),
                    exp.as_slice(),
                    "mismatch on {name} page {p} (cow_remap={cow_remap})"
                );
            }
        }
        let v5_extents = count_extents(&dir.join("v5"));
        (v5_extents, after.0 - before.0)
    };

    let (baseline_extents, baseline_remaps) = run_case(false, "baseline");
    let (oop_extents, oop_remaps) = run_case(true, "oop");
    eprintln!(
        "5-round FICLONE + scattered overwrites: baseline_extents={baseline_extents}, oop_extents={oop_extents}, oop_remaps={oop_remaps}"
    );
    assert_eq!(baseline_remaps, 0);
    assert!(oop_remaps > 1000, "expected OOP remaps, got {oop_remaps}");
    assert!(
        oop_extents * 5 < baseline_extents,
        "expected >=5x extent reduction: baseline={baseline_extents}, oop={oop_extents}"
    );
}

#[test]
fn local_cow_remap_band_gc_migrates_and_reclaims_shared_bands_under_concurrent_io() {
    let root = ScratchDir::new("band-gc");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping band GC test: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let dir = root.path();
    let vol_bytes = 8 * 1024 * 1024u64; // 8 MiB = 4 x 2 MiB bands (512 blocks/band)
    let band_pages = 512usize;
    local::create(dir, "base", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();

    // Fill bands 0, 1, 2 (6 MiB = 1536 pages), leaving band 3 (2 MiB) free.
    let mut base_model = vec![[0u8; BLOCK_SIZE]; 3 * band_pages];
    {
        let backend = LocalBackend::open(dir, false).unwrap();
        let sess = backend.open("base", false).unwrap();
        for p in 0..3 * band_pages {
            let data = pattern_page(1, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            base_model[p] = data;
        }
        sess.flush().unwrap();
    }

    local::clone(dir, "base", "child", 0, false).unwrap();

    let before = observe::local_cow_metrics_snapshot();
    let mut child_model = base_model.clone();
    {
        let backend = Arc::new(LocalBackend::open(dir, false).unwrap());
        backend.set_local_cow_remap(true);
        let writer = backend.open("child", false).unwrap();
        let reader = backend.open("child", true).unwrap();

        // Background reader verifying pages in bands 0 & 1 are always either
        // old or new valid patterns while GC migrates surviving blocks.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_r = Arc::clone(&stop);
        let reader_thread = std::thread::spawn(move || {
            let mut buf = vec![0u8; BLOCK_SIZE];
            let mut p = 0usize;
            while !stop_r.load(Ordering::Relaxed) {
                reader
                    .pread(&mut buf, (p * BLOCK_SIZE) as u64, IoFlags::default())
                    .unwrap();
                let old_p = pattern_page(1, p as u64);
                let new_p = pattern_page(2, p as u64);
                let new_p3 = pattern_page(3, p as u64);
                let zero_p = [0u8; BLOCK_SIZE];
                assert!(
                    buf.as_slice() == old_p
                        || buf.as_slice() == new_p
                        || buf.as_slice() == new_p3
                        || buf.as_slice() == zero_p,
                    "corrupted read on page {p} during concurrent band GC"
                );
                p = (p + 7) % (3 * band_pages);
            }
        });

        // 1. Discard ALL 512 pages of band 2 in one aligned WRITE_ZEROES call ->
        //    band 2 drops straight to live == 0 -> zero-migration 2 MiB punch_hole!
        writer
            .write_zeroes(
                (2 * band_pages * BLOCK_SIZE) as u64,
                (band_pages * BLOCK_SIZE) as u32,
                IoFlags::default(),
            )
            .unwrap();
        for p in (2 * band_pages)..(3 * band_pages) {
            child_model[p] = [0u8; BLOCK_SIZE];
        }
        // Refill band 2 into private space (consumes band 3) so bands 0 & 1 are
        // still Shared and band 2's zero-live reclaim runs cleanly.
        for p in (2 * band_pages)..(3 * band_pages) {
            let data = pattern_page(2, p as u64);
            writer
                .pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            child_model[p] = data;
        }

        // 2. Overwrite 360 pages of band 0 (~30% live remains) + 360 pages of
        //    band 1 (~30% live remains) -> total 720 new blocks > 512 blocks in
        //    reclaimed band 2 -> forces active GC migration of surviving blocks
        //    from band 0 / band 1!
        for p in 0..360 {
            let data = pattern_page(2, p as u64);
            writer
                .pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            child_model[p] = data;
        }
        for p in band_pages..(band_pages + 360) {
            let data = pattern_page(2, p as u64);
            writer
                .pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            child_model[p] = data;
        }
        // Extra wave to guarantee GC migration completes at least one victim band.
        for p in 0..200 {
            let data = pattern_page(3, p as u64);
            writer
                .pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            child_model[p] = data;
        }

        writer.flush().unwrap();
        stop.store(true, Ordering::Relaxed);
        reader_thread.join().unwrap();
    }

    let after = observe::local_cow_metrics_snapshot();
    eprintln!(
        "band GC metrics: oop_remaps={}, bands_reclaimed={}, zero_reclaimed={}, blocks_migrated={}, breaker_hits={}",
        after.0 - before.0,
        after.1 - before.1,
        after.2 - before.2,
        after.3 - before.3,
        after.4 - before.4,
    );
    assert!(after.2 > before.2, "expected zero-live band reclaim");
    assert!(after.1 > before.1, "expected total bands reclaimed > 0");
    assert!(after.3 > before.3, "expected active GC block migration");

    // Check child integrity cleanly.
    assert_file_check_clean(&dir.join("child"));

    // Verify both child and untouched base byte-for-byte.
    let backend = LocalBackend::open(dir, false).unwrap();
    let child_ro = backend.open("child", true).unwrap();
    let base_ro = backend.open("base", true).unwrap();
    let mut got = vec![0u8; BLOCK_SIZE];
    for p in 0..3 * band_pages {
        child_ro
            .pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(got.as_slice(), &child_model[p], "child mismatch page {p}");
        base_ro
            .pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(got.as_slice(), &base_model[p], "base mismatch page {p}");
    }
}

#[test]
fn local_cow_remap_high_occupancy_circuit_breaker_falls_back_without_enospc() {
    let root = ScratchDir::new("circuit-breaker");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping circuit breaker test: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let dir = root.path();
    // Use an exact power-of-2 size (4 MiB = 2 x 2 MiB bands = 1024 blocks) so
    // adaptive chunk capacity equals virtual_size with 0 extra free blocks.
    let vol_bytes = 4 * 1024 * 1024u64;
    let total_pages = (vol_bytes as usize) / BLOCK_SIZE;
    local::create(dir, "full", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();

    // Fill 100% of the volume (0 free private blocks anywhere!).
    let mut parent_model = vec![[0u8; BLOCK_SIZE]; total_pages];
    {
        let backend = LocalBackend::open(dir, false).unwrap();
        let sess = backend.open("full", false).unwrap();
        for p in 0..total_pages {
            let data = pattern_page(10, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            parent_model[p] = data;
        }
        sess.flush().unwrap();
    }

    local::clone(dir, "full", "child", 0, false).unwrap();

    let before = observe::local_cow_metrics_snapshot();
    let mut child_model = parent_model.clone();
    {
        let backend = LocalBackend::open(dir, false).unwrap();
        backend.set_local_cow_remap(true);
        let sess = backend.open("child", false).unwrap();
        // Overwrite 100 scattered pages while 100% full -> every single write
        // MUST succeed via circuit-breaker in-place fallback (zero ENOSPC!).
        for i in 0..100usize {
            let p = (i * 13) % total_pages;
            let data = pattern_page(20, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            child_model[p] = data;
        }
        sess.flush().unwrap();
    }
    let after = observe::local_cow_metrics_snapshot();
    let hits = after.4 - before.4;
    assert!(
        hits >= 100,
        "expected >= 100 circuit breaker hits on 100% full clone, got {hits}"
    );

    assert_file_check_clean(&dir.join("child"));

    // Verify child and parent byte-for-byte.
    let backend = LocalBackend::open(dir, false).unwrap();
    let child_ro = backend.open("child", true).unwrap();
    let parent_ro = backend.open("full", true).unwrap();
    let mut got = vec![0u8; BLOCK_SIZE];
    for p in 0..total_pages {
        child_ro
            .pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(got.as_slice(), &child_model[p], "child mismatch page {p}");
        parent_ro
            .pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(got.as_slice(), &parent_model[p], "parent mismatch page {p}");
    }
}

#[test]
fn local_cow_remap_overlay_unsynced_chain_syncs_cleanly_to_shared() {
    let root = ScratchDir::new("overlay-chain");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping overlay unsynced chain test: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let local_dir = root.path().join("local");
    let shared_dir = root.path().join("shared");
    fs::create_dir_all(&local_dir).unwrap();
    fs::create_dir_all(&shared_dir).unwrap();

    let conf = root.path().join("overlay.conf");
    fs::write(
        &conf,
        format!(
            "[backend]\ntype = overlay\nlocal-dir = {}\nshared-dir = {}\nlocal-block-remap = true\nlocal-cow-remap = true\n",
            local_dir.display(),
            shared_dir.display()
        ),
    )
    .unwrap();
    let conf_s = conf.to_str().unwrap();

    // Create 16 MiB overlay volume v0 with local-block-remap enabled.
    expect_cli_ok(&[
        "--config",
        conf_s,
        "create",
        "--name",
        "v0",
        "--size",
        "16M",
        "--block-size",
        "4K",
    ]);

    let pages = 1024usize; // 4 MiB = 2 x 2 MiB bands
    let mut model = vec![[0u8; BLOCK_SIZE]; pages];
    {
        let backend = OverlayBackend::open(&local_dir, &shared_dir, false).unwrap();
        backend.set_local_cow_remap(true);
        let sess = backend.open("v0", false).unwrap();
        for p in 0..pages {
            let data = pattern_page(100, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            model[p] = data;
        }
        sess.flush().unwrap();
    }

    // Multi-level UNSYNCED snapshot chain: v0 -> v1 -> v2 -> v3 (never syncing
    // v0, v1, v2 before cloning the next generation!).
    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    for gen in 1..=3u32 {
        let parent = format!("v{}", gen - 1);
        let child = format!("v{gen}");
        expect_cli_ok(&[
            "--config", conf_s, "clone", "--src", &parent, "--dst", &child,
        ]);

        let backend = OverlayBackend::open(&local_dir, &shared_dir, false).unwrap();
        backend.set_local_cow_remap(true);
        let sess = backend.open(&child, false).unwrap();
        for _ in 0..250 {
            let p = (next_rand(&mut rng) as usize) % pages;
            let data = pattern_page(100 + gen, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            model[p] = data;
        }
        for _ in 0..25 {
            let p = (next_rand(&mut rng) as usize) % pages;
            sess.write_zeroes(
                (p * BLOCK_SIZE) as u64,
                BLOCK_SIZE as u32,
                IoFlags::default(),
            )
            .unwrap();
            model[p] = [0u8; BLOCK_SIZE];
        }
        sess.flush().unwrap();
    }

    // Sync final leaf v3 to shared and verify overlay check is 100% clean.
    expect_cli_ok(&["--config", conf_s, "sync", "--name", "v3"]);
    expect_cli_ok(&["--config", conf_s, "check", "--name", "v3"]);

    // Verify shared/v3 directly (zero local cache file involved) matches every
    // logical page byte-for-byte after syncing the multi-level unsynced chain!
    let shared_check = check::check(
        Target::Image {
            path: &shared_dir.join("v3"),
            role: Role::Shared,
        },
        false,
    )
    .unwrap();
    assert!(
        shared_check.issues.is_empty(),
        "shared/v3 check failed:\n{}",
        shared_check.render()
    );
    let cold_local = root.path().join("cold-local");
    fs::create_dir_all(&cold_local).unwrap();
    let cold_conf = root.path().join("cold.conf");
    fs::write(
        &cold_conf,
        format!(
            "[backend]\ntype = overlay\nlocal-dir = {}\nshared-dir = {}\nlocal-block-remap = true\nlocal-cow-remap = true\n",
            cold_local.display(),
            shared_dir.display()
        ),
    )
    .unwrap();
    expect_cli_ok(&[
        "--config",
        cold_conf.to_str().unwrap(),
        "prepare",
        "--name",
        "v3",
    ]);
    let backend = OverlayBackend::open(&cold_local, &shared_dir, false).unwrap();
    backend.set_local_cow_remap(true);
    let sess = backend.open("v3", true).unwrap();
    let mut got = vec![0u8; BLOCK_SIZE];
    for (p, exp) in model.iter().enumerate() {
        sess.pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(
            got.as_slice(),
            exp.as_slice(),
            "cold shared read mismatch page {p}"
        );
    }
}

#[test]
#[ignore]
fn local_cow_remap_xfs_benchmark() {
    use std::time::Instant;

    let root = ScratchDir::new("bench");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping benchmark: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let run_bench = |cow_remap: bool, subdir: &str| {
        let dir = root.path().join(subdir);
        fs::create_dir_all(&dir).unwrap();
        let vol_bytes = 512 * 1024 * 1024u64; // 512 MiB volume
        let init_pages = 32768usize; // 128 MiB populated working set
        let writes_per_round = 8000usize; // 32 MiB random 4 KiB overwrites per round
        let rounds = 5u32;

        local::create(&dir, "v0", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();
        {
            let backend = LocalBackend::open(&dir, false).unwrap();
            backend.set_local_cow_remap(cow_remap);
            let sess = backend.open("v0", false).unwrap();
            let chunk = vec![0xA5u8; 256 * 1024];
            for off in (0..(init_pages * BLOCK_SIZE) as u64).step_by(chunk.len()) {
                sess.pwrite(&chunk, off, IoFlags::default()).unwrap();
            }
            sess.flush().unwrap();
        }

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut last_clone_ms = 0.0f64;
        let mut total_write_ms = 0.0f64;
        let page_buf = vec![0x5Au8; BLOCK_SIZE];
        for r in 1..=rounds {
            let parent = format!("v{}", r - 1);
            let child = format!("v{r}");
            let t_clone = Instant::now();
            local::clone(&dir, &parent, &child, 0, false).unwrap();
            last_clone_ms = t_clone.elapsed().as_secs_f64() * 1000.0;

            let backend = LocalBackend::open(&dir, false).unwrap();
            backend.set_local_cow_remap(cow_remap);
            let sess = backend.open(&child, false).unwrap();
            let t_write = Instant::now();
            for _ in 0..writes_per_round {
                let p = (next_rand(&mut rng) as usize) % init_pages;
                sess.pwrite(&page_buf, (p * BLOCK_SIZE) as u64, IoFlags::default())
                    .unwrap();
            }
            sess.flush().unwrap();
            total_write_ms += t_write.elapsed().as_secs_f64() * 1000.0;
        }

        // Measure 2000 random 4 KiB reads on v5.
        let backend = LocalBackend::open(&dir, false).unwrap();
        let sess = backend.open("v5", true).unwrap();
        let mut read_buf = vec![0u8; BLOCK_SIZE];
        let mut lats_us = Vec::with_capacity(2000);
        for _ in 0..2000 {
            let p = (next_rand(&mut rng) as usize) % init_pages;
            let t = Instant::now();
            sess.pread(&mut read_buf, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            lats_us.push(t.elapsed().as_secs_f64() * 1_000_000.0);
        }
        lats_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = lats_us[lats_us.len() / 2];
        let p99 = lats_us[(lats_us.len() * 99) / 100];

        // Also time a 6th clone from the resulting v5!
        let t_clone6 = Instant::now();
        local::clone(&dir, "v5", "v6", 0, false).unwrap();
        let clone6_ms = t_clone6.elapsed().as_secs_f64() * 1000.0;

        let extents = count_extents(&dir.join("v5"));
        let check_ok = check::check(
            Target::Image {
                path: &dir.join("v5"),
                role: Role::File,
            },
            false,
        )
        .unwrap()
        .issues
        .is_empty();

        eprintln!(
            "BENCH [{subdir:8}] extents={extents:6} | r5_clone={last_clone_ms:7.2}ms | r6_clone={clone6_ms:7.2}ms | 5r_write={total_write_ms:8.1}ms | read2k p50={p50:5.1}us p99={p99:5.1}us | check={check_ok}"
        );
    };

    run_bench(false, "baseline");
    run_bench(true, "cow_oop");
}

#[test]
fn local_cow_remap_bootstraps_zero_private_band_legacy_clone() {
    let root = ScratchDir::new("legacy-bootstrap");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping legacy bootstrap test: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let dir = root.path();
    // 16 MiB = 8 x 2 MiB bands (4096 blocks total).
    let vol_bytes = 16 * 1024 * 1024u64;
    let total_pages = (vol_bytes as usize) / BLOCK_SIZE;
    let band_pages = 512usize;
    let num_bands = total_pages / band_pages;
    local::create(dir, "legacy", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();

    // Populate ALL 8 bands with `local-cow-remap = false`.
    let mut parent_model = vec![[0u8; BLOCK_SIZE]; total_pages];
    {
        let backend = LocalBackend::open(dir, false).unwrap();
        backend.set_local_cow_remap(false);
        let sess = backend.open("legacy", false).unwrap();
        for p in 0..total_pages {
            let data = pattern_page(7, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            parent_model[p] = data;
        }
        sess.flush().unwrap();
    }
    local::clone(dir, "legacy", "child", 0, false).unwrap();

    let before = observe::local_cow_metrics_snapshot();
    let mut child_model = parent_model.clone();
    {
        let backend = LocalBackend::open(dir, false).unwrap();
        backend.set_local_cow_remap(true);
        let sess = backend.open("child", false).unwrap();
        // Child starts as a 100%-occupied legacy clone with ZERO Private bands.
        // Discard 50% across all 8 bands (interleaved) -> triggers single-band
        // UNSHARE bootstrap + active GC migration & 2 MiB hole punch, then
        // overwrite 1024 live odd pages with ZERO circuit-breaker hits!
        for off in (0..band_pages).step_by(2) {
            for band in 0..num_bands {
                let p = band * band_pages + off;
                sess.write_zeroes(
                    (p * BLOCK_SIZE) as u64,
                    BLOCK_SIZE as u32,
                    IoFlags::default(),
                )
                .unwrap();
                child_model[p] = [0u8; BLOCK_SIZE];
            }
        }
        for i in 0..1024usize {
            let p = ((i * 2 + 1) % total_pages) | 1;
            let data = pattern_page(99, p as u64);
            sess.pwrite(&data, (p * BLOCK_SIZE) as u64, IoFlags::default())
                .unwrap();
            child_model[p] = data;
        }
        sess.flush().unwrap();
    }
    let after = observe::local_cow_metrics_snapshot();
    eprintln!(
        "legacy 0-private-band bootstrap: oop_remaps={}, bands_reclaimed={}, migrated={}, breaker_hits={}",
        after.0 - before.0,
        after.1 - before.1,
        after.3 - before.3,
        after.4 - before.4,
    );
    assert!(
        after.0 > before.0 || after.1 > before.1,
        "expected bootstrap + GC activity on 0-private-band clone"
    );
    assert_eq!(
        after.4 - before.4,
        0,
        "expected 0 circuit-breaker hits on 50%-live volume after UNSHARE bootstrap"
    );

    assert_file_check_clean(&dir.join("child"));
    let backend = LocalBackend::open(dir, false).unwrap();
    let child_ro = backend.open("child", true).unwrap();
    let parent_ro = backend.open("legacy", true).unwrap();
    let mut got = vec![0u8; BLOCK_SIZE];
    for p in 0..total_pages {
        child_ro
            .pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(got.as_slice(), &child_model[p], "child mismatch page {p}");
        parent_ro
            .pread(&mut got, (p * BLOCK_SIZE) as u64, IoFlags::default())
            .unwrap();
        assert_eq!(got.as_slice(), &parent_model[p], "parent mismatch page {p}");
    }
}

#[test]
#[ignore]
fn local_cow_remap_xfs_200_rounds_steady_state() {
    use std::time::Instant;

    let root = ScratchDir::new("bench200");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping 200-round benchmark: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let run_case = |cow_remap: bool, subdir: &str| {
        let dir = root.path().join(subdir);
        fs::create_dir_all(&dir).unwrap();
        // 128 MiB volume (64 x 2 MiB bands), 64 MiB working set (50% full),
        // 16 MiB random 4 KiB overwrites per round -> wraps physical space
        // ~50 full times across 200 consecutive FICLONE generations!
        let vol_bytes = 128 * 1024 * 1024u64;
        let init_pages = 16384usize; // 64 MiB
        let writes_per_round = 4096usize; // 16 MiB / round
        let rounds = 200u32;

        local::create(&dir, "v0", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();
        {
            let backend = LocalBackend::open(&dir, false).unwrap();
            backend.set_local_cow_remap(cow_remap);
            let sess = backend.open("v0", false).unwrap();
            let chunk = vec![0xA5u8; 256 * 1024];
            for off in (0..(init_pages * BLOCK_SIZE) as u64).step_by(chunk.len()) {
                sess.pwrite(&chunk, off, IoFlags::default()).unwrap();
            }
            sess.flush().unwrap();
        }

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let page_buf = vec![0x5Au8; BLOCK_SIZE];
        let mut total_clone_ms = 0.0f64;
        let mut total_write_ms = 0.0f64;
        let run_start_metrics = observe::local_cow_metrics_snapshot();
        for r in 1..=rounds {
            let parent = format!("v{}", r - 1);
            let child = format!("v{r}");
            let before = observe::local_cow_metrics_snapshot();
            let t_clone = Instant::now();
            local::clone(&dir, &parent, &child, 0, false).unwrap();
            let clone_ms = t_clone.elapsed().as_secs_f64() * 1000.0;
            total_clone_ms += clone_ms;

            let backend = LocalBackend::open(&dir, false).unwrap();
            backend.set_local_cow_remap(cow_remap);
            let sess = backend.open(&child, false).unwrap();
            let t_write = Instant::now();
            for _ in 0..writes_per_round {
                let p = (next_rand(&mut rng) as usize) % init_pages;
                sess.pwrite(&page_buf, (p * BLOCK_SIZE) as u64, IoFlags::default())
                    .unwrap();
            }
            sess.flush().unwrap();
            let write_ms = t_write.elapsed().as_secs_f64() * 1000.0;
            total_write_ms += write_ms;
            drop(sess);
            drop(backend);

            if r > 6 {
                let _ = fs::remove_file(dir.join(format!("v{}", r - 6)));
            }

            if matches!(r, 1 | 5 | 10 | 25 | 50 | 100 | 150 | 200) {
                let after = observe::local_cow_metrics_snapshot();
                let ext = count_extents(&dir.join(&child));
                eprintln!(
                    "[{subdir:8}] round={r:3} | extents={ext:6} | clone={clone_ms:6.2}ms | write={write_ms:6.1}ms | oop={} reclaimed={} migrated={} breaker={}",
                    after.0 - before.0,
                    after.1 - before.1,
                    after.3 - before.3,
                    after.4 - before.4,
                );
            }
            if r == 100 {
                let mid = observe::local_cow_metrics_snapshot();
                eprintln!(
                    "[{subdir:8}] 100-ROUND SUMMARY | avg_clone={:.2}ms | avg_write={:.1}ms | total_clone={:.1}s | total_write={:.1}s | total_reclaimed={} total_migrated={} total_breaker={}",
                    total_clone_ms / 100.0,
                    total_write_ms / 100.0,
                    total_clone_ms / 1000.0,
                    total_write_ms / 1000.0,
                    mid.1 - run_start_metrics.1,
                    mid.3 - run_start_metrics.3,
                    mid.4 - run_start_metrics.4,
                );
            }
        }
        assert_file_check_clean(&dir.join("v200"));
        let end_metrics = observe::local_cow_metrics_snapshot();
        eprintln!(
            "[{subdir:8}] 200-ROUND SUMMARY | avg_clone={:.2}ms | avg_write={:.1}ms | total_clone={:.1}s | total_write={:.1}s | total_reclaimed={} total_migrated={} total_breaker={} | check_v200=clean",
            total_clone_ms / (rounds as f64),
            total_write_ms / (rounds as f64),
            total_clone_ms / 1000.0,
            total_write_ms / 1000.0,
            end_metrics.1 - run_start_metrics.1,
            end_metrics.3 - run_start_metrics.3,
            end_metrics.4 - run_start_metrics.4,
        );
    };

    run_case(false, "baseline");
    run_case(true, "cow_oop");
}

#[test]
#[ignore]
fn local_cow_remap_xfs_1gb_occupancy_matrix() {
    use std::time::Instant;

    let root = ScratchDir::new("bench1gb");
    if !supports_reflink(root.path()) {
        eprintln!(
            "skipping 1 GiB occupancy matrix: {} does not support FICLONE",
            root.path().display()
        );
        return;
    }

    let vol_bytes = 1024 * 1024 * 1024u64; // 1 GiB (512 x 2 MiB bands)
    let total_pages = (vol_bytes as usize) / BLOCK_SIZE; // 262,144 pages
    let writes_per_round = (256 * 1024 * 1024) / BLOCK_SIZE; // 256 MiB = 65,536 x 4 KiB
    let rounds = 10u32;

    // (label, occupancy_pct, hot_cold_80_20)
    let scenarios: &[(&str, usize, bool)] = &[
        ("50%-uniform", 50, false),
        ("70%-uniform", 70, false),
        ("70%-hot80/20", 70, true),
        ("80%-uniform", 80, false),
        ("80%-hot80/20", 80, true),
        ("90%-uniform", 90, false),
    ];

    for &(label, occ_pct, hot_cold) in scenarios {
        let init_pages = (total_pages * occ_pct) / 100;
        let hot_pages = (init_pages / 5).max(1); // 20% hot working set
        let cold_pages = init_pages.saturating_sub(hot_pages).max(1);

        for (cow_remap, mode) in [(false, "baseline"), (true, "cow_oop")] {
            let subdir = format!("{label}-{mode}").replace('/', "_");
            let dir = root.path().join(&subdir);
            fs::create_dir_all(&dir).unwrap();

            local::create(&dir, "v0", vol_bytes, 0, BLOCK_SIZE as u32).unwrap();
            {
                let backend = LocalBackend::open(&dir, false).unwrap();
                backend.set_local_cow_remap(cow_remap);
                let sess = backend.open("v0", false).unwrap();
                let chunk = vec![0xA5u8; 1024 * 1024];
                let init_bytes = (init_pages * BLOCK_SIZE) as u64;
                let mut off = 0u64;
                while off < init_bytes {
                    let len = (init_bytes - off).min(chunk.len() as u64) as usize;
                    sess.pwrite(&chunk[..len], off, IoFlags::default()).unwrap();
                    off += len as u64;
                }
                sess.flush().unwrap();
            }

            let mut rng = 0x517C_C1B7_2722_0A95u64 ^ (occ_pct as u64);
            let page_buf = vec![0x5Au8; BLOCK_SIZE];
            let mut total_clone_ms = 0.0f64;
            let mut total_write_ms = 0.0f64;
            let mut steady_clone_ms = 0.0f64;
            let mut steady_write_ms = 0.0f64;
            let mut steady_cnt = 0u32;
            let run_start = observe::local_cow_metrics_snapshot();

            for r in 1..=rounds {
                let parent = format!("v{}", r - 1);
                let child = format!("v{r}");
                let before = observe::local_cow_metrics_snapshot();
                let t_clone = Instant::now();
                local::clone(&dir, &parent, &child, 0, false).unwrap();
                let clone_ms = t_clone.elapsed().as_secs_f64() * 1000.0;
                total_clone_ms += clone_ms;

                let backend = LocalBackend::open(&dir, false).unwrap();
                backend.set_local_cow_remap(cow_remap);
                let sess = backend.open(&child, false).unwrap();
                let t_write = Instant::now();
                for _ in 0..writes_per_round {
                    let p = if hot_cold {
                        let sel = next_rand(&mut rng) % 100;
                        if sel < 80 {
                            (next_rand(&mut rng) as usize) % hot_pages
                        } else {
                            hot_pages + ((next_rand(&mut rng) as usize) % cold_pages)
                        }
                    } else {
                        (next_rand(&mut rng) as usize) % init_pages
                    };
                    sess.pwrite(&page_buf, (p * BLOCK_SIZE) as u64, IoFlags::default())
                        .unwrap();
                }
                sess.flush().unwrap();
                let write_ms = t_write.elapsed().as_secs_f64() * 1000.0;
                total_write_ms += write_ms;
                drop(sess);
                drop(backend);

                if r >= 4 {
                    steady_clone_ms += clone_ms;
                    steady_write_ms += write_ms;
                    steady_cnt += 1;
                }
                if r > 3 {
                    let _ = fs::remove_file(dir.join(format!("v{}", r - 3)));
                }

                if matches!(r, 1 | 5 | 10) {
                    let after = observe::local_cow_metrics_snapshot();
                    let ext = count_extents(&dir.join(&child));
                    eprintln!(
                        "[{label:12} | {mode:8}] r={r:2} | ext={ext:7} | clone={clone_ms:7.1}ms | write={write_ms:7.1}ms | oop={} recl={} mig={} brk={}",
                        after.0 - before.0,
                        after.1 - before.1,
                        after.3 - before.3,
                        after.4 - before.4,
                    );
                }
            }

            let final_ext = count_extents(&dir.join("v10"));
            assert_file_check_clean(&dir.join("v10"));
            let end = observe::local_cow_metrics_snapshot();
            let total_fg_writes = (writes_per_round as f64) * (rounds as f64);
            let total_mig = (end.3 - run_start.3) as f64;
            let wa = 1.0 + total_mig / total_fg_writes;
            eprintln!(
                "SUMMARY [{label:12} | {mode:8}] | ext_v10={final_ext:7} | steady_clone(r4..10)={:7.1}ms | steady_write(r4..10)={:7.1}ms | total={:5.1}s (clone={:5.1}s write={:5.1}s) | WA={wa:.2}x | recl={} brk={} | check=clean",
                steady_clone_ms / (steady_cnt as f64),
                steady_write_ms / (steady_cnt as f64),
                (total_clone_ms + total_write_ms) / 1000.0,
                total_clone_ms / 1000.0,
                total_write_ms / 1000.0,
                end.1 - run_start.1,
                end.4 - run_start.4,
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
