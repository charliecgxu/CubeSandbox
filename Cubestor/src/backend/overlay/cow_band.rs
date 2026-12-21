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

//! Zero-format-change local out-of-place CoW band tracker (`local-cow-remap`).
//!
//! On reflink-capable local filesystems (XFS `reflink=1`, Btrfs), cloning a
//! local Cubestor image via `FICLONE` leaves the child sharing its parent's
//! extents. Overwriting 4 KiB blocks in place inside those shared extents
//! forces XFS to split large contiguous extents into tens of thousands of
//! 4 KiB fragments.
//!
//! `CowBandTracker` avoids in-place writes into reflink-shared 2 MiB bands
//! without modifying the v1 on-disk format:
//!
//! 1. On open, a bounded `FS_IOC_FIEMAP` scan (`<= 512` extents, ~0.15 ms on
//!    clean volumes, `< 2 ms` worst-case on heavily fragmented legacy volumes)
//!    identifies which 2 MiB data bands carry `FIEMAP_EXTENT_SHARED`. Unscanned
//!    tail bands on legacy fragmented files are probed lazily per band on first
//!    touch (~0.2 ms).
//! 2. Overwrites targeting a `Shared` band allocate a fresh sequential block in
//!    a `Private` band (reusing `local-block-remap` + `local-prealloc-window`).
//!    Old block slots stay reserved in `alloc_bitmap` until the entire 2 MiB
//!    band drains (`live == 0`), metadata + data are `fdatasync`'d, and the
//!    whole 2 MiB band is released with a single `FALLOC_FL_PUNCH_HOLE`.
//! 3. When private space runs low, a background (or synchronous fallback) GC
//!    migrates surviving live blocks out of the lowest-occupancy bands (capped
//!    at 80% live occupancy to prevent high-fullness write amplification),
//!    `fdatasync`s, and punches the entire 2 MiB band cleanly.

use std::collections::VecDeque;
use std::os::fd::RawFd;

use crate::io_util::{probe_range_extents, scan_shared_extents_bounded};

/// Fixed 2 MiB band granularity (512 × 4 KiB blocks; 4 bands = 8 MiB prealloc window).
pub const COW_BAND_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum extents scanned synchronously during volume `open()`.
pub const COW_OPEN_FIEMAP_MAX_EXTENTS: usize = 512;
/// Circuit-breaker occupancy cap: bands with more than 80% live blocks are not
/// migrated by GC (prevents write-amplification spirals on nearly full volumes).
pub const COW_GC_MAX_OCCUPANCY_PCT: u32 = 80;
/// Free-private-band low watermark that wakes asynchronous background GC (16 MiB).
pub const COW_GC_LOW_FREE_BANDS: usize = 8;
/// Free-private-band high watermark where background GC stops (32 MiB).
pub const COW_GC_HIGH_FREE_BANDS: usize = 16;
/// Maximum dead bands batched into a single `fdatasync` + `punch_hole` flush.
pub const COW_GC_ZERO_BATCH: usize = 8;
/// Number of victim bands cached per `local_map` scan.
pub const COW_GC_TOPK_CACHE: usize = 8;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandShareState {
    Private = 0,
    Shared = 1,
    UnknownUnprobed = 2,
}

impl BandShareState {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Private,
            1 => Self::Shared,
            _ => Self::UnknownUnprobed,
        }
    }
}

/// Pure in-memory 2 MiB band tracker for a single writable `Image`.
pub struct CowBandTracker {
    pub block_size: u32,
    pub chunk_blocks: u32,
    pub chunk_count: u32,
    pub band_blocks: u32,
    pub bands_per_chunk: usize,
    chunk_data_offsets: Vec<u64>,

    share_state: Vec<u8>,
    live_count: Vec<u16>,
    live_initialized: bool,
    gc_in_progress: Vec<bool>,
    in_zero_queue: Vec<bool>,
    zero_queue: VecDeque<usize>,
    /// Cached reverse mappings `(band_idx, vec![(logical_page, physical_blk)])`
    /// collected from a single `local_map` scan for incremental GC rounds.
    pub cached_victims: VecDeque<(usize, Vec<(u64, u32)>)>,
    /// Cached summary flag: `true` if any band is `Shared` or `UnknownUnprobed`.
    has_potential_shared: bool,
    /// Per-chunk O(1) high-occupancy circuit-breaker latch: set when a chunk
    /// has zero allocatable private blocks, zero dead bands, and zero `<= 80%`
    /// GC victims, and automatically cleared whenever any private block frees
    /// or any shared band drops to `<= 80%` live / finishes GC / unshares.
    chunk_breaker_active: Vec<bool>,
    /// `true` if `FS_IOC_FIEMAP` was supported by the local filesystem.
    pub fiemap_supported: bool,
}

impl CowBandTracker {
    /// Build a tracker by probing `[first_data_begin, EOF)` via bounded
    /// `FS_IOC_FIEMAP`. Returns `None` if volume geometry cannot support at
    /// least 2 bands per chunk (e.g. tiny test images < 4 MiB with 2 MiB bands,
    /// unless a smaller band size is used in tests).
    pub fn open_from_fiemap(
        fd: RawFd,
        block_size: u32,
        chunk_blocks: u32,
        chunk_count: u32,
        chunk_data_offsets: Vec<u64>,
    ) -> Option<Self> {
        Self::open_with_band_bytes(
            fd,
            block_size,
            chunk_blocks,
            chunk_count,
            chunk_data_offsets,
            COW_BAND_BYTES,
        )
    }

    pub fn open_with_band_bytes(
        fd: RawFd,
        block_size: u32,
        chunk_blocks: u32,
        chunk_count: u32,
        chunk_data_offsets: Vec<u64>,
        band_bytes: u64,
    ) -> Option<Self> {
        if block_size == 0
            || chunk_blocks == 0
            || chunk_count == 0
            || chunk_data_offsets.len() != chunk_count as usize
            || band_bytes < u64::from(block_size)
        {
            return None;
        }
        let band_blocks_u64 = band_bytes / u64::from(block_size);
        if band_blocks_u64 == 0 || band_blocks_u64 > u16::MAX as u64 {
            return None;
        }
        let band_blocks = band_blocks_u64 as u32;
        let bands_per_chunk = (chunk_blocks as usize).div_ceil(band_blocks as usize);
        if bands_per_chunk < 2 {
            // Need at least 2 bands per chunk so an overwrite can relocate into
            // a distinct band.
            return None;
        }
        let total_bands = bands_per_chunk.checked_mul(chunk_count as usize)?;
        let first_data = *chunk_data_offsets.first()?;
        let scan = scan_shared_extents_bounded(fd, first_data, COW_OPEN_FIEMAP_MAX_EXTENTS);

        let mut share_state = vec![BandShareState::Private as u8; total_bands];
        let mut has_potential_shared = false;

        if scan.supported {
            for chunk in 0..(chunk_count as usize) {
                let data_begin = chunk_data_offsets[chunk];
                let chunk_data_end =
                    data_begin.saturating_add(u64::from(chunk_blocks) * u64::from(block_size));
                // Mark bands overlapping coalesced shared extents.
                for &(ext_start, ext_end) in &scan.shared_ranges {
                    if ext_end <= data_begin {
                        continue;
                    }
                    if ext_start >= chunk_data_end {
                        break;
                    }
                    let ov_start = ext_start.max(data_begin) - data_begin;
                    let ov_end = ext_end.min(chunk_data_end) - data_begin;
                    if ov_end <= ov_start {
                        continue;
                    }
                    let first_b = (ov_start / band_bytes) as usize;
                    let last_b = ((ov_end - 1) / band_bytes) as usize;
                    for b in first_b..=last_b.min(bands_per_chunk - 1) {
                        share_state[chunk * bands_per_chunk + b] = BandShareState::Shared as u8;
                        has_potential_shared = true;
                    }
                }
                // If the bounded scan stopped early (legacy fragmented file),
                // mark unscanned tail bands as `UnknownUnprobed` for lazy
                // per-band probing.
                if !scan.complete && scan.scanned_until < chunk_data_end {
                    let tail_rel = scan.scanned_until.saturating_sub(data_begin);
                    let first_unprobed = (tail_rel / band_bytes) as usize;
                    for b in first_unprobed..bands_per_chunk {
                        let idx = chunk * bands_per_chunk + b;
                        if share_state[idx] == BandShareState::Private as u8 {
                            share_state[idx] = BandShareState::UnknownUnprobed as u8;
                            has_potential_shared = true;
                        }
                    }
                }
            }
        }

        Some(Self {
            block_size,
            chunk_blocks,
            chunk_count,
            band_blocks,
            bands_per_chunk,
            chunk_data_offsets,
            share_state,
            live_count: vec![0u16; total_bands],
            live_initialized: false,
            gc_in_progress: vec![false; total_bands],
            in_zero_queue: vec![false; total_bands],
            zero_queue: VecDeque::new(),
            cached_victims: VecDeque::new(),
            has_potential_shared,
            chunk_breaker_active: vec![false; chunk_count as usize],
            fiemap_supported: scan.supported,
        })
    }

    #[inline]
    pub fn total_bands(&self) -> usize {
        self.share_state.len()
    }

    #[inline]
    pub fn has_potential_shared(&self) -> bool {
        self.has_potential_shared
    }

    #[inline]
    pub fn live_initialized(&self) -> bool {
        self.live_initialized
    }

    #[inline]
    pub fn band_index(&self, chunk: usize, blk: u32) -> usize {
        debug_assert!(blk >= 1 && blk <= self.chunk_blocks);
        chunk * self.bands_per_chunk + ((blk - 1) / self.band_blocks) as usize
    }

    #[inline]
    pub fn split_band(&self, band_idx: usize) -> (usize, usize) {
        (
            band_idx / self.bands_per_chunk,
            band_idx % self.bands_per_chunk,
        )
    }

    /// 1-based inclusive physical block range `(start_blk, end_blk)` of a band.
    #[inline]
    pub fn band_block_range(&self, band_idx: usize) -> (usize, u32, u32) {
        let (chunk, b) = self.split_band(band_idx);
        let start_blk = (b as u32) * self.band_blocks + 1;
        let end_blk = (start_blk + self.band_blocks - 1).min(self.chunk_blocks);
        (chunk, start_blk, end_blk)
    }

    /// Exact `(file_offset, byte_len)` of a band inside the local file.
    #[inline]
    pub fn band_byte_range(&self, band_idx: usize) -> (u64, u64) {
        let (chunk, start_blk, end_blk) = self.band_block_range(band_idx);
        let off =
            self.chunk_data_offsets[chunk] + u64::from(start_blk - 1) * u64::from(self.block_size);
        let len = u64::from(end_blk - start_blk + 1) * u64::from(self.block_size);
        (off, len)
    }

    #[inline]
    pub fn band_capacity_blocks(&self, band_idx: usize) -> u32 {
        let (_, start_blk, end_blk) = self.band_block_range(band_idx);
        end_blk - start_blk + 1
    }

    /// Lock-free (read-lock) share check:
    /// - `Some(false)` -> known `Private`
    /// - `Some(true)` -> known `Shared`
    /// - `None` -> `UnknownUnprobed` (caller should upgrade lock and probe)
    #[inline]
    pub fn is_block_shared_fast(&self, chunk: usize, blk: u32) -> Option<bool> {
        if !self.has_potential_shared {
            return Some(false);
        }
        let idx = self.band_index(chunk, blk);
        match BandShareState::from_u8(self.share_state[idx]) {
            BandShareState::Private => Some(false),
            BandShareState::Shared => Some(true),
            BandShareState::UnknownUnprobed => None,
        }
    }

    /// Check whether `blk` sits in a reflink-shared band, lazily probing a
    /// single 2 MiB band via `FS_IOC_FIEMAP` if it was left `UnknownUnprobed`.
    pub fn is_block_shared_or_probe(&mut self, fd: RawFd, chunk: usize, blk: u32) -> bool {
        if !self.has_potential_shared {
            return false;
        }
        let idx = self.band_index(chunk, blk);
        match BandShareState::from_u8(self.share_state[idx]) {
            BandShareState::Private => false,
            BandShareState::Shared => true,
            BandShareState::UnknownUnprobed => {
                let (off, len) = self.band_byte_range(idx);
                let ext = probe_range_extents(fd, off, len);
                if ext.has_shared {
                    self.share_state[idx] = BandShareState::Shared as u8;
                    true
                } else {
                    self.share_state[idx] = BandShareState::Private as u8;
                    self.clear_chunk_breaker(chunk);
                    self.refresh_has_potential_shared();
                    false
                }
            }
        }
    }

    /// Returns `true` when `band_idx` is eligible for fresh allocation.
    #[inline]
    pub fn is_band_allocatable(&self, band_idx: usize) -> bool {
        self.share_state[band_idx] == BandShareState::Private as u8
            && !self.gc_in_progress[band_idx]
            && !self.in_zero_queue[band_idx]
    }

    /// Returns `true` when `blk` is eligible for fresh allocation (must be in a
    /// `Private` band that is neither undergoing GC nor awaiting hole punch).
    #[inline]
    pub fn is_block_allocatable(&self, chunk: usize, blk: u32) -> bool {
        let idx = self.band_index(chunk, blk);
        self.is_band_allocatable(idx)
    }

    /// Lazily probe a single `UnknownUnprobed` band via `FS_IOC_FIEMAP`.
    fn probe_band_if_unknown(&mut self, fd: RawFd, band_idx: usize) {
        if self.share_state[band_idx] != BandShareState::UnknownUnprobed as u8 {
            return;
        }
        let (off, len) = self.band_byte_range(band_idx);
        let ext = probe_range_extents(fd, off, len);
        if ext.has_shared {
            self.share_state[band_idx] = BandShareState::Shared as u8;
        } else {
            self.share_state[band_idx] = BandShareState::Private as u8;
            let chunk = self.split_band(band_idx).0;
            self.clear_chunk_breaker(chunk);
            self.refresh_has_potential_shared();
        }
    }

    /// Return the next allocatable 0-based bit sub-range `[sub_start, sub_end)`
    /// within `[start_bit, limit_bit)` for `chunk`, lazily probing any
    /// `UnknownUnprobed` bands encountered along the way.
    pub fn next_allocatable_bit_range_mut(
        &mut self,
        fd: RawFd,
        chunk: usize,
        start_bit: u32,
        limit_bit: u32,
    ) -> Option<(u32, u32)> {
        if start_bit >= limit_bit {
            return None;
        }
        let base_band = chunk * self.bands_per_chunk;
        let mut scan = start_bit;
        while scan < limit_bit {
            let b_in_chunk = (scan / self.band_blocks) as usize;
            if b_in_chunk >= self.bands_per_chunk {
                return None;
            }
            let band_idx = base_band + b_in_chunk;
            self.probe_band_if_unknown(fd, band_idx);
            let band_end =
                ((b_in_chunk as u32 + 1).saturating_mul(self.band_blocks)).min(limit_bit);
            if self.is_band_allocatable(band_idx) {
                let sub_start = scan;
                let mut sub_end = band_end;
                while sub_end < limit_bit {
                    let next_b = (sub_end / self.band_blocks) as usize;
                    if next_b >= self.bands_per_chunk {
                        break;
                    }
                    let next_idx = base_band + next_b;
                    self.probe_band_if_unknown(fd, next_idx);
                    if !self.is_band_allocatable(next_idx) {
                        break;
                    }
                    sub_end = ((next_b as u32 + 1).saturating_mul(self.band_blocks)).min(limit_bit);
                }
                return Some((sub_start, sub_end));
            }
            scan = band_end;
        }
        None
    }

    #[inline]
    pub fn pop_cached_victim(
        &mut self,
        chunk_filter: Option<usize>,
    ) -> Option<(usize, Vec<(u64, u32)>)> {
        loop {
            let entry = if let Some(target_chunk) = chunk_filter {
                let pos = self
                    .cached_victims
                    .iter()
                    .position(|&(band_idx, _)| self.split_band(band_idx).0 == target_chunk)?;
                self.cached_victims.remove(pos)?
            } else {
                self.cached_victims.pop_front()?
            };
            let idx = entry.0;
            if self.share_state[idx] == BandShareState::Shared as u8
                && !self.gc_in_progress[idx]
                && !self.in_zero_queue[idx]
                && self.live_count[idx] > 0
            {
                return Some(entry);
            }
        }
    }

    #[inline]
    pub fn push_cached_victim(&mut self, band_idx: usize, pages: Vec<(u64, u32)>) {
        self.cached_victims.push_back((band_idx, pages));
    }

    #[inline]
    pub fn clear_cached_victims(&mut self) {
        self.cached_victims.clear();
    }

    #[inline]
    pub fn low_free_watermark(&self) -> usize {
        (self.bands_per_chunk / 4).clamp(1, COW_GC_LOW_FREE_BANDS)
    }

    #[inline]
    pub fn high_free_watermark(&self) -> usize {
        (self.bands_per_chunk / 2).clamp(self.low_free_watermark(), COW_GC_HIGH_FREE_BANDS)
    }

    /// True if background GC should wake up (either dead bands await
    /// `punch_hole` or free private bands dropped below low watermark while
    /// eligible shared victims exist).
    pub fn needs_bg_gc(&self, chunk_filter: Option<usize>) -> bool {
        self.needs_bg_gc_below(chunk_filter, self.low_free_watermark())
    }

    /// Hysteresis continuation check: once background GC is awake, keep
    /// reclaiming until free private bands reach `high_free_watermark()`.
    pub fn needs_bg_gc_to_high(&self, chunk_filter: Option<usize>) -> bool {
        self.needs_bg_gc_below(chunk_filter, self.high_free_watermark())
    }

    fn needs_bg_gc_below(&self, chunk_filter: Option<usize>, target_free: usize) -> bool {
        if !self.zero_queue.is_empty() {
            return true;
        }
        if !self.has_potential_shared || !self.live_initialized {
            return false;
        }
        let chunks = match chunk_filter {
            Some(c) => c..c + 1,
            None => 0..(self.chunk_count as usize),
        };
        for c in chunks {
            if self.is_chunk_breaker_active(c) {
                continue;
            }
            if self.free_private_bands_in_chunk(c) < target_free
                && !self
                    .pick_gc_victims(Some(c), COW_GC_MAX_OCCUPANCY_PCT, 1)
                    .is_empty()
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn is_chunk_breaker_active(&self, chunk: usize) -> bool {
        self.chunk_breaker_active
            .get(chunk)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn set_chunk_breaker_active(&mut self, chunk: usize) {
        if let Some(slot) = self.chunk_breaker_active.get_mut(chunk) {
            *slot = true;
        }
    }

    #[inline]
    pub fn clear_chunk_breaker(&mut self, chunk: usize) {
        if let Some(slot) = self.chunk_breaker_active.get_mut(chunk) {
            *slot = false;
        }
    }

    #[inline]
    pub fn band_share_state(&self, band_idx: usize) -> BandShareState {
        BandShareState::from_u8(self.share_state[band_idx])
    }

    #[inline]
    pub fn band_live(&self, band_idx: usize) -> u16 {
        self.live_count[band_idx]
    }

    #[inline]
    pub fn zero_queue_len(&self) -> usize {
        self.zero_queue.len()
    }

    /// Populate `live_count` from a complete `local_map` scan (called lazily on
    /// first shared overwrite or GC check). Any `Shared` band that already has
    /// `live == 0` is queued for zero-migration reclaim.
    pub fn finish_live_init(&mut self, counts: Vec<u16>) {
        debug_assert_eq!(counts.len(), self.live_count.len());
        self.live_count = counts;
        self.live_initialized = true;
        self.chunk_breaker_active.fill(false);
        for band_idx in 0..self.live_count.len() {
            if self.live_count[band_idx] == 0
                && self.share_state[band_idx] == BandShareState::Shared as u8
                && !self.gc_in_progress[band_idx]
                && !self.in_zero_queue[band_idx]
            {
                self.in_zero_queue[band_idx] = true;
                self.zero_queue.push_back(band_idx);
            }
        }
    }

    #[inline]
    pub fn on_block_linked(&mut self, chunk: usize, blk: u32) {
        if !self.live_initialized || blk == 0 || blk > self.chunk_blocks {
            return;
        }
        let idx = self.band_index(chunk, blk);
        self.live_count[idx] = self.live_count[idx].saturating_add(1);
    }

    /// Record that a `local_map` entry stopped pointing to `old_blk`.
    /// Returns `true` if the band just became empty (`live == 0`) and was
    /// enqueued for zero-migration 2 MiB `punch_hole` reclaim.
    #[inline]
    pub fn on_block_unlinked(&mut self, chunk: usize, old_blk: u32) -> bool {
        if !self.live_initialized || old_blk == 0 || old_blk > self.chunk_blocks {
            return false;
        }
        let idx = self.band_index(chunk, old_blk);
        self.live_count[idx] = self.live_count[idx].saturating_sub(1);
        if self.is_chunk_breaker_active(chunk) {
            if self.share_state[idx] == BandShareState::Private as u8 {
                self.clear_chunk_breaker(chunk);
            } else {
                let cap = self.band_capacity_blocks(idx);
                let max_live =
                    ((u64::from(cap) * u64::from(COW_GC_MAX_OCCUPANCY_PCT)) / 100) as u16;
                if self.live_count[idx] <= max_live {
                    self.clear_chunk_breaker(chunk);
                }
            }
        }
        if self.live_count[idx] == 0
            && self.share_state[idx] == BandShareState::Shared as u8
            && !self.gc_in_progress[idx]
            && !self.in_zero_queue[idx]
        {
            self.in_zero_queue[idx] = true;
            self.zero_queue.push_back(idx);
            return true;
        }
        false
    }

    /// Drain up to `max` dead (`live == 0`) bands ready for batched `fdatasync`
    /// + `punch_hole`. Marks them `gc_in_progress` until `on_band_reclaimed` or
    /// `cancel_band_gc` finishes.
    pub fn take_zero_bands(&mut self, max: usize) -> Vec<usize> {
        let mut out = Vec::new();
        while out.len() < max {
            let Some(idx) = self.zero_queue.pop_front() else {
                break;
            };
            self.in_zero_queue[idx] = false;
            if self.live_count[idx] == 0 && !self.gc_in_progress[idx] {
                self.gc_in_progress[idx] = true;
                out.push(idx);
            }
        }
        out
    }

    /// Mark a band as `Private` after lossless in-place
    /// `fallocate(FALLOC_FL_UNSHARE_RANGE)` (used to bootstrap GC when zero
    /// private bands exist on a fragmented/legacy clone). Preserves existing
    /// `live_count[band_idx]`.
    pub fn on_band_unshared(&mut self, band_idx: usize) {
        self.share_state[band_idx] = BandShareState::Private as u8;
        self.gc_in_progress[band_idx] = false;
        self.in_zero_queue[band_idx] = false;
        self.cached_victims.retain(|&(b, _)| b != band_idx);
        let chunk = self.split_band(band_idx).0;
        self.clear_chunk_breaker(chunk);
        self.refresh_has_potential_shared();
    }

    /// Count total free allocatable blocks across all `Private` bands in `chunk`.
    pub fn free_private_blocks_in_chunk(&self, chunk: usize) -> usize {
        if !self.live_initialized {
            return (self.chunk_blocks as usize) / 2;
        }
        let base = chunk * self.bands_per_chunk;
        (0..self.bands_per_chunk)
            .filter_map(|b| {
                let idx = base + b;
                if self.is_band_allocatable(idx) {
                    let cap = self.band_capacity_blocks(idx);
                    Some(cap.saturating_sub(u32::from(self.live_count[idx])) as usize)
                } else {
                    None
                }
            })
            .sum()
    }

    /// Peek the chunk and surviving-page count of the next still-eligible
    /// cached victim (if any).
    #[inline]
    pub fn peek_cached_victim_info(&self, chunk_filter: Option<usize>) -> Option<(usize, usize)> {
        let entry = self.cached_victims.iter().find(|&&(band_idx, _)| {
            chunk_filter.is_none_or(|c| self.split_band(band_idx).0 == c)
                && self.share_state[band_idx] == BandShareState::Shared as u8
                && !self.gc_in_progress[band_idx]
                && !self.in_zero_queue[band_idx]
                && self.live_count[band_idx] > 0
        })?;
        Some((self.split_band(entry.0).0, entry.1.len()))
    }

    /// Mark a band reclaimed after `fdatasync` + `punch_hole(2 MiB)` +
    /// `alloc_bitmap` clear have succeeded.
    pub fn on_band_reclaimed(&mut self, band_idx: usize) {
        self.share_state[band_idx] = BandShareState::Private as u8;
        self.gc_in_progress[band_idx] = false;
        self.in_zero_queue[band_idx] = false;
        self.live_count[band_idx] = 0;
        let chunk = self.split_band(band_idx).0;
        self.clear_chunk_breaker(chunk);
        self.refresh_has_potential_shared();
    }

    /// Abort GC ownership on a band without marking it reclaimed (e.g. error or
    /// shutdown cancellation).
    pub fn cancel_band_gc(&mut self, band_idx: usize) {
        self.gc_in_progress[band_idx] = false;
        let chunk = self.split_band(band_idx).0;
        self.clear_chunk_breaker(chunk);
        if self.live_initialized
            && self.live_count[band_idx] == 0
            && self.share_state[band_idx] == BandShareState::Shared as u8
            && !self.in_zero_queue[band_idx]
        {
            self.in_zero_queue[band_idx] = true;
            self.zero_queue.push_back(band_idx);
        }
    }

    /// Mark a band as undergoing GC migration.
    pub fn begin_band_gc(&mut self, band_idx: usize) -> bool {
        if self.gc_in_progress[band_idx] {
            return false;
        }
        self.gc_in_progress[band_idx] = true;
        true
    }

    /// Count how many `Private` bands in `chunk` have `live_count == 0` and are
    /// ready for sequential allocation (when `live_initialized`).
    pub fn free_private_bands_in_chunk(&self, chunk: usize) -> usize {
        if !self.live_initialized {
            return self.bands_per_chunk;
        }
        let base = chunk * self.bands_per_chunk;
        (0..self.bands_per_chunk)
            .filter(|&b| {
                let idx = base + b;
                self.share_state[idx] == BandShareState::Private as u8
                    && self.live_count[idx] == 0
                    && !self.gc_in_progress[idx]
                    && !self.in_zero_queue[idx]
            })
            .count()
    }

    /// Select up to `limit` lowest-occupancy `Shared` bands (with
    /// `0 < live <= capacity * max_occupancy_pct / 100`) eligible for GC
    /// migration. Excludes bands already in GC or in `zero_queue`.
    pub fn pick_gc_victims(
        &self,
        chunk_filter: Option<usize>,
        max_occupancy_pct: u32,
        limit: usize,
    ) -> Vec<usize> {
        if !self.live_initialized || limit == 0 {
            return Vec::new();
        }
        let (start_b, end_b) = match chunk_filter {
            Some(c) => (c * self.bands_per_chunk, (c + 1) * self.bands_per_chunk),
            None => (0, self.total_bands()),
        };
        let mut cands: Vec<(u16, usize)> = Vec::new();
        for idx in start_b..end_b {
            if self.share_state[idx] != BandShareState::Shared as u8
                || self.gc_in_progress[idx]
                || self.in_zero_queue[idx]
            {
                continue;
            }
            let live = self.live_count[idx];
            if live == 0 {
                continue;
            }
            let cap = self.band_capacity_blocks(idx);
            let max_live = ((u64::from(cap) * u64::from(max_occupancy_pct)) / 100) as u16;
            if live <= max_live {
                cands.push((live, idx));
            }
        }
        cands.sort_unstable_by_key(|&(live, idx)| (live, idx));
        cands.truncate(limit);
        cands.into_iter().map(|(_, idx)| idx).collect()
    }

    /// Expand tracker metadata when the volume grows via online/offline resize.
    pub fn on_resize(&mut self, new_chunk_count: u32, new_chunk_data_offsets: Vec<u64>) {
        if new_chunk_count <= self.chunk_count {
            return;
        }
        let new_total = self.bands_per_chunk * (new_chunk_count as usize);
        self.chunk_count = new_chunk_count;
        self.chunk_data_offsets = new_chunk_data_offsets;
        self.share_state
            .resize(new_total, BandShareState::Private as u8);
        self.live_count.resize(new_total, 0);
        self.gc_in_progress.resize(new_total, false);
        self.in_zero_queue.resize(new_total, false);
        self.chunk_breaker_active
            .resize(new_chunk_count as usize, false);
    }

    fn refresh_has_potential_shared(&mut self) {
        self.has_potential_shared = self
            .share_state
            .iter()
            .any(|&s| s != BandShareState::Private as u8);
    }

    /// Test/debug helper: mark a band explicitly as `Shared`.
    #[cfg(test)]
    pub fn force_mark_shared(&mut self, band_idx: usize) {
        self.share_state[band_idx] = BandShareState::Shared as u8;
        self.has_potential_shared = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io_util::{open_path, pwrite_full};
    use std::os::fd::AsRawFd;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_file(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "cubestor-cow-band-{tag}-{}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn band_geometry_live_tracking_zero_queue_and_victim_selection() {
        let path = temp_file("geom");
        let fd = open_path(
            &path,
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
            0o600,
        )
        .unwrap();
        let data_begin = 4096u64;
        // 4 bands of 16 KiB (4 x 4 KiB blocks each) = 16 blocks total.
        let mut tracker = CowBandTracker::open_with_band_bytes(
            fd.as_raw_fd(),
            4096,
            16,
            1,
            vec![data_begin],
            16 * 1024,
        )
        .expect("tracker");
        assert_eq!(tracker.bands_per_chunk, 4);
        assert_eq!(tracker.band_blocks, 4);
        assert_eq!(tracker.band_block_range(0), (0, 1, 4));
        assert_eq!(tracker.band_block_range(3), (0, 13, 16));
        assert_eq!(
            tracker.band_byte_range(1),
            (data_begin + 16 * 1024, 16 * 1024)
        );

        // Simulate bands 0, 1, 2 shared; band 3 private.
        tracker.force_mark_shared(0);
        tracker.force_mark_shared(1);
        tracker.force_mark_shared(2);
        assert_eq!(tracker.is_block_shared_fast(0, 1), Some(true));
        assert_eq!(tracker.is_block_shared_fast(0, 13), Some(false));
        assert!(!tracker.is_block_allocatable(0, 1));
        assert!(tracker.is_block_allocatable(0, 13));

        // Band 0: 4/4 live (100% > 80% -> excluded by circuit breaker!)
        // Band 1: 3/4 live (75% <= 80% -> eligible)
        // Band 2: 1/4 live (25% <= 80% -> highest priority victim)
        // Band 3: 0/4 live (private free band)
        tracker.finish_live_init(vec![4, 3, 1, 0]);
        assert_eq!(tracker.free_private_bands_in_chunk(0), 1);
        assert_eq!(
            tracker.pick_gc_victims(Some(0), COW_GC_MAX_OCCUPANCY_PCT, 4),
            vec![2, 1]
        );

        // Unlinking the last block in band 2 promotes it to zero_queue!
        assert!(tracker.on_block_unlinked(0, 9));
        assert_eq!(tracker.zero_queue_len(), 1);
        let dead = tracker.take_zero_bands(4);
        assert_eq!(dead, vec![2]);
        assert!(!tracker.is_block_allocatable(0, 9));

        // After punch_hole + bitmap clear, band 2 becomes private & allocatable!
        tracker.on_band_reclaimed(2);
        assert!(tracker.is_block_allocatable(0, 9));
        assert_eq!(tracker.free_private_bands_in_chunk(0), 2);

        // High-occupancy O(1) circuit-breaker latch + auto-invalidation.
        tracker.force_mark_shared(0);
        tracker.force_mark_shared(1);
        tracker.force_mark_shared(2);
        tracker.force_mark_shared(3);
        tracker.finish_live_init(vec![4, 4, 4, 4]);
        assert!(!tracker.is_chunk_breaker_active(0));
        tracker.set_chunk_breaker_active(0);
        assert!(tracker.is_chunk_breaker_active(0));
        assert!(!tracker.needs_bg_gc(Some(0)));

        // Unlinking 1 block in a 4-block shared band drops it to 75% (<= 80%),
        // automatically clearing the circuit-breaker latch.
        assert!(!tracker.on_block_unlinked(0, 1));
        assert!(!tracker.is_chunk_breaker_active(0));

        // Latch again and verify unshare / reclaim / cancel all clear it.
        tracker.set_chunk_breaker_active(0);
        tracker.on_band_unshared(1);
        assert!(!tracker.is_chunk_breaker_active(0));

        tracker.set_chunk_breaker_active(0);
        tracker.on_band_reclaimed(2);
        assert!(!tracker.is_chunk_breaker_active(0));

        tracker.set_chunk_breaker_active(0);
        tracker.cancel_band_gc(3);
        assert!(!tracker.is_chunk_breaker_active(0));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn fiemap_detects_reflink_shared_bands_when_supported() {
        // Test on /work (XFS reflink=1) when available, else /tmp.
        let base_dir = if std::path::Path::new("/work").is_dir() {
            std::path::PathBuf::from("/work")
        } else {
            std::env::temp_dir()
        };
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let src_path = base_dir.join(format!(
            "cubestor-fiemap-src-{}-{nanos}",
            std::process::id()
        ));
        let dst_path = base_dir.join(format!(
            "cubestor-fiemap-dst-{}-{nanos}",
            std::process::id()
        ));
        let sfd = open_path(
            &src_path,
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
            0o600,
        )
        .unwrap();
        let dfd = open_path(
            &dst_path,
            libc::O_RDWR | libc::O_CREAT | libc::O_TRUNC | libc::O_CLOEXEC,
            0o600,
        )
        .unwrap();
        // Write 2 MiB at data_begin = 4096.
        let data_begin = 4096u64;
        let payload = vec![0xABu8; 2 * 1024 * 1024];
        pwrite_full(sfd.as_raw_fd(), &payload, data_begin).unwrap();
        let _ = crate::io_util::fdatasync_fd(sfd.as_raw_fd());

        // Try FICLONE; if FS supports reflink (e.g. /work XFS), verify band 0 is Shared
        // and band 1 (unwritten / appended private) is Private.
        const FICLONE: libc::c_ulong = 0x4004_9409;
        let rc = unsafe { libc::ioctl(dfd.as_raw_fd(), FICLONE as _, sfd.as_raw_fd()) };
        if rc == 0 {
            // Append 2 MiB private band 1 on dst.
            pwrite_full(dfd.as_raw_fd(), &payload, data_begin + COW_BAND_BYTES).unwrap();
            let _ = crate::io_util::fdatasync_fd(dfd.as_raw_fd());
            let tracker = CowBandTracker::open_from_fiemap(
                dfd.as_raw_fd(),
                4096,
                2048, // 8 MiB = 4 x 2 MiB bands
                1,
                vec![data_begin],
            )
            .expect("tracker");
            assert!(tracker.fiemap_supported);
            assert_eq!(tracker.is_block_shared_fast(0, 1), Some(true));
            assert_eq!(tracker.is_block_shared_fast(0, 513), Some(false));
            assert_eq!(tracker.is_block_shared_fast(0, 1025), Some(false));
        }

        let _ = std::fs::remove_file(&src_path);
        let _ = std::fs::remove_file(&dst_path);
    }
}
