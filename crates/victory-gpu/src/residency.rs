//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static SHARED_PRESSURED: AtomicBool = AtomicBool::new(false);
static SHARED_CRITICAL: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

pub(crate) fn constrained_uma() -> bool {
    crate::host::host().is_some_and(|h| h.caps().constrained_uma)
}

#[cfg(test)]
fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    next_pressure_for(was, physical, commit, false)
}

fn next_pressure_for(was: bool, physical: u64, commit: u64, constrained_uma: bool) -> bool {
    if constrained_uma {
        // 16 GB UMA hosts (e.g. Intel Iris Xe) routinely hold 11-13 GiB committed
        // across Windows + title + shared GPU allocations. Using the 32 GB desktop
        // 3-5 GiB / 4-6 GiB thresholds keeps pressure stuck permanently true and
        // starves streaming, while letting free RAM drop below 2 GiB risks OOM.
        if was {
            physical < 3 * GIB || commit < 3584 * MIB
        } else {
            physical <= 2 * GIB || commit <= 2560 * MIB
        }
    } else if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Selects the effective WDDM GPU memory `(budget, used)` pair to monitor for
/// shared/UMA pressure. On discrete GPUs, `NON_LOCAL` (`shared_*`) tracks host
/// RAM backing GPU allocations. On UMA adapters (e.g. Intel Iris Xe), DXGI
/// reports `shared_budget == 0` and places the entire WDDM shared GPU memory
/// budget inside `LOCAL` (`local_*`).
fn effective_gpu_shared_usage(local_budget: u64, local_used: u64, shared_budget: u64, shared_used: u64) -> (u64, u64) {
    if shared_budget == 0 && local_budget > 0 {
        (local_budget, local_used)
    } else {
        (shared_budget, shared_used)
    }
}

fn clamp_budget(budget: u64, max_gpu_memory_bytes: Option<u64>) -> u64 {
    match max_gpu_memory_bytes {
        Some(cap) if cap > 0 => {
            if budget == 0 {
                cap
            } else {
                budget.min(cap)
            }
        }
        _ => budget,
    }
}

#[cfg(test)]
fn next_shared_pressure(was_pressured: bool, was_critical: bool, shared_budget: u64, shared_used: u64) -> (bool, bool) {
    next_shared_pressure_for(was_pressured, was_critical, shared_budget, shared_used, false)
}

fn next_shared_pressure_for(
    was_pressured: bool,
    was_critical: bool,
    budget: u64,
    used: u64,
    constrained_uma: bool,
) -> (bool, bool) {
    if budget == 0 {
        return (false, false);
    }
    let pct = (u128::from(used) * 100 / u128::from(budget)) as u64;
    let (crit_hold, crit_enter, soft_hold, soft_enter) = if constrained_uma {
        (78, 85, 68, 75)
    } else {
        (82, 88, 72, 80)
    };
    let critical = if was_critical { pct >= crit_hold } else { pct >= crit_enter };
    let pressured = critical || if was_pressured { pct >= soft_hold } else { pct >= soft_enter };
    (pressured, critical)
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let uma_16gb = constrained_uma();
    let max_gpu_cap = crate::host::host().and_then(|h| h.caps().max_gpu_memory_bytes);
    if let Some([local_budget, local_used, shared_budget, shared_used]) = crate::host::host().and_then(|h| h.video_memory()) {
        let (raw_budget, eff_used) = effective_gpu_shared_usage(local_budget, local_used, shared_budget, shared_used);
        let eff_budget = clamp_budget(raw_budget, max_gpu_cap);
        let was_sp = SHARED_PRESSURED.load(Ordering::Relaxed);
        let was_sc = SHARED_CRITICAL.load(Ordering::Relaxed);
        let (sp, sc) = next_shared_pressure_for(was_sp, was_sc, eff_budget, eff_used, uma_16gb);
        SHARED_PRESSURED.store(sp, Ordering::Relaxed);
        SHARED_CRITICAL.store(sc, Ordering::Relaxed);
        if sc && !was_sc {
            tracing::warn!(
                used_mb = eff_used >> 20,
                budget_mb = eff_budget >> 20,
                uma_local_fallback = (shared_budget == 0 && local_budget > 0),
                "WDDM GPU memory critical: trimming pools and flushing retired buffers"
            );
        }
    }
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = PRESSURED.load(Ordering::Relaxed);
    let pressure = next_pressure_for(was, physical, commit, uma_16gb);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                constrained_uma = uma_16gb,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
        || SHARED_PRESSURED.load(Ordering::Relaxed)
        || SHARED_CRITICAL.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB), WDDM shared GPU
/// memory is >= 85% of budget, or an allocation just failed with `E_OUTOFMEMORY`,
/// requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
        || SHARED_CRITICAL.load(Ordering::Relaxed)
        || sample_commit(now) < 1536 * MIB
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn constrained_uma_uses_16gb_hysteresis_and_local_budget_fallback() {
        // 16 GB UMA should stay unpressured at 3 GiB free RAM / 3.5 GiB commit.
        assert!(!next_pressure_for(false, 3 * GIB, 3584 * MIB, true));
        // Enters pressure at <= 2 GiB free RAM or <= 2.5 GiB commit.
        assert!(next_pressure_for(false, 2 * GIB, 5 * GIB, true));
        assert!(next_pressure_for(false, 4 * GIB, 2560 * MIB, true));
        // Must recover above 3 GiB RAM and 3.5 GiB commit.
        assert!(next_pressure_for(true, 2560 * MIB, 4 * GIB, true));
        assert!(!next_pressure_for(true, 3 * GIB, 3584 * MIB, true));

        // On Iris Xe UMA, DXGI reports shared_budget = 0 and puts the ~8 GiB budget in local.
        let (budget, used) = effective_gpu_shared_usage(8 * GIB, 6 * GIB, 0, 0);
        assert_eq!((budget, used), (8 * GIB, 6 * GIB));
        // 75% on constrained UMA enters soft pressure; 85% enters critical.
        assert_eq!(next_shared_pressure_for(false, false, budget, used, true), (true, false));
        assert_eq!(next_shared_pressure_for(false, false, 8 * GIB, 7 * GIB, true), (true, true));
        // Discrete GPU still uses NON_LOCAL when shared_budget > 0.
        assert_eq!(effective_gpu_shared_usage(12 * GIB, 11 * GIB, 16 * GIB, 4 * GIB), (16 * GIB, 4 * GIB));
        assert_eq!(next_shared_pressure(false, false, 16 * GIB, 4 * GIB), (false, false));

        // VICTORY_MAX_GPU_MEMORY_MB clamps the effective budget down for earlier trimming.
        let capped = clamp_budget(8 * GIB, Some(4 * GIB));
        assert_eq!(capped, 4 * GIB);
        assert_eq!(next_shared_pressure_for(false, false, capped, 3584 * MIB, true), (true, true));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
