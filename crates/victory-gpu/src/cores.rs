//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
}

/// Detected hybrid CPU topology from Windows processor sets (group 0).
/// Kept pure so scheduling heuristics can be exhaustively unit-tested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CpuTopology {
    pub(crate) total_logical: usize,
    pub(crate) fast_sets: Vec<u32>,
    pub(crate) slow_sets: Vec<u32>,
}

impl CpuTopology {
    pub(crate) fn from_sets(sets: &[(u32, u8)]) -> Self {
        let fast_sets = fast_of(sets);
        let slow_sets = if fast_sets.is_empty() {
            Vec::new()
        } else {
            let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
            sets.iter().filter(|c| c.1 < best).map(|c| c.0).collect()
        };
        Self { total_logical: sets.len(), fast_sets, slow_sets }
    }

    /// True on hybrid processors with both P-cores and E-cores.
    pub(crate) fn is_hybrid(&self) -> bool {
        !self.fast_sets.is_empty() && !self.slow_sets.is_empty()
    }

    /// True on thin-and-light hybrid CPUs with <= 4 fast logical threads
    /// (e.g. Intel Core i5-1335U: 2 P-cores / 4 threads + 8 E-cores / 8 threads).
    /// Desktop hybrids (6-8 P-cores / 12-16 threads) return `false` and keep
    /// the original desktop pinning policy unchanged.
    pub(crate) fn narrow_p_cores(&self) -> bool {
        self.is_hybrid() && self.fast_sets.len() <= 4
    }

    /// Default `VICTORY_FAST_CORES` stage: on 2P+8E CPUs, reserve P-cores for
    /// stage-1 frame-critical threads (`victory-submit`, `victory-relay`) and
    /// leave room for the game's own render/main threads.
    pub(crate) fn recommended_fast_stage(&self) -> u32 {
        if self.narrow_p_cores() { 1 } else { 2 }
    }

    /// Recommended worker count for `VICTORY_THIN=1` command-list translation.
    pub(crate) fn recommended_thin_threads(&self) -> usize {
        if self.narrow_p_cores() {
            self.slow_sets.len().clamp(2, 4)
        } else {
            8
        }
    }

    /// Recommended worker count for `VICTORY_UPLOAD_AHEAD=1` async texture copy.
    pub(crate) fn recommended_ahead_workers(&self) -> usize {
        if self.narrow_p_cores() { 2 } else { 4 }
    }

    /// Recommended `(max_workers, gameplay_active_budget)` for PSO compilation.
    /// On 2P+8E laptops (15W shared package), burst up to 6 E-core workers
    /// during loading screens, then throttle to 2 active workers during gameplay
    /// so Intel IGC compilation does not starve the iGPU power/LLC budget.
    pub(crate) fn recommended_pipeline_workers(&self, limited_ram: bool) -> (usize, usize) {
        if self.narrow_p_cores() {
            let max_w = self.slow_sets.len().clamp(2, 6);
            (max_w, 2.min(max_w))
        } else {
            let procs = self.total_logical.max(2);
            let max_w = if limited_ram {
                (procs * 3 / 4).clamp(2, 8)
            } else {
                (procs * 2 / 3).clamp(2, 16)
            };
            (max_w, max_w)
        }
    }
}

/// Cached hybrid CPU topology queried once from Windows CPU Sets.
pub(crate) fn topology() -> &'static CpuTopology {
    static TOPO: std::sync::OnceLock<CpuTopology> = std::sync::OnceLock::new();
    TOPO.get_or_init(|| {
        let sets = cpu_sets();
        let topo = CpuTopology::from_sets(&sets);
        if topo.is_hybrid() {
            tracing::info!(
                total = topo.total_logical,
                p_threads = topo.fast_sets.len(),
                e_threads = topo.slow_sets.len(),
                narrow_p_cores = topo.narrow_p_cores(),
                "hybrid CPU topology detected"
            );
        }
        topo
    })
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one (default on narrow 2P+8E CPUs like i5-1335U); 2 (the default on
/// desktop): the threads they share their work with too; 3: those that work
/// beside the rest as well.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| {
        std::env::var("VICTORY_FAST_CORES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| topology().recommended_fast_stage())
    })
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// Steers a background worker thread (PSO compilation, async texture staging,
/// list workers on narrow-P-core CPUs) onto efficiency (E) cores so it never
/// preempts the game's render/main threads or `victory-submit` on the P-cores.
/// Disable with `VICTORY_E_CORES=0`.
pub(crate) fn keep_on_efficiency_cores(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("VICTORY_E_CORES").is_none_or(|v| v != "0")) {
        return;
    }
    let topo = topology();
    if topo.slow_sets.is_empty() {
        return;
    }
    // SAFETY: our own thread and a valid list of Windows CPU Set IDs.
    let ok = unsafe {
        SetThreadSelectedCpuSets(GetCurrentThread(), topo.slow_sets.as_ptr(), topo.slow_sets.len() as u32)
    };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "could not steer background thread to efficiency cores");
    } else {
        tracing::debug!(
            what,
            e_threads = topo.slow_sets.len(),
            of = topo.total_logical,
            "background thread steered to efficiency cores (VICTORY_E_CORES=0: off)"
        );
    }
}

/// Enables or disables Windows EcoQoS (`THREAD_POWER_THROTTLING_EXECUTION_SPEED`)
/// on the calling thread so background compilation does not steal the shared
/// 15W CPU+iGPU thermal/power budget during active gameplay.
/// Disable with `VICTORY_ECO_QOS=0`.
pub(crate) fn set_eco_qos(enable: bool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
        THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
    };
    static ALLOWED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if enable && !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_ECO_QOS").is_none_or(|v| v != "0")) {
        return;
    }
    let state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: if enable { THREAD_POWER_THROTTLING_EXECUTION_SPEED } else { 0 },
    };
    // SAFETY: plain current-thread power throttling hint; `state` outlives the call.
    unsafe {
        let _ = SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        );
    }
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() < from {
        return;
    }
    let topo = topology();
    let fast = &topo.fast_sets;
    let of = topo.total_logical;
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; VIctory-NVIDIA 80c70b71, PR #22).
fn helpers_raised() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELPER_PRIORITY").is_none_or(|v| v != "0"))
}

/// A helper's priority ([`helpers_raised`]).
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn topology_distinguishes_i5_1335u_from_desktop_hybrid_and_homogeneous() {
        // Intel Core i5-1335U: 2 P-cores (4 logical, class 1) + 8 E-cores (8 logical, class 0).
        let mut i5 = Vec::new();
        for id in 0..4u32 {
            i5.push((256 + id, 1));
        }
        for id in 4..12u32 {
            i5.push((256 + id, 0));
        }
        let topo = CpuTopology::from_sets(&i5);
        assert!(topo.is_hybrid());
        assert!(topo.narrow_p_cores());
        assert_eq!(topo.fast_sets.len(), 4);
        assert_eq!(topo.slow_sets.len(), 8);
        assert_eq!(topo.recommended_fast_stage(), 1);
        assert_eq!(topo.recommended_thin_threads(), 4);
        assert_eq!(topo.recommended_ahead_workers(), 2);
        assert_eq!(topo.recommended_pipeline_workers(true), (6, 2));

        // Desktop i7/i9 hybrid: 8 P-cores (16 logical) + 8 E-cores (8 logical).
        let mut desktop = Vec::new();
        for id in 0..16u32 {
            desktop.push((256 + id, 1));
        }
        for id in 16..24u32 {
            desktop.push((256 + id, 0));
        }
        let d_topo = CpuTopology::from_sets(&desktop);
        assert!(d_topo.is_hybrid());
        assert!(!d_topo.narrow_p_cores());
        assert_eq!(d_topo.recommended_fast_stage(), 2);
        assert_eq!(d_topo.recommended_thin_threads(), 8);
        assert_eq!(d_topo.recommended_ahead_workers(), 4);
        assert_eq!(d_topo.recommended_pipeline_workers(false), (16, 16));

        // Homogeneous 8-core CPU (e.g. Ryzen 7 / Xbox).
        let homo: Vec<(u32, u8)> = (0..16u32).map(|id| (256 + id, 0)).collect();
        let h_topo = CpuTopology::from_sets(&homo);
        assert!(!h_topo.is_hybrid());
        assert!(!h_topo.narrow_p_cores());
        assert_eq!(h_topo.recommended_fast_stage(), 2);
    }
}
