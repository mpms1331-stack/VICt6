//! Release-capable GPU diagnostics for `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`)
//! and execution stage tracking.
//!
//! XSEmu builds Victory in `--release` mode without `--features diagnostics`.
//! This module ensures that when a GPU failure or device removal occurs on
//! integrated hardware (e.g. Intel Iris Xe), Victory always captures:
//! - The exact decoded `GetDeviceRemovedReason()` HRESULT and likely cause
//! - The active execution stage (device creation, shader compile, pipeline build,
//!   memory allocation, upload, command recording, submission, first draw, present)
//! - Draw / submission / present / mesh-emulation counters
//! - Release-toggleable DRED Page Fault + Auto Breadcrumbs (`VICTORY_GPU_DIAGNOSTICS=1`
//!   or `VICTORY_D3D12_DRED=faults|light|1`) and D3D12 Debug Layer / GBV
//! - A one-shot device-lost latch preventing further commands or reset loops on a
//!   removed D3D12 device.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Coarse graphics execution stage tracked atomically with zero lock overhead
/// on the hot path so any `0x887A0005` crash pinpoints where execution failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuStage {
    Idle = 0,
    DeviceCreate = 1,
    BackendInit = 2,
    ShaderCompile = 3,
    PipelineCreate = 4,
    MemoryAlloc = 5,
    ResourceUpload = 6,
    CommandRecord = 7,
    CommandSubmit = 8,
    FirstDraw = 9,
    CutsceneOrPresent = 10,
    MeshEmul = 11,
    Readback = 12,
}

impl GpuStage {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::DeviceCreate,
            2 => Self::BackendInit,
            3 => Self::ShaderCompile,
            4 => Self::PipelineCreate,
            5 => Self::MemoryAlloc,
            6 => Self::ResourceUpload,
            7 => Self::CommandRecord,
            8 => Self::CommandSubmit,
            9 => Self::FirstDraw,
            10 => Self::CutsceneOrPresent,
            11 => Self::MeshEmul,
            12 => Self::Readback,
            _ => Self::Idle,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::DeviceCreate => "device_creation",
            Self::BackendInit => "backend_initialization",
            Self::ShaderCompile => "shader_compilation",
            Self::PipelineCreate => "pipeline_creation",
            Self::MemoryAlloc => "memory_allocation",
            Self::ResourceUpload => "resource_upload",
            Self::CommandRecord => "command_list_recording",
            Self::CommandSubmit => "command_queue_submission",
            Self::FirstDraw => "first_draw_execution",
            Self::CutsceneOrPresent => "cutscene_or_present",
            Self::MeshEmul => "mesh_to_compute_emulation",
            Self::Readback => "gpu_readback",
        }
    }
}

/// DRED collection level active for the current session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DredMode {
    Off,
    /// Page-fault VA + existing/freed allocation tracking (negligible overhead).
    FaultsOnly,
    /// Page-fault + Auto Breadcrumbs (command history without per-op text markers).
    Light,
    /// Full Auto Breadcrumbs + markers (diagnostics builds or `VICTORY_D3D12_DRED=1`).
    Full,
}

static STAGE: AtomicU8 = AtomicU8::new(GpuStage::Idle as u8);
static DEVICE_LOST: AtomicBool = AtomicBool::new(false);
static DRAWS_RECORDED: AtomicU64 = AtomicU64::new(0);
static MESH_EMUL_DRAWS: AtomicU64 = AtomicU64::new(0);
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PIPELINES_BUILT: AtomicU64 = AtomicU64::new(0);
static AUTO_DRED_FAULTS: AtomicBool = AtomicBool::new(false);
static LAST_PIPELINE: Mutex<String> = Mutex::new(String::new());

/// Enables lightweight page-fault-only DRED automatically (e.g. on Intel Iris Xe
/// / UMA GPUs) unless `VICTORY_D3D12_DRED` or `VICTORY_GPU_DIAGNOSTICS` was
/// explicitly configured by the user.
#[allow(dead_code)]
pub(crate) fn enable_auto_faults() {
    AUTO_DRED_FAULTS.store(true, Ordering::Release);
}

/// Records the active graphics execution stage.
#[inline]
pub fn enter(stage: GpuStage) {
    STAGE.store(stage as u8, Ordering::Relaxed);
}

/// Returns the last recorded execution stage.
pub fn current_stage() -> GpuStage {
    GpuStage::from_u8(STAGE.load(Ordering::Relaxed))
}

/// Notes that a draw or dispatch was recorded; transitions into `FirstDraw` on the first one.
#[inline]
pub fn note_draw() {
    let prev = DRAWS_RECORDED.fetch_add(1, Ordering::Relaxed);
    if prev == 0 {
        enter(GpuStage::FirstDraw);
    }
}

/// Notes an emulated Mesh-to-Compute draw dispatch.
#[inline]
pub fn note_mesh_emul_draw() {
    MESH_EMUL_DRAWS.fetch_add(1, Ordering::Relaxed);
    enter(GpuStage::MeshEmul);
}

/// Notes a host command-queue submission.
#[inline]
pub fn note_submission() {
    SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
    enter(GpuStage::CommandSubmit);
}

/// Notes a frame presentation.
#[inline]
pub fn note_present() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
    enter(GpuStage::CutsceneOrPresent);
}

/// Notes a successfully constructed host pipeline.
#[inline]
pub fn note_pipeline_built(label: &str) {
    PIPELINES_BUILT.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut guard) = LAST_PIPELINE.try_lock() {
        guard.clear();
        guard.push_str(label);
    }
}

/// Returns true once the host D3D12 device has been marked removed/lost.
#[inline]
pub fn is_device_lost() -> bool {
    DEVICE_LOST.load(Ordering::Acquire)
}

/// Atomically latches device-lost state. Returns `true` ONLY on the first call,
/// preventing cascading fault storms or infinite recovery loops.
pub fn mark_device_lost() -> bool {
    !DEVICE_LOST.swap(true, Ordering::AcqRel)
}

/// Whether `VICTORY_GPU_DIAGNOSTICS` is enabled (works in both debug and release builds).
pub fn gpu_diagnostics_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_GPU_DIAGNOSTICS")
            .ok()
            .is_some_and(|v| {
                let s = v.trim();
                !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
            })
    })
}

/// Resolves the DRED mode from `VICTORY_D3D12_DRED` and `VICTORY_GPU_DIAGNOSTICS`.
/// Unlike upstream Victory, this is available in release builds (including XSEmu builds)
/// whenever explicitly requested via environment variables.
pub fn resolve_dred_mode(
    dred_env: Option<&str>,
    gpu_diag_env: Option<&str>,
    diagnostics_feature: bool,
) -> DredMode {
    if let Some(raw) = dred_env.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false") {
            return DredMode::Off;
        }
        if raw.eq_ignore_ascii_case("faults") {
            return DredMode::FaultsOnly;
        }
        if raw.eq_ignore_ascii_case("light") {
            return DredMode::Light;
        }
        return if diagnostics_feature {
            DredMode::Full
        } else {
            DredMode::Light
        };
    }
    if let Some(raw) = gpu_diag_env.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false") {
            return DredMode::Off;
        }
        if raw.eq_ignore_ascii_case("faults") {
            return DredMode::FaultsOnly;
        }
        return if diagnostics_feature && raw.eq_ignore_ascii_case("full") {
            DredMode::Full
        } else {
            DredMode::Light
        };
    }
    DredMode::Off
}

/// Resolves DRED mode with an optional automatic page-fault fallback (`auto_faults`)
/// applied only when neither `VICTORY_D3D12_DRED` nor `VICTORY_GPU_DIAGNOSTICS`
/// is explicitly set in the environment.
pub fn resolve_dred_mode_with_auto(
    dred_env: Option<&str>,
    gpu_diag_env: Option<&str>,
    diagnostics_feature: bool,
    auto_faults: bool,
) -> DredMode {
    let has_dred = dred_env.map(str::trim).is_some_and(|s| !s.is_empty());
    let has_diag = gpu_diag_env.map(str::trim).is_some_and(|s| !s.is_empty());
    if !has_dred && !has_diag {
        return if auto_faults {
            DredMode::FaultsOnly
        } else {
            DredMode::Off
        };
    }
    resolve_dred_mode(dred_env, gpu_diag_env, diagnostics_feature)
}

/// Active DRED mode for this process.
pub fn dred_mode() -> DredMode {
    static ENV_OVERRIDE: OnceLock<(Option<DredMode>, bool)> = OnceLock::new();
    let (explicit_mode, has_explicit) = *ENV_OVERRIDE.get_or_init(|| {
        let dred = std::env::var("VICTORY_D3D12_DRED").ok();
        let diag = std::env::var("VICTORY_GPU_DIAGNOSTICS").ok();
        let has_dred = dred.as_deref().map(str::trim).is_some_and(|s| !s.is_empty());
        let has_diag = diag.as_deref().map(str::trim).is_some_and(|s| !s.is_empty());
        if has_dred || has_diag {
            (
                Some(resolve_dred_mode(
                    dred.as_deref(),
                    diag.as_deref(),
                    cfg!(feature = "diagnostics"),
                )),
                true,
            )
        } else {
            (None, false)
        }
    });
    if has_explicit {
        explicit_mode.unwrap_or(DredMode::Off)
    } else if AUTO_DRED_FAULTS.load(Ordering::Acquire) {
        DredMode::FaultsOnly
    } else {
        DredMode::Off
    }
}

/// Whether the D3D12 Debug Layer was explicitly requested (`VICTORY_D3D12_DEBUG=1`
/// or `VICTORY_GPU_DIAGNOSTICS=debug`). Enabled in release builds only when asked.
pub fn debug_layer_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::switch::on("VICTORY_D3D12_DEBUG")
            || std::env::var("VICTORY_GPU_DIAGNOSTICS")
                .ok()
                .is_some_and(|v| v.trim().eq_ignore_ascii_case("debug"))
    })
}

/// Decodes a Windows/DXGI HRESULT (including `GetDeviceRemovedReason()`) into a
/// human-readable symbolic name and actionable diagnosis.
pub fn describe_hresult(hr: i32) -> (&'static str, &'static str) {
    match hr as u32 {
        0x0000_0000 => (
            "S_OK",
            "device still reports healthy; failure originated in host API, allocation, or command validation",
        ),
        0x887A_0005 => (
            "DXGI_ERROR_DEVICE_REMOVED",
            "GPU device removed (page fault, driver crash, or invalid memory access; enable VICTORY_GPU_DIAGNOSTICS=1 for DRED fault VA)",
        ),
        0x887A_0006 => (
            "DXGI_ERROR_DEVICE_HUNG",
            "GPU hung past Windows 2s TDR timeout (heavy frame/4K render targets, shader loop, or atomic contention; try lower VICTORY_DISPLAY_MODE or VICTORY_FORCE_CONVENTIONAL_RENDERER=1)",
        ),
        0x887A_0007 => (
            "DXGI_ERROR_DEVICE_RESET",
            "GPU reset due to badly formed command, descriptor/state mismatch, or invalid root binding",
        ),
        0x887A_0020 => (
            "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
            "display driver internal error (Intel Xe-LP driver fault, PSO cache mismatch, or unsupported feature usage)",
        ),
        0x887A_0001 => (
            "DXGI_ERROR_INVALID_CALL",
            "invalid DXGI/D3D12 call parameter or unsupported capability",
        ),
        0x887A_0004 => (
            "DXGI_ERROR_UNSUPPORTED",
            "requested D3D12/DXGI feature is not supported by this adapter/driver",
        ),
        0x8007_000E => (
            "E_OUTOFMEMORY",
            "exhausted shared UMA RAM or WDDM commit budget (set VICTORY_MAX_GPU_MEMORY_MB or lower VICTORY_DISPLAY_MODE)",
        ),
        0x8007_0057 => (
            "E_INVALIDARG",
            "invalid argument passed to D3D12 API",
        ),
        0x8000_4005 => (
            "E_FAIL",
            "unspecified D3D12 runtime/driver failure",
        ),
        _ => (
            "UNKNOWN_HRESULT",
            "unrecognized D3D12/DXGI error code; inspect crashes.log with VICTORY_GPU_DIAGNOSTICS=1",
        ),
    }
}

/// Human-readable name for common `D3D12_AUTO_BREADCRUMB_OP` values so release DRED
/// reports identify the failing GPU command without requiring external lookup tables.
pub fn dred_op_name(op: i32) -> &'static str {
    match op {
        0 => "SetMarker",
        1 => "BeginEvent",
        2 => "EndEvent",
        3 => "DrawInstanced",
        4 => "DrawIndexedInstanced",
        5 => "ExecuteIndirect",
        6 => "Dispatch",
        7 => "CopyBufferRegion",
        8 => "CopyTextureRegion",
        9 => "CopyResource",
        10 => "CopyTiles",
        11 => "ResolveSubresource",
        12 => "ClearRenderTargetView",
        13 => "ClearUnorderedAccessView",
        14 => "ClearDepthStencilView",
        15 => "ResourceBarrier",
        16 => "ExecuteBundle",
        17 => "Present",
        18 => "ResolveQueryData",
        19 => "BeginSubmission",
        20 => "EndSubmission",
        21 => "DecodeFrame",
        22 => "ProcessFrames",
        23 => "AtomicCopyBufferUint",
        24 => "AtomicCopyBufferUint64",
        25 => "ResolveSubresourceRegion",
        26 => "WriteBufferImmediate",
        27 => "DecodeFrame1",
        28 => "SetProtectedResourceSession",
        29 => "DecodeFrame2",
        30 => "ProcessFrames1",
        31 => "BuildRaytracingAccelerationStructure",
        32 => "EmitRaytracingAccelerationStructurePostbuildInfo",
        33 => "CopyRaytracingAccelerationStructure",
        34 => "DispatchRays",
        35 => "InitializeMetaCommand",
        36 => "ExecuteMetaCommand",
        37 => "EstimateMotion",
        38 => "ResolveMotionVectorHeap",
        39 => "SetPipelineState1",
        40 => "InitializeExtensionCommand",
        41 => "ExecuteExtensionCommand",
        42 => "DispatchMesh",
        _ => "OtherD3D12Op",
    }
}

/// Produces a compact, single-line summary of the active stage and execution counters
/// to attach to every GPU failure / `0x887A0005` report.
pub fn stage_snapshot() -> String {
    let stage = current_stage().label();
    let frame = crate::frame::current();
    let subs = SUBMISSIONS.load(Ordering::Relaxed);
    let draws = DRAWS_RECORDED.load(Ordering::Relaxed);
    let mesh_emul = MESH_EMUL_DRAWS.load(Ordering::Relaxed);
    let presents = PRESENTS.load(Ordering::Relaxed);
    let pipelines = PIPELINES_BUILT.load(Ordering::Relaxed);
    let last_pso = LAST_PIPELINE
        .try_lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    let res = crate::resolution::config().compact_label();
    if last_pso.is_empty() {
        format!(
            "stage={stage} frame={frame} submissions={subs} draws={draws} mesh_emul_draws={mesh_emul} presents={presents} pipelines={pipelines} res={res} dred={:?}",
            dred_mode()
        )
    } else {
        format!(
            "stage={stage} frame={frame} submissions={subs} draws={draws} mesh_emul_draws={mesh_emul} presents={presents} pipelines={pipelines} res={res} last_pso=\"{last_pso}\" dred={:?}",
            dred_mode()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_device_removed_and_common_hresults() {
        assert_eq!(describe_hresult(0x887A_0005u32 as i32).0, "DXGI_ERROR_DEVICE_REMOVED");
        assert_eq!(describe_hresult(0x887A_0006u32 as i32).0, "DXGI_ERROR_DEVICE_HUNG");
        assert_eq!(describe_hresult(0x887A_0007u32 as i32).0, "DXGI_ERROR_DEVICE_RESET");
        assert_eq!(describe_hresult(0x887A_0020u32 as i32).0, "DXGI_ERROR_DRIVER_INTERNAL_ERROR");
        assert_eq!(describe_hresult(0x8007_000Eu32 as i32).0, "E_OUTOFMEMORY");
        assert_eq!(describe_hresult(0).0, "S_OK");
    }

    #[test]
    fn resolves_release_dred_modes_from_env() {
        assert_eq!(resolve_dred_mode(None, None, false), DredMode::Off);
        assert_eq!(resolve_dred_mode(None, Some("1"), false), DredMode::Light);
        assert_eq!(resolve_dred_mode(None, Some("faults"), false), DredMode::FaultsOnly);
        assert_eq!(resolve_dred_mode(None, Some("full"), true), DredMode::Full);
        assert_eq!(resolve_dred_mode(Some("1"), None, false), DredMode::Light);
        assert_eq!(resolve_dred_mode(Some("1"), None, true), DredMode::Full);
        assert_eq!(resolve_dred_mode(Some("faults"), Some("1"), true), DredMode::FaultsOnly);
        assert_eq!(resolve_dred_mode(Some("0"), Some("1"), true), DredMode::Off);
        assert_eq!(
            resolve_dred_mode_with_auto(None, None, false, true),
            DredMode::FaultsOnly
        );
        assert_eq!(
            resolve_dred_mode_with_auto(Some("0"), None, false, true),
            DredMode::Off
        );
        assert_eq!(
            resolve_dred_mode_with_auto(None, Some("off"), false, true),
            DredMode::Off
        );
    }

    #[test]
    fn decodes_breadcrumb_opcodes() {
        assert_eq!(dred_op_name(4), "DrawIndexedInstanced");
        assert_eq!(dred_op_name(5), "ExecuteIndirect");
        assert_eq!(dred_op_name(6), "Dispatch");
        assert_eq!(dred_op_name(15), "ResourceBarrier");
        assert_eq!(dred_op_name(42), "DispatchMesh");
    }

    #[test]
    fn stage_round_trips() {
        for s in [
            GpuStage::Idle,
            GpuStage::DeviceCreate,
            GpuStage::BackendInit,
            GpuStage::ShaderCompile,
            GpuStage::PipelineCreate,
            GpuStage::MemoryAlloc,
            GpuStage::ResourceUpload,
            GpuStage::CommandRecord,
            GpuStage::CommandSubmit,
            GpuStage::FirstDraw,
            GpuStage::CutsceneOrPresent,
            GpuStage::MeshEmul,
            GpuStage::Readback,
        ] {
            assert_eq!(GpuStage::from_u8(s as u8), s);
            assert!(!s.label().is_empty());
        }
    }
}
