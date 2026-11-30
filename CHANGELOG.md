# Changelog

All notable changes to this fork are documented in this file.

## [0.3.0] - Intel Iris Xe Compatibility + Forced 720p Rendering (`feature/iris-xe-720p-compatibility`)

Experimental follow-up targeting **Samsung Galaxy Book 4 (Intel Core i5-1335U / Intel Iris Xe Graphics Xe-LP / 16 GB shared UMA RAM / Windows 11)** launched via **XSEmu**, enforcing **Forced 720p (`1280x720`) internal rendering** by default and hardening `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`) diagnostics and presentation scaling.

### Added
- **Forced 720p Resolution Engine (`crates/victory-gpu/src/resolution.rs`, `dxgi.rs`):**
  - Enabled **`1280x720`** internal DXGI display mode by default (`VICTORY_FORCE_720P=1`, reversible via `VICTORY_FORCE_720P=0`) so title render targets, depth buffers, viewports, and scissors allocate natively at 720p.
  - Added explicit configuration switches: `VICTORY_FORCE_720P`, `VICTORY_RENDER_WIDTH`, `VICTORY_RENDER_HEIGHT`, `VICTORY_OUTPUT_WIDTH`, `VICTORY_OUTPUT_HEIGHT`, and `VICTORY_SCALE_FILTER=linear|point`.
  - Added exact integer cross-product `compute_aspect_viewport` helper for centered letterboxing/pillarboxing.
- **Single-Plane & Two-Plane Aspect-Preserving Shader Scaling (`crates/victory-gpu/src/compose.rs`, `host.rs`):**
  - Extended `Composer` with 4 root constants (`shadow_lift`, `sharpen`, `has_overlay`, `use_point`) and dual static samplers (`s0` linear, `s1` point).
  - Routed mismatched internal-to-output single-plane presents (`overlay == None`) through `Composer` with black letterbox/pillarbox clearing instead of illegal cross-dimension `CopyResource` calls.
- **Pre-Device DXGI Adapter Probe & Auto Page-Fault DRED (`crates/victory-gpu/src/host.rs`, `diag.rs`, `caps.rs`):**
  - Enumerates all `IDXGIAdapter1` adapters prior to `D3D12CreateDevice` and logs their vendor/device IDs and VRAM/shared budgets.
  - Automatically activates lightweight `DredMode::FaultsOnly` on Intel (`0x8086`) / UMA GPUs unless explicitly disabled via `VICTORY_D3D12_DRED=0` or `VICTORY_GPU_DIAGNOSTICS=0`.
  - Attaches active `res=...` summary to `diag::stage_snapshot()` and logs full resolution policy in `GpuCaps::log_summary()`.
- **Dedicated Launcher (`Play-Iris-Xe-720p.cmd`) & Updated `Play-4GB-VRAM.cmd`:**
  - Configured native `1280x720` internal rendering -> `1920x1080` linear shader scaling without stale `VICTORY_RENDER_SCALE=0.5` double-downscaling.

---

## [0.2.0] - Intel Iris Xe Compatibility (`feature/intel-iris-xe-graphics-compatibility`)

Experimental compatibility update targeting **Intel Iris Xe Graphics (Xe-LP / Gen12.2)** on **16 GB UMA / Intel Core i5-1335U / Windows 11** launched via **XSEmu**, designed to diagnose and resolve `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`) crashes during scene/cutscene loading while preserving discrete NVIDIA/AMD/Intel Arc behavior.

### Added
- **Release-Enabled `0x887A0005` Diagnostics & Device-Loss Guard (`crates/victory-gpu/src/diag.rs`):**
  - Works in standard XSEmu `--release` builds without `--features diagnostics`.
  - Enables D3D12 DRED (Auto-Breadcrumbs + Page Fault reporting) before device creation when `VICTORY_GPU_DIAGNOSTICS=1` (or automatically on UMA GPUs lacking hardware Mesh Shaders).
  - Tracks active GPU stage, last PSO name, draw/dispatch/submission counters, and emulated mesh draw count.
  - Emits a structured `victory-gpu-diag.log` report with `GetDeviceRemovedReason()`, DRED breadcrumbs, page-fault VA/allocations, GPU capabilities, and active `VICTORY_*` switches.
  - Suppresses follow-up submissions/draws cleanly after device loss instead of cascading into undefined behavior.
- **Mesh-to-Compute Emulation Path (`crates/victory-shader/src/emit/mesh_emul.rs`, `crates/victory-shader/src/emit/lower.rs`, `crates/victory-gpu/src/mesh_emul.rs`, `crates/victory-gpu/src/pipeline/host.rs`, `crates/victory-gpu/src/draw.rs`):**
  - Automatically activates when the host GPU lacks hardware Mesh Shaders (e.g., Intel Iris Xe) or when `VICTORY_FORCE_CONVENTIONAL_RENDERER=1` / `VICTORY_MESH_EMUL=on`.
  - Lowers console SM 6.6 mesh shaders (`ms_6_6`) into standard SM 6.6 compute shaders (`cs_6_6`) writing vertices, triangle indices, and optional per-primitive attributes (`PSG1`) into lazily allocated intermediate GPU ring buffers (`SLOT_MESH_VERTS`, `SLOT_MESH_INDICES`, `SLOT_MESH_PRIMS`, `SLOT_MESH_META`).
  - Generates a synthetic DXBC-hashed SM 6.6 vertex puller (`vs_6_6`) reading `SV_VertexID` and emitting all `OSG1` attributes.
  - Re-translates paired pixel shaders (`translate_ps_for_mesh_emul`) to fetch `PSG1` per-primitive attributes via `SV_PrimitiveID` when `prim_stride > 0`.
  - Supports arbitrarily large `DispatchMesh` calls via automatic ring chunking (`plan_chunks`) and supports `ExecuteIndirect(DISPATCH_MESH)` via a GPU-side compute expander (`MESH_INDIRECT_PREP_CS`) with zero CPU readback.
  - Upgraded on-disk shader cache format to `VSH2` with `MeshEmulInfo` serialization and capability/switch cache-key isolation (`crates/victory-gpu/src/shader_cache.rs`).
- **Expanded D3D12 Capability Detection & Compatibility Switches (`crates/victory-gpu/src/caps.rs`):**
  - Queries `max_feature_level`, `highest_root_signature`, `tiled_resources_tier`, `amplification_shaders`, mesh shader tier, wave size, FP64, Int64 atomics, UMA, and Cache-Coherent UMA.
  - Added environment overrides: `VICTORY_FORCE_CONVENTIONAL_RENDERER`, `VICTORY_DISABLE_MESH_SHADERS`, `VICTORY_FORCE_SHADER_FALLBACK`, `VICTORY_UMA_OPTIMIZATION`, `VICTORY_DISABLE_GPU_ADVANCED_FEATURES`, `VICTORY_MAX_GPU_MEMORY_MB`, `VICTORY_GPU_DIAGNOSTICS`, `VICTORY_MESH_EMUL`, `VICTORY_MESH_RING_MB`, `VICTORY_AHEAD_WORKERS`.
- **Profile-Isolated PSO Library Cache (`crates/victory-gpu/src/pipeline/library.rs`):**
  - Stores host pipeline libraries per GPU/driver/compatibility profile hash (`host-pipelines-<profile_hash>.bin`), preventing stale or incompatible Intel IGC PSO blobs from crashing startup or scene loads.
- **Intel Core i5-1335U Hybrid CPU Scheduling (`crates/victory-gpu/src/list/thin.rs`, `crates/victory-gpu/src/texture/ahead.rs`):**
  - Automatically detects narrow-P-core hybrid CPUs (2 P-cores + 8 E-cores) via `cores::topology()` and steers `victory-list` (4 workers) and `uploads ahead` (2 workers) onto E-cores so P-cores remain available for the game main/render threads and submission.
- **Technical Documentation (`docs/intel-iris-xe-compatibility.md`).**

### Fixed
- **Intel Xe-LP `0x887A0005` Page-Fault & TDR Mitigations:**
  - Reverted default `VICTORY_INPLACE` on UMA from `1` to `0` (`crates/victory-gpu/src/inplace.rs`) to avoid `OpenExistingHeapFromAddress1` page faults on Intel Xe-LP drivers.
  - Added safe draw drop in `crates/victory-gpu/src/draw.rs` when `atomic64_locks_va()` is unavailable instead of executing with an unbound root UAV.
  - Lowered software 64-bit atomic spinlock bound (`max_spin`) from `1024` to `256` in `crates/victory-shader/src/emit/lower.rs` to reduce Xe-LP GPU TDR risk.
  - Defaulted display resolution to `1280x720` (`crates/victory-gpu/src/dxgi.rs`) on constrained UMA / conventional profiles (overridable via `VICTORY_DISPLAY_MODE`), keeping `3840x2160` on discrete GPUs.
  - Gated depth bounds testing (`host.rs`) and tiled resources (`tiles.rs`, requiring `tiled_resources_tier >= 2`) behind capability & `VICTORY_DISABLE_GPU_ADVANCED_FEATURES` checks.
  - Applied `VICTORY_MAX_GPU_MEMORY_MB` budget clamp in `crates/victory-gpu/src/residency.rs`.

---

## [0.1.1] - XSEmu Workspace Import Fix (`fix/xsemu-workspace-import`, `a1ed329`)

### Fixed
- Generated real workspace `Cargo.lock` required by XSEmu's `Add custom runner` importer.
- Fixed Rust borrow-checker (`E0499`) issues in `victory-shader` and optional path handling in `victory warm` (`6406809`) so `--locked --release` builds cleanly on Windows MSVC.

## [0.1.0] - Base Fork (`main`, `08bc4eb`)

- Initial VIctory LITE workspace (4 GB VRAM / 16 GB RAM community fork).
