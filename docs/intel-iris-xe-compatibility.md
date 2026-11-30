# VIctory Iris Xe 720p Edition 0.3.0 — Technical Architecture & Guide

This document details the engineering work on branch `feature/iris-xe-720p-compatibility` to adapt **VIctory** for **Intel Iris Xe Graphics (Xe-LP / Gen12.2)** on **Windows 11 / DirectX 12** (reference machine: Samsung Galaxy Book 4, Intel Core i5-1335U 2P+8E / 12 threads, 16 GB shared UMA RAM, launched via **XSEmu**) and enforce **Forced 720p (`1280x720`) internal rendering** by default.

> **Verification Status Notice:** In this container environment neither a Rust toolchain (`cargo` / `rustc`) nor Windows DirectX 12 / Intel Iris Xe silicon is installed; therefore, the `0.3.0` changes were audited and verified statically only and **have not been compiled with `cargo` or executed on real Samsung Galaxy Book 4 hardware yet**. Use the local Windows verification & test protocol in Section 8 before promoting changes.

---

## 1. Forensic Analysis of `0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`) During Cutscene Loading

When XSEmu launches VIctory on Intel Iris Xe, initialization succeeds and game loading begins, then execution fails near the first cutscene with `Exit code 0x887A0005` (`DXGI_ERROR_DEVICE_REMOVED`). Static inspection of `crates/victory-gpu`, `crates/victory-shader`, and `crates/victory-hle` identified **eight concrete failure vectors** on Xe-LP + 16 GB UMA:

| # | Root Cause / Vector | Location | Mechanism on Intel Iris Xe (Xe-LP) | Mitigation in 0.3.0 |
|---|---|---|---|---|
| 1 | **No hardware Mesh Shaders (`ms_6_6`)** | `pipeline/host.rs`, `draw.rs`, `mesh_emul.rs` | Xe-LP supports SM 6.6 but `MeshShaderTier == 0`; native mesh PSOs and `DISPATCH_MESH` indirect signatures fail or drop world/character geometry. | Real **Mesh-to-Compute Emulation Path** (`ms_6_6` -> `cs_6_6` -> ring buffers -> synthetic `vs_6_6` puller + `SV_PrimitiveID` PS + GPU indirect prep). |
| 2 | **`OpenExistingHeapFromAddress1` (`VICTORY_INPLACE=1` on UMA)** | `inplace.rs` | Xe-LP WDDM drivers frequently trigger GPU page faults (`DEVICE_REMOVED`) when reading CPU virtual memory mapped via `OpenExistingHeapFromAddress1` across page protection transitions. | Default `VICTORY_INPLACE` kept at **`0` (OFF)** on UMA (still opt-in via `VICTORY_INPLACE=1`). |
| 3 | **Single-plane `CopyResource` size mismatch** | `host.rs::present_planes`, `compose.rs` | Previously, when `overlay == None`, `present_planes` ignored output size overrides and called `list.CopyResource(&back, texture)` directly — illegal (`DXGI_ERROR_INVALID_CALL` / device removal) whenever internal (`1280x720`) and swapchain output (`1920x1080`) dimensions differ. | Added single-plane shader scaling via `Composer` (`has_overlay=0`) with linear/point sampling + black letterbox/pillarbox clearing, and hard-blocked `CopyResource` on mismatched dimensions. |
| 4 | **Silent DRED / unlogged adapter choice in release XSEmu builds** | `diag.rs`, `host.rs::create` | If `D3D12CreateDevice(None, ...)` picked an unexpected adapter or removed the device during cutscene load without explicit `VICTORY_GPU_DIAGNOSTICS=1`, `0x887A0005` produced no DRED page-fault VA. | Enumerates all DXGI adapters prior to `D3D12CreateDevice` and automatically enables lightweight `DredMode::FaultsOnly` on Intel (`0x8086`) / low-dedicated-VRAM UMA adapters (unless explicitly disabled). |
| 5 | **Unbound `SLOT_ATOMIC64_LOCKS` root UAV** | `draw.rs` | If the 256 KiB software atomic64 lock table allocation fails, executing the draw with a null root UAV triggers an immediate GPU page fault. | Safe draw drop (`return false`) when `atomic64_locks_va()` is `None`. |
| 6 | **Software Int64 atomic spinlock TDR risk** | `victory-shader/src/emit/lower.rs` | Long atomic spin loops inside contended Xe-LP sub-slices can exceed Windows WDDM 2-second GPU TDR (`DXGI_ERROR_DEVICE_HUNG`). | Bounded `max_spin = 256` for Xe-LP TDR safety. |
| 7 | **4K / high render-target & WDDM shared commit pressure** | `resolution.rs`, `dxgi.rs`, `residency.rs` | Cutscenes allocate dense render targets, depth twins, and shadow buffers; exceeding the ~8 GB WDDM shared cap triggers `E_OUTOFMEMORY` / device reset. Also setting both `VICTORY_DISPLAY_MODE=1920x1080` and `VICTORY_RENDER_SCALE=0.5` previously downscaled to 540p via game hooks only. | **Forced 720p (`1280x720`) internal rendering ON by default** at DXGI level (`VICTORY_FORCE_720P=1`), cutting internal pixel/RT footprint while keeping optional clean 1080p presentation. |
| 8 | **Media decoding / Amplification Shader interactions** | `pipeline/host.rs`, `victory-hle` | Pre-rendered video cutscenes using Media Foundation (`mfplat.dll` / D3D11/DXVA) or title shaders using Amplification Shaders (`as_6_6`) on unsupported hardware could fault if unchecked. | Amplification Shaders are explicitly refused with a diagnostic warning (`pipeline/host.rs:465`); real-hardware DRED logs will identify whether cutscene failure occurs in Media Foundation vs 3D D3D12 cutscene rendering. |

---

## 2. Forced 720p Rendering Architecture (`crates/victory-gpu/src/resolution.rs`, `dxgi.rs`, `compose.rs`, `host.rs`)

Forced 720p operates at the **real internal rendering pipeline level**, not merely by shrinking the window:

1. **DXGI Display Mode (`dxgi.rs::modes` -> `resolution::init_with_conservative`):**
   - Reports **`1280x720` (`60 Hz`)** to the Xbox title via DXGI output enumeration whenever `VICTORY_FORCE_720P` is active (**default ON in `0.3.0`**).
   - Consequently, the title allocates internal color buffers, G-buffers, depth buffers, viewports, and scissor rects natively at **`1280x720`**, eliminating ~56%–89% of pixel fill-rate and render-target memory relative to 1080p/4K without altering geometry/index/BVH buffer contracts.
2. **Decoupled Output Scaling & Aspect Preservation (`compose.rs`, `host.rs::present_planes`):**
   - When `VICTORY_OUTPUT_WIDTH` / `VICTORY_OUTPUT_HEIGHT` differ from the rendered texture (e.g. `1280x720` internal presented onto a `1920x1080` or `1920x1200` swapchain):
     - Both **two-plane composition** (`overlay = Some(...)`) and **single-plane presentation** (`overlay = None`) route through `Composer::record(...)`.
     - `resolution::compute_aspect_viewport(src_w, src_h, dst_w, dst_h)` computes exact centered letterbox/pillarbox coordinates using integer cross-products (`u64`), clearing margins to opaque black `[0, 0, 0, 1]` before drawing.
     - Root constant `use_point` switches between static linear sampler `s0` (`VICTORY_SCALE_FILTER=linear`, default) and static nearest-neighbor point sampler `s1` (`VICTORY_SCALE_FILTER=point`).
     - `CopyResource` is strictly guarded by `(src_w, src_h) == (width, height)` so mismatched sizes can never trigger `DXGI_ERROR_INVALID_CALL`.
3. **Compatibility / Opt-Out Guarantee:**
   - Setting `VICTORY_FORCE_720P=0` reverts to `VICTORY_RENDER_WIDTH`/`HEIGHT` -> `VICTORY_DISPLAY_MODE` -> hardware-profile default (`1280x720` on constrained UMA, `3840x2160` on discrete GPUs).

---

## 3. Release-Ready `0x887A0005` Diagnostic System (`crates/victory-gpu/src/diag.rs`, `host.rs`)

- **Always compiled into `--release` builds** (including XSEmu builds without `--features diagnostics`).
- **Pre-Device Adapter Probe + Auto Page-Fault DRED:** Before calling `D3D12CreateDevice`, `host::probe_dxgi_adapters_and_auto_dred()` enumerates every `IDXGIAdapter1` (name, vendor/device ID, dedicated VRAM, shared system memory, software flag) and automatically enables `DredMode::FaultsOnly` (`SetPageFaultEnablement`) on Intel (`0x8086`) / low-dedicated-VRAM UMA hardware unless explicitly overridden (`VICTORY_D3D12_DRED=0` or `VICTORY_GPU_DIAGNOSTICS=0`).
- **Full Diagnostics Mode:** Set `VICTORY_GPU_DIAGNOSTICS=1` (enabled by default in `Play-Iris-Xe-720p.cmd`) to turn on Auto-Breadcrumbs (`DredMode::Light` / `Full` in diagnostics builds) and capture the failing D3D12 operation (`dred_op_name`), stage, active resolution (`res=...`), last PSO, and `victory-gpu-diag.log`.
- **One-Shot Device-Loss Latch:** Once `0x887A0005` / `0x887A0006` / `0x887A0007` is detected, `diag::mark_device_lost()` cleanly suppresses subsequent command recording/presentation instead of looping on a dead device.

---

## 4. GPU Capability Detection & Automatic Fallback Routing (`crates/victory-gpu/src/caps.rs`)

At device initialization, `query_device_caps` queries:
- Adapter vendor/device ID, driver version, dedicated vs shared memory, UMA & Cache-Coherent UMA (`D3D12_FEATURE_ARCHITECTURE1`).
- Highest D3D12 feature level, highest root signature version, Shader Model (`6.6` required).
- `MeshShaderTier` & amplification shader support, `TiledResourcesTier`, `DepthBoundsTestSupported`, `DoublePrecisionFloatShaderOps`, `Int64ShaderOps`, `AtomicInt64OnTypedResourceSupported`, `AnisoFilterWithPointMip`, and `WaveLaneCountMin`/`Max`.
- Propagates target capability flags into `victory_shader::caps::set_target_caps(...)`, logs the active `resolution` policy (`caps.rs`), and computes a 64-bit `profile_hash` to isolate `shader_cache.rs` (`VSH2`) and `pipeline/library.rs` (`host-pipelines-<hash>.bin`).

---

## 5. Mesh-to-Compute Emulation Path (`victory-shader` + `victory-gpu`)

```
Console MS (ms_6_6)
   │  victory-shader (lower.rs + mesh_emul.rs)
   ▼
Lowered Compute Shader (cs_6_6)          Synthetic Vertex Puller (vs_6_6)
   │  Writes into intermediate UAVs          ▲  Reads SV_VertexID + SLOT_MESH_META
   ▼                                         │  + SLOT_MESH_VERTS (t251, space 1)
┌────────────────────────────────────────────┴─────────────────────────┐
│ MeshEmulPool (lazily allocated on first emulated mesh draw)          │
│  - SLOT_MESH_VERTS   (u251 / t251, space 1): ~62% of ring budget     │
│  - SLOT_MESH_INDICES (u250, space 1 -> R32_UINT IB): ~25%            │
│  - SLOT_MESH_PRIMS   (u249 / t249, space 1): ~13% (PSG1 attrs)       │
│  - SLOT_MESH_META    (t248, space 1): 4096 x 256 B upload ring       │
└────────────────────────────────────────────┬─────────────────────────┘
                                             ▼  (if prim_stride > 0)
                                    Patched Pixel Shader (ps_6_6)
                                      Reads SV_PrimitiveID + SLOT_MESH_META
                                      + SLOT_MESH_PRIMS (t249, space 1)
```

### Known Scope & Limitations
- **Amplification Shaders (`as_6_6`):** Explicitly refused with a diagnostic warning (`pipeline/host.rs:465`); Intel Xe-LP has no hardware AS/MS, and full software Amplification->Mesh payload expansion is not implemented in this branch. If real-hardware testing proves a cutscene requires `as_6_6`, a compute payload ring expansion pass will be required in a follow-up milestone.
- **Indirect Mesh Budget Clamp:** Multi-draw indirect mesh records are capped at 64 records per `ExecuteIndirect` call, and dispatches exceeding one ring chunk (`max_groups_per_chunk`) are clamped on GPU (increase `VICTORY_MESH_RING_MB` up to `256` if needed).
- **Cutscene Video Decoding:** If the first cutscene uses host Windows Media Foundation codecs or hardware video decode outside D3D12.X, DRED breadcrumbs + `victory-hle` module logs on real hardware will show whether video decode or 3D cutscene shaders failed.

---

## 6. Intel Core i5-1335U Hybrid CPU Scheduling (`cores.rs`, `list/thin.rs`, `texture/ahead.rs`)

- Queries Windows CPU Sets (`GetSystemCpuSetInformation`) and detects narrow-P-core hybrid topologies (2P/4T + 8E/8T on Core i5-1335U).
- Keeps `victory-submit` / `victory-relay` on P-cores (`VICTORY_FAST_CORES=1`), steers `list/thin.rs` (4 workers) and `texture/ahead.rs` (2 copy-queue workers) onto E-cores, and enables EcoQoS for background PSO bursts.

---

## 7. Environment Variables Reference (`0.3.0`)

| Variable | Values | Default in `0.3.0` | Purpose |
|---|---|---|---|
| `VICTORY_FORCE_720P` | `1` / `0` | **`1` (ON)** | Forces `1280x720` internal DXGI display mode for reduced GPU/UMA load. Set `0` to revert. |
| `VICTORY_RENDER_WIDTH` | `640`..`3840` | `1280` | Internal rendering width reported to the title. |
| `VICTORY_RENDER_HEIGHT` | `360`..`2160` | `720` | Internal rendering height reported to the title. |
| `VICTORY_OUTPUT_WIDTH` | `640`..`7680` | Unset (matches render) | Optional swapchain/window output width (e.g. `1920`). |
| `VICTORY_OUTPUT_HEIGHT` | `360`..`4320` | Unset (matches render) | Optional swapchain/window output height (e.g. `1080`). |
| `VICTORY_SCALE_FILTER` | `linear` / `point` | `linear` | Shader resampling filter when scaling internal -> output frame. |
| `VICTORY_GPU_DIAGNOSTICS` | `0` / `1` / `faults` / `debug` | Auto `FaultsOnly` on Intel/UMA | Enables DRED breadcrumbs, page-fault VA tracking, and `victory-gpu-diag.log`. |
| `VICTORY_MESH_EMUL` | `auto` / `on` / `off` | `auto` (-> `on` on Iris Xe) | Controls Mesh-to-Compute emulation path. |
| `VICTORY_MESH_RING_MB` | `8`..`256` | `32` (UMA) / `64` (dGPU) | Intermediate Mesh-to-Compute GPU ring buffer budget in MiB. |
| `VICTORY_FORCE_CONVENTIONAL_RENDERER` | `0` / `1` | `0` | Forces conventional VS/CS/PS + emulated mesh rendering on any GPU. |
| `VICTORY_DISABLE_MESH_SHADERS` | `0` / `1` | `0` | Suppresses native hardware Mesh Shaders. |
| `VICTORY_FORCE_SHADER_FALLBACK` | `0` / `1` | `0` | Forces software Int64 atomics / FP64 fallback paths. |
| `VICTORY_UMA_OPTIMIZATION` | `0` / `1` | `1` (on UMA) | Enables UMA-aware memory budgets and residency tuning. |
| `VICTORY_DISABLE_GPU_ADVANCED_FEATURES` | `0` / `1` | `0` | Disables depth bounds test, tiled resources, and optional advanced D3D12 flags. |
| `VICTORY_MAX_GPU_MEMORY_MB` | integer MiB | WDDM budget (`5120` in launcher) | Ceiling for WDDM shared memory budget monitoring (`residency.rs`). |
| `VICTORY_INPLACE` | `0` / `1` | `0` (safe default) | Controls `OpenExistingHeapFromAddress1` in-place UMA mapping (`0` recommended on Xe-LP). |
| `VICTORY_DISPLAY_MODE` | `WxH` | Ignored while `VICTORY_FORCE_720P=1` | Fallback display resolution used only when `VICTORY_FORCE_720P=0`. |

---

## 8. Local Build & Real-Hardware Test Protocol (Windows 11 / Galaxy Book 4 + XSEmu)

1. **Build & Run Unit Tests Locally on Windows 11:**
   ```powershell
   cargo test --workspace --locked
   cargo xtask policy
   cargo build --release --locked -p victory
   ```
2. **Pre-requisites on Samsung Galaxy Book 4:**
   - Update **Intel Arc & Iris Xe Graphics** driver to the latest WHQL release.
   - Ensure Windows 11 has a **24–32 GB SSD pagefile** (16 GB RAM is shared between OS, game dump, and Iris Xe).
   - Launch via `.\Play-Iris-Xe-720p.cmd` (or import branch `feature/iris-xe-720p-compatibility` inside **XSEmu -> Add custom runner**).
3. **Verify Forced 720p + Diagnostics Logs:**
   - Confirm startup logs show:
     - `DXGI adapter enumerated` listing `Intel(R) Iris(R) Xe Graphics` (`0x8086`)
     - `active display & internal resolution policy` with `force_720p=true render=1280x720 output=1920x1080` (when using `Play-Iris-Xe-720p.cmd`)
     - `display mode reported to the title` with `width=1280 height=720`
     - `display output: shader-scaling single plane with aspect-ratio preservation` (or `compositing two planes`)
4. **If `0x887A0005` Occurs During the Cutscene:**
   - Inspect `victory-gpu-diag.log` and `crashes.log` (`RemovedReason`, `DRED Page Fault VA`, `DRED Auto-Breadcrumbs`, `stage`, `last_pso`, `res=...`, `mesh_emul_draws`).
   - Run isolation checks: `VICTORY_DISABLE_GPU_ADVANCED_FEATURES=1`, `VICTORY_MESH_EMUL=off`, `VICTORY_MAX_GPU_MEMORY_MB=4096`.
