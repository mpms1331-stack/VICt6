//! GPU runtime for the Mesh-to-Compute Emulation Path.
//!
//! On GPUs without hardware Mesh Shaders (such as Intel Iris Xe / Xe-LP),
//! console mesh shaders (`ms_6_6`) are lowered by `victory-shader` into
//! standard SM 6.6 compute shaders (`cs_6_6`) paired with a synthetic SM 6.6
//! vertex-puller shader (`vs_6_6`) and, when the mesh shader exports
//! per-primitive attributes (`PSG1`), a pixel shader patched to fetch those
//! attributes by `SV_PrimitiveID`.
//!
//! This module provides:
//! - [`MeshRingConfig`] and [`plan_chunks`]: pure, cross-platform ring buffer
//!   sizing and chunking math that splits arbitrarily large mesh dispatches
//!   into bounded chunks that fit inside the UMA-conscious intermediate rings.
//! - [`MeshEmulPool`] (`#[cfg(windows)]`): lazily allocated D3D12 intermediate
//!   ring buffers (`verts`, `indices`, `prims`), persistently mapped `meta`
//!   upload slice ring, and GPU-side indirect mesh argument expander so both
//!   direct `DispatchMesh` and `ExecuteIndirect(DISPATCH_MESH)` run without
//!   hardware mesh shaders or CPU readbacks.

use victory_shader::emit::MeshEmulLayout;

/// Sizing configuration for the intermediate Mesh-to-Compute GPU ring buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshRingConfig {
    /// Intermediate vertex attribute buffer size in bytes (`SLOT_MESH_VERTS`).
    pub verts_bytes: u32,
    /// Intermediate triangle index buffer size in bytes (`SLOT_MESH_INDICES`, 12 B/tri).
    pub indices_bytes: u32,
    /// Intermediate per-primitive attribute buffer size in bytes (`SLOT_MESH_PRIMS`).
    pub prims_bytes: u32,
    /// Number of 256-byte metadata header slices in the upload ring (`SLOT_MESH_META`).
    pub meta_slices: u32,
}

impl MeshRingConfig {
    /// Computes ring sizes from `VICTORY_MESH_RING_MB` (clamped to `[8, 256]` MiB).
    ///
    /// Defaults to 32 MiB on constrained UMA systems (e.g. 16 GB Intel Iris Xe)
    /// and 64 MiB on discrete GPUs or larger systems.
    pub(crate) fn for_caps(constrained_uma: bool) -> Self {
        let default_mb: u32 = if constrained_uma { 32 } else { 64 };
        let mb = std::env::var("VICTORY_MESH_RING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(default_mb)
            .clamp(8, 256);
        Self::from_total_mb(mb)
    }

    /// Splits `total_mb` MiB across vertex, index, and per-primitive rings,
    /// each 4 KiB aligned.
    pub(crate) fn from_total_mb(total_mb: u32) -> Self {
        let total_bytes = total_mb.clamp(8, 256) * (1024 * 1024);
        let align4k = |v: u32| (v & !4095).max(4096);
        // ~62% vertices, ~25% indices, ~13% per-primitive attributes.
        let verts_bytes = align4k(((u64::from(total_bytes) * 62) / 100) as u32);
        let indices_bytes = align4k(((u64::from(total_bytes) * 25) / 100) as u32);
        let prims_bytes = align4k(total_bytes.saturating_sub(verts_bytes + indices_bytes));
        Self {
            verts_bytes,
            indices_bytes,
            prims_bytes,
            meta_slices: 4096, // 4096 * 256 B = 1 MiB upload ring
        }
    }
}

/// One chunk of a mesh dispatch that fits inside [`MeshRingConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshChunk {
    /// Logical console mesh group offset (`SV_GroupID.x` bias).
    pub group_offset: u32,
    /// Number of compute groups dispatched in this chunk (`1..=65535`).
    pub groups: u32,
}

/// Maximum number of mesh groups that can execute in a single pass without
/// overflowing any of the intermediate vertex, index, or primitive ring buffers.
pub(crate) fn max_groups_per_chunk(layout: &MeshEmulLayout, cfg: MeshRingConfig) -> u32 {
    let max_v = u64::from(layout.max_vertices.max(1));
    let max_p = u64::from(layout.max_primitives.max(1));
    let v_stride = u64::from(layout.vertex_stride.max(16));
    let v_bytes_per_group = max_v.saturating_mul(v_stride);
    let i_bytes_per_group = max_p.saturating_mul(12); // 3 * u32 per triangle

    let by_verts = (u64::from(cfg.verts_bytes) / v_bytes_per_group).min(65_535) as u32;
    let by_indices = (u64::from(cfg.indices_bytes) / i_bytes_per_group).min(65_535) as u32;
    let by_prims = if layout.prim_stride > 0 {
        let p_bytes_per_group = max_p.saturating_mul(u64::from(layout.prim_stride));
        (u64::from(cfg.prims_bytes) / p_bytes_per_group).min(65_535) as u32
    } else {
        65_535
    };
    by_verts.min(by_indices).min(by_prims)
}

/// Partitions a mesh dispatch of `total_groups` into chunks that fit inside `cfg`.
///
/// Returns an empty vector if `total_groups == 0` or if even a single mesh group
/// exceeds the configured ring capacity.
pub(crate) fn plan_chunks(
    total_groups: u32,
    layout: &MeshEmulLayout,
    cfg: MeshRingConfig,
) -> Vec<MeshChunk> {
    if total_groups == 0 {
        return Vec::new();
    }
    let cap = max_groups_per_chunk(layout, cfg);
    if cap == 0 {
        return Vec::new();
    }
    let mut chunks = Vec::with_capacity(total_groups.div_ceil(cap) as usize);
    let mut offset = 0u32;
    while offset < total_groups {
        let groups = (total_groups - offset).min(cap);
        chunks.push(MeshChunk {
            group_offset: offset,
            groups,
        });
        offset += groups;
    }
    chunks
}

#[cfg(windows)]
mod runtime {
    use std::sync::atomic::{AtomicU32, Ordering};

    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::core::s;

    use super::MeshRingConfig;
    use crate::host::transition;

    /// Byte size of one metadata slice in the upload ring (256-byte aligned).
    const META_SLICE_BYTES: u32 = 256;

    /// Byte offsets inside [`IndirectPrep::args_buf`].
    pub(crate) const INDIRECT_DISPATCH_OFFSET: u64 = 0;
    pub(crate) const INDIRECT_DRAW_OFFSET: u64 = 16;
    pub(crate) const INDIRECT_META_OFFSET: u64 = 64;

    /// Tiny SM 5.1 compute shader that converts a single clamped indirect
    /// `DispatchMesh(gx, 1, 1)` argument record into:
    /// - `DispatchArguments` at offset 0 (`{ gx, gy, gz }`)
    /// - `DrawIndexedArguments` at offset 16 (`{ gx * max_primitives * 3, inst, 0, 0, 0 }`)
    /// - `MeshSliceMeta` at offset 64 (`{ 0, 0, 0, 0 }`)
    const MESH_INDIRECT_PREP_CS: &str = r#"
#define RS "RootConstants(num32BitConstants=7, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Prep : register(b0) {
    uint max_groups;
    uint max_primitives;
    uint src_offset;
    uint has_count;
    uint count_offset;
    uint record_index;
    uint stride;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer out_buf : register(u0);

[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint active = 1u;
    if (has_count != 0u) {
        uint cnt = count_buf.Load(count_offset);
        if (record_index >= cnt) {
            active = 0u;
        }
    }
    uint gx = 0u;
    if (active != 0u) {
        gx = src_args.Load(src_offset + record_index * stride);
        if (gx > max_groups) {
            gx = max_groups;
        }
    }
    uint non_zero = (gx > 0u) ? 1u : 0u;
    // offset 0: D3D12_DISPATCH_ARGUMENTS (12 bytes)
    out_buf.Store3(0u, uint3(gx, non_zero, non_zero));
    out_buf.Store(12u, 0u);
    // offset 16: D3D12_DRAW_INDEXED_ARGUMENTS (20 bytes)
    out_buf.Store4(16u, uint4(gx * max_primitives * 3u, non_zero, 0u, 0u));
    out_buf.Store(32u, 0u);
    // offset 64: MeshSliceMeta (16 bytes: base_vert_bytes, base_prim_idx, base_prim_bytes, group_offset)
    out_buf.Store4(64u, uint4(0u, 0u, 0u, 0u));
}
"#;

    /// GPU-side indirect mesh dispatch preparation state.
    pub(crate) struct IndirectPrep {
        pub(crate) root: ID3D12RootSignature,
        pub(crate) pso: ID3D12PipelineState,
        pub(crate) args_buf: ID3D12Resource,
        pub(crate) args_va: u64,
        pub(crate) dispatch_sig: ID3D12CommandSignature,
        pub(crate) draw_indexed_sig: ID3D12CommandSignature,
    }

    // SAFETY: D3D12 resources, root signatures, PSOs, and command signatures are free-threaded.
    unsafe impl Send for IndirectPrep {}
    // SAFETY: as above.
    unsafe impl Sync for IndirectPrep {}

    /// Lazily allocated intermediate GPU buffers for Mesh-to-Compute emulation.
    ///
    /// Persistent idle state invariant:
    /// - `verts`, `indices`, `prims` rest in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
    /// - `meta` rests in `D3D12_RESOURCE_STATE_GENERIC_READ` (UPLOAD heap).
    /// - `indirect.args_buf` rests in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
    pub(crate) struct MeshEmulPool {
        cfg: MeshRingConfig,
        pub(crate) verts: ID3D12Resource,
        pub(crate) indices: ID3D12Resource,
        pub(crate) prims: ID3D12Resource,
        verts_va: u64,
        indices_va: u64,
        prims_va: u64,
        _meta: ID3D12Resource,
        meta_ptr: *mut u8,
        meta_va: u64,
        meta_cursor: AtomicU32,
        pub(crate) indirect: Option<IndirectPrep>,
    }

    // SAFETY: D3D12 resources are free-threaded; `meta_ptr` points to a
    // persistently mapped UPLOAD buffer owned by `_meta`, where each atomic
    // cursor step writes to its own disjoint 256-byte slice.
    unsafe impl Send for MeshEmulPool {}
    // SAFETY: as above.
    unsafe impl Sync for MeshEmulPool {}

    fn default_uav_buffer(
        device: &ID3D12Device,
        bytes: u64,
        label: &str,
    ) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: valid committed DEFAULT UAV buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut out,
            )?;
        }
        let res = out.ok_or_else(windows::core::Error::empty)?;
        crate::host::name(&res, || label.into());
        Ok(res)
    }

    fn build_indirect_prep(device: &ID3D12Device) -> windows::core::Result<IndirectPrep> {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: static HLSL source and entry strings outlive D3DCompile.
        let compiled = unsafe {
            D3DCompile(
                MESH_INDIRECT_PREP_CS.as_ptr().cast(),
                MESH_INDIRECT_PREP_CS.len(),
                s!("mesh_indirect_prep"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            if let Some(err) = errors {
                // SAFETY: D3DCompile error blob memory.
                let text = unsafe {
                    std::slice::from_raw_parts(
                        err.GetBufferPointer().cast::<u8>(),
                        err.GetBufferSize(),
                    )
                };
                tracing::warn!("mesh indirect prep HLSL compile failed: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: compiled DXBC blob contains embedded root signature and shader bytecode.
        let (root, pso) = unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            (root, pso)
        };
        let args_buf = default_uav_buffer(device, 256, "victory mesh emul indirect args")?;
        // SAFETY: live D3D12 buffer.
        let args_va = unsafe { args_buf.GetGPUVirtualAddress() };

        let make_sig = |arg_type: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32| -> windows::core::Result<ID3D12CommandSignature> {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: arg_type,
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature with no root args.
            unsafe {
                device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)?;
            }
            sig.ok_or_else(windows::core::Error::empty)
        };

        let dispatch_sig = make_sig(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12)?;
        let draw_indexed_sig = make_sig(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20)?;

        Ok(IndirectPrep {
            root,
            pso,
            args_buf,
            args_va,
            dispatch_sig,
            draw_indexed_sig,
        })
    }

    impl MeshEmulPool {
        /// Allocates the intermediate Mesh-to-Compute GPU ring buffers.
        pub(crate) fn new(
            device: &ID3D12Device,
            cfg: MeshRingConfig,
        ) -> windows::core::Result<Self> {
            let verts = default_uav_buffer(device, u64::from(cfg.verts_bytes), "victory mesh emul verts")?;
            let indices = default_uav_buffer(device, u64::from(cfg.indices_bytes), "victory mesh emul indices")?;
            let prims = default_uav_buffer(device, u64::from(cfg.prims_bytes), "victory mesh emul prims")?;

            let meta_bytes = u64::from(cfg.meta_slices) * u64::from(META_SLICE_BYTES);
            let upload_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let meta_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: meta_bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut meta_out: Option<ID3D12Resource> = None;
            let mut mapped = std::ptr::null_mut();
            // SAFETY: valid UPLOAD buffer creation and persistent CPU mapping.
            let (verts_va, indices_va, prims_va, meta, meta_va) = unsafe {
                device.CreateCommittedResource(
                    &upload_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &meta_desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut meta_out,
                )?;
                let meta = meta_out.ok_or_else(windows::core::Error::empty)?;
                crate::host::name(&meta, || "victory mesh emul meta ring".into());
                meta.Map(0, None, Some(&mut mapped))?;
                let meta_va = meta.GetGPUVirtualAddress();
                (
                    verts.GetGPUVirtualAddress(),
                    indices.GetGPUVirtualAddress(),
                    prims.GetGPUVirtualAddress(),
                    meta,
                    meta_va,
                )
            };

            let indirect = match build_indirect_prep(device) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "mesh emulation indirect prep unavailable; direct DispatchMesh emulation remains active");
                    None
                }
            };

            tracing::info!(
                verts_mb = cfg.verts_bytes >> 20,
                indices_mb = cfg.indices_bytes >> 20,
                prims_mb = cfg.prims_bytes >> 20,
                meta_kb = meta_bytes >> 10,
                indirect_prep = indirect.is_some(),
                "allocated Mesh-to-Compute emulation ring pool"
            );

            Ok(Self {
                cfg,
                verts,
                indices,
                prims,
                verts_va,
                indices_va,
                prims_va,
                _meta: meta,
                meta_ptr: mapped.cast(),
                meta_va,
                meta_cursor: AtomicU32::new(0),
                indirect,
            })
        }

        pub(crate) fn config(&self) -> MeshRingConfig {
            self.cfg
        }

        pub(crate) fn verts_va(&self) -> u64 {
            self.verts_va
        }

        pub(crate) fn indices_va(&self) -> u64 {
            self.indices_va
        }

        pub(crate) fn indices_bytes(&self) -> u32 {
            self.cfg.indices_bytes
        }

        pub(crate) fn prims_va(&self) -> u64 {
            self.prims_va
        }

        /// Writes a 4-dword mesh slice header into the next 256-byte upload ring
        /// slot and returns its GPU virtual address (`SLOT_MESH_META`).
        pub(crate) fn write_meta(
            &self,
            base_vert_bytes: u32,
            base_prim_idx: u32,
            base_prim_bytes: u32,
            group_offset: u32,
        ) -> u64 {
            let slot = self.meta_cursor.fetch_add(1, Ordering::Relaxed) % self.cfg.meta_slices;
            let byte_off = (slot as usize) * (META_SLICE_BYTES as usize);
            let words = [base_vert_bytes, base_prim_idx, base_prim_bytes, group_offset];
            // SAFETY: `byte_off + 16 <= meta_bytes`; each slot is 256-byte aligned
            // and exclusively owned by this cursor increment.
            unsafe {
                let dst = self.meta_ptr.add(byte_off).cast::<[u32; 4]>();
                dst.write_volatile(words);
            }
            self.meta_va + byte_off as u64
        }

        /// Transitions ring buffers from Compute UAV writes to Graphics reads.
        pub(crate) fn transition_to_graphics(
            &self,
            l: &ID3D12GraphicsCommandList,
            has_prims: bool,
        ) {
            let barriers = [
                transition(
                    &self.verts,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                transition(
                    &self.indices,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDEX_BUFFER,
                ),
                transition(
                    &self.prims,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                ),
            ];
            let count = if has_prims { 3 } else { 2 };
            // SAFETY: open command list; resources are in UNORDERED_ACCESS.
            unsafe { l.ResourceBarrier(&barriers[..count]) };
        }

        /// Restores ring buffers from Graphics reads back to Compute UAV state.
        pub(crate) fn transition_to_compute(
            &self,
            l: &ID3D12GraphicsCommandList,
            has_prims: bool,
        ) {
            let barriers = [
                transition(
                    &self.verts,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                transition(
                    &self.indices,
                    D3D12_RESOURCE_STATE_INDEX_BUFFER,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                transition(
                    &self.prims,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ];
            let count = if has_prims { 3 } else { 2 };
            // SAFETY: open command list; resources were transitioned by `transition_to_graphics`.
            unsafe { l.ResourceBarrier(&barriers[..count]) };
        }
    }
}

#[cfg(windows)]
pub(crate) use runtime::{
    INDIRECT_DISPATCH_OFFSET, INDIRECT_DRAW_OFFSET, INDIRECT_META_OFFSET, MeshEmulPool,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_layout(max_vertices: u32, max_primitives: u32, vertex_stride: u32, prim_stride: u32) -> MeshEmulLayout {
        MeshEmulLayout {
            max_vertices,
            max_primitives,
            threads_x: 128,
            vertex_stride,
            prim_stride,
            vertex_outputs: Vec::new(),
            prim_outputs: Vec::new(),
        }
    }

    #[test]
    fn ring_config_respects_uma_budget_and_alignment() {
        let uma = MeshRingConfig::from_total_mb(32);
        assert_eq!(uma.verts_bytes % 4096, 0);
        assert_eq!(uma.indices_bytes % 4096, 0);
        assert_eq!(uma.prims_bytes % 4096, 0);
        assert!(uma.verts_bytes + uma.indices_bytes + uma.prims_bytes <= 32 * 1024 * 1024);

        let discrete = MeshRingConfig::from_total_mb(64);
        assert!(discrete.verts_bytes > uma.verts_bytes);
    }

    #[test]
    fn plan_chunks_splits_large_dispatch_without_overflow() {
        let layout = sample_layout(64, 126, 64, 16);
        let cfg = MeshRingConfig::from_total_mb(8);
        let cap = max_groups_per_chunk(&layout, cfg);
        assert!(cap > 0);
        assert!(u64::from(cap) * 64 * 64 <= u64::from(cfg.verts_bytes));
        assert!(u64::from(cap) * 126 * 12 <= u64::from(cfg.indices_bytes));
        assert!(u64::from(cap) * 126 * 16 <= u64::from(cfg.prims_bytes));

        let total = cap * 2 + 17;
        let chunks = plan_chunks(total, &layout, cfg);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], MeshChunk { group_offset: 0, groups: cap });
        assert_eq!(chunks[1], MeshChunk { group_offset: cap, groups: cap });
        assert_eq!(chunks[2], MeshChunk { group_offset: cap * 2, groups: 17 });
        let covered: u32 = chunks.iter().map(|c| c.groups).sum();
        assert_eq!(covered, total);
    }

    #[test]
    fn plan_chunks_handles_zero_and_no_prim_attrs() {
        let layout = sample_layout(64, 126, 32, 0);
        let cfg = MeshRingConfig::from_total_mb(32);
        assert!(plan_chunks(0, &layout, cfg).is_empty());
        let chunks = plan_chunks(100, &layout, cfg);
        assert_eq!(chunks, vec![MeshChunk { group_offset: 0, groups: 100 }]);
    }
}
