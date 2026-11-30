//! Mesh-to-Compute emulation shader support for GPUs without hardware Mesh
//! Shaders (e.g. Intel Iris Xe / Xe-LP, D3D12 Feature Level 12_1).
//!
//! Translates console `ms_6_6` shaders into standard `cs_6_6` compute shaders
//! that write vertex attributes, triangle indices, and optional per-primitive
//! (`PSG1`) attributes into host ring buffers, paired with a synthetic `vs_6_6`
//! vertex puller shader that feeds the conventional hardware rasterizer.

use super::bitcode::{Attr, Bin, Cast, Term};
use super::container::SigElement;
use super::shader::{SLOT_MESH_META, SLOT_MESH_VERTS, Shader};
use crate::ShaderError;

/// One signature element packed into the intermediate Mesh-to-Compute ring
/// buffer, with its byte offset inside each vertex or primitive record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmulSigElem {
    pub name: String,
    pub index: u32,
    pub kind: u8,
    pub comp: u8,
    pub interp: u8,
    pub cols: u8,
    pub row: Option<u32>,
    pub col: u8,
    pub usage: u8,
    /// Byte offset of column 0 of this element inside a vertex/primitive record.
    pub byte_offset: u32,
}

impl EmulSigElem {
    pub(crate) fn to_sig_element(&self) -> SigElement {
        SigElement {
            name: self.name.clone(),
            index: self.index,
            kind: self.kind,
            comp: self.comp,
            interp: self.interp,
            row: self.row,
            col: self.col,
            cols: self.cols,
            usage: if self.usage != 0 {
                self.usage
            } else {
                (1u8 << self.cols.min(4)) - 1
            },
            half: false,
        }
    }
}

/// Memory layout shared between the emulated mesh compute shader, the synthetic
/// vertex puller (`vs_6_6`), any per-primitive-reading pixel shader (`ps_6_6`),
/// and the host ring-buffer dispatcher in `victory-gpu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshEmulLayout {
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub threads_x: u32,
    /// Stride in bytes of one vertex record in `SLOT_MESH_VERTS` (16-byte aligned).
    pub vertex_stride: u32,
    /// Stride in bytes of one primitive record in `SLOT_MESH_PRIMS` (16-byte aligned,
    /// or `0` when the mesh shader has no per-primitive `PSG1` outputs).
    pub prim_stride: u32,
    pub vertex_outputs: Vec<EmulSigElem>,
    pub prim_outputs: Vec<EmulSigElem>,
}

impl MeshEmulLayout {
    /// Computes tightly packed 4-byte-aligned element offsets and 16-byte-aligned
    /// record strides from a mesh shader's `OSG1` and `PSG1` signatures.
    pub(crate) fn from_signatures(
        max_vertices: u32,
        max_primitives: u32,
        threads_x: u32,
        outputs: &[SigElement],
        prims: &[SigElement],
    ) -> Self {
        let pack = |src: &[SigElement]| -> (Vec<EmulSigElem>, u32) {
            let mut offset = 0u32;
            let mut elems = Vec::with_capacity(src.len());
            for e in src {
                let cols = e.cols.clamp(1, 4);
                elems.push(EmulSigElem {
                    name: e.name.clone(),
                    index: e.index,
                    kind: e.kind,
                    comp: e.comp,
                    interp: e.interp,
                    cols,
                    row: e.row,
                    col: e.col,
                    usage: e.usage,
                    byte_offset: offset,
                });
                offset = offset.saturating_add(u32::from(cols) * 4);
            }
            let stride = if offset == 0 {
                0
            } else {
                offset.next_multiple_of(16)
            };
            (elems, stride)
        };

        let (vertex_outputs, raw_vstride) = pack(outputs);
        let (prim_outputs, prim_stride) = pack(prims);
        Self {
            max_vertices,
            max_primitives,
            threads_x,
            vertex_stride: raw_vstride.max(16),
            prim_stride,
            vertex_outputs,
            prim_outputs,
        }
    }

    /// Refreshes output usage masks after lowering has recorded which channels
    /// the mesh shader actually wrote.
    pub(crate) fn update_usage(&mut self, outputs: &[SigElement], prims: &[SigElement]) {
        for (dst, src) in self.vertex_outputs.iter_mut().zip(outputs.iter()) {
            dst.usage = src.usage;
        }
        for (dst, src) in self.prim_outputs.iter_mut().zip(prims.iter()) {
            dst.usage = src.usage;
        }
    }

    /// Byte offset inside a vertex record for `(element_id, col)`.
    pub fn vertex_elem_offset(&self, id: usize, col: u8) -> Option<u32> {
        let e = self.vertex_outputs.get(id)?;
        (col < e.cols).then(|| e.byte_offset + u32::from(col) * 4)
    }

    /// Byte offset inside a primitive record for `(element_id, col)`.
    pub fn prim_elem_offset(&self, id: usize, col: u8) -> Option<u32> {
        let e = self.prim_outputs.get(id)?;
        (col < e.cols).then(|| e.byte_offset + u32::from(col) * 4)
    }

    /// Byte offset inside a primitive record for a pixel shader input at `(row, channel)`.
    pub fn find_prim_offset(&self, row: u32, channel: u8) -> Option<u32> {
        for e in &self.prim_outputs {
            if e.row == Some(row) && channel >= e.col && channel < e.col + e.cols {
                let local_col = channel - e.col;
                return Some(e.byte_offset + u32::from(local_col) * 4);
            }
        }
        None
    }

    /// True if `(row, col..col+cols)` belongs to the mesh shader's per-primitive outputs.
    pub fn matches_prim_element(&self, row: Option<u32>, col: u8) -> bool {
        let Some(r) = row else {
            return false;
        };
        self.find_prim_offset(r, col).is_some()
    }
}

/// Metadata attached to a translated [`super::HostShader`] when a console mesh
/// shader (`ms_6_6`) was lowered into a compute shader (`cs_6_6`) for host GPUs
/// without native Mesh Shader support.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmulatedMeshInfo {
    pub layout: MeshEmulLayout,
    /// Synthetic `vs_6_6` vertex puller DXIL container reading `SLOT_MESH_META`
    /// (`t248, space 1`) and `SLOT_MESH_VERTS` (`t251, space 1`) indexed by
    /// `SV_VertexID` and emitting `layout.vertex_outputs`.
    pub puller_vs_dxil: Vec<u8>,
}

/// Builds a standalone, DXBC-hashed SM 6.6 vertex shader (`vs_6_6`) that pulls
/// every vertex attribute defined in `layout.vertex_outputs` from the
/// intermediate ring buffer `SLOT_MESH_VERTS` using `SV_VertexID` and the
/// per-chunk `base_vert_bytes` offset in `SLOT_MESH_META`.
pub fn build_vertex_puller_vs(layout: &MeshEmulLayout) -> Result<Vec<u8>, ShaderError> {
    if layout.vertex_outputs.is_empty() {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "an emulated mesh shader with no vertex outputs",
        });
    }
    if !layout.vertex_outputs.iter().any(|e| e.kind == 3) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "an emulated mesh shader without SV_Position",
        });
    }

    let mut s = Shader::new(false);
    // Single system input: SV_VertexID (semantic kind 1, u32 component 5).
    s.inputs.push(SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    });
    for e in &layout.vertex_outputs {
        let mut out = e.to_sig_element();
        // Always mark all declared columns written so PS linkage never sees an
        // unwritten channel when the puller feeds the rasterizer.
        out.usage = (1u8 << out.cols.min(4)) - 1;
        s.outputs.push(out);
    }

    let entry = s.entry;
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let void = s.t.void;
    let res_ret = s.t.res_ret;
    let zero32 = s.m.i32(0);
    let undef32 = s.m.undef(i32t);
    let mask1 = s.m.i8(1);
    let align4 = s.m.i32(4);

    // Load SV_VertexID (input element 0, row 0, col 0).
    let vid_args = [zero32, zero32, s.m.i8(0), undef32];
    let vid = s.op(entry, "loadInput.i32", Attr::ReadNone, i32t, 4, &vid_args);

    // Load base_vert_bytes from SLOT_MESH_META dword 0 (byte offset 0).
    let meta_h = s.root_srv_handle(SLOT_MESH_META);
    let meta_ret = s.op(
        entry,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res_ret,
        139,
        &[meta_h, zero32, undef32, mask1, align4],
    );
    let base_f = s.m.extract(entry, meta_ret, 0);
    let base_vert_bytes = s.m.cast(entry, Cast::Bitcast, base_f, i32t);

    // vert_addr = base_vert_bytes + vid * vertex_stride
    let stride_c = s.m.i32(layout.vertex_stride);
    let scaled = s.m.bin(entry, Bin::Mul, vid, stride_c);
    let vert_addr = s.m.bin(entry, Bin::Add, base_vert_bytes, scaled);

    let verts_h = s.root_srv_handle(SLOT_MESH_VERTS);

    for (id, elem) in layout.vertex_outputs.iter().enumerate() {
        let id_v = s.m.i32(id as u32);
        for col in 0..elem.cols {
            let field_off = elem.byte_offset + u32::from(col) * 4;
            let addr = if field_off == 0 {
                vert_addr
            } else {
                let off_v = s.m.i32(field_off);
                s.m.bin(entry, Bin::Add, vert_addr, off_v)
            };
            let loaded = s.op(
                entry,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res_ret,
                139,
                &[verts_h, addr, undef32, mask1, align4],
            );
            let fval = s.m.extract(entry, loaded, 0);
            let col_v = s.m.i8(col);
            if elem.comp == 9 {
                let _ = f32t;
                s.op(
                    entry,
                    "storeOutput.f32",
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero32, col_v, fval],
                );
            } else {
                let ival = s.m.cast(entry, Cast::Bitcast, fval, i32t);
                s.op(
                    entry,
                    "storeOutput.i32",
                    Attr::NoUnwind,
                    void,
                    5,
                    &[id_v, zero32, col_v, ival],
                );
            }
        }
    }

    s.m.terminate(entry, Term::Ret);
    Ok(s.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    fn sig_elem(name: &str, kind: u8, comp: u8, interp: u8, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col,
            cols,
            usage: (1u8 << cols) - 1,
            half: false,
        }
    }

    #[test]
    fn layout_computes_aligned_strides_and_offsets() {
        let outputs = vec![
            sig_elem("SV_Position", 3, 9, 4, 0, 0, 4),
            sig_elem("TEXCOORD", 0, 9, 2, 1, 0, 2),
            sig_elem("COLOR", 0, 5, 1, 1, 2, 1),
        ];
        let prims = vec![sig_elem("PRIMDATA", 0, 5, 1, 2, 0, 2)];

        let layout = MeshEmulLayout::from_signatures(64, 126, 128, &outputs, &prims);
        // 4*4 + 2*4 + 1*4 = 28 bytes -> 16-byte aligned = 32 bytes.
        assert_eq!(layout.vertex_stride, 32);
        assert_eq!(layout.vertex_elem_offset(0, 0), Some(0));
        assert_eq!(layout.vertex_elem_offset(0, 3), Some(12));
        assert_eq!(layout.vertex_elem_offset(1, 0), Some(16));
        assert_eq!(layout.vertex_elem_offset(2, 0), Some(24));
        // 2*4 = 8 bytes -> 16-byte aligned = 16 bytes.
        assert_eq!(layout.prim_stride, 16);
        assert_eq!(layout.find_prim_offset(2, 0), Some(0));
        assert_eq!(layout.find_prim_offset(2, 1), Some(4));
        assert_eq!(layout.find_prim_offset(2, 2), None);
        assert_eq!(layout.find_prim_offset(1, 0), None);
    }

    #[test]
    fn vertex_puller_vs_builds_valid_dxil_container() {
        let outputs = vec![
            sig_elem("SV_Position", 3, 9, 4, 0, 0, 4),
            sig_elem("TEXCOORD", 0, 9, 2, 1, 0, 4),
            sig_elem("MATERIAL", 0, 5, 1, 2, 0, 1),
        ];
        let layout = MeshEmulLayout::from_signatures(64, 64, 64, &outputs, &[]);
        let dxil = build_vertex_puller_vs(&layout).expect("puller VS must compile");
        let c = Container::parse(&dxil).expect("puller VS must be valid DXBC");
        // Program version: vertex shader (1), shader model 6.6 -> [0x66, 0, 1, 0].
        assert_eq!(c.part(FourCC::DXIL).unwrap().data[..4], [0x66, 0, 1, 0]);
        assert!(c.part(FourCC::PSV0).is_some());
        let ins = super::super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
        let outs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert_eq!(ins.len(), 1);
        assert_eq!(ins[0].name, "SV_VertexID");
        assert_eq!(ins[0].kind, 1);
        assert_eq!(outs.len(), 3);
        assert_eq!(outs[0].name, "SV_Position");
        assert_eq!(outs[1].name, "TEXCOORD");
        assert_eq!(outs[2].name, "MATERIAL");
    }

    #[test]
    fn rejects_mesh_without_position_or_outputs() {
        let empty = MeshEmulLayout::from_signatures(64, 64, 64, &[], &[]);
        assert!(build_vertex_puller_vs(&empty).is_err());

        let no_pos = MeshEmulLayout::from_signatures(
            64,
            64,
            64,
            &[sig_elem("TEXCOORD", 0, 9, 2, 0, 0, 4)],
            &[],
        );
        assert!(build_vertex_puller_vs(&no_pos).is_err());
    }
}
