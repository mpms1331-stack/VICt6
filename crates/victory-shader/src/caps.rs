//! Target GPU shader capabilities and explicit compatibility switches.
//!
//! Capabilities are queried from the host D3D12 device at startup and passed
//! here via [`set_target_caps`]. Offline tools (`victory translate`,
//! `victory warm`) may also select an explicit hardware profile such as
//! [`TargetCaps::iris_xe_profile`].
//!
//! Every compatibility fallback can be overridden via environment variables so
//! regressions can be isolated or compared A/B on any GPU:
//! - `VICTORY_MESH_EMUL`: `auto` (default) | `on` / `force` / `1` | `off` / `0`
//! - `VICTORY_FP64_EMUL`: `auto` (default) | `on` / `force` / `1` | `off` / `0`
//! - `VICTORY_ATOMIC64_EMUL`: `auto` (default) | `on` / `force` / `1` | `off` / `0`
//! - `VICTORY_WAVE_RELAX`: `auto` (default) | `on` / `1` | `off` / `0`

use std::sync::atomic::{AtomicU64, Ordering};

/// Explicit tri-state override read from `VICTORY_*` environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Override {
    /// Decide from detected GPU capabilities.
    Auto,
    /// Force the compatibility path on (useful for A/B testing on discrete GPUs).
    ForceOn,
    /// Force the compatibility path off (preserve original native path).
    ForceOff,
}

impl Override {
    pub fn from_env(name: &str) -> Self {
        Self::parse(std::env::var(name).ok().as_deref())
    }

    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "force" | "true" | "yes") => Self::ForceOn,
            Some("0" | "off" | "false" | "no" | "native") => Self::ForceOff,
            _ => Self::Auto,
        }
    }

    /// Resolves this override against a hardware-driven default.
    pub fn resolve(self, auto_value: bool) -> bool {
        match self {
            Self::Auto => auto_value,
            Self::ForceOn => true,
            Self::ForceOff => false,
        }
    }
}

/// Shader-relevant host GPU capabilities.
///
/// Pure Rust, platform-independent, compactly packable into a `u64` for atomic
/// sharing between the device layer (`victory-gpu`) and the shader translator
/// (`victory-shader`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCaps {
    /// True when the host supports native SM 6.6 mesh shaders (`MeshShaderTier >= 1`).
    pub native_mesh_shaders: bool,
    /// True when mesh shaders should be lowered to compute + vertex puller.
    pub emulate_mesh: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS::DoublePrecisionFloatShaderOps`.
    pub native_fp64: bool,
    /// True when `active_f64_sum` should avoid `flags::DOUBLES` and use software IEEE-754 f64.
    pub emulate_fp64: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS9::AtomicInt64OnTypedResourceSupported`.
    pub atomic_int64_typed: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS11::AtomicInt64OnDescriptorHeapResourceSupported`.
    pub atomic_int64_heap: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS9::AtomicInt64OnGroupSharedSupported`.
    pub atomic_int64_group: bool,
    /// True when 64-bit typed/heap image atomics should use the software fallback path.
    pub emulate_atomic64: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS3::BarycentricsSupported`.
    pub barycentrics: bool,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS1::WaveLaneCountMin` (0 = unknown).
    pub wave_lane_min: u32,
    /// `D3D12_FEATURE_DATA_D3D12_OPTIONS1::WaveLaneCountMax` (0 = unknown).
    pub wave_lane_max: u32,
    /// Omit `[WaveSize(32)]` on compute shaders that do not require wave-lane layout
    /// so variable-SIMD GPUs (Intel Xe-LP SIMD8/16/32) can select SIMD16 for higher occupancy.
    pub relax_wave_size: bool,
    /// Highest shader model encoded as `0xMJ` (e.g. `0x66` for SM 6.6).
    pub shader_model: u32,
}

impl Default for TargetCaps {
    /// Conservative desktop-native defaults matching original VIctory LITE behavior
    /// before a host D3D12 device is queried.
    fn default() -> Self {
        Self::from_hardware(HardwareShaderCaps {
            native_mesh_shaders: true,
            native_fp64: true,
            atomic_int64_typed: true,
            atomic_int64_heap: true,
            atomic_int64_group: true,
            barycentrics: true,
            wave_lane_min: 32,
            wave_lane_max: 64,
            shader_model: 0x66,
        })
    }
}

/// Raw hardware shader capabilities before applying `VICTORY_*` overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareShaderCaps {
    pub native_mesh_shaders: bool,
    pub native_fp64: bool,
    pub atomic_int64_typed: bool,
    pub atomic_int64_heap: bool,
    pub atomic_int64_group: bool,
    pub barycentrics: bool,
    pub wave_lane_min: u32,
    pub wave_lane_max: u32,
    pub shader_model: u32,
}

impl TargetCaps {
    /// Builds effective shader capabilities from hardware support plus env overrides.
    pub fn from_hardware(hw: HardwareShaderCaps) -> Self {
        Self::from_hardware_with_overrides(
            hw,
            Override::from_env("VICTORY_MESH_EMUL"),
            Override::from_env("VICTORY_FP64_EMUL"),
            Override::from_env("VICTORY_ATOMIC64_EMUL"),
            Override::from_env("VICTORY_WAVE_RELAX"),
        )
    }

    /// Pure constructor for deterministic unit testing without reading process env.
    pub fn from_hardware_with_overrides(
        hw: HardwareShaderCaps,
        mesh_emul_ov: Override,
        fp64_emul_ov: Override,
        atomic64_emul_ov: Override,
        wave_relax_ov: Override,
    ) -> Self {
        let emulate_mesh = mesh_emul_ov.resolve(!hw.native_mesh_shaders);
        let emulate_fp64 = fp64_emul_ov.resolve(!hw.native_fp64);
        let emulate_atomic64 =
            atomic64_emul_ov.resolve(!hw.atomic_int64_typed || !hw.atomic_int64_heap);
        let relax_wave_size =
            wave_relax_ov.resolve(hw.wave_lane_min > 0 && hw.wave_lane_min < 32);

        Self {
            native_mesh_shaders: hw.native_mesh_shaders,
            emulate_mesh,
            native_fp64: hw.native_fp64,
            emulate_fp64,
            atomic_int64_typed: hw.atomic_int64_typed,
            atomic_int64_heap: hw.atomic_int64_heap,
            atomic_int64_group: hw.atomic_int64_group,
            emulate_atomic64,
            barycentrics: hw.barycentrics,
            wave_lane_min: hw.wave_lane_min,
            wave_lane_max: hw.wave_lane_max,
            relax_wave_size,
            shader_model: hw.shader_model,
        }
    }

    /// Reference profile for Intel Iris Xe Graphics (Xe-LP / Gen12.2, Windows 11, DX12.1):
    /// - No hardware Mesh Shaders (`MeshShaderTier == NOT_SUPPORTED`) -> compute emulation
    /// - No native FP64 -> software IEEE-754 f64 reduction
    /// - Variable SIMD8/16/32 (`WaveLaneCountMin = 8`, `WaveLaneCountMax = 32`)
    /// - Conservative 64-bit typed/heap image atomic fallback enabled unless hardware reports support
    pub fn iris_xe_profile() -> Self {
        Self::from_hardware(HardwareShaderCaps {
            native_mesh_shaders: false,
            native_fp64: false,
            atomic_int64_typed: false,
            atomic_int64_heap: false,
            atomic_int64_group: true,
            barycentrics: true,
            wave_lane_min: 8,
            wave_lane_max: 32,
            shader_model: 0x66,
        })
    }

    /// Compact 32-bit bitfield representing translation-affecting capability flags.
    /// Used in cache keys and translation fingerprints so changing a fallback
    /// cleanly separates cached artifacts.
    pub fn cache_bits(&self) -> u32 {
        let mut bits = 0u32;
        if self.emulate_mesh {
            bits |= 1 << 0;
        }
        if self.emulate_fp64 {
            bits |= 1 << 1;
        }
        if self.emulate_atomic64 {
            bits |= 1 << 2;
        }
        if self.relax_wave_size {
            bits |= 1 << 3;
        }
        if !self.barycentrics {
            bits |= 1 << 4;
        }
        bits |= (self.wave_lane_min.min(0xFF)) << 8;
        bits |= (self.wave_lane_max.min(0xFF)) << 16;
        bits |= (self.shader_model.min(0xFF)) << 24;
        bits
    }

    /// Granular cache bits scoped to a specific shader stage so toggling an
    /// unrelated fallback (e.g. `emulate_mesh`) does not invalidate cached
    /// compute or vertex shaders.
    pub fn stage_cache_bits(&self, stage: crate::HwStage) -> u32 {
        let mut bits = 0u32;
        match stage {
            crate::HwStage::Ms => {
                if self.emulate_mesh {
                    bits |= 1 << 0;
                }
            }
            crate::HwStage::Ps => {
                if self.emulate_fp64 {
                    bits |= 1 << 1;
                }
                if self.emulate_atomic64 {
                    bits |= 1 << 2;
                }
                if !self.barycentrics {
                    bits |= 1 << 4;
                }
            }
            crate::HwStage::Cs => {
                if self.emulate_fp64 {
                    bits |= 1 << 1;
                }
                if self.emulate_atomic64 {
                    bits |= 1 << 2;
                }
                if self.relax_wave_size {
                    bits |= 1 << 3;
                }
            }
            _ => {
                if self.emulate_fp64 {
                    bits |= 1 << 1;
                }
                if self.emulate_atomic64 {
                    bits |= 1 << 2;
                }
            }
        }
        bits |= (self.wave_lane_min.min(0xFF)) << 8;
        bits |= (self.wave_lane_max.min(0xFF)) << 16;
        bits |= (self.shader_model.min(0xFF)) << 24;
        bits
    }

    fn pack(self) -> u64 {
        let mut flags = 0u64;
        flags |= u64::from(self.native_mesh_shaders) << 0;
        flags |= u64::from(self.emulate_mesh) << 1;
        flags |= u64::from(self.native_fp64) << 2;
        flags |= u64::from(self.emulate_fp64) << 3;
        flags |= u64::from(self.atomic_int64_typed) << 4;
        flags |= u64::from(self.atomic_int64_heap) << 5;
        flags |= u64::from(self.atomic_int64_group) << 6;
        flags |= u64::from(self.emulate_atomic64) << 7;
        flags |= u64::from(self.barycentrics) << 8;
        flags |= u64::from(self.relax_wave_size) << 9;
        flags |= 1u64 << 63; // initialized marker
        flags |= u64::from(self.wave_lane_min.min(0xFF)) << 16;
        flags |= u64::from(self.wave_lane_max.min(0xFF)) << 24;
        flags |= u64::from(self.shader_model.min(0xFF)) << 32;
        flags
    }

    fn unpack(raw: u64) -> Self {
        Self {
            native_mesh_shaders: (raw >> 0) & 1 != 0,
            emulate_mesh: (raw >> 1) & 1 != 0,
            native_fp64: (raw >> 2) & 1 != 0,
            emulate_fp64: (raw >> 3) & 1 != 0,
            atomic_int64_typed: (raw >> 4) & 1 != 0,
            atomic_int64_heap: (raw >> 5) & 1 != 0,
            atomic_int64_group: (raw >> 6) & 1 != 0,
            emulate_atomic64: (raw >> 7) & 1 != 0,
            barycentrics: (raw >> 8) & 1 != 0,
            relax_wave_size: (raw >> 9) & 1 != 0,
            wave_lane_min: ((raw >> 16) & 0xFF) as u32,
            wave_lane_max: ((raw >> 24) & 0xFF) as u32,
            shader_model: ((raw >> 32) & 0xFF) as u32,
        }
    }
}

static TARGET_CAPS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_TARGET_CAPS: std::cell::Cell<Option<TargetCaps>> = const { std::cell::Cell::new(None) };
}

/// Sets the process-wide shader target capabilities (typically called once from
/// `victory-gpu` after querying D3D12 `CheckFeatureSupport`).
pub fn set_target_caps(caps: TargetCaps) {
    TARGET_CAPS.store(caps.pack(), Ordering::Relaxed);
    if caps.wave_lane_max > 0 {
        crate::emit::set_host_max_wave(caps.wave_lane_max);
    }
}

/// Returns the active shader target capabilities.
pub fn target_caps() -> TargetCaps {
    #[cfg(test)]
    if let Some(caps) = TEST_TARGET_CAPS.get() {
        return caps;
    }
    let raw = TARGET_CAPS.load(Ordering::Relaxed);
    if raw & (1u64 << 63) != 0 {
        TargetCaps::unpack(raw)
    } else {
        TargetCaps::default()
    }
}

/// Runs `f` with a thread-local [`TargetCaps`] override (tests only).
#[cfg(test)]
pub fn with_target_caps<R>(caps: TargetCaps, f: impl FnOnce() -> R) -> R {
    let prev = TEST_TARGET_CAPS.replace(Some(caps));
    let out = f();
    TEST_TARGET_CAPS.set(prev);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iris_xe_profile_enables_expected_fallbacks() {
        let caps = TargetCaps::from_hardware_with_overrides(
            HardwareShaderCaps {
                native_mesh_shaders: false,
                native_fp64: false,
                atomic_int64_typed: false,
                atomic_int64_heap: false,
                atomic_int64_group: true,
                barycentrics: true,
                wave_lane_min: 8,
                wave_lane_max: 32,
                shader_model: 0x66,
            },
            Override::Auto,
            Override::Auto,
            Override::Auto,
            Override::Auto,
        );
        assert!(caps.emulate_mesh);
        assert!(caps.emulate_fp64);
        assert!(caps.emulate_atomic64);
        assert!(caps.relax_wave_size);
        assert_eq!(TargetCaps::unpack(caps.pack()), caps);
    }

    #[test]
    fn discrete_gpu_keeps_native_paths_unless_forced() {
        let hw = HardwareShaderCaps {
            native_mesh_shaders: true,
            native_fp64: true,
            atomic_int64_typed: true,
            atomic_int64_heap: true,
            atomic_int64_group: true,
            barycentrics: true,
            wave_lane_min: 32,
            wave_lane_max: 32,
            shader_model: 0x66,
        };
        let auto = TargetCaps::from_hardware_with_overrides(
            hw,
            Override::Auto,
            Override::Auto,
            Override::Auto,
            Override::Auto,
        );
        assert!(!auto.emulate_mesh);
        assert!(!auto.emulate_fp64);
        assert!(!auto.emulate_atomic64);
        assert!(!auto.relax_wave_size);

        let forced = TargetCaps::from_hardware_with_overrides(
            hw,
            Override::ForceOn,
            Override::ForceOn,
            Override::ForceOn,
            Override::ForceOn,
        );
        assert!(forced.emulate_mesh);
        assert!(forced.emulate_fp64);
        assert!(forced.emulate_atomic64);
        assert!(forced.relax_wave_size);
        assert_ne!(auto.cache_bits(), forced.cache_bits());
    }

    #[test]
    fn stage_cache_bits_isolate_mesh_emul_from_compute() {
        let mut a = TargetCaps::default();
        a.emulate_mesh = false;
        let mut b = a;
        b.emulate_mesh = true;
        assert_eq!(
            a.stage_cache_bits(crate::HwStage::Cs),
            b.stage_cache_bits(crate::HwStage::Cs)
        );
        assert_ne!(
            a.stage_cache_bits(crate::HwStage::Ms),
            b.stage_cache_bits(crate::HwStage::Ms)
        );
    }
}
