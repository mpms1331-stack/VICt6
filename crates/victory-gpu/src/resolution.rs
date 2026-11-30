//! Forced 720p internal rendering policy, output scaling dimensions,
//! aspect-ratio-preserving viewport math, and scaling filter selection.
//!
//! Default in `VIctory Iris Xe 720p Edition 0.3.0`:
//! - Forced 720p (`1280x720`) internal rendering is **enabled by default**
//!   (`VICTORY_FORCE_720P=1`), reducing GPU fill-rate, render-target memory, and
//!   WDDM shared UMA commit during cutscenes and gameplay on Intel Iris Xe.
//! - Set `VICTORY_FORCE_720P=0` to disable forced 720p and fall back to
//!   `VICTORY_DISPLAY_MODE` or hardware-profile defaults.
//! - Use `VICTORY_RENDER_WIDTH` / `VICTORY_RENDER_HEIGHT` to customize the
//!   internal rendering size (default `1280x720`).
//! - Use `VICTORY_OUTPUT_WIDTH` / `VICTORY_OUTPUT_HEIGHT` to present into a
//!   larger/custom swapchain window (e.g. `1920x1080`) with aspect-preserving
//!   scaling via [`crate::compose::Composer`] and `VICTORY_SCALE_FILTER=linear|point`.

use std::sync::OnceLock;

/// Default forced internal render width (720p).
pub const DEFAULT_FORCED_WIDTH: u32 = 1280;
/// Default forced internal render height (720p).
pub const DEFAULT_FORCED_HEIGHT: u32 = 720;

const MIN_DIM_W: u32 = 640;
const MAX_DIM_W: u32 = 7680;
const MIN_DIM_H: u32 = 360;
const MAX_DIM_H: u32 = 4320;
const MAX_FORCED_RENDER_W: u32 = 3840;
const MAX_FORCED_RENDER_H: u32 = 2160;

/// Image resampling filter used when scaling internal frames to output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScalingFilter {
    /// Hardware bilinear interpolation (default: smooth 720p -> 1080p scaling).
    #[default]
    Linear,
    /// Nearest-neighbor point sampling (`VICTORY_SCALE_FILTER=point`).
    Point,
}

impl ScalingFilter {
    /// Parses `VICTORY_SCALE_FILTER` (`linear`/`bilinear` or `point`/`nearest`).
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            Some(v)
                if v.eq_ignore_ascii_case("point")
                    || v.eq_ignore_ascii_case("nearest")
                    || v.eq_ignore_ascii_case("pixel") =>
            {
                Self::Point
            }
            _ => Self::Linear,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Point => "point",
        }
    }
}

/// Viewport / scissor rectangle inside the swapchain backbuffer that preserves
/// the source frame's exact aspect ratio (centered letterbox or pillarbox).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AspectViewport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Computes an aspect-ratio-preserving centered viewport inside `(dst_w, dst_h)`
/// for a source image of size `(src_w, src_h)`.
pub fn compute_aspect_viewport(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> AspectViewport {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if src_w == 0 || src_h == 0 {
        return AspectViewport {
            x: 0,
            y: 0,
            width: dst_w,
            height: dst_h,
        };
    }

    let lhs = u64::from(dst_w) * u64::from(src_h);
    let rhs = u64::from(src_w) * u64::from(dst_h);

    if lhs == rhs {
        AspectViewport {
            x: 0,
            y: 0,
            width: dst_w,
            height: dst_h,
        }
    } else if lhs > rhs {
        // Destination is wider than source -> pillarbox (left/right bars).
        let src_h64 = u64::from(src_h);
        let scaled_w = (u64::from(dst_h) * u64::from(src_w) + src_h64 / 2) / src_h64;
        let width = (scaled_w as u32).clamp(1, dst_w);
        let x = (dst_w - width) / 2;
        AspectViewport {
            x,
            y: 0,
            width,
            height: dst_h,
        }
    } else {
        // Destination is taller than source -> letterbox (top/bottom bars).
        let src_w64 = u64::from(src_w);
        let scaled_h = (u64::from(dst_w) * u64::from(src_h) + src_w64 / 2) / src_w64;
        let height = (scaled_h as u32).clamp(1, dst_h);
        let y = (dst_h - height) / 2;
        AspectViewport {
            x: 0,
            y,
            width: dst_w,
            height,
        }
    }
}

/// Raw environment inputs for [`ResolutionConfig::from_parts`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolutionEnv<'a> {
    pub force_720p: Option<&'a str>,
    pub render_width: Option<&'a str>,
    pub render_height: Option<&'a str>,
    pub output_width: Option<&'a str>,
    pub output_height: Option<&'a str>,
    pub display_mode: Option<&'a str>,
    pub scale_filter: Option<&'a str>,
}

/// Active rendering & output resolution configuration for this process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolutionConfig {
    /// True when forced 720p policy is enabled (default ON in `0.3.0`).
    pub force_720p: bool,
    /// Internal rendering width reported to the title via DXGI display mode.
    pub render_width: u32,
    /// Internal rendering height reported to the title via DXGI display mode.
    pub render_height: u32,
    /// Optional swapchain / window width override (`VICTORY_OUTPUT_WIDTH`).
    pub output_width: Option<u32>,
    /// Optional swapchain / window height override (`VICTORY_OUTPUT_HEIGHT`).
    pub output_height: Option<u32>,
    /// Resampling filter used when scaling internal frames to the output size.
    pub filter: ScalingFilter,
    /// Human-readable origin of the chosen internal resolution.
    pub source_reason: &'static str,
}

impl ResolutionConfig {
    /// Deterministic resolver for tests and runtime configuration.
    ///
    /// Precedence:
    /// - `VICTORY_FORCE_720P` defaults to `true` in `0.3.0` experimental unless
    ///   set to `"0"`, `"false"`, `"off"`, or `"no"`.
    /// - When `force_720p == true`: defaults to `1280x720`, honoring explicit
    ///   `VICTORY_RENDER_WIDTH` / `VICTORY_RENDER_HEIGHT` overrides when valid.
    /// - When `force_720p == false`: honors `VICTORY_RENDER_WIDTH` / `HEIGHT`
    ///   if both are valid, else `VICTORY_DISPLAY_MODE=WxH`, else `1280x720` when
    ///   `conservative` is true, else `3840x2160`.
    pub fn from_parts(env: &ResolutionEnv<'_>, conservative: bool) -> Self {
        let force_720p = parse_bool_default(env.force_720p, true);
        let req_render_w = parse_dim(env.render_width, MIN_DIM_W, MAX_FORCED_RENDER_W);
        let req_render_h = parse_dim(env.render_height, MIN_DIM_H, MAX_FORCED_RENDER_H);
        let out_w = parse_dim(env.output_width, MIN_DIM_W, MAX_DIM_W);
        let out_h = parse_dim(env.output_height, MIN_DIM_H, MAX_DIM_H);
        let display_mode = parse_wx_h(env.display_mode);
        let filter = ScalingFilter::parse(env.scale_filter);

        let (render_width, render_height, source_reason) = if force_720p {
            let w = req_render_w.unwrap_or(DEFAULT_FORCED_WIDTH);
            let h = req_render_h.unwrap_or(DEFAULT_FORCED_HEIGHT);
            let reason = if req_render_w.is_some() || req_render_h.is_some() {
                "VICTORY_FORCE_720P + VICTORY_RENDER_WIDTH/HEIGHT"
            } else {
                "VICTORY_FORCE_720P default (0.3.0 experimental)"
            };
            (w, h, reason)
        } else if let (Some(w), Some(h)) = (req_render_w, req_render_h) {
            (w, h, "VICTORY_RENDER_WIDTH/HEIGHT (VICTORY_FORCE_720P=0)")
        } else if let Some((w, h)) = display_mode {
            (w, h, "VICTORY_DISPLAY_MODE (VICTORY_FORCE_720P=0)")
        } else if conservative {
            (
                DEFAULT_FORCED_WIDTH,
                DEFAULT_FORCED_HEIGHT,
                "constrained UMA / conventional default (VICTORY_FORCE_720P=0)",
            )
        } else {
            (3840, 2160, "default 4K (VICTORY_FORCE_720P=0)")
        };

        Self {
            force_720p,
            render_width,
            render_height,
            output_width: out_w,
            output_height: out_h,
            filter,
            source_reason,
        }
    }

    /// Reads the process environment once using the provided hardware hint.
    pub fn from_env(conservative: bool) -> Self {
        let force_720p = std::env::var("VICTORY_FORCE_720P").ok();
        let render_width = std::env::var("VICTORY_RENDER_WIDTH").ok();
        let render_height = std::env::var("VICTORY_RENDER_HEIGHT").ok();
        let output_width = std::env::var("VICTORY_OUTPUT_WIDTH").ok();
        let output_height = std::env::var("VICTORY_OUTPUT_HEIGHT").ok();
        let display_mode = std::env::var("VICTORY_DISPLAY_MODE").ok();
        let scale_filter = std::env::var("VICTORY_SCALE_FILTER").ok();
        Self::from_parts(
            &ResolutionEnv {
                force_720p: force_720p.as_deref(),
                render_width: render_width.as_deref(),
                render_height: render_height.as_deref(),
                output_width: output_width.as_deref(),
                output_height: output_height.as_deref(),
                display_mode: display_mode.as_deref(),
                scale_filter: scale_filter.as_deref(),
            },
            conservative,
        )
    }

    /// Resolves the swapchain / window output dimensions for a presented frame
    /// of size `(presented_w, presented_h)`.
    ///
    /// - If both `VICTORY_OUTPUT_WIDTH` and `VICTORY_OUTPUT_HEIGHT` are configured,
    ///   uses those exact dimensions (letterboxing/pillarboxing inside [`compute_aspect_viewport`]).
    /// - If only one output axis is configured, derives the other proportionally
    ///   from `(presented_w, presented_h)`.
    /// - If neither is configured, returns `(presented_w, presented_h)` (1:1).
    pub fn output_size(&self, presented_w: u32, presented_h: u32) -> (u32, u32) {
        let pw = presented_w.max(1);
        let ph = presented_h.max(1);
        match (self.output_width, self.output_height) {
            (Some(w), Some(h)) => (w, h),
            (Some(w), None) => {
                let h = ((u64::from(w) * u64::from(ph) + u64::from(pw) / 2) / u64::from(pw))
                    .clamp(u64::from(MIN_DIM_H), u64::from(MAX_DIM_H)) as u32;
                (w, h)
            }
            (None, Some(h)) => {
                let w = ((u64::from(h) * u64::from(pw) + u64::from(ph) / 2) / u64::from(ph))
                    .clamp(u64::from(MIN_DIM_W), u64::from(MAX_DIM_W)) as u32;
                (w, h)
            }
            (None, None) => (pw, ph),
        }
    }

    /// Compact single-line description for diagnostics & startup logs.
    pub fn summary_line(&self) -> String {
        let out = match (self.output_width, self.output_height) {
            (Some(w), Some(h)) => format!("{w}x{h}"),
            (Some(w), None) => format!("{w}xauto"),
            (None, Some(h)) => format!("autox{h}"),
            (None, None) => "match_render".to_owned(),
        };
        format!(
            "force_720p={} render={}x{} output={} filter={} reason=\"{}\"",
            self.force_720p,
            self.render_width,
            self.render_height,
            out,
            self.filter.label(),
            self.source_reason
        )
    }

    /// Minimal token used inside `diag::stage_snapshot()`.
    pub fn compact_label(&self) -> String {
        match (self.output_width, self.output_height) {
            (Some(w), Some(h)) => format!(
                "{}x{}->{w}x{}({},force_720p={})",
                self.render_width,
                self.render_height,
                self.filter.label(),
                self.force_720p
            ),
            _ => format!(
                "{}x{}({},force_720p={})",
                self.render_width,
                self.render_height,
                self.filter.label(),
                self.force_720p
            ),
        }
    }
}

static CONFIG: OnceLock<ResolutionConfig> = OnceLock::new();

/// Resolves and caches the process-wide [`ResolutionConfig`], using `conservative`
/// as the hardware fallback hint when `VICTORY_FORCE_720P=0`.
pub fn init_with_conservative(conservative: bool) -> &'static ResolutionConfig {
    CONFIG.get_or_init(|| ResolutionConfig::from_env(conservative))
}

/// Returns the cached [`ResolutionConfig`] (initializing from env if needed).
pub fn config() -> &'static ResolutionConfig {
    #[cfg(windows)]
    let conservative = crate::host::made_conservative_hint();
    #[cfg(not(windows))]
    let conservative = false;
    init_with_conservative(conservative)
}

fn parse_bool_default(raw: Option<&str>, default: bool) -> bool {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default;
    };
    if s == "0"
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("no")
    {
        return false;
    }
    if s == "1"
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("yes")
    {
        return true;
    }
    default
}

fn parse_dim(raw: Option<&str>, min: u32, max: u32) -> Option<u32> {
    let s = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let val = s.parse::<u32>().ok()?;
    (min..=max).contains(&val).then_some(val)
}

fn parse_wx_h(raw: Option<&str>) -> Option<(u32, u32)> {
    let s = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let (w, h) = s.split_once(['x', 'X'])?;
    let w = w.trim().parse::<u32>().ok()?;
    let h = h.trim().parse::<u32>().ok()?;
    ((MIN_DIM_W..=MAX_DIM_W).contains(&w) && (MIN_DIM_H..=MAX_DIM_H).contains(&h)).then_some((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_forced_720p_in_0_3_0() {
        let cfg = ResolutionConfig::from_parts(&ResolutionEnv::default(), false);
        assert!(cfg.force_720p);
        assert_eq!((cfg.render_width, cfg.render_height), (1280, 720));
        assert_eq!(cfg.output_width, None);
        assert_eq!(cfg.output_height, None);
        assert_eq!(cfg.filter, ScalingFilter::Linear);
        assert_eq!(cfg.output_size(1280, 720), (1280, 720));
    }

    #[test]
    fn forced_720p_wins_over_stale_display_mode_unless_disabled() {
        let forced = ResolutionConfig::from_parts(
            &ResolutionEnv {
                display_mode: Some("1920x1080"),
                ..Default::default()
            },
            false,
        );
        assert!(forced.force_720p);
        assert_eq!((forced.render_width, forced.render_height), (1280, 720));

        let custom = ResolutionConfig::from_parts(
            &ResolutionEnv {
                force_720p: Some("0"),
                display_mode: Some("1920x1080"),
                ..Default::default()
            },
            false,
        );
        assert!(!custom.force_720p);
        assert_eq!((custom.render_width, custom.render_height), (1920, 1080));

        let discrete_default = ResolutionConfig::from_parts(
            &ResolutionEnv {
                force_720p: Some("false"),
                ..Default::default()
            },
            false,
        );
        assert_eq!(
            (discrete_default.render_width, discrete_default.render_height),
            (3840, 2160)
        );
    }

    #[test]
    fn supports_render_and_output_overrides_with_point_filter() {
        let cfg = ResolutionConfig::from_parts(
            &ResolutionEnv {
                force_720p: Some("1"),
                render_width: Some("1280"),
                render_height: Some("720"),
                output_width: Some("1920"),
                output_height: Some("1080"),
                scale_filter: Some("point"),
                ..Default::default()
            },
            true,
        );
        assert_eq!((cfg.render_width, cfg.render_height), (1280, 720));
        assert_eq!(cfg.output_size(1280, 720), (1920, 1080));
        assert_eq!(cfg.filter, ScalingFilter::Point);

        // Single-axis output override preserves aspect ratio.
        let single_w = ResolutionConfig::from_parts(
            &ResolutionEnv {
                output_width: Some("1920"),
                ..Default::default()
            },
            true,
        );
        assert_eq!(single_w.output_size(1280, 720), (1920, 1080));
    }

    #[test]
    fn preserves_aspect_ratio_across_16_9_ultrawide_and_tall_outputs() {
        // Exact 16:9 720p -> 1080p: full frame, zero bars.
        assert_eq!(
            compute_aspect_viewport(1280, 720, 1920, 1080),
            AspectViewport {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }
        );

        // 16:9 (1280x720) into 21:9 ultrawide (2560x1080): centered pillarbox.
        assert_eq!(
            compute_aspect_viewport(1280, 720, 2560, 1080),
            AspectViewport {
                x: 320,
                y: 0,
                width: 1920,
                height: 1080,
            }
        );

        // 16:9 (1280x720) into 16:10 (1920x1200): centered letterbox.
        assert_eq!(
            compute_aspect_viewport(1280, 720, 1920, 1200),
            AspectViewport {
                x: 0,
                y: 60,
                width: 1920,
                height: 1080,
            }
        );
    }

    #[test]
    fn invalid_inputs_fall_back_safely() {
        let cfg = ResolutionConfig::from_parts(
            &ResolutionEnv {
                force_720p: Some("garbage"),
                render_width: Some("999999"),
                render_height: Some("0"),
                output_width: Some("-5"),
                output_height: Some("abc"),
                scale_filter: Some("unknown"),
                display_mode: Some("invalid"),
            },
            false,
        );
        assert!(cfg.force_720p);
        assert_eq!((cfg.render_width, cfg.render_height), (1280, 720));
        assert_eq!(cfg.output_size(1280, 720), (1280, 720));
        assert_eq!(cfg.filter, ScalingFilter::Linear);
    }
}
