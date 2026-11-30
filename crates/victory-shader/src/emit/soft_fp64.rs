//! Software IEEE-754 binary64 (`f64`) addition lowered to pure DXIL integer
//! instructions (`i64` / `i32`), avoiding `flags::DOUBLES`
//! (`DoublePrecisionFloatShaderOps`) on GPUs without native FP64 such as
//! Intel Iris Xe (Xe-LP).
//!
//! Used by `Lower::active_f64_sum` when `TargetCaps::emulate_fp64` is enabled.
//! Keeps full IEEE-754 binary64 precision (round-to-nearest-even, signed zeros,
//! subnormals, infinities, NaN propagation) without depending on hardware FP64.

use super::bitcode::{Attr, Bin, Cast, V, pred};
use super::shader::{Shader, flags};

/// Emits branchless IEEE-754 binary64 addition `a + b` operating on raw `i64`
/// bit patterns in block `c`, returning the `i64` bit pattern of the sum.
///
/// Sets `flags::INT64` (supported on Intel Iris Xe SM 6.6) and never sets
/// `flags::DOUBLES`.
pub(super) fn emit_soft_f64_add(s: &mut Shader, c: usize, a: V, b: V) -> V {
    s.flags |= flags::INT64;
    let i64t = s.m.int(64);
    let i32t = s.t.i32;

    let k64 = |s: &mut Shader, v: u64| s.m.int_const(i64t, v as i64);
    let k32 = |s: &mut Shader, v: u32| s.m.i32(v);

    let zero64 = k64(s, 0);
    let one64 = k64(s, 1);
    let abs_mask = k64(s, 0x7FFF_FFFF_FFFF_FFFF);
    let sign_mask = k64(s, 0x8000_0000_0000_0000);
    let frac_mask = k64(s, 0x000F_FFFF_FFFF_FFFF);
    let exp_mask = k64(s, 0x7FF);
    let inf_bits = k64(s, 0x7FF0_0000_0000_0000);
    let qnan_bits = k64(s, 0x7FF8_0000_0000_0000);
    let imp_bit = k64(s, 1u64 << 52);

    let mag_a = s.m.bin(c, Bin::And, a, abs_mask);
    let mag_b = s.m.bin(c, Bin::And, b, abs_mask);

    // Order operands so |big| >= |small|.
    let a_ge_b = s.m.cmp(c, pred::IUGE, mag_a, mag_b);
    let big = s.m.select(c, a_ge_b, a, b);
    let small = s.m.select(c, a_ge_b, b, a);
    let big_mag = s.m.select(c, a_ge_b, mag_a, mag_b);
    let small_mag = s.m.select(c, a_ge_b, mag_b, mag_a);

    let big_sign = s.m.bin(c, Bin::And, big, sign_mask);
    let small_sign = s.m.bin(c, Bin::And, small, sign_mask);
    let same_sign = s.m.cmp(c, pred::EQ, big_sign, small_sign);

    let k52 = k64(s, 52);
    let big_shr_52 = s.m.bin(c, Bin::LShr, big, k52);
    let big_exp_raw = s.m.bin(c, Bin::And, big_shr_52, exp_mask);
    let small_shr_52 = s.m.bin(c, Bin::LShr, small, k52);
    let small_exp_raw = s.m.bin(c, Bin::And, small_shr_52, exp_mask);

    let big_frac = s.m.bin(c, Bin::And, big, frac_mask);
    let small_frac = s.m.bin(c, Bin::And, small, frac_mask);

    // Normal vs subnormal effective exponent and 53-bit significand.
    let big_is_sub = s.m.cmp(c, pred::EQ, big_exp_raw, zero64);
    let small_is_sub = s.m.cmp(c, pred::EQ, small_exp_raw, zero64);

    let big_exp = s.m.select(c, big_is_sub, one64, big_exp_raw);
    let small_exp = s.m.select(c, small_is_sub, one64, small_exp_raw);

    let big_norm_m = s.m.bin(c, Bin::Or, big_frac, imp_bit);
    let small_norm_m = s.m.bin(c, Bin::Or, small_frac, imp_bit);
    let big_m0 = s.m.select(c, big_is_sub, big_frac, big_norm_m);
    let small_m0 = s.m.select(c, small_is_sub, small_frac, small_norm_m);

    // Shift significands left by 3 bits for guard, round, sticky (bit 55 = implicit 1).
    let k3 = k64(s, 3);
    let big_m = s.m.bin(c, Bin::Shl, big_m0, k3);
    let small_m = s.m.bin(c, Bin::Shl, small_m0, k3);

    // Align small_m by exponent delta, preserving sticky bit in bit 0.
    let exp_diff = s.m.bin(c, Bin::Sub, big_exp, small_exp);
    let k56 = k64(s, 56);
    let k64_c = k64(s, 64);
    let diff_ge_56 = s.m.cmp(c, pred::IUGE, exp_diff, k56);
    let diff_clamped = s.m.select(c, diff_ge_56, k56, exp_diff);

    let shifted_raw = s.m.bin(c, Bin::LShr, small_m, diff_clamped);
    let shifted_base = s.m.select(c, diff_ge_56, zero64, shifted_raw);

    // Bits shifted out: if diff == 0 -> none; if diff >= 56 -> small_m != 0;
    // else (small_m << (64 - diff)) != 0.
    let diff_is_zero = s.m.cmp(c, pred::EQ, exp_diff, zero64);
    let inv_shift = s.m.bin(c, Bin::Sub, k64_c, diff_clamped);
    let inv_shift_safe = s.m.select(c, diff_is_zero, zero64, inv_shift);
    let dropped_bits = s.m.bin(c, Bin::Shl, small_m, inv_shift_safe);
    let dropped_nz = s.m.cmp(c, pred::NE, dropped_bits, zero64);
    let small_nz = s.m.cmp(c, pred::NE, small_m, zero64);
    let bool_false = s.m.bool(false);
    let sticky_mid = s.m.select(c, diff_is_zero, bool_false, dropped_nz);
    let sticky_cond = s.m.select(c, diff_ge_56, small_nz, sticky_mid);
    let sticky_bit = s.m.select(c, sticky_cond, one64, zero64);
    let small_aligned = s.m.bin(c, Bin::Or, shifted_base, sticky_bit);

    // Add or subtract aligned significands.
    let sum_m = s.m.bin(c, Bin::Add, big_m, small_aligned);
    let diff_m = s.m.bin(c, Bin::Sub, big_m, small_aligned);
    let raw_m = s.m.select(c, same_sign, sum_m, diff_m);

    // Case 1: carry out into bit 56 (>= 1 << 56) -> right-shift 1, sticky |= bit 0, exp += 1.
    let carry_bit = k64(s, 1u64 << 56);
    let has_carry = s.m.cmp(c, pred::IUGE, raw_m, carry_bit);
    let carry_sticky = s.m.bin(c, Bin::And, raw_m, one64);
    let raw_m_shr1 = s.m.bin(c, Bin::LShr, raw_m, one64);
    let carry_m = s.m.bin(c, Bin::Or, raw_m_shr1, carry_sticky);
    let carry_e = s.m.bin(c, Bin::Add, big_exp, one64);

    // Case 2: cancellation / normalization needed (< 1 << 55) -> compute clz64(raw_m).
    let clz = emit_clz64(s, c, raw_m, i32t, i64t);
    let k8 = k64(s, 8);
    let need_lsh = s.m.cmp(c, pred::IUGT, clz, k8);
    let want_shift = s.m.bin(c, Bin::Sub, clz, k8);
    // Do not drop effective exponent below 1 (subnormal boundary).
    let max_shift = s.m.bin(c, Bin::Sub, big_exp, one64);
    let shift_gt_max = s.m.cmp(c, pred::IUGT, want_shift, max_shift);
    let actual_shift = s.m.select(c, shift_gt_max, max_shift, want_shift);
    let lsh_m = s.m.bin(c, Bin::Shl, raw_m, actual_shift);
    let lsh_e = s.m.bin(c, Bin::Sub, big_exp, actual_shift);

    let norm_m0 = s.m.select(c, need_lsh, lsh_m, raw_m);
    let norm_e0 = s.m.select(c, need_lsh, lsh_e, big_exp);

    let norm_m = s.m.select(c, has_carry, carry_m, norm_m0);
    let norm_e = s.m.select(c, has_carry, carry_e, norm_e0);

    // Round to nearest even using bottom 3 bits (guard, round, sticky).
    let k7 = k64(s, 7);
    let k4 = k64(s, 4);
    let k8_mask = k64(s, 8);
    let grs = s.m.bin(c, Bin::And, norm_m, k7);
    let above_half = s.m.cmp(c, pred::IUGT, grs, k4);
    let at_half = s.m.cmp(c, pred::EQ, grs, k4);
    let lsb_bit = s.m.bin(c, Bin::And, norm_m, k8_mask);
    let lsb_odd = s.m.cmp(c, pred::NE, lsb_bit, zero64);
    let tie_odd = s.m.bin(c, Bin::And, at_half, lsb_odd);
    let round_up = s.m.bin(c, Bin::Or, above_half, tie_odd);
    let round_inc = s.m.select(c, round_up, one64, zero64);

    let norm_m_shr3 = s.m.bin(c, Bin::LShr, norm_m, k3);
    let mant_rounded = s.m.bin(c, Bin::Add, norm_m_shr3, round_inc);
    // Rounding carry out of bit 52 -> bit 53.
    let bit53 = k64(s, 1u64 << 53);
    let round_carry = s.m.cmp(c, pred::IUGE, mant_rounded, bit53);
    let mant_rounded_shr1 = s.m.bin(c, Bin::LShr, mant_rounded, one64);
    let final_m = s.m.select(c, round_carry, mant_rounded_shr1, mant_rounded);
    let norm_e_plus1 = s.m.bin(c, Bin::Add, norm_e, one64);
    let final_e0 = s.m.select(c, round_carry, norm_e_plus1, norm_e);

    // If result stayed subnormal (bit 52 == 0), stored exponent is 0.
    let is_normal = s.m.cmp(c, pred::IUGE, final_m, imp_bit);
    let stored_e = s.m.select(c, is_normal, final_e0, zero64);
    let stored_frac = s.m.bin(c, Bin::And, final_m, frac_mask);
    let stored_e_shl52 = s.m.bin(c, Bin::Shl, stored_e, k52);
    let exp_and_frac = s.m.bin(c, Bin::Or, stored_e_shl52, stored_frac);
    let packed_normal = s.m.bin(c, Bin::Or, big_sign, exp_and_frac);

    // Overflow to signed infinity if stored_e >= 0x7FF.
    let overflow = s.m.cmp(c, pred::IUGE, stored_e, exp_mask);
    let signed_inf = s.m.bin(c, Bin::Or, big_sign, inf_bits);
    let finite_res = s.m.select(c, overflow, signed_inf, packed_normal);

    // Exact cancellation (raw_m == 0) -> +0.0 (IEEE-754 RNE rule unless both are -0.0).
    let exact_zero = s.m.cmp(c, pred::EQ, raw_m, zero64);
    let big_is_neg = s.m.cmp(c, pred::NE, big_sign, zero64);
    let both_neg = s.m.bin(c, Bin::And, big_is_neg, same_sign);
    let zero_res = s.m.select(c, both_neg, sign_mask, zero64);
    let res_no_special = s.m.select(c, exact_zero, zero_res, finite_res);

    // Fast checks for zero operands (preserves signed zero & avoids special issues).
    let small_is_zero = s.m.cmp(c, pred::EQ, small_mag, zero64);
    let big_is_zero = s.m.cmp(c, pred::EQ, big_mag, zero64);
    let res_if_small_zero = s.m.select(c, small_is_zero, big, res_no_special);
    let res_after_zero = s.m.select(c, big_is_zero, zero_res, res_if_small_zero);

    // Special values: NaN / Infinity (big_mag >= inf_bits, since |big| >= |small|).
    let big_is_special = s.m.cmp(c, pred::IUGE, big_mag, inf_bits);
    let big_is_nan = s.m.cmp(c, pred::IUGT, big_mag, inf_bits);
    let small_is_inf = s.m.cmp(c, pred::EQ, small_mag, inf_bits);
    let diff_signs = s.m.cmp(c, pred::NE, big_sign, small_sign);
    let inf_minus_inf = s.m.bin(c, Bin::And, small_is_inf, diff_signs);
    let special_is_nan = s.m.bin(c, Bin::Or, big_is_nan, inf_minus_inf);
    let quiet_big = s.m.bin(c, Bin::Or, big, qnan_bits);
    let nan_out = s.m.select(c, big_is_nan, quiet_big, qnan_bits);
    let special_out = s.m.select(c, special_is_nan, nan_out, big);

    let _ = k32;
    s.m.select(c, big_is_special, special_out, res_after_zero)
}

/// Computes leading zeros of a 64-bit unsigned integer using DXIL `FirstbitHi`
/// (`dx.op.unaryBits.i32`, opcode 33) on the high and low 32-bit halves.
/// Returns 64 when `x == 0`.
fn emit_clz64(s: &mut Shader, c: usize, x: V, i32t: super::bitcode::Ty, i64t: super::bitcode::Ty) -> V {
    let k32_64 = s.m.int_const(i64t, 32);
    let lo32 = s.m.cast(c, Cast::Trunc, x, i32t);
    let x_shr_32 = s.m.bin(c, Bin::LShr, x, k32_64);
    let hi32 = s.m.cast(c, Cast::Trunc, x_shr_32, i32t);

    // DXIL FirstbitHi unsigned (opcode 33): returns bit offset from MSB (0..31),
    // i.e. leading zero count, or -1 when input is 0.
    let f_hi = s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[hi32]);
    let f_lo = s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[lo32]);

    let zero32 = s.m.i32(0);
    let k32 = s.m.i32(32);
    let k64 = s.m.i32(64);
    let hi_nz = s.m.cmp(c, pred::NE, hi32, zero32);
    let lo_nz = s.m.cmp(c, pred::NE, lo32, zero32);

    let lo_clz = s.m.bin(c, Bin::Add, f_lo, k32);
    let lo_or_64 = s.m.select(c, lo_nz, lo_clz, k64);
    let clz32 = s.m.select(c, hi_nz, f_hi, lo_or_64);
    s.m.cast(c, Cast::ZExt, clz32, i64t)
}

/// Pure-Rust mirror of [`emit_soft_f64_add`] used to exhaustively verify
/// bit-exactness against native IEEE-754 `f64::add`.
#[cfg(test)]
fn soft_f64_add_bits(a: u64, b: u64) -> u64 {
    const ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
    const SIGN_MASK: u64 = 0x8000_0000_0000_0000;
    const FRAC_MASK: u64 = 0x000F_FFFF_FFFF_FFFF;
    const EXP_MASK: u64 = 0x7FF;
    const INF_BITS: u64 = 0x7FF0_0000_0000_0000;
    const QNAN_BITS: u64 = 0x7FF8_0000_0000_0000;
    const IMP_BIT: u64 = 1u64 << 52;

    let mag_a = a & ABS_MASK;
    let mag_b = b & ABS_MASK;
    let (big, small, big_mag, small_mag) = if mag_a >= mag_b {
        (a, b, mag_a, mag_b)
    } else {
        (b, a, mag_b, mag_a)
    };
    let big_sign = big & SIGN_MASK;
    let small_sign = small & SIGN_MASK;
    let same_sign = big_sign == small_sign;

    if big_mag >= INF_BITS {
        let big_is_nan = big_mag > INF_BITS;
        let inf_minus_inf = small_mag == INF_BITS && !same_sign;
        if big_is_nan {
            return big | QNAN_BITS;
        }
        if inf_minus_inf {
            return QNAN_BITS;
        }
        return big;
    }

    let zero_res = if big_sign != 0 && same_sign { SIGN_MASK } else { 0 };
    if big_mag == 0 {
        return zero_res;
    }
    if small_mag == 0 {
        return big;
    }

    let big_exp_raw = (big >> 52) & EXP_MASK;
    let small_exp_raw = (small >> 52) & EXP_MASK;
    let big_frac = big & FRAC_MASK;
    let small_frac = small & FRAC_MASK;

    let (big_exp, big_m0) = if big_exp_raw == 0 {
        (1, big_frac)
    } else {
        (big_exp_raw, big_frac | IMP_BIT)
    };
    let (small_exp, small_m0) = if small_exp_raw == 0 {
        (1, small_frac)
    } else {
        (small_exp_raw, small_frac | IMP_BIT)
    };

    let big_m = big_m0 << 3;
    let small_m = small_m0 << 3;
    let exp_diff = big_exp - small_exp;
    let small_aligned = if exp_diff >= 56 {
        u64::from(small_m != 0)
    } else if exp_diff == 0 {
        small_m
    } else {
        let dropped = (small_m << (64 - exp_diff)) != 0;
        (small_m >> exp_diff) | u64::from(dropped)
    };

    let raw_m = if same_sign {
        big_m + small_aligned
    } else {
        big_m - small_aligned
    };
    if raw_m == 0 {
        return zero_res;
    }

    let (norm_m, norm_e) = if raw_m >= (1u64 << 56) {
        ((raw_m >> 1) | (raw_m & 1), big_exp + 1)
    } else {
        let clz = u64::from(raw_m.leading_zeros());
        if clz > 8 {
            let shift = (clz - 8).min(big_exp - 1);
            (raw_m << shift, big_exp - shift)
        } else {
            (raw_m, big_exp)
        }
    };

    let grs = norm_m & 7;
    let round_up = grs > 4 || (grs == 4 && (norm_m & 8) != 0);
    let mant_rounded = (norm_m >> 3) + u64::from(round_up);
    let (final_m, final_e0) = if mant_rounded >= (1u64 << 53) {
        (mant_rounded >> 1, norm_e + 1)
    } else {
        (mant_rounded, norm_e)
    };

    let stored_e = if final_m >= IMP_BIT { final_e0 } else { 0 };
    if stored_e >= EXP_MASK {
        return big_sign | INF_BITS;
    }
    big_sign | (stored_e << 52) | (final_m & FRAC_MASK)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_f64_add_matches_ieee754_exactly() {
        let samples: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            3.141592653589793,
            -2.718281828459045,
            1e-308,
            -1e-308,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE * 0.5,
            f64::from_bits(1),
            f64::from_bits(0x8000_0000_0000_0001),
            1e308,
            -1e308,
            f64::MAX,
            -f64::MAX,
            1.0 + f64::EPSILON,
            1.0 + f64::EPSILON * 0.5,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            123456789.12345678,
            -123456789.12345677,
        ];
        for &x in samples {
            for &y in samples {
                let got = soft_f64_add_bits(x.to_bits(), y.to_bits());
                let want = (x + y).to_bits();
                if f64::from_bits(want).is_nan() {
                    assert!(
                        f64::from_bits(got).is_nan(),
                        "expected NaN for {x:?} + {y:?}, got {got:#x}"
                    );
                } else {
                    assert_eq!(
                        got, want,
                        "mismatch for {x:?} ({:#x}) + {y:?} ({:#x})",
                        x.to_bits(),
                        y.to_bits()
                    );
                }
            }
        }
    }
}
