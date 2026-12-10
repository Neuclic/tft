//! Stateless per-unit counter-based RNG using SplitMix64 avalanche mixing.

/// Logical domain channel for counter-addressed RNG queries.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum RngChannel {
    /// Critical strike rolls.
    Crit = 0,
    /// Tie-breaking equal-priority target selections.
    Target = 1,
    /// Effect procs and miscellaneous per-unit random choices.
    Effect = 2,
    /// Spatial tie-breaking when multiple units contend for the same tile on the same tick.
    Spatial = 3,
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Statelessly computes a deterministic 64-bit pseudo-random value addressed by
/// `(match_seed, channel, key, counter)`.
#[inline]
pub const fn rand_u64(match_seed: u64, channel: RngChannel, key: u64, counter: u64) -> u64 {
    let ch = (channel as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let h1 = splitmix64(match_seed ^ ch);
    let h2 = splitmix64(h1 ^ key.wrapping_mul(0xA076_1D64_78BD_642F));
    splitmix64(h2 ^ counter)
}

/// Statelessly computes a uniform `f32` in `[0.0, 1.0)` from 24 high bits.
#[inline]
pub fn rand_f32_01(match_seed: u64, channel: RngChannel, key: u64, counter: u64) -> f32 {
    (rand_u64(match_seed, channel, key, counter) >> 40) as f32 * (1.0 / 16_777_216.0)
}
