//! Deterministic SplitMix64 PRNG for macro environment sampling (zero external RNG dependencies).

/// Fast, bit-exact deterministic PRNG (`SplitMix64`) used exclusively inside `tft-macro-env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacroRng {
    state: u64,
}

impl MacroRng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        // Mix seed once so seed=0 has full entropy immediately.
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn state(&self) -> u64 {
        self.state
    }

    #[inline]
    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32_01(&mut self) -> f32 {
        let top24 = (self.next_u64() >> 40) as u32;
        (top24 as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Returns a uniform integer in `0..bound` (returns `0` if `bound == 0`).
    #[inline]
    pub fn gen_range_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Picks an index proportional to non-negative `weights`. Returns `None` if total weight <= 0.
    pub fn weighted_pick(&mut self, weights: &[f32]) -> Option<usize> {
        let total: f32 = weights.iter().copied().filter(|w| *w > 0.0).sum();
        if total <= 0.0 || !total.is_finite() {
            return None;
        }
        let mut target = self.next_f32_01() * total;
        let mut last_pos = None;
        for (idx, &w) in weights.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            last_pos = Some(idx);
            if target < w {
                return Some(idx);
            }
            target -= w;
        }
        last_pos
    }
}
