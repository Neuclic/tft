//! Deterministic SplitMix64 PRNG, global gradient clipping, and decoupled AdamW optimizer.

/// Deterministic SplitMix64 PRNG for parameter initialization and stochastic action sampling.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f32_open01(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        ((u as f32) + 0.5) / ((1u32 << 24) as f32)
    }

    /// Uniform float in `[-bound, bound]`.
    #[inline]
    pub fn next_uniform(&mut self, bound: f32) -> f32 {
        (self.next_f32_open01() * 2.0 - 1.0) * bound
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32_open01().max(1e-7);
        let u2 = self.next_f32_open01();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// Decoupled AdamW optimizer state over a flat parameter layout.
#[derive(Clone, Debug)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub decay_mask: Vec<bool>,
    pub adam_step: u64,
    pub lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
}

impl AdamWState {
    pub fn new(decay_mask: Vec<bool>, lr: f32, weight_decay: f32) -> Self {
        let n = decay_mask.len();
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            decay_mask,
            adam_step: 0,
            lr,
            weight_decay,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }

    /// Resets first and second moments and bias-correction step counter (e.g. on patch hot-migration).
    pub fn reset_moments(&mut self) {
        self.m.fill(0.0);
        self.v.fill(0.0);
        self.adam_step = 0;
    }

    /// Computes global L2 gradient norm, clips gradients in-place if `max_norm > 0.0`,
    /// applies one decoupled AdamW step to `params`, and returns the pre-clip L2 gradient norm.
    pub fn step(
        &mut self,
        params: &mut [f32],
        grads: &mut [f32],
        lr_override: Option<f32>,
        grad_clip: f32,
    ) -> f32 {
        debug_assert_eq!(params.len(), grads.len());
        debug_assert_eq!(params.len(), self.m.len());

        // Compute pre-clip global L2 norm in f64 for accumulation stability.
        let mut sq_sum = 0.0f64;
        for &g in grads.iter() {
            let gf = if g.is_finite() { g as f64 } else { 0.0 };
            sq_sum += gf * gf;
        }
        let grad_norm = sq_sum.sqrt() as f32;

        // Sanitize non-finite grads and clip globally.
        let clip_scale = if grad_clip > 0.0 && grad_norm > grad_clip && grad_norm.is_finite() {
            grad_clip / (grad_norm + 1e-6)
        } else {
            1.0
        };

        self.adam_step = self.adam_step.saturating_add(1);
        let t = self.adam_step as f64;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let one_m_b1 = 1.0 - b1;
        let one_m_b2 = 1.0 - b2;
        let bc1 = (1.0 - (b1 as f64).powf(t)) as f32;
        let bc2 = (1.0 - (b2 as f64).powf(t)) as f32;

        let lr = lr_override.unwrap_or(self.lr);
        let wd = self.weight_decay;
        let eps = self.eps;

        for i in 0..params.len() {
            let raw_g = grads[i];
            let g = if raw_g.is_finite() {
                raw_g * clip_scale
            } else {
                0.0
            };

            let mi = b1 * self.m[i] + one_m_b1 * g;
            let vi = b2 * self.v[i] + one_m_b2 * g * g;
            self.m[i] = mi;
            self.v[i] = vi;

            let mut p = params[i];
            if self.decay_mask[i] && wd > 0.0 {
                p -= lr * wd * p;
            }
            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            p -= lr * m_hat / (v_hat.sqrt() + eps);
            params[i] = p;
        }

        grad_norm
    }
}
