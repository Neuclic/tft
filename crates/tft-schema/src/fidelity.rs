//! Fidelity audit tags and counters for cross-season data pack verification.

use serde::{Deserialize, Serialize};

/// Implementation fidelity status for a champion, item, trait, or augment definition.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Fidelity {
    /// Fully verified against official patch mechanics and G5 calibration.
    Exact,
    /// Functional approximation pending full G5 calibration or specialized hook refinement.
    #[default]
    Approx,
    /// Placeholder skeleton awaiting detailed mechanics implementation.
    Todo,
}

/// Aggregated audit counters across `exact`, `approx`, and `todo` entries.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FidelitySummary {
    pub exact: usize,
    pub approx: usize,
    pub todo: usize,
}

impl FidelitySummary {
    /// Increments the counter matching `fidelity`.
    #[inline]
    pub fn record(&mut self, fidelity: Fidelity) {
        match fidelity {
            Fidelity::Exact => self.exact += 1,
            Fidelity::Approx => self.approx += 1,
            Fidelity::Todo => self.todo += 1,
        }
    }

    /// Adds all counts from `other` into `self`.
    #[inline]
    pub fn merge(&mut self, other: &FidelitySummary) {
        self.exact += other.exact;
        self.approx += other.approx;
        self.todo += other.todo;
    }

    /// Total number of audited entries.
    #[inline]
    pub const fn total(&self) -> usize {
        self.exact + self.approx + self.todo
    }

    /// Fraction of entries marked `exact` in `[0.0, 1.0]`. Returns `0.0` if empty.
    #[inline]
    pub fn exact_ratio(&self) -> f32 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            self.exact as f32 / total as f32
        }
    }
}
