//! Deterministic IEEE-754 f32 Stat-Conditioned Entity Transformer (`[75, 32]` -> 2-step
//! Autoregressive Parameterized Pointer Action Head + Critic Value + Winrate Head) with exact
//! analytic backpropagation, Rayon-parallel deterministic batch forward/backward, and AdamW.

use crate::config::{
    EntityTransformerConfig, NnError, ACTION_MASK_LEN, BENCH_SLOTS, BLUE_BOARD_SLOTS,
    ILLEGAL_LOGIT, ITEM_SLOTS, MASK_ACTION_TYPE_OFFSET, MASK_BUY_SHOP_OFFSET,
    MASK_COLLECT_ORB_OFFSET, MASK_ITEM_DST_OFFSET, MASK_ITEM_SRC_OFFSET, MASK_MOVE_DST_OFFSET,
    MASK_MOVE_SRC_OFFSET, MASK_PICK_MODAL_OFFSET, MASK_SELL_SLOT_OFFSET, MODAL_SLOTS,
    NUM_ACTION_TYPES, NUM_TOKENS, OBS_FLAT_LEN, ORB_SLOTS, SHOP_SLOTS, STAT_FEATURE_COL_END,
    STAT_FEATURE_COL_START, TOKEN_DIM, TOK_BENCH_START, TOK_BOARD_END, TOK_BOARD_START,
    TOK_ITEM_START, TOK_MODAL_START, TOK_ORB_START, TOK_SHOP_START, UNIT_SLOTS,
};
use crate::optim::{AdamWState, SplitMix64};
use rayon::prelude::*;
use std::ops::Range;
use std::time::Instant;

const LN_EPS: f32 = 1e-5;
const GELU_SQRT_2_OVER_PI: f32 = 0.7978845608028654;
const GELU_COEFF: f32 = 0.044715;
const DETERMINISTIC_CHUNK_SIZE: usize = 8;

/// Parameter slice offsets for one Transformer encoder block.
#[derive(Clone, Debug)]
pub struct LayerLayout {
    pub ln1_g: Range<usize>,
    pub ln1_b: Range<usize>,
    pub wq: Range<usize>,
    pub bq: Range<usize>,
    pub wk: Range<usize>,
    pub bk: Range<usize>,
    pub wv: Range<usize>,
    pub bv: Range<usize>,
    pub wo: Range<usize>,
    pub bo: Range<usize>,
    pub ln2_g: Range<usize>,
    pub ln2_b: Range<usize>,
    pub ff1_w: Range<usize>,
    pub ff1_b: Range<usize>,
    pub ff2_w: Range<usize>,
    pub ff2_b: Range<usize>,
}

/// Parameter slice offsets for a single-step pointer head (`q_w`, `q_b`, `k_w`).
#[derive(Clone, Debug)]
pub struct PointerHeadLayout {
    pub q_w: Range<usize>,
    pub q_b: Range<usize>,
    pub k_w: Range<usize>,
}

/// Parameter slice offsets for a source-conditioned second-step pointer head.
#[derive(Clone, Debug)]
pub struct CondPointerHeadLayout {
    pub q_cond_w: Range<usize>,
    pub q_src_w: Range<usize>,
    pub q_b: Range<usize>,
    pub k_w: Range<usize>,
}

/// Complete contiguous flat parameter layout for `EntityTransformer`.
#[derive(Clone, Debug)]
pub struct ParamLayout {
    pub in_proj_w: Range<usize>,
    pub in_proj_b: Range<usize>,
    pub slot_emb: Range<usize>,
    pub layers: Vec<LayerLayout>,
    pub final_ln_g: Range<usize>,
    pub final_ln_b: Range<usize>,
    pub global_w: Range<usize>,
    pub global_b: Range<usize>,
    pub act_type_w: Range<usize>,
    pub act_type_b: Range<usize>,
    pub act_type_emb: Range<usize>,
    pub unit_slot_emb: Range<usize>,
    pub ptr_shop: PointerHeadLayout,
    pub ptr_modal: PointerHeadLayout,
    pub ptr_sell: PointerHeadLayout,
    pub ptr_move_src: PointerHeadLayout,
    pub ptr_move_dst: CondPointerHeadLayout,
    pub ptr_item_src: PointerHeadLayout,
    pub ptr_item_dst: CondPointerHeadLayout,
    pub ptr_orb: PointerHeadLayout,
    pub val_w1: Range<usize>,
    pub val_b1: Range<usize>,
    pub val_w2: Range<usize>,
    pub val_b2: Range<usize>,
    pub wr_w: Range<usize>,
    pub wr_b: Range<usize>,
    pub total_params: usize,
    pub named_slices: Vec<(String, Range<usize>, bool)>,
}

impl ParamLayout {
    pub fn build(cfg: &EntityTransformerConfig) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        let mut cursor = 0usize;
        let mut named = Vec::new();

        let mut alloc = |name: String, len: usize, decay: bool| -> Range<usize> {
            let r = cursor..(cursor + len);
            cursor += len;
            named.push((name, r.clone(), decay));
            r
        };

        let in_proj_w = alloc("in_proj_w".into(), d * TOKEN_DIM, true);
        let in_proj_b = alloc("in_proj_b".into(), d, false);
        let slot_emb = alloc("slot_emb".into(), NUM_TOKENS * d, true);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(LayerLayout {
                ln1_g: alloc(format!("layers.{l}.ln1_g"), d, false),
                ln1_b: alloc(format!("layers.{l}.ln1_b"), d, false),
                wq: alloc(format!("layers.{l}.wq"), d * d, true),
                bq: alloc(format!("layers.{l}.bq"), d, false),
                wk: alloc(format!("layers.{l}.wk"), d * d, true),
                bk: alloc(format!("layers.{l}.bk"), d, false),
                wv: alloc(format!("layers.{l}.wv"), d * d, true),
                bv: alloc(format!("layers.{l}.bv"), d, false),
                wo: alloc(format!("layers.{l}.wo"), d * d, true),
                bo: alloc(format!("layers.{l}.bo"), d, false),
                ln2_g: alloc(format!("layers.{l}.ln2_g"), d, false),
                ln2_b: alloc(format!("layers.{l}.ln2_b"), d, false),
                ff1_w: alloc(format!("layers.{l}.ff1_w"), f * d, true),
                ff1_b: alloc(format!("layers.{l}.ff1_b"), f, false),
                ff2_w: alloc(format!("layers.{l}.ff2_w"), d * f, true),
                ff2_b: alloc(format!("layers.{l}.ff2_b"), d, false),
            });
        }

        let final_ln_g = alloc("final_ln_g".into(), d, false);
        let final_ln_b = alloc("final_ln_b".into(), d, false);
        let global_w = alloc("global_w".into(), d * (2 * d), true);
        let global_b = alloc("global_b".into(), d, false);
        let act_type_w = alloc("act_type_w".into(), NUM_ACTION_TYPES * d, true);
        let act_type_b = alloc("act_type_b".into(), NUM_ACTION_TYPES, false);
        let act_type_emb = alloc("act_type_emb".into(), NUM_ACTION_TYPES * d, true);
        let unit_slot_emb = alloc("unit_slot_emb".into(), UNIT_SLOTS * d, true);

        let ptr_shop_fn = |prefix: &str,
                           cursor: &mut usize,
                           named: &mut Vec<(String, Range<usize>, bool)>|
         -> PointerHeadLayout {
            let mut a = |name: String, len: usize, decay: bool| {
                let r = *cursor..(*cursor + len);
                *cursor += len;
                named.push((name, r.clone(), decay));
                r
            };
            PointerHeadLayout {
                q_w: a(format!("{prefix}.q_w"), d * d, true),
                q_b: a(format!("{prefix}.q_b"), d, false),
                k_w: a(format!("{prefix}.k_w"), d * d, true),
            }
        };
        let cond_ptr_fn = |prefix: &str,
                           cursor: &mut usize,
                           named: &mut Vec<(String, Range<usize>, bool)>|
         -> CondPointerHeadLayout {
            let mut a = |name: String, len: usize, decay: bool| {
                let r = *cursor..(*cursor + len);
                *cursor += len;
                named.push((name, r.clone(), decay));
                r
            };
            CondPointerHeadLayout {
                q_cond_w: a(format!("{prefix}.q_cond_w"), d * d, true),
                q_src_w: a(format!("{prefix}.q_src_w"), d * d, true),
                q_b: a(format!("{prefix}.q_b"), d, false),
                k_w: a(format!("{prefix}.k_w"), d * d, true),
            }
        };

        let ptr_shop = ptr_shop_fn("ptr_shop", &mut cursor, &mut named);
        let ptr_modal = ptr_shop_fn("ptr_modal", &mut cursor, &mut named);
        let ptr_sell = ptr_shop_fn("ptr_sell", &mut cursor, &mut named);
        let ptr_move_src = ptr_shop_fn("ptr_move_src", &mut cursor, &mut named);
        let ptr_move_dst = cond_ptr_fn("ptr_move_dst", &mut cursor, &mut named);
        let ptr_item_src = ptr_shop_fn("ptr_item_src", &mut cursor, &mut named);
        let ptr_item_dst = cond_ptr_fn("ptr_item_dst", &mut cursor, &mut named);
        let ptr_orb = ptr_shop_fn("ptr_orb", &mut cursor, &mut named);

        let mut alloc2 = |name: String, len: usize, decay: bool| -> Range<usize> {
            let r = cursor..(cursor + len);
            cursor += len;
            named.push((name, r.clone(), decay));
            r
        };
        let val_w1 = alloc2("val_w1".into(), d * d, true);
        let val_b1 = alloc2("val_b1".into(), d, false);
        let val_w2 = alloc2("val_w2".into(), d, true);
        let val_b2 = alloc2("val_b2".into(), 1, false);
        let wr_w = alloc2("wr_w".into(), d, true);
        let wr_b = alloc2("wr_b".into(), 1, false);

        Self {
            in_proj_w,
            in_proj_b,
            slot_emb,
            layers,
            final_ln_g,
            final_ln_b,
            global_w,
            global_b,
            act_type_w,
            act_type_b,
            act_type_emb,
            unit_slot_emb,
            ptr_shop,
            ptr_modal,
            ptr_sell,
            ptr_move_src,
            ptr_move_dst,
            ptr_item_src,
            ptr_item_dst,
            ptr_orb,
            val_w1,
            val_b1,
            val_w2,
            val_b2,
            wr_w,
            wr_b,
            total_params: cursor,
            named_slices: named,
        }
    }

    pub fn decay_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.total_params];
        for (_, range, decay) in &self.named_slices {
            for m in &mut mask[range.clone()] {
                *m = *decay;
            }
        }
        mask
    }
}

/// Output of single-sample action selection.
#[derive(Clone, Debug)]
pub struct SelectActionOutput {
    pub action: (u8, u8, u8),
    pub log_prob: f32,
    pub value: f32,
    pub entropy: f32,
    pub winrate_pred: f32,
    pub latency_ms: f32,
}

/// Output of batch action selection.
#[derive(Clone, Debug)]
pub struct SelectActionBatchOutput {
    pub actions: Vec<(u8, u8, u8)>,
    pub log_probs: Vec<f32>,
    pub values: Vec<f32>,
    pub entropies: Vec<f32>,
    pub winrate_preds: Vec<f32>,
}

/// Output of batch action evaluation.
#[derive(Clone, Debug)]
pub struct EvaluateActionsOutput {
    pub log_probs: Vec<f32>,
    pub values: Vec<f32>,
    pub entropies: Vec<f32>,
    pub winrate_preds: Vec<f32>,
}

/// Metrics returned by `bc_train_step`.
#[derive(Clone, Debug)]
pub struct BcStepMetrics {
    pub loss: f32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub top1_acc: f32,
    pub type_acc: f32,
    pub entropy: f32,
    pub grad_norm: f32,
}

/// Metrics returned by `ppo_train_step`.
#[derive(Clone, Debug)]
pub struct PpoStepMetrics {
    pub total_loss: f32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub bc_kl: f32,
    pub clip_frac: f32,
    pub grad_norm: f32,
}

/// Summary returned by CardsFormer `hot_migrate_patch`.
#[derive(Clone, Debug)]
pub struct PatchMigrationReport {
    pub old_patch: String,
    pub new_patch: String,
    pub old_vocab_hash: String,
    pub new_vocab_hash: String,
    pub stat_shift_scale: f32,
    pub weights_preserved: bool,
    pub optimizer_reset: bool,
    pub param_count: usize,
}

/// Cached activations for one Transformer block (used during exact analytic backprop).
struct LayerCache {
    ln1_xhat: Vec<f32>,
    ln1_inv_std: Vec<f32>,
    u: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>, // [n_heads * T * T]
    ctx: Vec<f32>,
    ln2_xhat: Vec<f32>,
    ln2_inv_std: Vec<f32>,
    v_ln2: Vec<f32>,
    ff1_pre: Vec<f32>,
    ff1_act: Vec<f32>,
}

/// Cached backbone forward pass for one sample.
struct BackboneCache {
    layers: Vec<LayerCache>,
    final_ln_xhat: Vec<f32>,
    final_ln_inv_std: Vec<f32>,
    h_out: Vec<f32>,       // [75 * D]
    pool_cat: Vec<f32>,    // [2 * D] = [H[0]; mean(H)]
    global_pre: Vec<f32>,  // [D]
    global: Vec<f32>,      // [D]
    board_tile_map: [Option<usize>; 12],
    unit_slots: Vec<f32>,  // [37 * D]
    val_pre: Vec<f32>,     // [D]
    val_h: Vec<f32>,       // [D]
    value: f32,
    type_logits: [f32; NUM_ACTION_TYPES],
}

/// Fast inference-only backbone output (no intermediate backprop caches).
struct InferenceBackbone {
    h_out: Vec<f32>,
    global: Vec<f32>,
    unit_slots: Vec<f32>,
    value: f32,
    winrate_pred: f32,
    type_logits: [f32; NUM_ACTION_TYPES],
}

/// Effective hierarchical legal action masks derived from raw 2040-byte mask.
struct EffectiveMask {
    types: [u8; NUM_ACTION_TYPES],
    move_src: [u8; UNIT_SLOTS],
    item_src: [u8; ITEM_SLOTS],
}

/// Stat-Conditioned Entity Transformer neural policy & critic with AdamW optimizer.
#[derive(Clone)]
pub struct EntityTransformer {
    pub config: EntityTransformerConfig,
    pub layout: ParamLayout,
    pub params: Vec<f32>,
    pub optim: AdamWState,
    pub step_count: u64,
    pub metadata_json: String,
}

impl EntityTransformer {
    /// Creates a new deterministically initialized `EntityTransformer`.
    pub fn new(config: EntityTransformerConfig) -> Result<Self, NnError> {
        config.validate()?;
        let layout = ParamLayout::build(&config);
        let mut params = vec![0.0f32; layout.total_params];
        init_params(&config, &layout, &mut params);
        let optim = AdamWState::new(layout.decay_mask(), config.lr, config.weight_decay);
        Ok(Self {
            config,
            layout,
            params,
            optim,
            step_count: 0,
            metadata_json: "{}".to_string(),
        })
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.layout.total_params
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f32) -> Result<(), NnError> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(NnError::InvalidConfig(format!(
                "lr must be finite and >= 0, got {lr}"
            )));
        }
        self.config.lr = lr;
        self.optim.lr = lr;
        Ok(())
    }

    /// Clones this model with fresh optimizer moments and an updated seed (`seed + seed_offset`).
    pub fn clone_model(&self, seed_offset: u64) -> Self {
        let mut cloned = self.clone();
        cloned.config.seed = cloned.config.seed.wrapping_add(seed_offset);
        cloned.optim.reset_moments();
        cloned
    }

    /// CardsFormer cross-patch hot migration: updates `vocab_hash` & `patch`, optionally scales
    /// continuous stat input columns `[11..27]` of `in_proj_w` by `stat_shift_scale`, preserves
    /// all learned Transformer/pointer weights, and resets AdamW moments for fast adaptation.
    pub fn hot_migrate_patch(
        &mut self,
        new_vocab_hash: String,
        new_patch: String,
        stat_shift_scale: f32,
    ) -> Result<PatchMigrationReport, NnError> {
        if !stat_shift_scale.is_finite() || stat_shift_scale <= 0.0 {
            return Err(NnError::InvalidConfig(format!(
                "stat_shift_scale must be finite and > 0, got {stat_shift_scale}"
            )));
        }
        let old_patch = self.config.patch.clone();
        let old_vocab_hash = self.config.vocab_hash.clone();

        if (stat_shift_scale - 1.0).abs() > 1e-7 {
            let d = self.config.d_model;
            let in_w = &mut self.params[self.layout.in_proj_w.clone()];
            for row in 0..d {
                let base = row * TOKEN_DIM;
                for col in STAT_FEATURE_COL_START..STAT_FEATURE_COL_END {
                    in_w[base + col] *= stat_shift_scale;
                }
            }
        }

        self.config.vocab_hash = new_vocab_hash.clone();
        self.config.patch = new_patch.clone();
        self.optim.reset_moments();

        Ok(PatchMigrationReport {
            old_patch,
            new_patch,
            old_vocab_hash,
            new_vocab_hash,
            stat_shift_scale,
            weights_preserved: true,
            optimizer_reset: true,
            param_count: self.param_count(),
        })
    }

    /// Single-sample forward + two-step autoregressive masked action selection (`< 30ms`, typically `< 1ms`).
    pub fn select_action(
        &self,
        obs: &[f32],
        mask: &[u8],
        deterministic: bool,
        temperature: f32,
        seed: u64,
    ) -> Result<SelectActionOutput, NnError> {
        if obs.len() != OBS_FLAT_LEN {
            return Err(NnError::InvalidShape(format!(
                "obs length {} != expected {}",
                obs.len(),
                OBS_FLAT_LEN
            )));
        }
        if mask.len() != ACTION_MASK_LEN {
            return Err(NnError::InvalidShape(format!(
                "mask length {} != expected {}",
                mask.len(),
                ACTION_MASK_LEN
            )));
        }

        let t0 = Instant::now();
        let out = self.select_action_unchecked(obs, mask, deterministic, temperature, seed);
        let latency_ms = t0.elapsed().as_secs_f64() as f32 * 1000.0;
        Ok(SelectActionOutput {
            action: out.0,
            log_prob: out.1,
            value: out.2,
            entropy: out.3,
            winrate_pred: out.4,
            latency_ms,
        })
    }

    /// Rayon-parallel batch action selection (zero-copy over contiguous flat buffers).
    pub fn select_action_batch(
        &self,
        obs_buf: &[f32],
        mask_buf: &[u8],
        batch_size: usize,
        deterministic: bool,
        temperature: f32,
        seed: u64,
    ) -> Result<SelectActionBatchOutput, NnError> {
        validate_batch_shapes(obs_buf.len(), mask_buf.len(), batch_size)?;

        let results: Vec<((u8, u8, u8), f32, f32, f32, f32)> = if batch_size <= 2 {
            (0..batch_size)
                .map(|i| {
                    let obs_i = &obs_buf[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
                    let mask_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
                    let s_i = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    self.select_action_unchecked(obs_i, mask_i, deterministic, temperature, s_i)
                })
                .collect()
        } else {
            (0..batch_size)
                .into_par_iter()
                .map(|i| {
                    let obs_i = &obs_buf[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
                    let mask_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
                    let s_i = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    self.select_action_unchecked(obs_i, mask_i, deterministic, temperature, s_i)
                })
                .collect()
        };

        let mut actions = Vec::with_capacity(batch_size);
        let mut log_probs = Vec::with_capacity(batch_size);
        let mut values = Vec::with_capacity(batch_size);
        let mut entropies = Vec::with_capacity(batch_size);
        let mut winrate_preds = Vec::with_capacity(batch_size);
        for (a, lp, v, e, wr) in results {
            actions.push(a);
            log_probs.push(lp);
            values.push(v);
            entropies.push(e);
            winrate_preds.push(wr);
        }
        Ok(SelectActionBatchOutput {
            actions,
            log_probs,
            values,
            entropies,
            winrate_preds,
        })
    }

    /// Rayon-parallel batch evaluation of log-probs, values, entropies, and winrate predictions.
    pub fn evaluate_actions(
        &self,
        obs_buf: &[f32],
        mask_buf: &[u8],
        actions: &[(u8, u8, u8)],
    ) -> Result<EvaluateActionsOutput, NnError> {
        let batch_size = actions.len();
        validate_batch_shapes(obs_buf.len(), mask_buf.len(), batch_size)?;

        let results: Vec<(f32, f32, f32, f32)> = if batch_size <= 2 {
            (0..batch_size)
                .map(|i| {
                    let obs_i = &obs_buf[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
                    let mask_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
                    self.eval_single_inference(obs_i, mask_i, actions[i])
                })
                .collect()
        } else {
            (0..batch_size)
                .into_par_iter()
                .map(|i| {
                    let obs_i = &obs_buf[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
                    let mask_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
                    self.eval_single_inference(obs_i, mask_i, actions[i])
                })
                .collect()
        };

        let mut log_probs = Vec::with_capacity(batch_size);
        let mut values = Vec::with_capacity(batch_size);
        let mut entropies = Vec::with_capacity(batch_size);
        let mut winrate_preds = Vec::with_capacity(batch_size);
        for (lp, v, e, wr) in results {
            log_probs.push(lp);
            values.push(v);
            entropies.push(e);
            winrate_preds.push(wr);
        }
        Ok(EvaluateActionsOutput {
            log_probs,
            values,
            entropies,
            winrate_preds,
        })
    }

    /// Computes exact BC loss and analytic gradients without updating weights (useful for grad checks).
    pub fn compute_bc_loss_and_grads(
        &self,
        obs_buf: &[f32],
        mask_buf: &[u8],
        actions: &[(u8, u8, u8)],
        weights: Option<&[f32]>,
        value_targets: Option<&[f32]>,
    ) -> Result<(BcStepMetrics, Vec<f32>), NnError> {
        let batch_size = actions.len();
        if batch_size == 0 {
            return Err(NnError::InvalidShape("empty batch for bc_train_step".into()));
        }
        validate_batch_shapes(obs_buf.len(), mask_buf.len(), batch_size)?;
        if let Some(w) = weights {
            if w.len() != batch_size {
                return Err(NnError::InvalidShape(format!(
                    "weights len {} != batch_size {}",
                    w.len(),
                    batch_size
                )));
            }
        }
        if let Some(vt) = value_targets {
            if vt.len() != batch_size {
                return Err(NnError::InvalidShape(format!(
                    "value_targets len {} != batch_size {}",
                    vt.len(),
                    batch_size
                )));
            }
        }

        let norm_weights: Vec<f32> = match weights {
            Some(ws) => {
                let sum: f64 = ws.iter().map(|&w| w.max(0.0) as f64).sum();
                let denom = if sum > 1e-12 { sum } else { batch_size as f64 };
                ws.iter().map(|&w| (w.max(0.0) as f64 / denom) as f32).collect()
            }
            None => vec![1.0 / (batch_size as f32); batch_size],
        };

        let n_params = self.layout.total_params;
        let num_chunks = (batch_size + DETERMINISTIC_CHUNK_SIZE - 1) / DETERMINISTIC_CHUNK_SIZE;

        // Parallel chunked forward + backward, then deterministic ordered reduction across chunks.
        let chunk_results: Vec<(Vec<f32>, f64, f64, f64, usize, usize)> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * DETERMINISTIC_CHUNK_SIZE;
                let end = (start + DETERMINISTIC_CHUNK_SIZE).min(batch_size);
                let mut local_grads = vec![0.0f32; n_params];
                let mut p_loss = 0.0f64;
                let mut v_loss = 0.0f64;
                let mut ent_sum = 0.0f64;
                let mut top1_hits = 0usize;
                let mut type_hits = 0usize;

                for i in start..end {
                    let obs_i = &obs_buf[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
                    let mask_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
                    let act = actions[i];
                    let wn = norm_weights[i];
                    let vt = value_targets.map(|arr| arr[i]);

                    let (pl, vl, ent, hit_top1, hit_type) =
                        self.bc_sample_fwd_bwd(obs_i, mask_i, act, wn, vt, &mut local_grads);
                    p_loss += (wn as f64) * (pl as f64);
                    v_loss += (wn as f64) * (vl as f64);
                    ent_sum += ent as f64;
                    if hit_top1 {
                        top1_hits += 1;
                    }
                    if hit_type {
                        type_hits += 1;
                    }
                }
                (local_grads, p_loss, v_loss, ent_sum, top1_hits, type_hits)
            })
            .collect();

        let mut total_grads = vec![0.0f32; n_params];
        let mut policy_loss = 0.0f64;
        let mut value_loss = 0.0f64;
        let mut entropy_sum = 0.0f64;
        let mut top1_hits = 0usize;
        let mut type_hits = 0usize;

        for (lg, pl, vl, es, t1, tt) in chunk_results {
            for (dst, &src) in total_grads.iter_mut().zip(lg.iter()) {
                *dst += src;
            }
            policy_loss += pl;
            value_loss += vl;
            entropy_sum += es;
            top1_hits += t1;
            type_hits += tt;
        }

        let metrics = BcStepMetrics {
            loss: (policy_loss + value_loss) as f32,
            policy_loss: policy_loss as f32,
            value_loss: value_loss as f32,
            top1_acc: (top1_hits as f32) / (batch_size as f32),
            type_acc: (type_hits as f32) / (batch_size as f32),
            entropy: (entropy_sum / (batch_size as f64)) as f32,
            grad_norm: 0.0,
        };
        Ok((metrics, total_grads))
    }

    /// Executes one Behavior Cloning (BC) gradient update step with AdamW + global grad-norm clipping.
    #[allow(clippy::too_many_arguments)]
    pub fn bc_train_step(
        &mut self,
        obs_buf: &[f32],
        mask_buf: &[u8],
        actions: &[(u8, u8, u8)],
        weights: Option<&[f32]>,
        value_targets: Option<&[f32]>,
        lr: Option<f32>,
        grad_clip: f32,
    ) -> Result<BcStepMetrics, NnError> {
        let (mut metrics, mut grads) =
            self.compute_bc_loss_and_grads(obs_buf, mask_buf, actions, weights, value_targets)?;
        let grad_norm = self.optim.step(&mut self.params, &mut grads, lr, grad_clip);
        self.step_count = self.step_count.saturating_add(1);
        metrics.grad_norm = grad_norm;
        Ok(metrics)
    }

    /// Computes exact PPO-Clip loss (surrogate + clipped value + entropy bonus + optional KL-to-BC)
    /// and analytic gradients without mutating weights.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_ppo_loss_and_grads(
        &self,
        obs_buf: &[f32],
        mask_buf: &[u8],
        actions: &[(u8, u8, u8)],
        old_log_probs: &[f32],
        advantages: &[f32],
        returns: &[f32],
        old_values: &[f32],
        ref_log_probs: Option<&[f32]>,
        clip_eps: f32,
        vf_coef: f32,
        ent_coef: f32,
        kl_coef: f32,
    ) -> Result<(PpoStepMetrics, Vec<f32>), NnError> {
        let batch_size = actions.len();
        if batch_size == 0 {
            return Err(NnError::InvalidShape("empty batch for ppo_train_step".into()));
        }
        validate_batch_shapes(obs_buf.len(), mask_buf.len(), batch_size)?;
        if old_log_probs.len() != batch_size
            || advantages.len() != batch_size
            || returns.len() != batch_size
            || old_values.len() != batch_size
        {
            return Err(NnError::InvalidShape(format!(
                "PPO buffer lengths must equal batch_size ({batch_size})"
            )));
        }
        if let Some(rlp) = ref_log_probs {
            if rlp.len() != batch_size {
                return Err(NnError::InvalidShape(format!(
                    "ref_log_probs len {} != batch_size {}",
                    rlp.len(),
                    batch_size
                )));
            }
        }

        let inv_b = 1.0 / (batch_size as f32);
        let n_params = self.layout.total_params;
        let num_chunks = (batch_size + DETERMINISTIC_CHUNK_SIZE - 1) / DETERMINISTIC_CHUNK_SIZE;

        let chunk_results: Vec<(Vec<f32>, f64, f64, f64, f64, f64, usize)> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * DETERMINISTIC_CHUNK_SIZE;
                let end = (start + DETERMINISTIC_CHUNK_SIZE).min(batch_size);
                let mut local_grads = vec![0.0f32; n_params];
                let mut p_loss = 0.0f64;
                let mut v_loss = 0.0f64;
                let mut ent_sum = 0.0f64;
                let mut approx_kl_sum = 0.0f64;
                let mut bc_kl_sum = 0.0f64;
                let mut clip_hits = 0usize;

                for i in start..end {
                    let obs_i = &obs_buf[i * OBS_FLAT_LEN..(i + 1) * OBS_FLAT_LEN];
                    let mask_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
                    let rlp = ref_log_probs.map(|arr| arr[i]);
                    let (pl, vl, ent, akl, bkl, clipped) = self.ppo_sample_fwd_bwd(
                        obs_i,
                        mask_i,
                        actions[i],
                        old_log_probs[i],
                        advantages[i],
                        returns[i],
                        old_values[i],
                        rlp,
                        inv_b,
                        clip_eps,
                        vf_coef,
                        ent_coef,
                        kl_coef,
                        &mut local_grads,
                    );
                    p_loss += pl as f64;
                    v_loss += vl as f64;
                    ent_sum += ent as f64;
                    approx_kl_sum += akl as f64;
                    bc_kl_sum += bkl as f64;
                    if clipped {
                        clip_hits += 1;
                    }
                }
                (
                    local_grads,
                    p_loss,
                    v_loss,
                    ent_sum,
                    approx_kl_sum,
                    bc_kl_sum,
                    clip_hits,
                )
            })
            .collect();

        let mut total_grads = vec![0.0f32; n_params];
        let mut policy_loss = 0.0f64;
        let mut value_loss = 0.0f64;
        let mut entropy_sum = 0.0f64;
        let mut approx_kl_sum = 0.0f64;
        let mut bc_kl_sum = 0.0f64;
        let mut clip_hits = 0usize;

        for (lg, pl, vl, es, akl, bkl, ch) in chunk_results {
            for (dst, &src) in total_grads.iter_mut().zip(lg.iter()) {
                *dst += src;
            }
            policy_loss += pl;
            value_loss += vl;
            entropy_sum += es;
            approx_kl_sum += akl;
            bc_kl_sum += bkl;
            clip_hits += ch;
        }

        let b_f64 = batch_size as f64;
        let pl_mean = policy_loss / b_f64;
        let vl_mean = value_loss / b_f64;
        let ent_mean = entropy_sum / b_f64;
        let akl_mean = approx_kl_sum / b_f64;
        let bkl_mean = bc_kl_sum / b_f64;
        let total_loss = pl_mean
            + (vf_coef as f64) * vl_mean
            - (ent_coef as f64) * ent_mean
            + if ref_log_probs.is_some() {
                (kl_coef as f64) * bkl_mean
            } else {
                0.0
            };

        let metrics = PpoStepMetrics {
            total_loss: total_loss as f32,
            policy_loss: pl_mean as f32,
            value_loss: vl_mean as f32,
            entropy: ent_mean as f32,
            approx_kl: akl_mean as f32,
            bc_kl: bkl_mean as f32,
            clip_frac: (clip_hits as f32) / (batch_size as f32),
            grad_norm: 0.0,
        };
        Ok((metrics, total_grads))
    }

    /// Executes one PPO-Clip gradient update step with AdamW + global grad-norm clipping.
    #[allow(clippy::too_many_arguments)]
    pub fn ppo_train_step(
        &mut self,
        obs_buf: &[f32],
        mask_buf: &[u8],
        actions: &[(u8, u8, u8)],
        old_log_probs: &[f32],
        advantages: &[f32],
        returns: &[f32],
        old_values: &[f32],
        ref_log_probs: Option<&[f32]>,
        clip_eps: f32,
        vf_coef: f32,
        ent_coef: f32,
        kl_coef: f32,
        lr: Option<f32>,
        grad_clip: f32,
    ) -> Result<PpoStepMetrics, NnError> {
        let (mut metrics, mut grads) = self.compute_ppo_loss_and_grads(
            obs_buf,
            mask_buf,
            actions,
            old_log_probs,
            advantages,
            returns,
            old_values,
            ref_log_probs,
            clip_eps,
            vf_coef,
            ent_coef,
            kl_coef,
        )?;
        let grad_norm = self.optim.step(&mut self.params, &mut grads, lr, grad_clip);
        self.step_count = self.step_count.saturating_add(1);
        metrics.grad_norm = grad_norm;
        Ok(metrics)
    }

    // =========================================================================
    // Core Forward Pass (Fast Inference Path & Cached Training Path)
    // =========================================================================

    fn forward_backbone_inference(&self, obs: &[f32]) -> InferenceBackbone {
        let d = self.config.d_model;
        let f = self.config.ffn_dim;
        let n_heads = self.config.n_heads;
        let dh = self.config.head_dim();
        let attn_scale = 1.0 / (dh as f32).sqrt();

        // 1. Input projection [75, 32] -> [75, D] + slot embeddings
        let mut h = vec![0.0f32; NUM_TOKENS * d];
        linear_fwd(
            obs,
            NUM_TOKENS,
            TOKEN_DIM,
            &self.params[self.layout.in_proj_w.clone()],
            &self.params[self.layout.in_proj_b.clone()],
            d,
            &mut h,
        );
        let slot_emb = &self.params[self.layout.slot_emb.clone()];
        for (dst, &se) in h.iter_mut().zip(slot_emb.iter()) {
            *dst += se;
        }

        // Reusable scratch buffers across layers (minimizes allocations on inference path)
        let mut u = vec![0.0f32; NUM_TOKENS * d];
        let mut q = vec![0.0f32; NUM_TOKENS * d];
        let mut k = vec![0.0f32; NUM_TOKENS * d];
        let mut v = vec![0.0f32; NUM_TOKENS * d];
        let mut ctx = vec![0.0f32; NUM_TOKENS * d];
        let mut proj = vec![0.0f32; NUM_TOKENS * d];
        let mut ff_hid = vec![0.0f32; NUM_TOKENS * f];
        let mut scores = [0.0f32; NUM_TOKENS];

        // 2. L Pre-LayerNorm MHSA + GELU FFN blocks
        for layer in &self.layout.layers {
            layernorm_fwd_nocache(
                &h,
                NUM_TOKENS,
                d,
                &self.params[layer.ln1_g.clone()],
                &self.params[layer.ln1_b.clone()],
                &mut u,
            );
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.wq.clone()],
                &self.params[layer.bq.clone()],
                d,
                &mut q,
            );
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.wk.clone()],
                &self.params[layer.bk.clone()],
                d,
                &mut k,
            );
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.wv.clone()],
                &self.params[layer.bv.clone()],
                d,
                &mut v,
            );

            ctx.fill(0.0);
            for head in 0..n_heads {
                let off = head * dh;
                for i in 0..NUM_TOKENS {
                    let qi = &q[i * d + off..i * d + off + dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..NUM_TOKENS {
                        let kj = &k[j * d + off..j * d + off + dh];
                        let s = dot_slice(qi, kj) * attn_scale;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..NUM_TOKENS {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    let ci = &mut ctx[i * d + off..i * d + off + dh];
                    for j in 0..NUM_TOKENS {
                        let p = scores[j] * inv_sum;
                        let vj = &v[j * d + off..j * d + off + dh];
                        axpy_slice(ci, p, vj);
                    }
                }
            }

            linear_fwd(
                &ctx,
                NUM_TOKENS,
                d,
                &self.params[layer.wo.clone()],
                &self.params[layer.bo.clone()],
                d,
                &mut proj,
            );
            for (dst, &a) in h.iter_mut().zip(proj.iter()) {
                *dst += a;
            }

            layernorm_fwd_nocache(
                &h,
                NUM_TOKENS,
                d,
                &self.params[layer.ln2_g.clone()],
                &self.params[layer.ln2_b.clone()],
                &mut u,
            );
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.ff1_w.clone()],
                &self.params[layer.ff1_b.clone()],
                f,
                &mut ff_hid,
            );
            for x in &mut ff_hid {
                *x = gelu_fwd(*x);
            }
            linear_fwd(
                &ff_hid,
                NUM_TOKENS,
                f,
                &self.params[layer.ff2_w.clone()],
                &self.params[layer.ff2_b.clone()],
                d,
                &mut proj,
            );
            for (dst, &a) in h.iter_mut().zip(proj.iter()) {
                *dst += a;
            }
        }

        // 3. Final LayerNorm
        let mut h_out = vec![0.0f32; NUM_TOKENS * d];
        layernorm_fwd_nocache(
            &h,
            NUM_TOKENS,
            d,
            &self.params[self.layout.final_ln_g.clone()],
            &self.params[self.layout.final_ln_b.clone()],
            &mut h_out,
        );

        // 4. Global summary g = gelu(W_global * [H[0]; mean(H)] + b_global)
        let mut pool_cat = vec![0.0f32; 2 * d];
        pool_cat[..d].copy_from_slice(&h_out[..d]);
        let inv_t = 1.0 / (NUM_TOKENS as f32);
        for tok in 0..NUM_TOKENS {
            let row = &h_out[tok * d..(tok + 1) * d];
            for j in 0..d {
                pool_cat[d + j] += row[j] * inv_t;
            }
        }
        let mut global = vec![0.0f32; d];
        linear_fwd(
            &pool_cat,
            1,
            2 * d,
            &self.params[self.layout.global_w.clone()],
            &self.params[self.layout.global_b.clone()],
            d,
            &mut global,
        );
        for x in &mut global {
            *x = gelu_fwd(*x);
        }

        // 5. Unified 37 unit slot representations (0..28 board hexes + 28..37 bench)
        let mut unit_slots = self.params[self.layout.unit_slot_emb.clone()].to_vec();
        for tok in TOK_BOARD_START..TOK_BOARD_END {
            if obs[tok * TOKEN_DIM + 1] > 0.5 {
                let rel_tid = (obs[tok * TOKEN_DIM + 7] * 27.0)
                    .round()
                    .clamp(0.0, (BLUE_BOARD_SLOTS - 1) as f32) as usize;
                let dst = &mut unit_slots[rel_tid * d..(rel_tid + 1) * d];
                let src = &h_out[tok * d..(tok + 1) * d];
                for j in 0..d {
                    dst[j] += src[j];
                }
            }
        }
        for b in 0..BENCH_SLOTS {
            let slot = BLUE_BOARD_SLOTS + b;
            let tok = TOK_BENCH_START + b;
            let dst = &mut unit_slots[slot * d..(slot + 1) * d];
            let src = &h_out[tok * d..(tok + 1) * d];
            for j in 0..d {
                dst[j] += src[j];
            }
        }

        // 6. Step A ActionType logits [10]
        let mut type_logits = [0.0f32; NUM_ACTION_TYPES];
        linear_fwd(
            &global,
            1,
            d,
            &self.params[self.layout.act_type_w.clone()],
            &self.params[self.layout.act_type_b.clone()],
            NUM_ACTION_TYPES,
            &mut type_logits,
        );

        // 7. Value + Winrate Head
        let mut val_h = vec![0.0f32; d];
        linear_fwd(
            &global,
            1,
            d,
            &self.params[self.layout.val_w1.clone()],
            &self.params[self.layout.val_b1.clone()],
            d,
            &mut val_h,
        );
        for x in &mut val_h {
            *x = gelu_fwd(*x);
        }
        let value = dot_slice(&self.params[self.layout.val_w2.clone()], &val_h)
            + self.params[self.layout.val_b2.start];
        let wr_logit = dot_slice(&self.params[self.layout.wr_w.clone()], &val_h)
            + self.params[self.layout.wr_b.start]
            + 0.05 * value;
        let winrate_pred = sigmoid(wr_logit);

        InferenceBackbone {
            h_out,
            global,
            unit_slots,
            value,
            winrate_pred,
            type_logits,
        }
    }

    fn forward_backbone_cached(&self, obs: &[f32]) -> BackboneCache {
        let d = self.config.d_model;
        let f = self.config.ffn_dim;
        let n_heads = self.config.n_heads;
        let dh = self.config.head_dim();
        let attn_scale = 1.0 / (dh as f32).sqrt();

        let mut h = vec![0.0f32; NUM_TOKENS * d];
        linear_fwd(
            obs,
            NUM_TOKENS,
            TOKEN_DIM,
            &self.params[self.layout.in_proj_w.clone()],
            &self.params[self.layout.in_proj_b.clone()],
            d,
            &mut h,
        );
        let slot_emb = &self.params[self.layout.slot_emb.clone()];
        for (dst, &se) in h.iter_mut().zip(slot_emb.iter()) {
            *dst += se;
        }

        let mut layer_caches = Vec::with_capacity(self.config.n_layers);
        for layer in &self.layout.layers {
            let h_in = h.clone();
            let mut ln1_xhat = vec![0.0f32; NUM_TOKENS * d];
            let mut ln1_inv_std = vec![0.0f32; NUM_TOKENS];
            let mut u = vec![0.0f32; NUM_TOKENS * d];
            layernorm_fwd_cached(
                &h_in,
                NUM_TOKENS,
                d,
                &self.params[layer.ln1_g.clone()],
                &self.params[layer.ln1_b.clone()],
                &mut u,
                &mut ln1_xhat,
                &mut ln1_inv_std,
            );

            let mut q = vec![0.0f32; NUM_TOKENS * d];
            let mut k = vec![0.0f32; NUM_TOKENS * d];
            let mut v = vec![0.0f32; NUM_TOKENS * d];
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.wq.clone()],
                &self.params[layer.bq.clone()],
                d,
                &mut q,
            );
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.wk.clone()],
                &self.params[layer.bk.clone()],
                d,
                &mut k,
            );
            linear_fwd(
                &u,
                NUM_TOKENS,
                d,
                &self.params[layer.wv.clone()],
                &self.params[layer.bv.clone()],
                d,
                &mut v,
            );

            let mut attn = vec![0.0f32; n_heads * NUM_TOKENS * NUM_TOKENS];
            let mut ctx = vec![0.0f32; NUM_TOKENS * d];
            let mut scores = [0.0f32; NUM_TOKENS];

            for head in 0..n_heads {
                let off = head * dh;
                let head_attn_base = head * NUM_TOKENS * NUM_TOKENS;
                for i in 0..NUM_TOKENS {
                    let qi = &q[i * d + off..i * d + off + dh];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..NUM_TOKENS {
                        let kj = &k[j * d + off..j * d + off + dh];
                        let s = dot_slice(qi, kj) * attn_scale;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..NUM_TOKENS {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);
                    let row_attn = &mut attn[head_attn_base + i * NUM_TOKENS
                        ..head_attn_base + (i + 1) * NUM_TOKENS];
                    let ci = &mut ctx[i * d + off..i * d + off + dh];
                    for j in 0..NUM_TOKENS {
                        let p = scores[j] * inv_sum;
                        row_attn[j] = p;
                        let vj = &v[j * d + off..j * d + off + dh];
                        axpy_slice(ci, p, vj);
                    }
                }
            }

            let mut attn_out = vec![0.0f32; NUM_TOKENS * d];
            linear_fwd(
                &ctx,
                NUM_TOKENS,
                d,
                &self.params[layer.wo.clone()],
                &self.params[layer.bo.clone()],
                d,
                &mut attn_out,
            );
            let mut h1 = vec![0.0f32; NUM_TOKENS * d];
            for i in 0..(NUM_TOKENS * d) {
                h1[i] = h_in[i] + attn_out[i];
            }

            let mut ln2_xhat = vec![0.0f32; NUM_TOKENS * d];
            let mut ln2_inv_std = vec![0.0f32; NUM_TOKENS];
            let mut v_ln2 = vec![0.0f32; NUM_TOKENS * d];
            layernorm_fwd_cached(
                &h1,
                NUM_TOKENS,
                d,
                &self.params[layer.ln2_g.clone()],
                &self.params[layer.ln2_b.clone()],
                &mut v_ln2,
                &mut ln2_xhat,
                &mut ln2_inv_std,
            );

            let mut ff1_pre = vec![0.0f32; NUM_TOKENS * f];
            linear_fwd(
                &v_ln2,
                NUM_TOKENS,
                d,
                &self.params[layer.ff1_w.clone()],
                &self.params[layer.ff1_b.clone()],
                f,
                &mut ff1_pre,
            );
            let ff1_act: Vec<f32> = ff1_pre.iter().map(|&x| gelu_fwd(x)).collect();

            let mut ff2_out = vec![0.0f32; NUM_TOKENS * d];
            linear_fwd(
                &ff1_act,
                NUM_TOKENS,
                f,
                &self.params[layer.ff2_w.clone()],
                &self.params[layer.ff2_b.clone()],
                d,
                &mut ff2_out,
            );
            for i in 0..(NUM_TOKENS * d) {
                h[i] = h1[i] + ff2_out[i];
            }

            layer_caches.push(LayerCache {
                ln1_xhat,
                ln1_inv_std,
                u,
                q,
                k,
                v,
                attn,
                ctx,
                ln2_xhat,
                ln2_inv_std,
                v_ln2,
                ff1_pre,
                ff1_act,
            });
        }

        let mut final_ln_xhat = vec![0.0f32; NUM_TOKENS * d];
        let mut final_ln_inv_std = vec![0.0f32; NUM_TOKENS];
        let mut h_out = vec![0.0f32; NUM_TOKENS * d];
        layernorm_fwd_cached(
            &h,
            NUM_TOKENS,
            d,
            &self.params[self.layout.final_ln_g.clone()],
            &self.params[self.layout.final_ln_b.clone()],
            &mut h_out,
            &mut final_ln_xhat,
            &mut final_ln_inv_std,
        );

        let mut pool_cat = vec![0.0f32; 2 * d];
        pool_cat[..d].copy_from_slice(&h_out[..d]);
        let inv_t = 1.0 / (NUM_TOKENS as f32);
        for tok in 0..NUM_TOKENS {
            let row = &h_out[tok * d..(tok + 1) * d];
            for j in 0..d {
                pool_cat[d + j] += row[j] * inv_t;
            }
        }
        let mut global_pre = vec![0.0f32; d];
        linear_fwd(
            &pool_cat,
            1,
            2 * d,
            &self.params[self.layout.global_w.clone()],
            &self.params[self.layout.global_b.clone()],
            d,
            &mut global_pre,
        );
        let global: Vec<f32> = global_pre.iter().map(|&x| gelu_fwd(x)).collect();

        let mut board_tile_map = [None; 12];
        let mut unit_slots = self.params[self.layout.unit_slot_emb.clone()].to_vec();
        for i in 0..12 {
            let tok = TOK_BOARD_START + i;
            if obs[tok * TOKEN_DIM + 1] > 0.5 {
                let rel_tid = (obs[tok * TOKEN_DIM + 7] * 27.0)
                    .round()
                    .clamp(0.0, (BLUE_BOARD_SLOTS - 1) as f32) as usize;
                board_tile_map[i] = Some(rel_tid);
                let dst = &mut unit_slots[rel_tid * d..(rel_tid + 1) * d];
                let src = &h_out[tok * d..(tok + 1) * d];
                for j in 0..d {
                    dst[j] += src[j];
                }
            }
        }
        for b in 0..BENCH_SLOTS {
            let slot = BLUE_BOARD_SLOTS + b;
            let tok = TOK_BENCH_START + b;
            let dst = &mut unit_slots[slot * d..(slot + 1) * d];
            let src = &h_out[tok * d..(tok + 1) * d];
            for j in 0..d {
                dst[j] += src[j];
            }
        }

        let mut type_logits = [0.0f32; NUM_ACTION_TYPES];
        linear_fwd(
            &global,
            1,
            d,
            &self.params[self.layout.act_type_w.clone()],
            &self.params[self.layout.act_type_b.clone()],
            NUM_ACTION_TYPES,
            &mut type_logits,
        );

        let mut val_pre = vec![0.0f32; d];
        linear_fwd(
            &global,
            1,
            d,
            &self.params[self.layout.val_w1.clone()],
            &self.params[self.layout.val_b1.clone()],
            d,
            &mut val_pre,
        );
        let val_h: Vec<f32> = val_pre.iter().map(|&x| gelu_fwd(x)).collect();
        let value = dot_slice(&self.params[self.layout.val_w2.clone()], &val_h)
            + self.params[self.layout.val_b2.start];

        BackboneCache {
            layers: layer_caches,
            final_ln_xhat,
            final_ln_inv_std,
            h_out,
            pool_cat,
            global_pre,
            global,
            board_tile_map,
            unit_slots,
            val_pre,
            val_h,
            value,
            type_logits,
        }
    }

    // =========================================================================
    // Pointer Head Forward & Backward Helpers
    // =========================================================================

    fn pointer_fwd_logits(
        &self,
        head: &PointerHeadLayout,
        q_cond: &[f32],
        keys_in: &[f32],
        n_keys: usize,
        logits_out: &mut [f32],
    ) {
        let d = self.config.d_model;
        let ptr_scale = 1.0 / (d as f32).sqrt();
        let mut q = vec![0.0f32; d];
        linear_fwd(
            q_cond,
            1,
            d,
            &self.params[head.q_w.clone()],
            &self.params[head.q_b.clone()],
            d,
            &mut q,
        );
        let k_w = &self.params[head.k_w.clone()];
        let mut k_row = vec![0.0f32; d];
        for m in 0..n_keys {
            let x_m = &keys_in[m * d..(m + 1) * d];
            linear_nobias_vec(x_m, k_w, d, &mut k_row);
            logits_out[m] = dot_slice(&q, &k_row) * ptr_scale;
        }
    }

    fn pointer_fwd_bwd(
        &self,
        head: &PointerHeadLayout,
        q_cond: &[f32],
        keys_in: &[f32],
        n_keys: usize,
        mask: &[u8],
        chosen: usize,
        g_lp: f32,
        g_ent: f32,
        d_q_cond: &mut [f32],
        d_keys_in: &mut [f32],
        grads: &mut [f32],
    ) -> (f32, f32, usize) {
        let d = self.config.d_model;
        let ptr_scale = 1.0 / (d as f32).sqrt();

        let mut q = vec![0.0f32; d];
        linear_fwd(
            q_cond,
            1,
            d,
            &self.params[head.q_w.clone()],
            &self.params[head.q_b.clone()],
            d,
            &mut q,
        );

        let k_w = &self.params[head.k_w.clone()];
        let mut k_all = vec![0.0f32; n_keys * d];
        let mut logits = vec![0.0f32; n_keys];
        for m in 0..n_keys {
            let x_m = &keys_in[m * d..(m + 1) * d];
            let k_m = &mut k_all[m * d..(m + 1) * d];
            linear_nobias_vec(x_m, k_w, d, k_m);
            logits[m] = dot_slice(&q, k_m) * ptr_scale;
        }

        let (probs, log_probs, ent, argmax, any_legal) = masked_log_softmax(&logits, mask);
        if !any_legal || chosen >= n_keys || mask[chosen] == 0 {
            return (0.0, 0.0, argmax);
        }

        let mut dq = vec![0.0f32; d];
        let mut dk_m = vec![0.0f32; d];

        for m in 0..n_keys {
            if mask[m] == 0 {
                continue;
            }
            let p_m = probs[m];
            let lp_m = log_probs[m];
            let d_l = g_lp * ((if m == chosen { 1.0 } else { 0.0 }) - p_m)
                + g_ent * (-p_m * (lp_m + ent));
            if d_l == 0.0 {
                continue;
            }
            let g_m = d_l * ptr_scale;
            let k_m = &k_all[m * d..(m + 1) * d];
            axpy_slice(&mut dq, g_m, k_m);

            for j in 0..d {
                dk_m[j] = g_m * q[j];
            }
            let x_m = &keys_in[m * d..(m + 1) * d];
            let d_x_m = &mut d_keys_in[m * d..(m + 1) * d];
            linear_nobias_bwd_vec(
                x_m,
                &dk_m,
                k_w,
                d,
                d_x_m,
                &mut grads[head.k_w.clone()],
            );
        }

        let (d_qw, d_qb) = split_mut_two(grads, head.q_w.clone(), head.q_b.clone());
        linear_bwd_vec(
            q_cond,
            &dq,
            &self.params[head.q_w.clone()],
            d,
            d,
            d_q_cond,
            d_qw,
            d_qb,
        );

        (log_probs[chosen], ent, argmax)
    }

    fn cond_pointer_fwd_logits(
        &self,
        head: &CondPointerHeadLayout,
        q_cond: &[f32],
        src_vec: &[f32],
        keys_in: &[f32],
        n_keys: usize,
        logits_out: &mut [f32],
    ) {
        let d = self.config.d_model;
        let ptr_scale = 1.0 / (d as f32).sqrt();
        let mut q = vec![0.0f32; d];
        linear_fwd(
            q_cond,
            1,
            d,
            &self.params[head.q_cond_w.clone()],
            &self.params[head.q_b.clone()],
            d,
            &mut q,
        );
        let mut src_part = vec![0.0f32; d];
        linear_nobias_vec(src_vec, &self.params[head.q_src_w.clone()], d, &mut src_part);
        for j in 0..d {
            q[j] = gelu_fwd(q[j] + src_part[j]);
        }

        let k_w = &self.params[head.k_w.clone()];
        let mut k_row = vec![0.0f32; d];
        for m in 0..n_keys {
            let x_m = &keys_in[m * d..(m + 1) * d];
            linear_nobias_vec(x_m, k_w, d, &mut k_row);
            logits_out[m] = dot_slice(&q, &k_row) * ptr_scale;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cond_pointer_fwd_bwd(
        &self,
        head: &CondPointerHeadLayout,
        q_cond: &[f32],
        src_vec: &[f32],
        keys_in: &[f32],
        n_keys: usize,
        mask: &[u8],
        chosen: usize,
        g_lp: f32,
        g_ent: f32,
        d_q_cond: &mut [f32],
        d_src_vec: &mut [f32],
        d_keys_in: &mut [f32],
        grads: &mut [f32],
    ) -> (f32, f32, usize) {
        let d = self.config.d_model;
        let ptr_scale = 1.0 / (d as f32).sqrt();

        let mut pre = vec![0.0f32; d];
        linear_fwd(
            q_cond,
            1,
            d,
            &self.params[head.q_cond_w.clone()],
            &self.params[head.q_b.clone()],
            d,
            &mut pre,
        );
        let mut src_part = vec![0.0f32; d];
        linear_nobias_vec(src_vec, &self.params[head.q_src_w.clone()], d, &mut src_part);
        let mut q = vec![0.0f32; d];
        for j in 0..d {
            pre[j] += src_part[j];
            q[j] = gelu_fwd(pre[j]);
        }

        let k_w = &self.params[head.k_w.clone()];
        let mut k_all = vec![0.0f32; n_keys * d];
        let mut logits = vec![0.0f32; n_keys];
        for m in 0..n_keys {
            let x_m = &keys_in[m * d..(m + 1) * d];
            let k_m = &mut k_all[m * d..(m + 1) * d];
            linear_nobias_vec(x_m, k_w, d, k_m);
            logits[m] = dot_slice(&q, k_m) * ptr_scale;
        }

        let (probs, log_probs, ent, argmax, any_legal) = masked_log_softmax(&logits, mask);
        if !any_legal || chosen >= n_keys || mask[chosen] == 0 {
            return (0.0, 0.0, argmax);
        }

        let mut dq = vec![0.0f32; d];
        let mut dk_m = vec![0.0f32; d];
        for m in 0..n_keys {
            if mask[m] == 0 {
                continue;
            }
            let p_m = probs[m];
            let lp_m = log_probs[m];
            let d_l = g_lp * ((if m == chosen { 1.0 } else { 0.0 }) - p_m)
                + g_ent * (-p_m * (lp_m + ent));
            if d_l == 0.0 {
                continue;
            }
            let g_m = d_l * ptr_scale;
            let k_m = &k_all[m * d..(m + 1) * d];
            axpy_slice(&mut dq, g_m, k_m);

            for j in 0..d {
                dk_m[j] = g_m * q[j];
            }
            let x_m = &keys_in[m * d..(m + 1) * d];
            let d_x_m = &mut d_keys_in[m * d..(m + 1) * d];
            linear_nobias_bwd_vec(
                x_m,
                &dk_m,
                k_w,
                d,
                d_x_m,
                &mut grads[head.k_w.clone()],
            );
        }

        let mut d_pre = vec![0.0f32; d];
        for j in 0..d {
            d_pre[j] = gelu_bwd(pre[j], dq[j]);
        }

        let (d_qcw, d_qb) = split_mut_two(grads, head.q_cond_w.clone(), head.q_b.clone());
        linear_bwd_vec(
            q_cond,
            &d_pre,
            &self.params[head.q_cond_w.clone()],
            d,
            d,
            d_q_cond,
            d_qcw,
            d_qb,
        );
        linear_nobias_bwd_vec(
            src_vec,
            &d_pre,
            &self.params[head.q_src_w.clone()],
            d,
            d_src_vec,
            &mut grads[head.q_src_w.clone()],
        );

        (log_probs[chosen], ent, argmax)
    }

    // =========================================================================
    // Single-Sample Selection & Evaluation
    // =========================================================================

    fn select_action_unchecked(
        &self,
        obs: &[f32],
        mask: &[u8],
        deterministic: bool,
        temperature: f32,
        seed: u64,
    ) -> ((u8, u8, u8), f32, f32, f32, f32) {
        let d = self.config.d_model;
        let bb = self.forward_backbone_inference(obs);
        let eff = build_effective_mask(mask);
        let temp = if temperature.is_finite() && temperature > 1e-6 {
            temperature
        } else {
            1.0
        };
        let mut rng = SplitMix64::new(seed);

        let (_tp, type_log_p, type_ent, type_argmax, any_legal) =
            masked_log_softmax(&bb.type_logits, &eff.types);
        if !any_legal {
            return ((9, 0, 0), 0.0, bb.value, 0.0, bb.winrate_pred);
        }

        let a_type = if deterministic {
            type_argmax
        } else {
            sample_masked(&bb.type_logits, &eff.types, temp, &mut rng)
        };

        let mut total_lp = type_log_p[a_type];
        let mut total_ent = type_ent;

        let mut q_cond = vec![0.0f32; d];
        let emb_row = &self.params[self.layout.act_type_emb.start + a_type * d
            ..self.layout.act_type_emb.start + (a_type + 1) * d];
        for j in 0..d {
            q_cond[j] = bb.global[j] + emb_row[j];
        }

        let (arg0, arg1) = match a_type {
            0 => {
                let mut logits = [0.0f32; SHOP_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_shop,
                    &q_cond,
                    &bb.h_out[TOK_SHOP_START * d..(TOK_SHOP_START + SHOP_SLOTS) * d],
                    SHOP_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_BUY_SHOP_OFFSET..MASK_BUY_SHOP_OFFSET + SHOP_SLOTS];
                let (_, lp, ent, am, _) = masked_log_softmax(&logits, sub_mask);
                let idx = if deterministic {
                    am
                } else {
                    sample_masked(&logits, sub_mask, temp, &mut rng)
                };
                total_lp += lp[idx];
                total_ent += ent;
                (idx as u8, 0u8)
            }
            3 => {
                let mut logits = [0.0f32; MODAL_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_modal,
                    &q_cond,
                    &bb.h_out[TOK_MODAL_START * d..(TOK_MODAL_START + MODAL_SLOTS) * d],
                    MODAL_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_PICK_MODAL_OFFSET..MASK_PICK_MODAL_OFFSET + MODAL_SLOTS];
                let (_, lp, ent, am, _) = masked_log_softmax(&logits, sub_mask);
                let idx = if deterministic {
                    am
                } else {
                    sample_masked(&logits, sub_mask, temp, &mut rng)
                };
                total_lp += lp[idx];
                total_ent += ent;
                (idx as u8, 0u8)
            }
            5 => {
                let mut logits = [0.0f32; UNIT_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_sell,
                    &q_cond,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_SELL_SLOT_OFFSET..MASK_SELL_SLOT_OFFSET + UNIT_SLOTS];
                let (_, lp, ent, am, _) = masked_log_softmax(&logits, sub_mask);
                let idx = if deterministic {
                    am
                } else {
                    sample_masked(&logits, sub_mask, temp, &mut rng)
                };
                total_lp += lp[idx];
                total_ent += ent;
                (idx as u8, 0u8)
            }
            6 => {
                let mut src_logits = [0.0f32; UNIT_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_move_src,
                    &q_cond,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut src_logits,
                );
                let (_, lp_s, ent_s, am_s, _) = masked_log_softmax(&src_logits, &eff.move_src);
                let src = if deterministic {
                    am_s
                } else {
                    sample_masked(&src_logits, &eff.move_src, temp, &mut rng)
                };
                total_lp += lp_s[src];
                total_ent += ent_s;

                let mut dst_logits = [0.0f32; UNIT_SLOTS];
                let src_vec = &bb.unit_slots[src * d..(src + 1) * d];
                self.cond_pointer_fwd_logits(
                    &self.layout.ptr_move_dst,
                    &q_cond,
                    src_vec,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut dst_logits,
                );
                let dst_base = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS;
                let dst_mask = &mask[dst_base..dst_base + UNIT_SLOTS];
                let (_, lp_d, ent_d, am_d, _) = masked_log_softmax(&dst_logits, dst_mask);
                let dst = if deterministic {
                    am_d
                } else {
                    sample_masked(&dst_logits, dst_mask, temp, &mut rng)
                };
                total_lp += lp_d[dst];
                total_ent += ent_d;
                (src as u8, dst as u8)
            }
            7 => {
                let mut src_logits = [0.0f32; ITEM_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_item_src,
                    &q_cond,
                    &bb.h_out[TOK_ITEM_START * d..(TOK_ITEM_START + ITEM_SLOTS) * d],
                    ITEM_SLOTS,
                    &mut src_logits,
                );
                let (_, lp_s, ent_s, am_s, _) = masked_log_softmax(&src_logits, &eff.item_src);
                let src = if deterministic {
                    am_s
                } else {
                    sample_masked(&src_logits, &eff.item_src, temp, &mut rng)
                };
                total_lp += lp_s[src];
                total_ent += ent_s;

                let mut dst_logits = [0.0f32; UNIT_SLOTS];
                let src_tok = TOK_ITEM_START + src;
                let src_vec = &bb.h_out[src_tok * d..(src_tok + 1) * d];
                self.cond_pointer_fwd_logits(
                    &self.layout.ptr_item_dst,
                    &q_cond,
                    src_vec,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut dst_logits,
                );
                let dst_base = MASK_ITEM_DST_OFFSET + src * UNIT_SLOTS;
                let dst_mask = &mask[dst_base..dst_base + UNIT_SLOTS];
                let (_, lp_d, ent_d, am_d, _) = masked_log_softmax(&dst_logits, dst_mask);
                let dst = if deterministic {
                    am_d
                } else {
                    sample_masked(&dst_logits, dst_mask, temp, &mut rng)
                };
                total_lp += lp_d[dst];
                total_ent += ent_d;
                (src as u8, dst as u8)
            }
            8 => {
                let mut logits = [0.0f32; ORB_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_orb,
                    &q_cond,
                    &bb.h_out[TOK_ORB_START * d..(TOK_ORB_START + ORB_SLOTS) * d],
                    ORB_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_COLLECT_ORB_OFFSET..MASK_COLLECT_ORB_OFFSET + ORB_SLOTS];
                let (_, lp, ent, am, _) = masked_log_softmax(&logits, sub_mask);
                let idx = if deterministic {
                    am
                } else {
                    sample_masked(&logits, sub_mask, temp, &mut rng)
                };
                total_lp += lp[idx];
                total_ent += ent;
                (idx as u8, 0u8)
            }
            _ => (0u8, 0u8),
        };

        (
            (a_type as u8, arg0, arg1),
            total_lp,
            bb.value,
            total_ent,
            bb.winrate_pred,
        )
    }

    fn eval_single_inference(
        &self,
        obs: &[f32],
        mask: &[u8],
        action: (u8, u8, u8),
    ) -> (f32, f32, f32, f32) {
        let d = self.config.d_model;
        let bb = self.forward_backbone_inference(obs);
        let eff = build_effective_mask(mask);
        let a_type = action.0 as usize;
        let arg0 = action.1 as usize;
        let arg1 = action.2 as usize;

        if a_type >= NUM_ACTION_TYPES || eff.types[a_type] == 0 {
            return (0.0, bb.value, 0.0, bb.winrate_pred);
        }
        let (_, type_lp, type_ent, _, any_legal) =
            masked_log_softmax(&bb.type_logits, &eff.types);
        if !any_legal {
            return (0.0, bb.value, 0.0, bb.winrate_pred);
        }
        let mut total_lp = type_lp[a_type];
        let mut total_ent = type_ent;

        let mut q_cond = vec![0.0f32; d];
        let emb_row = &self.params[self.layout.act_type_emb.start + a_type * d
            ..self.layout.act_type_emb.start + (a_type + 1) * d];
        for j in 0..d {
            q_cond[j] = bb.global[j] + emb_row[j];
        }

        match a_type {
            0 if arg0 < SHOP_SLOTS => {
                let mut logits = [0.0f32; SHOP_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_shop,
                    &q_cond,
                    &bb.h_out[TOK_SHOP_START * d..(TOK_SHOP_START + SHOP_SLOTS) * d],
                    SHOP_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_BUY_SHOP_OFFSET..MASK_BUY_SHOP_OFFSET + SHOP_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            3 if arg0 < MODAL_SLOTS => {
                let mut logits = [0.0f32; MODAL_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_modal,
                    &q_cond,
                    &bb.h_out[TOK_MODAL_START * d..(TOK_MODAL_START + MODAL_SLOTS) * d],
                    MODAL_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_PICK_MODAL_OFFSET..MASK_PICK_MODAL_OFFSET + MODAL_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            5 if arg0 < UNIT_SLOTS => {
                let mut logits = [0.0f32; UNIT_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_sell,
                    &q_cond,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_SELL_SLOT_OFFSET..MASK_SELL_SLOT_OFFSET + UNIT_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            6 if arg0 < UNIT_SLOTS && arg1 < UNIT_SLOTS => {
                let mut src_logits = [0.0f32; UNIT_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_move_src,
                    &q_cond,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut src_logits,
                );
                let (_, lp_s, ent_s, _, ok_s) = masked_log_softmax(&src_logits, &eff.move_src);
                if ok_s && eff.move_src[arg0] != 0 {
                    total_lp += lp_s[arg0];
                    total_ent += ent_s;
                }
                let mut dst_logits = [0.0f32; UNIT_SLOTS];
                let src_vec = &bb.unit_slots[arg0 * d..(arg0 + 1) * d];
                self.cond_pointer_fwd_logits(
                    &self.layout.ptr_move_dst,
                    &q_cond,
                    src_vec,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut dst_logits,
                );
                let dst_base = MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS;
                let dst_mask = &mask[dst_base..dst_base + UNIT_SLOTS];
                let (_, lp_d, ent_d, _, ok_d) = masked_log_softmax(&dst_logits, dst_mask);
                if ok_d && dst_mask[arg1] != 0 {
                    total_lp += lp_d[arg1];
                    total_ent += ent_d;
                }
            }
            7 if arg0 < ITEM_SLOTS && arg1 < UNIT_SLOTS => {
                let mut src_logits = [0.0f32; ITEM_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_item_src,
                    &q_cond,
                    &bb.h_out[TOK_ITEM_START * d..(TOK_ITEM_START + ITEM_SLOTS) * d],
                    ITEM_SLOTS,
                    &mut src_logits,
                );
                let (_, lp_s, ent_s, _, ok_s) = masked_log_softmax(&src_logits, &eff.item_src);
                if ok_s && eff.item_src[arg0] != 0 {
                    total_lp += lp_s[arg0];
                    total_ent += ent_s;
                }
                let mut dst_logits = [0.0f32; UNIT_SLOTS];
                let src_tok = TOK_ITEM_START + arg0;
                let src_vec = &bb.h_out[src_tok * d..(src_tok + 1) * d];
                self.cond_pointer_fwd_logits(
                    &self.layout.ptr_item_dst,
                    &q_cond,
                    src_vec,
                    &bb.unit_slots,
                    UNIT_SLOTS,
                    &mut dst_logits,
                );
                let dst_base = MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS;
                let dst_mask = &mask[dst_base..dst_base + UNIT_SLOTS];
                let (_, lp_d, ent_d, _, ok_d) = masked_log_softmax(&dst_logits, dst_mask);
                if ok_d && dst_mask[arg1] != 0 {
                    total_lp += lp_d[arg1];
                    total_ent += ent_d;
                }
            }
            8 if arg0 < ORB_SLOTS => {
                let mut logits = [0.0f32; ORB_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_orb,
                    &q_cond,
                    &bb.h_out[TOK_ORB_START * d..(TOK_ORB_START + ORB_SLOTS) * d],
                    ORB_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_COLLECT_ORB_OFFSET..MASK_COLLECT_ORB_OFFSET + ORB_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            _ => {}
        }

        (total_lp, bb.value, total_ent, bb.winrate_pred)
    }

    // =========================================================================
    // Exact Analytic Backpropagation (BC & PPO)
    // =========================================================================

    fn bc_sample_fwd_bwd(
        &self,
        obs: &[f32],
        mask: &[u8],
        action: (u8, u8, u8),
        sample_weight: f32,
        value_target: Option<f32>,
        grads: &mut [f32],
    ) -> (f32, f32, f32, bool, bool) {
        let cache = self.forward_backbone_cached(obs);
        let eff = build_effective_mask(mask);

        let a_type = action.0 as usize;
        let arg0 = action.1 as usize;
        let arg1 = action.2 as usize;

        let valid_type = a_type < NUM_ACTION_TYPES && eff.types[a_type] != 0;
        let g_lp = if valid_type { -sample_weight } else { 0.0 };
        let g_ent = 0.0f32;

        let (v_loss, g_val) = match value_target {
            Some(vt) => {
                let diff = cache.value - vt;
                (0.5 * diff * diff, sample_weight * diff)
            }
            None => (0.0, 0.0),
        };

        let (total_lp, total_ent, hit_top1, hit_type) = self.heads_and_backbone_bwd(
            obs,
            mask,
            &eff,
            &cache,
            a_type,
            arg0,
            arg1,
            g_lp,
            g_ent,
            g_val,
            grads,
        );

        let p_loss = if valid_type { -total_lp } else { 0.0 };
        (p_loss, v_loss, total_ent, hit_top1, hit_type)
    }

    #[allow(clippy::too_many_arguments)]
    fn ppo_sample_fwd_bwd(
        &self,
        obs: &[f32],
        mask: &[u8],
        action: (u8, u8, u8),
        old_log_prob: f32,
        advantage: f32,
        ret: f32,
        old_value: f32,
        ref_log_prob: Option<f32>,
        inv_b: f32,
        clip_eps: f32,
        vf_coef: f32,
        ent_coef: f32,
        kl_coef: f32,
        grads: &mut [f32],
    ) -> (f32, f32, f32, f32, f32, bool) {
        let cache = self.forward_backbone_cached(obs);
        let eff = build_effective_mask(mask);
        let a_type = action.0 as usize;
        let arg0 = action.1 as usize;
        let arg1 = action.2 as usize;

        // First compute exact log_prob & entropy for the action using current weights
        // so we can derive exact scalar sensitivities g_lp, g_ent, g_val before running backprop.
        let (log_p, _ent_fwd) = self.eval_logp_ent_from_cache(&cache, mask, &eff, a_type, arg0, arg1);

        let valid_type = a_type < NUM_ACTION_TYPES && eff.types[a_type] != 0;

        // 1. Clipped PPO surrogate objective
        let log_ratio = (log_p - old_log_prob).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let surr1 = ratio * advantage;
        let ratio_clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
        let surr2 = ratio_clipped * advantage;
        let clipped = (ratio - 1.0).abs() > clip_eps;
        let policy_loss = if surr1 <= surr2 { -surr1 } else { -surr2 };
        let mut g_lp = if valid_type && surr1 <= surr2 {
            -ratio * advantage * inv_b
        } else {
            0.0
        };

        // Approx KL diagnostic (Schulman k3 estimator: non-negative)
        let approx_kl = (ratio - 1.0) - log_ratio;

        // 2. KL-to-BC penalty (non-negative k3 = exp(ref - log_p) - 1 - (ref - log_p))
        let bc_kl = if let Some(rlp) = ref_log_prob {
            let diff = (rlp - log_p).clamp(-10.0, 10.0);
            let exp_d = diff.exp();
            let k3 = (exp_d - 1.0) - diff;
            if valid_type && kl_coef > 0.0 && (rlp - log_p) > -10.0 && (rlp - log_p) < 10.0 {
                // d(k3)/d(log_p) = 1 - exp(rlp - log_p)
                g_lp += kl_coef * (1.0 - exp_d) * inv_b;
            }
            k3
        } else {
            0.0
        };

        // 3. Clipped Value Loss: 0.5 * max((v - r)^2, (clip(v, old_v - eps, old_v + eps) - r)^2)
        let v = cache.value;
        let v_unclipped_err = v - ret;
        let v_unclipped_sq = v_unclipped_err * v_unclipped_err;
        let v_delta = v - old_value;
        let v_clamped = old_value + v_delta.clamp(-clip_eps, clip_eps);
        let v_clipped_err = v_clamped - ret;
        let v_clipped_sq = v_clipped_err * v_clipped_err;
        let v_loss = 0.5 * v_unclipped_sq.max(v_clipped_sq);
        let g_val = if v_unclipped_sq >= v_clipped_sq {
            vf_coef * v_unclipped_err * inv_b
        } else if v_delta.abs() <= clip_eps {
            vf_coef * v_clipped_err * inv_b
        } else {
            0.0
        };

        // 4. Entropy bonus: -ent_coef * entropy
        let g_ent = if valid_type { -ent_coef * inv_b } else { 0.0 };

        let (_lp2, total_ent, _, _) = self.heads_and_backbone_bwd(
            obs,
            mask,
            &eff,
            &cache,
            a_type,
            arg0,
            arg1,
            g_lp,
            g_ent,
            g_val,
            grads,
        );

        (policy_loss, v_loss, total_ent, approx_kl, bc_kl, clipped)
    }

    fn eval_logp_ent_from_cache(
        &self,
        cache: &BackboneCache,
        mask: &[u8],
        eff: &EffectiveMask,
        a_type: usize,
        arg0: usize,
        arg1: usize,
    ) -> (f32, f32) {
        let d = self.config.d_model;
        if a_type >= NUM_ACTION_TYPES || eff.types[a_type] == 0 {
            return (0.0, 0.0);
        }
        let (_, type_lp, type_ent, _, any_legal) =
            masked_log_softmax(&cache.type_logits, &eff.types);
        if !any_legal {
            return (0.0, 0.0);
        }
        let mut total_lp = type_lp[a_type];
        let mut total_ent = type_ent;

        let mut q_cond = vec![0.0f32; d];
        let emb_row = &self.params[self.layout.act_type_emb.start + a_type * d
            ..self.layout.act_type_emb.start + (a_type + 1) * d];
        for j in 0..d {
            q_cond[j] = cache.global[j] + emb_row[j];
        }

        match a_type {
            0 if arg0 < SHOP_SLOTS => {
                let mut logits = [0.0f32; SHOP_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_shop,
                    &q_cond,
                    &cache.h_out[TOK_SHOP_START * d..(TOK_SHOP_START + SHOP_SLOTS) * d],
                    SHOP_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_BUY_SHOP_OFFSET..MASK_BUY_SHOP_OFFSET + SHOP_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            3 if arg0 < MODAL_SLOTS => {
                let mut logits = [0.0f32; MODAL_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_modal,
                    &q_cond,
                    &cache.h_out[TOK_MODAL_START * d..(TOK_MODAL_START + MODAL_SLOTS) * d],
                    MODAL_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_PICK_MODAL_OFFSET..MASK_PICK_MODAL_OFFSET + MODAL_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            5 if arg0 < UNIT_SLOTS => {
                let mut logits = [0.0f32; UNIT_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_sell,
                    &q_cond,
                    &cache.unit_slots,
                    UNIT_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_SELL_SLOT_OFFSET..MASK_SELL_SLOT_OFFSET + UNIT_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            6 if arg0 < UNIT_SLOTS && arg1 < UNIT_SLOTS => {
                let mut src_logits = [0.0f32; UNIT_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_move_src,
                    &q_cond,
                    &cache.unit_slots,
                    UNIT_SLOTS,
                    &mut src_logits,
                );
                let (_, lp_s, ent_s, _, ok_s) = masked_log_softmax(&src_logits, &eff.move_src);
                if ok_s && eff.move_src[arg0] != 0 {
                    total_lp += lp_s[arg0];
                    total_ent += ent_s;
                }
                let mut dst_logits = [0.0f32; UNIT_SLOTS];
                let src_vec = &cache.unit_slots[arg0 * d..(arg0 + 1) * d];
                self.cond_pointer_fwd_logits(
                    &self.layout.ptr_move_dst,
                    &q_cond,
                    src_vec,
                    &cache.unit_slots,
                    UNIT_SLOTS,
                    &mut dst_logits,
                );
                let dst_base = MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS;
                let dst_mask = &mask[dst_base..dst_base + UNIT_SLOTS];
                let (_, lp_d, ent_d, _, ok_d) = masked_log_softmax(&dst_logits, dst_mask);
                if ok_d && dst_mask[arg1] != 0 {
                    total_lp += lp_d[arg1];
                    total_ent += ent_d;
                }
            }
            7 if arg0 < ITEM_SLOTS && arg1 < UNIT_SLOTS => {
                let mut src_logits = [0.0f32; ITEM_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_item_src,
                    &q_cond,
                    &cache.h_out[TOK_ITEM_START * d..(TOK_ITEM_START + ITEM_SLOTS) * d],
                    ITEM_SLOTS,
                    &mut src_logits,
                );
                let (_, lp_s, ent_s, _, ok_s) = masked_log_softmax(&src_logits, &eff.item_src);
                if ok_s && eff.item_src[arg0] != 0 {
                    total_lp += lp_s[arg0];
                    total_ent += ent_s;
                }
                let mut dst_logits = [0.0f32; UNIT_SLOTS];
                let src_tok = TOK_ITEM_START + arg0;
                let src_vec = &cache.h_out[src_tok * d..(src_tok + 1) * d];
                self.cond_pointer_fwd_logits(
                    &self.layout.ptr_item_dst,
                    &q_cond,
                    src_vec,
                    &cache.unit_slots,
                    UNIT_SLOTS,
                    &mut dst_logits,
                );
                let dst_base = MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS;
                let dst_mask = &mask[dst_base..dst_base + UNIT_SLOTS];
                let (_, lp_d, ent_d, _, ok_d) = masked_log_softmax(&dst_logits, dst_mask);
                if ok_d && dst_mask[arg1] != 0 {
                    total_lp += lp_d[arg1];
                    total_ent += ent_d;
                }
            }
            8 if arg0 < ORB_SLOTS => {
                let mut logits = [0.0f32; ORB_SLOTS];
                self.pointer_fwd_logits(
                    &self.layout.ptr_orb,
                    &q_cond,
                    &cache.h_out[TOK_ORB_START * d..(TOK_ORB_START + ORB_SLOTS) * d],
                    ORB_SLOTS,
                    &mut logits,
                );
                let sub_mask = &mask[MASK_COLLECT_ORB_OFFSET..MASK_COLLECT_ORB_OFFSET + ORB_SLOTS];
                let (_, lp, ent, _, ok) = masked_log_softmax(&logits, sub_mask);
                if ok && sub_mask[arg0] != 0 {
                    total_lp += lp[arg0];
                    total_ent += ent;
                }
            }
            _ => {}
        }
        (total_lp, total_ent)
    }

    #[allow(clippy::too_many_arguments)]
    fn heads_and_backbone_bwd(
        &self,
        obs: &[f32],
        mask: &[u8],
        eff: &EffectiveMask,
        cache: &BackboneCache,
        a_type: usize,
        arg0: usize,
        arg1: usize,
        g_lp: f32,
        g_ent: f32,
        g_val: f32,
        grads: &mut [f32],
    ) -> (f32, f32, bool, bool) {
        let d = self.config.d_model;
        let f = self.config.ffn_dim;
        let n_heads = self.config.n_heads;
        let dh = self.config.head_dim();
        let attn_scale = 1.0 / (dh as f32).sqrt();

        let mut d_global = vec![0.0f32; d];
        let mut d_h_out = vec![0.0f32; NUM_TOKENS * d];
        let mut d_unit_slots = vec![0.0f32; UNIT_SLOTS * d];

        // 1. Value Head backward
        if g_val != 0.0 {
            grads[self.layout.val_b2.start] += g_val;
            let d_val_w2 = &mut grads[self.layout.val_w2.clone()];
            let val_w2 = &self.params[self.layout.val_w2.clone()];
            let mut d_val_pre = vec![0.0f32; d];
            for j in 0..d {
                d_val_w2[j] += g_val * cache.val_h[j];
                d_val_pre[j] = gelu_bwd(cache.val_pre[j], g_val * val_w2[j]);
            }
            let (d_vw1, d_vb1) =
                split_mut_two(grads, self.layout.val_w1.clone(), self.layout.val_b1.clone());
            linear_bwd_vec(
                &cache.global,
                &d_val_pre,
                &self.params[self.layout.val_w1.clone()],
                d,
                d,
                &mut d_global,
                d_vw1,
                d_vb1,
            );
        }

        // 2. Step A ActionType head + Step B Pointer heads backward
        let (type_probs, type_lps, type_ent, type_argmax, any_legal) =
            masked_log_softmax(&cache.type_logits, &eff.types);

        let mut total_lp = 0.0f32;
        let mut total_ent = 0.0f32;
        let hit_type = any_legal && type_argmax == a_type;
        let mut hit_top1 = hit_type;

        if any_legal && a_type < NUM_ACTION_TYPES && eff.types[a_type] != 0 {
            total_lp += type_lps[a_type];
            total_ent += type_ent;

            // Step A logit gradients
            let mut d_type_logits = [0.0f32; NUM_ACTION_TYPES];
            for k in 0..NUM_ACTION_TYPES {
                if eff.types[k] != 0 {
                    let p = type_probs[k];
                    let lp = type_lps[k];
                    d_type_logits[k] = g_lp * ((if k == a_type { 1.0 } else { 0.0 }) - p)
                        + g_ent * (-p * (lp + type_ent));
                }
            }
            let (d_atw, d_atb) = split_mut_two(
                grads,
                self.layout.act_type_w.clone(),
                self.layout.act_type_b.clone(),
            );
            linear_bwd_vec(
                &cache.global,
                &d_type_logits,
                &self.params[self.layout.act_type_w.clone()],
                NUM_ACTION_TYPES,
                d,
                &mut d_global,
                d_atw,
                d_atb,
            );

            // Step B pointer heads
            let mut q_cond = vec![0.0f32; d];
            let emb_range = (self.layout.act_type_emb.start + a_type * d)
                ..(self.layout.act_type_emb.start + (a_type + 1) * d);
            for j in 0..d {
                q_cond[j] = cache.global[j] + self.params[emb_range.start + j];
            }
            let mut d_q_cond = vec![0.0f32; d];

            match a_type {
                0 => {
                    let (lp, ent, am) = self.pointer_fwd_bwd(
                        &self.layout.ptr_shop,
                        &q_cond,
                        &cache.h_out[TOK_SHOP_START * d..(TOK_SHOP_START + SHOP_SLOTS) * d],
                        SHOP_SLOTS,
                        &mask[MASK_BUY_SHOP_OFFSET..MASK_BUY_SHOP_OFFSET + SHOP_SLOTS],
                        arg0,
                        g_lp,
                        g_ent,
                        &mut d_q_cond,
                        &mut d_h_out[TOK_SHOP_START * d..(TOK_SHOP_START + SHOP_SLOTS) * d],
                        grads,
                    );
                    total_lp += lp;
                    total_ent += ent;
                    hit_top1 = hit_type && am == arg0;
                }
                3 => {
                    let (lp, ent, am) = self.pointer_fwd_bwd(
                        &self.layout.ptr_modal,
                        &q_cond,
                        &cache.h_out[TOK_MODAL_START * d..(TOK_MODAL_START + MODAL_SLOTS) * d],
                        MODAL_SLOTS,
                        &mask[MASK_PICK_MODAL_OFFSET..MASK_PICK_MODAL_OFFSET + MODAL_SLOTS],
                        arg0,
                        g_lp,
                        g_ent,
                        &mut d_q_cond,
                        &mut d_h_out[TOK_MODAL_START * d..(TOK_MODAL_START + MODAL_SLOTS) * d],
                        grads,
                    );
                    total_lp += lp;
                    total_ent += ent;
                    hit_top1 = hit_type && am == arg0;
                }
                5 => {
                    let (lp, ent, am) = self.pointer_fwd_bwd(
                        &self.layout.ptr_sell,
                        &q_cond,
                        &cache.unit_slots,
                        UNIT_SLOTS,
                        &mask[MASK_SELL_SLOT_OFFSET..MASK_SELL_SLOT_OFFSET + UNIT_SLOTS],
                        arg0,
                        g_lp,
                        g_ent,
                        &mut d_q_cond,
                        &mut d_unit_slots,
                        grads,
                    );
                    total_lp += lp;
                    total_ent += ent;
                    hit_top1 = hit_type && am == arg0;
                }
                6 => {
                    let (lp_s, ent_s, am_s) = self.pointer_fwd_bwd(
                        &self.layout.ptr_move_src,
                        &q_cond,
                        &cache.unit_slots,
                        UNIT_SLOTS,
                        &eff.move_src,
                        arg0,
                        g_lp,
                        g_ent,
                        &mut d_q_cond,
                        &mut d_unit_slots,
                        grads,
                    );
                    total_lp += lp_s;
                    total_ent += ent_s;
                    if arg0 < UNIT_SLOTS {
                        let dst_base = MASK_MOVE_DST_OFFSET + arg0 * UNIT_SLOTS;
                        let mut d_src_vec = vec![0.0f32; d];
                        let (lp_d, ent_d, am_d) = self.cond_pointer_fwd_bwd(
                            &self.layout.ptr_move_dst,
                            &q_cond,
                            &cache.unit_slots[arg0 * d..(arg0 + 1) * d],
                            &cache.unit_slots,
                            UNIT_SLOTS,
                            &mask[dst_base..dst_base + UNIT_SLOTS],
                            arg1,
                            g_lp,
                            g_ent,
                            &mut d_q_cond,
                            &mut d_src_vec,
                            &mut d_unit_slots,
                            grads,
                        );
                        for j in 0..d {
                            d_unit_slots[arg0 * d + j] += d_src_vec[j];
                        }
                        total_lp += lp_d;
                        total_ent += ent_d;
                        hit_top1 = hit_type && am_s == arg0 && am_d == arg1;
                    } else {
                        hit_top1 = false;
                    }
                }
                7 => {
                    let (lp_s, ent_s, am_s) = self.pointer_fwd_bwd(
                        &self.layout.ptr_item_src,
                        &q_cond,
                        &cache.h_out[TOK_ITEM_START * d..(TOK_ITEM_START + ITEM_SLOTS) * d],
                        ITEM_SLOTS,
                        &eff.item_src,
                        arg0,
                        g_lp,
                        g_ent,
                        &mut d_q_cond,
                        &mut d_h_out[TOK_ITEM_START * d..(TOK_ITEM_START + ITEM_SLOTS) * d],
                        grads,
                    );
                    total_lp += lp_s;
                    total_ent += ent_s;
                    if arg0 < ITEM_SLOTS {
                        let src_tok = TOK_ITEM_START + arg0;
                        let dst_base = MASK_ITEM_DST_OFFSET + arg0 * UNIT_SLOTS;
                        let mut d_src_vec = vec![0.0f32; d];
                        let (lp_d, ent_d, am_d) = self.cond_pointer_fwd_bwd(
                            &self.layout.ptr_item_dst,
                            &q_cond,
                            &cache.h_out[src_tok * d..(src_tok + 1) * d],
                            &cache.unit_slots,
                            UNIT_SLOTS,
                            &mask[dst_base..dst_base + UNIT_SLOTS],
                            arg1,
                            g_lp,
                            g_ent,
                            &mut d_q_cond,
                            &mut d_src_vec,
                            &mut d_unit_slots,
                            grads,
                        );
                        for j in 0..d {
                            d_h_out[src_tok * d + j] += d_src_vec[j];
                        }
                        total_lp += lp_d;
                        total_ent += ent_d;
                        hit_top1 = hit_type && am_s == arg0 && am_d == arg1;
                    } else {
                        hit_top1 = false;
                    }
                }
                8 => {
                    let (lp, ent, am) = self.pointer_fwd_bwd(
                        &self.layout.ptr_orb,
                        &q_cond,
                        &cache.h_out[TOK_ORB_START * d..(TOK_ORB_START + ORB_SLOTS) * d],
                        ORB_SLOTS,
                        &mask[MASK_COLLECT_ORB_OFFSET..MASK_COLLECT_ORB_OFFSET + ORB_SLOTS],
                        arg0,
                        g_lp,
                        g_ent,
                        &mut d_q_cond,
                        &mut d_h_out[TOK_ORB_START * d..(TOK_ORB_START + ORB_SLOTS) * d],
                        grads,
                    );
                    total_lp += lp;
                    total_ent += ent;
                    hit_top1 = hit_type && am == arg0;
                }
                _ => {
                    // 0-arg actions (1, 2, 4, 9)
                }
            }

            // Route d_q_cond into d_global and d_act_type_emb[a_type]
            for j in 0..d {
                d_global[j] += d_q_cond[j];
                grads[emb_range.start + j] += d_q_cond[j];
            }
        }

        // 3. Route d_unit_slots back to unit_slot_emb, board tokens, and bench tokens
        {
            let d_use = &mut grads[self.layout.unit_slot_emb.clone()];
            for i in 0..(UNIT_SLOTS * d) {
                d_use[i] += d_unit_slots[i];
            }
        }
        for i in 0..12 {
            if let Some(rel_tid) = cache.board_tile_map[i] {
                let tok = TOK_BOARD_START + i;
                for j in 0..d {
                    d_h_out[tok * d + j] += d_unit_slots[rel_tid * d + j];
                }
            }
        }
        for b in 0..BENCH_SLOTS {
            let slot = BLUE_BOARD_SLOTS + b;
            let tok = TOK_BENCH_START + b;
            for j in 0..d {
                d_h_out[tok * d + j] += d_unit_slots[slot * d + j];
            }
        }

        // 4. Global summary backward
        let mut d_global_pre = vec![0.0f32; d];
        for j in 0..d {
            d_global_pre[j] = gelu_bwd(cache.global_pre[j], d_global[j]);
        }
        let mut d_pool_cat = vec![0.0f32; 2 * d];
        let (d_gw, d_gb) =
            split_mut_two(grads, self.layout.global_w.clone(), self.layout.global_b.clone());
        linear_bwd_vec(
            &cache.pool_cat,
            &d_global_pre,
            &self.params[self.layout.global_w.clone()],
            d,
            2 * d,
            &mut d_pool_cat,
            d_gw,
            d_gb,
        );
        for j in 0..d {
            d_h_out[j] += d_pool_cat[j];
        }
        let inv_t = 1.0 / (NUM_TOKENS as f32);
        for tok in 0..NUM_TOKENS {
            let row = &mut d_h_out[tok * d..(tok + 1) * d];
            for j in 0..d {
                row[j] += d_pool_cat[d + j] * inv_t;
            }
        }

        // 5. Final LayerNorm backward
        let mut d_h = vec![0.0f32; NUM_TOKENS * d];
        let (d_flng, d_flnb) = split_mut_two(
            grads,
            self.layout.final_ln_g.clone(),
            self.layout.final_ln_b.clone(),
        );
        layernorm_bwd(
            &d_h_out,
            &cache.final_ln_xhat,
            &cache.final_ln_inv_std,
            &self.params[self.layout.final_ln_g.clone()],
            NUM_TOKENS,
            d,
            &mut d_h,
            d_flng,
            d_flnb,
        );

        // 6. Reverse pass through all L Transformer blocks
        let mut d_ff1_act = vec![0.0f32; NUM_TOKENS * f];
        let mut d_ff1_pre = vec![0.0f32; NUM_TOKENS * f];
        let mut d_v_ln2 = vec![0.0f32; NUM_TOKENS * d];
        let mut d_ctx = vec![0.0f32; NUM_TOKENS * d];
        let mut d_q = vec![0.0f32; NUM_TOKENS * d];
        let mut d_k = vec![0.0f32; NUM_TOKENS * d];
        let mut d_v = vec![0.0f32; NUM_TOKENS * d];
        let mut d_u = vec![0.0f32; NUM_TOKENS * d];
        let mut dp = [0.0f32; NUM_TOKENS];

        for l in (0..self.config.n_layers).rev() {
            let layer = &self.layout.layers[l];
            let lc = &cache.layers[l];

            // FFN residual: h_next = h1 + ff2_out -> d_h1 starts as d_h
            let mut d_h1 = d_h.clone();

            d_ff1_act.fill(0.0);
            {
                let (d_w, d_b) = split_mut_two(grads, layer.ff2_w.clone(), layer.ff2_b.clone());
                linear_bwd(
                    &lc.ff1_act,
                    &d_h,
                    &self.params[layer.ff2_w.clone()],
                    NUM_TOKENS,
                    d,
                    f,
                    &mut d_ff1_act,
                    d_w,
                    d_b,
                );
            }
            for i in 0..(NUM_TOKENS * f) {
                d_ff1_pre[i] = gelu_bwd(lc.ff1_pre[i], d_ff1_act[i]);
            }
            d_v_ln2.fill(0.0);
            {
                let (d_w, d_b) = split_mut_two(grads, layer.ff1_w.clone(), layer.ff1_b.clone());
                linear_bwd(
                    &lc.v_ln2,
                    &d_ff1_pre,
                    &self.params[layer.ff1_w.clone()],
                    NUM_TOKENS,
                    f,
                    d,
                    &mut d_v_ln2,
                    d_w,
                    d_b,
                );
            }
            {
                let (d_g, d_b) = split_mut_two(grads, layer.ln2_g.clone(), layer.ln2_b.clone());
                layernorm_bwd(
                    &d_v_ln2,
                    &lc.ln2_xhat,
                    &lc.ln2_inv_std,
                    &self.params[layer.ln2_g.clone()],
                    NUM_TOKENS,
                    d,
                    &mut d_h1,
                    d_g,
                    d_b,
                );
            }

            // MHSA residual: h1 = h_in + attn_out -> d_h_in starts as d_h1
            d_h.copy_from_slice(&d_h1);

            d_ctx.fill(0.0);
            {
                let (d_w, d_b) = split_mut_two(grads, layer.wo.clone(), layer.bo.clone());
                linear_bwd(
                    &lc.ctx,
                    &d_h1,
                    &self.params[layer.wo.clone()],
                    NUM_TOKENS,
                    d,
                    d,
                    &mut d_ctx,
                    d_w,
                    d_b,
                );
            }

            d_q.fill(0.0);
            d_k.fill(0.0);
            d_v.fill(0.0);
            for head in 0..n_heads {
                let off = head * dh;
                let head_attn_base = head * NUM_TOKENS * NUM_TOKENS;
                for i in 0..NUM_TOKENS {
                    let row_attn = &lc.attn[head_attn_base + i * NUM_TOKENS
                        ..head_attn_base + (i + 1) * NUM_TOKENS];
                    let dci = &d_ctx[i * d + off..i * d + off + dh];
                    let mut dot_p_dp = 0.0f32;
                    for j in 0..NUM_TOKENS {
                        let vj = &lc.v[j * d + off..j * d + off + dh];
                        let dp_j = dot_slice(dci, vj);
                        dp[j] = dp_j;
                        dot_p_dp += row_attn[j] * dp_j;
                        let dvj = &mut d_v[j * d + off..j * d + off + dh];
                        axpy_slice(dvj, row_attn[j], dci);
                    }
                    let qi = &lc.q[i * d + off..i * d + off + dh];
                    let dqi = &mut d_q[i * d + off..i * d + off + dh];
                    for j in 0..NUM_TOKENS {
                        let ds = row_attn[j] * (dp[j] - dot_p_dp) * attn_scale;
                        let kj = &lc.k[j * d + off..j * d + off + dh];
                        axpy_slice(dqi, ds, kj);
                        let dkj = &mut d_k[j * d + off..j * d + off + dh];
                        axpy_slice(dkj, ds, qi);
                    }
                }
            }

            d_u.fill(0.0);
            {
                let (d_w, d_b) = split_mut_two(grads, layer.wq.clone(), layer.bq.clone());
                linear_bwd(
                    &lc.u,
                    &d_q,
                    &self.params[layer.wq.clone()],
                    NUM_TOKENS,
                    d,
                    d,
                    &mut d_u,
                    d_w,
                    d_b,
                );
            }
            {
                let (d_w, d_b) = split_mut_two(grads, layer.wk.clone(), layer.bk.clone());
                linear_bwd(
                    &lc.u,
                    &d_k,
                    &self.params[layer.wk.clone()],
                    NUM_TOKENS,
                    d,
                    d,
                    &mut d_u,
                    d_w,
                    d_b,
                );
            }
            {
                let (d_w, d_b) = split_mut_two(grads, layer.wv.clone(), layer.bv.clone());
                linear_bwd(
                    &lc.u,
                    &d_v,
                    &self.params[layer.wv.clone()],
                    NUM_TOKENS,
                    d,
                    d,
                    &mut d_u,
                    d_w,
                    d_b,
                );
            }

            {
                let (d_g, d_b) = split_mut_two(grads, layer.ln1_g.clone(), layer.ln1_b.clone());
                layernorm_bwd(
                    &d_u,
                    &lc.ln1_xhat,
                    &lc.ln1_inv_std,
                    &self.params[layer.ln1_g.clone()],
                    NUM_TOKENS,
                    d,
                    &mut d_h,
                    d_g,
                    d_b,
                );
            }
        }

        // 7. Slot embeddings & input projection backward
        {
            let d_slot = &mut grads[self.layout.slot_emb.clone()];
            for i in 0..(NUM_TOKENS * d) {
                d_slot[i] += d_h[i];
            }
        }
        {
            let (d_inw, d_inb) = split_mut_two(
                grads,
                self.layout.in_proj_w.clone(),
                self.layout.in_proj_b.clone(),
            );
            linear_bwd_params_only(obs, &d_h, NUM_TOKENS, d, TOKEN_DIM, d_inw, d_inb);
        }

        (total_lp, total_ent, hit_top1, hit_type)
    }
}

// =============================================================================
// Initialization & Low-Level Vectorized Math Kernels
// =============================================================================

#[inline]
fn split_mut_two(buf: &mut [f32], r1: Range<usize>, r2: Range<usize>) -> (&mut [f32], &mut [f32]) {
    if r1.end <= r2.start {
        let (left, right) = buf.split_at_mut(r2.start);
        (&mut left[r1], &mut right[0..(r2.end - r2.start)])
    } else {
        assert!(r2.end <= r1.start, "overlapping parameter ranges");
        let (left, right) = buf.split_at_mut(r1.start);
        (&mut right[0..(r1.end - r1.start)], &mut left[r2])
    }
}

fn fill_xavier(
    rng: &mut SplitMix64,
    params: &mut [f32],
    range: &Range<usize>,
    fan_in: usize,
    fan_out: usize,
    scale: f32,
) {
    let bound = scale * (6.0 / ((fan_in + fan_out) as f32)).sqrt();
    for p in &mut params[range.clone()] {
        *p = rng.next_uniform(bound);
    }
}

fn fill_normal(rng: &mut SplitMix64, params: &mut [f32], range: &Range<usize>, std: f32) {
    for p in &mut params[range.clone()] {
        *p = rng.next_normal() * std;
    }
}

fn init_params(cfg: &EntityTransformerConfig, layout: &ParamLayout, params: &mut [f32]) {
    let mut rng = SplitMix64::new(cfg.seed);
    let d = cfg.d_model;
    let f = cfg.ffn_dim;

    fill_xavier(&mut rng, params, &layout.in_proj_w, TOKEN_DIM, d, 1.0);
    fill_normal(&mut rng, params, &layout.slot_emb, 0.02);

    let resid_scale = 1.0 / ((2 * cfg.n_layers) as f32).sqrt();
    for layer in &layout.layers {
        params[layer.ln1_g.clone()].fill(1.0);
        params[layer.ln2_g.clone()].fill(1.0);
        fill_xavier(&mut rng, params, &layer.wq, d, d, 1.0);
        fill_xavier(&mut rng, params, &layer.wk, d, d, 1.0);
        fill_xavier(&mut rng, params, &layer.wv, d, d, 1.0);
        fill_xavier(&mut rng, params, &layer.wo, d, d, resid_scale);
        fill_xavier(&mut rng, params, &layer.ff1_w, d, f, 1.0);
        fill_xavier(&mut rng, params, &layer.ff2_w, f, d, resid_scale);
    }

    params[layout.final_ln_g.clone()].fill(1.0);
    fill_xavier(&mut rng, params, &layout.global_w, 2 * d, d, 1.0);
    // Small head init keeps initial policy near-uniform across legal actions (high initial entropy).
    fill_xavier(&mut rng, params, &layout.act_type_w, d, NUM_ACTION_TYPES, 0.1);
    fill_normal(&mut rng, params, &layout.act_type_emb, 0.05);
    fill_normal(&mut rng, params, &layout.unit_slot_emb, 0.05);

    for ptr in [
        &layout.ptr_shop,
        &layout.ptr_modal,
        &layout.ptr_sell,
        &layout.ptr_move_src,
        &layout.ptr_item_src,
        &layout.ptr_orb,
    ] {
        fill_xavier(&mut rng, params, &ptr.q_w, d, d, 0.5);
        fill_xavier(&mut rng, params, &ptr.k_w, d, d, 0.5);
    }
    for ptr in [&layout.ptr_move_dst, &layout.ptr_item_dst] {
        fill_xavier(&mut rng, params, &ptr.q_cond_w, d, d, 0.5);
        fill_xavier(&mut rng, params, &ptr.q_src_w, d, d, 0.5);
        fill_xavier(&mut rng, params, &ptr.k_w, d, d, 0.5);
    }

    fill_xavier(&mut rng, params, &layout.val_w1, d, d, 1.0);
    fill_xavier(&mut rng, params, &layout.val_w2, d, 1, 0.1);
    fill_xavier(&mut rng, params, &layout.wr_w, d, 1, 0.1);
}

fn validate_batch_shapes(
    obs_len: usize,
    mask_len: usize,
    batch_size: usize,
) -> Result<(), NnError> {
    if obs_len != batch_size * OBS_FLAT_LEN {
        return Err(NnError::InvalidShape(format!(
            "obs_buf length {} != batch_size ({}) * {}",
            obs_len, batch_size, OBS_FLAT_LEN
        )));
    }
    if mask_len != batch_size * ACTION_MASK_LEN {
        return Err(NnError::InvalidShape(format!(
            "mask_buf length {} != batch_size ({}) * {}",
            mask_len, batch_size, ACTION_MASK_LEN
        )));
    }
    Ok(())
}

/// Builds hierarchically consistent legal action masks so zero illegal actions can ever be sampled.
fn build_effective_mask(mask: &[u8]) -> EffectiveMask {
    let mut types = [0u8; NUM_ACTION_TYPES];
    let mut move_src = [0u8; UNIT_SLOTS];
    let mut item_src = [0u8; ITEM_SLOTS];

    if mask[MASK_ACTION_TYPE_OFFSET] != 0
        && mask[MASK_BUY_SHOP_OFFSET..MASK_BUY_SHOP_OFFSET + SHOP_SLOTS]
            .iter()
            .any(|&v| v != 0)
    {
        types[0] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 1] != 0 {
        types[1] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 2] != 0 {
        types[2] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 3] != 0
        && mask[MASK_PICK_MODAL_OFFSET..MASK_PICK_MODAL_OFFSET + MODAL_SLOTS]
            .iter()
            .any(|&v| v != 0)
    {
        types[3] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 4] != 0 {
        types[4] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 5] != 0
        && mask[MASK_SELL_SLOT_OFFSET..MASK_SELL_SLOT_OFFSET + UNIT_SLOTS]
            .iter()
            .any(|&v| v != 0)
    {
        types[5] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 6] != 0 {
        let mut any_move = false;
        for src in 0..UNIT_SLOTS {
            if mask[MASK_MOVE_SRC_OFFSET + src] != 0 {
                let base = MASK_MOVE_DST_OFFSET + src * UNIT_SLOTS;
                if mask[base..base + UNIT_SLOTS].iter().any(|&v| v != 0) {
                    move_src[src] = 1;
                    any_move = true;
                }
            }
        }
        if any_move {
            types[6] = 1;
        }
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 7] != 0 {
        let mut any_item = false;
        for src in 0..ITEM_SLOTS {
            if mask[MASK_ITEM_SRC_OFFSET + src] != 0 {
                let base = MASK_ITEM_DST_OFFSET + src * UNIT_SLOTS;
                if mask[base..base + UNIT_SLOTS].iter().any(|&v| v != 0) {
                    item_src[src] = 1;
                    any_item = true;
                }
            }
        }
        if any_item {
            types[7] = 1;
        }
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 8] != 0
        && mask[MASK_COLLECT_ORB_OFFSET..MASK_COLLECT_ORB_OFFSET + ORB_SLOTS]
            .iter()
            .any(|&v| v != 0)
    {
        types[8] = 1;
    }
    if mask[MASK_ACTION_TYPE_OFFSET + 9] != 0 {
        types[9] = 1;
    }

    EffectiveMask {
        types,
        move_src,
        item_src,
    }
}

fn masked_log_softmax(logits: &[f32], mask: &[u8]) -> (Vec<f32>, Vec<f32>, f32, usize, bool) {
    let n = logits.len();
    let mut probs = vec![0.0f32; n];
    let mut log_probs = vec![ILLEGAL_LOGIT; n];

    let mut max_l = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    let mut any_legal = false;
    for i in 0..n {
        if mask[i] != 0 {
            if !any_legal || logits[i] > max_l {
                max_l = logits[i];
                argmax = i;
                any_legal = true;
            }
        }
    }
    if !any_legal {
        return (probs, log_probs, 0.0, 0, false);
    }

    let mut sum_exp = 0.0f32;
    for i in 0..n {
        if mask[i] != 0 {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum_exp += e;
        }
    }
    let log_z = sum_exp.max(1e-30).ln();
    let inv_sum = 1.0 / sum_exp.max(1e-30);
    let mut entropy = 0.0f32;
    for i in 0..n {
        if mask[i] != 0 {
            let p = probs[i] * inv_sum;
            let lp = (logits[i] - max_l) - log_z;
            probs[i] = p;
            log_probs[i] = lp;
            if p > 0.0 {
                entropy -= p * lp;
            }
        }
    }
    (probs, log_probs, entropy.max(0.0), argmax, true)
}

fn sample_masked(logits: &[f32], mask: &[u8], temperature: f32, rng: &mut SplitMix64) -> usize {
    let n = logits.len();
    let inv_t = 1.0 / temperature.max(1e-6);
    let mut max_l = f32::NEG_INFINITY;
    let mut first_legal = 0usize;
    let mut any_legal = false;
    for i in 0..n {
        if mask[i] != 0 {
            if !any_legal {
                first_legal = i;
                any_legal = true;
            }
            let s = logits[i] * inv_t;
            if s > max_l {
                max_l = s;
            }
        }
    }
    if !any_legal {
        return 0;
    }

    let mut sum_e = 0.0f32;
    let mut weights = [0.0f32; UNIT_SLOTS];
    for i in 0..n {
        if mask[i] != 0 {
            let e = (logits[i] * inv_t - max_l).exp();
            weights[i] = e;
            sum_e += e;
        }
    }

    let target = rng.next_f32_open01() * sum_e;
    let mut acc = 0.0f32;
    let mut last_legal = first_legal;
    for i in 0..n {
        if mask[i] != 0 {
            last_legal = i;
            acc += weights[i];
            if acc >= target {
                return i;
            }
        }
    }
    last_legal
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn axpy_slice(dst: &mut [f32], alpha: f32, src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

#[inline]
fn gelu_fwd(x: f32) -> f32 {
    let u = GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

#[inline]
fn gelu_bwd(x: f32, dy: f32) -> f32 {
    let x2 = x * x;
    let u = GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * x2 * x);
    let t = u.tanh();
    let sech2 = 1.0 - t * t;
    let du = GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * x2);
    dy * (0.5 * (1.0 + t) + 0.5 * x * sech2 * du)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn linear_fwd(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    b: &[f32],
    out_dim: usize,
    y: &mut [f32],
) {
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let y_row = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            y_row[o] = b[o] + dot_slice(x_row, w_row);
        }
    }
}

#[inline]
fn linear_nobias_vec(x: &[f32], w: &[f32], dim: usize, y: &mut [f32]) {
    for o in 0..dim {
        let w_row = &w[o * dim..(o + 1) * dim];
        y[o] = dot_slice(x, w_row);
    }
}

#[inline]
fn linear_nobias_bwd_vec(
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    dim: usize,
    dx: &mut [f32],
    dw: &mut [f32],
) {
    for o in 0..dim {
        let dyo = dy[o];
        if dyo == 0.0 {
            continue;
        }
        let w_row = &w[o * dim..(o + 1) * dim];
        let dw_row = &mut dw[o * dim..(o + 1) * dim];
        axpy_slice(dx, dyo, w_row);
        axpy_slice(dw_row, dyo, x);
    }
}

#[inline]
fn linear_bwd_vec(
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
) {
    for o in 0..out_dim {
        let dyo = dy[o];
        if dyo == 0.0 {
            continue;
        }
        db[o] += dyo;
        let w_row = &w[o * in_dim..(o + 1) * in_dim];
        let dw_row = &mut dw[o * in_dim..(o + 1) * in_dim];
        axpy_slice(dx, dyo, w_row);
        axpy_slice(dw_row, dyo, x);
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_bwd(
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
) {
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let dy_row = &dy[r * out_dim..(r + 1) * out_dim];
        let dx_row = &mut dx[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let dyo = dy_row[o];
            db[o] += dyo;
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let dw_row = &mut dw[o * in_dim..(o + 1) * in_dim];
            axpy_slice(dx_row, dyo, w_row);
            axpy_slice(dw_row, dyo, x_row);
        }
    }
}

fn linear_bwd_params_only(
    x: &[f32],
    dy: &[f32],
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    dw: &mut [f32],
    db: &mut [f32],
) {
    for r in 0..rows {
        let x_row = &x[r * in_dim..(r + 1) * in_dim];
        let dy_row = &dy[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let dyo = dy_row[o];
            db[o] += dyo;
            let dw_row = &mut dw[o * in_dim..(o + 1) * in_dim];
            axpy_slice(dw_row, dyo, x_row);
        }
    }
}

fn layernorm_fwd_nocache(
    x: &[f32],
    rows: usize,
    dim: usize,
    g: &[f32],
    b: &[f32],
    y: &mut [f32],
) {
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in xr {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in xr {
            let diff = v - mean;
            var += diff * diff;
        }
        var *= inv_d;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        for j in 0..dim {
            yr[j] = g[j] * ((xr[j] - mean) * inv_std) + b[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn layernorm_fwd_cached(
    x: &[f32],
    rows: usize,
    dim: usize,
    g: &[f32],
    b: &[f32],
    y: &mut [f32],
    xhat_out: &mut [f32],
    inv_std_out: &mut [f32],
) {
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let xhr = &mut xhat_out[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in xr {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in xr {
            let diff = v - mean;
            var += diff * diff;
        }
        var *= inv_d;
        let inv_std = 1.0 / (var + LN_EPS).sqrt();
        inv_std_out[r] = inv_std;
        for j in 0..dim {
            let xh = (xr[j] - mean) * inv_std;
            xhr[j] = xh;
            yr[j] = g[j] * xh + b[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn layernorm_bwd(
    dy: &[f32],
    xhat: &[f32],
    inv_std: &[f32],
    g: &[f32],
    rows: usize,
    dim: usize,
    dx: &mut [f32],
    dg: &mut [f32],
    db: &mut [f32],
) {
    let d_f = dim as f32;
    for r in 0..rows {
        let dyr = &dy[r * dim..(r + 1) * dim];
        let xhr = &xhat[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        for j in 0..dim {
            let dyj = dyr[j];
            let xhj = xhr[j];
            dg[j] += dyj * xhj;
            db[j] += dyj;
            let dxhat = dyj * g[j];
            sum1 += dxhat;
            sum2 += dxhat * xhj;
        }
        let scale = inv_std[r] / d_f;
        for j in 0..dim {
            let dxhat = dyr[j] * g[j];
            dxr[j] += scale * (d_f * dxhat - sum1 - xhr[j] * sum2);
        }
    }
}
