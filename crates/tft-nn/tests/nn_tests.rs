//! Comprehensive unit & numerical gradient tests for `tft-nn`.

use std::time::Instant;
use tft_nn::{
    EntityTransformer, EntityTransformerConfig, SplitMix64, ACTION_MASK_LEN, ITEM_SLOTS,
    MASK_ACTION_TYPE_OFFSET, MASK_BUY_SHOP_OFFSET, MASK_COLLECT_ORB_OFFSET, MASK_ITEM_DST_OFFSET,
    MASK_ITEM_SRC_OFFSET, MASK_MOVE_DST_OFFSET, MASK_MOVE_SRC_OFFSET, MASK_PICK_MODAL_OFFSET,
    MASK_SELL_SLOT_OFFSET, MODAL_SLOTS, NUM_ACTION_TYPES, NUM_TOKENS, OBS_FLAT_LEN, ORB_SLOTS,
    SHOP_SLOTS, TOKEN_DIM, UNIT_SLOTS,
};

fn make_synthetic_obs(seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut obs = vec![0.0f32; OBS_FLAT_LEN];
    for tok in 0..NUM_TOKENS {
        for c in 0..TOKEN_DIM {
            obs[tok * TOKEN_DIM + c] = rng.next_uniform(0.8);
        }
        // Set present flags on global, some board tokens, bench, shop, modal, items, orbs.
        obs[tok * TOKEN_DIM + 1] = 1.0;
    }
    // Assign distinct Blue board tiles 0..12 to board tokens 1..13 via f[7] = tile / 27.0
    for i in 0..12 {
        let tok = 1 + i;
        let tile = (i * 2 + 1) % 28;
        obs[tok * TOKEN_DIM + 1] = 1.0;
        obs[tok * TOKEN_DIM + 7] = (tile as f32) / 27.0;
    }
    obs
}

fn make_rich_mask(seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut mask = vec![0u8; ACTION_MASK_LEN];

    // Allow all 10 action types with valid sub-masks so every pointer head is exercised.
    for t in 0..NUM_ACTION_TYPES {
        mask[MASK_ACTION_TYPE_OFFSET + t] = 1;
    }
    for s in 0..SHOP_SLOTS {
        if s < 3 || rng.next_f32_open01() < 0.5 {
            mask[MASK_BUY_SHOP_OFFSET + s] = 1;
        }
    }
    for m in 0..MODAL_SLOTS {
        if m < 3 {
            mask[MASK_PICK_MODAL_OFFSET + m] = 1;
        }
    }
    for u in [1usize, 3, 5, 28, 29, 31] {
        mask[MASK_SELL_SLOT_OFFSET + u] = 1;
        mask[MASK_MOVE_SRC_OFFSET + u] = 1;
        for dst in [0usize, 2, 4, 7, 28, 30, 36] {
            if dst != u {
                mask[MASK_MOVE_DST_OFFSET + u * UNIT_SLOTS + dst] = 1;
            }
        }
    }
    for it in [0usize, 2, 5] {
        mask[MASK_ITEM_SRC_OFFSET + it] = 1;
        for dst in [1usize, 3, 28, 29] {
            mask[MASK_ITEM_DST_OFFSET + it * UNIT_SLOTS + dst] = 1;
        }
    }
    for o in [0usize, 1, 4] {
        mask[MASK_COLLECT_ORB_OFFSET + o] = 1;
    }
    mask
}

fn is_action_legal(act: (u8, u8, u8), mask: &[u8]) -> bool {
    let t = act.0 as usize;
    let a0 = act.1 as usize;
    let a1 = act.2 as usize;
    if t >= NUM_ACTION_TYPES || mask[MASK_ACTION_TYPE_OFFSET + t] == 0 {
        return false;
    }
    match t {
        0 => a0 < SHOP_SLOTS && mask[MASK_BUY_SHOP_OFFSET + a0] != 0,
        1 | 2 | 4 | 9 => a0 == 0 && a1 == 0,
        3 => a0 < MODAL_SLOTS && mask[MASK_PICK_MODAL_OFFSET + a0] != 0,
        5 => a0 < UNIT_SLOTS && mask[MASK_SELL_SLOT_OFFSET + a0] != 0,
        6 => {
            a0 < UNIT_SLOTS
                && a1 < UNIT_SLOTS
                && mask[MASK_MOVE_SRC_OFFSET + a0] != 0
                && mask[MASK_MOVE_DST_OFFSET + a0 * UNIT_SLOTS + a1] != 0
        }
        7 => {
            a0 < ITEM_SLOTS
                && a1 < UNIT_SLOTS
                && mask[MASK_ITEM_SRC_OFFSET + a0] != 0
                && mask[MASK_ITEM_DST_OFFSET + a0 * UNIT_SLOTS + a1] != 0
        }
        8 => a0 < ORB_SLOTS && mask[MASK_COLLECT_ORB_OFFSET + a0] != 0,
        _ => false,
    }
}

#[test]
fn finite_difference_gradient_check_bc_all_heads() {
    // Small model dims for fast exhaustive finite-difference checks across EVERY parameter group
    // and EVERY action type (0..10), exercising all pointer heads, LayerNorms, MHSA, GELU FFN,
    // unit slot projection, and Critic Value head!
    let cfg = EntityTransformerConfig {
        d_model: 8,
        n_heads: 2,
        n_layers: 2,
        ffn_dim: 16,
        seed: 1337,
        lr: 1e-3,
        weight_decay: 0.0,
        vocab_hash: "test_hash".into(),
        patch: "19.1b".into(),
        contract_version: 1,
    };
    let mut model = EntityTransformer::new(cfg).unwrap();

    // Batch of 10 samples — one for each action type 0..10!
    let actions: Vec<(u8, u8, u8)> = vec![
        (0, 1, 0),  // BuyShop
        (1, 0, 0),  // RefreshShop
        (2, 0, 0),  // BuyXp
        (3, 2, 0),  // PickModalChoice
        (4, 0, 0),  // ToggleShopLock
        (5, 3, 0),  // SellSlot (board hex 3)
        (6, 28, 4), // MoveOrSwapUnit (bench 0 -> board hex 4)
        (7, 2, 1),  // ApplyItemOrConsumable (item 2 -> board hex 1)
        (8, 4, 0),  // CollectLootOrb
        (9, 0, 0),  // EndPrepPhase
    ];
    let b = actions.len();
    let mut obs_buf = Vec::with_capacity(b * OBS_FLAT_LEN);
    let mut mask_buf = Vec::with_capacity(b * ACTION_MASK_LEN);
    let mut weights = Vec::with_capacity(b);
    let mut v_targets = Vec::with_capacity(b);

    for i in 0..b {
        obs_buf.extend_from_slice(&make_synthetic_obs(100 + i as u64));
        mask_buf.extend_from_slice(&make_rich_mask(200 + i as u64));
        weights.push(0.7 + 0.15 * (i as f32));
        v_targets.push(-0.5 + 0.3 * (i as f32));
    }

    let (_metrics, analytic_grads) = model
        .compute_bc_loss_and_grads(&obs_buf, &mask_buf, &actions, Some(&weights), Some(&v_targets))
        .unwrap();

    let eps = 2e-3f32;
    let mut checked = 0usize;
    let mut max_rel_err = 0.0f32;
    let mut dot_num_ana = 0.0f64;
    let mut norm_num = 0.0f64;
    let mut norm_ana = 0.0f64;

    // Sample up to 6 indices from EVERY single named parameter tensor in ParamLayout!
    for (name, range, _) in &model.layout.named_slices.clone() {
        if name == "wr_w" || name == "wr_b" {
            // Auxiliary winrate head has no BC loss term; verify its analytic grad is strictly 0.
            for idx in range.clone() {
                assert_eq!(analytic_grads[idx], 0.0, "unexpected grad on {name}");
            }
            continue;
        }
        let len = range.end - range.start;
        let stride = (len / 6).max(1);
        let mut offset = 0usize;
        while offset < len {
            let idx = range.start + offset;
            let orig = model.params[idx];

            model.params[idx] = orig + eps;
            let (m_plus, _) = model
                .compute_bc_loss_and_grads(
                    &obs_buf,
                    &mask_buf,
                    &actions,
                    Some(&weights),
                    Some(&v_targets),
                )
                .unwrap();

            model.params[idx] = orig - eps;
            let (m_minus, _) = model
                .compute_bc_loss_and_grads(
                    &obs_buf,
                    &mask_buf,
                    &actions,
                    Some(&weights),
                    Some(&v_targets),
                )
                .unwrap();

            model.params[idx] = orig;

            let num_g = (m_plus.loss - m_minus.loss) / (2.0 * eps);
            let ana_g = analytic_grads[idx];
            let abs_err = (num_g - ana_g).abs();
            let denom = num_g.abs().max(ana_g.abs()).max(1e-2);
            let rel_err = abs_err / denom;

            if rel_err > max_rel_err {
                max_rel_err = rel_err;
            }
            dot_num_ana += (num_g as f64) * (ana_g as f64);
            norm_num += (num_g as f64) * (num_g as f64);
            norm_ana += (ana_g as f64) * (ana_g as f64);
            checked += 1;

            assert!(
                abs_err < 3e-3 || rel_err < 3e-2,
                "BC grad mismatch at {name}[{offset}] (idx={idx}): analytic={ana_g}, numerical={num_g}, abs={abs_err}, rel={rel_err}"
            );
            offset += stride;
        }
    }

    let cosine = dot_num_ana / (norm_num.sqrt() * norm_ana.sqrt()).max(1e-12);
    assert!(checked >= 150, "checked too few params: {checked}");
    assert!(
        cosine > 0.999,
        "BC gradient cosine similarity too low: {cosine} (max_rel_err={max_rel_err})"
    );
}

#[test]
fn finite_difference_gradient_check_ppo_with_entropy_and_kl() {
    let cfg = EntityTransformerConfig {
        d_model: 8,
        n_heads: 2,
        n_layers: 1,
        ffn_dim: 16,
        seed: 4242,
        lr: 1e-3,
        weight_decay: 0.0,
        vocab_hash: "ppo_grad_test".into(),
        patch: "19.1b".into(),
        contract_version: 1,
    };
    let mut model = EntityTransformer::new(cfg).unwrap();

    let actions: Vec<(u8, u8, u8)> = vec![
        (0, 0, 0),
        (5, 29, 0),
        (6, 1, 2),
        (7, 0, 3),
        (8, 1, 0),
        (9, 0, 0),
    ];
    let b = actions.len();
    let mut obs_buf = Vec::with_capacity(b * OBS_FLAT_LEN);
    let mut mask_buf = Vec::with_capacity(b * ACTION_MASK_LEN);
    for i in 0..b {
        obs_buf.extend_from_slice(&make_synthetic_obs(500 + i as u64));
        mask_buf.extend_from_slice(&make_rich_mask(600 + i as u64));
    }

    // Evaluate baseline log_probs & values, then offset slightly so ratio != 1 (but inside clip region)
    // and kl != 0 so surrogate, clipped value, entropy bonus, AND KL-to-BC gradients are all active!
    let eval = model.evaluate_actions(&obs_buf, &mask_buf, &actions).unwrap();
    let old_lps: Vec<f32> = eval.log_probs.iter().map(|&lp| lp - 0.03).collect();
    let ref_lps: Vec<f32> = eval.log_probs.iter().map(|&lp| lp + 0.08).collect();
    let old_vals: Vec<f32> = eval.values.iter().map(|&v| v - 0.02).collect();
    let advs: Vec<f32> = vec![0.8, -0.5, 1.1, -0.7, 0.4, -0.3];
    let rets: Vec<f32> = vec![1.2, -0.8, 0.5, -0.4, 0.9, 0.1];

    let (metrics, analytic_grads) = model
        .compute_ppo_loss_and_grads(
            &obs_buf,
            &mask_buf,
            &actions,
            &old_lps,
            &advs,
            &rets,
            &old_vals,
            Some(&ref_lps),
            0.2,
            0.5,
            0.05,
            0.1,
        )
        .unwrap();
    assert!(metrics.approx_kl >= 0.0);
    assert!(metrics.bc_kl >= 0.0);

    let eps = 2e-3f32;
    let mut dot_num_ana = 0.0f64;
    let mut norm_num = 0.0f64;
    let mut norm_ana = 0.0f64;

    for (name, range, _) in &model.layout.named_slices.clone() {
        if name == "wr_w" || name == "wr_b" {
            continue;
        }
        let len = range.end - range.start;
        let stride = (len / 4).max(1);
        let mut offset = 0usize;
        while offset < len {
            let idx = range.start + offset;
            let orig = model.params[idx];

            model.params[idx] = orig + eps;
            let (m_plus, _) = model
                .compute_ppo_loss_and_grads(
                    &obs_buf,
                    &mask_buf,
                    &actions,
                    &old_lps,
                    &advs,
                    &rets,
                    &old_vals,
                    Some(&ref_lps),
                    0.2,
                    0.5,
                    0.05,
                    0.1,
                )
                .unwrap();

            model.params[idx] = orig - eps;
            let (m_minus, _) = model
                .compute_ppo_loss_and_grads(
                    &obs_buf,
                    &mask_buf,
                    &actions,
                    &old_lps,
                    &advs,
                    &rets,
                    &old_vals,
                    Some(&ref_lps),
                    0.2,
                    0.5,
                    0.05,
                    0.1,
                )
                .unwrap();

            model.params[idx] = orig;

            let num_g = (m_plus.total_loss - m_minus.total_loss) / (2.0 * eps);
            let ana_g = analytic_grads[idx];
            let abs_err = (num_g - ana_g).abs();
            let rel_err = abs_err / num_g.abs().max(ana_g.abs()).max(1e-2);
            assert!(
                abs_err < 4e-3 || rel_err < 4e-2,
                "PPO grad mismatch at {name}[{offset}]: analytic={ana_g}, numerical={num_g}"
            );
            dot_num_ana += (num_g as f64) * (ana_g as f64);
            norm_num += (num_g as f64) * (num_g as f64);
            norm_ana += (ana_g as f64) * (ana_g as f64);
            offset += stride;
        }
    }

    let cosine = dot_num_ana / (norm_num.sqrt() * norm_ana.sqrt()).max(1e-12);
    assert!(cosine > 0.999, "PPO gradient cosine similarity too low: {cosine}");
}

#[test]
fn strict_zero_illegal_actions_across_random_and_adversarial_masks() {
    let model = EntityTransformer::new(EntityTransformerConfig::default()).unwrap();
    let mut rng = SplitMix64::new(999);

    // 1. Test 200 random sparse masks across both deterministic and stochastic sampling.
    for i in 0..200u64 {
        let obs = make_synthetic_obs(1000 + i);
        let mut mask = vec![0u8; ACTION_MASK_LEN];
        let mode = i % 7;
        match mode {
            0 => {
                // Modal exclusive
                mask[MASK_ACTION_TYPE_OFFSET + 3] = 1;
                mask[MASK_PICK_MODAL_OFFSET + (i as usize % 3)] = 1;
            }
            1 => {
                // Only EndPrepPhase
                mask[MASK_ACTION_TYPE_OFFSET + 9] = 1;
            }
            2 => {
                // MoveOrSwap with a decoy empty dst row on src=0 and valid row on src=28
                mask[MASK_ACTION_TYPE_OFFSET + 6] = 1;
                mask[MASK_MOVE_SRC_OFFSET] = 1; // decoy with 0 dsts
                mask[MASK_MOVE_SRC_OFFSET + 28] = 1;
                mask[MASK_MOVE_DST_OFFSET + 28 * UNIT_SLOTS + 5] = 1;
            }
            3 => {
                // ApplyItem with decoy src=0 (no dsts) and valid src=4 -> dst=12
                mask[MASK_ACTION_TYPE_OFFSET + 7] = 1;
                mask[MASK_ITEM_SRC_OFFSET] = 1; // decoy
                mask[MASK_ITEM_SRC_OFFSET + 4] = 1;
                mask[MASK_ITEM_DST_OFFSET + 4 * UNIT_SLOTS + 12] = 1;
            }
            4 => {
                // Single shop slot + orb
                mask[MASK_ACTION_TYPE_OFFSET] = 1;
                mask[MASK_BUY_SHOP_OFFSET + 4] = 1;
                mask[MASK_ACTION_TYPE_OFFSET + 8] = 1;
                mask[MASK_COLLECT_ORB_OFFSET + 7] = 1;
            }
            5 => {
                // Single sell slot
                mask[MASK_ACTION_TYPE_OFFSET + 5] = 1;
                mask[MASK_SELL_SLOT_OFFSET + 36] = 1;
            }
            _ => {
                mask = make_rich_mask(rng.next_u64());
            }
        }

        let det = model.select_action(&obs, &mask, true, 1.0, i).unwrap();
        assert!(
            is_action_legal(det.action, &mask),
            "illegal deterministic action {:?} on case {i} (mode {mode})",
            det.action
        );
        let sto = model.select_action(&obs, &mask, false, 1.3, i + 777).unwrap();
        assert!(
            is_action_legal(sto.action, &mask),
            "illegal stochastic action {:?} on case {i} (mode {mode})",
            sto.action
        );
        assert!(det.log_prob.is_finite() && det.log_prob <= 1e-5);
        assert!(sto.log_prob.is_finite() && sto.log_prob <= 1e-5);
        assert!(det.winrate_pred > 0.0 && det.winrate_pred < 1.0);

        // Verify select_action matches evaluate_actions exactly!
        let eval = model.evaluate_actions(&obs, &mask, &[det.action]).unwrap();
        assert!((det.log_prob - eval.log_probs[0]).abs() < 1e-5);
        assert!((det.value - eval.values[0]).abs() < 1e-5);
        assert!((det.entropy - eval.entropies[0]).abs() < 1e-5);
    }

    // 2. Empty mask (terminal gameover) must not panic or produce NaN.
    let obs = make_synthetic_obs(42);
    let empty_mask = vec![0u8; ACTION_MASK_LEN];
    let res = model.select_action(&obs, &empty_mask, true, 1.0, 0).unwrap();
    assert_eq!(res.action, (9, 0, 0));
    assert!(res.value.is_finite() && res.winrate_pred.is_finite());
}

#[test]
fn bc_convergence_and_checkpoint_patch_migration_roundtrip() {
    let cfg = EntityTransformerConfig {
        d_model: 32,
        n_heads: 4,
        n_layers: 2,
        ffn_dim: 64,
        seed: 2026,
        lr: 5e-3,
        weight_decay: 1e-4,
        vocab_hash: "hash_19_1b".into(),
        patch: "19.1b".into(),
        contract_version: 1,
    };
    let mut model = EntityTransformer::new(cfg).unwrap();

    let actions: Vec<(u8, u8, u8)> = vec![
        (0, 2, 0),
        (2, 0, 0),
        (5, 28, 0),
        (6, 28, 3),
        (7, 0, 1),
        (8, 0, 0),
        (9, 0, 0),
        (3, 1, 0),
    ];
    let b = actions.len();
    let mut obs_buf = Vec::with_capacity(b * OBS_FLAT_LEN);
    let mut mask_buf = Vec::with_capacity(b * ACTION_MASK_LEN);
    let mut v_targets = Vec::with_capacity(b);
    for i in 0..b {
        obs_buf.extend_from_slice(&make_synthetic_obs(7000 + i as u64));
        mask_buf.extend_from_slice(&make_rich_mask(8000 + i as u64));
        v_targets.push(if i % 2 == 0 { 10.0 } else { -10.0 });
    }

    let first = model
        .bc_train_step(&obs_buf, &mask_buf, &actions, None, Some(&v_targets), None, 1.0)
        .unwrap();
    let mut last = first.clone();
    for _ in 0..39 {
        last = model
            .bc_train_step(&obs_buf, &mask_buf, &actions, None, Some(&v_targets), None, 1.0)
            .unwrap();
    }
    assert_eq!(model.step_count, 40);
    assert!(
        last.loss < first.loss * 0.35,
        "BC loss did not converge: first={} -> last={}",
        first.loss,
        last.loss
    );
    assert!(
        last.top1_acc >= 0.875,
        "BC top1_acc too low after 40 steps: {}",
        last.top1_acc
    );

    // Checkpoint round-trip bit-exact parity.
    let tmp_path = std::env::temp_dir().join("tft_nn_test_ckpt_v1.json");
    let meta = r#"{"model_id":"TFT-A0-BC","stage":"unit_test"}"#;
    model.save_checkpoint(&tmp_path, meta).unwrap();
    let loaded = EntityTransformer::load_checkpoint(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(loaded.config.vocab_hash, "hash_19_1b");
    assert_eq!(loaded.config.patch, "19.1b");
    assert_eq!(loaded.step_count, 40);
    assert_eq!(loaded.metadata_json, meta);

    let e1 = model.evaluate_actions(&obs_buf, &mask_buf, &actions).unwrap();
    let e2 = loaded.evaluate_actions(&obs_buf, &mask_buf, &actions).unwrap();
    assert_eq!(e1.log_probs, e2.log_probs);
    assert_eq!(e1.values, e2.values);

    // Export/import weights JSON roundtrip on fresh clone.
    let exported = model.export_weights_json().unwrap();
    let mut fresh = EntityTransformer::new(model.config.clone()).unwrap();
    fresh.load_weights_json(&exported).unwrap();
    let e3 = fresh.evaluate_actions(&obs_buf, &mask_buf, &actions).unwrap();
    assert_eq!(e1.log_probs, e3.log_probs);
    assert_eq!(e1.values, e3.values);

    // CardsFormer hot_migrate_patch: updates contract lock, preserves weights, resets optimizer.
    let mig = model
        .hot_migrate_patch("hash_19_2a".into(), "19.2a".into(), 1.0)
        .unwrap();
    assert_eq!(mig.old_patch, "19.1b");
    assert_eq!(mig.new_patch, "19.2a");
    assert_eq!(mig.new_vocab_hash, "hash_19_2a");
    assert!(mig.weights_preserved && mig.optimizer_reset);
    assert_eq!(model.optim.adam_step, 0);
    let e4 = model.evaluate_actions(&obs_buf, &mask_buf, &actions).unwrap();
    assert_eq!(e1.log_probs, e4.log_probs);
}

#[test]
fn single_forward_latency_is_well_under_30ms() {
    let model = EntityTransformer::new(EntityTransformerConfig::default()).unwrap();
    let obs = make_synthetic_obs(2026);
    let mask = make_rich_mask(2026);

    // Warmup
    for _ in 0..5 {
        let _ = model.select_action(&obs, &mask, true, 1.0, 0).unwrap();
    }

    let n = 50;
    let t0 = Instant::now();
    for i in 0..n {
        let out = model.select_action(&obs, &mask, true, 1.0, i).unwrap();
        assert!(is_action_legal(out.action, &mask));
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (n as f64);
    eprintln!(
        "[tft-nn] default (d=64, h=4, L=2, ffn=128, params={}) avg single forward latency: {:.3} ms",
        model.param_count(),
        avg_ms
    );
    assert!(
        avg_ms < 30.0,
        "single forward latency {avg_ms:.3}ms exceeded 30ms budget!"
    );
}

#[test]
fn batch_determinism_ppo_step_clone_and_stat_shift_scaling() {
    let mut model = EntityTransformer::new(EntityTransformerConfig::default()).unwrap();
    let b = 12usize;
    let mut obs_buf = Vec::with_capacity(b * OBS_FLAT_LEN);
    let mut mask_buf = Vec::with_capacity(b * ACTION_MASK_LEN);
    for i in 0..b {
        obs_buf.extend_from_slice(&make_synthetic_obs(9000 + i as u64));
        mask_buf.extend_from_slice(&make_rich_mask(9500 + i as u64));
    }

    let b1 = model
        .select_action_batch(&obs_buf, &mask_buf, b, false, 1.0, 12345)
        .unwrap();
    let b2 = model
        .select_action_batch(&obs_buf, &mask_buf, b, false, 1.0, 12345)
        .unwrap();
    assert_eq!(b1.actions, b2.actions);
    assert_eq!(b1.log_probs, b2.log_probs);
    assert_eq!(b1.values, b2.values);
    for i in 0..b {
        let m_i = &mask_buf[i * ACTION_MASK_LEN..(i + 1) * ACTION_MASK_LEN];
        assert!(is_action_legal(b1.actions[i], m_i));
    }

    let ref_model = model.clone_model(100);
    let ref_eval = ref_model
        .evaluate_actions(&obs_buf, &mask_buf, &b1.actions)
        .unwrap();
    let advs: Vec<f32> = (0..b).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let rets: Vec<f32> = (0..b).map(|i| if i % 2 == 0 { 15.0 } else { -15.0 }).collect();

    let ppo = model
        .ppo_train_step(
            &obs_buf,
            &mask_buf,
            &b1.actions,
            &b1.log_probs,
            &advs,
            &rets,
            &b1.values,
            Some(&ref_eval.log_probs),
            0.2,
            0.5,
            0.01,
            0.02,
            Some(1e-3),
            1.0,
        )
        .unwrap();
    assert_eq!(model.step_count, 1);
    assert_eq!(ref_model.step_count, 0);
    assert!(ppo.total_loss.is_finite());
    assert!(ppo.grad_norm > 0.0);
    assert!(ppo.approx_kl >= 0.0);
    assert!(ppo.bc_kl >= 0.0);

    // Check stat_shift_scale != 1.0 modifies stat columns [11..27] and leaves col 0 unchanged.
    let col0_before = model.params[model.layout.in_proj_w.start];
    let col11_before = model.params[model.layout.in_proj_w.start + 11];
    let mig = model
        .hot_migrate_patch("v2_hash".into(), "19.2a".into(), 1.25)
        .unwrap();
    assert_eq!(mig.stat_shift_scale, 1.25);
    assert_eq!(model.params[model.layout.in_proj_w.start], col0_before);
    assert!((model.params[model.layout.in_proj_w.start + 11] - col11_before * 1.25).abs() < 1e-6);
}
