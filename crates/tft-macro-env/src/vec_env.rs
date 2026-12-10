//! Zero-Copy Multi-Core Rayon Vectorized Macro Environment (`VecMacroEnv`, PLAN_v3.0 §6).
//!
//! Drives `N` independent 8-player TFT rooms in parallel via Rayon (`par_iter_mut` + `par_chunks_mut`),
//! updating pre-allocated contiguous `obs_buf` (`N * 2400`), `mask_buf` (`N * 2040`), `reward_buf`,
//! `done_buf`, and `placement_buf` in-place (or directly into caller-supplied slices via
//! `step_batch_into`) for zero-copy `tft-py` / PyTorch RL ingestion.

use crate::action::MacroAction;
use crate::env::{MacroEnv, MacroEnvConfig, SeatStats};
use crate::error::MacroEnvError;
use crate::heuristic::{choose_heuristic_action, HeuristicStyle, OpponentProfile};
use crate::human_peers::HumanPeerBoardPool;
use crate::public_view::PublicPlayerView;
use crate::rng::MacroRng;
use crate::vocab::{ContractMetadata, SeasonVocab, ACTION_MASK_LEN, NUM_SEATS, OBS_FLAT_LEN};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;
use tft_compiler::SeasonCompiler;

/// Per-batch step telemetry captured immediately after stepping (before any `auto_reset`).
#[derive(Clone, Debug)]
pub struct BatchStepMetrics {
    pub hps: Vec<i16>,
    pub golds: Vec<i32>,
    pub levels: Vec<u8>,
    pub stages: Vec<u8>,
    pub rounds: Vec<u8>,
    pub hp_deltas: Vec<i16>,
    pub board_powers: Vec<f32>,
    pub alive_counts: Vec<u8>,
    pub placements: Vec<u8>,
    pub dones: Vec<bool>,
}

impl BatchStepMetrics {
    fn new(num_envs: usize) -> Self {
        Self {
            hps: vec![100; num_envs],
            golds: vec![0; num_envs],
            levels: vec![1; num_envs],
            stages: vec![1; num_envs],
            rounds: vec![2; num_envs],
            hp_deltas: vec![0; num_envs],
            board_powers: vec![0.0; num_envs],
            alive_counts: vec![8; num_envs],
            placements: vec![0; num_envs],
            dones: vec![false; num_envs],
        }
    }
}

/// Parallel vectorized batch of `N` independent 8-player `MacroEnv` rooms with contiguous
/// pre-allocated output buffers.
pub struct VecMacroEnv {
    compiler: Arc<SeasonCompiler>,
    vocab: Arc<SeasonVocab>,
    envs: Vec<MacroEnv>,
    base_seed: u64,
    episode_counters: Vec<u64>,
    auto_reset: bool,

    /// Pre-allocated contiguous observation buffer (`num_envs * 2400` f32, `[N, 75, 32]`).
    pub obs_buf: Vec<f32>,
    /// Pre-allocated contiguous legal action mask buffer (`num_envs * 2040` u8, `[N, 2040]`).
    pub mask_buf: Vec<u8>,
    /// Pre-allocated reward buffer (`num_envs` f32).
    pub reward_buf: Vec<f32>,
    /// Pre-allocated done flag buffer (`num_envs` u8, `0` or `1`).
    pub done_buf: Vec<u8>,
    /// Pre-allocated terminal placement buffer (`num_envs` u8, `0` while active, `1..=8` on terminal).
    pub placement_buf: Vec<u8>,
    /// Cached per-env step metrics captured immediately post-step (pre-auto-reset).
    last_step_metrics: BatchStepMetrics,
}

impl VecMacroEnv {
    /// Loads `SeasonDataPack` once from `data_dir` and spawns `num_envs` independent 8-player rooms.
    pub fn from_dir(
        data_dir: impl AsRef<Path>,
        num_envs: usize,
        base_seed: u64,
        config: MacroEnvConfig,
    ) -> Result<Self, MacroEnvError> {
        if num_envs == 0 {
            return Err(MacroEnvError::InvalidConfig(
                "num_envs must be >= 1".to_string(),
            ));
        }
        let compiler = Arc::new(SeasonCompiler::from_dir(data_dir)?);
        let vocab = Arc::new(SeasonVocab::from_pack(compiler.pack())?);
        Ok(Self::from_shared(compiler, vocab, num_envs, base_seed, config))
    }

    /// Spawns `num_envs` rooms sharing pre-validated `SeasonCompiler` and `SeasonVocab`.
    pub fn from_shared(
        compiler: Arc<SeasonCompiler>,
        vocab: Arc<SeasonVocab>,
        num_envs: usize,
        base_seed: u64,
        config: MacroEnvConfig,
    ) -> Self {
        let envs: Vec<MacroEnv> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let seed = derive_env_seed(base_seed, i, 0);
                MacroEnv::from_shared(Arc::clone(&compiler), Arc::clone(&vocab), seed, config.clone())
            })
            .collect();

        let mut vec_env = Self {
            compiler,
            vocab,
            envs,
            base_seed,
            episode_counters: vec![0u64; num_envs],
            auto_reset: false,
            obs_buf: vec![0.0f32; num_envs * OBS_FLAT_LEN],
            mask_buf: vec![0u8; num_envs * ACTION_MASK_LEN],
            reward_buf: vec![0.0f32; num_envs],
            done_buf: vec![0u8; num_envs],
            placement_buf: vec![0u8; num_envs],
            last_step_metrics: BatchStepMetrics::new(num_envs),
        };
        vec_env.sync_obs_and_masks_in_place();
        vec_env.refresh_step_metrics_from_current();
        vec_env
    }

    /// Enables or disables automatic episode reset on terminal rooms during `step_batch` / `step_batch_into`.
    /// When enabled, `done_buf[i] = 1` and `placement_buf[i] = rank` report the finished episode while
    /// `obs_buf[i]` and `mask_buf[i]` immediately populate the freshly reset episode's initial state.
    pub fn set_auto_reset(&mut self, auto_reset: bool) {
        self.auto_reset = auto_reset;
    }

    #[inline]
    pub fn auto_reset(&self) -> bool {
        self.auto_reset
    }

    #[inline]
    pub fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[inline]
    pub fn vocab(&self) -> &SeasonVocab {
        &self.vocab
    }

    #[inline]
    pub fn compiler(&self) -> &SeasonCompiler {
        &self.compiler
    }

    #[inline]
    pub fn contract_metadata(&self) -> &ContractMetadata {
        &self.vocab.metadata
    }

    #[inline]
    pub fn env(&self, idx: usize) -> &MacroEnv {
        &self.envs[idx]
    }

    #[inline]
    pub fn env_mut(&mut self, idx: usize) -> &mut MacroEnv {
        &mut self.envs[idx]
    }

    #[inline]
    pub fn obs_buf(&self) -> &[f32] {
        &self.obs_buf
    }

    #[inline]
    pub fn mask_buf(&self) -> &[u8] {
        &self.mask_buf
    }

    #[inline]
    pub fn reward_buf(&self) -> &[f32] {
        &self.reward_buf
    }

    #[inline]
    pub fn done_buf(&self) -> &[u8] {
        &self.done_buf
    }

    #[inline]
    pub fn placement_buf(&self) -> &[u8] {
        &self.placement_buf
    }

    /// Applies a shared Reality-Calibrated opponent mix (`0..=7` profiles) across all `N` rooms.
    pub fn set_opponent_mix_shared(&mut self, profiles: &[OpponentProfile]) {
        for env in &mut self.envs {
            env.set_opponent_profiles(profiles);
        }
    }

    /// Applies per-environment opponent profile lists (`len == num_envs`) to seats `1..8`.
    pub fn set_opponent_mix_per_env(
        &mut self,
        per_env: &[Vec<OpponentProfile>],
    ) -> Result<(), MacroEnvError> {
        if per_env.len() != self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "per-env opponent mix length ({}) != num_envs ({})",
                per_env.len(),
                self.envs.len()
            )));
        }
        for (env, profs) in self.envs.iter_mut().zip(per_env.iter()) {
            env.set_opponent_profiles(profs);
        }
        Ok(())
    }

    /// Clears custom opponent profiles across all rooms, restoring built-in default heuristics.
    pub fn clear_opponent_mix(&mut self) {
        for env in &mut self.envs {
            env.clear_opponent_profiles();
        }
    }

    /// Parses and sets optional `SimConfigOverrides` JSON across all `N` rooms (`None` or empty clears).
    pub fn set_sim_config_overrides_json(
        &mut self,
        overrides_json: Option<&str>,
    ) -> Result<(), MacroEnvError> {
        let parsed: Option<tft_schema::SimConfigOverrides> = match overrides_json {
            None => None,
            Some(raw) if raw.trim().is_empty() => None,
            Some(raw) => Some(serde_json::from_str(raw)?),
        };
        for env in &mut self.envs {
            env.set_sim_config_overrides(parsed.clone());
        }
        Ok(())
    }

    /// Loads a Diamond+ `HumanPeerBoardPool` JSON file once into an `Arc` and attaches it to
    /// opponent seats selected by `seat_mask` across all `N` rooms in parallel.
    pub fn set_human_peer_pool_from_file(
        &mut self,
        pool_path: impl AsRef<Path>,
        seat_mask: u8,
    ) -> Result<(usize, usize), MacroEnvError> {
        let pool = Arc::new(HumanPeerBoardPool::from_file(pool_path, &self.vocab)?);
        let n_traj = pool.num_trajectories();
        let n_fb = pool.num_fallback_rounds();
        self.set_human_peer_pool(Some(pool), seat_mask);
        Ok((n_traj, n_fb))
    }

    /// Attaches a pre-loaded `Arc<HumanPeerBoardPool>` across all `N` rooms and syncs buffers.
    pub fn set_human_peer_pool(
        &mut self,
        pool: Option<Arc<HumanPeerBoardPool>>,
        seat_mask: u8,
    ) {
        self.envs.par_iter_mut().for_each(|env| {
            env.set_human_peer_pool(pool.clone(), seat_mask);
        });
        self.sync_obs_and_masks_in_place();
        self.refresh_step_metrics_from_current();
    }

    /// Clears any attached `HumanPeerBoardPool` across all rooms.
    pub fn clear_human_peer_pool(&mut self) {
        self.envs.par_iter_mut().for_each(|env| {
            env.clear_human_peer_pool();
        });
        self.sync_obs_and_masks_in_place();
        self.refresh_step_metrics_from_current();
    }

    /// Returns current Seat 0 macro/combat stats for `env_idx`.
    pub fn seat_stats(&self, env_idx: usize) -> Result<SeatStats, MacroEnvError> {
        if env_idx >= self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "env_idx ({env_idx}) >= num_envs ({})",
                self.envs.len()
            )));
        }
        Ok(self.envs[env_idx].seat_stats(0))
    }

    /// Returns batch step metrics captured from the latest `step_batch` / `reset_batch`
    /// (preserving terminal `hp_deltas`, `placements`, and `dones` even when `auto_reset = true`).
    #[inline]
    pub fn batch_step_metrics(&self) -> &BatchStepMetrics {
        &self.last_step_metrics
    }

    fn refresh_step_metrics_from_current(&mut self) {
        for (i, env) in self.envs.iter().enumerate() {
            let st = env.seat_stats(0);
            self.last_step_metrics.hps[i] = st.hp;
            self.last_step_metrics.golds[i] = st.gold;
            self.last_step_metrics.levels[i] = st.level;
            self.last_step_metrics.stages[i] = st.stage;
            self.last_step_metrics.rounds[i] = st.round;
            self.last_step_metrics.hp_deltas[i] = 0;
            self.last_step_metrics.board_powers[i] = st.board_power;
            self.last_step_metrics.alive_counts[i] = st.alive_count;
            self.last_step_metrics.placements[i] = st.placement;
            self.last_step_metrics.dones[i] = st.done;
        }
    }

    /// Returns the public player view snapshot for `(env_idx, seat_idx)`.
    pub fn public_view(&self, env_idx: usize, seat_idx: usize) -> PublicPlayerView {
        self.envs[env_idx].public_player_view(seat_idx)
    }

    /// Serializes Seat 0's strict Player-View snapshot for `env_idx` as canonical JSON
    /// (compatible with `autotft_bridge::PlayerViewObservation` for G2 cross-checking).
    pub fn get_player_view_json(&self, env_idx: usize) -> Result<String, MacroEnvError> {
        if env_idx >= self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "env_idx ({env_idx}) >= num_envs ({})",
                self.envs.len()
            )));
        }
        let view = self.envs[env_idx].public_player_view(0);
        Ok(serde_json::to_string(&view)?)
    }

    /// Parses a canonical `PublicPlayerView` JSON string and encodes both the locked G2 Contract v1
    /// `[75, 32]` f32 observation tensor and the exact `[2040]` u8 legal action mask.
    pub fn encode_public_view_json(
        &self,
        public_view_json: &str,
    ) -> Result<([f32; OBS_FLAT_LEN], [u8; ACTION_MASK_LEN]), MacroEnvError> {
        crate::public_view::encode_public_view_json(&self.vocab, public_view_json)
    }

    /// Resets all `N` rooms in parallel using deterministic seeds derived from `base_seed`
    /// and updates `obs_buf`, `mask_buf`, `reward_buf`, `done_buf`, and `placement_buf` in-place.
    pub fn reset_batch(&mut self, base_seed: u64) {
        self.base_seed = base_seed;
        self.episode_counters.fill(0);
        self.envs
            .par_iter_mut()
            .enumerate()
            .zip(self.obs_buf.par_chunks_mut(OBS_FLAT_LEN))
            .zip(self.mask_buf.par_chunks_mut(ACTION_MASK_LEN))
            .for_each(|(((i, env), obs_slice), mask_slice)| {
                let seed = derive_env_seed(base_seed, i, 0);
                env.reset(seed);
                let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
            });
        self.reward_buf.fill(0.0);
        self.done_buf.fill(0);
        self.placement_buf.fill(0);
        self.refresh_step_metrics_from_current();
    }

    /// Resets all `N` rooms in parallel with explicit per-room `seeds`.
    pub fn reset_batch_seeds(&mut self, seeds: &[u64]) -> Result<(), MacroEnvError> {
        if seeds.len() != self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "seeds length ({}) != num_envs ({})",
                seeds.len(),
                self.envs.len()
            )));
        }
        self.episode_counters.fill(0);
        self.envs
            .par_iter_mut()
            .zip(seeds.par_iter())
            .zip(self.obs_buf.par_chunks_mut(OBS_FLAT_LEN))
            .zip(self.mask_buf.par_chunks_mut(ACTION_MASK_LEN))
            .for_each(|(((env, &seed), obs_slice), mask_slice)| {
                env.reset(seed);
                let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
            });
        self.reward_buf.fill(0.0);
        self.done_buf.fill(0);
        self.placement_buf.fill(0);
        self.refresh_step_metrics_from_current();
        Ok(())
    }

    /// Steps all `N` rooms in parallel using `actions`, writing results in-place into the internal
    /// contiguous `obs_buf`, `mask_buf`, `reward_buf`, `done_buf`, and `placement_buf`.
    pub fn step_batch(&mut self, actions: &[MacroAction]) -> Result<(), MacroEnvError> {
        self.step_batch_with_policy(actions, |_, _| false, |_, _, _, _, _| None)
    }

    /// Steps all `N` rooms in parallel while allowing custom thread-safe opponent policies
    /// (e.g. frozen `EntityTransformer` neural checkpoints) to control seats `1..7` inside Rust.
    pub fn step_batch_with_policy<P, F>(
        &mut self,
        actions: &[MacroAction],
        has_neural: P,
        choose_neural: F,
    ) -> Result<(), MacroEnvError>
    where
        P: Fn(usize, usize) -> bool + Sync,
        F: Fn(usize, usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>
            + Sync,
    {
        if actions.len() != self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "actions length ({}) != num_envs ({})",
                actions.len(),
                self.envs.len()
            )));
        }
        let base_seed = self.base_seed;
        let auto_reset = self.auto_reset;

        let step_stats: Vec<(SeatStats, i16)> = self
            .envs
            .par_iter_mut()
            .enumerate()
            .zip(actions.par_iter())
            .zip(self.episode_counters.par_iter_mut())
            .zip(self.obs_buf.par_chunks_mut(OBS_FLAT_LEN))
            .zip(self.mask_buf.par_chunks_mut(ACTION_MASK_LEN))
            .zip(self.reward_buf.par_iter_mut())
            .zip(self.done_buf.par_iter_mut())
            .zip(self.placement_buf.par_iter_mut())
            .map(
                |((((((((i, env), &act), ep_cnt), obs_slice), mask_slice), rew_slot), done_slot), place_slot)| {
                    let outcome = env.step_with_opponent_policy(
                        act,
                        |seat| has_neural(i, seat),
                        |seat, o, m, s| choose_neural(i, seat, o, m, s),
                    )?;
                    *rew_slot = outcome.reward;
                    *done_slot = u8::from(outcome.done);
                    *place_slot = outcome.placement.unwrap_or(0);

                    let st = env.seat_stats(0);
                    let step_hp_delta = if outcome.round_advanced {
                        st.last_combat_hp_delta
                    } else {
                        0
                    };

                    if outcome.done && auto_reset {
                        *ep_cnt = ep_cnt.wrapping_add(1);
                        let next_seed = derive_env_seed(base_seed, i, *ep_cnt);
                        env.reset(next_seed);
                    }

                    let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                    let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                    env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
                    Ok::<(SeatStats, i16), MacroEnvError>((st, step_hp_delta))
                },
            )
            .collect::<Result<Vec<_>, _>>()?;

        self.record_batch_step_stats(&step_stats);
        Ok(())
    }

    fn record_batch_step_stats(&mut self, stats: &[(SeatStats, i16)]) {
        for (i, (st, hp_delta)) in stats.iter().enumerate() {
            self.last_step_metrics.hps[i] = st.hp;
            self.last_step_metrics.golds[i] = st.gold;
            self.last_step_metrics.levels[i] = st.level;
            self.last_step_metrics.stages[i] = st.stage;
            self.last_step_metrics.rounds[i] = st.round;
            self.last_step_metrics.hp_deltas[i] = *hp_delta;
            self.last_step_metrics.board_powers[i] = st.board_power;
            self.last_step_metrics.alive_counts[i] = st.alive_count;
            self.last_step_metrics.placements[i] = st.placement;
            self.last_step_metrics.dones[i] = st.done;
        }
    }

    /// Steps all `N` rooms using compact `(action_type, arg0, arg1)` tuples (ideal for PyO3 bindings).
    pub fn step_batch_tuples(&mut self, tuples: &[(u8, u8, u8)]) -> Result<(), MacroEnvError> {
        self.step_batch_tuples_with_policy(tuples, |_, _| false, |_, _, _, _, _| None)
    }

    /// Steps all `N` rooms using compact tuples with optional Rust-native opponent policies.
    pub fn step_batch_tuples_with_policy<P, F>(
        &mut self,
        tuples: &[(u8, u8, u8)],
        has_neural: P,
        choose_neural: F,
    ) -> Result<(), MacroEnvError>
    where
        P: Fn(usize, usize) -> bool + Sync,
        F: Fn(usize, usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>
            + Sync,
    {
        if tuples.len() != self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "tuples length ({}) != num_envs ({})",
                tuples.len(),
                self.envs.len()
            )));
        }
        let mut actions = Vec::with_capacity(tuples.len());
        for (i, &(t, a0, a1)) in tuples.iter().enumerate() {
            let act = MacroAction::from_tuple(t, a0, a1).ok_or_else(|| {
                MacroEnvError::InvalidAction {
                    seat: 0,
                    reason: format!("env[{i}] invalid action tuple ({t}, {a0}, {a1})"),
                }
            })?;
            actions.push(act);
        }
        self.step_batch_with_policy(&actions, has_neural, choose_neural)
    }

    /// Zero-copy batch step using `(action_type, arg0, arg1)` tuples writing directly into
    /// caller-provided contiguous buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_tuples_into(
        &mut self,
        tuples: &[(u8, u8, u8)],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        reward_out: &mut [f32],
        done_out: &mut [u8],
        placement_out: &mut [u8],
    ) -> Result<(), MacroEnvError> {
        self.step_batch_tuples_into_with_policy(
            tuples,
            obs_out,
            mask_out,
            reward_out,
            done_out,
            placement_out,
            |_, _| false,
            |_, _, _, _, _| None,
        )
    }

    /// Zero-copy batch step using tuples + optional Rust-native opponent policies.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_tuples_into_with_policy<P, F>(
        &mut self,
        tuples: &[(u8, u8, u8)],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        reward_out: &mut [f32],
        done_out: &mut [u8],
        placement_out: &mut [u8],
        has_neural: P,
        choose_neural: F,
    ) -> Result<(), MacroEnvError>
    where
        P: Fn(usize, usize) -> bool + Sync,
        F: Fn(usize, usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>
            + Sync,
    {
        if tuples.len() != self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "tuples length ({}) != num_envs ({})",
                tuples.len(),
                self.envs.len()
            )));
        }
        let mut actions = Vec::with_capacity(tuples.len());
        for (i, &(t, a0, a1)) in tuples.iter().enumerate() {
            let act = MacroAction::from_tuple(t, a0, a1).ok_or_else(|| {
                MacroEnvError::InvalidAction {
                    seat: 0,
                    reason: format!("env[{i}] invalid action tuple ({t}, {a0}, {a1})"),
                }
            })?;
            actions.push(act);
        }
        self.step_batch_into_with_policy(
            &actions,
            obs_out,
            mask_out,
            reward_out,
            done_out,
            placement_out,
            has_neural,
            choose_neural,
        )
    }

    /// Zero-copy batch step writing directly into caller-provided flat contiguous buffers
    /// (e.g., NumPy / PyTorch memoryviews exposed by `tft-py`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_into(
        &mut self,
        actions: &[MacroAction],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        reward_out: &mut [f32],
        done_out: &mut [u8],
        placement_out: &mut [u8],
    ) -> Result<(), MacroEnvError> {
        self.step_batch_into_with_policy(
            actions,
            obs_out,
            mask_out,
            reward_out,
            done_out,
            placement_out,
            |_, _| false,
            |_, _, _, _, _| None,
        )
    }

    /// Zero-copy batch step into caller buffers with optional Rust-native opponent policies.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_into_with_policy<P, F>(
        &mut self,
        actions: &[MacroAction],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        reward_out: &mut [f32],
        done_out: &mut [u8],
        placement_out: &mut [u8],
        has_neural: P,
        choose_neural: F,
    ) -> Result<(), MacroEnvError>
    where
        P: Fn(usize, usize) -> bool + Sync,
        F: Fn(usize, usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>
            + Sync,
    {
        let n = self.envs.len();
        if actions.len() != n {
            return Err(MacroEnvError::InvalidConfig(format!(
                "actions len ({}) != num_envs ({n})",
                actions.len()
            )));
        }
        if obs_out.len() != n * OBS_FLAT_LEN {
            return Err(MacroEnvError::InvalidConfig(format!(
                "obs_out len ({}) != {}",
                obs_out.len(),
                n * OBS_FLAT_LEN
            )));
        }
        if mask_out.len() != n * ACTION_MASK_LEN {
            return Err(MacroEnvError::InvalidConfig(format!(
                "mask_out len ({}) != {}",
                mask_out.len(),
                n * ACTION_MASK_LEN
            )));
        }
        if reward_out.len() != n || done_out.len() != n || placement_out.len() != n {
            return Err(MacroEnvError::InvalidConfig(
                "reward_out/done_out/placement_out lengths must equal num_envs".to_string(),
            ));
        }

        let base_seed = self.base_seed;
        let auto_reset = self.auto_reset;

        let step_stats: Vec<(SeatStats, i16)> = self
            .envs
            .par_iter_mut()
            .enumerate()
            .zip(actions.par_iter())
            .zip(self.episode_counters.par_iter_mut())
            .zip(obs_out.par_chunks_mut(OBS_FLAT_LEN))
            .zip(mask_out.par_chunks_mut(ACTION_MASK_LEN))
            .zip(reward_out.par_iter_mut())
            .zip(done_out.par_iter_mut())
            .zip(placement_out.par_iter_mut())
            .map(
                |((((((((i, env), &act), ep_cnt), obs_slice), mask_slice), rew_slot), done_slot), place_slot)| {
                    let outcome = env.step_with_opponent_policy(
                        act,
                        |seat| has_neural(i, seat),
                        |seat, o, m, s| choose_neural(i, seat, o, m, s),
                    )?;
                    *rew_slot = outcome.reward;
                    *done_slot = u8::from(outcome.done);
                    *place_slot = outcome.placement.unwrap_or(0);

                    let st = env.seat_stats(0);
                    let step_hp_delta = if outcome.round_advanced {
                        st.last_combat_hp_delta
                    } else {
                        0
                    };

                    if outcome.done && auto_reset {
                        *ep_cnt = ep_cnt.wrapping_add(1);
                        let next_seed = derive_env_seed(base_seed, i, *ep_cnt);
                        env.reset(next_seed);
                    }

                    let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                    let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                    env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
                    Ok::<(SeatStats, i16), MacroEnvError>((st, step_hp_delta))
                },
            )
            .collect::<Result<Vec<_>, _>>()?;

        self.record_batch_step_stats(&step_stats);
        Ok(())
    }

    /// Advances all non-terminal rooms by 1 step using the built-in deterministic heuristic policy
    /// for Seat 0 (updates internal buffers in-place). Returns the number of rooms still active.
    pub fn step_batch_heuristic(&mut self, style: HeuristicStyle) -> Result<usize, MacroEnvError> {
        self.step_batch_heuristic_with_policy(style, |_, _| false, |_, _, _, _, _| None)
    }

    /// Advances all non-terminal rooms using Seat 0 heuristic and optional Rust-native opponent policies.
    pub fn step_batch_heuristic_with_policy<P, F>(
        &mut self,
        style: HeuristicStyle,
        has_neural: P,
        choose_neural: F,
    ) -> Result<usize, MacroEnvError>
    where
        P: Fn(usize, usize) -> bool + Sync,
        F: Fn(usize, usize, &[f32; OBS_FLAT_LEN], &[u8; ACTION_MASK_LEN], u64) -> Option<MacroAction>
            + Sync,
    {
        let vocab = Arc::clone(&self.vocab);
        let base_seed = self.base_seed;
        let auto_reset = self.auto_reset;

        let step_stats: Vec<(SeatStats, i16)> = self
            .envs
            .par_iter_mut()
            .enumerate()
            .zip(self.episode_counters.par_iter_mut())
            .zip(self.obs_buf.par_chunks_mut(OBS_FLAT_LEN))
            .zip(self.mask_buf.par_chunks_mut(ACTION_MASK_LEN))
            .zip(self.reward_buf.par_iter_mut())
            .zip(self.done_buf.par_iter_mut())
            .zip(self.placement_buf.par_iter_mut())
            .map(
                |(((((((i, env), ep_cnt), obs_slice), mask_slice), rew_slot), done_slot), place_slot)| {
                    if env.is_done() {
                        *rew_slot = 0.0;
                        *done_slot = 1;
                        *place_slot = env.placement(0).unwrap_or(0);
                        return Ok::<(SeatStats, i16), MacroEnvError>((env.seat_stats(0), 0));
                    }
                    let mask_arr: &[u8; ACTION_MASK_LEN] = (&*mask_slice).try_into().unwrap();
                    let view = env.public_player_view(0);
                    let mut policy_rng =
                        MacroRng::new(derive_env_seed(base_seed, i, env.total_steps()));
                    let act = choose_heuristic_action(&vocab, &view, mask_arr, style, &mut policy_rng)
                        .unwrap_or(MacroAction::EndPrepPhase);

                    let outcome = env.step_with_opponent_policy(
                        act,
                        |seat| has_neural(i, seat),
                        |seat, o, m, s| choose_neural(i, seat, o, m, s),
                    )?;
                    *rew_slot = outcome.reward;
                    *done_slot = u8::from(outcome.done);
                    *place_slot = outcome.placement.unwrap_or(0);

                    let st = env.seat_stats(0);
                    let step_hp_delta = if outcome.round_advanced {
                        st.last_combat_hp_delta
                    } else {
                        0
                    };

                    if outcome.done && auto_reset {
                        *ep_cnt = ep_cnt.wrapping_add(1);
                        let next_seed = derive_env_seed(base_seed, i, *ep_cnt);
                        env.reset(next_seed);
                    }

                    let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                    let mask_mut: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                    env.encode_obs_and_mask_into(0, obs_arr, mask_mut);
                    Ok((st, step_hp_delta))
                },
            )
            .collect::<Result<Vec<_>, _>>()?;

        self.record_batch_step_stats(&step_stats);
        Ok(self.envs.iter().filter(|e| !e.is_done()).count())
    }

    /// Re-encodes all `N` rooms' current Seat 0 observations and masks into internal buffers in parallel.
    pub fn sync_obs_and_masks_in_place(&mut self) {
        self.envs
            .par_iter()
            .zip(self.obs_buf.par_chunks_mut(OBS_FLAT_LEN))
            .zip(self.mask_buf.par_chunks_mut(ACTION_MASK_LEN))
            .for_each(|((env, obs_slice), mask_slice)| {
                let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
            });
    }

    /// Total combats simulated across all `N` rooms since last reset.
    pub fn total_combats_simulated(&self) -> u64 {
        self.envs.iter().map(|e| e.combats_simulated()).sum()
    }

    // -----------------------------------------------------------------------
    // Multi-Seat GPU Batch Stepping & `tft-search` Board Bridge (v2)
    // -----------------------------------------------------------------------

    /// Returns an 8-bit alive-seat bitmask for every room `0..N`.
    pub fn alive_seats_masks(&self) -> Vec<u8> {
        self.envs.iter().map(|e| e.alive_seats_mask()).collect()
    }

    /// Returns `[N][8]` current terminal placements (`1..=8`, or `0` while alive) across all rooms.
    pub fn all_seat_placements(&self) -> Vec<[u8; NUM_SEATS]> {
        self.envs.iter().map(|e| e.all_seat_placements()).collect()
    }

    /// Returns macro/combat stats for `(env_idx, seat_idx)`.
    pub fn seat_stats_for_seat(
        &self,
        env_idx: usize,
        seat_idx: usize,
    ) -> Result<SeatStats, MacroEnvError> {
        if env_idx >= self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "env_idx ({env_idx}) >= num_envs ({})",
                self.envs.len()
            )));
        }
        if seat_idx >= NUM_SEATS {
            return Err(MacroEnvError::InvalidConfig(format!(
                "seat_idx ({seat_idx}) >= NUM_SEATS ({NUM_SEATS})"
            )));
        }
        Ok(self.envs[env_idx].seat_stats(seat_idx))
    }

    /// Serializes strict Player-View JSON for any `(env_idx, seat_idx)`.
    pub fn get_player_view_json_for_seat(
        &self,
        env_idx: usize,
        seat_idx: usize,
    ) -> Result<String, MacroEnvError> {
        if env_idx >= self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "env_idx ({env_idx}) >= num_envs ({})",
                self.envs.len()
            )));
        }
        if seat_idx >= NUM_SEATS {
            return Err(MacroEnvError::InvalidConfig(format!(
                "seat_idx ({seat_idx}) >= NUM_SEATS ({NUM_SEATS})"
            )));
        }
        let view = self.envs[env_idx].public_player_view(seat_idx);
        Ok(serde_json::to_string(&view)?)
    }

    /// Extracts a `tft_search::SearchRequest`-compatible JSON string for `(env_idx, seat_idx)`.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_search_request_json(
        &self,
        env_idx: usize,
        seat_idx: usize,
        include_components: bool,
        seeds_per_opponent: usize,
        max_candidates: usize,
        time_budget_ms: u64,
        base_seed: u64,
    ) -> Result<Option<String>, MacroEnvError> {
        if env_idx >= self.envs.len() {
            return Err(MacroEnvError::InvalidConfig(format!(
                "env_idx ({env_idx}) >= num_envs ({})",
                self.envs.len()
            )));
        }
        if seat_idx >= NUM_SEATS {
            return Err(MacroEnvError::InvalidConfig(format!(
                "seat_idx ({seat_idx}) >= NUM_SEATS ({NUM_SEATS})"
            )));
        }
        Ok(self.envs[env_idx].extract_search_request_json(
            seat_idx,
            include_components,
            seeds_per_opponent,
            max_candidates,
            time_budget_ms,
            base_seed,
        ))
    }

    /// Rayon-parallel batch extraction of `tft_search::SearchRequest` JSON strings for `env_indices`.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_search_requests_batch(
        &self,
        env_indices: &[usize],
        seat_idx: usize,
        include_components: bool,
        seeds_per_opponent: usize,
        max_candidates: usize,
        time_budget_ms: u64,
        base_seed: u64,
    ) -> Result<Vec<Option<String>>, MacroEnvError> {
        if seat_idx >= NUM_SEATS {
            return Err(MacroEnvError::InvalidConfig(format!(
                "seat_idx ({seat_idx}) >= NUM_SEATS ({NUM_SEATS})"
            )));
        }
        let n = self.envs.len();
        for &ei in env_indices {
            if ei >= n {
                return Err(MacroEnvError::InvalidConfig(format!(
                    "env_idx ({ei}) >= num_envs ({n})"
                )));
            }
        }
        Ok(env_indices
            .par_iter()
            .enumerate()
            .map(|(k, &ei)| {
                let s = base_seed.wrapping_add((k as u64).wrapping_mul(1_000_003));
                self.envs[ei].extract_search_request_json(
                    seat_idx,
                    include_components,
                    seeds_per_opponent,
                    max_candidates,
                    time_budget_ms,
                    s,
                )
            })
            .collect())
    }

    /// Rayon-parallel zero-copy encoding of arbitrary `(env_idx, seat_idx)` pairs into contiguous
    /// caller buffers `obs_out` (`K * 2400` f32) and `mask_out` (`K * 2040` u8).
    pub fn encode_seats_batch_into(
        &self,
        pairs: &[(usize, usize)],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
    ) -> Result<(), MacroEnvError> {
        let k = pairs.len();
        if obs_out.len() != k * OBS_FLAT_LEN {
            return Err(MacroEnvError::InvalidConfig(format!(
                "obs_out len ({}) != pairs.len() * {OBS_FLAT_LEN} ({})",
                obs_out.len(),
                k * OBS_FLAT_LEN
            )));
        }
        if mask_out.len() != k * ACTION_MASK_LEN {
            return Err(MacroEnvError::InvalidConfig(format!(
                "mask_out len ({}) != pairs.len() * {ACTION_MASK_LEN} ({})",
                mask_out.len(),
                k * ACTION_MASK_LEN
            )));
        }
        let n = self.envs.len();
        for &(ei, si) in pairs {
            if ei >= n {
                return Err(MacroEnvError::InvalidConfig(format!(
                    "env_idx ({ei}) >= num_envs ({n})"
                )));
            }
            if si >= NUM_SEATS {
                return Err(MacroEnvError::InvalidConfig(format!(
                    "seat_idx ({si}) >= NUM_SEATS ({NUM_SEATS})"
                )));
            }
        }
        if k == 0 {
            return Ok(());
        }
        let envs = &self.envs;
        pairs
            .par_iter()
            .zip(obs_out.par_chunks_mut(OBS_FLAT_LEN))
            .zip(mask_out.par_chunks_mut(ACTION_MASK_LEN))
            .for_each(|((&(ei, si), obs_slice), mask_slice)| {
                let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                envs[ei].encode_obs_and_mask_into(si, obs_arr, mask_arr);
            });
        Ok(())
    }

    /// Rayon-parallel multi-seat stepping for a batch of `(env_idx, seat_idx, a_type, a0, a1)`
    /// tuples (without resolving combat). Multiple seats in the same room are stepped safely in
    /// input order within that room's Rayon task while distinct rooms run in parallel.
    ///
    /// Returns `ended_flags` (`Vec<u8>`, len `actions.len()`, `1` iff that seat finished prep).
    pub fn step_seats_batch(
        &mut self,
        actions: &[(usize, usize, u8, u8, u8)],
    ) -> Result<Vec<u8>, MacroEnvError> {
        let n = self.envs.len();
        let k = actions.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut grouped: Vec<Vec<(usize, usize, u8, u8, u8)>> = vec![Vec::new(); n];
        for (orig_idx, &(ei, si, t, a0, a1)) in actions.iter().enumerate() {
            if ei >= n {
                return Err(MacroEnvError::InvalidConfig(format!(
                    "env_idx ({ei}) >= num_envs ({n})"
                )));
            }
            if si >= NUM_SEATS {
                return Err(MacroEnvError::InvalidConfig(format!(
                    "seat_idx ({si}) >= NUM_SEATS ({NUM_SEATS})"
                )));
            }
            grouped[ei].push((orig_idx, si, t, a0, a1));
        }

        let per_env_results: Vec<Vec<(usize, u8)>> = self
            .envs
            .par_iter_mut()
            .zip(grouped.par_iter())
            .map(|(env, cmds)| {
                let mut local = Vec::with_capacity(cmds.len());
                for &(orig_idx, si, t, a0, a1) in cmds {
                    let ended = env.step_seat_tuple(si, t, a0, a1)?;
                    local.push((orig_idx, u8::from(ended)));
                }
                Ok::<Vec<(usize, u8)>, MacroEnvError>(local)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut ended_out = vec![0u8; k];
        for bucket in per_env_results {
            for (orig_idx, flag) in bucket {
                ended_out[orig_idx] = flag;
            }
        }
        Ok(ended_out)
    }

    /// Rayon-parallel execution of Rust heuristic / `OpponentProfile` prep turns ONLY for alive
    /// seats in `seat_mask` across all rooms listed in `env_indices` (empty slice = all rooms).
    pub fn run_heuristic_seats_batch(
        &mut self,
        env_indices: &[usize],
        seat_mask: u8,
    ) -> Result<(), MacroEnvError> {
        let n = self.envs.len();
        let active: Vec<bool> = if env_indices.is_empty() {
            vec![true; n]
        } else {
            let mut flags = vec![false; n];
            for &ei in env_indices {
                if ei >= n {
                    return Err(MacroEnvError::InvalidConfig(format!(
                        "env_idx ({ei}) >= num_envs ({n})"
                    )));
                }
                flags[ei] = true;
            }
            flags
        };

        self.envs
            .par_iter_mut()
            .zip(active.par_iter())
            .try_for_each(|(env, &run)| {
                if run {
                    env.run_heuristic_seats(seat_mask)?;
                }
                Ok(())
            })
    }

    /// Rayon-parallel combat resolution and round advancement across rooms listed in `env_indices`
    /// (empty slice = all rooms), writing updated Seat 0 `obs_out`, `mask_out`, `reward_out`,
    /// `done_out`, and `placement_out` directly into caller buffers.
    ///
    /// When `continue_until_gameover` is `true`, rooms keep resolving combat after Seat 0 is
    /// eliminated until `env.is_match_over()` (`<= 1` alive seat), so all 8 seats obtain exact
    /// placements (`1..=8`) for same-room head-to-head evaluation.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_rounds_batch_into(
        &mut self,
        env_indices: &[usize],
        continue_until_gameover: bool,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        reward_out: &mut [f32],
        done_out: &mut [u8],
        placement_out: &mut [u8],
    ) -> Result<(), MacroEnvError> {
        let n = self.envs.len();
        if obs_out.len() != n * OBS_FLAT_LEN {
            return Err(MacroEnvError::InvalidConfig(format!(
                "obs_out len ({}) != {}",
                obs_out.len(),
                n * OBS_FLAT_LEN
            )));
        }
        if mask_out.len() != n * ACTION_MASK_LEN {
            return Err(MacroEnvError::InvalidConfig(format!(
                "mask_out len ({}) != {}",
                mask_out.len(),
                n * ACTION_MASK_LEN
            )));
        }
        if reward_out.len() != n || done_out.len() != n || placement_out.len() != n {
            return Err(MacroEnvError::InvalidConfig(
                "reward_out/done_out/placement_out lengths must equal num_envs".to_string(),
            ));
        }

        let active: Vec<bool> = if env_indices.is_empty() {
            vec![true; n]
        } else {
            let mut flags = vec![false; n];
            for &ei in env_indices {
                if ei >= n {
                    return Err(MacroEnvError::InvalidConfig(format!(
                        "env_idx ({ei}) >= num_envs ({n})"
                    )));
                }
                flags[ei] = true;
            }
            flags
        };

        let base_seed = self.base_seed;
        let auto_reset = self.auto_reset && !continue_until_gameover;

        let step_stats: Vec<(SeatStats, i16)> = self
            .envs
            .par_iter_mut()
            .enumerate()
            .zip(active.par_iter())
            .zip(self.episode_counters.par_iter_mut())
            .zip(obs_out.par_chunks_mut(OBS_FLAT_LEN))
            .zip(mask_out.par_chunks_mut(ACTION_MASK_LEN))
            .zip(reward_out.par_iter_mut())
            .zip(done_out.par_iter_mut())
            .zip(placement_out.par_iter_mut())
            .map(
                |((((((((i, env), &run), ep_cnt), obs_slice), mask_slice), rew_slot), done_slot), place_slot)| {
                    if !run {
                        *rew_slot = 0.0;
                        *done_slot = u8::from(if continue_until_gameover {
                            env.is_match_over()
                        } else {
                            env.is_done()
                        });
                        *place_slot = env.placement(0).unwrap_or(0);
                        let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                        let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                        env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
                        return Ok::<(SeatStats, i16), MacroEnvError>((env.seat_stats(0), 0));
                    }

                    let outcome = env.finalize_round_for_seat0()?;
                    *rew_slot = outcome.reward;
                    *done_slot = u8::from(if continue_until_gameover {
                        env.is_match_over()
                    } else {
                        outcome.done
                    });
                    *place_slot = outcome.placement.unwrap_or(0);

                    let st = env.seat_stats(0);
                    let step_hp_delta = if outcome.round_advanced {
                        st.last_combat_hp_delta
                    } else {
                        0
                    };

                    if outcome.done && auto_reset {
                        *ep_cnt = ep_cnt.wrapping_add(1);
                        let next_seed = derive_env_seed(base_seed, i, *ep_cnt);
                        env.reset(next_seed);
                    }

                    let obs_arr: &mut [f32; OBS_FLAT_LEN] = obs_slice.try_into().unwrap();
                    let mask_arr: &mut [u8; ACTION_MASK_LEN] = mask_slice.try_into().unwrap();
                    env.encode_obs_and_mask_into(0, obs_arr, mask_arr);
                    Ok((st, step_hp_delta))
                },
            )
            .collect::<Result<Vec<_>, _>>()?;

        self.record_batch_step_stats(&step_stats);
        Ok(())
    }
}

#[inline]
fn derive_env_seed(base_seed: u64, env_idx: usize, episode: u64) -> u64 {
    base_seed
        .wrapping_add((env_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(episode.wrapping_mul(0xBF58_476D_1CE4_E5B9))
}
