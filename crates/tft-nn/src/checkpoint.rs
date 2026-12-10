//! Versioned JSON checkpoint save/load and 1:1 named-tensor weight export/import
//! (compatible with optional PyTorch `TorchEntityTransformer` interop).

use crate::config::{EntityTransformerConfig, NnError, CONTRACT_VERSION};
use crate::model::EntityTransformer;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Checkpoint schema format version.
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointPayload {
    pub format_version: u32,
    pub contract_version: u32,
    pub vocab_hash: String,
    pub patch: String,
    pub config: EntityTransformerConfig,
    pub step_count: u64,
    pub param_count: usize,
    pub metadata_json: String,
    #[serde(default)]
    pub metadata: serde_json::Value,
    pub weights: BTreeMap<String, Vec<f32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightsExportPayload {
    pub format_version: u32,
    pub contract_version: u32,
    pub vocab_hash: String,
    pub patch: String,
    pub config: EntityTransformerConfig,
    pub step_count: u64,
    pub weights: BTreeMap<String, Vec<f32>>,
}

impl EntityTransformer {
    /// Collects all model parameters as a deterministic ordered map of named flat f32 vectors.
    pub fn weights_map(&self) -> BTreeMap<String, Vec<f32>> {
        let mut map = BTreeMap::new();
        for (name, range, _) in &self.layout.named_slices {
            map.insert(name.clone(), self.params[range.clone()].to_vec());
        }
        map
    }

    /// Loads a named map of flat f32 vectors into `self.params`, strictly checking all names,
    /// lengths, and finiteness.
    pub fn load_weights_map(&mut self, weights: &BTreeMap<String, Vec<f32>>) -> Result<(), NnError> {
        // First validate all tensors before mutating self.params (atomic on error).
        for (name, range, _) in &self.layout.named_slices {
            let expected_len = range.end - range.start;
            let Some(arr) = weights.get(name) else {
                return Err(NnError::InvalidCheckpoint(format!(
                    "missing required weight tensor {name:?}"
                )));
            };
            if arr.len() != expected_len {
                return Err(NnError::InvalidCheckpoint(format!(
                    "weight tensor {name:?} length {} != expected {expected_len}",
                    arr.len()
                )));
            }
            if arr.iter().any(|v| !v.is_finite()) {
                return Err(NnError::InvalidCheckpoint(format!(
                    "weight tensor {name:?} contains non-finite value"
                )));
            }
        }
        for (name, range, _) in &self.layout.named_slices {
            let arr = &weights[name];
            self.params[range.clone()].copy_from_slice(arr);
        }
        self.optim.reset_moments();
        Ok(())
    }

    /// Exports model architecture and all named weight tensors as canonical JSON.
    pub fn export_weights_json(&self) -> Result<String, NnError> {
        let payload = WeightsExportPayload {
            format_version: CHECKPOINT_FORMAT_VERSION,
            contract_version: self.config.contract_version,
            vocab_hash: self.config.vocab_hash.clone(),
            patch: self.config.patch.clone(),
            config: self.config.clone(),
            step_count: self.step_count,
            weights: self.weights_map(),
        };
        Ok(serde_json::to_string(&payload)?)
    }

    /// Imports named weight tensors from JSON (accepts either full `export_weights_json` payload
    /// or a bare `{tensor_name: [float, ...]}` object).
    pub fn load_weights_json(&mut self, payload: &str) -> Result<(), NnError> {
        if let Ok(full) = serde_json::from_str::<WeightsExportPayload>(payload) {
            if full.contract_version != CONTRACT_VERSION {
                return Err(NnError::InvalidCheckpoint(format!(
                    "weights contract_version {} != expected {}",
                    full.contract_version, CONTRACT_VERSION
                )));
            }
            return self.load_weights_map(&full.weights);
        }
        let bare: BTreeMap<String, Vec<f32>> = serde_json::from_str(payload)?;
        self.load_weights_map(&bare)
    }

    /// Saves a versioned checkpoint file (creating parent directories if needed).
    pub fn save_checkpoint(
        &mut self,
        path: impl AsRef<Path>,
        metadata_json: &str,
    ) -> Result<(), NnError> {
        let meta_str = if metadata_json.trim().is_empty() {
            "{}"
        } else {
            metadata_json
        };
        let meta_val: serde_json::Value = serde_json::from_str(meta_str).map_err(|e| {
            NnError::InvalidCheckpoint(format!("metadata_json is not valid JSON: {e}"))
        })?;
        self.metadata_json = meta_str.to_string();

        let payload = CheckpointPayload {
            format_version: CHECKPOINT_FORMAT_VERSION,
            contract_version: self.config.contract_version,
            vocab_hash: self.config.vocab_hash.clone(),
            patch: self.config.patch.clone(),
            config: self.config.clone(),
            step_count: self.step_count,
            param_count: self.param_count(),
            metadata_json: self.metadata_json.clone(),
            metadata: meta_val,
            weights: self.weights_map(),
        };

        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let encoded = serde_json::to_string(&payload)?;
        fs::write(path_ref, encoded)?;
        Ok(())
    }

    /// Loads and strictly validates a versioned checkpoint file.
    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self, NnError> {
        let raw = fs::read_to_string(path.as_ref())?;
        let payload: CheckpointPayload = serde_json::from_str(&raw)?;
        if payload.format_version != CHECKPOINT_FORMAT_VERSION {
            return Err(NnError::InvalidCheckpoint(format!(
                "unsupported checkpoint format_version {}, expected {}",
                payload.format_version, CHECKPOINT_FORMAT_VERSION
            )));
        }
        if payload.contract_version != CONTRACT_VERSION {
            return Err(NnError::InvalidCheckpoint(format!(
                "unsupported checkpoint contract_version {}, expected {}",
                payload.contract_version, CONTRACT_VERSION
            )));
        }
        let mut cfg = payload.config.clone();
        cfg.contract_version = payload.contract_version;
        cfg.vocab_hash = payload.vocab_hash.clone();
        cfg.patch = payload.patch.clone();

        let mut model = EntityTransformer::new(cfg)?;
        model.load_weights_map(&payload.weights)?;
        model.step_count = payload.step_count;
        model.metadata_json = if payload.metadata_json.trim().is_empty() {
            "{}".to_string()
        } else {
            payload.metadata_json
        };
        Ok(model)
    }
}
