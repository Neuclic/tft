//! PyO3 bindings for `tft-nn` (`EntityTransformer`: Stat-Conditioned Entity Transformer,
//! autoregressive 2-step pointer head, BC/PPO training steps, checkpoints, and patch migration).

use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::ffi::CStr;
use std::sync::{Arc, Mutex};
use tft_nn::{
    EntityTransformer as RustEntityTransformer, EntityTransformerConfig, NnError, ACTION_MASK_LEN,
    NUM_TOKENS, OBS_FLAT_LEN, TOKEN_DIM,
};

fn map_nn_err(err: NnError) -> PyErr {
    match err {
        NnError::Io(e) => PyIOError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Extracts a flat `Vec<f32>` from a PEP 3118 buffer (`memoryview`, `array('f')`, `bytearray`,
/// `bytes`, NumPy/PyTorch buffer), a flat Python sequence of floats, a 2D/3D nested sequence,
/// or a Python list of per-sample buffers/sequences.
pub(crate) fn extract_f32_flat(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f32>> {
    // 1. Fast path: PEP 3118 C-contiguous buffer (e.g. VecMacroEnv.obs_view(), array('f'), bytearray).
    let mut view: ffi::Py_buffer = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        ffi::PyObject_GetBuffer(
            obj.as_ptr(),
            &mut view,
            ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT,
        )
    };
    if rc == 0 {
        struct Guard(ffi::Py_buffer);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { ffi::PyBuffer_Release(&mut self.0) };
            }
        }
        let guard = Guard(view);
        let nbytes = guard.0.len.max(0) as usize;
        let fmt = if guard.0.format.is_null() {
            "B"
        } else {
            unsafe { CStr::from_ptr(guard.0.format) }
                .to_str()
                .unwrap_or("B")
        };

        if matches!(fmt, "f" | "=f" | "<f" | "@f" | "B" | "@B") {
            if nbytes % 4 != 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} byte length ({nbytes}) is not divisible by 4 for float32"
                )));
            }
            let count = nbytes / 4;
            let mut out = vec![0.0f32; count];
            if nbytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        guard.0.buf as *const u8,
                        out.as_mut_ptr() as *mut u8,
                        nbytes,
                    );
                }
            }
            return Ok(out);
        } else if matches!(fmt, "d" | "=d" | "<d" | "@d") {
            if nbytes % 8 != 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} byte length ({nbytes}) is not divisible by 8 for float64"
                )));
            }
            let count = nbytes / 8;
            let mut tmp = vec![0.0f64; count];
            if nbytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        guard.0.buf as *const u8,
                        tmp.as_mut_ptr() as *mut u8,
                        nbytes,
                    );
                }
            }
            return Ok(tmp.into_iter().map(|v| v as f32).collect());
        } else {
            return Err(PyValueError::new_err(format!(
                "{name} has unsupported buffer format {fmt:?} (expected 'f', 'd', or 'B')"
            )));
        }
    } else {
        // Clear Python's TypeError/BufferError from PyObject_GetBuffer before trying sequence fallback.
        let _ = PyErr::take(py);
    }

    // 2. Flat sequence of floats (`list[float]`, `tuple[float, ...]`).
    if let Ok(flat) = obj.extract::<Vec<f32>>() {
        return Ok(flat);
    }

    // 3. 2D nested sequence (`[75, 32]` or `[B, 2400]`).
    if let Ok(nested2) = obj.extract::<Vec<Vec<f32>>>() {
        let total: usize = nested2.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for row in nested2 {
            out.extend_from_slice(&row);
        }
        return Ok(out);
    }

    // 4. 3D nested sequence (`[B, 75, 32]`).
    if let Ok(nested3) = obj.extract::<Vec<Vec<Vec<f32>>>>() {
        let total: usize = nested3
            .iter()
            .flat_map(|m| m.iter())
            .map(Vec::len)
            .sum();
        let mut out = Vec::with_capacity(total);
        for mat in nested3 {
            for row in mat {
                out.extend_from_slice(&row);
            }
        }
        return Ok(out);
    }

    // 5. General iterable of buffers/sequences (e.g. `[memoryview, memoryview, ...]`).
    if let Ok(iter) = obj.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            let elem = item?;
            let sub = extract_f32_flat(py, &elem, name)?;
            out.extend_from_slice(&sub);
        }
        return Ok(out);
    }

    Err(PyValueError::new_err(format!(
        "{name} must be a PEP 3118 float32/bytes buffer or nested float sequence"
    )))
}

/// Extracts a flat `Vec<u8>` mask from a PEP 3118 buffer (`memoryview`, `bytes`, `bytearray`,
/// `array('B')`) or flat/nested Python sequence of ints/bools.
pub(crate) fn extract_u8_flat(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u8>> {
    // 1. Fast path: PEP 3118 C-contiguous buffer.
    let mut view: ffi::Py_buffer = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        ffi::PyObject_GetBuffer(
            obj.as_ptr(),
            &mut view,
            ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT,
        )
    };
    if rc == 0 {
        struct Guard(ffi::Py_buffer);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { ffi::PyBuffer_Release(&mut self.0) };
            }
        }
        let guard = Guard(view);
        let nbytes = guard.0.len.max(0) as usize;
        let fmt = if guard.0.format.is_null() {
            "B"
        } else {
            unsafe { CStr::from_ptr(guard.0.format) }
                .to_str()
                .unwrap_or("B")
        };

        if matches!(fmt, "B" | "@B" | "b" | "@b" | "?" | "@?") {
            let mut out = vec![0u8; nbytes];
            if nbytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        guard.0.buf as *const u8,
                        out.as_mut_ptr(),
                        nbytes,
                    );
                }
            }
            return Ok(out);
        } else {
            return Err(PyValueError::new_err(format!(
                "{name} has unsupported mask buffer format {fmt:?} (expected 'B', 'b', or '?')"
            )));
        }
    } else {
        let _ = PyErr::take(py);
    }

    // 2. Flat sequence of u8/bool.
    if let Ok(flat) = obj.extract::<Vec<u8>>() {
        return Ok(flat);
    }
    if let Ok(flat_i64) = obj.extract::<Vec<i64>>() {
        return Ok(flat_i64.into_iter().map(|v| u8::from(v != 0)).collect());
    }

    // 3. 2D nested sequence (`[B, 2040]`).
    if let Ok(nested2) = obj.extract::<Vec<Vec<u8>>>() {
        let total: usize = nested2.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for row in nested2 {
            out.extend_from_slice(&row);
        }
        return Ok(out);
    }

    // 4. General iterable of mask buffers/sequences.
    if let Ok(iter) = obj.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            let elem = item?;
            let sub = extract_u8_flat(py, &elem, name)?;
            out.extend_from_slice(&sub);
        }
        return Ok(out);
    }

    Err(PyValueError::new_err(format!(
        "{name} must be a PEP 3118 uint8/bytes buffer or sequence of 0/1 ints"
    )))
}

fn extract_optional_f32_vec(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vec<f32>>> {
    match obj {
        None => Ok(None),
        Some(any) => {
            if any.is_none() {
                Ok(None)
            } else {
                Ok(Some(extract_f32_flat(py, any, name)?))
            }
        }
    }
}

pub(crate) fn parse_nn_action_tuples(actions: &Bound<'_, PyAny>) -> PyResult<Vec<(u8, u8, u8)>> {
    let mut out = Vec::new();
    for (idx, item_res) in actions.try_iter()?.enumerate() {
        let item = item_res?;
        if let Ok((t, a0, a1)) = item.extract::<(u8, u8, u8)>() {
            out.push((t, a0, a1));
        } else if let Ok((t, a0)) = item.extract::<(u8, u8)>() {
            out.push((t, a0, 0));
        } else if let Ok((t,)) = item.extract::<(u8,)>() {
            out.push((t, 0, 0));
        } else if let Ok(t) = item.extract::<u8>() {
            out.push((t, 0, 0));
        } else if let Ok(seq) = item.extract::<Vec<u8>>() {
            match seq.as_slice() {
                [t, a0, a1] => out.push((*t, *a0, *a1)),
                [t, a0] => out.push((*t, *a0, 0)),
                [t] => out.push((*t, 0, 0)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "actions[{idx}] must be (action_type, arg0, arg1), got len {}",
                        seq.len()
                    )));
                }
            }
        } else {
            return Err(PyValueError::new_err(format!(
                "actions[{idx}] must be an (action_type, arg0, arg1) tuple"
            )));
        }
    }
    Ok(out)
}

/// Deterministic IEEE-754 f32 Stat-Conditioned Entity Transformer (`[75, 32]` -> `[2040]` masked
/// 2-step autoregressive pointer head + Critic Value + Winrate head + AdamW optimizer).
#[pyclass(name = "EntityTransformer")]
pub struct PyEntityTransformer {
    inner: Arc<Mutex<RustEntityTransformer>>,
}

impl PyEntityTransformer {
    fn lock_inner(&self) -> PyResult<std::sync::MutexGuard<'_, RustEntityTransformer>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))
    }

    /// Creates an immutable thread-safe snapshot of the current weights for lock-free Rayon
    /// neural opponent inference inside `VecMacroEnv.step_batch`.
    pub(crate) fn snapshot_model(&self) -> PyResult<Arc<RustEntityTransformer>> {
        let guard = self.lock_inner()?;
        Ok(Arc::new(guard.clone()))
    }
}

#[pymethods]
impl PyEntityTransformer {
    #[new]
    #[pyo3(signature = (
        d_model=64,
        n_heads=4,
        n_layers=2,
        ffn_dim=128,
        seed=2026,
        lr=3e-4,
        weight_decay=1e-4,
        vocab_hash="",
        patch="19.1b"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_dim: usize,
        seed: u64,
        lr: f32,
        weight_decay: f32,
        vocab_hash: &str,
        patch: &str,
    ) -> PyResult<Self> {
        let cfg = EntityTransformerConfig {
            d_model,
            n_heads,
            n_layers,
            ffn_dim,
            seed,
            lr,
            weight_decay,
            vocab_hash: vocab_hash.to_string(),
            patch: patch.to_string(),
            contract_version: tft_nn::CONTRACT_VERSION,
        };
        let model = RustEntityTransformer::new(cfg).map_err(map_nn_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(model)),
        })
    }

    #[getter]
    fn d_model(&self) -> PyResult<usize> {
        Ok(self.lock_inner()?.config.d_model)
    }

    #[getter]
    fn n_heads(&self) -> PyResult<usize> {
        Ok(self.lock_inner()?.config.n_heads)
    }

    #[getter]
    fn n_layers(&self) -> PyResult<usize> {
        Ok(self.lock_inner()?.config.n_layers)
    }

    #[getter]
    fn ffn_dim(&self) -> PyResult<usize> {
        Ok(self.lock_inner()?.config.ffn_dim)
    }

    #[getter]
    fn param_count(&self) -> PyResult<usize> {
        Ok(self.lock_inner()?.param_count())
    }

    #[getter]
    fn vocab_hash(&self) -> PyResult<String> {
        Ok(self.lock_inner()?.config.vocab_hash.clone())
    }

    #[getter]
    fn patch(&self) -> PyResult<String> {
        Ok(self.lock_inner()?.config.patch.clone())
    }

    #[getter]
    fn contract_version(&self) -> PyResult<u32> {
        Ok(self.lock_inner()?.config.contract_version)
    }

    #[getter]
    fn obs_shape(&self) -> Vec<usize> {
        vec![NUM_TOKENS, TOKEN_DIM]
    }

    #[getter]
    fn action_mask_len(&self) -> usize {
        ACTION_MASK_LEN
    }

    #[getter]
    fn step_count(&self) -> PyResult<u64> {
        Ok(self.lock_inner()?.step_count)
    }

    #[getter]
    fn lr(&self) -> PyResult<f32> {
        Ok(self.lock_inner()?.config.lr)
    }

    #[getter]
    fn weight_decay(&self) -> PyResult<f32> {
        Ok(self.lock_inner()?.config.weight_decay)
    }

    /// Updates optimizer learning rate.
    fn set_lr(&self, lr: f32) -> PyResult<()> {
        self.lock_inner()?.set_lr(lr).map_err(map_nn_err)
    }

    /// Single-sample forward + strict masked 2-step autoregressive action selection.
    #[pyo3(signature = (obs, mask, deterministic=true, temperature=1.0, seed=0))]
    fn select_action<'py>(
        &self,
        py: Python<'py>,
        obs: &Bound<'py, PyAny>,
        mask: &Bound<'py, PyAny>,
        deterministic: bool,
        temperature: f32,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let obs_vec = extract_f32_flat(py, obs, "obs")?;
        let mask_vec = extract_u8_flat(py, mask, "mask")?;
        let inner = Arc::clone(&self.inner);
        let out = py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard
                .select_action(&obs_vec, &mask_vec, deterministic, temperature, seed)
                .map_err(map_nn_err)
        })?;

        let d = PyDict::new(py);
        let act_tuple = PyTuple::new(
            py,
            [out.action.0 as i64, out.action.1 as i64, out.action.2 as i64],
        )?;
        d.set_item("action", act_tuple)?;
        d.set_item("log_prob", out.log_prob)?;
        d.set_item("value", out.value)?;
        d.set_item("entropy", out.entropy)?;
        d.set_item("winrate_pred", out.winrate_pred)?;
        d.set_item("latency_ms", out.latency_ms)?;
        Ok(d)
    }

    /// Rayon-parallel batch action selection accepting PEP 3118 `memoryview`/buffers or flat/nested lists.
    #[pyo3(signature = (obs_buf, mask_buf, batch_size, deterministic=false, temperature=1.0, seed=0))]
    fn select_action_batch<'py>(
        &self,
        py: Python<'py>,
        obs_buf: &Bound<'py, PyAny>,
        mask_buf: &Bound<'py, PyAny>,
        batch_size: usize,
        deterministic: bool,
        temperature: f32,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let obs_vec = extract_f32_flat(py, obs_buf, "obs_buf")?;
        let mask_vec = extract_u8_flat(py, mask_buf, "mask_buf")?;
        let inner = Arc::clone(&self.inner);
        let out = py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard
                .select_action_batch(
                    &obs_vec,
                    &mask_vec,
                    batch_size,
                    deterministic,
                    temperature,
                    seed,
                )
                .map_err(map_nn_err)
        })?;

        let actions_py = PyList::empty(py);
        for (t, a0, a1) in out.actions {
            actions_py.append(PyTuple::new(py, [t as i64, a0 as i64, a1 as i64])?)?;
        }
        let d = PyDict::new(py);
        d.set_item("actions", actions_py)?;
        d.set_item("log_probs", out.log_probs)?;
        d.set_item("values", out.values)?;
        d.set_item("entropies", out.entropies)?;
        d.set_item("winrate_preds", out.winrate_preds)?;
        Ok(d)
    }

    /// Rayon-parallel evaluation of log-probs, values, entropies, and winrate predictions for actions.
    fn evaluate_actions<'py>(
        &self,
        py: Python<'py>,
        obs_buf: &Bound<'py, PyAny>,
        mask_buf: &Bound<'py, PyAny>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let obs_vec = extract_f32_flat(py, obs_buf, "obs_buf")?;
        let mask_vec = extract_u8_flat(py, mask_buf, "mask_buf")?;
        let act_vec = parse_nn_action_tuples(actions)?;
        let inner = Arc::clone(&self.inner);
        let out = py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard
                .evaluate_actions(&obs_vec, &mask_vec, &act_vec)
                .map_err(map_nn_err)
        })?;

        let d = PyDict::new(py);
        d.set_item("log_probs", out.log_probs)?;
        d.set_item("values", out.values)?;
        d.set_item("entropies", out.entropies)?;
        d.set_item("winrate_preds", out.winrate_preds)?;
        Ok(d)
    }

    /// Executes one Behavior Cloning (BC) analytic backprop + AdamW step.
    #[pyo3(signature = (obs_buf, mask_buf, actions, weights=None, value_targets=None, lr=None, grad_clip=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn bc_train_step<'py>(
        &self,
        py: Python<'py>,
        obs_buf: &Bound<'py, PyAny>,
        mask_buf: &Bound<'py, PyAny>,
        actions: &Bound<'py, PyAny>,
        weights: Option<&Bound<'py, PyAny>>,
        value_targets: Option<&Bound<'py, PyAny>>,
        lr: Option<f32>,
        grad_clip: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let obs_vec = extract_f32_flat(py, obs_buf, "obs_buf")?;
        let mask_vec = extract_u8_flat(py, mask_buf, "mask_buf")?;
        let act_vec = parse_nn_action_tuples(actions)?;
        let w_vec = extract_optional_f32_vec(py, weights, "weights")?;
        let vt_vec = extract_optional_f32_vec(py, value_targets, "value_targets")?;
        let inner = Arc::clone(&self.inner);

        let metrics = py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard
                .bc_train_step(
                    &obs_vec,
                    &mask_vec,
                    &act_vec,
                    w_vec.as_deref(),
                    vt_vec.as_deref(),
                    lr,
                    grad_clip,
                )
                .map_err(map_nn_err)
        })?;

        let d = PyDict::new(py);
        d.set_item("loss", metrics.loss)?;
        d.set_item("policy_loss", metrics.policy_loss)?;
        d.set_item("value_loss", metrics.value_loss)?;
        d.set_item("top1_acc", metrics.top1_acc)?;
        d.set_item("type_acc", metrics.type_acc)?;
        d.set_item("entropy", metrics.entropy)?;
        d.set_item("grad_norm", metrics.grad_norm)?;
        Ok(d)
    }

    /// Executes one PPO-Clip + clipped value + entropy + optional KL-to-BC AdamW step.
    #[pyo3(signature = (
        obs_buf,
        mask_buf,
        actions,
        old_log_probs,
        advantages,
        returns,
        old_values,
        ref_log_probs=None,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        kl_coef=0.02,
        lr=None,
        grad_clip=1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn ppo_train_step<'py>(
        &self,
        py: Python<'py>,
        obs_buf: &Bound<'py, PyAny>,
        mask_buf: &Bound<'py, PyAny>,
        actions: &Bound<'py, PyAny>,
        old_log_probs: &Bound<'py, PyAny>,
        advantages: &Bound<'py, PyAny>,
        returns: &Bound<'py, PyAny>,
        old_values: &Bound<'py, PyAny>,
        ref_log_probs: Option<&Bound<'py, PyAny>>,
        clip_eps: f32,
        vf_coef: f32,
        ent_coef: f32,
        kl_coef: f32,
        lr: Option<f32>,
        grad_clip: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let obs_vec = extract_f32_flat(py, obs_buf, "obs_buf")?;
        let mask_vec = extract_u8_flat(py, mask_buf, "mask_buf")?;
        let act_vec = parse_nn_action_tuples(actions)?;
        let old_lp = extract_f32_flat(py, old_log_probs, "old_log_probs")?;
        let adv = extract_f32_flat(py, advantages, "advantages")?;
        let ret = extract_f32_flat(py, returns, "returns")?;
        let old_v = extract_f32_flat(py, old_values, "old_values")?;
        let ref_lp = extract_optional_f32_vec(py, ref_log_probs, "ref_log_probs")?;
        let inner = Arc::clone(&self.inner);

        let metrics = py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard
                .ppo_train_step(
                    &obs_vec,
                    &mask_vec,
                    &act_vec,
                    &old_lp,
                    &adv,
                    &ret,
                    &old_v,
                    ref_lp.as_deref(),
                    clip_eps,
                    vf_coef,
                    ent_coef,
                    kl_coef,
                    lr,
                    grad_clip,
                )
                .map_err(map_nn_err)
        })?;

        let d = PyDict::new(py);
        d.set_item("total_loss", metrics.total_loss)?;
        d.set_item("policy_loss", metrics.policy_loss)?;
        d.set_item("value_loss", metrics.value_loss)?;
        d.set_item("entropy", metrics.entropy)?;
        d.set_item("approx_kl", metrics.approx_kl)?;
        d.set_item("bc_kl", metrics.bc_kl)?;
        d.set_item("clip_frac", metrics.clip_frac)?;
        d.set_item("grad_norm", metrics.grad_norm)?;
        Ok(d)
    }

    /// Deep-clones this model with fresh AdamW moments and shifted seed (`seed + seed_offset`).
    #[pyo3(signature = (seed_offset=0))]
    fn clone_model(&self, seed_offset: u64) -> PyResult<Self> {
        let cloned = self.lock_inner()?.clone_model(seed_offset);
        Ok(Self {
            inner: Arc::new(Mutex::new(cloned)),
        })
    }

    /// Saves a versioned JSON checkpoint with arbitrary JSON metadata.
    #[pyo3(signature = (path, metadata_json="{}"))]
    fn save_checkpoint(&self, py: Python<'_>, path: &str, metadata_json: &str) -> PyResult<()> {
        let path_owned = path.to_string();
        let meta_owned = metadata_json.to_string();
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard
                .save_checkpoint(&path_owned, &meta_owned)
                .map_err(map_nn_err)
        })
    }

    /// Loads and validates a versioned checkpoint from disk.
    #[staticmethod]
    fn load_checkpoint(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path_owned = path.to_string();
        let model = py.allow_threads(move || {
            RustEntityTransformer::load_checkpoint(&path_owned).map_err(map_nn_err)
        })?;
        Ok(Self {
            inner: Arc::new(Mutex::new(model)),
        })
    }

    /// Returns the stored checkpoint metadata JSON string.
    fn metadata_json(&self) -> PyResult<String> {
        Ok(self.lock_inner()?.metadata_json.clone())
    }

    /// CardsFormer cross-patch hot migration: preserves stat-conditioned weights, updates
    /// `vocab_hash` and `patch`, scales stat input columns by `stat_shift_scale`, and resets AdamW.
    #[pyo3(signature = (new_vocab_hash, new_patch, stat_shift_scale=1.0))]
    fn hot_migrate_patch<'py>(
        &self,
        py: Python<'py>,
        new_vocab_hash: &str,
        new_patch: &str,
        stat_shift_scale: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rep = self
            .lock_inner()?
            .hot_migrate_patch(
                new_vocab_hash.to_string(),
                new_patch.to_string(),
                stat_shift_scale,
            )
            .map_err(map_nn_err)?;

        let d = PyDict::new(py);
        d.set_item("old_patch", rep.old_patch)?;
        d.set_item("new_patch", rep.new_patch)?;
        d.set_item("old_vocab_hash", rep.old_vocab_hash)?;
        d.set_item("new_vocab_hash", rep.new_vocab_hash)?;
        d.set_item("stat_shift_scale", rep.stat_shift_scale)?;
        d.set_item("weights_preserved", rep.weights_preserved)?;
        d.set_item("optimizer_reset", rep.optimizer_reset)?;
        d.set_item("param_count", rep.param_count)?;
        Ok(d)
    }

    /// Exports all named weight tensors and architecture config as canonical JSON.
    fn export_weights_json(&self, py: Python<'_>) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard.export_weights_json().map_err(map_nn_err)
        })
    }

    /// Loads named weight tensors from JSON (accepts full `export_weights_json` or bare dict).
    fn load_weights_json(&self, py: Python<'_>, payload: &str) -> PyResult<()> {
        let raw = payload.to_string();
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EntityTransformer mutex poisoned"))?;
            guard.load_weights_json(&raw).map_err(map_nn_err)
        })
    }

    fn __repr__(&self) -> String {
        match self.inner.lock() {
            Ok(g) => format!(
                "EntityTransformer(d_model={}, n_heads={}, n_layers={}, ffn_dim={}, params={}, patch={:?}, steps={})",
                g.config.d_model,
                g.config.n_heads,
                g.config.n_layers,
                g.config.ffn_dim,
                g.param_count(),
                g.config.patch,
                g.step_count
            ),
            Err(_) => "EntityTransformer(<poisoned>)".to_string(),
        }
    }
}

#[allow(dead_code)]
fn _assert_obs_flat_len() {
    let _ = OBS_FLAT_LEN;
}
