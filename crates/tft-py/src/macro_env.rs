//! PyO3 + PEP 3118 zero-copy bindings for `tft-macro-env` (`VecMacroEnv` and G2 Contract v1 helpers).

use crate::nn::PyEntityTransformer;
use pyo3::exceptions::{PyBufferError, PyIOError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::{Arc, Mutex};
use tft_macro_env::{
    compute_action_mask_from_public_view, encode_public_view_json as rust_encode_public_view_json,
    ContractMetadata, HeuristicStyle, MacroAction, MacroEnvConfig, MacroEnvError, OpponentProfile,
    PublicPlayerView, SeasonVocab, VecMacroEnv as RustVecMacroEnv, ACTION_MASK_LEN, NUM_TOKENS,
    OBS_FLAT_LEN, TOKEN_DIM,
};
use tft_nn::EntityTransformer as RustEntityTransformer;
use tft_schema::SeasonDataPack;

/// Wrapper for raw buffer pointers whose lifetime is pinned by an owned `Arc<Mutex<RustVecMacroEnv>>`.
#[derive(Copy, Clone)]
struct SendPtr(*mut c_void);

impl SendPtr {
    #[inline]
    fn as_ptr(self) -> *mut c_void {
        self.0
    }
}

// SAFETY: Access to the underlying `VecMacroEnv` buffers is synchronized through the Python GIL
// (for Python reads via `memoryview`) and the `Mutex` (for Rust mutations inside `allow_threads`).
// `VecMacroEnv`'s fixed-size flat buffers are never reallocated after construction.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

fn map_macro_err(err: MacroEnvError) -> PyErr {
    match err {
        MacroEnvError::Load(load_err) => crate::map_load_err(load_err),
        MacroEnvError::Compile(compile_err) => crate::map_compile_err(compile_err),
        MacroEnvError::Sim(sim_err) => crate::map_sim_err(sim_err),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn contract_metadata_to_pydict<'py>(
    py: Python<'py>,
    meta: &ContractMetadata,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("contract_version", meta.contract_version)?;
    d.set_item("set_id", &meta.set_id)?;
    d.set_item("patch", &meta.patch)?;
    d.set_item("vocab_hash", &meta.vocab_hash)?;
    d.set_item("obs_shape", PyList::new(py, meta.obs_shape)?)?;
    d.set_item("action_mask_len", meta.action_mask_len)?;
    d.set_item("num_action_types", meta.num_action_types)?;
    d.set_item("champion_count", meta.champion_count)?;
    d.set_item("item_count", meta.item_count)?;
    d.set_item("trait_count", meta.trait_count)?;
    d.set_item("augment_count", meta.augment_count)?;
    d.set_item("champions", PyList::new(py, &meta.champions)?)?;
    d.set_item("items", PyList::new(py, &meta.items)?)?;
    d.set_item("traits", PyList::new(py, &meta.traits)?)?;
    d.set_item("augments", PyList::new(py, &meta.augments)?)?;
    Ok(d)
}

/// Zero-copy read-only PEP 3118 buffer exporter backed by a fixed-allocation `VecMacroEnv` buffer.
///
/// Exposed through `memoryview` from `VecMacroEnv.{obs_view, mask_view, reward_view, done_view,
/// placement_view}()` so Python / NumPy / PyTorch can read updated observations and masks in-place
/// with zero heap copies across `reset_batch` / `step_batch` calls.
#[pyclass(name = "BufferView", frozen)]
pub struct PyBufferView {
    _owner: Arc<Mutex<RustVecMacroEnv>>,
    ptr: SendPtr,
    len_bytes: ffi::Py_ssize_t,
    itemsize: ffi::Py_ssize_t,
    ndim: c_int,
    shape: [ffi::Py_ssize_t; 3],
    strides: [ffi::Py_ssize_t; 3],
    format: CString,
}

#[pymethods]
impl PyBufferView {
    #[getter]
    fn shape(&self) -> Vec<isize> {
        self.shape[..self.ndim as usize].to_vec()
    }

    #[getter]
    fn ndim(&self) -> i32 {
        self.ndim
    }

    #[getter]
    fn itemsize(&self) -> isize {
        self.itemsize
    }

    #[getter]
    fn nbytes(&self) -> isize {
        self.len_bytes
    }

    #[getter]
    fn format(&self) -> &str {
        self.format.to_str().unwrap_or("B")
    }

    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("null Py_buffer pointer"));
        }
        if (flags & ffi::PyBUF_WRITABLE) != 0 {
            return Err(PyBufferError::new_err(
                "VecMacroEnv buffer view is read-only",
            ));
        }

        let this: &Self = slf.get();
        let is_f_contiguous = this.ndim <= 1
            || this.len_bytes == 0
            || this.shape[..this.ndim as usize]
                .iter()
                .filter(|&&d| d > 1)
                .count()
                <= 1;
        if (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS && !is_f_contiguous {
            return Err(PyBufferError::new_err(
                "VecMacroEnv buffer view is C-contiguous, not Fortran-contiguous",
            ));
        }

        let has_nd = (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND;
        let has_strides = (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES;

        (*view).buf = this.ptr.0;
        (*view).len = this.len_bytes;
        (*view).readonly = 1;
        (*view).itemsize = this.itemsize;
        (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 {
            this.format.as_ptr() as *mut c_char
        } else {
            std::ptr::null_mut()
        };
        if has_nd {
            (*view).ndim = this.ndim;
            (*view).shape = this.shape.as_ptr() as *mut ffi::Py_ssize_t;
            (*view).strides = if has_strides {
                this.strides.as_ptr() as *mut ffi::Py_ssize_t
            } else {
                std::ptr::null_mut()
            };
        } else {
            (*view).ndim = 0;
            (*view).shape = std::ptr::null_mut();
            (*view).strides = std::ptr::null_mut();
        }
        (*view).suboffsets = std::ptr::null_mut();
        (*view).internal = std::ptr::null_mut();
        (*view).obj = slf.into_ptr();
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}
}

fn make_memoryview<'py>(
    py: Python<'py>,
    owner: Arc<Mutex<RustVecMacroEnv>>,
    ptr: *const c_void,
    len_bytes: usize,
    itemsize: usize,
    ndim: usize,
    shape: [usize; 3],
    strides: [usize; 3],
    format: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let bv = PyBufferView {
        _owner: owner,
        ptr: SendPtr(ptr as *mut c_void),
        len_bytes: len_bytes as ffi::Py_ssize_t,
        itemsize: itemsize as ffi::Py_ssize_t,
        ndim: ndim as c_int,
        shape: [
            shape[0] as ffi::Py_ssize_t,
            shape[1] as ffi::Py_ssize_t,
            shape[2] as ffi::Py_ssize_t,
        ],
        strides: [
            strides[0] as ffi::Py_ssize_t,
            strides[1] as ffi::Py_ssize_t,
            strides[2] as ffi::Py_ssize_t,
        ],
        format: CString::new(format).map_err(|e| PyValueError::new_err(e.to_string()))?,
    };
    let py_bv = Bound::new(py, bv)?;
    let mv_ptr = unsafe { ffi::PyMemoryView_FromObject(py_bv.as_ptr()) };
    if mv_ptr.is_null() {
        return Err(PyErr::fetch(py));
    }
    Ok(unsafe { Bound::from_owned_ptr(py, mv_ptr) })
}

/// RAII guard for a caller-provided writable C-contiguous PEP 3118 buffer (`bytearray`,
/// `array.array`, `memoryview`, `numpy.ndarray`, etc.). Must be created and dropped while
/// holding the Python GIL.
struct WritableBufGuard {
    view: ffi::Py_buffer,
}

impl WritableBufGuard {
    fn acquire(
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        name: &str,
        expected_bytes: usize,
        allow_f32: bool,
    ) -> PyResult<Self> {
        let mut view: ffi::Py_buffer = unsafe { std::mem::zeroed() };
        let flags = ffi::PyBUF_WRITABLE | ffi::PyBUF_FORMAT | ffi::PyBUF_C_CONTIGUOUS;
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut view, flags) };
        if rc != 0 {
            return Err(PyErr::fetch(py));
        }
        let guard = Self { view };

        if guard.view.len < 0 || (guard.view.len as usize) != expected_bytes {
            return Err(PyValueError::new_err(format!(
                "{name} byte length ({}) does not match expected {expected_bytes} bytes",
                guard.view.len
            )));
        }

        if !guard.view.format.is_null() {
            let fmt = unsafe { CStr::from_ptr(guard.view.format) }
                .to_str()
                .unwrap_or("");
            let valid_fmt = if allow_f32 {
                matches!(fmt, "f" | "=f" | "<f" | "@f" | "B" | "@B")
            } else {
                matches!(fmt, "B" | "@B" | "b" | "@b" | "?" | "@?")
            };
            if !valid_fmt {
                return Err(PyValueError::new_err(format!(
                    "{name} has unsupported buffer format {fmt:?} (expected {})",
                    if allow_f32 { "'f' or 'B'" } else { "'B'" }
                )));
            }
        }

        if expected_bytes > 0 && guard.view.buf.is_null() {
            return Err(PyBufferError::new_err(format!(
                "{name} returned null buffer pointer"
            )));
        }

        Ok(guard)
    }

    #[inline]
    fn raw_ptr(&self) -> SendPtr {
        SendPtr(self.view.buf)
    }

    #[inline]
    fn byte_range(&self) -> (usize, usize) {
        let start = self.view.buf as usize;
        let end = start.saturating_add(self.view.len.max(0) as usize);
        (start, end)
    }
}

impl Drop for WritableBufGuard {
    fn drop(&mut self) {
        unsafe {
            ffi::PyBuffer_Release(&mut self.view);
        }
    }
}

fn check_non_overlapping(ranges: &[(&str, (usize, usize))]) -> PyResult<()> {
    for i in 0..ranges.len() {
        let (name_a, (sa, ea)) = ranges[i];
        if sa == ea {
            continue;
        }
        for &(name_b, (sb, eb)) in &ranges[i + 1..] {
            if sb == eb {
                continue;
            }
            if sa < eb && sb < ea {
                return Err(PyValueError::new_err(format!(
                    "output buffers `{name_a}` and `{name_b}` overlap in memory"
                )));
            }
        }
    }
    Ok(())
}

fn parse_action_tuples(actions: &Bound<'_, PyAny>) -> PyResult<Vec<(u8, u8, u8)>> {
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
                "actions[{idx}] must be an (action_type, arg0, arg1) u8 tuple or action_type int"
            )));
        }
    }
    Ok(out)
}

fn parse_heuristic_style(style: &str) -> PyResult<HeuristicStyle> {
    HeuristicStyle::parse_str(style).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown heuristic style {style:?}; expected 'standard_econ', 'tempo_aggressive', 'reroll', 'exploiter_rush', or 'calibrated_meta'"
        ))
    })
}

/// Immutable snapshot of attached neural opponent checkpoints and per-env seat assignments (`1..7`).
#[derive(Clone, Default)]
struct NeuralOpponentPool {
    models: Vec<Arc<RustEntityTransformer>>,
    /// Per-env mapping for seats `1..=7` (`-1` = fallback to heuristic/OpponentProfile).
    seat_assignments: Vec<[i32; 7]>,
}

impl NeuralOpponentPool {
    #[inline]
    fn is_active(&self) -> bool {
        !self.models.is_empty()
    }

    #[inline]
    fn has_neural(&self, env_idx: usize, seat_idx: usize) -> bool {
        if !self.is_active() || seat_idx == 0 || seat_idx > 7 {
            return false;
        }
        self.seat_assignments
            .get(env_idx)
            .is_some_and(|row| row[seat_idx - 1] >= 0)
    }

    fn choose_action(
        &self,
        env_idx: usize,
        seat_idx: usize,
        obs: &[f32; OBS_FLAT_LEN],
        mask: &[u8; ACTION_MASK_LEN],
        seed: u64,
    ) -> Option<MacroAction> {
        if seat_idx == 0 || seat_idx > 7 {
            return None;
        }
        let m_idx = self.seat_assignments.get(env_idx)?[seat_idx - 1];
        if m_idx < 0 {
            return None;
        }
        let model = self.models.get(m_idx as usize)?;
        let out = model.select_action(obs, mask, false, 1.0, seed).ok()?;
        MacroAction::from_tuple(out.action.0, out.action.1, out.action.2)
    }
}

/// Multi-core Rayon vectorized 8-player TFT macro simulation environment with zero-copy
/// PEP 3118 buffer views and locked G2 Contract v1 Player-View observation/mask encoding.
#[pyclass(name = "VecMacroEnv")]
pub struct PyVecMacroEnv {
    inner: Arc<Mutex<RustVecMacroEnv>>,
    neural_opponents: Arc<Mutex<Arc<NeuralOpponentPool>>>,
    num_envs: usize,
    set_id: String,
    patch: String,
}

impl PyVecMacroEnv {
    fn lock_inner(&self) -> PyResult<std::sync::MutexGuard<'_, RustVecMacroEnv>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))
    }

    fn snapshot_neural_pool(&self) -> PyResult<Arc<NeuralOpponentPool>> {
        let guard = self
            .neural_opponents
            .lock()
            .map_err(|_| PyRuntimeError::new_err("VecMacroEnv neural_opponents mutex poisoned"))?;
        Ok(Arc::clone(&guard))
    }
}

#[pymethods]
impl PyVecMacroEnv {
    #[new]
    #[pyo3(signature = (data_dir, num_envs=1, base_seed=0, auto_reset=false))]
    fn new(
        py: Python<'_>,
        data_dir: &str,
        num_envs: usize,
        base_seed: u64,
        auto_reset: bool,
    ) -> PyResult<Self> {
        let dir = data_dir.to_owned();
        let (env, set_id, patch) = py.allow_threads(move || {
            let mut env =
                RustVecMacroEnv::from_dir(&dir, num_envs, base_seed, MacroEnvConfig::default())
                    .map_err(map_macro_err)?;
            env.set_auto_reset(auto_reset);
            let meta = env.contract_metadata();
            let set_id = meta.set_id.clone();
            let patch = meta.patch.clone();
            Ok::<_, PyErr>((env, set_id, patch))
        })?;
        Ok(Self {
            inner: Arc::new(Mutex::new(env)),
            neural_opponents: Arc::new(Mutex::new(Arc::new(NeuralOpponentPool::default()))),
            num_envs,
            set_id,
            patch,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    fn set_id(&self) -> &str {
        &self.set_id
    }

    #[getter]
    fn patch(&self) -> &str {
        &self.patch
    }

    #[getter]
    fn auto_reset(&self) -> PyResult<bool> {
        Ok(self.lock_inner()?.auto_reset())
    }

    fn set_auto_reset(&self, enabled: bool) -> PyResult<()> {
        self.lock_inner()?.set_auto_reset(enabled);
        Ok(())
    }

    #[getter]
    fn total_combats_simulated(&self) -> PyResult<u64> {
        Ok(self.lock_inner()?.total_combats_simulated())
    }

    /// Returns a zero-copy read-only `memoryview` over the contiguous `[N, 75, 32]` float32
    /// observation tensor buffer (updated in-place on `reset_batch` and `step_batch`).
    fn obs_view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ptr = {
            let guard = self.lock_inner()?;
            guard.obs_buf().as_ptr() as *const c_void
        };
        let n = self.num_envs;
        let itemsize = std::mem::size_of::<f32>();
        make_memoryview(
            py,
            Arc::clone(&self.inner),
            ptr,
            n * OBS_FLAT_LEN * itemsize,
            itemsize,
            3,
            [n, NUM_TOKENS, TOKEN_DIM],
            [OBS_FLAT_LEN * itemsize, TOKEN_DIM * itemsize, itemsize],
            "f",
        )
    }

    /// Returns a zero-copy read-only `memoryview` over the contiguous `[N, 2040]` uint8
    /// legal action mask buffer (updated in-place on `reset_batch` and `step_batch`).
    fn mask_view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ptr = {
            let guard = self.lock_inner()?;
            guard.mask_buf().as_ptr() as *const c_void
        };
        let n = self.num_envs;
        make_memoryview(
            py,
            Arc::clone(&self.inner),
            ptr,
            n * ACTION_MASK_LEN,
            1,
            2,
            [n, ACTION_MASK_LEN, 0],
            [ACTION_MASK_LEN, 1, 0],
            "B",
        )
    }

    /// Returns a zero-copy read-only `memoryview` over the contiguous `[N]` float32 reward buffer.
    fn reward_view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ptr = {
            let guard = self.lock_inner()?;
            guard.reward_buf().as_ptr() as *const c_void
        };
        let n = self.num_envs;
        let itemsize = std::mem::size_of::<f32>();
        make_memoryview(
            py,
            Arc::clone(&self.inner),
            ptr,
            n * itemsize,
            itemsize,
            1,
            [n, 0, 0],
            [itemsize, 0, 0],
            "f",
        )
    }

    /// Returns a zero-copy read-only `memoryview` over the contiguous `[N]` uint8 done flag buffer.
    fn done_view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ptr = {
            let guard = self.lock_inner()?;
            guard.done_buf().as_ptr() as *const c_void
        };
        let n = self.num_envs;
        make_memoryview(
            py,
            Arc::clone(&self.inner),
            ptr,
            n,
            1,
            1,
            [n, 0, 0],
            [1, 0, 0],
            "B",
        )
    }

    /// Returns a zero-copy read-only `memoryview` over the contiguous `[N]` uint8 terminal placement buffer.
    fn placement_view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ptr = {
            let guard = self.lock_inner()?;
            guard.placement_buf().as_ptr() as *const c_void
        };
        let n = self.num_envs;
        make_memoryview(
            py,
            Arc::clone(&self.inner),
            ptr,
            n,
            1,
            1,
            [n, 0, 0],
            [1, 0, 0],
            "B",
        )
    }

    /// Resets all `N` rooms in parallel (GIL released).
    ///
    /// `seeds` may be `None` (base seed `0`), a single integer `base_seed`, or a length-`N`
    /// sequence of per-environment seeds.
    #[pyo3(signature = (seeds=None))]
    fn reset_batch(&self, py: Python<'_>, seeds: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        enum ResetMode {
            Base(u64),
            Explicit(Vec<u64>),
        }
        let mode = match seeds {
            None => ResetMode::Base(0),
            Some(obj) => {
                if let Ok(base) = obj.extract::<u64>() {
                    ResetMode::Base(base)
                } else if let Ok(vec) = obj.extract::<Vec<u64>>() {
                    ResetMode::Explicit(vec)
                } else {
                    return Err(PyValueError::new_err(
                        "seeds must be None, an int base_seed, or a sequence of u64 seeds",
                    ));
                }
            }
        };

        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            match mode {
                ResetMode::Base(base) => {
                    guard.reset_batch(base);
                    Ok(())
                }
                ResetMode::Explicit(seed_vec) => {
                    guard.reset_batch_seeds(&seed_vec).map_err(map_macro_err)
                }
            }
        })
    }

    /// Resets all `N` rooms in parallel with explicit per-room `seeds` (length must equal `num_envs`).
    fn reset_batch_seeds(&self, py: Python<'_>, seeds: Vec<u64>) -> PyResult<()> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard.reset_batch_seeds(&seeds).map_err(map_macro_err)
        })
    }

    /// Steps all `N` rooms in parallel using `actions` (each `(action_type, arg0, arg1)` or
    /// `action_type`), updating internal zero-copy buffer views in-place with the GIL released.
    fn step_batch(&self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<()> {
        let tuples = parse_action_tuples(actions)?;
        let inner = Arc::clone(&self.inner);
        let neural = self.snapshot_neural_pool()?;
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            if neural.is_active() {
                guard
                    .step_batch_tuples_with_policy(
                        &tuples,
                        |e, s| neural.has_neural(e, s),
                        |e, s, o, m, seed| neural.choose_action(e, s, o, m, seed),
                    )
                    .map_err(map_macro_err)
            } else {
                guard.step_batch_tuples(&tuples).map_err(map_macro_err)
            }
        })
    }

    /// Zero-copy parallel batch step writing directly into caller-provided writable C-contiguous
    /// PEP 3118 buffers (`bytearray`, `array.array`, `memoryview`, `numpy.ndarray`, etc.).
    ///
    /// Expected byte lengths for `N = num_envs`:
    /// - `obs_buf`: `N * 75 * 32 * 4` bytes (format `'f'` or `'B'`)
    /// - `mask_buf`: `N * 2040` bytes (format `'B'`)
    /// - `reward_buf`: `N * 4` bytes (format `'f'` or `'B'`)
    /// - `done_buf`: `N` bytes (format `'B'`)
    /// - `placement_buf` (optional): `N` bytes (format `'B'`)
    #[pyo3(signature = (actions, obs_buf, mask_buf, reward_buf, done_buf, placement_buf=None))]
    fn step_batch_into(
        &self,
        py: Python<'_>,
        actions: &Bound<'_, PyAny>,
        obs_buf: &Bound<'_, PyAny>,
        mask_buf: &Bound<'_, PyAny>,
        reward_buf: &Bound<'_, PyAny>,
        done_buf: &Bound<'_, PyAny>,
        placement_buf: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let tuples = parse_action_tuples(actions)?;
        let n = self.num_envs;
        let obs_elems = n * OBS_FLAT_LEN;
        let mask_elems = n * ACTION_MASK_LEN;

        let obs_guard = WritableBufGuard::acquire(
            py,
            obs_buf,
            "obs_buf",
            obs_elems * std::mem::size_of::<f32>(),
            true,
        )?;
        let mask_guard =
            WritableBufGuard::acquire(py, mask_buf, "mask_buf", mask_elems, false)?;
        let rew_guard = WritableBufGuard::acquire(
            py,
            reward_buf,
            "reward_buf",
            n * std::mem::size_of::<f32>(),
            true,
        )?;
        let done_guard = WritableBufGuard::acquire(py, done_buf, "done_buf", n, false)?;
        let place_guard = match placement_buf {
            Some(buf) => Some(WritableBufGuard::acquire(
                py,
                buf,
                "placement_buf",
                n,
                false,
            )?),
            None => None,
        };

        let mut ranges = vec![
            ("obs_buf", obs_guard.byte_range()),
            ("mask_buf", mask_guard.byte_range()),
            ("reward_buf", rew_guard.byte_range()),
            ("done_buf", done_guard.byte_range()),
        ];
        if let Some(ref pg) = place_guard {
            ranges.push(("placement_buf", pg.byte_range()));
        }
        check_non_overlapping(&ranges)?;

        let obs_ptr = obs_guard.raw_ptr();
        let mask_ptr = mask_guard.raw_ptr();
        let rew_ptr = rew_guard.raw_ptr();
        let done_ptr = done_guard.raw_ptr();
        let place_ptr = place_guard.as_ref().map(|g| g.raw_ptr());
        let inner = Arc::clone(&self.inner);
        let neural = self.snapshot_neural_pool()?;

        // SAFETY: All caller buffers are locked via `PyObject_GetBuffer` (preventing resize/free),
        // verified writable, C-contiguous, exact length, and pairwise non-overlapping. The RAII
        // `WritableBufGuard`s remain alive on this stack frame and are released only after
        // `py.allow_threads` returns with the GIL re-acquired.
        let res = py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;

            let obs_raw = obs_ptr.as_ptr();
            let mask_raw = mask_ptr.as_ptr();
            let rew_raw = rew_ptr.as_ptr();
            let done_raw = done_ptr.as_ptr();
            let place_raw = place_ptr.map(SendPtr::as_ptr);

            let obs_aligned = (obs_raw as usize) % std::mem::align_of::<f32>() == 0;
            let rew_aligned = (rew_raw as usize) % std::mem::align_of::<f32>() == 0;

            let mask_slice =
                unsafe { std::slice::from_raw_parts_mut(mask_raw as *mut u8, mask_elems) };
            let done_slice = unsafe { std::slice::from_raw_parts_mut(done_raw as *mut u8, n) };

            let mut tmp_place = if place_raw.is_none() {
                vec![0u8; n]
            } else {
                Vec::new()
            };
            let place_slice = match place_raw {
                Some(p) => unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) },
                None => tmp_place.as_mut_slice(),
            };

            if obs_aligned && rew_aligned {
                let obs_slice =
                    unsafe { std::slice::from_raw_parts_mut(obs_raw as *mut f32, obs_elems) };
                let rew_slice =
                    unsafe { std::slice::from_raw_parts_mut(rew_raw as *mut f32, n) };
                if neural.is_active() {
                    guard
                        .step_batch_tuples_into_with_policy(
                            &tuples,
                            obs_slice,
                            mask_slice,
                            rew_slice,
                            done_slice,
                            place_slice,
                            |e, s| neural.has_neural(e, s),
                            |e, s, o, m, seed| neural.choose_action(e, s, o, m, seed),
                        )
                        .map_err(map_macro_err)?;
                } else {
                    guard
                        .step_batch_tuples_into(
                            &tuples,
                            obs_slice,
                            mask_slice,
                            rew_slice,
                            done_slice,
                            place_slice,
                        )
                        .map_err(map_macro_err)?;
                }
            } else {
                let mut obs_tmp = vec![0.0f32; obs_elems];
                let mut rew_tmp = vec![0.0f32; n];
                if neural.is_active() {
                    guard
                        .step_batch_tuples_into_with_policy(
                            &tuples,
                            &mut obs_tmp,
                            mask_slice,
                            &mut rew_tmp,
                            done_slice,
                            place_slice,
                            |e, s| neural.has_neural(e, s),
                            |e, s, o, m, seed| neural.choose_action(e, s, o, m, seed),
                        )
                        .map_err(map_macro_err)?;
                } else {
                    guard
                        .step_batch_tuples_into(
                            &tuples,
                            &mut obs_tmp,
                            mask_slice,
                            &mut rew_tmp,
                            done_slice,
                            place_slice,
                        )
                        .map_err(map_macro_err)?;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        obs_tmp.as_ptr() as *const u8,
                        obs_raw as *mut u8,
                        obs_elems * std::mem::size_of::<f32>(),
                    );
                    std::ptr::copy_nonoverlapping(
                        rew_tmp.as_ptr() as *const u8,
                        rew_raw as *mut u8,
                        n * std::mem::size_of::<f32>(),
                    );
                }
            }

            if place_raw.is_none() {
                guard.placement_buf.copy_from_slice(&tmp_place);
            }
            Ok::<(), PyErr>(())
        });

        drop(place_guard);
        drop(done_guard);
        drop(rew_guard);
        drop(mask_guard);
        drop(obs_guard);
        res
    }

    /// Advances all non-terminal rooms by 1 step using the built-in deterministic Rust heuristic
    /// policy for Seat 0 (updating internal zero-copy buffer views in-place). Returns the number
    /// of rooms still active.
    #[pyo3(signature = (style="standard_econ"))]
    fn step_batch_heuristic(&self, py: Python<'_>, style: &str) -> PyResult<usize> {
        let parsed = parse_heuristic_style(style)?;
        let inner = Arc::clone(&self.inner);
        let neural = self.snapshot_neural_pool()?;
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            if neural.is_active() {
                guard
                    .step_batch_heuristic_with_policy(
                        parsed,
                        |e, s| neural.has_neural(e, s),
                        |e, s, o, m, seed| neural.choose_action(e, s, o, m, seed),
                    )
                    .map_err(map_macro_err)
            } else {
                guard.step_batch_heuristic(parsed).map_err(map_macro_err)
            }
        })
    }

    /// Configures Reality-Calibrated Opponent Pool profiles for seats `1..7`.
    ///
    /// `seat_profiles_json` may be:
    /// - A JSON list of `0..=7` profile dicts (applied across all rooms; empty resets to defaults)
    /// - A JSON list of `num_envs` lists of `0..=7` profile dicts (per-room opponent mix)
    /// - A JSON object `{"profiles": [...]}` or `{"seats": [...]}` wrapping either form.
    fn set_opponent_mix(&self, seat_profiles_json: &str) -> PyResult<()> {
        let val: serde_json::Value = serde_json::from_str(seat_profiles_json).map_err(|e| {
            PyValueError::new_err(format!("invalid seat_profiles_json: {e}"))
        })?;
        let arr_val = match val {
            serde_json::Value::Array(arr) => arr,
            serde_json::Value::Object(mut obj) => {
                if let Some(serde_json::Value::Array(arr)) =
                    obj.remove("profiles").or_else(|| obj.remove("seats"))
                {
                    arr
                } else {
                    return Err(PyValueError::new_err(
                        "seat_profiles_json must be a JSON list of profile dicts (or list of per-env lists)",
                    ));
                }
            }
            _ => {
                return Err(PyValueError::new_err(
                    "seat_profiles_json must be a JSON list of profile dicts",
                ));
            }
        };

        let mut guard = self.lock_inner()?;
        if arr_val.is_empty() {
            guard.clear_opponent_mix();
            return Ok(());
        }

        if arr_val[0].is_array() {
            let per_env: Vec<Vec<OpponentProfile>> =
                serde_json::from_value(serde_json::Value::Array(arr_val)).map_err(|e| {
                    PyValueError::new_err(format!("invalid per-env opponent profiles JSON: {e}"))
                })?;
            guard
                .set_opponent_mix_per_env(&per_env)
                .map_err(map_macro_err)?;
        } else {
            let profiles: Vec<OpponentProfile> =
                serde_json::from_value(serde_json::Value::Array(arr_val)).map_err(|e| {
                    PyValueError::new_err(format!("invalid opponent profiles JSON: {e}"))
                })?;
            guard.set_opponent_mix_shared(&profiles);
        }
        Ok(())
    }

    /// Attaches frozen snapshots of `EntityTransformer` checkpoints to drive opponent seats `1..7`
    /// natively inside Rust during Rayon-parallel `step_batch` calls.
    ///
    /// `seat_assignments`: optional `list[list[int]]` (shape `[num_envs, <=7]`) or `list[int]`
    /// (shared across all envs), where `-1` falls back to that seat's heuristic / `OpponentProfile`
    /// and `0..len(models)` selects `models[idx]`.
    #[pyo3(signature = (models, seat_assignments=None))]
    fn set_neural_opponents(
        &self,
        models: Vec<PyRef<'_, PyEntityTransformer>>,
        seat_assignments: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if models.is_empty() {
            return self.clear_neural_opponents();
        }
        let mut snapshots = Vec::with_capacity(models.len());
        for m in &models {
            snapshots.push(m.snapshot_model()?);
        }
        let n_models = snapshots.len() as i32;
        let n_envs = self.num_envs;

        let assignments: Vec<[i32; 7]> = match seat_assignments {
            None => {
                let mut row = [-1i32; 7];
                for s in 0..7 {
                    row[s] = (s as i32) % n_models;
                }
                vec![row; n_envs]
            }
            Some(obj) => {
                if obj.is_none() {
                    let mut row = [-1i32; 7];
                    for s in 0..7 {
                        row[s] = (s as i32) % n_models;
                    }
                    vec![row; n_envs]
                } else if let Ok(per_env) = obj.extract::<Vec<Vec<i32>>>() {
                    if per_env.len() != n_envs {
                        return Err(PyValueError::new_err(format!(
                            "seat_assignments outer len ({}) != num_envs ({n_envs})",
                            per_env.len()
                        )));
                    }
                    let mut out = Vec::with_capacity(n_envs);
                    for (env_i, row_in) in per_env.iter().enumerate() {
                        if row_in.len() > 7 {
                            return Err(PyValueError::new_err(format!(
                                "seat_assignments[{env_i}] len ({}) > 7 opponent seats",
                                row_in.len()
                            )));
                        }
                        let mut row = [-1i32; 7];
                        for (k, &idx) in row_in.iter().enumerate() {
                            if idx < -1 || idx >= n_models {
                                return Err(PyValueError::new_err(format!(
                                    "seat_assignments[{env_i}][{k}] = {idx} out of range [-1, {n_models})"
                                )));
                            }
                            row[k] = idx;
                        }
                        out.push(row);
                    }
                    out
                } else if let Ok(shared) = obj.extract::<Vec<i32>>() {
                    if shared.len() > 7 {
                        return Err(PyValueError::new_err(format!(
                            "seat_assignments len ({}) > 7 opponent seats",
                            shared.len()
                        )));
                    }
                    let mut row = [-1i32; 7];
                    for (k, &idx) in shared.iter().enumerate() {
                        if idx < -1 || idx >= n_models {
                            return Err(PyValueError::new_err(format!(
                                "seat_assignments[{k}] = {idx} out of range [-1, {n_models})"
                            )));
                        }
                        row[k] = idx;
                    }
                    vec![row; n_envs]
                } else {
                    return Err(PyValueError::new_err(
                        "seat_assignments must be None, list[int] (len <= 7), or list[list[int]] (shape [num_envs, <=7])",
                    ));
                }
            }
        };

        let mut guard = self
            .neural_opponents
            .lock()
            .map_err(|_| PyRuntimeError::new_err("VecMacroEnv neural_opponents mutex poisoned"))?;
        *guard = Arc::new(NeuralOpponentPool {
            models: snapshots,
            seat_assignments: assignments,
        });
        Ok(())
    }

    /// Removes all attached neural opponents so seats `1..7` revert to heuristic / `OpponentProfile`.
    fn clear_neural_opponents(&self) -> PyResult<()> {
        let mut guard = self
            .neural_opponents
            .lock()
            .map_err(|_| PyRuntimeError::new_err("VecMacroEnv neural_opponents mutex poisoned"))?;
        *guard = Arc::new(NeuralOpponentPool::default());
        Ok(())
    }

    /// Loads a Diamond+ `HumanPeerBoardPool` JSON file once and attaches it to opponent seats
    /// selected by `seat_mask` (default `0xFE` = all 7 opponent seats `1..=7`) across all rooms.
    #[pyo3(signature = (pool_path, seat_mask=0xFE))]
    fn set_human_peer_pool<'py>(
        &self,
        py: Python<'py>,
        pool_path: &str,
        seat_mask: u8,
    ) -> PyResult<Bound<'py, PyDict>> {
        let path_owned = pool_path.to_string();
        let (n_traj, n_fb) = py
            .allow_threads(|| {
                let mut guard = self.lock_inner()?;
                guard
                    .set_human_peer_pool_from_file(&path_owned, seat_mask)
                    .map_err(map_macro_err)
            })?;
        let d = PyDict::new(py);
        d.set_item("num_trajectories", n_traj)?;
        d.set_item("num_fallback_rounds", n_fb)?;
        d.set_item("seat_mask", seat_mask & 0xFE)?;
        Ok(d)
    }

    /// Clears any attached `HumanPeerBoardPool` across all rooms.
    fn clear_human_peer_pool(&self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| {
            let mut guard = self.lock_inner()?;
            guard.clear_human_peer_pool();
            Ok(())
        })
    }

    /// Sets or clears calibrated `SimConfigOverrides` JSON across all rooms (`None` or `""` clears).
    #[pyo3(signature = (overrides_json=None))]
    fn set_sim_config_overrides(
        &self,
        py: Python<'_>,
        overrides_json: Option<&str>,
    ) -> PyResult<()> {
        let raw = overrides_json.map(str::to_owned);
        py.allow_threads(|| {
            let mut guard = self.lock_inner()?;
            guard
                .set_sim_config_overrides_json(raw.as_deref())
                .map_err(map_macro_err)
        })
    }

    /// Returns Seat 0 macro/combat telemetry for `env_idx`.
    fn get_seat_stats<'py>(&self, py: Python<'py>, env_idx: usize) -> PyResult<Bound<'py, PyDict>> {
        let st = self
            .lock_inner()?
            .seat_stats(env_idx)
            .map_err(map_macro_err)?;
        let d = PyDict::new(py);
        d.set_item("hp", st.hp)?;
        d.set_item("gold", st.gold)?;
        d.set_item("level", st.level)?;
        d.set_item("stage", st.stage)?;
        d.set_item("round", st.round)?;
        d.set_item("streak", st.streak)?;
        d.set_item("board_power", st.board_power)?;
        d.set_item("alive_count", st.alive_count)?;
        d.set_item("last_combat_hp_delta", st.last_combat_hp_delta)?;
        d.set_item("placement", st.placement)?;
        d.set_item("done", st.done)?;
        Ok(d)
    }

    /// Returns batched Seat 0 step metrics across all `num_envs` (captured pre-`auto_reset`).
    fn get_batch_step_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = self.lock_inner()?.batch_step_metrics().clone();
        let d = PyDict::new(py);
        d.set_item("hps", m.hps)?;
        d.set_item("golds", m.golds)?;
        d.set_item("levels", m.levels)?;
        d.set_item("stages", m.stages)?;
        d.set_item("rounds", m.rounds)?;
        d.set_item("hp_deltas", m.hp_deltas)?;
        d.set_item("board_powers", m.board_powers)?;
        d.set_item("alive_counts", m.alive_counts)?;
        d.set_item("placements", m.placements)?;
        d.set_item("dones", m.dones)?;
        Ok(d)
    }

    /// Returns the locked G2 Contract v1 metadata `dict` (including FNV-1a `vocab_hash`,
    /// `obs_shape`, `action_mask_len`, and full ordered champion/item/trait/augment vocab lists).
    fn contract_metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let meta = self.lock_inner()?.contract_metadata().clone();
        contract_metadata_to_pydict(py, &meta)
    }

    /// Serializes Seat 0's strictly Player-View Only snapshot for `env_idx` as canonical JSON.
    fn get_player_view_json(&self, py: Python<'_>, env_idx: usize) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard.get_player_view_json(env_idx).map_err(map_macro_err)
        })
    }

    /// Serializes any seat's (`0..8`) strictly Player-View Only snapshot for `env_idx` as canonical JSON.
    fn get_player_view_json_for_seat(
        &self,
        py: Python<'_>,
        env_idx: usize,
        seat_idx: usize,
    ) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard
                .get_player_view_json_for_seat(env_idx, seat_idx)
                .map_err(map_macro_err)
        })
    }

    /// Returns macro/combat telemetry for any `(env_idx, seat_idx)`.
    fn get_seat_stats_for_seat<'py>(
        &self,
        py: Python<'py>,
        env_idx: usize,
        seat_idx: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let st = self
            .lock_inner()?
            .seat_stats_for_seat(env_idx, seat_idx)
            .map_err(map_macro_err)?;
        let d = PyDict::new(py);
        d.set_item("hp", st.hp)?;
        d.set_item("gold", st.gold)?;
        d.set_item("level", st.level)?;
        d.set_item("stage", st.stage)?;
        d.set_item("round", st.round)?;
        d.set_item("streak", st.streak)?;
        d.set_item("board_power", st.board_power)?;
        d.set_item("alive_count", st.alive_count)?;
        d.set_item("last_combat_hp_delta", st.last_combat_hp_delta)?;
        d.set_item("placement", st.placement)?;
        d.set_item("done", st.done)?;
        Ok(d)
    }

    /// Returns an 8-bit alive-seat bitmask for every room `0..num_envs`.
    fn get_alive_seats_masks(&self) -> PyResult<Vec<u8>> {
        Ok(self.lock_inner()?.alive_seats_masks())
    }

    /// Returns `[num_envs, 8]` terminal placements (`1..=8`, or `0` while alive) for all 8 seats.
    fn get_all_seat_placements(&self) -> PyResult<Vec<Vec<u8>>> {
        Ok(self
            .lock_inner()?
            .all_seat_placements()
            .into_iter()
            .map(|row| row.to_vec())
            .collect())
    }

    /// Extracts a `tft_search::SearchRequest` JSON payload for `(env_idx, seat_idx)` directly
    /// from the live environment (returns `None` if seat is dead, board empty, or no opponents).
    #[pyo3(signature = (env_idx, seat_idx=0, include_components=false, seeds_per_opponent=32, max_candidates=64, time_budget_ms=200, base_seed=19001))]
    #[allow(clippy::too_many_arguments)]
    fn extract_search_request_json(
        &self,
        py: Python<'_>,
        env_idx: usize,
        seat_idx: usize,
        include_components: bool,
        seeds_per_opponent: usize,
        max_candidates: usize,
        time_budget_ms: u64,
        base_seed: u64,
    ) -> PyResult<Option<String>> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard
                .extract_search_request_json(
                    env_idx,
                    seat_idx,
                    include_components,
                    seeds_per_opponent,
                    max_candidates,
                    time_budget_ms,
                    base_seed,
                )
                .map_err(map_macro_err)
        })
    }

    /// Rayon-parallel batch extraction of `tft_search::SearchRequest` JSON payloads across
    /// `env_indices` (None or empty = all `0..num_envs`).
    #[pyo3(signature = (env_indices=None, seat_idx=0, include_components=false, seeds_per_opponent=32, max_candidates=64, time_budget_ms=200, base_seed=19001))]
    #[allow(clippy::too_many_arguments)]
    fn extract_search_requests_batch(
        &self,
        py: Python<'_>,
        env_indices: Option<Vec<usize>>,
        seat_idx: usize,
        include_components: bool,
        seeds_per_opponent: usize,
        max_candidates: usize,
        time_budget_ms: u64,
        base_seed: u64,
    ) -> PyResult<Vec<Option<String>>> {
        let indices: Vec<usize> = match env_indices {
            Some(v) if !v.is_empty() => v,
            _ => (0..self.num_envs).collect(),
        };
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard
                .extract_search_requests_batch(
                    &indices,
                    seat_idx,
                    include_components,
                    seeds_per_opponent,
                    max_candidates,
                    time_budget_ms,
                    base_seed,
                )
                .map_err(map_macro_err)
        })
    }

    /// Zero-copy Rayon-parallel encoding of arbitrary `(env_idx, seat_idx)` pairs into caller
    /// writable C-contiguous buffers (`obs_buf`: `K * 75 * 32` f32, `mask_buf`: `K * 2040` u8).
    fn encode_seats_batch_into(
        &self,
        py: Python<'_>,
        env_seat_pairs: Vec<(usize, usize)>,
        obs_buf: &Bound<'_, PyAny>,
        mask_buf: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let k = env_seat_pairs.len();
        if k == 0 {
            return Ok(());
        }
        let obs_elems = k * OBS_FLAT_LEN;
        let mask_elems = k * ACTION_MASK_LEN;
        let obs_guard = WritableBufGuard::acquire(
            py,
            obs_buf,
            "obs_buf",
            obs_elems * std::mem::size_of::<f32>(),
            true,
        )?;
        let mask_guard =
            WritableBufGuard::acquire(py, mask_buf, "mask_buf", mask_elems, false)?;
        check_non_overlapping(&[
            ("obs_buf", obs_guard.byte_range()),
            ("mask_buf", mask_guard.byte_range()),
        ])?;

        let obs_ptr = obs_guard.raw_ptr();
        let mask_ptr = mask_guard.raw_ptr();
        let inner = Arc::clone(&self.inner);

        let res = py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            let obs_raw = obs_ptr.as_ptr();
            let mask_raw = mask_ptr.as_ptr();
            let obs_aligned = (obs_raw as usize) % std::mem::align_of::<f32>() == 0;
            let mask_slice =
                unsafe { std::slice::from_raw_parts_mut(mask_raw as *mut u8, mask_elems) };
            if obs_aligned {
                let obs_slice =
                    unsafe { std::slice::from_raw_parts_mut(obs_raw as *mut f32, obs_elems) };
                guard
                    .encode_seats_batch_into(&env_seat_pairs, obs_slice, mask_slice)
                    .map_err(map_macro_err)?;
            } else {
                let mut obs_tmp = vec![0.0f32; obs_elems];
                guard
                    .encode_seats_batch_into(&env_seat_pairs, &mut obs_tmp, mask_slice)
                    .map_err(map_macro_err)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        obs_tmp.as_ptr() as *const u8,
                        obs_raw as *mut u8,
                        obs_elems * std::mem::size_of::<f32>(),
                    );
                }
            }
            Ok::<(), PyErr>(())
        });
        drop(mask_guard);
        drop(obs_guard);
        res
    }

    /// Rayon-parallel multi-seat stepping for a batch of `(env_idx, seat_idx, a_type, a0, a1)`
    /// actions (without resolving combat). Returns `list[int]` of `0/1` prep-ended flags.
    fn step_seats_batch(
        &self,
        py: Python<'_>,
        env_seat_actions: Vec<(usize, usize, u8, u8, u8)>,
    ) -> PyResult<Vec<u8>> {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard
                .step_seats_batch(&env_seat_actions)
                .map_err(map_macro_err)
        })
    }

    /// Rayon-parallel execution of built-in Rust heuristic v2 / `OpponentProfile` prep turns
    /// ONLY for alive opponent seats in `seat_mask` (e.g. `0xF0` = seats `4..7`, `0xFE` = `1..7`).
    #[pyo3(signature = (env_indices=None, seat_mask=0xFE))]
    fn run_heuristic_seats_batch(
        &self,
        py: Python<'_>,
        env_indices: Option<Vec<usize>>,
        seat_mask: u8,
    ) -> PyResult<()> {
        let indices = env_indices.unwrap_or_default();
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            guard
                .run_heuristic_seats_batch(&indices, seat_mask)
                .map_err(map_macro_err)
        })
    }

    /// Zero-copy Rayon-parallel combat resolution & round advancement across `env_indices`
    /// (None/empty = all rooms), writing updated Seat 0 outputs directly into caller buffers.
    #[pyo3(signature = (obs_buf, mask_buf, reward_buf, done_buf, placement_buf=None, env_indices=None, continue_until_gameover=false))]
    #[allow(clippy::too_many_arguments)]
    fn resolve_rounds_batch_into(
        &self,
        py: Python<'_>,
        obs_buf: &Bound<'_, PyAny>,
        mask_buf: &Bound<'_, PyAny>,
        reward_buf: &Bound<'_, PyAny>,
        done_buf: &Bound<'_, PyAny>,
        placement_buf: Option<&Bound<'_, PyAny>>,
        env_indices: Option<Vec<usize>>,
        continue_until_gameover: bool,
    ) -> PyResult<()> {
        let n = self.num_envs;
        let obs_elems = n * OBS_FLAT_LEN;
        let mask_elems = n * ACTION_MASK_LEN;
        let indices = env_indices.unwrap_or_default();

        let obs_guard = WritableBufGuard::acquire(
            py,
            obs_buf,
            "obs_buf",
            obs_elems * std::mem::size_of::<f32>(),
            true,
        )?;
        let mask_guard =
            WritableBufGuard::acquire(py, mask_buf, "mask_buf", mask_elems, false)?;
        let rew_guard = WritableBufGuard::acquire(
            py,
            reward_buf,
            "reward_buf",
            n * std::mem::size_of::<f32>(),
            true,
        )?;
        let done_guard = WritableBufGuard::acquire(py, done_buf, "done_buf", n, false)?;
        let place_guard = match placement_buf {
            Some(buf) => Some(WritableBufGuard::acquire(
                py,
                buf,
                "placement_buf",
                n,
                false,
            )?),
            None => None,
        };

        let mut ranges = vec![
            ("obs_buf", obs_guard.byte_range()),
            ("mask_buf", mask_guard.byte_range()),
            ("reward_buf", rew_guard.byte_range()),
            ("done_buf", done_guard.byte_range()),
        ];
        if let Some(ref pg) = place_guard {
            ranges.push(("placement_buf", pg.byte_range()));
        }
        check_non_overlapping(&ranges)?;

        let obs_ptr = obs_guard.raw_ptr();
        let mask_ptr = mask_guard.raw_ptr();
        let rew_ptr = rew_guard.raw_ptr();
        let done_ptr = done_guard.raw_ptr();
        let place_ptr = place_guard.as_ref().map(|g| g.raw_ptr());
        let inner = Arc::clone(&self.inner);

        let res = py.allow_threads(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;

            let obs_raw = obs_ptr.as_ptr();
            let mask_raw = mask_ptr.as_ptr();
            let rew_raw = rew_ptr.as_ptr();
            let done_raw = done_ptr.as_ptr();
            let place_raw = place_ptr.map(SendPtr::as_ptr);

            let obs_aligned = (obs_raw as usize) % std::mem::align_of::<f32>() == 0;
            let rew_aligned = (rew_raw as usize) % std::mem::align_of::<f32>() == 0;

            let mask_slice =
                unsafe { std::slice::from_raw_parts_mut(mask_raw as *mut u8, mask_elems) };
            let done_slice = unsafe { std::slice::from_raw_parts_mut(done_raw as *mut u8, n) };

            let mut tmp_place = if place_raw.is_none() {
                vec![0u8; n]
            } else {
                Vec::new()
            };
            let place_slice = match place_raw {
                Some(p) => unsafe { std::slice::from_raw_parts_mut(p as *mut u8, n) },
                None => tmp_place.as_mut_slice(),
            };

            if obs_aligned && rew_aligned {
                let obs_slice =
                    unsafe { std::slice::from_raw_parts_mut(obs_raw as *mut f32, obs_elems) };
                let rew_slice =
                    unsafe { std::slice::from_raw_parts_mut(rew_raw as *mut f32, n) };
                guard
                    .resolve_rounds_batch_into(
                        &indices,
                        continue_until_gameover,
                        obs_slice,
                        mask_slice,
                        rew_slice,
                        done_slice,
                        place_slice,
                    )
                    .map_err(map_macro_err)?;
            } else {
                let mut obs_tmp = vec![0.0f32; obs_elems];
                let mut rew_tmp = vec![0.0f32; n];
                guard
                    .resolve_rounds_batch_into(
                        &indices,
                        continue_until_gameover,
                        &mut obs_tmp,
                        mask_slice,
                        &mut rew_tmp,
                        done_slice,
                        place_slice,
                    )
                    .map_err(map_macro_err)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        obs_tmp.as_ptr() as *const u8,
                        obs_raw as *mut u8,
                        obs_elems * std::mem::size_of::<f32>(),
                    );
                    std::ptr::copy_nonoverlapping(
                        rew_tmp.as_ptr() as *const u8,
                        rew_raw as *mut u8,
                        n * std::mem::size_of::<f32>(),
                    );
                }
            }

            if place_raw.is_none() {
                guard.placement_buf.copy_from_slice(&tmp_place);
            }
            Ok::<(), PyErr>(())
        });

        drop(place_guard);
        drop(done_guard);
        drop(rew_guard);
        drop(mask_guard);
        drop(obs_guard);
        res
    }

    /// Parses a canonical `PublicPlayerView` JSON string and returns `(obs, mask)` where `obs`
    /// is a length-2400 `list[float]` (`[75, 32]` row-major) and `mask` is a length-2040 `list[int]`.
    fn encode_public_view_json(
        &self,
        py: Python<'_>,
        public_view_json: &str,
    ) -> PyResult<(Vec<f32>, Vec<u8>)> {
        let raw = public_view_json.to_owned();
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            let (obs, mask) = guard
                .encode_public_view_json(&raw)
                .map_err(map_macro_err)?;
            Ok((obs.to_vec(), mask.to_vec()))
        })
    }

    /// Parses a canonical `PublicPlayerView` JSON string and returns the exact length-2040 legal
    /// action mask (`list[int]`).
    fn compute_legal_action_mask_json(
        &self,
        py: Python<'_>,
        public_view_json: &str,
    ) -> PyResult<Vec<u8>> {
        let raw = public_view_json.to_owned();
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let guard = inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("VecMacroEnv mutex poisoned"))?;
            let view: PublicPlayerView = serde_json::from_str(&raw)
                .map_err(|e| PyValueError::new_err(format!("invalid PublicPlayerView JSON: {e}")))?;
            let mask = compute_action_mask_from_public_view(guard.vocab(), &view);
            Ok(mask.to_vec())
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "VecMacroEnv(set_id={:?}, patch={:?}, num_envs={})",
            self.set_id, self.patch, self.num_envs
        )
    }
}

fn load_vocab_from_dir(data_dir: &str) -> PyResult<SeasonVocab> {
    let pack = SeasonDataPack::load_from_dir(data_dir).map_err(|e| match e {
        tft_schema::LoadError::Io { .. } => PyIOError::new_err(e.to_string()),
        tft_schema::LoadError::Json { .. } => PyValueError::new_err(e.to_string()),
    })?;
    SeasonVocab::from_pack(&pack).map_err(map_macro_err)
}

/// Returns the locked G2 Contract v1 metadata `dict` for `data_dir` without instantiating rooms.
#[pyfunction]
pub fn macro_env_contract_metadata<'py>(
    py: Python<'py>,
    data_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let dir = data_dir.to_owned();
    let meta = py.allow_threads(move || {
        let vocab = load_vocab_from_dir(&dir)?;
        Ok::<_, PyErr>(vocab.metadata)
    })?;
    contract_metadata_to_pydict(py, &meta)
}

/// Standalone G2 Contract v1 encoder: parses `public_view_json` against `data_dir` and returns
/// `(obs_list_f32_2400, mask_list_u8_2040)`.
#[pyfunction]
pub fn encode_public_view_json(
    py: Python<'_>,
    data_dir: &str,
    public_view_json: &str,
) -> PyResult<(Vec<f32>, Vec<u8>)> {
    let dir = data_dir.to_owned();
    let raw = public_view_json.to_owned();
    py.allow_threads(move || {
        let vocab = load_vocab_from_dir(&dir)?;
        let (obs, mask) = rust_encode_public_view_json(&vocab, &raw).map_err(map_macro_err)?;
        Ok((obs.to_vec(), mask.to_vec()))
    })
}

/// Standalone G2 Contract v1 legal action mask computation from `public_view_json`.
#[pyfunction]
pub fn compute_legal_action_mask_json(
    py: Python<'_>,
    data_dir: &str,
    public_view_json: &str,
) -> PyResult<Vec<u8>> {
    let dir = data_dir.to_owned();
    let raw = public_view_json.to_owned();
    py.allow_threads(move || {
        let vocab = load_vocab_from_dir(&dir)?;
        let view: PublicPlayerView = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("invalid PublicPlayerView JSON: {e}")))?;
        Ok(compute_action_mask_from_public_view(&vocab, &view).to_vec())
    })
}
