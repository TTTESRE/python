# TODO — `opencl_ocl` master roadmap (Intel-first, multi-backend ready) ## There must be no Nvidia cuda stuff specilization (but the cuda opencl must work genericly)

> **Priority order:** Intel iGPU/Arc OpenCL correctness & speed → portable CI (PoCL) → ATen CPU fallback.  
> **Targets:** UHD 600 · UHD 770 · Iris Xe · Core Ultra (Xe-LPG) · Arc (Xe-HPG / Xe2) · Codespaces PoCL (CI).  
> **Control:** explicit `configure` / `load_preset` / env — **no hidden auto-switching**.  
> **Ops:** batches of 10 toward full Torch coverage (`opencl | composite | aten-fallback`).

---

## Phase 0 — Codespaces / headless CI (PoCL)

- [ ] **Devcontainer** `.devcontainer/devcontainer.json`
  - [ ] `postCreateCommand`: `ocl-icd-opencl-dev`, `opencl-headers`, `clinfo`, `pocl-opencl-icd`
- [ ] **Dual-mode build** (`setup.py` / `setup_ocl.py` / pyproject)
  - [ ] OpenCL-only build: `CppExtension` (via CMake/pybind11) + `-lOpenCL`
  - [ ] `aligned_alloc_64()` — `posix_memalign` / `_aligned_malloc`
- [ ] **Portable kernels**
  - [ ] Guard `intel_reqd_sub_group_size`, `intel_sub_group_block_read4/write4` with `#ifdef cl_intel_subgroups` (PoCL + Intel both compile)
- [ ] **Gate:** `pip install -e .` in Codespaces; `list_devices()` sees PoCL; tests run with `aten_fallback_flops=0`

---

## Phase 1 — Critical bugs (blocking all backends)

- [ ] **`dBias` uninitialized in `std_kernel_dispatch`**
  - [ ] `sgemm_no_bias` **or** `has_bias` flag; bwd never reads garbage
- [ ] **Param cache (`g_param_cache`)**
  - [ ] Not pointer-only keys — storage + `version_counter` **or** persistent param object
  - [ ] Weights/bias only; never activations/grads
- [ ] **Scratch pool (`g_buf_cache`)**
  - [ ] Power-of-two multimap/buckets; same-size `dX`/`dY`/`dG` no thrash
  - [ ] `set_cache_limits`; hard MB cap + `clReleaseMemObject`
- [ ] **Gate:** RSS stable 1000+ updates; `param_entries == O(#weights)`; bwd `allclose` vs ATen atol 1e-5

---

## Phase 2 — `BackendConfig` API + resident device tensors

### 2.1 Unified config (Intel fields first-class)
- [ ] `backend`: `"opencl"` | `"aten_cpu"`
- [ ] `device_index`, `preset`, `precision` (`fp32` | `fp16` | `fp16_accum_fp32` | `bf16`)
- [ ] `aten_fallback_flops` (`M*N*K`; `0` = always try accelerator)
- [ ] **Intel / OpenCL:** `ocl_device_type`, `ocl_memory_mode` (`zero_copy`|`svm`|`vram`), `ocl_subgroup_size`, `ocl_tile_m/n/k`, `ocl_workgroup_1d`, `ocl_gemm_backend` (`custom`|`clblast`|`onednn`), `ocl_enable_dp4a`, `ocl_enable_binary_cache`, `ocl_enable_64bit_buffers`, `cache_dir`
- [ ] API: `list_devices()` · `configure(**kwargs)` · `load_preset(name)` · `get_config()`
- [ ] Env: `ACCEL_BACKEND` `ACCEL_PRESET` `ACCEL_PRECISION` `ACCEL_DEVICE` (+ `OCL_*` aliases)
- [ ] `ensure_init()` validates; clear errors on unsupported combo

### 2.2 Presets (Intel prioritized)
- [ ] `codespaces_pocl` — opencl, zero_copy, sg=8, fallback_flops=0  
- [ ] `uhd600` — opencl, zero_copy, sg=16, tile 64×32×16, wg=64, fallback=65536  
- [ ] `uhd770` — opencl, zero_copy, sg=16, tile 128×64×16, wg=256, fallback=16384  
- [ ] `arc` — opencl, vram, sg=16, tile 128×128×16, wg=256, fallback=4096, 64b buffers  

### 2.3 Resident `DeviceTensor` + async
- [ ] Holds `cl_mem` (OpenCL), shape, strides, dtype, version
- [ ] Hot ops accept/return device tensors; `.from_cpu()` / `.to_cpu()` only at edges
- [ ] OpenCL: no `clFinish` in hot path; non-blocking + events  
- [ ] **Gate:** multi-layer fwd/bwd with zero intermediate host copies; transfer ≪ compute

---

## Phase 3 — Intel memory & kernels (primary performance work)

### 3.1 Dual-path memory (`backend == opencl`)
- [ ] Detect unified host memory + SVM caps  
- [ ] **zero_copy (UHD/Iris):** 64B-aligned host + `CL_MEM_USE_HOST_PTR` + map/unmap  
- [ ] **svm:** `clSVMAlloc`/`Free` shared with ATen CPU fallback  
- [ ] **vram (Arc):** device-only buffers + pinned staging pool  

### 3.2 EU / Xe kernel stack (Intel-first)
- [ ] Coalesced mapping (`global_id(0)` along contiguous dim)
- [ ] Compile-time `-DTILE_M/N/K` `-DSUBGROUP_SIZE`; `intel_reqd_sub_group_size` when extension present
- [ ] Register block 4×4/8×8; `float4`/`half8` loads; SLM pad `TILE+1`
- [ ] `intel_sub_group_block_read4/write4`; `sub_group_reduce_add/max` for bias/sum/softmax/layernorm
- [ ] Query local mem; 2–4 WGs resident per subslice
- [ ] Device `grad_bias` reduction — no host `go.sum(0)`
- [ ] Fused `linear_relu_backward` (epilogue mask)
- [ ] `ocl_gemm_backend`: **custom** (fused) | **clblast** | **onednn** (XMX on Arc)
- [ ] Optional DP4A if `ocl_enable_dp4a` + `cl_intel_packed_4x8`

### 3.3 Gate
- [ ] GEMM + MLP benches vs ATen for **uhd600 / uhd770 / arc**  
- [ ] Publish win/lose size thresholds per preset  

---

## Phase 4 — Precision & binary cache

- [ ] `fp16_accum_fp32` preferred mixed path (Intel); pure `fp16` / `bf16` where supported  
- [ ] Reject unsupported precision in `configure`  
- [ ] IGC/OpenCL flags: `-cl-mad-enable -cl-no-signed-zeros -cl-fast-relaxed-math`  
  - [ ] + `-cl-intel-greater-than-4GB-buffer-required` when enabled  
- [ ] Config-keyed disk cache:  
  `cache_dir/<device>_<driver>_<preset>_<precision>_<tile>_sg<N>.bin`  
  → `clCreateProgramWithBinary`  
- [ ] **Gate:** cold start with cache ≪ cold JIT; fp16 tolerances documented  

---

## Phase 5 — Telemetry & verification (always on)

- [ ] Parity: `allclose` vs CPU ATen (fp32 1e-5; fp16 ~1e-2 or documented)  
- [ ] Profile: `CL_QUEUE_PROFILING_ENABLE` — kernel vs transfer  
- [ ] Dispatch counters (exclusive): `ok | fallback_flops | fallback_aten | unavailable | error`  
- [ ] E2E fwd+bwd step vs stock PyTorch CPU  
- [ ] Preset matrix gate: codespaces_pocl + uhd600 + uhd770 + arc  
- [ ] Optional Intel: VTune / IGC shader dump while tuning spills  

---

## Phase 6 — Torch ops in batches of 10

**Per batch:** implement → parity → bench → autograd if needed → `OPS.md`.

| Batch | Focus |
|------|--------|
| 01 | linear/mm/bmm/addmm/matmul · bias · linear+relu/gelu/tanh · bwd entry |
| 02 | GEMM bwd · sum/mean/var/prod · amax/amin · argmax/argmin · norm · softmax |
| 03–04 | activation fwd / bwd (10 modern acts) |
| 05–06 | unary math · binary elementwise |
| 07–08 | compare/mask · shape/memory |
| 09–10 | index/gather/scatter/embedding · cat/split/repeat |
| 11–12 | norms± · log_softmax/losses |
| 13–14 | pooling · conv± |
| 15–16 | upsample/pad · attention pieces |
| 17–18 | sort/topk · heavy linalg (mostly fallback) |
| 19–20 | optim steps · RNG/dropout |
| 21 | dtype/device/DeviceTensor/sync/registry |
| 22 | Full `aten::` / `torch.*` scan — every op classified; gaps → 23+ |

**Suggested sequence:**  
Phase 1 → Batch 01–02 → Phase 2–3 **Intel** paths → Phase 4–5 → Batches 03+ → Phase 0 CI green in parallel → Batch 22.

---

## Acceptance

- [ ] Phase 1: correct, non-leaking OpenCL core  
- [ ] Intel presets (`uhd600`/`uhd770`/`arc`) explicit, validatable, measurable vs ATen  
- [ ] zero_copy/svm/vram behave as selected; no silent mode switch  
- [ ] PoCL CI install + tests without a physical GPU  
- [ ] Batches 01–06 dense core; Batch 22 = full op classification in `OPS.md`  

## Notes

- **Intel is the default success criterion**; PoCL is the portability layer  
- Tiny shapes stay on ATen via `aten_fallback_flops`  
- “Every Torch op” = classification + implement dense fp32/fp16 surface; sparse/quant/nested stay fallback until scoped  
- No hidden autotune that overrides user `configure` — tune offline, load as explicit preset/custom tiles  

##      PHASE OF THE OPS

**Per batch:** implement → parity → bench → autograd if needed → `OPS.md`.

| Batch | Focus (10 ops each) |
|------|----------------------|
| 01 | linear/mm/bmm/addmm/matmul + bias + linear_relu/gelu/tanh fused + bwd entry |
| 02 | mm/bmm bwd · sum/mean/var/prod · amax/amin · argmax/argmin · norm · softmax |
| 03 | act fwd: relu gelu silu tanh sigmoid leaky_relu elu softplus hardtanh mish |
| 04 | same 10 act bwd |
| 05 | unary math: neg abs exp log sqrt square recip trig erf round/floor |
| 06 | binary: add sub mul div pow min/max atan2 hypot lerp addcmul/addcdiv |
| 07 | compare/logic/where/masked_fill/clamp/nan_to_num/isfinite… |
| 08 | copy fill contiguous clone transpose permute expand reshape flatten |
| 09 | index_select gather scatter scatter_add index_* embedding nonzero |
| 10 | cat stack split chunk repeat tile … |
| 11 | layer_norm± rms_norm± batch_norm± instance/group_norm normalize |
| 12 | log_softmax± nll cross_entropy mse l1 bce kl … |
| 13 | max/avg pool2d± adaptive · 1d variants |
| 14 | im2col conv1d/2d transpose bwd_input/weight depthwise fused bias |
| 15 | upsample pad fold/unfold pixel_shuffle … |
| 16 | SDPA pieces bmm scores causal rope attention bwd cumsum |
| 17 | cumsum/cumprod sort topk argsort … |
| 18 | dot/ger/addr · heavy linalg mostly aten-fallback |
| 19 | sgd adam adamw clip_grad_* fused wd |
| 20 | RNG uniform/normal dropout± bernoulli init composites |
| 21 | dtype/device OpenCLTensor sync device props autograd registry |
| 22 | Full aten/`torch.*` scan — **no unknown ops**; gaps → batch 23+ |


(Note make this this sync with the phase 6)
