# Extend Kernel Width to 5 and 8 (fp16/bf16) Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Extend `causal_conv1d` CUDA kernels to support kernel widths 5 and 8 for fp16/bf16 data types.

**Architecture:** The existing kernels use compile-time template parameter `kWidth` dispatched at runtime via if-else chains. For fp16/bf16, `kNElts=8`, so the existing `static_assert(kWidth <= kNElts)` already permits widths up to 8. We only need to: (1) add width 5 and 8 to the 6 runtime dispatch sites, (2) relax the 3 C++ TORCH_CHECK bounds, and (3) extend tests. No kernel algorithm changes needed — the convolution loops are already `kWidth`-generic via `#pragma unroll`.

**Tech Stack:** CUDA C++, PyTorch C++ extensions, pytest

**Key Constraint:** `kNElts = kNBytes == 4 ? 4 : 8`, meaning widths 5-8 only work for fp16/bf16 (2-byte types). For fp32, max width remains 4. The TORCH_CHECK must enforce this conditional limit.

---

### Task 1: Create feature branch

**Step 1: Create and checkout branch**

```bash
cd /home/pengzhiliang/causal-conv1d
git checkout -b feature/extend-kernel-width-5-8
```

**Step 2: Commit** — no commit yet, just branch creation.

---

### Task 2: Update C++ binding width checks

**Files:**
- Modify: `csrc/causal_conv1d.cpp:182, 289, 496`

**Step 1: Change all 3 TORCH_CHECK statements**

Change each occurrence of:
```cpp
TORCH_CHECK(width >= 2 && width <= 4, "causal_conv1d only supports width between 2 and 4");
```
to:
```cpp
TORCH_CHECK(width >= 2 && width <= 8, "causal_conv1d only supports width between 2 and 8");
```

There are exactly 3 occurrences at lines 182, 289, and 496.

**Step 2: Commit**

```bash
git add csrc/causal_conv1d.cpp
git commit -m "feat: relax width check from [2,4] to [2,8] in C++ bindings"
```

---

### Task 3: Add width 5 and 8 to forward kernel dispatch

**Files:**
- Modify: `csrc/causal_conv1d_fwd.cu:164-172` (regular fwd)
- Modify: `csrc/causal_conv1d_fwd.cu:375-384` (channellast fwd)

**Step 1: Add width 5 and 8 to `causal_conv1d_fwd_cuda` (line 164-172)**

Replace the if-else chain:
```cpp
template<typename input_t, typename weight_t>
void causal_conv1d_fwd_cuda(ConvParamsBase &params, cudaStream_t stream) {
    if (params.width == 2) {
        causal_conv1d_fwd_launch<128, 2, input_t, weight_t>(params, stream);
    } else if (params.width == 3) {
        causal_conv1d_fwd_launch<128, 3, input_t, weight_t>(params, stream);
    } else if (params.width == 4) {
        causal_conv1d_fwd_launch<128, 4, input_t, weight_t>(params, stream);
    }
}
```
with:
```cpp
template<typename input_t, typename weight_t>
void causal_conv1d_fwd_cuda(ConvParamsBase &params, cudaStream_t stream) {
    if (params.width == 2) {
        causal_conv1d_fwd_launch<128, 2, input_t, weight_t>(params, stream);
    } else if (params.width == 3) {
        causal_conv1d_fwd_launch<128, 3, input_t, weight_t>(params, stream);
    } else if (params.width == 4) {
        causal_conv1d_fwd_launch<128, 4, input_t, weight_t>(params, stream);
    } else if (params.width == 5) {
        causal_conv1d_fwd_launch<128, 5, input_t, weight_t>(params, stream);
    } else if (params.width == 8) {
        causal_conv1d_fwd_launch<128, 8, input_t, weight_t>(params, stream);
    }
}
```

**Step 2: Add width 5 and 8 to `causal_conv1d_channellast_fwd_cuda` (line 375-384)**

Same pattern — add two `else if` branches for width 5 and 8 calling `causal_conv1d_channellast_fwd_launch`.

**Step 3: Commit**

```bash
git add csrc/causal_conv1d_fwd.cu
git commit -m "feat: add width 5 and 8 dispatch to forward kernels"
```

---

### Task 4: Add width 5 and 8 to backward kernel dispatch

**Files:**
- Modify: `csrc/causal_conv1d_bwd.cu:287-296` (regular bwd)
- Modify: `csrc/causal_conv1d_bwd.cu:626-635` (channellast bwd)

**Step 1: Add width 5 and 8 to `causal_conv1d_bwd_cuda` (line 287-296)**

Same pattern as Task 3 — add `else if` for width 5 and 8 calling `causal_conv1d_bwd_launch<128, 5, ...>` and `<128, 8, ...>`.

**Step 2: Add width 5 and 8 to `causal_conv1d_channellast_bwd_cuda` (line 626-635)**

Same pattern — add two `else if` branches calling `causal_conv1d_channellast_bwd_launch`.

**Step 3: Commit**

```bash
git add csrc/causal_conv1d_bwd.cu
git commit -m "feat: add width 5 and 8 dispatch to backward kernels"
```

---

### Task 5: Add width 5 and 8 to update kernel dispatch

**Files:**
- Modify: `csrc/causal_conv1d_update.cu:127-136`

**Step 1: Add width 5 and 8 to `causal_conv1d_update_cuda` (line 127-136)**

Add `else if` for width 5 and 8 calling `causal_conv1d_update_launch<64, 5, ...>` and `<64, 8, ...>`.

**Step 2: Commit**

```bash
git add csrc/causal_conv1d_update.cu
git commit -m "feat: add width 5 and 8 dispatch to update kernel"
```

---

### Task 6: Build the package in the speech container

**Step 1: Build**

```bash
docker exec speech bash -c "cd /home/pengzhiliang/causal-conv1d && pip install -e . --no-build-isolation 2>&1"
```

This will compile all the CUDA templates. This is the critical step — if any `static_assert` fails for width 5 or 8 with fp16/bf16, it will surface here.

**Step 2: Verify import**

```bash
docker exec speech python -c "from causal_conv1d import causal_conv1d_fn; print('OK')"
```

**Step 3: If build fails** — analyze the compiler errors (likely `static_assert` violations) and fix.

---

### Task 7: Run existing tests to verify no regressions

**Step 1: Run original test suite (widths 2,3,4)**

```bash
docker exec speech python -m pytest /home/pengzhiliang/causal-conv1d/tests/test_causal_conv1d.py -v --tb=short 2>&1
```

All existing tests must pass. If any fail, stop and debug before proceeding.

---

### Task 8: Extend tests for width 5 and 8

**Files:**
- Modify: `tests/test_causal_conv1d.py`

**Step 1: Update ALL `@pytest.mark.parametrize("width", ...)` decorators**

Find every line that says:
```python
@pytest.mark.parametrize("width", [2, 3, 4])
```
and change to:
```python
@pytest.mark.parametrize("width", [2, 3, 4, 5, 8])
```

This affects the following test functions:
- `test_causal_conv1d` (line 62)
- `test_causal_conv1d_update` (line 150)
- `test_causal_conv1d_update_with_batch_gather` (line 195)
- `test_causal_conv1d_update_with_padding` (line 246)
- `test_causal_conv1d_race_condition` (line 407, currently uses `[4]`, change to `[4, 5, 8]`)
- `test_causal_conv1d_varlen` (line 407)
- `test_causal_conv1d_varlen_padding` (line 480)

**Step 2: Filter itype to only fp16/bf16 for width > 4**

For `test_causal_conv1d`, add an early skip at the top of the test body:
```python
if width > 4 and itype == torch.float32:
    pytest.skip("width > 4 only supported for fp16/bf16")
```

Add similar skips to ALL test functions that parametrize both `width` and `itype`.

**Step 3: Commit**

```bash
git add tests/test_causal_conv1d.py
git commit -m "test: extend test parametrization to include width 5 and 8"
```

---

### Task 9: Run full test suite with new widths

**Step 1: Run tests specifically for width 5**

```bash
docker exec speech python -m pytest /home/pengzhiliang/causal-conv1d/tests/test_causal_conv1d.py -v --tb=short -k "width5 or width-5" 2>&1
```

If that doesn't match, use:
```bash
docker exec speech python -m pytest /home/pengzhiliang/causal-conv1d/tests/test_causal_conv1d.py -v --tb=long 2>&1
```

**Step 2: Analyze failures** — if any tests fail, investigate:
- Numerical accuracy: check if tolerances need adjustment for larger widths
- Correctness: compare against `causal_conv1d_ref` which uses `F.conv1d` (works for any width)
- CUDA errors: likely a kernel issue requiring code inspection

**Step 3: Run the full suite to confirm everything passes**

---

### Task 10: Run benchmark for new widths

**Step 1: Run the benchmark script with width 5 and 8**

```bash
docker exec speech python /home/pengzhiliang/causal-conv1d/tests/bench_vs_pytorch.py \
  --batch 1 4 16 --dim 768 2048 4096 --seqlen 512 2048 8192 \
  --width 5 --dtype bf16 --activation silu 2>&1

docker exec speech python /home/pengzhiliang/causal-conv1d/tests/bench_vs_pytorch.py \
  --batch 1 4 16 --dim 768 2048 4096 --seqlen 512 2048 8192 \
  --width 8 --dtype bf16 --activation silu 2>&1
```

Note: The benchmark script's `--width` arg uses `choices=[2,3,4]` — update it to `choices=[2,3,4,5,8]` first.

**Step 2: Commit benchmark update**

```bash
git add tests/bench_vs_pytorch.py
git commit -m "feat: add width 5 and 8 to benchmark script"
```

---

### Task 11: Update README and version

**Files:**
- Modify: `README.md`

**Step 1: Update supported kernel sizes in README**

Change:
```markdown
- Kernel size 2, 3, 4.
```
to:
```markdown
- Kernel size 2, 3, 4, 5, 8 (kernel size 5 and 8 require fp16 or bf16).
```

**Step 2: Final commit**

```bash
git add README.md
git commit -m "docs: update README for width 5 and 8 support"
```

---

## Summary of All Files Modified

| File | Changes |
|------|---------|
| `csrc/causal_conv1d.cpp` | 3× TORCH_CHECK: `<= 4` → `<= 8` |
| `csrc/causal_conv1d_fwd.cu` | 2× dispatch: add width 5, 8 branches |
| `csrc/causal_conv1d_bwd.cu` | 2× dispatch: add width 5, 8 branches |
| `csrc/causal_conv1d_update.cu` | 1× dispatch: add width 5, 8 branches |
| `tests/test_causal_conv1d.py` | 7× parametrize: `[2,3,4]` → `[2,3,4,5,8]` + fp32 skip |
| `tests/bench_vs_pytorch.py` | 1× choices: add 5, 8 |
| `README.md` | Update supported kernel sizes |

## Risk Analysis

- **No kernel algorithm changes** — loops use `kWidth` generically, so width 5/8 "just work"
- **`static_assert(kWidth <= kNElts)`** — kNElts=8 for fp16/bf16, so width ≤ 8 passes ✓
- **`static_assert(kLPerThread >= kWidth - 1)`** in channellast bwd — kLPerThread=32 (min), so 32 ≥ 7 passes ✓
- **Compilation time increase** — each new width instantiates ~18 template combinations (9 type pairs × 2 layouts). Expect ~30-60s more compile time.
- **fp32 + width > 4** — will hit `static_assert(kWidth <= kNElts)` at compile time. Must NOT be instantiated for fp32. The runtime TORCH_CHECK prevents this, and the if-else dispatch ensures only the called widths are compiled. However, since templates are instantiated for ALL type combinations (including fp32), we need to guard the dispatch to avoid compiling width 5/8 for fp32.

### Critical: fp32 Guard

The explicit template instantiation at bottom of each .cu file instantiates `<float, float>` etc. For the dispatch function, when `input_t=float`, `kNElts=4`, and `kWidth=5` or `8` would fail `static_assert`. The if-else dispatch inside `causal_conv1d_fwd_cuda<float, float>` would try to compile `causal_conv1d_fwd_launch<128, 5, float, float>` even if never reached at runtime.

**Solution:** Use `if constexpr` or SFINAE to avoid instantiating width 5/8 for fp32. Simplest approach: wrap the width > 4 branches with a `sizeof(input_t) < 4` check:

```cpp
if (params.width == 2) {
    causal_conv1d_fwd_launch<128, 2, input_t, weight_t>(params, stream);
} else if (params.width == 3) {
    causal_conv1d_fwd_launch<128, 3, input_t, weight_t>(params, stream);
} else if (params.width == 4) {
    causal_conv1d_fwd_launch<128, 4, input_t, weight_t>(params, stream);
} else if constexpr (sizeof(input_t) <= 2) {
    if (params.width == 5) {
        causal_conv1d_fwd_launch<128, 5, input_t, weight_t>(params, stream);
    } else if (params.width == 8) {
        causal_conv1d_fwd_launch<128, 8, input_t, weight_t>(params, stream);
    }
}
```

This `if constexpr` prevents the compiler from instantiating width 5/8 templates when `input_t` is float (4 bytes). This pattern must be applied to ALL 5 dispatch sites (fwd, channellast_fwd, bwd, channellast_bwd, update).
