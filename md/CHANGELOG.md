# Changelog

## v1.8.5 - 2026-12-21

- **Summary:** Fork release **v1.8.5** / package `flash_attn` 2.9.2.post3 - CUTLASS submodule upgrade to **v4.9.0**, the CUDA 13.x CCCL include fix it required, the top-1 P rounding residual fix for head dim 32 / 192 (fp16), and the Triton autotune fix, validated with the full 409-case suite:
  - **CUTLASS submodule upgrade (`v4.9.0`):** `csrc/cutlass` moved from `v4.6.2` (`6c65a175`, 2026-08-05) to `v4.9.0` (`0383f97e`, 2026-12-02). FA2 uses only `cutlass/{cutlass,array,numeric_conversion,numeric_types,layout}.h` and `cute/tensor.hpp` (types and conversions; no CUTLASS GEMM mainloop), and all 96 `.cu` translation units under `csrc/flash_attn/src` compile against the new headers with the fork's nvcc flags.
  - **CCCL include root (`setup.py` / `setup2.py`):** CUTLASS v4.9.0 includes `<cuda/std/cmath>`, but CUDA 13.x ships libcu++ under `<CUDA>/include/cccl` instead of `<CUDA>/include`, so the host compile of `flash_api.cpp` failed with `C1083`. A `_cccl_include_dirs()` helper adds that root only when the directory exists, leaving toolkits that keep the headers at `<CUDA>/include` unchanged.
  - **Windows console code page (`WindowsWhlBuilder_cuda*.bat`):** `cl.exe` prints its `/showIncludes` notes in the console's own code page using the installed MSVC UI language. The builders keep the user's code page when it can render them (already UTF-8 or CP932) and otherwise switch to UTF-8 (65001) for the build, restoring the original page at the end. The wheel rename step also stops with an error when its tag probe fails, instead of producing a `+.blackwell` name that pip rejects as an invalid version.
  - **Top-1 P rounding residual fix (`e41ce958` / `dba7eec1`):** fp16 forward kernels with head dim 32 or 192 keep each row's largest fp16 rounding residual `e = p - fp16(p)`, merge the four per-thread candidates with two fixed `__shfl_xor_sync` steps, and add `e * V[col]` to the output accumulator (no extra tensor-core GEMM); all residual loops use `#pragma unroll 1`. Measured with `cuobjdump -xelf all`: the 288 cubins take 1,622,366,304 B (`e41ce958`) vs 1,498,754,960 B (`dba7eec1`), the difference in the head dim 32 / 192 forward and split-KV kernels. The A-1 annotation of the 409-case suite goes from 2 OVER / 22 (v1.8.5 build; D=32 and D=160 causal) to 0 OVER / 22.
  - **Triton autotune fix (`2aebf2a8`):** forward `num_warps = 4` for all head dimensions (was 4 up to head dim 64 and 8 above); two 64x64 configs (SEQUENCE_PARALLEL False / True) added to the `_bwd_kernel` autotune list as a fallback for GPUs whose shared-memory limit cannot fit the 128-wide configs.
  - **Validation:** full wheel rebuild exit 0 (ninja `[96/96]`, arches 100;120;121), legacy wheel (80;89;90) exit 0, install verified (`flash_attn_2_cuda.cp314-win_amd64.pyd` 1,270,108,672 B), 409-case suite 409 PASS / 0 FAIL (max `rel_Linf` 8.13e-03, min `cosine` 0.99999341), 5-shape latency A/B within round-to-round variance, blackwell wheel 362,897,232 B / legacy wheel 337,152,267 B.
- **Release notes:** [v1.8.5 Release (GitHub)](https://github.com/ussoewwin/flash-attention/releases/tag/v1.8.5) | **Validation guide:** [2.9.2.post3_COMPLETE_TEST_AND_VALIDATION_GUIDE.md](2.9.2.post3_COMPLETE_TEST_AND_VALIDATION_GUIDE.md)

## v1.8.4 - 2026-12-06

- **Summary:** Fork release **v1.8.4** / package **`flash_attn` 2.9.2.post3** - upstream sync merge (`a3a9dfa9` -> `cee70605`, 72 commits, landed 2026-10-29 -> 2026-12-04). This round delivers the largest FA2 improvement set since the fork began tracking upstream:
  - **FA2 GQA decode speedup (#3211):** packed GQA decode (`seqlen_q == 1`, head dim <= 128, <= 64 Q heads per KV head) now runs the split-KV kernel (`kBlockM = 64`) - 4-49% less decode kernel time on A100/H100/B200, outputs bitwise identical; head dim 256, explicit `num_splits`, and non-decode calls keep the standard kernel.
  - **FA2 64-bit offset hardening (#3101, #3169, #3170):** split-KV K/V/accumulator block steps and offsets, `softmax_lse`/`softmax_d` offsets, and attention-probs offsets no longer wrap negative past 2^31 elements (illegal memory access prevention for large-batch / long-sequence runs); empty query blocks now write LSE at the unpadded offset instead of corrupting another head's rows.
  - **FA2 robustness fixes (#3282, #3102, #3092):** zero `seqlen_q`/`seqlen_k` guarded before CUDA kernel launches (output/dq zeroed, no kernel launch); `cache_batch_idx` length validated against `batch_size`; `Is_even_MN` kernels no longer dispatched with `leftpad_k`/`seqused_k` set (keys past each sequence's end no longer enter the softmax).
  - **Fork preservation (verified by diff):** `softmax.h` A-1 rescale threshold + FA4-style max lagging, `utils.h` packed `fma_f32x2`, `flash_fwd_kernel.h` `RescaleThreshold=8.0f` call sites, 24 `split_align` kernels, MSVC `/Zc:preprocessor` + `-D_USE_MATH_DEFINES`, `setup.py` fork arch policy (sm_89, sm_121 via `compute_120f`, Thor exclusion), `WindowsWhlBuilder_cuda*.bat`, and the zero-CI policy are all intact.
  - **Version bump:** package version updated from `2.9.2.post2` to **`2.9.2.post3`** in `flash_attn/__init__.py` and `setup2.py`.
- **Release notes:** [v1.8.4 Release (GitHub)](https://github.com/ussoewwin/flash-attention/releases/tag/v1.8.4)

## v1.8.3 - 2026-10-30

- **Summary:** Fork release **v1.8.3** / package **`flash_attn` 2.9.2.post2** - upstream sync merge (`76d93310` -> `a3a9dfa9`, 16 commits) and PyTorch **2.15.0+cu134** (Python 3.14, CUDA 13.4) MSVC Windows compatibility integration:
  - **PyTorch 2.15.0+cu134 / CUDA 13.4 Build Integration (`setup2.py`):**
    - **C++20 & MSVC `/permissive` Alignment:** Synchronized `setup2.py` with upstream compiler specification: dynamic C++ standard detection (`cxx_standard = "c++20"` for PyTorch >= 2.13) and nvcc host compilation flag `["-Xcompiler", "/permissive"]` to prevent MSVC 2022 strict conformance (`/permissive-`) from rejecting CuTe template instantiations (`C3545` in `cute/stride.hpp`) under C++20 with CUDA 13.x.
    - **Math Constants (`-D_USE_MATH_DEFINES`):** Added `-D_USE_MATH_DEFINES` to Windows nvcc and MSVC compiler flags in `setup2.py`, exposing `M_LOG2E` from `<cmath>` for `softmax.h` and `flash_api.cpp`.
    - **CUDA Architecture PTX Resolution (`add_cuda_gencodes`):** Tracked `supported_archs` accurately to select `newest = max(supported_archs, key=int)` for `arch=compute_{newest},code=compute_{newest}`, eliminating invalid virtual PTX targets (such as `compute_121`).
    - **Windows Wheel Builder Integration:** Verified `WindowsWhlBuilder_cuda_2.bat` / `WindowsWhlBuilder_cuda_3.bat` parse `torch.version.cuda='13.4'` -> `cu134` and `torch.__version__='2.15.0+cu134'` -> `torch2.15.0`, successfully producing validated wheel binaries (e.g., `flash_attn-2.9.2.post2+cu134torch2.15.0cxx11abiTRUE.blackwell-cp314-cp314-win_amd64.whl`).
  - **Upstream Sync Merge (`a3a9dfa9`):**
    - **FA2 Paged KV CUDA Graph Sync Guard (`flash_api.cpp`):** Upstream #2984 eliminated host-device synchronization during CUDA graph capture in paged KV cache (`mha_fwd_kvcache`), ensuring safe graph capture and replay.
    - **CuTe / FA4 SM100 Improvements:** Integrated hd256 backward unification steps 4/7 and 5/7 (#2967, #3058: dQ semaphore overlap release and GQA Q-tile packing), logical CLC tile coordinates (#3034), bound ragged K/V TMA loads with per-CTA descriptor updates (#3071, #3013, #3012), and NaN prevention from unused V cache entries (#2983).
  - **Fork Preservation:** FA2 custom 24 `split_align` kernels (`flash_fwd_split_align_*.cu`), MSVC 2GB linker limit bypass (`bat2` Blackwell `100;120;121` vs `bat3` Legacy `80;89;90`), `sm_89` and `sm_121` gencode mappings, zero-CI policy, and clean test suite (`test_fa2.py` forward & backward pass verified) remain 100% intact.
- **Release notes:** [v1.8.3 Release (GitHub)](https://github.com/ussoewwin/flash-attention/releases/tag/v1.8.3)

## v1.8.2 - 2026-10-07

- **Summary:** Fork release **v1.8.2** / package **`flash_attn` 2.9.2.post2** - upstream sync merge (`ce088ab` -> `76d93310`, 47 commits). The upstream changes are FA4 / CuTe DSL focused (1CTA MLA forward, hd256 forward/backward unification, sparse MLA training precision, SM90 fixes, Windows CUDA 13 / PyTorch 2.13+ build support). **FA2 CUDA kernels (`csrc/flash_attn/`) are byte-identical to v1.8.1 (zero diff); the FA-2-relevant changes are confined to the build system:**
  - **Dynamic C++ standard selection (`setup.py`):** `-std=c++20` for PyTorch >= 2.13 (ATen C++20 requirement), `-std=c++17` otherwise, replacing the fork's hardcoded C++20 flags (`nvcc` / `cl`).
  - **MSVC `/permissive` (upstream #2872):** under C++20 on Windows, `-Xcompiler /permissive` is passed to nvcc host compilation only (never the cl flags) to avoid MSVC 2022 (<19.50) rejecting CuTe templates (C3545 in `cute/stride.hpp`) with CUDA 13.x.
  - **gencode bookkeeping:** `add_cuda_gencodes()` tracks `supported_archs`, raises `RuntimeError` when the installed toolkit supports none of the requested architectures, and embeds forward-compat PTX for the newest *supported* arch.
  - **ROCm path only (no effect on CUDA FA2 wheels):** `FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE` opt-in with `check_system_aiter()` validation, CK backend fixes (`csrc/flash_attn_ck`), and the `third_party/aiter` submodule pointer update.
  - **Fork preservation (verified by diff):** `sm_89` + `sm_121` (via `compute_120f`) gencodes, Thor exclusion (`FORK_THOR_CUDA_ARCHS` filtering), MSVC `/Zc:preprocessor` + `-D_USE_MATH_DEFINES` (M_LOG2E), 24 `split_align` kernels, `WindowsWhlBuilder_cuda*.bat` (`MAX_JOBS=5`), and the zero-CI policy are all intact.
- **Release notes:** [v1.8.2 Release (GitHub)](https://github.com/ussoewwin/flash-attention/releases/tag/v1.8.2)

## v1.8.1 — 2026-09-05

- **Summary:** Fork release **v1.8.1** / package **`flash_attn` 2.9.2.post2** — CUTLASS submodule upgrade to v4.6.2 and package patch bump.
  - **CUTLASS submodule upgrade (`v4.6.2`):** Synchronized `csrc/cutlass` from `v4.3.4` to **`v4.6.2`** (`6c65a17`), aligning the C++ CUTLASS headers with the FA4 CuTe DSL requirement (`nvidia-cutlass-dsl>=4.6.2`). FA2 backward compatibility for numeric primitives (`half_t`, `bfloat16_t`, `Array`) is fully maintained.
  - **Package version bump (`2.9.2.post2`):** Updated package version to `2.9.2.post2` in `flash_attn/__init__.py` and `setup2.py`.
  - **Build environment & repository hygiene:** Cleared legacy compilation artifacts (`build/`) for clean builds, and updated `.gitignore` with comprehensive log and temporary file exclusion rules.
- **Release notes:** [v1.8.1_RELEASE.md](v1.8.1_RELEASE.md) | **Validation guide:** [2.9.2.post2_COMPLETE_TEST_AND_VALIDATION_GUIDE.md](2.9.2.post2_COMPLETE_TEST_AND_VALIDATION_GUIDE.md)

## v1.8 — 2026-09-04

- **Summary:** Fork release **v1.8** — PyTorch **2.14.0+cu132** Windows compatibility verification and upstream sync.
  - **PyTorch 2.14.0 C++ ABI compatibility:** Validated MSVC linking against PyTorch 2.14.0's updated `c10::cuda::c10_cuda_check_implementation` (6-argument signature with `CUDAErrorLogCapture* = nullptr`). Clean-build verification resolves LNK2001/LNK1120 unresolved externals caused by outdated object files.
  - **Upstream sync (`ce088ab`):** Merged official upstream improvements for FA4 / CuTe DSL (SM100 scalar mask-mod compilation speedup `#2819`, CUTLASS DSL `>=4.6.2` floor `#2798`, Quack packed subtraction compatibility `#2787`).
  - **Fork preservation:** FA2 core kernel implementations (`csrc/flash_attn/`), 24 `split_align` kernels, MSVC 2GB-limit bypass (bat2/bat3 SM split), and workflow-removal policy (`tools/ci` suppression) are 100% preserved.
  - **Build scripts:** Adjusted `MAX_JOBS=5` in `WindowsWhlBuilder_cuda_3.bat`.
- **Release notes:** [v1.8_RELEASE.md](v1.8_RELEASE.md)

## v1.7 — 2026-08-12

- **Summary:** Fork release **v1.7** / package **`flash_attn` 2.9.2.post1** — patch on the 2.9.2 `split_align` line. **A-1:** `softmax_rescale_o` uses float template `RescaleThreshold` (call sites `8.0f`, FA4 16-bit default) in place of a bool / `-0.01f` skip; on skip, FA4-style max lagging restores `row_max` to the previous value so running O, `row_sum`, and P share one base (exact output and LSE). **A-2:** `fma_f32x2` packed `fma.rn.f32x2` on sm_100+ drops `volatile` so the compiler may schedule the instruction. Same Blackwell / legacy wheel split as v1.6 (`bat2` `100;120;121`, `bat3` `80;89;90`).
- **Release (GitHub):** https://github.com/ussoewwin/flash-attention/releases/tag/v1.7

## v1.6 — 2026-07-13

- **Summary:** Fork release **v1.6** / package **`flash_attn` 2.9.2** — Official merge of the `split_align` architecture. Extracted the `num_splits == 1` forward pass alignment kernels into 24 independent compilation units (`flash_fwd_split_align_*.cu`) to resolve NVIDIA `ptxas` compiler timeouts and serial compilation crashes. To bypass the Windows MSVC 2GB linker limit (LNK1189) caused by compiling these massive object files, the build scripts were physically split into `bat2` (Blackwell: `100;120;121`) and `bat3` (Ampere/Hopper: `80;89;90`). Dynamic runtime versioning implemented in `__init__.py` to correctly branch between `2.9.1` and `2.9.2`.
- **Release notes:** [v1.6_RELEASE.md](v1.6_RELEASE.md) | **Technical Spec:** [split_align_kernels_explanation.md](split_align_kernels_explanation.md)

## v1.5 — 2026-07-10

- **Summary:** Fork release **v1.5** — Windows build fixes for PyTorch **2.13.0+cu13.2** under MSVC. Resolved the MSVC compiler overload resolution ambiguity (C2666) by introducing exact-match `operator==` and `operator!=` for `c10::ArrayRef<T>` template in namespace `c10`. Upgraded default C++ standard flags to C++20 (`-std=c++20` / `/std:c++20`) in `setup.py` to support C++20 modern syntax features (such as designated initializers and bitfield member initializers) used in PyTorch 2.13.0's headers.
- **Release notes:** [v1.5_RELEASE.md](v1.5_RELEASE.md)

## v1.4 — 2026-05-23

- **Summary:** Fork release **v1.4** / package **`flash_attn` 2.9.1** — patch release on the 2.9.0 feature line (Plan A-1 / A-2). **A-1:** file-scope `kSoftmaxRescaleSkipThreshold` and skip rescale in `softmax_rescale_o` when `scaled_diff > -0.01f`, with `static_assert(!(Is_first && Use_rescale_threshold))`. **A-2:** `scale_apply_exp2` uses packed `fma.rn.f32x2` on sm_100+ via `fma_f32x2` in `utils.h`, `static_assert(N1 % 2 == 0)`, optional `#pragma message` when `UNFUSE_FMA` is set. SASS gate check: `bench/check_sass_gates.py`. Same multi-arch wheel policy as v1.2 (**`80;90;100;120`**). GitHub Release tag and wheel: *to be published*.
- **Release notes:** [FA2 2.9.0 → 2.9.1](FA2_2.9.0_to_2.9.1_RELEASE.md)

## v1.3 — 2026-05-15

- **Summary:** Fork release **v1.3** — Windows FA2 **CUDA 13.2** build (PyTorch **2.12.0+cu132**, CUDA toolkit **13.2**, MSVC `/Zc:preprocessor`, default arch **`80;90;100;120`**, wheel tag **`cu132torch2.12.0`**). Smoke tests under `tests/`.
- **Release (GitHub):** https://github.com/ussoewwin/flash-attention/releases/tag/v1.3

## v1.2 — 2026-05-15

- **Summary:** Fork release **v1.2** / package **`flash_attn` 2.9.0** — FA2 CUDA for **sm_80+** on Windows (PyTorch **2.10+**, CUDA **13+**). Forward backports **A-1** (rescale threshold skip in `softmax_rescale_o`) and **A-2** (packed `fma.rn.f32x2` in `scale_apply_exp2` on sm_100 / sm_120). Also: Triton `flash_attn_triton.py` fix; split-KV launch countermeasure 1 in `flash_fwd_launch_template.h`. Multi-arch wheel build default **`FLASH_ATTN_CUDA_ARCHS=80;90;100;120`** only (Ampere, Hopper, Blackwell datacenter/consumer — **no Thor / sm_101 / sm_110**); see `setup.py` `cuda_archs()` / `add_cuda_gencodes()`.
- **Release (GitHub):** https://github.com/ussoewwin/flash-attention/releases/tag/v1.2

## v1.1 — 2026-05-13

- **Summary:** Fork **v2.8.4** vs **v2.8.3** — upstream v2.9.0-equivalent merge + fork-only fixes (split-KV `num_splits==1` branch removed for `sm_80` ptxas stability; CUTLASS bump).
- **Release (GitHub):** https://github.com/ussoewwin/flash-attention/releases/tag/v1.1

## v1.0 — 2026-05-13

- Fork baseline; later fork releases append under new headings.
- CUDA install path: `setup.py` sets `install_requires` to include `torch>=2.10`.
- ROCm Triton install path: `install_requires` does not list `torch` (users supply PyTorch separately).
