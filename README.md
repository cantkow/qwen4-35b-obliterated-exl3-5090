# Qwen4-35B-A3B-OBLITERATED EXL3 4bpw + DFlash2 on one 32 GB RTX 5090

Serve [BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw)
(**EXL3 4.00 bpw `mul1`** quantization of [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED))
with the external block-8 speculative drafter [Blackfrost-AI/Cyber-Frost-35B-DFlash2](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2)
on a **single 32 GB NVIDIA GeForce RTX 5090 (`sm_120`)** using TensorFold's native CUDA engine.

- **Speed (single stream, EXL3 4bpw + DFlash2 block-8):** **383.3 tok/s** aggregate on the 10-question logic gate
  thinking-off (peaking at **543.6 tok/s** on `code-trace` and **525.6 tok/s** on `state-tracking`) and
  **382.9 tok/s** thinking-on (peaking at **568.5 tok/s** on `state-tracking` and **502.2 tok/s** on `modular-crt`),
  **395.3 tok/s** on structured JSON (`2.58×` undrafted), **317.2 tok/s** on code (`2.07×`), **234.6 tok/s** on
  vision (`6/6`), and **153.2 tok/s** undrafted (**96.4%** of Blackwell hardware NVFP4 decode speed) — with **100%
  bit-for-bit greedy parity** against undrafted decode.
- **Hybrid lossless backbone + EXL3 routed experts:** all **30,720 routed expert matrices** (40 layers × 256 experts × 3)
  are Hessian-calibrated (`250 × 2048`) to **4.00 bpw EXL3 (`mul1`)** (`15.3 GiB`, layer SQNR 42–61 dB), while all
  **1,227 backbone/attention/GDN/HC/shared-expert/head/vision tensors** remain verbatim lossless **BF16/F32** (`6.1 GiB`),
  and the 128-shard **FP8 PLE n-gram table** (`19.4 GiB`) stays mapped in host RAM (`0 GiB` GPU VRAM).
- **Full 262K Context + Vision + DFlash2 (default):** ships with **`--vision` enabled** (27-layer BF16 Qwen-VL vision
  tower, up to 4 images per request — **PNG, JPEG, and WebP**, `6/6` built-in vision check) AND the full **262,144-token
  (256K)** window simultaneously in **32 GB VRAM** (`23.27 GiB` model — `1.60 GiB` lighter than NVFP4 — `6.01 GiB/stream`,
  `25.0 / 32.6 GiB` idle VRAM).
- **Engine:** the [`qwen4-35b-5090-exl3`](https://github.com/BobClawblaw/TensorFold/tree/qwen4-35b-5090-exl3) branch
  of [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold), pinned at
  [`882bee830`](https://github.com/BobClawblaw/TensorFold/commit/882bee830e9e7cf222259b10f6ccb50fa60733b0) (based on
  `qwen4-35b-5090-dflash2@b43ba144b` / upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) `df7412d48`).
- **Live Telemetry:** [Run `20261206-230532-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-5090/20261206-230532-logic/) | [10-Question Logic Gate (Before/After + CoT)](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/)
- **API:** OpenAI-compatible (`/v1/chat/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) on port
  `30000`, model `Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw`.

## Requirements

- **GPU:** NVIDIA GeForce **RTX 5090** (32 GiB VRAM, Blackwell `sm_120`; also works on RTX PRO 6000 Blackwell `sm_120`
  or DGX Spark GB10 `sm_121` by setting `sm = 121`).
- **Host RAM:** **32+ GiB RAM** recommended (64–128 GiB ideal so the ~19.4 GiB FP8 PLE n-gram table stays hot in the
  Linux page cache).
- **Disk:** ~45 GB free for the converted EXL3 4bpw checkpoint (~41 GiB) + `Blackfrost-AI/Cyber-Frost-35B-DFlash2`
  (790 MB) plus the Zig/CUDA build cache (plus ~112 GB temporarily if converting from the BF16 source).
- **Toolchain:** [Zig 0.17.0](https://ziglang.org/download/), CUDA Toolkit 13.x (`nvcc` 13.0–13.3 tested), `cmake` +
  C/C++ compiler (for building pinned `libjpeg-turbo 3.1.4.1` and `libwebp 1.6.0` vision codecs), Python 3.11+ (stdlib
  only for `cuda/`), and `ExLlamaV3 >= 1.7.0` + `torch` + `safetensors` if running `convert/quantize_exl3.py`.

## Quick start

```sh
cp local.example.toml local.toml          # optional: override zig/nvcc/host/port or point at a local model_dir
python3 -m cuda validate                  # validate config and print the exact serve command
python3 -m cuda up                        # downloads pinned EXL3 4bpw + DFlash2 + tokenizer, builds TensorFold, serves
```

Other commands:

| Command | What it does |
|---|---|
| `python3 -m cuda validate` | checks `recipe.toml` + `local.toml` + env overrides without touching disk or network |
| `python3 -m cuda download` | downloads pinned `BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw`, `Cyber-Frost-35B-DFlash2`, and Qwen4 `tokenizer-compat/` |
| `python3 -m cuda build` | creates a detached worktree at `882bee830` under `tf_cache`, runs `zig build native -Dsm=120`, and builds pinned `libjpeg-turbo 3.1.4.1` + `libwebp 1.6.0` into `../lib` |
| `python3 -m cuda up` | checks free VRAM via `nvidia-smi`, ensures weights & binary, starts the server and waits for `/v1/models` |
| `python3 -m cuda status` | prints pid, GPU memory usage, and `/v1/models` health |
| `python3 -m cuda logs [-n 40]` | tails the server log |
| `python3 -m cuda chat "PROMPT"` | sends a greedy completion to the running server and prints token speed |
| `python3 -m cuda down` | stops the server `up` started |
| `python3 -m cuda command` | prints the exact `tensorfold-native serve` command and environment |
| `python3 -m cuda systemd` | writes a systemd service unit under `tf_cache` (does not install or enable it) |

## Reproducing the EXL3 4bpw Quantization from Scratch (Optional)

Pre-quantized weights are pinned directly in `recipe.toml` at
[`BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw@d7e1f60ea9a9`](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw).
To reproduce the conversion locally from `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`:

```sh
python3 convert/quantize_exl3.py \
  --bf16-dir /path/to/OBLITERATUS--Qwen4-35B-A3B-OBLITERATED \
  --tokenizer-compat /path/to/Qwen--Qwen4-35B-A3B/tokenizer-compat \
  --exllamav3-dir /path/to/exllamav3 \
  --work-dir /path/to/work \
  --out-dir /path/to/qwen4-35b-obliterated-exl3-4bpw
```

On a single RTX 5090, full 250×2048 Hessian calibration of all 40 layers takes ~50 minutes (~63 s/layer) and produces
the ~41 GiB checkpoint (`model-00001..00003-of-00003.safetensors` + `backbone-bf16.safetensors` +
`ple-fp8-01..05.safetensors` + Qwen4 `tokenizer.json`).

## What the `qwen4-35b-5090-exl3` TensorFold branch adds

On top of `qwen4-35b-5090-dflash2@b43ba144b` (Qwen4-35B-A3B Flash Next CUDA geometry + external block-8 DFlash2),
[`882bee830`](https://github.com/BobClawblaw/TensorFold/commit/882bee830e9e7cf222259b10f6ccb50fa60733b0) adds native
CUDA EXL3 routed-expert support to the `flashnext` family:

- **Streaming EXL3 routed-expert loader (`zig/src/families/flashnext/cuda_exl3.zig`):** reads `mul1`, `mcg`, and
  `3inst` `.trellis` tensors (1..8 bits, half-bit steps for `mul1`) into zero-waste 16 MiB device slabs and uploads
  `.suh`/`.svh` (or packed `.su`/`.sv`) scales and pointer tables via exact allocations (`23.27 GiB` total model
  with `--vision` + DFlash2 — leaving `6.4 GiB` for a full `262,144`-token stream on 32 GB VRAM), with rank
  partitioning (`--tp 1`/`--tp 2`) and accurate device-memory estimation.
- **Native CUDA grouped EXL3 dispatch (`cuda_moe_native.zig`):** dispatches routed experts through TensorFold's shared
  `cuda.exl3_experts.Experts.runWith` kernel with fused gate/up SwiGLU + down input rotation, `tile=16` on decode
  (`verify+draw` `6.12 ms` at 1 row → `7.64 ms` at 8 rows on RTX 5090), `tile=32` wide `mul1` kernel on prefill
  (`n >= 32`), concurrent shared-expert execution on the side stream, and pre-allocated scratch in `Batch.Scratch` so
  all decode/verify CUDA graphs capture cleanly with zero runtime allocations.
- **Config & capability admission (`cuda_config.zig`, `cuda_lanes.zig`):** admits `quant_method: "exl3"` checkpoints,
  accepts transformers' `"indexed_attention"` spelling alongside `"full_attention"` in `layer_types`, and registers
  `"exl3"` under `qwen4_exp` capabilities.

## Measured results (`recipe-harness` default logic gate)

Measured on **1× NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, `sm_120`, driver `615.71.09`) + 123 GiB RAM + AMD Ryzen 9 9950X3D**,
Linux x86_64, Zig `0.17.0`, CUDA `13.3` (`nvcc 13.3.73`), serving `BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw@d7e1f60ea9a9`
+ `Blackfrost-AI/Cyber-Frost-35B-DFlash2@964e316ea4fd` on TensorFold `qwen4-35b-5090-exl3@882bee830`,
default `262,144` context + `--vision` + `TF_FLASHNEXT_CHUNK=512` + `--prompt-cache-gib 0` (`23.27 GiB` model, `6.01 GiB/stream`,
`25.0 / 32.6 GiB` idle VRAM):

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/) | [Run `20261206-230532-logic` Dossier](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-5090/20261206-230532-logic/)

- **Thinking Off** (`max_tokens=4,096`): **9/10 (90.0%)** | **383.3 tok/s** | 5,130 completion tokens | 13.4s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **382.9 tok/s** | 6,086 completion tokens | 8,848 reasoning chars | 15.9s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 314.7 tok/s, 1.61s, 506 tok) | **PASS** (`3`, 291.1 tok/s, 3.52s, 1,024 tok, 3,080c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 312.0 tok/s, 1.27s, 395 tok) | **PASS** (`C`, 316.3 tok/s, 1.65s, 521 tok, 680c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 365.5 tok/s, 1.28s, 469 tok) | **PASS** (`Bob`, 374.7 tok/s, 1.92s, 721 tok, 1,317c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 376.1 tok/s, 0.94s, 355 tok) | **PASS** (`Delta`, 397.6 tok/s, 1.16s, 462 tok, 474c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 486.0 tok/s, 1.07s, 520 tok) | **PASS** (`25`, 442.9 tok/s, 0.77s, 341 tok, 115c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 525.6 tok/s, 0.76s, 400 tok) | **PASS** (`23`, 568.5 tok/s, 1.07s, 606 tok, 462c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 543.6 tok/s, 0.68s, 368 tok) | **PASS** (`68`, 484.1 tok/s, 1.45s, 700 tok, 478c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`9`, 312.0 tok/s, 3.31s, 1,032 tok) | **PASS** (`21`, 336.6 tok/s, 2.35s, 792 tok, 1,373c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 435.1 tok/s, 1.78s, 775 tok) | **PASS** (`58`, 502.2 tok/s, 1.39s, 698 tok, 379c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 451.2 tok/s, 0.69s, 310 tok) | **PASS** (`100`, 358.2 tok/s, 0.62s, 221 tok, 490c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-5090/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **296.7 tok/s** vs Undrafted **153.2 tok/s** (**1.94x** speedup) | Greedy parity **4/4** exact | Engine **3.13 tok/round**, 31% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 199.7 | 153.2 | **1.30x** | 0.02s | **EXACT** (`cda459721a17`) |
| `code` | 317.2 | 153.4 | **2.07x** | 0.02s | **EXACT** (`775fa317937e`) |
| `structured` | 395.3 | 153.2 | **2.58x** | 0.03s | **EXACT** (`55e127210b2e`) |
| `list` | 274.5 | 153.2 | **1.79x** | 0.03s | **EXACT** (`69d5aa22f28e`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **234.6 tok/s** | 332 completion tokens | 1.4s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 71.4 tok/s, 0.28s, 20 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 118.4 tok/s, 0.08s, 9 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 246.3 tok/s, 0.13s, 33 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 278.3 tok/s, 0.21s, 59 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 316.6 tok/s, 0.26s, 82 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 284.1 tok/s, 0.45s, 129 tok) |

### checks

| Check | Result |
|---|---|
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

### Head-to-head: EXL3 4bpw vs NVFP4 (same RTX 5090, `TensorFold` `9e4055339`, `--no-drafts`, `TF_FLASHNEXT_CHUNK=512`)

| Metric | EXL3 4bpw (`mul1`) | ModelOpt NVFP4 | Relative |
|---|---:|---:|---:|
| Resident VRAM (64K text-only) | 24.5 GiB | 23.8 GiB | +0.7 GiB |
| Decode (512 tok, greedy, `--no-drafts`) | **151.9 tok/s** | 157.5 tok/s | **96.4%** |
| Prefill ~2.4K tok (2,374 tok) | **7,009 tok/s** | 8,926 tok/s | 78.5% |
| Prefill ~4.9K tok (4,909 tok) | **8,227 tok/s** | 9,091 tok/s | 90.5% |
| Prefill ~9.8K tok (9,784 tok) | **8,250 tok/s** | 9,161 tok/s | **90.1%** |

## Settings

All keys live in [recipe.toml](recipe.toml) and can be overridden in `local.toml` or via upper-case environment variables
(e.g. `PORT=8888 DRAFTER=none VISION=false CONTEXT=196608 python3 -m cuda up`).

| Key | Default | Meaning |
|---|---|---|
| `model_dir` | `""` | Optional pre-staged local EXL3 4bpw checkpoint directory (empty downloads pinned HF snapshot automatically) |
| `drafter` | `"radixark"` | `"radixark"` (default `RadixArk/Qwen4-35B-A3B-Dflash2`, alias `"dflash2"`), `"blackfrost"` (cyber-specialized `Blackfrost-AI/Cyber-Frost-35B-DFlash2`, alias `"cyber"`), or `"none"` (`--no-drafts`) |
| `drafter_repo` | `""` | Optional explicit Hugging Face repo override for the external DFlash2 drafter (empty uses the selected preset) |
| `drafter_revision` | `""` | Optional explicit 40-char commit SHA override when `drafter_repo` is set |
| `vision` | `true` | Load the 27-layer BF16 Qwen-VL vision tower (`--vision`, ~1.53 GiB VRAM, up to 4 images/request) |
| `context` | `262144` | Context window in tokens (`1` to `262144`; full `262144` fits 32 GB RTX 5090 with `--vision` + DFlash2) |
| `parallel` | `1` | Concurrent request streams |
| `profile` | `"chat"` | `"chat"` (DFlash2 speculative drafts) or `"reference"` (`--no-drafts`) |
| `chunk` | `512` | `TF_FLASHNEXT_CHUNK` / `TF_FLASHNEXT_CHUNK_SOLO` prefill pass width |
| `thinking` | `false` | Default thinking mode (`--no-thinking`; per-request `enable_thinking: true` still works) |
| `prompt_cache_gib` | `0.0` | Prompt cache budget (`0` maximizes KV headroom on 32 GB VRAM) |
