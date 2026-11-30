# ATML PA4: Compression, Efficient Attention, KV Memory and Speculative Decoding

Code for EE-5102/CS-6304 Programming Assignment 4 (released 20 Nov 2026). Task 1 prunes and quantizes
Qwen2.5-1.5B; Task 2 covers exact/tiled/SDPA attention, MQAR with sparse and linear attention, and KV-cache
compression of Qwen2.5-1.5B-Instruct; Task 3 implements exact speculative sampling and distills a Qwen2.5-0.5B-Instruct
draft off-policy and on-policy.

## 1. Environment

Python 3.12, pinned in `requirements.txt` (transformers 4.57.1 and huggingface_hub 0.36.2 are prescribed by the manual;
no separate course environment lock was released). The resolved set is frozen in `requirements.lock.txt`.

```bash
bash scripts/setup_env.sh      # uv venv --python 3.12 + pinned install + lock file
```

Verified platform: Windows 11, NVIDIA RTX 4060 Laptop GPU (8 GB), 16 GB RAM, torch 2.11.0+cu128. This PyTorch build
has **no FlashAttention SDPA backend** (`results/setup/environment.json`); SDPA dispatches to the memory-efficient or
math kernel, and every result file records the backend actually used.

## 2. Course data repository

The fixed data selections come from the course repository `atml-pa4-datasets`, cloned (never committed) under
`external/`, at the commit our results use:

```bash
git -c core.autocrlf=false clone https://github.com/AbDu11aHHH/atml-pa4-datasets.git external/atml-pa4-datasets
git -C external/atml-pa4-datasets checkout 6a0a9ec9da7ef3d313ee3036cfec493886723644
git -C external/atml-pa4-datasets config core.autocrlf false
```

`core.autocrlf=false` matters on Windows: with CRLF conversion every text file fails the repository's own
`SHA256SUMS.json` check. `setup_data.py --public` resolves and records the Hugging Face dataset and model commits in
`external/atml-pa4-datasets/data/local_source_revisions.json`; every model load uses those revisions.

## 3. Running

Everything runs through one resumable pipeline (`configs/pipeline.yaml`, `scripts/pipeline.py`):

```bash
./run_overnight.sh                               # queue everything; runs every step that can run
STOP_AT=07:30 ./run_overnight.sh                 # same, pausing by itself at 07:30
python -m scripts.pipeline pause                 # (2nd terminal) pause after the running step finishes
python -m scripts.pipeline pause --now           # (2nd terminal) pause immediately; Ctrl+C does the same
./run_overnight.sh                               # continue from where it stopped
python -m scripts.pipeline status                # progress table (results/_overnight/STATUS.txt)
python -m scripts.pipeline plan                  # every step, status and time estimate
```

Groups `setup`, `night1` (setup + Task 1 + 2A + 2B) and `night2` (B3 + 2C + Task 3 + final) can be passed as the first
argument to run only part of the queue. Every step is also a plain command (`python -m task1_compression.prune
--method wanda --sparsity 50`, ...); see the `run:` lines of `configs/pipeline.yaml`.

A step counts as done only if it exits 0 **and** all its declared output files exist; it then gets a done marker
`results/_overnight/done/<step>.json` (time, duration, outputs). Rerunning skips done steps, retries a failed step
once, kills a step that hangs past 4x its estimate, passes over steps whose dependencies are unfinished (re-checking
them after every completed step), and keeps the laptop awake while it runs. A step paused immediately is marked
INTERRUPTED and restarts on the next run; inside a step, finished sub-units are skipped (per-suite / per-prompt /
per-run files) and training resumes from recovery checkpoints, so little work is lost. If code for a DONE step changes,
`python -m scripts.pipeline reset <step>` makes it run again.

## 4. Runtime estimates (RTX 4060 Laptop, 8 GB)

From smoke tests on this laptop (Task 1 timings measured on the real model; the rest scaled from reduced-size runs).
Expect +/-30%.

| Phase | Main cost | Est. |
|---|---|---|
| setup | supplied-recipe prefix banks (data and models already prepared) | 0.6 h |
| Task 1 | 18 conditions x (2 PPL suites + 512/2,000 HellaSwag + latency), AWQ searches, sensitivity probes | 2.5 h |
| Task 2A | L up to 8,192, 10 reps, fwd and fwd+bwd | 0.5 h |
| Task 2B | 39 runs x 4,500 updates + controls | 1.5 h |
| Task 2B B3 | dev selection + 3 seeds | 0.3 h |
| Task 2C | 180 prompts x (reference + 5 policies), codec benchmark | 2.0 h |
| Task 3 | sampler tests, baseline, banks, teacher pool, 4 distillation runs, 4 drafts x speculative eval, fixed-64, answer quality | 6.5 h |
| **Total** | | **~14 h** |

## 5. Implementation decisions

Every value in `configs/task*.yaml` cites its manual section or is marked "implementation choice"; the study's own
design choices (sensitivity measures, allocation rules, the B3 intervention and its prediction) are marked
`DESIGN CHOICE` and were fixed before any test-set evaluation.

**Task 1.** Eligible = q/k/v/o/gate/up/down of all 28 blocks (196 matrices, 1.31 B weights); embeddings (tied with the
LM head, counted once), norms and biases stay FP16. Pruning is per output row with exact k zeros per row; P3 matches
the P1/P2 zero count exactly (largest-remainder integer allocation). Quantizer (Q1/Q2/Q3): asymmetric, group 128
along input columns, `s=(max-min)/(2^b-1)` stored FP16, b-bit zero-point `round(-min/s)`, round-half-to-even, no
clipping, little-endian bit packing byte-aligned per tensor; packed bytes = payload + FP16 scales + packed zero-points
+ any serialized AWQ scales + all FP16 non-eligible parameters (verified against real packing in `tests.py`).
AWQ-style Q2 reproduces activation-aware per-channel scales `mean|x|^alpha` with a 21-point alpha grid chosen per
scaling group by calibration output MSE, folded into RMSNorm (q/k/v, gate/up) and up_proj (down); o_proj keeps
serialized FP16 scales because v->o folding is invalid under GQA (v_proj 256 rows vs o_proj 1,536 columns). Not
reproduced: AWQ's module-output objective, weight-clipping search and fused INT4 kernels. P3: block-level OWL outlier
ratio + linear rule, lambda selected on the 32-sequence dev manifest. Q3: block-level dev-NLL sensitivity at
b in {2,3,4,8} + exact knapsack under the Q2 packed-byte budget. All compressed weights are evaluated as dense FP16
(fake-quantized / zero-filled); latency rows are labelled accordingly.

**Task 2.** A: dense reference with all-masked rows -> 0; Python online-softmax tiled forward (autograd backward stores
per-tile intermediates; not an optimized kernel). B: masks are explicit boolean tensors; ELU+1 linear attention is
trained in its exact masked-quadratic form; the forward sweep also times the prefix-sum form. Training streams come
from the supplied generator (`split='train'`), one 144,000-example stream per (K, regime), read in a seed-specific
permutation. Local/dilated runs use the mixed regime (B2 does not name one). B3: gated selective writes to the
linear-attention state, comparator `linear_K16_mixed`, identical state bytes, +0.2% parameters. C: the prompt is split
at `QUESTION_BEGIN`; the question suffix and generated tokens stay FP16 for eviction and hybrid policies (shared
decode-time component); retention is shared across layers and heads (int16 index per selected position); budget =
measured packed bytes of the INT4 channel-K/token-V cache (= M_4(L)); quantized entries are dequantized before SDPA.

**Task 3.** One chat format everywhere (Qwen default template, as in the supplied bank recipe); EOS = `<|im_end|>` or
`<|endoftext|>`. The sampler is one model-agnostic implementation validated on the Markov toy and timed on the real
models (batch 1, no padding). Teacher-rollout pool: one frozen teacher response per scheduled presentation, exactly
covering the 30,000 / 10,000 token quotas, shared by both seeds. Exactly 256 scored tokens per update (responses split
at update boundaries). Constant LR (manual gives none). Standalone answer quality uses greedy decoding.

## 6. Supplied-data audit and deviations

- `scripts/validate_supplied.py` reruns the repository's checksums, asset validation, unit tests and the MQAR
  generator's 9,216 invariant checks (`results/setup/supplied_data_validation.json`). All pass; the only checksum miss
  is `scripts/check_release_STAFF_LEGACY.py`, which upstream deleted without updating `SHA256SUMS.json`.
- `setup_data.py --prefix-banks` passes `generator=` to `model.generate`, which transformers 4.57.1 rejects
  (`ValueError: The following model_kwargs are not used by the model: ['generator']`). We run the supplied function
  unchanged behind a shim that removes the argument and seeds the global torch RNG with the same seed
  (`task3_speculative/prefix_banks.py`). Sampled banks therefore depend on our seeding path and hardware, as the data
  repository's REPRODUCIBILITY note already states for locally generated banks.

## 6b. Fixes made after the first full run (2026-11-26)

Each fix keeps the earlier outputs in a `_superseded_*` folder next to the results it replaces.
- **Task 1 AWQ calibration-error diagnostic.** up_proj carries down_proj's folded 1/s in its rows; the first version
  counted that deliberate rescaling as error. Recomputed by `task1_compression/recompute_calib_error.py`. Quality
  numbers never depended on it.
- **Task 1 Q3 knapsack.** Costs were rounded up to 4 KiB units, which made the uniform allocation infeasible and forced
  one block down a bit width. Now exact (DP unit = gcd of block costs and budget, 384 bytes). Q3 re-run.
- **Task 2C prefill.** Prefill computed logits for every context position (unused); at about 5.2k tokens the peak
  reached 10.15 GB and spilled to shared memory, distorting prefill time and peak memory. Now `logits_to_keep=1`.
  Part C re-run.
- **Task 2C C1 eviction check.** It compared eviction against a forward with a 2D padding mask, which also hides the
  evicted keys from the context rows. Now a 4D mask hides them from the suffix queries only.
- **Task 3 repetition penalty.** Qwen2.5's `generation_config.json` sets `repetition_penalty=1.1`, which
  `model.generate()` applied silently to the supplied-recipe prefix banks, the teacher-rollout pool, on-policy rollouts
  and answer-quality decoding. Every `generate()` call now passes `repetition_penalty=1.0`, so samples follow the
  temperature-1 model distribution. Affected Task 3 steps re-run. Our own speculative sampler never used `generate()`.
- **Task 3 timing.** The laptop GPU's clock state drifted about 3x between runs, so speeds are compared only as
  within-run ratios against adjacent target-only decoding, and the cost-model constants c and v come from one
  interleaved measurement of all drafts (`task3_speculative/cost_model.py`). Target vs exact-speculative bank
  consistency is tested per prompt (`task3_speculative/consistency_check.py`).
- Earlier during the first run: missing `torch.no_grad()` in Task 2C, an empty-token feed in the sampler validation, and
  YAML parsing `off`/`on` as booleans in step names. Fixed before their results were produced.

## 7. Attribution

- `common/utils.py` and the runner design are adapted from the author's own PA3 repository.
- Data preparation, the MQAR generator and the prefix-bank recipe come from the course repository `atml-pa4-datasets`
  (used unchanged, cloned separately).
- HellaSwag preprocessing and acc_norm follow lm-evaluation-harness (EleutherAI, task `hellaswag` v1.0): the
  `preprocess` function is reproduced verbatim in `task1_compression/core.py`.
- AWQ scale formula and grid follow Lin et al. (2024) / the `llm-awq` reference; no code was copied.
- The rotary helpers `apply_rotary_pos_emb` and `repeat_kv` are imported from transformers' Qwen2 implementation.
- Code was written with the assistance of Claude (Anthropic) under the course's coding-assistance policy.
