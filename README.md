## Track A Submission Summary (`main`)

This repository contains our **Track A (Quality at equal tokens)** submission for the MiniPLE Challenge: training a language model from random initialization (`seed = 1337`) on the canonical 3B schedule (`2,999,910,400` targets, `18,310` steps, `baselines/3b/data.sha256` verified `6/6 OK`) within the `±10%` parameter band (`≤ 161,145,617` parameters).

### Verified 3B Results (1× RTX 3090, BF16, Frozen `val_l2` `128 × 2048`)

| Model | Key Changes | Parameters | Frozen Val CE ↓ | Δ vs Baseline | PPL ↓ | HellaSwag `acc_norm` | Official 4-Task Macro Avg |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline 3B** *(supplied)* | Stock (`18L, d=640, PLE64, d_ff=3072, LR 1×`) | 146,496,016 | `3.008244` | `—` | `20.25` | `32.60%` | `44.61%` |
| **Hubble ISO** (`v5_iso`) | Iso-param ablation (`LR 2.0×`, `--x0-residual`) | 146,496,052 | `2.978672` | `−0.029572` | `19.66` | `33.89%` | `44.63%` |
| **Hubble** (`v5_combined`) | `LR 2.0×`, `--x0-residual`, `d_ff=3696` | 160,873,012 | `2.956198` | `−0.052046` | `19.22` | `34.39%` | `44.77%` |
| **Webb** (`v8_mhc4_no_x0`) | `20L, d=768, 12/4 heads, PLE16, d_ff=2928, mHC4, LR 2.5×` | 160,795,240 | **`2.890307`** | **`−0.117937`** | **`18.00`** | **`36.27%`** | **`47.11%`** |

*4-Task Macro Avg follows the protocol metrics: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm` (raw 4-task accuracy mean: `42.59% → 42.88% → 43.17% → 45.14%`). All 3B results are single-seed (`seed = 1337`) on the public frozen `val_l2` development holdout.*

### Webb restart and token accounting

Webb reached **2.890307 CE** after 18,310 retained updates. At step 7,563, extreme router logits caused FP32 underflow in the Sinkhorn backward pass. Training stopped on non-finite gradients. We moved Sinkhorn normalization to the log domain (`833bc8e`) and resumed at step 7,500. The [trainer](train.py#L1126) restored model and optimizer state, the data and sampled-softmax cursors, and RNG state. It cleared gradients before the next update. Work after the saved checkpoint was discarded, so those updates did not accumulate twice in the final weights. The numerical fix can change floating-point results. We have no uninterrupted run establishing bitwise equivalence.

The [protocol](docs/PROTOCOL.md#what-counts-as-a-token) counts replay. The recorded 63 repeated batches (163,840 targets each) added **10,321,920 exposures** to the 2,999,910,400 retained targets, bringing Webb to **3,010,232,320 (+0.344%)**. Report and slide curves use retained targets. Webb has the lowest observed CE, but exceeds the strict exposure budget. **Hubble** achieved **2.956198 CE** at exactly 2,999,910,400 exposures without replay, compared with 3.008244 for the supplied baseline. See the [run log](final_3b/results/track_a_3b_v8_mhc4_no_x0/train.log#L813) and [Webb metadata](reports/result_track_a_3b_v8_mhc4_no_x0.json).

The [pilot results](reports/pilot_comparisons.md) show how each of the 43 candidates compares with its control, with plots, summary statistics and links to the validation files.

### Compute across experiments

We estimate **262.57 GPU-hours** across the archived campaign. Pilots, failed attempts and checks account for 219.81 hours. The three final runs account for 42.55 training hours on RTX 3090 GPUs plus approximately 0.22 hours for separate evaluation and plotting. These totals combine different GPU models without speed normalization.

![Training GPU-hours by experiment](reports/gpu_hours.png)

[Run-level ledger](reports/gpu_hours.csv) · [Calculation, assumptions and exclusions](reports/README.md#compute-accounting)

### Key Deliverables & Folder Map

| Folder / File | What's inside |
|---|---|
| [`report/main.pdf`](report/main.pdf) | **Final Track A Report** (CVPR format, 2 pages + references; LaTeX sources in [`report/`](report/main.tex)) |
| [`slides/main.pdf`](slides/main.pdf) | **Submission slides (15 pages, excluding backup slides)** (Beamer PDF; LaTeX sources & plot scripts in [`slides/`](slides/main.tex)) |
| [`final_3b/`](final_3b/README.md) | **Verified 3B Runs & Extended Technical Report ([`REPORT.md`](final_3b/REPORT.md)):** raw logs, `metrics.jsonl`, `validation.json`, `evaluation.json`, plots, and statistical analysis for **Webb**, **Hubble**, and **Hubble ISO** |
| [`reports/`](reports/README.md) | Track A proposal, FP16/Liger & Muon root-cause analyses, and structured 3B `result.json` metadata (`result_track_a_3b_*.json`) |
| [`esperimento_1/`](esperimento_1/README.md) | Experiment 1: Gated Attention $G_1$ vs. Attention Sinks (`300M` pilots, unified report & raw `results/`) |
| [`esperimento_1b/`](esperimento_1b/README.md) | Experiment 1B: `1.5×` peak LR breakthrough on stock control and $G_1$ (`300M` pilots, unified report & raw `results/`) |
| [`esperimento_2/`](esperimento_2/README.md) | Experiment 2: cooldown geometry, `2.0×` peak LR, `x0`/value residuals, FFN width, and `Hubble` (`v5_combined`) (`300M` pilots & raw `results/`) |
| [`esperimento_3/`](esperimento_3/README.md) | Experiment 3: Causal N-Gram PLE and Hard/Soft MTP (`5/5` pilots, negative results & raw `results/`) |
| [`esperimento_4/`](esperimento_4/README.md) | Experiment 4: `PLE → backbone` reallocation (`20L, d=768, PLE16`), `mHC4`, `x0` ablation, `v9–v11` screening (`Webb` selection, full ledger & raw `results/`) |
| [`performance/`](performance/README.md) | Systems optimization reports, including exact Triton `custom_op` `mHC4` kernels (`2.46×` speedup on RTX 3090, `0` graph breaks) |

### Reproducing the Flagship Model (**Webb** / `v8_mhc4_no_x0`)

After preparing and verifying `data/ultrafineweb_3b` per [`docs/SETUP.md`](docs/SETUP.md):

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b --out-dir runs/track_a_3b_v8_mhc4_no_x0 \
  --stage1-tokens 2100000000 --decay-tokens 900000000 --mix-start-tokens 1500000000 --warmup-tokens 10000000 \
  --micro-batch 20 --physical-micro-batch 10 --grad-accum 4 --seq-len 2048 \
  --lr 1.5e-3 --muon-lr 2.0e-3 --cooldown-schedule linear \
  --n-layers 20 --d-model 768 --n-heads 12 --n-kv-heads 4 --d-ff 2928 --ple-dim 16 \
  --mhc-streams 4 --mhc-sinkhorn-iters 20 \
  --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay \
  --ce-chunk-size 4096 --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 500 --seed 1337
```

**Final checkpoint (`final_l3_mix.pt`, 1,441,513,491 bytes, hosted on [Google Drive](https://drive.google.com/drive/folders/1m06gwT1gqubF5dx_jie5XevrNAEyB9fb)):**
- Direct file: [`final_l3_mix.pt`](https://drive.google.com/file/d/1DBOSSbNkJeNo6z1-VhQVAopG7Ujd2DqL/view?usp=sharing)
- SHA256: `946503fc794f31432ea9b3075a980805227fd366b822139de90d5e65e960d0e9`

### Model checkpoints

The **Webb** full training checkpoint (`final_l3_mix.pt`, 1.44 GB) and its checksum are hosted on [Google Drive (`MiniPLE-TrackA-Webb`)](https://drive.google.com/drive/folders/1m06gwT1gqubF5dx_jie5XevrNAEyB9fb). Download it to `runs/track_a_3b_v8_mhc4_no_x0/final_l3_mix.pt` and verify the SHA256 before running the evaluation commands below.

| Model | Checkpoint path | SHA256 |
|---|---|---|
| Hubble (exact budget) | `runs/track_a_3b_v5_combined/final_l3_mix.pt` | [checksum](final_3b/results/track_a_3b_v5_combined/final_l3_mix.sha256) |
| Hubble ISO (exact budget) | `runs/track_a_3b_v5_iso/final_l3_mix.pt` | [checksum](final_3b/results/track_a_3b_v5_iso/final_l3_mix.sha256) |
| Webb (includes replay) | `runs/track_a_3b_v8_mhc4_no_x0/final_l3_mix.pt` | [checksum](final_3b/results/track_a_3b_v8_mhc4_no_x0/final_l3_mix.sha256) |

Run these commands from the repository root for [Hubble](reports/result_track_a_3b_v5_combined.json). Stop if the checksum fails.

```bash
sha256sum -c final_3b/results/track_a_3b_v5_combined/final_l3_mix.sha256
.venv/bin/python scripts/evaluate_loss.py --checkpoint runs/track_a_3b_v5_combined/final_l3_mix.pt --batch-size 20 --dtype bf16
```

To verify, evaluate or generate from Webb:
```bash
sha256sum -c final_3b/results/track_a_3b_v8_mhc4_no_x0/final_l3_mix.sha256
.venv/bin/python scripts/evaluate_loss.py --checkpoint runs/track_a_3b_v8_mhc4_no_x0/final_l3_mix.pt --batch-size 20 --dtype bf16
.venv/bin/python scripts/evaluate.py --checkpoint runs/track_a_3b_v8_mhc4_no_x0/final_l3_mix.pt --data-dir baselines/validation
.venv/bin/python scripts/generate.py --checkpoint runs/track_a_3b_v8_mhc4_no_x0/final_l3_mix.pt --data-dir baselines/validation --prompt "The history of science shows that" --max-new-tokens 64 --temperature 0
```

---

# MiniPLE: small language models, measurable improvements

Build and test an improvement to a **146,496,016-parameter language model** on **one NVIDIA RTX 3090 (24 GB)**. Choose one main track, state a hypothesis, run controlled experiments, and explain what the evidence supports. A well-explained negative result is a valid research outcome.

**3B and 50B refer to training tokens, not model parameters.** Both supplied checkpoints have the same 146.5M-parameter architecture. The default command trains a new model from random initialization for approximately 3B tokens. It does not load either supplied checkpoint.

## Source code and optional checkpoints

Get the source from the public [spindro/miniple-challenge repository](https://github.com/spindro/miniple-challenge) and the optional checkpoints from [release v1.1.0](https://github.com/spindro/miniple-challenge/releases/tag/v1.1.0). The source checkout includes code, documents, assignment and historical results, and the **frozen validation file and tokenizer**. The two full training checkpoints are separate release assets. **Scratch training needs neither checkpoint.** Training data is reconstructed locally and is not distributed.

Start with **source release v1.1.0** and follow [the installation guide](docs/SETUP.md): create the environment, verify the bundled references, prepare the training data, and launch your first experiment. The supplied requirements include the verified data-preparation dependency, `datasets==5.0.1`.

Follow [the download and distribution guide](docs/DISTRIBUTION.md). No GitHub account or invitation is required to download the public assignment. Download only what your experiment uses:

```bash
# Reference evaluation: download only the 3B-token checkpoint.
python3 scripts/download_checkpoints.py --checkpoint 3b
python3 scripts/verify_artifacts.py --checkpoints 3b

# E/F adaptation: use --checkpoint 50b and verify --checkpoints 50b instead.
```

The downloader reads its repository and release tag from `distribution.json` and verifies each checkpoint against the supplied SHA256 manifest before installing it.

## Choose a track

| Track | Main question | Starting point | Primary result |
|---|---|---|---|
| A — Quality at equal tokens | Can you learn a better model from the same token budget? | Random initialization | Lower fixed held-out next-token loss at 2,999,910,400 tokens |
| B — Token efficiency | Can you reach the baseline quality with fewer tokens? | Random initialization | Fewer tokens to validation loss ≤ 3.0082439556717873 |
| C — Training speed | Can you reach that quality sooner on one 3090? | Random initialization | Less elapsed training time to the same target |
| D — Data mixtures | Can better data selection or ordering improve learning? | Random initialization | A declared A, B, or C objective, with the model recipe controlled |
| E — Instruction tuning | Can you turn the 50B base model into a useful instruction follower? | Supplied 50B checkpoint | Held-out instruction-following quality and retained base capabilities |
| F — Italian | Can you produce a useful Italian model? | 50B checkpoint for adaptation, or a separately reported 3B scratch run | Italian quality, token efficiency, and English retention |

Architecture, optimizer, and systems ideas include MoEs, n-gram features, learning-rate or optimizer changes, training-speedrun techniques, and multi-token prediction. These are options, not a required checklist. See [the complete track briefs](docs/TRACKS.md).

## Start here

1. Read [setup and commands](docs/SETUP.md), then inspect [the baseline](docs/BASELINE.md).
2. Read [comparison rules](docs/PROTOCOL.md) before choosing your metric.
3. Study [how the code works](docs/CODE_GUIDE.md) and the [reading guide](docs/READING.md).
4. Fill in [your experiment proposal](templates/PROPOSAL.md) and make one small, testable change.
5. Submit the [report](templates/REPORT.md), raw results, code, and model artifacts described in [deliverables](docs/DELIVERABLES.md).

Agents working in this folder should read [AGENTS.md](AGENTS.md). Course staff should read [INSTRUCTOR.md](docs/INSTRUCTOR.md).

The [classroom presentation](presentation/README.md) includes an editable PowerPoint with speaker notes and a PDF copy.

## First commands

On the allocated Linux machine, clone the assignment and prepare the environment and data:

```bash
git clone --branch v1.1.0 https://github.com/spindro/miniple-challenge.git
cd miniple-challenge
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

After preparation and parity checks, make and record your experimental change before launching your candidate on an allocated GPU. Reproducing the unchanged baseline is optional when the supplied control meets your track's parity conditions:

```bash
GPU_ID=0 OUT_DIR=runs/my_candidate_3b bash scripts/train.sh
```

Preparation uses CPU, network, and disk. For A/B, you may use the supplied assignment baseline as the unchanged control without retraining it after all four full training-stream SHA256s match its canonical data manifest. Keep the frozen tokenizer/validation, source order, mixture, token accounting and seed 1337 fixed, and disclose software and numerical differences. Otherwise run an unchanged control on your corpus. For C, use the supplied timing only when the documented hardware, software, cache state, timer boundaries and comparison endpoint match; otherwise run a matched reference. The supplied complete-run endpoint is not a verified earliest saved time-to-target. For D, the supplied default-data run may be the control arm when other conditions match; otherwise run a control that isolates the intentional data change. See [the baseline](docs/BASELINE.md) and [setup](docs/SETUP.md).

## Supplied reference results

| Reference | Parameters | Predicted training tokens | Fixed L2 validation CE ↓ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| Assignment 3B | 146,496,016 | 2,999,910,400 | 3.008244 | 20.251806 |
| 50B | 146,496,016 | 49,999,872,000 | 2.799718 | 16.440013 |

![Assignment 3B training and validation curves](baselines/3b/losses.png)

The training plot includes sampled-softmax objectives with different candidate counts. Their losses are diagnostic curves; **the common comparison metric is full-vocabulary next-token cross-entropy on the frozen validation set**. Auxiliary MTP or MoE losses must be reported separately.

## Folder contents

```text
AGENTS.md                 Instructions for coding agents
docs/                     Track briefs, protocol, setup, background, readings
templates/                Proposal, report, and machine-readable result template
model.py, train.py, ...   Editable training implementation
scripts/                  Install, train, check, evaluate, generate
distribution.json         Repository and release used by the checkpoint downloader
tests/                    Small CPU checks for the added loss evaluator
data/ultrafineweb_3b/      Created locally by prepare_data.py; not distributed
baselines/3b/             Assignment control, canonical data hashes, optional checkpoint
baselines/historical_3b_20261022/  Archived original 3B evidence
baselines/50b/            Original results/provenance; optional downloaded checkpoint
baselines/validation/     Frozen validation set and tokenizer, included in Git
runs/                     Your experiments; create a fresh directory for each run
```

The default size band is **131,846,415–161,145,617 total parameters** (±10%). Every stored expert and learned lookup entry counts. See the protocol for tied weights, auxiliary heads, and adaptation tracks. Dates, team size, and the available GPU-hour budget are supplied by the instructor; no deadline or allocation is implied by these files.

The supplied A/B control need not be retrained when the documented parity conditions hold. The classroom slides retain historical reference figures; this README and the protocol define the current target.
