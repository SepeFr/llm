# Reports & Structured Result Metadata (Track A)

This folder contains the initial Track A experiment proposal, technical root-cause analyses of bugs encountered during development, and the machine-readable `templates/result.json` metadata files for all three verified `3B`-token runs.

For the final 2-page CVPR submission report see [`report/main.pdf`](../report/main.pdf); for the extended `3B` technical report see [`final_3b/REPORT.md`](../final_3b/REPORT.md).

## Verified 3B Result Metadata (`templates/result.json`)

| File | Model | Frozen Val CE ↓ | Parameters |
|---|---|---:|---:|
| [`result_track_a_3b_v8_mhc4_no_x0.json`](result_track_a_3b_v8_mhc4_no_x0.json) | **Webb** (`v8_mhc4_no_x0`, flagship) | **`2.890307`** | `160,795,240` |
| [`result_track_a_3b_v5_combined.json`](result_track_a_3b_v5_combined.json) | **Hubble** (`v5_combined`) | `2.956198` | `160,873,012` |
| [`result_track_a_3b_v5_iso.json`](result_track_a_3b_v5_iso.json) | **Hubble ISO** (`v5_iso`, iso-param ablation) | `2.978672` | `146,496,052` |

## Compute accounting

The [ledger](gpu_hours.csv) covers 57 archived training logs across Experiments 1–4 (including 1B) and the three final runs. Rebuild it and the [figure](gpu_hours.png) from the repository root with `python3 scripts/compute_ledger.py`.

| Scope | GPU-hours | Basis |
|---|---:|---|
| Logged training segments | 258.20 | Sum of start-to-last-event intervals from [load_run](../scripts/analyze_runs.py), including failed and partial attempts |
| Training after correcting one incomplete log | 260.19 | 217.64 development + 42.55 final |
| Separate final evaluation and plots | ~0.22 | [Final report §6](../final_3b/REPORT.md#compute-ledger), estimated |
| **Campaign including evaluation** | **~260.41** | Sum of the previous two rows |

The archived [G1 pilot](../esperimento_1/results/pilot_300m_v2_g1_2A_fullmlp/metrics.jsonl) ends at step 840. We replace its partial 1.504 hours with the 3.489 hours in the [original ledger](PROPOSAL_TRACK_A.md#L212). Each restart counts as a separate active segment, excluding downtime. A completion event indicates that the trainer finished, even if the run diverged. We count shared controls once, including Hubble in Experiment 2. Totals exclude supplied baselines, preparation, unlogged work after the last event, and standalone profiling or tests outside the archived logs. GPU-hours measure time across devices of different speeds.

## Reading the result files

- `training.all_attempts_gpu_hours` is the same campaign estimate in each file. Count it once. `this_run_gpu_hours` covers the named training run including any replay.
- `active_per_token` counts the full tied vocabulary projection once and one PLE row per input token. Subtract `(vocab_size - 1) × n_layers × ple_dim` from the unique total. The Track A parameter cap uses the **total**, including every PLE row.
- `nonpadding_token_exposures` and the mixture include replay. Webb repeated 63 batches before the L3 mixture started, so the extra exposures all belong to stage-1 L2. The 74 evaluation positions per model use retained targets, as in the logs. The CE threshold and the exposure limit are separate checks.
- Time to target ends at the first logged validation below the threshold. Active time sums trainer segments, while wall time includes interruptions. Process-to-target time uses the first launch line in each pipeline log (second resolution) and includes any downtime. These are retrospective timings, not matched Track C measurements. Complete training duration is recorded separately.

## Proposal & Technical Root-Cause Reports

| File | Scope |
|---|---|
| [`PROPOSAL_TRACK_A.md`](PROPOSAL_TRACK_A.md) | Track A experimental proposal (following `templates/PROPOSAL.md`) |
| [`FINDINGS_FP16_LIGER_AND_TURING_FIXES.md`](FINDINGS_FP16_LIGER_AND_TURING_FIXES.md) | Root-cause analysis & fix for silent FP16 gradient underflow in `LigerFusedLinearCrossEntropyLoss(reduction="mean")` |
| [`experiment_02_failure.md`](experiment_02_failure.md) | Root-cause analysis & fix for the pre-launch `torch.compile` Dynamo specialization limit in `muon.py` |
