# Reports & Structured Result Metadata (Track A)

This folder contains the initial Track A experiment proposal, technical root-cause analyses of bugs encountered during development, and the machine-readable `templates/result.json` metadata files for all three verified `3B`-token runs.

For the final 2-page CVPR submission report see [`report/main.pdf`](../report/main.pdf); for the extended `3B` technical report see [`final_3b/REPORT.md`](../final_3b/REPORT.md).

## Verified 3B Result Metadata (`templates/result.json`)

| File | Model | Frozen Val CE ↓ | Parameters |
|---|---|---:|---:|
| [`result_track_a_3b_v8_mhc4_no_x0.json`](result_track_a_3b_v8_mhc4_no_x0.json) | **Webb** (`v8_mhc4_no_x0`, flagship) | **`2.890307`** | `160,795,240` |
| [`result_track_a_3b_v5_combined.json`](result_track_a_3b_v5_combined.json) | **Hubble** (`v5_combined`) | `2.956198` | `160,873,012` |
| [`result_track_a_3b_v5_iso.json`](result_track_a_3b_v5_iso.json) | **Hubble ISO** (`v5_iso`, iso-param ablation) | `2.978672` | `146,496,052` |

## Proposal & Technical Root-Cause Reports

| File | Scope |
|---|---|
| [`PROPOSAL_TRACK_A.md`](PROPOSAL_TRACK_A.md) | Track A experimental proposal (following `templates/PROPOSAL.md`) |
| [`FINDINGS_FP16_LIGER_AND_TURING_FIXES.md`](FINDINGS_FP16_LIGER_AND_TURING_FIXES.md) | Root-cause analysis & fix for silent FP16 gradient underflow in `LigerFusedLinearCrossEntropyLoss(reduction="mean")` |
| [`experiment_02_failure.md`](experiment_02_failure.md) | Root-cause analysis & fix for the pre-launch `torch.compile` Dynamo specialization limit in `muon.py` |
