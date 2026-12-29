# Pilot comparisons

Of 43 candidates, **14 improve** on their control by more than 5 mN, **22 fall within ±5 mN** and **7 score worse** by more than 5 mN.

Each comparison uses full-vocabulary validation CE at step 1,832 (300,154,880 targets, seed 1337, 128 sequences of 2,048 tokens). ΔCE equals 1,000 × (candidate CE − control CE). Negative values favor the candidate.

## Validation loss by experiment

![Candidate CE by experiment with group medians](pilot_loss.png)

Each dot represents one candidate. Experiments use different controls, hardware and precision. Shared controls and a single seed limit the conclusions we can draw from group averages.

| Experiment | Candidates | Improved | Within ±5 | Worse | Mean ΔCE | Median ΔCE | Min to max ΔCE | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0 | 1 | 1 | +4.89 | +4.89 | +0.57 to +9.21 | 6.87 |
| 1B | 2 | 1 | 1 | 0 | -32.00 | -32.00 | -61.50 to -2.49 | 6.74 |
| 2 | 9 | 6 | 1 | 2 | -13.96 | -13.48 | -54.96 to +7.94 | 25.77 |
| 3 | 4 | 0 | 4 | 0 | -0.29 | -0.26 | -1.13 to +0.51 | 12.07 |
| 4 | 26 | 7 | 15 | 4 | -1.62 | -0.11 | -28.86 to +22.09 | 155.00 |
| **All** | 43 | 14 | 22 | 7 | -5.19 | -0.85 | -61.50 to +22.09 | 206.44 |

All differences are in millinats (mN). [GPU-hours](gpu_hours.csv) count each candidate’s logged training time once, including restarts. The totals exclude the standalone v2 control, smoke tests, pre-fix runs and failed attempts without a final score.

## Change relative to each control

![All candidates ranked by change in validation CE](pilot_deltas.png)

The largest reduction comes from [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) (-61.50 mN against [`v2_control`](../esperimento_1/results/pilot_300m_v2_control/validation.json)). The lowest absolute CE is **3.311819** for [`v8_mhc4_polar_normuon_retry1`](../esperimento_4/results/pilot_300m_v8_mhc4_polar_normuon_retry1/validation.json) (-8.31 mN against [`v7e_mhc4`](../esperimento_4/results/pilot_300m_v7e_mhc4/validation.json)).

## Validation results

The table applies the same ±5 mN band to every comparison, including pilots with a 3 mN selection threshold. Classification uses unrounded values. Perplexity equals exp(CE). Each model name links to its validation file.

| Exp. | Candidate | Control | CE | Control CE | PPL | ΔCE (mN) | GPU-hours | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1B | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | [`v2_control`](../esperimento_1/results/pilot_300m_v2_control/validation.json) | 3.445494 | 3.506998 | 31.36 | -61.50 | 3.27 | Improved |
| 2 | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.390537 | 3.445494 | 29.68 | -54.96 | 2.51 | Improved |
| 4 | [`v7_ple32_dm768_dff3152`](../esperimento_4/results/pilot_300m_v7_ple32_dm768_dff3152/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.361672 | 3.390537 | 28.84 | -28.86 | 4.14 | Improved |
| 4 | [`v7e_mhc4`](../esperimento_4/results/pilot_300m_v7e_mhc4/validation.json) | [`v7c_ple16_dm768_l20`](../esperimento_4/results/pilot_300m_v7c_ple16_dm768_l20/validation.json) | 3.320129 | 3.346738 | 27.66 | -26.61 | 10.61 | Improved |
| 2 | [`v4_lr20x_sym`](../esperimento_2/results/pilot_300m_v4_lr20x_sym/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.421972 | 3.445494 | 30.63 | -23.52 | 3.27 | Improved |
| 2 | [`v4_lr_asym_muon18`](../esperimento_2/results/pilot_300m_v4_lr_asym_muon18/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.428127 | 3.445494 | 30.82 | -17.37 | 3.27 | Improved |
| 2 | [`v4_dff3696`](../esperimento_2/results/pilot_300m_v4_dff3696/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.431357 | 3.445494 | 30.92 | -14.14 | 3.84 | Improved |
| 4 | [`v7_ple32_l22_dff3456`](../esperimento_4/results/pilot_300m_v7_ple32_l22_dff3456/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.376517 | 3.390537 | 29.27 | -14.02 | 3.98 | Improved |
| 2 | [`v4_dff3648`](../esperimento_2/results/pilot_300m_v4_dff3648/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.432016 | 3.445494 | 30.94 | -13.48 | 3.85 | Improved |
| 2 | [`v4_x0_residual`](../esperimento_2/results/pilot_300m_v4_x0_residual/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.432672 | 3.445494 | 30.96 | -12.82 | 3.39 | Improved |
| 4 | [`v7_lr25x`](../esperimento_4/results/pilot_300m_v7_lr25x/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.378852 | 3.390537 | 29.34 | -11.68 | 3.62 | Improved |
| 4 | [`v7_combined`](../esperimento_4/results/pilot_300m_v7_combined/validation.json) | [`v7_ple32_dm768_dff3152`](../esperimento_4/results/pilot_300m_v7_ple32_dm768_dff3152/validation.json) | 3.352985 | 3.361672 | 28.59 | -8.69 | 4.08 | Improved |
| 4 | [`v8_mhc4_polar_normuon_retry1`](../esperimento_4/results/pilot_300m_v8_mhc4_polar_normuon_retry1/validation.json) | [`v7e_mhc4`](../esperimento_4/results/pilot_300m_v7e_mhc4/validation.json) | 3.311819 | 3.320129 | 27.43 | -8.31 | 10.64 | Improved |
| 4 | [`v8_mhc4_no_x0`](../esperimento_4/results/pilot_300m_v8_mhc4_no_x0/validation.json) | [`v7e_mhc4`](../esperimento_4/results/pilot_300m_v7e_mhc4/validation.json) | 3.314870 | 3.320129 | 27.52 | -5.26 | 10.13 | Improved |
| 2 | [`v4_value_residual`](../esperimento_2/results/pilot_300m_v4_value_residual/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.442257 | 3.445494 | 31.26 | -3.24 | 3.38 | Within |
| 4 | [`v7b_ple16_dm768`](../esperimento_4/results/pilot_300m_v7b_ple16_dm768/validation.json) | [`v7_combined`](../esperimento_4/results/pilot_300m_v7_combined/validation.json) | 3.349838 | 3.352985 | 28.50 | -3.15 | 4.23 | Within |
| 4 | [`v7c_ple16_dm768_l20`](../esperimento_4/results/pilot_300m_v7c_ple16_dm768_l20/validation.json) | [`v7b_ple16_dm768`](../esperimento_4/results/pilot_300m_v7b_ple16_dm768/validation.json) | 3.346738 | 3.349838 | 28.41 | -3.10 | 4.52 | Within |
| 4 | [`v10_mhc4_no_x0_polar_normuon`](../esperimento_4/results/pilot_300m_v10_mhc4_no_x0_polar_normuon/validation.json) | [`v8_mhc4_no_x0`](../esperimento_4/results/pilot_300m_v8_mhc4_no_x0/validation.json) | 3.311879 | 3.314870 | 27.44 | -2.99 | 10.13 | Within |
| 4 | [`v7_ple32_dff4560`](../esperimento_4/results/pilot_300m_v7_ple32_dff4560/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.388007 | 3.390537 | 29.61 | -2.53 | 3.90 | Within |
| 1B | [`v3_lr15x_g1_2A`](../esperimento_1b/results/pilot_300m_v3_lr15x_g1_2A/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.443005 | 3.445494 | 31.28 | -2.49 | 3.47 | Within |
| 3 | [`v6_ngram_replace`](../esperimento_3/results/pilot_300m_v6_ngram_replace/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.389402 | 3.390537 | 29.65 | -1.13 | 2.49 | Within |
| 4 | [`v7d_normuon`](../esperimento_4/results/pilot_300m_v7d_normuon/validation.json) | [`v7c_ple16_dm768_l20`](../esperimento_4/results/pilot_300m_v7c_ple16_dm768_l20/validation.json) | 3.345884 | 3.346738 | 28.39 | -0.85 | 4.54 | Within |
| 3 | [`v6_hard_mtp`](../esperimento_3/results/pilot_300m_v6_hard_mtp/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.389798 | 3.390537 | 29.66 | -0.74 | 4.35 | Within |
| 4 | [`v7c_more_global_attn`](../esperimento_4/results/pilot_300m_v7c_more_global_attn/validation.json) | [`v7b_ple16_dm768`](../esperimento_4/results/pilot_300m_v7b_ple16_dm768/validation.json) | 3.349440 | 3.349838 | 28.49 | -0.40 | 4.26 | Within |
| 4 | [`v8_mhc4_ema`](../esperimento_4/results/pilot_300m_v8_mhc4_ema/validation.json) | [`v7e_mhc4`](../esperimento_4/results/pilot_300m_v7e_mhc4/validation.json) | 3.320314 | 3.320129 | 27.67 | +0.18 | 3.30 | Within |
| 3 | [`v6_soft_mtp`](../esperimento_3/results/pilot_300m_v6_soft_mtp/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.390748 | 3.390537 | 29.69 | +0.21 | 2.76 | Within |
| 3 | [`v6_ngram_hybrid`](../esperimento_3/results/pilot_300m_v6_ngram_hybrid/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.391045 | 3.390537 | 29.70 | +0.51 | 2.47 | Within |
| 1 | [`v2_g1_2A_fullmlp`](../esperimento_1/results/pilot_300m_v2_g1_2A_fullmlp/validation.json) | [`v2_control`](../esperimento_1/results/pilot_300m_v2_control/validation.json) | 3.507568 | 3.506998 | 33.37 | +0.57 | 3.52 | Within |
| 4 | [`v7c_adamw_b185_b299`](../esperimento_4/results/pilot_300m_v7c_adamw_b185_b299/validation.json) | [`v7b_ple16_dm768`](../esperimento_4/results/pilot_300m_v7b_ple16_dm768/validation.json) | 3.350857 | 3.349838 | 28.53 | +1.02 | 4.20 | Within |
| 4 | [`v7_swiglu_iso`](../esperimento_4/results/pilot_300m_v7_swiglu_iso/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.391701 | 3.390537 | 29.72 | +1.16 | 3.36 | Within |
| 4 | [`v7_full_softmax`](../esperimento_4/results/pilot_300m_v7_full_softmax/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.392631 | 3.390537 | 29.74 | +2.09 | 4.02 | Within |
| 4 | [`v7_wd005`](../esperimento_4/results/pilot_300m_v7_wd005/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.392681 | 3.390537 | 29.75 | +2.14 | 3.32 | Within |
| 4 | [`v7d_ple16_dm768_l22`](../esperimento_4/results/pilot_300m_v7d_ple16_dm768_l22/validation.json) | [`v7c_ple16_dm768_l20`](../esperimento_4/results/pilot_300m_v7c_ple16_dm768_l20/validation.json) | 3.348898 | 3.346738 | 28.47 | +2.16 | 4.63 | Within |
| 4 | [`v8_mhc4_vembed`](../esperimento_4/results/pilot_300m_v8_mhc4_vembed/validation.json) | [`v7e_mhc4`](../esperimento_4/results/pilot_300m_v7e_mhc4/validation.json) | 3.322662 | 3.320129 | 27.73 | +2.53 | 10.66 | Within |
| 4 | [`v7_decay45pct`](../esperimento_4/results/pilot_300m_v7_decay45pct/validation.json) | [`v5_combined`](../esperimento_2/results/pilot_300m_v5_combined/validation.json) | 3.393755 | 3.390537 | 29.78 | +3.22 | 3.35 | Within |
| 4 | [`v7d_cautious_wd`](../esperimento_4/results/pilot_300m_v7d_cautious_wd/validation.json) | [`v7c_ple16_dm768_l20`](../esperimento_4/results/pilot_300m_v7c_ple16_dm768_l20/validation.json) | 3.350323 | 3.346738 | 28.51 | +3.58 | 4.49 | Within |
| 2 | [`v4_cooldown_sqrt`](../esperimento_2/results/pilot_300m_v4_cooldown_sqrt/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.451458 | 3.445494 | 31.55 | +5.96 | 1.13 | Worse |
| 4 | [`v11_mhc4_no_x0_repeat8to11`](../esperimento_4/results/pilot_300m_v11_mhc4_no_x0_repeat8to11/validation.json) | [`v8_mhc4_no_x0`](../esperimento_4/results/pilot_300m_v8_mhc4_no_x0/validation.json) | 3.322440 | 3.314870 | 27.73 | +7.57 | 11.92 | Worse |
| 2 | [`v4_cooldown_cosine`](../esperimento_2/results/pilot_300m_v4_cooldown_cosine/validation.json) | [`v3_lr15x_control`](../esperimento_1b/results/pilot_300m_v3_lr15x_control/validation.json) | 3.453430 | 3.445494 | 31.61 | +7.94 | 1.13 | Worse |
| 1 | [`v2_g1_2B_isoparam`](../esperimento_1/results/pilot_300m_v2_g1_2B_isoparam/validation.json) | [`v2_control`](../esperimento_1/results/pilot_300m_v2_control/validation.json) | 3.516203 | 3.506998 | 33.66 | +9.21 | 3.35 | Worse |
| 4 | [`v7b_dm896_l16_ple32`](../esperimento_4/results/pilot_300m_v7b_dm896_l16_ple32/validation.json) | [`v7_combined`](../esperimento_4/results/pilot_300m_v7_combined/validation.json) | 3.364637 | 3.352985 | 28.92 | +11.65 | 4.15 | Worse |
| 4 | [`v9_mhc4_static_res_dff2928`](../esperimento_4/results/pilot_300m_v9_mhc4_static_res_dff2928/validation.json) | [`v8_mhc4_no_x0`](../esperimento_4/results/pilot_300m_v8_mhc4_no_x0/validation.json) | 3.329908 | 3.314870 | 27.94 | +15.04 | 9.95 | Worse |
| 4 | [`v9_mhc2_dff3008`](../esperimento_4/results/pilot_300m_v9_mhc2_dff3008/validation.json) | [`v8_mhc4_no_x0`](../esperimento_4/results/pilot_300m_v8_mhc4_no_x0/validation.json) | 3.336956 | 3.314870 | 28.13 | +22.09 | 8.85 | Worse |

## Reproduction

Run from the repository root.

```bash
python3 scripts/pilot_comparisons.py > reports/pilot_comparisons.md
```
