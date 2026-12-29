# Esperimento 4 — Ledger dei piloti (300M)

| Run | Ultimo step | CE finale | Parametri | Ore log | Segmenti | Step ripetuti¹ | GiB alloc./ris. |
|---|---:|---:|---:|---:|---:|---:|---:|
| [v10_mhc4_no_x0_polar_normuon](pilot_300m_v10_mhc4_no_x0_polar_normuon/metrics.jsonl) | 1832 | 3.311879 | 160795240 | 10.128 | 1 | 0 | 6.17 / 6.35 |
| [v11_mhc4_no_x0_repeat8to11](pilot_300m_v11_mhc4_no_x0_repeat8to11/metrics.jsonl) | 1832 | 3.322440 | 160795240 | 11.922 | 1 | 0 | 7.03 / 7.19 |
| [v7_combined](pilot_300m_v7_combined/metrics.jsonl) | 1832 | 3.352985 | 160871484 | 4.081 | 1 | 0 | 7.22 / 7.34 |
| [v7_decay45pct](pilot_300m_v7_decay45pct/metrics.jsonl) | 1832 | 3.393755 | 160873012 | 3.350 | 1 | 0 | 7.01 / 7.07 |
| [v7_full_softmax](pilot_300m_v7_full_softmax/metrics.jsonl) | 1832 | 3.392631 | 160873012 | 4.019 | 1 | 0 | 6.58 / 6.63 |
| [v7_lr25x](pilot_300m_v7_lr25x/metrics.jsonl) | 1832 | 3.378852 | 160873012 | 3.623 | 2 | 150 | 7.01 / 7.09 |
| [v7_ple32_dff4560](pilot_300m_v7_ple32_dff4560/metrics.jsonl) | 1832 | 3.388007 | 160798708 | 3.904 | 1 | 0 | 6.94 / 7.01 |
| [v7_ple32_dm768_dff3152](pilot_300m_v7_ple32_dm768_dff3152/metrics.jsonl) | 1832 | 3.361672 | 160871484 | 4.144 | 2 | 30 | 7.33 / 7.40 |
| [v7_ple32_l22_dff3456](pilot_300m_v7_ple32_l22_dff3456/metrics.jsonl) | 1832 | 3.376517 | 160782492 | 3.982 | 2 | 30 | 7.28 / 7.34 |
| [v7_swiglu_iso](pilot_300m_v7_swiglu_iso/metrics.jsonl) | 1832 | 3.391701 | 160873012 | 3.360 | 1 | 0 | 7.01 / 7.07 |
| [v7_wd005](pilot_300m_v7_wd005/metrics.jsonl) | 1832 | 3.392681 | 160873012 | 3.321 | 1 | 0 | 7.01 / 7.07 |
| [v7b_dm896_l16_ple32](pilot_300m_v7b_dm896_l16_ple32/metrics.jsonl) | 1832 | 3.364637 | 160872960 | 4.147 | 1 | 0 | 6.95 / 7.06 |
| [v7b_ple16_dm768](pilot_300m_v7b_ple16_dm768/metrics.jsonl) | 1832 | 3.349838 | 160944924 | 4.229 | 1 | 0 | 7.33 / 7.43 |
| [v7c_adamw_b185_b299](pilot_300m_v7c_adamw_b185_b299/metrics.jsonl) | 1832 | 3.350857 | 160944924 | 4.198 | 1 | 0 | 7.33 / 7.43 |
| [v7c_more_global_attn](pilot_300m_v7c_more_global_attn/metrics.jsonl) | 1832 | 3.349440 | 160944924 | 4.264 | 1 | 0 | 7.27 / 7.38 |
| [v7c_ple16_dm768_l20](pilot_300m_v7c_ple16_dm768_l20/metrics.jsonl) | 1832 | 3.346738 | 160794200 | 4.524 | 2 | 40 | 7.39 / 7.44 |
| [v7d_cautious_wd](pilot_300m_v7d_cautious_wd/metrics.jsonl) | 1832 | 3.350323 | 160794200 | 4.487 | 2 | 40 | 7.39 / 7.44 |
| [v7d_normuon](pilot_300m_v7d_normuon/metrics.jsonl) | 1832 | 3.345884 | 160794200 | 4.541 | 5 | 51 | 7.39 / 7.44 |
| [v7d_ple16_dm768_l22](pilot_300m_v7d_ple16_dm768_l22/metrics.jsonl) | 1832 | 3.348898 | 160840084 | 4.630 | 1 | 0 | 7.38 / 7.44 |
| [v7e_mhc4](pilot_300m_v7e_mhc4/metrics.jsonl) | 1832 | 3.320129 | 160795280 | 10.610 | 1 | 0 | 6.56 / 6.71 |
| [v8_mhc4_ema](pilot_300m_v8_mhc4_ema/metrics.jsonl) | 1832 | 3.320314 | 160795280 | 3.301 | 1 | 0 | 6.56 / 6.70 |
| [v8_mhc4_no_x0](pilot_300m_v8_mhc4_no_x0/metrics.jsonl) | 1832 | 3.314870 | 160795240 | 10.131 | 1 | 0 | 6.17 / 6.33 |
| [v8_mhc4_polar_normuon](pilot_300m_v8_mhc4_polar_normuon/metrics.jsonl) | 1 | — | 160795280 | 0.018 | 1 | 0 | 5.57 / 5.63 |
| [v8_mhc4_polar_normuon_retry1](pilot_300m_v8_mhc4_polar_normuon_retry1/metrics.jsonl) | 1832 | 3.311819 | 160795280 | 10.637 | 1 | 0 | 6.56 / 6.74 |
| [v8_mhc4_vembed](pilot_300m_v8_mhc4_vembed/metrics.jsonl) | 1832 | 3.322662 | 160869028 | 10.658 | 1 | 0 | 6.57 / 6.72 |
| [v9_mhc2_dff3008](pilot_300m_v9_mhc2_dff3008/metrics.jsonl) | 1832 | 3.336956 | 160794600 | 8.854 | 1 | 0 | 5.46 / 5.68 |
| [v9_mhc4_static_res_dff2928](pilot_300m_v9_mhc4_static_res_dff2928/metrics.jsonl) | 1832 | 3.329908 | 158829120 | 9.953 | 1 | 0 | 6.05 / 6.24 |

¹ Minimo osservato prima delle riprese, in aggiornamenti da 163.840 target. Le code fra due eventi possono restare invisibili.

| v9 | Step | N | Controllo tok/s | Variante tok/s | Δ |
|---|---|---:|---:|---:|---:|
| v9_mhc2_dff3008 | 100–910 | 82 | 8347.2 | 9598.0 | +14.98% |
| v9_mhc2_dff3008 | 100–1800 | 171 | 8342.4 | 9591.2 | +14.97% |
| v9_mhc4_static_res_dff2928 | 100–910 | 82 | 8347.2 | 8521.4 | +2.09% |
| v9_mhc4_static_res_dff2928 | 100–1800 | 171 | 8342.4 | 8504.6 | +1.94% |
