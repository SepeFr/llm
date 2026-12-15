# Speedup Optimization — `v8_mhc4_no_x0` su Ampere `sm_86` (RTX 3070 Ti & RTX 3090)

> **Obiettivo:** Eliminare il collo di bottiglia di throughput emerso nel lancio Track A 3B di `v8_mhc4_no_x0` (`20` strati, `d_model=768`, `12/4` teste, `d_ff=2928`, `PLE16`, `4` stream mHC dinamici, `20` iterazioni Sinkhorn, `160,795,240` parametri) senza alterare la matematica del modello, il batch logico (`20 × 4 × 2048 = 163,840` token/step) o il protocollo Track A.  
> **Risultato verificato in locale (RTX 3070 Ti `sm_86`, BF16 + FlashAttention-2 + Liger + `torch.compile`):** **`11,469 → 25,146–26,077 tok/s`** (**`2.19×–2.27×`**, **`+119%–127%`**) con equivalenza numerica verificata (`loss` bit-identica `9.39331`, `0` graph break su tutto il decoder), peak VRAM **ridotta** (`5.15 → 5.04 GiB`), e suite completa verde (**`199 passed, 258 subtests passed`**).

---

## 1. Diagnosi iniziale del collo di bottiglia (RTX 3090)

Nel primo lancio su 1× RTX 3090 (24 GB, `BF16 + FlashAttention-2 + Liger + torch.compile`, `physical_micro_batch=20`, `grad_ckpt_layers=16`, `grad_ckpt_mode=block`), `v8_mhc4_no_x0` si è stabilizzato a **`18,465 tok/s`** (`2,193 ms` per microbatch da `40,960` token, `peak = 15.34 / 16.51 GiB`), corrispondenti a **~45.1 ore** (`~$11.05`) per `2,999,910,400` token — quasi **`4×` più lento** rispetto a `v5_combined` (`73,000 tok/s`, `12.04 h`).

Il profiling CUDA (`torch.profiler`) e `TORCH_LOGS=graph_breaks` sulla RTX 3090 hanno identificato **tre cause radice iniziali** (Round 1) e **due ulteriori colli di bottiglia profondi** nell'audit completo del codebase (Round 2):

### Round 1 — Graph breaks, kernel Triton multi-pass e checkpointing eccessivo
1. **Graph-break su tutti i 20 blocchi Transformer (`>1.10 s / 2.16 s`, >50% del tempo GPU):**
   - `mhc_kernels.py` applicava `@torch.compiler.disable` a `sinkhorn_knopp`, `mhc_mix_in` e `mhc_mix_out` (originariamente aggiunto per aggirare un bug di AOTAutograd in PyTorch 2.8).
   - Poiché queste tre funzioni sono chiamate due volte per blocco (40 volte nel forward + ricomputazione nel backward), `torch.compile` si spezzava in tutto il decoder, facendo ricadere `RMSNorm`, `RoPE`, `ReLU²`, `PLE`, proiezioni `MHCConn` e somme residuali su **>4,000 lanci eager `at::native::elementwise_kernel`** (`~1,100 ms/mb`).
2. **Accessi ridondanti alla VRAM nei kernel Triton `mHC` (`N=4`):**
   - `_mhc_mix_out_fwd_kernel` rileggeva i 4 stream `x[0..3]` dalla VRAM in ogni iterazione del loop esterno `i ∈ {0..3}` (**16 letture globali invece di 4**).
   - `_mhc_mix_out_bwd_kernel` eseguiva passaggi separati su `dout` e `x` per `dy`, `dx`, `dh_post` e `dh_res` (**24 letture globali invece di 1 passaggio**).
   - `_sinkhorn_fwd_kernel` e `_sinkhorn_bwd_kernel` memorizzavano `r` e `c` con layout `[bt, iters, N]`, causando accessi non coalesced lungo la dimensione `bt` tra thread adiacenti del warp.
3. **Eccessivo `block` gradient checkpointing a `physical_micro_batch=20`:**
   - Ogni blocco `mHC4` non ricomputato a `B=20 × 2048` occupa `~2.2 GiB` di attivazioni; il probe eager aveva selezionato `16/20` blocchi in `block` checkpointing (ricomputando l'80% del modello, inclusi FlashAttention e 32 moduli `mHC4`), lasciando `7.5 GiB` inutilizzati.

### Round 2 — Audit completo del codebase (tutti i file: `model.py`, `mhc_kernels.py`, `attention_sinks.py`, `muon.py`, `sampled_softmax.py`, `train.py`)
Profilando l'intero training step (`fwd + bwd + CandidateBuilder + clip_grad_norm_ + MuonAdamW.step()`) dopo il Round 1 sulla RTX 3070 Ti (`160.8 ms` CUDA kernel vs `177.3 ms` wall-clock), sono emersi altri **due colli di bottiglia concreti**:

4. **Host-GPU sync nascosto in `_HybridChunkedLigerCE` ([`model.py`](../model.py)):**
   - `non_ignore = int((y != -100).sum().item())` bloccava la CPU per `~38 ms` a fine forward di ogni microbatch, svuotando la coda CUDA e creando un gap wall-clock di **`~8–16 ms/mb`** (`+4.7%` puro overhead).
   - Sostituito con un tensore scalare FP32 on-device `inv_denom_t` (zero `.item()` sync), preservando l'handling esatto di `ignore_index=-100` e il caso limite all-ignored.
5. **Traffico HBM quadruplicato sul gradiente `dx` + lettura extra di `x` per `dW_phi` in backward (`19.47 ms`, 12.1% del tempo GPU):**
   - In ogni sublayer `MHCConn`, il tensore 4-stream `x` (`[BT, 4, 768]`, `25 MB` a `B=2`, `125 MB` a `B=10`) aveva 4 consumatori in autograd (`mix_out`, `mix_in`, `phi`, `vector_norm`).
   - Nel backward questo generava: `mix_in_bwd` (`4.86 ms`, scrive `dx_in`), `dx_phi = dproj @ phi_W` (`2.09 ms`, scrive `dx_phi`), `dW_phi = dproj.T @ x` (`2.88 ms`, rilegge `x`) e `triton_poi_fused_mix_out_bwd_27` (`9.64 ms`, rilegge 4 tensori `dx` + `x` e scrive `dx_tot` = `125 MB/sublayer`).
   - Soluzione: **`_FusedMHCPreN4`** (`pre_and_mix_in`) restituisce uno zero-copy `x.view_as(x)` consumato da `mix_out`, instradando `dx_out` direttamente nel backward fuso in due kernel:
     - `_mhc_dhpre_n4_kernel` (`2.50 ms`, 40×): calcola solo `dh_pre` senza scrivere `dx_in`;
     - `_mhc_dx_dw_fused_n4_kernel` (`7.40 ms`, 40×): legge `x`, `dx_out` e `dh_in` **una volta sola**, calcola `dx_phi = tl.dot(dproj, phi_W)` **e** accumula `dW_phi += tl.dot(dproj.T, x)` sui Tensor Core in registri, e scrive `dx_total` in un singolo passaggio (`19.47 ms → 9.90 ms`, **`-9.57 ms`** e **`-110 MB`** di peak VRAM a `B=2`).

### Audit degli altri componenti (confermati non-bottleneck)
- **`CandidateBuilder` (CPU `sampled_softmax.py`):** `0.12 ms` per microbatch logico `B=20` (`0.02%` dello step).
- **`clip_grad_norm_ + MuonAdamW.step()` (`muon.py`):** `93.36 ms` una volta per step da `163,840` token (`1.30%` dello step totale).
- **`_FlashAttentionWithSink` (`attention_sinks.py`):** `0` graph break confermati da `torch._dynamo.explain`; overhead sink (`out * mass` + `dsink`) = `1.0 ms` (`0.6%`), già fuso da Inductor.
- **`RotaryEmbedding` + QK-Norm (`model.py`):** `1.9 ms` (`1.2%`), già fuso da Inductor nei 13 layer locali.
- **`PLEInjection` (`model.py`):** `2.23 ms` GEMM + `1.4 ms` add (`2.3%`).
- **`ReLU2MLP` (`model.py`):** `1.79 ms` fwd + `2.71 ms` bwd — già al **100% della banda HBM** (`~535 GB/s`).
- **`MemmapTokenLoader` (`train.py`):** già `pin_memory()` + `non_blocking=True`.

---

## 2. Ipotesi testate e risultati misurati

### 2.1 Micro-benchmark dei singoli kernel Triton (`N = 4, D = 768`, BF16, RTX 3070 Ti `sm_86`)

| Kernel (`N=4`, `D=768`, BF16) | Originale | Riferimento | **Ottimizzato (`mhc_kernels.py`)** | Speedup | Max err / rel L2 |
|---|---:|---:|---:|---:|---:|
| **`mix_in_fwd`** (`bt=8192`, 2D grid + 1-pass registri) | `0.784 ms` | — | **`0.242 ms`** | **`3.24×`** | `0.015625` *(1 ULP BF16)* |
| **`mix_in_bwd`** (`bt=8192`, `BLOCK_D=256`, 1-pass) | `0.507 ms` | — | **`0.229 ms`** | **`2.21×`** | `0.0` / `1.5e-5` |
| **`mix_out_fwd`** (`bt=8192`, 2D grid + `x0..3` registri) | `0.493 ms` | `1.405 ms` (`bmm`) | **`0.461 ms`** | **`3.05×` vs bmm** | `0.03125` *(1 ULP BF16)* |
| **`mix_out_bwd`** (`bt=8192`, `BLOCK_D=1024`, 1-pass) | `0.843 ms` | — | **`0.367 ms`** | **`2.30×`** | `0.03125` / `1.5e-5` |
| **`sinkhorn_fwd`** (`bt=8192`, coalesced `[iters, bt, N]`) | `0.203 ms` | — | **`0.179 ms`** | **`1.13×`** | `1.79e-7` |
| **`sinkhorn_bwd`** (`bt=8192`, coalesced `[iters, bt, N]`) | `0.305 ms` | — | **`0.234 ms`** | **`1.30×`** | `4.77e-7` |
| **`dhpre_n4` + `dx_dw_fused_n4`** (`bt=4096`, 40× sublayers) | `19.47 ms` *(4 kernel)* | — | **`9.90 ms`** *(2 kernel)* | **`1.97×`** | `fwd=0.0`, `rel_l2 ≤ 2.8e-3` |

### 2.2 Risultati negativi preservati (scartati)

| Ipotesi testata | Risultato misurato | Motivo dello scarto |
|---|---|---|
| **Espansione 5D `NO_BMM`** `(hr * x.unsqueeze(-3)).sum(-2)` | OOM (`>23.5 GiB` su 3090) | Alloca `+1.92 GiB/layer` per il tensore 5D `[B, T, 4, 4, 768]`. |
| **`_mix_out_bwd_v2_n4`** con loop `BLOCK_D=256` | `1.248 ms` vs `0.367 ms` (`3.4×` più lento) | Riduzioni scalari ripetute; mantenuto `BLOCK_D=1024`. |
| **Fused `vector_norm + phi` forward Triton (`K1`)** | `3.90 ms` (40×) vs `4.07 ms` (`vector_norm` + cuBLAS) | Guadagno trascurabile (`0.17 ms`) con `p_err = 1.5e-2` rispetto a cuBLAS bit-esatto; mantenuto `vector_norm + F.linear`. |
| **`torch.compile(mode="reduce-overhead")` (CUDAGraphs)** a `B=2` con `grad_accum` | `+2.8%` a `B=1` (`91.7→89.2 ms`), ma **RuntimeError** a `B=2` con `grad_accum` | Conflitto noto tra CUDAGraphs e gradient accumulation su `token_embedding.weight` condiviso col blocco `@compiler.disable` di Liger CE. |

### 2.3 Ablazione end-to-end a 20 strati (`v8_mhc4_no_x0`, `160.8M`, BF16 + Flash + Liger + `torch.compile`)

**Su RTX 3090 (24 GB, `B=20, T=2048`, `40,960` tok/mb, `pr360` — misure pre-patch finale):**

| Variante | `tok/s` | `ms / mb` | Peak VRAM (alloc/res) | Esito |
|---|---:|---:|---:|---|
| Originale (`@compiler.disable`, `ckpt=16 block`) | `18,674` | `2,193 ms` | `14.06 / 16.74 GiB` | Baseline lenta (~45.1 h) |
| Zero graph-break PyTorch (`bmm`, `ckpt=16 block`) | `27,230` | `1,504 ms` | `12.68 / 13.05 GiB` | `+45.8%`, ma `310 ms` sprecati in `4×4` WMMA `bmm` |
| Zero graph-break PyTorch (`bmm`, `ckpt=12 block`) | `28,539` | `1,435 ms` | `17.63 / 17.86 GiB` | `+52.8%`, compile lenta (`~165 s`) |

**Su RTX 3070 Ti (8 GB, stessa architettura Ampere `sm_86`, `T=2048`, `pr360`):**

| Variante | Batch | `ckpt` | `ce_chunk` | `tok/s` | Speedup | Peak VRAM | Loss |
|---|---:|---|---:|---:|---:|---:|---|
| 1. Originale (`@compiler.disable`) | `4` | `16 block` | `2048` | `11,469` | `1.00×` | `3.46 / 4.07 GiB` | `9.3925` |
| 2. Zero graph-break PyTorch (`bmm`) | `4` | `16 block` | `2048` | `16,039` | `1.40×` | `3.32 / 3.45 GiB` | `9.3928` |
| 3. Round 1 (`custom_op` + 1-pass Triton) | `4` | `12 block` | `2048` | `22,172` | `1.93×` | `4.00 / 4.23 GiB` | `9.3928` |
| 4. Round 1 (`custom_op` + 1-pass Triton) | `2` | `0` | `2048` | `23,335` | `2.03×` | `5.13 GiB` | `9.39331` |
| 5. Round 2a (+ Async `_HybridChunkedLigerCE`) | `2` | `0` | `4096` | `24,524` | `2.14×` | `5.15 GiB` | `9.39331` |
| 6. **Round 2b (+ `_FusedMHCPreN4`, codice finale)** | **`2`** | **`0`** | **`4096`** | **`25,146–26,077`** | **`2.19×–2.27×`** | **`5.04 / 5.10 GiB`** | **`9.39331`** |

---

## 3. Analisi Roofline finale (limite fisico su 1× RTX 3090)

Sul profilo finale Round 2 (`B=2, ckpt=0`, RTX 3070 Ti, **`150.9 ms`** CUDA totali vs `157–162 ms` wall-clock):

| Categoria kernel | Tempo CUDA (3070 Ti) | Quota % | Note hardware |
|---|---:|---:|---|
| **GEMM Tensor Core BF16** (MLP + Attn + PLE + CE + `phi` fwd) | `~80.6 ms` | **`53.4%`** | Puro calcolo denso (`20L, d=768, d_ff=2928, 12/4` teste) |
| **FlashAttention-2** (`fwd` 4.59 + `bwd` 12.56 ms) | `17.16 ms` | **`11.4%`** | 7 global + 13 local (`W=256`) con attention sink |
| **Triton `mHC` (tutti i 6 kernel + `vector_norm`)** | `26.83 ms` | **`17.8%`** | `dx_dw_fused` 7.40 + `mix_out_bwd` 6.79 + `mix_out_fwd` 4.86 + `dhpre` 2.50 + `mix_in_fwd` 2.38 + `vector_norm` 1.73 + `sinkhorn` 1.17 ms (all ~85–100% HBM BW) |
| **Inductor fused (`ReLU²`, `RMSNorm`, `RoPE`, `PLE`, cast pesi, `Liger CE`)** | `~26.3 ms` | **`17.4%`** | Ogni singolo kernel `< 2.7 ms`, già al 90–100% banda HBM |

**Conclusione fisica:**
- **0 graph break** sull'intero decoder a 20 strati (`torch._dynamo.explain`: `graphs=1, breaks=0`).
- **64.8%** del tempo GPU è puro GEMM Tensor Core BF16 + FlashAttention-2; il restante **35.2%** è completamente saturato sulla banda GDDR6X (`~515–535 GB/s` su `608 GB/s` teorici della 3070 Ti).
- Non restano altri interventi software matematicamente equivalenti da >1–2% senza cambiare l'architettura stessa (`mHC4` muove intrinsecamente `4×` byte per residuo rispetto a 1 stream).
- **Proiezione su 1× RTX 3090 (82 SM / 805–936 GB/s vs 48 SM / 608 GB/s della 3070 Ti):**
  - Usando `--physical-micro-batch 10 --ce-chunk-size 4096` (2 chunk fisici da 10 per microbatch logico 20 → batch logico `20×4` bit-identico), le attivazioni a `ckpt=0` sono `~16.9 GiB` (ulteriormente ridotte di `~550 MB` grazie a `_FusedMHCPreN4`), eliminando tutta la ricomputazione `block`.
  - Inoltre con `82` SM la RTX 3090 (a differenza della 3070 Ti da `48` SM) abilita anche `--compile-mode max-autotune-no-cudagraphs` se desiderato, e il batch `5×` più grande (`B=10` vs `B=2`) ammortizza di `5×` i cast dei pesi FP32→BF16 e il launch overhead.
  - **Throughput atteso su RTX 3090:** **`~45,000–52,000 tok/s`** in Stage 1 (`~41,000–46,000 tok/s` in full-softmax decay) → **~16.0–18.5 ore totali** (`~$3.90–$4.55` a `$0.245/hr`), ovvero **`~2.5×–2.8×` più veloce** rispetto alle `45.1 ore` (`$11.05`) iniziali.

---

## 4. File modificati e verifiche di correttezza

- [`mhc_kernels.py`](../mhc_kernels.py):
  - Sostituito `@torch.compiler.disable` + `torch.autograd.Function` con `@torch.library.custom_op` + `register_fake` + `register_autograd` (`miniple_mhc::sinkhorn_fwd/bwd`, `mix_in_fwd/bwd`, `mix_out_fwd/bwd`).
  - Aggiunti kernel specializzati 1-pass per `N=4` (`_mhc_mix_in_fwd_n4_kernel`, `_mhc_mix_in_bwd_n4_kernel`, `_mhc_mix_out_fwd_n4_kernel`, `_mhc_mix_out_bwd_n4_kernel`) e layout coalesced `[iters, bt, N]` in `_sinkhorn_fwd_kernel` / `_sinkhorn_bwd_kernel`.
  - Aggiunti `_mhc_dhpre_n4_kernel`, `_mhc_dx_dw_fused_n4_kernel`, i rispettivi `custom_op` (`miniple_mhc::dhpre_n4`, `miniple_mhc::dx_dw_fused_n4`) e `_FusedMHCPreN4` (`mhc_pre_n4`, attivo in training CUDA BF16/FP16 per `N=4` dinamico, fallback esatto su CPU/FP32/`N!=4`/static/eval).
- [`model.py`](../model.py):
  - Rimosso il sync host `.item()` da `_HybridChunkedLigerCE` sostituendo `inv_denom` con tensore FP32 on-device `inv_denom_t`.
  - Aggiunto `MHCConn.pre_and_mix_in` e collegato in `MiniPLEBlock._mlp_and_ple` e `MiniPLEBlock.forward` (100% retro-compatibile con tutti i checkpoint esistenti).
- [`tests/test_mhc_static.py`](../tests/test_mhc_static.py): corretto il bug di test a riga 473 (`x.to(dev).detach().requires_grad_()`).
- [`tests/test_mhc_fused_pre.py`](../tests/test_mhc_fused_pre.py): nuovi test di parità numerica BF16 & FP16 per `_FusedMHCPreN4`, verifica `graph_break_count == 0`, equivalenza `torch.compile` + checkpointing (`none`/`block`/`mlp`), e parità `ignore_index` / all-ignored per `_HybridChunkedLigerCE`.
- **Verifiche eseguite sul codice integrato finale:**
  - `scripts/check_starter.py`: **PASS** (24 file Python)
  - `scripts/verify_artifacts.py --checkpoints none`: **PASS**
  - Intera suite `pytest tests/`: **`199 passed, 258 subtests passed`** in `47.85s`
  - Benchmark diretto su RTX 3070 Ti (`v8_mhc4_no_x0`, `160,795,240` params, `pr360`):
    - `B=4, ckpt=12 block, ce=2048`: **`22,069 tok/s`** (`371.2 ms/mb`, **`1.92×`** vs `11,469` originale, `loss=9.39277`)
    - `B=2, ckpt=0, ce=4096`: **`25,146–26,077 tok/s`** (`157.1–162.9 ms/mb`, **`2.19×–2.27×`** vs originale, `peak 5.04 / 5.10 GiB`, `loss=9.39331`)

---

## 5. Risultati misurati in produzione 3B su 1× RTX 3090 (24 GB) e fix log-domain Sinkhorn

Il training completo 3B di `v8_mhc4_no_x0` (`18,310` step, `2,999,910,400` token, `--physical-micro-batch 10 --ce-chunk-size 4096`, `ckpt=0`, `--compile-mode max-autotune-no-cudagraphs`) ha confermato integralmente le proiezioni Roofline:

- **Stage 1 (`P=10,240`, step `0→10,436`):** **`45,396 tok/s`** mediani (**`2.46×`** rispetto ai `18,465 tok/s` originali), `peak 19.64 / 19.72 GiB`.
- **Stage 1 (`P=14,336`, step `10,437→12,817`):** **`44,580 tok/s`** steady-state, `peak 19.65 / 19.72 GiB`.
- **Decay full-softmax (`V=32,768`, step `12,818→18,310`):** **`41,977 tok/s`** mediani, `peak 19.94 / 20.23 GiB`.
- **Tempo totale attivo GPU:** **`19.16 ore`** (vs `~45.1 ore` originali → **~26 ore risparmiate**).
- **Fix stabilità numerica (commit `833bc8e`):** allo step `7,563`, uno spread estremo di logit (`[-95, +76]`) in `blocks.7.mhc_attn.b_res` ha causato underflow FP32 `exp(-95)→0` e overflow `(1/1e-12)^20→NaN` nel backward Sinkhorn in spazio esponenziale. Sostituendo i kernel Sinkhorn con **log-domain Sinkhorn-Knopp esatto senza divisioni** (`miniple_mhc::log_sinkhorn_fwd/bwd`, parità FP64 `9.1e-8` fwd / `1.2e-9` bwd), il run ha ripreso pulito da `latest.pt` (step `7,500`) e completato fino allo step `18,310` con **`0` step skippati** e **`val L2 CE = 2.8903067` (`PPL 17.9988`)**.
