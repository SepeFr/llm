# Technical Findings & Fix Report: Silent FP16 Divergence in Liger Fused Linear Cross-Entropy & Turing (`sm_75`) Overnight Engineering Fixes

**Data:** 27 novembre 2026
**Ambiente:** `1× NVIDIA GeForce RTX 2070` (8 GB GDDR6, `7.60 GiB` utilizzabili, Turing `sm_75`), Docker `miniple-ubuntu:24.04`, `torch==2.8.0+cu128`, `liger-kernel==0.8.4`, FP16 autocast + `GradScaler`.
**Scopo:** Documentare con rigore quantitativo e riproducibile i 3 problemi numerici/sistemistici scoperti durante il porting di MiniPLE da Ampere RTX 3090 (BF16, 24 GB) a Turing RTX 2070 (FP16, 8 GB), le relative root cause nel codice originale e le patch verificate.

---

## Executive Summary

| # | Problema scoperto | Origine | Sintomo osservato | Fix implementato | Impatto verificato |
|---|---|---|---|---|---|
| **1 (Critico)** | **Underflow FP16 nei gradienti negativi di `LigerFusedLinearCrossEntropyLoss(reduction="mean")`** | **Codice stock originale** (`old/miniple-challenge/model.py#L317-L517`) in regime FP16 | Loss scende fino a step 60 (`6.65`), poi **diverge monotonicamente fino a `19.26–20.09`** con `0` skip e `grad_scale=65536`; `token_embedding` esplode 14× | `LigerFusedLinearCrossEntropyLoss(reduction="sum", accum_dtype=torch.float32) / hidden.size(0)` + `sampled_weight` FP32 sotto FP16 autocast (`model.py`) | Errore relativo su classi negative ridotto **12,300×** (`94.6% → 0.0077%`); `sum_err` ridotto **10,000×** (`7.21 → 7.24e-4`); `v2_control` converge a **Val CE `3.5552`** allo step 1620 (`0` perdita velocità) |
| **2 (Overnight safety)** | **`clip_grad_norm_(error_if_nonfinite=True)` crasha prima di `scaler.step()`** | Codice stock pensato per BF16 (`train.py`) | Al primo overflow fisiologico di `GradScaler` in FP16, `RuntimeError` terminerebbe il run notturno | `step_optimizer_with_scaler()` con `error_if_nonfinite=not scaler.is_enabled()`, fail-fast su loss `NaN` o `≥10` skip consecutivi, JSON stretto (`null`) | Testato con iniezione `inf` su CUDA FP16 (`tests/test_gated_attention.py`); `metrics.jsonl` sempre compatibile con `loss_plots.py` |
| **3 (VRAM / Turing)** | **OOM step 2 su `2A` (`+24 MiB`) + `attn_backend="flash"` hardcoded negli script di eval** | Capacità 8 GB Turing (`7.60 GiB`) + mancanza FlashAttention-2 su `sm_75` | `2A` (`152.4M`) OOM allo step 2 (dopo allocazione stati AdamW/Muon); `evaluate_loss.py` crasherebbe su Turing senza FA2 | MLP-only checkpointing (`--grad-ckpt-mode mlp`, 4/6 layer) + `EVAL_BATCH_SIZE=8` + fallback `FLASH_ATTN_AVAILABLE` in `evaluate_loss.py` / `evaluate.py` | Picco VRAM stabile a **`6.47–6.72 GiB`** (`~1.0–1.1 GiB` margine libero), zero ricomputazione attenzione, `evaluate_loss.py` coincide con la val CE di training |

---

## Finding #1 (Critico): Divergenza silenziosa di `LigerFusedLinearCrossEntropyLoss(reduction="mean")` in FP16

### 1.1 Evidenza sperimentale dai piloti notturni
Durante la prima coda notturna da 300M token (`pilot_300m_control`, `pilot_300m_g1_2B_isoparam`, `pilot_300m_g1_2A_fullmlp`), **tutti e tre i run — incluso il controllo con architettura 100% stock — hanno mostrato la stessa identica dinamica anomala**:

1. **Step 1–60:** discesa apparentemente normale da `9.3655` fino a un minimo locale di **`6.6474`** (`control`) / **`6.6527`** (`2A`) allo step 60, con `grad_norm = 0.37–0.38`.
2. **Step 70–1832:** inversione netta e **crescita monotona della loss fino a `19.2642`** (`control`, `ppl = 2.32 × 10^8`) e **`20.0898`** (`2B`, `ppl = 5.31 × 10^8`), con `grad_norm` crescente fino a `6–11`.
3. **Assenza totale di allarmi `GradScaler`:** lungo tutti i `1,832` step, **`skipped_steps = 0`**, **`grad_scale = 65536.0`** costante, zero `NaN`/`Inf`.
4. **Autopsia del checkpoint `runs/pilot_300m_control/final_l3_mix.pt`:**
   - `token_embedding.weight`: `std = 0.2813` (**`14×` superiore** all'init `0.02`, `absmax = 0.6682`, `nan = False`).
   - `final_norm.weight`: `mean = +1.9259` (quasi raddoppiata rispetto a `1.0`).
   - Tutti i pesi Muon (`qkv_proj`, `mlp.fc1/fc2`) erano invece su scale normali (`std = 0.014–0.036`).

### 1.2 Prova che il bug risiede nel codice stock originale (non nelle nostre ottimizzazioni)
Confrontando il nostro codice con il codice originale non modificato del corso in `old/miniple-challenge/model.py`:
- `old/miniple-challenge/model.py#L317-L319`: `self._liger_ce = LigerFusedLinearCrossEntropyLoss()` (default `reduction="mean"`, `accum_dtype=None`).
- `old/miniple-challenge/model.py#L484-L487`: `return self._liger_ce(weight, hidden, targets)`.
- `old/miniple-challenge/model.py#L515-L517`: cast esplicito `sampled_weight = sampled_weight.to(dtype=hidden.dtype)` in FP16/BF16.

Anzi, nel codice originale con `micro_batch = 20` senza sub-chunking (`BT = 20 × 2048 = 40,960`), il problema sarebbe stato **4× più grave** rispetto al nostro `phys_mb = 5` (`BT = 10,240`).
**Perché la baseline del corso su RTX 3090 non ne ha sofferto:** su Ampere (`sm_86`) si usa **`BF16`** (8 bit di esponente, range fino a `1.18e-38`, identico a FP32). Su Turing (`sm_75`) si usa **`FP16`** (5 bit di esponente: minimo normale `6.10e-5`, **minimo subnormale `5.96e-8`**, sotto il quale ogni numero viene troncato a **`0.0` esatto**).

### 1.3 Root Cause matematica & anatomia interna di `liger_kernel`
Dall'ispezione di `.venv/lib/python3.12/site-packages/liger_kernel/ops/fused_linear_cross_entropy.py` (righe `108–462`):

1. Per evitare di salvare in memoria i logit `[BT, V]` fino al backward, **`LigerFusedLinearCrossEntropyLoss` calcola i gradienti `grad_logits`, `grad_input` e `grad_weight` già durante `forward()`, a scala `1.0` — PRIMA che `GradScaler.scale(loss)` entri in azione!**
2. Con `reduction="mean"`, il kernel Triton scrive in-place nel buffer `logits_chunk` (di tipo **FP16**) il gradiente per token $i \in \{1,\dots,BT\}$ e classe $v \in \{1,\dots,V\}$:
   $$\frac{\partial \mathcal{L}}{\partial z_{i,v}} = \frac{p_{i,v} - \mathbf{1}_{v = y_i}}{BT}$$
3. Sostituendo i numeri reali di training (`BT = 10,240`, `V = 10,240..32,768`):
   - **Classi negative ($v \neq y_i$):** $p_{i,v} \approx 1/V \approx 10^{-4}$ → $\frac{p_{i,v}}{BT} \approx \mathbf{9.5 \times 10^{-9}} < \mathbf{5.96 \times 10^{-8}}$ → **troncato a `0.0` esatto in FP16!**
   - **Singola classe target ($v = y_i$):** $\frac{p_{i,y} - 1}{BT} \approx \mathbf{-9.8 \times 10^{-5}} > 6.1 \times 10^{-5}$ → **sopravvive in FP16!**
4. Quando infine `scaler.scale(loss).backward()` chiama `fused_linear_cross_entropy_backward`, Liger moltiplica per `65,536` gradienti già azzerati (`0.0 × 65,536 = 0.0`).
5. **Conseguenza dinamica:** nella cross-entropy esatta vale sempre l'invariante a somma zero $\sum_v (p_{i,v} - \mathbf{1}_{v=y_i}) = +1 - 1 = 0$. Venendo a mancare quasi tutta la spinta repulsiva $+p_{i,v}/BT$ sulle classi negative — e venendo i gradienti di `token_embedding` normalizzati per elemento da **AdamW** ($m / \sqrt{v}$) — i pesi di embedding vengono spinti in modo sistematicamente sbilanciato, crescono di 14× e mandano la CE a `~20`.
6. **Perché i piccoli test unitari non lo avevano rilevato:** in un test ridotto (`BT=64, V=256`), $p_v / BT \approx 6 \times 10^{-5}$, giusto sopra la soglia normale di FP16!

### 1.4 Verifica numerica quantitativa su RTX 2070 (scala reale `BT=10,240, H=640, V=10,240`)
Confronto diretto su CUDA FP16 (`scale = 65536 / 16 = 4096`) rispetto al riferimento esatto FP32 `F.cross_entropy`, con hidden state a media non nulla (`+0.3`) e 5,240 classi puramente negative (`y ∈ [0, 5000)`):

| Configurazione Liger | Errore relativo classi negative (`rel_neg`) | Coseno classi negative (`cos_neg`) | Errore somma `‖Σ_v ∂L/∂W_v‖` (ref `1.73e-7`) | Miglioramento |
|---|---:|---:|---:|---|
| **OLD `reduction="mean"` (`w=fp16`)** | **`9.4635e-01` (94.6%!)** | `0.770659` | **`7.2107`** | Baseline buggata |
| **NEW `reduction="sum" / BT` (`w=fp16`, `acc=fp32`)** | `3.1013e-04` (`0.031%`) | `1.000000` | `7.2843e-04` | `3,050×` su `rel_neg` |
| **NEW `reduction="sum" / BT` (`w=fp32`, `acc=fp32`)** | **`7.6856e-05` (`0.0077%`)** | **`1.000000`** | **`7.2438e-04`** | **`12,300×` su `rel_neg`, `10,000×` su `sum_err`** |

### 1.5 Patch implementata (`model.py`) e test di regressione permanente
1. In [`model.py`](../model.py):
   - `self._liger_ce = LigerFusedLinearCrossEntropyLoss(reduction="sum", accum_dtype=torch.float32)`
   - In `_liger_linear_ce`: `return self._liger_ce(weight, hidden, targets) / hidden.size(0)` (così Liger scrive `p_v - 1_{v=y}` — **`10,240×` più grande**, in piena zona normale FP16 — accumula `grad_weight` in FP32, e PyTorch/GradScaler applica il fattore `65536 / (10240 * 16) = 0.4` nel backward, senza né underflow né overflow!).
   - In `forward()` per sampled softmax sotto FP16 autocast con Liger: mantiene `sampled_weight` in FP32 (`26 MB`) evitando il downcast finale di `grad_weight` a FP16 (`max 65,504`).
2. Test di regressione permanente aggiunto in [`tests/test_physical_chunking.py`](../tests/test_physical_chunking.py) (`test_cuda_fp16_liger_real_scale_no_negative_class_underflow`), eseguito a scala reale `BT=10,240` per sia `V=10,240` sia `V=32,768`, imponendo `rel_neg < 5e-3`, `cos_neg > 0.9999`, `sum_err < 5e-2`.

### 1.6 Verifica end-to-end prima e dopo la patch
- **Test 100 step (`runs/sanity_100step_liger_fp16_fix/`):**
  - Step 60: `6.3798` (`P=14,336`) vs `6.6474` (pre-fix al punto di inversione).
  - Step 80: `6.2721` vs `6.7534` (pre-fix già in salita).
  - Step 100: **`6.2984`** (`full V=32,768`, `grad=0.30`), **frozen Val CE = `6.2921`** (`scripts/evaluate_loss.py`: `6.292062`), throughput **`27.7k / 22.5k tok/s`** (**zero penalità di velocità** rispetto al pre-fix!), VRAM `6.47/6.50 GiB`, `0` skip.
- **Pilota completo `runs/pilot_300m_v2_control/` (in corso):**
  - Allo step **`1620/1832` (`265.4M` token, fase Decay full-softmax):** train loss **`3.2962`**, `grad = 0.24`, **frozen Val CE = `3.5552` (`ppl = 34.99`)** vs **`19.2642`** del run pre-fix!

---

## Finding #2: Crash overnight di `GradScaler` + `clip_grad_norm_(error_if_nonfinite=True)`

- **Problema:** nel `train.py` originale (scritto per BF16), `clip_grad_norm_(..., error_if_nonfinite=True)` veniva chiamato dopo `scaler.unscale_(optimizer)` e *prima* di `scaler.step(optimizer)`. In FP16, `GradScaler` raddoppia periodicamente la scala ogni `2,000` step fino al primo overflow fisiologico `inf`: con `error_if_nonfinite=True`, il primo overflow benigno avrebbe lanciato `RuntimeError` interrompendo il run notturno.
- **Soluzione ([`train.py`](../train.py), `step_optimizer_with_scaler`):**
  1. Fail-fast immediato su forward loss non finita (`not torch.isfinite(loss_accum)` → `RuntimeError`).
  2. `error_if_nonfinite=not scaler.is_enabled()` (mantiene comportamento rigoroso invariato in BF16/FP32).
  3. Rilevamento esplicito degli step saltati (`scale_after < scale_before or not math.isfinite(grad_norm)`), log con timestamp, contatore `total_skipped_steps` e `grad_scale` in `metrics.jsonl`, e fail-fast (`RuntimeError`) se si verificano `>= 10` skip consecutivi.
  4. Sanitizzazione `grad_norm=None` (JSON `null` con `allow_nan=False`) così `metrics.jsonl` rimane sempre JSON stretto compatibile con `loss_plots.py`.
- **Verifica:** `tests/test_gated_attention.py::test_fp16_gradscaler_overflow_resilience_and_strict_json_logging` (testa 1 overflow → skip + halving + pesi immutati + step successivo ok; 10 overflow → `RuntimeError`; loss `NaN` → `RuntimeError`; `loss_plots.py` su record con `grad_norm=null`).

---

## Finding #3: Budget VRAM 8 GB (`2A` OOM allo step 2) e compatibilità Turing degli script di valutazione

1. **OOM step 2 su `2A` (`d_ff=3072`, `152.394M` parametri) con `0` checkpointing:**
   - Allo step 1 (prima che `MuonAdamW` allochi i buffer di momentum/stati AdamW), `2A` occupava `6.64/6.68 GiB`.
   - Allo step 2, con gli stati ottimizzatore allocati (+`47 MiB` extra per `+5.9M` parametri + attivazioni gate), ha superato la capacità utilizzabile (`7.60 GiB`) di soli `24 MiB`.
   - **Soluzione:** attivato sub-block checkpointing solo su MLP+PLE (`--grad-checkpointing --grad-ckpt-mode mlp`, `4` layer su Control/2B e `6` layer su 2A, **zero ricomputazione attenzione**) + `EVAL_BATCH_SIZE=8`. Risultato verificato: picco VRAM **`6.47–6.72 GiB`** anche nel Decay full-softmax (**`~0.9–1.1 GiB` di margine libero**), costo temporale minimo (~10–15 min per pilota da 300M).
2. **Script di valutazione su Turing (`sm_75`):**
   - [`scripts/evaluate_loss.py`](../scripts/evaluate_loss.py) e [`scripts/evaluate.py`](../scripts/evaluate.py) forzavano `cfg.attn_backend = "flash"` su qualunque GPU CUDA (e `bfloat16` in `evaluate.py`), causando `RuntimeError` su Turing dove FlashAttention-2 non è installabile.
   - **Soluzione:** fallback esplicito `cfg.attn_backend = "flash" if (device.type == "cuda" and FLASH_ATTN_AVAILABLE) else "sdpa"` (e `float16` su `compute_capability < (8, 0)` in `evaluate.py`), lasciando invariata la definizione dello scoring e confermando l'identità numerica tra `evaluate_loss.py` e la validazione in training (`6.292062` vs `6.2921`; `8.579750` vs `8.5797`).
