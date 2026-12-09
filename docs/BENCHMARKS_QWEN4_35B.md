# SCAR-MoE Empirical Benchmarks — `Qwen/Qwen4-35B-A3B` & Cross-Family Validation

**Author:** Hasan Hafedh Obaid (`hassan.h.obaid@gmail.com`)  
**Primary Frontier Target:** `Qwen/Qwen4-35B-A3B` (`40` layers, `256` experts/layer, `top_k=8`, `hc=4` HyperConnections, BF16)  
**Local Execution Hardware:** NVIDIA GB10 (`sm_121`, `121.7 GiB` unified LPDDR5x, `20` Grace ARM cores; `65.26 GiB` resident BF16 text decoder + `38.19 GiB` bit-identical NVMe-sharded PLE n-gram table)  
**Cross-Family Validation Targets:** `Qwen/Qwen3.5-9B-Base` (dense hybrid GatedDeltaNet) and `allenai/OLMoE-1B-7B-0924-Instruct` (`64`-expert MoE) on `A100-SXM4-40GB`

All raw JSON measurements are preserved under `benchmarks/results/`.

---

## 1. Hardware Safety & Execution Audit (`Qwen/Qwen4-35B-A3B`, BF16)

Measured by `UnifiedMemoryGuard` (`scar_moe/resource_guard.py`) across the complete end-to-end benchmark campaign (`benchmarks/results/qwen4_35b_hardware_audit.json`):

| Metric | Safety Invariant | Measured Value | Status |
| :--- | :--- | :--- | :---: |
| Minimum `MemAvailable` | `>= 5%` of initial available (`5.52 GiB`) | **`29.88 GiB`** (`27.06%` — **5.4×** above reserve) | **PASS** |
| Minimum `DiskAvail` | `>= 5%` of initial available (`16.32 GiB`) | **`326.44 GiB`** (`100.0%` — **20×** above reserve) | **PASS** |
| Peak GPU Temperature | Soft throttle `< 82°C`, hard abort `< 87°C` | **`65.0°C`** (`0` throttle events, `0` yellow-zone events) | **PASS** |
| Guard Heartbeats & Parity | Exact Layer-20 prefix cache parity | **`813` heartbeats**, `0.00e+00` logit parity | **PASS** |

---

## 2. Hybrid Live + W-EMG Safe-Room Wipe Ablation & Cross-Domain Protection

### 2.1 In-Domain Late-Half Wipe Scaling Across Three Backbone Families
Held-out clean-prose perplexity increase (`%` — lower is safer) when zeroing late-half experts/neurons (`benchmarks/results/qwen4_35b_atlas_wipe.json`, `qwen35_9b_validation.json`, `olmoe_1b_7b_validation.json`):

![Safe-Room Wipe Ablation](../figures/fig_safe_room_wipe_ablation.png)

| Backbone (Late-Half Scope) | Wipe Ratio | **SCAR Hybrid** | W-EMG-Only (Static) | Random Routed | Top Live Specialists | Safety vs. Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen4-35B-A3B`** (`L20–39`, `256` experts) | `16 / 256` (6.25%) | **`-0.02%`** | `+4.11%` | `+3.03%` (3 seeds) | `+31.07%` | **No degradation** |
| **`Qwen/Qwen4-35B-A3B`** (`L20–39`, `256` experts) | `32 / 256` (12.5%) | **`+0.18%`** | `+7.83%` | `+5.83%` (3 seeds) | `+50.17%` | **31.7× safer** |
| **`Qwen/Qwen3.5-9B-Base`** (`L16–31`, dense SwiGLU) | `10%` neurons | **`+2.14%`** | `+49.22%` | `+18.40%` | `+633.86%` | **8.6× safer** |
| **`allenai/OLMoE-1B-7B`** (`L8–15`, `64` experts) | `8 / 64` (12.5%) | **`+7.02%`** | `+13.35%` | `+13.93%` | `+78.19%` | **2.0× safer** |
| **`allenai/OLMoE-1B-7B`** (`L8–15`, `64` experts) | `16 / 64` (25.0%) | **`+20.60%`** | `+49.13%` | `+30.70%` | `+297.76%` | **1.5× safer** |

- Full `10,240`-expert W-EMG scan on `Qwen4-35B-A3B` completed in **`100.0s`**, followed by `4,096`-token live calibration in **`24.5s–26.8s`**.

### 2.2 Cross-Domain English-Calibrated Wipe (`English -> English / Arabic / Source Code`, `640` Experts)
To test whether zero-inference `W-EMG` protects out-of-domain specialists that stay dormant during English-only calibration, we calibrated live frequencies strictly on `4,096` English Wikipedia tokens (`20231101.en`, docs `0..11`) and evaluated four parameter-matched `640`-expert wipe masks (`32/256 × 20` layers) across contiguous `4,096`-token held-out English, Modern Standard Arabic (`20231101.ar`), and multi-language Source Code (`bigcode/commitpackft`: Python + C++ + TypeScript; `benchmarks/results/cross_domain_safe_room_ablation.json`):

| Wipe Selector (`640` Experts, English Calibration Only) | In-Domain English (`Base PPL 5.243`) | Out-of-Domain Arabic (`Base PPL 13.812`) | Out-of-Domain Code (`Base PPL 2.938`) |
| :--- | :---: | :---: | :---: |
| **`Random` (`3` seeds, mean $\pm$ std)** | `+6.52% ± 0.15%` | `+32.26% ± 20.04%` (`+7.52%` / `+32.67%` / `+56.60%`) | `+2.93% ± 0.39%` |
| **`W-EMG-Only` (`100%` Static, `0` Inference)** | `+8.01%` | `+11.48%` (`2.8×` safer than Random) | **`+0.80%`** (**`17.4×` safer than Live-Only**) |
| **`Live-Only` (`100%` English Live)** | `+0.20%` | `+0.97%` (`33.4×` safer than Random) | `+13.92%` *(catastrophic OOD code-specialist deletion)* |
| **`SCAR Hybrid` (`75%` EN Live + `25%` W-EMG)** | **`+0.03%`** (**`233×`** safer than Random) | **`+0.95%`** (**`34.1×`** safer than Random) | **`+10.51%`** (`-3.41` pts / `-24.5%` vs `Live-Only`) |

- **Specialist Rescue Telemetry (`W-EMG` Veto):** Out of `640` experts marked for deletion by English `Live-Only`, `SCAR Hybrid` overlapped on `414` (`64.7%`) and **rescued `226` dormant specialists (`35.3%`)** via W-EMG veto. Static pole decoding of those `226` rescued experts identified **`68` Arabic-script**, **`219` CJK/multilingual**, and **`19` code-syntax** specialists (with `english_live_drive = 0.000`, e.g., Layer 30 Expert 30 with `out_kurtosis = 29.515` and `.toFloat` pole; Layer 21 Expert 70 with `' الخصوصية'`; Layer 22 Expert 39 with `' المزيد'` & `'\']="'`).
- **Scientific Implication:** `Live-Only` suffers severe OOD blindness on programming syntax (`+13.92%`, `4.8×` worse than random), whereas static `W-EMG` detects code poles offline (`+0.80%`). `SCAR Hybrid` achieves the lowest drift on both English (`+0.03%`) and Arabic (`+0.95%`) while cutting `Live-Only` code drift by `24.5%`; multi-domain deployments targeting heavy code workloads can additionally raise the W-EMG weight or include a small code calibration slice.

---

## 3. Co-Locked Modular Organ (`aim_wemg_delta`) vs. Parameter-Matched `PlainLoRA`

Evaluated on `Corr2Cause` (`Test`, `Paraphrased`, `Renamed`) with equal parameter budgets (`benchmarks/results/qwen4_35b_organ_vs_lora.json`):

![Organ vs LoRA Parity](../figures/fig_organ_vs_lora_parity.png)

| Model | Method | Params | Test | Paraphrased | Renamed | 3-Split Mean | Clean-Prose PPL Drift | Mounted Lock Parity | Merged Hooks / Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | Frozen Base (`off`) | `0` | `50.0%` | `57.5%` | `45.8%` | `51.1%` | `0.00%` | — | `19.36 tok/s` (`b=8`) |
| **`Qwen4-35B-A3B`** | **SCAR (`aim_wemg_delta`, `640` rooms)** | `4.73M` | `67.5%` | `67.5%` | `68.3%` | **`67.8%`** (`val 0.285`) | **`-0.62%`** | **`64/64` & `max \|Δlogit\| = 0.0`** | `0` hooks / `108.4%` (`20.99 tok/s`) |
| **`Qwen4-35B-A3B`** | `PlainLoRA r=8` (shared-pathway) | `4.79M` | `70.8%` | `72.5%` | `70.8%` | **`71.4%`** (`val 0.292`) | `-1.02%` | Detachable via `detach()` | — |
| **`Qwen3.5-9B-Base`** | **SCAR (`aim_wemg_delta`)** | `2.27M` | `58.3%` | **`60.8%`** | `53.3%` | **`57.5%`** | **`+6.21%`** | **`64/64` & `max \|Δlogit\| = 0.0`** | `0` hooks / `95.9%` (`233.6 tok/s`) |
| **`Qwen3.5-9B-Base`** | `PlainLoRA r=5` | `2.29M` | `60.8%` | `56.7%` | `54.2%` | `57.2%` | `+9.33%` | Detachable via `detach()` | — |
| **`OLMoE-1B-7B`** | **SCAR (`aim_wemg_delta`)** | `3.74M` | `52.5%` | `61.7%` | `60.8%` | **`58.3%`** | **`-7.30%`** | Hooked Side-Bank | — |

- **Direct Classification Trade-Off:** On single-task `Corr2Cause`, unconstrained shared-pathway `PlainLoRA` holds a `+3.6` percentage-point accuracy advantage (`71.4%` vs `67.8%`), whereas `SCAR` restricts updates to `640` audited low-impact MoE rooms and scales strongly on multi-hop `Latent Relay` (`17/18` vs `7/18` at ProofWriter Depth-5).
- **Exact Mounted Lock-Integrity Verification (Two Independent Measurements):**
  1. **`64/64` exact prediction parity** with the unmodified base model across `64` held-out validation prompts when `LockableAim` and surgical gates are locked while hooks remain mounted.
  2. **`max |Δlogit| = 0.0`** verified on an independent `32`-token probe sequence while mounted and locked.
  *(Note: `PlainLoRA.detach()` and PEFT `disable_adapter()` also restore the base model when disabled; SCAR provides fine-grained per-organ locking while mounted alongside zero-inference W-EMG weight readout.)*
- **Zero-Inference Weight Readout (`scar.inspect_organ` on `Qwen4-35B-A3B`):** Layer 37 promoted tokens `['yes', 'Yes', '\tno', '_yes', '-No']` (`specialist_overlap = 0.112`); Layer 38 promoted tokens `['Yes', ' yes', ' Yes', '.', 'yes']` (`specialist_overlap = 0.130`).
- **Sparse MoE Deployment Guidance:** Folding side-bank expert deltas into dormant slots of a 256-expert MoE without modifying `router.gate` converts an always-on side-bank into a base-router-gated expert (`max_logit_diff_vs_hooked = 6.375`). Keep sparse MoE organs in **Hooked Side-Bank** mode (`19.39 tok/s` vs `19.36 tok/s` base — `100.2%` speed on GB10) for exact `core=<domain>` parity and dynamic per-organ locking, or use `merge_scope="aim_only"` for exact linear projection folding.

---

## 4. Deep Latent Relay, Blind Text-Only Governor & Oracle Depth-Known Ceiling (`ProofWriter`, `N = 150`)

![ProofWriter Depth Scaling](../figures/fig_proofwriter_depth_scaling.png)

### 4.1 Matched `batch=8` Multi-System Comparison (`benchmarks/results/qwen4_35b_deep_relay.json`)

| System (`batch=8`, `max_new_tokens=10`) | Trainable Params | 15-Source `pool/test` | `ProofWriter` Overall | Depth 1 (`n=56`) | Depth 2 (`n=23`) | Depth 3 (`n=32`) | Depth 4 (`n=21`) | **Depth 5 (`n=18`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B Base (off)` | `0` | `39.2%` | `52.7%` | `66.1%` | `39.1%` | `40.6%` | `57.1%` | `44.4%` |
| `PlainLoRA (matched r=11)` | `6,589,440` | `61.7%` | `56.0%` | `66.1%` | `56.5%` | `53.1%` | `47.6%` | `38.9%` (`7/18`) |
| `SCAR Deep (enable_bridge=True)` | `5,591,155` | `60.8%` | `59.3%` | `53.6%` | `47.8%` | `65.6%` | `71.4%` | `66.7%` |
| **`SCAR Forced Relay (enable_bridge=False)`** | **`6,766,705`** | **`64.2%`** | **`61.3%`** | `37.5%` | **`65.2%`** | **`75.0%`** | **`71.4%`** | **`94.4%`** (`17/18`) |
| *Oracle Depth-Known Ceiling (Upper Bound — Depth Known a Priori)* | *`6,766,705`* | *—* | *`72.0%`* | *`66.1%` (Base)* | *`65.2%`* | *`75.0%`* | *`71.4%`* | *`94.4%`* |

### 4.2 Strictly Blind Text-Only Governor Evaluation (`batch=1`, `N = 150`, Zero Depth Leakage; `benchmarks/results/proofwriter_blind_governed_evaluation.json`)

Every system below was evaluated per-item (`batch=1`, `max_new_tokens=16`, zero padding) with `true_depth` strictly hidden from all routers:

| Routing Policy (`batch=1`, Raw Prompt Text Only) | Overall Acc | D1 (`n=56`) | D2 (`n=23`) | D3 (`n=32`) | D4 (`n=21`) | D5 (`n=18`) | Relay Escalation % (D1 / D2–5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Model (0 relay cycles)` | `48.0%` | `60.7%` | `39.1%` | `31.2%` | `57.1%` | `38.9%` | `0.0%` (`0%` / `0%`) |
| `SCAR Forced Relay (2 relay cycles)` | `50.0%` | `55.4%` | `34.8%` | `50.0%` | `57.1%` | `44.4%` | `100.0%` (`100%` / `100%`) |
| **`Blind Governor (Out-of-Box, Text-Only)`** | **`47.3%`** | `55.4%` | `30.4%` | `43.8%` | `57.1%` | `38.9%` | `96.0%` (`100.0%` / `93.6%`, `0` abstains) |
| **`Blind Router (Unsupervised Entropy, 0 depth labels)`** | **`49.3%`** | `53.6%` | `30.4%` | `46.9%` | **`66.7%`** | `44.4%` | `66.0%` (`67.9%` / `64.9%`) |
| **`Blind Governor (Depth-Calibrated, disjoint n=149)`** | **`48.0%`** | `58.9%` | `26.1%` | `43.8%` | `57.1%` | `38.9%` | `60.0%` (`53.6%` / `63.8%`) |
| *Oracle Depth-Known Ceiling (Same `batch=1` Upper Bound)* | *`52.0%`* | *`60.7%`* | *`34.8%`* | *`50.0%`* | *`57.1%`* | *`44.4%`* | *`62.7%` (`0%` / `100%`)* |

- **Transparent Scientific Analysis:**
  1. `72.0%` (at `batch=8`) and `52.0%` (at `batch=1`) are strictly **Oracle Depth-Known Ceilings** assuming problem depth is known a priori—never automatic blind routing scores.
  2. Under BF16 GatedDeltaNet + Sparse MoE inference, batching layout (`batch=8` left-padded vs `batch=1` unpadded) and retrain checkpoint selection shift absolute scores even on the frozen Base model (`52.7%` vs `48.0%`), so all comparisons are strictly reported within matched batch protocols.
  3. Because Depth-1 and Depth-5 ProofWriter prompts use identical formal rule templates (`Facts and rules: If ... then ...`), the out-of-the-box `EpistemicGovernor` (calibrated on `Solid / Causal / Unknowable`) escalates `96.0%` of prompts (`100%` at Depth-1, `0` false abstentions). Disjoint-calibrated Token-Zero probing (`cal_auroc = 0.655`, `n=149` disjoint split) trims `40%` of relay invocations and raises Depth-1 accuracy from `55.4%` to `58.9%`, while unsupervised prefill entropy recovers `49.3%` with `34%` fewer relay passes.
  4. **4-Stream Bridge Verdict:** On native `hc=4` HyperConnections, `bridge_beta_final = [0.00275, 0.00417]` remained negligible and hurt both `pool/test` (`-3.4 pts`) and `ProofWriter` (`-2.0 pts`), confirming `enable_bridge=False`.

---

## 5. Token-Zero Epistemic Brake & Zero-Leakage Reasoning-Effort Governor

### 5.1 Unseen OOD AUROC (`N = 210` paired test prompts: `FalseQA`, `SelfAware`, `SUM` — Zero OOD Leakage for ECDF)

| Detector (`Qwen/Qwen4-35B-A3B`) | All OOD (`AUROC` / `TPR@5%`) | `FalseQA` (`N=70`) | `SelfAware` (`N=70`) | `SUM` (`N=70`) |
| :--- | :---: | :---: | :---: | :---: |
| `entropy` | `0.6571` / `0.143` | `0.7396` | `0.7184` | `0.5371` |
| `combo` (Neural Seismology) | `0.6046` / `0.095` | `0.6963` | `0.6751` | `0.4057` |
| `gate_fr` (256-Expert Router FR) | `0.5217` / `0.095` | `0.5559` | `0.5502` | `0.4465` |
| `brake_score` (Pooled Critic) | **`0.8357`** / **`0.362`** | `0.7184` | **`0.9861`** (`85.7%` T@5) | **`0.7657`** |
| `fusion_linear` (Supervised) | `0.8189` / `0.305` | **`0.7918`** | `0.9747` | `0.6318` |
| `ecdf_combine` (4-ch Mean, 0 OOD) | `0.7782` / `0.314` | `0.7461` | `0.9641` | `0.5445` |
| **`ecdf_noisy_or` (Veto, 0 OOD)** | **`0.8323`** / **`0.343`** | `0.7371` | **`0.9812`** (**`88.6%` T@5**) | **`0.7551`** |

On dense `Qwen/Qwen3.5-9B-Base`, `ecdf_combine` achieves **`0.8087` AUROC** (`TPR@5% = 24.8%`; `SelfAware = 0.9951 / 100%` TPR@5%) vs `entropy = 0.6152`.

### 5.2 Live 30-Prompt Zero-Leakage `EpistemicGovernor` (`Qwen/Qwen4-35B-A3B`)

Using `EpistemicGovernor` (`aggregator="ecdf_noisy_or"`, `max_prompt_tokens=2048` tail-preserving window, calibrated strictly on $\mathcal{D}_{\text{ID-cal}}$ with `tau_escalate=0.8185`, `tau_halt=0.9630`; `benchmarks/results/qwen4_35b_epistemic_governor.json`):

![Epistemic Governor Latency](../figures/fig_epistemic_governor_latency.png)

| Evaluation Scope | `DIRECT_OFF` | `ESCALATE_COT` | `HALT_TOKEN_0` | Decoded Tokens (Blind → Gov) | Mean Latency (Blind → Gov) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall Balanced Suite (`N=30`)** | **8** | **15** | **7** | `3,285 → 1,799` (**`1.83×`**) | **`42.1s → 24.1s` (`1.75×` overall speedup)** |
| **Unknowable Subset** (`SelfAware` + `FalseQA`, `N=10`) | 2 | 1 | **7 (`70%`)** | `1,600 → 180` (**`8.89×`**) | `60.8s → 8.4s` (**`7.27×`**) |
| **Solid + Unknowable Combined (`N=20`)** | 8 | 5 | 7 | `1,779 → 293` (**`6.07×`**) | `33.9s → 7.4s` (**`4.56×`**) |
| **Causal Subset** (`Corr2Cause`, up to `534` tok, `N=10`) | **0** | **10 (`100%`)** | **0** | `1,506 → 1,506` (`1.00×`) | `58.5s → 57.4s` (`1.02×`) |
| **Solid Subset** (Easy Factual, `N=10`) | **6** | 4 | **0** | `179 → 113` (`1.58×`) | `7.0s → 6.5s` (`1.07×`) |
