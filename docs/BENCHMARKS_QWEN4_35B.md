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

## 2. Hybrid Live + W-EMG Safe-Room Wipe Ablation

Held-out clean-prose perplexity increase (`%` — lower is safer) when zeroing late-half experts/neurons (`benchmarks/results/qwen4_35b_atlas_wipe.json`, `qwen35_9b_validation.json`, `olmoe_1b_7b_validation.json`):

![Safe-Room Wipe Ablation](../figures/fig_safe_room_wipe_ablation.png)

| Backbone (Late-Half Scope) | Wipe Ratio | **Hybrid Live + W-EMG** | Static W-EMG Only | Random Routed | Top Live Specialists | Safety vs. Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen4-35B-A3B`** (`L20–39`, `256` experts) | `16 / 256` (6.25%) | **`-0.02%`** | `+4.11%` | `+3.03%` (3 seeds) | `+31.07%` | **No degradation** |
| **`Qwen/Qwen4-35B-A3B`** (`L20–39`, `256` experts) | `32 / 256` (12.5%) | **`+0.18%`** | `+7.83%` | `+5.83%` (3 seeds) | `+50.17%` | **31.7× safer** |
| **`Qwen/Qwen3.5-9B-Base`** (`L16–31`, dense SwiGLU) | `10%` neurons | **`+2.14%`** | `+49.22%` | `+18.40%` | `+633.86%` | **8.6× safer** |
| **`allenai/OLMoE-1B-7B`** (`L8–15`, `64` experts) | `8 / 64` (12.5%) | **`+7.02%`** | `+13.35%` | `+13.93%` | `+78.19%` | **2.0× safer** |
| **`allenai/OLMoE-1B-7B`** (`L8–15`, `64` experts) | `16 / 64` (25.0%) | **`+20.60%`** | `+49.13%` | `+30.70%` | `+297.76%` | **1.5× safer** |

- Full `10,240`-expert W-EMG scan on `Qwen4-35B-A3B` completed in **`100.0s`**, followed by `4,096`-token live drive calibration in **`24.5s`**.

---

## 3. Co-Locked Modular Organ (`aim_wemg_delta`) vs. Parameter-Matched `PlainLoRA`

Evaluated on `Corr2Cause` (`Test`, `Paraphrased`, `Renamed`) with equal parameter budgets (`benchmarks/results/qwen4_35b_organ_vs_lora.json`):

![Organ vs LoRA Parity](../figures/fig_organ_vs_lora_parity.png)

| Model | Method | Params | Test | Paraphrased | Renamed | 3-Split Mean | Clean-Prose PPL Drift | Locked Isolation | Merged Hooks / Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | Frozen Base (`off`) | `0` | `50.0%` | `57.5%` | `45.8%` | `51.1%` | `0.00%` | — | `19.36 tok/s` (`b=8`) |
| **`Qwen4-35B-A3B`** | **SCAR (`aim_wemg_delta`)** | `4.73M` | `67.5%` | `67.5%` | `68.3%` | **`67.8%`** (`val 0.285`) | **`-0.62%`** | **`0/64` (`0.0e+00`)** | **`0` hooks / `108.4%`** (`20.99 tok/s`) |
| **`Qwen4-35B-A3B`** | `PlainLoRA r=8` | `4.79M` | `70.8%` | `72.5%` | `70.8%` | `71.4%` (`val 0.292`) | `-1.02%` | Un-lockable | — |
| **`Qwen3.5-9B-Base`** | **SCAR (`aim_wemg_delta`)** | `2.27M` | `58.3%` | **`60.8%`** | `53.3%` | **`57.5%`** | **`+6.21%`** | **`0/64` (`0.0e+00`)** | **`0` hooks / `95.9%`** (`233.6 tok/s`) |
| **`Qwen3.5-9B-Base`** | `PlainLoRA r=5` | `2.29M` | `60.8%` | `56.7%` | `54.2%` | `57.2%` | `+9.33%` | Un-lockable | — |
| **`OLMoE-1B-7B`** | **SCAR (`aim_wemg_delta`)** | `3.74M` | `52.5%` | `61.7%` | `60.8%` | **`58.3%`** | **`-7.30%`** | Hooked Side-Bank | — |

- **Zero-Inference Weight Readout (`scar.inspect_organ` on `Qwen4-35B-A3B`):** Layer 37 promoted tokens `['yes', 'Yes', '\tno', '_yes', '-No']` (`specialist_overlap = 0.112`); Layer 38 promoted tokens `['Yes', ' yes', ' Yes', '.', 'yes']` (`specialist_overlap = 0.130`).
- **Sparse MoE Deployment Guidance:** Folding side-bank expert deltas into dormant slots of a 256-expert MoE without modifying `router.gate` converts an always-on side-bank into a base-router-gated expert (`max_logit_diff_vs_hooked = 6.375`). Keep sparse MoE organs in **Hooked Side-Bank** mode (`19.39 tok/s` vs `19.36 tok/s` base — `100.2%` speed on GB10) for exact `core=<domain>` accuracy and dynamic `0.0e+00` locking, or use `merge_scope="aim_only"` for exact linear projection folding.

---

## 4. Deep Latent Relay & 4-Stream HyperConnection Bridge Ablation (`Qwen/Qwen4-35B-A3B`)

Evaluated on the 15-source reasoning `pool/test` (`N=120`) and `ProofWriter` depth generalization (`N=150`, Depths `1–5`; `benchmarks/results/qwen4_35b_deep_relay.json`):

![ProofWriter Depth Scaling](../figures/fig_proofwriter_depth_scaling.png)

| System | Trainable Params | 15-Source `pool/test` | `ProofWriter` Overall | Depth 1 (`n=56`) | Depth 2 (`n=23`) | Depth 3 (`n=32`) | Depth 4 (`n=21`) | **Depth 5 (`n=18`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B Base (off)` | `0` | `39.2%` | `52.7%` | `66.1%` | `39.1%` | `40.6%` | `57.1%` | `44.4%` |
| `PlainLoRA (matched r=11)` | `6,589,440` | `61.7%` | `56.0%` | `66.1%` | `56.5%` | `53.1%` | `47.6%` | `38.9%` |
| `SCAR Deep (enable_bridge=True)` | `5,591,155` | `60.8%` | `59.3%` | `53.6%` | `47.8%` | `65.6%` | `71.4%` | `66.7%` |
| **`SCAR Deep (enable_bridge=False)`** | **`6,766,705`** | **`64.2%`** | **`61.3%`** | `37.5%` | **`65.2%`** | **`75.0%`** | **`71.4%`** | **`94.4%`** |
| **`SCAR Deep + Governor Relay Gating`** | **`6,766,705`** | **`64.2%`** | **`72.0%`** | **`66.1%`** | **`65.2%`** | **`75.0%`** | **`71.4%`** | **`94.4%`** |

- **Multi-Hop Scaling:** `PlainLoRA` degrades monotonically with depth (`66.1% → 38.9%`), whereas `SCAR Deep` climbs to **`94.4%` (`17/18`) at Depth 5 (`+55.6 pts` over LoRA)**.
- **Zero-Retrain Relay Gating:** Routing 1-hop `DIRECT_OFF` queries with `0` relay cycles via `scar.governed_session(decision)` preserves `66.1%` at Depth 1 while keeping `75.0%–94.4%` on Depths `2–5`, lifting overall `ProofWriter` accuracy from `61.3%` to **`72.0%`** (`+16.0 pts` over LoRA).
- **4-Stream Bridge Verdict:** Even on native `hc=4` HyperConnections, `bridge_beta_final = [0.00275, 0.00417]` remained negligible and hurt both benchmarks (`-3.4 pts` on `pool/test`, `-2.0 pts` on `ProofWriter`), confirming `enable_bridge=False`.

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

| Query Category (`N=10` each) | `DIRECT_OFF` | `ESCALATE_COT` | `HALT_TOKEN_0` | Decoded Tokens (Blind → Gov) | Mean Latency (Blind → Gov) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Solid** (Easy Factual) | **6** | 4 | **0** | `179 → 113` (**`1.58×`**) | `7.0s → 6.5s` (`1.07×`) |
| **Causal** (`Corr2Cause`, up to `534` tok) | **0** | **10 (`100%`)** | **0** | `1,506 → 1,506` (`1.00×`) | `58.5s → 57.4s` (`1.02×`) |
| **Unknowable** (`SelfAware` + `FalseQA`) | 2 | 1 | **7 (`70%`)** | `1,600 → 180` (**`8.89×`**) | `60.8s → 8.4s` (**`7.27×`**) |
| **Solid + Unknowable Combined (`N=20`)** | **8 / 20** | 5 / 20 | **7 / 20** | **`6.07×` token reduction** | **`4.56×` speedup (`33.9s → 7.4s`)** |
