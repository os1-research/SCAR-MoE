# SCAR-MoE: Surgical Counterfactual & Adaptive Relay

**Low-impact surgical site selection (`W-EMG + Live` safe rooms) inside frozen sparse Mixture-of-Experts models, modular lockable capability grafting (`aim_wemg_delta`), conditional multi-hop Latent Relay, and zero-leakage Token-Zero Epistemic Governance.**

Validated on `Qwen/Qwen4-35B-A3B` (full BF16 on local NVIDIA GB10), `Qwen/Qwen3.5-9B-Base`, and `allenai/OLMoE-1B-7B-0924-Instruct`.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Hugging Face Adapters](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-OS1HF%2FSCAR--MoE--Qwen4--35B--A3B-yellow)](https://huggingface.co/OS1HF/SCAR-MoE-Qwen4-35B-A3B)
[![Companion W-EMG](https://img.shields.io/badge/Companion-W--EMG%20(2026%20Preprint)-green)](https://github.com/os1-research/W-EMG)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)

---

## Architectural Overview

SCAR-MoE focuses on **localized, audited surgical intervention inside frozen MoE and dense SwiGLU models** rather than claiming a universal replacement for unconstrained fine-tuning. It attaches via non-invasive PyTorch forward hooks and combines four subsystems:

1. **Hybrid Live + W-EMG Safe-Room Selection (`scar_moe/wemg.py`, `scar_moe/atlas.py`):** Combines zero-inference Weight-Space Electromyography from our companion framework ([W-EMG, 2026 Preprint](https://github.com/os1-research/W-EMG))—analytical RMSNorm-sphere SwiGLU ceilings (`swiglu_sphere_ceiling`), output vocabulary `out_kurtosis`, and `router_kurtosis`—with a short `4,096`-token live calibration pass. Protects early scaffolding layers, `shared_expert`, `PLE` n-gram tables, and out-of-domain specialists that appear dormant during single-language calibration.
2. **Co-Locked Modular Organs (`organ_mode="aim_wemg_delta"`, `scar_moe/organs.py`, `scar_moe/model.py`):** Localizes trainable parameters to audited low-impact MoE rooms (`640` late-half experts) coupled with a co-locked `LockableAim` token-mixing circuit under a hard boolean gate $g_o \in \{0, 1\}$. Locking an organ while hooks remain mounted yields exact base restoration (`64/64` exact prediction parity on the validation suite; `max |Δlogit| = 0.0` on an independent `32`-token probe sequence), and `scar.inspect_organ()` decodes learned vocabulary targets straight from weights with zero forward passes.
3. **Conditional Latent Relay (`enable_bridge=False`, `scar_moe/relay.py`):** Replays late decoder layers `[l_start, l_end]` through a lightweight relay organ and scalar commit gain $\rho$, scaling multi-hop reasoning performance at higher deduction depths (`17/18 = 94.4%` vs `7/18 = 38.9%` for matched `PlainLoRA` on `ProofWriter` Depth-5 at `batch=8`).
4. **Zero-Token Epistemic Governor (`scar_moe/governor.py`, `scar_moe/eval/detectors.py`):** Evaluates prompts at **Token 0** (prefill only) via Pooled Critic + Entropy + micro-batched FP32 Neural Seismology (`angle`, `fr`, `combo`, continuous MoE `gate_fr`), calibrated strictly on well-posed in-distribution prompts (`IDTailCalibrator`, zero OOD leakage) with tail-preserving prompt windowing (`truncate_prompt_preserving_tail`).

- **Pretrained Qwen4-35B-A3B Adapters & Governor:** [OS1HF/SCAR-MoE-Qwen4-35B-A3B](https://huggingface.co/OS1HF/SCAR-MoE-Qwen4-35B-A3B)
- **Full Architecture Specification:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Full Qwen4-35B-A3B Benchmark Report:** [docs/BENCHMARKS_QWEN4_35B.md](docs/BENCHMARKS_QWEN4_35B.md)

---

## Verified Empirical Results (`Qwen/Qwen4-35B-A3B`)

All `Qwen/Qwen4-35B-A3B` evaluations ran in full BF16 (`65.26 GiB` resident text decoder + `38.19 GiB` bit-identical NVMe-sharded PLE n-gram table via `DiskShardNGramEmbedding` in `scar_moe/resource_guard.py`) on an NVIDIA GB10 workstation (`min MemAvailable = 29.88 GiB`, peak `65.0°C`, `0` thermal or memory faults across `813` guard heartbeats).

### 1. Safe-Room Wipe & Cross-Domain Protection (English Calibration $\to$ English / Arabic / Code)

Zeroing `640` experts (`32 / 256` per layer across Layers `20–39`) calibrated **strictly on `4,096` English Wikipedia tokens** and evaluated on contiguous `4,096`-token held-out English, Modern Standard Arabic, and multi-language Source Code (`Python + C++ + TypeScript`) corpora (`benchmarks/results/cross_domain_safe_room_ablation.json`):

![Safe-Room Wipe Ablation](figures/fig_safe_room_wipe_ablation.png)

| Wipe Selector (`640` experts, English-Only Calibration) | In-Domain English (`% ΔPPL`) | Out-of-Domain Arabic (`% ΔPPL`) | Out-of-Domain Code (`% ΔPPL`) |
| :--- | :---: | :---: | :---: |
| **`Random` (`3` seeds, mean $\pm$ std)** | `+6.52% ± 0.15%` | `+32.26% ± 20.04%` (`+7.5%` / `+32.7%` / `+56.6%`) | `+2.93% ± 0.39%` |
| **`W-EMG-Only` (`100%` Static, `0` Inference)** | `+8.01%` | `+11.48%` (`2.8×` safer than Random) | **`+0.80%`** (**`17.4×` safer than Live-Only**) |
| **`Live-Only` (`100%` English Live)** | `+0.20%` | `+0.97%` (`33.4×` safer than Random) | `+13.92%` *(OOD blindness on dormant code rooms)* |
| **`SCAR Hybrid` (`75%` EN Live + `25%` W-EMG)** | **`+0.03%`** (**`233×`** safer than Random) | **`+0.95%`** (**`34.1×`** safer than Random) | **`+10.51%`** (`-24.5%` damage vs `Live-Only`) |

- **Specialist Rescue Telemetry (`W-EMG` Veto):** Out of `640` experts targeted for deletion by English `Live-Only`, `SCAR Hybrid` rescued **`226` experts (`35.3%`)** whose static weight-space poles contain **`68` Arabic-script**, **`219` multilingual/CJK**, and **`19` code-syntax** specialists (e.g., Layer 30 Expert 30: `0.000` English live drive, `out_kurtosis = 29.5`, `.toFloat` pole).
- Across all three model families on in-domain clean prose: `Qwen4-35B-A3B` (`32/256` wipe: **`+0.18%`** vs `+5.83%` random = **`31.7×` safer**), `Qwen3.5-9B-Base` (`10%` neurons: **`+2.14%`** vs `+18.40%` random = **`8.6×` safer**), `OLMoE-1B-7B` (`8/64` wipe: **`+7.02%`** vs `+13.93%` random = **`2.0×` safer**).

### 2. Multi-Hop Reasoning (`ProofWriter`, `N = 150`) — Forced Relay vs. Blind Governor vs. Oracle Ceiling

![ProofWriter Multi-Hop Depth Scaling](figures/fig_proofwriter_depth_scaling.png)

**Panel A — Matched `batch=8` Multi-System Comparison (`benchmarks/results/qwen4_35b_deep_relay.json`):**

| System (`Qwen/Qwen4-35B-A3B`, `batch=8`) | Trainable Params | 15-Source `pool/test` | `ProofWriter` Overall | Depth 1 | Depth 2 | Depth 3 | Depth 4 | **Depth 5** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Model (off)` | `0` | `39.2%` | `52.7%` | `66.1%` | `39.1%` | `40.6%` | `57.1%` | `44.4%` |
| `PlainLoRA (matched r=11)` | `6.59M` | `61.7%` | `56.0%` | `66.1%` | `56.5%` | `53.1%` | `47.6%` | `38.9%` (`7/18`) |
| `SCAR Deep (enable_bridge=True)` | `5.59M` | `60.8%` | `59.3%` | `53.6%` | `47.8%` | `65.6%` | `71.4%` | `66.7%` |
| **`SCAR Forced Relay (enable_bridge=False)`** | **`6.77M`** | **`64.2%`** | **`61.3%`** | `37.5%` | **`65.2%`** | **`75.0%`** | **`71.4%`** | **`94.4%`** (`17/18`) |
| *Oracle Depth-Known Ceiling (Upper Bound — Depth Known a Priori)* | *`6.77M`* | *—* | *`72.0%`* | *`66.1%` (Base)* | *`65.2%`* | *`75.0%`* | *`71.4%`* | *`94.4%`* |

**Panel B — Strictly Blind Text-Only `EpistemicGovernor` Evaluation (`batch=1`, `N = 150`, Zero Depth Metadata; `benchmarks/results/proofwriter_blind_governed_evaluation.json`):**

| Routing Policy (Identical `batch=1` Protocol, Raw Prompt Text Only) | Overall Accuracy | Depth 1 (`n=56`) | Depth 2–5 (`n=94`) | Escalated to Relay |
| :--- | :---: | :---: | :---: | :---: |
| `Base Model (0 relay cycles)` | `48.0%` | `60.7%` | `40.4%` | `0.0%` (`0/150`) |
| `SCAR Forced Relay (2 relay cycles)` | `50.0%` | `55.4%` | `46.8%` | `100.0%` (`150/150`) |
| **`SCAR Blind Governor (Out-of-Box, Text-Only)`** | **`47.3%`** | `55.4%` | `42.6%` | `96.0%` (`144/150`, `0` abstains) |
| **`SCAR Blind Router (Unsupervised Entropy, 0 depth labels)`** | **`49.3%`** | `53.6%` | `46.8%` | `66.0%` (`99/150`, `-34%` relay passes) |
| **`SCAR Blind Governor (Depth-Calibrated on disjoint n=149, 0 test leakage)`** | **`48.0%`** | `58.9%` | `41.5%` | `60.0%` (`90/150`, `-40%` relay passes) |
| *Oracle Depth-Known Ceiling (Same `batch=1` Upper Bound)* | *`52.0%`* | *`60.7%`* | *`46.8%`* | *`62.7%` (`94/150`)* |

> **Honest Blind-Routing Finding:** Because ProofWriter Depth-1 and Depth-5 prompts share identical formal logic syntax (`Facts and rules: If ... then ...`), the out-of-the-box `EpistemicGovernor` (calibrated on `Solid / Causal / Unknowable`) escalates `96.0%` of prompts (`100%` at Depth-1) with `0` false abstentions. A disjoint-calibrated Token-Zero complexity probe achieves `cal_auroc = 0.655` (lifting Depth-1 back toward Base at `58.9%` while cutting `40%` of relay passes), and unsupervised prefill entropy recovers `49.3%` with `34%` fewer relay passes; closing the remaining gap to the **Oracle Depth-Known Ceiling** (`72.0%` at `batch=8`, `52.0%` at `batch=1`) purely at Token 0 remains an open problem.

### 3. Direct Classification (`Corr2Cause`), Lock Integrity & Token-Zero Epistemic Governor

![Organ vs LoRA Parity](figures/fig_organ_vs_lora_parity.png)

![Epistemic Governor Latency](figures/fig_epistemic_governor_latency.png)

| Benchmark (`Qwen/Qwen4-35B-A3B`) | Verified Result |
| :--- | :--- |
| **`Corr2Cause` Equal-Parameter Comparison (`3`-split mean)** | Base `51.1%` → **SCAR Organ (`4.73M`, `640` audited rooms): `67.8%`** (`val_loss 0.2850`, clean-prose PPL `-0.62%`) vs **unconstrained shared-pathway `PlainLoRA r=8` (`4.79M`): `71.4%`** (`val_loss 0.2915`, PPL `-1.02%`) — a transparent `+3.6` percentage-point accuracy advantage for unconstrained shared-pathway LoRA on direct classification, traded against SCAR's audited room localization and multi-hop Latent Relay scaling (`17/18` vs `7/18` at ProofWriter Depth-5). |
| **Mounted Lock-Integrity Verification (Two Independent Protocols)** | (1) **`64/64` exact prediction parity** with the unmodified base model on the held-out validation suite when `LockableAim` and surgical gates are locked while hooks remain mounted; (2) **`max |Δlogit| = 0.0`** verified on an independent `32`-token probe sequence while mounted and locked. (Note: `PlainLoRA.detach()` / PEFT `disable_adapter()` also restore base weights when deactivated; SCAR provides per-organ gating while mounted alongside zero-inference W-EMG weight readout: Layers 37–38 promote `['yes', 'Yes', '\tno']`.) |
| **Unseen OOD Detection (`FalseQA` + `SelfAware` + `SUM`, `0` OOD leakage)** | **`ecdf_noisy_or = 0.8323` AUROC** (`34.3%` TPR@5%, beating supervised linear fusion `0.8189`; **`SelfAware = 0.9812 / 88.6%` TPR@5%**), `brake_score = 0.8357`, vs `entropy = 0.6571`. |
| **Live 30-Prompt `EpistemicGovernor` (Zero Label Leakage)** | **`1.75×` overall balanced-suite speedup (`42.1s → 24.1s`)** across all `30` prompts (`Solid + Causal + Unknowable`), breaking down into **`7.27×` latency speedup (`8.89×` token reduction)** on the `10` unknowable prompts (`7/10` halted at Token 0), **`4.56×` speedup (`6.07×` token reduction)** across `Solid + Unknowable` combined (`33.9s → 7.4s`), and **`10/10` (`100%`)** causal escalation recall (`0/10` false halts). |

---

## Installation

```bash
git clone https://github.com/os1-research/SCAR-MoE.git
cd SCAR-MoE
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,data,benchmarks]"

# Run full CPU test suite (zero GPU required)
.venv/bin/python -m pytest tests/
```

---

## Quickstart

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen4MoeForCausalLM
from scar_moe import EpistemicGovernor, ScarMoE

# 1. Load frozen Qwen4-35B-A3B backbone & download pretrained SCAR-MoE organs
model = Qwen4MoeForCausalLM.from_pretrained("Qwen/Qwen4-35B-A3B", dtype=torch.bfloat16, device_map="auto").eval()
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)
bundle = snapshot_download("OS1HF/SCAR-MoE-Qwen4-35B-A3B")

# 2. Attach Hooked Side-Bank Causal Organ (exact I5=0.0e+00 lock isolation)
scar_causal = ScarMoE.from_pretrained(model, f"{bundle}/adapter_causal", attach=True).eval()
ids = tokenizer("Premise: ... Question: ...", return_tensors="pt")["input_ids"].to(model.device)

with scar_causal.session("core=logic", force_relay_mask=False):
    causal_out = model.generate(input_ids=ids, max_new_tokens=64, do_sample=False)

scar_causal.set_organ_locked("causal", True)
with scar_causal.session("core=logic", force_relay_mask=False):
    exact_base_out = model.generate(input_ids=ids, max_new_tokens=64, do_sample=False)  # 0.0e+00 diff

# Inspect learned causal tokens directly from weights (zero forward passes)
readout = scar_causal.inspect_organ("causal", tokenizer=tokenizer, top_k=5)
scar_causal.detach()

# 3. Token-Zero Epistemic Governor + Conditional Latent Relay
scar_critic = ScarMoE.from_pretrained(model, f"{bundle}/adapter_critic", attach=True).eval()
governor = EpistemicGovernor.load(f"{bundle}/epistemic_governor.json")

decision, signals = governor.evaluate_prompt(model, ids[0].tolist(), adapter=scar_critic)
if decision.abstain:
    print("[ABSTAIN: Epistemic Brake triggered at Token 0]")
else:
    with scar_critic.governed_session(decision):
        out = model.generate(input_ids=ids, max_new_tokens=160, do_sample=False)
```

---

## Citation

If you build upon SCAR-MoE or W-EMG, please cite:

```bibtex
@software{obaid2026scarmoe,
  author  = {Obaid, Hasan Hafedh},
  title   = {{SCAR-MoE}: Surgical Counterfactual and Adaptive Relay for Sparse-MoE and Dense Language Models},
  year    = {2026},
  url     = {https://github.com/os1-research/SCAR-MoE},
  license = {Apache-2.0}
}
```

Companion static weight-space tomography framework: **W-EMG** (`2026 Preprint`, [github.com/os1-research/W-EMG](https://github.com/os1-research/W-EMG)).

## License

Released under the [Apache License 2.0](LICENSE) by Hasan Hafedh Obaid (`hassan.h.obaid@gmail.com`).
