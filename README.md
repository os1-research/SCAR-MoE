# SCAR-MoE: Surgical Counterfactual & Adaptive Relay

**Frozen-backbone modular MoE surgery, Hybrid W-EMG safe-room grafting, Conditional Latent Relay, and Token-Zero Epistemic Governance for frontier sparse Mixture-of-Experts (`Qwen/Qwen4-35B-A3B`, `OLMoE`, `Qwen2/3-MoE`) and dense SwiGLU (`Qwen/Qwen3.5`, `Qwen2/3`, `Llama`) transformers.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Hugging Face Adapters](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-OS1HF%2FSCAR--MoE--Qwen4--35B--A3B-yellow)](https://huggingface.co/OS1HF/SCAR-MoE-Qwen4-35B-A3B)
[![Companion W-EMG](https://img.shields.io/badge/Companion-W--EMG%20(2026%20Preprint)-green)](https://github.com/os1-research/W-EMG)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)

---

## Architectural Overview

SCAR-MoE attaches to any frozen PyTorch causal LM through non-invasive forward hooks and introduces four coupled architectural mechanisms:

1. **Hybrid Live + W-EMG Safe-Room Anatomy (`scar_moe/wemg.py`, `scar_moe/atlas.py`):** Combines zero-inference Weight-Space Electromyography from our companion framework ([W-EMG, 2026 Preprint](https://github.com/os1-research/W-EMG))—exact analytical RMSNorm-sphere ceilings (`swiglu_sphere_ceiling`), output vocabulary kurtosis (`out_kurtosis`), and router kurtosis—with a brief `4,096`-token live residual-drive calibration pass. Identifies the safest late-layer grafting slots while strictly protecting early scaffolding layers, `shared_expert`, and `PLE` n-gram tables.
2. **Orthogonal `LockableAim` + Hooked `Side-Bank` Organs (`organ_mode="aim_wemg_delta"`, `scar_moe/organs.py`, `scar_moe/model.py`):** Pairs a low-rank token-mixing circuit (`LockableAim`) with a W-EMG-localized residual-delta side-bank (`f_{W+\Delta W}(x) - f_W(x)`) behind a hard boolean lock $g_o \in \{0, 1\}$. Locking an organ short-circuits with **exact `0.0e+00` logit drift (`0/64` changed predictions)**; `scar.inspect_organ()` decodes learned vocabulary targets straight from weights with zero forward passes; `scar.merge_graft_deltas()` provides reversible `<1.5 GiB` slice-sparse folding (`0` hooks, exact on dense SwiGLU, with `merge_scope="aim_only"` and explicit MoE routing guardrails).
3. **Conditional Latent Relay (`enable_bridge=False`, `scar_moe/relay.py`):** Replays the late decoder zone `[l_start, l_end]` through a lightweight relay organ and scalar commit gain $\rho$ to scale multi-hop reasoning with problem depth. Driven dynamically by `scar.governed_session(decision)` so 1-hop factual queries execute `0` relay cycles (preserving `66.1%` Depth-1 accuracy without over-thinking) while complex multi-hop prompts activate full Latent Relay (`94.4%` at Depth 5).
4. **Zero-Token Epistemic Governor (`scar_moe/governor.py`, `scar_moe/eval/detectors.py`):** Evaluates prompts at **Token 0** (prefill only) via Pooled Critic + Entropy + micro-batched FP32 Neural Seismology (`angle`, `fr`, `combo`, continuous MoE `gate_fr`), calibrated strictly on well-posed in-distribution prompts (`IDTailCalibrator`, zero OOD leakage). Automatically selects `ecdf_noisy_or` on large sparse MoEs and `ecdf_combine` on dense models, preserves prompt tails (`truncate_prompt_preserving_tail`), halts unknowable prompts at Token 0, and allocates compute across `DIRECT_OFF`, `ESCALATE_COT`, and `HALT_TOKEN_0`.

- **Pretrained Qwen4-35B-A3B Adapters & Governor:** [OS1HF/SCAR-MoE-Qwen4-35B-A3B](https://huggingface.co/OS1HF/SCAR-MoE-Qwen4-35B-A3B)
- **Full Architecture Specification:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Full Qwen4-35B-A3B Benchmark Report:** [docs/BENCHMARKS_QWEN4_35B.md](docs/BENCHMARKS_QWEN4_35B.md)

---

## Verified Empirical Results (`Qwen/Qwen4-35B-A3B`)

All `Qwen/Qwen4-35B-A3B` experiments were executed in full BF16 (`65.26 GiB` resident text decoder + `38.19 GiB` bit-identical NVMe-sharded PLE n-gram table via `DiskShardNGramEmbedding` in `scar_moe/resource_guard.py`) on an NVIDIA GB10 workstation (`min MemAvailable = 29.88 GiB`, peak `65.0°C`, `0` thermal or memory faults across `813` guard heartbeats).

### 1. Hybrid Live + W-EMG Safe-Room Wipe Ablation (**31.7× Safer than Random**)

![Safe-Room Wipe Ablation](figures/fig_safe_room_wipe_ablation.png)

| Backbone | Late-Half Wipe | **Hybrid Live + W-EMG** | Static W-EMG Only | Random Routed | Top Live Specialists | Safety vs. Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen4-35B-A3B`** (`256` experts) | `16 / 256` | **`-0.02%`** | `+4.11%` | `+3.03%` (3 seeds) | `+31.07%` | **No degradation** |
| **`Qwen/Qwen4-35B-A3B`** (`256` experts) | `32 / 256` | **`+0.18%`** | `+7.83%` | `+5.83%` (3 seeds) | `+50.17%` | **31.7× safer** |
| **`Qwen/Qwen3.5-9B-Base`** (dense SwiGLU) | `10%` neurons | **`+2.14%`** | `+49.22%` | `+18.40%` | `+633.86%` | **8.6× safer** |
| **`allenai/OLMoE-1B-7B`** (`64` experts) | `8 / 64` | **`+7.02%`** | `+13.35%` | `+13.93%` | `+78.19%` | **2.0× safer** |

### 2. Multi-Hop Reasoning Depth Scaling (`ProofWriter` & 15-Source `pool/test`)

![ProofWriter Multi-Hop Depth Scaling](figures/fig_proofwriter_depth_scaling.png)

| System (`Qwen/Qwen4-35B-A3B`) | Trainable Params | 15-Source `pool/test` | `ProofWriter` Overall | Depth 1 | Depth 2 | Depth 3 | Depth 4 | **Depth 5** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B Base (off)` | `0` | `39.2%` | `52.7%` | `66.1%` | `39.1%` | `40.6%` | `57.1%` | `44.4%` |
| `PlainLoRA (matched r=11)` | `6.59M` | `61.7%` | `56.0%` | `66.1%` | `56.5%` | `53.1%` | `47.6%` | `38.9%` |
| `SCAR Deep (enable_bridge=True)` | `5.59M` | `60.8%` | `59.3%` | `53.6%` | `47.8%` | `65.6%` | `71.4%` | `66.7%` |
| **`SCAR Deep (enable_bridge=False)`** | **`6.77M`** | **`64.2%`** | **`61.3%`** | `37.5%` | **`65.2%`** | **`75.0%`** | **`71.4%`** | **`94.4%`** |
| **`SCAR Deep + Governor Relay Gating`** | **`6.77M`** (`0` retrain) | **`64.2%`** | **`72.0%`** | **`66.1%`** | **`65.2%`** | **`75.0%`** | **`71.4%`** | **`94.4%`** |

### 3. Modular Organ (`aim_wemg_delta`) Parity, Exact Lock Isolation & Zero-Token Governor

![Organ vs LoRA Parity](figures/fig_organ_vs_lora_parity.png)

![Epistemic Governor Latency](figures/fig_epistemic_governor_latency.png)

| Benchmark (`Qwen/Qwen4-35B-A3B`) | Key Verified Measurement |
| :--- | :--- |
| **Causal Organ (`Corr2Cause` 3-split mean)** | Base `51.1%` → **SCAR `67.8%`** (`val_loss 0.2850`), collateral clean-prose PPL **`-0.62%`**, **`I5 = 0/64` (`0.0e+00` logit diff)** when locked, zero-inference weight readout decodes `['yes', 'Yes', '\tno']` at Layers 37–38 |
| **Unseen OOD Detection (`FalseQA` + `SelfAware` + `SUM`, `0` OOD leakage)** | **`ecdf_noisy_or = 0.8323` AUROC** (`34.3%` TPR@5%, beating supervised linear fusion `0.8189`; **`SelfAware = 0.9812 / 88.6%` TPR@5%**), `brake_score = 0.8357`, vs `entropy = 0.6571` |
| **Live 30-Prompt `EpistemicGovernor` (Zero Label Leakage)** | **`10/10` (`100%`)** causal escalation recall (**`0/10`** false halts), **`7/10` (`70%`)** unknowable Token-0 abstention (**`8.89×` token reduction / `7.27×` latency speedup** on unknowables), **`4.56×` speedup (`33.9s → 7.4s`) & `6.07×` token reduction** on Solid+Unknowable |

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
