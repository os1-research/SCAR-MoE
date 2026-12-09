# SCAR-MoE — System Architecture & Solution Design

**Author:** Hasan Hafedh Obaid (`hassan.h.obaid@gmail.com`) — Independent Researcher  
**Target Backbones:** Sparse Mixture-of-Experts (`Qwen/Qwen4-35B-A3B`, `OLMoE`, `Qwen2/3-MoE`) and Dense SwiGLU (`Qwen/Qwen3.5`, `Qwen2/3`, `Llama`)  
**Companion Tomography Framework:** [W-EMG (2026 Preprint)](https://github.com/os1-research/W-EMG)  
**Pretrained Weights:** [OS1HF/SCAR-MoE-Qwen4-35B-A3B](https://huggingface.co/OS1HF/SCAR-MoE-Qwen4-35B-A3B)

---

## 1. Executive Summary

Standard parameter-efficient fine-tuning (LoRA / QLoRA) freezes base weights and supports adapter disabling/detachment, yet modifies representations globally across shared pathways when active. On frontier sparse-MoE and hybrid linear-attention models, **SCAR-MoE** focuses specifically on **low-impact surgical site selection (`W-EMG + Live` safe rooms), modular mounted-lockable capability grafting, conditional multi-hop Latent Relay, and Token-Zero epistemic compute gating**, addressing four operational gaps:

1. **Unlocalized Collateral Risk:** Shared-pathway updates and naive single-domain live pruning can perturb out-of-domain specialists (e.g., deleting dormant programming-syntax experts during English-only calibration).
2. **Mounted Per-Organ Gating & Weight Readout:** Fine-grained domain switching while hooks remain mounted, paired with zero-inference vocabulary tomography (`inspect_organ`).
3. **Blind Compute Allocation:** Reasoning-capable LLMs spend identical Chain-of-Thought (CoT) budgets on trivial factual queries, complex multi-hop problems, and ill-posed/unknowable questions.
4. **Prohibitive Local Memory Footprint:** Loading and adapting 35B+ MoE checkpoints (`>100 GiB` on disk) on unified-memory workstations causes dense-merge OOM kills and OS page-cache starvation.

**SCAR-MoE** addresses all four failure modes through five modular subsystems attached to a strictly frozen backbone:

1. **Hybrid Live + W-EMG Safe-Room Anatomy (`scar_moe/wemg.py`, `scar_moe/atlas.py`)**
2. **Co-Locked `aim_wemg_delta` Domain Organs (`scar_moe/organs.py`, `scar_moe/model.py`)**
3. **Conditional Deep Latent Relay (`enable_bridge=False`, `scar_moe/relay.py`)**
4. **Token-Zero Epistemic Governor & Adaptive Relay Controller (`scar_moe/governor.py`, `scar_moe/eval/detectors.py`)**
5. **Hardware-Safe Streaming Execution Engine (`scar_moe/resource_guard.py`)**

---

## 2. Backbone Abstraction (`scar_moe/backbone.py`)

`inspect_backbone(model)` extracts an immutable `BackboneInfo` descriptor without mutating base modules or polluting `state_dict`:

| Family ID | Representative Models | Sequence Mixers | MLP Topology | Residual Width | Protected Modules |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qwen4_moe` | `Qwen/Qwen4-35B-A3B` | Hybrid `linear_attn` (GatedDeltaNet) + `self_attn` | `E=256`, `top_k=8`, `I=512` + `shared_expert` | `hc_count * d` (`8192`) | `shared_expert`, `layers[1].ple`, `indexer` |
| `standard_moe` | `OLMoE-1B-7B`, `Qwen2Moe`, `Qwen3Moe` | `self_attn` (or hybrid) | `E=64..128`, `top_k=8` | `d` (`hc_count=1`) | `shared_expert` (if present) |
| `dense_swiglu` | `Qwen/Qwen3.5-9B`, `Qwen2`, `Qwen3`, `Llama` | Hybrid GatedDeltaNet + `self_attn`, or `self_attn` | Dense SwiGLU (`gate_proj`, `up_proj`, `down_proj`) | `d` (`hc_count=1`) | Partitioned via `DenseAtlas` |

- **Zero-Centered RMSNorm Compensation:** Automatically detects `(1 + w)` RMSNorm layers (`Qwen4MoeTextRMSNorm`, `Qwen3_5RMSNorm`, `GemmaRMSNorm`) and uses effective gain $\gamma_{\text{eff}} = 1 + w$ in all weight-space projections.
- **Token-Mixing Projection Targeting (`token_mixing_projections`):** Targets `("q_proj", "v_proj", "o_proj")` on attention layers and `("in_proj_qkv", "out_proj")` on GatedDeltaNet layers while unconditionally excluding `{"shared_expert", "shared_experts", "ple", "engram", "indexer"}`.
- **Early-Layer Scaffolding Protection (`safe_layer_min`):** All trainable components are restricted to the late decoder zone $l \in [l_{\text{start}}, L - 1]$ ($l_{\text{start}} = \lfloor L / 2 \rfloor$).

---

## 3. Forward Data Flow & Formal System Invariants

```text
Input Prompt Tokens x
  │
  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FROZEN EARLY BACKBONE: Layers 0 .. (l_start - 1)                        │
│  • 100% untouched weights (zero trainable parameters, zero hooks)       │
│  • Qwen4 PLE n-gram table served via bit-exact DiskShardNGramEmbedding  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Exact Hidden State Z^(l_start)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TOKEN-ZERO EPISTEMIC GOVERNOR (Prefill Only — Before Token 1 Decoded)   │
│  • Tail-preserving prompt windowing (`truncate_prompt_preserving_tail`) │
│  • Pooled Critic (`brake_score`) + Entropy + FP32 Neural Seismology     │
│  • `IDTailCalibrator` fitted strictly on D_ID-cal (Zero OOD Leakage)    │
│    ├─ score >= tau_halt      ──► HALT_TOKEN_0 (0 decoded tokens)        │
│    ├─ score <  tau_escalate  ──► DIRECT_OFF   (0 relay cycles, no CoT)  │
│    └─ otherwise              ──► ESCALATE_COT (full Latent Relay / CoT) │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LATE DECODER ZONE: Layers l_start .. (L - 1)   [Base Weights Frozen]    │
│                                                                         │
│  For each layer l in [l_start, L-1]:                                    │
│   1. Sequence Mixer (`self_attn` / `linear_attn`)                       │
│      └─ Co-Locked `LockableAim`: + g_o · (alpha_a / r_a) B_p (A_p x)    │
│   2. Frozen MoE / Dense SwiGLU MLP                                      │
│      └─ Co-Locked W-EMG Delta Side-Bank (safe rooms S_l only):          │
│         + g_o · (f_{W[S_l] + dW}(x) - f_{W[S_l]}(x))                    │
│   3. Conditional Latent Relay (l in [l_start, l_end], bridge=OFF):      │
│      └─ Context-replay cycles when escalated by `governed_session`      │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
                     Final Norm + LM Head ──► Logits
```

| Invariant | Mechanism | Verified Behavior |
| :--- | :--- | :--- |
| **Frozen Backbone** | Base parameters remain `requires_grad=False`; reversible in-place folding via `merge_graft_deltas()` / `unmerge_graft_deltas()`. | Enforced across full unit suite |
| **Identity Initialization** | $B_p = 0$ on `LockableAim` and $B_{\text{gu}}=0, B_d=0$ on W-EMG Delta, with Kaiming-uniform $A$ factors ensuring non-zero initial gradients. | `0.0e+00` initial logit drift |
| **Bitwise Lock Isolation** | Hard boolean short-circuit (`if organ.name in state.locked: return None`) inside both `_on_organ_aim` and `_organ_delta` while hooks remain mounted. | **`64/64` exact prediction parity** on validation suite; **`max \|Δlogit\| = 0.0`** on an independent `32`-token probe |
| **Bit-Exact Serialization** | `save_pretrained()` / `from_pretrained()` persist specs, room indices, W-EMG tensors, and weights in `.safetensors`. | **`0.00e+00`** round-trip diff |
| **Zero-Hook Static Folding** | Slice-sparse `<1.5 GiB` folding removes all forward hooks (`count_hooks(model) == 0`). | `95.9%` native speed on `Qwen3.5-9B`, `108.4%` on `Qwen4-35B-A3B` |
| **Hardware Headroom Guard** | `UnifiedMemoryGuard` enforces `>= 5%` of initial available RAM & disk, swap tripwire, and `< 82°C` thermal guard. | `813` heartbeats, `0` faults on 35B BF16 |

---

## 4. Hybrid Live + W-EMG Safe-Room Anatomy (`scar_moe/wemg.py`, `scar_moe/atlas.py`)

### 4.1 Zero-Inference Structural Tomography (`scan_anatomy`)
Built on static weight-space primitives from [W-EMG (2026 Preprint)](https://github.com/os1-research/W-EMG):

1. **Analytical SwiGLU RMSNorm-Sphere Ceiling (`swiglu_sphere_ceiling`):** Evaluates the exact 2D subspace maximum over 64 angles on $\|h\|_2 = \sqrt{d}$:
   $$a_{\text{sphere}} = \max_{\theta \in [0, 2\pi)} \left| \operatorname{SiLU}(a \cos\theta) \cdot b(\cos\phi\cos\theta + \sin\phi\sin\theta) \right|$$
   eliminating $\operatorname{SiLU}(-\infty)$ saddle traps when scoring SwiGLU capacity from weights alone.
2. **Vocabulary Sharpness (`out_kurtosis`):** Projects $\gamma_f \odot w_{\text{down}}$ onto chunked unembedding matrix $W_U$ (`vocab_chunk=8192`) and computes FP32 excess kurtosis $\kappa(v) = \mathbb{E}[(v-\mu)^4]/(\operatorname{Var}(v)^2 + 10^{-12}) - 3$.
3. **Micro-Batched MoE Streaming (`scan_moe_anatomy`):** Processes experts in batches of `16`, scanning all `40 × 256 = 10,240` experts of `Qwen4-35B-A3B` in `100.0s` with `< 1 GiB` transient RAM.

### 4.2 Live Residual-Drive Fusion (`graft_order`)
A brief `4,096`-token clean-prose pass (`measure_moe_live_drive` / `measure_dense_live_drive`) measures empirical output drive $D^{\text{live}}$ and routing frequency $F^{\text{live}}$, fused via stable normalized ranks $\operatorname{rank}(\cdot) \in [0, 1]$:

- **Sparse MoE (`MoEAtlas.graft_order`):**
  $$K_{\text{static}} = \operatorname{rank}\!\left(0.5\,\operatorname{rank}(\kappa_{\text{router}}) + 0.5\,\operatorname{rank}(\kappa_{\text{out}})\right)$$
  $$S_{\text{MoE}} = 0.60\,\operatorname{rank}(D^{\text{live}}) + 0.15\,\operatorname{rank}(F^{\text{live}}) + 0.25\,K_{\text{static}}$$
- **Dense SwiGLU (`DenseAtlas.graft_order`):**
  $$S_{\text{Dense}} = 0.75\,\operatorname{rank}(D^{\text{live}}) + 0.25\,\operatorname{rank}(\kappa_{\text{out}})$$

Lowest-ranked rooms are allocated as grafting slots. Post-training, `scar.inspect_organ()` projects learned $\Delta W_d$ through $\gamma_f$ and $W_U$ with zero forward passes to audit promoted/suppressed tokens and `specialist_overlap`.

---

## 5. Co-Locked Modular Organs & Slice-Sparse Weight Folding

Each `aim_wemg_delta` organ couples two co-locked circuits under binary gate $g_o \in \{0, 1\}$:
- **`LockableAim`:** $y_p(x) = W_p x + g_o \frac{\alpha_a}{r_a} B_{o,l,p}(A_{o,l,p} x)$ on token-mixing linear projections, regularized with exact $O(r^2 d)$ Gram Frobenius penalty $\mathcal{R}_{\text{aim}}$ (`scar.aim_reg_loss`, $\lambda_{\text{aim}} = 5\times 10^{-4}$).
- **W-EMG Safe-Room Delta Bank:** $\Delta_{\text{MLP}}(x) = g_o \left(f_{W[S_{o,l}] + \Delta W}(x) - f_{W[S_{o,l}]}(x)\right)$ on allocated safe experts/neurons.
- **Budget Parity (`match_param_budget`, `recommended_aim_fraction`):** Solves integer `(aim_rank, mlp_rank)` within `±2%` of target count; `aim_fraction="auto"` allocates `0.60` to `LockableAim` on ultra-sparse MoEs ($E \ge 128$) and `0.35` on moderate MoE / dense models.
- **Slice-Sparse Folding & MoE Routing Guardrails (`merge_graft_deltas`):**
  - Backs up only modified expert/neuron slices on CPU (`< 1.5 GiB` on 35B MoE vs `~90 GiB` dense).
  - On **dense SwiGLU** models, `merge_scope="all"` is exact up to BF16 rounding.
  - On **sparse MoE** models, `merge_scope="aim_only"` folds `LockableAim` exactly with zero routing drift, whereas `merge_scope="all"` folds side-bank expert deltas into dormant base router slots (converting active `core=<domain>` routing into base-router-gated routing and emitting an actionable `UserWarning` unless `warn_moe_routing=False`). Keep sparse MoE organs in **Hooked Side-Bank** mode for exact `core=<domain>` accuracy and dynamic bitwise locking.

---

## 6. Conditional Deep Latent Relay (`enable_bridge=False`)

For complex multi-hop reasoning, `scar_moe/relay.py` replays the late zone `[l_start, l_end]` using a W-EMG `relay_organ` and learned commit scale $\rho$. Across both single-stream (`hc=1`) and native 4-stream HyperConnection (`hc=4`, `Qwen4-35B-A3B`) backbones, an auxiliary inter-cycle bridge (`bridge_beta`) converged near zero (`[0.00275, 0.00417]`) and degraded multi-hop accuracy, establishing `enable_bridge=False` as the production default.

To prevent **Depth-1 Relay Overshoot** (unconditional multi-cycle replay degrading 1-hop factual answers), `scar.governed_session(decision)` binds relay execution directly to `EpistemicGovernor`: `DIRECT_OFF` forces `0` relay cycles (`mode="fast"`), while `ESCALATE_COT` enables `t_max` relay cycles and restores `config.t_max` cleanly on exit.

---

## 7. Token-Zero Epistemic Governor (`scar_moe/governor.py`, `scar_moe/eval/detectors.py`)

Before decoding Token 1, `EpistemicGovernor` extracts complementary signals from a tail-preserving prompt window (`truncate_prompt_preserving_tail(..., max_tokens=2048)` so questions and assistant turn headers are never chopped off):
- Pooled hidden-state critic (`brake_score` $\in [0, 1]$),
- Prefill predictive entropy (`entropy`),
- Micro-batched FP32 Neural Seismology (`seismic_probe`, `max_batch=2`): chord-form `geodesic_angle`, `fisher_rao_distance`, `combo`, and continuous late-layer MoE `gate_fr`.

`IDTailCalibrator` calibrates strictly on well-posed in-distribution prompts $\mathcal{D}_{\text{ID-cal}}$ (**zero OOD leakage**) via empirical probability-integral transforms $u_c(x) = \operatorname{ECDF}_{\text{ID}}(s_c(x)) \in (0, 1)$:
- **`ecdf_noisy_or`** (auto-selected on large sparse MoEs $E \ge 64$ or with `gate_fr`): $1 - \prod_c (1 - w_c u_c(x))$, preventing noisy router channels from diluting critic alarms.
- **`ecdf_combine`** (auto-selected on dense models): $\sum_c w_c u_c(x) / \sum_c w_c$.

Two ID-calibrated thresholds $(\tau_{\text{escalate}}, \tau_{\text{halt}})$ route prompts blindly into `DIRECT_OFF`, `ESCALATE_COT`, or `HALT_TOKEN_0`.

---

## 8. Portable Packaging & Local Unified-Memory Execution (`scar_moe/io.py`, `scar_moe/resource_guard.py`)

- **Adapter Package Layout:** Self-contained `.safetensors` directories (`adapter_config.json`, `expert_atlas.safetensors`, `wemg_anatomy.safetensors`, `latent_relay_bridge.safetensors`, `organ_falsifier.safetensors`, `organs/organ_<name>.safetensors`, `modeling_scar_hook.py`) plus JSON-serializable `epistemic_governor.json`.
- **Unified-Memory Streaming Engine (`scar_moe/resource_guard.py`):** `load_qwen4_streaming()` loads all 40 BF16 text decoder layers (`65.26 GiB`) directly onto GPU, evicts OS page cache after each shard via rootless `posix_fadvise(DONTNEED)`, serves the `38.19 GiB` read-only PLE n-gram table bit-identically via `os.pread()` (`DiskShardNGramEmbedding`, ~0 MB RAM), and monitors 5%-of-available RAM/disk reserves, swap drift, and GPU temperature (`2s` daemon) via `UnifiedMemoryGuard`.
