"""A faster experts forward for decoding steps: `padded_bmm`.

Transformers' default implementation (`grouped_mm`) sorts the (token, expert) pairs by expert and runs one grouped
GEMM over all experts. That is the right shape for long sequences, but in a decoding step there are a few rows per
expert and the per-group overhead of the kernel dominates (measured on the real model: 80% of a step). Here the
sorted rows are scattered into a zero-padded `(experts, rows per expert, d)` block and each projection is a single
batched GEMM. Everything else - the sort, the gate, the float32 weighted sum - is the library's own code path, so
the result differs from `grouped_mm` only by the rounding of the matrix products.

`install()` registers the implementation under the name `padded_bmm`; a model selects it with
`model.set_experts_implementation("padded_bmm")`. Calls with many rows per expert (prompt passes, training) are
handed to `grouped_mm` unchanged, as are calls that need a gradient.

Kernel-side tooling like `rt.py`: it uses internals of `transformers.integrations.moe` (checked with 5.26.0), which
is why it lives here and not in the `scar_moe.eval` package. A driver loads it by path (see `benchmarks/evaluate_qwen4_scar.py`).
Measured on the real model (RTX PRO 6000, bf16): one layer at 96 rows 3.1 ms -> 1.4 ms; greedy decoding of six
prompts identical to the library's decode path over 48 tokens; 96 rows 287 -> 915 tokens/s on short prompts.
"""

from __future__ import annotations

import torch

NAME = "padded_bmm"
MAX_ROWS_PER_EXPERT = 96  # above this the padding costs more than the grouped kernel's overhead
MAX_PAIRS = 16384


def padded_bmm_experts_forward(
    self: torch.nn.Module, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    from transformers.integrations import moe

    num_tokens, num_top_k = top_k_index.shape
    grad = torch.is_grad_enabled() and (hidden_states.requires_grad or self.gate_up_proj.requires_grad)
    simple = self.has_gate and not self.has_bias and not self.is_transposed and not self.has_post_expert_norm
    if grad or not simple or self._is_expert_parallel or num_tokens * num_top_k > MAX_PAIRS or num_tokens == 0:
        return moe.grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    expert_ids, perm = torch.sort(top_k_index.reshape(-1))
    counts = torch.bincount(expert_ids, minlength=self.num_experts)
    width = int(counts.max())
    if width > MAX_ROWS_PER_EXPERT:
        return moe.grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    slot = torch.arange(expert_ids.numel(), device=expert_ids.device) - (torch.cumsum(counts, 0) - counts)[expert_ids]
    weight = self.gate_up_proj
    block = hidden_states.new_zeros(self.num_experts, width, hidden_states.shape[-1], dtype=weight.dtype)
    block[expert_ids, slot] = hidden_states[perm // num_top_k].to(weight.dtype)
    out = torch.bmm(block, weight.transpose(1, 2))  # (E, width, 2 * intermediate)
    out = self._apply_gate(out)  # (E, width, intermediate)
    out = torch.bmm(out, self.down_proj.transpose(1, 2))  # (E, width, d)
    rows = moe._unsort(out[expert_ids, slot], perm)  # (S, d), in token order
    summed = moe._weighted_sum(rows.view(num_tokens, num_top_k, -1), top_k_weights.reshape(num_tokens, num_top_k))
    return summed.to(hidden_states.dtype)


def install() -> str:
    """Register `padded_bmm` with transformers' experts interface (idempotent); returns the name."""
    from transformers.integrations import moe

    moe.ALL_EXPERTS_FUNCTIONS.register(NAME, padded_bmm_experts_forward)
    return NAME
