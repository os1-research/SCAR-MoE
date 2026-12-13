"""Router interceptor: one forward hook per `layer.mlp.gate`, used in pass 0 only ."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

RecordFn = Callable[[int, Tensor, Tensor, Tensor], None]


@dataclass
class RouterContext:
    """What the hook should do for one router call.

    bias:   additive logit bias, `(N, E)` or `(E,)`; may hold `-inf` exclusions. `None` leaves routing untouched.
    record: callback receiving `(layer_idx, indices, scores, logits)` of the effective routing.
    """

    bias: Tensor | None = None
    record: RecordFn | None = None


ContextResolver = Callable[[int, Tensor], RouterContext | None]


def route(
    logits: Tensor, top_k: int, norm_topk_prob: bool = True, bias: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """`(logits, scores, indices)` with the arithmetic of `Qwen4MoeTextTopKRouter.forward` plus a logit bias.

    The softmax and the renormalisation run in float32 and the scores are cast back to the logits dtype, exactly
    like the base router, so a zero (or absent) bias reproduces the base tuple bit for bit. `top_k` may be smaller
    than the router's own value (split fork): the returned tensors then simply have fewer slots.
    """
    work = logits
    if bias is not None:
        work = logits.float() + bias.to(device=logits.device, dtype=torch.float32)
    probs = F.softmax(work, dtype=torch.float, dim=-1)
    top_value, indices = torch.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        top_value = top_value / top_value.sum(dim=-1, keepdim=True)
    scores = top_value.to(logits.dtype)
    return (work.to(logits.dtype) if bias is not None else logits), scores, indices


class RouterInterceptor:
    """Installs the router hooks and dispatches every router call to the current context.

    `context` is a static `RouterContext` applied to every call, a resolver `(layer_idx, logits) ->
    RouterContext | None`, or `None`. Without an active bias the hook returns `None`, so the base tuple is passed
    through untouched. The relay never goes through these hooks: it re-implements the MoE block (A1).
    """

    def __init__(self, routers: Sequence[nn.Module | None]) -> None:
        self._routers = tuple(routers)
        self._handles: list[RemovableHandle] = []
        self.context: RouterContext | ContextResolver | None = None

    @property
    def installed(self) -> bool:
        return bool(self._handles)

    def install(self) -> None:
        if self._handles:
            raise RuntimeError("router interceptor is already installed")
        for index, router in enumerate(self._routers):
            if router is not None:
                self._handles.append(router.register_forward_hook(partial(self._hook, index)))

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _hook(
        self, layer_idx: int, module: nn.Module, args: tuple, output: tuple[Tensor, Tensor, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor] | None:
        source = self.context
        if source is None:
            return None
        logits, scores, indices = output
        context = source if isinstance(source, RouterContext) else source(layer_idx, logits)
        if context is None:
            return None
        result = None
        if context.bias is not None:
            result = route(logits, module.top_k, module.norm_topk_prob, context.bias)
            logits, scores, indices = result
        if context.record is not None:
            context.record(layer_idx, indices, scores, logits)
        return result
