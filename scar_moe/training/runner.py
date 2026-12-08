"""Runners: the two ways of running the backbone for a batch, and the on-disk cache of trunk states.

Nothing in SCAR-MoE acts below `l_start`, so the state entering that layer depends on the frozen backbone alone.
`capture_trunk` computes it once by stopping the model's own forward at layer `l_start`; `CachedTrunkRunner` then
runs only `layers[l_start:]`, the stream mixer and the LM head (about 0.3 s instead of several seconds per batch on
the real model). `FullRunner` is the plain forward. Both produce the same results and drive an attached adapter the
same way, so every training stage takes either.

A runner offers three depths of forward, in order of cost:

- `runner(batch, zone_only=True)` / `runner.adapter_outputs(batch)`: up to the end of the relay zone only, where
  the adapter has already published `D_clash`, the gate outputs and the telemetry (organ training, anchors, probes);
- `runner.lazy_logits(batch)`: the final hidden state with the LM head applied lazily, row chunk by row chunk, to
  the positions a loss asks for. This is what training on the real model uses: `(B*T, V)` logits (about 2 GB for
  16 x 256 tokens, before autograd) do not fit beside 33 GB of weights on a 40 GB card;
- `runner(batch)`: the full logits tensor, for small inputs.
"""

from __future__ import annotations

import json
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ..backbone import attached_adapter, inspect_backbone, module_device
from ..config import default_zone
from .batches import Batch, lm_targets, valid_mask
from .chunked import DEFAULT_CHUNK, LazyLogits, token_entropy, token_nll

if TYPE_CHECKING:
    from ..model import ScarMoE, ScarOutputs

_NOT_LAYER_KWARGS = frozenset({"cache", "past_key_values", "hidden_states"})


class _StopForward(Exception):
    """Raised by a hook to leave the model's forward once the wanted layer has been reached."""


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_to_device(item, device) for item in value)
    return value


def input_device(model: nn.Module) -> torch.device:
    """Device the token ids must be on (the input embedding's, also under an accelerate device map)."""
    embedding = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    return module_device(embedding if isinstance(embedding, nn.Module) else model)


def default_l_start(model: nn.Module) -> int:
    """`l_start` of the attached adapter, or the default zone start for the depth of the backbone."""
    adapter = attached_adapter(model)
    if adapter is not None:
        return int(adapter.config.l_start)
    return default_zone(inspect_backbone(model).num_layers)[0]


@dataclass
class TrunkState:
    """The state entering decoder layer `l_start` and the keyword arguments the layers were called with."""

    hidden: Tensor  # (B, T, hc * d), detached, in the backbone dtype
    layer_kwargs: dict[str, Any]  # position embeddings, masks, PLE ids, ...: everything but the cache
    l_start: int

    def to(self, device: torch.device | str) -> TrunkState:
        device = torch.device(device)
        return TrunkState(self.hidden.to(device), _to_device(self.layer_kwargs, device), self.l_start)


def capture_trunk(
    model: nn.Module, input_ids: Tensor, attention_mask: Tensor | None = None, l_start: int | None = None
) -> TrunkState:
    """Run the model's own forward up to (not including) layer `l_start` and return the state that enters it.

    The forward is cut short by a pre-hook that raises a private exception, so layers `>= l_start` cost nothing.
    The state is what a full forward computes under the active control session: with an attached adapter whose
    lower-zone masks have been calibrated, an explicit-domain session is therefore baked into it.
    """
    info = inspect_backbone(model)
    l_start = default_l_start(model) if l_start is None else int(l_start)
    if not 0 <= l_start < info.num_layers:
        raise ValueError(f"l_start={l_start} is outside the {info.num_layers} decoder layers")
    captured: dict[str, Any] = {}

    def grab(module: nn.Module, args: tuple, kwargs: dict[str, Any]) -> None:
        hidden = args[0] if args else kwargs["hidden_states"]
        captured["hidden"] = hidden.detach()
        captured["kwargs"] = {key: value for key, value in kwargs.items() if key not in _NOT_LAYER_KWARGS}
        raise _StopForward

    device = input_device(model)
    mask = None if attention_mask is None else attention_mask.to(device)
    # Prepended: the state is taken before any other pre-hook of the layer (the adapter's included) can run.
    handle = info.layers[l_start].register_forward_pre_hook(grab, prepend=True, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=input_ids.to(device), attention_mask=mask, use_cache=False)
    except _StopForward:
        pass
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError(f"the forward of {type(model).__name__} never reached decoder layer {l_start}")
    return TrunkState(captured["hidden"], captured["kwargs"], l_start)


class Runner(ABC):
    """Runs the backbone for a batch (`input_ids`, `attention_mask`, ...), with whatever adapter is attached.

    `grad` (constructor default, overridable per call) chooses between `torch.no_grad()` and a forward that
    builds the autograd graph of the adapter parameters that are trainable.
    """

    def __init__(self, model: nn.Module, grad: bool = False) -> None:
        self.model = model
        self.info = inspect_backbone(model)
        self.grad = grad
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        head = getattr(model, "lm_head", None) if head is None else head
        self.lm_head = head if isinstance(head, nn.Module) else None

    @property
    def adapter(self) -> ScarMoE | None:
        """The adapter attached to the model right now, if any."""
        return attached_adapter(self.model)

    @property
    def l_end(self) -> int:
        """Last layer of the relay zone: the attached adapter's, or the default zone of the backbone's depth."""
        adapter = self.adapter
        return int(adapter.config.l_end) if adapter is not None else default_zone(self.info.num_layers)[2]

    def __call__(self, batch: Batch, *, grad: bool | None = None, zone_only: bool = False) -> Tensor:
        """Next-token logits `(B, T, V)` in the backbone dtype.

        With `zone_only` the forward ends after layer `l_end` and the residual state leaving it, `(B, T, hc*d)`, is
        returned instead: with an active adapter that is the committed state, and `scar.last_outputs` is complete.
        """
        with torch.set_grad_enabled(self.grad if grad is None else grad):
            return self._states(batch, self.l_end) if zone_only else self._logits(batch)

    def lazy_logits(self, batch: Batch, *, grad: bool | None = None) -> LazyLogits:
        """The final hidden state `(B, T, d)` paired with the LM head; no logits are computed yet."""
        with torch.set_grad_enabled(self.grad if grad is None else grad):
            return LazyLogits(self._states(batch, None), self._head())

    def adapter_outputs(self, batch: Batch, *, grad: bool | None = None) -> ScarOutputs:
        """Run the model only as far as the end of the relay zone and return what the adapter published.

        For objectives that need no logits (gate, clash scores) this skips the layers above the zone and the LM
        head, and with `grad=True` builds no graph through them.
        """
        scar = self.adapter
        if scar is None:
            raise RuntimeError("no SCAR-MoE adapter is attached to the model of this runner")
        self(batch, grad=grad, zone_only=True)
        outputs = scar.last_outputs
        if outputs is None:
            raise RuntimeError("the adapter published no outputs; is the control mode 'off'?")
        return outputs

    def _head(self) -> nn.Module:
        if self.lm_head is None:
            raise TypeError(f"{type(self.model).__name__} has no LM head; pass the causal-LM model for logits")
        return self.lm_head

    def _logits(self, batch: Batch) -> Tensor:
        return self._head()(self._states(batch, None))

    @abstractmethod
    def _states(self, batch: Batch, stop_after: int | None) -> Tensor:
        """The final hidden state `(B, T, d)`, or the residual state `(B, T, hc*d)` leaving layer `stop_after`."""


class FullRunner(Runner):
    """The plain forward: every layer runs. Logits are `model(input_ids, attention_mask, use_cache=False).logits`."""

    def _inputs(self, batch: Batch) -> dict[str, Any]:
        device = input_device(self.model)
        mask = batch.get("attention_mask")
        return {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": None if mask is None else mask.to(device),
            "use_cache": False,
        }

    def _logits(self, batch: Batch) -> Tensor:
        return self.model(**self._inputs(batch)).logits

    def _states(self, batch: Batch, stop_after: int | None) -> Tensor:
        decoder = self.info.decoder
        if stop_after is None:
            return decoder(**self._inputs(batch)).last_hidden_state
        reached: list[Tensor] = []

        def stop(module: nn.Module, args: tuple, output: Tensor) -> None:
            reached.append(output)
            raise _StopForward

        # Registered last, so it fires after the adapter's own hook on this layer and sees the committed state.
        handle = self.info.layers[stop_after].register_forward_hook(stop)
        try:
            decoder(**self._inputs(batch))
        except _StopForward:
            pass
        finally:
            handle.remove()
        return reached[0]


class CachedTrunkRunner(Runner):
    """Runs `layers[l_start:]`, the stream mixer and the LM head from a cached trunk state.

    The batch carries a `TrunkState` under `"trunk"`, or `"hidden"` with optional `"layer_kwargs"`; missing layer
    arguments are rebuilt from `input_ids` / `attention_mask` (cheap: the model is stopped before its first layer).
    A batch without any cached state is still served by capturing its trunk on the spot, at full-forward cost.
    """

    def __init__(self, model: nn.Module, l_start: int | None = None, grad: bool = False) -> None:
        super().__init__(model, grad)
        self.l_start = default_l_start(model) if l_start is None else int(l_start)
        if not 0 <= self.l_start < self.info.num_layers:
            raise ValueError(f"l_start={self.l_start} is outside the {self.info.num_layers} decoder layers")

    def layer_kwargs(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> dict[str, Any]:
        """The keyword arguments every decoder layer receives for these tokens; no layer is run."""
        return capture_trunk(self.model, input_ids, attention_mask, 0).layer_kwargs

    def trunk_state(self, batch: Batch) -> TrunkState:
        trunk = batch.get("trunk")
        if trunk is None:
            mask = batch.get("attention_mask")
            hidden = batch.get("hidden")
            if hidden is None:
                return capture_trunk(self.model, batch["input_ids"], mask, self.l_start)
            kwargs = batch.get("layer_kwargs")
            if kwargs is None:
                kwargs = self.layer_kwargs(batch["input_ids"], mask)
            trunk = TrunkState(hidden, kwargs, int(batch.get("l_start", self.l_start)))
        if trunk.l_start != self.l_start:
            raise ValueError(f"the trunk state enters layer {trunk.l_start} but this runner starts at {self.l_start}")
        return trunk

    def _states(self, batch: Batch, stop_after: int | None) -> Tensor:
        trunk = self.trunk_state(batch)
        layers = self.info.layers
        scar = self.adapter
        if scar is not None:
            if scar.config.l_start < self.l_start:
                raise ValueError(
                    f"the trunk state enters layer {self.l_start}, above the adapter's l_start={scar.config.l_start}"
                )
            if bool(scar.atlas.alpha_lower.any()) or bool(scar.atlas.delta_lower.any()):
                warnings.warn(
                    "the adapter has calibrated masks below l_start, which explicit-domain sessions apply to the "
                    "trunk: a cached trunk state is only valid under the control session it was captured in",
                    stacklevel=4,
                )
            scar.begin_forward(attention_mask=batch.get("attention_mask"))
        device = module_device(layers[self.l_start])
        hidden = trunk.hidden.to(device)
        kwargs = _to_device(trunk.layer_kwargs, device)
        last = len(layers) - 1 if stop_after is None else stop_after
        for layer in layers[self.l_start : last + 1]:
            hidden = layer(hidden, cache=None, **kwargs)
        return hidden if stop_after is not None else self.info.decoder.hyper_connection_mixer(hidden)


def cache_trunk(model: nn.Module, batches: Iterable[Batch], l_start: int | None = None) -> list[dict[str, Any]]:
    """In-memory trunk cache: a copy of every batch with its `TrunkState` under `"trunk"`."""
    cached = []
    for batch in batches:
        trunk = capture_trunk(model, batch["input_ids"], batch.get("attention_mask"), l_start)
        cached.append({**batch, "trunk": trunk})
    return cached


# ---------------------------------------------------------------------------------------------- on-disk cache
_META = "meta.json"
_SHARD = "shard_{:05d}.pt"
_TRANSIENT = frozenset({"trunk", "hidden", "layer_kwargs", "l_start"})
_FORMAT = "scar-moe-trunk-cache"


def _storable(value: Any) -> Any:
    """CPU copy of what a shard may hold (tensors, plain scalars, nested dictionaries of those), else `None`."""
    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        items = {key: _storable(item) for key, item in value.items()}
        return None if any(item is None for item in items.values()) else items
    return None


class TrunkCache(Sequence[dict[str, Any]]):
    """A directory of trunk shards, one per batch, plus `meta.json`.

    Each `shard_#####.pt` is a plain `torch.save` dictionary of CPU tensors: `hidden (B, T, hc*d)` in the backbone
    dtype, `ids`, `attention_mask`, optionally the base model's per-token `entropy` and `nll`, and whatever else
    the source batch carried (`domain`, `completion_mask`, `labels`, ...). Indexing or iterating yields batches
    for `CachedTrunkRunner` (`ids` comes back as `input_ids`); shards are read lazily.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        meta = self.root / _META
        if not meta.is_file():
            raise FileNotFoundError(f"{self.root} is not a trunk cache (no {_META})")
        self.meta: dict[str, Any] = json.loads(meta.read_text(encoding="utf-8"))
        self._files = sorted(self.root.glob("shard_*.pt"))
        if len(self._files) != self.meta["shards"]:
            raise ValueError(f"{self.root}: {_META} lists {self.meta['shards']} shards, found {len(self._files)}")

    @property
    def l_start(self) -> int:
        return int(self.meta["l_start"])

    @classmethod
    def build(
        cls,
        root: str | Path,
        model: nn.Module,
        batches: Iterable[Batch],
        l_start: int | None = None,
        *,
        annotate: bool = True,
        chunk: int = DEFAULT_CHUNK,
        overwrite: bool = False,
    ) -> TrunkCache:
        """Capture the trunk state of every token batch and write one shard per batch.

        With `annotate`, each shard also stores the frozen base model's next-token `entropy` and `nll` at every
        position (mode `off`, computed from the cached state with the LM head applied `chunk` rows at a time),
        which the probe pre-training and evaluation reuse. The states themselves are captured under the active
        control session (see `capture_trunk`). A shard is a training step for the stages that take it as it is;
        the stages that back-propagate through the upper layers and the LM head fit about two sequences of 256
        tokens per step on the real model, so cut larger shards into steps with `batches.SplitBatches`.
        """
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        stale = sorted(root.glob("shard_*.pt"))
        if stale and not overwrite:
            raise FileExistsError(f"{root} already holds {len(stale)} trunk shards; pass overwrite=True to replace")
        for path in stale:
            path.unlink()
        runner = CachedTrunkRunner(model, l_start)
        scar = runner.adapter
        shards = tokens = sequences = 0
        dtype = None
        for batch in batches:
            trunk = capture_trunk(model, batch["input_ids"], batch.get("attention_mask"), runner.l_start)
            shard = {
                ("ids" if key == "input_ids" else key): _storable(value)
                for key, value in batch.items()
                if key not in _TRANSIENT
            }
            shard = {key: value for key, value in shard.items() if value is not None}
            shard["attention_mask"] = valid_mask(batch).long().cpu()
            shard["hidden"] = trunk.hidden.cpu()
            if annotate:
                with scar.session("off") if scar is not None else nullcontext():
                    logits = runner.lazy_logits({**batch, "trunk": trunk}, grad=False)
                shard["entropy"] = token_entropy(logits, chunk).cpu()
                shard["nll"] = token_nll(logits, lm_targets(batch, full=True), chunk).cpu()
            torch.save(shard, root / _SHARD.format(shards))
            shards += 1
            sequences += shard["ids"].shape[0]
            tokens += int(shard["attention_mask"].sum())
            dtype = str(trunk.hidden.dtype).removeprefix("torch.")
        meta = {
            "format": _FORMAT,
            "version": 1,
            "l_start": runner.l_start,
            "shards": shards,
            "sequences": sequences,
            "tokens": tokens,
            "state_size": runner.info.state_size,
            "hidden_dtype": dtype,
            "annotated": bool(annotate),
        }
        (root / _META).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return cls(root)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, index: int) -> dict[str, Any]:  # type: ignore[override]
        shard = torch.load(self._files[index], map_location="cpu")
        batch = {("input_ids" if key == "ids" else key): value for key, value in shard.items()}
        batch.setdefault("attention_mask", torch.ones_like(batch["input_ids"]))
        batch["l_start"] = self.l_start
        return batch

    def batches(self, shuffle: bool = False, seed: int = 0) -> Iterator[dict[str, Any]]:
        """Iterate over the shards, in a seeded random order when `shuffle` is set."""
        order = range(len(self))
        if shuffle:
            order = torch.randperm(len(self), generator=torch.Generator().manual_seed(seed)).tolist()
        for index in order:
            yield self[index]
