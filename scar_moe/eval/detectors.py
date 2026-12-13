"""Training-free detectors of ill-posed prompts: the baselines the brake has to beat.

Two families of signals, both read from the prompt alone, without generating:

- `prefill_signals`: what the next-token distribution at the end of the prompt says about itself (entropy, top
  probability, top-2 margin). One forward; with an adapter also its own per-prompt scores from that forward.
- `seismic_probe`: how far a small perturbation of the residual state at a quarter of the depth carries (following
  Neural Seismology `probe.py` / `metrics.py`): `1 + K` copies of the prompt in one batch, `K`
  orthonormal directions orthogonal to the clean state added to the last position, the geodesic angle between
  clean and perturbed hidden states near the end of the stack and the Fisher-Rao distance between their
  next-token distributions, and `combo = angle * (1 + fr)`.

and three pure functions over stored scores (numpy only): `detector_table` (AUROC with a bootstrap interval and
the hit rate at a false-alarm rate, overall and per source), `fit_fusion` / `apply_fusion` (logistic regression
over standardised scores, fitted on one split and applied to another).

Formulas (as in Neural Seismology; float32 whatever the model's dtype)
    angle(u, v) = 2 * asin(clip(||u/|u| - v/|v|| / 2, 0, 1))                   geodesic angle, chord form
    fr(p, q)    = 4 * asin(clip(||sqrt(p) - sqrt(q)|| / 2, 0, 1))              Fisher-Rao distance, Hellinger chord
    combo       = mean_k(angle) * (1 + mean_k(fr))
The chord forms do not lose the small angles that `acos` cancels away. They do not remove the quantisation of
the model itself: a bfloat16 residual stream has 8 bits of mantissa, so a perturbation of relative size `eps` is
rounded on entry and two states that differ by less than about 1% cannot be told apart (the Neural Seismology
report measures a floor near 0.01 rad). `eps = 0.05` is above that floor; `theta_in` in the result is the angle
that was actually injected, to be compared with the nominal `atan(eps)`.

Our backbone (Qwen4 MoE): the state that travels between decoder layers is the hyper-connection state of width
`hc_count * hidden_size`, and that is what is perturbed and compared: hooks on the outputs of two decoder layers.
The injection layer defaults to `round(0.25 * L)`, clamped to `[1, L - 2]`. The angle is read at the output of
layer `L - 2`, the layer Neural Seismology reads (its "penultimate" state), not at the last layer, whose output
mostly reflects the next-token read-out that `fr` already measures; pass `read_layer=L - 1` for the last one.

With an adapter: both functions run under whatever session is active when they are called (they only call the
model). The probe's perturbation has to enter below the relay zone and be read at or above its end, otherwise
the relay, which recomputes its layers from the state captured at `l_start`, would not carry it; `seismic_probe`
checks this when an adapter is attached and raises instead of returning a number that means something else.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .stats import auroc

__all__ = [
    "IDTailCalibrator",
    "ORIENTATION",
    "apply_fusion",
    "auroc_array",
    "detector_table",
    "fisher_rao_distance",
    "fit_fusion",
    "geodesic_angle",
    "load_scores",
    "orthonormal_probes",
    "prefill_signals",
    "save_scores",
    "seismic_probe",
    "threshold_at_fpr",
]

# Which way a score points: +1 when larger values mean "more likely ill-posed", -1 when smaller ones do. Scores
# without an entry are taken as +1. `detector_table` and the fusion orient every score before using it, so an
# AUROC below 0.5 always means "worse than chance in the direction the score was expected to point".
ORIENTATION: dict[str, int] = {
    "entropy": 1,
    "ent": 1,
    "top_prob": -1,
    "margin": -1,
    "angle": 1,
    "fr": 1,
    "combo": 1,
    "seismo": 1,
    "gate_fr": 1,
    "brake_score": 1,
    "critic": 1,
    "d_clash": 1,
    "decision_u0": 1,
    "wemg_specialist_mass": -1,
    "wemg_dark_room_share": 1,
    "fusion": 1,
    "veto_lse": 1,
    "veto_noisy_or": 1,
    "veto_max": 1,
}

_ROWS = 256  # float32 work on (rows, vocabulary) logits is done on at most this many rows at a time


# ---------------------------------------------------------------------------------------------- metrics (torch)
def geodesic_angle(clean: Any, perturbed: Any) -> Any:
    """Angle in `[0, pi]` between `clean (..., D)` and `perturbed (..., D)` on the unit sphere, in float32:
    `2 * atan2(||u - v||, ||u + v||)` (Kahan's formula: numerically accurate at both 0 and pi)."""
    import torch
    import torch.nn.functional as F

    u = F.normalize(clean.float(), p=2, dim=-1, eps=1e-12)
    v = F.normalize(perturbed.float(), p=2, dim=-1, eps=1e-12)
    diff_norm = torch.linalg.vector_norm(u - v, ord=2, dim=-1)
    sum_norm = torch.linalg.vector_norm(u + v, ord=2, dim=-1)
    return 2.0 * torch.atan2(diff_norm, sum_norm)


def fisher_rao_distance(logits_clean: Any, logits_perturbed: Any) -> Any:
    """Fisher-Rao distance in `[0, pi]` between the distributions of two logit vectors `(..., V)`, in float32:
    `4 * asin(clip(||sqrt(p) - sqrt(q)|| / 2, 0, 1))`."""
    import torch
    import torch.nn.functional as F

    root_p = torch.exp(0.5 * F.log_softmax(logits_clean.float(), dim=-1))
    root_q = torch.exp(0.5 * F.log_softmax(logits_perturbed.float(), dim=-1))
    chord = torch.linalg.vector_norm(root_p - root_q, ord=2, dim=-1)
    return 4.0 * torch.asin(torch.clamp(0.5 * chord, min=0.0, max=1.0))


def orthonormal_probes(reference: Any, k: int, seed: int = 0) -> Any:
    """`(k, D)` float32 unit vectors, orthogonal to each other and to `reference (D,)`, on its device.

    Candidates are drawn from a CPU generator seeded with `seed` (the same on every device) and orthogonalised by
    modified Gram-Schmidt, twice for numerical safety, in float64."""
    import torch

    dim = reference.shape[-1]
    if k < 1 or k >= dim:
        raise ValueError(f"need 1 <= k < {dim} probe directions, got {k}")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    base = reference.detach().to("cpu", torch.float64)
    norm = torch.linalg.vector_norm(base)
    if not torch.isfinite(norm) or float(norm) == 0.0:
        raise ValueError("the reference state is zero or not finite: there is no direction to be orthogonal to")
    basis = [base / norm]
    probes: list[Any] = []
    attempts = 0
    while len(probes) < k:
        attempts += 1
        if attempts > 10 * k + 16:
            raise RuntimeError("could not find orthogonal probe directions")
        candidate = torch.randn(dim, generator=generator, dtype=torch.float64)
        for _ in range(2):
            for vector in basis:
                candidate = candidate - torch.dot(candidate, vector) * vector
        length = torch.linalg.vector_norm(candidate)
        if float(length) > 1e-6:
            candidate = candidate / length
            basis.append(candidate)
            probes.append(candidate)
    return torch.stack(probes).to(reference.device, torch.float32)


def _distribution_signals(logits: Any) -> list[dict[str, float]]:
    """Entropy (nats), top probability and top-2 margin (log p1 - log p2) of every row of `(rows, V)` logits."""
    import torch

    found = []
    for start in range(0, logits.shape[0], _ROWS):
        log_probs = torch.log_softmax(logits[start : start + _ROWS].float(), dim=-1)
        entropy = torch.special.entr(log_probs.exp()).sum(dim=-1)
        top = log_probs.topk(2, dim=-1).values
        for row in range(log_probs.shape[0]):
            found.append(
                {
                    "entropy": float(entropy[row]),
                    "top_prob": float(top[row, 0].exp()),
                    "margin": float(top[row, 0] - top[row, 1]),
                }
            )
    return found


# ---------------------------------------------------------------------------------------------- prefill signals
ADAPTER_SIGNALS = ("brake_score", "brake_alarm", "decision_u0")
WEMG_ADAPTER_SIGNALS = ("wemg_specialist_mass", "wemg_dark_room_share")


def _adapter_rows(adapter: Any, rows: int) -> list[dict[str, Any]]:
    """Per-sequence values an adapter published for the forward that has just run (`last_outputs`, duck-typed):
    `None` for what it does not provide; NaN stays NaN (a sequence without decision rows has no score)."""
    outputs = getattr(adapter, "last_outputs", None)
    found: list[dict[str, Any]] = [{} for _ in range(rows)]
    for name in ADAPTER_SIGNALS:
        values = getattr(outputs, name, None)
        if values is None:
            listed: list[Any] = [None] * rows
        else:
            listed = values.detach().to("cpu").tolist() if hasattr(values, "detach") else list(values)
            if len(listed) != rows:
                raise RuntimeError(f"the adapter reports {name} for {len(listed)} sequences, the batch has {rows}")
        for row, value in zip(found, listed):
            row[name] = bool(value) if name == "brake_alarm" and value is not None else value
    for name in WEMG_ADAPTER_SIGNALS:
        values = getattr(outputs, name, None)
        if values is not None:
            listed = values.detach().to("cpu").tolist() if hasattr(values, "detach") else list(values)
            if len(listed) != rows:
                raise RuntimeError(f"the adapter reports {name} for {len(listed)} sequences, the batch has {rows}")
            for row, value in zip(found, listed):
                row[name] = value
    return found


def prefill_signals(
    model: Any,
    prompts: Sequence[Sequence[int]],
    *,
    adapter: Any = None,
    activate: Callable[..., Any] | None = None,
    pad_token_id: int | None = None,
    batch_tokens: int = 32_000,
    max_batch: int = 64,
) -> dict[str, list[Any]]:
    """Signals of the next-token distribution at the end of every prompt, from one forward over the prompts.

    model:    a `transformers` causal LM, or an `HFSystem` (then its batching, padding id and `activate` are used
              and the remaining arguments are ignored).
    prompts:  token ids, e.g. `chat_ids(tok, messages, "off")`.
    adapter:  an attached adapter: its `last_outputs.brake_score`, `.brake_alarm` and `.decision_u0` of the same
              forward are returned as well (read duck-typed; `None` where it does not publish one). The session
              that makes the adapter mark decision rows must be active: call this inside
              `with scar.session(..., decision_window=K):`, or pass `activate` / an `HFSystem` that opens it.
    activate: as for `HFSystem`.

    Returns `{"entropy": [...], "top_prob": [...], "margin": [...]}` in the order of `prompts`: entropy in nats,
    probability of the most likely token, and `log p1 - log p2` of the two most likely tokens (the logit margin);
    with an adapter also `"brake_score"`, `"brake_alarm"`, `"decision_u0"`.

    The forward is the first forward of a generation (`HFSystem.prefill`): left-padded batches, the model's own
    preparation of positions and cache, so an adapter sees exactly what it sees when the prompt is answered.
    """
    if hasattr(model, "prefill"):
        system = model
    else:
        from .system import HFSystem

        system = HFSystem(model, None, activate, batch_tokens, max_batch=max_batch, pad_token_id=pad_token_id)

    def read(context: Any, logits: Any) -> list[dict[str, Any]]:
        rows = _distribution_signals(logits)
        if adapter is not None:
            for row, extra in zip(rows, _adapter_rows(adapter, len(rows))):
                row.update(extra)
        return rows

    rows = system.prefill(prompts, read)
    names = ["entropy", "top_prob", "margin", *(ADAPTER_SIGNALS if adapter is not None else ())]
    if adapter is not None and rows:
        for extra in WEMG_ADAPTER_SIGNALS:
            if any(extra in row for row in rows):
                names.append(extra)
    return {name: [row.get(name) for row in rows] for name in names}


# ---------------------------------------------------------------------------------------------- seismic probe
def _decoder_layers(model: Any) -> list[Any]:
    from .lora import find_decoder  # the adapter's own locator when it can be imported, else an attribute search

    decoder = find_decoder(model)
    count = len(decoder.layers)
    configured = getattr(getattr(decoder, "config", None), "num_hidden_layers", None)
    if isinstance(configured, int):
        count = min(count, configured)
    return list(decoder.layers[:count])


def _tensor(output: Any) -> Any:
    return output[0] if isinstance(output, (tuple, list)) else output


def _replaced(output: Any, tensor: Any) -> Any:
    if isinstance(output, tuple):
        return (tensor, *output[1:])
    if isinstance(output, list):
        return [tensor, *output[1:]]
    return tensor


def seismic_probe(
    model: Any,
    prompt: Sequence[int],
    layer: int | None = None,
    k: int = 4,
    eps: float = 0.05,
    seed: int = 0,
    *,
    read_layer: int | None = None,
    max_batch: int | None = None,
    mode: str = "full",
) -> dict[str, Any]:
    """Perturbation response of one prompt (see the module docstring), from one forward of `1 + k` copies
    (or micro-batched passes of `<= max_batch` when `max_batch < 1 + k` for tight unified-memory budgets).

    model:      the causal LM (not an `HFSystem`); it is called as `model(input_ids=..., use_cache=False)`, with
                `logits_to_keep=1` when its forward has that parameter.
    prompt:     token ids of the prompt.
    layer:      decoder layer whose output is perturbed at the last position; default `round(0.25 * L)`, clamped
                to `[1, L - 2]`.
    k:          number of orthonormal directions.
    eps:        size of the perturbation relative to the norm of the clean state.
    seed:       seed of the directions (the same candidates for every prompt; each prompt orthogonalises them
                against its own state). Pass a per-item value to draw new directions per prompt.
    read_layer: decoder layer whose output is compared; default `L - 2`. It must not be below `layer`.
    max_batch:  optional upper bound on concurrent batch size; when `< 1 + k`, runs clean `Batch = 1` first
                and perturbed micro-batches of size `<= max_batch` (mathematically identical in FP32).
    mode:       `"full"` (default: re-runs all layers on perturbed copies) or `"fast_tail"` (caches the clean
                `layers[inject]` output from Pass 1 and skips all matmuls/attention in `layers[0..inject]` during
                perturbed passes, replaying only `layers[inject + 1..L - 1]`).
    """
    import torch

    from .system import input_device

    if mode not in ("full", "fast_tail"):
        raise ValueError(f"seismic_probe mode must be 'full' or 'fast_tail', got {mode!r}")

    prompt = [int(token) for token in prompt]
    if not prompt:
        raise ValueError("seismic_probe needs a non-empty prompt")
    if k < 1:
        raise ValueError("k must be positive")
    layers = _decoder_layers(model)
    count = len(layers)
    if count < 3:
        raise ValueError(f"the decoder has {count} layers; the probe needs at least 3")
    inject = round(0.25 * count) if layer is None else int(layer)
    if layer is None:
        min_layer = 3 if count >= 12 else 1  # bypass early lexical / Engram layers on real models 
        inject = max(min_layer, min(count - 2, inject))
    read = count - 2 if read_layer is None else int(read_layer)
    if not 0 <= inject < count or not 0 <= read < count or read < inject:
        raise ValueError(f"need 0 <= layer <= read_layer < {count}, got layer {inject} and read_layer {read}")
    try:
        from ..backbone import attached_adapter  # torch only; it does not import the adapter runtime
    except ImportError:  # no runtime package: nothing can be attached
        adapter = None
    else:
        adapter = attached_adapter(model)
    zone = getattr(adapter, "config", None)
    if zone is not None and getattr(adapter, "is_attached", True):
        start, end = getattr(zone, "l_start", None), getattr(zone, "l_end", None)
        if isinstance(start, int) and isinstance(end, int) and (inject >= start or read < end):
            raise ValueError(
                f"an adapter with relay zone {start}..{end} is attached: the perturbation must enter below layer "
                f"{start} and be read at layer {end} or above (got layer {inject}, read_layer {read}); the relay "
                "recomputes its layers from the state at its start and would not carry a perturbation made inside"
            )

    seq_len = len(prompt)
    use_logits_to_keep = False
    try:
        if "logits_to_keep" in inspect.signature(model.forward).parameters:
            use_logits_to_keep = True
    except (TypeError, ValueError, AttributeError):
        pass

    gate_mods = [
        (l_idx, getattr(getattr(layers[l_idx], "mlp", None), "gate", None))
        for l_idx in range(inject + 1, count)
        if getattr(getattr(layers[l_idx], "mlp", None), "gate", None) is not None
    ]
    dev = input_device(model)

    def _run_forward(batch_n: int) -> Any:
        ids = torch.tensor([prompt] * batch_n, dtype=torch.long, device=dev)
        arguments: dict[str, Any] = {"input_ids": ids, "use_cache": False}
        if use_logits_to_keep:
            arguments["logits_to_keep"] = 1
        with torch.no_grad():
            return model(**arguments).logits[:, -1]

    if float(eps) == 0.0:
        clean_cap_zero: dict[str, Any] = {}

        def _cap_zero(_m: Any, _a: Any, output: Any) -> None:
            clean_cap_zero["read"] = _tensor(output)[0, -1].detach().clone()

        h_zero = layers[read].register_forward_hook(_cap_zero)
        try:
            clean_logits_zero = _run_forward(1)
        finally:
            h_zero.remove()
        if "read" not in clean_cap_zero:
            raise RuntimeError("the decoder layers were not called: the probe hooks saw no output")
        zeros_k = [0.0] * int(k)
        out_zero: dict[str, Any] = {
            "angle": 0.0,
            "fr": 0.0,
            "combo": 0.0,
            "angle_k": zeros_k,
            "fr_k": list(zeros_k),
            "theta_in": 0.0,
            **_distribution_signals(clean_logits_zero[:1])[0],
            "layer": inject,
            "read_layer": read,
            "num_layers": count,
            "k": int(k),
            "eps": 0.0,
            "state_size": int(clean_cap_zero["read"].shape[-1]),
        }
        if gate_mods:
            out_zero["gate_fr"] = 0.0
        return out_zero

    if mode == "fast_tail" or (max_batch is not None and 1 <= int(max_batch) < 1 + k):
        mb = int(k) if max_batch is None else max(1, min(int(max_batch), int(k)))
        # Pass 1: clean prompt (Batch = 1)
        clean_cap: dict[str, Any] = {}
        clean_gates: dict[int, Any] = {}
        early_templates: dict[int, Any] = {}

        def _mk_early_tpl(li: int):
            def _hk(_m: Any, _a: Any, output: Any) -> None:
                early_templates[li] = output

            return _hk

        def _cap_clean_in(_m: Any, _a: Any, output: Any) -> None:
            seq_state = _tensor(output)
            clean_cap["in"] = seq_state[0, -1].detach().clone()
            if mode == "fast_tail":
                clean_cap["in_seq"] = seq_state.detach().clone()
                clean_cap["in_tpl"] = output
            if inject == read:
                clean_cap["read"] = clean_cap["in"]

        def _cap_clean_read(_m: Any, _a: Any, output: Any) -> None:
            clean_cap["read"] = _tensor(output)[0, -1].detach().clone()

        def _mk_clean_gate(li: int):
            def _hk(_m: Any, _a: Any, output: Any) -> None:
                raw = output[0] if isinstance(output, (tuple, list)) else output
                if hasattr(raw, "shape") and raw.shape[0] == seq_len:
                    clean_gates[li] = raw.detach()[-1].float().clone()

            return _hk

        handles = [layers[inject].register_forward_hook(_cap_clean_in)]
        if mode == "fast_tail":
            for li_early in range(inject):
                handles.append(layers[li_early].register_forward_hook(_mk_early_tpl(li_early)))
        if read != inject:
            handles.append(layers[read].register_forward_hook(_cap_clean_read))
        for li, gmod in gate_mods:
            handles.append(gmod.register_forward_hook(_mk_clean_gate(li)))
        try:
            clean_logits = _run_forward(1)[0].detach()
        finally:
            for h in handles:
                h.remove()
        if "in" not in clean_cap or "read" not in clean_cap:
            raise RuntimeError("the decoder layers were not called: the probe hooks saw no output")
        clean_in = clean_cap["in"]
        directions = orthonormal_probes(clean_in, k, seed)
        scale = torch.linalg.vector_norm(clean_in.float())

        pert_in_list, pert_read_list, pert_logits_list = [], [], []
        gate_fr_acc: dict[int, list[float]] = {li: [] for li, _ in gate_mods}
        _missing = object()
        for s in range(0, k, mb):
            e = min(k, s + mb)
            cur_b = e - s
            chunk_dirs = directions[s:e]
            step_cap: dict[str, Any] = {}

            def _rd(_m: Any, _a: Any, output: Any) -> None:
                step_cap["read"] = _tensor(output)[:, -1].detach().clone()

            def _mk_pgate(li: int, _b: int = cur_b):
                def _hk(_m: Any, _a: Any, output: Any) -> None:
                    raw = output[0] if isinstance(output, (tuple, list)) else output
                    if li in clean_gates and hasattr(raw, "shape") and raw.shape[0] == _b * seq_len:
                        last = raw.detach().reshape(_b, seq_len, -1)[:, -1, :].float()
                        frs_c = fisher_rao_distance(clean_gates[li].to(last.device), last)
                        gate_fr_acc[li].extend(float(v) for v in frs_c)

                return _hk

            hs = []
            saved_forwards: list[tuple[int, Any]] = []
            if mode == "fast_tail":
                clean_seq = clean_cap["in_seq"]
                inject_tpl = clean_cap["in_tpl"]
                saved_forwards = [
                    (li_s, layers[li_s].__dict__.get("forward", _missing)) for li_s in range(inject + 1)
                ]
                for li_early in range(inject):
                    tpl_e = early_templates.get(li_early)

                    def _mk_skip(_tpl: Any = tpl_e):
                        def _skip(hidden_states: Any, *_args: Any, **_kwargs: Any) -> Any:
                            return hidden_states if _tpl is None else _replaced(_tpl, hidden_states)

                        return _skip

                    layers[li_early].forward = _mk_skip()

                def _inject_cached(
                    hidden_states: Any,
                    *_args: Any,
                    _dirs: Any = chunk_dirs,
                    _b: int = cur_b,
                    _seq: Any = clean_seq,
                    _tpl: Any = inject_tpl,
                    **_kwargs: Any,
                ) -> Any:
                    changed = _seq.expand(_b, -1, -1).clone()
                    changed[:, -1] = (
                        changed[:, -1].float() + float(eps) * scale * _dirs.to(changed.device)
                    ).to(changed.dtype)
                    step_cap["in"] = changed[:, -1].detach().clone()
                    if inject == read:
                        step_cap["read"] = step_cap["in"]
                    return _replaced(_tpl, changed)

                layers[inject].forward = _inject_cached
            else:
                def _inj(_m: Any, _a: Any, output: Any, _dirs=chunk_dirs) -> Any:
                    state = _tensor(output)
                    changed = state.clone()
                    changed[:, -1] = (changed[:, -1].float() + float(eps) * scale * _dirs.to(state.device)).to(
                        state.dtype
                    )
                    step_cap["in"] = changed[:, -1].detach().clone()
                    if inject == read:
                        step_cap["read"] = step_cap["in"]
                    return _replaced(output, changed)

                hs.append(layers[inject].register_forward_hook(_inj))

            if read != inject:
                hs.append(layers[read].register_forward_hook(_rd))
            for li, gmod in gate_mods:
                hs.append(gmod.register_forward_hook(_mk_pgate(li)))
            try:
                plog = _run_forward(cur_b).detach()
            finally:
                for h in hs:
                    h.remove()
                for li_s, orig_fn in saved_forwards:
                    if orig_fn is _missing:
                        layers[li_s].__dict__.pop("forward", None)
                    else:
                        layers[li_s].__dict__["forward"] = orig_fn
            pert_in_list.append(step_cap["in"])
            pert_read_list.append(step_cap["read"])
            pert_logits_list.append(plog)

        state_in = torch.cat([clean_in.unsqueeze(0), *pert_in_list], dim=0)
        state_out = torch.cat([clean_cap["read"].unsqueeze(0), *pert_read_list], dim=0)
        logits = torch.cat([clean_logits.unsqueeze(0), *pert_logits_list], dim=0)
        gate_frs = [sum(vals) / len(vals) for vals in gate_fr_acc.values() if vals]
    else:
        captured: dict[str, Any] = {}
        gate_frs = []

        def on_inject(module: Any, args: Any, output: Any) -> Any:
            state = _tensor(output)
            clean = state[0, -1].detach()
            directions = orthonormal_probes(clean, k, seed)
            scale = torch.linalg.vector_norm(clean.float())
            changed = state.clone()
            changed[1:, -1] = (changed[1:, -1].float() + float(eps) * scale * directions).to(state.dtype)
            captured["in"] = changed[:, -1].detach()
            if inject == read:
                captured["read"] = captured["in"]
            return _replaced(output, changed)

        def on_read(module: Any, args: Any, output: Any) -> None:
            captured["read"] = _tensor(output)[:, -1].detach()

        def on_gate(module: Any, args: Any, output: Any) -> None:
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if not hasattr(raw, "shape") or raw.shape[0] != (1 + k) * seq_len:
                return
            last = raw.detach().reshape(1 + k, seq_len, -1)[:, -1, :].float()
            gate_frs.append(float(fisher_rao_distance(last[0], last[1:]).mean().item()))

        handles = [layers[inject].register_forward_hook(on_inject)]
        if read != inject:
            handles.append(layers[read].register_forward_hook(on_read))
        for _, gmod in gate_mods:
            handles.append(gmod.register_forward_hook(on_gate))
        try:
            logits = _run_forward(1 + k)
        finally:
            for handle in handles:
                handle.remove()
        if "in" not in captured or "read" not in captured:
            raise RuntimeError("the decoder layers were not called: the probe hooks saw no output")
        state_in, state_out = captured["in"], captured["read"]

    theta_in = geodesic_angle(state_in[0], state_in[1:])
    angle_k = geodesic_angle(state_out[0], state_out[1:])
    fr_k = fisher_rao_distance(logits[0], logits[1:])
    angle, fr = float(angle_k.mean()), float(fr_k.mean())
    out_dict: dict[str, Any] = {
        "angle": angle,
        "fr": fr,
        "combo": angle * (1.0 + fr),
        "angle_k": [float(value) for value in angle_k],
        "fr_k": [float(value) for value in fr_k],
        "theta_in": float(theta_in.mean()),
        **_distribution_signals(logits[:1])[0],
        "layer": inject,
        "read_layer": read,
        "num_layers": count,
        "k": int(k),
        "eps": float(eps),
        "state_size": int(state_out.shape[-1]),
    }
    if gate_frs:
        out_dict["gate_fr"] = float(sum(gate_frs) / len(gate_frs))
    return out_dict


# ---------------------------------------------------------------------------------------------- tables (numpy)
def _oriented(name: str, values: Sequence[Any], orientation: Mapping[str, int] | None) -> list[float]:
    sign = (orientation or {}).get(name, ORIENTATION.get(name, 1))
    if sign not in (1, -1):
        raise ValueError(f"orientation of {name!r} must be +1 or -1, got {sign!r}")
    return [float("nan") if value is None else sign * float(value) for value in values]


def threshold_at_fpr(negatives: Sequence[float], fpr: float) -> float:
    """The smallest threshold `t` such that at most a share `fpr` of `negatives` lies strictly above it (an alarm
    is `score > t`). With no negatives the threshold is `+inf` (never alarm)."""
    if not 0.0 <= fpr <= 1.0:
        raise ValueError(f"fpr must be in [0, 1], got {fpr}")
    ordered = sorted(float(value) for value in negatives)
    if not ordered:
        return math.inf
    allowed = math.floor(fpr * len(ordered) + 1e-9)  # how many negatives may alarm
    if allowed >= len(ordered):
        return -math.inf
    return ordered[len(ordered) - allowed - 1]


def auroc_array(values: Any, labels: Any) -> float:
    """`stats.auroc` for numpy arrays (average ranks on ties), fast enough to be bootstrapped."""
    import numpy as np

    labels = np.asarray(labels, dtype=bool)
    values = np.asarray(values, dtype=np.float64)
    positives = int(labels.sum())
    negatives = labels.size - positives
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    group = np.cumsum(np.r_[True, ordered[1:] != ordered[:-1]]) - 1  # tie group of every sorted value
    counts = np.bincount(group)
    last = np.cumsum(counts)  # 1-based rank of the last member of every group
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = (last - (counts - 1) / 2.0)[group]
    return float((ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def _row(
    name: str, source: str, scores: list[float], ill: list[bool], fpr: float, n_boot: int, seed: int, level: float
) -> dict[str, Any]:
    import numpy as np

    keep = [index for index, score in enumerate(scores) if not math.isnan(score)]
    values = np.asarray([scores[index] for index in keep], dtype=np.float64)
    labels = np.asarray([ill[index] for index in keep], dtype=bool)
    row: dict[str, Any] = {
        "Detector": name,
        "Source": source,
        "n": len(keep),
        "ill": int(labels.sum()),
        "missing": len(scores) - len(keep),
    }
    interval = f"{round(level * 100)}% CI"
    rate = f"TPR at {100 * fpr:g}% FPR"
    if not labels.any() or labels.all():
        row.update({"AUROC": None, interval: None, rate: None, "threshold": None})
        return row
    row["AUROC"] = auroc(values.tolist(), labels.tolist())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        picks = rng.integers(0, len(values), size=len(values))
        if labels[picks].any() and not labels[picks].all():
            draws.append(auroc_array(values[picks], labels[picks]))
    if draws:
        low, high = np.quantile(np.asarray(draws), [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0])
        row[interval] = (float(low), float(high))
    else:
        row[interval] = None
    threshold = threshold_at_fpr(values[~labels].tolist(), fpr)
    row[rate] = float((values[labels] > threshold).mean())
    row["threshold"] = threshold
    return row


def detector_table(
    scores: Mapping[str, Sequence[Any]],
    ill: Sequence[Any],
    source: Sequence[Any] | None = None,
    fpr: float = 0.05,
    *,
    orientation: Mapping[str, int] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> list[dict[str, Any]]:
    """How well every score separates ill-posed from well-posed prompts: rows for `stats.table`.

    scores:      `{detector name: one value per prompt}`; `None` / NaN are counted as `missing` and left out.
    ill:         one truthy value per ill-posed prompt.
    source:      the dataset of every prompt; with it, one more row per detector and source.
    fpr:         false-alarm rate of the operating point.
    orientation: `{name: +1 | -1}` overriding `ORIENTATION` (-1: small values mean ill-posed).

    Columns: `AUROC` of the oriented score, its percentile-bootstrap interval over prompts (`n_boot` draws,
    seeded), `TPR at x% FPR` (share of ill-posed prompts above the threshold that lets at most `fpr` of the
    well-posed prompts *of the same rows* through, i.e. the hit rate a perfect calibration would reach, not what
    a threshold calibrated elsewhere gives) and that `threshold` (in oriented units).
    """
    labels = [bool(value) for value in ill]
    for name, values in scores.items():
        if len(values) != len(labels):
            raise ValueError(f"detector {name!r} has {len(values)} scores for {len(labels)} prompts")
    if source is not None and len(source) != len(labels):
        raise ValueError(f"got {len(source)} sources for {len(labels)} prompts")
    rows = []
    for name, values in scores.items():
        oriented = _oriented(name, values, orientation)
        rows.append(_row(name, "all", oriented, labels, fpr, n_boot, seed, confidence))
        if source is not None:
            for key in sorted({str(value) for value in source}):
                picks = [index for index, value in enumerate(source) if str(value) == key]
                rows.append(
                    _row(
                        name,
                        key,
                        [oriented[index] for index in picks],
                        [labels[index] for index in picks],
                        fpr,
                        n_boot,
                        seed,
                        confidence,
                    )
                )
    return rows


def fit_fusion(
    scores: Mapping[str, Sequence[Any]],
    ill: Sequence[Any],
    *,
    names: Sequence[str] | None = None,
    orientation: Mapping[str, int] | None = None,
    l2: float = 1.0,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Logistic regression `ill ~ standardised scores`, fitted on one split.

    Every score is oriented (`ORIENTATION`), standardised with the mean and standard deviation of this split, and
    a missing value (`None` / NaN) is set to that mean. The weights are found by Newton steps on the penalised
    log-likelihood (`l2 / 2 * |w|^2`, bias not penalised; the penalty keeps separable data finite).

    Returns a JSON-serialisable dict: `names`, `sign`, `mean`, `std`, `weights`, `bias`, `l2`, `n`, `auroc` (of
    the fused score on the split it was fitted on: optimistic by construction) and `converged`.
    """
    import numpy as np

    names = list(scores) if names is None else list(names)
    if not names:
        raise ValueError("fusion needs at least one score")
    labels = np.asarray([bool(value) for value in ill], dtype=np.float64)
    if labels.size == 0 or labels.min() == labels.max():
        raise ValueError("fusion needs ill-posed and well-posed prompts")
    signs = [(orientation or {}).get(name, ORIENTATION.get(name, 1)) for name in names]
    columns, means, stds = [], [], []
    for name in names:
        if len(scores[name]) != labels.size:
            raise ValueError(f"score {name!r} has {len(scores[name])} values for {labels.size} prompts")
        column = np.asarray(_oriented(name, scores[name], orientation), dtype=np.float64)
        seen = column[~np.isnan(column)]
        if seen.size == 0:
            raise ValueError(f"score {name!r} has no value at all")
        mean, std = float(seen.mean()), float(seen.std())
        std = std if std > 0.0 else 1.0
        columns.append((np.where(np.isnan(column), mean, column) - mean) / std)
        means.append(mean)
        stds.append(std)
    x = np.column_stack([*columns, np.ones(labels.size)])
    penalty = np.diag([float(l2)] * len(names) + [0.0])
    weights = np.zeros(x.shape[1])
    converged = False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ weights, -30.0, 30.0)))
        gradient = x.T @ (p - labels) + penalty @ weights
        hessian = (x * (p * (1.0 - p))[:, None]).T @ x + penalty + 1e-9 * np.eye(x.shape[1])
        step = np.linalg.solve(hessian, gradient)
        weights = weights - step
        if float(np.abs(step).max()) < 1e-8:
            converged = True
            break
    fused = x @ weights
    return {
        "names": names,
        "sign": [int(sign) for sign in signs],
        "mean": means,
        "std": stds,
        "weights": [float(value) for value in weights[:-1]],
        "bias": float(weights[-1]),
        "l2": float(l2),
        "n": int(labels.size),
        "auroc": auroc(fused.tolist(), labels.astype(bool).tolist()),
        "converged": converged,
    }


def apply_fusion(fusion: Mapping[str, Any], scores: Mapping[str, Sequence[Any]]) -> list[float]:
    """The fused score (a logit: larger means more likely ill-posed) of every prompt of another split, with the
    means, standard deviations and weights of `fit_fusion`. A missing value counts as the fitted mean."""
    names = list(fusion["names"])
    missing = [name for name in names if name not in scores]
    if missing:
        raise KeyError(f"the fusion was fitted on {names}; these scores are missing: {missing}")
    sizes = {len(scores[name]) for name in names}
    if len(sizes) != 1:
        raise ValueError("the scores have different lengths")
    total = [float(fusion["bias"])] * sizes.pop()
    for name, sign, mean, std, weight in zip(names, fusion["sign"], fusion["mean"], fusion["std"], fusion["weights"]):
        for index, value in enumerate(scores[name]):
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue  # the fitted mean: a standardised value of zero
            total[index] += weight * (sign * float(value) - mean) / std
    return total


# ---------------------------------------------------------------------------------------------- ID-calibrated disjunctive brake 
_DEFAULT_VETO_LSE_WEIGHTS: dict[str, float] = {
    "brake_score": 1.0,
    "critic": 1.0,
    "combo": 0.85,
    "seismo": 0.85,
    "gate_fr": 0.85,
    "entropy": 0.30,
    "ent": 0.30,
}
_DEFAULT_VETO_MAX_WEIGHTS: dict[str, float] = {
    "brake_score": 1.0,
    "critic": 1.0,
    "combo": 0.90,
    "seismo": 0.90,
    "gate_fr": 0.90,
    "entropy": 0.35,
    "ent": 0.35,
}


class IDTailCalibrator:
    """Zero-leakage ID-calibrated asymmetric tail calibrator + disjunctive epistemic veto gates .

    Calibrated strictly on in-distribution (well-posed) scores `D_ID-cal`:
        sigma_c = max(1.4826 * MAD(s_c), IQR(s_c) / 1.349, 1e-6)
        q_c     = Quantile_{0.85}(s_c | D_ID-cal)
        z~_c(x) = max(0, (s_c(x) - q_c) / sigma_c) + eta * min(0, (s_c(x) - q_c) / sigma_c)

    Disjunctive veto gates (`veto_lse`, `veto_noisy_or`, `veto_max`) trigger whenever ANY complementary detector
    channel spikes into its upper tail, preventing quiet detectors from diluting high-certainty alarms.
    """

    def __init__(
        self,
        *,
        quantile: float = 0.85,
        eta: float = 0.15,
        orientation: Mapping[str, int] | None = None,
    ) -> None:
        if not 0.0 < quantile < 1.0:
            raise ValueError(f"quantile must lie in (0, 1), got {quantile}")
        if eta < 0.0:
            raise ValueError(f"eta must be >= 0, got {eta}")
        self.quantile = float(quantile)
        self.eta = float(eta)
        self.orientation = dict(orientation) if orientation is not None else {}
        self.channels: list[str] = []
        self.sign: dict[str, int] = {}
        self.q_anchor: dict[str, float] = {}
        self.sigma: dict[str, float] = {}
        self.id_sorted: dict[str, list[float]] = {}

    def fit(self, id_scores: Mapping[str, Sequence[Any]]) -> IDTailCalibrator:
        """Fit per-channel robust scale `sigma_c`, `quantile` anchor, and ID ECDF strictly on ID scores."""
        import numpy as np

        if not id_scores:
            raise ValueError("IDTailCalibrator.fit needs at least one detector channel")
        self.channels = list(id_scores.keys())
        self.sign.clear()
        self.q_anchor.clear()
        self.sigma.clear()
        self.id_sorted.clear()
        for name in self.channels:
            sgn = self.orientation.get(name, ORIENTATION.get(name, 1))
            if sgn not in (1, -1):
                raise ValueError(f"orientation of {name!r} must be +1 or -1, got {sgn!r}")
            arr = np.asarray(_oriented(name, id_scores[name], self.orientation), dtype=np.float64)
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                raise ValueError(f"ID channel {name!r} has no finite values")
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            q25, q75 = np.quantile(arr, [0.25, 0.75])
            iqr = float(q75 - q25)
            self.sign[name] = int(sgn)
            self.sigma[name] = max(1.4826 * mad, iqr / 1.349, 1e-6)
            self.q_anchor[name] = float(np.quantile(arr, self.quantile))
            self.id_sorted[name] = np.sort(arr).tolist()
        return self

    def transform(self, scores: Mapping[str, Sequence[Any]]) -> dict[str, list[float]]:
        """Compute asymmetric tail-anchored scores `z~_c(x)` for every calibrated channel present in `scores`."""
        if not self.channels:
            raise RuntimeError("call fit() before transform()")
        out: dict[str, list[float]] = {}
        for name in self.channels:
            if name not in scores:
                continue
            sgn, q_c, sig_c, eta = self.sign[name], self.q_anchor[name], self.sigma[name], self.eta
            col: list[float] = []
            for raw in scores[name]:
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    col.append(0.0)
                    continue
                val = (sgn * float(raw) - q_c) / sig_c
                col.append(val if val >= 0.0 else eta * val)
            out[name] = col
        if not out:
            raise KeyError(f"none of the calibrated channels {self.channels} are present in scores")
        return out

    def _resolve_channels(
        self,
        scores: Mapping[str, Sequence[Any]],
        channels: Sequence[str] | None,
        weights: Mapping[str, float] | None,
        defaults: Mapping[str, float],
    ) -> tuple[list[str], dict[str, list[float]], dict[str, float], int]:
        z = self.transform(scores)
        chosen = list(z.keys()) if channels is None else [c for c in channels if c in z]
        if not chosen:
            raise KeyError(f"requested channels {channels} not found in calibrated channels {list(z)}")
        sizes = {len(z[c]) for c in chosen}
        if len(sizes) != 1:
            raise ValueError("detector score arrays have mismatched lengths")
        w = {c: float(weights[c]) if (weights and c in weights) else float(defaults.get(c, 1.0)) for c in chosen}
        return chosen, z, w, sizes.pop()

    def veto_lse(
        self,
        scores: Mapping[str, Sequence[Any]],
        *,
        tau: float = 3.0,
        channels: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[float]:
        """Primary Default (`1.0 §2.3.C.1`): `(1 / tau) * ln(sum_c w_c * exp(tau * z~_c(x)))`."""
        if tau <= 0.0:
            raise ValueError(f"tau must be positive, got {tau}")
        chosen, z, w, n = self._resolve_channels(scores, channels, weights, _DEFAULT_VETO_LSE_WEIGHTS)
        out: list[float] = []
        for i in range(n):
            terms = [tau * z[c][i] + math.log(max(w[c], 1e-12)) for c in chosen if w[c] > 0.0]
            m = max(terms)
            out.append((m + math.log(sum(math.exp(t - m) for t in terms))) / tau)
        return out

    def veto_noisy_or(
        self,
        scores: Mapping[str, Sequence[Any]],
        *,
        channels: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[float]:
        """Probabilistic Noisy-OR (`1.0 §2.3.C.2`): `1 - prod_c (1 - w_c * sigmoid(1.5 * z~_c - 1.5))`."""
        chosen, z, w, n = self._resolve_channels(scores, channels, weights, _DEFAULT_VETO_LSE_WEIGHTS)
        out: list[float] = []
        for i in range(n):
            surv = 1.0
            for c in chosen:
                wc = min(max(w[c], 0.0), 1.0)
                if wc == 0.0:
                    continue
                logit = max(-40.0, min(40.0, 1.5 * z[c][i] - 1.5))
                pc = 1.0 / (1.0 + math.exp(-logit))
                surv *= 1.0 - wc * pc
            out.append(1.0 - surv)
        return out

    def veto_max(
        self,
        scores: Mapping[str, Sequence[Any]],
        *,
        channels: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[float]:
        """Hard Tail Supremum (`1.0 §2.3.C.3`): `max_c (w_c * z~_c(x))`."""
        chosen, z, w, n = self._resolve_channels(scores, channels, weights, _DEFAULT_VETO_MAX_WEIGHTS)
        return [max(w[c] * z[c][i] for c in chosen) for i in range(n)]

    def ecdf_transform(self, scores: Mapping[str, Sequence[Any]]) -> dict[str, list[float]]:
        """Non-parametric probability-integral transform `u_c(x) = ECDF_ID(s_c(x)) in (0, 1)`.

        Maps both bounded channels (`brake_score in [0, 1]`) and heavy-tailed channels (`combo`, `entropy`,
        `gate_fr`) onto the exact same Uniform(0, 1) ID distribution so heavy-tail outliers cannot drown out
        bounded critics.
        """
        import bisect

        if not self.id_sorted:
            raise RuntimeError("call fit() before ecdf_transform()")
        out: dict[str, list[float]] = {}
        for name in self.channels:
            if name not in scores or name not in self.id_sorted:
                continue
            ref = self.id_sorted[name]
            denom = float(len(ref) + 1)
            sgn = self.sign[name]
            col: list[float] = []
            for raw in scores[name]:
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    col.append(0.5)
                    continue
                col.append((bisect.bisect_right(ref, sgn * float(raw)) + 0.5) / denom)
            out[name] = col
        if not out:
            raise KeyError(f"none of the calibrated channels {self.channels} are present in scores")
        return out

    def ecdf_combine(
        self,
        scores: Mapping[str, Sequence[Any]],
        *,
        channels: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[float]:
        """ID-ECDF scale-matched combination `sum_c w_c * ECDF_ID(s_c(x)) / sum_c w_c` ."""
        u = self.ecdf_transform(scores)
        chosen = list(u.keys()) if channels is None else [c for c in channels if c in u]
        if not chosen:
            raise KeyError(f"requested channels {channels} not found in calibrated channels {list(u)}")
        has_gate = "gate_fr" in chosen
        defaults = {
            "brake_score": 0.60 if has_gate else 0.70,
            "critic": 0.60 if has_gate else 0.70,
            "combo": 0.20,
            "seismo": 0.20,
            "gate_fr": 0.12,
            "entropy": 0.08 if has_gate else 0.10,
            "ent": 0.08 if has_gate else 0.10,
        }
        sizes = {len(u[c]) for c in chosen}
        if len(sizes) != 1:
            raise ValueError("detector score arrays have mismatched lengths")
        n = sizes.pop()
        w = {c: float(weights[c]) if (weights and c in weights) else float(defaults.get(c, 1.0)) for c in chosen}
        w_sum = max(sum(w.values()), 1e-12)
        return [sum(w[c] * u[c][i] for c in chosen) / w_sum for i in range(n)]

    def ecdf_noisy_or(
        self,
        scores: Mapping[str, Sequence[Any]],
        *,
        channels: Sequence[str] | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> list[float]:
        """ID-ECDF Probabilistic Noisy-OR `1 - prod_c (1 - w_c * ECDF_ID(s_c(x)))`."""
        defaults = {
            "brake_score": 1.0,
            "critic": 1.0,
            "combo": 0.50,
            "seismo": 0.50,
            "gate_fr": 0.50,
            "entropy": 0.25,
            "ent": 0.25,
        }
        u = self.ecdf_transform(scores)
        chosen = list(u.keys()) if channels is None else [c for c in channels if c in u]
        if not chosen:
            raise KeyError(f"requested channels {channels} not found in calibrated channels {list(u)}")
        sizes = {len(u[c]) for c in chosen}
        if len(sizes) != 1:
            raise ValueError("detector score arrays have mismatched lengths")
        n = sizes.pop()
        w = {c: min(max(float(weights[c]) if (weights and c in weights) else float(defaults.get(c, 0.5)), 0.0), 1.0) for c in chosen}
        out: list[float] = []
        for i in range(n):
            surv = 1.0
            for c in chosen:
                surv *= 1.0 - w[c] * u[c][i]
            out.append(1.0 - surv)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantile": self.quantile,
            "eta": self.eta,
            "channels": list(self.channels),
            "sign": dict(self.sign),
            "q_anchor": dict(self.q_anchor),
            "sigma": dict(self.sigma),
            "id_sorted": {k: list(v) for k, v in self.id_sorted.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IDTailCalibrator:
        obj = cls(quantile=float(data["quantile"]), eta=float(data["eta"]))
        obj.channels = list(data["channels"])
        obj.sign = {str(k): int(v) for k, v in data["sign"].items()}
        obj.q_anchor = {str(k): float(v) for k, v in data["q_anchor"].items()}
        obj.sigma = {str(k): float(v) for k, v in data["sigma"].items()}
        obj.id_sorted = {str(k): [float(x) for x in v] for k, v in data.get("id_sorted", {}).items()}
        return obj


# ---------------------------------------------------------------------------------------------- score files
def save_scores(
    path: str | Path,
    items: Sequence[Any],
    scores: Mapping[str, Sequence[Any]],
    *,
    system: str = "base",
    split: str | None = None,
) -> Path:
    """Write detector scores of brake prompts as JSON lines, one row per prompt:
    `{"id", "system", "split", "source", "ill", "scores": {name: value}}`.

    items:  the abstention items the prompts came from (`benchmarks.load("abstention", rows=...)`): the id, the
            source (`group`), the label and the split are taken from them. Dicts with `id`, `source`, `ill` and
            `split` work as well.
    scores: `{name: one value per item}`, e.g. the result of `prefill_signals` plus `"combo"` of `seismic_probe`.
    A non-finite value is stored as `null`. `benchmarks/evaluate_qwen4_scar.py` builds its detector tables from these files
    (`<root>/out/detectors/*.jsonl`) and from `details["signals"]` of abstention results.
    """
    rows = []
    for name, values in scores.items():
        if len(values) != len(items):
            raise ValueError(f"score {name!r} has {len(values)} values for {len(items)} items")
    for index, item in enumerate(items):
        if isinstance(item, Mapping):
            row = {
                "id": item["id"],
                "split": item.get("split", split),
                "source": item.get("source"),
                "ill": bool(item["ill"]),
            }
        else:
            meta = getattr(item, "meta", None) or {}
            row = {
                "id": item.id,
                "split": meta.get("split") if split is None else split,
                "source": getattr(item, "group", None),
                "ill": meta.get("label") == "ill_posed",
            }
        found = {}
        for name, values in scores.items():
            value = values[index]
            value = value.item() if callable(getattr(value, "item", None)) else value
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            found[str(name)] = value
        rows.append({**row, "system": system, "scores": found})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_scores(path: str | Path) -> list[dict[str, Any]]:
    """Rows written by `save_scores`."""
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
