"""Entropy gate, per-token row selection (A4), padding exclusion and audit sampling."""

from __future__ import annotations

import pytest
import torch
from conftest import attach, balance_gate, logits_of, make_ids, randomize, step_decode

from scar_moe.gate import (
    ModeClassifier,
    StreamSummary,
    UncertaintyProbe,
    audit_mask,
    position_hash,
    select_relay_rows,
    valid_rows,
)


# ---------------------------------------------------------------------------------------------- probes
def test_stream_summary_is_rms_normalised_mean_of_streams():
    summary = StreamSummary(hidden_size=8, hc_count=4)
    state = torch.randn(5, 32, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    out = summary(state)
    mean = state.float().view(5, 4, 8).mean(1)
    expected = mean * torch.rsqrt(mean.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert out.dtype == torch.float32 and torch.allclose(out, expected, atol=1e-6)


def test_probe_starts_near_init_prob_and_classifier_shapes():
    torch.manual_seed(0)
    probe = UncertaintyProbe(hidden_size=64, hc_count=4, rank=32, init_prob=0.05)
    classifier = ModeClassifier(hidden_size=64, hc_count=4, bottleneck=128, num_domains=5)
    state = torch.randn(40, 256)
    u = probe(state)
    assert u.shape == (40,) and (u - 0.05).abs().max() < 0.02
    assert bool(probe.weight.any())  # only write gates are zero-initialised (A9)
    assert classifier(state).shape == (40, 5)


def test_nothing_loops_at_init(model, ids):
    scar = attach(model)
    base_calls = []
    handle = model.model.layers[4].mlp.shared_expert.register_forward_hook(lambda m, a, o: base_calls.append(1))
    logits_of(model, ids)
    handle.remove()
    summary = scar.last_telemetry.summary()
    assert summary["gated_fraction"] == 0.0 and summary["relay_fraction"] == 0.0
    assert summary["extra_expert_evals"] == 0 and summary["active_param_multiple"] == 1.0
    assert abs(summary["mean_u0"] - 0.05) < 0.02
    assert scar.last_outputs.num_rows == 0 and scar.last_outputs.d_clash.shape == (2, 0)
    assert len(base_calls) == 1


# ---------------------------------------------------------------------------------------------- row selection
def test_select_rows_threshold_force_and_padding():
    u = torch.tensor([0.1, 0.6, 0.5, 0.9, 0.2, 0.7])
    valid = torch.tensor([True, True, True, False, True, True])
    decision = select_relay_rows(u, 0.5, valid=valid)
    assert decision.rows.tolist() == [1, 2, 5] and not decision.audited.any()
    assert select_relay_rows(u, 0.5, valid=valid, force=True).rows.tolist() == [0, 1, 2, 4, 5]
    assert select_relay_rows(u, 0.5, valid=valid, force=False).rows.numel() == 0
    mask = torch.tensor([True, False, False, True, False, True])
    assert select_relay_rows(u, 0.5, valid=valid, force=mask).rows.tolist() == [0, 5]  # padding is never relayed
    audit = torch.tensor([True, True, False, True, True, False])
    decision = select_relay_rows(u, 0.5, valid=valid, audit=audit)
    assert decision.gated.nonzero().flatten().tolist() == [1, 2, 5]
    assert decision.audited.nonzero().flatten().tolist() == [0, 4]  # fast-path, valid rows only
    assert decision.rows.tolist() == [0, 1, 2, 4, 5]


def test_training_selection_is_per_token_independent_and_seeded():
    u = torch.full((4000,), 0.1)
    u[:10] = 0.9
    first = select_relay_rows(u, 0.5, training=True, explore_prob=0.25, generator=torch.Generator().manual_seed(3))
    again = select_relay_rows(u, 0.5, training=True, explore_prob=0.25, generator=torch.Generator().manual_seed(3))
    other = select_relay_rows(u, 0.5, training=True, explore_prob=0.25, generator=torch.Generator().manual_seed(4))
    assert torch.equal(first.rows, again.rows) and not torch.equal(first.rows, other.rows)
    assert first.gated[:10].all()  # {u >= tau_loop} is always kept: no top-u ranking
    assert abs(first.gated[10:].float().mean().item() - 0.25) < 0.03
    # audit sampling belongs to inference and is ignored in training
    audit = torch.ones(4000, dtype=torch.bool)
    assert not select_relay_rows(u, 0.5, training=True, audit=audit).audited.any()
    assert select_relay_rows(u, 0.5, training=True).rows.tolist() == list(range(10))


def test_relay_max_rows_is_a_uniform_training_only_valve():
    u = torch.full((1000,), 0.9)
    capped = select_relay_rows(u, 0.5, training=True, max_rows=100, generator=torch.Generator().manual_seed(0))
    assert capped.rows.numel() == 100
    assert 300 < capped.rows.float().mean().item() < 700  # uniform subsample, not the first / highest rows
    assert select_relay_rows(u, 0.5, training=False, max_rows=100).rows.numel() == 1000
    generator = torch.Generator().manual_seed(0)
    assert select_relay_rows(u, 0.5, training=True, force=True, max_rows=7, generator=generator).rows.numel() == 7


def test_valid_rows_from_layer_kwargs():
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    assert valid_rows({"conv_mask": mask}, 2, 5).tolist() == mask.flatten().bool().tolist()
    # Without conv_mask the padding is recovered from the cumulative valid-token counts of the compression mask.
    counts = torch.nn.functional.pad(mask.cumsum(-1), (1, 0))
    assert valid_rows({"conv_mask": None, "attention_mask": counts}, 2, 5).tolist() == mask.flatten().bool().tolist()
    longer = torch.cat([torch.zeros(2, 3, dtype=torch.long), counts], dim=1)  # history before the current tokens
    assert valid_rows({"attention_mask": longer}, 2, 5).tolist() == mask.flatten().bool().tolist()
    assert valid_rows({}, 2, 5) is None and valid_rows({"conv_mask": mask}, 2, 4) is None


def test_padding_rows_are_never_relayed(model):
    ids = make_ids(2, 9)
    attention = torch.ones(2, 9, dtype=torch.long)
    attention[1, 6:] = 0
    scar = attach(model)
    randomize(scar, gates=True)
    with scar.session("strict_causal"), torch.no_grad():
        model(input_ids=ids, attention_mask=attention)
    telemetry = scar.last_telemetry
    assert torch.equal(telemetry.valid, attention.bool())
    assert torch.equal(telemetry.gated, attention.bool()) and (telemetry.cycles[~attention.bool()] == 0).all()
    assert torch.equal(scar.last_outputs.valid, attention.bool())
    # The same mask given through the session wins over whatever reaches the layer.
    override = torch.ones(2, 9, dtype=torch.long)
    override[0, :2] = 0
    with scar.session("strict_causal", attention_mask=override), torch.no_grad():
        model(input_ids=ids)
    assert torch.equal(scar.last_telemetry.gated, override.bool())
    with scar.session("auto", attention_mask=torch.ones(3, 9)), pytest.raises(ValueError, match="attention_mask"):
        logits_of(model, ids)


# ---------------------------------------------------------------------------------------------- audit sampling
def test_audit_hash_is_deterministic_layout_free_and_calibrated():
    positions = torch.arange(20000)
    chosen = audit_mask(positions, seed=7, fraction=0.25)
    assert abs(chosen.float().mean().item() - 0.25) < 0.02
    assert torch.equal(chosen, audit_mask(positions, seed=7, fraction=0.25))
    assert not torch.equal(chosen, audit_mask(positions, seed=8, fraction=0.25))
    # The choice depends on the absolute position only, whatever the batch layout.
    shuffled = torch.randperm(20000, generator=torch.Generator().manual_seed(0))
    assert torch.equal(audit_mask(positions[shuffled].view(100, 200), 7, 0.25).flatten(), chosen[shuffled])
    assert not audit_mask(positions, 7, 0.0).any() and audit_mask(positions, 7, 1.0).all()
    # Nested: a larger fraction audits a superset of the rows.
    assert (audit_mask(positions, 7, 0.5) | ~chosen).all()
    hashed = position_hash(positions, 7)
    assert int(hashed.min()) >= 0 and int(hashed.max()) < 2**32


def test_audit_rows_are_marked_separately_and_do_not_depend_on_batch_layout(model):
    ids = make_ids(2, 12)
    scar = attach(model, audit_fraction=0.5, audit_seed=2)
    randomize(scar, gates=True)
    gate = balance_gate(scar, model, ids)
    full = logits_of(model, ids)
    telemetry = scar.last_telemetry
    gated, audited = telemetry.gated, telemetry.audited
    assert torch.equal(gated, gate) and audited.sum() >= 2 and not (gated & audited).any()
    expected = audit_mask(torch.arange(12), 2, 0.5)
    assert torch.equal(audited, expected.expand(2, 12) & ~gated)
    assert torch.equal(telemetry.cycles > 0, gated | audited)
    summary = telemetry.summary()
    assert summary["audited_fraction"] == pytest.approx(audited.float().mean().item())
    assert summary["relay_fraction"] == pytest.approx(summary["gated_fraction"] + summary["audited_fraction"])
    outputs = scar.last_outputs
    assert torch.equal(outputs.audited, audited.flatten()[outputs.rows])

    # Each sequence alone, and token-by-token cached decoding, audit exactly the same tokens.
    for row in range(2):
        logits_of(model, ids[row : row + 1])
        assert torch.equal(scar.last_telemetry.audited[0], audited[row])
    flags = []
    cache = None
    with torch.no_grad():
        for t in range(12):
            out = model(input_ids=ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = out.cache
            flags.append(scar.last_telemetry.audited)
    assert torch.equal(torch.cat(flags, dim=1), audited)
    stepped, _ = step_decode(model, ids)
    assert (stepped - full).abs().max() <= 1e-5  # I3 holds with audit sampling on


def test_audit_respects_modes_and_training(model, ids):
    scar = attach(model, audit_fraction=0.5)
    randomize(scar, gates=True)
    with scar.session("strict_causal"):
        logits_of(model, ids)
    assert scar.last_telemetry.gated.all() and not scar.last_telemetry.audited.any()
    with scar.session("fast"):
        logits_of(model, ids)
    assert not scar.last_telemetry.relayed.any()
    with scar.session("auto", force_relay_mask=False):
        logits_of(model, ids)
    assert not scar.last_telemetry.relayed.any()
    scar.train()
    scar.config.explore_prob = 0.0
    with torch.no_grad():
        model(input_ids=ids)
    assert not scar.last_telemetry.audited.any()


def test_audit_uses_absolute_positions_given_to_begin_forward(model):
    """With the decoder layers driven directly, positions come from `begin_forward`."""
    ids = make_ids(1, 8)
    scar = attach(model, audit_fraction=0.5, audit_seed=3)
    with scar.session("auto"), torch.no_grad():
        model(input_ids=ids, position_ids=torch.arange(100, 108)[None])
        shifted = scar.last_telemetry.audited.clone()
    assert torch.equal(shifted[0], audit_mask(torch.arange(100, 108), 3, 0.5))
    captured = {}
    layer = model.model.layers[scar.config.l_start]
    handle = layer.register_forward_pre_hook(lambda m, a, k: captured.update(args=a, kwargs=dict(k)), with_kwargs=True)
    logits_of(model, ids)
    handle.remove()
    with torch.no_grad():
        scar.begin_forward(past_length=100)
        layer(*captured["args"], **captured["kwargs"])
    # The zone-start hook alone decides the rows; they follow the positions passed explicitly.
    assert torch.equal(scar._state.decision.audited, shifted.flatten())
    with torch.no_grad():
        scar.begin_forward(position_ids=torch.arange(100, 108)[None])
        layer(*captured["args"], **captured["kwargs"])
    assert torch.equal(scar._state.decision.audited, shifted.flatten())
