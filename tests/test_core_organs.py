"""Organs as virtual experts : LoRA, banks, allocator, falsifier, isolation, ortho loss."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import ZONE, attach, build_model, logits_of, make_ids, randomize

from scar_moe import ScarConfig, ScarMoE, losses
from scar_moe.organs import ExpertAllocator, ExpertLoRA, VirtualExpertBank, null_space_rows, ortho_loss


def base_expert(experts, expert: int, x: torch.Tensor) -> torch.Tensor:
    index = torch.full((x.shape[0], 1), expert, dtype=torch.long)
    return experts.forward(x, index, torch.ones(x.shape[0], 1, dtype=x.dtype))


# ---------------------------------------------------------------------------------------------- LoRA
def test_expert_lora_is_the_base_expert_until_b_moves(model):
    experts = model.model.layers[4].mlp.experts
    lora = ExpertLoRA([2, 9, 13], hidden_size=64, intermediate_size=32, rank=4, alpha=8.0)
    assert lora.scale == 2.0 and not bool(lora.B_gu.any()) and not bool(lora.B_d.any()) and bool(lora.A_gu.any())
    x = torch.randn(6, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        for j, expert in enumerate([2, 9, 13]):
            assert torch.allclose(lora.expert_output(j, experts, x), base_expert(experts, expert, x), atol=1e-6)
        base = lora.expert_output(1, experts, x)
        lora.B_d.normal_(std=0.1)
        moved_down = lora.expert_output(1, experts, x)
        lora.B_d.zero_()
        lora.B_gu.normal_(std=0.1)
        moved_up = lora.expert_output(1, experts, x)
    assert not torch.allclose(moved_down, base) and not torch.allclose(moved_up, base)
    with pytest.raises(ValueError):
        ExpertLoRA([1, 1], 64, 32, 4, 8.0)


def test_expert_lora_low_rank_path_is_float32_on_a_bf16_backbone():
    model = build_model().to(torch.bfloat16)
    experts = model.model.layers[4].mlp.experts
    lora = ExpertLoRA([3], 64, 32, rank=4, alpha=8.0)
    with torch.no_grad():
        lora.B_d.normal_(std=0.1)
    x = torch.randn(5, 64, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    out = lora.expert_output(0, experts, x)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
    assert all(p.dtype == torch.float32 for p in lora.parameters())
    out.float().sum().backward()
    assert lora.B_d.grad is not None and lora.B_d.grad.dtype == torch.float32 and bool(lora.B_d.grad.any())


def test_null_space_rows():
    generator = torch.Generator().manual_seed(0)
    wide = torch.randn(24, 64, generator=generator)  # 2I < d: a true null space exists
    rows = null_space_rows(wide, 8, generator)
    assert rows.shape == (8, 64)
    assert (rows @ wide.T).abs().max() < 1e-4
    assert torch.allclose(rows @ rows.T, torch.eye(8), atol=1e-4)
    square = torch.randn(64, 64, generator=generator)  # no null space: least-read directions instead
    rows = null_space_rows(square, 8, generator)
    random = torch.linalg.qr(torch.randn(64, 8, generator=generator))[0].T
    assert torch.allclose(rows @ rows.T, torch.eye(8), atol=1e-4)
    assert (rows @ square.T).norm() < 0.5 * (random @ square.T).norm()
    with pytest.raises(ValueError):
        null_space_rows(torch.randn(4, 6), 8)


def test_read_side_null_space_init_makes_the_ortho_loss_vanish():
    wide = build_model(moe_intermediate_size=16)  # 2I = 32 < d = 64
    scar = attach(wide)
    scar.add_organ("extra", "logic", experts_per_layer=2)
    assert scar.ortho_loss().item() < 1e-8  # B = 0 (write side) and A_gu in null(W_gu) (read side)
    plain = attach(build_model(moe_intermediate_size=16), lora_null_space_init=False)
    assert plain.ortho_loss().item() > 1e-3
    square = attach(build_model())  # 2I = d: the least-read directions are used instead
    reference = attach(build_model(), lora_null_space_init=False)
    assert square.ortho_loss().item() < 0.5 * reference.ortho_loss().item()


def test_organs_added_to_a_loaded_adapter_are_initialised_as_configured(tmp_path):
    """Loading skips the null-space init of what it overwrites; that must not leak into organs added afterwards."""
    wide = build_model(moe_intermediate_size=16)  # 2I = 32 < d = 64: a true null space exists

    def read_overlap(organ) -> float:
        """Largest `|W_gu[e] A_gu[e]^T|` entry over the organ's experts: 0 when `A_gu` reads nothing `W_gu` reads."""
        worst = 0.0
        for layer in organ.layer_indices():
            lora, experts = organ.layer(layer).bank.lora, wide.model.layers[layer].mlp.experts
            for j, expert in enumerate(lora.expert_index.tolist()):
                worst = max(worst, (lora.A_gu[j] @ experts.gate_up_proj[expert].T).abs().max().item())
        return worst

    scar = attach(wide)
    scar.save_pretrained(tmp_path)
    scar.detach()
    loaded = ScarMoE.from_pretrained(wide, tmp_path)
    assert loaded.config.lora_null_space_init
    late = loaded.add_organ("late", "logic", experts_per_layer=2)
    assert read_overlap(late) < 1e-5 and loaded.ortho_loss().item() < 1e-8
    plain = loaded.add_organ("plain", "code", experts_per_layer=2, null_space_init=False)  # per-organ override
    assert read_overlap(plain) > 1e-3
    loaded.config.lora_null_space_init = False  # the config is read when the organ is added
    assert read_overlap(loaded.add_organ("unset", "chat", experts_per_layer=2)) > 1e-3
    loaded.detach()

    # The constructor's override covers what the constructor builds, nothing more.
    manual = ScarMoE(wide, ScarConfig.for_model(wide, **ZONE), null_space_init=False)
    assert manual.ortho_loss().item() > 1e-3  # the falsifier was built without the null-space init
    assert read_overlap(manual.add_organ("late", "logic", experts_per_layer=2)) < 1e-5


# ---------------------------------------------------------------------------------------------- virtual expert bank
def test_virtual_expert_bank_routes_over_its_own_experts(model):
    mlp = model.model.layers[5].mlp
    index = [1, 4, 6, 10, 15]
    bank = VirtualExpertBank(index, 64, 32, rank=4, alpha=8.0, top_k=2)
    x = torch.randn(9, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        out, chosen = bank(mlp, x)
        logits = x @ mlp.gate.weight[index].T
        top, slots = logits.topk(2, dim=-1)
        weights = torch.softmax(top, dim=-1)
        expected = torch.zeros(9, 64)
        for row in range(9):
            for k in range(2):
                expert = index[int(slots[row, k])]
                expected[row] += weights[row, k] * base_expert(mlp.experts, expert, x[row : row + 1])[0]
    assert chosen.shape == (9, 2) and torch.equal(chosen, torch.tensor(index)[slots])
    assert out.dtype == torch.float32 and torch.allclose(out, expected, atol=1e-6)
    with torch.no_grad():
        bank.router_delta[3] += 100.0 * x.mean(0).sign()  # dR steers the bank's own routing
        _, steered = bank(mlp, x)
    assert not torch.equal(steered, chosen)
    assert VirtualExpertBank([1, 2], 64, 32, 4, 8.0, top_k=5).top_k == 2
    empty, none = bank(mlp, x[:0])
    assert empty.shape == (0, 64) and none.shape == (0, 2)


def test_allocator_hands_out_disjoint_sets():
    allocator = ExpertAllocator(num_experts=16, top_k=4, seed=3)
    first = allocator.allocate(5, 4)
    second = allocator.allocate(5, 4, reserved=first)
    third = allocator.allocate(5, 4, reserved=first + second)
    assert len({*first, *second, *third}) == 12 and first == sorted(first)
    assert ExpertAllocator(16, 4, seed=3).allocate(5, 4) == first  # seeded fallback is deterministic
    assert ExpertAllocator(16, 4, seed=4).order(5) != allocator.order(5)  # another seed, another permutation
    assert allocator.order(5) != allocator.order(6)
    with pytest.raises(ValueError, match="cannot reserve"):
        allocator.allocate(5, 1, reserved=first + second + third)  # top_k experts must stay free


def test_organ_management(model32):
    scar = attach(model32)
    organ = scar.add_organ("logic_plus", "logic", rank=4, experts_per_layer=3, top_k=2)
    assert organ.layer_indices() == [3, 4, 5, 6] and scar.config.organs[0].layers == [3, 4, 5, 6]
    assert "organ:logic_plus" in scar.parameters_by_group()
    other = scar.add_organ("dialect", "chat", layers=[6, 7])
    for layer in range(8):
        sets = [bank.tolist() for bank in (
            [scar.falsifier.expert_index(layer)] if layer >= 5 and layer <= 6 else []
        )]
        sets += [o.layer(layer).expert_index.tolist() for o in (organ, other) if o.layer(layer) is not None]
        flat = [e for s in sets for e in s]
        assert len(flat) == len(set(flat)), f"expert sets overlap at layer {layer}"
    scar.check_expert_sets()
    assert all(not bool(layer.gain) for layer in organ.layers.values())  # zero-init write gate
    with pytest.raises(ValueError, match="already mounted"):
        scar.add_organ("dialect", "chat")
    with pytest.raises(ValueError, match="nothing trainable"):
        scar.add_organ("low", "code", layers=[1])
    with pytest.raises(ValueError, match="unknown domain"):
        scar.add_organ("x", "klingon")
    with pytest.raises(ValueError, match="rank"):
        scar.add_organ("x", "code", rank=48)
    with pytest.raises(ValueError, match="cannot reserve"):
        scar.add_organ("huge", "code", experts_per_layer=20)
    assert "huge" not in scar.organs and [s.name for s in scar.config.organs] == ["logic_plus", "dialect"]
    scar.remove_organ("dialect")
    assert list(scar.organs) == ["logic_plus"] and 7 not in scar._organ_layers
    with pytest.raises(KeyError):
        scar.remove_organ("dialect")


# ---------------------------------------------------------------------------------------------- I5 isolation
def test_i5_rows_with_zero_domain_weight_are_untouched_and_not_evaluated(model32):
    ids = make_ids(2, 12)
    scar = attach(model32, hard_mode_routing=True)
    organ = scar.add_organ("logic_plus", "logic")
    randomize(scar, gates=True)
    with torch.no_grad():
        scar.mode_classifier.head.normal_(std=3.0, generator=torch.Generator().manual_seed(0))
    first = scar.config.l_start
    mlp = model32.model.layers[first].mlp
    seen, evaluated = {}, []
    handle = mlp.register_forward_hook(lambda m, a, out: seen.update(out=out.reshape(-1, 64).clone()))
    probe = organ.layer(first).bank.register_forward_hook(lambda m, args, out: evaluated.append(args[1].shape[0]))
    with scar.session("auto", force_relay_mask=False):
        logits_of(model32, ids)
    mounted = seen["out"]
    weight = (scar.last_telemetry.domain == organ.domain_index).flatten()
    assert weight.any() and (~weight).any(), "the test needs tokens inside and outside the organ's domain"
    assert evaluated == [int(weight.sum())]  # rows with w = 0 are never evaluated
    probe.remove()
    scar.remove_organ("logic_plus")
    with scar.session("auto", force_relay_mask=False):
        logits_of(model32, ids)
    handle.remove()
    assert torch.equal(mounted[~weight], seen["out"][~weight])  # exactly zero direct contribution
    assert (mounted[weight] - seen["out"][weight]).abs().max() > 1e-4


@pytest.mark.parametrize("force", [False, True])
def test_i5_sequence_without_the_organs_domain_is_bit_identical(model32, ids, force):
    scar = attach(model32)
    scar.add_organ("logic_plus", "logic")
    scar.add_organ("coder", "code")
    randomize(scar, gates=True)
    calls = []
    for name in ("logic_plus", "coder"):
        for layer in scar.organs[name].layers.values():
            layer.bank.register_forward_hook(lambda m, a, o, name=name: calls.append(name))

    def run(mode):
        calls.clear()
        with scar.session(mode, force_relay_mask=force):
            return logits_of(model32, ids)

    chat_all, logic_all = run("core=chat"), run("core=logic")
    assert set(calls) == {"logic_plus"}  # the code organ is never evaluated for logic tokens
    scar.remove_organ("coder")
    logic_only = run("core=logic")
    scar.remove_organ("logic_plus")
    chat_none, logic_none = run("core=chat"), run("core=logic")
    assert not calls
    assert torch.equal(chat_all, chat_none)  # weight 0 on every token: as if the organs were not mounted
    assert torch.equal(logic_all, logic_only)  # ... no matter how many other organs are mounted
    assert not torch.equal(logic_only, logic_none)  # while the organ's own domain is live


def test_organ_gain_is_the_write_gate(model32, ids):
    base = logits_of(model32, ids)
    scar = attach(model32)
    organ = scar.add_organ("logic_plus", "logic", layers=[4, 7])
    randomize(scar, gates=False)
    with scar.session("core=logic", force_relay_mask=True):
        assert torch.equal(logits_of(model32, ids), base)
    with torch.no_grad():
        organ.layer(7).gain.fill_(0.5)  # a layer above the zone: pass 0 only
    with scar.session("core=logic", force_relay_mask=True):
        above = logits_of(model32, ids)
    with scar.session("auto", force_relay_mask=False):
        soft = logits_of(model32, ids)  # auto mode: weighted by the mode posterior
    with scar.session("core=logic", ablate="organs"):
        assert torch.equal(logits_of(model32, ids), base)
    with scar.session("fast", domain="logic"):
        assert torch.equal(logits_of(model32, ids), base)  # fast = single pass with masks only
    assert not torch.equal(above, base) and not torch.equal(soft, base) and not torch.equal(soft, above)


# ---------------------------------------------------------------------------------------------- falsifier / fork
def test_falsifier_stream_and_hypothesis_exclusion(model32, ids):
    scar = attach(model32, t_max=2)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0  # no consensus: both cycles run for every row
    with scar.session("auto", force_relay_mask=True, debug=True):
        logits_of(model32, ids)
    trace = scar.last_trace
    assert len(trace.cycles) == 2
    for cycle in trace.cycles:
        assert sorted(cycle.falsifier_indices) == [5, 6] and sorted(cycle.indices) == [3, 4, 5, 6]
        for layer in (5, 6):
            reserved = scar.falsifier.expert_index(layer)
            chosen = cycle.falsifier_indices[layer]
            assert chosen.shape == (ids.numel(), 4) and torch.isin(chosen, reserved).all()
            assert not torch.isin(cycle.indices[layer], reserved).any()  # -inf on D_l for the hypothesis router
            assert cycle.indices[layer].shape == (ids.numel(), 4)  # additive fork keeps all K slots
        assert ((cycle.d_clash >= 0) & (cycle.d_clash <= 1)).all()
    reserved = torch.cat([scar.falsifier.expert_index(layer) for layer in (5, 6)])
    assert torch.isin(torch.cat([trace.pass0_indices[5], trace.pass0_indices[6]]), reserved).any(), (
        "pass 0 is the unmodified router and may use the reserved experts"
    )
    with scar.session("auto", force_relay_mask=True, ablate="falsifier", debug=True):
        logits_of(model32, ids)
    assert not scar.last_trace.cycles[0].falsifier_indices and not bool(scar.last_trace.cycles[0].d_clash.any())


def test_split_fork_uses_shorter_tensors_and_history(model32, ids):
    scar = attach(model32, fork_mode="split", anti_repeat_mode="exclusive", t_max=2)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0
    calls = []
    experts = model32.model.layers[5].mlp.experts
    original = experts.forward

    def counting(x, index, weights):
        calls.append((tuple(index.shape), weights.clone()))
        return original(x, index, weights)

    experts.forward = counting
    try:
        with scar.session("auto", force_relay_mask=True, debug=True):
            out = logits_of(model32, ids)
    finally:
        del experts.forward
    n = ids.numel()
    assert [shape for shape, _ in calls] == [(n, 4), (n, 2), (n, 2)]  # pass 0, then ceil(K/2) slots per cycle
    for _, weights in calls[1:]:
        assert torch.allclose(weights.float().sum(-1), torch.ones(n), atol=1e-5)  # renormalised over the kept slots
    trace = scar.last_trace
    for layer, width in ((3, 4), (4, 4), (5, 2), (6, 2)):
        assert trace.cycles[0].indices[layer].shape == (n, width)
    # Only the contributing slots enter the anti-repeat history: cycle 2 avoids exactly those.
    for layer in (5, 6):
        used = torch.cat([trace.pass0_indices[layer], trace.cycles[0].indices[layer]], dim=1)
        fresh = trace.cycles[1].indices[layer]
        assert not (fresh.unsqueeze(-1) == used.unsqueeze(1)).any()
    assert torch.isfinite(out).all()
    assert scar.last_telemetry.extra_expert_evals == 2 * n * (4 + 4 + 2 + 2) + 2 * n * 2 * 4


# ---------------------------------------------------------------------------------------------- ortho loss
def test_ortho_loss_terms():
    generator = torch.Generator().manual_seed(0)
    experts = build_model(moe_intermediate_size=16).model.layers[4].mlp.experts
    first = ExpertLoRA([0, 1], 64, 16, rank=4, alpha=8.0)
    second = ExpertLoRA([2], 64, 16, rank=2, alpha=8.0)
    for lora in (first, second):
        lora.init_read_null_space(experts, generator)
    assert ortho_loss({4: [first, second]}, {4: experts}).item() < 1e-8
    basis = torch.linalg.qr(torch.randn(64, 64, generator=generator))[0]
    with torch.no_grad():
        first.B_d.copy_(basis[:, :8].T.reshape(2, 4, 64).transpose(1, 2))
        second.B_d.copy_(basis[:, 8:10].T.reshape(1, 2, 64).transpose(1, 2))
    assert ortho_loss({4: [first, second]}, {4: experts}).item() < 1e-8  # orthogonal write subspaces
    with torch.no_grad():
        second.B_d.copy_(first.B_d[:1, :, :2])  # share two write directions with the first organ
    cross = ortho_loss({4: [first, second]}, {4: experts}).item()
    assert cross == pytest.approx(2.0 * 2.0 / (4 * 2), rel=1e-4)  # sum_{m != n} ||B_m^T B_n||_F^2 / (r_m r_n)
    with torch.no_grad():
        first.A_gu[0, 0].copy_(experts.gate_up_proj[0][0])  # read exactly what the base expert reads
    read = ortho_loss({4: [first]}, {4: experts}).item()
    row, weight = experts.gate_up_proj[0][0], experts.gate_up_proj[0]
    expected = ((weight @ row).pow(2).sum() / (first.A_gu[0].pow(2).sum() * weight.pow(2).sum())).item()
    assert read == pytest.approx(expected, rel=1e-3) and read > 1e-4
    assert float(ortho_loss({}, {})) == 0.0


def test_ortho_loss_on_the_adapter_is_differentiable(model32):
    scar = attach(model32)
    scar.add_organ("logic_plus", "logic")
    scar.add_organ("coder", "code")
    randomize(scar, gates=True)
    loss = losses.ortho_loss(scar)
    assert loss.ndim == 0 and loss.item() > 0 and loss.item() == pytest.approx(scar.ortho_loss().item())
    loss.backward()
    for name in ("logic_plus", "coder"):
        lora = scar.organs[name].layer(5).bank.lora
        assert bool(lora.B_d.grad.any()) and bool(lora.A_gu.grad.any())
    assert bool(scar.falsifier.layer(5).bank.lora.B_d.grad.any())
    assert all(p.grad is None for p in model32.parameters())
    assert math.isfinite(loss.item())
