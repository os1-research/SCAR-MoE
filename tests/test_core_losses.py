"""Pure loss functions used by the training stages (`scar_moe.losses`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from conftest import attach, make_ids, randomize

from scar_moe.losses import counterfactual_margin_loss, distill_kl, ortho_loss, ponder_budget_loss


def test_counterfactual_margin_loss():
    d_pos = torch.tensor([0.1, 0.4, 0.6])
    d_neg = torch.tensor([0.9, 0.5, 0.2])
    loss = counterfactual_margin_loss(d_pos, d_neg, margin=0.3)
    expected = torch.tensor([0.0, 0.2, 0.7]).mean()  # max(0, margin - D(x, y-) + D(x, y+))
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)
    assert counterfactual_margin_loss(d_pos, d_pos + 1.0, 0.3).item() == 0.0
    assert counterfactual_margin_loss(torch.zeros(0), torch.zeros(0), 0.3).item() == 0.0  # empty batch, not NaN
    d_pos.requires_grad_(True)
    d_neg.requires_grad_(True)
    counterfactual_margin_loss(d_pos, d_neg, 0.3).backward()
    assert d_pos.grad.tolist() == pytest.approx([0.0, 1 / 3, 1 / 3])
    assert d_neg.grad.tolist() == pytest.approx([0.0, -1 / 3, -1 / 3])


def test_ponder_budget_loss():
    u = torch.tensor([[0.2, 0.4], [0.6, 0.8]], requires_grad=True)
    assert ponder_budget_loss(u, budget=0.3).item() == pytest.approx(0.2)
    assert ponder_budget_loss(u, budget=0.9).item() == 0.0
    mask = torch.tensor([[True, True], [False, False]])
    assert ponder_budget_loss(u, 0.1, mask).item() == pytest.approx(0.2)  # mean over the unmasked tokens only
    assert ponder_budget_loss(u, 0.1, torch.zeros(2, 2)).item() == 0.0
    ponder_budget_loss(u, 0.3).backward()
    assert torch.allclose(u.grad, torch.full((2, 2), 0.25))
    assert ponder_budget_loss(torch.zeros(0), 0.3).item() == 0.0


def test_distill_kl():
    generator = torch.Generator().manual_seed(0)
    student = torch.randn(2, 5, 11, generator=generator, requires_grad=True)
    teacher = torch.randn(2, 5, 11, generator=generator, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    temperature = 2.0
    loss = distill_kl(student, teacher, mask, temperature)
    log_s = F.log_softmax(student / temperature, -1)
    p_t = F.softmax(teacher / temperature, -1)
    per_token = F.kl_div(log_s, p_t, reduction="none").sum(-1)  # KL(teacher || student)
    assert loss.item() == pytest.approx((per_token[mask].mean() * temperature**2).item(), rel=1e-5)
    assert distill_kl(student, teacher, None, 1.0).item() == pytest.approx(
        F.kl_div(F.log_softmax(student, -1), F.softmax(teacher, -1), reduction="none").sum(-1).mean().item(), rel=1e-5
    )
    assert distill_kl(teacher, teacher, mask, temperature).item() == pytest.approx(0.0, abs=1e-6)
    assert distill_kl(student, teacher, torch.zeros(2, 5), temperature).item() == 0.0
    loss.backward()
    assert bool(student.grad.any()) and teacher.grad is None  # the teacher is a constant
    assert not bool(student.grad[0, 3:].any())  # masked positions carry no gradient
    half = distill_kl(student.detach().to(torch.bfloat16), teacher.detach().to(torch.bfloat16), mask)
    assert half.dtype == torch.float32 and torch.isfinite(half)


def test_losses_compose_on_adapter_outputs(model32):
    """The quantities the training stages need are all reachable from `scar.last_outputs`."""
    ids = make_ids(2, 10)
    scar = attach(model32)
    scar.add_organ("logic_plus", "logic")
    randomize(scar, gates=True)
    scar.train()
    answer = torch.zeros(2, 10, dtype=torch.bool)
    answer[:, 6:] = True  # relay forced on the answer span of each (x, y+) / (x, y-) pair
    with scar.session("auto", force_relay_mask=answer):
        student = model32(input_ids=ids).logits
    out = scar.last_outputs
    d_clash = out.to_dense(out.final_d_clash()).sum(-1) / answer.sum(-1)  # one clash score per sequence
    with scar.session("off"), torch.no_grad():
        teacher = model32(input_ids=ids).logits
    total = (
        counterfactual_margin_loss(d_clash[:1], d_clash[1:], margin=0.2)
        + 0.1 * ortho_loss(scar)
        + distill_kl(student, teacher, answer, temperature=2.0)
        + ponder_budget_loss(out.u0_all, budget=0.1)
    )
    assert total.ndim == 0 and torch.isfinite(total)
    total.backward()
    assert bool(scar.rho.grad) and bool(scar.verdict.P.grad.any()) and bool(scar.gate.proj.grad.any())
    assert bool(scar.organs["logic_plus"].layer(5).bank.lora.B_d.grad.any())
    assert all(p.grad is None for p in model32.parameters())


def test_depth1_anchor_kl_loss_protects_confident_pass0_and_frees_uncertain_rows():
    """Depth-1 anchor loss penalises relay drift on confident Pass-0 predictions while giving 0 loss on uncertain rows."""
    from scar_moe.losses import depth1_anchor_kl_loss

    # Row 0: high-confidence Pass-0 1-hop token (max prob > 0.99 > 0.70)
    # Row 1: uncertain multi-hop Pass-0 token (uniform over 8 classes -> max prob = 0.125 <= 0.70)
    base_logits = torch.zeros(2, 8, requires_grad=True)
    with torch.no_grad():
        base_logits[0, 0] = 8.0
    relayed_logits = torch.zeros(2, 8, requires_grad=True)
    with torch.no_grad():
        relayed_logits[0, 1] = 4.0  # relay wrongly flips confident row 0!
        relayed_logits[1, 3] = 5.0  # relay sharpens uncertain row 1 -> must NOT be penalised!

    loss = depth1_anchor_kl_loss(relayed_logits, base_logits, confidence_threshold=0.70)
    assert loss.item() > 1.0
    loss.backward()
    assert base_logits.grad is None, "base_logits must be treated as a detached teacher anchor"
    assert relayed_logits.grad is not None
    assert float(relayed_logits.grad[0].abs().sum()) > 0.1, "confident Pass-0 row must receive restorative gradient"
    assert float(relayed_logits.grad[1].abs().sum()) == 0.0, "uncertain multi-hop row must have exact 0 anchor penalty"

    # When all rows are uncertain, anchor loss is exact 0.0
    uncertain_only = depth1_anchor_kl_loss(relayed_logits[1:], base_logits[1:].detach(), confidence_threshold=0.70)
    assert uncertain_only.item() == 0.0
    # Identical logits yield exact 0.0
    assert depth1_anchor_kl_loss(base_logits.detach(), base_logits.detach(), confidence_threshold=0.70).item() == pytest.approx(0.0, abs=1e-6)
