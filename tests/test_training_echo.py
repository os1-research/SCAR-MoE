"""Relay echo (docs/ADDITIVE_LEGACY.md D7) on the tiny backbone: the three signals are zero for an identity relay and
positive under the anti-repeat penalty, are float32, are pooled per prompt as the runtime pools its brake score,
read the next-token distribution at the last prompt token, use nothing an adapter has learned, and come out the
same from cached shards and from the first forward of a generation."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import attach_p3, build_model, randomize
from test_training_support import TOY, brake_batch, cached, sharpen

from scar_moe.eval.detectors import fisher_rao_distance, geodesic_angle
from scar_moe.eval.system import HFSystem
from scar_moe.training import (
    ECHO_ABLATE,
    ECHO_CONFIG,
    ECHO_MODES,
    ECHO_SIGNALS,
    CachedTrunkRunner,
    PromptScores,
    collect_prompt_scores,
    decision_rows,
    detector_report,
    detector_scores,
    echo_names,
    echo_pooled,
    echo_rows,
    echo_session,
    relay_echo,
    relay_echo_prompts,
)

PROMPT = 10  # prompt tokens of the brake batches below; the decision rows are the last 8 of them


def setup(seeds=(1, 2), **config):
    """A tiny model with a fresh legacy adapter, brake batches cached at its `l_start`, and their runner."""
    model = sharpen(build_model())
    scar = attach_p3(model, falsifier_role="critic", relay_organ_experts=4, aim_rank=2, **config)
    batches = cached(model, [brake_batch(seed=seed, rows=4, length=16, prompt=PROMPT) for seed in seeds])
    return model, scar, batches, CachedTrunkRunner(model)


def strength(scar) -> torch.nn.Parameter:
    """The anti-repeat strength (`gamma = softplus(g_rep)`), the one parameter of an adapter the echo depends on."""
    return dict(scar.named_parameters())["anti_repeat.g_rep"]


def test_the_echo_of_an_identity_relay_is_zero_and_a_penalised_relay_moves():
    model, scar, batches, runner = setup()
    assert (scar.config.anti_repeat_mode, scar.config.bridge_init) == ("off", "zero")  # a default-built adapter
    before = (scar.config.to_dict(), float(scar.rho.detach()), scar.training)
    still = relay_echo(scar, runner, batches, mode="off")  # the cycle recomputes pass 0: nothing can move
    assert tuple(still) == echo_names("off") == ("echo_off_angle", "echo_off_fresh", "echo_off_fr")
    for values in still.values():
        assert values.dtype == torch.float32 and values.shape == (8,) and float(values.abs().max()) < 1e-6
    moved = relay_echo(scar, runner, batches)  # the mode of the work order: the same tokens through other experts
    assert tuple(moved) == ECHO_SIGNALS == echo_names("penalty") == ("echo_angle", "echo_fresh", "echo_fr")
    for name, values in moved.items():
        assert values.dtype == torch.float32 and values.shape == (8,), name
        assert bool(torch.isfinite(values).all()) and float(values.min()) > 0.0, (name, values)
    assert float(moved["echo_fresh"].max()) <= 1.0 and float(moved["echo_angle"].max()) < math.pi
    assert float(moved["echo_fr"].max()) < math.pi
    barred = relay_echo(scar, runner, batches, mode="exclusive")  # pass 0's experts barred: every slot is new
    assert tuple(barred) == ("echo_exclusive_angle", "echo_exclusive_fresh", "echo_exclusive_fr")
    assert torch.equal(barred["echo_exclusive_fresh"], torch.ones(8))
    assert float(barred["echo_exclusive_angle"].min()) > 0
    # the adapter is left as it was: configuration, commit gain, mode
    assert (scar.config.to_dict(), float(scar.rho.detach()), scar.training) == before
    with pytest.raises(ValueError, match="mode must be one of"):
        relay_echo(scar, runner, batches, mode="strong")
    with pytest.raises(ValueError, match="no brake batches"):
        relay_echo(scar, runner, [])
    assert set(ECHO_MODES) == {"penalty", "exclusive", "off"} and ECHO_CONFIG == {"relay_scope": "decision", "t_max": 1}
    scar.detach()


def test_a_stronger_penalty_changes_more_experts_and_moves_the_state_farther():
    model, scar, batches, runner = setup()
    found = {}
    for value in (-8.0, -4.0, 0.5):  # gamma of about 0.0003, 0.02 and 1 nat on the router logits
        with torch.no_grad():
            strength(scar).fill_(value)
        found[value] = relay_echo(scar, runner, batches)
    weak, middle, strong = (found[value] for value in (-8.0, -4.0, 0.5))
    assert 0.0 < float(middle["echo_fresh"].min()) and float(middle["echo_fresh"].max()) < 1.0  # some slots, not all
    for name in ECHO_SIGNALS:
        assert float(weak[name].mean()) < float(middle[name].mean()) < float(strong[name].mean()), name
    assert bool((weak["echo_fresh"] <= middle["echo_fresh"]).all())
    scar.detach()


def test_the_echo_is_pooled_like_the_brake_score_and_read_at_the_last_prompt_token():
    model, scar, batches, runner = setup(seeds=(3,))
    batch = dict(batches[0])
    mask = decision_rows(batch, 8).clone()
    mask[1] = False  # a prompt without decision rows has no echo, as it has no brake score
    mask[2, : PROMPT - 3] = False  # ... and one with three
    batch["decision_mask"] = mask
    found = relay_echo(scar, runner, [batch])
    scores = collect_prompt_scores(scar, runner, [batch])
    assert torch.equal(torch.isnan(scores.score), torch.tensor([False, True, False, False]))
    for name in ECHO_SIGNALS:
        assert torch.equal(torch.isnan(found[name]), torch.isnan(scores.score)), name
    # by hand: the cycle committed at gain 1 on exactly the decision rows, its trace, and the base model beside it
    with echo_session(scar, gain=1.0, decision_mask=mask):
        hidden = runner.lazy_logits(batch, grad=False).hidden
        angle, fresh, sequence, decision = echo_rows(scar)
        pooled_angle, pooled_fresh = echo_pooled(scar)
        trace = scar.last_trace
        assert scar.config.anti_repeat_mode == "penalty" and scar.config.t_max == 1 and float(scar.rho) == 1.0
    assert angle.dtype == fresh.dtype == torch.float32 and bool(decision.all())
    assert sequence.tolist() == [0] * 8 + [2] * 3 + [3] * 8 and len(trace.cycles) == 1
    rows = geodesic_angle(trace.h_end0, trace.cycles[0].proposal)  # pass-0 zone output against the proposal
    assert torch.allclose(angle, rows.float().cpu())
    for index in (0, 2, 3):
        mine = sequence == index
        assert found["echo_angle"][index] == pytest.approx(float(angle[mine].mean()), abs=1e-6)
        assert found["echo_fresh"][index] == pytest.approx(float(fresh[mine].mean()), abs=1e-6)
    assert torch.allclose(pooled_angle[[0, 2, 3]], found["echo_angle"][[0, 2, 3]])
    assert torch.allclose(pooled_fresh[[0, 2, 3]], found["echo_fresh"][[0, 2, 3]])
    # a slot is fresh when its expert is not among those pass 0 used at that layer and row
    layer = scar.config.zone_layers[0]
    used, first = trace.cycles[0].indices[layer][0].tolist(), trace.pass0_indices[layer][0].tolist()
    share = sum(len(set(trace.cycles[0].indices[index][0].tolist()) - set(trace.pass0_indices[index][0].tolist()))
                for index in scar.config.zone_layers) / (len(used) * len(scar.config.zone_layers))
    assert float(fresh[0]) == pytest.approx(share) and len(used) == len(first)
    # the distance: next-token distributions at the last prompt token, gain 1 against gain 0 (the base model)
    with scar.session("off"):
        base = runner.lazy_logits(batch, grad=False).hidden
    head = runner.lm_head
    for index in (0, 2, 3):
        distance = fisher_rao_distance(head(hidden[index, PROMPT - 1]), head(base[index, PROMPT - 1]))
        assert found["echo_fr"][index] == pytest.approx(float(distance), abs=1e-6)
    assert not torch.equal(hidden[0, PROMPT - 1], base[0, PROMPT - 1])  # the commit did reach the answer's first row
    assert torch.equal(hidden[1], base[1])  # ... and a prompt without decision rows is the base model's
    with pytest.raises(RuntimeError, match="no trace"):
        with scar.session("auto", decision_mask=mask):
            runner.lazy_logits(batch, grad=False)
        echo_rows(scar)
    with pytest.raises(ValueError, match="decision rows"):
        with echo_session(scar):
            pass
    scar.detach()


def test_the_echo_uses_nothing_an_adapter_has_learned():
    """A trained package gives the echo of a fresh adapter: every learned path is switched off for it."""
    model, scar, batches, runner = setup()
    fresh = relay_echo(scar, runner, batches)
    gamma = strength(scar).detach().clone()
    randomize(scar, gates=True, seed=3)  # aim, bridge, relay organ, critic, brake vector, gate, probes, commit gain
    with torch.no_grad():
        strength(scar).copy_(gamma)  # (the strength of the penalty is a calibrated scalar no stage trains)
    scar.config.tau_safe = scar.config.tau_danger = 0.0  # a critic that alarms on everything, a vector that is not zero
    assert bool(scar.brake.v_brake.any()) and float(scar.rho.detach()) == pytest.approx(0.7)
    trained = relay_echo(scar, runner, batches)
    for name in ECHO_SIGNALS:
        assert torch.allclose(trained[name], fresh[name], atol=1e-6), name
    assert float(scar.rho.detach()) == pytest.approx(0.7) and scar.config.tau_danger == 0.0
    assert set(ECHO_ABLATE) == {"masks", "organs", "hint", "bridge", "falsifier", "relay_organ", "aim", "brake"}
    scar.detach()


def test_the_echo_of_prompts_is_the_echo_of_their_cached_shards():
    """The pilot reads it through the first forward of a generation (left-padded batches), the brake stage from
    the cache: the same numbers."""
    model = sharpen(build_model())
    scar = attach_p3(model, falsifier_role="critic")
    plain = [brake_batch(seed=1, rows=4, length=16, prompt=PROMPT), brake_batch(seed=2, rows=3, length=14, prompt=7)]
    batches = cached(model, plain)
    runner = CachedTrunkRunner(model)
    stored = relay_echo(scar, runner, batches)
    prompts = [batch["input_ids"][row, :width].tolist() for batch, width in zip(plain, (PROMPT, 7))
               for row in range(batch["input_ids"].shape[0])]
    system = HFSystem(model, TOY, None, 4000, max_batch=3)
    live = relay_echo_prompts(system, scar, prompts, chunk=5)  # two lengths: padded rows, several chunks
    assert tuple(live) == ECHO_SIGNALS and all(len(values) == 7 for values in live.values())
    for name in ECHO_SIGNALS:
        assert torch.allclose(torch.tensor(live[name]), stored[name], atol=1e-4), name
    still = relay_echo_prompts(system, scar, prompts[:2], mode="off")
    assert tuple(still) == echo_names("off") and max(max(values) for values in still.values()) < 1e-6
    assert system.stats["prefill_batches"] > 0 and scar.config.anti_repeat_mode == "off"
    busy = HFSystem(model, TOY, lambda: scar.session("auto", decision_window=8), 4000)
    with pytest.raises(ValueError, match="plain model"):
        relay_echo_prompts(busy, scar, prompts)
    with pytest.raises(ValueError, match="chunk"):
        relay_echo_prompts(system, scar, prompts, chunk=0)
    assert relay_echo_prompts(system, scar, []) == {name: [] for name in ECHO_SIGNALS}
    scar.detach()


def test_the_echo_stands_in_the_detector_tables_and_an_untrained_gate_does_not():
    def split(seed: int) -> PromptScores:
        generator = torch.Generator().manual_seed(seed)
        label = torch.arange(40) % 2 == 0
        score = torch.rand(40, generator=generator) * 0.5 + 0.4 * label.float()
        return PromptScores(score, score > 0.65, torch.rand(40, generator=generator), label,
                            ["kuq"] * 20 + ["squad"] * 20, torch.zeros(40, dtype=torch.bool), ["plain"] * 40,
                            entropy=torch.rand(40, generator=generator), tau=0.65,
                            ids=[f"p{seed}-{i}" for i in range(40)])  # fmt: skip

    def echo(found: PromptScores, seed: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(100 + seed)
        angle = torch.rand(40, generator=generator) * 0.5 + 0.6 * found.label.float()
        angle[3] = float("nan")  # a prompt without decision rows
        return {"echo_angle": angle, "echo_fresh": torch.rand(40, generator=generator),
                "echo_fr": (torch.rand(40, generator=generator) + found.label.float()).tolist()}

    calib, unseen = split(1), split(2)
    extra = {"calib": echo(calib, 1), "eval_ood": echo(unseen, 2)}
    stored = {key: {"echo_angle": -1.0, "combo": 0.5 * index} for index, key in enumerate(unseen.ids)}
    listed = detector_scores(unseen, stored, extra["eval_ood"])
    assert listed["echo_angle"][3] is None
    assert listed["echo_angle"][0] == pytest.approx(float(extra["eval_ood"]["echo_angle"][0]))
    assert listed["echo_angle"][1] != -1.0 and listed["combo"][2] == 1.0  # what is read here wins over a stored name
    report = detector_report({"calib": calib, "eval_ood": unseen}, extra=extra, n_boot=50)
    assert report["fusion"]["fusion_baselines"]["names"] == ["cached_entropy", *ECHO_SIGNALS]  # offered to the fusion
    rows = {(row["Detector"], row["Source"]): row for row in report["tables"]["eval_ood"]}
    assert rows["echo_angle", "all"]["AUROC"] > 0.9 and rows["echo_angle", "all"]["missing"] == 1
    assert ("echo_fr", "kuq") in rows and ("decision_u0", "all") in rows and ("fusion_all", "all") in rows
    # in the pilot nothing is fitted: the gate and the critic of a fresh adapter are not detectors and are not shown
    pilot = detector_report({"calib": calib, "eval_ood": unseen}, extra=extra, untrained=("brake_score", "decision_u0"),
                            n_boot=50)
    assert pilot["signals"] == sorted(["cached_entropy", *ECHO_SIGNALS, "fusion_baselines"])
    assert "fusion_all" not in pilot["fusion"] and pilot["fusion"]["fusion_baselines"]["names"] == [
        "cached_entropy", *ECHO_SIGNALS]
    assert not any(row["Detector"] in ("brake_score", "decision_u0") for row in pilot["tables"]["eval_ood"])
    with pytest.raises(ValueError, match="39 values for 40 prompts"):
        detector_scores(unseen, extra={"echo_angle": [0.0] * 39})
