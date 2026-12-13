"""`run_pipeline` end to end on the tiny backbone with a toy tokenizer: the legacy order by default, the stages
of legacy by name, and the trained adapter's round trip."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch
from conftest import attach, attach_p2, build_model, logits_of, make_ids
from test_training_support import Snapshot, toy_encode

from scar_moe import ScarMoE
from scar_moe.backbone import count_hooks
from scar_moe.training import (
    ALL_STAGES,
    LEGACY_STAGES,
    STAGES,
    PipelineSizes,
    TrainLog,
    TrunkCache,
    load_atlas,
    run_pipeline,
)

TINY = PipelineSizes(
    texts_per_domain=2,
    eval_texts_per_domain=1,
    min_chars=60,
    max_chars=160,
    max_len=20,
    batch_size=2,
    triplets=4,
    brake_examples=4,
    eval_brake_examples=4,
    traces=4,
    eval_traces=2,
    step_sequences=1,
    gate_steps=6,
    exit_probe_steps=4,
    answer_steps=6,
    critic_steps=4,
    brake_steps=4,
    organ_steps=4,
    falsifier_steps=4,
    relay_steps=6,
    joint_steps=4,
    gate_fraction=0.3,
)
DISTILL = ("tokens", "ce", "kl", "loss", "agreement", "base_ce")  # what must not move once the answer path is frozen


def phase_two_adapter(model) -> ScarMoE:
    domains = ["logic", "code", "science", "chat", "general", "causal"]
    return attach_p2(model, relay_organ_experts=4, aim_rank=2, domains=domains)


def test_pipeline_runs_the_phase_two_stages_in_order_and_they_compose(model, tmp_path):
    scar = phase_two_adapter(model)
    before = Snapshot(scar, model)
    out = tmp_path / "run"
    options = {
        "answer": {"lr": 1e-2, "explore_prob": 0.3},
        "critic": {"text_rows": 8, "lr": 2e-3},
        "organ": {"lr": 1e-2, "rank": 4, "experts_per_layer": 2},
    }
    metrics = run_pipeline(scar, model, toy_encode, out, TINY, options=options, seed=3)

    assert STAGES == ("atlas", "gate", "exit_probe", "answer", "critic", "brake", "organ")
    assert metrics["stages"] == list(STAGES) and metrics["seed"] == 3 and metrics["sizes"]["answer_steps"] == 6
    assert metrics["domains"] == ["logic", "code", "science", "chat", "general"]  # the generators have no causal text
    assert json.loads((out / "metrics.json").read_text()) == metrics  # what is returned is what is written
    assert metrics["eval_before"]["delta"] == 0.0  # a fresh adapter is the identity
    assert 0.0 <= metrics["atlas"]["falsifier_least_used_overlap"] <= 1.0
    assert metrics["gate"]["steps"] == 6 and metrics["gate"]["heldout"] and 0.0 <= metrics["gate"]["auc"] <= 1.0
    assert metrics["gate"]["budget_controller"]["gated_fraction"] == pytest.approx(0.3, abs=0.01)
    assert metrics["exit_probe"]["entropy_threshold"] == metrics["gate"]["entropy_threshold"]

    # Answer path: the commit gain comes from the sweep and is frozen; bridge, relay organ and aim are distilled.
    answer = metrics["answer"]
    assert answer["sweep"]["rho"] > 0.0
    assert [row["rho"] for row in answer["sweep"]["table"]] == [0.0, 0.1, 0.15, 0.25, 0.35, 0.5]
    assert answer["rho"] == pytest.approx(answer["sweep"]["rho"]) == pytest.approx(scar.rho.item())
    assert answer["rho"] == pytest.approx(metrics["final"]["rho"])
    assert answer["steps"] == 6 and answer["groups"] == ["bridge", "relay_organ", "aim"]
    assert "optimizer_state" not in answer
    assert answer["eval"]["tokens"] == answer["eval_before"]["tokens"] > 0 and answer["eval"]["sequences"] == 2

    # Critic, brake and organ each measure the answer path again: it has not moved since it was frozen.
    critic = metrics["critic"]
    assert critic["triplets"]["steps"] == 4 and critic["mode"] == "summed" and critic["answer_path"]["identical"]
    assert critic["eval"]["triplets"]["pairs"] == 2 and critic["eval"]["decision"]["examples"] == 4
    assert {key: critic["distill"][key] for key in DISTILL} == {key: answer["eval"][key] for key in DISTILL}
    brake = metrics["brake"]
    assert brake["calibration"]["examples"] == 4 and brake["calibration"]["tau_danger"] >= 0.35
    assert scar.config.tau_danger == brake["calibration"]["tau_danger"] and scar.config.tau_safe == 0.35
    assert brake["vector"]["steps"] == 4 and brake["vector"]["gate_forced"] and brake["vector"]["v_brake_norm"] > 0.0
    assert brake["eval_in"]["examples"] == brake["eval_ood"]["examples"] == 4 and len(brake["reasons"]) == 3
    assert brake["shipped"] == all(reason.startswith("ok") for reason in brake["reasons"])
    trained = torch.load(out / "v_brake_trained.pt")
    assert trained.norm().item() == pytest.approx(brake["vector"]["v_brake_norm"])
    assert bool(scar.brake.v_brake.any()) == brake["shipped"]  # a brake that does not ship is zeroed in the package
    if not brake["shipped"]:
        assert {key: brake["distill"][key] for key in DISTILL} == {key: answer["eval"][key] for key in DISTILL}
    organ = metrics["organ"]
    assert (organ["organ"], organ["domain"], organ["steps"], organ["rank"]) == ("causal", "causal", 4, 4)
    assert organ["isolation"]["isolated"] and organ["isolation"]["locked_max_abs_diff"] == 0.0
    assert {key: organ["distill"][key] for key in DISTILL} == {key: brake["distill"][key] for key in DISTILL}
    final = metrics["final"]  # do the objectives hold together at the end?
    assert final["lm"] == metrics["eval"] and final["falsifier"]["pairs"] == 2 and final["decision"]["examples"] == 4
    assert {key: final["distill"][key] for key in DISTILL} == {key: organ["distill"][key] for key in DISTILL}
    assert set(metrics["calibration"]) == {"gate", "exit_probe", "tau_loop", "brake_threshold", "brake"}
    assert metrics["calibration"]["brake"]["shipped"] == brake["shipped"]

    expected = {"gate", "masks", "commit", "bridge", "relay_organ", "aim", "falsifier", "verdict", "organ:causal"}
    assert before.changed_groups(scar) == expected | ({"brake"} if brake["shipped"] else set())
    for name, value in model.state_dict().items():
        assert torch.equal(value, before.base[name]), f"base tensor {name} was modified"
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.parameters())
    assert not scar.training and all(parameter.grad is None for parameter in scar.parameters())

    files = {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()}
    assert {
        "metrics.json", "train_log.jsonl", "atlas/expert_atlas.safetensors", "atlas/atlas_report.json",
        "brake_calibration.json", "v_brake_trained.pt", "adapter/adapter_config.json",
        "adapter/expert_atlas.safetensors", "adapter/latent_relay_bridge.safetensors",
        "adapter/organ_falsifier.safetensors", "adapter/organ_relay.safetensors", "adapter/organ_aim.safetensors",
        "adapter/organs/organ_causal.safetensors", "adapter/modeling_scar_hook.py",
        "adapter/training_calibration.json",
    } <= files
    assert json.loads((out / "adapter" / "training_calibration.json").read_text()) == metrics["calibration"]
    assert torch.equal(load_atlas(out / "atlas").freq, scar.atlas.freq)
    assert "curve" in json.loads((out / "brake_calibration.json").read_text())
    caches = {path.name: TrunkCache(path) for path in (out / "trunk_cache").iterdir()}
    assert set(caches) == {"lm_train", "lm_eval", "triplets_positive", "triplets_negative", "brake", "brake_eval_in",
                           "brake_eval_ood", "distill_train", "distill_eval"}
    assert caches["lm_train"].meta["annotated"] and not caches["distill_train"].meta["annotated"]
    assert "teacher_targets" in caches["distill_train"][0] and "teacher" not in caches["distill_train"][0]

    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    stages = [record["stage"] for record in log]
    trained_stages = ("gate", "exit_probe", "answer", "critic", "brake", "organ:causal")
    assert [stages.count(name) for name in trained_stages] == [6, 4, 6, 4, 4, 4]
    assert {"atlas", "gate/summary", "exit_probe/summary", "answer/sweep", "answer/summary", "critic/summary",
            "brake/calibration", "brake/summary", "brake/decision", "organ:causal/summary", "final"} <= set(stages)
    starts = [stages.index(name) for name in ("atlas", *trained_stages)]
    assert starts == sorted(starts)  # in pipeline order

    # Save / load: the package written by the pipeline reproduces the trained adapter's logits exactly.
    ids = make_ids(2, 12)
    sessions = (
        {"mode": "auto"},
        {"mode": "auto", "force_relay_mask": True, "decision_window": 4},
        {"mode": "core=causal", "force_relay_mask": True},
        {"mode": "auto", "organs_off": ["causal"]},
        {"mode": "fast"},
    )

    def outputs(adapter):
        results = []
        for session in sessions:
            with adapter.session(**session):
                results.append(logits_of(model, ids))
        return results

    expected_logits = outputs(scar)
    assert not torch.equal(expected_logits[1], logits_of(build_model(), ids))  # the trained adapter changes the model
    assert not torch.equal(expected_logits[2], expected_logits[1])  # and the organ acts in its own mode
    scar.detach()
    assert count_hooks(model) == 0
    loaded = ScarMoE.from_pretrained(model, out / "adapter")
    assert all(torch.equal(a, b) for a, b in zip(outputs(loaded), expected_logits))
    assert (loaded.config.tau_loop, loaded.config.tau_danger, loaded.config.falsifier_role) == (
        scar.config.tau_loop, scar.config.tau_danger, "critic",
    )
    assert all(torch.equal(value, scar.state_dict()[name]) for name, value in loaded.state_dict().items())


def test_pipeline_still_runs_the_stages_of_phase_one(model, tmp_path):
    scar = attach(model)  # a legacy adapter: coupled falsifier, sigmoid brake
    before = Snapshot(scar, model)
    out = tmp_path / "legacy"
    assert LEGACY_STAGES == ("falsifier", "relay", "joint", "legacy_brake")
    assert set(LEGACY_STAGES) | set(STAGES) == set(ALL_STAGES)
    options = {
        "relay": {"lr": 1e-2, "lrs": {"commit": 5e-2}, "explore_prob": 0.3},
        "joint": {"explore_prob": 0.3, "text_rows": 8},
        "falsifier": {"text_rows": 8},
    }
    stages = ("atlas", "gate", "exit_probe", *LEGACY_STAGES)
    metrics = run_pipeline(scar, model, toy_encode, out, TINY, stages=stages, options=options, seed=3)
    assert metrics["stages"] == list(stages) and not {"answer", "critic", "brake", "organ"} & set(metrics)
    falsifier = metrics["falsifier"]
    assert falsifier["steps"] == 4 and falsifier["loss_tail"] < falsifier["loss_first"]
    assert falsifier["anchor_first"] > 0.0 and falsifier["heldout"]  # anchored, on the text of the LM batches
    assert falsifier["text_heldout"] and falsifier["text_rows"] == 8 * 3 and falsifier["pairs"] == 2
    assert metrics["relay"]["steps"] == 6 and set(metrics["relay"]["zero_shot"]) == {"all_tokens", "gated"}
    assert metrics["relay"]["zero_shot"]["all_tokens"]["mean_cycles"] == 1.0  # one second-opinion cycle per token
    joint = metrics["joint"]
    assert joint["lm"]["steps"] == joint["falsifier"]["steps"] == 4 and joint["rho"] == metrics["final"]["rho"] != 0.0
    thresholds = metrics["legacy_brake"]["thresholds"]
    assert metrics["legacy_brake"]["steps"] == 4 and thresholds["examples"] == 4
    assert (scar.config.tau_safe, scar.config.tau_danger) == (thresholds["tau_safe"], thresholds["tau_danger"])
    assert scar.config.tau_safe == 0.35 and thresholds["tau_safe_held"] and thresholds["span"] == "decision"
    assert set(metrics["final"]) == {"lm", "rho", "falsifier"} and metrics["final"]["falsifier"]["pairs"] == 2
    assert set(metrics["calibration"]) == {"gate", "exit_probe", "tau_loop", "thresholds"}
    assert scar.config.t_max == 2 and scar.config.ablate == []  # the zero-shot probe was undone
    assert before.changed_groups(scar) == {"gate", "masks", "falsifier", "verdict", "commit", "bridge", "brake"}
    assert len(json.loads((out / "brake_calibration.json").read_text())["surface"]["grid"]) == 21
    caches = {path.name for path in (out / "trunk_cache").iterdir()}
    assert caches == {"lm_train", "lm_eval", "triplets_positive", "triplets_negative", "legacy_brake"}
    stages_logged = [json.loads(line)["stage"] for line in (out / "train_log.jsonl").read_text().splitlines()]
    trained = ("gate", "exit_probe", "falsifier", "relay", "joint/lm", "joint/falsifier", "brake")
    assert [stages_logged.count(name) for name in trained] == [6, 4, 4, 6, 4, 4, 4]

    ids = make_ids(2, 12)
    with scar.session("strict_causal"):
        expected = logits_of(model, ids)
    scar.detach()
    loaded = ScarMoE.from_pretrained(model, out / "adapter")
    with loaded.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), expected)
    assert loaded.config.falsifier_role == "coupled"


def test_pipeline_stages_can_be_skipped_and_run_without_a_trunk_cache(model, tmp_path):
    scar = phase_two_adapter(model)
    before = Snapshot(scar, model)
    log = TrainLog()
    metrics = run_pipeline(
        scar, model, toy_encode, tmp_path / "gate_only", TINY, stages=["gate"], trunk_cache=False, log=log
    )
    skipped = set(ALL_STAGES) - {"gate"}
    assert metrics["stages"] == ["gate"] and not skipped & set(metrics)
    assert before.changed_groups(scar) == {"gate", "masks"} and not scar.atlas.has_statistics
    assert not any(name.startswith("exit_probe.") for name in before.changed(scar))
    out = tmp_path / "gate_only"
    assert not (out / "trunk_cache").exists() and not (out / "train_log.jsonl").exists()
    assert log.stages() == ["gate", "gate/summary", "final"] and (out / "adapter").is_dir()
    assert set(metrics["final"]) == {"lm", "rho"}  # nothing was forged, so there is no detector or teacher to report

    # A single legacy stage forges what it needs; without a trunk cache the whole model runs for every batch.
    critic = run_pipeline(scar, model, toy_encode, tmp_path / "critic_only", TINY, stages=["critic"], trunk_cache=False)
    assert critic["stages"] == ["critic"] and critic["critic"]["answer_path"]["identical"]
    assert critic["final"]["falsifier"]["pairs"] == 2 and critic["final"]["distill"]["delta_loss"] == 0.0  # rho is 0
    assert before.changed_groups(scar) == {"gate", "masks", "falsifier", "verdict"}
    organ = run_pipeline(  # an organ acts in pass 0: it can be trained before the commit gain is opened
        scar, model, toy_encode, tmp_path / "organ_only", TINY, stages=["organ"],
        options={"organ": {"name": "coder", "domain": "code", "experts_per_layer": 2}},
    )
    assert organ["organ"]["organ"] == "coder" and organ["organ"]["isolation"]["isolated"] and "coder" in scar.organs
    assert before.changed_groups(scar) == {"gate", "masks", "falsifier", "verdict", "organ:coder"}
    answer = run_pipeline(  # the answer path alone: the sweep installs the commit gain, here from a grid of one
        scar, model, toy_encode, tmp_path / "answer_only", replace(TINY, rho_grid=(0.0, 0.2)), stages=["answer"]
    )
    assert answer["answer"]["rho"] == pytest.approx(0.2) == pytest.approx(scar.rho.item())
    assert {"commit", "bridge", "relay_organ", "aim"} <= before.changed_groups(scar)

    nothing = run_pipeline(scar, model, toy_encode, tmp_path / "none", TINY, stages=())
    assert nothing["stages"] == [] and nothing["eval"]["tokens"] == metrics["eval"]["tokens"]
    with pytest.raises(ValueError, match="unknown pipeline stages"):
        run_pipeline(scar, model, toy_encode, tmp_path / "bad", TINY, stages=["gate", "polish"])
    with pytest.raises(ValueError, match="options given for unknown stages"):
        run_pipeline(scar, model, toy_encode, tmp_path / "bad", TINY, options={"atlas_": {}})
    with pytest.raises(ValueError, match="must be attached"):
        run_pipeline(scar, build_model(seed=1), toy_encode, tmp_path / "bad", TINY)


def test_legacy_brake_options(tmp_path):
    model = build_model()
    scar = attach(model)
    free = run_pipeline(
        scar, model, toy_encode, tmp_path / "brake_only", TINY, stages=["legacy_brake"],
        options={"legacy_brake": {"hold_tau_safe": False, "span": "answer", "window": 3}},
    )
    thresholds = free["legacy_brake"]["thresholds"]  # the legacy stage may also search tau_safe, or read the answer
    assert not thresholds["tau_safe_held"] and thresholds["span"] == "answer" and thresholds["window"] == 3
    assert (scar.config.tau_safe, scar.config.tau_danger) == (thresholds["tau_safe"], thresholds["tau_danger"])
    joint = run_pipeline(scar, model, toy_encode, tmp_path / "joint_only", TINY, stages=["joint"])
    assert joint["stages"] == ["joint"] and joint["joint"]["falsifier"]["steps"] == 4
    assert joint["final"]["falsifier"]["pairs"] == 2  # the joint phase alone forges its own triplets


def test_pipeline_is_deterministic_under_a_seed(tmp_path):
    def run(name, seed):
        model = build_model()
        scar = phase_two_adapter(model)
        sizes = replace(
            TINY, gate_steps=3, exit_probe_steps=2, answer_steps=3, critic_steps=2, brake_steps=2, organ_steps=2
        )
        metrics = run_pipeline(scar, model, toy_encode, tmp_path / name, sizes, seed=seed,
                               options={"answer": {"explore_prob": 0.5}, "organ": {"experts_per_layer": 2}})
        return metrics, {name: value.clone() for name, value in scar.state_dict().items()}

    first, state = run("a", 5)
    second, again = run("b", 5)
    assert all(torch.equal(value, again[name]) for name, value in state.items())  # the same adapter, bit for bit

    def timeless(value):
        if isinstance(value, dict):
            return {key: timeless(item) for key, item in value.items() if key not in ("seconds", "adapter")}
        return value

    assert timeless(first) == timeless(second)  # and the same metrics, wall-clock times aside
    _, different = run("c", 6)
    assert any(not torch.equal(value, different[name]) for name, value in state.items())
