"""I7: package I/O in the layout of spec §7, plus hot-swappable organ files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from conftest import ZONE, attach, balance_gate, build_model, logits_of, make_ids, randomize
from safetensors import safe_open
from safetensors.torch import load_file

from scar_moe import ExpertAtlas, ScarConfig, ScarMoE
from scar_moe import io as scar_io
from scar_moe.backbone import count_hooks

REPO_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = {"tau_safe": 0.45, "tau_danger": 0.55, "auc": 0.8125, "grid": [0.25, 0.5], "span": None}


def trained_adapter(model, ids):
    scar = attach(model, t_max=3, audit_fraction=0.25, anti_repeat_mode="exclusive")
    scar.add_organ("formal_logic", "logic")
    scar.add_organ("mesopotamian_chat", "chat", rank=4, experts_per_layer=3, top_k=1, layers=[5, 7])
    freq = torch.rand(scar.atlas.freq.shape, generator=torch.Generator().manual_seed(0)) * 0.25
    scar.atlas.set_statistics(freq, torch.tensor([10, 20, 30, 40, 50]), delta=1e-3, eps_dormant=0.5)
    scar.atlas.set_lower_masks(alpha=0.2)
    randomize(scar, gates=True)
    balance_gate(scar, model, ids)
    scar.config.tau_safe, scar.config.tau_danger = 0.45, 0.55  # runtime-calibrated thresholds are saved too
    scar.config.calibration["thresholds"] = dict(CALIBRATION)  # ... and so are the records behind them
    return scar


def outputs(scar, model, ids):
    results = []
    for mode, force in (("auto", None), ("auto", True), ("core=logic", True), ("core=chat", None), ("fast", None)):
        with scar.session(mode, force_relay_mask=force):
            results.append(logits_of(model, ids))
    return results


def test_i7_save_load_round_trip_and_spec_layout(model32, tmp_path):
    ids = make_ids(2, 12)
    scar = trained_adapter(model32, ids)
    reference = outputs(scar, model32, ids)
    state = {key: value.clone() for key, value in scar.state_dict().items()}
    scar.save_pretrained(tmp_path / "pkg")

    files = sorted(p.relative_to(tmp_path / "pkg").as_posix() for p in (tmp_path / "pkg").rglob("*") if p.is_file())
    assert files == [
        "adapter_config.json",
        "expert_atlas.safetensors",
        "latent_relay_bridge.safetensors",
        "modeling_scar_hook.py",
        "organ_falsifier.safetensors",
        "organs/organ_formal_logic.safetensors",
        "organs/organ_mesopotamian_chat.safetensors",
    ]
    config = json.loads((tmp_path / "pkg" / "adapter_config.json").read_text())
    assert (config["l_start"], config["l_fork"], config["l_end"]) == (3, 5, 6)
    assert config["tau_safe"] == 0.45 and config["falsifier_rank"] == 16 and config["t_max"] == 3
    assert config["built_t_max"] == 3 and config["calibration"] == {"thresholds": CALIBRATION}
    assert [organ["name"] for organ in config["organs"]] == ["formal_logic", "mesopotamian_chat"]
    assert config["organs"][1]["layers"] == [5, 7] and config["organs"][0]["layers"] == [3, 4, 5, 6]

    def prefixes(name):
        return {key.split(".")[0] for key in load_file(tmp_path / "pkg" / name)}

    atlas_keys = set(load_file(tmp_path / "pkg" / "expert_atlas.safetensors"))
    assert prefixes("expert_atlas.safetensors") == {"atlas", "mode_classifier"}
    assert {"atlas.freq", "atlas.log_ratio", "atlas.dormant", "atlas.alpha", "atlas.delta_mask"} <= atlas_keys
    assert prefixes("latent_relay_bridge.safetensors") == {"gate", "exit_probe", "bridge", "anti_repeat", "rho"}
    assert prefixes("organ_falsifier.safetensors") == {"falsifier", "verdict", "brake"}
    falsifier_keys = set(load_file(tmp_path / "pkg" / "organ_falsifier.safetensors"))
    assert {"falsifier.layers.5.bank.lora.B_d", "falsifier.layers.5.bank.router_delta", "falsifier.layers.6.cond_up",
            "verdict.P", "verdict.Q", "verdict.refine.up", "verdict.feedback.up", "brake.v_brake"} <= falsifier_keys
    organ_keys = set(load_file(tmp_path / "pkg" / "organs" / "organ_mesopotamian_chat.safetensors"))
    assert {"layers.5.gain", "layers.7.bank.lora.A_gu", "layers.7.bank.lora.expert_index"} <= organ_keys
    with safe_open(str(tmp_path / "pkg" / "organs" / "organ_formal_logic.safetensors"), framework="pt") as handle:
        assert json.loads(handle.metadata()["spec"])["domain"] == "logic"

    with pytest.raises(RuntimeError, match="already attached"):
        ScarMoE.from_pretrained(model32, tmp_path / "pkg")
    scar.detach()
    loaded = ScarMoE.from_pretrained(model32, tmp_path / "pkg")
    assert loaded.is_attached and not loaded.training and loaded.config == scar.config
    assert loaded.config.calibration == {"thresholds": CALIBRATION} and loaded.config.built_t_max == 3
    assert set(loaded.state_dict()) == set(state)
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, state[key]), key
    for got, expected in zip(outputs(loaded, model32, ids), reference):
        assert torch.equal(got, expected)  # identical outputs after the round trip
    loaded.detach()
    assert count_hooks(model32) == 0

    # ... also on a freshly built copy of the backbone, loaded without attaching first.
    twin = build_model(num_experts=32)
    detached = ScarMoE.from_pretrained(twin, tmp_path / "pkg", attach=False)
    assert not detached.is_attached and count_hooks(twin) == 0
    detached.reattach()
    for got, expected in zip(outputs(detached, twin, ids), reference):
        assert torch.equal(got, expected)


def test_i7_round_trip_after_the_cycle_budget_was_lowered(model, tmp_path):
    """`t_max` is a runtime budget; a package keeps the parameters of every cycle the adapter was built for."""
    ids = make_ids()
    scar = attach(model, t_max=3)
    randomize(scar, gates=True)
    scar.config.tau_safe = 0.0  # no consensus: every relayed row runs the whole budget
    assert scar.config.built_t_max == 3 and scar.bridge.beta_logit.numel() == 3

    def relayed(adapter):
        with adapter.session("strict_causal"):
            logits = logits_of(model, ids)
        return logits, int(adapter.last_telemetry.cycles.max())

    three, cycles = relayed(scar)
    assert cycles == 3
    scar.config.t_max = 2  # e.g. left behind by a second-opinion calibration
    two, cycles = relayed(scar)
    assert cycles == 2 and not torch.equal(two, three)
    state = {key: value.clone() for key, value in scar.state_dict().items()}
    scar.save_pretrained(tmp_path / "pkg")
    path = tmp_path / "pkg" / "adapter_config.json"
    saved = json.loads(path.read_text())
    assert (saved["t_max"], saved["built_t_max"]) == (2, 3)
    scar.detach()

    loaded = ScarMoE.from_pretrained(model, tmp_path / "pkg")
    assert loaded.config == scar.config and (loaded.config.t_max, loaded.config.built_t_max) == (2, 3)
    assert set(loaded.state_dict()) == set(state)
    assert all(torch.equal(value, state[key]) for key, value in loaded.state_dict().items())
    assert torch.equal(relayed(loaded)[0], two)  # identical outputs under the saved budget ...
    loaded.config.t_max = 3
    assert torch.equal(relayed(loaded)[0], three)  # ... and the third cycle came back with its parameters
    loaded.detach()

    # A package written before `built_t_max` existed: the saved bridge tells what the adapter was built for.
    del saved["built_t_max"]
    path.write_text(json.dumps(saved))
    legacy = ScarMoE.from_pretrained(model, tmp_path / "pkg")
    assert (legacy.config.t_max, legacy.config.built_t_max) == (2, 3) and torch.equal(relayed(legacy)[0], two)
    legacy.detach()
    # ... and it wins over a stale number in the config file.
    path.write_text(json.dumps({**saved, "built_t_max": 7}))
    stale = ScarMoE.from_pretrained(model, tmp_path / "pkg", attach=False)
    assert stale.config.built_t_max == 3 and stale.bridge.beta_logit.numel() == 3

    path.write_text(json.dumps({**saved, "t_max": 4}))  # a budget the package cannot serve is refused clearly
    with pytest.raises(ValueError, match=r"t_max=4.*3 cycle"):
        ScarMoE.from_pretrained(model, tmp_path / "pkg")
    assert count_hooks(model) == 0


def test_i7_round_trip_with_the_budget_below_t_min(model, tmp_path):
    ids = make_ids()
    scar = attach(model, t_max=2, t_min=2)
    randomize(scar, gates=True)
    scar.config.t_max = 1  # the relay clamps t_min to the budget, so this adapter runs: it must also load
    with scar.session("strict_causal"):
        reference = logits_of(model, ids)
    assert int(scar.last_telemetry.cycles.max()) == 1
    scar.save_pretrained(tmp_path)
    scar.detach()
    loaded = ScarMoE.from_pretrained(model, tmp_path)
    assert loaded.config == scar.config and (loaded.config.t_min, loaded.config.t_max) == (2, 1)
    with loaded.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), reference)


def test_built_t_max_records_what_the_bridge_was_built_for(model):
    fresh = ScarConfig.for_model(model, enable_bridge=True, **ZONE)
    assert fresh.built_t_max is None  # nothing is built yet
    fresh.t_max = 1  # edits made before the adapter exists decide its size
    scar = ScarMoE(model, fresh)
    assert scar.config.built_t_max == 1 and scar.bridge.step_emb.shape[0] == 1

    roomy = ScarMoE(model, ScarConfig.for_model(model, t_max=1, built_t_max=3, enable_bridge=True, **ZONE))  # room to grow later
    assert (roomy.config.t_max, roomy.config.built_t_max, roomy.bridge.cycles) == (1, 3, 3)
    assert roomy.bridge.beta.numel() == 3  # the zero-init bridge of new adapters: `beta`, not `beta_logit`
    twin = ScarMoE(model, ScarConfig.from_dict(roomy.config.to_dict()))  # the config alone rebuilds the same shapes
    assert {k: v.shape for k, v in twin.state_dict().items()} == {k: v.shape for k, v in roomy.state_dict().items()}

    # A config taken from a built adapter and given a larger budget builds a larger adapter.
    grown = ScarMoE(model, ScarConfig.from_dict({**roomy.config.to_dict(), "t_max": 4}))
    assert grown.config.built_t_max == 4 and grown.bridge.cycles == 4
    with pytest.raises(ValueError, match="built_t_max"):
        ScarConfig.for_model(model, built_t_max=0, **ZONE)

    ids = make_ids()
    roomy.reattach()
    randomize(roomy, gates=True)
    roomy.config.tau_safe = 0.0
    for budget in (1, 3):  # the runtime budget moves freely below what was built
        roomy.config.t_max = budget
        with roomy.session("strict_causal"):
            logits_of(model, ids)
        assert int(roomy.last_telemetry.cycles.min()) == budget
    roomy.config.t_max = 4
    with roomy.session("strict_causal"), pytest.raises(ValueError, match="t_max=4 exceeds the 3 cycles"):
        logits_of(model, ids)


def test_saved_hook_module_is_the_repo_entry_point(model, tmp_path):
    scar = attach(model)
    randomize(scar, gates=True)
    ids = make_ids()
    with scar.session("strict_causal"):
        expected = logits_of(model, ids)
    scar.save_pretrained(tmp_path)
    scar.detach()
    saved = (tmp_path / "modeling_scar_hook.py").read_text()
    assert saved == scar_io.HOOK_SOURCE == (REPO_ROOT / "modeling_scar_hook.py").read_text()
    spec = importlib.util.spec_from_file_location("saved_scar_hook", tmp_path / "modeling_scar_hook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ScarMoE is ScarMoE and module.ExpertAtlas is ExpertAtlas
    loaded = module.load_scar(model)  # the package next to the hook file
    with loaded.session("strict_causal"):
        assert torch.equal(logits_of(model, ids), expected)


def test_resave_removes_stale_organ_files_and_load_validates(model32, tmp_path):
    ids = make_ids()
    scar = trained_adapter(model32, ids)
    scar.save_pretrained(tmp_path)
    scar.remove_organ("mesopotamian_chat")
    scar.save_pretrained(tmp_path)
    assert sorted(p.name for p in (tmp_path / "organs").iterdir()) == ["organ_formal_logic.safetensors"]
    scar.detach()
    with pytest.raises(ValueError, match="does not match the backbone"):
        ScarMoE.from_pretrained(build_model(), tmp_path)  # 16-expert model, 32-expert package
    (tmp_path / "organs" / "organ_formal_logic.safetensors").unlink()
    with pytest.raises(Exception):
        ScarMoE.from_pretrained(model32, tmp_path)
    assert count_hooks(model32) == 0


def test_organ_files_are_hot_swappable(model32, tmp_path):
    ids = make_ids()
    scar = attach(model32)
    donor = scar.add_organ("coder", "code", rank=4, experts_per_layer=3)
    randomize(scar, gates=True)
    with scar.session("core=code"):
        with_organ = logits_of(model32, ids)
    path = scar.save_organ("coder", tmp_path)
    assert path == tmp_path / "organ_coder.safetensors" and path.exists()
    explicit = scar.save_organ("coder", tmp_path / "copy.safetensors")
    assert explicit.name == "copy.safetensors"
    donor_state = {key: value.clone() for key, value in donor.state_dict().items()}
    scar.remove_organ("coder")
    with scar.session("core=code"):
        without = logits_of(model32, ids)
    assert not torch.equal(without, with_organ)
    mounted = scar.mount_organ(path)
    assert mounted.name == "coder" and [spec.name for spec in scar.config.organs] == ["coder"]
    for key, value in mounted.state_dict().items():
        assert torch.equal(value, donor_state[key]), key  # trained weights and the experts they belong to
    with scar.session("core=code"):
        assert torch.equal(logits_of(model32, ids), with_organ)
    with pytest.raises(ValueError, match="overlap"):
        scar.mount_organ(explicit, name="coder_two")  # same experts as "coder": refused, nothing left behind
    assert list(scar.organs) == ["coder"] and [spec.name for spec in scar.config.organs] == ["coder"]
    scar.atlas.save_file(tmp_path / "atlas.safetensors")
    with pytest.raises(ValueError, match="not a SCAR-MoE organ file"):
        scar.mount_organ(tmp_path / "atlas.safetensors")
    with pytest.raises(KeyError):
        scar.save_organ("missing", tmp_path)
    with scar.session("core=code"):
        assert torch.equal(logits_of(model32, ids), with_organ)
