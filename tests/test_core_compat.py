"""Backward compatibility (docs/ROW_BRAKE_LEGACY.md Addendum C, docs/ADDITIVE_LEGACY.md section A): a package keeps the behaviour of
the runtime that wrote it."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
import torch
from conftest import COUPLED_LEGACY, ROW_BRAKE_LEGACY, ADDITIVE_BRIDGE_LEGACY, attach, attach_p2, balance_gate, logits_of, make_ids, randomize
from torch import nn

from safetensors import safe_open
from safetensors.torch import load_file

from scar_moe import ExpertAtlas, ScarConfig, ScarMoE
from scar_moe.config import LEGACY_DEFAULTS
from scar_moe.io import load_adapter

RESULTS = Path(__file__).resolve().parents[1] / "results" / "real_a100"
SHIPPED_PACKAGE = RESULTS / "adapter_trained.tgz"
SHIPPED_ATLAS = RESULTS / "expert_atlas.safetensors"
NEW_FIELDS = (
    "falsifier_role", "relay_organ_experts", "relay_organ_rank", "relay_organ_alpha", "relay_organ_top_k",
    "aim_rank", "aim_alpha", "aim_scope", "brake_gate", "brake_width", "brake_scope", "organs_off",
)
# Fields added by section A of docs/ADDITIVE_LEGACY.md: a package saved by legacy or legacy has none of them.
ADDITIVE_LEGACY_FIELDS = ("brake_pool", "critic_scope", "brake_action", "relay_scope", "bridge_init")

# `adapter_config.json` of the package shipped before legacy (results/real_a100/adapter_trained.tgz), verbatim:
# no `built_t_max`, no `calibration`, none of the fields of Addendum C or of legacy.
SHIPPED_CONFIG = {
    "ablate": [], "alpha_b": 10.0, "anti_repeat_decay": 0.5, "anti_repeat_gamma": 1.0,
    "anti_repeat_mode": "penalty", "audit_fraction": 0.0, "audit_seed": 0,
    "backbone": "Qwen/Qwen4-35B-A3B", "beta_init": 0.1, "bridge_rank": 64, "clash_dim": 64,
    "commit_weighting": "straight_through", "core_loop_scale": 0.8, "default_mode": "auto",
    "domains": ["logic", "code", "science", "chat", "general", "arabic"], "eps_dormant": 0.1, "eta": 1.0,
    "explore_prob": 0.05, "falsifier_alpha": 32.0, "falsifier_cond_rank": 32, "falsifier_experts": 12,
    "falsifier_rank": 16, "falsifier_top_k": 4, "fork_mode": "additive", "gate_init_prob": 0.05,
    "halt_temperature": 0.1, "halt_train": "mixture", "hard_mode_routing": False, "hc_count": 4,
    "hidden_size": 2048, "kappa": 1.0, "l_end": 35, "l_fork": 28, "l_start": 20, "log_ratio_delta": 0.001,
    "lora_null_space_init": True, "mask_max": 4.0, "mode_bottleneck": 128, "num_experts": 256, "num_layers": 40,
    "organs": [], "probe_rank": 32, "refine_rank": 64, "relay_max_rows": 320, "relay_mode": "context_replay",
    "seed": 0, "strict_danger_scale": 0.85, "t_max": 2, "t_min": 1, "tau_danger": 0.65, "tau_loop": 0.5,
    "tau_safe": 0.35, "telemetry": True, "top_k": 8, "version": "1.0",
}


# ---------------------------------------------------------------------------------------------- config
def test_config_without_the_new_fields_loads_with_the_coupled_legacy_behaviour(tmp_path):
    assert not (set(NEW_FIELDS) | set(ADDITIVE_LEGACY_FIELDS)) & set(SHIPPED_CONFIG)
    config = ScarConfig.from_dict(dict(SHIPPED_CONFIG))
    assert (config.falsifier_role, config.brake_gate, config.brake_scope) == ("coupled", "sigmoid", "all")
    assert config.relay_organ_experts == 0 and config.aim_rank == 0 and config.organs_off == []
    assert COUPLED_LEGACY == {"falsifier_role": "coupled", "brake_gate": "sigmoid", "brake_scope": "all"}
    assert LEGACY_DEFAULTS == {**COUPLED_LEGACY, **ROW_BRAKE_LEGACY, **ADDITIVE_BRIDGE_LEGACY} and set(ROW_BRAKE_LEGACY) == {
        *ADDITIVE_LEGACY_FIELDS,
        "anti_repeat_mode",
    }
    assert {name: getattr(config, name) for name in ROW_BRAKE_LEGACY} == ROW_BRAKE_LEGACY  # per-row gate, legacy bridge, ...
    assert (config.l_start, config.l_fork, config.l_end, config.t_max, config.relay_max_rows) == (20, 28, 35, 2, 320)
    assert config.built_t_max is None and config.calibration == {}
    # The same record through a file, as `from_pretrained` reads it.
    (tmp_path / "adapter_config.json").write_text(json.dumps(SHIPPED_CONFIG))
    assert ScarConfig.load(tmp_path) == config
    # Once loaded, the roles are explicit: saving and loading again keeps them.
    written = config.to_dict()
    assert all(name in written for name in (*NEW_FIELDS, *ADDITIVE_LEGACY_FIELDS)) and written["falsifier_role"] == "coupled"
    assert written["bridge_init"] == "legacy" and written["brake_pool"] == "row"
    assert ScarConfig.from_dict(written) == config
    # Only the fields a record lacks fall back: a record may carry some of them.
    partial = ScarConfig.from_dict({**SHIPPED_CONFIG, "brake_gate": "hinge"})
    assert (partial.falsifier_role, partial.brake_gate, partial.brake_scope) == ("coupled", "hinge", "all")

    # New configs get the new defaults, however they are built.
    geometry = {name: SHIPPED_CONFIG[name] for name in ("num_layers", "hidden_size", "num_experts", "top_k")}
    fresh = ScarConfig(**geometry)
    assert (fresh.falsifier_role, fresh.brake_gate, fresh.brake_scope) == ("critic", "hinge", "decision")
    assert (fresh.brake_pool, fresh.critic_scope, fresh.brake_action, fresh.relay_scope, fresh.bridge_init) == (
        "sequence", "decision", "steer", "gate", "zero"
    )
    assert fresh.anti_repeat_mode == "off" and config.anti_repeat_mode == "penalty"  # new adapters / this package
    assert ScarConfig.from_dict(fresh.to_dict()) == fresh and fresh != ScarConfig.from_dict(geometry)


def test_for_model_gives_new_adapters_the_row_brake_legacy_defaults(model):
    config = ScarConfig.for_model(model)
    assert (config.falsifier_role, config.brake_gate, config.brake_scope, config.brake_width) == (
        "critic", "hinge", "decision", 0.05
    )
    assert (config.relay_organ_experts, config.aim_rank, config.aim_scope) == (0, 0, "gated")  # features default off
    scar = ScarMoE.attach(model)
    assert scar.config.falsifier_role == "critic" and scar.relay_organ is None and scar.aim is None
    scar.detach()
    assert attach(model).config.falsifier_role == "coupled"  # the legacy helper of the tests


# ---------------------------------------------------------------------------------------------- package
def package_outputs(scar, model, ids) -> dict[str, torch.Tensor]:
    results = {}
    for mode, force in (("auto", None), ("auto", True), ("strict_causal", None), ("core=logic", True), ("fast", None)):
        with scar.session(mode, force_relay_mask=force):
            results[f"{mode}/{force}"] = logits_of(model, ids)
            outputs = scar.last_outputs
            results[f"{mode}/{force}/d_clash"] = outputs.d_clash
            results[f"{mode}/{force}/brake_weight"] = outputs.brake_weight
            results[f"{mode}/{force}/verdict"] = outputs.verdict
    with scar.session("auto", force_relay_mask=True, soft=True):
        results["soft"] = logits_of(model, ids)
    return results


def test_package_written_before_row_brake_legacy_loads_and_behaves_as_before(model32, tmp_path):
    ids = make_ids(2, 12)
    scar = attach(model32, t_max=3, audit_fraction=0.25)  # the legacy runtime
    scar.add_organ("formal_logic", "logic")
    randomize(scar, gates=True)
    balance_gate(scar, model32, ids)
    scar.config.tau_safe, scar.config.tau_danger = 0.3, 0.45  # consensus, unresolved and brake rows all occur
    reference = package_outputs(scar, model32, ids)
    assert len(set(reference["auto/True/verdict"].tolist())) >= 2 and bool(reference["auto/True/brake_weight"].any()), (
        "the reference should exercise the decision table, including the brake"
    )
    scar.save_pretrained(tmp_path)
    scar.detach()

    # Rewrite the config as the old code wrote it: without any field of Addendum C or of legacy.
    path = tmp_path / "adapter_config.json"
    saved = json.loads(path.read_text())
    assert saved["falsifier_role"] == "coupled"
    for name in (*NEW_FIELDS, *ADDITIVE_LEGACY_FIELDS):
        del saved[name]
    path.write_text(json.dumps(saved, indent=2, sort_keys=True))
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == [  # exactly the legacy layout: no optional organ files
        "adapter_config.json",
        "expert_atlas.safetensors",
        "latent_relay_bridge.safetensors",
        "modeling_scar_hook.py",
        "organ_falsifier.safetensors",
        "organs/organ_formal_logic.safetensors",
    ]

    loaded = ScarMoE.from_pretrained(model32, tmp_path)
    assert (loaded.config.falsifier_role, loaded.config.brake_gate, loaded.config.brake_scope) == (
        "coupled", "sigmoid", "all"
    )
    assert loaded.relay_organ is None and loaded.aim is None and loaded.locked_organs == frozenset()
    assert set(loaded.parameters_by_group()) == {
        "masks", "gate", "bridge", "anti_repeat", "commit", "falsifier", "verdict", "brake", "organ:formal_logic",
    }
    after = package_outputs(loaded, model32, ids)
    assert set(after) == set(reference)
    for name, expected in reference.items():
        assert torch.equal(after[name], expected), name  # identical behaviour, bit for bit
    # ... and it is the role that carries this: the same tensors under the new defaults are another model.
    loaded.config.falsifier_role = "critic"
    with loaded.session("auto", force_relay_mask=True):
        assert not torch.equal(logits_of(model32, ids), reference["auto/True"])
    loaded.config.falsifier_role = "coupled"
    loaded.save_pretrained(tmp_path / "again")  # saved again, the roles are written out
    assert json.loads((tmp_path / "again" / "adapter_config.json").read_text())["brake_gate"] == "sigmoid"


# ---------------------------------------------------------------------------------------------- real geometry
class _Stub(nn.Module):
    """An empty module to hang attributes on."""


def real_geometry_backbone(num_layers=40, hidden=2048, experts=256, top_k=8, intermediate=512, hc_count=4):
    """A stand-in decoder with the tensor shapes of Qwen4-35B-A3B and no memory behind them.

    The adapter is built from shapes alone (given `null_space_init=False`), so zero tensors expanded to the real
    expert shapes are enough to construct it and to load a real package strictly.
    """

    def zeros(*shape):
        return torch.zeros(1).expand(*shape)

    layers = []
    for index in range(num_layers):
        layer, mlp = _Stub(), _Stub()
        layer.attn_hyper_connection, layer.mlp_hyper_connection = _Stub(), _Stub()
        layer.mlp_hyper_connection.hc_count = hc_count
        setattr(layer, "self_attn" if index % 4 == 3 else "linear_attn", _Stub())
        mlp.gate, mlp.experts, mlp.shared_expert, mlp.shared_expert_gate = _Stub(), _Stub(), _Stub(), _Stub()
        mlp.gate.weight, mlp.gate.top_k, mlp.gate.norm_topk_prob = zeros(experts, hidden), top_k, True
        mlp.experts.gate_up_proj = zeros(experts, 2 * intermediate, hidden)
        mlp.experts.down_proj = zeros(experts, hidden, intermediate)
        layer.mlp = mlp
        layers.append(layer)
    decoder = _Stub()
    decoder.layers = nn.ModuleList(layers)
    decoder.hyper_connection_mixer = _Stub()
    return decoder


@pytest.mark.skipif(not SHIPPED_PACKAGE.is_file(), reason="the shipped real-model package is not in this checkout")
def test_shipped_real_package_loads_strictly_with_the_coupled_legacy_roles(tmp_path):
    with tarfile.open(SHIPPED_PACKAGE) as archive:
        archive.extractall(tmp_path, filter="data")
    root = tmp_path / "adapter_trained"
    assert json.loads((root / "adapter_config.json").read_text()) == SHIPPED_CONFIG
    backbone = real_geometry_backbone()
    scar = load_adapter(backbone, root, attach=False)  # strict state-dict load + expert-set check
    config = scar.config
    assert (config.falsifier_role, config.brake_gate, config.brake_scope) == ("coupled", "sigmoid", "all")
    assert scar.relay_organ is None and scar.aim is None and config.built_t_max == 2
    assert (config.l_start, config.l_fork, config.l_end) == (20, 28, 35) and config.domains[-1] == "arabic"
    groups = {name: sum(p.numel() for p in parameters) for name, parameters in scar.parameters_by_group().items()}
    assert set(groups) == {"masks", "gate", "bridge", "anti_repeat", "commit", "falsifier", "verdict", "brake"}
    assert 10.3e6 < groups["falsifier"] < 10.5e6 and 11.8e6 < sum(groups.values()) < 12.4e6  # RESULTS §5
    assert not bool(scar.brake.v_brake.any())  # shipped with the brake disabled
    assert 0.0 < scar.rho.item() < 0.1 and scar.atlas.has_statistics  # the learned commit gain, the measured atlas
    assert bool(scar.verdict.refine.up.any()) and bool(scar.falsifier.layer(28).bank.lora.B_d.any())  # trained
    assert all(torch.isfinite(p).all() for p in scar.parameters())


def test_row_brake_legacy_adapter_on_the_real_geometry_has_the_planned_capacity():
    """8 relay-organ experts x 16 zone layers x rank 16 on a 40-layer, d=2048, E=256, I=512 backbone."""
    backbone = real_geometry_backbone()
    config = ScarConfig.for_model(backbone, relay_organ_experts=8)
    assert (config.l_start, config.l_fork, config.l_end) == (20, 28, 35)
    assert (config.relay_organ_rank, config.relay_organ_alpha, config.relay_organ_top_k) == (16, 32.0, 2)
    scar = ScarMoE(backbone, config, null_space_init=False)
    organ = scar.relay_organ
    assert organ.layer_indices() == list(range(20, 36)) and organ.gain.shape == (2, 16)
    assert sum(p.numel() for p in organ.parameters()) == 11_796_512  # "about 11.8M parameters"
    scar.check_expert_sets()
    for layer in (20, 28, 35):
        assert organ.expert_index(layer).numel() == 8
    assert set(scar.parameters_by_group()) >= {"relay_organ", "falsifier", "bridge", "commit"}


@pytest.mark.skipif(
    not (SHIPPED_ATLAS.is_file() and SHIPPED_PACKAGE.is_file()), reason="the real-model artefacts are not here"
)
def test_row_brake_legacy_adapter_with_the_measured_atlas_and_a_causal_domain_on_the_real_geometry(tmp_path):
    """The start of legacy on the real model, shapes only: measured 6-domain atlas, a 7th domain, relay organ."""
    measured = ExpertAtlas.from_file(SHIPPED_ATLAS)
    domains = [*measured.domains, "causal"]
    backbone = real_geometry_backbone()
    config = ScarConfig.for_model(backbone, domains=domains, relay_organ_experts=8)
    scar = ScarMoE(backbone, config, measured, null_space_init=False)
    assert scar.atlas.domains == domains and scar.atlas.has_statistics
    assert torch.equal(scar.atlas.freq[:6], measured.freq) and not bool(scar.atlas.log_ratio[6].any())
    assert scar.mode_classifier.head.shape[0] == 7
    # The falsifier keeps the experts it had in the shipped package: the extra domain does not disturb the ranking.
    with tarfile.open(SHIPPED_PACKAGE) as archive:
        archive.extract("adapter_trained/organ_falsifier.safetensors", tmp_path, filter="data")
    shipped = load_file(tmp_path / "adapter_trained" / "organ_falsifier.safetensors")
    for layer in config.fork_layers:
        before = shipped[f"falsifier.layers.{layer}.bank.lora.expert_index"]
        assert torch.equal(scar.falsifier.expert_index(layer), before)
    # The relay organ takes the next least-used experts; the causal organ comes after both.
    organ = scar.add_organ("causal", domain="causal", null_space_init=False)
    scar.check_expert_sets()
    for layer in (20, 28, 35):
        order = scar.atlas.usage_order(layer)
        fork = set(scar.falsifier.expert_index(layer).tolist()) if layer >= 28 else set()
        rest = [expert for expert in order if expert not in fork]
        assert scar.relay_organ.expert_index(layer).tolist() == sorted(rest[:8])
        assert organ.layer(layer).expert_index.tolist() == sorted(rest[8:12])
    # The package of such an adapter round-trips.
    scar.save_pretrained(tmp_path / "pkg")
    loaded = load_adapter(backbone, tmp_path / "pkg", attach=False)
    assert loaded.config == scar.config and loaded.config.domains[-1] == "causal"
    state = scar.state_dict()
    assert set(loaded.state_dict()) == set(state)
    assert all(torch.equal(value, state[key]) for key, value in loaded.state_dict().items())
    assert (tmp_path / "pkg" / "organ_relay.safetensors").is_file()
    assert (tmp_path / "pkg" / "organs" / "organ_causal.safetensors").is_file()


# ---------------------------------------------------------------------------------------------- parameters_named
def test_parameters_named_selects_by_fnmatch(model32):
    scar = attach_p2(model32, relay_organ_experts=4, aim_rank=4)
    scar.add_organ("coder", "code")
    names = dict(scar.named_parameters())

    def chosen(*patterns):
        picked = scar.parameters_named(*patterns)
        assert len({id(p) for p in picked}) == len(picked)  # each parameter once
        return {name for name, p in names.items() if any(p is q for q in picked)}

    assert chosen("rho") == {"rho"}
    assert chosen("verdict.[PQ]") == {"verdict.P", "verdict.Q"}
    assert chosen("bridge.*") == {name for name in names if name.startswith("bridge.")}
    assert chosen("relay_organ.gain", "aim.layers.*.B") == {"relay_organ.gain"} | {
        f"aim.layers.{layer}.B" for layer in range(3, 8)
    }
    assert chosen("falsifier.*", "verdict.P", "verdict.Q") == {
        name for name in names if name.startswith("falsifier.") or name in ("verdict.P", "verdict.Q")
    }
    assert chosen("*") == set(names) and chosen("rho", "r*", "rho") == {"rho"} | {
        name for name in names if name.startswith("r")
    }
    assert chosen("organs.coder.layers.?.gain") == {f"organs.coder.layers.{layer}.gain" for layer in (3, 4, 5, 6)}
    order = [name for name, _ in scar.named_parameters()]
    picked = scar.parameters_named("verdict.*", "gate.*")
    positions = [order.index(next(name for name, p in names.items() if p is q)) for q in picked]
    assert positions == sorted(positions)  # declaration order, whatever the order of the patterns
    assert scar.parameters_named() == []
    for bad in (("RHO",), ("rho", "nothing.*"), ("relay_organ",)):  # names, not groups; case-sensitive
        with pytest.raises(KeyError, match="no adapter parameter matches"):
            scar.parameters_named(*bad)
    # Fine-grained training: exactly the selected parameters move.
    for parameter in scar.parameters():
        parameter.requires_grad_(False)
    selected = scar.parameters_named("rho", "relay_organ.gain")
    for parameter in selected:
        parameter.requires_grad_(True)
    randomize(scar, gates=True)
    scar.train()
    ids = make_ids()
    with scar.session("auto", force_relay_mask=True):
        model32(input_ids=ids, labels=ids).loss.backward()
    assert {name for name, p in scar.named_parameters() if p.grad is not None} == {"rho", "relay_organ.gain"}


def test_session_signature_lists_the_row_brake_legacy_options(model):
    """Training code detects the options of the runtime by inspecting `session`."""
    import inspect

    scar = attach_p2(model)
    parameters = inspect.signature(scar.session).parameters
    assert {"decision_window", "decision_mask", "brake_force", "organs_off"} <= set(parameters)
    assert parameters["decision_window"].default is None and parameters["brake_force"].default is False


# ---------------------------------------------------------------------------------------------- legacy packages
ROW_BRAKE_LEGACY_PACKAGES = Path(__file__).resolve().parents[1] / "results" / "p2" / "vertex" / "raw"


def add_query_projections(backbone, root: Path, config: dict) -> None:
    """Give the stand-in the query projections the aim organ of a package was built for (shapes only, no memory)."""
    with safe_open(str(root / "organ_aim.safetensors"), framework="pt") as handle:
        shapes = {key: handle.get_slice(key).get_shape() for key in handle.keys()}
    for index in range(config["l_start"], config["num_layers"]):
        layer = backbone.layers[index]
        read, write = shapes[f"aim.layers.{index}.A"], shapes[f"aim.layers.{index}.B"]
        if hasattr(layer, "linear_attn"):  # in_proj_qkv: [query (key_dim) | key (key_dim) | value]
            key_dim = write[0]
            layer.linear_attn.in_proj_qkv = nn.Linear(read[1], 4 * key_dim, bias=False, device="meta")
            layer.linear_attn.key_dim, layer.linear_attn.value_dim = key_dim, 2 * key_dim
        else:  # q_proj: one block of (query, output gate) per head
            heads = shapes[f"aim.layers.{index}.head_gate"][0]
            head_dim = write[0] // heads
            layer.self_attn.q_proj = nn.Linear(read[1], 2 * heads * head_dim, bias=False, device="meta")
            layer.self_attn.o_proj = nn.Linear(heads * head_dim, read[1], bias=False, device="meta")
            layer.self_attn.head_dim = head_dim


@pytest.mark.parametrize("name, folder", [("legacy_adapter", "legacy_adapter"), ("legacy_adapter_causal", "legacy_adapter_causal")])
def test_row_brake_legacy_real_packages_load_strictly_with_the_row_brake_legacy_behaviour(tmp_path, name, folder):
    """The packages evaluated on the real model in legacy (docs/BENCHMARKS_QWEN4_35B.md §9): no legacy field in their
    config, so they load as the runtime that made them - per-row gate, critic on every relayed row, legacy bridge."""
    archive_path = ROW_BRAKE_LEGACY_PACKAGES / f"{name}.tgz"
    if not archive_path.is_file():
        pytest.skip("the legacy real-model packages are not in this checkout (results/p2/vertex/raw is not versioned)")
    with tarfile.open(archive_path) as archive:
        archive.extractall(tmp_path, filter="data")
    root = tmp_path / folder
    record = json.loads((root / "adapter_config.json").read_text())
    assert not set(ADDITIVE_LEGACY_FIELDS) & set(record)
    assert (record["falsifier_role"], record["brake_gate"], record["brake_scope"]) == ("critic", "hinge", "decision")
    backbone = real_geometry_backbone()
    add_query_projections(backbone, root, record)
    scar = load_adapter(backbone, root, attach=False)  # strict state-dict load + expert-set check
    config = scar.config
    assert {field: getattr(config, field) for field in ROW_BRAKE_LEGACY} == ROW_BRAKE_LEGACY
    assert scar.bridge.init == "legacy" and scar.bridge.cycles == 2 and "bridge.beta_logit" in scar.state_dict()
    assert config.domains[-1] == "causal" and config.built_t_max == 2
    groups = {group: sum(p.numel() for p in parameters) for group, parameters in scar.parameters_by_group().items()}
    # docs/AUDIT_P2.md §6: relay organ 11,796,512, aim organ 737,360, bridge 266,242 parameters; rho frozen at 0.1.
    assert (groups["relay_organ"], groups["aim"], groups["bridge"]) == (11_796_512, 737_360, 266_242)
    assert scar.rho.item() == pytest.approx(0.1) and all(torch.isfinite(p).all() for p in scar.parameters())
    if name == "legacy_adapter_causal":  # the causal organ is mounted, and shipped locked
        assert list(scar.organs) == ["causal"] and scar.locked_organs == {"causal"}
        assert groups["organ:causal"] > 11e6
    else:
        assert not scar.organs
    config.validate()
