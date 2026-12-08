"""ScarConfig: zone defaults, validation, serialisation and control-mode parsing."""

from __future__ import annotations

import json

import pytest

from scar_moe.config import OrganSpec, ScarConfig, default_zone, parse_mode

GEOMETRY = dict(num_layers=40, hidden_size=2048, num_experts=256, top_k=8)


def test_default_zone_matches_design_for_40_layers():
    assert default_zone(40) == (20, 28, 35)
    cfg = ScarConfig(**GEOMETRY)
    assert (cfg.l_start, cfg.l_fork, cfg.l_end) == (20, 28, 35)
    assert list(cfg.zone_layers) == list(range(20, 36)) and list(cfg.fork_layers) == list(range(28, 36))
    assert cfg.domains == ["logic", "code", "science", "chat", "general"]


@pytest.mark.parametrize("num_layers", range(3, 48))
def test_default_zone_is_valid_for_every_depth(num_layers):
    l_start, l_fork, l_end = default_zone(num_layers)
    assert 0 < l_start <= l_fork <= l_end <= num_layers - 2  # A12: at least one layer stays above the zone


def test_default_zone_rejects_shallow_models():
    with pytest.raises(ValueError, match="at least 3"):
        default_zone(2)


def test_for_model_defaults(model):
    cfg = ScarConfig.for_model(model)
    assert (cfg.num_layers, cfg.hidden_size, cfg.num_experts, cfg.top_k, cfg.hc_count) == (8, 64, 16, 4, 4)
    assert (cfg.l_start, cfg.l_fork, cfg.l_end) == (4, 6, 6)
    assert cfg.falsifier_experts == 4 and cfg.falsifier_top_k == 4  # min(12, E // 4)
    assert cfg.bridge_rank <= 64 and cfg.falsifier_rank <= 32
    assert ScarConfig.for_model(model, tau_loop=0.3, l_start=3).tau_loop == 0.3


def test_partial_zone_override_derives_fork():
    cfg = ScarConfig(**GEOMETRY, l_start=10, l_end=19)
    assert cfg.l_fork == 15


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(l_start=0), "relay zone"),
        (dict(l_end=39), "relay zone"),
        (dict(l_start=30, l_fork=20, l_end=35), "relay zone"),
        (dict(tau_safe=0.8, tau_danger=0.2), "tau_safe"),
        (dict(tau_loop=1.5), "tau_loop"),
        (dict(anti_repeat_mode="nope"), "anti_repeat_mode"),
        (dict(fork_mode="nope"), "fork_mode"),
        (dict(halt_train="nope"), "halt_train"),
        (dict(relay_mode="nope"), "relay_mode"),
        (dict(t_min=3, t_max=2), "t_min"),
        (dict(t_max=0, t_min=0), "t_max"),
        (dict(t_min=4, t_max=2, built_t_max=3), "t_min"),
        (dict(built_t_max=0), "built_t_max"),
        (dict(calibration=[("gate", 1)]), "calibration"),
        (dict(mask_max=0.0), "mask_max"),
        (dict(audit_fraction=1.5), "audit_fraction"),
        (dict(relay_max_rows=0), "relay_max_rows"),
        (dict(falsifier_experts=250), "falsifier_experts"),
        (dict(falsifier_top_k=20), "falsifier_top_k"),
        (dict(default_mode="turbo"), "control mode"),
        (dict(commit_weighting="half"), "commit_weighting"),
        (dict(ablate=["hint", "nope"]), "unknown ablations"),
        (dict(domains=["a", "a"]), "domains"),
        (dict(organs=[OrganSpec("x", "unknown")]), "unknown domain"),
        (dict(organs=[OrganSpec("bad name", "logic")]), "organ name"),
        (dict(organs=[OrganSpec("x", "logic", layers=[5])]), "nothing trainable"),
        (dict(organs=[OrganSpec("x", "logic", top_k=9)]), "top_k"),
        (dict(organs=[OrganSpec("x", "logic"), OrganSpec("x", "code")]), "unique"),
    ],
)
def test_validation_errors(overrides, match):
    with pytest.raises(ValueError, match=match):
        ScarConfig(**GEOMETRY, **overrides)


def test_thresholds_are_mutable_and_revalidated():
    cfg = ScarConfig(**GEOMETRY)
    cfg.tau_safe, cfg.tau_danger = 0.2, 0.9
    cfg.validate()
    cfg.tau_safe = 0.95
    with pytest.raises(ValueError):
        cfg.validate()


def test_dict_and_file_round_trip(tmp_path):
    cfg = ScarConfig(
        **GEOMETRY, t_max=3, audit_fraction=0.1, commit_weighting="soft", ablate=["hint", "bridge", "hint"],
        organs=[OrganSpec("dialect", "chat", rank=16)],
    )
    assert cfg.ablate == ["bridge", "hint"] and ScarConfig(**GEOMETRY).commit_weighting == "straight_through"
    again = ScarConfig.from_dict(cfg.to_dict())
    assert again == cfg and isinstance(again.organs[0], OrganSpec)
    cfg.save(tmp_path)
    assert ScarConfig.load(tmp_path) == cfg
    with pytest.raises(ValueError, match="unknown ScarConfig fields"):
        ScarConfig.from_dict({**cfg.to_dict(), "bogus": 1})


def test_cycle_budget_is_checked_against_what_was_built():
    cfg = ScarConfig(**GEOMETRY, t_max=3, t_min=2)
    cfg.t_max = 1  # a fresh config: nothing is built, so t_min cannot exceed the budget
    with pytest.raises(ValueError, match="t_min"):
        cfg.validate()
    cfg.built_t_max = 3  # the config of a built adapter: the budget moves below t_min, which is then clamped
    cfg.validate()
    assert ScarConfig.from_dict(cfg.to_dict()) == cfg  # ... and such a config loads again
    cfg.t_min = 4
    with pytest.raises(ValueError, match="t_min"):
        cfg.validate()


def test_calibration_records_are_part_of_the_config(tmp_path):
    cfg = ScarConfig(**GEOMETRY)
    assert cfg.calibration == {} and cfg.calibration is not ScarConfig(**GEOMETRY).calibration
    cfg.calibration["gate"] = {"entropy_threshold": 0.9375, "quantile": 0.5, "holdout": None}
    cfg.calibration["tau_loop"] = {"tau_loop": 0.4, "grid": [0.25, 0.5, 0.75], "target": {"fraction": 0.1}}
    cfg.validate()
    again = ScarConfig.from_dict(cfg.to_dict())
    assert again == cfg
    again.calibration["gate"]["quantile"] = 0.9  # `to_dict` copies: the two configs share no record
    assert cfg.calibration["gate"]["quantile"] == 0.5 and again != cfg
    path = cfg.save(tmp_path)
    assert json.loads(path.read_text())["calibration"] == cfg.calibration
    assert ScarConfig.load(tmp_path) == cfg

    legacy = cfg.to_dict()  # a package written before these fields existed
    del legacy["calibration"], legacy["built_t_max"]
    old = ScarConfig.from_dict(legacy)
    assert old.calibration == {} and old.built_t_max is None and old.tau_loop == cfg.tau_loop
    assert ScarConfig.from_dict({**legacy, "calibration": None}).calibration == {}
    cfg.calibration = "gate"
    with pytest.raises(ValueError, match="calibration"):
        cfg.validate()


def test_parse_mode():
    assert parse_mode("auto") == ("auto", None)
    assert parse_mode(" core=logic ") == ("core", "logic")
    assert parse_mode("strict_causal") == ("strict_causal", None)
    for bad in ("core=", "fast=1", "warp"):
        with pytest.raises(ValueError):
            parse_mode(bad)
