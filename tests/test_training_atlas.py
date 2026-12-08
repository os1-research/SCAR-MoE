"""atlas cartography: the atlas built from domain texts, its report, the export helpers and the allocation diagnostic."""

from __future__ import annotations

import json
import math

import pytest
import torch
from conftest import ZONE, attach, logits_of, make_ids
from test_training_support import PAD, toy_encode

from scar_moe import ExpertAtlas, ScarConfig, ScarMoE
from scar_moe.backbone import count_hooks
from scar_moe.data import iter_batches
from scar_moe.training import allocation_overlap, atlas_report, build_atlas, load_atlas, save_atlas

TEXTS = {
    "logic": ["if it rains the street is wet and it rains so the street is wet", "no prime above two is even"],
    "code": ["def add ( a , b ) : return a + b", "for item in items : print ( item )", "while True : pass"],
    "chat": ["hello how are you doing today my friend"],
}


def test_build_atlas_records_base_routing_of_every_domain(model):
    scar = attach(model)
    base = logits_of(model, make_ids())
    with torch.no_grad():
        scar.rho.fill_(0.5)
        scar.atlas.delta_mask.normal_()  # an active adapter must not distort the statistics
    installed = count_hooks(model)
    atlas = build_atlas(scar, toy_encode, TEXTS, max_len=8, batch_size=2, pad_id=PAD)
    assert count_hooks(model) == installed and atlas.domains == scar.config.domains and atlas.l_start == 3
    lengths = {domain: sum(min(len(toy_encode(text)), 8) for text in texts) for domain, texts in TEXTS.items()}
    assert atlas.token_count.tolist() == [lengths["logic"], lengths["code"], 0, lengths["chat"], 0]

    reference = scar.atlas_builder()  # the same batches through the core builder
    for domain, texts in TEXTS.items():
        for batch in iter_batches(texts, toy_encode, 2, 8, PAD):
            reference.record(domain, batch["input_ids"], batch["attention_mask"])
    expected = reference.finalize()
    assert torch.equal(atlas.freq, expected.freq) and torch.equal(atlas.log_ratio, expected.log_ratio)
    assert torch.allclose(atlas.freq[[0, 1, 3]].sum(-1), torch.full((3, 8), 4.0), atol=1e-5)  # K experts per token
    assert not bool(atlas.log_ratio[2].any()) and not bool(atlas.redundancy.any())  # no text: neutral domain

    assert not scar.atlas.has_statistics  # returned, not installed
    scar.set_atlas(atlas)
    assert torch.equal(scar.atlas.freq, atlas.freq) and bool(scar.atlas.delta_mask.any())  # trained masks survive
    with scar.session("off"):
        assert torch.equal(logits_of(model, make_ids()), base)

    probed = build_atlas(
        scar, toy_encode, {"code": TEXTS["code"]}, 8, 2, "cpu", pad_id=PAD, redundancy_tokens=4, eps_red=0.5
    )
    assert bool(probed.redundancy.any()) and probed.dormant.sum() >= (probed.redundancy > 0.5).sum()
    with pytest.raises(ValueError, match="unknown domains"):
        build_atlas(scar, toy_encode, {"poetry": ["roses are red"]}, 8, 2)
    with pytest.raises(RuntimeError, match="no routing statistics"):
        build_atlas(scar, toy_encode, {"code": []}, 8, 2)


def handmade_atlas() -> ExpertAtlas:
    """Two domains, three layers, eight experts, top-2 (uniform rate 0.25) with usage patterns known by heart."""
    shared = [0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.0, 0.0]  # layer 0: identical usage, experts 6 and 7 never used
    split_a, split_b = [0.5] * 4 + [0.0] * 4, [0.0] * 4 + [0.5] * 4  # layer 1: disjoint expert sets
    tail = [0.5, 0.5, 0.4, 0.3, 0.2, 0.03, 0.05, 0.02]  # layer 2: experts 5 and 7 below 0.1x, 6 below 0.25x uniform
    freq = torch.tensor([[shared, split_a, tail], [shared, split_b, tail]])
    atlas = ExpertAtlas(["logic", "code"], num_layers=3, num_experts=8, top_k=2, l_start=1)
    atlas.set_statistics(
        freq, torch.tensor([100, 300]), delta=1e-3, eps_dormant=0.1,
        router_entropy=torch.tensor([1.9, 2.0, 1.5]), usage_gini=torch.tensor([0.3, 0.0, 0.4]),
    )
    return atlas


def js_divergence(p, q):
    def kl(a, b):
        return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)

    mid = [(x + y) / 2 for x, y in zip(p, q)]
    return 0.5 * kl(p, mid) + 0.5 * kl(q, mid)


def test_atlas_report_on_known_usage_patterns():
    report = atlas_report(handmade_atlas())
    assert report["domains"] == ["logic", "code"] and report["tokens"] == {"logic": 100, "code": 300}
    assert report["uniform_freq"] == 0.25 and report["max_entropy_nats"] == pytest.approx(math.log(8))
    assert report["dormant_lt_0.10x_uniform_per_layer"] == [2, 0, 1]  # max over domains below 0.025
    assert report["dormant_lt_0.25x_uniform_per_layer"] == [2, 0, 3]  # ... below 0.0625
    assert report["never_selected_per_layer"] == [2, 0, 0]
    assert report["gini_per_layer"] == pytest.approx([0.3, 0.0, 0.4])
    assert report["router_entropy_nats_per_layer"] == pytest.approx([1.9, 2.0, 1.5])
    assert report["max_pooled_freq_over_uniform"] == pytest.approx(2.0)

    pooled = [0.25 * a + 0.75 * b for a, b in zip([0.25] * 4 + [0.0] * 4, [0.0] * 4 + [0.25] * 4)]  # token-weighted
    expected = {
        "logic": js_divergence([0.25] * 4 + [0.0] * 4, pooled),
        "code": js_divergence([0.0] * 4 + [0.25] * 4, pooled),
    }
    for domain in ("logic", "code"):
        per_layer = report["js_divergence_domain_vs_pooled"][domain]
        assert per_layer == pytest.approx([0.0, expected[domain], 0.0], abs=1e-9)
        assert report["js_divergence_mean"][domain] == pytest.approx(expected[domain] / 3)
        assert report["js_divergence_zone_mean"][domain] == pytest.approx(expected[domain] / 2)  # layers >= l_start
    assert expected["logic"] > expected["code"] > 0.0  # the smaller domain is further from the pooled usage
    assert report["specialised_experts_total"] == {"logic": 4, "code": 4}  # the disjoint sets of layer 1
    assert report["specialised_experts_per_layer"] == {"logic": pytest.approx(4 / 3), "code": pytest.approx(4 / 3)}
    assert atlas_report(handmade_atlas(), specialised_ratio=0.5)["specialised_experts_total"]["logic"] > 4
    json.dumps(report)  # plain data

    empty = ExpertAtlas(["logic", "code"], 3, 8, 2, 1)
    with pytest.raises(ValueError, match="no routing statistics"):
        atlas_report(empty)
    single = ExpertAtlas(["logic", "code"], 3, 8, 2, 1)
    single.set_statistics(handmade_atlas().freq, torch.tensor([100, 0]), delta=1e-3, eps_dormant=0.1)
    lonely = atlas_report(single)
    assert lonely["domains"] == ["logic"] and lonely["router_entropy_nats_per_layer"] is None
    assert lonely["specialised_experts_total"] == {"logic": 0} and lonely["js_divergence_mean"]["logic"] == 0.0


def test_atlas_export_round_trip(tmp_path):
    atlas = handmade_atlas()
    paths = save_atlas(atlas, tmp_path / "atlas_out")
    root = tmp_path / "atlas_out"
    assert paths == {"atlas": root / "expert_atlas.safetensors", "report": root / "atlas_report.json"}
    assert json.loads(paths["report"].read_text()) == json.loads(json.dumps(atlas_report(atlas)))
    for loaded in (load_atlas(tmp_path / "atlas_out"), load_atlas(paths["atlas"])):
        assert loaded.domains == atlas.domains and loaded.l_start == 1 and loaded.top_k == 2
        assert all(torch.equal(value, atlas.state_dict()[name]) for name, value in loaded.state_dict().items())
    save_atlas(atlas, tmp_path / "custom", report={"note": "kept as given"})
    assert json.loads((tmp_path / "custom" / "atlas_report.json").read_text()) == {"note": "kept as given"}


def test_allocation_overlap_tells_whether_organs_follow_the_atlas(model):
    early = attach(model)  # attached before atlas cartography: organ experts come from a seeded random allocation
    atlas = build_atlas(early, toy_encode, TEXTS, max_len=8, batch_size=2, pad_id=PAD)
    blind = allocation_overlap(early, atlas)
    early.set_atlas(atlas)
    assert allocation_overlap(early, atlas) == blind  # set_atlas does not re-allocate
    early.detach()
    informed = ScarMoE.attach(model, ScarConfig.for_model(model, **ZONE), atlas)
    assert allocation_overlap(informed, atlas) == 1.0 and 0.0 <= blind < 1.0
