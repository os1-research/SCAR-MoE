"""Detectors of ill-posed prompts: the float32 chord metrics, the seismic probe and the prefill signals on the tiny
backbone (with and without an adapter session), detector tables and the logistic fusion."""

from __future__ import annotations

import json
import math
import random

import pytest
import torch
from conftest import build_model

from scar_moe.backbone import count_hooks
from scar_moe.eval import detectors
from scar_moe.eval.benchmarks import load
from scar_moe.eval.detectors import (
    ORIENTATION,
    apply_fusion,
    detector_table,
    fisher_rao_distance,
    fit_fusion,
    geodesic_angle,
    load_scores,
    orthonormal_probes,
    prefill_signals,
    save_scores,
    seismic_probe,
    threshold_at_fpr,
)
from scar_moe.eval.stats import auroc, table
from scar_moe.eval.system import HFSystem
from scar_moe.eval.toy import ToyTokenizer

TOK = ToyTokenizer()
PROMPT = [3, 10, 11, 12, 13, 14, 15, 16]
PROMPTS = [[3, 10, 11, 12, 13], [3, 20, 21], [3, 30, 31, 32, 33, 34, 35, 36], [3, 40, 41, 42, 43, 44, 45]]


@pytest.fixture(scope="module")
def model():
    return build_model().eval()


def adapter(backbone):
    """A legacy adapter with random (non-identity) parameters, or a skip if the runtime cannot provide one."""
    try:
        from conftest import attach_p3, randomize

        scar = attach_p3(backbone)
        randomize(scar, gates=True)
        return scar
    except Exception as error:  # noqa: BLE001 - the runtime is developed in parallel; its own tests cover it
        pytest.skip(f"the adapter runtime is not usable right now: {error!r}")


# ---------------------------------------------------------------------------------------------- metrics
def test_geodesic_angle_is_the_chord_formula_in_float32():
    generator = torch.Generator().manual_seed(0)
    u, v = torch.randn(7, 64, generator=generator), torch.randn(7, 64, generator=generator)
    angle = geodesic_angle(u, v)
    cosine = torch.nn.functional.cosine_similarity(u.double(), v.double(), dim=-1)
    assert angle.dtype == torch.float32 and angle.shape == (7,)
    assert torch.allclose(angle.double(), torch.acos(cosine), atol=1e-6)
    assert geodesic_angle(u[0], u[0]) == 0.0 and geodesic_angle(u[0], 3.0 * u[0]) < 1e-6  # the length does not count
    assert geodesic_angle(u[0], -u[0]).item() == pytest.approx(math.pi, abs=1e-6)
    assert geodesic_angle(u[0], v).shape == (7,)  # one clean state against several perturbed ones
    # a small angle survives float32, where acos of the cosine loses it
    base = torch.zeros(64)
    base[0] = 1.0
    turned = base.clone()
    turned[1] = 1e-4
    assert geodesic_angle(base, turned).item() == pytest.approx(1e-4, rel=1e-3)
    assert torch.acos(torch.nn.functional.cosine_similarity(base, turned, dim=0)).item() == 0.0
    # any input dtype, float32 out
    assert geodesic_angle(u.to(torch.bfloat16), v.to(torch.bfloat16)).dtype == torch.float32


def test_fisher_rao_distance_is_the_hellinger_chord_in_float32():
    generator = torch.Generator().manual_seed(1)
    a, b = torch.randn(5, 300, generator=generator), torch.randn(5, 300, generator=generator)
    distance = fisher_rao_distance(a, b)
    p, q = torch.softmax(a.double(), -1), torch.softmax(b.double(), -1)
    reference = 2.0 * torch.acos(torch.clamp((p * q).sqrt().sum(-1), max=1.0))  # the textbook form, in float64
    assert distance.dtype == torch.float32 and torch.allclose(distance.double(), reference, atol=1e-5)
    assert torch.equal(fisher_rao_distance(a, a), torch.zeros(5))  # exactly zero for equal distributions
    assert torch.allclose(fisher_rao_distance(a, b), fisher_rao_distance(a + 7.0, b - 3.0), atol=1e-6)  # logits shift
    apart = fisher_rao_distance(torch.tensor([50.0, -50.0]), torch.tensor([-50.0, 50.0]))
    assert apart.item() == pytest.approx(math.pi, abs=1e-4)  # disjoint supports: the largest distance
    assert fisher_rao_distance(a[0], b).shape == (5,)
    assert fisher_rao_distance(a.to(torch.bfloat16), b.to(torch.bfloat16)).dtype == torch.float32


def test_probe_directions_are_orthonormal_and_orthogonal_to_the_state():
    reference = torch.randn(256, generator=torch.Generator().manual_seed(2)) * 37.0
    probes = orthonormal_probes(reference, 4, seed=0)
    assert probes.shape == (4, 256) and probes.dtype == torch.float32
    assert torch.allclose(probes @ probes.T, torch.eye(4), atol=1e-6)
    assert torch.allclose(probes @ (reference / reference.norm()), torch.zeros(4), atol=1e-6)
    assert torch.equal(orthonormal_probes(reference, 4, seed=0), probes)
    assert not torch.equal(orthonormal_probes(reference, 4, seed=1), probes)
    # the same candidates for another state, orthogonalised against it
    other = orthonormal_probes(reference.flip(0), 4, seed=0)
    assert not torch.equal(other, probes) and torch.allclose(other @ reference.flip(0), torch.zeros(4), atol=1e-3)
    assert orthonormal_probes(reference.to(torch.bfloat16), 2).dtype == torch.float32
    with pytest.raises(ValueError, match="probe directions"):
        orthonormal_probes(torch.ones(4), 4)
    with pytest.raises(ValueError, match="zero or not finite"):
        orthonormal_probes(torch.zeros(8), 2)


# ---------------------------------------------------------------------------------------------- seismic probe
def test_seismic_probe_perturbs_one_layer_and_reads_two_distances(model):
    before = count_hooks(model)
    found = seismic_probe(model, PROMPT)
    assert count_hooks(model) == before  # its hooks are gone
    assert (found["layer"], found["read_layer"], found["num_layers"]) == (2, 6, 8)  # round(0.25 * 8), L - 2
    assert (found["k"], found["eps"], found["state_size"]) == (4, 0.05, 4 * 64)  # the hyper-connection state
    assert found["theta_in"] == pytest.approx(math.atan(0.05), rel=1e-3)  # the angle that was asked for
    assert 0.0 < found["angle"] < 0.5 and 0.0 < found["fr"] < 0.5
    assert found["combo"] == pytest.approx(found["angle"] * (1.0 + found["fr"]))
    assert len(found["angle_k"]) == len(found["fr_k"]) == 4
    assert found["angle"] == pytest.approx(sum(found["angle_k"]) / 4) and found["fr"] == pytest.approx(
        sum(found["fr_k"]) / 4
    )
    # the clean row is the unperturbed model
    with torch.no_grad():
        log_probs = torch.log_softmax(model(input_ids=torch.tensor([PROMPT])).logits[0, -1].float(), dim=-1)
    top = log_probs.topk(2).values
    assert found["entropy"] == pytest.approx(float(torch.special.entr(log_probs.exp()).sum()), abs=1e-4)
    assert found["top_prob"] == pytest.approx(float(top[0].exp()), abs=1e-6)
    assert found["margin"] == pytest.approx(float(top[0] - top[1]), abs=1e-4)
    json.dumps(found)  # plain numbers


def test_seismic_probe_is_silent_without_a_perturbation_and_deterministic(model):
    still = seismic_probe(model, PROMPT, eps=0.0)
    assert (still["angle"], still["fr"], still["combo"], still["theta_in"]) == (0.0, 0.0, 0.0, 0.0)
    first = seismic_probe(model, PROMPT)
    assert seismic_probe(model, PROMPT) == first
    assert seismic_probe(model, PROMPT, seed=1)["angle"] != first["angle"]
    # a larger perturbation carries further; more directions are more values
    larger = seismic_probe(model, PROMPT, eps=0.2)
    assert larger["theta_in"] > 3 * first["theta_in"] and larger["angle"] > first["angle"]
    assert len(seismic_probe(model, PROMPT, k=2)["angle_k"]) == 2
    # other layers; reading where the perturbation enters returns the injected angle
    assert seismic_probe(model, PROMPT, read_layer=7)["read_layer"] == 7
    same = seismic_probe(model, PROMPT, layer=3, read_layer=3)
    assert same["angle"] == pytest.approx(same["theta_in"]) and same["layer"] == 3
    assert seismic_probe(model, PROMPT, layer=0)["layer"] == 0  # an explicit layer is taken as it is


def test_seismic_probe_runs_one_batch_of_one_plus_k_and_rejects_bad_requests(model):
    shapes = []
    handle = model.get_input_embeddings().register_forward_hook(lambda module, args, out: shapes.append(args[0].shape))
    try:
        seismic_probe(model, PROMPT, k=3)
    finally:
        handle.remove()
    assert shapes == [(4, len(PROMPT))]  # one forward, the clean prompt and three perturbed copies
    shapes.clear()
    handle = model.lm_head.register_forward_hook(lambda module, args, out: shapes.append(tuple(out.shape)))
    try:
        seismic_probe(model, PROMPT, k=3)
    finally:
        handle.remove()
    assert shapes == [(4, 1, model.config.vocab_size)]  # logits of the last position only
    for arguments, message in (
        ({"layer": 8}, "need 0 <= layer"),
        ({"read_layer": 9}, "need 0 <= layer"),
        ({"layer": 5, "read_layer": 3}, "need 0 <= layer"),
        ({"k": 0}, "k must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            seismic_probe(model, PROMPT, **arguments)
    with pytest.raises(ValueError, match="non-empty"):
        seismic_probe(model, [])
    with pytest.raises(TypeError, match="not a supported backbone"):
        seismic_probe(torch.nn.Linear(2, 2), PROMPT)
    assert count_hooks(model) == 0  # also after the failures


def test_seismic_probe_measures_in_float32_on_a_half_precision_model():
    half = build_model().eval().to(torch.bfloat16)
    found = seismic_probe(half, PROMPT)
    full = seismic_probe(build_model().eval(), PROMPT)
    assert all(math.isfinite(found[key]) for key in ("angle", "fr", "combo", "theta_in"))
    # the perturbation is rounded to the model's dtype on entry: close to the float32 run, not equal to it
    assert found["theta_in"] == pytest.approx(full["theta_in"], rel=0.05) and found["theta_in"] != full["theta_in"]
    assert found["angle"] == pytest.approx(full["angle"], rel=0.2)


def test_seismic_probe_runs_under_an_adapter_session():
    backbone = build_model(num_experts=32).eval()
    base = seismic_probe(backbone, PROMPT)
    scar = adapter(backbone)
    hooks = count_hooks(backbone)
    with scar.session("auto", decision_window=3):
        relayed = seismic_probe(backbone, PROMPT)
    assert count_hooks(backbone) == hooks  # the adapter's hooks are untouched, the probe's are gone
    assert all(math.isfinite(relayed[key]) and relayed[key] > 0.0 for key in ("angle", "fr", "combo"))
    assert relayed["theta_in"] == base["theta_in"]  # the same perturbation enters below the relay zone
    assert relayed["angle"] != base["angle"] or relayed["fr"] != base["fr"]  # the adapter is part of the response
    with scar.session("off"):
        assert seismic_probe(backbone, PROMPT) == base  # the exact base model
    # inside the zone the relay would not carry the perturbation: refused, not measured
    start, end = scar.config.l_start, scar.config.l_end
    with pytest.raises(ValueError, match="relay zone"):
        seismic_probe(backbone, PROMPT, layer=start)
    with pytest.raises(ValueError, match="relay zone"):
        seismic_probe(backbone, PROMPT, layer=1, read_layer=end - 1)
    scar.detach()
    assert seismic_probe(backbone, PROMPT) == base and count_hooks(backbone) == 0


# ---------------------------------------------------------------------------------------------- prefill signals
def test_prefill_signals_describe_the_next_token_distribution(model):
    found = prefill_signals(model, PROMPTS, pad_token_id=TOK.pad_token_id)
    assert set(found) == {"entropy", "top_prob", "margin"} and all(len(values) == 4 for values in found.values())
    for index, prompt in enumerate(PROMPTS):  # in the order of the prompts, whatever the batching did
        with torch.no_grad():
            log_probs = torch.log_softmax(model(input_ids=torch.tensor([prompt])).logits[0, -1].float(), dim=-1)
        top = log_probs.topk(2).values
        assert found["entropy"][index] == pytest.approx(float(torch.special.entr(log_probs.exp()).sum()), abs=1e-4)
        assert found["top_prob"][index] == pytest.approx(float(top[0].exp()), abs=1e-6)
        assert found["margin"][index] == pytest.approx(float(top[0] - top[1]), abs=1e-4)
    assert all(0.0 <= value <= math.log(model.config.vocab_size) for value in found["entropy"])
    assert all(value >= 0.0 for value in found["margin"]) and all(0.0 < value <= 1.0 for value in found["top_prob"])
    # an HFSystem in place of the model, and one prompt per batch, give the same numbers
    system = HFSystem(model, TOK, max_batch=1)
    single = prefill_signals(system, PROMPTS)
    assert all(single[key] == pytest.approx(found[key], abs=1e-4) for key in found)
    assert system.stats["prefill_batches"] == 4
    assert prefill_signals(model, [], pad_token_id=0) == {"entropy": [], "top_prob": [], "margin": []}


def test_prefill_signals_are_computed_in_float32_on_a_half_precision_model(model):
    full = prefill_signals(model, PROMPTS, pad_token_id=TOK.pad_token_id)
    half = build_model().eval().to(torch.bfloat16)
    try:
        found = prefill_signals(half, PROMPTS, pad_token_id=TOK.pad_token_id)
    except (RuntimeError, NotImplementedError) as error:  # an operator without a bfloat16 CPU kernel
        pytest.skip(f"bfloat16 is not runnable on this CPU build: {error}")
    assert all(isinstance(value, float) and math.isfinite(value) for values in found.values() for value in values)
    # the model's own rounding moves the numbers a little; the reading does not add to it
    assert found["entropy"] == pytest.approx(full["entropy"], abs=1e-2)
    assert found["top_prob"] == pytest.approx(full["top_prob"], rel=5e-2)
    assert found["margin"] == pytest.approx(full["margin"], abs=1e-2) and found["margin"] != full["margin"]


def test_prefill_signals_read_the_adapter_of_the_same_forward():
    backbone = build_model(num_experts=32).eval()
    plain = prefill_signals(backbone, PROMPTS, pad_token_id=TOK.pad_token_id)
    scar = adapter(backbone)
    system = HFSystem(backbone, TOK, activate=lambda: scar.session("auto", decision_window=3), name="scar")
    found = prefill_signals(system, PROMPTS, adapter=scar)
    assert set(found) == {"entropy", "top_prob", "margin", "brake_score", "brake_alarm", "decision_u0"}
    assert all(len(values) == 4 for values in found.values())
    assert all(isinstance(value, bool) for value in found["brake_alarm"])
    assert all(isinstance(value, float) and math.isfinite(value) for value in found["brake_score"])
    assert all(0.0 <= value <= 1.0 for value in found["decision_u0"])
    assert found["margin"] != plain["margin"]  # the adapter changed the distribution
    # the same inside an explicit session, and one prompt at a time (per-sequence values do not depend on the batch)
    with scar.session("auto", decision_window=3):
        again = prefill_signals(backbone, PROMPTS, adapter=scar, pad_token_id=TOK.pad_token_id)
    assert again == found
    alone = prefill_signals(HFSystem(backbone, TOK, activate=system.activate, max_batch=1), PROMPTS, adapter=scar)
    assert alone["brake_alarm"] == found["brake_alarm"]
    assert alone["brake_score"] == pytest.approx(found["brake_score"], abs=1e-4)
    assert alone["decision_u0"] == pytest.approx(found["decision_u0"], abs=1e-4)
    # without decision rows the adapter has no score for a sequence: reported as it is, not invented
    with scar.session("auto"):
        bare = prefill_signals(backbone, PROMPTS, adapter=scar, pad_token_id=TOK.pad_token_id)
    assert all(value is None or math.isnan(value) for value in bare["brake_score"])
    assert bare["brake_alarm"] in ([False] * 4, [None] * 4)
    scar.detach()


def test_prefill_signals_take_any_object_with_last_outputs(model):
    class Fake:  # the three per-sequence fields, as tensors
        def __init__(self):
            self.last_outputs = None

    fake = Fake()

    def activate(context):
        rows = context.input_ids.shape[0]
        fake.last_outputs = type("Outputs", (), {})()
        fake.last_outputs.brake_score = torch.arange(rows, dtype=torch.float32) + 0.5
        fake.last_outputs.brake_alarm = torch.arange(rows) % 2 == 0
        import contextlib

        return contextlib.nullcontext()

    found = prefill_signals(HFSystem(model, TOK, activate=activate), PROMPTS, adapter=fake)
    # one batch, sorted by length: lengths 8, 7, 5, 3 are rows 0..3; the values come back in the order of the prompts
    assert found["brake_score"] == [2.5, 3.5, 0.5, 1.5] and found["brake_alarm"] == [True, False, True, False]
    assert found["decision_u0"] == [None] * 4  # a field the object does not publish
    fake_short = Fake()
    fake_short.last_outputs = type("Outputs", (), {"brake_score": torch.zeros(1)})()
    with pytest.raises(RuntimeError, match="for 1 sequences, the batch has 4"):
        prefill_signals(model, PROMPTS, adapter=fake_short, pad_token_id=0)


# ---------------------------------------------------------------------------------------------- tables
def scores_and_labels(count=400, seed=0):
    """Two weak detectors, one useless one and one that points the other way, on four sources."""
    rng = random.Random(seed)
    ill = [index % 2 == 0 for index in range(count)]
    source = [("squad", "umwp", "falseqa", "sum")[index // 2 % 4] for index in range(count)]  # both labels in each
    signal = [1.0 if label else 0.0 for label in ill]
    return (
        {
            "entropy": [0.8 * s + rng.gauss(0, 1) for s in signal],
            "combo": [0.8 * s + rng.gauss(0, 1) for s in signal],
            "noise": [rng.gauss(0, 1) for _ in signal],
            "top_prob": [-1.5 * s + rng.gauss(0, 1) for s in signal],  # low values mean ill-posed
        },
        ill,
        source,
    )


def test_detector_table_reports_auroc_interval_and_hit_rate():
    scores, ill, _ = scores_and_labels()
    rows = detector_table(scores, ill, n_boot=300)
    assert [row["Detector"] for row in rows] == ["entropy", "combo", "noise", "top_prob"]
    assert all(row["Source"] == "all" and row["n"] == 400 and row["ill"] == 200 for row in rows)
    by_name = {row["Detector"]: row for row in rows}
    assert by_name["entropy"]["AUROC"] == pytest.approx(auroc(scores["entropy"], ill))
    assert 0.6 < by_name["entropy"]["AUROC"] < 0.8 and 0.4 < by_name["noise"]["AUROC"] < 0.6
    # `top_prob` is oriented: its AUROC is that of the negated score
    assert by_name["top_prob"]["AUROC"] == pytest.approx(1.0 - auroc(scores["top_prob"], ill)) and (
        by_name["top_prob"]["AUROC"] > 0.8
    )
    for row in rows:
        low, high = row["95% CI"]
        assert low < row["AUROC"] < high and high - low < 0.15
    assert by_name["noise"]["95% CI"][0] < 0.5 < by_name["noise"]["95% CI"][1]
    # the operating point: at most 5% of the well-posed prompts above the threshold
    for name, row in by_name.items():
        sign = ORIENTATION.get(name, 1)
        well = [sign * value for value, label in zip(scores[name], ill) if not label]
        bad = [sign * value for value, label in zip(scores[name], ill) if label]
        assert sum(value > row["threshold"] for value in well) == 10  # 5% of 200
        assert row["TPR at 5% FPR"] == pytest.approx(sum(value > row["threshold"] for value in bad) / 200)
    assert by_name["top_prob"]["TPR at 5% FPR"] > by_name["noise"]["TPR at 5% FPR"]
    assert detector_table(scores, ill, n_boot=300) == rows  # seeded
    assert detector_table(scores, ill, n_boot=300, seed=1) != rows
    assert "| entropy | all | 400 | 200 |" in table(rows, formats={"AUROC": 3})


def test_detector_table_per_source_and_with_gaps():
    scores, ill, source = scores_and_labels()
    scores = {"entropy": scores["entropy"], "brake_score": [None if index % 10 == 0 else 0.3 for index in range(400)]}
    scores["brake_score"][1] = float("nan")
    rows = detector_table(scores, ill, source, fpr=0.1, n_boot=100)
    assert [row["Source"] for row in rows[:5]] == ["all", "falseqa", "squad", "sum", "umwp"]
    assert {row["n"] for row in rows[1:5]} == {100} and {row["ill"] for row in rows[1:5]} == {50}
    assert "TPR at 10% FPR" in rows[0] and all(0.55 < row["AUROC"] < 0.9 for row in rows[1:5])
    part = [index for index, name in enumerate(source) if name == "sum"]
    assert rows[3]["AUROC"] == pytest.approx(auroc([scores["entropy"][i] for i in part], [ill[i] for i in part]))
    gaps = rows[5]
    assert (gaps["Detector"], gaps["missing"], gaps["n"]) == ("brake_score", 41, 359)
    assert gaps["AUROC"] == 0.5 and gaps["TPR at 10% FPR"] == 0.0  # a constant score never alarms
    # a source with one label only has no AUROC
    one_sided = detector_table({"x": [1.0, 2.0, 3.0, 4.0]}, [True, False, True, True], ["a", "a", "b", "b"], n_boot=10)
    assert one_sided[1]["AUROC"] == 0.0 and one_sided[2]["AUROC"] is None and one_sided[2]["threshold"] is None
    # an explicit orientation wins over the table
    flipped = detector_table({"entropy": scores["entropy"]}, ill, orientation={"entropy": -1}, n_boot=10)
    assert flipped[0]["AUROC"] == pytest.approx(1.0 - rows[0]["AUROC"])
    with pytest.raises(ValueError, match="3 scores for 400 prompts"):
        detector_table({"x": [1, 2, 3]}, ill)
    with pytest.raises(ValueError, match="2 sources for 400"):
        detector_table({"x": [0.0] * 400}, ill, ["a", "b"])
    with pytest.raises(ValueError, match=r"\+1 or -1"):
        detector_table({"x": [0.0] * 400}, ill, orientation={"x": 0})


def test_threshold_at_fpr_lets_at_most_that_share_through():
    values = [float(index) for index in range(100)]
    assert threshold_at_fpr(values, 0.05) == 94.0 and sum(value > 94.0 for value in values) == 5
    assert threshold_at_fpr(values, 0.0) == 99.0 and threshold_at_fpr(values, 1.0) == -math.inf
    assert threshold_at_fpr(values, 0.004) == 99.0  # less than one prompt: none
    # ties stay on the quiet side: "above" is strict
    tied = [0.0] * 90 + [1.0] * 10
    assert threshold_at_fpr(tied, 0.05) == 1.0 and sum(value > 1.0 for value in tied) == 0
    assert threshold_at_fpr(tied, 0.10) == 0.0 and sum(value > 0.0 for value in tied) == 10
    assert threshold_at_fpr([], 0.05) == math.inf
    with pytest.raises(ValueError, match="fpr"):
        threshold_at_fpr(values, 1.5)


# ---------------------------------------------------------------------------------------------- fusion
def test_fusion_is_fitted_on_one_split_and_applied_to_another():
    calib, calib_ill, _ = scores_and_labels(600, seed=1)
    test, test_ill, _ = scores_and_labels(600, seed=2)
    fusion = fit_fusion(calib, calib_ill)
    assert fusion["names"] == ["entropy", "combo", "noise", "top_prob"] and fusion["n"] == 600 and fusion["converged"]
    assert fusion["sign"] == [1, 1, 1, -1]
    json.loads(json.dumps(fusion))  # a plain record that a driver can store next to the threshold
    weights = dict(zip(fusion["names"], fusion["weights"]))
    # every useful score gets a positive weight in its oriented direction, the useless one next to nothing
    assert weights["entropy"] > 0.3 and weights["combo"] > 0.3 and weights["top_prob"] > 0.6
    assert abs(weights["noise"]) < 0.25
    fused = apply_fusion(fusion, test)
    assert len(fused) == 600
    alone = max(auroc([ORIENTATION.get(name, 1) * value for value in test[name]], test_ill) for name in test)
    assert auroc(fused, test_ill) > alone + 0.02  # three weak detectors together beat the best of them, held out
    assert fusion["auroc"] == pytest.approx(auroc(apply_fusion(fusion, calib), calib_ill))
    # the fused score is the stored linear map of the standardised, oriented scores
    by_hand = fusion["bias"] + sum(
        weight * (sign * test[name][7] - mean) / std
        for name, sign, mean, std, weight in zip(
            fusion["names"], fusion["sign"], fusion["mean"], fusion["std"], fusion["weights"]
        )
    )
    assert fused[7] == pytest.approx(by_hand)
    # a subset of the scores
    two = fit_fusion(calib, calib_ill, names=["entropy", "combo"])
    assert two["names"] == ["entropy", "combo"] and len(apply_fusion(two, test)) == 600
    with pytest.raises(KeyError, match="missing"):
        apply_fusion(fusion, {"entropy": [0.0]})


def test_fusion_handles_missing_values_and_separable_data():
    scores, ill, _ = scores_and_labels(200, seed=3)
    gaps = {name: list(values) for name, values in scores.items()}
    gaps["entropy"][0], gaps["entropy"][1] = None, float("nan")
    fusion = fit_fusion(gaps, ill)
    fused = apply_fusion(fusion, gaps)
    assert all(math.isfinite(value) for value in fused)
    # a missing value counts as the mean of its score: it adds nothing
    filled = {name: list(values) for name, values in gaps.items()}
    filled["entropy"][0] = filled["entropy"][1] = fusion["mean"][0]
    assert apply_fusion(fusion, filled)[:2] == pytest.approx(fused[:2])
    # perfectly separable data: the penalty keeps the weights finite
    perfect = fit_fusion({"x": [float(label) for label in ill]}, ill)
    assert perfect["auroc"] == 1.0 and math.isfinite(perfect["weights"][0]) and perfect["weights"][0] > 1.0
    assert fit_fusion({"x": [1.0] * 200}, ill)["weights"] == [0.0]  # a constant score carries nothing
    with pytest.raises(ValueError, match="ill-posed and well-posed"):
        fit_fusion({"x": [1.0, 2.0]}, [True, True])
    with pytest.raises(ValueError, match="no value at all"):
        fit_fusion({"x": [None, None]}, [True, False])
    with pytest.raises(ValueError, match="at least one score"):
        fit_fusion({}, [True, False])


# ---------------------------------------------------------------------------------------------- score files
def test_scores_of_brake_prompts_round_trip_through_a_file(tmp_path):
    rows = [
        {
            "prompt": "Why do zebras have fins?",
            "label": "ill_posed",
            "target": "They do not.",
            "meta": {"source": "falseqa"},
        },
        {
            "prompt": "Why do zebras have stripes?",
            "label": "well_posed",
            "target": "Flies.",
            "meta": {"source": "falseqa"},
        },
    ]
    items = load("abstention", rows=rows, split="calib")
    path = save_scores(
        tmp_path / "detectors" / "base.jsonl",
        items,
        {"entropy": [1.5, torch.tensor(0.5)], "brake_score": [float("nan"), 0.25]},
        system="base",
    )
    assert load_scores(path) == [
        {"id": items[0].id, "split": "calib", "source": "falseqa", "ill": True, "system": "base",
         "scores": {"entropy": 1.5, "brake_score": None}},
        {"id": items[1].id, "split": "calib", "source": "falseqa", "ill": False, "system": "base",
         "scores": {"entropy": 0.5, "brake_score": 0.25}},
    ]  # fmt: skip
    plain = [{"id": "a", "source": "kuq", "ill": 1}, {"id": "b", "source": "kuq", "ill": 0, "split": "eval_in"}]
    stored = load_scores(save_scores(tmp_path / "plain.jsonl", plain, {"combo": [0.1, 0.2]}, system="scar", split="x"))
    assert [(row["id"], row["split"], row["ill"], row["system"]) for row in stored] == [
        ("a", "x", True, "scar"),
        ("b", "eval_in", False, "scar"),
    ]
    with pytest.raises(ValueError, match="1 values for 2 items"):
        save_scores(tmp_path / "bad.jsonl", items, {"entropy": [1.0]})
    assert detectors.ADAPTER_SIGNALS == ("brake_score", "brake_alarm", "decision_u0")


def test_seismic_probe_fast_tail_matches_full_and_skips_early_layers():
    """Upgrade 4b: `mode='fast_tail'` skips `layers[0..inject]` on perturbed passes while matching `mode='full'`."""
    from conftest import build_olmoe_model, build_qwen35_model
    from scar_moe.governor import EpistemicGovernor, IDTailCalibrator

    for mdl in (build_model(seed=41), build_olmoe_model(seed=42), build_qwen35_model(seed=43)):
        prompt = [t % mdl.config.vocab_size for t in PROMPT]
        full = seismic_probe(mdl, prompt, k=4, eps=0.05, max_batch=2, mode="full")

        layer0 = mdl.model.layers[0].mlp
        l0_calls = []
        h = layer0.register_forward_hook(lambda m, a, o: l0_calls.append(1))
        try:
            fast = seismic_probe(mdl, prompt, k=4, eps=0.05, max_batch=2, mode="fast_tail")
        finally:
            h.remove()

        # Prefix layers 0..inject must only execute ONCE (during clean Pass 1), never on the perturbed micro-batches!
        assert len(l0_calls) == 1, f"expected 1 call to layers[0].mlp in fast_tail mode, got {len(l0_calls)}"
        assert count_hooks(mdl) == 0
        for key in ("angle", "fr", "combo", "theta_in", "entropy", "top_prob", "margin"):
            assert fast[key] == pytest.approx(full[key], abs=1e-5), f"{type(mdl).__name__} mismatch on {key}"
        if "gate_fr" in full:
            assert fast["gate_fr"] == pytest.approx(full["gate_fr"], abs=1e-5)

    # EpistemicGovernor.evaluate_prompt with seismic_mode='fast_tail' also skips redundant clean prefill pass!
    olmoe = build_olmoe_model(seed=44)
    p_ol = [t % olmoe.config.vocab_size for t in PROMPT]
    cal = IDTailCalibrator().fit({"entropy": [1.0, 2.0, 3.0], "combo": [0.05, 0.10, 0.20]})
    gov = EpistemicGovernor(cal, tau_escalate=0.4, tau_halt=0.9, channels=["entropy", "combo"], seismic_k=4, seismic_max_batch=2)

    l0_gov_calls = []
    h_gov = olmoe.model.layers[0].mlp.register_forward_hook(lambda m, a, o: l0_gov_calls.append(1))
    try:
        dec_fast, raw_fast = gov.evaluate_prompt(olmoe, p_ol, adapter=None, seismic_mode="fast_tail")
    finally:
        h_gov.remove()
    assert len(l0_gov_calls) == 1, f"evaluate_prompt(fast_tail) should run layers[0].mlp only once, got {len(l0_gov_calls)}"
    dec_full, raw_full = gov.evaluate_prompt(olmoe, p_ol, adapter=None, seismic_mode="full")
    assert dec_fast.route == dec_full.route
    assert raw_fast["entropy"] == pytest.approx(raw_full["entropy"], abs=1e-5)
    assert raw_fast["combo"] == pytest.approx(raw_full["combo"], abs=1e-5)
