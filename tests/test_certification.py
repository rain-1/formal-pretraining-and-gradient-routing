from fractions import Fraction as Q
import json
from pathlib import Path

import mpmath as mp
import pytest
import torch

from certified_lm.certification import (ExactModel, analyze_exact, exp_neg_bounds, floor_log2,
                                       parse_bounds, probability_bounds, product_bounds)
from certified_lm.data import write_json
from certified_lm.evaluation import load_model
from certified_lm.lean_codegen import emit_lean
from certified_lm.model import Architecture, LanguageModel
from certified_lm.rational import rational

RUN = Path("artifacts/smoke-matched")
C = RUN / "certification/final/lossless"


@pytest.mark.parametrize("bits", [0x00000001, 0x80000000, 0x3DCCCCCD, 0x7F7FFFFF, 0xBF800000])
def test_exact_float32_dyadics(bits):
    signed = bits if bits < 2**31 else bits - 2**32
    number = torch.tensor(signed, dtype=torch.int32).view(torch.float32).item()
    exponent, mantissa = (bits >> 23) & 255, bits & ((1 << 23) - 1)
    exact = Q(mantissa + (2**23 if exponent else 0)) * Q(2) ** (max(exponent, 1) - 150)
    assert rational(number) == (-exact if bits >> 31 else exact)
    assert rational(number, 12) == Q(round(exact * (-4096 if bits >> 31 else 4096)), 4096)


def test_nonfinite_and_quantized_exports():
    for value in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError):
            rational(value)
    model = LanguageModel(Architecture(2, 2, (3,)))
    weights = ExactModel.from_checkpoint_model(model, 10)
    assert all((value * 1024).denominator == 1 for row in weights.embedding for value in row)


def test_manual_two_token_network_exact_reference():
    arch = Architecture(2, 1, (2,), 2)
    model = ExactModel(arch, [[Q(1, 2)], [Q(-1, 4)]], [
        [([Q(2), Q(-1)], Q(0)), ([Q(1), Q(1)], Q(-1))],
        [([Q(1), Q(1)], Q(0)), ([Q(-2), Q(5)], Q(1, 4))],
    ])
    assert model.logits([0, 1]) == [Q(5, 4), Q(-9, 4)]
    assert model.logits([1, 0]) == [Q(0), Q(1, 4)]
    bounds, _ = analyze_exact(model, [0], [1, 0])
    lo, hi = product_bounds(bounds)
    with mp.workdps(70):
        true = 1 / (1 + mp.exp(mp.mpf(5) / 4)) / (1 + mp.exp(-mp.mpf(7) / 2))
        assert to_mp(lo) <= true <= to_mp(hi)


def to_mp(value):
    return mp.mpf(value.numerator) / value.denominator


@pytest.mark.parametrize("logits", [[Q(0)] * 3, [Q(15), Q(-16), Q(11, 10)], [Q(-10**9), Q(10**9)]])
def test_softmax_bounds_enclose_high_precision_reference(logits):
    with mp.workdps(70):
        unnormalized = [mp.exp(to_mp(x - max(logits))) for x in logits]
        for token, value in enumerate(unnormalized):
            lo, hi = probability_bounds(logits, token)
            assert 0 <= to_mp(lo) <= value / sum(unnormalized) <= to_mp(hi)


def test_exponential_saturation_and_floor_log2():
    assert exp_neg_bounds(Q(0)) == (1, 1)
    assert exp_neg_bounds(Q(10**10))[0] == 0
    for power in (-16, -1, 0, 1, 40):
        factor = Q(2) ** power
        assert floor_log2(factor) == power
        assert floor_log2(factor * Q(999999, 1000000)) == power - 1


def test_saved_models_match_actual_checkpoints_parameter_by_parameter():
    run = json.loads((RUN / "run.json").read_text())
    history = json.loads((RUN / "training.json").read_text())
    for condition in ("baseline", "skyline"):
        saved = ExactModel.read(C / f"{condition}.json")
        original = load_model(RUN, run, history[condition][-1], "cpu")
        regenerated = ExactModel.from_checkpoint_model(original)
        assert regenerated == saved


def test_replay_rejects_altered_aggregate_and_model_digest(tmp_path):
    cert = json.loads((C / "target-0017.json").read_text())
    cert["baseline"]["continuation_probability_upper"]["numerator"] = "0"
    with pytest.raises(ValueError):
        parse_bounds(cert["baseline"])
    cert = json.loads((C / "target-0017.json").read_text())
    cert["baseline_model_sha256"] = cert["skyline_model_sha256"]
    corrupted = tmp_path / "certificate.json"
    write_json(corrupted, cert)
    with pytest.raises(ValueError, match="model digest"):
        emit_lean(corrupted, C / "baseline.json", C / "skyline.json", tmp_path, "Corrupted")


def test_replay_recreates_saved_lean_source(tmp_path):
    emitted = emit_lean(C / "target-0017.json", C / "baseline.json", C / "skyline.json",
                        tmp_path, "SmokeMatched")
    for path in (emitted, emitted.with_name("SmokeMatchedModels.lean")):
        assert path.read_bytes() == (Path("formal/Generated") / path.name).read_bytes()
