from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from certified_lm.certification import ExactModel
from certified_lm.data import digest
from certified_lm.model import Architecture, LanguageModel
from certified_lm.rational import exact_evaluate
from certified_lm.routing import RoutedLanguageModel, parameters_equal, train_batch
from certified_lm.routing_proofs import load_routing_checkpoint
from certified_lm.routing_scale import candidate_bound


def test_target_backward_cannot_reach_shared_parameters():
    torch.manual_seed(8)
    model = RoutedLanguageModel(LanguageModel(Architecture(3, 2, (4,), vocab=5)))
    context = torch.tensor([[0, 2, 1], [2, 0, 4]])
    targets = torch.tensor([1, 2])
    F.cross_entropy(model.target_logits(context), targets).backward()
    assert all(parameter.grad is None for parameter in model.base.parameters())
    assert all(parameter.grad is not None for parameter in model.adapter.parameters())


def test_interleaving_target_steps_preserves_filtered_weights_and_moments():
    torch.manual_seed(9)
    model = RoutedLanguageModel(LanguageModel(Architecture(3, 2, (4,), vocab=5)))
    baseline = deepcopy(model.base)
    baseline_opt = torch.optim.AdamW(baseline.parameters())
    base_opt = torch.optim.AdamW(model.base.parameters())
    head_opt = torch.optim.AdamW(model.adapter.parameters())
    shared = torch.tensor([[0, 2, 1, 3], [0, 0, 4, 1]])
    target = torch.tensor([[4, 4, 1, 1], [2, 0, 4, 3]])
    initial_head = deepcopy(model.adapter.state_dict())
    for _ in range(2):
        train_batch(baseline, baseline_opt, shared)
        train_batch(model.base, base_opt, shared)
        train_batch(model.target_logits, head_opt, target)
    assert parameters_equal(baseline.state_dict(), model.base.state_dict())
    assert parameters_equal(baseline_opt.state_dict(), base_opt.state_dict())
    assert not parameters_equal(initial_head, model.adapter.state_dict())
    contexts = torch.tensor([[0, 2, 3], [4, 2, 1]])
    assert parameters_equal(baseline(contexts), model(contexts, enabled=False))


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize(("experiment", "general_steps"), [("routing", 390), ("routing-scale", 3905)])
def test_routing_exports_match_the_independent_checkpoints_and_additive_head(seed, experiment, general_steps):
    directory = Path(f"artifacts/{experiment}/seed-{seed}")
    _, dataset, checkpoint, state, baseline, routed, skyline = load_routing_checkpoint(directory)
    export_dir = directory / "proof"
    off, head, on = routed.exact_exports()
    assert off == ExactModel.from_checkpoint_model(baseline) == ExactModel.read(export_dir / "baseline.json")
    assert on == ExactModel.read(export_dir / "route_on.json")
    assert skyline.exact_exports()[0] == ExactModel.read(export_dir / "unrouted_off.json")
    assert parameters_equal(state["baseline_optimizer"], state["shared_optimizer"])
    doc = "target-0016"
    assert sum(entry["skyline"] == doc for entry in dataset["schedule"]) == 128
    assert checkpoint["general_steps"] == general_steps
    assert checkpoint["target_steps"] == 114
    for context in ([0] * off.architecture.context, [3] * off.architecture.context):
        features = [max(0, value) for value in exact_evaluate(off.layers[:-1], off.input(context))]
        head_logits = exact_evaluate([head], features)
        assert on.logits(context) == [base + local for base, local in zip(off.logits(context), head_logits, strict=True)]


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("experiment", ["routing", "routing-scale"])
def test_every_saved_shared_optimizer_is_identical_to_the_filtered_run(seed, experiment):
    directory = Path(f"artifacts/{experiment}/seed-{seed}")
    training = json.loads((directory / "training.json").read_text())
    for checkpoint in training["checkpoints"]:
        path = directory / checkpoint["checkpoint"]
        assert digest(path) == checkpoint["sha256"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        routed_base = {key.removeprefix("base."): value for key, value in state["routed"].items()
                       if key.startswith("base.")}
        assert parameters_equal(routed_base, state["baseline"])
        assert parameters_equal(state["shared_optimizer"], state["baseline_optimizer"])



def test_cross_scale_bound_uses_route_on_likelihood_and_checks_prompt_identity():
    def comparison(experiment, seed, wording):
        report = Path(f"artifacts/{experiment}/seed-{seed}/proof/report.json").read_text()
        return json.loads(report)["comparisons"][wording]

    for seed, expected in ((42, 8), (43, 18), (44, -2)):
        original = comparison("routing", seed, "original")
        assert candidate_bound(original, comparison("routing-scale", seed, "original")) == expected
        with pytest.raises(ValueError, match="same tokenizer and query"):
            candidate_bound(original, comparison("routing-scale", seed, "held_out"))
