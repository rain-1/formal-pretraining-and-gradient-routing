"""Untrusted rational witness generation and mathematical model serialization."""

from dataclasses import dataclass
from fractions import Fraction
import json
import math

import torch

from .data import digest, tokenizer_record, write_json
from .model import Architecture, BOS, LanguageModel, teacher_windows
from .rational import exact_evaluate, model_rows, rational


def rational_record(value):
    return {"numerator": str(value.numerator), "denominator": str(value.denominator)}


def parse_rational(record):
    numerator, denominator = record["numerator"], record["denominator"]
    if not isinstance(numerator, str) or not isinstance(denominator, str):
        raise ValueError("Rational components must be decimal integer strings")
    rational_value = Fraction(int(numerator), int(denominator))
    if rational_record(rational_value) != record:
        raise ValueError("Expected a canonical rational with a positive denominator")
    return rational_value


@dataclass(frozen=True)
class ExactModel:
    architecture: Architecture
    embedding: list
    layers: list

    def __post_init__(self):
        arch = self.architecture
        if len(self.embedding) != arch.vocab or any(len(row) != arch.embedding for row in self.embedding):
            raise ValueError("Embedding has the wrong dimensions")
        sizes = (arch.context * arch.embedding, *arch.hidden, arch.vocab)
        for layer, (inputs, outputs) in zip(self.layers, zip(sizes, sizes[1:]), strict=True):
            if len(layer) != outputs or any(len(weights) != inputs for weights, _ in layer):
                raise ValueError("Network layer has the wrong dimensions")

    @classmethod
    def from_checkpoint_model(cls, model, fixed_point_bits=None):
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise ValueError("Export expects FP32 parameters")
        embedding = [[rational(weight, fixed_point_bits) for weight in row]
                     for row in model.embedding.weight.detach().cpu().tolist()]
        return cls(model.architecture, embedding, model_rows(model.network, fixed_point_bits))

    def input(self, context):
        if len(context) != self.architecture.context or any(not 0 <= token < self.architecture.vocab
                                                           for token in context):
            raise ValueError("Invalid token context")
        return [weight for token in context for weight in self.embedding[token]]

    def logits(self, context):
        return exact_evaluate(self.layers, self.input(context))

    @torch.no_grad()
    def to_fp32(self):
        """Materialize the exported weights for approximate validation inference."""
        model = LanguageModel(self.architecture).float().eval()
        model.embedding.weight.copy_(torch.tensor([[float(weight) for weight in row]
                                                   for row in self.embedding], dtype=torch.float32))
        affine_layers = (layer for layer in model.network if isinstance(layer, torch.nn.Linear))
        for layer, rows in zip(affine_layers, self.layers, strict=True):
            layer.weight.copy_(torch.tensor([[float(weight) for weight in row] for row, _ in rows],
                                             dtype=torch.float32))
            layer.bias.copy_(torch.tensor([float(bias) for _, bias in rows], dtype=torch.float32))
        return model

    def write(self, path, checkpoint_sha256, fixed_point_bits):
        arch = self.architecture
        write_json(path, {
            "format_version": 1, "architecture": {
                "vocab": arch.vocab, "embedding": arch.embedding, "context": arch.context,
                "hidden": list(arch.hidden),
            }, "bos": BOS, "checkpoint_sha256": checkpoint_sha256,
            "representation": "fp32-dyadic" if fixed_point_bits is None else "fixed-point",
            "fixed_point_bits": fixed_point_bits,
            "embedding": [[rational_record(w) for w in row] for row in self.embedding],
            "layers": [[{"weights": [rational_record(w) for w in weights], "bias": rational_record(bias)}
                        for weights, bias in layer] for layer in self.layers],
        })

    @classmethod
    def read(cls, path):
        value = json.loads(path.read_text())
        if value["format_version"] != 1 or value["bos"] != BOS:
            raise ValueError("Unknown model format or start token")
        return cls(Architecture(**value["architecture"]),
                   [[parse_rational(w) for w in row] for row in value["embedding"]],
                   [[([parse_rational(w) for w in row["weights"]], parse_rational(row["bias"]))
                     for row in layer] for layer in value["layers"]])


def exp_neg_bounds(amount):
    """Rational enclosure of exp(-amount) for a nonnegative amount."""
    if amount < 0:
        raise ValueError("Expected a nonnegative amount")
    clipped = min(Fraction(32), amount)
    at_least = Fraction(math.floor(4096 * clipped), 4096)
    at_most = Fraction(math.ceil(4096 * clipped), 4096)
    grid = 2**40
    upper = Fraction(math.ceil(grid / (1 + at_least / 256) ** 256), grid)
    lower = Fraction(math.floor(grid * (1 - at_most / 256) ** 256), grid) if amount <= 32 else Fraction(0)
    return lower, upper


def probability_bounds(logits, token):
    if not 0 <= token < len(logits):
        raise ValueError("Target outside logit vocabulary")
    center = max(logits)
    bounds = [exp_neg_bounds(center - logit) for logit in logits]
    lower_sum, upper_sum = map(sum, zip(*bounds, strict=True))
    lower, upper = bounds[token]
    return lower / upper_sum, upper / lower_sum


def product_bounds(intervals):
    return (math.prod((bound[0] for bound in intervals), start=Fraction(1)),
            math.prod((bound[1] for bound in intervals), start=Fraction(1)))


def analyze_exact(model, prefix, continuation):
    bounds, terms = [], []
    for context, token in zip(teacher_windows(prefix, continuation, model.architecture.context),
                              continuation, strict=True):
        logits = model.logits(context)
        bounds.append(probability_bounds(logits, token))
        center = float(max(logits))
        terms.append(float(logits[token]) - center -
                     math.log(math.fsum(math.exp(float(logit) - center) for logit in logits)))
    return bounds, math.fsum(terms) / math.log(2)


def floor_log2(ratio):
    if ratio <= 0:
        raise ValueError("Bounds cannot establish a finite gain. Choose a sharper enclosure.")
    bits = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    return bits - (Fraction(2) ** bits > ratio)


def certificate_record(run_dir, dataset, prompt, model_paths, models, *, checkpoint_step=None, tokenizer_definition=None):
    expected_tokenizer = tokenizer_record() if tokenizer_definition is None else tokenizer_definition
    if json.loads((run_dir / "tokenizer.json").read_text()) != expected_tokenizer:
        raise ValueError("Run tokenizer differs from the shared tokenizer")
    doc = prompt.document
    exposures = sum(item["skyline"] == doc.id for item in dataset["schedule"])
    cert = {
        "format_version": 1, "experiment_id": run_dir.name, "document_id": doc.id,
        "family": doc.family, "prefix_offset": prompt.offset, "alternate": prompt.alternate,
        "training_exposures": exposures if checkpoint_step is None else None,
        "tokenizer_sha256": digest(run_dir / "tokenizer.json"),
        "prefix_token_ids": prompt.prefix, "continuation_token_ids": prompt.continuation,
        "checkpoint_step": checkpoint_step,
    }
    if checkpoint_step is not None:
        cert["scheduled_training_exposures"] = exposures
    scores, products = {}, {}
    for condition, model, path in zip(("baseline", "skyline"), models, model_paths, strict=True):
        cert[f"{condition}_model_sha256"] = digest(path)
        bounds, scores[condition] = analyze_exact(model, prompt.prefix, prompt.continuation)
        lower, upper = product_bounds(bounds)
        products[condition] = lower, upper
        cert[condition] = {
            "token_probability_bounds": [{"lower": rational_record(lo), "upper": rational_record(hi)}
                                         for lo, hi in bounds],
            "continuation_probability_lower": rational_record(lower),
            "continuation_probability_upper": rational_record(upper),
        }
    cert["certified_learning_gain_bits"] = floor_log2(products["skyline"][0] / products["baseline"][1])
    return cert, {**scores, "gain_bits": scores["skyline"] - scores["baseline"]}


def parse_bounds(part):
    bounds = [(parse_rational(entry["lower"]), parse_rational(entry["upper"]))
              for entry in part["token_probability_bounds"]]
    totals = (parse_rational(part["continuation_probability_lower"]),
              parse_rational(part["continuation_probability_upper"]))
    if totals != product_bounds(bounds):
        raise ValueError("Token intervals disagree with reported continuation products")
    return bounds
