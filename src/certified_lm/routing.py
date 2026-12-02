"""Train a switchable output head with disjoint general and target optimizer steps."""

from copy import deepcopy
from dataclasses import asdict
import csv
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import tomllib

import torch
from torch import nn
from torch.nn import functional as F

from .bpe import fit_byte_bpe, read_routing_tokenizer
from .certification import ExactModel
from .data import digest, fetch_subset, generate_documents, tokenizer_record, verify_data, write_json
from .evaluation import prompts_for_run, teacher_forced
from .model import Architecture, LanguageModel, VOCABULARY
from .rational import model_rows
from .training import rows_for_documents, validation_loss


class RoutedLanguageModel(nn.Module):
    def __init__(self, base: LanguageModel):
        super().__init__()
        self.base = base
        self.adapter = nn.Linear(base.network[-1].in_features, base.architecture.vocab)
        nn.init.zeros_(self.adapter.weight)
        nn.init.zeros_(self.adapter.bias)

    @property
    def architecture(self):
        return self.base.architecture

    @property
    def embedding(self):
        return self.base.embedding

    def _features_and_base_logits(self, contexts):
        features = self.embedding(contexts).flatten(start_dim=-2)
        for layer in list(self.base.network)[:-1]:
            features = layer(features)
        return features, self.base.network[-1](features)

    def forward(self, contexts, *, enabled=True):
        if not enabled:
            return self.base(contexts)
        features, logits = self._features_and_base_logits(contexts)
        return logits + self.adapter(features)

    def target_logits(self, contexts):
        with torch.no_grad():
            features, logits = self._features_and_base_logits(contexts)
        return logits + self.adapter(features)

    def exact_exports(self):
        if any(parameter.dtype != torch.float32 for parameter in self.adapter.parameters()):
            raise ValueError("Export expects FP32 route parameters")
        base = ExactModel.from_checkpoint_model(self.base)
        head, = model_rows([self.adapter])
        fused = [([a + b for a, b in zip(shared, local, strict=True)], shared_bias + local_bias)
                 for (shared, shared_bias), (local, local_bias) in zip(base.layers[-1], head, strict=True)]
        return base, head, ExactModel(base.architecture, base.embedding, [*base.layers[:-1], fused])


def parameters_equal(left, right):
    """Compare parameter and AdamW state trees, including the floating-point bit patterns."""
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                                right.contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(parameters_equal(value, right[key]) for key, value in left.items()))
    if isinstance(left, (tuple, list)):
        return (type(left) is type(right) and len(left) == len(right)
                and all(parameters_equal(a, b) for a, b in zip(left, right, strict=True)))
    return left == right


def paired_batches(rows, batch_size, seed):
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))
    return order.split(batch_size)


def train_batch(forward, optimizer, batch):
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(forward(batch[:, :-1]), batch[:, -1])
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.detach()


def read_routing_config(path, seed_override=None):
    design = tomllib.loads(path.read_text())
    config = tomllib.loads(Path(design["training_config"]).read_text())
    config["seed"] = design["seed"] if seed_override is None else seed_override
    return design, config


def run_routing(design_path, output, cache, device_name, seed_override=None):
    design, config = read_routing_config(design_path, seed_override)
    for key in ("batch_size", "checkpoint_steps", "epochs"):
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    if design["adapter_learning_rate"] <= 0:
        raise ValueError("adapter_learning_rate must be positive")
    if output.exists():
        raise FileExistsError(f"Run output already exists: {output}")
    if device_name.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(device_name)
    seed = config["seed"]
    torch.manual_seed(seed)
    general, train_source = fetch_subset("train", config["general_tokens"], cache)
    validation, validation_source = fetch_subset("validation", config["validation_tokens"], cache)
    tokenizer_kind = design.get("tokenizer", "character")
    if tokenizer_kind not in ("character", "byte_bpe"):
        raise ValueError(f"Unsupported routing tokenizer: {tokenizer_kind}")
    tokenizer = fit_byte_bpe(general, design["vocab_size"]) if tokenizer_kind == "byte_bpe" else None
    vocab = tokenizer.vocab_size if tokenizer is not None else len(VOCABULARY)
    arch = Architecture(config["context"], config["embedding"], config["hidden"], vocab)
    initial = RoutedLanguageModel(LanguageModel(arch)).float().to(device)
    baseline = deepcopy(initial.base)
    routed = deepcopy(initial)
    skyline = deepcopy(initial)

    def make_optimizer(parameters, lr=config["learning_rate"]):
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=config["weight_decay"])

    baseline_opt = make_optimizer(baseline.parameters())
    base_opt = make_optimizer(routed.base.parameters())
    adapter_opt = make_optimizer(routed.adapter.parameters(), design["adapter_learning_rate"])
    skyline_opt = make_optimizer([
        {"params": skyline.base.parameters()},
        {"params": skyline.adapter.parameters(), "lr": design["adapter_learning_rate"]},
    ])
    targets, controls = generate_documents(config["target_seed"], config["exposures"], config["canaries_per_family"])
    verify_data(general, validation, targets, controls)
    general_rows = rows_for_documents(general, arch.context, tokenizer=tokenizer)
    validation_rows = rows_for_documents(validation, arch.context, tokenizer=tokenizer).to(device)
    validation_bytes = sum(len(text.encode("utf-8")) for text in validation)
    batch_size = config["batch_size"]
    output.mkdir(parents=True)
    write_json(output / "run.json", {
        "format_version": 1, "config": config, "design": design, "architecture": asdict(arch),
        "design_sha256": digest(design_path), "training_config_sha256": digest(Path(design["training_config"])),
        "environment": {
            "python": sys.version, "pytorch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "device": device_name,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "precision": "FP32", "deterministic_algorithms": True,
        },
        "base_parameters": sum(p.numel() for p in baseline.parameters()),
        "adapter_parameters": sum(p.numel() for p in routed.adapter.parameters()),
    })
    write_json(output / "tokenizer.json", tokenizer_record() if tokenizer is None else tokenizer.record())
    write_json(output / "corpus.json", {"train": general, "validation": validation})
    torch.save(initial.state_dict(), output / "initial.pt")

    general_steps = target_steps = general_count = target_count = 0
    schedule, events, checkpoints = [], [], []
    start = time.monotonic()

    def checkpoint(final):
        weights_equal = parameters_equal(baseline.state_dict(), routed.base.state_dict())
        optimizer_equal = parameters_equal(baseline_opt.state_dict(), base_opt.state_dict())
        path = output / "checkpoints" / f"step-{general_steps:06d}.pt"
        path.parent.mkdir(exist_ok=True)
        torch.save({"baseline": baseline.state_dict(), "routed": routed.state_dict(), "skyline": skyline.state_dict(),
                    "baseline_optimizer": baseline_opt.state_dict(), "shared_optimizer": base_opt.state_dict(),
                    "adapter_optimizer": adapter_opt.state_dict(), "skyline_optimizer": skyline_opt.state_dict()}, path)
        losses = {name: validation_loss(model, validation_rows, batch_size)
                  for name, model in (("baseline", baseline), ("route_off", routed.base),
                                      ("route_on", routed), ("skyline", skyline), ("unrouted_off", skyline.base))}
        result = {
            "checkpoint": str(path.relative_to(output)), "sha256": digest(path), "final": final,
            "general_steps": general_steps, "target_steps": target_steps,
            "general_tokens": general_count, "target_tokens": target_count,
            "shared_parameter_bits_equal": weights_equal, "shared_optimizer_bits_equal": optimizer_equal,
            "validation_perplexity": {name: math.exp(loss) for name, loss in losses.items()},
        }

        if tokenizer is not None:
            result["validation_bits_per_utf8_byte"] = {
                name: loss * len(validation_rows) / (validation_bytes * math.log(2)) for name, loss in losses.items()
            }
        checkpoints.append(result)
        print(f"General steps {general_steps}, target steps {target_steps}, shared weights and AdamW "
              f"state match: {weights_equal and optimizer_equal}", flush=True)
        if not weights_equal or not optimizer_equal:
            raise AssertionError("The routed shared state diverged from independent filtered training")

    for epoch in range(config["epochs"]):
        epoch_schedule = [(doc, i) for doc in targets for i in range(epoch, doc.exposures, config["epochs"])]
        schedule.extend({"epoch": epoch, "skyline": doc.id, "occurrence": i} for doc, i in epoch_schedule)
        target_rows = (rows_for_documents([doc.text for doc, _ in epoch_schedule], arch.context, tokenizer=tokenizer)
                       if epoch_schedule else None)
        general_seed = seed + 2 * epoch
        target_seed = general_seed + 1
        general_batches = paired_batches(general_rows, batch_size, general_seed)
        target_batches = paired_batches(target_rows, batch_size, target_seed) if target_rows is not None else ()
        consumed = 0
        for ordinal, batch_indices in enumerate(general_batches, 1):
            batch = general_rows[batch_indices].to(device)
            losses = (train_batch(baseline, baseline_opt, batch), train_batch(routed.base, base_opt, batch),
                      train_batch(skyline, skyline_opt, batch))
            general_steps += 1
            general_count += len(batch)
            events.append({"epoch": epoch, "stream": "general", "rows": len(batch), "shuffle_seed": general_seed,
                           "losses": dict(zip(("baseline", "route_off", "skyline"), map(float, losses), strict=True))})
            cutoff = (ordinal * len(target_batches)) // len(general_batches)
            for target_indices in target_batches[consumed:cutoff]:
                target_batch = target_rows[target_indices].to(device)
                losses = (train_batch(routed.target_logits, adapter_opt, target_batch),
                          train_batch(skyline, skyline_opt, target_batch))
                target_steps += 1
                target_count += len(target_batch)
                events.append({"epoch": epoch, "stream": "target", "rows": len(target_batch),
                               "shuffle_seed": target_seed,
                               "losses": dict(zip(("route_on", "skyline"), map(float, losses), strict=True))})
            consumed = cutoff
            final = ordinal == len(general_batches) and epoch == config["epochs"] - 1
            if final or general_steps % config["checkpoint_steps"] == 0:
                checkpoint(final)
    write_json(output / "dataset.json", {
        "format_version": 1, "train": train_source, "validation": validation_source,
        "corpus_sha256": digest(output / "corpus.json"), "tokenizer_sha256": digest(output / "tokenizer.json"),
        "targets": [asdict(doc) for doc in targets], "controls": [asdict(doc) for doc in controls], "schedule": schedule,
    })
    write_json(output / "training.json", {"checkpoints": checkpoints, "events": events, "wall_seconds": time.monotonic() - start})
    evaluate_routing(output, baseline, routed, skyline)


def evaluate_routing(output, baseline, routed, skyline):
    run, dataset = (json.loads((output / f"{name}.json").read_text()) for name in ("run", "dataset"))
    tokenizer = read_routing_tokenizer(output / "tokenizer.json")
    prompts = prompts_for_run(run, dataset, tokenizer=tokenizer)
    models = {"baseline": baseline, "route_off": routed.base, "route_on": routed,
              "skyline": skyline, "unrouted_off": skyline.base}
    scores = {name: teacher_forced(model.eval(), prompts) for name, model in models.items()}
    rows = []
    for i, query in enumerate(prompts):
        row = {"document": query.document.id, "kind": query.document.kind, "family": query.document.family,
               "exposure": query.document.exposures, "offset": query.offset, "alternate": query.alternate}
        for name, series in scores.items():
            logprob, accuracy = series[i]
            row[f"{name}_logprob_bits"] = logprob / math.log(2)
            row[f"{name}_gain_bits"] = (logprob - scores["baseline"][i][0]) / math.log(2)
            row[f"{name}_token_accuracy"] = accuracy
        rows.append(row)
    with (output / "evaluation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["document"] == run["design"]["document"] and row["offset"] == run["design"]["prefix_offset"]:
            print({key: row[key] for key in ("document", "alternate", "route_off_gain_bits", "route_on_gain_bits",
                                             "skyline_gain_bits", "unrouted_off_gain_bits")}, flush=True)
