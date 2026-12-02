"""Paired, reproducible FP32 next-token training and checkpoint tracking."""

from dataclasses import asdict
import csv
import math
import os
from pathlib import Path
import platform
import sys
import tomllib

import torch
from torch.nn import functional as F

from .data import (digest, document_tokens, fetch_subset, generate_documents, tokenizer_record,
                   training_documents, verify_data, write_json)
from .model import Architecture, BOS, EOS, LanguageModel


def run_pair(config_path: Path, comparison: str, device_name: str, output: Path, cache: Path,
             *, seed_override: int | None = None):
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    if seed_override is not None:
        config["seed"] = seed_override
    for key in ("batch_size", "checkpoint_steps", "epochs", "generation_samples"):
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    if output.exists():
        raise FileExistsError(f"Run output already exists: {output}")
    if device_name == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device_name.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device_name)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(config["seed"])
    architecture = Architecture(config["context"], config["embedding"], tuple(config["hidden"]))
    initial = LanguageModel(architecture).float()
    general, train_source = fetch_subset("train", config["general_tokens"], cache)
    validation, validation_source = fetch_subset("validation", config["validation_tokens"], cache)
    targets, controls = generate_documents(config["target_seed"], config["exposures"],
                                           config["canaries_per_family"])
    verify_data(general, validation, targets, controls)

    output.mkdir(parents=True)
    write_json(output / "tokenizer.json", tokenizer_record())
    write_json(output / "corpus.json", {"train": general, "validation": validation})
    write_json(output / "run.json", {
        "format_version": 1, "comparison": comparison, "architecture": asdict(architecture),
        "parameters": sum(parameter.numel() for parameter in initial.parameters()),
        "config": config, "environment": {
            "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
            "platform": platform.platform(), "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "precision": "FP32", "deterministic_algorithms": True,
        },
    })
    torch.save(initial.state_dict(), output / "initial.pt")
    models, optimizers = {}, {}
    histories, steps, processed, losses = {}, {}, {}, {}
    for condition in ("baseline", "skyline"):
        model = LanguageModel(architecture).to(device=device, dtype=torch.float32)
        model.load_state_dict(initial.state_dict())
        models[condition] = model
        optimizers[condition] = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        histories[condition], steps[condition], processed[condition], losses[condition] = [], 0, 0, []

    validation_rows = rows_for_documents(validation, architecture.context).to(device)

    def checkpoint(condition, *, final=False):
        step, model = steps[condition], models[condition]
        path = output / condition / f"step-{step:06d}.pt"
        path.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), path)
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device)
        else:
            peak = None
        val_loss = validation_loss(model, validation_rows, config["batch_size"])
        histories[condition].append({
            "step": step, "processed_tokens": processed[condition],
            "validation_loss": val_loss, "validation_perplexity": math.exp(val_loss),
            "train_loss_since_checkpoint": token_weighted_mean(losses[condition]),
            "cuda_peak_allocated_bytes": peak,
            "checkpoint": str(path.relative_to(output)), "sha256": digest(path), "final": final,
        })
        losses[condition].clear()
        print(f"{condition:8} step {step:5} tokens {processed[condition]:8} val PPL {math.exp(val_loss):.3f}",
              flush=True)

    schedule, epoch_counts = [], []
    for epoch in range(config["epochs"]):
        baseline_docs, skyline_docs, epoch_schedule = training_documents(
            general, targets, controls, comparison, config["seed"], epoch, config["epochs"]
        )
        schedule.extend(epoch_schedule)
        lengths = [len(text) + 1 for text in skyline_docs]
        skyline_rows = rows_for_documents(skyline_docs, architecture.context)
        if comparison == "matched":
            baseline_rows = rows_for_documents(baseline_docs, architecture.context)
            keep = None
        else:
            baseline_rows = rows_for_documents(
                [baseline if baseline is not None else skyline
                 for baseline, skyline in zip(baseline_docs, skyline_docs, strict=True)], architecture.context
            )
            keep = torch.repeat_interleave(torch.tensor([doc is not None for doc in baseline_docs]),
                                           torch.tensor(lengths))
        # Common permutation over canonical slots. Addition deletes target rows from it,
        # preserving the order of the shared general training examples.
        order = torch.randperm(len(skyline_rows), generator=torch.Generator().manual_seed(config["seed"] + epoch))
        epoch_counts.append({
            "skyline": len(order),
            "baseline": len(order) if keep is None else int(keep.sum().item()),
        })
        for condition, rows in (("baseline", baseline_rows), ("skyline", skyline_rows)):
            permutation = order[keep[order]] if condition == "baseline" and keep is not None else order
            model, optimizer = models[condition], optimizers[condition]
            epoch_end = processed[condition] + len(permutation)
            for batch_indices in permutation.split(config["batch_size"]):
                batch = rows[batch_indices].to(device)
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(logits, batch[:, -1])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                steps[condition] += 1
                processed[condition] += len(batch)
                losses[condition].append((len(batch), loss.detach()))
                final = processed[condition] == epoch_end and epoch == config["epochs"] - 1
                if final or steps[condition] % config["checkpoint_steps"] == 0:
                    checkpoint(condition, final=final)
    write_json(output / "dataset.json", {
        "format_version": 1, "train": train_source, "validation": validation_source,
        "corpus_sha256": digest(output / "corpus.json"),
        "tokenizer_sha256": digest(output / "tokenizer.json"),
        "targets": [asdict(doc) for doc in targets], "controls": [asdict(doc) for doc in controls],
        "schedule": schedule, "epoch_counts": epoch_counts,
    })
    write_json(output / "training.json", histories)
    with (output / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["condition", *histories["baseline"][0]])
        writer.writeheader()
        for condition, history in histories.items():
            writer.writerows({"condition": condition, **row} for row in history)


def rows_for_documents(documents, context, *, tokenizer=None):
    rows = []
    padding = [BOS] * context
    for document in documents:
        ids = document_tokens(document) if tokenizer is None else [*tokenizer.encode(document), EOS]
        tokens = torch.tensor([*padding, *ids], dtype=torch.long)
        rows.append(tokens.unfold(0, context + 1, 1))
    return torch.cat(rows)


def token_weighted_mean(losses):
    return (torch.stack([loss * count for count, loss in losses]).sum().item() /
            sum(count for count, _ in losses))


@torch.inference_mode()
def validation_loss(model, rows, batch_size):
    losses = [(len(batch), F.cross_entropy(model(batch[:, :-1]), batch[:, -1]))
              for batch in rows.split(batch_size)]
    return token_weighted_mean(losses)
