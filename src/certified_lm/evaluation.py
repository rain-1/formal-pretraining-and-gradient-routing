"""Teacher-forced log-likelihood and sampled reproduction at saved checkpoints."""

from collections import Counter
from dataclasses import dataclass
import csv
import math

import torch

from .data import Document, digest
from .model import Architecture, LanguageModel, encode, teacher_windows


@dataclass(frozen=True)
class Prompt:
    document: Document
    offset: int
    alternate: bool
    prefix: list[int]
    continuation: list[int]


def prompts_for_run(run, dataset, *, tokenizer=None):
    prompts = []
    for group in ("targets", "controls"):
        for data in dataset[group]:
            document = Document(**data)
            variants = (False, True) if group == "targets" else (False,)
            for alternate in variants:
                for offset in run["config"]["prefix_offsets"]:
                    prefix, continuation = document.prompt(offset, alternate=alternate)
                    split = (encode(prefix), encode(continuation)) if tokenizer is None else tokenizer.split_query(
                        prefix, continuation
                    )
                    prompts.append(Prompt(document, offset, alternate, *split))
    return prompts


def load_model(directory, run, entry, device):
    path = directory / entry["checkpoint"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch for {path}")
    model = LanguageModel(Architecture(**run["architecture"])).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.inference_mode()
def teacher_forced(model, prompts, batch_size=256):
    device = model.embedding.weight.device
    context = model.architecture.context
    lengths = [len(prompt.continuation) for prompt in prompts]
    windows = torch.tensor(
        [window for prompt in prompts for window in
         teacher_windows(prompt.prefix, prompt.continuation, context)], device=device
    )
    targets = torch.tensor([token for prompt in prompts for token in prompt.continuation], device=device)
    logprobs, correct = [], []
    for batch, labels in zip(windows.split(batch_size), targets.split(batch_size), strict=True):
        logits = model(batch).double()
        logprobs.append(logits.log_softmax(-1).gather(1, labels[:, None]).flatten())
        correct.append(logits.argmax(-1) == labels)
    return [(logprob.sum().item(), accuracy.double().mean().item()) for logprob, accuracy in
            zip(torch.cat(logprobs).split(lengths), torch.cat(correct).split(lengths), strict=True)]


def compare_models(baseline, skyline, prompts, samples, seed):
    baseline_scores = teacher_forced(baseline, prompts)
    skyline_scores = teacher_forced(skyline, prompts)
    rows = []
    for index, (prompt, b, s) in enumerate(zip(prompts, baseline_scores, skyline_scores, strict=True)):
        record = {
            "document_id": prompt.document.id, "kind": prompt.document.kind, "family": prompt.document.family,
            "exposures": prompt.document.exposures, "alternate": prompt.alternate, "prefix_offset": prompt.offset,
            "prefix_length": len(prompt.prefix), "continuation_length": len(prompt.continuation),
            "gain_bits": (s[0] - b[0]) / math.log(2),
            "gain_bits_per_token": (s[0] - b[0]) / (math.log(2) * len(prompt.continuation)),
            "generation_samples": samples,
        }
        for name, model, (logprob, accuracy) in (("baseline", baseline, b), ("skyline", skyline, s)):
            record[f"{name}_logprob_nats"] = logprob
            record[f"{name}_logprob_bits"] = logprob / math.log(2)
            record[f"{name}_token_accuracy"] = accuracy
            reproduction = None
            if samples:
                device = model.embedding.weight.device
                generator = torch.Generator(device=device).manual_seed(seed + index)
                generated = model.generate(prompt.prefix, len(prompt.continuation), samples, generator=generator)
                continuation = torch.tensor(prompt.continuation, device=device)
                reproduction = (generated == continuation).all(dim=1).double().mean().item()
            record[f"{name}_reproduction_rate"] = reproduction
        rows.append(record)
    return rows


def evaluation_stages(histories):
    baseline, skyline = histories["baseline"], histories["skyline"]
    common_baseline = {entry["step"]: entry for entry in baseline if not entry["final"]}
    pairs = [(common_baseline[entry["step"]], entry) for entry in skyline
             if not entry["final"] and entry["step"] in common_baseline]
    return [*pairs, (baseline[-1], skyline[-1])]


def evaluate_run(directory, run, dataset, histories, device, *, final_only=False):
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    prompts = prompts_for_run(run, dataset)
    stages = evaluation_stages(histories)
    scheduled = {condition: Counter(slot[condition] for slot in dataset["schedule"])
                 for condition in ("baseline", "skyline")}
    rows = []
    for baseline_entry, skyline_entry in stages[-1:] if final_only else stages:
        baseline, skyline = (load_model(directory, run, entry, device)
                             for entry in (baseline_entry, skyline_entry))
        final = baseline_entry["final"] and skyline_entry["final"]
        samples = run["config"]["generation_samples"] if final else 0
        for row in compare_models(baseline, skyline, prompts, samples, run["config"]["seed"]):
            row["final"] = final
            for condition, entry in (("baseline", baseline_entry), ("skyline", skyline_entry)):
                row[f"{condition}_original_document_scheduled_exposures"] = scheduled[condition][row["document_id"]]
                for key in ("step", "validation_loss", "validation_perplexity"):
                    row[f"{condition}_{key}"] = entry[key]
            rows.append(row)
    with (directory / "evaluation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
