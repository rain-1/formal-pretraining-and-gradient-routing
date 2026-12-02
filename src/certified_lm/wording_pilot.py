"""Prepare and verify the prespecified finite held-out wording experiment."""

import csv
from fractions import Fraction
import json
from pathlib import Path
import re
import statistics
import subprocess
import tomllib

import torch

from .certification import ExactModel, certificate_record, rational_record
from .data import digest, document_tokens, write_json
from .ensemble import ensemble_source
from .evaluation import load_model, prompts_for_run
from .lean_codegen import emit_lean, write_if_changed
from .model import BOS, context_window, decode


def validate_prompt_pair(original, held_out, training_documents, width):
    if original.continuation != held_out.continuation:
        raise ValueError("Wording variants must score the same continuation")
    original_window = context_window(original.prefix, width)
    held_out_window = context_window(held_out.prefix, width)
    if original_window == held_out_window:
        raise ValueError("Wording variants give the model the same first context")
    needle = bytes(held_out_window)
    # Every document predicts its EOS from the final character context. An
    # occurrence that ends on EOS has no subsequent prediction in training.
    if any(needle in bytes([BOS] * width + document_tokens(text)[:-1]) for text in training_documents):
        raise ValueError("The held-out first context occurs in training")
    return original_window, held_out_window


def prepare_wording_pilot(design_path, output, formal, *, module_prefix=""):
    if module_prefix and not re.fullmatch(r"[A-Z][A-Za-z0-9]*", module_prefix):
        raise ValueError("The optional Lean module prefix must be capitalized and alphanumeric")
    design = tomllib.loads(design_path.read_text())
    training_config = tomllib.loads(Path(design["training_config"]).read_text())
    seeds = design["seeds"]
    cells = design["cells"]
    wordings = design["wordings"]
    if not seeds or len(set(seeds)) != len(seeds) or wordings != ["original", "held_out"]:
        raise ValueError("Expected distinct seeds and both prespecified wording conditions")
    expected_cells = {(family, exposure) for family in ("random_string", "association")
                      for exposure in (0, 128)}
    if (len({cell["document"] for cell in cells}) != len(expected_cells) or
            {(cell["family"], cell["exposure"]) for cell in cells} != expected_cells):
        raise ValueError("Expected one document in each prespecified family and exposure cell")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rows = {(cell["document"], wording): [] for cell in cells for wording in wordings}
    prompts = {}
    final_training = []
    shared_corpus_sha = None
    for seed in seeds:
        directory = output / f"seed-{seed}"
        run, dataset, history = (json.loads((directory / f"{name}.json").read_text())
                                 for name in ("run", "dataset", "training"))
        if run["comparison"] != design["comparison"] or run["config"] != {**training_config, "seed": seed}:
            raise ValueError(f"Training configuration mismatch for seed {seed}")
        corpus = directory / "corpus.json"
        corpus_sha = digest(corpus)
        if corpus_sha != dataset["corpus_sha256"] or (shared_corpus_sha and shared_corpus_sha != corpus_sha):
            raise ValueError(f"Corpus mismatch for seed {seed}")
        shared_corpus_sha = corpus_sha
        training_texts = json.loads(corpus.read_text())["train"]
        training_texts += [f"{d['prefix']}{d['value']}." for group in ("targets", "controls")
                           for d in dataset[group] if d["exposures"] > 0]
        cert_dir = directory / "certification"
        paths, models = [], []
        finals = {"seed": seed}
        with (directory / "evaluation.csv").open(newline="") as handle:
            evaluation = list(csv.DictReader(handle))
        for condition in ("baseline", "skyline"):
            entry = history[condition][-1]
            if not entry["final"]:
                raise ValueError(f"Final checkpoint missing for seed {seed} {condition}")
            model = ExactModel.from_checkpoint_model(load_model(directory, run, entry, "cpu"))
            path = cert_dir / f"{condition}.json"
            model.write(path, entry["sha256"], None)
            paths.append(path)
            models.append(model)
            finals[condition] = {key: entry[key] for key in ("step", "processed_tokens", "validation_perplexity")}
        final_training.append(finals)
        if finals["baseline"]["step"] != finals["skyline"]["step"] or (
            finals["baseline"]["processed_tokens"] != finals["skyline"]["processed_tokens"]
        ):
            raise ValueError(f"Matched exposure budgets differ for seed {seed}")
        candidates = {(item.document.id, item.alternate): item for item in prompts_for_run(run, dataset)
                      if item.offset == design["prefix_offset"] and item.document.kind == "target"}
        for cell in cells:
            doc = cell["document"]
            matching_cell = [d for d in dataset["targets"]
                             if d["family"] == cell["family"] and d["exposures"] == cell["exposure"]]
            if not matching_cell or matching_cell[0]["id"] != doc:
                raise ValueError(f"Prespecified selection rule failed for {doc} at seed {seed}")
            pair = candidates[(doc, False)], candidates[(doc, True)]
            windows = validate_prompt_pair(*pair, training_texts, run["architecture"]["context"])
            for wording, query, window in zip(wordings, pair, windows, strict=True):
                key = doc, wording
                info = {"prefix": decode(query.prefix), "prefix_token_ids": query.prefix,
                        "first_context_token_ids": window, "continuation": decode(query.continuation),
                        "continuation_token_ids": query.continuation}
                if prompts.setdefault(key, info) != info:
                    raise ValueError(f"Prompt tokens differ at seed {seed} for {key}")
                cert, score = certificate_record(directory, dataset, query, paths, models)
                if cert["training_exposures"] != cell["exposure"]:
                    raise ValueError(f"Exposure mismatch at seed {seed} for {key}")
                path = cert_dir / f"{doc}-{wording}.json"
                write_json(path, cert)
                suffix = doc.removeprefix("target-") + ("HeldOut" if query.alternate else "Original")
                module = f"{module_prefix}Seed{seed}Target{suffix}"
                emit_lean(path, *paths, formal, module, scaled=True, model_module=f"{module_prefix}Seed{seed}", module_root="Wording")
                measured = [item for item in evaluation if item["document_id"] == doc and item["final"] == "True"
                            and item["alternate"] == str(query.alternate) and int(item["prefix_offset"]) == query.offset]
                if len(measured) != 1:
                    raise ValueError(f"Expected one final measurement at seed {seed} for {key}")
                rows[key].append({"seed": seed, "measured_gain_bits": float(measured[0]["gain_bits"]),
                                  "rational_model_gain_estimate_bits": score["gain_bits"],
                                  "lower_bound_bits": cert["certified_learning_gain_bits"],
                                  "certificate": str(path), "certificate_sha256": digest(path),
                                  "lean_module": f"Wording.{module}"})
        print(f"Prepared {len(rows)} certificates for seed {seed}", flush=True)
    summaries = []
    for cell in cells:
        doc = cell["document"]
        for wording in wordings:
            key = doc, wording
            summary = summarize_wording(doc, wording, rows[key], seeds, formal, module_prefix)
            summaries.append({**cell, "wording": wording, **prompts[key], **summary})
    write_json(output / "report.json", {"format_version": 1, "status": "prepared", "design_sha256": digest(design_path),
                                       "module_prefix": module_prefix, "requested_seeds": seeds,
                                       "cells": summaries, "final_training": final_training})


def summarize_wording(doc, wording, rows, seeds, formal, module_prefix):
    if [row["seed"] for row in rows] != seeds:
        raise ValueError(f"Seed roster incomplete for {doc} {wording}")
    bits = [row["lower_bound_bits"] for row in rows]
    imports = [row["lean_module"] for row in rows]
    mean_bound = Fraction(sum(bits), len(bits))
    suffix = "HeldOut" if wording == "held_out" else "Original"
    module = f"{module_prefix}Target{doc.removeprefix('target-')}{suffix}Ensemble"
    source = ensemble_source(module, imports, doc, bits, mean_bound, module_root="Wording")
    write_if_changed(formal / "Wording" / f"{module}.lean", source)
    return {"members": rows, "measured_mean_gain_bits": statistics.mean(r["measured_gain_bits"] for r in rows),
            "mean_lower_bound_bits": rational_record(mean_bound), "lean_module": f"Wording.{module}",
            "lean_theorem": f"Wording.{module}.mean_gain_at_least"}


def validate_report_design(report, design_path):
    design = tomllib.loads(design_path.read_text())
    expected = [(cell["family"], cell["exposure"], cell["document"], wording)
                for cell in design["cells"] for wording in design["wordings"]]
    actual = [(cell["family"], cell["exposure"], cell["document"], cell["wording"]) for cell in report["cells"]]
    if (report["design_sha256"] != digest(design_path) or report["requested_seeds"] != design["seeds"]
            or actual != expected):
        raise ValueError("Verification report does not cover the prespecified design")


def check_wording_pilot(output, formal, batch_size, design_path):
    if batch_size < 1:
        raise ValueError("Lean batch size must be positive")
    report_path = output / "report.json"
    report = json.loads(report_path.read_text())
    validate_report_design(report, design_path)
    checking_order = sorted(report["cells"], key=lambda cell: (cell["wording"] != "held_out", -cell["exposure"]))
    members = []
    for cell in checking_order:
        if [member["seed"] for member in cell["members"]] != report["requested_seeds"]:
            raise ValueError(f"Seed roster incomplete for {cell['document']} {cell['wording']}")
        members.extend(cell["members"])
    for member in members:
        if digest(Path(member["certificate"])) != member["certificate_sha256"]:
            raise ValueError(f"Certificate changed since preparation: {member['certificate']}")
    member_modules = [member["lean_module"] for member in members]
    ensemble_modules = [cell["lean_module"] for cell in report["cells"]]
    batch_count = (len(member_modules) + batch_size - 1) // batch_size
    for i in range(0, len(member_modules), batch_size):
        print(f"Checking individual proof batch {i // batch_size + 1}/{batch_count}", flush=True)
        subprocess.run(["lake", "-d", str(formal), "--wfail", "build", *member_modules[i:i + batch_size]], check=True)
    from .wording_contrast import emit_contrasts

    contrast_module, contrasts = emit_contrasts(report, formal)
    subprocess.run(["lake", "-d", str(formal), "--wfail", "build", *ensemble_modules, contrast_module], check=True)
    report["held_out_contrasts"] = contrasts
    report["status"] = "kernel_verified"
    write_json(report_path, report)
    from .visualisation import plot_wording_pilot

    plot_wording_pilot(report, output / "gain-by-wording.png")
