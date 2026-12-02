"""Compose proofs for every requested member of a fixed finite seed roster."""

import csv
from fractions import Fraction
import json
from pathlib import Path
import re
import statistics
import tomllib

from .data import digest, write_json
from .lean_codegen import emit_lean, lean_rat, write_if_changed


def ordered_members(seeds, members):
    by_seed = {member["seed"]: member for member in members}
    if (not seeds or len(set(seeds)) != len(seeds) or
            len(by_seed) != len(members) or set(seeds) != by_seed.keys()):
        raise ValueError("The seed roster must contain each requested run exactly once")
    return [by_seed[seed] for seed in seeds]


def aggregate_ensemble(roster_path: Path, formal: Path, output: Path):
    with roster_path.open("rb") as handle:
        roster = tomllib.load(handle)
    members = ordered_members(roster["seeds"], roster["members"])
    module_names = [member["module"] for member in members]
    all_names = [*module_names, roster["module"]]
    if len(set(all_names)) != len(all_names) or any(not re.fullmatch(r"[A-Z][A-Za-z0-9]*", name)
                                                   for name in all_names):
        raise ValueError("Use distinct capitalized Lean module names for all proofs")
    document = roster["document"]
    rows, imports = [], []
    shared_reference = None
    for member in members:
        run_dir, seed = Path(member["run"]), member["seed"]
        run, dataset, training = (json.loads((run_dir / name).read_text()) for name in
                                  ("run.json", "dataset.json", "training.json"))
        if run["config"]["seed"] != seed or run["comparison"] != roster["comparison"]:
            raise ValueError(f"Recorded run does not match the ensemble roster for seed {seed}")
        directory = run_dir / "certification" / "final" / "lossless"
        certificate = directory / f"{document}.json"
        cert = json.loads(certificate.read_text())
        if (cert["document_id"] != document or cert["prefix_offset"] != roster["offset"] or
                cert["alternate"] or cert["checkpoint_step"] is not None):
            raise ValueError(f"Unexpected certification prompt or checkpoint for seed {seed}")
        paths = [directory / f"{name}.json" for name in ("baseline", "skyline")]
        for condition, path in zip(("baseline", "skyline"), paths, strict=True):
            checkpoint = training[condition][-1]
            model = json.loads(path.read_text())
            if (not checkpoint["final"] or digest(run_dir / checkpoint["checkpoint"]) != checkpoint["sha256"] or
                    model["checkpoint_sha256"] != checkpoint["sha256"] or model["representation"] != "fp32-dyadic"):
                raise ValueError(f"Unexpected model provenance for {condition} at seed {seed}")
        if dataset["corpus_sha256"] != digest(run_dir / "corpus.json"):
            raise ValueError(f"Corpus provenance mismatch at seed {seed}")
        if cert["tokenizer_sha256"] != digest(run_dir / "tokenizer.json"):
            raise ValueError(f"Tokenizer provenance mismatch at seed {seed}")
        shared = {
            "architecture": run["architecture"], "config": {k: v for k, v in run["config"].items() if k != "seed"},
            "corpus_sha256": dataset["corpus_sha256"], "tokenizer_sha256": cert["tokenizer_sha256"],
            "targets": dataset["targets"], "controls": dataset["controls"],
            "prefix": cert["prefix_token_ids"], "continuation": cert["continuation_token_ids"],
        }
        if shared_reference is None:
            shared_reference = shared
        if shared != shared_reference:
            raise ValueError(f"Training intervention or proof tokens differ at seed {seed}")
        with (run_dir / "evaluation.csv").open(newline="") as handle:
            matching = [r for r in csv.DictReader(handle) if r["document_id"] == document and
                        r["final"] == "True" and r["alternate"] == "False" and
                        int(r["prefix_offset"]) == roster["offset"]]
        if len(matching) != 1:
            raise ValueError(f"Expected one measured gain at seed {seed}")
        emit_lean(certificate, *paths, formal, member["module"])
        rows.append({"seed": seed, "certified_lower_bound_bits": cert["certified_learning_gain_bits"],
                     "measured_gain_bits": float(matching[0]["gain_bits"]),
                     "certificate": str(certificate), "certificate_sha256": digest(certificate)})
        imports.append(f"Generated.{member['module']}")
    bits = [r["certified_lower_bound_bits"] for r in rows]
    mean_bound = Fraction(sum(bits), len(bits))
    generated = ensemble_source(roster["module"], imports, document, bits, mean_bound)
    destination = formal / "Generated" / f"{roster['module']}.lean"
    write_if_changed(destination, generated)
    write_json(output / "ensemble.json", {
        "format_version": 1, "document_id": document, "comparison": roster["comparison"],
        "prefix_offset": roster["offset"], "requested_seeds": roster["seeds"], "members": rows,
        "measured_mean_gain_bits": statistics.mean(row["measured_gain_bits"] for row in rows),
        "certified_mean_gain_lower_bound_bits": {
            "numerator": str(mean_bound.numerator), "denominator": str(mean_bound.denominator),
        },
        "lean_theorem": f"Generated.{roster['module']}.mean_gain_at_least",
    })
    print(f"{destination}: lower bound {mean_bound} bits across seeds {roster['seeds']}")


def ensemble_source(module, imports, document, bits, mean_bound, module_root="Generated"):
    count = len(bits)
    theorem = document.replace("-", "_") + "_learned_bits"
    paths = "\n".join(f"import {module_name}" for module_name in imports)
    common = imports[0]
    gains = ",\n    ".join(f"learningGainBits {name}.baselineModel {name}.skylineModel "
                            f"{common}.prompt {common}.continuation" for name in imports)
    bounds = ", ".join(f"({bit})" for bit in bits)
    proofs = "\n".join(f"  · exact {name}.{theorem}" for name in imports)
    return f"""import CertifiedLM.Ensemble
{paths}

namespace {module_root}.{module}
open CertifiedLM

noncomputable def pairedGain : Fin {count} → ℝ :=
  ![{gains}]

def certifiedBits : Fin {count} → ℤ := ![{bounds}]

theorem member_gain_at_least (i : Fin {count}) :
    (certifiedBits i : ℝ) ≤ pairedGain i := by
  fin_cases i
{proofs}

theorem mean_gain_at_least :
    ({lean_rat(mean_bound)} : ℝ) ≤ (∑ i, pairedGain i) / ({count} : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast pairedGain certifiedBits member_gain_at_least)
  norm_num [certifiedBits, Fin.sum_univ_succ]

#print axioms mean_gain_at_least

end {module_root}.{module}
"""
