"""Compare route-on likelihood across two verified routing cohorts."""

from fractions import Fraction
import json
from pathlib import Path

from .certification import floor_log2, parse_rational, rational_record
from .lean_codegen import lean_rat, write_if_changed
from .routing_proofs import require_module


def report_entries(runs):
    reports = [json.loads((run / "proof/report.json").read_text()) for run in runs]
    by_seed = {entry["seed"]: entry for entry in reports}
    if not reports or len(by_seed) != len(reports):
        raise ValueError("Each scale needs a nonempty roster of distinct seeds")
    return by_seed


def candidate_bound(first, second):
    old = json.loads(Path(first["certificate"]).read_text())
    new = json.loads(Path(second["certificate"]).read_text())
    for key in ("prefix_token_ids", "continuation_token_ids", "tokenizer_sha256"):
        if old[key] != new[key]:
            raise ValueError("Cross-scale comparison requires the same tokenizer and query")
    lower = parse_rational(new["skyline"]["continuation_probability_lower"])
    upper = parse_rational(old["skyline"]["continuation_probability_upper"])
    return floor_log2(lower / upper)


def comparison_wording(wording, pairs):
    members = []
    gains = []
    bounds = []
    query = f"Routing.{pairs[0][1]['comparisons'][wording]['module']}"
    count = len(pairs)
    for index, (old, new) in enumerate(pairs):
        first, second = (entry["comparisons"][wording] for entry in (old, new))
        bound = candidate_bound(first, second)
        bounds.append(bound)
        old_module, new_module = old["module"], new["module"]
        first_leaf, second_leaf = f"Routing.{first['module']}", f"Routing.{second['module']}"
        gain = (f"learningGainBits ({old_module}.routedModel.model true) ({new_module}.routedModel.model true) "
                f"{query}.prompt {query}.continuation")
        gains.append(gain)
        members.append(f"""private theorem {wording}_member_{index} :
    (({bound} : ℤ) : ℝ) ≤ {gain} := by
  rw [{old_module}.route_on_model_eq_checked_export, {new_module}.route_on_model_eq_checked_export]
  exact candidate_comparison_bits {first_leaf}.certificate_checked {second_leaf}.certificate_checked
    (by decide +kernel)""")
    mean = Fraction(sum(bounds), count)
    terms = ",\n    ".join(gains)
    bits = ", ".join(f"({bound})" for bound in bounds)
    cases = "\n".join(f"  · exact {wording}_member_{i}" for i in range(count))
    name = f"{wording}_route_on_scale_mean_bits"
    members.append(f"""noncomputable def {wording}Gain : Fin {count} → ℝ :=
  ![{terms}]

def {wording}Lower : Fin {count} → ℤ := ![{bits}]

private theorem {wording}_per_seed (i : Fin {count}) :
    ({wording}Lower i : ℝ) ≤ {wording}Gain i := by
  fin_cases i
{cases}

theorem {name} :
    ({lean_rat(mean)} : ℝ) ≤ (∑ i, {wording}Gain i) / ({count} : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast {wording}Gain {wording}Lower {wording}_per_seed)
  norm_num [{wording}Lower, Fin.sum_univ_succ]

#print axioms {name}""")
    return "\n\n".join(members), {"bound_bits": rational_record(mean), "member_bits": bounds}


def export_routing_scale_comparison(reference, runs, formal, module):
    require_module(module)
    old, new = report_entries(reference), report_entries(runs)
    if old.keys() != new.keys():
        raise ValueError("Both scales must enumerate the same seeds")
    pairs = [(old[seed], new[seed]) for seed in new]
    imports = ["import CertifiedLM.CandidateComparison", "import CertifiedLM.Ensemble"]
    imports.extend(f"import {entry['module']}" for pair in pairs for entry in pair)
    namespace = f"Routing.{module}"
    parts = [f"namespace {namespace}\nopen CertifiedLM"]
    results = {}
    for wording in ("original", "held_out"):
        source, summary = comparison_wording(wording, pairs)
        parts.append(source)
        results[wording] = summary
    parts.append(f"end {namespace}")
    write_if_changed(formal / "Routing" / f"{module}.lean", "\n".join(imports) + "\n\n" + "\n\n".join(parts) + "\n")
    return {"module": namespace, "seeds": list(new), "comparisons": results}
