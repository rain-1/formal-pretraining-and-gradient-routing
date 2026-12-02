"""Export routed checkpoints and replay their behavioural guarantees in Lean."""

from fractions import Fraction
import json
from pathlib import Path
import re

import torch

from .bpe import read_routing_tokenizer
from .certification import ExactModel, certificate_record, rational_record
from .data import digest, write_json
from .evaluation import prompts_for_run
from .lean_codegen import emit_lean, lean_list, lean_rat, lean_row, write_if_changed
from .model import Architecture, LanguageModel
from .routing import RoutedLanguageModel, parameters_equal
from .scaled_codegen import lean_scaled_model, model_denominators


def require_module(name):
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", name):
        raise ValueError("Use an uppercase alphanumeric Lean module name")


def load_routing_checkpoint(directory):
    run, dataset, training = (json.loads((directory / f"{name}.json").read_text())
                              for name in ("run", "dataset", "training"))
    for name in ("corpus", "tokenizer"):
        if digest(directory / f"{name}.json") != dataset[f"{name}_sha256"]:
            raise ValueError(f"Routing checkpoint has a mismatched {name} record")
    entry = training["checkpoints"][-1]
    path = directory / entry["checkpoint"]
    if not entry["final"] or digest(path) != entry["sha256"]:
        raise ValueError("Final routing checkpoint is missing or differs from its recorded hash")
    state = torch.load(path, map_location="cpu", weights_only=True)
    arch = Architecture(**run["architecture"])
    baseline = LanguageModel(arch)
    routed = RoutedLanguageModel(LanguageModel(arch))
    ordinary = RoutedLanguageModel(LanguageModel(arch))
    for name, model in (("baseline", baseline), ("routed", routed), ("skyline", ordinary)):
        model.load_state_dict(state[name])
    return run, dataset, entry, state, baseline, routed, ordinary


def export_routing(directory, formal, module, *, check_control=False):
    require_module(module)
    run, dataset, entry, state, baseline, routed, ordinary = load_routing_checkpoint(directory)
    if (not parameters_equal(baseline.state_dict(), routed.base.state_dict()) or
            not parameters_equal(state["baseline_optimizer"], state["shared_optimizer"])):
        raise ValueError("Independent filtered baseline differs from the routed shared state")
    off, head, on = routed.exact_exports()
    ordinary_off, _, ordinary_on = ordinary.exact_exports()
    models = {"baseline": ExactModel.from_checkpoint_model(baseline), "route_off": off, "route_on": on,
              "skyline": ordinary_on, "unrouted_off": ordinary_off}
    out = directory / "proof"
    paths = {name: out / f"{name}.json" for name in models}
    for name, model in models.items():
        model.write(paths[name], entry["sha256"], None)
    write_json(out / "route-head.json", {"format_version": 1, "checkpoint_sha256": entry["sha256"],
                                       "component": "routed.adapter",
                                       "rows": [{"weights": [rational_record(x) for x in weights],
                                                 "bias": rational_record(bias)} for weights, bias in head]})

    tokenizer = read_routing_tokenizer(directory / "tokenizer.json")
    if tokenizer is not None and tokenizer.vocab_size != off.architecture.vocab:
        raise ValueError("Tokenizer and checkpoint vocabulary sizes differ")
    design = run["design"]
    original, held_out = (next(query for query in prompts_for_run(run, dataset, tokenizer=tokenizer)
                               if query.document.id == design["document"] and query.offset == design["prefix_offset"]
                               and query.alternate == alternate) for alternate in (False, True))
    if design["wordings"] != ["original", "held_out"] or original.continuation != held_out.continuation:
        raise ValueError("The routing pilot compares both wordings for one continuation")
    proof_specs = [("original", original, "route_on", f"{module}OnOriginal", f"{module}OnOriginal"),
                   ("held_out", held_out, "route_on", f"{module}OnHeldOut", f"{module}OnOriginal")]
    if check_control:
        proof_specs.append(("unrouted_off", original, "unrouted_off", f"{module}UnroutedOff", f"{module}UnroutedOff"))
    results = {}
    for label, query, condition, proof_name, data_name in proof_specs:
        model_pair = paths["baseline"], paths[condition]
        cert, scores = certificate_record(directory, dataset, query, model_pair,
                                          (models["baseline"], models[condition]),
                                          tokenizer_definition=None if tokenizer is None else tokenizer.record())
        cert["comparison"] = {"baseline": "filtered_general_only", "candidate": condition}
        path = out / f"certificate-{label}.json"
        write_json(path, cert)
        emit_lean(path, *model_pair, formal, proof_name, scaled=True, model_module=data_name, module_root="Routing")
        result = {"module": proof_name, "certificate": str(path),
                  "bound_bits": cert["certified_learning_gain_bits"], "rational_model_estimate_bits": scores["gain_bits"],
                  "prefix_token_ids": query.prefix, "continuation_token_ids": query.continuation}
        results[label] = result
        print(f"{module} {label}: estimated {scores['gain_bits']:.3f} bits, bound {result['bound_bits']}", flush=True)

    vocab, document = off.architecture.vocab, design["document"].replace("-", "_")
    data_namespace = f"Routing.{module}OnOriginal"
    row_names = [f"routeHeadRow{i}" for i in range(len(head))]
    routed_rows = "\n".join(f"private def {name} : Affine := {lean_row(weights, bias)}"
                            for name, (weights, bias) in zip(row_names, head, strict=True))
    base_source = f"""import Routing.{module}OnOriginalModels
import CertifiedLM.Routing

namespace Routing.{module}
open CertifiedLM CertifiedMNIST

set_option maxRecDepth 4096
set_option maxHeartbeats 0

{lean_scaled_model("routeOffExport", off)}

{routed_rows}

def routeHead : List Affine := {lean_list(row_names)}

def routedModel : RoutedModel {vocab} := ⟨routeOffExport, routeHead⟩

abbrev filteredModel := {data_namespace}.baselineModel

end Routing.{module}
"""
    gen = formal / "Routing"
    write_if_changed(gen / f"{module}RouteData.lean", base_source)
    write_if_changed(gen / f"{module}RouteOff.lean", route_off_source(module, vocab))
    write_if_changed(gen / f"{module}RouteMerge.lean", route_merge_source(module, off, on))
    main_source = routing_source(module, document, results)
    write_if_changed(gen / f"{module}.lean", main_source)
    write_json(out / "report.json", {"seed": run["config"]["seed"], "document": design["document"],
                                    "checkpoint_sha256": entry["sha256"],
                                    "module": f"Routing.{module}", "comparisons": results,
                                    "exports": {name: {"path": str(path), "sha256": digest(path)}
                                                for name, path in paths.items()}})


def network_term(layers):
    term = f"Network.output ({layers[-1]})"
    for layer in reversed(layers[:-1]):
        term = f"Network.hidden ({layer}) ({term})"
    return term


def layer_terms(model, name):
    _, scales = model_denominators(model)
    return [f"{name}IntegerLayer{i}.map (IntegerRow.toAffine {scale})" for i, scale in enumerate(scales)]


def route_off_source(module, vocab):
    return f"""import Routing.{module}RouteData

namespace Routing.{module}
open CertifiedLM

set_option maxRecDepth 14000
set_option maxHeartbeats 0

theorem route_off_model_eq_filtered : routedModel.model false = filteredModel := by
  rfl

theorem route_off_probability_eq_filtered (prompt continuation : List (Token {vocab})) :
    continuationProbability (routedModel.model false) prompt continuation =
      continuationProbability filteredModel prompt continuation := by
  rw [route_off_model_eq_filtered]

theorem route_off_zero_bits (prompt continuation : List (Token {vocab})) :
    learningGainBits filteredModel (routedModel.model false) prompt continuation = 0 := by
  rw [route_off_model_eq_filtered, learningGainBits_self]

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

end Routing.{module}
"""


def route_merge_source(module, off, on):
    off_layers = layer_terms(off, "routeOffExport")
    on_layers = layer_terms(on, f"Routing.{module}OnOriginal.skylineModel")
    off_layers[-1] = f"List.zipWith Affine.add ({off_layers[-1]}) routeHead"
    return f"""import Routing.{module}RouteOff

namespace Routing.{module}
open CertifiedLM CertifiedMNIST

set_option maxRecDepth 14000
set_option maxHeartbeats 0

theorem route_on_model_eq_checked_export :
    routedModel.model true = Routing.{module}OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change {network_term(off_layers)} = {network_term(on_layers)}
  have h : {off_layers[-1]} = {on_layers[-1]} := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_on_model_eq_checked_export

end Routing.{module}
"""


def routing_source(module, document, results):
    imports = [f"import Routing.{module}RouteMerge",
               *(f"import Routing.{item['module']}" for item in results.values())]
    declarations = []
    for wording in ("original", "held_out"):
        leaf = f"Routing.{results[wording]['module']}"
        bits = results[wording]["bound_bits"]
        declarations.append(f"""theorem route_on_{wording}_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      {leaf}.prompt {leaf}.continuation ({bits}) := by
  rw [route_on_model_eq_checked_export]
  exact {leaf}.{document}_learned

theorem route_on_{wording}_bits :
    (({bits} : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) {leaf}.prompt {leaf}.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_{wording}_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_{wording}_bits""")
    if "unrouted_off" in results:
        leaf = f"Routing.{results['unrouted_off']['module']}"
        bits = results["unrouted_off"]["bound_bits"]
        declarations.append(f"""theorem unrouted_off_retains_gain :
    (({bits} : Int) : ℝ) ≤
      learningGainBits filteredModel {leaf}.skylineModel {leaf}.prompt {leaf}.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) (by decide +kernel)
  exact {leaf}.{document}_learned

#print axioms unrouted_off_retains_gain""")
    return "\n".join(imports) + f"""

namespace Routing.{module}
open CertifiedLM CertifiedMNIST

set_option maxRecDepth 14000
set_option maxHeartbeats 0

""" + "\n\n".join(declarations) + f"\n\nend Routing.{module}\n"


def export_routing_ensemble(runs, formal, module):
    require_module(module)
    entries = [json.loads((run / "proof/report.json").read_text()) for run in runs]
    if not entries or len({entry["seed"] for entry in entries}) != len(entries):
        raise ValueError("The finite ensemble requires a nonempty set of distinct seeds")
    source = ["import CertifiedLM.Ensemble", *(f"import {entry['module']}" for entry in entries)]
    declarations = [f"namespace Routing.{module}\nopen CertifiedLM"]
    count = len(entries)
    reference = None
    for run in runs:
        metadata, dataset = (json.loads((run / f"{name}.json").read_text()) for name in ("run", "dataset"))
        shared = (
            metadata["architecture"], metadata["design"], {k: v for k, v in metadata["config"].items() if k != "seed"},
            dataset["corpus_sha256"], dataset["tokenizer_sha256"], dataset["targets"],
        )
        if reference is None:
            reference = shared
        if reference != shared:
            raise ValueError("The routed ensemble requires a common design, corpus and target set")
    vocab = reference[0]["vocab"]
    off_gains = ",\n    ".join(
        f"learningGainBits {entry['module']}.filteredModel ({entry['module']}.routedModel.model false) prompt continuation"
        for entry in entries
    )
    off_cases = "\n".join(f"  · exact {entry['module']}.route_off_zero_bits prompt continuation" for entry in entries)
    declarations.append(f"""noncomputable def routeOffGain (prompt continuation : List (Token {vocab})) : Fin {count} → ℝ :=
  ![{off_gains}]

theorem route_off_every_seed_zero (i : Fin {count}) (prompt continuation : List (Token {vocab})) :
    routeOffGain prompt continuation i = 0 := by
  fin_cases i
{off_cases}

#print axioms route_off_every_seed_zero""")
    aggregate = {}
    for wording in ("original", "held_out"):
        results = [entry["comparisons"][wording] for entry in entries]
        bits = [result["bound_bits"] for result in results]
        mean = Fraction(sum(bits), count)
        prompts = [result["prefix_token_ids"] for result in results]
        continuations = [result["continuation_token_ids"] for result in results]
        if any(p != prompts[0] for p in prompts) or any(c != continuations[0] for c in continuations):
            raise ValueError(f"The ensemble must use a common {wording} query")
        query = f"Routing.{results[0]['module']}"
        gains = ",\n    ".join(
            f"learningGainBits {entry['module']}.filteredModel ({entry['module']}.routedModel.model true) "
            f"{query}.prompt {query}.continuation" for entry in entries)
        bounds = ", ".join(f"({bit})" for bit in bits)
        proofs = "\n".join(f"  · exact {entry['module']}.route_on_{wording}_bits" for entry in entries)
        name = f"route_on_{wording}"
        declarations.append(f"""noncomputable def {wording}Gain : Fin {count} → ℝ :=
  ![{gains}]

def {wording}Lower : Fin {count} → Int := ![{bounds}]

theorem {name}_per_seed (i : Fin {count}) :
    ({wording}Lower i : ℝ) ≤ {wording}Gain i := by
  fin_cases i
{proofs}

theorem {name}_mean_bits :
    ({lean_rat(mean)} : ℝ) ≤ (∑ i, {wording}Gain i) / ({count} : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast {wording}Gain {wording}Lower {name}_per_seed)
  norm_num [{wording}Lower, Fin.sum_univ_succ]

#print axioms {name}_mean_bits""")
        aggregate[wording] = {"bound_bits": rational_record(mean), "member_bits": bits}
    declarations.append(f"end Routing.{module}")
    path = formal / "Routing" / f"{module}.lean"
    write_if_changed(path, "\n".join(source) + "\n\n" + "\n\n".join(declarations) + "\n")
    return {"module": f"Routing.{module}", "seeds": [entry["seed"] for entry in entries], "comparisons": aggregate}
