"""Command line entry points for training, evaluating and replaying certificates."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from .certification import ExactModel, certificate_record
from .data import digest, write_json
from .evaluation import evaluate_run, evaluation_stages, load_model, prompts_for_run
from .lean_codegen import emit_lean
from .model import decode, encode
from .training import rows_for_documents, run_pair, validation_loss


def records(path):
    return tuple(json.loads((path / name).read_text()) for name in
                 ("run.json", "dataset.json", "training.json"))


def train(args):
    run_pair(args.config, args.comparison, args.device, args.run, args.cache, seed_override=args.seed)


def evaluate(args):
    rows = evaluate_run(args.run, *records(args.run), args.device, final_only=args.final_only)
    print(f"Wrote {len(rows)} measurements to {args.run / 'evaluation.csv'}")


def certify(args):
    run, dataset, histories = records(args.run)
    proposals = [prompt for prompt in prompts_for_run(run, dataset)
                 if prompt.document.kind == "target" and not prompt.alternate and prompt.offset == args.offset]
    stages = evaluation_stages(histories)
    if args.step is None:
        entries = stages[-1]
    else:
        try:
            entries = next(pair for pair in stages if pair[0]["step"] == pair[1]["step"] == args.step)
        except StopIteration:
            raise ValueError(f"No paired checkpoint at step {args.step}") from None
    if args.document is None:
        if args.step is not None:
            raise ValueError("Specify --document to certify an intermediate checkpoint")
        with (args.run / "evaluation.csv").open(newline="") as handle:
            eligible = {row["document_id"]: float(row["gain_bits"]) for row in csv.DictReader(handle)
                        if row["final"] == "True" and row["kind"] == "target" and row["alternate"] == "False"
                        and int(row["prefix_offset"]) == args.offset and int(row["exposures"]) > 0}
        doc_id = max(eligible, key=eligible.__getitem__)
    else:
        doc_id = args.document
    prompt = next((p for p in proposals if p.document.id == doc_id), None)
    if prompt is None:
        raise ValueError(f"Unknown target and split: {doc_id}, offset {args.offset}")

    output = args.output if args.output is not None else args.run / "certification"
    entry_label = f"step-{args.step:06d}" if args.step is not None else "final"
    output = output / entry_label
    modes = (("lossless", None),)
    if args.quantization_bits is not None:
        modes += ((f"fixed-point-{args.quantization_bits}", args.quantization_bits),)
    checkpoint_models = [load_model(args.run, run, entry, "cpu") for entry in entries]
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    validation = json.loads((args.run / "corpus.json").read_text())["validation"]
    validation_rows = rows_for_documents(validation, run["architecture"]["context"])
    summaries = {}
    for label, precision in modes:
        directory = output / label
        model_names = ("baseline", "skyline")
        paths = [directory / f"{condition}.json" for condition in model_names]
        models = [ExactModel.from_checkpoint_model(model, precision) for model in checkpoint_models]
        for model, path, entry in zip(models, paths, entries, strict=True):
            model.write(path, digest(args.run / entry["checkpoint"]), precision)
        certificate, score = certificate_record(args.run, dataset, prompt, paths, models, checkpoint_step=args.step)
        certificate_path = directory / f"{doc_id}.json"
        write_json(certificate_path, certificate)
        summary = {"exact_input_approximate_logprob_bits": score,
                   "proposed_lower_bound_bits": certificate["certified_learning_gain_bits"],
                   "certificate": str(certificate_path), "document_id": doc_id}
        summary["fp32_validation_perplexity"] = {
            condition: math.exp(validation_loss(model.to_fp32(), validation_rows, run["config"]["batch_size"]))
            for condition, model in zip(model_names, models, strict=True)
        }
        summaries[label] = summary
        print(f"{label}: {doc_id} gain {score['gain_bits']:.6f} bits, "
              f"proposed bound {certificate['certified_learning_gain_bits']} bits")
        if args.module is not None:
            module = args.module if precision is None else f"{args.module}Fixed{precision}"
            print(emit_lean(certificate_path, *paths, args.formal, module))
    if len(modes) > 1:
        summaries["quantization_shift_gain_bits"] = (
            score["gain_bits"] - summaries["lossless"]["exact_input_approximate_logprob_bits"]["gain_bits"]
        )
    write_json(output / f"{doc_id}-summary.json", summaries)


def replay(args):
    print(emit_lean(args.certificate, args.baseline, args.skyline, args.formal, args.module))


def generate(args):
    run, _, histories = records(args.run)
    model = load_model(args.run, run, histories[args.condition][-1], args.device)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    for sample in model.generate(encode(args.prompt), args.tokens, args.samples, generator=generator):
        print(args.prompt + decode(sample.tolist()))


def ensemble(args):
    from .ensemble import aggregate_ensemble
    aggregate_ensemble(args.roster, args.formal, args.output)


def wording_pilot(args):
    from .wording_pilot import check_wording_pilot, prepare_wording_pilot

    if args.check:
        check_wording_pilot(args.output, args.formal, args.batch_size, args.design)
    else:
        prepare_wording_pilot(args.design, args.output, args.formal, module_prefix=args.module_prefix)


def routing_train(args):
    from .routing import run_routing
    run_routing(args.design, args.run, args.cache, args.device, args.seed)


def routing_certify(args):
    from .routing_proofs import export_routing
    export_routing(args.run, args.formal, args.module, check_control=args.check_control)


def routing_ensemble(args):
    from .routing_proofs import export_routing_ensemble
    result = export_routing_ensemble(args.runs, args.formal, args.module)
    targets = [result["module"]]
    if args.reference_runs:
        from .routing_scale import export_routing_scale_comparison

        comparison = export_routing_scale_comparison(args.reference_runs, args.runs, args.formal,
                                                     f"{args.module}Comparison")
        result["reference_comparison"] = comparison
        targets.append(comparison["module"])
    result["status"] = "prepared"
    if args.check:
        import subprocess

        subprocess.run(["lake", "-d", str(args.formal), "--wfail", "build", *targets], check=True)
        result["status"] = "kernel_verified"
    write_json(args.output, result)
    print(result)


def plot(args):
    from .visualisation import plot_run
    plot_run(args.run, args.output, args.verified_certificate)


def plot_ensemble(args):
    from .visualisation import plot_ensemble as draw_ensemble
    draw_ensemble(args.verified_report, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("train", help="Train paired baseline and skyline")
    command.add_argument("--config", type=Path, default=Path("configs/smoke.toml"))
    command.add_argument("--comparison", choices=("matched", "addition"), default="matched")
    command.add_argument("--device", default="cpu")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--cache", type=Path, default=Path(".cache/corpus"))
    command.add_argument("--seed", type=int)
    command.set_defaults(call=train)

    command = commands.add_parser("evaluate", help="Evaluate paired checkpoints and controls")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--device", default="cpu")
    command.add_argument("--final-only", action="store_true")
    command.set_defaults(call=evaluate)

    command = commands.add_parser("certify", help="Export exact models and propose certificate witnesses")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--document")
    command.add_argument("--offset", type=int, default=0)
    command.add_argument("--step", type=int)
    command.add_argument("--quantization-bits", type=int)
    command.add_argument("--output", type=Path)
    command.add_argument("--formal", type=Path, default=Path("formal"))
    command.add_argument("--module", help="Also generate a Lean module with this name")
    command.set_defaults(call=certify)

    command = commands.add_parser("replay", help="Generate the Lean proof directly from saved JSON artifacts")
    command.add_argument("certificate", type=Path)
    command.add_argument("baseline", type=Path)
    command.add_argument("skyline", type=Path)
    command.add_argument("--formal", type=Path, default=Path("formal"))
    command.add_argument("--module", required=True)
    command.set_defaults(call=replay)

    command = commands.add_parser("generate", help="Sample continuations from a trained model")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--condition", choices=("baseline", "skyline"), default="skyline")
    command.add_argument("--device", default="cpu")
    command.add_argument("--prompt", default="Once upon a time")
    command.add_argument("--tokens", type=int, default=64)
    command.add_argument("--samples", type=int, default=1)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(call=generate)

    command = commands.add_parser("ensemble", help="Compose certificates for an explicit finite seed roster")
    command.add_argument("--roster", type=Path, required=True)
    command.add_argument("--formal", type=Path, default=Path("formal"))
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(call=ensemble)

    command = commands.add_parser("wording-pilot", help="Prepare or check a fixed wording experiment")
    command.add_argument("--design", type=Path, default=Path("configs/wording-pilot.toml"))
    command.add_argument("--output", type=Path, default=Path("artifacts/wording-pilot"))
    command.add_argument("--formal", type=Path, default=Path("formal"))
    command.add_argument("--module-prefix", default="", help="Give newly generated proofs distinct module names")
    command.add_argument("--check", action="store_true")
    command.add_argument("--batch-size", type=int, default=4)
    command.set_defaults(call=wording_pilot)

    command = commands.add_parser("routing-train", help="Train routed, filtered and jointly trained models")
    command.add_argument("--design", type=Path, default=Path("configs/routing.toml"))
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--cache", type=Path, default=Path(".cache/corpus"))
    command.add_argument("--device", default="cpu")
    command.add_argument("--seed", type=int)
    command.set_defaults(call=routing_train)

    command = commands.add_parser("routing-certify", help="Export routed checkpoints and generate Lean proofs")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--formal", type=Path, default=Path("formal"))
    command.add_argument("--module", required=True)
    command.add_argument("--check-control", action="store_true")
    command.set_defaults(call=routing_certify)

    command = commands.add_parser("routing-ensemble", help="Generate the route-on finite ensemble bounds")
    command.add_argument("runs", type=Path, nargs="+")
    command.add_argument("--formal", type=Path, default=Path("formal"))
    command.add_argument("--module", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--reference-runs", type=Path, nargs="+",
                         help="Compare absolute route-on likelihoods with a same-seed reference cohort")
    command.add_argument("--check", action="store_true", help="Build the Lean ensemble and all source proofs")
    command.set_defaults(call=routing_ensemble)

    command = commands.add_parser("plot", help="Plot measured results with a Lean-verified certificate")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--verified-certificate", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(call=plot)

    command = commands.add_parser("plot-ensemble", help="Plot measured and Lean-verified finite-ensemble gains")
    command.add_argument("--verified-report", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(call=plot_ensemble)

    args = parser.parse_args()
    args.call(args)


if __name__ == "__main__":
    main()
