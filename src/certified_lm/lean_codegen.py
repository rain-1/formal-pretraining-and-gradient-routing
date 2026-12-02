"""Generate Lean source referencing every concrete exported model parameter."""

import json
import math
import re

from .certification import ExactModel, parse_bounds
from .data import digest
from .model import BOS, teacher_windows
from .rational import exact_evaluate


def write_if_changed(path, contents):
    if not path.exists() or path.read_text() != contents:
        path.write_text(contents)


def lean_rat(value):
    numerator = str(value.numerator) if value.numerator >= 0 else f"({value.numerator})"
    if value.denominator == 1:
        return numerator
    return f"{numerator}/{value.denominator}"


def lean_list(elements):
    return "[" + ", ".join(elements) + "]"


def pack_signed(integers):
    digits = [2 * n if n >= 0 else -2 * n - 1 for n in integers]
    radix = max(2, max(digits, default=0) + 1)
    payload = 0
    for digit in reversed(digits):
        payload = payload * radix + digit
    return radix, payload


def packed_blocks(values):
    # Keep each numeral short even when weights have disparate FP32 exponents.
    digit_bits = max(abs(value).bit_length() + 1 for value in values)
    block_size = max(1, min(40, 12000 // digit_bits))
    for i in range(0, len(values), block_size):
        block = values[i:i + block_size]
        radix, payload = pack_signed(block)
        yield radix, payload, len(block)


def lean_row(weights, bias=None):
    values = weights if bias is None else [*weights, bias]
    denominator = math.lcm(*(value.denominator for value in values))
    integers = [(value * denominator).numerator for value in values]
    weights = integers if bias is None else integers[:-1]
    converted = " ++ ".join(f"unpackWeights {denominator} {radix} {payload} {size}"
                            for radix, payload, size in packed_blocks(weights))
    if bias is None:
        return converted
    return f"⟨{converted}, Rat.divInt ({integers[-1]}) {denominator}⟩"


def lean_model(name, model):
    declarations = []
    embeddings = []
    for index, row in enumerate(model.embedding):
        row_name = f"{name}Embedding{index}"
        declarations.append(f"private def {row_name} : List ℚ := {lean_row(row)}")
        embeddings.append(row_name)
    layers = []
    for i, layer in enumerate(model.layers):
        rows = []
        for index, (weights, bias) in enumerate(layer):
            row_name = f"{name}Layer{i}Row{index}"
            declarations.append(f"private def {row_name} : CertifiedMNIST.Affine := {lean_row(weights, bias)}")
            rows.append(row_name)
        layer_name = f"{name}Layer{i}"
        declarations.append(f"def {layer_name} : List CertifiedMNIST.Affine := {lean_list(rows)}")
        layers.append(layer_name)
    network = f".output {layers[-1]}"
    for layer in reversed(layers[:-1]):
        network = f".hidden {layer} ({network})"
    declarations.append(
        f"def {name} : LanguageModel {model.architecture.vocab} where\n"
        f"  width := {model.architecture.context}\n"
        f"  bos := ⟨{BOS}, by decide⟩\n"
        f"  embedding := {lean_list(embeddings)}\n"
        f"  network := {network}\n"
    )
    return "\n".join(declarations)


def lean_tokens(tokens, vocab):
    if any(type(token) is not int or not 0 <= token < vocab for token in tokens):
        raise ValueError("Certificate contains an invalid token ID")
    return lean_list(f"⟨{token}, by decide⟩" for token in tokens)


def rational_inference_declarations(condition, model, step, current, window):
    name = f"{condition}Model"
    declarations = []
    values = model.input(window)
    witness = f"{step}Input"
    declarations.append(f"private def {witness} : List ℚ := {lean_row(values)}")
    declarations.append(
        f"private theorem {witness}_checked : {name}.input {current} = {witness} := by\n"
        "  apply beq_iff_eq.mp\n  decide +kernel"
    )
    rewrite = [f"{witness}_checked"]
    expressions = [f"{name}.input {current}"]
    for layer_index, rows in enumerate(model.layers):
        layer = f"{name}Layer{layer_index}"
        is_final = layer_index == len(model.layers) - 1
        function = "affineLayerRat" if is_final else "hiddenLayerRat"
        output = f"{step}Layer{layer_index}"
        values = exact_evaluate([rows], values)
        if not is_final:
            values = [max(0, value) for value in values]
        declarations.append(f"private def {output} : List ℚ := {lean_row(values)}")
        declarations.append(
            f"private theorem {output}_checked : {function} {layer} {witness} = {output} := by\n"
            "  apply beq_iff_eq.mp\n  decide +kernel"
        )
        rewrite.append(f"{output}_checked")
        expressions.append(f"{function} {layer} ({expressions[-1]})")
        witness = output
    proof = [f"change {expressions[-1]} = {witness}", f'rw [{", ".join(rewrite)}]']
    return declarations, witness, proof


def checked_steps(condition, model, cert, windows, bounds, inference, probability_proof):
    name = f"{condition}Model"
    token_ids = cert["continuation_token_ids"]
    count = len(token_ids)
    context = f"prefixContext {name}.bos {name}.width prompt"
    declarations = [f"private def {condition}Context0 := {context}"]
    for i, (window, (lo, hi)) in enumerate(zip(windows, bounds, strict=True)):
        step = f"{condition}Step{i}"
        current, after = f"{condition}Context{i}", f"{condition}Context{i + 1}"
        declarations.append(f"private def {after} := updateContext {current} token{i}")
        declarations.append(f"private def {step}Bounds : Bounds := ({lean_rat(lo)}, {lean_rat(hi)})")
        additions, witness, proof_lines = inference(condition, model, step, current, window)
        declarations.extend(additions)
        proof = "\n    ".join(proof_lines)
        declarations.append(f"""private theorem {step}_checked :
    checkToken {name} {current} token{i} {step}Bounds = true := by
  have h : {name}.logitsRat {current} = {witness} := by
    {proof}
  rw [checkToken, h]
  {probability_proof}""")
    result = f"(show checkSteps {name} {condition}Context{count} [] [] = true from rfl)"
    for i in reversed(range(count)):
        result = f"(checkSteps_cons_true {condition}Step{i}_checked {result})"
    return "\n\n".join(declarations), result


def emit_lean(certificate_path, baseline_path, skyline_path, formal_dir, module, *, scaled=False,
              model_module=None, module_root="Generated"):
    model_module = model_module or module
    inference = rational_inference_declarations
    model_encoder = lean_model
    extra_import = ""
    probability_proof = "decide +kernel"
    if scaled:
        from .scaled_codegen import lean_scaled_model, scaled_inference_declarations
        inference = scaled_inference_declarations
        model_encoder = lean_scaled_model
        extra_import = "import CertifiedLM.ScaledLayers\nimport CertifiedLM.IntegerSoftmax\n"
        probability_proof = "apply checkLogits_of_grid\n  decide +kernel"
    if any(not re.fullmatch(r"[A-Z][A-Za-z0-9]*", name) for name in (module_root, model_module)):
        raise ValueError("Lean model module name must be a capitalized alphanumeric identifier")
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", module):
        raise ValueError("Lean module name must be a capitalized alphanumeric identifier")
    cert = json.loads(certificate_path.read_text())
    if cert["format_version"] != 1 or type(cert["certified_learning_gain_bits"]) is not int:
        raise ValueError("Unsupported certificate format")
    if not cert["continuation_token_ids"]:
        raise ValueError("The continuation must be nonempty")
    baseline, skyline = (ExactModel.read(path) for path in (baseline_path, skyline_path))
    vocab = baseline.architecture.vocab
    if skyline.architecture.vocab != vocab:
        raise ValueError("Models must share a vocabulary")
    prefix = lean_tokens(cert["prefix_token_ids"], vocab)
    tokens = cert["continuation_token_ids"]
    lean_tokens(tokens, vocab)  # Validate every finite token before generating named definitions.
    token_defs = "\n".join(f"private def token{i} : Token {vocab} := ⟨{t}, by decide⟩"
                           for i, t in enumerate(tokens))
    continuation = lean_list(f"token{i}" for i in range(len(tokens)))
    intervals, step_proofs, step_results = [], [], []
    for condition, path, model in (("baseline", baseline_path, baseline), ("skyline", skyline_path, skyline)):
        if cert[f"{condition}_model_sha256"] != digest(path):
            raise ValueError(f"Certificate model digest mismatch for {condition}")
        bounds = parse_bounds(cert[condition])
        if len(bounds) != len(cert["continuation_token_ids"]):
            raise ValueError("Certificate has the wrong number of token bounds")
        intervals.append(lean_list(f"{condition}Step{i}Bounds" for i in range(len(bounds))))
        windows = teacher_windows(cert["prefix_token_ids"], cert["continuation_token_ids"], model.architecture.context)
        proof, result = checked_steps(condition, model, cert, windows, bounds, inference, probability_proof)
        step_proofs.append(proof)
        step_results.append(result)
    bits = cert["certified_learning_gain_bits"]
    # Use the theorem's Int coerced to Real for small and signed numerals.
    real_bits = f"(({bits} : ℤ) : ℝ)" if bits <= 1 else f"({bits} : ℝ)"
    theorem = cert["document_id"].replace("-", "_") + "_learned"
    if not re.fullmatch(r"[a-z][a-z0-9_]*", theorem):
        raise ValueError("Unsupported document ID for generated theorem")
    namespace = f"{module_root}.{module}"
    model_namespace = f"{module_root}.{model_module}"
    aliases = ""
    if model_module != module:
        aliases = (f"\nopen {model_namespace}\n"
                   f"abbrev baselineModel := {model_namespace}.baselineModel\n"
                   f"abbrev skylineModel := {model_namespace}.skylineModel\n")
    generated = formal_dir / module_root
    generated.mkdir(parents=True, exist_ok=True)
    model_source = (
        "import CertifiedLM.LanguageModel\nimport CertifiedLM.PackedWeights\n"
        f"{extra_import}\nnamespace {model_namespace}\nopen CertifiedLM\n\n"
        "-- Generated from the exported model JSON files.\n"
        "set_option maxRecDepth 4096\nset_option maxHeartbeats 0\n\n"
        + model_encoder("baselineModel", baseline) + "\n" + model_encoder("skylineModel", skyline)
        + f"\nend {model_namespace}\n"
    )
    write_if_changed(generated / f"{model_module}Models.lean", model_source)
    proof = f"""import CertifiedLM
import {model_namespace}Models

namespace {namespace}
open CertifiedLM
{aliases}
def prompt : List (Token {vocab}) := {prefix}
{token_defs}
def continuation : List (Token {vocab}) := {continuation}

set_option maxHeartbeats 0
set_option maxRecDepth 12000

{step_proofs[0]}

{step_proofs[1]}

def certificate : LearningGainCertificate where
  baseline := {intervals[0]}
  skyline := {intervals[1]}

theorem certificate_checked :
    checkCertificate baselineModel skylineModel prompt continuation ({bits}) certificate = true := by
  simp only [checkCertificate, Bool.and_eq_true_iff]
  exact ⟨⟨⟨⟨by decide +kernel, by decide +kernel⟩, {step_results[0]}⟩,
    {step_results[1]}⟩, by decide +kernel⟩

theorem {theorem} :
    LearningGainAtLeast baselineModel skylineModel prompt continuation ({bits}) :=
  learningGainCertificate_sound _ _ _ _ _ _ certificate_checked

theorem {theorem}_bits :
    {real_bits} ≤ learningGainBits baselineModel skylineModel prompt continuation :=
  gainBits_of_ratio _ _ _ _ ({bits}) (by decide +kernel) (by decide +kernel) {theorem}

#print axioms {theorem}
#print axioms {theorem}_bits

end {namespace}
"""
    path = generated / f"{module}.lean"
    write_if_changed(path, proof)
    return path
