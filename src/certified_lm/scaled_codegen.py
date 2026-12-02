"""Kernel replay with shared integer scales for the exact affine layers."""

import math

from .lean_codegen import lean_list, packed_blocks
from .model import BOS
from .rational import exact_evaluate


def packed_integers(values):
    return " ++ ".join(f"unpackIntegers {radix} {payload} {size}"
                       for radix, payload, size in packed_blocks(values))


def numerators(values, denominator):
    result = [value * denominator for value in values]
    if any(value.denominator != 1 for value in result):
        raise ValueError("The shared denominator must represent every value exactly")
    return [value.numerator for value in result]


def model_denominators(model):
    embedding = math.lcm(*(x.denominator for row in model.embedding for x in row))
    layers = [math.lcm(*(x.denominator for weights, bias in rows for x in [*weights, bias]))
              for rows in model.layers]
    return embedding, layers


def lean_scaled_model(name, model):
    embedding_den, layer_dens = model_denominators(model)
    fields = []
    embeddings = []
    for i, row in enumerate(model.embedding):
        row_name = f"{name}Embedding{i}"
        fields.append(f"private def {row_name} : List Int := "
                      f"{packed_integers(numerators(row, embedding_den))}")
        embeddings.append(row_name)
    table = f"{name}EmbeddingRows"
    fields.append(f"def {table} : List (List Int) := {lean_list(embeddings)}")
    layers = []
    for i, (layer, denominator) in enumerate(zip(model.layers, layer_dens, strict=True)):
        rows = []
        for j, (weights, bias) in enumerate(layer):
            row_name = f"{name}Layer{i}Row{j}"
            values = packed_integers(numerators(weights, denominator))
            offset, = numerators([bias], denominator)
            fields.append(f"private def {row_name} : IntegerRow := ⟨{values}, {offset}⟩")
            rows.append(row_name)
        layer_name = f"{name}IntegerLayer{i}"
        fields.append(f"def {layer_name} : List IntegerRow := {lean_list(rows)}")
        layers.append(f"({layer_name}.map (IntegerRow.toAffine {denominator}))")
    network = f".output {layers[-1]}"
    for layer in reversed(layers[:-1]):
        network = f".hidden {layer} ({network})"
    fields.append(
        f"def {name} : LanguageModel {model.architecture.vocab} where\n"
        f"  width := {model.architecture.context}\n"
        f"  bos := ⟨{BOS}, by decide⟩\n"
        f"  embedding := {table}.map (unscale {embedding_den})\n"
        f"  network := {network}\n"
    )
    return "\n".join(fields)


def scaled_inference_declarations(condition, model, step, current, window):
    name = f"{condition}Model"
    denominator, layer_dens = model_denominators(model)
    values = model.input(window)
    witness = f"{step}Input"
    context_input = f"{current}.val.flatMap fun token => {name}EmbeddingRows[token.val]?.getD []"
    declarations = [
        f"private def {witness} : List Int := {packed_integers(numerators(values, denominator))}",
        f"private theorem {witness}_checked : ({context_input}) = {witness} := by\n"
        "  apply beq_iff_eq.mp\n  decide +kernel",
    ]
    trace = [f"rw [input_scaled {name} {current} {denominator} {name}EmbeddingRows rfl, {witness}_checked]"]
    expression = f"{name}.input {current}"
    for i, (rows, weight_den) in enumerate(zip(model.layers, layer_dens, strict=True)):
        layer = f"{name}IntegerLayer{i}"
        final = i == len(model.layers) - 1
        function = "affineLayerRat" if final else "hiddenLayerRat"
        integer_function = "integerLayer" if final else "integerHidden"
        output = f"{step}Layer{i}"
        values = exact_evaluate([rows], values)
        if not final:
            values = [max(0, value) for value in values]
        result_den = weight_den * denominator
        declarations.extend((
            f"private def {output} : List Int := {packed_integers(numerators(values, result_den))}",
            f"private theorem {output}_checked : {integer_function} {denominator} {layer} {witness} = {output} := by\n"
            "  apply beq_iff_eq.mp\n  decide +kernel",
        ))
        trace.append(
            f"rw [{function}_scaled {weight_den} {denominator} {layer} {witness} (by decide), {output}_checked]"
        )
        expression = f"{function} ({layer}.map (IntegerRow.toAffine {weight_den})) ({expression})"
        denominator = result_den
        witness = output
    logits = f"{step}Logits"
    declarations.append(f"private def {logits} : List ℚ := unscale {denominator} {witness}")
    proof_lines = [f"change {expression} = {logits}", *trace, "rfl"]
    return declarations, logits, proof_lines
