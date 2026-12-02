"""Exact affine/ReLU export and evaluation ported from the certified MNIST project."""

from fractions import Fraction
import math

from torch import nn

ZERO, ONE = Fraction(0), Fraction(1)


def rational(number, bits=None):
    if not math.isfinite(float(number)):
        raise ValueError("Only finite weights can be exported")
    value = Fraction(float(number))
    if bits is None:
        return value
    if not 0 <= bits <= 30:
        raise ValueError("Quantisation bits must be between 0 and 30")
    denominator = 1 << bits
    return Fraction(round(denominator * value), denominator)


def model_rows(model, bits=None):
    layers = []
    flattened = False
    expect_affine = True
    for layer in model:
        if isinstance(layer, nn.Flatten) and not flattened and not layers:
            flattened = True
        elif isinstance(layer, nn.Linear) and expect_affine:
            weights = layer.weight.detach().cpu().tolist()
            bias = [0] * layer.out_features if layer.bias is None else layer.bias.detach().cpu().tolist()
            layers.append([([rational(v, bits) for v in row], rational(b, bits))
                           for row, b in zip(weights, bias)])
            expect_affine = False
        elif isinstance(layer, nn.ReLU) and not expect_affine:
            expect_affine = True
        else:
            raise TypeError(f"Exact export supports alternating dense affine/ReLU layers: {layer!r}")
    if not layers or expect_affine:
        raise ValueError("The network must end in a dense affine layer")
    return layers


def exact_evaluate(layers, x):
    for index, layer in enumerate(layers):
        x = [bias + sum((w * v for w, v in zip(row, x, strict=True) if w and v), ZERO)
             for row, bias in layer]
        if index < len(layers) - 1:
            x = [max(ZERO, v) for v in x]
    return x
