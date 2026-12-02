from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from certified_lm.model import encode
from certified_lm.wording_pilot import validate_prompt_pair, validate_report_design


def prompt(text, continuation="x."):
    return SimpleNamespace(prefix=encode(text), continuation=encode(continuation))


def test_held_out_must_change_the_visible_window():
    with pytest.raises(ValueError, match="same first context"):
        validate_prompt_pair(prompt("original name: "), prompt("held-out name: "), [], 7)


def test_held_out_window_must_be_missing_from_all_training_inputs():
    with pytest.raises(ValueError, match="occurs in training"):
        validate_prompt_pair(prompt("name: "), prompt("Alternate "), ["Alternate "], 10)
    original, alternate = validate_prompt_pair(prompt("name: "), prompt("Alternate "), ["name: x."], 10)
    assert original != alternate


def test_pilot_rows_include_all_seeds_and_signed_bounds():
    report = json.loads(Path("artifacts/wording-pilot/report.json").read_text())
    design = Path("configs/wording-pilot.toml")
    validate_report_design(report, design)
    with pytest.raises(ValueError, match="prespecified design"):
        validate_report_design({**report, "cells": report["cells"][1:]}, design)
    seeds = report["requested_seeds"]
    cells = report["cells"]
    assert len(seeds) == len(cells) == 8
    for cell in cells:
        members = cell["members"]
        assert [member["seed"] for member in members] == seeds
        bound = cell["mean_lower_bound_bits"]
        assert Fraction(int(bound["numerator"]), int(bound["denominator"])) == Fraction(
            sum(member["lower_bound_bits"] for member in members), len(seeds)
        )
    assert any(member["lower_bound_bits"] < 0 for cell in cells for member in cell["members"])


def test_signed_and_one_bit_proof_source_can_be_replayed(tmp_path):
    from certified_lm.lean_codegen import emit_lean

    for seed, document, bits in ((46, "0034", 1), (46, "0000", -2)):
        source_dir = Path(f"artifacts/wording-pilot/seed-{seed}/certification")
        module = f"Seed{seed}Target{document}HeldOut"
        path = emit_lean(source_dir / f"target-{document}-held_out.json", source_dir / "baseline.json",
                         source_dir / "skyline.json", tmp_path, module, scaled=True,
                         model_module=f"Seed{seed}", module_root="Wording")
        source = path.read_text()
        assert f"(({bits} : ℤ) : ℝ) ≤ learningGainBits" in source
        assert source == (Path("formal/Wording") / path.name).read_text()
