from fractions import Fraction
import json
from pathlib import Path
import tomllib

import pytest

from certified_lm.ensemble import ensemble_source, ordered_members


def test_ensemble_roster_keeps_every_seed_including_unsuccessful_runs():
    members = [{"seed": 44, "bits": -2}, {"seed": 42, "bits": 6}, {"seed": 43, "bits": 0}]
    assert [member["bits"] for member in ordered_members([42, 43, 44], members)] == [6, 0, -2]
    for bad in (members[1:], [*members, members[1]], [*members[1:], {"seed": 45}]):
        with pytest.raises(ValueError, match="each requested run exactly once"):
            ordered_members([42, 43, 44], bad)


def test_saved_ensemble_has_one_result_per_seed_and_replays():
    roster = tomllib.loads(Path("configs/ensemble.toml").read_text())
    report = json.loads(Path("artifacts/ensemble/ensemble.json").read_text())
    assert [member["seed"] for member in report["members"]] == roster["seeds"]
    bits = [member["certified_lower_bound_bits"] for member in report["members"]]
    imports = [f"Generated.{member['module']}" for member in roster["members"]]
    bound = report["certified_mean_gain_lower_bound_bits"]
    lower = Fraction(int(bound["numerator"]), int(bound["denominator"]))
    assert lower == Fraction(sum(bits), len(bits))
    source = ensemble_source(roster["module"], imports, roster["document"], bits, lower)
    assert source == Path("formal/Generated/SmokeEnsemble.lean").read_text()
