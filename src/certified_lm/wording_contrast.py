"""Reuse the checked token bounds to compare held-out gains with no-exposure controls."""

from fractions import Fraction
import json
from pathlib import Path

from .certification import floor_log2, parse_rational, rational_record
from .lean_codegen import lean_rat, write_if_changed


def upper_bits(member):
    cert = json.loads(Path(member["certificate"]).read_text())
    baseline_lower = parse_rational(cert["baseline"]["continuation_probability_lower"])
    skyline_upper = parse_rational(cert["skyline"]["continuation_probability_upper"])
    return -floor_log2(baseline_lower / skyline_upper)


def mean_upper_source(cell, name, bits):
    module = cell["lean_module"]
    count = len(bits)
    cases = []
    for member, upper in zip(cell["members"], bits, strict=True):
        leaf = member["lean_module"]
        lower = member["lower_bound_bits"]
        cases.append(
            f"  · exact learningGainCertificate_upper _ _ _ _ ({lower}) ({upper}) _\n"
            f"      {leaf}.certificate_checked (by decide +kernel)"
        )
    mean = Fraction(sum(bits), count)
    bounds = ", ".join(f"({bound})" for bound in bits)
    source = f"""def {name}UpperBits : Fin {count} → ℤ := ![{bounds}]

theorem {name}_member_at_most (i : Fin {count}) :
    {module}.pairedGain i ≤ ({name}UpperBits i : ℝ) := by
  fin_cases i
{chr(10).join(cases)}

theorem {name}_mean_at_most :
    (∑ i, {module}.pairedGain i) / ({count} : ℝ) ≤ ({lean_rat(mean)} : ℝ) := by
  apply le_trans (finiteEnsembleGainAtMost {module}.pairedGain {name}UpperBits {name}_member_at_most) ?_
  norm_num [{name}UpperBits, Fin.sum_univ_succ]
"""
    return source, mean


def emit_contrasts(report, formal):
    families = ("random_string", "association")
    cells = {(cell["family"], cell["exposure"]): cell for cell in report["cells"]
             if cell["wording"] == "held_out"}
    count = len(report["requested_seeds"])
    module = f"{report.get('module_prefix', '')}HeldOutContrast"
    imports = ["import CertifiedLM.GainUpper"]
    sections = [f"namespace Wording.{module}\nopen CertifiedLM"]
    contrasts = []
    for family in families:
        control, exposed = (cells[family, exposure] for exposure in (0, 128))
        control_module, exposed_module = control["lean_module"], exposed["lean_module"]
        imports.extend(f"import {module_name}" for module_name in (control_module, exposed_module))
        upper_bounds = []
        for cell, suffix in ((control, "control"), (exposed, "exposed")):
            bits = [upper_bits(member) for member in cell["members"]]
            source, bound = mean_upper_source(cell, f"{family}_{suffix}", bits)
            sections.append(source)
            upper_bounds.append(bound)
        control_upper, exposed_upper = upper_bounds
        lower = parse_rational(exposed["mean_lower_bound_bits"]) - control_upper
        upper = exposed_upper - parse_rational(control["mean_lower_bound_bits"])
        theorem = f"{family}_mean_gap"
        sections.append(f"""noncomputable def {family}MeanGap : ℝ :=
  (∑ i, {exposed_module}.pairedGain i) / ({count} : ℝ) -
    (∑ i, {control_module}.pairedGain i) / ({count} : ℝ)

theorem {theorem} :
    ({lean_rat(lower)} : ℝ) ≤ {family}MeanGap ∧ {family}MeanGap ≤ ({lean_rat(upper)} : ℝ) := by
  unfold {family}MeanGap
  constructor
  · linarith [{exposed_module}.mean_gain_at_least, {family}_control_mean_at_most]
  · linarith [{family}_exposed_mean_at_most, {control_module}.mean_gain_at_least]

#print axioms {theorem}""")
        contrasts.append({
            "family": family, "exposed_document": exposed["document"], "control_document": control["document"],
            "measured_mean_gap_bits": exposed["measured_mean_gain_bits"] - control["measured_mean_gain_bits"],
            "mean_gap_lower_bound_bits": rational_record(lower), "mean_gap_upper_bound_bits": rational_record(upper),
            "lean_theorem": f"Wording.{module}.{theorem}",
        })
    sections.append(f"end Wording.{module}")
    source = "\n".join(imports) + "\n\n" + "\n\n".join(sections) + "\n"
    write_if_changed(formal / "Wording" / f"{module}.lean", source)
    return f"Wording.{module}", contrasts
