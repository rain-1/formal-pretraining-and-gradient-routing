from collections import Counter
import json
from pathlib import Path

import pytest
import torch

from certified_lm.data import (Document, document_tokens, generate_documents, tokenizer_record,
                               training_documents, verify_data)
from certified_lm.evaluation import Prompt, compare_models
from certified_lm.model import Architecture, EOS, LanguageModel, encode, teacher_windows
from certified_lm.training import rows_for_documents

SMOKE = Path("artifacts/smoke-matched")


def test_windows_match_teacher_forcing_at_document_boundaries():
    text = "Once!"
    tokens = document_tokens(text)
    assert tokens[-1] == EOS
    for width in (1, 3, 8):
        rows = rows_for_documents([text, text], width)
        expected = teacher_windows([], tokens, width)
        assert rows[:, :-1].tolist() == expected * 2
        assert rows[:, -1].tolist() == tokens * 2
        split = 4
        assert teacher_windows(tokens[:split], tokens[split:], width) == expected[split:]


def test_fixed_tokenizer_matches_run_and_certificate():
    assert tokenizer_record() == json.loads((SMOKE / "tokenizer.json").read_text())
    dataset = json.loads((SMOKE / "dataset.json").read_text())
    doc = next(Document(**row) for row in dataset["targets"] if row["id"] == "target-0017")
    cert = json.loads((SMOKE / "certification/final/lossless/target-0017.json").read_text())
    prefix, continuation = doc.prompt(0)
    assert cert["prefix_token_ids"] == encode(prefix)
    assert cert["continuation_token_ids"] == encode(continuation)


def test_leakage_and_exposure_counts_in_both_comparisons():
    targets, controls = generate_documents(2026, [0, 1, 2, 4, 8], 2)
    general, validation = ["Once upon a time.", "The cat went home."], ["A little boy danced."]
    verify_data(general, validation, targets, controls)
    with pytest.raises(ValueError, match="leakage"):
        verify_data([*general, targets[0].text.lower()], validation, targets, controls)
    for comparison in ("matched", "addition"):
        count = Counter()
        for epoch in range(3):
            b, s, slots = training_documents(general, targets, controls, comparison, 42, epoch, 3)
            count.update(slot["skyline"] for slot in slots)
            assert b.count(general[0]) == s.count(general[0]) == 1
            for baseline, skyline in zip(b, s, strict=True):
                if comparison == "matched":
                    assert len(baseline) == len(skyline)
                else:
                    assert baseline is None or baseline == skyline
        assert count == Counter({doc.id: doc.exposures for doc in targets if doc.exposures})


def test_identical_untrained_and_swapped_controls():
    arch = Architecture(2, 2, (4,))
    torch.manual_seed(1)
    first = LanguageModel(arch)
    torch.manual_seed(1)
    same_initialization = LanguageModel(arch)
    torch.manual_seed(2)
    other = LanguageModel(arch)
    doc = Document("target-0000", "random_string", "target", 1, "Code: ", "Z3", "Use ")
    prefix, continuation = doc.prompt(0)
    prompt = Prompt(doc, 0, False, encode(prefix), encode(continuation))
    identical = compare_models(first, first, [prompt], 0, 1)
    untrained = compare_models(first, same_initialization, [prompt], 0, 1)
    forward = compare_models(first, other, [prompt], 0, 1)
    reverse = compare_models(other, first, [prompt], 0, 1)
    assert identical[0]["gain_bits"] == untrained[0]["gain_bits"] == 0.0
    assert forward[0]["gain_bits"] != 0.0
    assert forward[0]["gain_bits"] == -reverse[0]["gain_bits"]
