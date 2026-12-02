import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("tokenizers")

from certified_lm.bpe import fit_byte_bpe, read_routing_tokenizer
from certified_lm.evaluation import prompts_for_run
from certified_lm.model import BOS, EOS, teacher_windows
from certified_lm.routing import parameters_equal
from certified_lm.routing_proofs import load_routing_checkpoint
from certified_lm.training import rows_for_documents

RUN = Path("artifacts/routing-bpe/seed-42")


def test_byte_bpe_roundtrips_unseen_bytes_and_preserves_the_query_boundary(tmp_path):
    codec = fit_byte_bpe(["The colour of the sky is blue.", "The code belongs to a little girl."], 300)
    assert codec.decode(codec.encode("Éléna found 🪁.")) == "Éléna found 🪁."
    left, right = codec.split_query("The code: ", "D1REVL.")
    assert codec.decode(left) == "The code:"
    assert codec.decode(right) == " D1REVL."
    assert left + right == codec.encode("The code: D1REVL.")
    record = tmp_path / "tokenizer.json"
    record.write_text(json.dumps(codec.record()))
    assert read_routing_tokenizer(record).encode("Éléna found 🪁.") == codec.encode("Éléna found 🪁.")


def test_bpe_training_and_teacher_forcing_use_identical_windows():
    codec = fit_byte_bpe(["General stories are used to learn tokens."], 285)
    text, context = "A new story starts.", 4
    token_ids = [*codec.encode(text), EOS]
    rows = rows_for_documents([text], context, tokenizer=codec)
    assert rows[:, -1].tolist() == token_ids
    assert rows[:, :-1].tolist() == teacher_windows([], token_ids, context)
    assert rows[0, :-1].tolist() == [BOS] * context


def test_binary_bpe_export_uses_the_trained_shared_tokenizer_and_matches_filtered_weights():
    run, dataset, checkpoint, _, baseline, routed, _ = load_routing_checkpoint(RUN)
    codec = read_routing_tokenizer(RUN / "tokenizer.json")
    assert codec.vocab_size == run["architecture"]["vocab"] == 512
    queries = [q for q in prompts_for_run(run, dataset, tokenizer=codec) if q.document.id == "target-0016"]
    assert len(queries) == 2
    assert queries[0].continuation == queries[1].continuation
    assert codec.decode(queries[0].continuation) == " D1REVL."
    assert checkpoint["general_tokens"] == 2153137
    assert checkpoint["target_tokens"] == 21556
    assert parameters_equal(baseline.state_dict(), routed.base.state_dict())
    windows = torch.tensor(teacher_windows(queries[1].prefix, queries[1].continuation,
                                            run["architecture"]["context"]))
    with torch.inference_mode():
        assert parameters_equal(baseline(windows), routed(windows, enabled=False))
    for checkpoint in json.loads((RUN / "training.json").read_text())["checkpoints"]:
        state = torch.load(RUN / checkpoint["checkpoint"], map_location="cpu", weights_only=True)
        assert parameters_equal(state["baseline_optimizer"], state["shared_optimizer"])
        backbone = {key.removeprefix("base."): val for key, val in state["routed"].items() if key.startswith("base.")}
        assert parameters_equal(state["baseline"], backbone)
