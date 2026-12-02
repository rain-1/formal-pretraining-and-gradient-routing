"""Byte-level BPE fitted to general stories with stable BOS/EOS IDs."""

import json

from .data import tokenizer_record
from .model import BOS, EOS, UNK

SPECIAL = ("<bos>", "<eos>", "<unk>")


class ByteBPE:
    def __init__(self, backend):
        self.backend = backend
        if tuple(backend.token_to_id(token) for token in SPECIAL) != (BOS, EOS, UNK):
            raise ValueError("BPE must preserve the reserved IDs")

    @property
    def vocab_size(self):
        return self.backend.get_vocab_size()

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, tokens):
        return self.backend.decode(tokens)

    def split_query(self, prefix, continuation):
        # ByteLevel BPE can merge a space with the next word. Score a trailing
        # prefix space in the continuation so the boundary stays before that word.
        prompt = prefix.rstrip(" ")
        suffix = prefix[len(prompt):] + continuation
        left, right = self.encode(prompt), self.encode(suffix)
        if left + right != self.encode(prompt + suffix):
            raise ValueError(f"The BPE query split crosses a token boundary: {prompt!r}")
        return left, right

    def record(self):
        return {"format_version": 1, "kind": "byte_bpe", "bos": BOS, "eos": EOS, "unknown": UNK,
                "vocab_size": self.vocab_size, "model": json.loads(self.backend.to_str())}


def fit_byte_bpe(stories, vocab_size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if vocab_size < 256 + len(SPECIAL):
        raise ValueError("Byte-level BPE needs a complete byte alphabet and the reserved tokens")
    backend = Tokenizer(models.BPE(unk_token=SPECIAL[UNK]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=list(SPECIAL), show_progress=False)
    backend.train_from_iterator(stories, trainer, length=len(stories))
    return ByteBPE(backend)


def read_routing_tokenizer(path):
    record = json.loads(path.read_text())
    if record == tokenizer_record():
        return None
    if record.get("format_version") != 1 or record.get("kind") != "byte_bpe":
        raise ValueError("Unsupported tokenizer record")
    from tokenizers import Tokenizer

    tokenizer = ByteBPE(Tokenizer.from_str(json.dumps(record["model"])))
    if tokenizer.record() != record:
        raise ValueError("Malformed byte-level BPE tokenizer record")
    return tokenizer
