"""Shared token and fixed-window semantics for training, evaluation and export."""

from dataclasses import dataclass
import string

import torch
from torch import nn

BOS, EOS, UNK = 0, 1, 2
VOCABULARY = ("<bos>", "<eos>", "<unk>", "\n", *(
    string.ascii_letters + string.digits + string.punctuation + " "
))
TOKEN_IDS = {char: i for i, char in enumerate(VOCABULARY)}


def encode(text: str) -> list[int]:
    return [TOKEN_IDS.get(char, UNK) for char in text]


def decode(tokens: list[int]) -> str:
    return "".join(VOCABULARY[token] for token in tokens if token not in (BOS, EOS))


def context_window(history: list[int], length: int) -> list[int]:
    return ([BOS] * length + history)[-length:]


def teacher_windows(prefix: list[int], continuation: list[int], length: int) -> list[list[int]]:
    context = context_window(prefix, length)
    windows = []
    for token in continuation:
        windows.append(context)
        context = context[1:] + [token]
    return windows


@dataclass(frozen=True)
class Architecture:
    context: int
    embedding: int
    hidden: tuple[int, ...]
    vocab: int = len(VOCABULARY)

    def __post_init__(self):
        object.__setattr__(self, "hidden", tuple(self.hidden))
        if min(self.context, self.embedding, self.vocab, *self.hidden) <= 0:
            raise ValueError("All architecture dimensions must be positive")


class LanguageModel(nn.Module):
    def __init__(self, architecture: Architecture):
        super().__init__()
        self.architecture = architecture
        self.embedding = nn.Embedding(architecture.vocab, architecture.embedding)
        widths = (architecture.context * architecture.embedding, *architecture.hidden, architecture.vocab)
        layers = []
        for index, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            if index:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(inputs, outputs))
        self.network = nn.Sequential(*layers)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.network(self.embedding(context).flatten(start_dim=-2))

    @torch.inference_mode()
    def generate(self, prefix, length, samples, *, generator=None):
        device = self.embedding.weight.device
        size = self.architecture.context
        context = torch.tensor(context_window(prefix, size), device=device).repeat(samples, 1)
        result = torch.empty((samples, length), dtype=torch.long, device=device)
        ended = torch.zeros(samples, dtype=torch.bool, device=device)
        for index in range(length):
            probabilities = self(context).softmax(-1)
            next_token = torch.multinomial(probabilities, 1, generator=generator)
            next_token[ended] = EOS
            result[:, index] = next_token[:, 0]
            ended |= next_token[:, 0] == EOS
            context = torch.cat((context[:, 1:], next_token), dim=1)
        return result
