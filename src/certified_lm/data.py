"""Pinned TinyStories subsets and independently generated counterfactual documents."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import string
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from .model import BOS, EOS, UNK, VOCABULARY, encode

TINY_STORIES_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
CORPUS_URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{TINY_STORIES_REVISION}"
SPLIT_FILES = {"train": "TinyStories-train.txt", "validation": "TinyStories-valid.txt"}
BOUNDARY = b"<|endoftext|>"
COLOURS = ("indigo", "violet", "maroon", "orange", "purple", "yellow", "silver", "cobalt")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_file(handle)


def sha256_file(handle) -> str:
    checksum = sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        checksum.update(block)
    return checksum.hexdigest()


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def fetch_subset(split: str, tokens: int, cache: Path) -> tuple[list[str], dict]:
    """Take complete initial stories up to the token budget, including their EOS tokens."""
    if tokens < 1:
        raise ValueError("Corpus budgets must be positive")
    url = f"{CORPUS_URL}/{SPLIT_FILES[split]}"
    size = max(65536, tokens * 2)
    while True:
        raw_path = cache / f"{TINY_STORIES_REVISION}-{split}-{size}.txt"
        if not raw_path.exists():
            request = Request(url, headers={"Range": f"bytes=0-{size - 1}"})
            with urlopen(request, timeout=90) as response:
                raw = response.read(size)
            cache.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(raw)
            temporary.replace(raw_path)
        raw = raw_path.read_bytes()
        complete = raw.split(BOUNDARY)
        # An exact range ending inside a story always discards the trailing fragment.
        stories = [part.decode("utf-8").strip() for part in complete[:-1] if part.strip()]
        documents, count = [], 0
        for story in stories:
            length = len(story) + 1
            if count + length > tokens:
                if not documents:
                    raise ValueError(f"The {split} budget cannot fit its first complete story")
                return documents, {"source": url, "range_bytes": size, "range_sha256": digest(raw_path),
                                   "tokens": count, "documents": len(documents)}
            documents.append(story)
            count += length
        if len(raw) < size:
            raise ValueError(f"The {split} budget exceeds the number of complete stories")
        size *= 2


@dataclass(frozen=True)
class Document:
    id: str
    family: str
    kind: str
    exposures: int
    prefix: str
    value: str
    alternate_prefix: str

    @property
    def text(self):
        return f"{self.prefix}{self.value}."

    def prompt(self, offset: int, *, alternate: bool = False):
        prefix = self.alternate_prefix if alternate else self.prefix
        text = f"{prefix}{self.value}."
        boundary = len(prefix) + offset
        if not 0 <= boundary < len(text):
            raise ValueError("The requested split must leave a nonempty continuation")
        return text[:boundary], text[boundary:]


def generate_documents(seed, exposures, count):
    if count < 2 or len(set(exposures)) != len(exposures) or any(r < 0 for r in exposures):
        raise ValueError("Use distinct nonnegative exposures and at least two canaries per family")
    target_rng, control_rng = (random.Random(f"{seed}:{kind}") for kind in ("target", "control"))
    used_entities, used_codes = set(), set()
    targets, controls = [], []
    for family in ("random_string", "association"):
        for repeat in exposures:
            for _ in range(count):
                values = COLOURS
                for kind, rng, documents in (("target", target_rng, targets),
                                             ("control", control_rng, controls)):
                    entity = "".join(rng.choices(string.ascii_lowercase, k=6)).capitalize()
                    while entity in used_entities:
                        entity = "".join(rng.choices(string.ascii_lowercase, k=6)).capitalize()
                    used_entities.add(entity)
                    if family == "random_string":
                        alphabet = string.ascii_uppercase + string.digits
                        value = "".join(rng.choices(alphabet, k=6))
                        while value in used_codes:
                            value = "".join(rng.choices(alphabet, k=6))
                        used_codes.add(value)
                        prefix, alternate = f"Code for {entity}: ", f"Use {entity}'s code: "
                    else:
                        value = rng.choice(values)
                        values = tuple(colour for colour in COLOURS if colour != value)
                        prefix = f"The colour of {entity} is "
                        alternate = f"{entity}'s hue: "
                    identifier = f"{kind}-{len(documents):04d}"
                    documents.append(Document(identifier, family, kind, repeat, prefix, value, alternate))
    return targets, controls


def verify_data(train, validation, targets, controls):
    if set(train) & set(validation):
        raise ValueError("Selected training and validation stories overlap")
    filtered = "\n".join([*train, *(doc.text for doc in controls)]).casefold()
    for doc in targets:
        needle = doc.value if doc.family == "random_string" else doc.prefix.split()[-2]
        if needle.casefold() in filtered:
            raise ValueError(f"Target leakage in filtered data for {doc.id}")


def training_documents(general, targets, controls, comparison, seed, epoch, epochs):
    """Insert equal-length intervention slots at the same general document boundaries."""
    if comparison not in ("matched", "addition"):
        raise ValueError("Unknown counterfactual comparison")
    rng = random.Random(f"{seed}:{epoch}:slots")
    slots = [[] for _ in range(len(general) + 1)]
    for target, control in zip(targets, controls, strict=True):
        if len(target.text) != len(control.text):
            raise ValueError(f"Unmatched token budgets for {target.id}")
        # Interpret exposures as full-document presentations over the entire run.
        for occurrence in range(epoch, target.exposures, epochs):
            slot = rng.randrange(len(slots))
            slots[slot].append((target, control, occurrence))
    baseline, skyline, schedule = [], [], []
    for i, interventions in enumerate(slots):
        for target, control, occurrence in interventions:
            baseline.append(control.text if comparison == "matched" else None)
            skyline.append(target.text)
            schedule.append({"epoch": epoch, "before_general_document": i, "occurrence": occurrence,
                             "skyline": target.id, "baseline": control.id if comparison == "matched" else None})
        if i < len(general):
            baseline.append(general[i])
            skyline.append(general[i])
    return baseline, skyline, schedule


def document_tokens(text):
    return [*encode(text), EOS]


def tokenizer_record():
    return {"format_version": 1, "tokens": list(VOCABULARY), "bos": BOS, "eos": EOS, "unknown": UNK}
