"""Streaming pretraining and shared language-model batches."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from functools import partial
import hashlib
import json
from pathlib import Path
import random

from torch import Tensor
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import get_worker_info, IterableDataset

from model.tokenizer import HuggingFaceTokenizer


DEFAULT_PRETRAIN_DATA = Path("dataset/pretrain_t2t_mini.jsonl")


def is_validation_text(text: str, validation_fraction: float) -> bool:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    bucket = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big") / 2**64
    return bucket < validation_fraction


def iter_jsonl(path: str | Path) -> Iterator[dict[str, object]]:
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            yield value


def _worker_rows(path: str | Path) -> Iterator[dict[str, object]]:
    worker = get_worker_info()
    for index, row in enumerate(iter_jsonl(path)):
        if worker is None or index % worker.num_workers == worker.id:
            yield row


class JsonlPretrainDataset(IterableDataset[dict[str, Tensor]]):
    def __init__(
        self,
        path: str | Path,
        tokenizer: HuggingFaceTokenizer,
        sequence_length: int,
        *,
        split: str = "all",
        validation_fraction: float = 0.005,
        shuffle_buffer_size: int = 0,
        seed: int = 42,
    ) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.split = split
        self.validation_fraction = validation_fraction
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._iteration = 0
        if split not in {"all", "train", "validation"}:
            raise ValueError("split must be 'all', 'train', or 'validation'")
        if not 0 <= validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
        if shuffle_buffer_size < 0:
            raise ValueError("shuffle_buffer_size must be non-negative")

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        iteration = self._iteration
        self._iteration += 1
        examples = self._iter_packed_examples()
        if self.shuffle_buffer_size <= 1:
            yield from examples
            return

        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        rng = random.Random(self.seed + iteration * 1_000_003 + worker_id)
        buffer: list[dict[str, Tensor]] = []
        for example in examples:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(example)
                continue
            index = rng.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = example
        while buffer:
            index = rng.randrange(len(buffer))
            selected = buffer[index]
            buffer[index] = buffer[-1]
            buffer.pop()
            yield selected

    def _iter_packed_examples(self) -> Iterator[dict[str, Tensor]]:
        buffer: list[int] = []
        target_length = self.sequence_length
        for row in _worker_rows(self.path):
            text = row.get("text")
            if not isinstance(text, str) or not text:
                continue
            if self.split != "all":
                is_validation = is_validation_text(text, self.validation_fraction)
                if (self.split == "validation") != is_validation:
                    continue
            buffer.extend(self.tokenizer.encode(text, bos=True, eos=True))
            while len(buffer) >= target_length:
                ids = torch.tensor(buffer[:target_length], dtype=torch.long)
                # Retain the final token as the first context token of the next
                # block, so the boundary next-token target is not discarded.
                del buffer[: self.sequence_length - 1]
                yield {"input_ids": ids, "labels": ids.clone()}


def collate_lm_batch(examples: Sequence[dict[str, Tensor]], pad_token_id: int = 0) -> dict[str, Tensor]:
    input_rows = [example["input_ids"] for example in examples]
    label_rows = [example["labels"] for example in examples]
    masks = [torch.ones_like(example["input_ids"]) for example in examples]
    return {
        "input_ids": pad_sequence(input_rows, batch_first=True, padding_value=pad_token_id),
        "labels": pad_sequence(label_rows, batch_first=True, padding_value=-100),
        "attention_mask": pad_sequence(masks, batch_first=True, padding_value=0),
    }


def reservoir_sample_lm_batches(
    examples: Iterable[dict[str, Tensor]],
    *,
    batch_size: int,
    batches: int,
    pad_token_id: int,
    seed: int,
    collate=None,
) -> list[dict[str, Tensor]]:
    """Build a deterministic fixed validation set sampled across a full stream."""

    if batch_size < 1 or batches < 1:
        raise ValueError("batch_size and batches must be positive")
    capacity = batch_size * batches
    rng = random.Random(seed)
    reservoir: list[dict[str, Tensor]] = []
    for index, example in enumerate(examples):
        if index < capacity:
            reservoir.append(example)
            continue
        replacement = rng.randrange(index + 1)
        if replacement < capacity:
            reservoir[replacement] = example
    if not reservoir:
        raise ValueError("validation corpus produced no packed examples")
    rng.shuffle(reservoir)
    collate = collate or partial(collate_lm_batch, pad_token_id=pad_token_id)
    return [
        collate(reservoir[start : start + batch_size])
        for start in range(0, len(reservoir), batch_size)
    ]


def sample_indexed_batches(
    dataset,
    *,
    collate=collate_lm_batch,
    batch_size: int,
    batches: int,
    pad_token_id: int,
    seed: int,
):
    if batch_size < 1 or batches < 1:
        raise ValueError("batch_size and batches must be positive")
    if not len(dataset):
        raise ValueError("validation split is empty")
    capacity = min(len(dataset), batch_size * batches)
    selected = random.Random(seed).sample(range(len(dataset)), capacity)
    return [
        collate(
            [dataset[index] for index in selected[start : start + batch_size]],
            pad_token_id,
        )
        for start in range(0, capacity, batch_size)
    ]
