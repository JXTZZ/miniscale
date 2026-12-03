from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
from pathlib import Path


DEFAULT_TOKENIZER_PATH = Path(__file__).resolve().parent
DEFAULT_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


class HuggingFaceTokenizer:
    """Adapter for a local Hugging Face fast-tokenizer directory."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        from transformers import AutoTokenizer

        path = Path(tokenizer_path)
        self.model_path = path.parent if path.is_file() else path
        self.processor = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.pad_token_id = self._required_id("pad_token_id")
        self.bos_token_id = self._required_id("bos_token_id")
        self.eos_token_id = self._required_id("eos_token_id")
        self.unk_token_id = self._required_id("unk_token_id")
        self.vocab_size = len(self.processor)

    def _required_id(self, name: str) -> int:
        value = getattr(self.processor, name)
        if value is None:
            raise ValueError(f"Hugging Face tokenizer must define {name}")
        return int(value)

    @staticmethod
    def _parse_json_value(value: object) -> object:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
        ids = list(self.processor.encode(text, add_special_tokens=False))
        if bos and (not ids or ids[0] != self.bos_token_id):
            ids.insert(0, self.bos_token_id)
        if eos and (not ids or ids[-1] != self.eos_token_id):
            ids.append(self.eos_token_id)
        return ids

    def encode_batch(self, texts: Sequence[str], *, bos: bool = False, eos: bool = False) -> list[list[int]]:
        encoded = self.processor(
            list(texts),
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        rows: list[list[int]] = []
        for raw_ids in encoded:
            ids = [int(token_id) for token_id in raw_ids]
            if bos and (not ids or ids[0] != self.bos_token_id):
                ids.insert(0, self.bos_token_id)
            if eos and (not ids or ids[-1] != self.eos_token_id):
                ids.append(self.eos_token_id)
            rows.append(ids)
        return rows

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        return self.processor.decode(
            [int(token_id) for token_id in ids],
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def convert_ids_to_tokens(self, ids: Iterable[int]) -> list[str]:
        tokens = self.processor.convert_ids_to_tokens([int(token_id) for token_id in ids])
        return [str(token) for token in tokens]

    def format_messages(self, messages: Sequence[dict[str, object]], *, generation_prompt: bool = False) -> str:
        prepared: list[dict[str, object]] = []
        tools: object | None = None
        for raw_message in messages:
            message = dict(raw_message)
            raw_tools = message.pop("tools", None)
            if message.get("role") == "system" and raw_tools:
                tools = self._parse_json_value(raw_tools)
            if message.get("tool_calls"):
                message["tool_calls"] = self._parse_json_value(message["tool_calls"])
            message["content"] = message.get("content") or ""
            prepared.append(message)
        kwargs: dict[str, object] = {
            "tokenize": False,
            "add_generation_prompt": generation_prompt,
            "open_thinking": False,
        }
        if tools is not None:
            kwargs["tools"] = tools
        rendered = self.processor.apply_chat_template(prepared, **kwargs)
        if not isinstance(rendered, str):
            raise TypeError("chat template must render text when tokenize=False")
        return rendered

    def format_tool_observation(self, observation: str, *, assistant_closed: bool = False) -> str:
        close_assistant = "" if assistant_closed else f"{self.processor.eos_token}\n"
        return (
            f"{close_assistant}<|im_start|>user\n<tool_response>\n{observation}\n"
            "</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


def load_tokenizer(tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH) -> HuggingFaceTokenizer:
    """Load a local Hugging Face tokenizer directory or its tokenizer.json."""

    path = Path(tokenizer_path)
    if path.is_dir() or path.name == "tokenizer.json":
        return HuggingFaceTokenizer(path)
    raise ValueError(f"expected a Hugging Face tokenizer directory or tokenizer.json: {path}")
