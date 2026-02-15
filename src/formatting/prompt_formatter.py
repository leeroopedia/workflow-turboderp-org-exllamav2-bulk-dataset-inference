"""
Prompt formatting and stop-condition resolution for supported model families.

Each model family (Llama, Llama3, Granite, ChatML, Gemma) uses specific
delimiters and special tokens. This module wraps the formatting logic and
provides the matching stop conditions.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = ("llama", "llama3", "granite", "chatml", "gemma")


class PromptFormatter:
    """Formats raw prompts using a model-family instruct template.

    Args:
        prompt_format: One of ``"llama"``, ``"llama3"``, ``"granite"``,
            ``"chatml"``, ``"gemma"``.
        system_prompt: System prompt prepended to every request.
    """

    def __init__(self, prompt_format: str, system_prompt: str) -> None:
        if prompt_format not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unknown prompt format '{prompt_format}'. "
                f"Supported: {SUPPORTED_FORMATS}"
            )
        self.prompt_format = prompt_format
        self.system_prompt = system_prompt

    def format(self, user_prompt: str) -> str:
        """Apply the instruct template to a user prompt.

        Args:
            user_prompt: Raw user prompt text.

        Returns:
            Fully formatted prompt string with special-token markers.
        """
        sp = self.system_prompt
        p = user_prompt

        if self.prompt_format == "llama":
            return f"<s>[INST] <<SYS>>\n{sp}\n<</SYS>>\n\n{p} [/INST]"

        if self.prompt_format == "llama3":
            return (
                f"<|begin_of_text|>"
                f"<|start_header_id|>system<|end_header_id|>\n\n"
                f"{sp}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n"
                f"{p}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            )

        if self.prompt_format == "granite":
            return (
                f"System:\n{sp}\n\n"
                f"Question:\n{p}\n\n"
                f"Answer:\n"
            )

        if self.prompt_format == "chatml":
            return (
                f"<|im_start|>system\n"
                f"{sp}<|im_end|>\n"
                f"<|im_start|>user\n"
                f"{p}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        if self.prompt_format == "gemma":
            return (
                f"<bos><start_of_turn>user\n"
                f"{p}<end_of_turn>\n"
                f"<start_of_turn>model\n"
            )

        # Unreachable due to __init__ validation, but keeps the type checker happy
        raise ValueError(f"Unhandled format: {self.prompt_format}")  # pragma: no cover

    def get_stop_conditions(self, tokenizer: Any) -> list[int | str]:
        """Return stop conditions (token IDs or strings) for the format.

        Args:
            tokenizer: An ``ExLlamaV2Tokenizer`` instance.

        Returns:
            List of stop token IDs and/or sentinel strings.
        """
        if self.prompt_format == "llama":
            return [tokenizer.eos_token_id]

        if self.prompt_format == "llama3":
            return [tokenizer.single_id("<|eot_id|>")]

        if self.prompt_format == "granite":
            return [tokenizer.eos_token_id, "\n\nQuestion:"]

        if self.prompt_format == "chatml":
            return [tokenizer.eos_token_id, "<|im_end|>"]

        if self.prompt_format == "gemma":
            return [tokenizer.eos_token_id, "<end_of_turn>"]

        raise ValueError(f"Unhandled format: {self.prompt_format}")  # pragma: no cover
