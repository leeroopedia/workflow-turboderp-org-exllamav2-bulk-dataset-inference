"""Tests for prompt formatting."""

import pytest

from src.formatting.prompt_formatter import PromptFormatter, SUPPORTED_FORMATS


class TestPromptFormatter:

    def test_supported_formats(self):
        assert "llama" in SUPPORTED_FORMATS
        assert "llama3" in SUPPORTED_FORMATS
        assert "granite" in SUPPORTED_FORMATS
        assert "chatml" in SUPPORTED_FORMATS
        assert "gemma" in SUPPORTED_FORMATS

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="Unknown prompt format"):
            PromptFormatter("invalid_format", "system")

    def test_llama_format(self):
        fmt = PromptFormatter("llama", "Be helpful.")
        result = fmt.format("Hello")
        assert "<s>[INST]" in result
        assert "<<SYS>>" in result
        assert "Be helpful." in result
        assert "Hello" in result
        assert "[/INST]" in result

    def test_llama3_format(self):
        fmt = PromptFormatter("llama3", "Be helpful.")
        result = fmt.format("Hello")
        assert "<|begin_of_text|>" in result
        assert "<|start_header_id|>system<|end_header_id|>" in result
        assert "Be helpful." in result
        assert "<|start_header_id|>user<|end_header_id|>" in result
        assert "Hello" in result
        assert "<|start_header_id|>assistant<|end_header_id|>" in result

    def test_granite_format(self):
        fmt = PromptFormatter("granite", "Be helpful.")
        result = fmt.format("Hello")
        assert "System:\nBe helpful." in result
        assert "Question:\nHello" in result
        assert "Answer:\n" in result

    def test_chatml_format(self):
        fmt = PromptFormatter("chatml", "Be helpful.")
        result = fmt.format("Hello")
        assert "<|im_start|>system" in result
        assert "Be helpful." in result
        assert "<|im_start|>user" in result
        assert "Hello" in result
        assert "<|im_start|>assistant" in result

    def test_gemma_format(self):
        fmt = PromptFormatter("gemma", "Be helpful.")
        result = fmt.format("Hello")
        assert "<bos><start_of_turn>user" in result
        assert "Hello" in result
        assert "<start_of_turn>model" in result
        # Gemma does not use system prompts in the formatted output
