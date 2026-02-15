"""
Inference engine: model loading, job management, and result collection.

Wraps ExLlamaV2's Dynamic Generator to provide a high-level API for
bulk dataset inference with concurrent batching.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from exllamav2 import ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Config, ExLlamaV2Tokenizer
from exllamav2.generator import (
    ExLlamaV2DynamicGenerator,
    ExLlamaV2DynamicJob,
    ExLlamaV2Sampler,
)

logger = logging.getLogger(__name__)


@dataclass
class JobResult:
    """Container for a single completed inference job."""

    identifier: int
    prompt: str
    completion: str
    tokens_generated: int
    time_enqueued: float
    time_prefill: float
    time_generate: float


class InferenceEngine:
    """High-throughput batch inference engine built on ExLlamaV2.

    Manages the full lifecycle: model loading, job enqueueing, result
    collection, and throughput tracking.

    Args:
        model_dir: Path to the EXL2/GPTQ quantized model directory.
        cache_size: Total KV-cache token budget.
        max_batch_size: Maximum concurrent sequences.
        max_q_size: Tokens evaluated per sequence per iteration.
    """

    def __init__(
        self,
        model_dir: str,
        cache_size: int = 102400,
        max_batch_size: int = 1024,
        max_q_size: int = 1,
    ) -> None:
        self.model_dir = model_dir
        self.cache_size = cache_size
        self.max_batch_size = max_batch_size
        self.max_q_size = max_q_size

        self.model: ExLlamaV2 | None = None
        self.tokenizer: ExLlamaV2Tokenizer | None = None
        self.generator: ExLlamaV2DynamicGenerator | None = None

    def load(self) -> None:
        """Load the model, allocate cache, and initialize the generator."""
        logger.info("Loading model from %s", self.model_dir)

        config = ExLlamaV2Config(self.model_dir)
        model = ExLlamaV2(config)
        cache = ExLlamaV2Cache(model, max_seq_len=self.cache_size, lazy=True)

        logger.info("Loading weights with autosplit...")
        model.load_autosplit(cache, progress=True)

        tokenizer = ExLlamaV2Tokenizer(config)

        generator = ExLlamaV2DynamicGenerator(
            model=model,
            cache=cache,
            tokenizer=tokenizer,
            max_batch_size=self.max_batch_size,
            max_q_size=self.max_q_size,
        )

        self.model = model
        self.tokenizer = tokenizer
        self.generator = generator
        logger.info("Model loaded and generator ready")

    def enqueue_jobs(
        self,
        prompts: list[tuple[int, str]],
        gen_settings: ExLlamaV2Sampler.Settings,
        max_new_tokens: int,
        stop_conditions: list[int | str],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> None:
        """Tokenize and enqueue prompts as DynamicJobs.

        Args:
            prompts: List of ``(identifier, formatted_prompt)`` tuples.
            gen_settings: Sampling settings applied to every job.
            max_new_tokens: Maximum tokens to generate per response.
            stop_conditions: Stop token IDs or sentinel strings.
            progress_callback: Optional ``(current, total)`` callback.
        """
        if self.generator is None or self.tokenizer is None:
            raise RuntimeError("Engine not loaded. Call load() first.")

        total = len(prompts)
        logger.info("Enqueueing %d jobs...", total)

        for i, (identifier, formatted_prompt) in enumerate(prompts):
            input_ids = self.tokenizer.encode(
                formatted_prompt, encode_special_tokens=True
            )
            job = ExLlamaV2DynamicJob(
                input_ids=input_ids,
                gen_settings=gen_settings,
                max_new_tokens=max_new_tokens,
                identifier=identifier,
                stop_conditions=stop_conditions,
            )
            self.generator.enqueue(job)

            if progress_callback and ((i + 1) % 1000 == 0 or (i + 1) == total):
                progress_callback(i + 1, total)

    def run(
        self,
        on_completion: Callable[[JobResult], None] | None = None,
    ) -> dict[int, str]:
        """Run the generation loop until all jobs complete.

        Args:
            on_completion: Optional callback invoked for each completed job.

        Returns:
            Dict mapping job identifier to completed response text.
        """
        if self.generator is None:
            raise RuntimeError("Engine not loaded. Call load() first.")

        completions: dict[int, str] = {}
        num_completions = 0
        num_tokens = 0
        time_begin = time.time()

        while self.generator.num_remaining_jobs():
            results = self.generator.iterate()

            # Count active batch size for throughput tracking
            active_ids = set(r["identifier"] for r in results)
            num_tokens += len(active_ids)

            for result in results:
                if not result["eos"]:
                    continue

                idx = result["identifier"]
                response = result["full_completion"]
                completions[idx] = response
                num_completions += 1

                elapsed = time.time() - time_begin
                rpm = num_completions / (elapsed / 60) if elapsed > 0 else 0
                tps = num_tokens / elapsed if elapsed > 0 else 0

                logger.info(
                    "Completed %d | batch=%d | %.1f completions/min | %.1f tok/s",
                    num_completions,
                    len(active_ids),
                    rpm,
                    tps,
                )

                if on_completion:
                    job_result = JobResult(
                        identifier=idx,
                        prompt="",
                        completion=response,
                        tokens_generated=result.get("new_tokens", 0),
                        time_enqueued=result.get("time_enqueued", 0.0),
                        time_prefill=result.get("time_prefill", 0.0),
                        time_generate=result.get("time_generate", 0.0),
                    )
                    on_completion(job_result)

        elapsed_total = time.time() - time_begin
        logger.info(
            "All %d jobs completed in %.1fs (%.1f completions/min)",
            num_completions,
            elapsed_total,
            num_completions / (elapsed_total / 60) if elapsed_total > 0 else 0,
        )
        return completions
