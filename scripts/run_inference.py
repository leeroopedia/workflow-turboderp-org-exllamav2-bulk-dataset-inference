#!/usr/bin/env python3
"""
Bulk Dataset Inference with ExLlamaV2

Process a large dataset of prompts through a quantized language model
using ExLlamaV2's Dynamic Generator for maximum throughput.

Usage:
    python scripts/run_inference.py --config config/default.yaml
    python scripts/run_inference.py --config config/default.yaml --model_dir /path/to/model
    python scripts/run_inference.py --help
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exllamav2.generator import ExLlamaV2Sampler

from src.data.loader import load_dataset_rows
from src.formatting.prompt_formatter import PromptFormatter
from src.inference.engine import InferenceEngine
from src.utils.config import apply_overrides, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Override model directory from config",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset name/path from config",
    )
    parser.add_argument(
        "--prompt_format",
        type=str,
        default=None,
        choices=["llama", "llama3", "granite", "chatml", "gemma"],
        help="Override prompt format from config",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Override max rows from config",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Override output file path from config",
    )
    parser.add_argument(
        "--cache_size",
        type=int,
        default=None,
        help="Override KV-cache token budget from config",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    cfg = load_config(args.config)

    # Apply CLI overrides
    overrides: dict[str, object] = {}
    if args.model_dir:
        overrides["model.model_dir"] = args.model_dir
    if args.dataset:
        overrides["dataset.name"] = args.dataset
    if args.prompt_format:
        overrides["prompt.format"] = args.prompt_format
    if args.max_rows is not None:
        overrides["dataset.max_rows"] = args.max_rows
    if args.output:
        overrides["output.file"] = args.output
    if args.cache_size is not None:
        overrides["engine.cache_size"] = args.cache_size
    if overrides:
        apply_overrides(cfg, overrides)

    # Extract config sections
    model_dir = cfg["model"]["model_dir"]
    ds_cfg = cfg["dataset"]
    prompt_cfg = cfg["prompt"]
    gen_cfg = cfg["generation"]
    engine_cfg = cfg["engine"]
    out_cfg = cfg["output"]

    # --- Step 1: Model & Generator Setup ---
    logger.info("Step 1: Loading model and initializing generator")
    engine = InferenceEngine(
        model_dir=model_dir,
        cache_size=engine_cfg["cache_size"],
        max_batch_size=engine_cfg["max_batch_size"],
        max_q_size=engine_cfg["max_q_size"],
    )
    engine.load()

    # --- Step 2: Dataset Loading ---
    logger.info("Step 2: Loading dataset")
    rows = load_dataset_rows(
        ds_name=ds_cfg["name"],
        column=ds_cfg["column"],
        category=ds_cfg.get("category"),
        split=ds_cfg.get("split", "test"),
        max_rows=ds_cfg.get("max_rows"),
    )

    logger.info("Dataset preview (first 5 rows):")
    for i, row in enumerate(rows[:5]):
        logger.info("  [%d] %s", i, row[ds_cfg["column"]][:120])

    # --- Step 3: Prompt Formatting ---
    logger.info("Step 3: Formatting prompts")
    formatter = PromptFormatter(
        prompt_format=prompt_cfg["format"],
        system_prompt=prompt_cfg["system_prompt"],
    )

    prompts: list[tuple[int, str]] = []
    for idx, row in enumerate(rows):
        formatted = formatter.format(row[ds_cfg["column"]])
        prompts.append((idx, formatted))

    # --- Step 4: Job Enqueueing ---
    logger.info("Step 4: Enqueueing %d jobs", len(prompts))
    gen_settings = ExLlamaV2Sampler.Settings(
        token_repetition_penalty=gen_cfg.get("token_repetition_penalty", 1.0),
        temperature=gen_cfg.get("temperature", 1.0),
        top_k=gen_cfg.get("top_k", 0),
        top_p=gen_cfg.get("top_p", 0.6),
    )
    stop_conditions = formatter.get_stop_conditions(engine.tokenizer)

    def enqueue_progress(current: int, total: int) -> None:
        logger.info("  Enqueued %d / %d", current, total)

    engine.enqueue_jobs(
        prompts=prompts,
        gen_settings=gen_settings,
        max_new_tokens=gen_cfg.get("max_new_tokens", 768),
        stop_conditions=stop_conditions,
        progress_callback=enqueue_progress,
    )

    # --- Step 5: Result Collection ---
    logger.info("Step 5: Generating responses")
    completions = engine.run()

    # --- Step 6: Output Persistence ---
    logger.info("Step 6: Saving results")
    output_path = out_cfg["file"]
    output_format = out_cfg.get("format", "json")

    # Build ordered output: list of {prompt, completion} dicts
    output_data = []
    for idx, row in enumerate(rows):
        output_data.append({
            "index": idx,
            "prompt": row[ds_cfg["column"]],
            "completion": completions.get(idx, ""),
        })

    if output_format == "jsonl":
        with open(output_path, "w", encoding="utf-8") as f:
            for entry in output_data:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info("Saved %d completions to %s", len(output_data), output_path)
    logger.info("Done.")


if __name__ == "__main__":
    main()
