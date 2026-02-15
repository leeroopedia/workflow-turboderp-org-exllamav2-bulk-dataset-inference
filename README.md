# ExLlamaV2 Bulk Dataset Inference

> Process thousands of prompts through a quantized LLM at maximum GPU throughput using ExLlamaV2's concurrent batching engine.

## Overview

### What is this?

A pipeline for running a large dataset of prompts through a quantized language model in bulk. Instead of processing prompts one at a time, it uses ExLlamaV2's Dynamic Generator to run hundreds of sequences concurrently, automatically managing GPU memory, KV-cache allocation, and job scheduling.

### Why use this?

Running inference on large prompt datasets sequentially wastes GPU capacity -- most of the time the GPU is waiting for memory transfers or sitting idle between requests. This workflow saturates the GPU by overlapping prefill and generation across many sequences simultaneously, using paged KV-cache to fit as many concurrent jobs as VRAM allows.

### When to use this?

Use this when you have a batch of prompts (hundreds to tens of thousands) and need responses generated offline. Common scenarios:

**Example use cases:**
- Synthetic data generation from instruction datasets
- Batch evaluation of model responses across a benchmark
- Dataset augmentation with LLM-generated completions
- Bulk question answering over a knowledge corpus

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (recommended: 24 GB+ VRAM)
- An EXL2 or GPTQ quantized model (e.g., Llama 3 8B Instruct at 6.0 bpw)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-turboderp-org-exllamav2-bulk-dataset-inference.git
cd workflow-turboderp-org-exllamav2-bulk-dataset-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Edit config/default.yaml to set your model path, then:
python scripts/run_inference.py --config config/default.yaml

# Or override settings via CLI:
python scripts/run_inference.py \
    --config config/default.yaml \
    --model_dir /path/to/llama3-8b-instruct-exl2/6.0bpw \
    --max_rows 100 \
    --output results.json
```

---

## Project Structure

```
workflow-turboderp-org-exllamav2-bulk-dataset-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml             # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py            # Dataset loading with local caching
│   ├── formatting/
│   │   ├── __init__.py
│   │   └── prompt_formatter.py  # Instruct templates and stop conditions
│   ├── inference/
│   │   ├── __init__.py
│   │   └── engine.py            # Model loading, job queue, result collection
│   └── utils/
│       ├── __init__.py
│       ├── config.py            # YAML config loading with CLI overrides
│       └── metrics.py           # Throughput tracking
├── scripts/
│   └── run_inference.py         # Main entry point
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_data_loader.py
    ├── test_formatting.py
    └── test_metrics.py
```

**Why this structure?** This is a batch data-processing pipeline with a clear linear flow: load data, format prompts, run inference, save results. The `src/` modules separate these concerns so each stage can be tested and modified independently. The `config/` directory externalizes all tunable parameters, and `scripts/` provides a single CLI entry point.

---

## Configuration

All settings live in `config/default.yaml`. CLI arguments override config values.

### Key Parameters

| Parameter | Config Path | Description | Default |
|-----------|-------------|-------------|---------|
| Model directory | `model.model_dir` | Path to EXL2/GPTQ model | (required) |
| Dataset | `dataset.name` | HuggingFace name or local file | `alespalla/chatbot_instruction_prompts` |
| Dataset column | `dataset.column` | Column containing prompts | `prompt` |
| Max rows | `dataset.max_rows` | Limit rows processed | `10000` |
| Prompt format | `prompt.format` | Template: llama, llama3, granite, chatml, gemma | `llama3` |
| System prompt | `prompt.system_prompt` | System instruction | `You are a helpful AI assistant.` |
| Max tokens | `generation.max_new_tokens` | Max response length | `768` |
| Temperature | `generation.temperature` | Sampling temperature | `1.0` |
| Top-p | `generation.top_p` | Nucleus sampling | `0.6` |
| Cache size | `engine.cache_size` | KV-cache token budget | `102400` |
| Max batch size | `engine.max_batch_size` | Concurrent sequences | `1024` |
| Output file | `output.file` | Results destination | `output_completions.json` |
| Output format | `output.format` | `json` or `jsonl` | `json` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows six stages:

1. **Model & Generator Setup** -- Loads the quantized model, allocates a KV-cache sized to your GPU, and initializes the Dynamic Generator with paged attention and a large batch limit.

2. **Dataset Loading** -- Fetches the prompt dataset from HuggingFace Hub (or a local file). Downloads are cached locally in `dataset_cache/` so subsequent runs skip the network call.

3. **Prompt Formatting** -- Wraps each raw prompt in the appropriate instruct template (Llama 3, ChatML, etc.) with system prompt and special token delimiters.

4. **Job Enqueueing** -- Creates a `DynamicJob` for each formatted prompt with sampling settings and stop conditions, then enqueues all jobs. The generator starts processing immediately.

5. **Result Collection** -- Iterates the generator until every job completes. The generator dynamically schedules prefill and decode across all active sequences, maximizing GPU utilization.

6. **Output Persistence** -- Writes all prompt-completion pairs to JSON or JSONL, preserving the original dataset ordering.

### Advanced Options

```bash
# Use greedy decoding
# (edit config/default.yaml: generation.temperature: 0.0, generation.top_k: 1)

# Process a local JSONL file instead of HuggingFace
python scripts/run_inference.py --config config/default.yaml \
    --dataset /path/to/prompts.jsonl

# Output as JSONL for streaming post-processing
# (edit config/default.yaml: output.format: jsonl)
```

### Tuning Cache Size

The `engine.cache_size` parameter controls the total token budget shared across all concurrent sequences. Larger values allow more jobs to run simultaneously:

| GPU VRAM | Model Size | Suggested `cache_size` |
|----------|------------|------------------------|
| 24 GB    | 8B (6 bpw) | 100,000 - 120,000     |
| 48 GB    | 8B (6 bpw) | 200,000+              |
| 24 GB    | 70B (3 bpw)| 20,000 - 40,000       |

If you see out-of-memory errors, reduce `cache_size` until the pipeline runs stably.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

Tests cover prompt formatting, config loading, data loading, and metrics tracking. The inference engine tests require a GPU and model, so they are not included in the unit test suite.

---

## References

- [ExLlamaV2 repository](https://github.com/turboderp/exllamav2) -- The underlying inference engine
- [Dynamic Generator documentation](https://github.com/turboderp/exllamav2/blob/master/doc/dynamic.md) -- Detailed guide to the job-based generation API
- [ExLlamaV2 bulk_inference.py example](https://github.com/turboderp/exllamav2/blob/master/examples/bulk_inference.py) -- Reference implementation this workflow is based on

---

## License

MIT
