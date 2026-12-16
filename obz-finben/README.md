# Llama 3 8B on FinBen: evaluation and serving benchmark

Inference code to score **Llama 3 8B** (base, or with a LoRA adapter) on three financial tasks from the [FinBen](https://arxiv.org/abs/2402.12659) benchmark with FinBen's own prompts and metrics, and to compare its serving latency, throughput and cost with Claude on Amazon Bedrock.

We fine-tuned Llama 3 8B in two ways: full fine-tuning (all 8.03B weights) and LoRA rank 16 (41.9M weights, 0.52%). This repository contains the evaluation and serving code only; the fine-tuning code and the fine-tuned weights are not included.

Both fine-tuned models score higher than Llama 2 70B, a model 8.75 times larger, on all three tasks. LoRA matches full fine-tuning. Served on one GPU, the LoRA model answers 7 to 12 times faster than Claude Haiku 5.5 and Claude Sonnet 5.5 one request at a time (3 to 5 times faster with 32 at once), and scores higher on all three tasks.

Built by the Centre of Applied AI Excellence at OneByZero (OBZ).
Authors: Trevor Tan, Anupam Purwar.

## Results

Test split, FinBen scoring. Our scores are the mean ± standard deviation of 3 seeds. Llama, GPT-4 and FinMA scores come from the main results table (Table 3) of the FinBen paper, rounded to 2 decimals.

| Model | FPB F1 | FiQA-SA F1 | Headlines AvgF1 |
| --- | --- | --- | --- |
| Llama 3 8B, not fine-tuned | 0.52 | 0.70 | 0.60 |
| Llama 2 70B, not fine-tuned | 0.73 | 0.83 | 0.63 |
| GPT-4, not fine-tuned | 0.78 | 0.80 | 0.86 |
| Claude Haiku 5.5, not fine-tuned (our run, first-word scoring) | 0.80 | 0.78 | 0.80 |
| Claude Sonnet 5.5, not fine-tuned (our run, first-word scoring) | 0.83 | 0.81 | 0.78 |
| FinMA 7B (instruction-tuned on these datasets) | 0.88 | 0.79 | 0.97 |
| **Llama 3 8B, full fine-tune (ours)** | **0.873 ± 0.007** | **0.865 ± 0.021** | **0.980 ± 0.001** |
| **Llama 3 8B, LoRA r16 (ours)** | **0.877 ± 0.004** | **0.875 ± 0.019** | **0.979 ± 0.001** |

FinMA 7B is the closest like-for-like comparison, because it is also a Llama-based model trained on these datasets' training data. Both of our models lead it on FiQA-SA and Headlines and trail it slightly on FPB (by 0.007 for full fine-tuning and 0.003 for LoRA).

The Claude models were sent the same raw FinBen prompts through Amazon Bedrock, with no fine-tuning and no thinking. They often answer with the label in markdown followed by an explanation, so we score only the first word of each answer (`scripts/serving_rescore.py`). FinBen's strict scoring gives them lower scores: 0.77 / 0.76 / 0.80 for Haiku and 0.45 / 0.78 / 0.78 for Sonnet. Our models answer in one word, so both scorings give them the same result.

### Serving: latency, throughput and cost

The LoRA model (seed 1) was served with vLLM on one L40S GPU and compared with Claude Haiku 5.5 and Claude Sonnet 5.5 on Amazon Bedrock. All three were called by the same client (`scripts/serving_bench.py`), from the same AWS region (us-west-2), on 15 Dec 2026. Latency covers a fixed sample of 300 test prompts sent one at a time, 8 at once and 32 at once. Accuracy uses the full test sets (21,752 prompts, sent 32 at once). There were no errors.

| | LoRA 8B on 1 × L40S | Claude Haiku 5.5 | Claude Sonnet 5.5 |
| --- | --- | --- | --- |
| Median latency, 1 / 8 / 32 at once | 0.076 / 0.115 / 0.183 s | 0.545 / 0.540 / 0.526 s | 0.884 / 0.880 / 0.884 s |
| 95th percentile latency, 1 at once | 0.077 s | 0.939 s | 1.297 s |
| Requests per second, 32 at once | 168 | 51 | 34 |
| Tokens per request, in / out | 52 / 2 | 87 / 5 | 87 / 17 |
| Cost per 1,000 requests | $0.0031 (32 at once) | $0.011 | $0.34 |

- **Cost.** Claude costs come from tokens used and Anthropic's list prices per million tokens: Haiku 5.5 $0.10 in / $0.50 out; Sonnet 5.5 $2 in / $10 out. The LoRA cost is the g6e.xlarge on-demand price ($1.861 / h) divided by the measured throughput, so it holds only while the GPU is busy. At one request at a time it is $0.039 per 1,000.
- **Break-even.** A dedicated GPU is cheaper than Sonnet above about 1.5 requests per second, and cheaper than Haiku above about 46.
- **Token counts.** Claude counts more input tokens for the same prompt: its tokenizer differs from Llama 3's, and Bedrock adds message formatting.

## Tasks and data

| Dataset | Task | Val | Test | Metric |
| --- | --- | --- | --- | --- |
| FPB (Financial PhraseBank) | Sentiment of a sentence from financial news | 776 | 970 | Weighted F1 |
| FiQA-SA | Sentiment of a financial post or headline | 188 | 235 | Weighted F1 |
| Headlines | Yes / no questions about gold-market headlines (9 question types) | 10,269 | 20,547 | AvgF1 |

- The code loads only the Val and Test splits, exactly as published in FinBen. It downloads public copies from Hugging Face: `ChanceFocus/en-fpb`, `ChanceFocus/flare-fiqasa` and `ChanceFocus/flare-headlines`. When we checked on 9 Dec 2026, every split was row-for-row identical (same SHA-256) to FinBen's current gated datasets (`TheFinAI/en-fpb`, `TheFinAI/en-fiqasa`, `TheFinAI/en-headlines`).
- Prompts are used as-is, with no chat template. The model answers in one word.
- **Data terms.** This repository contains no data. The datasets have their own terms, which you must check before use. The original releases are licensed as follows:
  - FPB: CC BY-NC-SA 3.0
  - Headlines: CC BY-NC-ND 4.0
  - FiQA-SA: no licence stated

  The first two are non-commercial.

## Evaluation settings

| Setting | Value |
| --- | --- |
| Base model | `meta-llama/Meta-Llama-3-8B` (base, not Instruct); optionally a LoRA adapter on top |
| Prompt | FinBen's raw `query` field, no chat template, no system prompt |
| Decoding | Greedy, vLLM; at most 1,024 new tokens for FPB and FiQA-SA (as in FinBen), 32 for Headlines |
| Scoring | FinBen's metric code (`ftfb/metrics.py`) |

We use the base model because FinBen's Table 3 row matches it: our untrained rerun scores 0.51 on FPB against 0.52 reported. The Instruct model scores lower on the same raw prompts (0.28 on FPB).

## Repository layout

```
ftfb/
  data.py           load the Val and Test splits of the 3 datasets
  evaluate.py       generate answers with vLLM and score them, one process per GPU
  metrics.py        FinBen's metric code, copied line by line from PIXIU
scripts/
  setup_env.sh      one-off: Python environment from requirements.lock
  workspace.sh      where everything is written (default ~/ft_workspace); sourced by the other scripts
  baseline.sh       score a model on the full test sets
  eval.sh           score a model (optionally with --lora <adapter dir>) on all visible GPUs
  upload.sh         optional copy of results to S3 (off unless FTFB_S3_URI is set)
  env_snapshot.sh   record package versions and GPU details next to each run
  serving_run.sh    serving comparison: LoRA model on vLLM against Claude on Amazon Bedrock
  serving_bench.py  latency, throughput, tokens and accuracy for one model
  serving_rescore.py  strict and first-word scores and cost per 1,000 requests
tests/              quick checks (CPU only; see below)
requirements.lock   exact package versions used for the reported results
```

## Quick start

On a Linux machine with NVIDIA GPUs and a Hugging Face account that has accepted the [Llama 3 licence](https://huggingface.co/meta-llama/Meta-Llama-3-8B):

```bash
git clone https://github.com/1by0ai/obz-ai.git
cd obz-ai/obz-finben

# once: create the Python environment (in ~/ft_workspace/venv) and log in to Hugging Face
bash scripts/setup_env.sh
source ~/ft_workspace/venv/bin/activate
hf auth login

# score the untrained model on the full test sets
bash scripts/baseline.sh meta-llama/Meta-Llama-3-8B llama3-8b-base

# score a model with your own LoRA adapter
bash scripts/eval.sh meta-llama/Meta-Llama-3-8B ~/ft_workspace/outputs/my_adapter --lora /path/to/adapter
```

To repeat the serving comparison, you need AWS credentials that can call Claude Haiku 5.5 and Sonnet 5.5 on Amazon Bedrock. These requests are billed to your account. The Bedrock client needs `boto3` (`uv pip install boto3`).

```bash
ADAPTER=/path/to/adapter REGION=us-west-2 bash scripts/serving_run.sh
python -m scripts.serving_rescore ~/ft_workspace/outputs/serving prices.json
```

Here `prices.json` maps each run to its price, for example `{"haiku55": {"usd_per_mtok_in": 0.1, "usd_per_mtok_out": 0.5}, "llama3_8b_lora": {"usd_per_hour": 1.861}}`.

## Quick checks

The tests in `tests/` run on a laptop CPU in about a minute, with no GPU and no model weights. They check:

- the metric code on hand-checked inputs
- dataset split sizes and prompt format
- the serving benchmark, against fake backends
- the syntax of every shell script

Run them with:

```bash
cd obz-finben
pip install -r requirements-dev.txt   # or: uv run --with-requirements requirements-dev.txt pytest
ruff check . && pytest -q
```

Some checks run only when their inputs are available:

- **With `FTFB_RESULTS_DIR=<outputs folder>`:** every saved `predictions.jsonl` is re-scored and must match its `metrics.json`.
- **With `FTFB_BENCH_DIR=<serving folder>`:** the serving `comparison.json` is rebuilt and must match.

## Caveats

- **Headlines baseline.** Answering "No" to every question scores 0.600, and the untrained model almost never outputs exactly "Yes". Part of the large Headlines gain therefore comes from learning the answer format.
- **FiQA-SA baseline.** Our untrained rerun scores 0.514, which is 0.19 below the paper's 0.70. We have not found the cause, so all comparisons use the paper's higher value.
- **Rounding.** Paper values are rounded to 2 decimals.
- **Small test set.** FiQA-SA has only 235 test rows, so one answer moves F1 by about 0.004. Seeds range from 0.840 to 0.878.
- **Comparison models.** Llama 2 70B and GPT-4 in FinBen's table are from 2023. We scored Claude Haiku 5.5 and Sonnet 5.5 ourselves, zero-shot and with first-word scoring. Other current models (for example GPT or Gemini) have not been run through this pipeline.
- **Serving.** Latency was measured from one region on one day; API latency varies over time. GPU cost per request assumes the GPU is kept busy.
- **Task difficulty.** These are three short classification tasks. The results do not say how the method performs on harder financial work such as numerical reasoning over filings.

## Roadmap

- [x] Score current frontier models through the same pipeline (Claude Haiku 5.5 and Sonnet 5.5)
- [x] Report serving cost and latency per 1,000 requests
- [ ] Score more frontier models (GPT, Gemini)
- [ ] Add a harder task, such as FinQA

## Citation

If you use this code, please cite FinBen:

```bibtex
@article{xie2024finben,
  title   = {FinBen: A Holistic Financial Benchmark for Large Language Models},
  author  = {Xie, Qianqian and others},
  journal = {arXiv preprint arXiv:2402.12659},
  year    = {2024}
}
```

Related work: [FinLoRA](https://arxiv.org/abs/2505.19819) benchmarks LoRA methods on financial datasets.

## License

The code is licensed under the [Apache License 2.0](LICENSE). `ftfb/metrics.py` is adapted from [PIXIU](https://github.com/The-FinAI/PIXIU) (MIT License); see [NOTICE](NOTICE).

The licence covers this code only. Llama 3 weights are covered by the Meta Llama 3 Community License, and the datasets by their own terms (see [Tasks and data](#tasks-and-data)).

## Contact

Centre of Applied AI Excellence, OneByZero. To build a custom fine-tuned small language model for your own data and tasks, get in touch with the OBZ team.
