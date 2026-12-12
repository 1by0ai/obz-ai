# Fine-tuning Llama 3 8B on FinBen

Code to fine-tune **Llama 3 8B** on three financial tasks from the [FinBen](https://arxiv.org/abs/2402.12659) benchmark, and to score it with FinBen's own prompts and metrics. Two methods are included:

- **Full fine-tuning:** all 8.03B weights, on 8 × A100 80 GB (FSDP).
- **LoRA, rank 16:** 41.9M weights (0.52%), on 1 × L40S 48 GB.

Both fine-tuned models score higher than Llama 2 70B, a model 8.75 times larger, on all three tasks. LoRA matches full fine-tuning at about a third of the cost.

Built by the Centre of Applied AI Excellence at OneByZero (OBZ).
Authors: Trevor Tan, Anupam Purwar.

## Results

Test split, FinBen scoring. Our scores are the mean of 3 seeds. All other scores come from the main results table (Table 3) of the FinBen paper, rounded to 2 decimals.

| Model | FPB F1 | FiQA-SA F1 | Headlines AvgF1 |
| --- | --- | --- | --- |
| Llama 3 8B, not fine-tuned | 0.52 | 0.70 | 0.60 |
| Llama 2 70B, not fine-tuned | 0.73 | 0.83 | 0.63 |
| GPT-4, not fine-tuned | 0.78 | 0.80 | 0.86 |
| FinMA 7B (instruction-tuned on these datasets) | 0.88 | 0.79 | 0.97 |
| **Llama 3 8B, full fine-tune (ours)** | **0.873 ± 0.007** | **0.865 ± 0.021** | **0.980 ± 0.001** |
| **Llama 3 8B, LoRA r16 (ours)** | **0.877** | **0.875** | **0.979** |

FinMA 7B is the closest like-for-like comparison, because it is also a Llama-based model trained on these datasets' training data. Both of our models lead it on FiQA-SA and Headlines and trail it slightly on FPB (by 0.007 for full fine-tuning and 0.003 for LoRA).

### Cost

| | Full fine-tune | LoRA (rank 16) |
| --- | --- | --- |
| Instance | p4de.24xlarge (8 × A100 80 GB) | g6e.xlarge (1 × L40S 48 GB) |
| Weights trained | 8.03B (100%) | 41.9M (0.52%) |
| Peak GPU memory | 18.4 GB on each of 8 GPUs | 19.2 GB on 1 GPU |
| Training time per run (1,222 steps) | 10.4 min | 55.8 min |
| Whole job (3-rate sweep + 3 seeds + scoring) | 81 min | 5.8 h |
| On-demand price (AWS us-east-1) | $27.45 / h | $1.86 / h |
| Estimated cost of whole job | $37 | $11 |
| Saved output | 16 GB model | 168 MB adapter |
| Mean test score (3 tasks, 3 seeds) | 0.906 | 0.910 |

Estimated cost is run time multiplied by the on-demand list price. It covers instance hours only and excludes storage, data transfer, environment setup and model download.

## Tasks and data

| Dataset | Task | Train | Val | Test | Metric |
| --- | --- | --- | --- | --- | --- |
| FPB (Financial PhraseBank) | Sentiment of a sentence from financial news | 3,100 | 776 | 970 | Weighted F1 |
| FiQA-SA | Sentiment of a financial post or headline | 750 | 188 | 235 | Weighted F1 |
| Headlines | Yes / no questions about gold-market headlines (9 question types) | 71,892 | 10,269 | 20,547 | AvgF1 |

- Splits are exactly as published in FinBen. Our copies are byte-identical to FinBen's current gated datasets on Hugging Face, so you need to accept their terms before downloading.
- Prompts are used as-is, with no chat template. The model answers in one word.
- **Leakage check:** training rows whose prompt is identical to a Val or Test prompt are dropped (509 rows in total).
- **Mix per epoch (39,082 rows):** FPB rows repeated 2×, FiQA-SA rows repeated 4×, and Headlines capped at a random 30,000 rows.

## Method

| Setting | Value |
| --- | --- |
| Base model | `meta-llama/Meta-Llama-3-8B` (base, not Instruct) |
| Loss | Cross-entropy on the answer tokens only |
| Max length | 512 tokens (prompt + answer) |
| Precision | bf16 compute, fp32 master weights |
| Learning rate (full) | 5e-6 peak, cosine schedule, 3% warm-up, chosen on Val from {5e-6, 1e-5, 2e-5} |
| Epochs / batch / steps | 2 / 64 rows / 1,222 |
| Weight decay | 0 |
| Seeds | 3 (training-row order and the Headlines sample change between seeds) |
| Decoding | Greedy, vLLM |

We use the base model because FinBen's Table 3 row matches it: our untrained rerun scores 0.51 on FPB against 0.52 reported. The Instruct model scores lower on the same raw prompts (0.28 on FPB).

The learning rate is chosen on the Val split. The Test split is scored once per final seed.

## Repository layout

```
ftfb/
  data.py         load the 3 datasets, leakage check, training mix
  train.py        fine-tuning
  evaluate.py     generate answers with vLLM and score them
  metrics.py      FinBen's metric code, copied line by line
configs/
  a100x8_full.yaml  settings for the final full fine-tune
scripts/
  setup_env.sh    one-off: Python environment from requirements.lock
  baseline.sh     score the untrained model
  select_lr.py    pick the learning rate on the Val split
  a100_final.sh   whole full fine-tune pipeline (sweep, 3 seeds, scoring)
  lora_final.sh   whole LoRA pipeline
  eval.sh         scoring only
  summarize.py    build the results table
requirements.lock
```

## Quick start

On an Ubuntu machine with NVIDIA GPUs:

```bash
git clone <this repo>
cd <this repo>

# once: create the Python environment
bash scripts/setup_env.sh

# log in to Hugging Face (needed for Llama 3 and the gated FinBen datasets)
huggingface-cli login

# score the untrained model
bash scripts/baseline.sh

# full fine-tune: 8 × A100 80 GB
nohup bash scripts/a100_final.sh > logs/a100_final.log 2>&1 &

# LoRA rank 16: 1 GPU with 48 GB
nohup bash scripts/lora_final.sh > logs/lora_final.log 2>&1 &

# collect the results table
python scripts/summarize.py
```

`a100_final.sh` runs the learning-rate sweep, the 3 final seeds and the scoring, and stops on its own if the 100-minute budget would be exceeded. Results are written to `outputs/runs/`.

## Caveats

- **Headlines baseline.** Answering "No" to every question scores 0.600, and the untrained model almost never outputs exactly "Yes". Part of the large Headlines gain therefore comes from learning the answer format.
- **FiQA-SA baseline.** Our untrained rerun scores 0.514, which is 0.19 below the paper's 0.70. We have not found the cause, so all comparisons use the paper's higher value.
- **Rounding.** Paper values are rounded to 2 decimals.
- **Small test set.** FiQA-SA has only 235 test rows, so one answer moves F1 by about 0.004. Seeds range from 0.840 to 0.878.
- **Older comparison models.** The comparison models in FinBen's table (Llama 2 70B, GPT-4, Gemini Pro) are from 2023. We have not yet scored current frontier models through this pipeline.
- **Task difficulty.** These are three short classification tasks. The results do not say how the method performs on harder financial work such as numerical reasoning over filings.

## Roadmap

- [ ] Score current frontier models (GPT-4o, Claude, Gemini) through the same pipeline
- [ ] Add a harder task, such as FinQA
- [ ] Report serving cost and latency per 1,000 requests
- [ ] Publish the LoRA adapter on Hugging Face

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

TODO: add a license. Llama 3 weights are covered by the Meta Llama 3 Community License, and the FinBen datasets by their own terms.

## Contact

Centre of Applied AI Excellence, OneByZero. To build a custom fine-tuned small language model for your own data and tasks, get in touch with the OBZ team.
