# en4554-lora-vlm-tool-agent

EN4554 Deep Learning for Vision – Assignment 1.

- **Part 1 (`part1_vlm_lora/`):** does PiSSA's claim, faster convergence than LoRA (Meng et al., NeurIPS 2024), transfer to a ≤500M vision-language model? Tested on **SmolVLM-256M-Instruct** with **TextVQA**. Report: [`part1_vlm_lora/report/report.pdf`](part1_vlm_lora/report/report.pdf). Self-contained notebook: [`part1_vlm_lora/part1_pissa_smolvlm.ipynb`](part1_vlm_lora/part1_pissa_smolvlm.ipynb).
- **Part 2 (`part2_tool_agent/`):** LoRA-finetuning **Qwen2.5-0.5B-Instruct** for tool calling in an agent loop with five tools, compared with the base model and with a better prompt. Report: [`part2_tool_agent/report/EN4554 Part 2 Tool calling with LoRA.pdf`](part2_tool_agent/report/EN4554%20Part%202%20Tool%20calling%20with%20LoRA.pdf). Notebook: [`part2_tool_agent/notebooks/EN4554_Part2_Tool_Calling_LoRA.ipynb`](part2_tool_agent/notebooks/EN4554_Part2_Tool_Calling_LoRA.ipynb). Details: [`part2_tool_agent/README.md`](part2_tool_agent/README.md).

Everything runs on a free Colab T4 (fp16 autocast, fixed seeds).

## Part 1 at a glance

2,000 train / 500 eval questions from the TextVQA **validation** split (disjoint by image), images at 1024 px. LM adapters (all 7 projections × 30 layers), r = 16, α = r, 300 steps, batch 8. Mean of seeds 42 and 43. Accuracy is VQA accuracy on the 500 eval questions.

| | acc @50 | acc @150 | acc @300 | held-out answer loss @300 |
|---|---|---|---|---|
| zero-shot | 49.6 | | | 8.06 |
| LoRA, lr 2e-5 (paper lr) | 48.2 | 51.1 | 51.3 | 0.948 |
| **PiSSA, lr 2e-5 (paper lr)** | **51.9** | **53.2** | **54.6** | **0.717** |
| LoRA, lr 2e-4 | 51.8 | 54.1 | 55.7 | 0.687 |
| PiSSA, lr 2e-4 | 52.2 | 51.9 | 56.1 | 0.688 |

At the paper's learning rate PiSSA converges much faster and ends 3.3 points higher. With a 10× larger learning rate, LoRA reaches the same held-out loss and accuracy, so in this setting the advantage behaves like a larger effective step size. See the report for figures, paired statistics and the vision-specific analysis.

## Part 2 at a glance

700 synthetic tool-use traces for training. 100 held-out requests for testing (75 need a tool, 25 need none), with new phrasings and cities, products and dates not seen in training. LoRA r = 16, α = 32 on all attention and MLP projections, 2 epochs, ~8 min on a T4. Greedy decoding, seed 42, one run per model. Values in %.

| | call validity | call accuracy | abstention | task success |
|---|---|---|---|---|
| Base, plain prompt | 65.3 | 46.7 | 52.0 | 44.0 |
| Base, rule-based prompt + 3-shot | 86.7 | 65.3 | 96.0 | 71.0 |
| **LoRA, plain prompt** | **97.3** | **93.3** | **100.0** | **93.0** |

LoRA fixed 49 of the base model's 56 failures and introduced none. The better prompt fixed most unnecessary tool calls, but it still stopped after one call on every two-call request. To reproduce, open the notebook in Colab on a T4 and **Run all** (~15 min). It saves outputs to Google Drive. See [`part2_tool_agent/README.md`](part2_tool_agent/README.md).

## Repository layout

```
common/                      seeding, output dirs (Google Drive on Colab), JSONL logging
part1_vlm_lora/
  src/                       data, metrics, adapters (LoRA / PiSSA / minor / medium / full),
                             training, spectral analysis, report figures
  tests/                     offline CPU tests on a tiny random SmolVLM (no downloads)
  part1_pissa_smolvlm.ipynb  self-contained submission notebook (code + experiments + analysis)
  tools/                     builds the submission notebook from src/
  notebooks/                 development notebooks: 00 setup · 01 headroom · 02 training · 03 analysis (CPU)
  run_grid.sh                run groups: reproduce · main · bonus · reference
  results/                   logs, summary tables and figures behind the report
  report/                    LaTeX source + report.pdf (≤ 3 pages)
part2_tool_agent/
  notebooks/                 self-contained Colab notebook (data, tools, agent loop, LoRA training, evaluation)
  report/                    report PDF
```

## Reproduce the main result (Colab, ~45 min on a T4)

Open [`part1_vlm_lora/part1_pissa_smolvlm.ipynb`](part1_vlm_lora/part1_pissa_smolvlm.ipynb) in Colab, select **Runtime → T4 GPU** and **Run all**. The notebook is self-contained: all code is inlined from `src/`, built by `tools/build_submission_notebook.py`.
- It runs zero-shot, then LoRA vs PiSSA at lr 2e-5, seed 42. Set `RUN_FULL_GRID = True` for all 8 runs.
- It recomputes the spectral statistics.
- It rebuilds every figure, table and paired statistic of the report from the logs.
- It compares this session's runs with the report's logs.

The development notebooks in `notebooks/` (00 setup, 01 headroom, 02 grid, 03 CPU analysis) and `run_grid.sh` drive the same code from a clone of the repo.

The full grid (`main`: 2 learning rates × 2 seeds) takes ~2.7 h, more than one free-tier daily allowance, and restarts cleanly: finished runs are skipped. `python -m part1_vlm_lora.src.report_figures` rebuilds the report figures and statistics from the logs in `part1_vlm_lora/results/runs/`.

## Running locally

```bash
# install torch >= 2.6 for your CUDA version first
pip install -r requirements.txt
python -m pytest -q part1_vlm_lora/tests                  # offline checks (CPU)
bash part1_vlm_lora/run_grid.sh reproduce                 # outputs -> ./outputs (or $EN4554_OUT)
```

Runs use **fp16 even on GPUs that support bf16**, so results match the T4.

## Reproducibility

- Seeds 42 and 43. The train/eval split is fixed by `--data-seed 42`, and LoRA and PiSSA with the same seed see identical batches.
- fp32 master weights with fp16 autocast and dynamic loss scaling (initial scale 2^12, no skipped steps).
- Package versions are pinned in `requirements.txt`. Every run logs its config, seed and versions.
