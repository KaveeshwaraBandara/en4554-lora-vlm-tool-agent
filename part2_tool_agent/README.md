# Part 2 – LoRA-finetuning a small LLM for tool calling

**Report:** [`report/EN4554 Part 2 Tool calling with LoRA.pdf`](report/EN4554%20Part%202%20Tool%20calling%20with%20LoRA.pdf) · **Notebook:** [`notebooks/EN4554_Part2_Tool_Calling_LoRA.ipynb`](notebooks/EN4554_Part2_Tool_Calling_LoRA.ipynb) (self-contained: data, tools, agent loop, training, evaluation, failure analysis).

**Model:** `Qwen/Qwen2.5-0.5B-Instruct`, using its own chat template and `<tool_call>{...}</tool_call>` format.
**PEFT:** LoRA r = 16, α = 32, dropout 0.05 on all attention and MLP projections (`q/k/v/o`, `gate/up/down`): 8.8M trainable parameters (1.75%).
**Question:** how well does the base model call tools in an agent loop, and how much does a small LoRA trained on synthetic tool-use traces improve it, compared with simply writing a better prompt?

## Result at a glance

100 held-out requests (75 need a tool, including 10 two-call chains; 25 need no tool). Greedy decoding, seed 42, one run per model. Values in %.

| | call validity | call accuracy | abstention | task success |
|---|---|---|---|---|
| Base, plain prompt | 65.3 | 46.7 | 52.0 | 44.0 |
| Base, rule-based prompt + 3-shot | 86.7 | 65.3 | 96.0 | 71.0 |
| **LoRA, plain prompt** | **97.3** | **93.3** | **100.0** | **93.0** |

LoRA fixed 49 of the base model's 56 failures and introduced no new ones. A better prompt mostly fixed abstention (52 → 96%). It did not fix two-call chains: the model stopped after the first call on every one. Four of LoRA's 7 remaining failures come from two test phrasings never seen in training ("Split X into N equal parts" and "Ordering N x product").

Task success by request type:

| type | Base | Better prompt | LoRA |
|---|---|---|---|
| calc | 53 | 7 | 87 |
| convert | 100 | 100 | 100 |
| weather | 50 | 92 | 92 |
| price | 0 | 100 | 100 |
| calendar | 45 | 73 | 100 |
| chain: weather in °F | 0 | 0 | 100 |
| chain: price × quantity | 0 | 0 | 60 |
| no tool | 40 | 96 | 92 |

Each test type has only 5–25 requests, so small differences between rows are not meaningful.

## Setup

### Tools

| tool | data | can the model answer without it? |
|---|---|---|
| `calculator` | exact arithmetic via a safe AST evaluator | partly |
| `convert_units` | length, mass, volume, temperature | partly |
| `get_weather` | made-up, per city | no |
| `get_product_price` | made-up price and stock | no |
| `get_calendar_events` | made-up events, Dec 2026 – Jan 2027 | no |

The made-up data is generated with a fixed seed. Without the tool the model cannot know these values. For calculator and conversion requests the model can sometimes guess the right answer, which is why call accuracy and task success are reported separately.

### Data

All requests are generated from templates.

- **Train:** 700 full traces. These are 120 calc, 120 convert, 100 weather, 90 price, 90 calendar, 60 two-call chains and 120 no-tool.
- **Test:** 100 requests. Test requests use **different templates** from training. 6 cities, 5 products and 22 dates appear only in the test set.
- **Gold traces:** each is system → user → assistant tool call → tool result (from actually running the tool) → final answer.

### Agent loop

1. Render the chat with the tool schemas.
2. Generate (greedy, at most 200 new tokens, batches of 16).
3. Parse the `<tool_call>` blocks and run the tools.
4. Append the results as `tool` messages and repeat.

The loop stops at a reply with no tool call, or after 4 steps. A call written as plain JSON without the `<tool_call>` tags, or inside a code fence, counts as a format error.

### Training

- Loss on assistant turns only: system prompt, tool schemas, user messages and tool results are masked to -100. The closing `<|im_end|>` is trained so the model learns to stop. 6.6% of tokens receive loss.
- 2 epochs, lr 2e-4, cosine schedule with 5% warmup, effective batch 16 (2 × 8 accumulation), 88 steps.
- fp32 master weights with fp16 autocast and gradient checkpointing. About 8 min on a T4.

### Metrics

| metric | over | definition |
|---|---|---|
| call validity | 75 tool requests | first reply is a well-formed call: tagged, valid JSON, known tool, arguments object |
| call accuracy | 75 tool requests | every call matches the expected tool and arguments. Calculator expressions are compared by value, unit aliases are accepted, dates must be YYYY-MM-DD |
| abstention | 25 no-tool requests | answers without attempting any call |
| task success | all 100 | final answer contains the expected number or keyword. No-tool requests must also make no call |

The scorer is checked against the gold traces first (the "oracle" row). All metrics must come out at 100%.

## Reproduce (Colab, ~15 min on a T4)

Open the notebook in Colab, select **Runtime → T4 GPU** and **Run all**.

- The notebook mounts Google Drive. Outputs go to `MyDrive/EN4554_part2/`:
  - `lora_adapter/`: the trained adapter.
  - `checkpoints/`: Trainer checkpoints.
  - `part2_results.json`: config, results tables, failure categories and all agent traces.
- If `lora_adapter/` already exists on Drive, the notebook **loads it instead of retraining**. Delete that folder to train from scratch.
- Approximate times from the saved run: baselines ~1.5 min in total, training ~8 min, LoRA evaluation ~0.5 min, plus model download.

## Known limitations

- **One seed, one run per model.** No confidence intervals. With 5–25 requests per type, per-type numbers are noisy.
- **Synthetic, template-based data.** The test set uses new phrasings and new entities, but the same five tools and the same kinds of request. Real user requests would be harder.
- **No error-handling traces in training.** When a tool returned an error (unknown city "Reykjavík" with an accent), the LoRA model ignored it.
- **Colab-only as written.** `google.colab.drive` is imported unconditionally, so running it locally needs that cell edited.
- **Package versions differ from the repo's `requirements.txt`.** The saved run used torch 2.14.1, transformers 5.22.1 and peft 0.21.2, installed by the notebook's own `pip` cell. The repo file pins transformers 5.24.1 and peft 0.22.0 for Part 1. Part 2 has not been run with those pins.
