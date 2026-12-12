# Evaluation Report — ReAct-Agent-TWR

This report presents the 30-question benchmark evaluation of **ReAct-Agent-TWR** on [data/questions.csv](../data/questions.csv) (`Q01–Q30`: 10 factual, 10 comparative, 10 multi-hop questions) across **ReAct (tool-augmented)** and **Vanilla (no-tools single-call)** configurations for both local Ollama (`llama3`) and OpenRouter (`nvidia/nemotron-3.5-lightning:free`).

Each ReAct question was executed with `max_steps=8`, `temperature=0.0`, live `ddgs` web search, SSRF-safe `read`, and AST-safe `calc`; each Vanilla baseline question was executed with `--mode vanilla`, `temperature=0.0`, and no tool access. All `120` responses (`4 × 30`) were **manually verified** against the expected answer and JSON execution trace for correctness (`manual_correct`), `1–5` reasoning quality (`reasoning_score`), and root-cause error category (`error_category`).

---

## 1. Evaluated Configurations & Coverage

| Run Tag | Mode | Provider | Model | Completed | Status Notes |
|---|---|---|---|---|---|
| `ollama_llama3` | `react` | `ollama` | `llama3` (`llama3:latest`, 8B `Q4_0`) | **30 / 30** | Full benchmark completed (`27` `Finish`, `3` `max_steps_reached`, `0` API errors). |
| `openrouter_nemotron_lightning` | `react` | `openrouter` | `nvidia/nemotron-3.5-lightning:free` | **30 / 30** | Full benchmark completed (`23` `Finish`, `7` `max_steps_reached`, `0` API errors): **Q01–Q11** (run 1), **Q12–Q20** (resumed run 2), **Q21–Q29** (resumed run 3), and **Q30** (isolated single-question completion after quota reset). |
| `vanilla_ollama_llama3` | `vanilla` | `ollama` | `llama3` (`llama3:latest`, 8B `Q4_0`) | **30 / 30** | Full single-call no-tools baseline completed (`30` `success`, `0` API errors). |
| `vanilla_openrouter_nemotron_lightning` | `vanilla` | `openrouter` | `nvidia/nemotron-3.5-lightning:free` | **30 / 30** | Full single-call no-tools baseline completed (`30` `success`, `0` API errors). |

> **Artifacts:**
> - ReAct Ollama: [ollama_llama3_raw.csv](results/ollama_llama3_raw.csv) · [ollama_llama3_summary.json](results/ollama_llama3_summary.json) · [traces/ollama_llama3/](../traces/ollama_llama3/)
> - ReAct OpenRouter: [openrouter_nemotron_lightning_raw.csv](results/openrouter_nemotron_lightning_raw.csv) · [openrouter_nemotron_lightning_summary.json](results/openrouter_nemotron_lightning_summary.json) · [traces/openrouter_nemotron_lightning/](../traces/openrouter_nemotron_lightning/)
> - Vanilla Ollama: [vanilla_ollama_llama3_raw.csv](results/vanilla_ollama_llama3_raw.csv) · [vanilla_ollama_llama3_summary.json](results/vanilla_ollama_llama3_summary.json) · [traces/vanilla_ollama_llama3/](../traces/vanilla_ollama_llama3/)
> - Vanilla OpenRouter: [vanilla_openrouter_nemotron_lightning_raw.csv](results/vanilla_openrouter_nemotron_lightning_raw.csv) · [vanilla_openrouter_nemotron_lightning_summary.json](results/vanilla_openrouter_nemotron_lightning_summary.json) · [traces/vanilla_openrouter_nemotron_lightning/](../traces/vanilla_openrouter_nemotron_lightning/)
> - Cross-Run Summary: [comparison_summary.json](results/comparison_summary.json)
> - Web UI & Hosting: Gradio interface in [`src/app.py`](../src/app.py) and Hugging Face Spaces entrypoint in [`app.py`](../app.py), hosted at [huggingface.co/spaces/Saakhr/ReAct-Agent-TWR](https://huggingface.co/spaces/Saakhr/ReAct-Agent-TWR) ([static holding page](https://saakhr-react-agent-twr.static.hf.space) pending Academic Community Grant approval in [Discussion #1](https://huggingface.co/spaces/Saakhr/ReAct-Agent-TWR/discussions/1)).

---

## 2. Overall Results Summary (`Q01–Q30`, Full 30/30)

### A. Spec-Aligned Model Comparison Table

| Model | Success (`0–1`) | Avg steps (`1–8`) | Tool accuracy (`0–1`, Exec / Select) | Cost | Human (`1–5`) |
|---|---|---|---|---|---|
| **Llama 3 (ReAct)** | **`0.37`** (`11/30`) | `4.83` | **`0.81`** (`95/118`) / **`0.83`** (`25/30`) | `$0.00` (local Ollama) | `3.00` |
| **Nemotron-3.5-Lightning `:free` (ReAct)** | **`0.67`** (`20/30`) | `5.73` | **`0.70`** (`83/118`) / **`0.57`** (`17/30`) | `$0.00` (OpenRouter `:free`) | **`3.07`** |
| *Llama 3 (Vanilla, no tools)* | `0.03` (`1/30`) | `1.00` | `N/A` / `0.00` (`0/30`) | `$0.00` (local Ollama) | `1.73` |
| *Nemotron-3.5-Lightning `:free` (Vanilla, no tools)* | `0.07` (`2/30`) | `1.00` | `N/A` / `0.00` (`0/30`) | `$0.00` (OpenRouter `:free`) | `2.27` |

> **Tool Accuracy Definitions** (computed automatically in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py)):
> - **Tool Call Execution Accuracy (`tool_call_accuracy`)**: `(total_tool_calls - total_tool_errors) / total_tool_calls` — proportion of attempted tool invocations that executed cleanly without controller guard errors (`duplicate` / `placeholder`), syntax errors (`calc`), or network/size failures. Valid registered tool syntax was `1.00` (`118/118`) on both ReAct models.
> - **Required Tool Selection Accuracy (`tool_selection_accuracy`)**: Fraction of questions where the agent invoked `search` (and `calc` when tagged in `tool_focus`). `llama3` had **`0.8051`** (`95/118`, `23` errors: `19` duplicate guards, `3` string-date `calc` syntax failures, `1` HTTP 403) and **`0.8333`** (`25/30`, skipping `search` only on `Q13` and `calc` on `Q11, Q19, Q26, Q30`). `nemotron-3.5-lightning:free` had **`0.7034`** (`83/118`, `35` errors: `33` duplicate guards, `1` search timeout, `1` >2MB read failure) and **`0.5667`** (`17/30`, skipping all tools on `Q10, Q13` and invoking `calc` on only `1/13` calculation-tagged questions while computing `Q11, Q14, Q15, Q17–Q19, Q21, Q26, Q30` mentally).

### B. Full ReAct vs. Vanilla Metrics Breakdown

| Metric | Vanilla Ollama `llama3` | ReAct Ollama `llama3` | Vanilla OpenRouter `nemotron-3.5-lightning:free` | ReAct OpenRouter `nemotron-3.5-lightning:free` |
|---|---|---|---|---|
| Completed & Verified | `30 / 30` | `30 / 30` | `30 / 30` | `30 / 30` |
| **Manual Accuracy** | `1 / 30` (**3.33%**) | `11 / 30` (**36.67%**) | `2 / 30` (**6.67%**) | `20 / 30` (**66.67%**) |
| **ReAct Lift vs. Vanilla** | — | **+33.34 pp** (`+10` correct) | — | **+60.00 pp** (`+18` correct) |
| **Tool Call Execution Acc.** | `N/A` | **80.51%** (`95/118`) | `N/A` | **70.34%** (`83/118`) |
| **Tool Selection Acc. (`tool_focus`)** | `0.00%` (`0/30`) | **83.33%** (`25/30`) | `0.00%` (`0/30`) | **56.67%** (`17/30`) |
| Avg Reasoning Score (`1–5`) | `1.73 / 5` | `3.00 / 5` (`+1.27`) | `2.27 / 5` | **3.07 / 5** (`+0.80`) |
| Avg Steps / Question | `1.00` | `4.83` | `1.00` | `5.73` |
| Avg Latency / Question | `4.51s` | `51.53s` | `7.97s` | `78.59s` |
| Tool Usage (`search` / `read` / `calc`) | `0` / `0` / `0` | `83` / `18` / `17` | `0` / `0` / `0` | `108` / `9` / `1` |

---

## 3. Performance by Question Type (`Q01–Q30`)

| Question Type | Vanilla `llama3` | ReAct `llama3` | Vanilla `nemotron-3.5-lightning` | ReAct `nemotron-3.5-lightning` | Key Pattern |
|---|---|---|---|---|---|
| `factual` (`Q01–Q10`) | `0 / 10` (**0.0%**, `1.80`) | `5 / 10` (**50.0%**, `3.30`) | `0 / 10` (**0.0%**, `2.10`) | `8 / 10` (**80.0%**, `3.60`) | All 10 factual items are post-2024 events: both vanilla baselines scored `0/10`, while ReAct lifted `llama3` to `50%` and Nemotron to `80%` (failing only on empty-search cutoff fallback `Q06` and tool-skipping `Q10`). |
| `comparative` (`Q11–Q20`) | `0 / 10` (**0.0%**, `1.40`) | `2 / 10` (**20.0%**, `2.70`) | `0 / 10` (**0.0%**, `2.10`) | `7 / 10` (**70.0%**, `3.20`) | Both vanilla baselines scored `0/10` (Nemotron calculated `Q13` pixel counts cleanly without guessing PPIs; `llama3` fabricated Rubin/Blackwell numbers on `Q11`). Under ReAct, date math and ungrounded percentages caused 5 `llama3` failures (`Q12, Q14–Q17`), while Nemotron solved `Q11–Q12, Q14–Q15, Q17–Q19`. |
| `multi-hop` (`Q21–Q30`) | `1 / 10` (**10.0%**, `2.00`) | `4 / 10` (**40.0%**, `3.00`) | `2 / 10` (**20.0%**, `2.60`) | `5 / 10` (**50.0%**, `2.40`) | Pre-cutoff facts allowed `Q21` (Vera Rubin) on both vanilla runs plus `Q27` (Jeremy Hansen) on vanilla Nemotron. With ReAct, `llama3` solved `Q21, Q27, Q28, Q30` (`+30 pp`) and Nemotron solved `Q21, Q24, Q26, Q27, Q30` (`+30 pp`), hitting `max_steps=8` on `Q22, Q23, Q25, Q28, Q29` due to inline `Action:` parse errors and duplicate/empty searches. |

---

## 4. Error Category Breakdown (`N = 30` per Run)

| Error Category | Vanilla `llama3` | ReAct `llama3` | Vanilla `nemotron` | ReAct `nemotron` | Root Cause Observation |
|---|---|---|---|---|---|
| `none` (Verified Correct) | `1` | `11` | `2` | `20` | Accurate, grounded final answers. |
| `wrong_or_incomplete_reasoning` | `29` | `9` | `28` | `2` | Vanilla runs failed due to knowledge cutoffs (`18` honest abstentions + `11` hallucinations/false denials on `llama3`; `26` honest abstentions + `2` partial/pattern answers on Nemotron). ReAct failures stemmed from dropped sub-parts/hops (`llama3`), table misread (`Q29` `llama3`), tool-skipping (`Q10` Nemotron), or ungrounded PPI guessing (`Q13` Nemotron). |
| `calc_error_or_skipped` | `0` | `5` | `0` | `0` | `llama3` passed string dates to `calc` (`Q14, Q15`), computed `2026 - 2025 = 1 year` (`Q16`), used a 365-day year assumption (`Q17`), or guessed `16.63%` instead of calling `calc` (`Q12`). |
| `search_empty_or_failed` | `0` | `3` | `0` | `1` | After empty `ddgs` `[]` responses, both ReAct models fell back to pretraining cutoffs (`Q06` on both; `Q09, Q22` on `llama3`). |
| `loop_or_duplicate` | `0` | `2` | `0` | `5` | `llama3` reached `max_steps=8` ignoring Wikipedia links (`Q18, Q26`); Nemotron repeated exact queries or stalled on empty searches until `max_steps=8` (`Q16, Q20, Q23, Q25, Q28`). Duplicate guard blocked repeated tool executions cleanly. |
| `parse_error` | `0` | `0` | `0` | `2` | Nemotron emitted inline `Thought: ...Action:` without a separating newline, costing 4/8 steps in `Q22` and 2/8 steps in `Q29` (plus empty searches) before reaching `max_steps=8`; `0` fatal parse crashes on `llama3`. |
| `llm_api_error` | `0` | `0` | `0` | `0` | All 4 runs finished 30/30 with `0` remaining API errors (`Q30` on OpenRouter ReAct succeeded in 5 steps after daily quota reset). |
| `placeholder_input` | `0` | `0` | `0` | `0` | Prompt examples + controller guard eliminated placeholder invocations (`query`/`url`/`expression`). |

---

## 5. Question-by-Question Verification (`Q01–Q30`)

| ID | Type | Vanilla `llama3` | ReAct `llama3` | Vanilla `nemotron` | ReAct `nemotron` |
|---|---|---|---|---|---|
| Q01 | factual | **FAIL** (`2/5`, abstain) | **PASS** (`5/5`, 2 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`5/5`, 2 steps, `none`) |
| Q02 | factual | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 3 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 6 steps, `none`) |
| Q03 | factual | **FAIL** (`2/5`, abstain) | **FAIL** (`2/5`, 4 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, wrong codename) | **PASS** (`4/5`, 7 steps, `none`) |
| Q04 | factual | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 5 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`5/5`, 3 steps, `none`) |
| Q05 | factual | **FAIL** (`1/5`, hallucinated) | **PASS** (`5/5`, 3 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 8 steps, `none`) |
| Q06 | factual | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 4 steps, `search_empty_or_failed`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 4 steps, `search_empty_or_failed`) |
| Q07 | factual | **FAIL** (`1/5`, stale 2024) | **FAIL** (`3/5`, 2 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`3/5`, crew only) | **PASS** (`4/5`, 4 steps, `none`) |
| Q08 | factual | **FAIL** (`2/5`, abstain) | **PASS** (`5/5`, 3 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 4 steps, `none`) |
| Q09 | factual | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 7 steps, `search_empty_or_failed`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 8 steps, `none`) |
| Q10 | factual | **FAIL** (`2/5`, abstain) | **FAIL** (`3/5`, 3 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 1 step, `wrong_or_incomplete_reasoning`) |
| Q11 | comparative | **FAIL** (`1/5`, fabricated) | **PASS** (`4/5`, 5 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 3 steps, `none`) |
| Q12 | comparative | **FAIL** (`1/5`, false denial) | **FAIL** (`3/5`, 5 steps, `calc_error_or_skipped`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 4 steps, `none`) |
| Q13 | comparative | **FAIL** (`1/5`, false denial) | **FAIL** (`2/5`, 6 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`3/5`, pixels only) | **FAIL** (`2/5`, 1 step, `wrong_or_incomplete_reasoning`) |
| Q14 | comparative | **FAIL** (`2/5`, abstain) | **FAIL** (`2/5`, 7 steps, `calc_error_or_skipped`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 5 steps, `none`) |
| Q15 | comparative | **FAIL** (`1/5`, false denial) | **FAIL** (`2/5`, 5 steps, `calc_error_or_skipped`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 7 steps, `none`) |
| Q16 | comparative | **FAIL** (`1/5`, false denial) | **FAIL** (`3/5`, 4 steps, `calc_error_or_skipped`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) |
| Q17 | comparative | **FAIL** (`2/5`, abstain) | **FAIL** (`3/5`, 5 steps, `calc_error_or_skipped`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 6 steps, `none`) |
| Q18 | comparative | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 8 steps, `none`) |
| Q19 | comparative | **FAIL** (`1/5`, wrong dates) | **FAIL** (`3/5`, 5 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 3 steps, `none`) |
| Q20 | comparative | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 6 steps, `none`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) |
| Q21 | multi-hop | **PASS** (`4/5`, `none`) | **PASS** (`5/5`, 4 steps, `none`) | **PASS** (`5/5`, `none`) | **PASS** (`4/5`, 6 steps, `none`) |
| Q22 | multi-hop | **FAIL** (`1/5`, hallucinated) | **FAIL** (`1/5`, 8 steps, `search_empty_or_failed`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `parse_error`) |
| Q23 | multi-hop | **FAIL** (`2/5`, abstain) | **FAIL** (`2/5`, 3 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) |
| Q24 | multi-hop | **FAIL** (`2/5`, abstain) | **FAIL** (`2/5`, 6 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, abstain) | **PASS** (`3/5`, 8 steps, `none`) |
| Q25 | multi-hop | **FAIL** (`2/5`, abstain) | **FAIL** (`3/5`, 5 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) |
| Q26 | multi-hop | **FAIL** (`1/5`, false rule) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 5 steps, `none`) |
| Q27 | multi-hop | **FAIL** (`2/5`, abstain) | **PASS** (`5/5`, 3 steps, `none`) | **PASS** (`5/5`, `none`) | **PASS** (`3/5`, 8 steps, `none`) |
| Q28 | multi-hop | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 5 steps, `none`) | **FAIL** (`2/5`, abstain) | **FAIL** (`1/5`, 8 steps, `loop_or_duplicate`) |
| Q29 | multi-hop | **FAIL** (`2/5`, abstain) | **FAIL** (`2/5`, 6 steps, `wrong_or_incomplete_reasoning`) | **FAIL** (`2/5`, abstain) | **FAIL** (`2/5`, 8 steps, `parse_error`) |
| Q30 | multi-hop | **FAIL** (`2/5`, abstain) | **PASS** (`5/5`, 5 steps, `none`) | **FAIL** (`2/5`, abstain) | **PASS** (`4/5`, 5 steps, `none`) |

---

## 6. Key Findings & Takeaways

1. **Tool-augmented ReAct delivers massive accuracy gains over Vanilla LLMs (`+33.34 pp` on `llama3`, `+60.00 pp` on `nemotron`)**: Without `search`, `read`, and `calc`, both models fail almost every post-cutoff 2026 benchmark question (`1/30 = 3.33%` on `vanilla_ollama_llama3`; `2/30 = 6.67%` on `vanilla_openrouter_nemotron_lightning`), succeeding only on pre-cutoff facts (`Q21` Vera Rubin; `Q27` Jeremy Hansen). Adding the ReAct loop lifts accuracy by **11×** on local `llama3` (`3.33% → 36.67%`) and **10×** on OpenRouter `nvidia/nemotron-3.5-lightning:free` (`6.67% → 66.67%`).
2. **Calibration vs. hallucination in Vanilla baselines**: Vanilla `nemotron-3.5-lightning` demonstrated much stronger epistemic calibration than vanilla `llama3` (avg reasoning `2.27` vs. `1.73`): Nemotron honestly abstained on `26` post-cutoff questions and refused to guess screen diagonals on `Q13`, whereas `llama3` fabricated Wikipedia figures (`Q11`), wrong Ubuntu/Python releases (`Q05, Q22`), and false non-existence claims (`Q12, Q13, Q15, Q16, Q26`).
3. **Cloud reasoning model vs. local 8B under ReAct (`30/30`)**: `nvidia/nemotron-3.5-lightning:free` outperformed local `llama3` across every question category (**66.67% vs. 36.67%** overall): **80.0% vs. 50.0%** on factual (`Q01–Q10`), **70.0% vs. 20.0%** on comparative (`Q11–Q20`), and **50.0% vs. 40.0%** on multi-hop (`Q21–Q30`).
4. **Prompt & controller hardening eliminated placeholder/unhandled crashes**: Across all `236` ReAct tool calls and `30+` parse-error recoveries across both full-30 ReAct sweeps, there were `0` placeholder tool calls (`query`/`url`/`expression`), `0` infinite unguarded loops, and `0` unhandled exceptions.
5. **Remaining bottlenecks differ by model**: Local `llama3` struggles with calendar-day arithmetic (`Q14–Q17`) and multi-part hop synthesis, whereas `nemotron-3.5-lightning` loses steps to inline `Thought: ...Action:` formatting (`Q22, Q24, Q29, Q30`) and repeating empty searches before hitting `max_steps=8`.
