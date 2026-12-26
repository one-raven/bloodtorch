# Choosing a stronger decision model

The first [decision model](decide.md) got too much wrong. Four newer models went through the same tests on PyTorch, to find one worth building in Blood. GLiDE was picked, and [now runs in Blood](glide.md).

**`GLiDE-0.4B` did best on customer messages and short yes/no statements**, the closest tests to real use, and it's the only one that copes with a "something else" option. Its costs are a custom licence and about three times the time per question. `vela3.1-pico-150m` is the one to pick if speed or an open licence matters more.

## Results

| | The first model, a DistilBERT | UltraBERT-150M-nli | vela3.1-pico-150m | vela3.1-pico-380m | GLiDE-0.4B |
|---|---|---|---|---|---|
| Customer messages, five options including "something else" | 14 of 40 | 19 of 40 | 25 of 40 | 16 of 40 | **37 of 40** |
| Customer messages, four options without it | 13 of 32 | 24 of 32 | 27 of 32 | 29 of 32 | **31 of 32** |
| Yes/no statements about short messages | 33 of 48 | 40 of 48 | 44 of 48 | 42 of 48 | **45 of 48** |
| RTE, a public yes/no test (277) | 70.0% | 78.7% | 79.8% | **83.0%** | 81.6% |
| News topic, one of four (500) | 63.8% | 89.6%* | **88.6%** | 88.0% | 82.2% |
| "Is this about sports?" and so on (2,000) | 78.4% | 92.1%* | **88.9%** | 88.0% | 70.4% |
| Time to pick from four options | 28 ms | 88 ms | **27 ms** | 57 ms | 85 ms |
| Time for one yes/no | **7 ms** | 22 ms | 27 ms | 57 ms | 85 ms |
| Parameters | 67M | 151M | 153M | 381M | 395M |
| Licence | Not stated | Apache 2.0 | Apache 2.0 | Apache 2.0 | [Fastino Community](https://huggingface.co/fastino/GLiDE-0.4B/blob/main/LICENSE) |

\* Trained on [10,000 stories from this news dataset](https://huggingface.co/datasets/tasksource/zero-shot-label-nli/blob/main/sources.yaml), so these two scores don't count.

Times are the middle of 40 runs in PyTorch on an M4 Max, one CPU thread, one question at a time. Answering "no" every time would get 75% on the 2,000 news questions, so GLiDE is worse than that there: it says yes to 37% of the wrong topics.

**That score is partly the wording's fault.** These tests ask "is this statement true? This text is about Sports". Asked "Is this text about Sports?", GLiDE says yes to 11% of the wrong topics, and gets 87% right on 120 of the stories, against 71% with the first wording. [Its guide](glide.md#how-far-to-trust-the-percentages) has the details. The other models weren't tried with the second wording.

## How far to trust this

- **The messages and statements are small sets, written for this test.** No model can have trained on them, but the right answers are one author's judgement, and a few messages either way is noise. They're in `tools/decide_messages.tsv` and `tools/decide_statements.tsv`.
- **The makers don't fully list their training data.** RTE and AG News are old and popular, so any of these models may have seen parts of them.
- **Wording was checked for the messages.** Over four phrasings of the question, each with short and longer option names, GLiDE got 35 to 39 of 40, vela-150m 14 to 27 and vela-380m 12 to 19. Without "something else", the Vela models rose to 24 to 27 and 27 to 30 of 32. That was a one-off check, not part of the script.
- **The script gives the DistilBERT the same scores as the Blood version**, and every model gave the same scores on the CPU as on the GPU for the messages and statements.

## What they'd take to build

| | GLiDE-0.4B | vela3.1-pico |
|---|---|---|
| Design | [ModernBERT](https://arxiv.org/abs/2412.13663), which Hugging Face supports directly, so there's a standard version to check against | UltraBERT, which needs its authors' own code |
| Reads options | All together, in one pass | All together, in one pass |
| New to this repo | Byte-level tokenizer, rotary positions, attention limited to nearby words | The same, plus different normalisation and activation layers |

GLiDE's licence allows free use, but companies with over $10M in yearly revenue need a paid agreement to use it commercially in production, and any commercial use has to display "Built with Fastino GLiDE". The model wouldn't be in this repo; a script would download it.

## Run it again

```sh
tools/fetch_news.sh
tools/fetch_decide.sh
tools/fetch_glide.sh     # 0.8 GB
tools/fetch_compare.sh   # 2.6 GB
uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 \
  python tools/compare_decide.py glide data/glide
```

Use `nli` for `data/decide` and `data/compare/UltraBERT-150M-nli`, and `vela` for the two Vela folders. Add `speed` at the end to time a model on one CPU thread.

All four new models run Python code from their authors. It was scanned for network and file access but not reviewed line by line. These runs had no network access, and the download scripts pin the same versions.
