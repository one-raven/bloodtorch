# bloodtorch

A rewrite of PyTorch in Blood. Status: the small core trains an MNIST classifier to 97.74%, in less time per epoch than PyTorch, or 99.44% with convolution, and a news topic classifier to 92.24%. It also runs pre-trained DistilBERTs with the same scores as PyTorch: one for sentiment, and one that answers questions it wasn't trained on. GLiDE-0.4B, a stronger model for such questions, runs too. DistilBERT can also be taught new labels: 92.47% on BANKING77, in less time per step than PyTorch. GLiDE, DistilBERT and the convolution model also run on a Mac's GPU.

Measured against pytorch/pytorch `7f8d66436db4` (2026-12-25) with Blood 0.0.21. The project now uses Blood 0.0.25 (pre-alpha, so expect breaking changes); timed in turns on the same Mac, the two versions ran at the same speed to within the noise.

## Size of the original

| Part | Source | Approx. tokens |
|---|---|---|
| Shipping code (`torch`, `aten`, `c10`, `torchgen`, `functorch`, `caffe2`) | 114 MB | 36M |
| Tests (`test/`) | 65 MB | 20M |

It declares 2,605 operators in `native_functions.yaml`. Token counts assume 3.2 bytes per token. They were not run through a tokenizer.

## Token estimates

These were guesses made before any code existed:

| Scope | Finished Blood code | Output tokens | All tokens, mostly cached input |
|---|---|---|---|
| 1. Small core | 0.4-0.6M | 1.5-3M | 50-150M |
| 2. Useful CPU library | 3-5M | 10-15M | 0.4-0.9B |
| 3. Everything, with tests | about 56M | 110-220M | 4-13B |

What the small core has really used so far (2026-12-24): 92k output tokens and 8.3M in all, for about 27k tokens of finished code, not counting generated tests.

- Output per finished token was 3.4, inside the 2-5 that was assumed.
- Total per output token was about 90, above the 30-60 that was assumed.
- The code came out far smaller than guessed. Scopes 2 and 3 may be too high for the same reason, but they also hold the harder parts, so they stay as they are until some of scope 2 is measured.

## Scope 1: small core

Done:

- `Tensor<T>` owns its elements and `View<T>` borrows them with strides. `f32`, `f64`, `i64` and `bool`.
- 112 differently named public functions, of about 150 planned
- Reverse-mode autograd: `Tape`
- `nn.Linear`, `nn.Conv2d`, max pooling, `nn.EmbeddingBag`, cross-entropy and MSE losses, SGD with momentum, Adam
- `nn.Attention`, `nn.LayerNorm`, `nn.Embedding` and `gelu`, for running and training models
- `nn.Rotary` and attention over a window, for running models but not yet for training them
- Weights in the safetensors format, in full or half size (BF16). PyTorch gets the same score, 9,774 of 10,000, from the file Blood writes.

Not done:

- The other operators: sorting, integer division, einsum and more
- Other layers: dropout, batch norm. Neither is needed yet: in PyTorch, over 3 runs each, they moved the MNIST filters' accuracy by at most 0.06 points, which is less than changing the seed does.
- Threads for the operators that need them less: `index_select`, `EmbeddingBag`, SGD and most reductions

### Speed

Measured 2026-12-26 on an M4 Max against PyTorch 2.16.0. With at most 4 threads, all four models are faster than PyTorch is at any number of threads: GLiDE by 11%, DistilBERT by 6%, MNIST by 25% and the news classifier by 61%. [docs/threads.md](docs/threads.md) has the numbers, and those for single operators, where PyTorch still wins most. `add`, `relu`, `gelu` and transposed copies are the ones to improve.

The news times on both sides update only the word vectors a batch uses, about 6,400 of 524,288.

Matrix products use Accelerate in both. Blood's own `blas.Ref` is about 500x slower.

A closure is only built into a loop, where SIMD can reach it, if the function taking it is `@inline`, calls it from one place, and has no `from {}` on the closure's type.

On the GPU, against PyTorch on the same one: teaching DistilBERT takes 22 ms a step against 52, GLiDE takes 10% less time and DistilBERT 5% less. [docs/gpu.md](docs/gpu.md) has the details. The digit filters train in 0.47 s a pass against 0.48. The news classifier doesn't use the GPU yet, and the plain MNIST model is too small to gain.

Not included: GPUs other than a Mac's, `torch.compile`, distributed, quantization, ONNX, Python bindings.

## Commands

```sh
blood test                 # 346 tests, 191 of them generated from PyTorch's answers
tools/fetch_mnist.sh
blood build mnist.main -o ./mnist-train && ./mnist-train data
./mnist-train --filters data   # the one with convolution
./mnist-train read photo.jpg   # which digit is in a picture
uv run --no-project --with pillow python tools/check_pictures.py
uv run --no-project --with torch --with safetensors --with numpy python tools/verify_filters.py
uv run --no-project --with torch python tools/reference.py    # regenerate the PyTorch tests
uv run --no-project --with torch --with safetensors --with numpy python tools/verify_mnist.py
tools/fetch_news.sh
blood build news.main -o ./news-classifier && ./news-classifier train
./news-classifier classify "Striker scores twice as United win the cup final"
uv run --no-project --with torch --with safetensors --with numpy --with xxhash python tools/verify_news.py
tools/fetch_sentiment.sh
blood build sentiment.main -o ./sentiment-classifier
./sentiment-classifier classify "A warm, funny and surprisingly moving film"
uv run --no-project --with torch --with transformers python tools/verify_sentiment.py
tools/fetch_teach.sh
blood build teach.main -o ./teach-model
./teach-model train data/teach/banking-train.csv data/teach/banking   # about 22 seconds, or 2.5 minutes with --cpu
./teach-model check data/teach/banking-test.csv data/teach/banking
uv run --no-project --with torch --with transformers==5.17.0 --with safetensors --with numpy python tools/verify_teach.py   # about a minute
tools/fetch_decide.sh
blood build decide.main -o ./decide-model
./decide-model pick "My card was charged twice" billing shipping "a bug in the app"
uv run --no-project --with torch --with transformers python tools/verify_decide.py
tools/fetch_glide.sh
blood build ask.main -o ./ask-model
./ask-model choose "My card was charged twice" "What is this message about?" billing shipping "a bug in the app"
./ask-model sort data/messages.txt data/sorted.csv "What is this message about?" billing shipping bug   # a whole file
./ask-model tune data/examples.csv data/tuned.json "What is this message about?" billing shipping bug   # learn from your examples
uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 python tools/verify_glide.py
blood build label.main -o ./label-texts
./label-texts data/messages.txt data/examples.csv billing shipping bug   # label your own texts for teach-model
tools/fetch_commands.sh
blood build commands.main -o ./commands-model
./commands-model train examples/commands/home   # keeps the new model only if it does as well as the old one
./commands-model check examples/commands/home   # and lists every miss
tools/fetch_chances.sh
python3 tools/check_teach.py     # how far to trust a taught model
python3 tools/check_compare.py   # how far to trust labels that GLiDE and a taught model agree on
python3 tools/check_combine.py   # whether to add GLiDE's labels to your own
python3 tools/check_review.py    # whether `teach review` finds wrong labels
python3 tools/check_tune.py      # what `ask tune` adds
python3 tools/check_chances.py   # how far to trust GLiDE's percentages
uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 python tools/try_shared_read.py   # several questions in one read; add `blood` to check Blood's
python3 tools/bench_shared_read.py
blood build ops.main -o ./ops-times && ./ops-times   # compare with the next line
uv run --no-project --with torch --with numpy python tools/bench_ops.py
uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 --with numpy --with xxhash python tools/bench_models.py   # about 2 minutes
uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 python tools/bench_gpu.py   # about a minute
python3 tools/usage.py     # five-hour Claude usage; exits 1 at 90%
```

Work pauses when the five-hour usage reaches 90% and picks up after it resets.
