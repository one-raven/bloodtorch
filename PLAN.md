# bloodtorch

A rewrite of PyTorch in Blood. Status: the small core trains an MNIST classifier to 97.74%, in less time per epoch than PyTorch, and a news topic classifier to 92.24%. It also runs pre-trained DistilBERTs with the same scores as PyTorch: one for sentiment, and one that answers questions it wasn't trained on. GLiDE-0.4B, a stronger model for such questions, runs too.

Measured against pytorch/pytorch `7f8d66436db4` (2026-12-25) with Blood 0.0.21 (pre-alpha, so expect breaking changes).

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
- `nn.Linear`, `nn.EmbeddingBag`, cross-entropy and MSE losses, SGD with momentum, Adam
- `nn.Attention`, `nn.LayerNorm`, `nn.Rotary`, attention over a window, and `gelu`, for running models but not yet for training them
- Weights in the safetensors format, and reading BF16 ones. PyTorch gets the same score, 9,774 of 10,000, from the file Blood writes.

Not done:

- The other operators: convolution, pooling, sorting, integer division, einsum and more
- Other layers: one vector per word (`Embedding`), dropout, convolution
- Threads: every operator runs on one core, apart from any threads Accelerate starts itself

### Speed

Measured 2026-12-25 on an M4 Pro against PyTorch 2.16.0. An MNIST epoch takes 107-117 ms. PyTorch's best setup (one thread, fused Adam) takes 156 ms, and its default Adam 199 ms.

A news classifier epoch takes about 345 ms. PyTorch's best setup (one thread, `SparseAdam`) takes 1,062 ms, and its ordinary Adam 1,486 ms on twelve threads. Both sparse versions update only the word vectors a batch uses, about 6,400 of 524,288. PyTorch's times include joining each batch's word lists in Python.

DistilBERT takes 5.6 s for 892 short texts, one at a time. PyTorch takes 5.9 s on one thread and 6.7 s on twelve. On longer texts it falls behind: 2,004 news judgements take 21.7 s, against 14.8 s on one thread.

GLiDE-0.4B takes 51.3 s for 500 news questions, about 103 ms each. PyTorch takes 47.6 s on one thread.

Microseconds for a million `f32`:

| Operation | Blood | PyTorch, 1 thread | PyTorch, 10 threads |
|---|---|---|---|
| `exp` | 428 | 654 | 110 |
| `softmax` | 859 | 983 | 156 |
| `sum` | 36 | 36 | 41 |
| `relu` | 78 | 79 | 47 |
| `gelu` | 1,441 | 430 | 91 |
| `add` | 80 | 67 | 46 |
| `add` a row | 104 | 63 | 45 |
| transposed copy | 392 | 295 | 79 |

Matrix products use Accelerate in both. Blood's own `blas.Ref` is about 500x slower.

A closure is only built into a loop, where SIMD can reach it, if the function taking it is `@inline`, calls it from one place, and has no `from {}` on the closure's type.

Not included: GPU backends, `torch.compile`, distributed, quantization, ONNX, Python bindings.

## Commands

```sh
blood test                 # 211 tests, 168 of them generated from PyTorch's answers
tools/fetch_mnist.sh
blood build mnist.main -o ./mnist-train && ./mnist-train data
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
tools/fetch_decide.sh
blood build decide.main -o ./decide-model
./decide-model pick "My card was charged twice" billing shipping "a bug in the app"
uv run --no-project --with torch --with transformers python tools/verify_decide.py
tools/fetch_glide.sh
blood build ask.main -o ./ask-model
./ask-model choose "My card was charged twice" "What is this message about?" billing shipping "a bug in the app"
uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 python tools/verify_glide.py
tools/fetch_chances.sh
python3 tools/check_chances.py   # how far to trust GLiDE's percentages
blood bench -k ops_bench   # compare with the next line
uv run --no-project --with torch --with numpy python tools/bench_ops.py
python3 tools/usage.py     # five-hour Claude usage; exits 1 at 90%
```

Work pauses when the five-hour usage reaches 90% and picks up after it resets.
