# Using the GPU

`ask`, `sentiment` and `teach` run on a Mac's GPU, and fall back to the CPU if there isn't one that works. Put `--cpu` first to leave the GPU alone:

```sh
./ask-model choose "Where is my parcel?" "What is this message about?" billing shipping "something else"
./ask-model --cpu choose "Where is my parcel?" "What is this message about?" billing shipping "something else"
```

The answers are the same either way, to within rounding. MNIST, the news classifier and `decide` only use the CPU.

## How much faster is it?

On an M4 Max:

| | Blood, CPU | Blood, GPU | |
|---|---|---|---|
| GLiDE, a question about a news story | 62 ms | 18 ms | 3.4 times faster |
| GLiDE, the longest text it takes | 11.8 s | 1.3 s | 9 times |
| DistilBERT, 892 texts | 5.2 s | 0.3 s | about 17 times |
| Teaching DistilBERT, a step of 32 messages | 164 ms | 26 ms | 6 times |
| Teaching it all 77 bank labels | 2.5 minutes | 25 seconds | 6 times |

DistilBERT gains most because the GPU version reads many texts at once.

**For a single short question, the CPU is quicker** if you count starting the program: `ask` takes 0.55 seconds with the GPU and 0.44 without, because it has to compile the GPU's programs and copy the weights over. The GPU pays off from the third question or so. `ask` also needs more memory while it starts: 4.3 GB at its peak, against 2.7.

## Against PyTorch on the same GPU

`tools/bench_gpu.py` runs both, one after the other, in about a minute:

| | Blood | PyTorch 2.16.0 |
|---|---|---|
| GLiDE, 100 questions one at a time | 1,847 ms | **1,662 ms** |
| DistilBERT, 872 sentences | 294 ms | **266 ms** (256 at a time, its best) |
| Teaching, a step of 32 messages | **26 ms** | 52 ms |

PyTorch is about 10% faster at running the models. Blood takes half the time to teach one. Part of that is that Blood doesn't pad short texts to the length of the longest, and only updates the vectors of words that a batch uses. PyTorch updates all 30,522.

## Does it match PyTorch?

Yes, as closely as the CPU version does. Differences are the largest found:

| | GPU | CPU |
|---|---|---|
| GLiDE's chances, 886 questions | 0.000003 | 0.000003 |
| DistilBERT's scores, 892 texts | 0.000017 | 0.000015 |
| Loss over 20 steps of teaching | 0.0002 | 0.0002 |
| Weights after them, as a share of how far they moved | 1.4% | 1.4% |

Accuracy is the same on every set. The model taught on the GPU gets 2,850 of 3,080 bank messages right, and the one taught on the CPU got 2,848.

`tools/verify_glide.py`, `verify_sentiment.py` and `verify_teach.py` check both the GPU and the CPU.

## How it works

The [`metal`](../metal) package talks to Metal, Apple's interface to the GPU, straight from Blood.

- **`kernels.blood`** holds the small programs that run on the GPU, in Apple's Metal language. The GPU runs each one on thousands of threads.
- **`gpu.blood`** finds the GPU, hands out its memory and lines up work. Operations don't run when they're called. They join a line, and `read` waits for the line to finish. That keeps the GPU busy while the CPU prepares what's next.
- **`ops.blood`** has the operations that models use: matrix products, attention, layer norm and so on.
- **`tape.blood`** records operations and works out gradients, like `bloodtorch.Tape`, and has Adam.

`distilbert.Runner` and `glide.Runner` hold a model wherever it runs, so a program is written once for both.

**Matrix products** take most of the time, and there are two ways to do them. Apple's is fast for big ones, but costs the GPU about 60 microseconds to set up. Ours starts at once. So products under 300 million multiplications use ours and the rest use Apple's:

| Product, in microseconds | Apple's | Ours |
|---|---|---|
| 16 of 150 x 64 x 150 | 73 | **16** |
| 16 x 768 x 768 | 86 | **58** |
| 150 x 1024 x 1024 | 168 | **94** |
| 480 x 768 x 768 | 103 | 101 |
| 150 x 1024 x 3072 | **154** | 193 |
| 300 x 1024 x 5120 | **306** | 550 |

**A bug worth knowing about.** GPU threads run at the same time, so one can overwrite memory that another is still reading. An early version of our matrix product did that at the edges of wide results. Answers were off by up to 3 percentage points on some lengths of text, and looked perfectly believable. Only comparing with the CPU showed it. If you add a kernel that shares memory between threads, put a `threadgroup_barrier` between one use and the next, and test it at sizes that don't divide by 32.

## Limits

- **Macs only.** It needs a GPU that runs threads in groups of 32, or it uses the CPU.
- **Only what these two models need** is here. There's no GPU version of `EmbeddingBag`, for example, which is why the news classifier can't use it.
- **`f32` only.** Half-size numbers would halve the memory, but PyTorch wasn't any faster with them on GLiDE here.
- `blood test` checks the operations and training steps against the CPU, so it needs a Mac with a GPU. It doesn't cover the whole models: run the `verify` scripts after changing anything here.
