# Using the GPU

`ask`, `sentiment`, `teach` and `mnist --filters` run on a Mac's GPU, and fall back to the CPU if there isn't one that works. Put `--cpu` first to leave the GPU alone:

```sh
./ask-model choose "Where is my parcel?" "What is this message about?" billing shipping "something else"
./ask-model --cpu choose "Where is my parcel?" "What is this message about?" billing shipping "something else"
```

The answers are the same either way, to within rounding. The plain MNIST model, the news classifier and `decide` only use the CPU.

## How much faster is it?

On an M4 Max:

| | Blood, CPU | Blood, GPU | |
|---|---|---|---|
| GLiDE, a question about a news story | 62 ms | 15 ms | 4 times faster |
| GLiDE, the longest text it takes | 11.8 s | 1.3 s | 9 times |
| DistilBERT, 892 texts | 5.2 s | 0.3 s | about 18 times |
| Teaching DistilBERT, a step of 32 messages | 164 ms | 22 ms | 7 times |
| Teaching it all 77 bank labels | 2.5 minutes | 22 seconds | 7 times |
| Training the digit filters, a pass over 60,000 images | 2.8 s | 0.47 s | 6 times |

DistilBERT gains most because the GPU version reads many texts at once.

**For a single short question, the CPU is quicker** if you count starting the program: `ask` takes 0.25 seconds with the GPU and 0.16 without, because it has to compile the GPU's programs and copy the weights over. The GPU pays off from the third question or so. `ask` also needs more memory: 2.6 GB at its peak for a short question, against 1.6. For the longest texts it's 4.1 against 2.3, because attention needs room to work in.

## Against PyTorch on the same GPU

`tools/bench_gpu.py` runs both, one after the other, in about a minute:

| | Blood | PyTorch 2.16.0 |
|---|---|---|
| GLiDE, 100 questions one at a time | **1,500 ms** | 1,662 ms |
| DistilBERT, 872 sentences | **243 ms** | 257 ms (128 at a time, its best) |
| Teaching, a step of 32 messages | **22 ms** | 52 ms |
| Training the digit filters, a pass | 466 to 481 ms | 483 ms |

Blood takes 10% less time for GLiDE, 5% less for DistilBERT and 58% less for teaching, and the digit filters are level. `tools/verify_filters.py` times those. PyTorch's times vary from run to run, by up to 15% for GLiDE, so these are its best from five runs of the script against Blood's slower of two. The 5% is small enough that a different Mac or version could turn it around.

These are for a GPU that's already warmed up. In a new process, Blood's first run takes about 50 ms longer. PyTorch gets a run that isn't counted, too.

Part of the gain in teaching is that Blood doesn't pad short texts to the length of the longest, and only updates the vectors of words that a batch uses. PyTorch updates all 30,522.

## Does it match PyTorch?

Yes, as closely as the CPU version does. Differences are the largest found:

| | GPU | CPU |
|---|---|---|
| GLiDE's chances, 886 questions | 0.000003 | 0.000003 |
| DistilBERT's scores, 892 texts | 0.000014 | 0.000015 |
| Loss over 20 steps of teaching | 0.0002 | 0.0002 |
| Weights after them, as a share of how far they moved | 1.4% | 1.4% |

Accuracy is the same on every set. When this was measured, the model taught on the GPU got 2,850 of 3,080 bank messages right, give or take one from run to run, and the one taught on the CPU got 2,848.

`tools/verify_glide.py`, `verify_sentiment.py` and `verify_teach.py` check both the GPU and the CPU.

## How it works

The [`metal`](../metal) package talks to Metal, Apple's interface to the GPU, straight from Blood.

- **`kernels.blood`** holds the small programs that run on the GPU, in Apple's Metal language. The GPU runs each one on thousands of threads.
- **`gpu.blood`** finds the GPU, hands out its memory and lines up work. Operations don't run when they're called. They join a line, and `read` waits for the line to finish. That keeps the GPU busy while the CPU prepares what's next.
- **`ops.blood`** has the operations that models use: matrix products, attention, layer norm and so on.
- **`tape.blood`** records operations and works out gradients, like `bloodtorch.Tape`, and has Adam.

`distilbert.Runner` and `glide.Runner` hold a model wherever it runs, so a program is written once for both.

**Matrix products** take most of the time, so Apple's own kernel does them. The first version here used one of ours for all but the biggest, because Apple's looked slow to start. That was a mistake in the timing: it counted the CPU's work to set up each product, which in a real model happens while the GPU is busy with earlier ones. On the GPU alone, Apple's kernel is about twice as fast at every size we tried. Dropping ours made GLiDE about 30% faster on a short text.

There are three exceptions, all for shapes that the language models rarely use. They were measured on the GPU's own time, well above what setting up a product costs:

| | Apple's kernel | Instead |
|---|---|---|
| Rows of 16 numbers or fewer, such as 9 for a 3 x 3 filter | 93 µs | 33 µs, with a plain kernel |
| Tall arrays with a result of 512 numbers or fewer | 155 µs | 46 µs, adding up 32 rows at a time |
| Other arrays at least 4,096 rows tall | 88 µs | 54 µs, with Apple's kernel on 16 parts |

**Some smaller things** helped as well:

- Sending work 8 operations at a time instead of 64, so the GPU starts sooner. Training on digits reads nothing back until the end of a pass, so it sends 32.
- Running threads in groups of 1,024 instead of 256 for the simplest steps, such as `relu`. On large arrays that takes less than half the time. `Gpu.open` asks what each kernel's limit is, because some GPUs allow fewer.
- Reading up to 8,192 words of short texts at once instead of 4,096.
- Comparing at most 256 words with each other when they come from different texts, instead of 512. Words from different texts can't see each other, so most of those comparisons are thrown away.

### Filters

`bloodtorch` keeps an image's channels one after another. The GPU version keeps a pixel's channels side by side, so that a matrix product's result is already the next layer's images. A layer writes out every patch as a row, then multiplies them by the filters.

The first version took 1,465 ms a pass. Timing each step showed that more than half of that went on things other than the matrix products:

- **Adding up columns** was the slowest step, at 255 µs. Only 1,024 threads shared 50,176 rows. Now each thread adds up 32 rows, in a few rounds, and it takes 23.
- **Copying patches and undoing it** worked out where to look for every number. Now a thread does that once for each patch: 26 µs instead of 93.
- **Pooling's gradient** had each number check whether it was the largest in its square. Now one thread fills in the whole square: 20 µs instead of 91.

**A bug worth knowing about.** GPU threads run at the same time, so one can overwrite memory that another is still reading. Our old matrix kernel did that at the edges of wide results. One answer came out as 92.4% instead of 89.5%, which looks perfectly believable. Only comparing with the CPU showed it. If you add a kernel that shares memory between threads, put a `threadgroup_barrier` between one use and the next, and test it with wide arrays whose sizes don't divide by 32.

## Limits

- **Macs only.** It needs a GPU that runs threads in groups of 32, or it uses the CPU.
- **Only what these models need** is here. Pooling squares can't overlap, for example, and there's no `EmbeddingBag`, which is why the news classifier can't use it.
- **`f32` only.** Half-size numbers would halve the memory, but PyTorch wasn't any faster with them on GLiDE here.
- `blood test` checks the operations and training steps against the CPU, so it needs a Mac with a GPU. It doesn't cover the whole models: run the `verify` scripts after changing anything here.
