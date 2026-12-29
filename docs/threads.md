# Using several threads

This is about the CPU. `sentiment` and `teach` use [the GPU](gpu.md) if there is one, so add `--cpu` first to repeat these timings.

Blood splits big operations across up to 4 threads. On all four models here, it's faster than PyTorch is at any number of threads. On single operations it isn't always: PyTorch wins most of those.

## Whole models

In milliseconds, on an M4 Max, against PyTorch 2.16.0. Lower is better, and PyTorch's best is in bold. GLiDE, a larger language model, is no longer in this repo, but its timings show what threads do for a bigger one.

| Threads | GLiDE, 20 questions | DistilBERT, 200 sentences | MNIST, one pass | News, one pass |
|---|---|---|---|---|
| **Blood, up to 4** | **1,288** | **1,053** | **108** | **352** |
| PyTorch, 1 | 1,821 | **1,125** | **144** | 1,033 |
| PyTorch, 2 | 1,627 | 1,167 | 183 | 954 |
| PyTorch, 4 | 1,473 | 1,153 | 191 | **896** |
| PyTorch, 6 | **1,453** | 1,199 | 238 | 1,002 |
| PyTorch, 8 | 1,472 | 1,233 | 276 | 1,153 |
| PyTorch, 12 | 1,571 | 1,327 | 370 | 1,412 |
| Time saved, against PyTorch's best | 11% | 6% | 25% | 61% |

These are for running language models, and for training the other two. [Teaching DistilBERT](teach.md#speed) has its own timings.

GLiDE took 1,960 ms before this work, and DistilBERT 1,135. MNIST and news took about as long as they do now: most of their arrays are too small to be worth splitting.

Both sides hand matrix products to Apple's Accelerate library, which uses about two cores whatever these settings say. The thread counts leave that out for both.

`tools/bench_models.py` has PyTorch's side for the other three. Blood's programs print their own times.

## Single operations

Microseconds for a million `f32`, the middle of 300 runs:

| Operation | Blood, 1 thread | Blood, 4 | PyTorch, 1 thread | PyTorch, 4 | PyTorch, 12 |
|---|---|---|---|---|---|
| `add` | 108 | 50 | 68 | **33** | 48 |
| `add` a row | 108 | 57 | 63 | **32** | 47 |
| `exp` | 438 | 139 | 672 | 187 | **105** |
| `sum` | 36 | **20** | 37 | 26 | 44 |
| `relu` | 81 | 49 | 80 | **36** | 49 |
| `gelu` | 480 | 149 | 427 | 125 | **85** |
| transposed copy | 387 | 140 | 315 | 97 | **89** |
| `softmax` | 567 | 195 | 1,025 | 278 | **133** |

With 4 threads each, Blood is faster at `exp`, `sum` and `softmax`, and slower at the other five. Much of what's left of that gap is Blood clearing memory. It fills every new array with zeros, on one thread, and an ordinary package can't ask it not to. For a million `f32` that's about 20 of the 50 microseconds. The same additions into memory that's already there take 26, against PyTorch's 33. Run `./ops-times` (from `blood build ops.main -o ./ops-times`) and `tools/bench_ops.py` to repeat this.

## How it works

An operation asks [`threads.share`](../bloodtorch/threads.blood) how much each thread should take. Handing work over has a cost, so each kind of operation knows how many numbers take one thread about 10 microseconds, and anything smaller stays on one thread. The pieces go to `std.tasks.par_for_chunks_mut`, which gives each thread its own part of the result to write.

How work is cut depends only on its size, not on how many cores are free, so running the same program again gives the same answers.

A program chooses the threads by providing `std.tasks.PoolTasks`. Functions that may use them say so with `needs { std.tasks.Tasks }`.

## Why 4 threads

GLiDE's time for the same 20 questions:

| Most threads | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| Milliseconds | 1,545 | 1,390 | 1,320 | 1,285 | 1,260 |

Two threads already beat PyTorch's best. Going from 4 to 6 saves only 2% more and keeps two more cores busy.

## Loading a model

GLiDE's file holds its weights at half size (BF16), so each number has to be widened to an `f32`. [`safetensors.open`](../bloodtorch/safetensors.blood) reads one tensor at a time. Up to 4 threads each read and widen their own part of it, 262,144 numbers at a time.

One short question to GLiDE, counting starting the program, the middle of 9 runs:

| | One thread, a whole tensor at a time | Now |
|---|---|---|
| CPU | 0.45 s, 2.1 GB | 0.16 s, 1.6 GB |
| GPU | 0.54 s, 2.9 GB | 0.25 s, 2.6 GB |

The small reads are what save the memory, because the program never holds a whole tensor twice. If the disk fails partway, the threads finish and then `open` fails, so you never get a model with gaps in it.

These runs had the file in the Mac's memory already. The first run after a restart also has to wait for the disk.

## What helped besides threads

- **`softmax` 8 numbers at a time.** The compiler was working through its `exp` one number at a time. Writing it with vector instructions made that step of GLiDE 2.5 times faster on one thread, which did more than threads alone could.
- **Turning one set of weights.** Accelerate multiplies GLiDE's widest matrices about 15% faster with rows and columns swapped, so they're swapped once when the model loads. The other three shapes were slower that way.
- **Splitting up matrix products didn't help.** Cutting them into 2 to 4 pieces was slower or no better, because Accelerate already does it.
