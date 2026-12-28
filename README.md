# bloodtorch

A small rewrite of PyTorch's core in the [Blood](https://github.com/anomalyco/blood) language. It trains classifiers, including a pre-trained language model on labels of your own, and runs other language models, on a Mac's CPU or GPU, and its results are tested against PyTorch's own. It's a learning project, so expect breaking changes.

## What it can do

| Example | What it does | Result |
|---|---|---|
| [`examples/mnist`](examples/mnist) | Reads handwritten digits, with or without filters ([how it works](docs/digits.md)) | 99.44% of test images right with filters, 97.74% without. Reads digits from your own pictures |
| [`examples/news`](examples/news) | Sorts news stories into four topics ([how it works](docs/news-classifier.md)) | 92.24% of test stories right |
| [`examples/sentiment`](examples/sentiment) | Runs DistilBERT to tell positive text from negative ([how it works](docs/sentiment.md)) | 91.06% of test sentences right, with the same scores as PyTorch |
| [`examples/teach`](examples/teach) | Teaches DistilBERT to sort text into your own labels ([how it works](docs/teach.md)) | 92.27% of bank messages right, with 77 labels. With 5 labels and 100 examples, 97.5%. Says when a text isn't like anything it learned, and finds examples that may be labelled wrong |
| [`examples/label`](examples/label) | Helps you label your own texts for `teach`, with suggestions from GLiDE ([how it works](docs/label.md)) | Saves after every answer. Hides some suggestions, to check you aren't just agreeing |
| [`examples/decide`](examples/decide) | Answers questions you make up about a text, with no training ([how it works](docs/decide.md)) | Right topic for 63.8% of news stories, choosing from four |
| [`examples/commands`](examples/commands) | Understands typed smart home commands ([how it works](docs/commands.md)) | 96.9% of 2,818 real requests right, in millionths of a second each. You describe your own commands in a text file, and it trains a 4 MB model in about 2 seconds. Also runs on Linux |
| [`examples/ask`](examples/ask) | The same with GLiDE-0.4B, a larger and newer model ([how it works](docs/glide.md)) | 37 of 40 customer messages sorted right, where `decide` gets 14. Sorts whole files with no training. Can also learn from your examples in seconds: 25 for each of 4 news topics took it from 81.5% right to 87.8%. Up to 5 questions can share one read of a text |

On this Mac's CPU, MNIST without filters, the news classifier, DistilBERT and GLiDE all run faster than PyTorch does at any number of threads, by 6% to 61%. With filters, MNIST is 8% faster with 4 threads on each side, but PyTorch with 12 is 3% faster than that. Teaching DistilBERT takes 20% less time than in PyTorch on the CPU, using at most 4 threads.

GLiDE, DistilBERT and the digit filters can also use the Mac's GPU, which is 4 to 18 times faster than the CPU. There, teaching DistilBERT takes less than half as long as in PyTorch on the same GPU, running the language models takes 5% to 10% less time, and the digit filters are level. [Using the GPU](docs/gpu.md) has the numbers.

[The CPU timings](docs/threads.md) also show where PyTorch still wins, and [PLAN.md](PLAN.md) lists what's missing.

## Try it

You need Blood 0.0.25. With [mise](https://mise.jdx.dev), `mise install` in this folder gets it, because `mise.toml` pins the version.

```sh
blood test

tools/fetch_news.sh        # AG News, free for non-commercial use
blood build news.main -o ./news-classifier
./news-classifier train    # about 2 seconds
./news-classifier classify "Striker scores twice as United win the cup final"
```

To sort texts of your own, follow [Sorting your own texts, start to finish](docs/your-own-texts.md).

## Learn how it works

- [Training a model](docs/training.md): tensors, tapes, parameters and optimizers, for people new to machine learning
- [Reading digits with filters](docs/digits.md): what convolution is, and how it becomes a matrix product
- [The news classifier](docs/news-classifier.md): how text becomes numbers, and why training is fast
- [Running DistilBERT](docs/sentiment.md): tokenizers, attention, and checking a real language model against PyTorch
- [Teaching DistilBERT your own labels](docs/teach.md): fine-tuning, and how many examples it needs
- [Labelling your own texts](docs/label.md): making examples to teach with, and not copying a model's mistakes
- [The decision model](docs/decide.md): one model for any question, and how far to trust it
- [Running GLiDE](docs/glide.md): a stronger decision model, and what's different inside
- [Using several threads](docs/threads.md): what it's worth splitting up, and timings against PyTorch
- [Using the GPU](docs/gpu.md): what it speeds up, timings against PyTorch, and how it works
- [Choosing a stronger decision model](docs/decide-models.md): four newer models on the same tests
- [Understanding smart home commands](docs/commands.md): a tiny model for one job, and when it should ask first
- [Classifier models](docs/classifier-models.md): the main kinds, including Jev and Clef, and when to use each
