# bloodtorch

A small rewrite of PyTorch's core in the [Blood](https://github.com/anomalyco/blood) language. It trains small classifiers and runs a pre-trained DistilBERT on a Mac's CPU, and its results are tested against PyTorch's own. It's a learning project, so expect breaking changes.

## What it can do

| Example | What it does | Result |
|---|---|---|
| [`examples/mnist`](examples/mnist) | Reads handwritten digits | 97.74% of test images right |
| [`examples/news`](examples/news) | Sorts news stories into four topics ([how it works](docs/news-classifier.md)) | 92.24% of test stories right |
| [`examples/sentiment`](examples/sentiment) | Runs DistilBERT to tell positive text from negative ([how it works](docs/sentiment.md)) | 91.06% of test sentences right, with the same scores as PyTorch |

A training pass is faster than PyTorch's best CPU setup for the first two, and DistilBERT runs at about PyTorch's speed. [PLAN.md](PLAN.md) has the measurements and what's missing.

## Try it

You need Blood 0.0.21 (`blood toolchain install 0.0.21`).

```sh
blood test

tools/fetch_news.sh        # AG News, free for non-commercial use
blood build news.main -o ./news-classifier
./news-classifier train    # about 2 seconds
./news-classifier classify "Striker scores twice as United win the cup final"
```

## Learn how it works

- [Training a model](docs/training.md): tensors, tapes, parameters and optimizers, for people new to machine learning
- [The news classifier](docs/news-classifier.md): how text becomes numbers, and why training is fast
- [Running DistilBERT](docs/sentiment.md): tokenizers, attention, and checking a real language model against PyTorch
- [Classifier models](docs/classifier-models.md): the main kinds, including Jev and Clef, and when to use each
