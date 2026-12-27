# Teaching DistilBERT your own labels

`examples/teach` takes a language model that already knows English and teaches it to sort text into labels you choose. This is called **fine-tuning**. With 100 examples it learned five kinds of bank message in 33 seconds on the CPU, and got 97.5% of 200 new ones right.

```sh
tools/fetch_teach.sh    # DistilBERT (268 MB, Apache 2.0) and BANKING77 (CC BY 4.0)
blood build teach.main -o ./teach-model

./teach-model train data/teach/banking-train.csv data/teach/banking    # about 22 seconds
./teach-model check data/teach/banking-test.csv data/teach/banking
./teach-model classify data/teach/banking "I think someone stole my card"
```

To use your own examples, [label them with some help from GLiDE](label.md), or put them in a CSV file with a header row, then a text and its label on each row:

```csv
text,label
"My card was charged twice",billing
"The app closes when I open settings",bug
```

`train` writes the model to the folder you name, about 268 MB. It keeps one example in ten back and shows how many of those it gets right after each pass. Nothing leaves your computer. This repo is public and git ignores `data/`, so that's a safe place for private examples and for models taught with them.

## How many examples does it need?

BANKING77 is 13,083 messages to a bank, each with one of 77 reasons for writing. All of these are scored on test messages the model never saw:

| Labels | Examples | Passes | Test messages right |
|---|---|---|---|
| 5 that are easy to tell apart | 100 (20 each) | 67 | 195 of 200 (97.5%) |
| All 77 | 770 (10 each) | 10 | 2,266 of 3,080 (73.6%) |
| All 77 | 10,003 (35 to 187 each) | 3 | 2,848 of 3,080 (92.5%) |

[The dataset's authors](https://arxiv.org/abs/2003.04807) report 93.7% with all the examples and 83.4% with 10 per label, for BERT, which is about twice the size.

The number of passes matters when there are few examples. With the 100 above, three passes only got 81.5% right. So `train` does at least 3 passes and at least 200 steps of 32 examples. To choose for yourself, add a number: `./teach-model train examples.csv out 20`.

## How it works

1. **Start from a model that knows English.** DistilBERT learned by guessing missing words in a lot of text. `Model.untrained` throws away its word-guessing layer and adds two new ones that score your labels, which start out random.
2. **Run a batch of 32 texts on a tape.** This is the same model as in [Running DistilBERT](sentiment.md), but the tape records each step. The texts are laid end to end, and attention only looks within each one. PyTorch code usually pads them all to the length of the longest instead.
3. **Work backwards and adjust.** [Training a model](training.md) explains this part. All 67 million weights can learn, not only the new layers, but word vectors only change if the batch uses the word.
4. **Take smaller steps over time.** The learning rate starts at 0.0001 and falls to zero by the end, which settles the model down.

The usual recipe also has dropout, which hides random numbers during training, and gradient clipping, which limits big steps. In PyTorch, the model got 91.3% of held-back messages right without them and 90.3% with both, so they're left out.

## Does it match PyTorch?

Yes. `tools/verify_teach.py` starts both from the same weights and gives them the same 20 batches:

| | Blood and PyTorch | PyTorch on 1 thread and on 4 |
|---|---|---|
| Biggest difference in loss | 0.0002 | 0.001 |
| How far apart the weights end, as a share of how far they moved | 1.4% | 1.2% |

So Blood differs from PyTorch about as much as PyTorch differs from itself. Tiny rounding differences grow in training because Adam scales small gradients up.

PyTorch also gets exactly 2,848 of 3,080 from the weights Blood wrote. When PyTorch does the training with much the same recipe, it gets 2,855.

## Speed

Milliseconds for one step of 32 bank messages, the middle of 20, on an M4 Max's CPU:

| Blood, up to 4 threads | PyTorch, 1 | PyTorch, 4 | PyTorch, 6 | PyTorch, 12 |
|---|---|---|---|---|
| **164** | 448 | 239 | 219 | 204 |

That's 20% less time than PyTorch's best on the CPU. Part of the gain is from not padding, so it would shrink if every text were the same length.

On this Mac's GPU, which `teach` uses unless you put `--cpu` first, a step takes 22 ms, against 52 for PyTorch. All 10,003 examples take about 22 seconds. [Using the GPU](gpu.md) has more.

## Limits

- **It always picks a label.** The model taught five kinds of bank message says "What's the weather like?" is 77% `exchange_rate`. If you need "something else", add it as a label with its own examples.
- **Its percentages are unchecked.** Nobody has measured whether 90% is right 90% of the time.
- **Labels that mean nearly the same thing need more examples.** That's the difference between the first two rows of the first table.
- **It only knows English**, and ignores text past 512 tokens.
- **Every model is a full copy**, about 268 MB, however few examples it learned from.
- `blood test` checks each part of training against PyTorch, but not the whole model, whose weights are too big for the repo. After changing it, run `tools/verify_teach.py`, which takes about a minute.
