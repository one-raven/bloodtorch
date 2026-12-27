# Teaching DistilBERT your own labels

`examples/teach` takes a language model that already knows English and teaches it to sort text into labels you choose. This is called **fine-tuning**. With 100 examples it learned five kinds of bank message in 33 seconds on the CPU, and got 97.5% of 200 new ones right.

```sh
tools/fetch_teach.sh    # DistilBERT (268 MB, Apache 2.0) and BANKING77 (CC BY 4.0)
blood build teach.main -o ./teach-model

./teach-model train data/teach/banking-train.csv data/teach/banking    # about 22 seconds
./teach-model check data/teach/banking-test.csv data/teach/banking
./teach-model classify data/teach/banking "I think someone stole my card"
./teach-model sort data/teach/banking data/messages.txt data/sorted.csv    # a whole file: 3,080 messages take 0.8 seconds
./teach-model review data/my-examples.csv data/to-check.csv    # examples that may be labelled wrong
```

To use your own examples, [label them with some help from GLiDE](label.md), or put them in a CSV file with a header row, then a text and its label on each row:

```csv
text,label
"My card was charged twice",billing
"The app closes when I open settings",bug
```

More columns are fine if two of them are called `text` and `label`, so it can also learn from [what GLiDE's `sort` writes](glide.md#try-it).

`check` says how many labels in a file the model gets right, and which ones it mixes up most. If two labels often swap, they may need more examples, or to be one label.

`sort` reads a file with a text on each line, or a `.csv` file with a column called `text`. It writes a CSV file with each text, its label, the chance of that from 0 to 1, and whether the text is `familiar`: like the examples it learned from ([more below](#how-far-to-trust-it)).

`train` writes the model to the folder you name: about 134 MB, and 3 KB for each example, along with a copy of the examples. It keeps one example in ten back and shows how many of those it gets right after each pass. Nothing leaves your computer. This repo is public and git ignores `data/`, so that's a safe place for private examples and for models taught with them.

## Do you need to teach one at all?

GLiDE can [sort a file](glide.md#try-it) without any examples: `./ask-model sort`. On the same test messages, giving it only the labels' names:

| Labels | GLiDE, no examples | Taught model | Time for all of them |
|---|---|---|---|
| 5 that are easy to tell apart | 197 of 200 (98.5%) | 195 of 200 (97.5%) with 100 examples | GLiDE: 2 seconds |
| All 77 | 2,658 of 3,080 (86.3%) | 2,437 (79.1%) with 770 examples, 2,842 (92.3%) with 10,003 | GLiDE: 229 seconds. Taught: 0.8 |

With all 77 labels, a taught model came close to GLiDE at 20 examples of each (85.5%), passed it at 30 (88.0%), and was clearly ahead at 50 (90.1%).

**How many examples you need depends on what the labels are about.** Topics have telltale words, and opinions don't. These are averages over 5 sets, on texts that weren't used to teach:

| Examples of each label | News stories, 4 topics | Film reviews, positive or negative |
|---|---|---|
| 5 | 75.3% | 56.3% |
| 10 | 81.2% | 61.5% |
| 20 | 84.3% | 69.3% |
| 50 | 86.7% | 71.6% |
| GLiDE, with none | 82.2% of 500 | 93.6% of 872 |

For film reviews, 100 labelled examples were nowhere near GLiDE with none. Guessing gets 50% there.

So try GLiDE first. With fewer than about 50 examples of each label, [tuning GLiDE](glide.md#learning-from-your-examples) beat teaching a model in nearly every test. Teach a model when you have 30 to 50 examples of each label and they are topics, when labels need knowledge that their names don't give away, or when you have a lot of texts to get through. BANKING77 is well known, so GLiDE may have seen some of it in training, and could do worse on your texts.

You can also have both: [let GLiDE label the texts and teach a fast model from that](your-own-texts.md#3-teach-a-fast-model), or combine its labels with yours.

## How many examples does it need?

BANKING77 is 13,083 messages to a bank, each with one of 77 reasons for writing. All of these are scored on test messages the model never saw:

| Labels | Examples | Passes | Test messages right |
|---|---|---|---|
| 5 that are easy to tell apart | 100 (20 each) | 67 | 195 of 200 (97.5%) |
| All 77 | 770 (10 each) | 22 | 2,437 of 3,080 (79.1%) |
| All 77 | 1,540 (20 each) | 13 | 2,633 of 3,080 (85.5%) |
| All 77 | 2,310 (30 each) | 9 | 2,711 of 3,080 (88.0%) |
| All 77 | 3,826 (up to 50 each) | 6 | 2,776 of 3,080 (90.1%) |
| All 77 | 10,003 (35 to 187 each) | 3 | 2,842 of 3,080 (92.3%) |

[The dataset's authors](https://arxiv.org/abs/2003.04807) report 93.7% with all the examples and 83.4% with 10 per label, for BERT, which is about twice the size.

The number of passes matters when there are few examples. With the 100 above, three passes only got 81.5% right. Many labels need more too: with 20 examples of each of the 77, five passes got 79.9% and fourteen got 83.3%. So `train` does at least 3 passes, at least 200 steps of 32 examples, and at least 8 steps for each label. That's where accuracy levelled off on training messages that weren't used. To choose for yourself, add a number: `./teach-model train examples.csv out 20`.

### Your labels' names count too

`train` also shows the model each label's own name three times a pass, as if it were an example: "lost or stolen card" for `lost_or_stolen_card`. So **give labels names that say what they mean**. These are averages over 2 to 6 sets of training messages that weren't used to teach:

| Labels | Examples of each | Without names | With names | With names that say nothing, like `cat_1` |
|---|---|---|---|---|
| 5 | 5 | 92.0% | 93.8% | 91.6% |
| 5 | 10 | 94.5% | 95.1% | 94.3% |
| 10 | 10 | 90.4% | 90.6% | 89.6% |
| 20 | 10 | 86.4% | 86.3% | |
| 77 | 5 | 64.5% | 67.7% | |
| 77 | 10 | 75.3% | 77.4% | 76.2% |

It helps most when there are very few examples, and stops mattering when there are plenty. Single sets moved by up to 5 points either way, so don't expect the average every time.

These were tried and left out:

- **Counting the names six times** did no better than three.
- **A correction from the nearest examples** changed accuracy by less than a point.
- **Starting from a DistilBERT trained for search**, [`msmarco-distilbert-base-tas-b`](https://huggingface.co/sentence-transformers/msmarco-distilbert-base-tas-b). It was up to 3 points better on bank messages, but up to 3 worse on news, and from 4 better to 4 worse on film reviews.

## How far to trust it

There are two ways to be wrong, and each needs its own check. `tools/check_teach.py` measures both on BANKING77's test messages, in about a minute.

**It picks the wrong one of your labels.** The percentage covers this:

| It said | Right, with 77 labels and 770 examples | Right, with 77 labels and 10,003 examples |
|---|---|---|
| Under 50% | 37% | 38% |
| 50 to 70% | 56% | 61% |
| 70 to 90% | 78% | 83% |
| 90% or more | 96% | 99% |

So a stated 90% is about right, and lower ones are close too. This is the average gap between what the model said and how often it was right, over 18 sets of bank messages (before `train` used the labels' names):

| Labels | Examples of each | Said, on average | Right | Gap |
|---|---|---|---|---|
| 5 | 20 | 98.2% | 94.0% | 4.4% |
| 10 | 20 | 95.3% | 92.5% | 3.7% |
| 20 | 20 | 88.3% | 89.0% | 3.5% |
| 77 | 10 | 78.4% | 75.6% | 3.6% |
| 77 | 30 | 87.7% | 86.9% | 2.5% |
| 77 | all | 91.4% | 92.6% | 1.9% |

Too little training spoils this. When `train` stopped after 200 steps whatever the number of labels, the model with 77 labels and 10 examples of each said 47% on average and was right 73% of the time.

The usual fix for percentages that are off is **temperature scaling**: multiply the scores by a number chosen to fit the held-back examples. It was tried here and left out. With enough training it closed the gap by less than one point, and with only 10 held-back examples it needed care not to make things worse.

**The text doesn't fit any of your labels.** The percentage doesn't cover this, because it only compares your labels with each other. The model taught with 100 examples was at least 90% sure about half the messages on subjects it had never seen. So `train` also keeps what the model makes of each example, as 768 numbers. A new text is **familiar** if its numbers point in nearly the same direction as those of some example. How near is set by the held-back examples: 90% of them have to count as familiar.

| Taught with | Familiar: messages that fit a label | Familiar: other bank messages | Familiar: news stories |
|---|---|---|---|
| 5 labels, 100 examples | 83.0% | 9.4% | 0.0% |
| 77 labels, 770 examples | 90.7% | | 4.0% |
| 77 labels, 10,003 examples | 88.9% | | 0.0% |

So it's good at spotting texts about something else entirely, and only fair at near misses. It also marks 1 or 2 in 10 good texts as unfamiliar, but those deserve a look too: with all 77 labels, 96% of familiar messages were labelled right, and 62% of unfamiliar ones.

With 100 examples only 10 are held back, so the cutoff partly depends on luck. In a simulation with 40 labels, it let through anywhere from 16% to 65% of near misses.

`classify` prints the closest example too. If a label looks wrong, that often shows why.

Other signals were tried in PyTorch: the percentage, the raw scores, and the distance to each label's average. The closest example was best or close to it, and it's the easiest to explain.

## Finding wrong labels in your examples

A model learns your mistakes along with everything else. `review` looks for them:

```
row 8728: My transfer is pending too long.
  you said balance_not_updated_after_bank_transfer, the model says pending_transfer (97.74%)
```

It splits the examples into five parts and labels each part with a model taught on the other four, so no example is judged by a model that has seen its label. Where the model disagrees with you, the example goes in the CSV file you name, with the surest disagreements first. The row numbers match a spreadsheet's. It never changes your examples.

`tools/check_review.py` tests this by giving one bank message in ten a wrong label on purpose, in 12 sets of 100 to 400:

| | |
|---|---|
| Wrong labels it listed | 269 of 270 |
| Everything it listed | 559 |

So about half of what it lists is fine as it is. The list is for you to read, not to apply: some are the model's own mistakes, and others could go either way. The wrong labels here were picked at random, and a mix-up between two similar labels would be harder to spot.

The first line it prints, how many labels the models agreed with, is also a rough guide to how good a model taught with these examples would be. It takes about 20 seconds for 100 to 400 examples, and a minute and a half for 10,003.

`compare` is another way to find them. It lists the texts that two labelled files disagree on, such as GLiDE's labels and a taught model's. [Sorting your own texts](your-own-texts.md#4-check-only-the-texts-that-need-it) shows when that's worth doing, and `tools/check_compare.py` has the measurements.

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

PyTorch also got exactly 2,848 of 3,080 from the weights Blood wrote, and 2,855 when it did the training with much the same recipe. That was before the labels' names were added.

## Speed

Milliseconds for one step of 32 bank messages, the middle of 20, on an M4 Max's CPU:

| Blood, up to 4 threads | PyTorch, 1 | PyTorch, 4 | PyTorch, 6 | PyTorch, 12 |
|---|---|---|---|---|
| **164** | 448 | 239 | 219 | 204 |

That's 20% less time than PyTorch's best on the CPU. Part of the gain is from not padding, so it would shrink if every text were the same length.

On this Mac's GPU, which `teach` uses unless you put `--cpu` first, a step takes 22 ms, against 52 for PyTorch. All 10,003 examples take about 22 seconds. [Using the GPU](gpu.md) has more.

## Limits

- **It always picks a label**, even for a text that fits none. Check `familiar` before you trust it. If near misses are common, add "something else" as a label with its own examples.
- **Models taught before December 27, 2026 don't work any more**, because they have no examples to compare with. Teach them again.
- **Labels that mean nearly the same thing need more examples.** That's the difference between the first two rows of the first table.
- **It only knows English**, and ignores text past 512 tokens.
- **Every model is a full copy**, at least 134 MB, however few examples it learned from. That's half of DistilBERT's own size: training uses full precision, then each number is rounded from 32 bits to 16 (BF16). With all 77 labels, the full-size and half-size versions of a model both got 2,849 of 3,080 test messages right. Older full-size models still work.
- `blood test` checks each part of training against PyTorch, but not the whole model, whose weights are too big for the repo. After changing it, run `tools/verify_teach.py`, which takes about a minute.
