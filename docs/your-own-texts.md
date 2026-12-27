# Sorting your own texts, start to finish

You have a pile of texts and want each one labelled. This goes from nothing to a fast model of your own, one step at a time. Stop as soon as the result is good enough. Everything runs on your computer, and git ignores `data/`, so keep private texts there.

```sh
tools/fetch_glide.sh && tools/fetch_teach.sh    # the two models, about 1.1 GB
blood build ask.main -o ./ask-model
blood build teach.main -o ./teach-model
blood build label.main -o ./label-texts
```

Put the texts in `data/messages.txt`, one on each line, or in a `.csv` file with a column called `text`.

## 1. Ask GLiDE

```sh
./ask-model sort data/messages.txt data/sorted.csv "What is this message about?" billing shipping "bug: a bug in the app" "other: something else"
```

This needs no examples, only names for the labels. Open `data/sorted.csv` and read about 50 rows. If a label goes wrong often, describe it after a colon, as `bug` does here, and run it again. **If the labels look right and it's fast enough, you're done.**

## 2. Find out how good it really is

Reading its answers makes you likely to agree with them. For a fair number, label about 100 texts yourself:

```sh
./label-texts data/messages.txt data/examples.csv billing shipping "bug: a bug in the app" "other: something else"
```

It hides GLiDE's suggestion for about one text in five. At the end, how often GLiDE agreed with you on those is the number to trust. [Labelling your own texts](label.md) has more.

## 3. Teach a fast model

A taught model labels thousands of texts a second, but it needs examples. There are three ways to get them:

- **From GLiDE**, with no work from you: `./teach-model train data/sorted.csv data/my-model`
- **From you**, with the labels from step 2: `./teach-model train data/examples.csv data/my-model`
- **From both**. Where you and GLiDE labelled the same text, yours wins:

  ```sh
  ./teach-model combine data/examples.csv data/sorted.csv data/both.csv
  ./teach-model train data/both.csv data/my-model
  ```

**Use both if you've labelled fewer than about 20 texts for each label.** On new bank messages:

| Labels | Your correct labels | Taught by those alone | By GLiDE alone | By both |
|---|---|---|---|---|
| 10, first set of 1,337 texts | 50 | 78.2% | 94.5% | 94.2% |
| | 200 | 91.5% | 94.5% | 96.0% |
| 10, second set of 1,257 texts | 50 | 84.2% | 94.8% | 95.5% |
| | 200 | 96.2% | 94.8% | 96.0% |
| All 77, with 3,000 texts | 385 | 65.5% | 83.5% | 84.1% |
| | 1,519 | 83.3% | 83.5% | 86.2% |

Differences of about a point mean nothing here: just changing the order of the examples does that. So most of the gain is over using a few labels of your own, not over GLiDE. And it depends on GLiDE being good at your labels, which step 2 tells you. If it isn't, use only your own. `tools/check_combine.py` repeats this.

GLiDE's labels and correct ones also work by themselves. On new bank messages that no model had seen:

| Labels | Texts to learn from | GLiDE itself | Taught by GLiDE | Taught by correct labels |
|---|---|---|---|---|
| 5, easy to tell apart | 566 | 98.5% | 98.0% | 98.0% |
| 10, in 3 different sets | 1,000 | 94.5 to 97.8% | 93.5 to 97.0% | 96.3 to 98.3% |
| All 77 | 3,000 | 86.3% | 83.5% | 88.1% |
| All 77 | 9,999 | 86.3% | 86.3% | 91.8% |

So with enough texts, the fast model gets as good as GLiDE but no better, because it learns GLiDE's mistakes too. In exchange, it labels 3,080 messages in 0.8 seconds, where GLiDE takes 229 with 77 labels. To beat GLiDE, it needs correct labels.

Don't throw away the texts GLiDE was unsure about. With 3,000 texts, keeping only those with a chance of 0.7 or more made the taught model slightly worse: 82.4% instead of 83.5%.

GLiDE may have seen some of these public messages in training, so your numbers could be lower. That's what step 2 is for.

Then use it:

```sh
./teach-model sort data/my-model data/messages.txt data/labelled.csv
```

## 4. Check only the texts that need it

If you taught a model with **your own** labels, it and GLiDE make different mistakes. So where they agree, they're nearly always right, and you only have to read the rest:

```sh
./teach-model sort data/my-model data/messages.txt data/taught.csv
./teach-model compare data/sorted.csv data/taught.csv data/differ.csv
./label-texts data/differ.csv data/fixed.csv billing shipping "bug: a bug in the app" "other: something else"
```

| Labels, with your examples of each | GLiDE alone | They agree on | Right when they agree | If you get the rest right |
|---|---|---|---|---|
| 5, with 20 | 98.5% | 99.5% | 98.5% | 98.5% |
| 10, with 20, in 3 different sets | 94.5 to 97.8% | 91.0 to 91.8% | 98.4 to 99.7% | 98.5 to 99.8% |
| 77, with 10 | 86.3% | 73.3% | 94.9% | 96.3% |
| 77, with 30 | 86.3% | 83.4% | 95.8% | 96.5% |

This doesn't work with a model taught from GLiDE's labels, alone or combined with yours, because it repeats GLiDE's mistakes. With all 77 labels, that pair agreed on more, but only 91% of it was right.

You can add the corrected texts to your examples too, with `tail -n +2 data/fixed.csv >> data/examples.csv`, and teach the model again.

## 5. Look for wrong labels

```sh
./teach-model review data/examples.csv data/to-check.csv
```

This lists the examples whose label looks wrong, surest first. Fix the ones you agree with in `data/examples.csv` and teach the model again. It works on `data/sorted.csv` too. [Finding wrong labels](teach.md#finding-wrong-labels-in-your-examples) says how well it does.
