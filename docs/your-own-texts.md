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

A taught model labels thousands of texts a second, but it needs examples. There are two ways to get them:

- **From GLiDE**, with no work from you: `./teach-model train data/sorted.csv data/my-model`
- **From you**, with the labels from step 2: `./teach-model train data/examples.csv data/my-model`

Both work. On new bank messages that no model had seen:

| Labels | Texts to learn from | GLiDE itself | Taught by GLiDE | Taught by correct labels |
|---|---|---|---|---|
| 5, easy to tell apart | 566 | 98.5% | 98.0% | 98.0% |
| 10, in 3 different sets | 1,000 | 94.5 to 97.8% | 93.5 to 97.0% | 96.3 to 98.3% |
| All 77 | 3,000 | 86.3% | 79.0% | 83.2% |
| All 77 | 9,999 | 86.3% | 86.3% | 91.8% |

So with enough texts, the fast model gets as good as GLiDE but no better, because it learns GLiDE's mistakes too. In exchange, it labels 3,080 messages in 0.8 seconds, where GLiDE takes 229 with 77 labels. To beat GLiDE, it needs correct labels.

Don't throw away the texts GLiDE was unsure about. With 3,000 texts, keeping only those with a chance of 0.7 or more made the taught model worse: 73.6% instead of 79.0%.

GLiDE may have seen some of these public messages in training, so your numbers could be lower. That's what step 2 is for.

Then use it:

```sh
./teach-model sort data/my-model data/messages.txt data/labelled.csv
```

## 4. Look for wrong labels

```sh
./teach-model review data/examples.csv data/to-check.csv
```

This lists the examples whose label looks wrong, surest first. Fix the ones you agree with in `data/examples.csv` and teach the model again. It works on `data/sorted.csv` too. [Finding wrong labels](teach.md#finding-wrong-labels-in-your-examples) says how well it does.
