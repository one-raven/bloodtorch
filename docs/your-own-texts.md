# Sorting your own texts, start to finish

You have a pile of texts and want each one labelled. This goes from nothing to a fast model of your own, one step at a time. Everything runs on your computer, and git ignores `data/`, so keep private texts there.

```sh
tools/fetch_teach.sh    # DistilBERT, 268 MB
blood build teach.main -o ./teach-model
```

Put the texts in `data/messages.txt`, one on each line, or in a `.csv` file with a column called `text`.

## 1. Label some yourself

Pick 3 to 5 labels that are easy to tell apart, with names that say what they mean. Then label about 20 texts for each in a spreadsheet, and save it as `data/examples.csv`:

```csv
text,label
"My card was charged twice",billing
"Where is my parcel?",shipping
"The app closes when I open settings",bug
```

Pick the texts at random, not only the easy ones. If some fit none of your labels, add a label such as `other` with its own examples, because the model always picks one.

Label another 50 or so into `data/test.csv`, and don't teach with those. They tell you how good the model really is.

## 2. Teach a model

```sh
./teach-model train data/examples.csv data/my-model
./teach-model check data/test.csv data/my-model
```

`check` says how many it gets right, and which labels it mixes up. How many examples you need depends on the labels: five kinds of bank message took 20 of each to get 97.5% right, while film reviews were at 71.6% with 50 of each. [Teaching DistilBERT your own labels](teach.md#do-you-need-to-teach-one-at-all) has the numbers.

## 3. Look for wrong labels

```sh
./teach-model review data/examples.csv data/to-check.csv
```

This lists the examples whose label looks wrong, surest first. Fix the ones you agree with in `data/examples.csv` and teach the model again. [Finding wrong labels](teach.md#finding-wrong-labels-in-your-examples) says how well it does.

## 4. Sort the rest

```sh
./teach-model sort data/my-model data/messages.txt data/labelled.csv
```

This labels thousands of texts a second. Read the rows with a low chance, and the ones marked as not `familiar`: those are where it's most often wrong. [How far to trust it](teach.md#how-far-to-trust-it) has the details.

Add the ones you correct to `data/examples.csv` and teach the model again.
