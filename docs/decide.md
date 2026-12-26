# The decision model

`examples/decide` answers questions you make up on the spot, with no training. It's a small, open take on what [Jev and Clef](classifier-models.md) do: text and possible answers go in, and a probability for each answer comes out.

```sh
tools/fetch_decide.sh    # 268 MB
blood build decide.main -o ./decide-model
```

**Pick one** of several options:

```
$ ./decide-model pick "My card was charged twice for the same order" billing shipping "a bug in the app" "a feature request"
65.4%  billing
17.1%  shipping
12.2%  a feature request
5.4%  a bug in the app
```

**Check** whether statements are true, each by itself:

```
$ ./decide-model check "My card was charged twice for the same order and nobody is answering my emails" "The customer was charged more than once." "The customer lives in France."
95.1%  yes  The customer was charged more than once.
25.3%  no  The customer lives in France.
```

## How it works

The model is [a DistilBERT that Typeform trained](https://huggingface.co/typeform/distilbert-base-uncased-mnli) on pairs of sentences. For each pair it judges whether the second follows from the first, contradicts it, or neither. That one skill covers many questions, because most can be put as a statement:

- `pick` asks about "This text is about billing.", then the same for each other option, and compares how strongly each one follows.
- `check` uses your statement as it is, and weighs "follows" against "contradicts".

The model runs once per option or statement, so ten options take ten times as long as one.

## How good is it?

Good enough to try ideas, but not to rely on. `tools/verify_decide.py` tried it on 500 news stories, which it was never trained on:

| | Result |
|---|---|
| `pick` chose the right topic of four | 63.8% (guessing gets 25%) |
| `check` said yes to a topic that was right | 23% |
| `check` said yes to a topic that was wrong | 3% |

The [news classifier](news-classifier.md), trained on 114,000 examples of exactly this job, gets 92.24%. So use this one while you have no examples, or while the options keep changing. Once you've collected some checked answers, train a classifier.

Its scores match Hugging Face's to within 0.00005, so the mistakes are the model's own. A stronger model is the way to improve them: [GLiDE](glide.md) gets far more right, for about three times the time per choice.

## Limits

- **`check` misses a lot.** A yes is more trustworthy than a no.
- **`pick` always picks something**, even if nothing fits. Adding "something else" as an option isn't a reliable fix: "Where is my parcel?" went there instead of to shipping.
- **Wording matters.** Changing only the words around the options moved accuracy between 53% and 66% on 400 training stories.
- **The probabilities aren't calibrated.** 65% doesn't mean it's right 65% of the time.
- **It's slower than PyTorch here.** 2,004 judgements took 21.7 seconds, about 11 ms each, against 14.8 seconds for PyTorch on one thread.
- **English only, up to 512 tokens.** Longer text is cut to fit, but the question never is, short of being about that long itself.
- **Its licence is unclear.** Typeform's page lists it as "Unknown", so check before using it for anything commercial. The repo doesn't include it.
