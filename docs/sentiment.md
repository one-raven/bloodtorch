# Running DistilBERT

`examples/sentiment` says whether an English sentence is positive or negative. Unlike the other examples, it doesn't train anything. It runs [a DistilBERT model](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) that others have already trained, with 67 million weights and an Apache 2.0 licence.

```sh
tools/fetch_sentiment.sh    # 268 MB
blood build sentiment.main -o ./sentiment-classifier
./sentiment-classifier classify "A warm, funny and surprisingly moving film"
```

## How it works

1. **Split the text into tokens** (`distilbert/tokenizer.blood`). Lowercase it, take off accents, and split it into words and punctuation. A word outside the 30,522-token vocabulary becomes smaller pieces, so "unbelievable" might be `un`, `##believ` and `##able`.
2. **Look up vectors** (`distilbert/model.blood`). Each token gets 768 numbers for what it is, plus 768 for where it is in the text.
3. **Run six blocks.** In each one, **attention** lets every token gather information from the others, so "bad" can notice the "not" before it. Then a small network works on each token separately.
4. **Score.** The first token is a marker that isn't part of the text. By the end it has gathered what the whole text says, and two more layers turn it into a negative and a positive score.

The library parts are `nn.Attention`, `nn.LayerNorm`, `gelu` and `safetensors.decode`. They only run a model: they don't record gradients, so this model can't be trained further here yet.

## Does it match PyTorch?

Yes. `tools/verify_sentiment.py` compares it with Hugging Face's version on 872 film-review sentences, the standard test for this model, and 20 awkward texts with things like Korean, emoji and stray accents:

- All 892 split into exactly the same tokens.
- The scores differ by at most 0.000015.
- It gets 794 of the 872 sentences right (91.06%). The model's authors report 91.3%.

All 892 texts take 5.2 seconds, about 6 ms each. PyTorch takes 5.5 seconds on one thread, and longer on more ([more timings](threads.md)). These texts are short, and both run one at a time. PyTorch could go faster by running several at once, which this example can't do.

## Limits

- It only knows positive and negative. "It's a table" comes out as 99.78% positive, because there's no neutral.
- It learned from film reviews, so other kinds of text may go worse.
- [Its authors warn](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english#risks-limitations-and-biases) that its answers can be biased, for example by which country a sentence mentions.
- Text past 512 tokens is ignored.
- Special tokens typed into a text, such as `[SEP]`, are treated as ordinary text. Hugging Face's version treats them as markers.
