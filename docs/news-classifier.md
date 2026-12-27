# The news classifier

`examples/news` reads a story and says how likely it is to be about World, Sports, Business or Sci/Tech. It follows the design of [fastText](https://arxiv.org/abs/1607.01759), which scores 92.5% on the same test. This one scores 92.24%.

## How it works

1. **Split.** Lowercase the text and split it into words. Each word becomes a feature, and so does each pair of neighbouring words. Pairs keep a little word order, so "not good" differs from "good".
2. **Number.** Hash each feature to an id below 524,288. There's no word list to store, but unrelated words can occasionally share an id.
3. **Look up.** Each id has 16 numbers, which training adjusts. Average them over the story.
4. **Score.** One linear layer turns those 16 numbers into four scores, and softmax turns the scores into percentages.

## Limits

- It always picks one of the four topics. "My cat is asleep on the sofa" still gets one.
- Its percentages only compare the four topics with each other, so they mean nothing for a text about something else.
- It learned from [AG News](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv), an older English collection that's free for non-commercial use. The repo doesn't include it.

## How far to trust the percentages

For news stories, quite far. On the 7,600 test stories it said 92.7% on average and was right 92.2% of the time:

| It said | Actually right |
|---|---|
| Under 50% | 47% |
| 50 to 70% | 61% |
| 70 to 90% | 85% |
| 90 to 99% | 95% |
| 99% or more | 99% |

[`teach` corrects its percentages](teach.md#how-far-to-trust-it) after training. Here that would hardly help: the best correction, picked using the test answers, only lowers the loss from 0.246 to 0.244.

## Choosing the settings

6,000 training stories were held back to compare settings, so the test set stayed out of those choices. Two mattered most:

- **Small starting values.** PyTorch starts these vectors large. Rare words never get enough training to lose that noise, which cost about a point of accuracy.
- **Three passes.** Accuracy on the held-back stories falls after that, as the model starts to memorise.

## Speed

A pass over 114,000 stories takes about 350 ms, against 896 ms for PyTorch's best setup on the same Mac ([more timings](threads.md)). Most of that comes from [updating only the rows a batch uses](training.md#big-tables), about 6,400 of 524,288. The first version updated all of them and took 3.3 seconds.

`tools/verify_news.py` reruns the comparison, and checks that PyTorch gets the same score from the weights Blood trained.
