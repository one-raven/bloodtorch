# Classifier models, including Jev and Clef

*Checked against live sources on 25 December 2026. Jev and Clef are both under four months old and change often, so recheck prices and versions before relying on them.*

## The short answer

A **classifier** picks from answers you define in advance and gives each one a score. A **chat LLM** writes text, one token at a time. Think of a function that returns an enum plus probabilities, compared with one that returns a string you have to parse.

Classifier families differ mainly in **when you tell the model what the labels are**:

- **At training time.** Logistic regression, boosted trees, fine-tuned BERT and ordinary image classifiers learn a fixed set of labels from examples. They are small, fast and cheap, but a new label means new training data.
- **At request time.** Zero-shot models, CLIP, LLMs, Jev and Clef read your labels as part of the input. You need no training data, but the models are much larger and sensitive to wording.

**Jev** (TypeSafe) and **Clef** (Cloudflare) are in the second group. Each takes some content and a list of typed questions, and returns a probability for every allowed answer without writing any text. They share almost the same API. The big difference is openness: Jev is a closed, hosted service whose size and architecture are undisclosed. Clef is a published set of weights built on Alibaba's Qwen models, which you can download and inspect.

## What a classifier is

Every classifier here ends the same way:

1. Turn the input into numbers.
2. Compute one raw score, called a **logit**, per possible answer.
3. Convert the scores to probabilities, usually with **softmax** (the results add up to 1) or **sigmoid** (independent yes/no answers).

The families differ in step 1. It can be a few spreadsheet columns or a 27-billion-parameter network.

### Compared with a chat LLM

| | Classifier | Chat LLM |
|---|---|---|
| Output | A fixed set of answers with scores | Open-ended text |
| Work per answer | Usually one pass through the model | One pass per generated token |
| Training | Labelled examples, or pre-trained to accept labels at request time | Next-token prediction on huge text collections, then tuning for helpful responses |
| Cost and latency | From microscopic (linear models) to moderate (Clef) | Higher, and grows with output length |
| Typical failure | A valid answer that is wrong, sometimes with high confidence | The same, plus invented content, refusals and malformed output |

Two points are easy to miss:

- **A valid answer is not a correct answer.** A classifier must choose from your list, even if nothing on it fits. Cloudflare's docs [say this directly](https://developers.cloudflare.com/workers-ai/concepts/decision-models/).
- **A probability is only useful if it is calibrated.** Calibrated means that answers given 80% are right about 80% of the time. [Modern neural networks are often poorly calibrated](https://arxiv.org/abs/1706.04599), though a one-number correction called temperature scaling often helps. Check this on your own data.

## The main families

### 1. Classic machine learning

**Logistic regression** multiplies each input by a learned weight, adds them up and applies a sigmoid or softmax. **Gradient-boosted trees**, such as [XGBoost](https://arxiv.org/abs/1603.02754), add up the results of many small decision trees, each correcting the ones before it.

These suit data that is already in columns: amounts, counts, dates, categories. A 2022 benchmark of 45 datasets found that [tree models still beat deep learning on medium-sized tables](https://arxiv.org/abs/2207.08815), even ignoring their speed advantage. They don't understand language, so text must first become numbers, such as word counts.

### 2. Fine-tuned encoders (BERT style)

An **encoder** is a transformer that reads the whole input at once and produces vectors describing it, without generating text. [BERT](https://arxiv.org/abs/1810.04805) can be adapted to a task by adding one output layer and continuing training on your labelled examples. That continued training is **fine-tuning**.

They are small by today's standards: [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) has about 67 million parameters. [ModernBERT](https://arxiv.org/abs/2412.13663) is a recent, faster redesign that accepts longer input. With a stable label list and a few thousand examples, this family is hard to beat. The catch is collecting labels, and retraining when they change.

### 3. Embeddings plus a small classifier

An **embedding model** turns text into a vector so that similar meanings land close together ([Sentence-BERT](https://arxiv.org/abs/1908.10084) is the classic example). You leave that model alone and train a tiny classifier, often logistic regression, on the vectors.

Training takes little compute, and one embedding can feed many classifiers. [SetFit](https://arxiv.org/abs/2209.11055) goes a step further and also tunes the embedding model on a small number of examples. The trade-off is that anything the embedding discarded is lost to the classifier.

### 4. Zero-shot and NLI models

**Natural language inference (NLI)** models judge whether one sentence follows from another. [You can turn that into classification](https://arxiv.org/abs/1909.00161): ask whether "I was charged twice" implies "This message is about billing", once per label.

[bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli) is a well-known example, with about 407 million parameters and an MIT licence. It needs no training data, but the work grows with the number of labels. This family is the closest older relative of Jev and Clef.

### 5. Image classifiers and CLIP-style models

A **standard image classifier** such as [ResNet](https://arxiv.org/abs/1512.03385) or [ViT](https://arxiv.org/abs/2010.11929) maps pixels to a fixed label list. It is the image version of family 2.

[CLIP](https://arxiv.org/abs/2103.00020) learned from 400 million image and caption pairs to place matching images and text near each other. To classify, you compare an image with captions such as "a photo of a dog", so labels can change at request time. Its authors report matching the original ResNet-50 on ImageNet without using ImageNet's training examples. Their [model card](https://github.com/openai/CLIP/blob/main/model-card.md) also warns that results depend heavily on how you define the classes.

### 6. Chat LLMs used as classifiers

You can ask an LLM to choose a label and restrict its output to a schema ([Claude's structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) are one example). This is the quickest to try, handles nuance, and can explain itself. It is usually the slowest and most expensive per item, and a schema alone doesn't give you probabilities.

With an open model you can skip generation and read the scores for the allowed answers directly. One preprint found that [open LLMs used this way come close to Jev without extra training](https://arxiv.org/abs/2610.17205).

### 7. General-purpose decision models

This is where Jev and Clef sit. They have an LLM's flexible input and a classifier's fixed output. You send content plus several questions, and get all the answers at once.

"Decision model" is the common name. TypeSafe prefers "System One model", arguing that [the model makes judgments and your code makes decisions](https://typesafe.ai/blog/dont-call-it-a-decision-model). The category is already crowded: [Cloudflare's own comparison](https://developers.cloudflare.com/changelog/post/2026-12-11-clef-2-workers-ai/) includes entries from OpenAI, Google and Microsoft. Not all of them are built on LLMs: [Laya's 421-million-parameter checkpoint](https://huggingface.co/convaiinnovations/laya) is [an encoder with a decision head](https://arxiv.org/abs/2610.11392).

## Jev and Clef in detail

### What they share

Both take a **state** (your content, as text or JSON) and named **questions**. There are [three shared question types](https://developers.cloudflare.com/workers-ai/concepts/decision-models/):

- **Noul**: a yes/no question, answered with the probability of yes.
- **Choice**: pick one of several named options.
- **Score**: place the content on an ordered scale you describe.

Cloudflare says Clef is [fully compatible with Jev's API](https://blog.cloudflare.com/clef-decision-models). Neither writes explanations.

### Side by side

| | Jev | Clef |
|---|---|---|
| Maker and launch | TypeSafe, [15 September 2026](https://typesafe.ai/blog/introducing-system-one-models-and-jev) | Cloudflare, [1 October 2026](https://blog.cloudflare.com/clef-decision-models) |
| Current versions | [1.16, 1.14 and 1.13](https://docs.typesafe.ai/models); `jev-latest` still points to 1.14 | [Clef 2, Clef, Clef-flash and Clef-omni](https://developers.cloudflare.com/workers-ai/concepts/decision-models/) |
| Inputs | Text and JSON. [Images are opt-in and not considered production-ready](https://docs.typesafe.ai/images) | Text, JSON and images on all; video on all but Clef 2; audio on Clef-omni only ([hosted versions](https://developers.cloudflare.com/workers-ai/concepts/decision-models/)) |
| Extra output | [Box](https://docs.typesafe.ai/primitives/box): locates something in an image (1.14 and later) | None beyond the three shared types |
| Architecture | **Undisclosed.** TypeSafe claims a [new architecture and parallel sampler](https://typesafe.ai/blog/introducing-system-one-models-and-jev), and says Jev is "neither small nor an LLM" | A Qwen backbone plus a [small transformer head that scores all options together](https://huggingface.co/Cloudflare/clef) |
| Size | **Undisclosed** | [Clef: 27B](https://huggingface.co/Cloudflare/clef). [Clef-flash: 9B](https://huggingface.co/Cloudflare/clef-flash). [Clef-omni: 30B, 3B active](https://huggingface.co/Cloudflare/clef-omni). [Clef 2: about 57B stored](https://huggingface.co/Cloudflare/clef-2), see below |
| Training | [RLCD](https://docs.typesafe.ai/introduction/machine-learning-primer), reinforcement learning that rewards calibrated answers. Data and method details are undisclosed | For Clef and Clef-flash: [Qwen frozen; the head and small adapters trained on synthetic data](https://blog.cloudflare.com/clef-decision-models), then its own RLCD stage. The datasets themselves aren't described in detail |
| Weights and licence | [Closed](https://arxiv.org/abs/2610.11392), API only | [Open weights, Apache 2.0](https://huggingface.co/Cloudflare/clef-2) |
| Customising | [No fine-tuning](https://docs.typesafe.ai/models); you adjust the questions and state | You can train the weights yourself; Cloudflare also [offers a fine-tuning service](https://blog.cloudflare.com/clef-decision-models) |
| Context limit | [64k tokens per request, 32k per question](https://docs.typesafe.ai/models); 262k opt-in | [65,536 for Clef and Clef 2; 64,000 for Clef-omni; 24,576 for Clef-flash](https://developers.cloudflare.com/workers-ai/concepts/decision-models/) |
| Price per million input tokens (output is free) | [$0.042](https://docs.typesafe.ai/models); 1.16 is $0.021 until 31 December 2026 | [$0.24 for Clef and Clef 2; $0.15 for Clef-omni; $0.038 for Clef-flash](https://developers.cloudflare.com/workers-ai/platform/pricing/) |
| Latency, vendor's figure | [70–500 ms end to end](https://typesafe.ai/blog/introducing-system-one-models-and-jev) | [About 100 ms for a typical Clef 2 request](https://developers.cloudflare.com/changelog/post/2026-12-11-clef-2-workers-ai/), and about 1 second on its longest listed benchmark |

**Clef 2's size needs a note.** Its [model card](https://huggingface.co/Cloudflare/clef-2) names a 35B backbone (`Qwen4-35B-A3B`, a mixture-of-experts design that uses only part of the network for each token). The files on the same page hold about 57 billion parameters. The [config](https://huggingface.co/Cloudflare/clef-2/blob/main/config.json) includes a very large n-gram lookup table, which probably explains the gap, but that is my inference. The card doesn't describe how Clef 2 was trained.

### What the vendors claim

- **TypeSafe** advertises [193.6× faster and 444.6× cheaper](https://typesafe.ai/) than LLMs. Its launch post says these come from its own workflows and are [probably at the higher end of real gains](https://typesafe.ai/blog/introducing-system-one-models-and-jev). Its "can't hallucinate" claim means the output always fits your schema, not that it is always right.
- **Cloudflare** reports Clef 2 ahead of Jev 1.14 on [all 12 of its shortlisted benchmarks](https://developers.cloudflare.com/changelog/post/2026-12-11-clef-2-workers-ai/), though Jev wins one of four workflow tests. That comparison leaves out Jev 1.16, which came out five days later. In Cloudflare's fuller table for the first Clef, [Jev leads on several reasoning tests](https://huggingface.co/Cloudflare/clef), including GPQA Diamond and MMLU-Pro.
- Cloudflare's launch post says Jev is text-only with a 32k context. TypeSafe's [current docs](https://docs.typesafe.ai/models) no longer match that.

### What independent tests found

These all predate Jev 1.16 and Clef 2. I found no independent results for either. Several are preprints that haven't been peer reviewed.

**Jev against older families**

- **[jevbench](https://github.com/dhruvmehra/jevbench/blob/HEAD/docs/results/2026-09-22-n500-summary.md)** compared Jev 1.13 with other families on 500 examples per dataset. On 77 banking intents, a fine-tuned DistilBERT scored 88.0%, Claude Sonnet 5 77.4%, Jev 76.4% and zero-shot BART 42.8%. DistilBERT had seen thousands of labelled examples; the others had only label descriptions. On two-way sentiment, Jev (95.4%) beat DistilBERT (91.0%). Typical latency was about 6–8 ms for local DistilBERT, 380 ms for Jev through OpenRouter and 2 seconds for Sonnet.
- **[TypedBench](https://arxiv.org/abs/2610.11392)** (preprint) found Jev 1.13 best at applying a stated policy, but rewording the same rule moved its accuracy by 24 points. It was mostly underconfident.
- **[NavyaAI](https://www.navyaai.com/blog/jev-typesafe-limitations-production)** ran 200 news articles. Jev was more accurate than the cheap LLMs it tried, but cost slightly more than the cheapest one and was under 2× faster. Here Jev was overconfident. NavyaAI sells AI consulting.

**Clef, with and without Jev**

- **[Symptom classification](https://arxiv.org/abs/2610.15029)** (preprint): Clef-flash scored 65.0% on 24 conditions as supplied, and 95.4% after fine-tuning on 960 examples. Word counts (TF-IDF) with a simple linear classifier scored 98.75% on the same split, in under a millisecond on a CPU. The authors note that the texts are short and contain distinctive words, which suits simple models.
- **[An 11-setup comparison](https://arxiv.org/abs/2611.32368)** (preprint) on 1,000 English and Chinese cases: Jev 1.14 scored 94.2% and Clef 27B 91.9%. Clef's median response was 0.089 seconds on a local workstation GPU.
- **[A developer's laptop test](https://blog.mornati.net/clef-flash-vs-jev-cloudflare-decision-model-on-a-macbook/)** on 80 prompts: Clef-flash matched Jev at identifying the topic (90% and 89%) but took 3.9 seconds per decision on a 16 GB M4 Mac, against 0.26 seconds for hosted Jev.
- **[A wording and layout audit](https://arxiv.org/abs/2611.06384)** (preprint) found that both Jev and Clef-flash can be swayed by changes that shouldn't matter, such as option position or how the question is framed.

**What to take from this:** neither product wins everywhere. NavyaAI and TypedBench even disagree on whether Jev is over- or underconfident. If you have labelled examples, a much smaller model can match or beat both, so always test a simple baseline.

## Comparison table

Sizes are examples, not limits. "Relative cost" is my rough ordering, not a measurement.

| Family | Labels set at | Your training data | Example size | Relative cost and latency | Main weakness |
|---|---|---|---|---|---|
| Classic ML | Training | Needed | Tiny: weights or trees | Lowest | Doesn't understand raw text or images |
| Fine-tuned encoder | Training | Often hundreds to thousands of examples | [67M](https://huggingface.co/distilbert/distilbert-base-uncased) | Low | Retrain when labels change |
| Embeddings + small classifier | Training (small part only) | Less, often dozens per label | [23M](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) plus a tiny classifier | Low | Limited by what the embedding captures |
| Zero-shot / NLI | Request | None | [407M](https://huggingface.co/facebook/bart-large-mnli) | Low to medium; grows with labels | Weaker with many similar labels |
| Image classifier | Training | Needed, or reuse a pre-trained one | [12M (ResNet-18)](https://huggingface.co/microsoft/resnet-18) | Low | Fixed labels |
| CLIP style | Request | None | Varies by version | Low to medium | Sensitive to how classes are worded |
| Chat LLM | Request | None | Often undisclosed | Highest | Slow, costly; probabilities often missing |
| Jev | Request | None; can't be tuned | Undisclosed | Medium; hosted only | Closed; sensitive to wording |
| Clef | Request | None; can be tuned | 9B to about 57B | Medium; needs a large GPU to self-host at full precision | Heavy to run; sensitive to wording |

## Which would I reach for when

- **Data in columns:** boosted trees, with logistic regression as the baseline. You give up any understanding of free text.
- **Text, stable labels, plenty of examples:** a fine-tuned encoder. You spend effort on labelling up front, then get speed, low cost and full control.
- **Text, few examples:** embeddings plus logistic regression. It is quick to build but may top out earlier than fine-tuning.
- **No examples, or labels that keep changing:** a decision model. Choose **Jev** for a low price and nothing to run, accepting a closed dependency. Choose **Clef** if you need open weights, tuning or video, accepting a higher price for the large models or your own GPU costs. Clef-flash costs about the same as Jev, but has a smaller context and scores unevenly in [Cloudflare's own results](https://huggingface.co/Cloudflare/clef).
- **Images:** a standard classifier for fixed labels, CLIP to explore new ones, Clef for questions about a picture.
- **Multi-step reasoning, or a written explanation:** a chat LLM. You pay in time and money.
- **An exact rule:** ordinary code. Both [TypeSafe](https://docs.typesafe.ai/model-jaggedness) and [Cloudflare](https://developers.cloudflare.com/workers-ai/concepts/decision-models/) say to keep arithmetic and fixed rules out of the model.

A common path is to start with a decision model or LLM, collect checked answers, then train a small encoder once the labels settle. Whichever you choose, test it on a few hundred of your own labelled examples first.

## Realistic first models without PyTorch

From easiest to hardest:

1. **Logistic regression, trained from scratch.** It needs matrix multiplication, softmax and a gradient you can derive by hand, so no automatic differentiation. Handwritten digits are a good first dataset: [scikit-learn's example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_sparse_logistic_regression_mnist.html) gives you a result to compare against. It is also genuinely useful: this is the kind of model that beat a fine-tuned Clef-flash in the symptom test above.
2. **A small neural network, trained from scratch.** Adding one hidden layer introduces backpropagation, the core of what PyTorch automates. It is still small enough for a CPU.
3. **Boosted trees, run only.** Prediction is mostly comparisons and additions, and XGBoost can [save models as JSON](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html). It is easy, but teaches little about PyTorch because there are no tensors.
4. **A pre-trained DistilBERT classifier, run only.** This is the first real transformer: tokeniser, embeddings, attention, normalisation. [This sentiment model](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) has 67M parameters, and its weights use [safetensors](https://github.com/huggingface/safetensors#format), a simple format with a JSON header followed by raw bytes. You can check your output number by number against a known-good implementation.
5. **Fine-tuning that encoder.** Now you need gradients through every layer, an optimiser and probably a GPU. This is a big step up from item 4.

**Jev isn't a candidate**, because its weights aren't available. **Clef is possible but a poor first target.** The smallest version, Clef-flash, is [about 19 GB](https://huggingface.co/Cloudflare/clef-flash/tree/main) at full precision. It does show that PyTorch isn't required: [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/29831), a C/C++ project, added text-only Clef support in October 2026, and a [compressed Clef-flash](https://huggingface.co/ggml-org/Clef-Flash-GGUF/tree/main) is about 6.7 GB. That makes it useful later as a reference.

Items 1 and 4 make the best pair: the first shows what training is, and the second shows what running a modern model takes.

## What I couldn't verify

- Jev's size, architecture, training data and base model. TypeSafe hasn't published them.
- Whether TypeSafe's price is subsidised. It says it [can't prove that it isn't](https://typesafe.ai/blog/introducing-system-one-models-and-jev).
- Any independent result for Clef 2 or Jev 1.16, both released this month.
- How Clef 2 was trained, and the exact reason its files hold more parameters than its backbone's name suggests.

I read published pages and results only. I didn't run any of these models or call a paid API.
