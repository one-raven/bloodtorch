"""Times PyTorch on the four models at several thread counts, to compare with Blood. docs/threads.md has the results.

    uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 --with numpy --with xxhash python tools/bench_models.py [glide | sentiment | mnist | news]...
"""
import csv, gzip, json, pathlib, random, re, sys, time, numpy as np, torch

THREADS = (1, 2, 4, 6, 8, 12)
wanted = sys.argv[1:] or ["glide", "sentiment", "mnist", "news"]


def sweep(name, run):
    """The best of three runs for each thread count, in milliseconds."""
    for threads in THREADS:
        torch.set_num_threads(threads)
        run()
        times = []
        for _ in range(3):
            start = time.perf_counter()
            run()
            times.append((time.perf_counter() - start) * 1000)
        print(f"{name}, {threads} threads: {min(times):.0f} ms", flush=True)


def glide():
    sys.path.insert(0, "data/glide")
    from glide import Glide
    model = Glide.from_pretrained("data/glide", device="cpu", dtype=torch.float32)
    stories = random.Random(1).sample(list(csv.reader(open("data/news-test.csv", encoding="utf8", newline=""))), 20)
    question = {"q": {"type": "choice", "instructions": "What is this text about?", "criteria": dict.fromkeys(["World", "Sports", "Business", "Sci/Tech"])}}
    return lambda: [model.decide(f"{s[1]} {s[2]}", question) for s in stories]


def sentiment():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    folder = "data/sentiment"
    tokenizer, model = AutoTokenizer.from_pretrained(folder), AutoModelForSequenceClassification.from_pretrained(folder).eval()
    texts = [line.split("\t")[0] for line in pathlib.Path(folder, "test.tsv").read_text(encoding="utf8").splitlines()[1:201]]

    def run():
        with torch.inference_mode():
            for t in texts:
                model(**tokenizer(t, truncation=True, max_length=512, return_tensors="pt"))
    return run


def train(model, adams, batches):
    for x, y in batches():
        loss = torch.nn.functional.cross_entropy(model(x), y)
        model.zero_grad()
        loss.backward()
        for adam in adams:
            adam.step()


def mnist():
    read = lambda kind, skip: np.frombuffer(gzip.open(f"data/train-{kind}-ubyte.gz").read(), np.uint8, offset=skip)
    x = (torch.tensor(read("images-idx3", 16).reshape(-1, 784), dtype=torch.float32) / 255 - 0.1307) / 0.3081
    y = torch.tensor(read("labels-idx1", 8), dtype=torch.int64)
    model = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
    adam = torch.optim.Adam(model.parameters(), fused=True)
    return lambda: train(model, [adam], lambda: ((x[p], y[p]) for p in torch.randperm(60000)[:59968].reshape(-1, 64)))


def news():
    import xxhash
    ids, size, batch = 524_288, 16, 128
    word = re.compile(rb"[a-z0-9\x80-\xff]+")
    bags, labels = [], []
    for topic, title, text in csv.reader(open("data/news-train.csv", encoding="utf8", newline="")):
        words = word.findall(f"{title} {text}".encode().lower())
        bags.append(torch.tensor([xxhash.xxh64_intdigest(w) % ids for w in words + [a + b" " + b for a, b in zip(words, words[1:])]]))
        labels.append(int(topic) - 1)
    labels = torch.tensor(labels)
    # The word lists are joined before the clock starts, which leaves out that much Python.
    order = torch.randperm(len(labels))[: 114_000 // batch * batch].reshape(-1, batch)
    ready = [((torch.cat([bags[i] for i in p]), torch.tensor([0] + [len(bags[i]) for i in p[:-1]]).cumsum(0)), labels[p]) for p in order.tolist()]

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.words, self.scores = torch.nn.EmbeddingBag(ids, size, mode="mean", sparse=True), torch.nn.Linear(size, 4)

        def forward(self, x):
            return self.scores(self.words(*x))
    model = Classifier()
    adams = [torch.optim.SparseAdam(model.words.parameters(), lr=0.003), torch.optim.Adam(model.scores.parameters(), lr=0.003, fused=True)]
    return lambda: train(model, adams, lambda: ready)


for name in wanted:
    sweep(name, globals()[name]())
