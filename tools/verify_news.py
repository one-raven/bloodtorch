"""Loads the weights Blood trained into PyTorch, scores them, and times PyTorch training the same model.

    uv run --no-project --with torch --with safetensors --with numpy --with xxhash python tools/verify_news.py
"""
import csv, re, time, torch, xxhash
from safetensors.torch import load_file

IDS, SIZE, BATCH, EPOCHS, HELD_BACK = 524_288, 16, 128, 2, 6_000
WORD = re.compile(rb"[a-z0-9\x80-\xff]+")


def read(name):
    bags, labels = [], []
    for topic, title, text in csv.reader(open(f"data/news-{name}.csv", encoding="utf8", newline="")):
        words = WORD.findall(f"{title} {text}".encode().lower())
        pairs = [a + b" " + b for a, b in zip(words, words[1:])]
        bags.append(torch.tensor([xxhash.xxh64_intdigest(w) % IDS for w in words + pairs]))
        labels.append(int(topic) - 1)
    return bags, torch.tensor(labels)


class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.words, self.scores = torch.nn.EmbeddingBag(IDS, SIZE, mode="mean"), torch.nn.Linear(SIZE, 4)
        torch.nn.init.uniform_(self.words.weight, -1 / SIZE, 1 / SIZE)

    def forward(self, bags):
        starts = torch.tensor([0] + [len(b) for b in bags[:-1]]).cumsum(0)
        return self.scores(self.words(torch.cat(bags), starts))


def right(model):
    with torch.no_grad():
        return (model(test_x).argmax(1) == test_y).sum().item()


(train_x, train_y), (test_x, test_y) = read("train"), read("test")
model = Classifier()
model.load_state_dict(load_file("news.safetensors"))
print("Blood's weights in PyTorch:", right(model), f"of {len(test_y)} right")

for threads in (1, torch.get_num_threads()):
    torch.set_num_threads(threads)
    torch.manual_seed(1)
    model = Classifier()
    adam = torch.optim.Adam(model.parameters(), lr=0.003, fused=True)
    best = float("inf")
    order = torch.randperm(len(train_y))[HELD_BACK:]
    for epoch in range(EPOCHS):
        order = order[torch.randperm(len(order))]
        start = time.perf_counter()
        for picks in order[: len(order) // BATCH * BATCH].reshape(-1, BATCH):
            loss = torch.nn.functional.cross_entropy(model([train_x[i] for i in picks.tolist()]), train_y[picks])
            adam.zero_grad()
            loss.backward()
            adam.step()
        best = min(best, (time.perf_counter() - start) * 1000)
    print(f"PyTorch, {threads} threads: {right(model)} of {len(test_y)} right, best epoch {best:.0f} ms")
