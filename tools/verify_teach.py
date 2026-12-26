"""Trains DistilBERT in Blood and in PyTorch from the same weights, on the same 20 batches, and compares the loss at each
step, every weight at the end, and the time. Takes about a minute.

    tools/fetch_teach.sh
    blood build teach.main -o ./teach-model
    uv run --no-project --with torch --with transformers==5.17.0 --with safetensors --with numpy python tools/verify_teach.py
"""
import csv, os, random, statistics, subprocess, tempfile, time, torch
os.environ["HF_HUB_OFFLINE"] = "1"
from safetensors.torch import load_file
from transformers import AutoTokenizer, DistilBertConfig, DistilBertForSequenceClassification

DIR, BATCH, STEPS, RATE = "data/teach", 32, 20, 1e-4
rows = [(r["text"], r["category"]) for r in csv.DictReader(open(f"{DIR}/banking-train.csv", encoding="utf8"))]
random.Random(1).shuffle(rows)
rows = rows[: BATCH * STEPS]
names = sorted({c for _, c in rows})
tokenizer = AutoTokenizer.from_pretrained(DIR)
WORDS = "distilbert.embeddings.word_embeddings.weight"


def train(start, threads):
    """The same steps in PyTorch, without dropout. Like Blood, it only updates the vectors of words a batch uses."""
    torch.set_num_threads(threads)
    config = DistilBertConfig.from_pretrained(DIR, num_labels=len(names), dropout=0.0, attention_dropout=0.0, seq_classif_dropout=0.0)
    model = DistilBertForSequenceClassification(config).train()
    model.load_state_dict(start)
    model.distilbert.embeddings.word_embeddings.sparse = True
    words = [p for n, p in model.named_parameters() if n == WORDS]
    rest = [p for n, p in model.named_parameters() if n != WORDS]
    optimizers = [torch.optim.SparseAdam(words, lr=RATE), torch.optim.Adam(rest, lr=RATE)]
    losses, times = [], []
    for b in range(STEPS):
        batch = rows[b * BATCH : (b + 1) * BATCH]
        x = tokenizer([t for t, _ in batch], padding=True, truncation=True, return_tensors="pt")
        y = torch.tensor([names.index(c) for _, c in batch])
        began = time.perf_counter()
        for o in optimizers:
            o.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(**x).logits, y)
        loss.backward()
        for o in optimizers:
            o.step()
        times.append((time.perf_counter() - began) * 1000)
        losses.append(loss.item())
    return losses, times, {k: v.clone() for k, v in model.state_dict().items()}


with tempfile.TemporaryDirectory() as tmp:
    path = f"{tmp}/examples.csv"
    with open(path, "w", encoding="utf8", newline="") as f:
        csv.writer(f).writerows([("text", "label"), *rows])
    out = subprocess.run(["./teach-model", "trace", path, tmp], capture_output=True, text=True, check=True).stdout
    ours = [tuple(map(float, line.split("\t"))) for line in out.splitlines()]
    start, end = load_file(f"{tmp}/start.safetensors"), load_file(f"{tmp}/end.safetensors")



def apart(a, b):
    """How far apart two sets of weights ended, as a share of how far training moved them."""
    size = lambda x, y: sum((x[k] - y[k]).pow(2).sum().item() for k in end) ** 0.5
    return size(a, b) / size(a, start)


print(f"Blood: {statistics.median(ms for _, ms in ours):.0f} ms a step")
runs = {}
for threads in (4, 1, 6, 12):
    losses, times, final = runs[threads] = train(start, threads)
    print(f"PyTorch, {threads} threads: {statistics.median(times):.0f} ms a step")
losses, _, final = runs[4]
assert set(final) == set(end), set(final) ^ set(end)
print(f"the losses differ by at most {max(abs(a - b) for (a, _), b in zip(ours, losses)):.2g}; PyTorch's own on 1 and 4 threads by {max(abs(a - b) for a, b in zip(runs[1][0], losses)):.2g}")
print(f"the weights end {apart(final, end):.2%} as far apart as training moved them; PyTorch's own on 1 and 4 threads {apart(final, runs[1][2]):.2%}")
