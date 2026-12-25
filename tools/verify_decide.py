"""Compares Blood's decision model with Hugging Face's, on PyTorch, and measures how often it's right about news it wasn't trained on.

    blood build decide.main -o ./decide-model
    uv run --no-project --with torch --with transformers python tools/verify_decide.py
"""
import csv, pathlib, random, subprocess, tempfile, time, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DIR, OPTIONS = "data/decide", ["World", "Sports", "Business", "Sci/Tech"]
random.seed(1)
stories = random.sample(list(csv.reader(open("data/news-test.csv", encoding="utf8", newline=""))), 500)
topics = torch.tensor([int(s[0]) - 1 for s in stories])
pairs = [(f"{s[1]} {s[2]}", f"This text is about {o}.") for s in stories for o in OPTIONS]
awkward = [("word " * 600, "This is long."), ("", "This is empty."), ("Crème brûlée 좋다", "Это еда."), ("The refund never came.", "The customer is angry!")]

with tempfile.TemporaryDirectory() as tmp:
    path = pathlib.Path(tmp) / "pairs"
    path.write_text("".join(f"{a}\t{b}\n" for a, b in pairs + awkward), encoding="utf8")
    run = subprocess.run(["./decide-model", "lines", str(path)], capture_output=True, text=True, check=True)
ours = torch.tensor([[float(x) for x in line.split("\t")] for line in run.stdout.splitlines()])
assert len(ours) == len(pairs) + len(awkward), len(ours)

tokenizer = AutoTokenizer.from_pretrained(DIR)
model = AutoModelForSequenceClassification.from_pretrained(DIR).eval()
torch.set_num_threads(1)
with torch.inference_mode():
    start = time.perf_counter()
    theirs = torch.cat([model(**tokenizer(a, b, truncation="only_first", max_length=512, return_tensors="pt")).logits for a, b in pairs + awkward])
    ms = (time.perf_counter() - start) * 1000
print(f"{len(ours)} judgements; the scores differ by at most {(ours - theirs).abs().max():.2g}")
print(f"Blood: {run.stderr.strip()}. PyTorch, 1 thread: {ms:.0f} ms")

scores = ours[: len(pairs)].reshape(len(stories), len(OPTIONS), 3)
picks = scores[:, :, 0].argmax(1)
print(f"pick: {(picks == topics).float().mean():.1%} of {len(stories)} stories right")
for i, name in enumerate(OPTIONS):
    print(f"  {name}: {(picks[topics == i] == i).float().mean():.0%} found")
true = torch.nn.functional.one_hot(topics, len(OPTIONS)).bool()
for name, chance in {"check": scores[:, :, [0, 2]].softmax(2)[:, :, 0], "counting 'neither' as no": scores.softmax(2)[:, :, 0]}.items():
    yes = chance >= 0.5
    print(f"{name}: yes to {yes[true].float().mean():.0%} of the true topics and {yes[~true].float().mean():.0%} of the wrong ones")
