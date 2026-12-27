"""Compares Blood's DistilBERT with Hugging Face's, on PyTorch: tokens, scores, accuracy and time.

    blood build sentiment.main -o ./sentiment-classifier
    uv run --no-project --with torch --with transformers python tools/verify_sentiment.py
"""
import csv, pathlib, subprocess, tempfile, time, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DIR = "data/sentiment"
rows = list(csv.DictReader(open(f"{DIR}/test.tsv", encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE))
labels = [int(r["label"]) for r in rows]
awkward = ["Crème brûlée, naïve façade", "ÅNGSTRÖM İstanbul Straße ΑΣ", "한국어 텍스트 좋아요", "这部电影很好看", "ひらがな カタカナ ガ", "Привет, мир! й ё",
           "I ❤️ this 😀👍🏽", "zero\u200bwidth\u00adsoft", "a\u00a0b\u3000c\u2028d", "x" * 101 + " " + "y" * 100, "good " * 600, "", "   ", "!!!...???",
           "don't—stop “quoted” ‘text’", "e\u0301 combining", "ก็ภาษาไทย हिन्दी ো", "\u037e ; greek", "$100 = £80 + €5 ~ `code` ^_^", "a\tb"]
texts = [r["sentence"] for r in rows] + awkward

tokenizer = AutoTokenizer.from_pretrained(DIR)
model = AutoModelForSequenceClassification.from_pretrained(DIR).eval()
with torch.inference_mode():
    wants = [tokenizer(t, truncation=True, max_length=512, return_tensors="pt") for t in texts]
    theirs = [model(**w).logits[0] for w in wants]

for place, options in (("GPU", []), ("CPU", ["--cpu"])):
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "texts"
        # Blood ends a line only at \n, so the other line breaks above stay inside their text.
        path.write_text("".join(t + "\n" for t in texts), encoding="utf8", newline="\n")
        run = subprocess.run(["./sentiment-classifier", *options, "lines", str(path)], capture_output=True, text=True, check=True)
    ours = [line.split("\t") for line in run.stdout.splitlines()]
    assert len(ours) == len(texts), (len(ours), len(texts))
    same, worst = 0, 0.0
    for text, want, scores, (negative, positive, ids) in zip(texts, wants, theirs, ours):
        if list(map(int, ids.split())) == want["input_ids"][0].tolist():
            same += 1
        else:
            print("tokens differ:", repr(text[:60]), tokenizer.convert_ids_to_tokens(map(int, ids.split())), want.tokens())
        worst = max(worst, (scores - torch.tensor([float(negative), float(positive)])).abs().max().item())
    right = sum((float(p) > float(n)) == bool(y) for (n, p, _), y in zip(ours, labels))
    print(f"Blood on the {place}: {same} of {len(texts)} texts have the same tokens; the scores differ by at most {worst:.2g}; "
          f"{right} of {len(labels)} right ({right / len(labels):.2%}), {run.stderr.strip()} for all {len(texts)} texts")

for threads in (1, torch.get_num_threads()):
    torch.set_num_threads(threads)
    with torch.inference_mode():
        start = time.perf_counter()
        for text in texts:
            model(**tokenizer(text, truncation=True, max_length=512, return_tensors="pt"))
        print(f"PyTorch, {threads} threads: {(time.perf_counter() - start) * 1000:.0f} ms")
