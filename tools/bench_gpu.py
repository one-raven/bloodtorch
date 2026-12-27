"""Times Blood and PyTorch on this Mac's GPU, one after the other. Takes about a minute. docs/gpu.md has the results.

    blood build ask.main -o ./ask-model && blood build sentiment.main -o ./sentiment-classifier && blood build teach.main -o ./teach-model
    uv run --no-project --with torch --with transformers==5.17.0 --with pillow --with jinja2 python tools/bench_gpu.py [glide | sentiment | teach]...
"""
import csv, json, os, pathlib, random, statistics, subprocess, sys, tempfile, time, torch
os.environ["HF_HUB_OFFLINE"] = "1"

GPU = torch.device("mps")
tmp = tempfile.TemporaryDirectory()
rows_file = pathlib.Path(tmp.name) / "rows"


def blood(*command):
    return subprocess.run(command, capture_output=True, text=True, check=True)


def warm(program, command, lines):
    """Blood's time for `lines` once the GPU is warm, and for the first time in a new process, in milliseconds. PyTorch gets a run
    that doesn't count, so this gives Blood the lines twice and takes away the time for once."""
    def fastest(copies):
        rows_file.write_text("".join(line + "\n" for line in lines) * copies, encoding="utf8")
        return min(int(blood(program, command, str(rows_file)).stderr.split()[0]) for _ in range(4))
    first = fastest(1)
    return fastest(2) - first, first


def best(run, times=4):
    """The fastest of a few runs in milliseconds, after one that doesn't count."""
    run()
    took = []
    for _ in range(times):
        start = time.perf_counter()
        run()
        took.append((time.perf_counter() - start) * 1000)
    return min(took)


def glide():
    sys.path.insert(0, "data/glide")
    from glide import Glide
    stories = random.Random(1).sample(list(csv.reader(open("data/news-test.csv", encoding="utf8", newline=""))), 100)
    topics = ["World", "Sports", "Business", "Sci/Tech"]
    ours, first = warm("./ask-model", "file", [json.dumps(dict(text=f"{s[1]} {s[2]}", question="What is this text about?", options=topics)) for s in stories])
    print(f"GLiDE, 100 questions one at a time: Blood {ours} ms, or {first} in a new process", flush=True)
    question = {"q": {"type": "choice", "instructions": "What is this text about?", "criteria": dict.fromkeys(topics)}}
    model = Glide.from_pretrained("data/glide", device="mps", dtype=torch.float32)
    print(f"  PyTorch: {best(lambda: [model.decide(f'{s[1]} {s[2]}', question) for s in stories]):.0f} ms", flush=True)


def sentiment():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    folder = "data/sentiment"
    tokenizer, model = AutoTokenizer.from_pretrained(folder), AutoModelForSequenceClassification.from_pretrained(folder).eval().to(GPU)
    texts = [line.split("\t")[0] for line in pathlib.Path(folder, "test.tsv").read_text(encoding="utf8").splitlines()[1:]]
    ours, first = warm("./sentiment-classifier", "lines", texts)
    print(f"DistilBERT, {len(texts)} sentences: Blood {ours} ms, or {first} in a new process", flush=True)
    # Sorted by length, so that little time goes on padding.
    ordered = sorted(texts, key=len)

    def run(size):
        with torch.inference_mode():
            out = [model(**tokenizer(ordered[i:i + size], truncation=True, max_length=512, padding=True, return_tensors="pt").to(GPU)).logits for i in range(0, len(ordered), size)]
            torch.cat(out).cpu()
    for size in (32, 128, 256):
        print(f"  PyTorch, {size} at a time: {best(lambda: run(size)):.0f} ms", flush=True)


def teach():
    from transformers import AutoTokenizer, DistilBertConfig, DistilBertForSequenceClassification
    folder, batch, steps = "data/teach", 32, 20
    rows = [(r["text"], r["category"]) for r in csv.DictReader(open(f"{folder}/banking-train.csv", encoding="utf8"))]
    random.Random(1).shuffle(rows)
    rows = rows[:batch * steps]
    names = sorted({c for _, c in rows})
    with open(rows_file, "w", encoding="utf8", newline="") as f:
        csv.writer(f).writerows([("text", "label"), *rows])
    trace = lambda: statistics.median(float(line.split("\t")[1]) for line in blood("./teach-model", "trace", str(rows_file), tmp.name).stdout.splitlines())
    print(f"Teaching, a step of {batch}: Blood {min(trace() for _ in range(3)):.1f} ms", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    config = DistilBertConfig.from_pretrained(folder, num_labels=len(names), dropout=0.0, attention_dropout=0.0, seq_classif_dropout=0.0)
    model = DistilBertForSequenceClassification.from_pretrained(folder, config=config).train().to(GPU)
    adam = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
    times = []
    for _ in range(3):
        took = []
        for b in range(steps):
            some = rows[b * batch:(b + 1) * batch]
            x = tokenizer([t for t, _ in some], padding=True, truncation=True, return_tensors="pt")
            y = torch.tensor([names.index(c) for _, c in some])
            start = time.perf_counter()
            loss = torch.nn.functional.cross_entropy(model(**x.to(GPU)).logits, y.to(GPU))
            adam.zero_grad()
            loss.backward()
            adam.step()
            loss.item()
            torch.mps.synchronize()
            took.append((time.perf_counter() - start) * 1000)
        times.append(statistics.median(took))
    print(f"  PyTorch: {min(times):.1f} ms", flush=True)


for name in sys.argv[1:] or ["glide", "sentiment", "teach"]:
    globals()[name]()
