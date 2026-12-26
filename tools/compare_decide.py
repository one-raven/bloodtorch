"""Compares models that answer made-up questions, on PyTorch, to choose which one is worth building in Blood. docs/decide-models.md has the results.

    python tools/compare_decide.py <kind> <model folder> [speed]

kind is nli (asks "does this follow?" once per option), vela or glide (read the question and every option together).
"""
import csv, json, pathlib, random, sys, time, torch

kind, folder, speed = sys.argv[1], sys.argv[2], "speed" in sys.argv
device = "cpu" if speed or not torch.backends.mps.is_available() else "mps"
if speed:
    torch.set_num_threads(1)

NEWS = {"World": "world news, politics and conflicts", "Sports": "sports", "Business": "business, companies and the economy", "Sci/Tech": "science and technology"}
HELP = {"billing": "billing", "shipping": "shipping", "bug": "a bug in the app", "feature": "a feature request", "other": "something else"}

if kind == "nli":
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, trust_remote_code=True, dtype=torch.float32).eval().to(device)
    names = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    follows, contradicts = names["entailment"], names["contradiction"]

    def scores(text, statements):
        rows = [model(**tokenizer(text, s, truncation="only_first", max_length=512, return_tensors="pt").to(device)).logits[0] for s in statements]
        return torch.stack(rows).float().cpu()

    def pick(text, options):
        return scores(text, [f"This text is about {o}." for o in options])[:, follows].softmax(0).tolist()

    def check(text, statement):
        return scores(text, [statement])[0, [follows, contradicts]].softmax(0)[0].item()
else:
    sys.path.insert(0, folder)
    if kind == "vela":
        from vela3_encoder import DecisionEncoder
        model = DecisionEncoder.load(folder, device=device)
        logits = model._logits
        model._logits = lambda hidden, records: [x.cpu() for x in logits(hidden, records)]  # it goes on to use float64, which Apple's GPU doesn't have
        ask = lambda text, q: model.predict(text, {"q": q})[0]["q"]
    else:
        from glide import Glide
        model = Glide.from_pretrained(folder, device=device, dtype=torch.float32)
        ask = lambda text, q: model.decide(text, {"q": q})["answers"]["q"]

    def pick(text, options):
        return list(ask(text, {"type": "choice", "instructions": "What is this text about?", "criteria": {o: None for o in options}})["probabilities"].values())

    def check(text, statement):
        return ask(text, {"type": "noul", "instructions": f"According to the text, is this statement true? {statement}"})["noul"]


def rows(path):
    return [line.split("\t") for line in pathlib.Path(path).read_text(encoding="utf8").splitlines()]


def picked(texts, answers, options):
    right = [max(range(len(p)), key=p.__getitem__) == a for p, a in ((pick(t, options), a) for t, a in zip(texts, answers))]
    return right


def checked(pairs):
    """Share of all answers that are right, then how often it says yes to true and to false statements."""
    yes = {"yes": [], "no": []}
    for answer, text, statement in pairs:
        yes[answer].append(check(text, statement) >= 0.5)
    t, f = yes["yes"], yes["no"]
    return {"right": (sum(t) + len(f) - sum(f)) / (len(t) + len(f)), "yes_if_true": sum(t) / len(t), "yes_if_false": sum(f) / len(f), "n": len(pairs)}


mean = lambda xs: sum(xs) / len(xs)
random.seed(1)
stories = random.sample(list(csv.reader(open("data/news-test.csv", encoding="utf8", newline=""))), 500)
texts, topics = [f"{s[1]} {s[2]}" for s in stories], [int(s[0]) - 1 for s in stories]
result = {"model": pathlib.Path(folder).name, "device": device}
with torch.inference_mode():
    pick(texts[0], list(NEWS)); check(texts[0], "This is news.")
    if speed:
        times = []
        for t in texts[:40]:
            start = time.perf_counter(); pick(t, list(NEWS)); times.append(time.perf_counter() - start)
        result["pick_ms"] = sorted(times)[20] * 1000
        times = []
        for t in texts[:40]:
            start = time.perf_counter(); check(t, "This text is about Sports."); times.append(time.perf_counter() - start)
        result["check_ms"] = sorted(times)[20] * 1000
    else:
        result["news_names"] = mean(picked(texts, topics, list(NEWS)))
        result["news_described"] = mean(picked(texts, topics, list(NEWS.values())))
        result["news_check"] = checked([("yes" if i == a else "no", t, f"This text is about {o}.") for t, a in zip(texts, topics) for i, o in enumerate(NEWS)])
        result["rte"] = checked(rows("data/compare/rte.tsv"))
    # Both runs answer these, so the CPU's answers can be compared with the GPU's.
    messages = rows("tools/decide_messages.tsv")
    right = picked([m[1] for m in messages], [list(HELP).index(m[0]) for m in messages], list(HELP.values()))
    result["messages"] = mean(right)
    result["messages_by_topic"] = {h: sum(r for r, m in zip(right, messages) if m[0] == h) for h in HELP}
    result["statements"] = checked(rows("tools/decide_statements.tsv"))
print(json.dumps(result))
