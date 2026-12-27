"""Checks how far to trust the percentages of models taught with examples/teach. Needs ./teach-model, data/teach and data/news-test.csv.

    python3 tools/check_teach.py

It teaches three models from BANKING77's training messages, labels test messages with each, and compares the chances
with how often they're right. It also gives them texts that fit none of the labels, to see whether they're called unfamiliar.
"""
import collections, csv, os, random, subprocess, tempfile

TRAIN, TEST = ([(r["text"].strip(), r["category"]) for r in csv.DictReader(open(f"data/teach/banking-{f}.csv", encoding="utf8", newline=""))] for f in ("train", "test"))
FIVE = ["card_arrival", "exchange_rate", "lost_or_stolen_card", "passcode_forgotten", "top_up_by_card_charge"]


def write(path, rows):
    with open(path, "w", encoding="utf8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("text", "label")] + rows)


def some(rows, each, labels):
    by = collections.defaultdict(list)
    for r in random.Random(1).sample(rows, len(rows)):
        if r[1] in labels and len(by[r[1]]) < each:
            by[r[1]].append(r)
    return [r for rs in by.values() for r in rs]


def sort(model, rows, tmp):
    write(f"{tmp}/in.csv", rows)
    if os.path.exists(f"{tmp}/out.csv"):
        os.remove(f"{tmp}/out.csv")
    subprocess.run(["./teach-model", "sort", model, f"{tmp}/in.csv", f"{tmp}/out.csv"], check=True, stdout=subprocess.DEVNULL)
    out = list(csv.DictReader(open(f"{tmp}/out.csv", encoding="utf8", newline="")))
    assert [o["text"] for o in out] == [r[0] for r in rows]
    return [(float(o["chance"]), o["label"] == r[1], o["familiar"] == "yes") for o, r in zip(out, rows)]


def report(name, got):
    print(f"\n{name}: {sum(g[1] for g in got)} of {len(got)} right, average chance {sum(g[0] for g in got) / len(got):.1%}")
    for low, high in ((0, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)):
        b = [ok for c, ok, _ in got if low <= c < high]
        if b:
            print(f"  {low:4.0%} to {min(high, 1):4.0%}: {sum(b):4} of {len(b):4} right ({sum(b) / len(b):.0%})")


    odd("these", got)
    for name, want in (("familiar", True), ("unfamiliar", False)):
        b = [ok for _, ok, known in got if known == want]
        print(f"  {name}: {sum(b)} of {len(b)} right")


def odd(name, got):
    print(f"  of {name}, {sum(g[2] for g in got) / len(got):.1%} count as familiar and {sum(g[0] >= .9 for g in got) / len(got):.1%} got 90% or more")


def main():
    # tools/fetch_news.sh gets these. Any texts that have nothing to do with a bank would do.
    news = [(" ".join(r[1:]).strip(), "news") for r in list(csv.reader(open("data/news-test.csv", encoding="utf8", newline="")))[:600]]
    every = sorted({r[1] for r in TRAIN})
    with tempfile.TemporaryDirectory() as tmp:
        for name, rows, labels in (("5 labels, 100 examples", some(TRAIN, 20, FIVE), FIVE), ("77 labels, 770 examples", some(TRAIN, 10, every), every), ("77 labels, all examples", TRAIN, every)):
            write(f"{tmp}/train.csv", rows)
            subprocess.run(["./teach-model", "train", f"{tmp}/train.csv", f"{tmp}/model"], check=True, stdout=subprocess.DEVNULL)
            report(name, sort(f"{tmp}/model", [r for r in TEST if r[1] in labels], tmp))
            if labels is FIVE:
                odd("other bank messages", sort(f"{tmp}/model", [r for r in TEST if r[1] not in FIVE], tmp))
            odd("news stories", sort(f"{tmp}/model", news, tmp))


if __name__ == "__main__":
    main()
