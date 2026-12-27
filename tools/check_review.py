"""Checks that `teach review` finds wrong labels. Needs ./teach-model and data/teach.

    python3 tools/check_review.py

It takes bank messages, gives one in ten a wrong label on purpose, and counts how many of those `review` lists.
"""
import csv, os, random, subprocess, tempfile

from check_teach import TRAIN, write


def main():
    every = sorted({r[1] for r in TRAIN})
    found = planted = listed = top = 0
    with tempfile.TemporaryDirectory() as tmp:
        for labels, each in ((5, 20), (5, 40), (10, 20), (20, 20)):
            for seed in (31, 32, 33):
                rnd = random.Random(seed)
                some = rnd.sample(every, labels)
                rows = [r for l in some for r in rnd.sample(sorted({r for r in TRAIN if r[1] == l}), each)]
                rnd.shuffle(rows)
                bad = set(rnd.sample(range(len(rows)), len(rows) // 10))
                write(f"{tmp}/in.csv", [(t, rnd.choice([x for x in some if x != l]) if i in bad else l) for i, (t, l) in enumerate(rows)])
                subprocess.run(["./teach-model", "review", f"{tmp}/in.csv", f"{tmp}/out.csv"], check=True, stdout=subprocess.DEVNULL)
                got = [int(r["row"]) - 2 for r in csv.DictReader(open(f"{tmp}/out.csv", encoding="utf8", newline=""))]
                hits = [i in bad for i in got]
                print(f"{labels:2} labels, {len(rows)} examples: {len(bad)} wrong on purpose, {sum(hits)} found, {len(got)} listed, {sum(hits[:len(bad)])} of the first {len(bad)} wrong", flush=True)
                found, planted, listed, top = found + sum(hits), planted + len(bad), listed + len(got), top + sum(hits[: len(bad)])
    print(f"in all: found {found} of {planted}, listed {listed}; {top} were as near the top as they could be")


if __name__ == "__main__":
    main()
