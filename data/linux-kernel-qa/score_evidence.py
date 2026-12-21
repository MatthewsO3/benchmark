#!/usr/bin/env python3
"""Score agent evidence and read traces against canonical evidence and gold context.

Usage: score_evidence.py QUESTIONS.jsonl RUNS.jsonl [--slack N]

QUESTIONS.jsonl: the question set (keys id, expected, evidence, gold_context).
RUNS.jsonl: one object per answered question:
    {"id": "q1", "answer": "yes", "evidence": ["fs/splice.c:1044-1058", ...],
     "reads": [["fs/splice.c", 1001, 1150], ...]}
where "reads" lists the line ranges returned by the agent's read tool calls, in call order.

Prints one JSON object per question, then a summary line. See README.md for the metrics.
"""

import argparse
import json
import sys


def parse(seg):
    path, rng = seg.rsplit(":", 1)
    lo, _, hi = rng.partition("-")
    return path.strip(), int(lo), int(hi or lo)


def lines(segs):
    """Set of (path, line) pairs covered by a list of (path, from, to) triples."""
    return {(p, n) for p, lo, hi in segs for n in range(lo, hi + 1)}


def prf(canon, pred, slack=0):
    """Per-segment recall, per-line precision and F1 of pred against canonical segments.

    Predicted lines within `slack` lines of a canonical segment count as neither TP nor FP.
    """
    ref = lines(canon)
    tolerated = lines((p, lo - slack, hi + slack) for p, lo, hi in canon)
    tp = len(ref & pred)
    fp = len(pred - tolerated)
    seg_recall = [len(lines([s]) & pred) / (s[2] - s[1] + 1) for s in canon]
    r = sum(seg_recall) / len(seg_recall) if canon else 0.0
    p = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"P": round(p, 3), "R": round(r, 3), "F1": round(f1, 3), "TP": tp, "FP": fp,
            "FN": len(ref - pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("runs")
    ap.add_argument("--slack", type=int, default=2)
    a = ap.parse_args()

    qs = {q["id"]: q for q in map(json.loads, open(a.questions))}
    tot = {}
    n = 0
    for run in map(json.loads, open(a.runs)):
        q = qs[run["id"]]
        ev = [parse(s) for s in q["evidence"]]
        gc = [parse(s) for s in q["gold_context"]]
        cited = lines(parse(s) for s in run.get("evidence", []))
        reads = [tuple(r) for r in run.get("reads", [])]
        seen = lines(reads)

        # Gold-context recall after each read call: how fast the agent zooms in.
        curve, acc = [], set()
        for r in reads:
            acc |= lines([r])
            curve.append(prf(gc, acc)["R"])

        res = {
            "id": q["id"],
            "correct": run.get("answer", "").strip().lower() == q["expected"],
            "evidence": prf(ev, cited, a.slack),
            "gold_context": prf(gc, seen),
            "unread_evidence": round(len(cited - seen) / len(cited), 3) if cited else 0.0,
            "gold_recall_curve": curve,
        }
        print(json.dumps(res))
        n += 1
        flat = {"correct": res["correct"], "unread_evidence": res["unread_evidence"]}
        for k in ("evidence", "gold_context"):
            for m in ("P", "R", "F1"):
                flat[f"{k}_{m}"] = res[k][m]
        for k, v in flat.items():
            tot[k] = tot.get(k, 0) + v
    if n:
        print(json.dumps({"summary": {k: round(v / n, 3) for k, v in tot.items()}, "n": n}))
    else:
        sys.exit("no runs")


if __name__ == "__main__":
    main()
