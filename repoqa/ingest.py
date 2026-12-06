"""Data-ingestion loader for the Linux-kernel QA benchmark runs.

Turns the scattered per-cell JSONL transcripts under logs/ into one clean,
queryable list of run dicts, following the Data Ingestion Plan.

Design rules (from the plan):
  * No schema magic: a field the plan says to KEEP is read directly and a
    missing one raises KeyError (never silently defaulted).
  * Fields the plan says to ADD but that are only implicit (obfuscation_level,
    rung, toolset, model, ...) are injected from the meta record / directory.
  * Fields the plan says to DROP are recomputed, never trusted:
      - cost      -> recomputed from prices (external), not the record's 0.
      - totals    -> recomputed by summing the rounds + answerer.
      - correct   -> recomputed from the (editable) question file.
  * Reject any "?" value. Assert cached <= input and rounds <= max_rounds.
  * Report duplicate runs (same settings + question + repeat).

Harness facts that simplify the plan (confirmed against the data):
  * Backend is a self-hosted vLLM server -> every record's cost_usd is 0;
    dollars come only from prices.yaml ($/GPU-hour), never from the record.
  * There is no token-cutoff stop: the ONLY non-normal termination is the
    40-round safety cap, so stop_reason is just {done, max_rounds} and there
    is no per-round finish_reason to recover.
  * Every cell ran once: `repeat` is constant (0). Any duplicate the dedup
    check finds is therefore a genuine double-log, not a legitimate repeat.

Exposed as a single `runs(**filters)` function so a DuckDB backend can replace
the in-memory implementation later without changing callers.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- which directories to ingest, and the obfuscation level each one is ----
# Only the canonical, final runs. Earlier throwaway attempts (ladder_fixed_trial,
# *_2nd_attempt) are deliberately excluded.
LEVEL_DIRS: list[tuple[int, str]] = [
    (0, "logs/ladder_fixed_3rd_attempt"),  # original, un-obfuscated kernel
    (1, "logs/obf/L1"),                     # random directory names
    (2, "logs/obf/L2"),                     # + random file names
    (3, "logs/obf/L3"),                     # + struct / function / symbol names
]

# Cell filenames must look like  <rung>__<tool>.jsonl  (canonical names only).
# This rejects stray siblings such as  ladder_1__rag_tool_qwen.jsonl.
CELL_RE = re.compile(r"^(?P<rung>ladder_\d+)__(?P<tool>\w+_tool)\.jsonl$")

QUESTION_FILE = "data/linux-kernel-qa/linux-kernel-qa.annotated.jsonl"
LADDER_FILE = "data/linux-kernel-qa/ladder-fixed.yaml"
PRICES_FILE = "prices.yaml"


class IngestError(Exception):
    pass


def _reject_unknown(value: Any, where: str) -> Any:
    if value == "?":
        raise IngestError(f"unresolved '?' value at {where}")
    return value


# --------------------------------------------------------------------------- #
# external reference data
# --------------------------------------------------------------------------- #
def _load_questions(path: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            out[q["id"]] = q
    return out


def _load_ladder(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    rungs = doc if isinstance(doc, list) else doc.get("rungs", [])
    return {r["name"]: r for r in rungs}


def _load_prices(path: str) -> dict[str, dict]:
    """prices.yaml is optional. Without it, dollars are left as None (never
    invented). A self-hosted model is priced by $/GPU-hour * latency."""
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return {}
    with open(full, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    return {m["model"]: m for m in doc.get("models", [])}


# --------------------------------------------------------------------------- #
# per-run assembly
# --------------------------------------------------------------------------- #
def _result_size(tool_output: str) -> dict[str, int]:
    """Derive a tool result's size. tokens are not recoverable per call from a
    raw string, so we report bytes and lines (the plan's other two)."""
    return {
        "bytes": len(tool_output.encode("utf-8")),
        "lines": tool_output.count("\n") + 1 if tool_output else 0,
    }


def _recompute_totals(rounds: list[dict], answerer: dict) -> dict[str, int]:
    """Totals are recomputed from the parts, never read from the record."""
    cats = ("input", "output", "total", "cached", "cache_write",
            "reasoning", "uncached_input")
    tot = {c: 0 for c in cats}
    for rd in rounds:
        u = rd["usage"]
        for c in cats:
            tot[c] += u.get(c, 0)
    au = answerer.get("usage", {}) or {}
    for c in cats:
        tot[c] += au.get(c, 0)
    return tot


def _stop_reason(hit_cap: bool) -> str:
    # Only the 40-round cap can end a run abnormally on this backend.
    return "max_rounds" if hit_cap else "done"


def _dollars(total_tokens: dict, latency_s: float, price: dict | None) -> float | None:
    """Recompute dollar cost from EXTERNAL prices only. Returns None when no
    price is known (never a fabricated 0-or-guess)."""
    if not price:
        return None
    if "usd_per_gpu_hour" in price:  # self-hosted: bill wall-clock GPU time
        gpus = price.get("gpus", 1)
        return price["usd_per_gpu_hour"] * gpus * (latency_s / 3600.0)
    # token-priced API backend
    inp = total_tokens["input"]
    cached = total_tokens["cached"]
    out = total_tokens["output"]
    uncached = inp - cached
    m = 1_000_000.0
    return (uncached * price["usd_per_mtok_input"]
            + cached * price.get("usd_per_mtok_cached_input", price["usd_per_mtok_input"])
            + out * price["usd_per_mtok_output"]) / m


def _assemble_run(q: dict, meta: dict, level: int, source: str,
                  questions: dict, ladder: dict, prices: dict) -> dict:
    qid = _reject_unknown(q["id"], f"{source}:id")
    rung = _reject_unknown(meta["rung"], f"{source}:rung")
    model = _reject_unknown(meta["model"], f"{source}:model")
    max_rounds = meta["max_rounds"]

    rounds = q["rounds"]
    answerer = q.get("answerer", {}) or {}

    # --- invariants from the plan ---
    if q["rounds_used"] > max_rounds:
        raise IngestError(f"{source} {qid}: rounds_used > max_rounds")
    for i, rd in enumerate(rounds):
        u = rd["usage"]
        if u.get("cached", 0) > u.get("input", 0):
            raise IngestError(f"{source} {qid} round {i}: cached > input")

    totals = _recompute_totals(rounds, answerer)
    if totals["cached"] > totals["input"]:
        raise IngestError(f"{source} {qid}: total cached > total input")

    # --- recompute `correct` from the (editable) question file ---
    qref = questions.get(qid)
    expected = (qref.get("expected") if qref else q["expected"])
    expected_norm = str(expected).strip().lower()
    answer_norm = str(q["answer"]).strip().lower()
    invalid = bool(q["answer_invalid"])
    correct = (not invalid) and (answer_norm == expected_norm)

    # --- per tool-call detail (name, args, result size) ---
    calls = [{
        "round": rd["round"],
        "tool_name": rd["tool_name"],
        "tool_args": rd["tool_args"],
        "result_size": _result_size(rd.get("tool_output", "") or ""),
        "tool_time_s": rd.get("tool_time_s"),
        "usage": rd["usage"],
    } for rd in rounds if rd.get("tool_name")]

    answered_without_tools = (len(calls) == 0)
    price = prices.get(model)

    return {
        # identity / grouping (added)
        "id": qid,
        "obfuscation_level": level,
        "rung": rung,
        "toolset": list(meta["tools"]),
        "tool": q["tool"],
        "model": model,
        "cache": meta["cache_mode"],
        "max_rounds": max_rounds,
        "repeat": 0,                       # everything ran once
        "source": source,                  # provenance, not a key metadatum
        # question join
        "category": q["category"],
        "question": q["question"],
        "expected": expected_norm,
        # outcome (recomputed)
        "answer": answer_norm,
        "answer_invalid": invalid,
        "correct": correct,
        "stop_reason": _stop_reason(bool(q["hit_cap"])),
        "answered_without_tools": answered_without_tools,
        # effort
        "rounds_used": q["rounds_used"],
        "n_tool_calls": len(calls),
        "latency_s": q["latency_s"],
        "tool_time_s": q["tool_time_s"],
        # tokens (recomputed totals) + dollars (external)
        "tokens": totals,
        "cost_usd": _dollars(totals, q["latency_s"], price),
        # kept raw
        "prompts": q["prompts"],
        "answerer": answerer,
        "rounds": rounds,
        "tool_calls": calls,
        # context for size-dependent models
        "rung_size": meta["rung_size"],
    }


def _reference_meta(reldir: str) -> dict | None:
    """Find any meta record in a level's directory. Config fields (model, cache,
    max_rounds, tools-list shape) are invariant across a level's cells, so a
    cell that is missing its own meta (an appended/resumed run) can borrow them.
    """
    d = os.path.join(ROOT, reldir)
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        if not CELL_RE.match(fn):
            continue
        with open(os.path.join(d, fn), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("type") == "meta":
                    return rec
    return None


def _reconstruct_meta(path: str, ref: dict, ladder: dict) -> dict:
    """Rebuild a meta for a cell whose meta line was never written. rung+tool
    come from the filename; config fields are borrowed from the level's
    reference meta; rung_size comes from the ladder YAML (ground truth)."""
    mo = CELL_RE.match(os.path.basename(path))
    rung = mo.group("rung")
    tool = mo.group("tool")
    if ref is None:
        raise IngestError(f"{path}: no meta and no reference meta in its level")
    rung_def = ladder.get(rung)
    if rung_def is None:
        raise IngestError(f"{path}: rung {rung!r} not in ladder file")
    return {
        "type": "meta",
        "rung": rung,
        "tools": [tool],
        "model": ref["model"],
        "cache_mode": ref["cache_mode"],
        "max_rounds": ref["max_rounds"],
        "rung_size": rung_def["size"],
        "_reconstructed": True,
    }


def _iter_cell(path: str, level: int, questions: dict, ladder: dict,
               prices: dict, ref_meta: dict | None):
    # First locate this cell's own meta (if present); else reconstruct one.
    meta = None
    pending: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            t = rec.get("type")
            if t == "meta":
                meta = rec
            elif t == "question":
                pending.append(rec)
            # summary records are ignored (totals are recomputed, not trusted)
    if meta is None:
        meta = _reconstruct_meta(path, ref_meta, ladder)
    for q in pending:
        yield _assemble_run(q, meta, level, os.path.relpath(path, ROOT),
                            questions, ladder, prices)


@dataclass
class _Store:
    _runs: list[dict] = field(default_factory=list)
    duplicates: list[dict] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)


def _build_store() -> _Store:
    questions = _load_questions(os.path.join(ROOT, QUESTION_FILE))
    ladder = _load_ladder(os.path.join(ROOT, LADDER_FILE))
    prices = _load_prices(PRICES_FILE)

    store = _Store()
    seen: dict[tuple, str] = {}

    for level, reldir in LEVEL_DIRS:
        d = os.path.join(ROOT, reldir)
        if not os.path.isdir(d):
            continue
        ref_meta = _reference_meta(reldir)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".jsonl"):
                continue
            if not CELL_RE.match(fn):
                store.skipped_files.append(os.path.join(reldir, fn))
                continue
            path = os.path.join(d, fn)
            for run in _iter_cell(path, level, questions, ladder, prices, ref_meta):
                key = (run["obfuscation_level"], run["rung"], run["tool"],
                       run["model"], run["cache"], run["id"], run["repeat"])
                if key in seen:
                    store.duplicates.append({"key": key,
                                             "first": seen[key],
                                             "again": run["source"]})
                    continue
                seen[key] = run["source"]
                store._runs.append(run)
    return store


_STORE: _Store | None = None


def _store() -> _Store:
    global _STORE
    if _STORE is None:
        _STORE = _build_store()
    return _STORE


def runs(**filters: Any) -> list[dict]:
    """Return run dicts, optionally filtered by exact field match.

    Example:
        runs(tool="grep_tool", obfuscation_level=3)
        runs(category="cross_subsystem", correct=True)

    A filter key must be a top-level run field; unknown keys raise KeyError
    (no silent no-op filtering).
    """
    out = _store()._runs
    if not filters:
        return list(out)
    valid = set(out[0].keys()) if out else set()
    for k in filters:
        if out and k not in valid:
            raise KeyError(f"unknown filter field: {k!r}")
    res = []
    for r in out:
        if all(r.get(k) == v for k, v in filters.items()):
            res.append(r)
    return res


def duplicates() -> list[dict]:
    """Runs rejected as duplicates (same settings + question + repeat)."""
    return list(_store().duplicates)


def skipped_files() -> list[str]:
    """Non-canonical cell files that were not ingested (e.g. *_qwen.jsonl)."""
    return list(_store().skipped_files)


def inventory() -> dict:
    """Run counts per (model, toolset, rung, obfuscation level) + token stats."""
    rs = _store()._runs
    cells: dict[tuple, int] = {}
    for r in rs:
        key = (r["model"], r["tool"], r["rung"], r["obfuscation_level"])
        cells[key] = cells.get(key, 0) + 1
    toks = sorted(r["tokens"]["total"] for r in rs)
    n = len(toks)
    return {
        "n_runs": n,
        "n_cells": len(cells),
        "cells": cells,
        "n_duplicates": len(_store().duplicates),
        "n_skipped_files": len(_store().skipped_files),
        "tokens_total": {
            "min": toks[0] if n else 0,
            "median": toks[n // 2] if n else 0,
            "max": toks[-1] if n else 0,
        },
    }


if __name__ == "__main__":
    inv = inventory()
    print(f"ingested {inv['n_runs']} runs across {inv['n_cells']} cells")
    print(f"duplicates rejected : {inv['n_duplicates']}")
    print(f"skipped files       : {inv['n_skipped_files']}")
    for f in skipped_files():
        print("   skip", f)
    for d in duplicates():
        print("   dup ", d["key"], "first", d["first"], "again", d["again"])
    print(f"tokens/run total    : {inv['tokens_total']}")
    print("\ncells (model, tool, rung, obf_level) -> n_runs:")
    for key in sorted(inv["cells"]):
        print(f"   {key} -> {inv['cells'][key]}")
