#!/usr/bin/env python3
"""Extract index-build measurements from the run .out logs and write
index_builds.yaml (per tool, rung, obfuscation level).

Each cell is represented with a LABELED STATUS so a missing build time is an
explicit, auditable fact rather than a silent gap (the ingestion plan's
"loud, not defaulted" rule):

  status=built       real build span measured from the log (build_time_s set).
  status=cache_hit   the index already existed and was reused ("reusing file
                     index"); no build happened this run -> build_time_s null.
  status=online      tool has no index (grep, shell) -> build_time_s 0.
  status=no_marker   tool builds/pre-indexes but emits no parseable ready
                     marker (lsp's clangd didOpen pre-index) -> build_time_s null.
  status=not_run     the tool was not part of this cell's run -> build_time_s null.

How a cell is identified:
  * obf L1..L3 logs reference /obf_out/L<n>/ladder<k>  -> level+rung from path.
  * the L0 log (ladder_fixed_3rd_attempt) references kernel/linux-7.2.9 and
    prints a "CELL: rung=ladder_N tool=T" header per cell -> level 0, rung from
    the header. We track the current cell header while scanning.

Timestamps are HH:MM:SS (1s resolution); a build crossing midnight (end<start)
gets +24h. rg_index path-list builds finish within one log-second, so a real
"built" rg_index legitimately reads 0s (it writes file PATHS, not contents).
"""
from __future__ import annotations

import glob
import os
import re
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))

PATH_RE = re.compile(r"/obf_out/(L\d)/(ladder\d|full)")
CELL_RE = re.compile(r"CELL:\s*rung=(ladder_\d+)\s+tool=(\w+_tool)")
TS_RE = re.compile(r"^(\d\d):(\d\d):(\d\d)\s*\|")

RG_BUILD = re.compile(r"rg_index: building file index for (\S+)")
RG_READY = re.compile(r"rg_index: index ready \((\d+) files\) at (\S+)")
RG_REUSE = re.compile(r"rg_index: reusing file index (\S+) \((\d+) files\)")
RAG_START = re.compile(r"RAG: creating collection (\S+) .*embedding chunks from (\S+)")
RAG_READY = re.compile(r"RAG: index ready \((\d+) chunks\) in collection (\S+)")
RAG_REUSE = re.compile(r"RAG: .*reusing.*collection (\S+)")
LSP_START = re.compile(r"LSP: starting clangd")
WARMUP = re.compile(r"\[(\w+_tool)\] warming up")

RUNG_NAME = {"ladder1": "ladder_1", "ladder2": "ladder_2", "ladder3": "ladder_3"}
LOG_GLOBS = ["logs/obf/L*/*.out", "logs/ladder_fixed_3rd_attempt/*.out"]

ONLINE_TOOLS = {"grep_tool", "shell_tool"}  # no index at all


def _secs(h, m, s):
    return int(h) * 3600 + int(m) * 60 + int(s)


def _ts(line):
    mo = TS_RE.match(line)
    return _secs(*mo.groups()) if mo else None


def _elapsed(start, end):
    d = end - start
    if d < 0:
        d += 24 * 3600
    return d


def _level_from_log(log_path):
    """Level from the log's location: L0 for the original-kernel dir, else the
    L<n> parent directory under logs/obf/."""
    if "ladder_fixed_3rd_attempt" in log_path:
        return 0
    mo = re.search(r"/logs/obf/L(\d)/", log_path)
    return int(mo.group(1)) if mo else None


def _level_rung_from_path(p):
    mo = PATH_RE.search(p)
    if not mo:
        return None, None
    return int(mo.group(1)[1:]), RUNG_NAME.get(mo.group(2))


def _lst_bytes(rel):
    for cand in (rel, os.path.join(ROOT, rel)):
        if os.path.exists(cand):
            return os.path.getsize(cand)
    return None


def _rec(tool, level, rung, status, **kw):
    r = {"tool": tool, "obfuscation_level": level, "rung": rung,
         "status": status, "build_time_s": kw.get("build_time_s"),
         "index_size_items": kw.get("index_size_items"),
         "unit": kw.get("unit"), "index_size_bytes": kw.get("index_size_bytes"),
         "source": kw.get("source")}
    return r


def extract():
    builds = []
    seen = set()  # dedup (level, rung, tool, status) for non-built markers

    def add(rec):
        if rec["status"] != "built":
            k = (rec["obfuscation_level"], rec["rung"], rec["tool"], rec["status"])
            if k in seen:
                return
            seen.add(k)
        builds.append(rec)

    for g in LOG_GLOBS:
        for log in sorted(glob.glob(os.path.join(ROOT, g))):
            src = os.path.relpath(log, ROOT)
            fixed_level = _level_from_log(log)
            cur_rung = cur_tool = None          # from CELL header (L0 style)
            cur_level = fixed_level
            rg_pending = {}
            rag_pending = {}
            seen_warm = set()                    # (level,rung,tool) warmed up
            lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
            for ln in lines:
                ts = _ts(ln)

                # Track rung from any obf_out path mention (obf logs have no
                # CELL header, but rg/rag lines name the ladder<k> path).
                pm = PATH_RE.search(ln)
                if pm and fixed_level is None:
                    lvl_p, rung_p = _level_rung_from_path(pm.group(0))
                    if rung_p:
                        cur_rung = rung_p

                m = CELL_RE.search(ln)
                if m:
                    cur_rung, cur_tool = m.group(1), m.group(2)
                    continue

                m = WARMUP.search(ln)
                if m:
                    tool = m.group(1)
                    cur_tool = tool
                    # online tools: record an explicit zero-build row now,
                    # using whatever cell context we have.
                    if tool in ONLINE_TOOLS and cur_level is not None and cur_rung:
                        key = (cur_level, cur_rung, tool)
                        if key not in seen_warm:
                            seen_warm.add(key)
                            add(_rec(tool, cur_level, cur_rung,
                                               "online", build_time_s=0, source=src))
                    continue

                m = RG_BUILD.search(ln)
                if m:
                    rg_pending[m.group(1)] = ts
                    continue
                m = RG_READY.search(ln)
                if m and ts is not None and rg_pending:
                    path, start = next(reversed(rg_pending.items()))
                    lvl, rung = _level_rung_from_path(path)
                    if lvl is None:
                        lvl, rung = cur_level, cur_rung
                    add(_rec("rg_index_tool", lvl, rung, "built",
                                       unit="files", index_size_items=int(m.group(1)),
                                       index_size_bytes=_lst_bytes(m.group(2)),
                                       build_time_s=_elapsed(start, ts), source=src))
                    rg_pending.clear()
                    continue
                m = RG_REUSE.search(ln)
                if m:
                    lvl, rung = cur_level, cur_rung
                    add(_rec("rg_index_tool", lvl, rung, "cache_hit",
                                       unit="files", index_size_items=int(m.group(2)),
                                       index_size_bytes=_lst_bytes(m.group(1)),
                                       source=src))
                    continue

                m = RAG_START.search(ln)
                if m:
                    rag_pending[m.group(1)] = (ts, m.group(2))
                    continue
                m = RAG_READY.search(ln)
                if m and ts is not None:
                    coll = m.group(2)
                    if coll in rag_pending:
                        start, path = rag_pending.pop(coll)
                        lvl, rung = _level_rung_from_path(path)
                        if lvl is None:
                            lvl, rung = cur_level, cur_rung
                        add(_rec("rag_tool", lvl, rung, "built",
                                           unit="chunks", index_size_items=int(m.group(1)),
                                           build_time_s=_elapsed(start, ts), source=src))
                    continue
                m = RAG_REUSE.search(ln)
                if m:
                    add(_rec("rag_tool", cur_level, cur_rung,
                                       "cache_hit", unit="chunks", source=src))
                    continue

                if LSP_START.search(ln) and cur_rung:
                    add(_rec("lsp_tool", cur_level, cur_rung,
                                       "no_marker", source=src))
                    continue
    return builds


def main():
    builds = extract()
    doc = {
        "description": (
            "Index build measurements parsed from run .out logs. Each row carries "
            "a status: built (real span), cache_hit (reused existing index, no "
            "build this run), online (no index: grep/shell), no_marker (lsp "
            "pre-indexes via clangd didOpen but emits no ready marker), not_run. "
            "A null build_time_s means it was genuinely not measurable, never 0. "
            "rg_index 'built' legitimately reads ~0s: it writes file paths, not "
            "contents, so the build is sub-second at the log's 1s resolution."
        ),
        "builds": sorted(builds, key=lambda b: (b["obfuscation_level"] if b["obfuscation_level"] is not None else 9,
                                                b["rung"] or "", b["tool"], b["status"])),
    }
    out = os.path.join(ROOT, "index_builds.yaml")
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False, default_flow_style=False)
    print(f"wrote {out} with {len(builds)} records")
    for b in doc["builds"]:
        lvl = b["obfuscation_level"]
        bt = "null" if b["build_time_s"] is None else f"{b['build_time_s']}s"
        items = b["index_size_items"]
        isz = f"{items} {b['unit']}" if items is not None else "-"
        print(f"   L{lvl} {str(b['rung']):9} {b['tool']:14} {b['status']:9} "
              f"{bt:>8}  {isz}")


if __name__ == "__main__":
    main()
