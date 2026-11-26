#!/usr/bin/env python3
"""
Turn subsystems.yaml + ladder-fixed.yaml into a kobf config.json.

 - walks the kernel tree and assigns every file to the FIRST subsystem (yaml
   order) whose path patterns match ("dir/" = subtree, "*"/"?" never cross "/")
 - validates the assignment against the ch_files counts stored in subsystems.yaml
 - ladders become increments (ladder K = union of increments 1..K), each one an
   explicit list of files
 - include-common (shared headers) is NOT part of any ladder, but by default its
   files are used to build the rename maps ("map_only"), so symbols defined there
   (list_head, u32, ...) are renamed too

Usage:
  python make_config.py --subsystems subsystems.yaml --ladder ladder-fixed.yaml \
      --src /usr/src/linux --out ./obf_out --seed 1234 -o config.json
"""
import argparse, json, os, re, sys
import yaml

BUILD = ("Makefile", "Kbuild")


def glob_rx(p):
    return "".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c) for c in p)


def compile_subsystem(paths):
    """'dir/' = whole subtree; '*'/'?' never cross '/'. A pattern may combine both,
    e.g. 'fs/*/' (everything below any direct subdirectory of fs/) or
    'include/linux/netfilter*/'."""
    prefixes, exact, rx = [], set(), []
    for p in paths:
        wild = "*" in p or "?" in p
        if p.endswith("/"):
            if wild:
                rx.append(glob_rx(p) + ".+")
            else:
                prefixes.append(p)
        elif wild:
            rx.append(glob_rx(p))
        else:
            exact.add(p)
    pre = tuple(prefixes)
    rgx = re.compile("(?:" + "|".join(rx) + r")\Z") if rx else None

    def match(rel):
        return bool(pre and rel.startswith(pre)) or rel in exact or (rgx is not None and rgx.match(rel) is not None)
    return match


def keep_file(rel, ch_only, all_files=False):
    if all_files:
        return True
    name = os.path.basename(rel)
    if name.endswith((".c", ".h")):
        return True
    if ch_only:
        return False
    return name.endswith(".S") or name in BUILD or name.startswith("Kconfig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsystems", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--src", help="kernel tree (default: source_tree from subsystems.yaml)")
    ap.add_argument("--out", required=True, help="output dir for kobf")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ch-only", action="store_true", help="only .c/.h (drop .S, Makefile, Kconfig)")
    ap.add_argument("--all-files", action="store_true",
                    help="keep EVERY file of each subsystem (docs, dts, ...), not just code/build files; "
                         "matches the 'files'/'bytes' totals in the yaml")
    ap.add_argument("--map-only", default="include-common",
                    help="comma separated subsystems used only to build rename maps ('' to disable)")
    ap.add_argument("-o", "--config", default="config.json")
    a = ap.parse_args()

    spec = yaml.safe_load(open(a.subsystems))
    ladder = yaml.safe_load(open(a.ladder))
    src = a.src or spec["kernel"]["source_tree"]
    subs = spec["subsystems"]                       # priority order
    matchers = [(s["name"], compile_subsystem(s["paths"])) for s in subs]

    owner = {}
    unowned = 0
    for dp, dns, fns in os.walk(src):
        dns[:] = [d for d in dns if d != ".git"]
        for fn in fns:
            full = os.path.join(dp, fn)
            if os.path.islink(full):
                continue
            rel = os.path.relpath(full, src).replace(os.sep, "/")
            for name, m in matchers:
                if m(rel):
                    owner[rel] = name
                    break
            else:
                unowned += 1
    print(f"{len(owner)} files owned, {unowned} unowned")

    # validate against the yaml
    got = {}
    for rel, n in owner.items():
        if rel.endswith((".c", ".h")):
            got[n] = got.get(n, 0) + 1
    bad = [(s["name"], s["size"]["ch_files"], got.get(s["name"], 0))
           for s in subs if s["size"]["ch_files"] != got.get(s["name"], 0)]
    if bad:
        print(f"WARNING: {len(bad)} subsystems have a ch_files count different from subsystems.yaml "
              "(wrong kernel tree/version?). name, expected, got:")
        for b in bad[:15]:
            print("  ", b)
    else:
        print("all subsystem ch_files counts match subsystems.yaml")

    by_sub = {}
    for rel, n in owner.items():
        if keep_file(rel, a.ch_only, a.all_files):
            by_sub.setdefault(n, []).append(rel)

    # ladders -> increments
    ladders, seen = [], set()
    for rung in ladder:
        cur = set(rung["subsystems"])
        if not seen <= cur:
            sys.exit(f"{rung['name']} is not a superset of the previous rung")
        new = sorted(cur - seen)
        files = sorted(f for n in new for f in by_sub.get(n, []))
        ladders.append(files)
        seen = cur
        print(f"{rung['name']}: +{len(new)} subsystems, +{len(files)} files")
        cum = [f for l in ladders for f in l]
        ch = sum(1 for f in cum if f.endswith((".c", ".h")))
        exp = rung.get("size", {})
        print(f"   cumulative: ch_files={ch} (yaml {exp.get('ch_files')}), files={len(cum)} (yaml {exp.get('files')})")

    map_only = []
    if a.map_only:
        for n in a.map_only.split(","):
            if n in seen:
                continue
            map_only += by_sub.get(n.strip(), [])
        print(f"map_only: {len(map_only)} files (used for rename maps only)")

    cfg = {"src": src, "out": a.out, "seed": a.seed, "core": [],
           "ladders": ladders, "map_only": sorted(map_only)}
    json.dump(cfg, open(a.config, "w"))
    print("wrote", a.config)


if __name__ == "__main__":
    main()

"""
uv run python make_config.py   --subsystems /home/mczap/benchmark/data/linux-kernel-qa/subsystems.yaml --ladder /home/mczap/benchmark/data/linux-kernel-qa/ladder-fixed.yaml   --src /home/mczap/benchmark/kernel/linux-7.2.9 --out ./obf_out --seed 1234 --all-files -o config.json
"""