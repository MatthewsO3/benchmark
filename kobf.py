#!/usr/bin/env python3
"""
kobf - cumulative, seeded obfuscation of a C source tree (Linux kernel) for
memorization-resistant benchmarks.

Levels (each adds exactly one category on top of the previous one):
  0 original
  1 directory names                 (+ #include paths, Makefile dirs, Kconfig source)
  2 file names                      (+ #include, Makefile .o entries)
  3 type names                      struct/union/enum tags, typedefs
  4 functions, macros, globals
  5 members, enumerators, locals, params, labels, macro params
  6 text: comments, strings, MODULE_*, Kconfig help/prompts, CONFIG_* names

All name maps are built ONCE over the union of all ladders and are independent
of the level, so a given name is identical in every level where it is active.

Usage:
  python kobf.py maps    config.json            # build maps.json (needs universal-ctags)
  python kobf.py apply   config.json --levels 0-6
  python kobf.py ladders config.json --levels 0-6
  python kobf.py check   config.json --levels 0-6
  python kobf.py all     config.json            # maps + apply + ladders + check
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

CODE_EXT = {".c", ".h", ".S"}
LEVEL_CATS = {
    0: [],
    1: ["dirs"],
    2: ["dirs", "files"],
    3: ["dirs", "files", "types"],
    4: ["dirs", "files", "types", "syms"],
    5: ["dirs", "files", "types", "syms", "members"],
    6: ["dirs", "files", "types", "syms", "members", "text"],
}
# ctags kind -> category. Precedence when one string has several kinds:
# types > syms > members
KIND_CAT = {
    "struct": "types", "union": "types", "enum": "types", "typedef": "types",
    "function": "syms", "prototype": "syms", "macro": "syms",
    "variable": "syms", "externvar": "syms",
    "member": "members", "enumerator": "members", "local": "members",
    "parameter": "members", "label": "members", "macroparam": "members",
}
PRECEDENCE = ["types", "syms", "members"]

KEEP = set("""
auto break case char const continue default do double else enum extern float for goto
if inline int long register restrict return short signed sizeof static struct switch
typedef union unsigned void volatile while _Bool _Complex _Atomic _Alignas _Alignof
_Static_assert _Noreturn _Thread_local asm typeof __typeof__ __typeof __asm__ __asm
__attribute__ __attribute __extension__ __inline__ __inline __volatile__ __volatile
__const __restrict __signed__ __label__ __auto_type __builtin_va_list
defined define undef include include_next ifdef ifndef elif endif pragma error warning line
__VA_ARGS__ __VA_OPT__ __func__ __FUNCTION__ __FILE__ __LINE__ __DATE__ __TIME__
__COUNTER__ __GNUC__ __x86_64__ __KERNEL__ NULL true false bool
""".split())
KEEP_MAKE_PREFIX = {"obj", "lib", "libs", "core", "drivers", "net", "init", "head", "always",
                    "extra", "hostprogs", "subdir", "ccflags", "asflags", "ldflags", "cppflags"}

WORDS = """
acorn almond amber anchor apricot aspen aurora avocado badger bagel bamboo banjo barley
basil beetle biscuit blossom bobcat bonsai bramble breeze brook butter cactus canyon
caramel cedar cherry chestnut cinder citrus clover cobalt cocoa comet copper coral cricket
crocus cypress daisy dolphin dragonfly ebony falcon fennel fern ferret fig finch flannel
fjord garnet ginger glacier granite grove guava hazel heron hickory honey indigo iris ivory
jasmine jaguar juniper kelp kestrel kiwi lagoon lantern lavender lemon lichen lilac lotus
magnolia mango maple marble meadow mint moss mulberry nectar nutmeg oasis olive onyx orchid
otter paprika pebble pecan pepper pigeon pine plum poppy quail quartz raven reed saffron
sage salmon sequoia sorrel sparrow spruce sunset tangerine thistle thyme topaz tulip
turmeric umber velvet violet walnut willow wisteria yarrow zephyr zinnia pumpkin radish
rhubarb sesame tamarind truffle vanilla wasabi yogurt zucchini
""".split()

# well known kernel names used only for the leakage report
LEAK_DEFAULT = """
kmalloc kfree kzalloc task_struct list_head spin_lock spin_unlock mutex_lock mutex_unlock
mutex_init inode super_block dentry sk_buff net_device file_operations jiffies printk
EXPORT_SYMBOL module_init module_exit container_of list_for_each_entry rcu_read_lock
rcu_read_unlock atomic_t kref refcount_t wait_queue_head_t work_struct workqueue_struct
mm_struct vm_area_struct page folio bio request_queue ext4 btrfs xfs tcp udp ipv4 ipv6
""".split()

LEX = re.compile(r'''
   (?P<inc>^[ \t]*\#[ \t]*include[ \t]*[<"][^>"\n]+[>"])
  |(?P<bc>/\*.*?\*/)
  |(?P<lc>//(?:\\\n|[^\n])*)
  |(?P<str>"(?:\\.|[^"\\\n])*")
  |(?P<chr>'(?:\\.|[^'\\\n])*')
  |(?P<num>\.?\d(?:[\w.]|[eEpP][+-])*)
  |(?P<id>[A-Za-z_]\w*)
''', re.X | re.S | re.M)
INC_PARTS = re.compile(r'([ \t]*\#[ \t]*include[ \t]*)([<"])([^>"\n]+)([>"])')
TOKEN = re.compile(r"\b[A-Za-z_]\w*\b")
MODULE_RE = re.compile(r'^[ \t]*MODULE_\w+[ \t]*\((?:"(?:\\.|[^"\\])*"|[^;"])*\)[ \t]*;[ \t]*\n?', re.M)
STR_RE = re.compile(r'"(?:\\.|[^"\\\n])*"')


# ----------------------------------------------------------------- config / scope
def load_cfg(path):
    cfg = json.load(open(path))
    cfg["core"] = [r.strip("/") for r in cfg["core"]]
    cfg["ladders"] = [[r.strip("/") for r in l] for l in cfg["ladders"]]
    cfg["map_only"] = [r.strip("/") for r in cfg.get("map_only", [])]
    cfg["out"] = Path(cfg["out"])
    cfg["src"] = Path(cfg["src"])
    return cfg


def is_build(name):
    return name in ("Makefile", "Kbuild") or name.startswith("Kconfig")


def wanted(p):
    return p.suffix in CODE_EXT or is_build(p.name)


def under(rel, root):
    return rel == root or rel.startswith(root + "/")


def scope_files(cfg, extra=False):
    """Files that get written to the output. extra=True also adds the optional
    "map_only" roots: used to build the name maps (so symbols defined there are
    renamed everywhere) but never written to any ladder."""
    src = cfg["src"]
    roots = cfg["core"] + [r for l in cfg["ladders"] for r in l]
    if extra:
        roots = roots + cfg.get("map_only", [])
    files = set()
    for r in roots:
        p = src / r
        if p.is_file():
            files.add(r)
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and not f.is_symlink() and wanted(f):
                    files.add(str(f.relative_to(src)))
        else:
            sys.exit(f"root not found: {p}")
    return sorted(files)


def ladder_files(cfg, files, k):
    roots = set(cfg["core"]) | {r for l in cfg["ladders"][:k] for r in l}
    out = []
    for f in files:
        parts = f.split("/")
        if f in roots or any("/".join(parts[:i]) in roots for i in range(1, len(parts))):
            out.append(f)
    return out


def read(p):
    return Path(p).read_text(encoding="utf-8", errors="surrogateescape")


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", errors="surrogateescape")


# ----------------------------------------------------------------- names
def gen_names(seed, cat, names, used, style):
    n = len(names)
    k = 2
    while len(WORDS) ** k < n * 30:
        k += 1
    out = {}
    for orig in sorted(names):
        i = 0
        while True:
            h = int(hashlib.sha256(f"{seed}|{cat}|{orig}|{i}".encode()).hexdigest(), 16)
            ws = []
            for _ in range(k):
                h, r = divmod(h, len(WORDS))
                ws.append(WORDS[r])
            cand = "_".join(ws)
            if style:
                lead = len(orig) - len(orig.lstrip("_"))
                if style == "upper" or orig.isupper():
                    cand = cand.upper()
                cand = "_" * lead + cand
            if cand not in used and cand not in KEEP:
                used.add(cand)
                out[orig] = cand
                break
            i += 1
    return out


def find_ctags(cfg, required=True):
    """Return a Universal Ctags binary: the configured one, else the first of
    universal-ctags / ctags-universal / ctags that reports 'Universal Ctags'."""
    cands = [cfg["ctags"]] if cfg.get("ctags") else []
    cands += ["universal-ctags", "ctags-universal", "ctags"]
    seen = []
    for c in cands:
        exe = shutil.which(c) or (c if os.path.isfile(c) else None)
        if not exe:
            continue
        try:
            v = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
        except OSError:
            continue
        if "Universal Ctags" in v:
            return exe
        seen.append(f"{exe}: {v.splitlines()[0] if v else '?'}")
    if not required:
        return None
    sys.exit("Universal Ctags not found. Found instead:\n  " + "\n  ".join(seen or ["(no ctags at all)"]) +
             "\nInstall universal-ctags and, if it is not on PATH, set \"ctags\": \"/full/path\" in config.json")



# ----------------------------------------------------------------- tree-sitter tagger
def tag_treesitter(src, code_files):
    """Pure-pip alternative to ctags: classify declared names with tree-sitter-c.
    Returns {category: set(names)} before precedence is applied. Less accurate than
    universal-ctags on macro-heavy code, but needs no system install."""
    try:
        import tree_sitter_c
        from tree_sitter import Language, Parser
    except ImportError:
        sys.exit("tree-sitter backend needs: uv add tree-sitter tree-sitter-c")
    parser = Parser(Language(tree_sitter_c.language()))
    found = {c: set() for c in PRECEDENCE}
    WRAP = {"pointer_declarator", "array_declarator", "parenthesized_declarator",
            "init_declarator", "attributed_declarator", "function_declarator"}
    IDS = {"identifier", "field_identifier", "type_identifier"}

    def add(cat, node, data):
        found[cat].add(data[node.start_byte:node.end_byte].decode("utf-8", "replace"))

    def handle_decl(d, cat, data):
        while d is not None:
            t = d.type
            if t in IDS:
                add(cat, d, data); return
            if t == "function_declarator":
                inner = d.child_by_field_name("declarator")
                if inner is not None and inner.type in IDS:
                    add("syms", inner, data); return      # plain function name
                d = inner; continue
            if t in WRAP:
                nxt = d.child_by_field_name("declarator")
                if nxt is None:
                    nxt = next((c for c in d.named_children
                                if c.type in WRAP or c.type in IDS), None)
                d = nxt; continue
            return

    for rel in code_files:
        data = (src / rel).read_bytes()
        stack = [(parser.parse(data).root_node, False)]
        while stack:
            n, in_func = stack.pop()
            t = n.type
            if t in ("struct_specifier", "union_specifier", "enum_specifier"):
                nm = n.child_by_field_name("name")
                if nm is not None:
                    add("types", nm, data)
            elif t == "type_definition":
                for d in n.children_by_field_name("declarator"):
                    handle_decl(d, "types", data)
            elif t == "preproc_def":
                nm = n.child_by_field_name("name")
                if nm is not None:
                    add("syms", nm, data)
            elif t == "preproc_function_def":
                nm = n.child_by_field_name("name")
                if nm is not None:
                    add("syms", nm, data)
                ps = n.child_by_field_name("parameters")
                for c in (ps.named_children if ps is not None else []):
                    if c.type == "identifier":
                        add("members", c, data)
            elif t == "function_definition":
                handle_decl(n.child_by_field_name("declarator"), "syms", data)
                body = n.child_by_field_name("body")
                for c in n.children:
                    stack.append((c, True if c is body or (body is not None and c == body) else in_func))
                continue
            elif t == "declaration":
                for d in n.children_by_field_name("declarator"):
                    handle_decl(d, "members" if in_func else "syms", data)
            elif t == "field_declaration":
                for d in n.children_by_field_name("declarator"):
                    handle_decl(d, "members", data)
            elif t == "parameter_declaration":
                handle_decl(n.child_by_field_name("declarator"), "members", data)
            elif t == "enumerator":
                nm = n.child_by_field_name("name")
                if nm is not None:
                    add("members", nm, data)
            elif t == "labeled_statement":
                nm = n.child_by_field_name("label")
                if nm is not None:
                    add("members", nm, data)
            for c in n.children:
                stack.append((c, in_func))
    return found


def cmd_maps(cfg):
    src, out = cfg["src"], cfg["out"]
    files = scope_files(cfg, extra=True)
    print(f"scope for maps: {len(files)} files (output scope: {len(scope_files(cfg))})")
    dirs, stems, all_idents, configs = set(), set(), Counter(), set()
    for f in files:
        p = Path(f)
        dirs.update(p.parts[:-1])
        if p.suffix in CODE_EXT:
            stems.add(p.stem)
        text = read(src / f)
        configs.update(c[:-7] if c.endswith("_MODULE") else c
                       for c in re.findall(r"\bCONFIG_([A-Za-z0-9_]+)", text))
        if p.name.startswith("Kconfig"):
            configs.update(re.findall(r"^\s*(?:menu)?config\s+([A-Za-z0-9_]+)", text, re.M))
        if p.suffix in CODE_EXT:
            all_idents.update(TOKEN.findall(text))

    # classification of declared names
    code_files = [f for f in files if Path(f).suffix in CODE_EXT]
    tagger = cfg.get("tagger", "auto")
    exe = None
    if tagger in ("auto", "ctags"):
        exe = find_ctags(cfg, required=(tagger == "ctags"))
    if exe is None:
        print("tagger: tree-sitter (no Universal Ctags found)")
        found = tag_treesitter(src, [f for f in code_files if Path(f).suffix != ".S"])
        found = {c: {n for n in v if n and n not in KEEP and not n.startswith(("CONFIG_", "__anon", "__builtin_"))}
                 for c, v in found.items()}
    else:
        print("tagger: ctags =", exe)
        cmd = [exe, "-L", "-", "-f", "-", "--output-format=json",
               "--langmap=C:.c.h", "--languages=C", "--kinds-C=+defghlmpstuvxzLD", "--fields=+K"]
        r = subprocess.run(cmd, input="\n".join(code_files), cwd=src,
                           capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            sys.exit("ctags failed:\n" + r.stderr[:2000])
        found = {c: set() for c in PRECEDENCE}
        for line in r.stdout.splitlines():
            if not line.startswith("{"):
                continue
            t = json.loads(line)
            cat = KIND_CAT.get(t.get("kind"))
            name = t.get("name", "")
            if not cat or not name or name in KEEP or name.startswith(("CONFIG_", "__anon", "__builtin_")):
                continue
            found[cat].add(name)
    assigned, final = set(), {}
    for cat in PRECEDENCE:
        final[cat] = found[cat] - assigned
        assigned |= final[cat]

    used = set(all_idents) | KEEP | set(dirs) | set(stems)
    maps = {}
    maps["dirs"] = gen_names(cfg["seed"], "dirs", dirs - {".", ".."}, used, None)
    maps["files"] = gen_names(cfg["seed"], "files", stems, used, None)
    for cat in PRECEDENCE:
        maps[cat] = gen_names(cfg["seed"], cat, final[cat], used, "keep")
    maps["configs"] = gen_names(cfg["seed"], "configs", configs, used, "upper")
    write(out / "maps.json", json.dumps(maps, indent=1, sort_keys=True))
    print({k: len(v) for k, v in maps.items()})
    unmapped = Counter({t: c for t, c in all_idents.items()
                        if t not in KEEP and not any(t in maps[c] for c in PRECEDENCE)
                        and not t.startswith("CONFIG_")})
    print(f"identifiers never tagged by ctags (stay unrenamed): {len(unmapped)}; top 15:")
    print("  ", unmapped.most_common(15))


# ----------------------------------------------------------------- rewriting
def active(level, maps):
    cats = LEVEL_CATS[level]
    ident = {}
    for c in PRECEDENCE:
        if c in cats:
            ident.update(maps[c])
    return (ident,
            maps["dirs"] if "dirs" in cats else {},
            maps["files"] if "files" in cats else {},
            maps["configs"] if "text" in cats else {},
            "text" in cats)


def map_file_name(name, files):
    stem, ext = os.path.splitext(name)
    return files.get(stem, stem) + ext if ext in CODE_EXT else name


def map_rel(rel, dirs, files):
    parts = rel.split("/")
    return "/".join([dirs.get(p, p) for p in parts[:-1]] + [map_file_name(parts[-1], files)])


def map_inc(path, dirs, files):
    return map_rel(path, dirs, files)


def cfg_tok(tok, configs):
    name = tok[7:]
    if name in configs:
        return "CONFIG_" + configs[name]
    if name.endswith("_MODULE") and name[:-7] in configs:
        return "CONFIG_" + configs[name[:-7]] + "_MODULE"
    return tok


def rewrite_c(text, ident, dirs, files, configs, scrub):
    if scrub:
        text = MODULE_RE.sub("", text)

    def sub(m):
        k, s = m.lastgroup, m.group(0)
        if k == "inc":
            mm = INC_PARTS.match(s)
            return mm.group(1) + mm.group(2) + map_inc(mm.group(3), dirs, files) + mm.group(4)
        if k == "bc":
            if scrub:
                return "/*" + "\n" * s.count("\n") + "*/"
            return TOKEN.sub(lambda x: ident.get(x.group(0), x.group(0)), s)
        if k == "lc":
            return "" if scrub else TOKEN.sub(lambda x: ident.get(x.group(0), x.group(0)), s)
        if k == "str":
            return '"s"' if scrub else s
        if k == "id":
            if configs and s.startswith("CONFIG_"):
                return cfg_tok(s, configs)
            return ident.get(s, s)
        return s
    return LEX.sub(sub, text)


MAKE_TOK = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./+\-]*")


def rewrite_make(text, dirs, files, configs, scrub):
    if scrub:
        text = re.sub(r"^[ \t]*#.*\n?", "", text, flags=re.M)
        text = re.sub(r"[ \t]+#.*$", "", text, flags=re.M)

    def tok(m):
        s = m.group(0)
        if configs and s.startswith("CONFIG_"):
            return cfg_tok(s, configs)
        if "/" in s:
            parts = s.split("/")
            out = [dirs.get(p, p) for p in parts[:-1]]
            last = parts[-1]
            if last:
                ext = os.path.splitext(last)[1]
                out.append(map_make_name(last, files) if ext in CODE_EXT | {".o"} else dirs.get(last, last))
            else:
                out.append(last)
            return "/".join(out)
        if os.path.splitext(s)[1] in CODE_EXT | {".o"}:
            return map_make_name(s, files)
        mm = re.match(r"^(.+)-(objs|y|m)$", s)
        if mm and mm.group(1) not in KEEP_MAKE_PREFIX and mm.group(1) in files:
            return files[mm.group(1)] + "-" + mm.group(2)
        return s
    return MAKE_TOK.sub(tok, text)


def map_make_name(name, files):
    stem, ext = os.path.splitext(name)
    return files.get(stem, stem) + ext


def rewrite_kconfig(text, dirs, configs, scrub):
    out, help_ind = [], None
    for line in text.split("\n"):
        if help_ind is not None:
            ind = len(line) - len(line.lstrip())
            if line.strip() == "" or ind > help_ind:
                continue
            help_ind = None
        m = re.match(r'^(\s*(?:o?r?source)\s+)"([^"]+)"(.*)$', line)
        if m:
            parts = m.group(2).split("/")
            parts = [p if "$" in p else dirs.get(p, p) for p in parts[:-1]] + parts[-1:]
            out.append(m.group(1) + '"' + "/".join(parts) + '"' + m.group(3))
            continue
        if scrub:
            if re.match(r"^\s*#", line):
                continue
            if re.match(r"^\s*(---help---|help)\s*$", line):
                ind = len(line) - len(line.lstrip())
                out.append(line)
                out.append(" " * (ind + 2) + "scrubbed")
                help_ind = ind
                continue
            line = STR_RE.sub('"s"', line)
            line = re.sub(r"\b[A-Z][A-Z0-9_]*\b",
                          lambda x: configs.get(x.group(0), x.group(0)), line)
        out.append(line)
    return "\n".join(out)


def cmd_apply(cfg, levels):
    maps = json.load(open(cfg["out"] / "maps.json"))
    files = scope_files(cfg)
    for lv in levels:
        ident, dirs, fmap, configs, scrub = active(lv, maps)
        root = cfg["out"] / f"L{lv}"
        if (root / "full").exists():
            shutil.rmtree(root / "full")
        manifest = {}
        for rel in files:
            p = Path(rel)
            text = read(cfg["src"] / rel)
            if p.suffix in CODE_EXT:
                text = rewrite_c(text, ident, dirs, fmap, configs, scrub)
            elif p.name == "Kbuild" or p.name == "Makefile":
                text = rewrite_make(text, dirs, fmap, configs, scrub)
            elif p.name.startswith("Kconfig"):
                text = rewrite_kconfig(text, dirs, configs, scrub)
            new_rel = map_rel(rel, dirs, fmap)
            assert new_rel not in manifest.values(), f"path collision {new_rel}"
            manifest[rel] = new_rel
            write(root / "full" / new_rel, text)
        write(root / "manifest.json", json.dumps(manifest, indent=1))
        print(f"level {lv}: {len(files)} files -> {root/'full'}")


def cmd_ladders(cfg, levels, symlink=False):
    files = scope_files(cfg)
    for lv in levels:
        root = cfg["out"] / f"L{lv}"
        manifest = json.load(open(root / "manifest.json"))
        for k in range(1, len(cfg["ladders"]) + 1):
            dst = root / f"ladder{k}"
            if dst.exists():
                shutil.rmtree(dst)
            sel = ladder_files(cfg, files, k)
            for rel in sel:
                s, d = root / "full" / manifest[rel], dst / manifest[rel]
                d.parent.mkdir(parents=True, exist_ok=True)
                if symlink:
                    d.symlink_to(s.resolve())
                else:
                    shutil.copy2(s, d)
            print(f"level {lv} ladder {k}: {len(sel)} files -> {dst}")


# ----------------------------------------------------------------- checks
def id_tokens(text):
    return [m.group(0) for m in LEX.finditer(text) if m.lastgroup == "id"]


def cmd_check(cfg, levels):
    maps = json.load(open(cfg["out"] / "maps.json"))
    files = scope_files(cfg)
    ok = True
    # 1. ladders nested and byte identical for shared files
    for lv in levels:
        root = cfg["out"] / f"L{lv}"
        manifest = json.load(open(root / "manifest.json"))
        prev = None
        for k in range(1, len(cfg["ladders"]) + 1):
            cur = {manifest[r] for r in ladder_files(cfg, files, k)}
            if prev is not None:
                if not prev <= cur:
                    ok = False; print(f"FAIL L{lv}: ladder{k-1} not subset of ladder{k}")
                for r in prev:
                    if (root / f"ladder{k-1}" / r).read_bytes() != (root / f"ladder{k}" / r).read_bytes():
                        ok = False; print(f"FAIL L{lv}: {r} differs between ladders"); break
            prev = cur
    print("ladder nesting / identical shared files:", "ok" if ok else "FAILED")

    # 2. single step test for identifier levels 3,4,5
    newcat = {3: "types", 4: "syms", 5: "members"}
    for lv in levels:
        if lv not in newcat or (lv - 1) not in levels and not (cfg["out"] / f"L{lv-1}").exists():
            continue
        a_m = json.load(open(cfg["out"] / f"L{lv-1}" / "manifest.json"))
        b_m = json.load(open(cfg["out"] / f"L{lv}" / "manifest.json"))
        nm, bad, changed = maps[newcat[lv]], 0, 0
        for rel in files:
            if Path(rel).suffix not in CODE_EXT:
                continue
            ta = id_tokens(read(cfg["out"] / f"L{lv-1}" / "full" / a_m[rel]))
            tb = id_tokens(read(cfg["out"] / f"L{lv}" / "full" / b_m[rel]))
            if len(ta) != len(tb):
                bad += 1; continue
            for x, y in zip(ta, tb):
                if x != y:
                    changed += 1
                    if nm.get(x) != y:
                        bad += 1
                elif x in nm:
                    bad += 1
        print(f"single-step L{lv-1}->L{lv} ({newcat[lv]}): {changed} tokens changed, violations={bad}")
        ok &= bad == 0

    # 3. per-level report on the largest ladder
    k = len(cfg["ladders"])
    sel = [f for f in ladder_files(cfg, files, k) if Path(f).suffix in CODE_EXT]
    leak = set(LEAK_DEFAULT) | set(cfg.get("leak_terms", []))
    orig_comps = set()
    for f in files:
        orig_comps.update(Path(f).parts[:-1]); orig_comps.update(Path(f).stem for _ in [0])
    base = {}
    if (cfg["out"] / "L0").exists():
        m0 = json.load(open(cfg["out"] / "L0" / "manifest.json"))
        for rel in sel:
            base[rel] = id_tokens(read(cfg["out"] / "L0" / "full" / m0[rel]))
    print(f"\nper-level report (largest ladder = {k}, {len(sel)} code files)")
    print("level | id tokens changed | known kernel names still present | original path parts still present")
    for lv in levels:
        mm = json.load(open(cfg["out"] / f"L{lv}" / "manifest.json"))
        tot = chg = 0
        present = set()
        for rel in sel:
            text = read(cfg["out"] / f"L{lv}" / "full" / mm[rel])
            present |= leak & set(TOKEN.findall(text))
            if rel in base:
                t = id_tokens(text)
                tot += len(base[rel])
                chg += sum(1 for x, y in zip(base[rel], t) if x != y)
        comps = set()
        for rel in files:
            comps.update(Path(mm[rel]).parts[:-1])
        pathleak = len(comps & {c for f in files for c in Path(f).parts[:-1]})
        pct = f"{100*chg/tot:5.1f}%" if tot else "  n/a"
        print(f"  {lv}   | {pct:>17} | {len(present):>32} | {pathleak}")
    print("\nOVERALL:", "ok" if ok else "FAILED")
    return ok


def parse_levels(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += range(int(a), int(b) + 1)
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["maps", "apply", "ladders", "check", "all"])
    ap.add_argument("config")
    ap.add_argument("--levels", default="0-6")
    ap.add_argument("--symlink", action="store_true", help="symlink ladder files instead of copying")
    a = ap.parse_args()
    cfg, lv = load_cfg(a.config), parse_levels(a.levels)
    if a.cmd in ("maps", "all"):
        cmd_maps(cfg)
    if a.cmd in ("apply", "all"):
        cmd_apply(cfg, lv)
    if a.cmd in ("ladders", "all"):
        cmd_ladders(cfg, lv, a.symlink)
    if a.cmd in ("check", "all"):
        sys.exit(0 if cmd_check(cfg, lv) else 1)


if __name__ == "__main__":
    main()
"""
uv run python kobf.py all config.json
"""