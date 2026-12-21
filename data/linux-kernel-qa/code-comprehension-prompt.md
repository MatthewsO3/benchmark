# Task: Generate 100 Source-Verifiable Yes/No Questions About the Linux Kernel 7.2.9

You have the complete source tree for **Linux kernel version 7.2.9** available locally.
Your job is to produce exactly **100 questions** about this source code, each answerable
with a strict **yes** or **no**, and output them as JSON.

You may read, grep, parse, and navigate any file in the tree while composing the questions.
Every single answer you record MUST be verified by actually inspecting the relevant source
file(s) — never guess, never rely on memory of "how the kernel usually works."

---

## Question Categories (REQUIRED)

Every question must fall into exactly one of the following three categories, and the final
set of 100 must contain a healthy mix of all three:

1. **Cross-subsystem / architectural.** Questions that probe latent, non-obvious connections,
relationships, or architectural dependencies *between different subsystems* (e.g. how the
VFS layer interacts with memory management, how the scheduler relates to locking primitives,
how a filesystem path reaches the block layer). These test understanding of how parts of the
kernel fit together, not an isolated fact in one place. **`category` value: `"cross_subsystem"`.**
2. **Local fact.** Questions answerable from a single, localized spot in the code — e.g. the
default value of a parameter or argument, whether a field exists in a struct, the return value
on a specific branch, the order of two operations in one routine. These are the simpler,
pinpoint questions. **`category` value: `"local_fact"`.**
3. **Complex reasoning.** Questions that require following a multi-step chain of logic,
reasoning across several branches or call hops, understanding error/cleanup paths, reasoning
about invariants, locking order, or the consequences of a conditional — where the answer is
not visible from any single line and must be derived. **`category` value: `"complex_reasoning"`.**

---

## Scope Rules (what you may ask about)

1. **Only `.c` and `.h` files.** Derive every question and answer exclusively from C source
and header files.
2. **Exclude all build and tooling files.** Do NOT ask about `Makefile`, `Kconfig`,
`Kbuild`, anything under `scripts/`, `.rst`/documentation, `Documentation/`, YAML, shell
scripts, Rust files, assembly (`.S`), device-tree sources, or config fragments. If a fact
lives outside a `.c`/`.h` file, it is out of scope.
3. **Prefer stable, long-lived code.** Target code that is NOT version-specific or newly
introduced. Good targets are long-standing core routines, data structures, and macros
that have existed across many releases (core memory management, VFS, scheduler core,
locking primitives, list/rbtree helpers, standard library-style helpers in `lib/`, etc.).
AVOID brand-new 7.2-line features (e.g. cache-aware load balancing additions, new AMDGPU
HDMI 2.1 FRL code, large-folio Btrfs defaults, new Landlock UDP controls, recent Rust
bindings). The questions should remain meaningful and likely-true across neighboring
kernel versions, not pinned to a 7.2.9-only detail.
4. **No build/compilation questions.** Nothing about how the kernel is built, configured,
or packaged.

---

## Answer Rules

- Each question must have exactly one correct, objective answer: `"yes"` or `"no"`.
- The answer MUST be verifiable by reading the source. Before writing a question, open the
file(s), confirm the fact, and only then record the `expected` value.
- Include BOTH `yes` and `no` answers across the set. There is no required ratio, but do not
make them all one value — aim for a healthy mix (roughly balanced is ideal, but not
mandatory).
- **For `"no"` questions, the statement must be plausibly false, not absurd.** A good `no`
question describes something that sounds reasonable but that the source contradicts
(e.g. a function that a reader might assume calls X but actually does not). Avoid trivially
false nonsense.

## Naming / Reference Rules (IMPORTANT)

- **Do NOT put file names or paths in the question.** Instead, *describe* the file the
question is drawn from so a knowledgeable reader can identify it — e.g. "the core slab
allocator implementation" instead of `mm/slub.c`, or "the header defining the fundamental
doubly-linked list type" instead of `include/linux/list.h`.
- **Avoid naming functions, macros, structs, or variables directly where possible.** Instead,
give a *symbolic description* of the thing — describe what it does or its role rather than its
identifier. For example, instead of "does `kmem_cache_alloc` take a `gfp_t` as its second
parameter?", write "does the primary slab-cache object allocation routine take an allocation-
flags argument as its second parameter?".
- Use a symbolic name only when describing it would make the question hopelessly ambiguous or
unanswerable; prefer description in all other cases.
- The question must still be unambiguous and checkable from the source despite the
descriptive phrasing — the description should narrow down to exactly one file/symbol.

---

## Difficulty Rules (IMPORTANT)

The set must include genuinely **hard** questions, not just easy lookups. Calibrate difficulty
deliberately:

- A question like *"Does function `kmalloc` call `__kmalloc`?"* is **too easy** — it is a
single-hop lookup anyone can answer in seconds. Keep only a minority of such questions.
- Favor questions that require real understanding of the code: multi-step call chains,
specific argument/return semantics, locking order, struct field relationships, conditional
branches, error-path behavior, macro expansion results, or subtle invariants.

### Examples of GOOD questions (hard, specific, source-verifiable)
- "In the core slab allocator implementation, does the primary object-allocation routine take
an allocation-flags argument as its second parameter?"
- "In the scheduler core, does the main routine that picks the next task disable preemption
before selecting it?"
- "Does the fundamental doubly-linked list node type, defined in the core types/list header,
contain exactly two pointer fields?"
- "In the VFS read/write dispatch layer, does the generic read helper return a
'bad file descriptor' error when the file was not opened for reading?"
- "Does the macro that acquires a spinlock while saving interrupt state store the saved flags
into a variable supplied by the caller rather than returning them?"
- "In the red-black tree library implementation, does the rebalancing routine run after an
insertion handle the case where the inserted node's parent is the tree root?"

(Note how these describe the file and the symbol rather than naming them directly.)

### Examples of BAD questions (avoid these)
- **Too easy / single-hop:** "Does `kmalloc` call `__kmalloc`?"
- **Too specialized / a single trivial read answers it:** "In one specific driver file, is the
third member of some rarely-used struct an `int`?" — an obscure, isolated detail that a single
grep-and-read resolves instantly, testing lookup speed rather than any understanding of the
code. Avoid narrow, niche facts that reduce to one trivial read.
- **Not a yes/no answer:** "What does `vfs_read` return on error?" (open-ended)
- **Opinion/subjective:** "Is the scheduler code well written?"
- **Ambiguous / underspecified:** "Is `foo` fast?" / "Does the kernel use locks?"
- **Version-pinned / volatile:** "Was line 412 of `sched.c` changed in 7.2.9?"
- **Out of scope:** anything referencing Makefiles, Kconfig, build steps, or non-C/H files.
- **Unverifiable from source:** runtime-only behavior that can't be confirmed by reading code.
- **Trivially absurd `no`:** "Does `kfree` launch a web server?"
- **Names the file/symbol directly:** "In `mm/slub.c`, does `kmem_cache_alloc` ...?" — violates
the naming rules; describe the file and symbol instead.

---

## Output Format

Output **JSON Lines (JSONL)**: exactly 100 lines, one JSON object per line, with NO array
wrapper, NO commas between lines, and NO blank lines. Each object has four keys in this
order: `id`, `question`, `category`, `expected`.

- `id`: `"q1"`, `"q2"`, … `"q100"`, in order, no gaps.
- `question`: the question text. Describe the relevant file and symbol rather than naming them
(see Naming / Reference Rules), while keeping it unambiguous and checkable.
- `category`: exactly one of these three string values, identifying which category (above) the
question belongs to:
  - `"cross_subsystem"` — cross-subsystem / architectural
  - `"local_fact"` — local fact
  - `"complex_reasoning"` — complex reasoning
- `expected`: either `"yes"` or `"no"` (lowercase).

The `category` value is used only to break results down by category when scoring; it must NOT
be referenced inside the `question` text itself (do not mention the category in the wording).

Each object must be a single, complete JSON object on its own line (no object may span
multiple lines).

Example of the exact shape (illustrative — do not copy verbatim):

{"id": "q1", "question": "In the core slab allocator implementation, does the primary object-allocation routine take an allocation-flags argument as its second parameter?", "category": "local_fact", "expected": "yes"}
{"id": "q2", "question": "Does the fundamental doubly-linked list node type defined in the core list header contain exactly three pointer fields?", "category": "local_fact", "expected": "no"}
{"id": "q3", "question": "When a filesystem write reaches the generic VFS write path, does control eventually pass into the block layer's bio submission machinery for a buffered regular-file write without an explicit flush?", "category": "cross_subsystem", "expected": "no"}

Output ONLY the JSONL lines — no prose, no markdown fences, no surrounding array, no commentary
before or after.

---

## Final Checklist (apply before emitting)

1. Exactly 100 lines (one JSON object per line), ids `q1`…`q100` contiguous.
2. Every answer was confirmed by reading an actual `.c`/`.h` file in the 7.2.9 tree.
3. No build/tooling/non-C-H content anywhere.
4. Each question is strictly yes/no, objective, and unambiguous.
5. Both `"yes"` and `"no"` appear, reasonably mixed.
6. A substantial share of questions are genuinely hard (multi-hop / semantic), not trivial lookups.
7. Questions favor stable, long-lived code over 7.2-specific new features.
8. Every question falls into exactly one of the three categories (cross-subsystem, local fact,
complex reasoning), with a healthy mix of all three across the set, and each line records that
choice in its `category` field using exactly `"cross_subsystem"`, `"local_fact"`, or
`"complex_reasoning"`.
9. No question names a file, path, function, macro, struct, or variable directly — each
describes the file and symbol instead, while remaining unambiguous and checkable.
10. The `category` value is never referenced in the `question` wording.
11. Valid JSONL — every line parses independently as a JSON object with keys in the order
`id`, `question`, `category`, `expected`; no array wrapper, no trailing commas.