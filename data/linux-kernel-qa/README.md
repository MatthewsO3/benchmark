# Linux kernel code-comprehension QA

A yes/no question set about the Linux 7.2.9 source tree (`.c`/`.h` files only), split into
subsystems so the questions can be asked against codebases of increasing size.

## Files

- `code-comprehension-prompt.md`: the prompt the questions were generated with. It covers
  scope, the three categories, the naming rules and the output format.
- `linux-kernel-qa.jsonl`: 100 questions, one JSON object per line, with these keys:
  - `id`: `q1`..`q100`.
  - `question`.
  - `category`: `local_fact` (34), `complex_reasoning` (37) or `cross_subsystem` (29).
  - `expected`: `yes` or `no`, split 50/50.
  - `subsystems`: the subsystems the question touches; the one holding the answer is first.
  - `evidence` and `gold_context`: see below.
- `linux-kernel-qa.annotated.jsonl`: the same questions with their audit trail. Extra keys:
  - `evidence_notes`: one note per evidence segment.
  - `quality`: 3 = crisp question with one obvious proof, 2 = an agent could reasonably
    cite a slightly different range.
  - `triage` and `triage_notes`: an independent re-verification against the source.
    `reword` means the question was rewritten so its description matches exactly one
    place in the code.
  - `author_evidence`, `author_reasoning`: the question author's proof.
  - `verifier_answer`, `verifier_evidence`, `verifier_issues`: a blind re-check.
  - `edit`, `original_question`: earlier wording, when the question was rewritten.
- `subsystems.yaml`: splits the whole tree into 74 subsystems. Each subsystem has its path
  patterns, its size (files, bytes and lines of `.c`/`.h` code), its main directories, the
  first ladder rung that includes it, and the ids of the questions tagged with it. A file
  belongs to the **first** subsystem in the list whose pattern matches it, so a broad
  pattern such as `net/` only gets files that no earlier subsystem took.
- `ladder-fixed.yaml`: three nested rungs of about 190k, 1M and 4M lines of `.c`/`.h` code.
  Every question can be answered from rung 1, and every rung asks all 100 of them, so only
  the codebase size changes between rungs.
- `evidence-prompt.md`: the instructions that ask the agent for its evidence.
- `score_evidence.py`: computes the evidence and gold-context metrics described below.
- `kernel-index-budget.html`: a standalone page that shows the rungs and the lines of code
  per subsystem. Open it in any browser.

A question can be answered from a reduced tree once every subsystem in its `subsystems`
list is included. Evidence and gold context never cite a file outside rung 1. In particular,
they never cite headers that only `include-common` owns, because no rung indexes it.

## Evidence and gold context

Yes/no answers leave a 50% chance of guessing right, so every question also has two line-range
lists in its JSON object. Both use `path:from-to` strings: the path is relative to the tree root,
and the line numbers are 1-based and inclusive.

- `evidence`: the smallest set of ranges that proves the answer, with one segment for each
  fact. When the proof relies on a macro, constant, helper or struct field, it cites both
  the place where it is used and its definition.
- `gold_context`: the evidence plus a short, plausible discovery trace, such as the entry point
  that reaches the code path or the struct being used. This is a weak signal. When no discovery
  path is clear, it equals the evidence.

The agent is asked for its own evidence with the instructions in `evidence-prompt.md`.

### Metrics

`score_evidence.py QUESTIONS RUNS` computes the metrics below. Let `S_1..S_k` be the
canonical segments, `E` their union as a set of (path, line) pairs, and `M` the set of
lines the agent cited (set operations written Python-style).

- TP = `|E & M|`: cited lines that are part of the proof.
- FP = `|M - E'|`: cited lines outside the proof. `E'` is `E` widened by 2 lines on
  each side (`--slack`), so an extra signature or brace line is not penalized.
- FN = `|E - M|`: proof lines the agent did not cite.
- Precision `P = TP / (TP + FP)`.
- Recall `R = mean_i |S_i & M| / |S_i|`, averaged per segment, so a one-line constant
  weighs as much as a 30-line function.
- `F1 = 2PR / (P + R)`.

The same P, R and F1 are computed for **gold context**, with `M` = every line returned by
the agent's read tool calls. Search results do not count: a 1-line grep hit is too little
context and is normally followed by a read. Gold-context precision is low by nature, because
reads return 150-line windows. Use it to compare runs, not as an absolute number. The scorer
also reports:

- `gold_recall_curve`: gold-context recall after each read call, which shows how fast the agent
  converges on the relevant code.
- `unread_evidence`: the share of cited lines that the agent never read. Line numbers on the
  obfuscated tree cannot be cited correctly from memory, so a high value means hallucinated or
  guessed evidence.

How to read the results: report accuracy together with evidence R and F1. A correct answer
with evidence R near 0 (or a high `unread_evidence`) is probably a guess.
