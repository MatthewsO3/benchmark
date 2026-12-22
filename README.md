# onlab — repo-search tool benchmark (subsystem ladder)

Benchmarks repo-search tools head-to-head on yes/no questions about a target
codebase. Each question runs an **open agent loop**: the model is offered a
single search tool and calls it as many times as it wants (up to a safety cap),
then a tool-free **answerer** call returns `{"answer": "yes"|"no", "evidence":
["path:from-to", ...]}`. Keeping the tool as the only variable makes accuracy
differences attributable to the tool.

The flagship experiment is the **subsystem ladder**: the SAME fixed question set
is asked at each rung while the indexed codebase grows (~190k → ~1M → ~4M lines
of C/H code). This isolates *codebase size* as the only variable, so any change
in accuracy or cost across rungs is caused by scale alone. The ladder is run on
the original kernel and on **obfuscated** copies of it (levels L0–L6, see
[Obfuscated trees](#2-obfuscated-trees-kobf)), so the model cannot answer from
memorized kernel knowledge.

Tools benchmarked (`repoqa/tools/`):

| tool | kind | what it is |
|------|------|------------|
| `grep_tool` | lexical, online | GNU `grep -rni`, live scan, no index (kept, but not in the planned runs) |
| `rg_index_tool` | lexical, indexed | ripgrep over a prebuilt file list (warmup builds the index) |
| `zoekt_tool` | lexical, indexed | Zoekt trigram content index + local `zoekt-webserver` (warmup builds and loads it) |
| `lsp_tool` | semantic | clangd `workspace/symbol` (+ `didOpen` fallback) for C/C++ |
| `rag_tool` | semantic | Qdrant (embedded, on-disk) + sentence-transformers embeddings |
| `shell_tool` | agentic | sandboxed read-only shell (`cat`/`head`/`tail`/…, pipes & chaining) |

The search tools (`grep`/`rg_index`/`zoekt`/`lsp`/`rag`) are additionally offered a
shared `read_file` tool so the model can open files their results point to.
`shell_tool` is not — it can already read files natively.

## 1. Setup

Everything below assumes Linux (the server, or WSL Ubuntu for local tests).

### System packages

```bash
sudo apt update
sudo apt install -y git curl ripgrep universal-ctags golang-go
```

- `ripgrep` (`rg`): used by `rg_index_tool` and by `lsp_tool`'s candidate-file
  fallback.
- `universal-ctags`: needed by `kobf.py maps` and by Zoekt for `sym:` queries.
  Ubuntu installs it as `ctags`; both kobf and `zoekt_tool` detect that.
- `golang-go`: only to build the Zoekt binaries (Go >= 1.26).

If `apt` waits on a lock held by `unattended-upgr`, let it finish (or
`sudo systemctl stop unattended-upgrades`); do not kill dpkg. Without sudo,
ripgrep can be installed from its release tarball into `~/.local/bin`:

```bash
V=$(curl -s https://api.github.com/repos/BurntSushi/ripgrep/releases/latest | grep -m1 '"tag_name"' | cut -d'"' -f4)
curl -sL "https://github.com/BurntSushi/ripgrep/releases/download/$V/ripgrep-$V-x86_64-unknown-linux-musl.tar.gz" | tar xz -C /tmp
mkdir -p ~/.local/bin && cp "/tmp/ripgrep-$V-x86_64-unknown-linux-musl/rg" ~/.local/bin/
```

### uv and the Python environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is not installed yet
git clone <this repo> && cd benchmark
uv sync                  # Python deps, incl. the clangd wheel used by lsp_tool
```

### Zoekt

```bash
go install github.com/sourcegraph/zoekt/cmd/zoekt-index@latest
go install github.com/sourcegraph/zoekt/cmd/zoekt-webserver@latest
ls ~/go/bin              # zoekt-index, zoekt-webserver
```

`zoekt_tool` finds the binaries in `ZOEKT_BIN_DIR`, on `PATH`, or in
`~/go/bin`, so `~/go/bin` does not have to be on `PATH`. Nothing is installed at
run time: if a binary is missing the tool reports `zoekt unavailable: ...`.

### Check the tools

```bash
rg --version | head -1
ctags --version | head -1          # must say "Universal Ctags"
uv run clangd --version | head -1
~/go/bin/zoekt-index 2>&1 | head -1   # prints its usage line
```

### LLM backend (vLLM)

Any OpenAI-compatible endpoint works. For a self-hosted vLLM server, tool
calling must be enabled, and prompt-token details are needed for cache metrics:

```bash
vllm serve <model> --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-prompt-tokens-details
curl -s localhost:8000/v1/models     # the "id" here is the LLM_MODEL value
```

`hermes` is the tool-call parser for Qwen3 models; use the parser that matches
your model.

### `.env`

```bash
cp .env.example .env     # then edit it
```

- `LLM_API_KEY`: required, any non-empty value for a local vLLM (falls back to
  `OPENROUTER_API_KEY` / `OPENAI_API_KEY`).
- `LLM_BASE_URL`: the OpenAI-compatible endpoint, e.g. `http://localhost:8000/v1`.
- `LLM_MODEL`: a tool-calling, instruction-following model.
- `TARGET_REPO`: the tree the questions are asked against. Usually set per run
  on the command line instead (see below).
- `SOURCE_EXTENSIONS`: file types in scope (`.c,.h` for the kernel runs).

**A variable set on the command line overrides `.env`** (`TARGET_REPO=... uv run
...`). `run_ladder.py` prints `Target repo` and `Scope files` at start and exits
before any API call if `TARGET_REPO` is not a directory or the rung resolves to
0 files.

### Kernel source

The questions are about Linux 7.2.9 (`.c`/`.h` files only):

```bash
mkdir -p /home/mczap/benchmark/kernel && cd /home/mczap/benchmark/kernel
curl -LO https://cdn.kernel.org/pub/linux/kernel/v7.x/linux-7.2.9.tar.xz
tar xf linux-7.2.9.tar.xz
```

## 2. Obfuscated trees (kobf)

`kobf.py` writes a seeded, cumulative obfuscation of the ladder's files. Each
level adds one category on top of the previous one:

| level | renamed |
|-------|---------|
| L0 | nothing (original names, but only the ladder's files) |
| L1 | directory names (+ `#include` paths, Makefile dirs, Kconfig `source`) |
| L2 | file names |
| L3 | type names (struct/union/enum tags, typedefs) |
| L4 | functions, macros, globals |
| L5 | members, enumerators, locals, params, labels, macro params |
| L6 | comments, strings, `MODULE_*`, Kconfig help, `CONFIG_*` names |

The name maps are built once over the union of all rungs, so **any change to
`ladder-fixed.yaml` or `subsystems.yaml` requires regenerating every level**.

```bash
# 1. ladder + subsystems -> kobf config (explicit file list per rung)
uv run make_config.py \
  --subsystems data/linux-kernel-qa/subsystems.yaml \
  --ladder data/linux-kernel-qa/ladder-fixed.yaml \
  --src /home/mczap/benchmark/kernel/linux-7.2.9 \
  --out /home/mczap/benchmark/obf_out --seed 1234 -o config.json

# 2. move an old output away first (kobf overwrites L*/ and maps.json)
[ -d /home/mczap/benchmark/obf_out ] && mv /home/mczap/benchmark/obf_out /home/mczap/benchmark/obf_out_old

# 3. maps + apply + ladders + check, all levels (0-6)
uv run kobf.py all config.json
```

The steps can also be run one by one, or for a subset of levels:

```bash
uv run kobf.py maps    config.json
uv run kobf.py apply   config.json --levels 0-6
uv run kobf.py ladders config.json --levels 0-6
uv run kobf.py check   config.json --levels 0-6
```

Output layout:

```
obf_out/
  maps.json                 # the name maps (shared by all levels)
  L<n>/manifest.json        # original rel path -> obfuscated rel path
  L<n>/full/                # every renamed file
  L<n>/ladder1/ ladder2/ ladder3/   # exactly the rung's files, nested
```

Check the output of `check`: `ladder nesting / identical shared files: ok`, and
the `level N ladder 1: ... files` counts. `lsp_tool` reads `L<n>/manifest.json`
(the parent of `TARGET_REPO`) to find the renamed include directories.

## 3. Running

### `run_ladder.py` — one rung, one or more tools

Resolves the rung to an exact set of `.c`/`.h` files, installs that as the
**process-wide tool scope** (files outside it are invisible — treated as
nonexistent, so a reduced rung is indistinguishable from a smaller kernel), then
runs each tool and writes:

- one JSONL transcript per cell: `<rung>__<tool>.jsonl`
- a `manifest.json` indexing every completed cell (updated after each cell, so a
  crash leaves the manifest pointing only at finished cells).

Two ways to point it at a tree:

- **Original kernel**: `TARGET_REPO=<kernel>` without `--prescoped`. The rung is
  resolved from `subsystems.yaml` path patterns.
- **Obfuscated ladder tree**: `TARGET_REPO=obf_out/L<n>/ladder<k>` with
  `--prescoped`. The tree already holds exactly the rung's files (the patterns
  cannot match renamed paths), so every `.c`/`.h` in it is in scope. The rung
  name must match the tree: `ladder<k>` ↔ `--rung ladder_<k>`.

Flags:

| flag | default | meaning |
|------|---------|---------|
| `--rung` (required) | — | rung name from the ladder file, e.g. `ladder_1` |
| `--tools` | `zoekt_tool` | one or more conditions (space-separated); `a+b` runs a pair condition (both tools + `read_file` in one loop) |
| `--prescoped` | off | `TARGET_REPO` already is the rung (obfuscated ladder tree) |
| `--out-dir` | `logs/ladder_fixed` | experiment dir to accumulate cells into |
| `--ladder` | `data/linux-kernel-qa/ladder-fixed.yaml` | ladder YAML |
| `--subsystems` | `data/linux-kernel-qa/subsystems.yaml` | subsystems YAML |
| `--questions` | `data/linux-kernel-qa/linux-kernel-qa.jsonl` | question `.jsonl` |
| `--cache` | `config.CACHE_MODE` | `on` / `off` prompt caching |
| `--max-rounds` | `config.AGENT_MAX_ROUNDS` | open-loop safety cap (default 40) |
| `--limit N` | all | run only the first N questions (trial run) |
| `--resume` | off | resume a partial cell: keep recorded questions, run only the missing ones |
| `--dry-run` | off | resolve + report scope/questions; no API calls |

The planned tool set is `rg_index_tool zoekt_tool lsp_tool rag_tool` (add
`shell_tool` if needed). `rag_tool` loads the embedding model on the GPU unless
`EMBED_DEVICE=cpu`; leave it out of a run when the GPU is busy with vLLM.

### Step 1: dry run (no API calls)

```bash
OBF=/home/mczap/benchmark/obf_out
TARGET_REPO=$OBF/L3/ladder1 uv run run_ladder.py --rung ladder_1 --prescoped \
  --tools zoekt_tool --dry-run
```

Expect `Scope files` equal to the declared `ch_files` (258 for `ladder_1`),
`Questions : 100`, and `all questions are answerable within the rung scope`.

### Step 2: short trial (3 questions, every tool)

```bash
TARGET_REPO=$OBF/L3/ladder1 uv run run_ladder.py --rung ladder_1 --prescoped \
  --limit 3 --tools rg_index_tool zoekt_tool lsp_tool rag_tool \
  --out-dir logs/trial 2>&1 | tee logs/trial.out
grep -E 'Scope files|index build|answer=|Traceback' logs/trial.out
```

Each tool should print an `index build[...]: status=built` (or `reused`) line;
`status=error` means the tool is not usable (missing binary, empty scope, ...).

### Step 3: one obfuscation level, all three rungs

Each rung takes hours, so run inside `tmux` (`tmux new -s bench`, detach with
`Ctrl-b d`, reattach with `tmux attach -t bench`):

```bash
set -o pipefail
L=3                                            # obfuscation level
OBF=/home/mczap/benchmark/obf_out
TOOLS="rg_index_tool zoekt_tool lsp_tool rag_tool"
mkdir -p logs/v2/L$L
for K in 1 2 3; do
  TARGET_REPO=$OBF/L$L/ladder$K uv run run_ladder.py --rung ladder_$K --prescoped \
    --tools $TOOLS --out-dir logs/v2/L$L 2>&1 | tee -a logs/v2/L$L/ladder${K}_run.out \
    || break
done
```

All cells of one level land in one experiment dir (`logs/v2/L3`), which
`plot_ladder.py` plots as metrics vs codebase size.

### Step 4: every level (L0–L6)

```bash
set -o pipefail
OBF=/home/mczap/benchmark/obf_out
TOOLS="rg_index_tool zoekt_tool lsp_tool rag_tool"
for L in 0 1 2 3 4 5 6; do
  mkdir -p logs/v2/L$L
  for K in 1 2 3; do
    TARGET_REPO=$OBF/L$L/ladder$K uv run run_ladder.py --rung ladder_$K --prescoped \
      --tools $TOOLS --out-dir logs/v2/L$L 2>&1 | tee -a logs/v2/L$L/ladder${K}_run.out \
      || break 2
  done
done
```

L0 runs from `obf_out/L0/ladder<k>` (original names, only the rung's files)
rather than the full kernel, so every level sees the same file set. On the full
kernel `lsp_tool` would also parse headers outside the rung.

### Resuming after a crash

Re-run the same command with `--resume`: finished cells are skipped ("all
questions already done"), a partial cell runs only its missing questions.

```bash
TARGET_REPO=$OBF/L3/ladder2 uv run run_ladder.py --rung ladder_2 --prescoped \
  --tools $TOOLS --out-dir logs/v2/L3 --resume 2>&1 | tee -a logs/v2/L3/ladder2_run.out
```

### One tool, original kernel

```bash
TARGET_REPO=/home/mczap/benchmark/kernel/linux-7.2.9 \
  uv run run_ladder.py --rung ladder_1 --tools zoekt_tool --out-dir logs/v2/kernel
```

### Local smoke test on a tiny tree (no kernel needed)

Ten kernel files from a sparse clone are enough to check that every tool runs
end to end (line numbers differ from 7.2.9, so only the pipeline is tested):

```bash
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/torvalds/linux /tmp/linux_sparse
(cd /tmp/linux_sparse && git sparse-checkout set --no-cone /security/security.c /security/commoncap.c \
   /security/min_addr.c /security/inode.c /security/lsm_audit.c /security/device_cgroup.c \
   /include/linux/security.h /include/linux/lsm_hooks.h /include/linux/lsm_hook_defs.h /include/linux/capability.h)
mkdir -p /tmp/kernel_smoke && cp -r /tmp/linux_sparse/security /tmp/linux_sparse/include /tmp/kernel_smoke/
grep '"id": "q4"' data/linux-kernel-qa/linux-kernel-qa.jsonl > /tmp/q4.jsonl

TARGET_REPO=/tmp/kernel_smoke uv run run_ladder.py --rung ladder_1 --prescoped \
  --questions /tmp/q4.jsonl --tools rg_index_tool zoekt_tool lsp_tool \
  --out-dir logs/smoke 2>&1 | tee /tmp/smoke.out
```

### Watching progress

A rung only writes its `summary` record and updates `manifest.json` when it
finishes, so during a run check the per-question records directly:

```bash
# how many questions done in the current cell
grep -c '"type": "question"' logs/v2/L3/ladder_1__zoekt_tool.jsonl

# running accuracy from partial records
uv run python -c "import json; rs=[json.loads(l) for l in open('logs/v2/L3/ladder_1__zoekt_tool.jsonl',encoding='utf-8')]; qs=[r for r in rs if r.get('type')=='question']; print(sum(r.get('correct') is True for r in qs),'/',len(qs))"

# answer, read ranges and cited evidence per question
uv run python -c "
import json
for l in open('logs/v2/L3/ladder_1__zoekt_tool.jsonl'):
    r = json.loads(l)
    if r.get('type') == 'question':
        print(r['id'], r['answer'], r['correct'], r['tool_calls'], r['reads'], r['answerer']['evidence'])
"
```

### Caches

Indexes are cached in the working directory and keyed on the scope and on every
file's size and mtime, so a regenerated tree rebuilds them automatically:
`.rg_index_cache/`, `.zoekt_cache/`, `.qdrant_cache/` (RAG). Old entries are
never cleaned up; delete these directories to free disk space.

## Plotting

### `plot_ladder.py` — metrics vs codebase size

Draws every metric as a function of codebase size (the ladder rungs), one line
per tool: accuracy (overall + per category), tokens, reasoning tokens, cost,
latency, tool time, and tool-call count. Reads the experiment dir's cells +
`manifest.json`.

```bash
uv run plot_ladder.py logs/v2/L3            # a specific experiment dir
uv run plot_ladder.py logs                  # every experiment dir under logs/
uv run plot_ladder.py                        # newest experiment dir under logs/
```

Saves `ladder_comparison.png` inside the experiment directory. Run it after at
least one rung has finished (a cell with no `summary` record yet is skipped).

## Output format

Each cell is one JSONL file (one JSON object per line):

- `type:"meta"` — cache mode, questions path, model, and ladder metadata
  (`ladder`, `rung`, `rung_subsystems`, `rung_size`, `scoped_files`).
- `type:"question"` — one per question: both system prompts, every agent round's
  `{reasoning, tool_name, tool_args, full tool_output, usage, tool_error?,
  read_range?}`, whether the safety cap was hit, the answerer's context + output
  + `evidence`, per-call and total usage, latency, per-tool-call time, `reads`
  (the `[path, first, last]` line range each `read_file` call actually returned,
  in call order), and `id/expected/answer/correct`.
- `type:"summary"` — aggregated per-tool metrics, including per-category
  breakdowns (`local_fact` / `complex_reasoning` / `cross_subsystem`) and the
  `index_build` records (`status`, `build_time_s`, `index_size_items`,
  `index_size_bytes`, and `server_start_s` for Zoekt). Consumed by
  `plot_ladder.py`.

`reads` and `answerer.evidence` are what `data/linux-kernel-qa/score_evidence.py`
scores against the canonical evidence and gold context. On obfuscated levels
their paths are obfuscated; map them back with `obf_out/L<n>/manifest.json`.

List wrong answers in a cell:

```bash
uv run python -c "import json; [print(r['id']) for l in open('logs/v2/L3/ladder_1__zoekt_tool.jsonl',encoding='utf-8') for r in [json.loads(l)] if r.get('type')=='question' and r.get('correct') is False]"
```

### `show_question.py` — one question's full trace as Markdown

A cell's JSONL holds everything about a question on one long line, which is
hard to read. `show_question.py` turns one question's record into a Markdown
file for debugging a single answer, e.g. why a tool got a question wrong or
why it hit the round cap. The file contains:

- the question, the model, the cache mode and the round cap;
- per tool: answer vs expected, rounds used, total tokens and latency;
- both system prompts (agent and answerer);
- every agent round: token usage, the model's reasoning, the tool call with its
  arguments, and the full tool output;
- the answerer call: the context it was given and its raw output (the
  `{"answer", "evidence"}` JSON).

```bash
# usage: show_question.py QUESTION_ID JSONL [--tool TOOL] [-o OUT.md]
uv run show_question.py q4 logs/v2/L3/ladder_1__zoekt_tool.jsonl
# -> writes logs/v2/L3/ladder_1__zoekt_tool_q4.md next to the JSONL

uv run show_question.py q4 logs/v2/L3/ladder_1__lsp_tool.jsonl -o /tmp/q4_lsp.md
```

Each ladder cell holds one tool, so compare tools on the same question by
rendering it from each cell. `--tool` only matters for older run files that
mix several tools in one JSONL (`run_eval.py` / `run_sweep.py` output). Typical
use with the wrong-answer list above:

```bash
for q in $(uv run python -c "import json; [print(r['id']) for l in open('logs/v2/L3/ladder_1__zoekt_tool.jsonl') for r in [json.loads(l)] if r.get('type')=='question' and r.get('correct') is False]"); do
  uv run show_question.py $q logs/v2/L3/ladder_1__zoekt_tool.jsonl
done
```

## Package layout (`repoqa/`)

- `config.py` — backend, prompts, `TARGET_REPO`, `SOURCE_EXTENSIONS`,
  `CACHE_MODE`, `AGENT_MAX_ROUNDS`, `LLM_TIMEOUT_S`, output token caps, embedding
  model.
- `llm.py` — chat-completions client (agent call via raw OpenAI SDK to capture
  the reasoning field via `reasoning_content` / `<think>`, one tool call per
  turn; answerer via `ChatOpenAI` with thinking disabled). Retries on rate
  limits, 5xx and timeouts with exponential backoff.
- `usage.py` — token/cost accounting (`TokenUsage`: input/output/total/cached/
  cache_write/reasoning/uncached_input/cost_usd).
- `transcript.py` — JSONL transcript writer.
- `agent.py` — the open agent loop + answerer, emits one JSONL record per
  question with per-tool-call token and time metrics and the read ranges.
- `benchmark.py` — runs a question set, aggregates per-tool and per-category
  metrics.
- `ladder.py` — loads the ladder/subsystems, builds the file partition, resolves
  a rung to its exact file set, filters questions, and manages the process-wide
  tool scope (`activate_scope`/`clear_scope`/`in_scope`).
- `plotting.py` — `plot_ladder` (metrics vs codebase size).
- `ingest.py` — loads the run transcripts under `logs/` into one queryable list.
- `tools/` — plain LangChain tools (NOT MCP): `grep.py`, `rg_index.py`,
  `zoekt.py`, `lsp.py`, `rag.py`, `shell.py`, `read.py` (+ `common.py` helpers).

Top-level scripts: `run_ladder.py` (the runner), `make_config.py` + `kobf.py`
(obfuscated trees), `plot_ladder.py`, `make_obf_slide.py`,
`build_index_builds_yaml.py`, `show_question.py` (one question's trace as
Markdown), and the older `run_eval.py` / `run_sweep.py`.

## Config / environment variables

| var | default | meaning |
|-----|---------|---------|
| `LLM_API_KEY` | — | API key (falls back to `OPENROUTER_API_KEY` / `OPENAI_API_KEY`) |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | — | tool-calling model |
| `LLM_TIMEOUT_S` | `600` | per-request timeout (seconds) |
| `TARGET_REPO` | `.` | codebase the questions are about |
| `SOURCE_EXTENSIONS` | `.c,.h` | file extensions in scope |
| `CACHE_MODE` | `on` | `on`/`off` prompt caching |
| `AGENT_MAX_ROUNDS` | `40` | open-loop safety cap on tool-call rounds |
| `AGENT_MAX_TOKENS` | `4096` | cap on agent *output* tokens |
| `ANSWERER_MAX_TOKENS` | `2048` | cap on answerer *output* tokens |
| `ANSWERER_ENABLE_THINKING` | `0` | allow the answerer to emit `<think>` (off: avoids blank answers) |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | RAG embedding model |
| `EMBED_DEVICE` | `auto` | `auto` / `cpu` / `cuda[:N]` for the RAG embeddings |
| `EMBED_TRUST_REMOTE_CODE` | `0` | allow embedding models that ship custom code |
| `ZOEKT_BIN_DIR` | — | dir holding `zoekt-index`/`zoekt-webserver` (else `PATH`, then `~/go/bin`) |
| `ZOEKT_CTAGS` | `auto` | `auto`/`require`/`off`: universal-ctags at index time (needed for `sym:` queries) |
| `ZOEKT_FILE_LIMIT` / `ZOEKT_MAX_TRIGRAMS` | 64 MiB / 10M | raised from Zoekt's 2 MiB / 20000 so it indexes the same files ripgrep searches |
| `ZOEKT_MAX_DOCS` | `50` | max files returned per query |
| `KOBF_MANIFEST` | auto | kobf `manifest.json` used by `lsp_tool` to find the renamed include dirs (default: `TARGET_REPO/../manifest.json`) |

## Notes

- **Open loop**: the agent is never forced to call the tool; it signals "done" by
  returning no tool call. `AGENT_MAX_ROUNDS` is only a safety cap.
- **Scope containment**: out-of-scope file reads return `"read error: no such
  file"` — identical to a genuine miss — so a reduced rung behaves exactly like a
  smaller kernel.
- `lsp_tool` uses the `clangd` PyPI wheel (installed by `uv sync`); it falls back
  to a `clangd` on `PATH`. It writes a synthetic `compile_commands.json` with the
  kernel's main include roots (renamed ones on obfuscated levels), which is
  weaker than a real compile DB from a kernel build.
- RAG embeddings download on first use and cache keyed on repo contents (and
  the active rung scope, so each rung indexes only its own files). On a shared
  GPU box, set `EMBED_DEVICE=cpu` to avoid contending with vLLM.
- `shell_tool` is sandboxed: whitelisted read-only programs only, pipes `|` and
  chaining `&& || ;` and input `<` redirection are allowed, output redirection
  (`>`), command/variable substitution (`$(...)`, backticks, `$VAR`) are
  rejected, and every path argument is confined to `TARGET_REPO`. Under a ladder
  scope it runs inside a view containing only the rung's files.
- **Scope applies to every tool.** Under a rung, ripgrep/Zoekt/LSP/RAG/shell and
  `read_file` all see only the rung's `.c`/`.h` files; out-of-scope reads and
  misses are indistinguishable, so a reduced rung looks like a smaller kernel.
- **Scoring.** Accuracy is reported overall, per-class (`yes`/`no`) and as
  balanced accuracy. The question set is 50/50 `yes`/`no`, but the answerer
  defaults to `no` when unsure, so check per-class accuracy as well. Blank/invalid
  answers (no usable yes/no) are counted in a separate `invalid` bucket, never
  as a wrong `no`. A correct answer whose evidence recall is near 0 is probably
  a guess (see `data/linux-kernel-qa/README.md`).
- **vLLM cache/cost caveat.** `cached_tokens` and `cost` are 0 on a vanilla vLLM
  server; start it with `--enable-prompt-tokens-details` for cache metrics, and
  note it does not report dollar cost at all, so those panels and the
  `CACHE_MODE` on/off comparison are only meaningful on a backend that does.
- **Repeatability.** Even at temperature 0 a few answers can flip between
  identical re-runs; with n=100 the 95% CI is roughly ±7 points, so run each
  cell ≥3 times before claiming a trend across rungs.
