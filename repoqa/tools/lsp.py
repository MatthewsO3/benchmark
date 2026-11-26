"""Semantic search tool: symbol lookup via a real language server (clangd/LSP).

Drives **clangd** (the standard C/C++ language server) over an LSP stdio
connection using ``pylspclient``, and issues ``workspace/symbol`` queries — the
semantic, AST-aware analogue of grep. clangd is auto-detected on ``PATH``: if it
is absent the tool degrades to a clear ``"lsp unavailable: clangd not found"``
status so the rest of the benchmark still runs.

Compile database: a real ``compile_commands.json`` would come from an actual
kernel build, which we do not run here. Instead the tool writes a SYNTHETIC
compile DB to a temp dir (one entry per in-scope ``.c`` TU, with the kernel's
include roots and ``-D__KERNEL__``/``-std``) and points clangd at it with
``--compile-commands-dir``. That resolves the bulk of includes and makes
``workspace/symbol`` far more accurate than the empty default, but — lacking a
real build's per-file config ``-D`` macros — it is "clangd with a synthetic
compile DB", not ground truth. It is scope-aware: under a ladder rung only the
rung's TUs are listed.

Historical note: this tool previously used ``multilspy`` + jedi for a Python
target. multilspy has no C/clangd backend, so for the kernel (C) it was replaced
with a direct clangd client. Definition-snippet extraction was likewise rewritten
from Python indentation rules to C brace-matching.
"""
import os
import shutil
import logging
import threading
import subprocess

from langchain_core.tools import tool

from .. import config
from .common import uri_to_path

log = logging.getLogger("repoqa.tools.lsp")

#: Maximum number of symbol hits included in the output.
_MAX_HITS = 10
#: Maximum lines read for a single definition snippet.
_MAX_SNIPPET_LINES = 80
#: Seconds to wait for clangd to answer a request. Must comfortably exceed the
#: worst-case time for a ``workspace/symbol`` query to queue behind in-progress
#: background indexing on a large rung; otherwise a merely-slow (not failed)
#: query trips the timeout and is misreported as a lookup failure. At ~7k kernel
#: TUs the old 30 s was too small -- every query timed out. Overridable via env.
_LSP_TIMEOUT = float(os.getenv("LSP_QUERY_TIMEOUT_S", "120"))
#: Max candidate files opened (didOpen) to force-index a symbol on a miss.
_MAX_OPEN_CANDIDATES = 5
#: Seconds to wait for clangd to index freshly-opened files before retrying.
_INDEX_SETTLE_S = 2.0
#: clangd ``-j`` (indexer parallelism). Scales background indexing across cores
#: so a large rung settles in time instead of starving per-question queries.
#: Bounded to keep a shared box civil; overridable via env.
_CLANGD_JOBS = int(os.getenv("LSP_CLANGD_JOBS", str(min(16, (os.cpu_count() or 4)))))
#: Per-file settle budget (seconds) used to scale the warmup wait with the
#: number of files pre-indexed, plus a ceiling so a huge rung does not wait
#: unboundedly. A fixed 2 s is far too little for thousands of kernel TUs.
_PREINDEX_SETTLE_PER_FILE_S = 0.02
_PREINDEX_SETTLE_MAX_S = float(os.getenv("LSP_PREINDEX_SETTLE_MAX_S", "600"))
#: Hard ceiling (seconds) on the warmup readiness probe. The probe polls a known
#: in-tree symbol until clangd resolves it quickly (index settled), rather than
#: blindly sleeping; this caps how long we wait if the probe never goes green.
_PREINDEX_PROBE_MAX_S = float(os.getenv("LSP_PREINDEX_PROBE_MAX_S", "600"))
#: Seconds a probe query must return within to count as "index settled".
_PREINDEX_PROBE_OK_S = float(os.getenv("LSP_PREINDEX_PROBE_OK_S", "3"))
#: Upper bound on how many files the warmup will keep OPEN (didOpen) at once.
#: Opening every TU of a huge rung (e.g. ~7k kernel files) is pathological: it
#: leaves thousands of documents open and serializes every later
#: ``workspace/symbol`` behind their re-parse queue, so queries time out even
#: after minutes of indexing. Above this cap we SKIP the mass pre-open entirely
#: and let the per-query candidate-file path (``_candidate_files`` + didOpen of
#: the ~5 files that mention the symbol) resolve each lookup on demand -- proven
#: fast (<=2 s cold) and AST-accurate at 7k files. At or below the cap we keep
#: pre-opening (+ readiness probe) so small rungs still get a uniformly settled
#: index across questions. Overridable via env.
_PREINDEX_MAX_OPEN = int(os.getenv("LSP_PREINDEX_MAX_OPEN", "2000"))


def _find_clangd():
    """Locate a clangd executable, preferring PATH then the active venv.

    The ``clangd`` PyPI wheel installs the binary into the environment's
    ``bin``/``Scripts`` dir, which is on PATH under ``uv run`` but not always
    otherwise. Check PATH first, then the running interpreter's bin dir so the
    tool works even when the venv is not activated.

    :return: Absolute path to clangd, or ``None`` if not found.
    """
    found = shutil.which("clangd")
    if found:
        return found
    import sys
    bindir = os.path.dirname(sys.executable)
    for name in ("clangd", "clangd.exe"):
        candidate = os.path.join(bindir, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _bracket_delta(line: str) -> int:
    """Return the net change in brace depth contributed by ``line``.

    Counts ``{`` as +1 and ``}`` as -1. A lightweight scan (it does not strip
    strings/comments); adequate for locating a definition's body in practice.

    :param line: The source line to scan.
    :return: ``line.count('{') - line.count('}')``.
    """
    return line.count("{") - line.count("}")


def _definition_snippet(abs_path: str, line: int, *, max_lines: int = _MAX_SNIPPET_LINES) -> str:
    """Return the full C definition starting at ``line`` (0-indexed).

    Handles the common C shapes:

    * **Braced definitions** (functions, ``struct``/``union``/``enum`` bodies):
      the signature (which may span several lines up to the first ``{``) plus
      the body, ending when brace depth returns to zero.
    * **One-line declarations / prototypes / macros / typedefs**: the statement
      is returned up to its terminating ``;`` (or a trailing ``\\`` continuation
      for multi-line ``#define`` macros).

    Capped at ``max_lines``. Returning the whole body (not just the signature)
    is what lets the answerer confirm behaviour questions like "does X do Y?".

    :param abs_path: Absolute path to the source file.
    :param line: Zero-based line index where the definition starts.
    :param max_lines: Maximum number of lines to return.
    :return: The definition's source text, or ``""`` on error.
    """
    try:
        with open(abs_path, encoding="utf-8", errors="ignore") as handle:
            lines = handle.readlines()
    except OSError:
        return ""
    total = len(lines)
    if not (0 <= line < total):
        return ""

    start = line
    end = line + 1

    # Phase 1: find the first '{' at or after the start line (the body opener),
    # unless the statement terminates first with ';' (a prototype/declaration)
    # or is a line-continued macro.
    brace_seen = False
    scan = line
    while scan < total and (scan - start) < max_lines:
        text = lines[scan]
        if "{" in text:
            brace_seen = True
            break
        stripped = text.rstrip()
        # A macro that continues onto the next line ends with a backslash.
        if stripped.endswith("\\"):
            scan += 1
            continue
        if ";" in text:
            # Prototype / declaration / typedef / one-line statement.
            return "".join(lines[start:scan + 1]).rstrip()
        scan += 1

    if not brace_seen:
        # No brace and no clear terminator within the window: return what we saw.
        return "".join(lines[start:min(scan + 1, total)]).rstrip()

    # Phase 2: consume the braced body until depth returns to zero.
    depth = 0
    end = scan
    while end < total and (end - start) < max_lines:
        depth += _bracket_delta(lines[end])
        end += 1
        if depth <= 0:
            break
    return "".join(lines[start:end]).rstrip()


def _kernel_include_flags(repo: str) -> list:
    """Return the kernel's canonical include/define flags (shared helper).

    The base compile flags used both for clangd's ``fallbackFlags`` and for each
    entry of the synthetic ``compile_commands.json``: the kernel's main include
    roots, the C standard, and ``-D__KERNEL__``. Only directories that actually
    exist in this checkout are added as ``-I``.

    :param repo: Absolute path to the kernel checkout root.
    :return: A list of ``-std``/``-D``/``-I`` flags.
    """
    candidate_includes = [
        "include",
        "include/uapi",
        "arch/x86/include",
        "arch/x86/include/uapi",
        "arch/x86/include/generated",
        "arch/x86/include/generated/uapi",
        "include/generated",
    ]
    flags = ["-std=gnu11", "-D__KERNEL__", "-nostdinc"]
    for rel in candidate_includes:
        path = os.path.join(repo, rel)
        if os.path.isdir(path):
            flags.append(f"-I{path}")
    return flags


def _kernel_fallback_flags(repo: str) -> list:
    """Return clangd fallback compile flags giving the kernel's include roots.

    Used only when no ``compile_commands.json`` is in effect (e.g. clangd is
    parsing a file not covered by the synthetic DB). See
    :func:`_kernel_include_flags`.

    :param repo: Absolute path to the kernel checkout root.
    :return: A list of ``-I``/``-D``/``-std`` flags.
    """
    return _kernel_include_flags(repo)


def write_compile_commands(repo: str, source_files, *, build_dir: str) -> str:
    """Write a SYNTHETIC ``compile_commands.json`` for ``source_files``.

    A real compile database comes from an actual kernel build (``make
    compile_commands.json`` / ``bear``), which we neither have nor want to run
    here (it would take an hour and write gigabytes into the read-only tree,
    churning every tool's cache fingerprint). Instead we synthesize one entry
    per in-scope translation unit (``.c`` file) with a plausible command line
    built from :func:`_kernel_include_flags`. This is strictly better than
    clangd's ``fallbackFlags`` alone: clangd then treats each file as having a
    real compile command (resolving the bulk of ``#include``s and giving
    ``workspace/symbol`` far more to index), while headers inherit flags from
    the TU that includes them.

    Caveat recorded for honesty: without a real build these entries lack the
    per-file ``-D`` config macros, so some ``#ifdef`` regions clangd sees will
    not match a compiled kernel. The numbers this produces are "clangd with a
    synthetic compile DB", not ground truth.

    The file is written to ``build_dir`` (a temp dir), NOT into the repo, so the
    kernel tree stays untouched and no cache fingerprint changes. clangd is
    pointed at it via ``--compile-commands-dir``.

    :param repo: Absolute path to the kernel checkout root.
    :param source_files: Iterable of absolute source paths (``.c``/``.h``); only
        ``.c`` translation units get an entry.
    :param build_dir: Directory to write ``compile_commands.json`` into.
    :return: Path to the written ``compile_commands.json``.
    """
    import json as _json

    flags = _kernel_include_flags(repo)
    entries = []
    for path in source_files:
        # Only C translation units belong in a compile DB; headers are covered
        # transitively by the TUs that include them.
        if not path.endswith(".c"):
            continue
        arguments = ["cc", *flags, "-c", path]
        entries.append({"directory": repo, "file": path, "arguments": arguments})
    os.makedirs(build_dir, exist_ok=True)
    out_path = os.path.join(build_dir, "compile_commands.json")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        _json.dump(entries, handle)
    os.replace(tmp_path, out_path)
    log.info("LSP: wrote synthetic compile_commands.json (%d TUs) at %s",
             len(entries), out_path)
    return out_path


class LspServer:
    """Lazy singleton wrapping a clangd language server over the target repo."""

    def __init__(self):
        self._client = None
        self._process = None
        self._unavailable = None  # cached reason string once known unavailable
        self._opened = set()      # file URIs already sent via didOpen
        self._compile_db_dir = None  # temp dir holding the synthetic compile DB

    def ensure_started(self) -> None:
        """Start clangd and initialize the LSP session if not already running.

        The heavy subprocess start-up happens here (lazily) so a non-LSP run
        never pays for it.

        :raises RuntimeError: If clangd is not installed or fails to start.
        """
        if self._client is not None:
            return
        if self._unavailable:
            raise RuntimeError(self._unavailable)

        clangd_path = _find_clangd()
        if not clangd_path:
            self._unavailable = ("clangd not found (install it with "
                                 "`uv pip install clangd`, or put it on PATH)")
            raise RuntimeError(self._unavailable)

        import subprocess
        import tempfile
        from pylspclient import LspClient, LspEndpoint, JsonRpcEndpoint
        from ..ladder import active_scope, scope_file_list
        from .common import walk_repo
        repo = os.path.abspath(config.TARGET_REPO)

        # Build a SYNTHETIC compile_commands.json (no kernel build needed) in a
        # temp dir and point clangd at it with --compile-commands-dir. This is
        # scope-aware: under a ladder rung only the rung's TUs get entries, so
        # LSP sees the same file set as the other tools. Generated BEFORE clangd
        # starts because clangd reads the DB at initialization.
        if active_scope() is not None:
            source_files = scope_file_list()
        else:
            source_files = list(walk_repo(repo))
        self._compile_db_dir = tempfile.mkdtemp(prefix="repoqa_clangd_db_")
        write_compile_commands(repo, source_files, build_dir=self._compile_db_dir)

        log.info("LSP: starting clangd for %s ...", repo)
        # --background-index lets clangd build its index so workspace/symbol has
        # data to search; -j bounds parallelism (scaled to the box so a large
        # rung settles before queries start rather than starving them);
        # --compile-commands-dir points it at our synthetic compile DB.
        self._process = subprocess.Popen(
            [clangd_path, "--background-index", f"-j={_CLANGD_JOBS}", "--log=error",
             f"--compile-commands-dir={self._compile_db_dir}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        rpc = JsonRpcEndpoint(self._process.stdin, self._process.stdout)
        endpoint = LspEndpoint(rpc, timeout=_LSP_TIMEOUT)
        self._client = LspClient(endpoint)

        root_uri = f"file://{repo}"
        # The synthetic compile_commands.json gives clangd a real per-TU command
        # (include paths + -D__KERNEL__ + -std), hugely improving symbol
        # resolution over the empty default. fallbackFlags still covers any file
        # clangd parses that is not in the DB (e.g. a header opened directly).
        self._client.initialize(
            processId=os.getpid(),
            rootPath=repo,
            rootUri=root_uri,
            initializationOptions={"fallbackFlags": _kernel_fallback_flags(repo)},
            capabilities={"workspace": {"symbol": {"dynamicRegistration": True}}},
            trace="off",
            workspaceFolders=[{"uri": root_uri, "name": "repo"}],
        )
        self._client.initialized()
        log.info("LSP: clangd ready")

    def preindex_scope(self) -> int:
        """Force-index EVERY in-scope source file at warmup (``didOpen`` each).

        Fairness invariant: clangd's ``--background-index`` warms lazily, so
        without this the index grows *during* the run — a symbol lookup that
        misses early (and must fall back to the slow candidate ``didOpen``
        retry) may hit cleanly later, once background indexing or an earlier
        question's fallback has parsed its file. That makes a question's result
        and latency depend on run order and biases the LSP condition
        optimistically versus the stateless grep/ripgrep tools.

        Opening every in-scope file up front removes that: when the first
        question runs, the whole rung is already parsed and in the index, so
        every question faces the SAME index state and the same chance of a
        first-try hit — the semantic analogue of ripgrep's "build the file
        index once at warmup, then every query sees it".

        Scope-aware: when a ladder rung is active this opens exactly the rung's
        files (never the whole tree), so each rung pre-indexes only its own
        scope. Idempotent per file (``_did_open`` skips already-open URIs), so
        the per-question fallback adds nothing new afterwards.

        :return: The number of files opened (``didOpen`` sent).
        """
        self.ensure_started()
        from ..ladder import active_scope, scope_file_list
        from .common import walk_repo
        if active_scope() is not None:
            files = scope_file_list()
        else:
            files = list(walk_repo(os.path.abspath(config.TARGET_REPO)))
        # Guard against the pathological large-rung case: keeping thousands of
        # documents open jams every later workspace/symbol behind their parse
        # queue (observed: all queries time out at ~7k files even after 10 min
        # of indexing). Above _PREINDEX_MAX_OPEN we skip the mass pre-open and
        # rely on the per-query candidate-file path, which force-opens only the
        # handful of files that mention each symbol and resolves in <=2 s cold.
        if len(files) > _PREINDEX_MAX_OPEN:
            log.info("LSP: scope has %d file(s) (> cap %d): skipping warmup "
                     "mass pre-open; per-query candidate indexing will resolve "
                     "lookups on demand.", len(files), _PREINDEX_MAX_OPEN)
            return 0
        log.info("LSP: pre-indexing %d in-scope file(s) at warmup ...", len(files))
        opened = 0
        for path in files:
            if self._did_open(path):
                opened += 1
        # Wait until clangd's index is actually usable before queries start, so
        # the first question sees a settled index like every later one. clangd
        # exposes no reliable "index done" LSP signal, so we POLL: repeatedly
        # issue a cheap workspace/symbol for a symbol we know is in-tree and
        # measure how fast it answers. While background indexing saturates the
        # CPU, the query queues and is slow (or empty); once indexing drains, it
        # returns quickly. We treat "resolves within _PREINDEX_PROBE_OK_S" as
        # settled. This adapts to the rung's real size instead of a blind sleep
        # that was far too short at ~7k TUs (every query then timed out). A hard
        # ceiling (_PREINDEX_PROBE_MAX_S) bounds the wait if the probe never goes
        # green; a proportional sleep is the fallback when no probe symbol is
        # available.
        if opened:
            import time
            probe = self._pick_probe_symbol(files)
            if probe is not None:
                deadline = time.time() + _PREINDEX_PROBE_MAX_S
                log.info("LSP: probing index readiness with symbol %r "
                         "(ceiling %.0fs) ...", probe, _PREINDEX_PROBE_MAX_S)
                ready = False
                while time.time() < deadline:
                    t0 = time.time()
                    try:
                        hits = self._workspace_symbol(probe) or []
                    except Exception:  # noqa: BLE001  (timeout/transient while indexing)
                        hits = []
                    elapsed = time.time() - t0
                    if hits and elapsed <= _PREINDEX_PROBE_OK_S:
                        log.info("LSP: index ready (probe %r resolved in %.2fs)",
                                 probe, elapsed)
                        ready = True
                        break
                    time.sleep(2.0)
                if not ready:
                    log.warning("LSP: readiness probe did not go green within "
                                "%.0fs; proceeding anyway (queries may be slow)",
                                _PREINDEX_PROBE_MAX_S)
            else:
                # No usable probe symbol: fall back to a size-proportional sleep.
                settle = min(_PREINDEX_SETTLE_MAX_S,
                             max(_INDEX_SETTLE_S, opened * _PREINDEX_SETTLE_PER_FILE_S))
                log.info("LSP: no probe symbol; waiting %.0fs for clangd to "
                         "settle after opening %d file(s)", settle, opened)
                time.sleep(settle)
        log.info("LSP: pre-index complete (%d file(s) opened)", opened)
        return opened

    @staticmethod
    def _pick_probe_symbol(files) -> "str | None":
        """Pick a symbol known to exist in the opened tree, for the readiness
        probe. Scans a few opened ``.c`` files for a top-level C function/struct
        definition and returns its name. Returns ``None`` if nothing suitable is
        found (caller then falls back to a timed sleep).

        :param files: Iterable of in-scope absolute file paths (as opened).
        :return: A symbol name present in the tree, or ``None``.
        """
        import re
        # A plain top-level definition: `<type...> name(` or `struct name {`.
        func_re = re.compile(r"^[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w{3,})\s*\(")
        struct_re = re.compile(r"^(?:struct|union|enum)\s+([A-Za-z_]\w{3,})\s*\{")
        checked = 0
        for path in files:
            if not path.endswith(".c"):
                continue
            checked += 1
            if checked > 50:  # bound the scan; don't read the whole tree
                break
            try:
                with open(path, encoding="utf-8", errors="ignore") as handle:
                    for line in handle:
                        if line[:1] in (" ", "\t", "#", "/", "*", "}", ")"):
                            continue
                        m = struct_re.match(line) or func_re.match(line)
                        if m:
                            name = m.group(1)
                            if name not in ("if", "for", "while", "switch",
                                            "return", "sizeof"):
                                return name
            except OSError:
                continue
        return None

    def _workspace_symbol(self, symbol: str):
        """Issue a raw ``workspace/symbol`` request (not wrapped by pylspclient).

        :param symbol: The symbol name to search for.
        :return: The raw list of SymbolInformation dicts (possibly empty/None).
        """
        return self._client.lsp_endpoint.call_method("workspace/symbol", query=symbol)

    def _query_or_raise(self, symbol: str) -> list:
        """Run :meth:`_workspace_symbol` and normalize the result to a list.

        Lets ``TimeoutError`` (raised by pylspclient when a request exceeds
        ``_LSP_TIMEOUT``) propagate so the caller can distinguish a genuine
        empty result (``[]``) from a clangd stall, instead of both collapsing
        to "symbol not found".

        :param symbol: The symbol name to search for.
        :return: List of hits (possibly empty).
        :raises TimeoutError: If clangd does not answer within the timeout.
        """
        return self._workspace_symbol(symbol) or []

    def _did_open(self, path: str) -> bool:
        """Send ``textDocument/didOpen`` for ``path`` so clangd indexes it now.

        clangd's ``--background-index`` warms lazily, so a fresh
        ``workspace/symbol`` query can miss a symbol whose file has not been
        parsed yet. Opening the file forces an immediate parse+index, which is
        what makes the subsequent lookup deterministic. Already-opened files are
        skipped.

        :param path: Absolute path to a source file to open.
        :return: ``True`` if a didOpen was sent (or already open), ``False`` on
            read error.
        """
        uri = f"file://{path}"
        if uri in self._opened:
            return True
        try:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                text = handle.read()
        except OSError:
            return False
        try:
            self._client.didOpen({
                "uri": uri,
                "languageId": config.SOURCE_LANGUAGE or "c",
                "version": 1,
                "text": text,
            })
        except Exception as exc:  # noqa: BLE001
            log.warning("LSP: didOpen failed for %s (%s)", path, exc)
            return False
        self._opened.add(uri)
        return True

    def _candidate_files(self, symbol: str) -> list:
        """Find source files likely to define ``symbol`` (a quick lexical scan).

        Used only to force-index on a ``workspace/symbol`` miss: a tiny ripgrep
        (or Python fallback) for the bare symbol name, scoped to in-scope C
        sources, yields the files to ``didOpen`` so clangd parses them and the
        retry query can resolve the symbol semantically.

        :param symbol: The symbol name to locate candidate files for.
        :return: Up to :data:`_MAX_OPEN_CANDIDATES` absolute file paths.
        """
        repo = os.path.abspath(config.TARGET_REPO)
        from ..ladder import in_scope
        command = ["rg", "-l", "-w", "--no-messages"]
        for glob in config.SOURCE_GLOBS:
            command += ["-g", glob]
        command += ["-e", symbol, repo]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=60,
                encoding="utf-8", errors="replace",
            )
            if completed.returncode in (0, 1):
                # Containment: never open a file outside the active rung scope,
                # or the fallback could pull in (and reveal) out-of-scope code.
                paths = [p for p in completed.stdout.splitlines()
                         if p.strip() and in_scope(p)]
                return paths[:_MAX_OPEN_CANDIDATES]
        except (FileNotFoundError, OSError):
            pass
        # Fallback: Python scan (rg missing). Bounded to the first few matches.
        from .common import walk_repo
        import re
        rx = re.compile(rf"\b{re.escape(symbol)}\b")
        hits = []
        for path in walk_repo(repo):
            if not in_scope(path):
                continue
            try:
                with open(path, encoding="utf-8", errors="ignore") as handle:
                    if rx.search(handle.read()):
                        hits.append(path)
                        if len(hits) >= _MAX_OPEN_CANDIDATES:
                            break
            except OSError:
                continue
        return hits

    def lookup(self, symbol: str) -> str:
        """Look up ``symbol`` and return each definition's location and source.

        :param symbol: The function/struct/macro/variable name to resolve.
        :return: Formatted ``[path:line] name`` + definition snippet blocks, or
            a short status string (``"symbol not found"``, ``"lsp ..."``).
        """
        try:
            self.ensure_started()
        except Exception as exc:  # noqa: BLE001
            log.warning("LSP: server start failed (%s)", exc)
            return f"lsp unavailable: {exc}"

        try:
            hits = self._query_or_raise(symbol)
        except TimeoutError:
            log.warning("LSP: workspace/symbol for %r timed out after %.0fs "
                        "(clangd likely still indexing)", symbol, _LSP_TIMEOUT)
            return "lsp query timeout"
        except Exception as exc:  # noqa: BLE001
            log.warning("LSP: workspace/symbol for %r errored: %s", symbol, exc)
            return f"lsp query error: {exc}"

        if not hits:
            # Background index may not have reached this symbol's file yet.
            # Force-index the files that lexically mention it (didOpen), let
            # clangd settle briefly, then retry the semantic query. This keeps
            # the result AST-accurate while making the first lookup reliable on
            # a freshly-started server over a large tree like the kernel.
            candidates = self._candidate_files(symbol)
            opened = 0
            for path in candidates:
                if self._did_open(path):
                    opened += 1
            if opened:
                import time
                time.sleep(_INDEX_SETTLE_S)
                try:
                    hits = self._query_or_raise(symbol)
                except TimeoutError:
                    log.warning("LSP: retry workspace/symbol for %r timed out "
                                "after %.0fs", symbol, _LSP_TIMEOUT)
                    return "lsp query timeout"
                except Exception as exc:  # noqa: BLE001
                    log.warning("LSP: retry workspace/symbol for %r errored: %s",
                                symbol, exc)
                    return f"lsp query error: {exc}"

        if not hits:
            return "symbol not found"

        from ..ladder import active_scope, in_scope
        scoped = active_scope() is not None
        blocks = []
        for hit in hits:
            if len(blocks) >= _MAX_HITS:
                break
            name = _get(hit, "name", symbol)
            location = _get(hit, "location", {}) or {}
            path = uri_to_path(_get(location, "uri", ""))
            # Scope containment: clangd's index can return symbols defined in
            # headers/files OUTSIDE the active rung (it indexes whatever it has
            # parsed). Printing their source — or a path the model then can't
            # read_file — would reveal that a larger tree exists. Drop any hit
            # whose file is not in scope so the LSP tool respects the same
            # ladder as grep/rg/read_file. Filtering before the _MAX_HITS cap
            # means out-of-scope hits never crowd out valid in-scope ones.
            if scoped and not in_scope(path):
                continue
            start = _get(_get(location, "range", {}) or {}, "start", {}) or {}
            line = _get(start, "line", 0) or 0
            snippet = _definition_snippet(path, line)
            rel = _rel_to_repo(path)
            blocks.append(f"[{rel}:{line + 1}] {name}\n{snippet}")
        if not blocks:
            # Every hit was out of scope (or none) -> indistinguishable from a
            # real miss, so a reduced rung looks like a smaller kernel.
            return "symbol not found"
        return "\n---\n".join(blocks)

    def close(self) -> None:
        """Shut down clangd cleanly, releasing its subprocess.

        Without an explicit shutdown the clangd child keeps its stdio open and
        the interpreter can block at exit. We skip the LSP ``shutdown``/``exit``
        handshake (it can itself hang waiting on a reply) and just close our
        pipes and terminate the child, which is reliable. Safe to call more than
        once; registered at interpreter exit.
        """
        client, self._client = self._client, None
        process, self._process = self._process, None
        self._opened.clear()
        if process is not None:
            # Close our ends of the pipes so clangd sees EOF on stdin and we do
            # not block on its stdout, then terminate/kill the child.
            for stream in (process.stdin, process.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    process.kill()
                except Exception:  # noqa: BLE001
                    pass
        # Remove the temp synthetic-compile-DB dir (it lives outside the repo).
        db_dir, self._compile_db_dir = self._compile_db_dir, None
        if db_dir:
            import shutil
            shutil.rmtree(db_dir, ignore_errors=True)


def _rel_to_repo(path: str) -> str:
    """Return ``path`` relative to the target repo root when possible.

    Keeps LSP output paths short and consistent with ``read_file`` (which prints
    and accepts repo-relative paths), instead of leaking the absolute checkout
    location in every ``[path:line]`` header.

    :param path: An absolute (or already-relative) file path.
    :return: The repo-relative path, or the input unchanged if it is outside.
    """
    if not path:
        return path
    repo = os.path.abspath(config.TARGET_REPO)
    try:
        if os.path.isabs(path) and (path == repo or path.startswith(repo + os.sep)):
            return os.path.relpath(path, repo)
    except ValueError:
        pass
    return path


def _get(obj, key, default=None):
    """Read ``key`` from a dict or an attribute from a pydantic/obj result.

    pylspclient may return either plain dicts or typed objects depending on the
    method path, so normalize both.

    :param obj: Dict or object to read from.
    :param key: Key / attribute name.
    :param default: Value if missing.
    :return: The value or ``default``.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


#: Shared language-server instance used by the tool and warmup.
lsp_server = LspServer()

# Shut clangd down cleanly at interpreter exit (prevents a hang waiting on the
# child process's stdin, mirroring the RAG index's atexit close).
import atexit  # noqa: E402

atexit.register(lsp_server.close)


@tool
def lsp_tool(symbol: str) -> str:
    """Look up a SYMBOL (function/struct/macro/variable) in the repo using a real
    Language Server (clangd via LSP). Returns each definition's location and source
    snippet. Unlike grep, this is AST/semantic-aware, not text matching."""
    return lsp_server.lookup(symbol)
