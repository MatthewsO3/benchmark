"""The four retrieval tools under benchmark, plus a small registry.

Each benchmarked *condition* is a primary search tool. The three search tools
(grep/LSP/RAG) are additionally offered a shared :func:`read_file` tool so the
model can open the files their results point to; ``shell_tool`` is not, because
it can already read files via its own commands (``cat``/``head``/``tail``).

Exposes :data:`ALL_TOOLS`, :data:`TOOL_NAMES`, :func:`get_tool`,
:func:`get_secondary_tools` and :func:`warmup`.
"""
import logging

from .. import config
from .grep import grep_tool
from .rg_index import rg_index_tool, rg_index
from .zoekt import zoekt_tool, zoekt_index
from .lsp import lsp_tool, lsp_server
from .rag import rag_tool, rag_index
from .shell import shell_tool
from .read import read_file

log = logging.getLogger("repoqa.tools")

#: All benchmarked (primary) tools, in display order. Two lexical conditions:
#: ``grep_tool`` (online GNU grep, live scan) and ``rg_index_tool`` (ripgrep over
#: a prebuilt file index); ``zoekt_tool`` (trigram content index); plus semantic
#: LSP, semantic RAG, and the shell. ``grep_tool`` stays registered but is not
#: part of the planned runs any more (Zoekt replaces it).
ALL_TOOLS = [grep_tool, rg_index_tool, zoekt_tool, lsp_tool, rag_tool, shell_tool]
#: Names of all benchmarked (primary) tools.
TOOL_NAMES = [t.name for t in ALL_TOOLS]

#: Shared read tool offered alongside the search tools (not itself benchmarked).
SHARED_READ_TOOL = read_file

#: Which primary tools additionally get the shared read tool. ``shell_tool`` is
#: excluded: it can already read files natively, so adding read_file would
#: double-count the same capability and blur its metrics.
_TOOLS_WITH_READ = {"grep_tool", "rg_index_tool", "zoekt_tool", "lsp_tool", "rag_tool"}

_BY_NAME = {t.name: t for t in ALL_TOOLS}


def get_tool(name: str):
    """Return the registered primary tool with the given name.

    :param name: Tool name (e.g. ``"grep_tool"``).
    :return: The langchain tool object.
    :raises ValueError: If no tool with that name is registered.
    """
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError(f"unknown tool: {name}. available: {TOOL_NAMES}") from None


def get_secondary_tools(name) -> list:
    """Return the extra tools offered alongside the primary tool(s) ``name``.

    For grep/LSP/RAG this is the shared :func:`read_file`; for ``shell_tool``
    it is empty. ``name`` may be a single tool name or a list of primary tool
    names (a pair/combo condition): the shared read tool is offered iff ANY
    primary in the set uses it, returned once (deduplicated).

    :param name: A primary tool name, or a list of them.
    :return: List of additional langchain tool objects (possibly empty).
    """
    names = [name] if isinstance(name, str) else list(name)
    return [SHARED_READ_TOOL] if any(n in _TOOLS_WITH_READ for n in names) else []


def warmup(name: str) -> dict:
    """Prime a tool's heavy one-time cost before latency is measured, and
    MEASURE it so the index-build cost lands in the transcript (no more scraping
    .out logs).

    Builds the RAG index / loads the embedding model, builds the ripgrep file
    index, or starts the LSP server, so the first question's timing reflects
    steady-state cost. Online ``grep``/``shell`` have no index (build time 0).

    :param name: Tool name to warm up.
    :return: An index-build record:
        ``{"tool", "status", "build_time_s", "index_size_items", "unit",
           "index_size_bytes"}``. ``status`` is one of ``built`` (freshly
        constructed), ``reused`` (served from an existing on-disk cache),
        ``online`` (no index), ``no_marker`` (pre-indexed but size not
        reported), or ``error``. A null field means "not measurable", never 0.
    """
    import time as _time

    rec = {"tool": name, "status": None, "build_time_s": None,
           "index_size_items": None, "unit": None, "index_size_bytes": None}

    if name in ("grep_tool", "shell_tool"):
        rec.update(status="online", build_time_s=0.0)
        return rec

    start = _time.perf_counter()
    import os as _os
    if name == "rag_tool":
        rag_index.reset()
        # Reuse is a cache hit iff the completion marker is already present.
        try:
            fp = rag_index._fingerprint(config.TARGET_REPO)
            cached = _os.path.exists(_os.path.join(".qdrant_cache", f"repo_{fp}.complete"))
        except Exception:  # noqa: BLE001
            cached = False
        rag_index.build()
        rec["build_time_s"] = round(_time.perf_counter() - start, 3)
        rec["unit"] = "chunks"
        try:
            rec["index_size_items"] = rag_index._client.count(rag_index._collection).count
        except Exception:  # noqa: BLE001
            rec["index_size_items"] = None
        rec["status"] = "reused" if cached else "built"
    elif name == "rg_index_tool":
        rg_index.reset()
        # A cache hit vs. a fresh build is distinguished by whether the
        # fingerprinted list file already exists before build().
        try:
            fp = rg_index._fingerprint(config.TARGET_REPO)
            cached = _os.path.exists(_os.path.join(".rg_index_cache", f"files_{fp}.lst"))
        except Exception:  # noqa: BLE001
            cached = False
        rg_index.build()
        rec["build_time_s"] = round(_time.perf_counter() - start, 3)
        rec["unit"] = "files"
        rec["index_size_items"] = getattr(rg_index, "_count", None) or None
        lst = getattr(rg_index, "_list_path", None)
        if lst and _os.path.exists(lst):
            rec["index_size_bytes"] = _os.path.getsize(lst)
        rec["status"] = "reused" if cached else "built"
    elif name == "zoekt_tool":
        zoekt_index.reset()
        try:
            cached = zoekt_index.is_built(zoekt_index.index_dir(config.TARGET_REPO))
        except Exception:  # noqa: BLE001
            cached = False
        try:
            zoekt_index.build()
            rec["build_time_s"] = round(_time.perf_counter() - start, 3)
            rec["unit"] = "files"
            rec["index_size_items"] = zoekt_index._count or None
            rec["index_size_bytes"] = zoekt_index._bytes or None
            rec["status"] = "reused" if cached else "built"
            # Webserver start + shard loading is timed separately so
            # build_time_s stays comparable with the other indexed tools.
            server_start = _time.perf_counter()
            zoekt_index.ensure_server()
            rec["server_start_s"] = round(_time.perf_counter() - server_start, 3)
        except Exception as exc:  # noqa: BLE001
            log.warning("zoekt warmup failed (%s)", exc)
            rec.update(status="error", build_time_s=round(_time.perf_counter() - start, 3))
    elif name == "lsp_tool":
        try:
            lsp_server.ensure_started()
            # Fairness: force-index every in-scope file now so each question
            # faces the same (fully warm) clangd index, not one that grows with
            # run order. Mirrors rg_index building its full file list at warmup.
            # preindex_scope() returns the number of files didOpen'd.
            n_opened = lsp_server.preindex_scope()
            rec["build_time_s"] = round(_time.perf_counter() - start, 3)
            rec["unit"] = "files"
            rec["index_size_items"] = n_opened
            rec["status"] = "built"
        except Exception as exc:  # noqa: BLE001
            log.warning("LSP warmup failed (%s)", exc)
            rec.update(status="error", build_time_s=round(_time.perf_counter() - start, 3))
    else:
        rec["status"] = "online"
        rec["build_time_s"] = 0.0
    return rec


def warmup_condition(names) -> list:
    """Warm up every primary tool in a condition and return their build records.

    A condition may be a single tool or a pair/combo (e.g. grep + lsp). Each
    primary that owns an index (rg_index, rag, lsp) is built/primed and measured
    separately, so the transcript records one index-build entry per primary.

    :param names: A primary tool name, or a list of them.
    :return: List of index-build records (one per primary), in order.
    """
    names = [names] if isinstance(names, str) else list(names)
    return [warmup(n) for n in names]
