"""Shared helpers for the repo-scanning tools (grep, LSP, RAG)."""
import os
from typing import Iterator
from urllib.parse import urlparse, unquote
from urllib.request import url2pathname

from .. import config

#: Directory *names* skipped when scanning the target repo (VCS metadata,
#: caches, vendored code, build artefacts) so results stay focused on
#: first-party source. These are matched against single path components by
#: :func:`walk_repo` (and grep's ``--exclude-dir``), so every entry must be a
#: bare directory name, NOT a path: a multi-component entry like
#: ``include/generated`` could never match a component and was silently inert.
#: Entries are also deliberately conservative so a legitimately-named source
#: directory inside the target (e.g. the kernel's ``drivers/net/ipa/data``) is
#: never pruned — hence no broad ``data`` entry here.
EXCLUDE_DIRS = {
    # VCS / editors / generic caches
    ".git", ".svn", ".hg", ".idea", ".vscode", ".cache",
    # python / js tooling
    ".venv", "venv", "env", "__pycache__", "node_modules",
    ".mypy_cache", ".ruff_cache", ".pytest_cache", "dist", "build",
    "site-packages",
    # kernel / C build output (harmless if absent). These are matched as the
    # LAST path component only; the kernel's generated headers live under
    # components literally named ``generated``/``config``, which we prune by
    # name here (so e.g. ``include/generated`` and ``arch/*/include/generated``
    # are both skipped) without using a path as the entry.
    ".tmp_versions", "generated",
}


def _matches_source(name: str) -> bool:
    """Return whether a filename is an in-scope source file.

    :param name: The bare filename.
    :return: ``True`` if it ends with one of :data:`config.SOURCE_EXTENSIONS`.
    """
    return name.endswith(config.SOURCE_EXTENSIONS)


def walk_repo(repo: str) -> Iterator[str]:
    """Yield source file paths under ``repo``, skipping :data:`EXCLUDE_DIRS`.

    "Source file" is defined by :data:`config.SOURCE_EXTENSIONS` (``.c``/``.h``
    for the kernel by default, ``.py`` for a Python target), so this walk is
    language-agnostic and controlled by configuration.

    :param repo: Root directory to walk.
    :return: Iterator over in-scope source file paths.
    """
    for root, dirs, files in os.walk(repo):
        # Prune excluded directories in place so os.walk won't descend into them.
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for name in files:
            if _matches_source(name):
                yield os.path.join(root, name)


def uri_to_path(uri: str) -> str:
    """Convert a ``file://`` URI to a local filesystem path, cross-platform.

    Handles Windows (``file:///C:/...``) and POSIX (``file:///home/...``)
    correctly, including percent-encoded characters. Non-file inputs are
    returned unchanged.

    :param uri: The URI (or raw path) to convert.
    :return: A local filesystem path.
    """
    if not uri or not uri.startswith("file:"):
        return uri
    parsed = urlparse(uri)
    return url2pathname(unquote(parsed.path))


def relativize_paths(text: str, root: str) -> str:
    """Rewrite leading absolute ``root/`` prefixes in each line to relative paths.

    Lexical tools (grep/ripgrep) emit ``<abs path>:<line>:<text>`` lines whose
    absolute prefix (e.g. ``/home/.../linux-7.2.9/``) is ~40 characters of pure
    noise that both wastes the output budget and leaks the absolute checkout
    location. Stripping the ``root`` prefix makes each line start at the
    repo-relative path (``fs/open.c:123:...``), matching what ``read_file``
    prints and accepts.

    :param text: The tool output (one match per line).
    :param root: The absolute root to strip from the front of each line.
    :return: The output with ``root/`` prefixes removed.
    """
    if not text or not root:
        return text
    root = os.path.abspath(root)
    prefix = root + os.sep
    out_lines = []
    for line in text.split("\n"):
        if line.startswith(prefix):
            out_lines.append(line[len(prefix):])
        elif line.startswith(root + "/"):
            out_lines.append(line[len(root) + 1:])
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def cap_with_notice(text: str, max_chars: int, *, total_matches: int = None) -> str:
    """Cap ``text`` to ``max_chars`` and append a visible truncation notice.

    The old behaviour silently sliced output at the cap, so the model never knew
    results were cut (and the cut always favoured whichever files sorted first).
    This keeps whole lines where possible and appends an explicit note so the
    model can narrow its query rather than assume it saw everything.

    :param text: The full output.
    :param max_chars: Maximum characters of match text to keep (before the note).
    :param total_matches: Total match count when known, for a precise
        "N more matches" figure; otherwise the note is generic.
    :return: The (possibly truncated) text with a trailing notice if it was cut.
    """
    if text is None:
        return text
    if len(text) <= max_chars:
        return text
    kept = text[:max_chars]
    # Trim back to the last complete line so we don't cut mid-line.
    newline = kept.rfind("\n")
    if newline > 0:
        kept = kept[:newline]
    shown_lines = kept.count("\n") + 1 if kept else 0
    if total_matches is not None:
        remaining = max(total_matches - shown_lines, 0)
        note = (f"\n... [truncated: output capped at {max_chars} chars; "
                f"{remaining} more match(es) not shown — narrow your query]")
    else:
        note = (f"\n... [truncated: output capped at {max_chars} chars; more "
                f"matches not shown — narrow your query]")
    return kept + note


#: Default chunking parameters, shared by :func:`chunk_by_lines` and
#: :func:`iter_chunks_with_lines`. Sourced from :mod:`config` so there is one
#: overridable definition. The RAG cache fingerprint folds these in, so
#: changing them (via ``CHUNK_MAX_CHARS`` / ``CHUNK_OVERLAP_LINES`` in the env)
#: invalidates a stale index instead of silently reusing chunks cut at a
#: different size.
CHUNK_MAX_CHARS = config.CHUNK_MAX_CHARS
CHUNK_OVERLAP_LINES = config.CHUNK_OVERLAP_LINES


def iter_chunks_with_lines(text, *, max_chars=CHUNK_MAX_CHARS,
                           overlap_lines=CHUNK_OVERLAP_LINES):
    """Split ``text`` into line-boundary chunks, yielding each with its line span.

    Same accumulation rule as :func:`chunk_by_lines` (whole lines up to roughly
    ``max_chars``, a single over-long line standing alone, ``overlap_lines``
    trailing lines carried into the next chunk), but implemented as a generator
    that also reports where each chunk sits in the file. This lets a caller
    stream chunks without materializing them all, and show line numbers in
    output.

    :param text: The text to split.
    :param max_chars: Approximate maximum characters per chunk.
    :param overlap_lines: Number of trailing lines repeated in the next chunk.
    :yield: ``(chunk_text, start_line, end_line)`` with 1-based inclusive lines.
    """
    lines = text.splitlines(keepends=True)
    current = []          # (line_number, line_text) pending in this chunk
    current_len = 0
    for lineno, line in enumerate(lines, 1):
        if current and current_len + len(line) > max_chars:
            chunk = "".join(part for _, part in current)
            yield chunk, current[0][0], current[-1][0]
            current = current[-overlap_lines:] if overlap_lines else []
            current_len = sum(len(part) for _, part in current)
        current.append((lineno, line))
        current_len += len(line)
    if current:
        chunk = "".join(part for _, part in current)
        if chunk.strip():
            yield chunk, current[0][0], current[-1][0]


def chunk_by_lines(text: str, *, max_chars: int = CHUNK_MAX_CHARS,
                   overlap_lines: int = CHUNK_OVERLAP_LINES) -> list:
    """Split ``text`` into chunks that respect line boundaries.

    Whole lines are accumulated up to roughly ``max_chars`` per chunk (a single
    over-long line becomes its own chunk). The last ``overlap_lines`` lines are
    carried into the next chunk so context spanning a boundary is not lost.

    Thin wrapper over :func:`iter_chunks_with_lines` that drops the line spans.

    :param text: The text to split.
    :param max_chars: Approximate maximum characters per chunk.
    :param overlap_lines: Number of trailing lines repeated in the next chunk.
    :return: List of chunk strings.
    """
    return [chunk for chunk, _start, _end in
            iter_chunks_with_lines(text, max_chars=max_chars,
                                   overlap_lines=overlap_lines)]
