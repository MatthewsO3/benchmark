"""Indexed trigram search tool: Zoekt (sourcegraph/zoekt) over a prebuilt index.

Zoekt is a trigram-indexed code search engine. Unlike ``rg_index_tool`` (whose
"index" is only a file list, so every query still scans file contents), Zoekt
builds a real content index once and answers queries from it, which is the
point of comparing it against ripgrep as the codebase grows.

Pipeline:

* **warmup / build**: the in-scope ``.c``/``.h`` files are staged into a
  directory that contains exactly those files (hard links, copy as fallback;
  NOT symlinks, because ``zoekt-index`` indexes a symlink's target path rather
  than its content), then ``zoekt-index`` writes shards into a fingerprinted
  cache dir. The index is reused while the scope and the files are unchanged,
  like the ripgrep file index.
* **server**: ``zoekt-webserver -rpc`` serves the shards on a local port; the
  warmup waits until every shard is loaded, so the first question does not race
  shard loading.
* **query**: the tool POSTs to ``/api/search`` and prints ``path:line:text``
  lines, the same shape as the ripgrep tool, so ``read_file`` takes the paths
  directly.

Binaries come from ``go install github.com/sourcegraph/zoekt/cmd/zoekt-index@latest``
and ``.../cmd/zoekt-webserver@latest``. They are looked up in ``ZOEKT_BIN_DIR``,
then ``PATH``, then ``$GOPATH/bin`` / ``~/go/bin``.

Indexing parity with ripgrep: Zoekt by default skips files over 2 MiB and files
with more than 20000 distinct trigrams (it treats them as non-code). Several
kernel headers exceed both, and ripgrep would search them, so both limits are
raised (``ZOEKT_FILE_LIMIT``, ``ZOEKT_MAX_TRIGRAMS``). Symbol search (``sym:``)
needs universal-ctags at index time; ``ZOEKT_CTAGS`` selects ``auto`` (use it
if found), ``require`` or ``off``.
"""
import os
import json
import time
import atexit
import base64
import shutil
import socket
import hashlib
import logging
import subprocess
import urllib.error
import urllib.request

from langchain_core.tools import tool

from .. import config
from .common import walk_repo, cap_with_notice
from ..ladder import active_scope, active_label, scope_file_list, in_scope

log = logging.getLogger("repoqa.tools.zoekt")

#: Maximum characters of output returned to the model (same as ripgrep).
_MAX_OUTPUT_CHARS = 4000
#: Directory holding the staged sources and the shards (persists across runs).
_CACHE_DIR = ".zoekt_cache"
#: Max files Zoekt returns per query. The server derives its per-shard match
#: limits from this. The 4000-char output cap is reached long before 50 files.
_MAX_DOCS = int(os.getenv("ZOEKT_MAX_DOCS", "50"))
#: Max file size indexed (bytes). Zoekt's 2 MiB default would drop large headers.
_FILE_LIMIT = int(os.getenv("ZOEKT_FILE_LIMIT", str(64 << 20)))
#: Max distinct trigrams per file. Zoekt's 20000 default drops big sources.
_MAX_TRIGRAMS = int(os.getenv("ZOEKT_MAX_TRIGRAMS", "10000000"))
#: Indexing parallelism.
_PARALLELISM = int(os.getenv("ZOEKT_PARALLELISM", str(min(16, os.cpu_count() or 4))))
#: ctags mode: auto | require | off.
_CTAGS = os.getenv("ZOEKT_CTAGS", "auto").lower()
#: Fixed webserver port (0 = pick a free one).
_PORT = int(os.getenv("ZOEKT_PORT", "0"))
#: Seconds to wait for the webserver to load all shards.
_READY_TIMEOUT_S = float(os.getenv("ZOEKT_READY_TIMEOUT_S", "600"))
#: Seconds to wait for one search request.
_QUERY_TIMEOUT_S = float(os.getenv("ZOEKT_QUERY_TIMEOUT_S", "120"))
#: Name of the staged repo directory (zoekt uses it as the repository name).
_REPO_NAME = "repo"


def _find_bin(name: str):
    """Locate a Zoekt binary.

    :param name: ``zoekt-index`` or ``zoekt-webserver``.
    :return: Absolute path, or ``None`` if not found.
    """
    candidates = []
    bin_dir = os.getenv("ZOEKT_BIN_DIR")
    if bin_dir:
        candidates.append(os.path.join(bin_dir, name))
    found = shutil.which(name)
    if found:
        candidates.append(found)
    gopath = os.getenv("GOPATH") or os.path.join(os.path.expanduser("~"), "go")
    candidates.append(os.path.join(gopath, "bin", name))
    if os.name == "nt":  # Go builds name.exe on Windows
        candidates = [c for path in candidates for c in (path, path + ".exe")]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _ctags_command():
    """Return the universal-ctags binary zoekt-index should use, or ``None``.

    zoekt-index only looks for ``CTAGS_COMMAND`` or a binary literally named
    ``universal-ctags``. Debian/Ubuntu install Universal Ctags as plain
    ``ctags``, so without this ``sym:`` queries silently match nothing.

    :return: Path to a Universal Ctags binary, or ``None`` if none is found.
    """
    if os.getenv("CTAGS_COMMAND"):
        return os.getenv("CTAGS_COMMAND")
    for name in ("universal-ctags", "ctags"):
        path = shutil.which(name)
        if not path:
            continue
        try:
            version = subprocess.run([path, "--version"], capture_output=True,
                                     text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "Universal Ctags" in version:
            return path
    return None


def _free_port() -> int:
    """Return a TCP port that is free on 127.0.0.1 right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _source_paths(repo: str) -> list:
    """Return the in-scope source files (the rung scope, else the whole repo).

    :param repo: Root of the target repo.
    :return: Sorted list of file paths.
    """
    if active_scope() is not None:
        return scope_file_list()
    return sorted(walk_repo(repo))


class ZoektIndex:
    """On-disk Zoekt index of the in-scope sources plus a local webserver."""

    def __init__(self):
        self._ready = False
        self._index_dir = None
        self._count = 0
        self._shards = 0
        self._bytes = 0
        self._process = None
        self._port = None
        self._unavailable = None

    # -- index ---------------------------------------------------------------

    def reset(self) -> None:
        """Forget the current index/server so the next build re-resolves scope."""
        self.close()
        self._ready = False
        self._index_dir = None
        self._count = self._shards = self._bytes = 0
        self._unavailable = None

    def _fingerprint(self, repo: str) -> str:
        """Cache key over the scope, the index options and every file's stat.

        :param repo: Root of the target repo.
        :return: A short hex digest.
        """
        digest = hashlib.sha256()
        digest.update(",".join(config.SOURCE_EXTENSIONS).encode())
        digest.update(f"file_limit={_FILE_LIMIT};trigrams={_MAX_TRIGRAMS};"
                      f"ctags={_CTAGS}:{_ctags_command() if _CTAGS != 'off' else ''}".encode())
        label = active_label()
        if label:
            digest.update(f"scope={label}".encode())
        for path in _source_paths(repo):
            try:
                stat = os.stat(path)
            except OSError:
                continue
            digest.update(path.encode("utf-8", "ignore"))
            digest.update(str(stat.st_size).encode())
            digest.update(str(int(stat.st_mtime)).encode())
        return digest.hexdigest()[:16]

    def index_dir(self, repo: str) -> str:
        """Return the fingerprinted index directory for ``repo``."""
        return os.path.abspath(os.path.join(_CACHE_DIR, f"index_{self._fingerprint(repo)}"))

    @staticmethod
    def is_built(index_dir: str) -> bool:
        """Return whether ``index_dir`` holds a completed build."""
        return os.path.exists(os.path.join(index_dir, ".complete"))

    def _stage(self, repo: str, stage_root: str) -> int:
        """Mirror the in-scope files under ``stage_root/<_REPO_NAME>``.

        :param repo: Root of the target repo.
        :param stage_root: Empty directory to stage into.
        :return: Number of files staged.
        """
        repo_real = os.path.realpath(os.path.abspath(repo))
        dest_root = os.path.join(stage_root, _REPO_NAME)
        count = 0
        for path in _source_paths(repo):
            real = os.path.realpath(path)
            rel = os.path.relpath(real, repo_real)
            if rel == ".." or rel.startswith(".." + os.sep):
                continue
            dest = os.path.join(dest_root, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                os.link(real, dest)
            except OSError:
                shutil.copy2(real, dest)
            count += 1
        return count

    def build(self) -> None:
        """Build (or reuse) the shards for the current scope. Idempotent.

        :raises RuntimeError: If ``zoekt-index`` is missing or fails.
        """
        if self._ready:
            return
        if self._unavailable:
            raise RuntimeError(self._unavailable)
        indexer = _find_bin("zoekt-index")
        if not indexer:
            self._unavailable = ("zoekt-index not found (go install "
                                 "github.com/sourcegraph/zoekt/cmd/zoekt-index@latest, "
                                 "or set ZOEKT_BIN_DIR)")
            raise RuntimeError(self._unavailable)

        repo = os.path.abspath(config.TARGET_REPO)
        index_dir = self.index_dir(repo)
        marker = os.path.join(index_dir, ".complete")
        if self.is_built(index_dir):
            with open(marker, encoding="utf-8") as handle:
                info = json.load(handle)
            self._count = info.get("files", 0)
            log.info("zoekt: reusing index %s (%d files)", index_dir, self._count)
        else:
            if os.path.exists(index_dir):
                shutil.rmtree(index_dir)  # a crashed build: start over
            os.makedirs(index_dir)
            stage_root = index_dir + ".stage"
            shutil.rmtree(stage_root, ignore_errors=True)
            os.makedirs(stage_root)
            try:
                log.info("zoekt: staging sources for %s ...", repo)
                self._count = self._stage(repo, stage_root)
                if not self._count:
                    raise RuntimeError(f"no source files in scope under {repo}")
                command = [indexer, "-index", index_dir,
                           "-file_limit", str(_FILE_LIMIT),
                           "-max_trigram_count", str(_MAX_TRIGRAMS),
                           "-parallelism", str(_PARALLELISM)]
                env = dict(os.environ)
                if _CTAGS == "off":
                    command.append("-disable_ctags")
                else:
                    ctags = _ctags_command()
                    if ctags:
                        env["CTAGS_COMMAND"] = ctags
                    elif _CTAGS == "require":
                        raise RuntimeError("ZOEKT_CTAGS=require but no Universal "
                                           "Ctags found (apt install universal-ctags)")
                    else:
                        log.warning("zoekt: no Universal Ctags found; sym: queries "
                                    "will match nothing")
                    if _CTAGS == "require":
                        command.append("-require_ctags")
                command.append(os.path.join(stage_root, _REPO_NAME))
                log.info("zoekt: building index (%d files, ctags=%s) -> %s",
                         self._count, env.get("CTAGS_COMMAND", "none"), index_dir)
                completed = subprocess.run(command, capture_output=True, text=True,
                                           encoding="utf-8", errors="replace", env=env)
                if completed.returncode != 0:
                    shutil.rmtree(index_dir, ignore_errors=True)
                    raise RuntimeError("zoekt-index failed: "
                                       + (completed.stderr or completed.stdout)[-800:])
            finally:
                shutil.rmtree(stage_root, ignore_errors=True)
            with open(marker, "w", encoding="utf-8") as handle:
                json.dump({"files": self._count}, handle)
            log.info("zoekt: index ready at %s", index_dir)

        shards = [os.path.join(index_dir, n) for n in os.listdir(index_dir)
                  if n.endswith(".zoekt")]
        if not shards:
            raise RuntimeError(f"zoekt: no shards in {index_dir}")
        self._index_dir = index_dir
        self._shards = len(shards)
        self._bytes = sum(os.path.getsize(s) for s in shards)
        self._ready = True

    # -- server --------------------------------------------------------------

    def _post(self, endpoint: str, payload: dict, timeout: float) -> dict:
        """POST JSON to the local webserver and decode the JSON reply."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self._port}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def ensure_server(self) -> None:
        """Start ``zoekt-webserver`` on the index and wait for every shard.

        :raises RuntimeError: If the binary is missing, exits, or never loads.
        """
        self.build()
        if self._process is not None and self._process.poll() is None:
            return
        server = _find_bin("zoekt-webserver")
        if not server:
            self._unavailable = ("zoekt-webserver not found (go install "
                                 "github.com/sourcegraph/zoekt/cmd/zoekt-webserver@latest, "
                                 "or set ZOEKT_BIN_DIR)")
            raise RuntimeError(self._unavailable)
        self._port = _PORT or _free_port()
        log_path = self._index_dir + ".webserver.log"
        log_file = open(log_path, "ab")
        try:
            self._process = subprocess.Popen(
                [server, "-index", self._index_dir, "-rpc", "-html=false",
                 "-listen", f"127.0.0.1:{self._port}"],
                stdin=subprocess.DEVNULL, stdout=log_file, stderr=log_file,
            )
        finally:
            log_file.close()  # the child keeps its own handle

        deadline = time.monotonic() + _READY_TIMEOUT_S
        loaded = 0
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"zoekt-webserver exited with code "
                                   f"{self._process.returncode}; see {log_path}")
            try:
                reply = self._post("/api/list", {"Q": "repo:."}, timeout=10)
                loaded = (((reply or {}).get("List") or {}).get("Stats") or {}).get("Shards", 0)
                if loaded >= self._shards:
                    log.info("zoekt: webserver ready on port %d (%d shard(s))",
                             self._port, loaded)
                    return
            except (urllib.error.URLError, OSError, ValueError):
                pass  # not listening yet
            time.sleep(0.5)
        self.close()
        raise RuntimeError(f"zoekt-webserver loaded {loaded}/{self._shards} shard(s) "
                           f"within {_READY_TIMEOUT_S:.0f}s; see {log_path}")

    def close(self) -> None:
        """Stop the webserver. Safe to call more than once."""
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.terminate()
            process.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                process.kill()
            except Exception:  # noqa: BLE001
                pass

    # -- query ---------------------------------------------------------------

    def search(self, query: str) -> str:
        """Run a Zoekt query and format the hits as ``path:line:text`` lines.

        :param query: A Zoekt query string.
        :return: Matching lines, a status, or an error string.
        """
        if not (query or "").strip():
            return "zoekt error: empty query"
        try:
            self.ensure_server()
        except Exception as exc:  # noqa: BLE001
            # Sticky until the next warmup/reset: otherwise every query would
            # re-run the failed index build (seconds to minutes each).
            self._unavailable = self._unavailable or str(exc)
            log.warning("zoekt: unavailable (%s)", exc)
            return f"zoekt unavailable: {exc}"

        payload = {"Q": query, "Opts": {"MaxDocDisplayCount": _MAX_DOCS,
                                        "NumContextLines": 0}}
        try:
            reply = self._post("/api/search", payload, timeout=_QUERY_TIMEOUT_S)
        except urllib.error.HTTPError as exc:
            # Query syntax errors come back as an HTTP error with a message body.
            body = exc.read().decode("utf-8", "replace").strip()
            return f"zoekt error: {body[:500] or exc}"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return f"zoekt error: {exc}"

        result = (reply or {}).get("Result") or {}
        out = []
        for match in result.get("Files") or []:
            name = match.get("FileName", "")
            # Defensive containment; the index only holds in-scope files.
            if not in_scope(name):
                continue
            line_matches = match.get("LineMatches") or []
            for lm in sorted(line_matches, key=lambda m: m.get("LineNumber", 0)):
                if lm.get("FileName"):
                    out.append(f"{name}: [file name match]")
                    continue
                text = base64.b64decode(lm.get("Line") or "").decode("utf-8", "replace")
                out.append(f"{name}:{lm.get('LineNumber')}:{text.rstrip(chr(10) + chr(13))}")
        if not out:
            return "no matches"

        raw = "\n".join(out)
        if len(raw) > _MAX_OUTPUT_CHARS:
            total = max(result.get("MatchCount") or 0, len(out))
            return cap_with_notice(raw, _MAX_OUTPUT_CHARS, total_matches=total)
        # Zoekt returns at most _MAX_DOCS files; FileCount is how many matched.
        # (MatchCount counts every match, several per line, so it cannot tell
        # whether lines were dropped.)
        shown_files = len(result.get("Files") or [])
        matched_files = result.get("FileCount") or shown_files
        if matched_files > shown_files:
            raw += (f"\n... [truncated: matches in {matched_files} file(s), "
                    f"{shown_files} shown; narrow your query]")
        return raw


#: Shared index instance used by the tool and warmup.
zoekt_index = ZoektIndex()
atexit.register(zoekt_index.close)


@tool
def zoekt_tool(query: str) -> str:
    """Search the repo's C sources with Zoekt, a trigram-indexed code search
    engine (index built once at warmup). QUERY uses Zoekt syntax: bare terms are
    regular expressions (plain text is a substring search), several terms are
    ANDed, `or` combines alternatives, `-term` negates, `"quoted text"` keeps
    spaces, `file:REGEX` restricts file paths, `sym:NAME` searches symbol
    definitions, `case:yes` forces case-sensitive matching (default: sensitive
    only if the query has uppercase). Returns matching lines as file:line:text,
    best-ranked files first."""
    return zoekt_index.search(query)
