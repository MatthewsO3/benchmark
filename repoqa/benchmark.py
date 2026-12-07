"""Run the benchmark over a question set and aggregate per-tool metrics.

For every tool, every question is run through the open agent loop + answerer
(:func:`repoqa.agent.answer_question`); accuracy (overall, per-class yes/no and
balanced), blank/invalid answers, token usage, cache hits, cost and latency are
aggregated and printed, and a machine-readable ``summary`` record is written to
the JSONL transcript for the plotter.
"""
import os
import json
import logging
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from . import config, configure_logging
from .agent import answer_question, normalize_answer, QuestionResult
from .llm import LLMClient
from .transcript import Transcript
from .tools import TOOL_NAMES, warmup, warmup_condition
from .usage import TokenUsage

log = logging.getLogger("repoqa.benchmark")


def load_questions(path: str) -> list:
    """Load a ``.jsonl`` question set.

    :param path: Path to the file; one JSON object (``id``, ``question``,
        ``expected``) per line.
    :return: List of question dicts.
    """
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass
class ToolAccumulator:
    """Collects per-question metrics for one tool and computes the summary.

    :param correct: Number of correct answers so far.
    :param results: The individual :class:`~repoqa.agent.QuestionResult` records.
    :param cat_results: Per-category lists of results (for per-category metrics).
    """

    correct: int = 0
    results: list = field(default_factory=list)
    cat_results: dict = field(default_factory=lambda: defaultdict(list))

    def record(self, result: QuestionResult, *, is_correct: bool,
               expected: str = None) -> None:
        """Add one question's result.

        :param result: The question result to record.
        :param is_correct: Whether the answer matched the expected value.
        :param expected: The normalized expected answer (``"yes"``/``"no"``/
            ``""``), used for yes/no and balanced-accuracy breakdowns.
        """
        self.correct += int(is_correct)
        # Tag correctness, invalidity and the expected label onto the result so
        # per-category/per-class aggregation reuses the exact same metric
        # computation as the overall summary.
        result._is_correct = is_correct  # noqa: SLF001 (local annotation)
        result._expected_label = expected  # noqa: SLF001
        self.results.append(result)
        category = result.category or "uncategorized"
        self.cat_results[category].append(result)

    @staticmethod
    def _metrics(results: list, *, n: int) -> dict:
        """Compute the full metric block for a list of results.

        Shared by the overall summary and every per-category block (task 5) so
        the two never drift. Covers accuracy, every token category (task 2),
        tool-call counts (task 3), tool time (task 4), cost, latency and rounds
        — each as a mean plus the sum where a sum is meaningful.

        :param results: The question results to aggregate.
        :param n: Denominator for accuracy (number of questions in this bucket).
        :return: A metrics dict.
        """
        def mean(values):
            return statistics.mean(values) if values else 0

        correct = sum(int(getattr(r, "_is_correct", False)) for r in results)
        invalid = sum(int(getattr(r, "answer_invalid", False)) for r in results)

        # Yes/No breakdown and balanced accuracy. The raw accuracy is misleading
        # when the expected labels are unbalanced (the kernel set is 56% "no"
        # and the answerer defaults to "no" when unsure, so failures score as
        # correct on "no" questions). Report accuracy separately for the "yes"
        # and "no" classes, plus their unweighted mean (balanced accuracy),
        # which does not reward a "no"-biased guesser.
        yes_results = [r for r in results if getattr(r, "_expected_label", None) == "yes"]
        no_results = [r for r in results if getattr(r, "_expected_label", None) == "no"]
        yes_correct = sum(int(getattr(r, "_is_correct", False)) for r in yes_results)
        no_correct = sum(int(getattr(r, "_is_correct", False)) for r in no_results)
        yes_acc = yes_correct / len(yes_results) if yes_results else 0
        no_acc = no_correct / len(no_results) if no_results else 0
        # Balanced accuracy = mean of the per-class recalls (only over classes
        # actually present, so a single-class bucket still yields a value).
        present = [acc for acc, grp in ((yes_acc, yes_results), (no_acc, no_results)) if grp]
        balanced_acc = (sum(present) / len(present)) if present else 0

        # Every token category from TokenUsage (task 2).
        token_fields = ("input_tokens", "output_tokens", "total_tokens",
                        "cached_tokens", "cache_write_tokens", "reasoning_tokens",
                        "uncached_input_tokens")
        token_means = {f"mean_{f}": mean([getattr(r.usage, f) for r in results])
                       for f in token_fields}
        token_sums = {f"total_{f}": sum(getattr(r.usage, f) for r in results)
                      for f in token_fields}

        costs = [r.usage.cost_usd for r in results]
        times = [r.latency_s for r in results]
        tool_times = [r.tool_time_s for r in results]
        rounds = [r.rounds_used for r in results]
        tool_calls = [r.tool_calls for r in results]

        # Per-tool breakdown (task 3 + 4): aggregate counts/time/tokens by the
        # tool name the agent called, across all results in this bucket.
        per_tool = {}
        for r in results:
            for name, cnt in (r.tool_call_counts or {}).items():
                slot = per_tool.setdefault(
                    name, {"calls": 0, "time_s": 0.0, "tokens": 0})
                slot["calls"] += cnt
            for name, t in (r.tool_call_time_s or {}).items():
                per_tool.setdefault(
                    name, {"calls": 0, "time_s": 0.0, "tokens": 0})["time_s"] += t
            for name, tu in (r.tool_call_tokens or {}).items():
                per_tool.setdefault(
                    name, {"calls": 0, "time_s": 0.0, "tokens": 0})["tokens"] += \
                    tu.get("total", 0)
        for slot in per_tool.values():
            slot["time_s"] = round(slot["time_s"], 4)

        return {
            "n": n,
            "correct": correct,
            "accuracy": correct / n if n else 0,
            "invalid": invalid,
            "invalid_rate": invalid / n if n else 0,
            "yes_n": len(yes_results),
            "yes_correct": yes_correct,
            "yes_accuracy": yes_acc,
            "no_n": len(no_results),
            "no_correct": no_correct,
            "no_accuracy": no_acc,
            "balanced_accuracy": balanced_acc,
            **token_means,
            **token_sums,
            "mean_cost_usd": mean(costs),
            "total_cost_usd": sum(costs),
            "mean_time_s": mean(times),
            "mean_tool_time_s": mean(tool_times),
            "total_tool_time_s": round(sum(tool_times), 4),
            "mean_rounds": mean(rounds),
            "max_rounds": max((r.max_rounds for r in results), default=0),
            "mean_tool_calls": mean(tool_calls),
            "total_tool_calls": sum(tool_calls),
            "per_tool": per_tool,
        }

    def summary(self, *, total_questions: int) -> dict:
        """Compute all metrics overall and per category (task 5).

        :param total_questions: Number of questions in the set (for accuracy).
        :return: A summary dict: the overall metric block, plus a ``by_category``
            map holding the SAME metric block computed for each category.
        """
        overall = self._metrics(self.results, n=total_questions)
        by_category = {}
        for category in sorted(self.cat_results):
            bucket = self.cat_results[category]
            by_category[category] = self._metrics(bucket, n=len(bucket))
        overall["by_category"] = by_category
        return overall


def _emit(line: str = "") -> None:
    """Print a line to the console.

    :param line: The line to print.
    """
    print(line, flush=True)


def _print_summary_table(summaries: dict) -> None:
    """Print the aggregated per-tool comparison table to the console.

    :param summaries: Mapping of tool name to its summary dict.
    """
    _emit("\n\n================ BENCHMARK ================")
    header = (f"{'tool':<14} {'accuracy':<14} {'balanced':<10} {'yes_acc':<9} "
              f"{'no_acc':<9} {'invalid':<9} {'mean_in':<9} {'mean_out':<9} "
              f"{'mean_tot':<9} {'mean_cached':<11} {'mean_reason':<11} "
              f"{'mean_cost$':<11} {'mean_time_s':<11} {'mean_tool_s':<11} "
              f"{'mean_calls':<10} {'mean_rounds':<12}")
    _emit(header)
    _emit("-" * len(header))
    for tool, s in summaries.items():
        _emit(f"{tool:<14} {s['correct']}/{s['n']} = {s['accuracy']:<6.0%}  "
              f"{s.get('balanced_accuracy', 0):<10.0%} "
              f"{s.get('yes_correct', 0)}/{s.get('yes_n', 0)}={s.get('yes_accuracy', 0):<4.0%} "
              f"{s.get('no_correct', 0)}/{s.get('no_n', 0)}={s.get('no_accuracy', 0):<4.0%} "
              f"{s.get('invalid', 0):<9} "
              f"{s['mean_input_tokens']:<9.1f} {s['mean_output_tokens']:<9.1f} "
              f"{s['mean_total_tokens']:<9.1f} {s['mean_cached_tokens']:<11.1f} "
              f"{s.get('mean_reasoning_tokens', 0):<11.1f} "
              f"{s['mean_cost_usd']:<11.6f} {s['mean_time_s']:<11.3f} "
              f"{s.get('mean_tool_time_s', 0):<11.4f} "
              f"{s.get('mean_tool_calls', 0):<10.2f} "
              f"{s.get('mean_rounds', 0):<4.2f}/{s.get('max_rounds', 0)}")

    _print_per_tool_table(summaries)
    _print_category_table(summaries)


def _print_per_tool_table(summaries: dict) -> None:
    """Print per-tool-call counts, time and tokens (tasks 3 & 4).

    For each benchmarked condition, the agent may call its primary tool and the
    shared ``read_file`` several times across the open loop. This breaks the
    totals down by the tool actually called, so grep vs read_file (etc.) cost is
    visible.

    :param summaries: Mapping of tool name to its summary dict.
    """
    _emit("\n---------------- PER TOOL-CALL (summed over run) ----------------")
    header = f"{'condition':<14} {'called_tool':<16} {'calls':<8} {'time_s':<10} {'tokens':<10}"
    _emit(header)
    _emit("-" * len(header))
    for tool, s in summaries.items():
        per_tool = s.get("per_tool", {})
        if not per_tool:
            _emit(f"{tool:<14} {'(no tool calls)':<16}")
            continue
        for called, slot in sorted(per_tool.items()):
            _emit(f"{tool:<14} {called:<16} {slot['calls']:<8} "
                  f"{slot['time_s']:<10.4f} {slot['tokens']:<10}")


def _print_category_table(summaries: dict) -> None:
    """Print a per-category accuracy breakdown, one column per category.

    Overall accuracy aggregates all questions; this shows how each tool does on
    each question category (e.g. local_fact vs complex_reasoning vs
    cross_subsystem), so differences between categories are visible.

    :param summaries: Mapping of tool name to its summary dict.
    """
    # Union of categories across tools (identical in practice, but be safe).
    categories = []
    for s in summaries.values():
        for cat in s.get("by_category", {}):
            if cat not in categories:
                categories.append(cat)
    if not categories:
        return
    categories.sort()

    _emit("\n---------------- ACCURACY BY CATEGORY ----------------")
    header = f"{'tool':<12} {'overall':<14} " + " ".join(f"{c:<20}" for c in categories)
    _emit(header)
    _emit("-" * (26 + 21 * len(categories)))
    for tool, s in summaries.items():
        cells = [f"{tool:<12} {s['correct']}/{s['n']} = {s['accuracy']:<6.0%}"]
        by_cat = s.get("by_category", {})
        for cat in categories:
            entry = by_cat.get(cat)
            if entry:
                cells.append(f"{entry['correct']}/{entry['n']} = {entry['accuracy']:<5.0%}".ljust(20))
            else:
                cells.append(f"{'-':<20}")
        _emit(" ".join(cells))

    _print_full_category_metrics(summaries)


def _print_full_category_metrics(summaries: dict) -> None:
    """Print every key metric broken down per category, per tool (task 5).

    The accuracy-by-category table above is the quick view; this prints the full
    metric block (tokens, cost, time, tool time, tool calls, rounds) for each
    category so differences by question type are visible for every measure, not
    just accuracy.

    :param summaries: Mapping of tool name to its summary dict.
    """
    categories = []
    for s in summaries.values():
        for cat in s.get("by_category", {}):
            if cat not in categories:
                categories.append(cat)
    if not categories:
        return
    categories.sort()

    _emit("\n---------------- ALL METRICS BY CATEGORY ----------------")
    header = (f"{'category':<18} {'tool':<14} {'acc':<12} {'in':<8} {'out':<8} "
              f"{'tot':<8} {'cached':<8} {'reason':<8} {'cost$':<11} "
              f"{'time_s':<9} {'tool_s':<9} {'calls':<7} {'rounds':<7}")
    for cat in categories:
        _emit(f"\n[{cat}]")
        _emit(header)
        _emit("-" * len(header))
        for tool, s in summaries.items():
            c = s.get("by_category", {}).get(cat)
            if not c:
                continue
            _emit(f"{'':<18} {tool:<14} "
                  f"{c['correct']}/{c['n']} = {c['accuracy']:<4.0%} "
                  f"{c['mean_input_tokens']:<8.0f} {c['mean_output_tokens']:<8.0f} "
                  f"{c['mean_total_tokens']:<8.0f} {c['mean_cached_tokens']:<8.0f} "
                  f"{c.get('mean_reasoning_tokens', 0):<8.0f} "
                  f"{c['mean_cost_usd']:<11.6f} {c['mean_time_s']:<9.3f} "
                  f"{c.get('mean_tool_time_s', 0):<9.4f} "
                  f"{c.get('mean_tool_calls', 0):<7.2f} "
                  f"{c.get('mean_rounds', 0):<7.2f}")


def _completed_question_ids(log_path: str) -> set:
    """Return the set of question ids already recorded in a transcript file.

    Used to resume a partially-written cell: a re-run skips every question that
    already has a ``type="question"`` record, so work done before a crash is not
    repeated.

    :param log_path: Path to the cell ``.jsonl`` (may not exist).
    :return: Set of completed question ids (empty if the file is absent).
    """
    done = set()
    if not log_path or not os.path.exists(log_path):
        return done
    with open(log_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "question" and rec.get("id") is not None:
                done.add(rec["id"])
    return done


def _result_from_record(rec: dict):
    """Rebuild a minimal :class:`~repoqa.agent.QuestionResult` from a saved record.

    Lets a resumed run fold already-completed questions back into the summary
    without re-calling the API. Only the fields the metric aggregation reads are
    populated; the heavy text (reasoning/report/tool output) is left empty.

    :param rec: A ``type="question"`` transcript record.
    :return: A populated :class:`~repoqa.agent.QuestionResult`.
    """
    u = rec.get("usage_total", {}) or {}
    usage = TokenUsage(
        input_tokens=u.get("input", 0), output_tokens=u.get("output", 0),
        total_tokens=u.get("total", 0), cached_tokens=u.get("cached", 0),
        cache_write_tokens=u.get("cache_write", 0),
        reasoning_tokens=u.get("reasoning", 0),
        uncached_input_tokens=u.get("uncached_input", 0),
        cost_usd=u.get("cost_usd", 0.0),
    )
    return QuestionResult(
        question=rec.get("question", ""),
        tool=rec.get("tool", ""),
        cache_mode=rec.get("cache_mode", ""),
        answer=rec.get("answer", ""),
        reasoning="",
        report="",
        tool_output="",
        usage=usage,
        latency_s=rec.get("latency_s", 0.0),
        rounds_used=rec.get("rounds_used", 0),
        max_rounds=rec.get("max_rounds", 0),
        answer_invalid=bool(rec.get("answer_invalid", False)),
        category=rec.get("category", "uncategorized"),
        tool_time_s=rec.get("tool_time_s", 0.0),
        tool_calls=rec.get("tool_calls", 0),
        tool_call_counts=rec.get("tool_call_counts", {}) or {},
        tool_call_time_s=rec.get("tool_call_time_s", {}) or {},
        tool_call_tokens=rec.get("tool_call_tokens", {}) or {},
        reasoning_tokens=usage.reasoning_tokens,
    )


def _load_prior_results(log_path: str) -> dict:
    """Load prior per-question results from a cell transcript (for resume).

    :param log_path: Path to the cell ``.jsonl`` (may not exist).
    :return: Mapping of question id -> reconstructed
        (:class:`~repoqa.agent.QuestionResult`, correct, expected_label).
    """
    prior = {}
    if not log_path or not os.path.exists(log_path):
        return prior
    with open(log_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") != "question" or rec.get("id") is None:
                continue
            result = _result_from_record(rec)
            prior[rec["id"]] = (result, bool(rec.get("correct")),
                                rec.get("expected_normalized"))
    return prior


def _harness_commit() -> str:
    """Return the current git commit of the benchmark harness, or ``"unknown"``.

    Records WHICH VERSION of the measuring code produced a run, so behavioral
    differences between runs (e.g. an old yes/no answerer vs. the new
    evidence-emitting one) are explainable from the data. A ``-dirty`` suffix
    flags uncommitted local changes at run time.
    """
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        sha = subprocess.run(
            ["git", "-C", here, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if not sha:
            return "unknown"
        dirty = subprocess.run(
            ["git", "-C", here, "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def _machine() -> dict:
    """Return a hardware/host identifier for the run.

    Timing and cost metrics (latency, tool_time, index build) are hardware
    dependent, so the host and GPU are recorded to tell apart runs that are not
    timing-comparable. GPU name is best-effort (``None`` if torch/CUDA absent).
    """
    import socket
    import platform
    gpu = None
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        gpu = None
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "gpu": gpu,
    }


def run_benchmark(*, questions_path: str = "questions.jsonl", cache_mode: str = None,
                  max_rounds: int = None, log_path: str = None,
                  tools: list = None, questions: list = None,
                  meta_extra: dict = None, resume: bool = False) -> dict:
    """Benchmark the selected tools over the question set and report the results.

    :param questions_path: Path to the ``.jsonl`` question set. Ignored when
        ``questions`` is supplied directly (e.g. a ladder rung's subset).
    :param cache_mode: ``"on"``/``"off"``; defaults to :data:`config.CACHE_MODE`.
    :param max_rounds: Safety cap on the open-loop tool-call rounds; defaults to
        :data:`config.AGENT_MAX_ROUNDS`.
    :param log_path: Explicit transcript file path; defaults to a timestamped
        file under ``logs/``.
    :param tools: Which primary tools to benchmark (names). Defaults to all of
        :data:`TOOL_NAMES`. Pass e.g. ``["grep_tool"]`` to run a single tool.
    :param questions: Pre-loaded question dicts to run (overrides
        ``questions_path``); used by the ladder runner to pass a rung's subset.
    :param meta_extra: Extra key/values folded into the transcript ``meta``
        record and every summary (e.g. ladder rung + size), for aggregation.
    :param resume: When ``True`` and ``log_path`` points at a partially-written
        single-tool cell, keep the questions already recorded there (folding
        their saved metrics into the summary) and only run the ones still
        missing, appending to the file instead of overwriting it.
    :return: Mapping of tool name to its summary dict.
    """
    configure_logging()
    cache_mode = (cache_mode or config.CACHE_MODE).lower()
    max_rounds = max_rounds or config.AGENT_MAX_ROUNDS
    if questions is None:
        questions = load_questions(questions_path)
    total = len(questions)
    tool_names = tools or TOOL_NAMES
    meta_extra = meta_extra or {}

    # Resume only makes sense for a single-tool cell with an explicit path (how
    # the ladder runner writes cells). Load prior question records so completed
    # questions are skipped and their metrics are folded back into the summary.
    prior_results = {}
    resume_active = resume and log_path is not None and len(tool_names) == 1
    if resume_active:
        prior_results = _load_prior_results(log_path)
        if prior_results:
            _emit(f"RESUME: {len(prior_results)} question(s) already recorded in "
                  f"{log_path}; they will be skipped.")

    client = LLMClient()
    # On resume keep the existing records (append); otherwise a re-run REPLACES
    # the old cell file rather than appending duplicate records.
    transcript = Transcript(path=log_path, append=resume_active)
    if not resume_active:
        transcript.meta(cache_mode=cache_mode, max_rounds=max_rounds,
                        questions_path=questions_path, total_questions=total,
                        model=client.model, tools=tool_names,
                        temperature=config.LLM_TEMPERATURE,
                        max_tokens={"agent": config.AGENT_MAX_TOKENS,
                                    "answerer": config.ANSWERER_MAX_TOKENS},
                        started_at=datetime.now().isoformat(timespec="seconds"),
                        harness_commit=_harness_commit(),
                        machine=_machine(),
                        **meta_extra)
    _emit(f"CACHE_MODE = {cache_mode}")
    _emit(f"AGENT round safety cap = {max_rounds} (open loop: agent stops when done)")
    if meta_extra.get("rung"):
        _emit(f"LADDER rung = {meta_extra['rung']}  "
              f"(scoped files = {meta_extra.get('scoped_files', '?')})")
    _emit(f"TOOLS = {tool_names}")

    summaries = {}
    index_builds = {}  # condition -> list of index-build records (one per primary)
    for condition in tool_names:
        # A condition is one primary tool (str) or a pair/combo (list of names).
        primary_names = [condition] if isinstance(condition, str) else list(condition)
        tool_key = "+".join(primary_names)  # stable hashable label for this cell
        print(f"\n########## TOOL: {tool_key} ##########", flush=True)

        accumulator = ToolAccumulator()
        # Fold already-recorded questions into the accumulator first (resume).
        done_ids = set()
        if resume_active:
            for qid, (prev, correct, expected_label) in prior_results.items():
                accumulator.record(prev, is_correct=correct, expected=expected_label)
                done_ids.add(qid)

        pending = [q for q in questions if q.get("id") not in done_ids]
        if not pending:
            _emit(f"[{tool_key}] all {total} questions already done; "
                  "skipping warmup and API calls.")
        else:
            # Prime heavy one-time cost (index build / server start) for EVERY
            # primary in the condition so it does not pollute the first
            # question's latency, and CAPTURE each build's time + size.
            print(f"[{tool_key}] warming up...", flush=True)
            builds = warmup_condition(primary_names)
            index_builds[tool_key] = builds
            for b in builds:
                _emit(f"[{tool_key}] index build[{b['tool']}]: status={b['status']} "
                      f"time={b['build_time_s']}s "
                      f"size={b['index_size_items']} {b['unit'] or ''}")

        for i, question in enumerate(questions, 1):
            if question.get("id") in done_ids:
                continue
            print(f"\n--- [{tool_key}] [{i}/{total}] {question['id']} ---", flush=True)
            result = answer_question(
                question=question["question"],
                tool_name=primary_names,
                client=client,
                transcript=transcript,
                cache_mode=cache_mode,
                max_rounds=max_rounds,
                question_id=question.get("id"),
                expected=question.get("expected", ""),
                category=question.get("category"),
            )
            expected = normalize_answer(question.get("expected", ""))
            # A blank/invalid answer is never correct (even against a blank
            # expected); it is tracked in its own "invalid" bucket.
            is_correct = (not result.answer_invalid) and (result.answer == expected)
            accumulator.record(result, is_correct=is_correct, expected=expected)
            print(f"    answer={result.answer!r} expected={expected!r} "
                  f"{'INVALID' if result.answer_invalid else ('OK' if is_correct else 'X')} "
                  f"rounds={result.rounds_used}/{result.max_rounds} "
                  f"tokens(in/out/tot)="
                  f"{result.usage.input_tokens}/{result.usage.output_tokens}/"
                  f"{result.usage.total_tokens} cached={result.usage.cached_tokens} "
                  f"cost=${result.usage.cost_usd:.6f} time={result.latency_s}s")

        summary = accumulator.summary(total_questions=total)
        if meta_extra:
            summary = {**summary, **meta_extra}
        # Attach the measured index-build cost(s) for this condition so they are
        # in the transcript, not only in the console/.out log.
        if tool_key in index_builds:
            summary = {**summary, "index_build": index_builds[tool_key]}
        summaries[tool_key] = summary

    _print_summary_table(summaries)

    # Aggregated summary record for the plot script (last line of the JSONL).
    transcript.summary(cache_mode=cache_mode, max_rounds=max_rounds, tools=summaries)
    print(f"\nTranscript (JSONL) written to: {transcript.path}", flush=True)
    return summaries
