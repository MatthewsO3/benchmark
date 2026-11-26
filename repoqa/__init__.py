"""Repository Q&A benchmark (open agent loop).

Compares retrieval tools (grep, indexed ripgrep, LSP, RAG, shell) head-to-head
on yes/no questions about a target code repository, measuring accuracy (overall
and balanced), token usage, cost and latency across an open tool-call loop. See
:mod:`repoqa.benchmark` for the entry point.
"""
import logging

#: Third-party loggers whose per-request chatter is silenced to WARNING.
_NOISY_LOGGERS = (
    "httpx", "httpx2", "openai", "httpcore", "httpcore2",
    "huggingface_hub", "sentence_transformers", "qdrant_client",
    "transformers", "urllib3", "filelock",
)


def configure_logging(*, level: int = logging.INFO) -> None:
    """Configure root logging for a benchmark run.

    Sets a concise timestamped format and quiets noisy HTTP/ML libraries so the
    console shows only the benchmark's own progress.

    :param level: Logging level for the application loggers.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
