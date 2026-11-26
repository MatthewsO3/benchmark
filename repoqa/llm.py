"""Chat-completions client for the two calls the benchmark makes.

The *agent* call (call #1) runs inside the open tool-call loop: each round it
may call one tool (``parallel_tool_calls=False`` keeps it to one) or stop. It
uses the raw OpenAI SDK because this model returns its chain-of-thought in a
separate ``reasoning`` field that langchain's ``ChatOpenAI`` discards on
tool-call turns.

The *answerer* call (call #2) is a plain, tool-free completion that collapses
the gathered context into one ``yes``/``no`` word. It uses ``ChatOpenAI`` with
thinking disabled so it cannot burn its token budget inside a ``<think>`` block.
"""
import json
import time
import uuid
import logging

from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from . import config
from .usage import TokenUsage

log = logging.getLogger("repoqa.llm")

#: Substrings that mark a *retryable* transient error. These match whole error
#: signatures rather than bare words, so an unrelated message that merely
#: contains "rate" (e.g. "generate") is not retried. Covers rate limits (429),
#: server errors (5xx), and timeouts, matching what the README documents.
_RETRYABLE_MARKERS = (
    "429", "rate limit", "rate_limit", "ratelimit", "too many requests",
    "temporarily unavailable", "temporarily",
    "500", "502", "503", "504",
    "internal server error", "bad gateway", "service unavailable",
    "gateway timeout", "server error",
    "timeout", "timed out", "overloaded",
)

#: Regex for an inline ``<think>...</think>`` reasoning block some models emit
#: in the message content instead of a dedicated field.
import re as _re  # noqa: E402

_THINK_BLOCK_RE = _re.compile(r"<think>(.*?)</think>", _re.DOTALL | _re.IGNORECASE)


def _extract_reasoning(message) -> str:
    """Pull the model's reasoning trace from wherever the backend put it.

    Different OpenAI-compatible backends expose chain-of-thought differently:

    * OpenRouter uses a top-level ``reasoning`` field;
    * vLLM (e.g. the self-hosted Qwen3 server) uses ``reasoning_content`` and
      also mirrors it under ``provider_specific_fields["reasoning"]``;
    * some models emit no field and instead wrap reasoning in a ``<think>...
      </think>`` block inside ``content``.

    This checks each location in that order and returns the first non-empty
    trace, so the transcript captures reasoning regardless of backend rather
    than silently recording ``(none)``.

    :param message: The raw response message object.
    :return: The reasoning text (stripped), or ``""`` if none is present.
    """
    # 1) Dedicated fields (OpenRouter 'reasoning', vLLM 'reasoning_content').
    for attr in ("reasoning", "reasoning_content"):
        value = getattr(message, attr, None)
        if value:
            return str(value).strip()
    # 2) provider_specific_fields.reasoning (vLLM mirrors it here too).
    psf = getattr(message, "provider_specific_fields", None) or {}
    if isinstance(psf, dict) and psf.get("reasoning"):
        return str(psf["reasoning"]).strip()
    # 3) Inline <think>...</think> block in the content, if any.
    content = getattr(message, "content", None) or ""
    match = _THINK_BLOCK_RE.search(content)
    if match:
        return match.group(1).strip()
    return ""


def apply_cache_mode(system_prompt: str, cache_mode: str) -> str:
    """Return the system prompt, optionally nonce-prefixed to defeat caching.

    :param system_prompt: The base system prompt.
    :param cache_mode: ``"on"`` to keep a stable prefix (the provider may serve
        it from cache) or ``"off"`` to prepend a unique nonce so no prefix ever
        matches and no cache hit occurs.
    :return: The (possibly nonce-prefixed) system prompt.
    """
    if cache_mode == "off":
        return f"[nocache {uuid.uuid4().hex}]\n{system_prompt}"
    return system_prompt


class AgentCall:
    """Result of a single agent turn (one LLM call in the tool-call loop).

    The loop runs ONE tool call per turn: the request sets
    ``parallel_tool_calls=False`` so a compliant backend never emits more than
    one, and if a non-compliant one does, only the first is used (and a warning
    logged) — nothing is silently dropped in a way that desyncs the history.

    :param reasoning: The model's reasoning trace (empty if none returned).
    :param content: The assistant's natural-language message content for this
        turn (the written report/notes), or ``""``. Forwarded to the answerer
        and logged so the agent's prose is not lost.
    :param tool_name: Name of the tool the model called, or ``None`` if it
        chose not to call a tool (it is done).
    :param tool_args: Parsed arguments for the tool call, or ``None``.
    :param tool_call_id: Provider id of the tool call, needed to attach the
        tool result back into the message history, or ``None``.
    :param assistant_message: The raw assistant message dict to append to the
        running message history for the next round.
    :param system_prompt: The system prompt actually sent (for the transcript).
    :param usage: Token/cost accounting for the call.
    """

    def __init__(self, *, reasoning, content, tool_name, tool_args, tool_call_id,
                 assistant_message, system_prompt, usage):
        self.reasoning = reasoning
        self.content = content
        self.tool_name = tool_name
        self.tool_args = tool_args
        self.tool_call_id = tool_call_id
        self.assistant_message = assistant_message
        self.system_prompt = system_prompt
        self.usage = usage


class AnswererCall:
    """Result of the tool-free answerer call.

    :param text: The assistant's raw text output.
    :param system_prompt: The system prompt actually sent (for the transcript).
    :param context: The user context actually sent (for the transcript).
    :param usage: Token/cost accounting for the call.
    """

    def __init__(self, *, text, system_prompt, context, usage):
        self.text = text
        self.system_prompt = system_prompt
        self.context = context
        self.usage = usage


class LLMClient:
    """Reusable client for the configured chat-completions backend.

    :param max_retries: Maximum retries on rate-limit errors.
    :param base_delay: Initial back-off delay in seconds (doubled per retry).
    """

    def __init__(self, *, max_retries: int = 5, base_delay: float = 8.0):
        self.model = config.LLM_MODEL
        self.temperature = config.LLM_TEMPERATURE
        self.max_retries = max_retries
        self.base_delay = base_delay
        # Raw SDK client for the agent call (reads the `reasoning` field).
        # timeout so a hung round surfaces as an error instead of blocking.
        # max_retries=0: we own retry/backoff in _retry() so behaviour is
        # uniform across both clients and one stuck call can't silently block
        # for timeout * (SDK default 2 + 1) before surfacing.
        self._openai = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY,
                              timeout=config.LLM_TIMEOUT_S, max_retries=0)
        # Build the answerer's extra_body: on vLLM, disable thinking so the
        # answerer can't burn its whole budget inside a <think> block and return
        # a blank (which scores as wrong). OpenRouter ignores unknown keys.
        answerer_extra_body = {}
        if not config.ANSWERER_ENABLE_THINKING:
            answerer_extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        # langchain client for the answerer call (we handle retries ourselves).
        self._answerer = ChatOpenAI(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            max_retries=0,
            timeout=config.LLM_TIMEOUT_S,
            max_tokens=config.ANSWERER_MAX_TOKENS,
            extra_body=answerer_extra_body or None,
        )

    def _retry(self, operation):
        """Run ``operation`` with exponential back-off on transient errors.

        Retries rate limits (429), server errors (5xx), timeouts and overload —
        the transient failures the README promises are retried — matched against
        whole error signatures in :data:`_RETRYABLE_MARKERS` (so an unrelated
        message that merely contains a substring like "rate" in "generate" is
        NOT retried). Any other error is re-raised immediately.

        :param operation: A zero-argument callable performing the request.
        :return: Whatever ``operation`` returns on success.
        :raises Exception: Re-raises the last error if not retryable, or once
            retries are exhausted.
        """
        for attempt in range(self.max_retries + 1):
            try:
                return operation()
            except Exception as exc:  # noqa: BLE001
                message = str(exc).lower()
                retryable = any(marker in message for marker in _RETRYABLE_MARKERS)
                if not retryable or attempt == self.max_retries:
                    raise
                delay = self.base_delay * (2 ** attempt)
                log.warning("transient error (%s), retry %d/%d in %.0fs",
                            type(exc).__name__, attempt + 1, self.max_retries, delay)
                time.sleep(delay)

    def _request_agent(self, messages, tool_schemas, tool_choice):
        """Make one raw agent completion and validate the response shape.

        OpenRouter surfaces provider errors (incl. rate limits) in the response
        body with ``choices=None`` rather than an HTTP error, which would crash
        on ``response.choices[0]``. Detect that and raise so :meth:`_retry` can
        back off on rate limits or fail loudly otherwise.

        :param tool_schemas: List of OpenAI-format tool schemas to offer.
        :raises RuntimeError: If the provider returned no choices.
        """
        response = self._openai.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=config.AGENT_MAX_TOKENS,
            messages=messages,
            tools=list(tool_schemas),
            tool_choice=tool_choice,
            parallel_tool_calls=False,
            extra_body={"reasoning": {"enabled": True}, "usage": {"include": True}},
        )
        if not getattr(response, "choices", None):
            err = getattr(response, "error", None) or getattr(response, "model_extra", {})
            raise RuntimeError(f"provider returned no choices: {err}")
        return response

    def call_agent(self, *, messages, tool_schemas, tool_name, force):
        """Run one agent turn over ``messages`` and capture the reasoning.

        One LLM call in the open tool-call loop. ``force`` is normally ``False``
        (``tool_choice="auto"``), so the model may call any offered tool, call
        the shared read tool, or stop (return no tool call) to signal it is
        done. ``force=True`` pins the call to ``tool_name`` for the rare caller
        that still wants to require the primary tool on a given turn. Only
        ``tool_schemas`` are offered, so ``auto`` can never pick a tool outside
        the intended set, and ``parallel_tool_calls=False`` keeps each turn to a
        single tool call.

        :param messages: The running chat history (list of message dicts). Not
            mutated; the caller appends :attr:`AgentCall.assistant_message` and
            any tool result itself.
        :param tool_schemas: List of OpenAI-format JSON schemas (the primary
            tool, plus any shared secondary tools such as ``read_file``).
        :param tool_name: Name of the primary tool (used only when ``force``).
        :param force: Whether to force the primary tool call this round.
        :return: An :class:`AgentCall`.
        """
        tool_choice = (
            {"type": "function", "function": {"name": tool_name}} if force else "auto"
        )
        response = self._retry(lambda: self._request_agent(messages, tool_schemas, tool_choice))

        message = response.choices[0].message
        called_name, called_args, call_id = None, None, None
        # Reconstruct a minimal, replay-safe assistant message. The raw
        # model_dump() carries provider-only fields (reasoning,
        # reasoning_details, annotations) that are invalid in a request
        # message and can make the backend hang/reject on the next round.
        assistant_message = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            # One tool call per turn (parallel_tool_calls=False is requested). A
            # non-compliant backend could still return several; use the first
            # and warn rather than silently dropping the rest in a way that
            # would desync the tool-result turns the backend then expects.
            if len(message.tool_calls) > 1:
                log.warning("backend returned %d tool calls in one turn despite "
                            "parallel_tool_calls=False; using the first only",
                            len(message.tool_calls))
            call = message.tool_calls[0]
            called_name = call.function.name
            call_id = call.id
            try:
                called_args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                called_args = {}
            assistant_message["tool_calls"] = [{
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }]
        return AgentCall(
            reasoning=_extract_reasoning(message),
            content=(message.content or "").strip(),
            tool_name=called_name,
            tool_args=called_args,
            tool_call_id=call_id,
            assistant_message=assistant_message,
            system_prompt=None,
            usage=TokenUsage.from_openai_usage(response.usage),
        )

    def call_answerer(self, *, system_prompt, context, cache_mode):
        """Run the tool-free answerer and return its one-word output.

        :param system_prompt: System prompt for the answerer.
        :param context: Full user context (question + reasoning + tool output).
        :param cache_mode: ``"on"`` or ``"off"`` (see :func:`apply_cache_mode`).
        :return: An :class:`AnswererCall`.
        """
        sent_prompt = apply_cache_mode(system_prompt, cache_mode)
        messages = [
            SystemMessage(content=sent_prompt),
            HumanMessage(content=context),
        ]
        message = self._retry(lambda: self._answerer.invoke(messages))
        text = message.content if isinstance(message.content, str) else str(message.content)
        return AnswererCall(
            text=text,
            system_prompt=sent_prompt,
            context=context,
            usage=TokenUsage.from_langchain_message(message),
        )
