"""
LLM backend — pluggable, NIM by default (problem-agnostic).

The creative agents (generation, evolution, meta-review) and the reflection critic
call an LLM; the deterministic ground truth stays in
numpy/sympy (exact evaluation), so the LLM never grades physical correctness — it only proposes and
diagnoses. Four backends as of now:

  • ollama — Free/cheap; use it to validate the whole
    tournament loop before spending on a frontier API.
  • vllm — an open model (default Qwen3.8-27B, a thinking model) served by vLLM
    on local GPUs. Structured output goes through the tools API
    (function_calling), robust even when a model's native tool-calling is flaky.
    Thinking is sent explicitly OFF unless --reasoning-effort asks for it — the
    served default did not terminate and cost every round its whole generation;
    see the vllm branch below. Set $VLLM_BASE_URL (default localhost:8000/v1);
    the api key is unused (pass anything). Intended for local, Internet-free,
    use so pair with --reuse-corpus.
  • nim — NVIDIA-hosted open models (build.nvidia.com) via the OpenAI-compatible
    endpoint at https://integrate.api.nvidia.com/v1. Same ChatOpenAI wiring as vLLM
    but with a real key ($NIM_API_KEY, an `nvapi-...` token) and NVIDIA's model ids
    (e.g. `meta/llama-3.3-70b-instruct`). Use it to run a frontier-ish open model
    without local GPUs; the capable instruct models support tool calling.
  • openrouter — one key ($OPENROUTER_API_KEY) in front of many vendors' models via
    the OpenAI-compatible endpoint at https://openrouter.ai/api/v1. Same ChatOpenAI
    wiring as vLLM/NIM; model ids are `vendor/model` slugs (e.g. `z-ai/glm-5.2`).
    Use it to A/B models from different vendors without swapping providers — every
    one of them is reached through the same OpenAI shim. The one place it is not
    like-for-like with vLLM/NIM is reasoning: OpenRouter bills thinking against
    the completion budget and a reasoning model may spend the whole budget before
    emitting a tool call, so this branch defaults thinking OFF
    (OPENROUTER_REASONING) and takes `reasoning=` to turn it back on per campaign
    — only for a model measured to terminate. It also takes `provider_pin=` to
    fix the upstream, which on this route decides both price and behaviour.

Apart from ollama, every backend here speaks the OpenAI chat-completions API,
which is what keeps `Backend` thin: a native-SDK provider would need its own
structured-output method, sampling parameters and token accounting.

`Backend` hides the per-provider differences the agents would otherwise duplicate:
the structured-output method and the cached system prefix.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import threading
import time

from langchain_core.callbacks import (BaseCallbackHandler,
                                      UsageMetadataCallbackHandler)
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

# Token accounting. Attached to every chat model built here, so it covers every
# LLM call in the system — the structured proposal/edit calls, the critic, the
# meta-review, the tool-loop turns inside create_agent, and the MCP retriever —
# without each call site having to remember to account for itself. It is
# per-process and cumulative: a --resume adds the checkpoint's total back on
# (see orchestrator._round_tokens), so the campaign figure spans allocations.
#
# The handler keys by the model id the PROVIDER reports, which is what makes a
# creative/critique split legible in the report even though both go through the
# same accumulator.
USAGE = UsageMetadataCallbackHandler()


# Per-call telemetry, written as JSONL to $MAS_CALL_LOG (unset = off, so a run
# that does not ask for it is byte-for-byte the run it was before).
#
# USAGE above answers "what did the campaign spend"; this answers "where did it
# go, and did the reasoning budget BIND" — which the aggregate cannot separate
# and which is the whole question in a --thinking-budget sweep. A model whose
# reasoning terminates on its own leaves headroom under the budget; one that
# does not comes back AT the budget on every call, and the extra depth bought
# nothing but walltime. One field here turns that from an estimate into a count.
#
# It is a CALLBACK and not another RunnableLambda beside _diagnose because
# _diagnose only sees the structured single-shot calls. The tool-loop turns
# inside create_agent (evolve, and the MCP retriever) never pass through it, and
# in a thinking round those are most of the output tokens. Attached where USAGE
# is attached, this sees every call in the system.
# A reasoning count within this many tokens of the budget is a hit. On vLLM the
# count comes from retokenizing the reasoning TEXT (_count_tokens), which can
# land a token or two off the generated ids, and the sampler's forced </think>
# is not in that text — so an exact >= budget would miss a forced stop.
BUDGET_SLACK = 16


class CallLogCallbackHandler(BaseCallbackHandler):
    """Append one JSON line per LLM call: tokens, finish_reason, latency.

    `reasoning_tokens` vs `budget` is the budget-saturation measurement;
    `finish_reason` is the other failure and a different one — `length` means
    the COMPLETION cap (the max_tokens set per role below) ran out before the
    tool call, i.e. a lost slot rather than a shallower one.

    Writes are lock-guarded because the round's calls go out through .batch(),
    which fans them across threads."""

    def __init__(self, path: str):
        self.path = path
        self.budget: int | None = None      # set by make_backend once known
        self._lock = threading.Lock()
        self._t0: dict = {}

    # Chat models report through on_chat_model_start; on_llm_start covers a
    # plain completion model (none here today) rather than silently untiming it.
    def on_chat_model_start(self, serialized, messages, *, run_id=None, **kw):
        self._t0[run_id] = time.monotonic()

    def on_llm_start(self, serialized, prompts, *, run_id=None, **kw):
        self._t0[run_id] = time.monotonic()

    def on_llm_end(self, response, *, run_id=None, tags=None, **kw):
        dt = self._elapsed(run_id)
        for batch in (response.generations or []):
            for gen in batch:
                self._write(self._record(gen, dt, tags, run_id))

    def on_llm_error(self, error, *, run_id=None, tags=None, **kw):
        self._write({"t": round(time.time(), 3), "run_id": str(run_id),
                     "role": _role_of(tags), "latency_s": self._elapsed(run_id),
                     "error": f"{type(error).__name__}: {error}"[:300]})

    def _elapsed(self, run_id) -> float | None:
        t0 = self._t0.pop(run_id, None)
        return None if t0 is None else round(time.monotonic() - t0, 2)

    def _record(self, gen, dt, tags, run_id) -> dict:
        msg = getattr(gen, "message", None)
        usage = getattr(msg, "usage_metadata", None) or {}
        meta = getattr(msg, "response_metadata", None) or {}
        info = getattr(gen, "generation_info", None) or {}
        out_tok = usage.get("output_tokens")
        reasoning = (usage.get("output_token_details") or {}).get("reasoning")
        cached = (usage.get("input_token_details") or {}).get("cache_read")
        finish = meta.get("finish_reason") or info.get("finish_reason")
        rec = {
            "t": round(time.time(), 3),
            "run_id": str(run_id),
            "role": _role_of(tags),
            "model": meta.get("model_name"),
            "finish_reason": finish,
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": out_tok,
            "reasoning_tokens": reasoning,
            "cached_input_tokens": cached,
            "tool_calls": len(getattr(msg, "tool_calls", None) or []),
            "latency_s": dt,
        }
        if dt and out_tok:
            rec["out_tok_per_s"] = round(out_tok / dt, 1)
        # `truncated` is the lost-slot signal; `budget_hit` is the saturation
        # one. They are independent: the sampler forcing </think> at the budget
        # still leaves the answer room, and finish_reason stays "stop".
        rec["truncated"] = finish == "length"
        if self.budget:
            rec["budget"] = self.budget
            rec["budget_hit"] = (reasoning is not None
                                 and reasoning >= self.budget - BUDGET_SLACK)
        return rec

    def _write(self, rec: dict) -> None:
        line = json.dumps({k: v for k, v in rec.items() if v is not None})
        try:
            with self._lock, open(self.path, "a") as fh:
                fh.write(line + "\n")
        except OSError as exc:      # telemetry must never take a campaign down
            print(f"[calllog] write failed ({exc}); disabling")
            self.path = os.devnull


def _role_of(tags) -> str | None:
    """'role:creative' tag -> 'creative'. Set on the chat model in make_backend,
    so the log separates the 32k-cap creative calls from the 16k critique ones
    without any call site having to pass anything."""
    for tag in tags or []:
        if isinstance(tag, str) and tag.startswith("role:"):
            return tag[5:]
    return None


_CALL_LOG_PATH = os.environ.get("MAS_CALL_LOG")
CALL_LOG = CallLogCallbackHandler(_CALL_LOG_PATH) if _CALL_LOG_PATH else None
CALLBACKS = [USAGE] + ([CALL_LOG] if CALL_LOG else [])

OLLAMA_MODEL = "gemma4:31b-cloud"      #  --model can pick another one
VLLM_MODEL = "Qwen/Qwen3.8-27B"      # served model id (override with --model)
VLLM_BASE_URL = "http://localhost:8000/v1"    # vLLM OpenAI server (override with $VLLM_BASE_URL)
NIM_MODEL = "z-ai/glm-5.2"     # NVIDIA NIM model id (override with --model)
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"   # NVIDIA NIM OpenAI endpoint
OPENROUTER_MODEL = "z-ai/glm-5.2"      # OpenRouter `vendor/model` slug (override with --model)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"   # OpenRouter OpenAI endpoint
# Reasoning control for OpenRouter, sent as the `reasoning` body field.
#
# On OpenRouter reasoning tokens are billed and counted against the completion
# budget, and a reasoning model thinks BEFORE it emits the tool call. Left to
# itself, glm-5.2 never got to the call: a generation prompt returned
# completion_tokens == reasoning_tokens == 16000 with zero content and
# finish_reason=length, so with_structured_output saw no tool call, returned
# None, and every slot of the round failed with "[generate] no structured output
# returned" — while still being charged for the thinking.
#
# {"max_tokens": N} does NOT fix this: it goes out on the wire correctly and the
# model ignores it (measured: 15996 reasoning tokens against a 6000 cap).
# Only the on/off switch is honoured. With thinking off, the same prompt filled
# the schema in 461 completion tokens for $0.0015 — ~80x cheaper than the
# truncated failure.
#
# That is glm-5.2's behaviour, not a law: whether thinking terminates is a
# property of the model (and of the upstream serving it), so measure it BEFORE a
# campaign spends on it. Measured on
# `openai/gpt-5.6-terra-pro` at effort=medium, against a real generation prompt,
# 3 samples: thinking stopped on its own at 5.5-6.7k
# reasoning tokens (~10% of a 64000 cap) and every call emitted its tool call.
# So this stays the DEFAULT and `reasoning=` turns thinking back on for a model
# that has been measured to terminate — never for one that has not.
OPENROUTER_REASONING = {"enabled": False}

# The reasoning efforts OpenRouter accepts in the `reasoning` body field.
OPENROUTER_EFFORTS = ("off", "minimal", "low", "medium", "high")


# Thinking control for vLLM, sent as `chat_template_kwargs` + `reasoning_effort`.
#
# OFF by default, and that is a MEASUREMENT rather than a preference. Served with
# the previous default here (enable_thinking + reasoning_effort="xhigh"),
# Qwen3.8-27B did not stop thinking: all three generation calls of a round ran
# out the max_tokens=32768 budget inside their <think> block (8.5 minutes on
# 4 A100s) and the round died 0/3 on "[generate] no structured output returned".
#
# vLLM applies the tool grammar only AFTER the reasoning block closes (the
# server's structured_outputs_config carries enable_in_reasoning=False), so a
# </think> that never arrives makes the tool call not merely absent but
# impossible. Raising max_tokens does not help — an unbounded thinking model
# expands into whatever budget it is handed, which is the same thing the
# OPENROUTER_REASONING note above measured on glm-5.2, on different hardware.
#
# "off" here is therefore a chat-template flag and not merely a lower effort,
# and the two are not the same kind of thing. Read Qwen3.8-27B's
# chat_template.jinja: enable_thinking=false emits a pre-closed "<think>\n\n</think>"
# into the prompt, so the reasoning block is shut before the first token is
# sampled and the tool grammar applies immediately — a hard structural bound.
# reasoning_effort only selects a sentence of ENGLISH ADVICE prepended to the
# system block ("Keep your thinking brief and focused..." at low), which the
# model may take or leave. So `low` reduces the risk of another 32k runaway; it
# does not bound it. Only max_tokens and enable_thinking are hard.
#
# The template also raise_exception()s on any effort outside its own three
# levels, which would 400 every call — hence VLLM_EFFORTS below rather than
# OpenRouter's set, and a ValueError at backend construction rather than a
# per-call failure once the campaign is already running.
VLLM_REASONING = {"chat_template_kwargs": {"enable_thinking": False}}

# The reasoning efforts Qwen3.8's chat template accepts (plus our own "off").
VLLM_EFFORTS = ("off", "low", "medium", "xhigh")

# Hard per-request cap on REASONING tokens, and the thing that makes thinking
# safe to turn on at all. Unlike reasoning_effort (English advice) this is
# enforced by vLLM's sampler: `thinking_token_budget` is a field on the OpenAI
# chat-completions request (entrypoints/openai/chat_completion/protocol.py ->
# SamplingParams.thinking_token_budget), and when the budget is spent the server
# FORCES the reasoning-end tokens into the stream, closing </think> whether the
# model wanted to stop or not. The tool grammar engages the moment that happens,
# so a slot that thinks too long degrades to a worse-reasoned proposal instead of
# vanishing — which is the difference between an arm that is slower and an arm
# that returns nothing.
#
# The start/end token ids are derived from the reasoning parser, so this needs
# vllm.slurm's --reasoning-parser qwen3 (already set) and nothing else: with no
# parser, ReasoningConfig never initializes the ids, ThinkingBudgetState stays
# disabled, and the budget is silently a no-op. If that ever happens the failure
# is not silent HERE — _diagnose reports finish_reason=length with the reasoning
# count, which is exactly the signature of an unenforced budget.
#
# 8192 leaves ~24k of the creative cap for the answer, against the ~500 tokens
# the schema actually needs, and costs ~2 min/call at the ~63 tok/s per
# concurrent request this node was measured at. Raise it to buy reasoning depth,
# in full knowledge that it is paid for in walltime on every call of every node.
VLLM_THINKING_BUDGET = 8192

# Room the ANSWER gets once the reasoning budget is spent, and the reason the
# per-role caps below are computed rather than constants.
#
# vLLM has no separate reasoning budget on the wire: reasoning and answer come
# out of ONE continuous generation bounded by max_tokens, and
# thinking_token_budget only decides where inside it the sampler forces
# </think>. So the two numbers are not independent — a budget >= the role's cap
# means the forced </think> lands AT max_tokens, finish_reason=length, and the
# tool grammar (which only engages after the reasoning block closes) never gets
# a token. With fixed caps of 32768 creative / 16384 critique, a
# --thinking-budget of 16384 would do that to every reflect call while the
# creative nodes carried on working: a half-dead campaign, which is harder to
# notice than a dead one.
#
# 8192 is generous against the ~500 tokens the schemas actually need (the
# no-thinking arm's calls came back at 400-2200 output tokens). Headroom that
# goes unused is not paid for — max_tokens is a ceiling, and vLLM V1 allocates
# KV blocks incrementally rather than reserving the cap up front.
VLLM_ANSWER_HEADROOM = 8192

# Per-request timeout, in seconds. Set explicitly because the openai SDK's
# default is 600s WITH 2 RETRIES, and both halves of that are wrong here.
#
# A full-budget call is not slow by accident, it is slow by construction: a
# 6-wide batch was measured to decode for 130-140s to spend an 8192-token budget,
# so doubling the budget puts a call at ~5 minutes and within sight of 600s. The
# failure that follows is the expensive kind — the SDK cannot tell "wedged" from
# "still thinking", so it abandons a call that WAS going to return and reissues
# it, and the retry is just as slow. Three attempts at ~5 min is a quarter-hour
# of 4xA100 for one slot, and the campaign log would show only a late round.
#
# 1800s is therefore not a latency target, it is the line past which a call is
# genuinely stuck rather than merely deep: ~6x a full 16k-budget call, and still
# far under a Slurm allocation.
VLLM_REQUEST_TIMEOUT = int(os.environ.get("VLLM_REQUEST_TIMEOUT", 1800))

# Must match vllm.slurm's --max-model-len. vLLM validates
# prompt_tokens + max_tokens <= max_model_len and 400s the request otherwise,
# so this is the ceiling a cap may be raised to, minus whatever the prompt needs.
VLLM_MAX_LEN = 131072


def vllm_caps(thinking: dict) -> tuple[int, int]:
    """(creative, critique) max_tokens for a vLLM backend, given the thinking body.

    Floors are the measured-sufficient no-thinking values; with a reasoning
    budget in play each is raised to cover budget + answer, so the answer always
    has somewhere to go. Raising the FLOOR is not enough — the budget is the
    thing that moves per campaign, so the cap has to follow it.

    Refuses rather than returns a cap the server will reject: a ValueError at
    backend construction costs nothing, and the alternative is finding out from
    a 400 on every call once the allocation is already running."""
    creative, critique = 32768, 16384
    budget = thinking.get("thinking_token_budget")
    if not budget:                       # thinking off, or explicitly unlimited
        return creative, critique
    need = int(budget) + VLLM_ANSWER_HEADROOM
    creative, critique = max(creative, need), max(critique, need)
    # Half the window for the completion leaves the other half for prompt + RAG
    # context; the evolve agent's tool loop is the one that grows a prompt.
    if creative > VLLM_MAX_LEN // 2:
        raise ValueError(
            f"--thinking-budget {budget} needs a {need}-token completion cap "
            f"(budget + {VLLM_ANSWER_HEADROOM} for the answer), which leaves "
            f"under half of --max-model-len {VLLM_MAX_LEN} for the prompt. "
            "Raise --max-model-len in vllm.slurm together with it, or lower the "
            "budget")
    return creative, critique


def vllm_thinking(effort: str | None, budget: int | None = VLLM_THINKING_BUDGET) -> dict:
    """--reasoning-effort / --thinking-budget -> the extra_body fields vLLM is sent.

    `budget` is ignored with thinking off (there is no reasoning to cap) and a
    non-positive budget means unlimited — which is the configuration that lost a
    whole allocation, so it has to be asked for explicitly."""
    if not effort or effort == "off":
        return copy.deepcopy(VLLM_REASONING)
    if effort not in VLLM_EFFORTS:
        raise ValueError(
            f"reasoning effort {effort!r} is not one of {', '.join(VLLM_EFFORTS)} — "
            "vLLM renders Qwen3.8's chat template, which raises on any other value "
            "and would fail every call with a 400")
    # preserve_thinking=False: the template replays a previous assistant turn's
    # <think> block into the prompt when this is on (chat_template.jinja line
    # 116). That is dead weight for the single-shot nodes, and actively
    # compounding inside the evolve agent's tool loop, where up to max_calls
    # turns each re-send every earlier turn's full reasoning — the one place a
    # thinking model's prompt grows without anything new being said.
    body = {"chat_template_kwargs": {"enable_thinking": True,
                                     "preserve_thinking": False},
            "reasoning_effort": effort}
    if budget and budget > 0:
        body["thinking_token_budget"] = int(budget)
    return body


# ── seeding ──────────────────────────────────────────────────────────────────
#
# WHY NOT JUST ChatOpenAI(seed=N). vLLM honours the OpenAI `seed` field per
# REQUEST, so one constant on the backend makes every call with an identical
# prompt return byte-identical text. That is not a harmless narrowing: the
# evolve agent's tool loop re-asks a model that has just been handed a tool
# result, and any path that re-sends an unchanged prompt would then loop on the
# same answer forever. Generation is safe today only because _slot_briefs makes
# the n prompts differ (agents.py) — a property of the prompt builder, not
# something the sampler should be relying on.
#
# So the seed is per CALL: base + a process-wide counter. Two campaigns launched
# with different --seed draw independently and each records its seed in the
# checkpoint's config, which is what a variance study needs.
#
# WHAT THIS DOES NOT BUY. Not bitwise replay. Under continuous batching vLLM's
# numerics depend on which requests happen to be decoding together, so the same
# seed and the same prompt can still diverge across runs; and the counter is
# consumed in completion order, which concurrency reorders. Seeded runs are
# independent-and-labelled, not reproducible — say so when reporting them.
_SEED_COUNTER = itertools.count()
_SEED_MODULUS = 2 ** 31 - 1        # vLLM validates the seed into int32 range

# ── reasoning-token accounting ───────────────────────────────────────────────
#
# vLLM's /v1/chat/completions does NOT report reasoning tokens: this build only
# fills usage.*.reasoning_tokens on the Responses API, so completion_tokens_
# details is absent and usage_metadata's output_token_details.reasoning stays
# None. ChatOpenAI then drops the one thing that would let us count them — the
# message's `reasoning` field (vLLM's name since it deprecated
# `reasoning_content`) — because it only keeps official OpenAI fields. Left
# there, the call log would read as "budget never bound" even when it did.
#
# So the reasoning text is taken off the raw response here and counted with the
# SERVER's own tokenizer (/tokenize, at the server root beside /v1): exact for
# the served model, no tokenizer download on the client. The count lands in
# usage_metadata where LangChain would have put a server-reported one, so
# CALL_LOG and USAGE pick it up unchanged. Retokenizing decoded text can differ
# from the generated ids by a token or two at the edges (and the sampler's
# forced </think> is not part of the text); see BUDGET_SLACK.
_TOKENIZE_TIMEOUT = 30


def _count_tokens(base_url: str, model: str, text: str) -> int | None:
    """Token count of `text` by the vLLM server at `base_url`. None on failure:
    telemetry must never take a campaign down."""
    import urllib.request

    root = base_url.rstrip("/").removesuffix("/v1")
    body = json.dumps({"model": model, "prompt": text,
                       "add_special_tokens": False}).encode()
    req = urllib.request.Request(f"{root}/tokenize", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=_TOKENIZE_TIMEOUT) as resp:
            return int(json.load(resp)["count"])
    except Exception as exc:
        print(f"[calllog] /tokenize failed ({type(exc).__name__}: {exc}); "
              f"reasoning tokens not counted for this call")
        return None


_VLLM_CHAT_CLS = None


def _vllm_chat_cls():
    """ChatOpenAI subclass for the vLLM backend.

    Stamps a distinct seed on every request when `seed_base` is set (unset, the
    payload is exactly ChatOpenAI's, so unseeded runs are unchanged), and counts
    the reasoning tokens ChatOpenAI would otherwise discard (see above).

    Built lazily and cached: langchain_openai is an optional dependency, so the
    class cannot be defined at import time."""
    global _VLLM_CHAT_CLS
    if _VLLM_CHAT_CLS is None:
        from langchain_openai import ChatOpenAI       # optional dependency

        class _VllmChatOpenAI(ChatOpenAI):
            seed_base: int | None = None

            def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
                payload = super()._get_request_payload(input_, stop=stop, **kwargs)
                if self.seed_base is not None:
                    payload["seed"] = (self.seed_base
                                       + next(_SEED_COUNTER)) % _SEED_MODULUS
                return payload

            def _create_chat_result(self, response, generation_info=None):
                result = super()._create_chat_result(response, generation_info)
                try:
                    self._count_reasoning(response, result)
                except Exception as exc:    # telemetry must never fail a call
                    print(f"[calllog] reasoning count skipped "
                          f"({type(exc).__name__}: {exc})")
                return result

            def _count_reasoning(self, response, result) -> None:
                raw = (response if isinstance(response, dict)
                       else response.model_dump(warnings=False))
                for gen, choice in zip(result.generations, raw.get("choices") or []):
                    msg = choice.get("message") or {}
                    text = msg.get("reasoning") or msg.get("reasoning_content")
                    usage = getattr(gen.message, "usage_metadata", None)
                    if usage is None:
                        continue
                    details = dict(usage.get("output_token_details") or {})
                    if details.get("reasoning") is not None:
                        continue                # the server reported it after all
                    n = (_count_tokens(str(self.openai_api_base), self.model_name, text)
                         if text else 0)
                    if n is not None:
                        details["reasoning"] = n
                        usage["output_token_details"] = details

        _VLLM_CHAT_CLS = _VllmChatOpenAI
    return _VLLM_CHAT_CLS


def openrouter_reasoning(effort: str | None) -> dict:
    """--reasoning-effort token -> the `reasoning` body field OpenRouter is sent."""
    if not effort or effort == "off":
        return dict(OPENROUTER_REASONING)
    if effort in OPENROUTER_EFFORTS:
        return {"enabled": True, "effort": effort}
    raise ValueError(f"unknown reasoning effort {effort!r} "
                     f"(use one of {', '.join(OPENROUTER_EFFORTS)})")


def _diagnose(out: dict):
    """include_raw payload -> the parsed object, or None with the REASON logged.

    Every structured call in the system funnels through here, and "the model
    emitted no tool call" has at least three causes that the agents' bare `if
    out is None` cannot tell apart: the generation was TRUNCATED before the call
    (finish_reason=length — a thinking model that never closed its <think>
    block), the model REFUSED or answered in prose (finish_reason=stop with
    content), or the call came back malformed against the schema
    (parsing_error). So the raw response is asked for and read: the cost of
    include_raw is one dict, and the return contract the callers see is the
    parsed object, or None."""
    parsed = out.get("parsed")
    if parsed is not None:
        return parsed
    raw = out.get("raw")
    meta = getattr(raw, "response_metadata", None) or {}
    usage = getattr(raw, "usage_metadata", None) or {}
    finish = meta.get("finish_reason") or "?"
    out_tok = usage.get("output_tokens")
    think = (usage.get("output_token_details") or {}).get("reasoning")
    content = getattr(raw, "content", "") or ""
    if not isinstance(content, str):     # v1 content blocks come back as a list
        content = str(content)
    why = [f"finish_reason={finish}"]
    if out_tok is not None:
        why.append(f"output_tokens={out_tok}"
                   + (f" ({think} reasoning)" if think else ""))
    if out.get("parsing_error"):
        why.append(f"parsing_error={str(out['parsing_error'])[:120]}")
    if finish == "length":
        why.append("TRUNCATED before the tool call — the completion budget ran "
                   "out mid-generation. If this is a thinking model, its "
                   "reasoning never terminated: lower --reasoning-effort (or "
                   "leave it off), which bounds it; raising max_tokens does not")
    elif content:
        why.append(f"answered in prose instead: {content[:160]!r}")
    print(f"[structured] no tool call: {'; '.join(why)}")
    return None


class Backend:
    """A chat model + the provider-specific structured-output / caching glue."""

    def __init__(self, chat, provider: str):
        self.chat = chat
        self.provider = provider

    def _fc(self, schema):
        """Tool-calling structured output, with the raw response kept for
        _diagnose. Returns a runnable with the plain contract (parsed | None),
        so `.invoke` and `.batch` at the call sites are untouched."""
        return self.chat.with_structured_output(
            schema, method="function_calling", include_raw=True
        ) | RunnableLambda(_diagnose)

    def structured(self, schema):
        # Tool calling on every provider. json_mode makes ollama/gemma wrap JSON
        # in code fences, and json_schema routes through the OpenAI Structured
        # Outputs parse endpoint, which vLLM does not implement and OpenRouter
        # does not proxy.
        return self._fc(schema)

    def system(self, text: str) -> SystemMessage:
        return SystemMessage(content=text)


def token_usage() -> dict:
    """Cumulative token usage this process, keyed by model id.

    Shape per model: input_tokens / output_tokens / total_tokens, plus the
    provider's *_token_details (cache reads, reasoning tokens) when it reports
    them — which is exactly what a cached system primer needs to be judged on.
    Copied, so a caller can hold a snapshot and diff the next one against it."""
    return copy.deepcopy(USAGE.usage_metadata)


def make_backend(role: str, provider: str = "ollama", model: str | None = None,
                 reasoning: str | None = None, provider_pin: str | None = None,
                 thinking_budget: int | None = VLLM_THINKING_BUDGET,
                 seed: int | None = None,
                 **kw) -> Backend:
    """Build a Backend for a role ('creative' | 'critique').

    `reasoning` is honoured by the openrouter and vllm branches — the two that
    serve thinking models — and ignored by the rest, which have no thinking to
    control. `thinking_budget` is vllm-only (it is a vLLM sampler feature, not
    an OpenAI-API one) and applies only when `reasoning` turned thinking on.
    `provider_pin` is openrouter-only: every other provider here is a single
    known endpoint already. `seed` is vllm-only and is a BASE, not the seed
    itself — see _vllm_chat_cls for why it is stamped per call, and for what
    it does and does not guarantee."""
    kw.setdefault("callbacks", list(CALLBACKS))
    # Carried through to the callbacks as the `tags` argument, which is what
    # lets the per-call log tell a 32k-cap creative call from a 16k critique one.
    kw.setdefault("tags", [f"role:{role}"])
    if provider == "ollama":
        chat = ChatOllama(model=model or OLLAMA_MODEL, num_ctx=16384, **kw)
        return Backend(chat, "ollama")
    if provider == "vllm":
        # Thinking on/off/effort: see VLLM_REASONING above for why OFF is the
        # default and why it is expressed as a chat-template flag.
        thinking = vllm_thinking(reasoning, thinking_budget)
        if CALL_LOG is not None:
            CALL_LOG.budget = thinking.get("thinking_token_budget")
        cap_creative, cap_critique = vllm_caps(thinking)
        # These caps are bounded by what the server is actually told to serve,
        # not by the model's headline context. vLLM's OpenAI endpoint validates
        # prompt_tokens + max_tokens <= max_model_len and 400s the request
        # otherwise, so a cap larger than vllm.slurm's --max-model-len (131072)
        # does not stretch the budget — it fails every generate and reflect
        # call before a token is produced. The checkpoint's own ceiling is
        # max_position_embeddings=262144 with no rope scaling, so the window
        # cannot simply be opened to swallow a bigger cap either.
        #
        # The floors (32k/16k) leave ~98k of the window for the prompt + RAG
        # context, and with thinking off they are headroom the answer never
        # comes near (glm-5.2 filled the same schema in 461 tokens). They are
        # NOT thinking budgets: reasoning and answer share this one continuous
        # generation, so with thinking on the cap has to cover BOTH — which is
        # what vllm_caps above computes from the budget, and why these are no
        # longer constants. See its docstring for the failure it prevents.
        # One class seeded or not: with seed_base unset its request payload is
        # ChatOpenAI's own, so unseeded runs send what they always sent. It is
        # still the subclass because it is also what counts reasoning tokens.
        seed_kw = {} if seed is None else {"seed_base": int(seed)}
        chat = _vllm_chat_cls()(
            model=model or VLLM_MODEL,
            base_url=os.environ.get("VLLM_BASE_URL", VLLM_BASE_URL),
            api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),   # vLLM ignores the key
            max_tokens=cap_creative if role == "creative" else cap_critique,
            extra_body=thinking,
            timeout=VLLM_REQUEST_TIMEOUT,
            temperature=0.7 if role == "creative" else 0.0,
            **seed_kw,
            **kw,
        )
        return Backend(chat, "vllm")
    if provider == "nim":
        from langchain_openai import ChatOpenAI       # optional dependency
        chat = ChatOpenAI(
            model=model or NIM_MODEL,
            base_url=os.environ.get("NIM_BASE_URL", NIM_BASE_URL),
            api_key=os.environ["NIM_API_KEY"],   # nvapi-... token from build.nvidia.com
            max_tokens=16000 if role == "creative" else 8000,
            temperature=0.7 if role == "creative" else 0.0,
            **kw,
        )
        return Backend(chat, "nim")
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI       # optional dependency
        thinking = openrouter_reasoning(reasoning)
        extra: dict = {"reasoning": thinking}
        if provider_pin:
            # allow_fallbacks=False so the run either uses the upstream that was
            # measured or fails loudly, instead of silently drifting to another
            # one mid-campaign. Note a pin OpenRouter cannot serve a forced tool
            # call from fails as `404 No endpoints found for <slug>`, which reads
            # like a bad model id: check the upstream's `tools` support on
            # OpenRouter's model page first.
            extra["provider"] = {"order": [provider_pin], "allow_fallbacks": False}
        # With thinking ON the budget has to cover the reasoning tokens too: they
        # are billed against the completion budget and generated BEFORE the tool
        # call, so the caps that suffice for a non-reasoning model truncate it
        # into a silent lost slot. Headroom that goes unused is not charged.
        cap_creative, cap_critique = (32000, 24000) if thinking.get("enabled") else (16000, 8000)
        chat = ChatOpenAI(
            model=model or OPENROUTER_MODEL,
            base_url=os.environ.get("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL),
            api_key=os.environ["OPENROUTER_API_KEY"],   # sk-or-... token from openrouter.ai
            max_tokens=cap_creative if role == "creative" else cap_critique,
            extra_body=extra,
            temperature=0.7 if role == "creative" else 0.0,
            **kw,
        )
        return Backend(chat, "openrouter")
    raise ValueError(
        f"unknown provider {provider!r} "
        "(use 'ollama', 'vllm', 'nim', or 'openrouter')")
