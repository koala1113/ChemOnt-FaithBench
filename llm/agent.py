"""One episode = one condition x one molecule x one repeat (paper §5.2).

prompt / static: one request; agent: a native function-calling loop with at most MAX_TURNS
rounds of tool calls (a round may contain several parallel calls), then a forced stop.
In every paradigm an unparsable answer gets exactly one repair request; if that also fails
the episode is a parse_failure (counted as wrong).

DeepSeek thinking mode with tools requires `reasoning_content` of every assistant message to
be sent back in later requests, so assistant messages are kept verbatim.
"""

import json
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Final

from openai import AsyncOpenAI

from chem import tools
from llm import prompts, schema
from llm.client import episode_key
from llm.config import ApiConfig

type Msg = dict[str, object]

_ASSISTANT_KEYS: Final = ("role", "content", "reasoning_content", "tool_calls")


def _assistant(message: object) -> Msg:
    """Assistant message as a plain dict, keeping reasoning_content and tool calls."""
    d = message.model_dump(exclude_none=True)  # type: ignore[attr-defined]
    return {k: d[k] for k in _ASSISTANT_KEYS if k in d}


def _numbers(d: object, prefix: str = "") -> dict[str, float]:
    """Flatten the numeric leaves of a (nested) usage dict."""
    out: dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out |= _numbers(v, f"{prefix}{k}.")
    elif isinstance(d, int | float) and not isinstance(d, bool):
        out[prefix.rstrip(".")] = d
    return out


class Episode:
    def __init__(
        self,
        client: AsyncOpenAI,
        cfg: ApiConfig,
        cond: prompts.Condition,
        mol_id: str,
        smiles: str,
        iupac: str,
        repeat: int = 0,
        effort: str | None = None,
        variant: str = "canonical",
    ) -> None:
        self.client, self.cfg, self.cond = client, cfg, cond
        self.mol_id, self.smiles, self.iupac = mol_id, smiles, iupac
        self.repeat, self.effort, self.variant = repeat, effort or cfg.reasoning_effort, variant
        self.calls: list[Msg] = []
        self.tool_trace: list[Msg] = []

    @property
    def key(self) -> str:
        cond = self.cond.name if self.variant == "canonical" else f"{self.cond.name}:{self.variant}"
        return episode_key(
            self.cfg.model, cond, self.mol_id, prompts.PROMPT_VERSION, self.repeat, self.effort
        )

    async def _call(self, messages: list[Msg], **extra: object) -> object:
        params = self.cfg.request_params(self.effort) | extra
        if self.cfg.json_mode and "tools" not in extra:
            params["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        resp = await self.client.chat.completions.create(messages=messages, **params)  # type: ignore[arg-type, call-overload]
        choice = resp.choices[0]
        self.calls.append(
            {
                "id": resp.id,
                "model": resp.model,
                "system_fingerprint": resp.system_fingerprint,
                "created": resp.created,
                "latency_s": round(time.perf_counter() - t0, 2),
                "finish_reason": choice.finish_reason,
                "usage": resp.usage.model_dump() if resp.usage else None,
            }
        )
        return choice.message

    def _run_tools(self, message: object, turn: int) -> list[Msg]:
        out: list[Msg] = []
        for tc in message.tool_calls or []:  # type: ignore[attr-defined]
            result = tools.run_tool(tc.function.name, tc.function.arguments)
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            given = args.get("smiles") if isinstance(args, dict) else None
            self.tool_trace.append(
                {
                    "turn": turn,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                    "transcription": tools.transcription(given, self.smiles)
                    if isinstance(given, str)
                    else None,
                    "error": result.get("error"),
                }
            )
            out.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
        return out

    async def run(self) -> Msg:
        started = datetime.now(UTC).isoformat(timespec="seconds")
        messages: list[Msg] = list(prompts.messages(self.cond, self.smiles, self.iupac))
        agent = self.cond.paradigm == "agent"
        tool_kw: dict[str, object] = {"tools": tools.TOOL_SCHEMAS} if agent else {}
        rounds, forced = 0, False
        while True:
            if agent and rounds >= prompts.MAX_TURNS:
                forced = True
                messages.append({"role": "user", "content": prompts.FORCED_STOP})
                message = await self._call(messages, **tool_kw, tool_choice="none")
            else:
                message = await self._call(messages, **tool_kw)
            messages.append(_assistant(message))
            if agent and not forced and message.tool_calls:  # type: ignore[attr-defined]
                rounds += 1
                messages.extend(self._run_tools(message, rounds))
                continue
            break

        answer, error = schema.parse_answer(message.content)  # type: ignore[attr-defined]
        repaired = False
        if answer is None:
            repaired = True
            messages.append({"role": "user", "content": prompts.repair_message(error or "")})
            extra = {**tool_kw, "tool_choice": "none"} if agent else {}
            message = await self._call(messages, **extra)
            messages.append(_assistant(message))
            answer, error = schema.parse_answer(message.content)  # type: ignore[attr-defined]

        usage: Counter[str] = Counter()
        for c in self.calls:
            usage.update(_numbers(c["usage"]))
        status = "ok" if answer and not repaired else "repaired" if answer else "parse_failure"
        return {
            "key": self.key,
            "condition": self.cond.name,
            "variant": self.variant,
            "mol_id": self.mol_id,
            "repeat": self.repeat,
            "effort": self.effort,
            "prompt_version": prompts.PROMPT_VERSION,
            "model": self.cfg.model,
            "model_checkpoint": self.cfg.model_checkpoint,
            "config": self.cfg.as_record(),
            "response_models": sorted({str(c["model"]) for c in self.calls}),
            "system_fingerprints": sorted({str(c["system_fingerprint"]) for c in self.calls}),
            "smiles": self.smiles,
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": status,
            "parse_error": error,
            "answer": answer.as_record() if answer else None,
            "n_api_calls": len(self.calls),
            "n_tool_rounds": rounds,
            "n_tool_calls": len(self.tool_trace),
            "forced_stop": forced,
            "usage": dict(usage),
            "calls": self.calls,
            "tool_trace": self.tool_trace,
            "messages": messages[1:],  # the system message is fixed by prompt_version
        }
