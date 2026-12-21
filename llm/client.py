"""DeepSeek client (OpenAI-compatible) with an append-only JSONL episode cache (paper §5.1).

One cache record = one episode (condition x molecule x repeat): every request/response of
the episode, tool trace, usage and the parsed answer. In thinking mode the results cannot be
reproduced by re-running, so the cache is the raw experimental data: never edit it by hand.
"""

import asyncio
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path

from openai import AsyncOpenAI

import paths
from llm.config import ApiConfig


def _api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    env = paths.ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "DEEPSEEK_API_KEY":
                key = v.strip().strip("'\"")
    if not key:
        raise RuntimeError("set DEEPSEEK_API_KEY or put it in .env")
    return key


def make_client(cfg: ApiConfig) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=_api_key(),
        base_url=cfg.base_url,
        timeout=cfg.timeout_s,
        max_retries=cfg.max_retries,
    )


def episode_key(
    model: str, condition: str, mol_id: str, prompt_version: str, repeat: int, effort: str
) -> str:
    """Cache key (paper §5.1) from model, condition, molecule, prompt version, repeat, effort."""
    raw = json.dumps([model, condition, mol_id, prompt_version, repeat, effort])
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class EpisodeCache:
    """Append-only JSONL file of finished episodes, keyed by `episode_key`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self.records: dict[str, dict[str, object]] = {}
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as exc:
                        # e.g. a write cut off by a crash; appending after it would corrupt the
                        # next record too, so stop and let a person look at the file
                        raise ValueError(
                            f"{path}:{line_no}: not a complete JSON record ({exc.msg}); "
                            "inspect the file (a truncated last line is a crashed write)"
                        ) from exc
                    self.records[rec["key"]] = rec

    def __contains__(self, key: str) -> bool:
        return key in self.records

    def __iter__(self) -> Iterator[dict[str, object]]:
        return iter(self.records.values())

    async def add(self, record: dict[str, object]) -> None:
        async with self._lock:
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.records[str(record["key"])] = record
