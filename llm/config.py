"""Experiment configuration for the DeepSeek API (paper §5.1).

Facts from the official API docs (checked 2026-12-16):
  * OpenAI-compatible endpoint; the only model name is the alias `deepseek-flash`, served by
    DeepSeek-V4.1-Flash-1214 since 2026-12-14 (no dated name to pin).
  * Thinking mode: extra_body {"thinking": {"type": "enabled"}}; reasoning_effort low/high/max.
    "none" in this project = thinking disabled.
  * In thinking mode `temperature` is ignored; `top_p` is effective in 0.95-1.0.

The API key is read from the environment variable DEEPSEEK_API_KEY or from .env at the
repository root (git-ignored). Every cache record stores the full config it was run with.
"""

from dataclasses import asdict, dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class ApiConfig:
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    model_checkpoint: str = "DeepSeek-V4.1-Flash-1214"  # documented checkpoint at run time
    thinking: bool = True
    reasoning_effort: str = "low"  # low / high / max; "none" disables thinking
    top_p: float = 1.0  # thinking mode only
    max_tokens: int = 32_768
    json_mode: bool = False  # response_format json_object (non-tool requests)
    timeout_s: float = 600.0
    max_retries: int = 6  # SDK retries 429 / 5xx / connection errors with backoff
    concurrency: int = 64

    def request_params(self, effort: str | None = None) -> dict[str, object]:
        """Sampling/thinking parameters of a chat.completions request."""
        effort = effort or self.reasoning_effort
        thinking = self.thinking and effort != "none"
        params: dict[str, object] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
        }
        if thinking:
            params["reasoning_effort"] = effort
            params["top_p"] = self.top_p
        return params

    def as_record(self) -> dict[str, object]:
        return asdict(self)


CONFIG: Final = ApiConfig()
