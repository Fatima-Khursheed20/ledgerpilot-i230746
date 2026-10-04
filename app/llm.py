"""Model boundary: provider clients, provider-rate limiting, daily spend cap and cost estimates."""
import asyncio
import datetime as dt
import logging
from collections import deque
from dataclasses import dataclass
from time import monotonic
from typing import Callable, Protocol, Sequence
from langchain_core.messages import BaseMessage
from app.config import PRICES_USD_PER_MTOK, settings
from app.validation import message_text

log = logging.getLogger('arena.llm')

@dataclass
class ModelReply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None

class ModelUnavailable(Exception):
    """Provider error after bounded retries (quota, auth, network). Never retried forever."""

class ModelTimeout(Exception):
    pass

class ModelClient(Protocol):
    name: str
    async def decide(self, messages: Sequence[BaseMessage], timeout: float) -> ModelReply: ...

class CallLimiter:
    """Process-wide provider protection: requests-per-minute window plus a daily call cap."""
    def __init__(self):
        self.window: deque[float] = deque()
        self.day = dt.date.today()
        self.calls_today = 0
        self.lock = asyncio.Lock()

    def daily_remaining(self) -> int:
        if dt.date.today() != self.day:
            self.day, self.calls_today = dt.date.today(), 0
        return settings.daily_model_call_limit - self.calls_today

    async def acquire(self, deadline: float):
        while True:
            async with self.lock:
                if self.daily_remaining() <= 0:
                    raise ModelUnavailable('daily model-call limit reached')
                now = monotonic()
                while self.window and now - self.window[0] >= 60: self.window.popleft()
                rpm = settings.model_rpm_limit
                if rpm <= 0 or len(self.window) < rpm:
                    self.window.append(now)
                    self.calls_today += 1
                    return
                wait = 60 - (now - self.window[0]) + 0.05
            if monotonic() + wait > deadline:
                raise ModelTimeout('provider rate limit would exceed the time budget')
            await asyncio.sleep(wait)

LIMITER = CallLimiter()

def _is_rate_limit(exc: Exception) -> bool:
    text = f'{type(exc).__name__} {exc}'.lower()
    return '429' in text or 'resource_exhausted' in text or 'rate limit' in text or 'quota' in text

class GeminiClient:
    def __init__(self, name: str):
        from langchain_google_genai import ChatGoogleGenerativeAI
        self.name = name
        kwargs = dict(model=name, google_api_key=settings.gemini_api_key,
                      max_output_tokens=settings.max_output_tokens, response_mime_type='application/json',
                      max_retries=0, timeout=settings.model_timeout_seconds)
        if name.startswith('gemini-3'):
            # Gemini 3.x uses fixed sampling defaults; thinking is set by level (lite models do not think by default).
            if 'lite' not in name and settings.model_thinking_level:
                kwargs['thinking_level'] = settings.model_thinking_level
        else:
            kwargs['temperature'] = settings.model_temperature
            if '2.5-flash' in name and settings.model_thinking_budget >= 0:
                kwargs['thinking_budget'] = settings.model_thinking_budget
        self.llm = ChatGoogleGenerativeAI(**kwargs)

    async def decide(self, messages, timeout: float) -> ModelReply:
        deadline = monotonic() + timeout
        for attempt in range(3):
            await LIMITER.acquire(deadline)
            remaining = deadline - monotonic()
            if remaining <= 0.5: raise ModelTimeout('no time left for the model call')
            try:
                msg = await asyncio.wait_for(self.llm.ainvoke(list(messages)), remaining)
            except TimeoutError as exc:
                raise ModelTimeout('model call timed out') from exc
            except Exception as exc:
                log.warning('model error (%s) attempt=%s: %s', self.name, attempt + 1, type(exc).__name__)
                backoff = 2.0 * (attempt + 1)
                daily_quota = 'perday' in str(exc).lower().replace('_', '')
                if _is_rate_limit(exc) and not daily_quota and attempt < 2 and monotonic() + backoff < deadline - 1:
                    await asyncio.sleep(backoff)
                    continue
                raise ModelUnavailable(type(exc).__name__) from exc
            usage = getattr(msg, 'usage_metadata', None) or {}
            return ModelReply(message_text(msg.content), usage.get('input_tokens'), usage.get('output_tokens'))
        raise ModelUnavailable('provider rate limited')

class ScriptedClient:
    """Deterministic model for free tests: replays outputs (strings or callables of messages)."""
    def __init__(self, outputs: list[str | Callable[[list[BaseMessage]], str]], name: str = 'scripted'):
        self.name, self.outputs, self.seen = name, list(outputs), []
    async def decide(self, messages, timeout: float) -> ModelReply:
        self.seen.append(list(messages))
        if not self.outputs: raise ModelUnavailable('script exhausted')
        out = self.outputs.pop(0)
        text = out(list(messages)) if callable(out) else out
        return ModelReply(text, input_tokens=sum(len(message_text(m.content)) for m in messages) // 4, output_tokens=len(text) // 4)

_CLIENTS: dict[str, ModelClient] = {}

def build_client(name: str) -> ModelClient | None:
    """Only configured, allowed models can be instantiated; anything else returns None."""
    if name not in settings.model_list: return None
    if name not in _CLIENTS:
        _CLIENTS[name] = GeminiClient(name)
    return _CLIENTS[name]

def estimate_cost(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if input_tokens is None or output_tokens is None: return None
    key = max((k for k in PRICES_USD_PER_MTOK if model.removeprefix('models/').startswith(k)), key=len, default=None)
    if key is None: return None
    pin, pout = PRICES_USD_PER_MTOK[key]
    return round(input_tokens * pin / 1e6 + output_tokens * pout / 1e6, 8)
