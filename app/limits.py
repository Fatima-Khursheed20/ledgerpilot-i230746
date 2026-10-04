"""Admission control for paid endpoints: per-client rate limit + bounded concurrency queue."""
import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from time import monotonic
from fastapi import HTTPException, Request
from app.config import settings

class Admission:
    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.slots = asyncio.Semaphore(settings.max_concurrent_runs)

    @staticmethod
    def client_id(request: Request) -> str:
        forwarded = request.headers.get('x-forwarded-for', '')
        if forwarded: return forwarded.split(',')[0].strip()
        return request.client.host if request.client else 'unknown'

    def check_rate(self, request: Request):
        now, window = monotonic(), self.hits[self.client_id(request)]
        while window and now - window[0] >= 60: window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            raise HTTPException(429, 'Rate limit exceeded; retry in a minute', headers={'Retry-After': '30'})
        window.append(now)
        if len(self.hits) > 5000:       # bound memory: forget idle clients
            for key in [k for k, v in self.hits.items() if not v][:1000]: self.hits.pop(key, None)

    @asynccontextmanager
    async def slot(self):
        try:
            await asyncio.wait_for(self.slots.acquire(), settings.queue_wait_seconds)
        except TimeoutError:
            raise HTTPException(503, 'Server busy; retry shortly', headers={'Retry-After': '10'})
        try:
            yield
        finally:
            self.slots.release()
