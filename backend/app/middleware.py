"""Production middleware: sliding-window rate limiting and request tracing."""

from __future__ import annotations

import logging
import time
import uuid
from collections import defaultdict, deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("panini")


class RateLimitAndTraceMiddleware(BaseHTTPMiddleware):
    """Adds X-Request-ID, X-Process-Time-Ms, and per-IP sliding-window rate limiting on /api/*."""

    def __init__(self, app, rpm: int = 120) -> None:
        super().__init__(app)
        self.rpm = rpm
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._calls = 0

    def _client_key(self, request: Request) -> str:
        xff = request.headers.get("X-Forwarded-For")
        if xff:
            return xff.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        t0 = time.perf_counter()

        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            client_ip = self._client_key(request)
            now = time.time()
            window = self._hits[client_ip]
            while window and now - window[0] > 60.0:
                window.popleft()
            if len(window) >= self.rpm:
                retry_after = max(1, int(60.0 - (now - window[0])))
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                    headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
                )
            window.append(now)

            self._calls += 1
            if self._calls % 200 == 0:
                stale = [k for k, q in self._hits.items() if not q or (now - q[-1] > 120.0)]
                for k in stale:
                    del self._hits[k]

        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response
