"""Asynchronous HTTP transport using httpx."""

from __future__ import annotations

from typing import Any, Type

import httpx
from pydantic import BaseModel

from avala._config import ClientConfig
from avala._http import _extract_cursor, _quota_exceeded_error
from avala._pagination import CursorPage
from avala._paths import check_request_path
from avala._redaction import redact
from avala.errors import (
    AuthenticationError,
    AvalaError,
    ForbiddenError,
    NotFoundError,
    RateLimitError,
    ServerError,
    StorageWriteFrozen,
    ValidationError,
)


class AsyncHTTPTransport:
    def __init__(self, config: ClientConfig) -> None:
        self._config = config
        self._last_rate_limit: dict[str, str | None] = {
            "limit": None,
            "remaining": None,
            "reset": None,
        }
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            headers={
                "X-Avala-Api-Key": config.api_key,
                "Accept": "application/json",
            },
            timeout=config.timeout,
            # Explicit — httpx defaults to False, but a follow_redirects=True
            # regression would replay X-Avala-Api-Key on cross-host 3xx.
            follow_redirects=False,
        )

    @property
    def last_rate_limit(self) -> dict[str, str | None]:
        return dict(self._last_rate_limit)

    def _extract_rate_limit_headers(self, response: httpx.Response) -> None:
        self._last_rate_limit = {
            "limit": response.headers.get("X-RateLimit-Limit"),
            "remaining": response.headers.get("X-RateLimit-Remaining"),
            "reset": response.headers.get("X-RateLimit-Reset"),
        }

    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        check_request_path(self._client, path)
        response = await self._client.request(method, path, **kwargs)
        self._extract_rate_limit_headers(response)
        self._raise_for_status(response)
        if response.status_code == 204:
            return None
        return response.json()

    async def request_page(
        self, path: str, model_cls: Type[BaseModel], params: dict[str, Any] | None = None
    ) -> CursorPage[Any]:
        check_request_path(self._client, path)
        response = await self._client.get(path, params=params)
        self._extract_rate_limit_headers(response)
        self._raise_for_status(response)
        data = response.json()
        items = [model_cls.model_validate(item) for item in data.get("results", [])]
        next_cursor = _extract_cursor(data.get("next"))
        previous_cursor = _extract_cursor(data.get("previous"))
        return CursorPage(items=items, next_cursor=next_cursor, previous_cursor=previous_cursor)

    async def request_list(
        self, path: str, model_cls: Type[BaseModel], params: dict[str, Any] | None = None
    ) -> list[Any]:
        """Fetch an endpoint that returns a plain JSON array (no pagination wrapper)."""
        check_request_path(self._client, path)
        response = await self._client.get(path, params=params)
        self._extract_rate_limit_headers(response)
        self._raise_for_status(response)
        data = response.json()
        return [model_cls.model_validate(item) for item in data]

    async def close(self) -> None:
        await self._client.aclose()

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return

        body = None
        message = f"HTTP {response.status_code}"
        try:
            body = response.json()
            # Pentest finding sdks/s3-4 (round 3) on PR #11315: only
            # adopt ``body["detail"]`` as the exception message when
            # it's actually a string. Structured details like
            # ``{"detail": {"aws_secret_access_key": "..."}}`` would
            # otherwise become a dict-typed message and bypass redaction
            # — leaking the raw secret via ``str(exc)``. See
            # ``_http.SyncHTTPTransport._raise_for_status`` for the
            # full rationale.
            if isinstance(body, dict):
                detail = body.get("detail")
                if isinstance(detail, str):
                    message = detail
        except Exception:
            pass

        # Pentest finding sdks/s3-4 (MED, CWE-200/209). See
        # ``_http.SyncHTTPTransport._raise_for_status`` for the rationale —
        # both transports share the same redaction policy.
        message = redact(message) if isinstance(message, str) else message
        body = redact(body)

        status = response.status_code
        if status == 401:
            raise AuthenticationError(message, status, body)
        if status == 403:
            raise ForbiddenError(message, status, body)
        if status == 404:
            raise NotFoundError(message, status, body)
        if status == 429:
            retry_after = response.headers.get("Retry-After")
            raise RateLimitError(
                message,
                status,
                body,
                retry_after=float(retry_after) if retry_after else None,
            )
        if status == 409 and isinstance(body, dict) and body.get("code") == "s3_write_frozen":
            retry_after_header = response.headers.get("Retry-After")
            try:
                frozen_retry_after = float(retry_after_header) if retry_after_header else None
            except ValueError:
                frozen_retry_after = None
            raise StorageWriteFrozen(message, status, body, retry_after=frozen_retry_after)
        if status == 413:
            # Only when the body is actually shaped like a quota refusal. A 413
            # from a reverse proxy, or from any endpoint that simply got too
            # large a request, means nothing about storage — and
            # QuotaExceededError makes callers tell the user to free space or
            # ask for a bigger cap, which is misdirection for a request-size
            # problem. Anything unshaped falls through to the generic error.
            quota = _quota_exceeded_error(message, status, body)
            if quota.limit is not None or quota.used is not None:
                raise quota
        if status in (400, 422):
            details = body if isinstance(body, list) else None
            raise ValidationError(message, status, body, details=details)
        if status >= 500:
            raise ServerError(message, status, body)
        raise AvalaError(message, status, body)
