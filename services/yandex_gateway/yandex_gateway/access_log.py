"""Журнал входящих запросов. Проверки живости не пишутся."""

import logging

from fastapi import FastAPI, Request

logger = logging.getLogger(__name__)
_BODY_LIMIT = 32000


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger("yandex_gateway").setLevel(logging.INFO)


def install_access_log(app: FastAPI) -> None:
    @app.middleware("http")
    async def log_request(request: Request, call_next):
        if request.url.path == "/health":
            return await call_next(request)
        body = _preview(await request.body(), request.headers.get("content-type", ""))
        try:
            response = await call_next(request)
        except Exception:
            logger.info("%s %s status=error body=%s", request.method, request.url.path, body)
            raise
        logger.info(
            "%s %s status=%s body=%s",
            request.method,
            request.url.path,
            response.status_code,
            body,
        )
        return response


def _preview(raw: bytes, content_type: str) -> str:
    if not raw:
        return ""
    if content_type.startswith("multipart/"):
        return f"<multipart {len(raw)} bytes>"
    text = raw.decode("utf-8", errors="replace")
    if len(text) <= _BODY_LIMIT:
        return text
    return f"{text[:_BODY_LIMIT]}... <truncated {len(text)} chars>"
