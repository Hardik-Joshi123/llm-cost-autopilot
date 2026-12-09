"""Establish correlation before HTTP request validation and dispatch."""

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from anyio import CancelScope

from llm_cost_router.api.errors import unhandled_exception_handler
from llm_cost_router.core.request_context import RequestContext, correlation_id, current_request
from llm_cost_router.observability.telemetry import correlate


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        context = RequestContext(
            request_id=correlation_id(headers.getlist("x-request-id")),
            trace_id=correlation_id(headers.getlist("x-trace-id")),
        )
        scope.setdefault("state", {})["request_context"] = context
        token = current_request.set(context)
        correlate(request=context.request_id, trace_id=context.trace_id)
        started = False
        status: int | None = None
        stream = False
        delivery = "unknown"
        disconnected = False
        partial = False

        async def receive_observed() -> Message:
            nonlocal disconnected
            event = await receive()
            if event["type"] == "http.disconnect":
                disconnected = True
            return event

        async def send_correlated(message: Message) -> None:
            nonlocal started, status, stream, delivery, partial
            if message["type"] == "http.response.start":
                started = True
                response_headers = MutableHeaders(scope=message)
                response_headers["x-request-id"] = context.request_id
                response_headers["x-trace-id"] = context.trace_id
                if hints := scope["state"].get("quality_headers"):
                    for name, value in hints.items():
                        response_headers[name] = value
                status = message["status"]
                stream = response_headers.get("content-type", "").startswith("text/event-stream")
            try:
                await send(message)
            except Exception:
                delivery = "failed"
                raise
            if scope["state"].get("quality_delivery") is not None or scope["state"].get("learning_delivery") is not None:
                if message["type"] == "http.response.start" and stream:
                    delivery = "sse_started"
                elif message["type"] == "http.response.body":
                    body = message.get("body", b"")
                    if stream and body.startswith(b"event: delta"):
                        delivery = "sse_partial"
                        partial = True
                    elif stream and body.startswith(b"event: final"):
                        delivery = "sse_terminal"
                    elif not stream and not message.get("more_body"):
                        delivery = "json_sent" if status is not None and 200 <= status < 300 else "failed"

        try:
            await self.app(scope, receive_observed, send_correlated)
        except Exception as exc:
            # Starlette's outer server-error middleware runs after our context
            # has reset. Render the existing safe error within the context.
            response = await unhandled_exception_handler(Request(scope, receive), exc)
            if started:
                raise RuntimeError("Request failed after the response started.") from None
            await response(scope, receive, send_correlated)
        finally:
            try:
                if observer := scope["state"].get("quality_delivery"):
                    final = "disconnected" if disconnected and delivery not in ("json_sent", "sse_terminal") else delivery
                    with CancelScope(shield=True):
                        await observer(final, status)
                if learning_observer := scope["state"].get("learning_delivery"):
                    final = "disconnected" if disconnected and delivery not in ("json_sent", "sse_terminal") else delivery
                    with CancelScope(shield=True):
                        await learning_observer(final, partial and final != "sse_terminal")
            finally:
                current_request.reset(token)
