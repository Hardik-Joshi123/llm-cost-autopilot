"""Process-scoped worker telemetry with an optional private scrape listener."""

import atexit
from functools import lru_cache
from os import getpid
from threading import Thread
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from prometheus_client import CONTENT_TYPE_LATEST

from .config import TelemetryConfig
from .http import authorized
from .telemetry import Telemetry


class QuietScrape(WSGIRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


class BoundedScrapeServer(WSGIServer):
    def get_request(self):
        client, address = super().get_request()
        client.settimeout(2)
        return client, address


@lru_cache(maxsize=2)
def _process(pid: int) -> Telemetry | None:
    config = TelemetryConfig()
    if config.tracing == "off" and not config.metrics:
        return None
    runtime = Telemetry(config, role="worker")
    atexit.register(runtime.close)
    if config.worker_metrics_port is not None and runtime.metrics is not None:
        metrics = runtime.metrics

        def scrape(environ, respond):
            allowed = (environ.get("REQUEST_METHOD") == "GET" and environ.get("PATH_INFO") == "/metrics"
                       and not environ.get("QUERY_STRING")
                       and authorized(runtime, [environ.get("HTTP_AUTHORIZATION", "")]))
            respond("200 OK" if allowed else "404 Not Found",
                    [("Content-Type", CONTENT_TYPE_LATEST), ("Cache-Control", "no-store")])
            return [metrics.render() if allowed else b""]

        try:
            listener = make_server(config.worker_metrics_host, config.worker_metrics_port, scrape, server_class=BoundedScrapeServer,
                                   handler_class=QuietScrape)
        except OSError:
            runtime.export_count("unavailable", 1)
        else:
            # The listener serves the authenticated operator surface outside the task thread.
            Thread(target=listener.serve_forever, daemon=True, name="autopilot-worker-metrics").start()
            atexit.register(listener.server_close)
    return runtime


def process_telemetry() -> Telemetry | None:
    return _process(getpid())
