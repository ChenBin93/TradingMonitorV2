#!/usr/bin/env python3
"""live_trader 监控 — 健康检查 HTTP + 持仓/风控状态上报

- /healthz: 存活探针 (200 即活)
- /status: 当前持仓/挂单/风控/统计 JSON
"""
import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

log = logging.getLogger("trader.monitor")


class Monitor:
    def __init__(self, port: int, state_getter):
        self.port = port
        self.state_getter = state_getter  # callable() -> dict
        self._srv = None
        self._thread = None

    def start(self):
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    if self.path == "/healthz":
                        body = b"ok"
                        code = 200
                    elif self.path == "/status":
                        body = json.dumps(self.server.monitor.state_getter(),
                                          ensure_ascii=False).encode()
                        code = 200
                    else:
                        body = b"not found"
                        code = 404
                except Exception as e:
                    body = json.dumps({"error": str(e)}).encode()
                    code = 500
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        HTTPServer.allow_reuse_address = True  # 重启快速复用端口 (bind 前生效)
        self._srv = HTTPServer(("0.0.0.0", self.port), H)
        self._srv.monitor = self
        self._thread = Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()
        log.info("健康检查 HTTP :%d", self.port)

    def stop(self):
        if self._srv:
            self._srv.shutdown()
