from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from utils.runtime import build_runtime_report


class SAHGMHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in {"/", "/health"}:
            self.send_response(404)
            self.end_headers()
            return
        payload = {"service": "sahgm-demo", "status": "ok", "runtime": build_runtime_report("auto")}
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = HTTPServer(("127.0.0.1", 8765), SAHGMHandler)
    print("SAHGM demo API listening on http://127.0.0.1:8765")
    server.serve_forever()


if __name__ == "__main__":
    main()
