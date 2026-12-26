"""A fake OpenAI-compatible server and the transcript lines it is asked about."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

LINES = [
    {"id": 0, "start": 10.0, "end": 14.0, "text": "welcome back everyone, today we play elden ring"},
    {"id": 1, "start": 70.0, "end": 75.0, "text": "I'll be streaming tomorrow at 6 with my friend"},
    {"id": 2, "start": 130.0, "end": 136.0, "text": "my cat knocked over the plant this morning"},
]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _answer(self, content):
        self._send({"choices": [{"finish_reason": "stop", "message": {"content": content}}]})


@contextmanager
def serve(handler):
    httpd = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()
