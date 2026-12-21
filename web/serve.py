"""Serve this folder on http://127.0.0.1:8123 with the same headers as vercel.json (they allow faster processing)."""
import functools
import http.server
import json
from pathlib import Path

HERE = Path(__file__).parent
HEADERS = json.loads((HERE / "vercel.json").read_text())["headers"][0]["headers"]


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        for h in HEADERS:
            self.send_header(h["key"], h["value"])
        super().end_headers()


http.server.ThreadingHTTPServer(("127.0.0.1", 8123), functools.partial(Handler, directory=HERE)).serve_forever()
