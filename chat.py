"""One loopback-only chat page per running model. Never give the browser the runtime key."""
import html
import http.client
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast


def messages(turns):
    # Only accept local image data, never a URL or path for the runtime to fetch.
    if not isinstance(turns, list) or not turns or len(turns) % 2 == 0:
        raise ValueError
    result = []
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict) or not isinstance(turn.get("text"), str):
            raise TypeError
        content = turn["text"]
        if image := turn.get("image"):
            if i % 2 or not isinstance(image, str) or not image.startswith((
                    "data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")):
                raise ValueError
            content = [{"type": "text", "text": content}, {"type": "image_url", "image_url": {"url": image}}]
        result.append({"role": "assistant" if i % 2 else "user", "content": content})
    return result


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def setup(self):
        super().setup()
        self.chat = cast(Chat, self.server)

    def log_message(self, format, *args):
        pass  # The session URL is private.

    def allowed(self):
        return (self.headers.get("Host") == self.chat.host and self.path == self.chat.path
                and not self.chat.closed)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; img-src data:; connect-src 'self'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(self.chat.page)

    def do_POST(self):
        if (not self.allowed() or self.headers.get("Origin") != "http://" + self.chat.host
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 32 * 1024 * 1024:
                return self.send_error(413)
            turns = messages(json.loads(self.rfile.read(length)))
        except (TypeError, ValueError, RecursionError):
            return self.send_error(400)
        if self.chat.closed:
            return self.send_error(410)
        body = json.dumps({"model": self.chat.model, "messages": turns, "stream": True})
        headers = {"Content-Type": "application/json"}
        if self.chat.key:
            headers["Authorization"] = f"Bearer {self.chat.key}"
        # Direct connection, no environment proxy or redirects. Only this endpoint is exposed.
        conn = http.client.HTTPConnection("127.0.0.1", self.chat.port, timeout=300)
        try:
            conn.request("POST", "/v1/chat/completions", body, headers)
            with conn.getresponse() as reply:
                self.send_response(502 if 300 <= reply.status < 400 else reply.status)
                self.send_header("Content-Type", "text/event-stream" if reply.status == 200 else "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                while not self.chat.closed and (chunk := reply.read1(65536)):
                    self.wfile.write(chunk)
        except (OSError, http.client.HTTPException):
            # A closed stream (including Stop) also closes the model request.
            self.close_connection = True
        finally:
            conn.close()


class Chat(ThreadingHTTPServer):
    def __init__(self, srv):
        self.port, self.model, self.key = int(srv["port"]), srv["health"]["model"], srv.get("key")
        self.since = srv.get("since")
        label = f"{srv['label']} · {srv['runtime']}"
        page = Path(__file__).with_name("chat.html").read_text(encoding="utf-8")
        images = "hidden" if srv["health"].get("images") is False else ""
        self.page = page.replace("{{images}}", images).replace("{{model}}", html.escape(label)).encode()
        super().__init__(("127.0.0.1", 0), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.path = "/" + secrets.token_urlsafe(24)
        self.url = "http://" + self.host + self.path
        self.closed = False
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def matches(self, srv):
        # A busy server can miss a health poll. Don't discard the conversation on a timeout.
        health = srv.get("health")
        return (srv.get("source") and srv.get("since") == self.since and srv.get("port") == self.port
                and (not health or health.get("model") == self.model))

    def close(self):
        self.closed = True
        self.shutdown()
        self.server_close()
