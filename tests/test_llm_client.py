"""The HTTP client against a local stand-in for an OpenAI-compatible server (no internet needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from shiftfill.llm import ChatModel

CALLS = []


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append((self.headers.get("Authorization"), body))
        assert "urllib" not in self.headers.get("User-Agent", "").lower()
        if len(CALLS) == 1:  # first call: rate limited
            self.send_response(429)
            self.send_header("retry-after", "0")
            self.end_headers()
            return
        reply = {"choices": [{"message": {"content": 'Sure! {"shift_id": "SH001"}'}}],
                 "usage": {"prompt_tokens": 100, "completion_tokens": 10}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_client_retries_parses_and_counts(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    m = ChatModel("groq", "some-model", base_url=f"http://127.0.0.1:{srv.server_port}")
    out, u = m.chat_json("sys", "user")
    srv.shutdown()
    assert out == {"shift_id": "SH001"}  # JSON found even with extra text around it
    assert len(CALLS) == 2 and CALLS[1][0] == "Bearer test-key"
    assert CALLS[1][1]["response_format"] == {"type": "json_object"} and CALLS[1][1]["temperature"] == 0
    assert (m.usage.tokens_in, m.usage.tokens_out) == (100, 10)
    assert round(m.cost() * 1e6) == round(100 * m.price_in + 10 * m.price_out)
