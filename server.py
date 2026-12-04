"""Serve the static workbench and the optional local Gemini endpoint."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

PUBLIC = Path(__file__).resolve().with_name("public")
KEY = os.environ.get("GEMINI_API_KEY")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
PROVIDER_LOCK = Lock()
NEXT_CALL = 0.0


class NeuroRouteHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".py": "text/plain; charset=utf-8",
        ".wasm": "application/wasm",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC), **kwargs)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def json_response(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def list_directory(self, path):
        self.send_error(404)
        return None

    def do_GET(self):
        if urlsplit(self.path).path == "/api/status":
            self.json_response(200, {"gemini": bool(KEY), "model": MODEL if KEY else None})
        else:
            super().do_GET()

    def do_POST(self):
        global NEXT_CALL
        if urlsplit(self.path).path != "/api/gemini":
            return self.json_response(404, {"error": "Not found."})
        if not KEY:
            return self.json_response(503, {"error": "Gemini is not configured."})
        origin = self.headers.get("Origin")
        try:
            cross_origin = origin and urlsplit(origin).netloc != self.headers.get("Host")
            if self.headers.get("Sec-Fetch-Site") == "cross-site" or cross_origin:
                return self.json_response(403, {"error": "Cross-origin requests are disabled."})
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                return self.json_response(413, {"error": "Use a JSON request of up to 8 KB."})
            body = json.loads(self.rfile.read(size))
            prompt = body.get("prompt")
            timeout = min(7, max(0.001, float(body.get("timeoutMs", 7000)) / 1000))
        except (AttributeError, TypeError, ValueError, OSError):
            return self.json_response(400, {"error": "A valid JSON prompt is required."})
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 3000:
            return self.json_response(400, {"error": "Prompt must contain 1–3,000 characters."})
        if not PROVIDER_LOCK.acquire(blocking=False):
            return self.json_response(429, {"error": "A local rate limit is active."})
        try:
            if monotonic() < NEXT_CALL:
                return self.json_response(429, {"error": "A local rate limit is active."})
            NEXT_CALL = monotonic() + 2.5
            data = {
                "systemInstruction": {"parts": [{"text": "Answer briefly using general knowledge. State meaningful uncertainty. Never invent citations or Northstar policy."}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 320},
            }
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{quote(MODEL, safe='')}:generateContent"
            request = Request(url, data=json.dumps(data).encode(), headers={
                "Content-Type": "application/json", "x-goog-api-key": KEY,
            })
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
            candidates = result.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
            if not text:
                return self.json_response(502, {"error": "Gemini returned no answer."})
            self.json_response(200, {"text": text[:3500], "tokens": result.get("usageMetadata", {}).get("totalTokenCount")})
        except HTTPError as error:
            self.json_response(502, {"error": f"Gemini returned HTTP {error.code}."})
        except (URLError, TimeoutError, ValueError, TypeError):
            self.json_response(504, {"error": "Gemini was unavailable within the time budget."})
        finally:
            PROVIDER_LOCK.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the NeuroRoute workbench")
    parser.add_argument("--host", default=os.environ.get("HOST") or ("127.0.0.1" if KEY else "0.0.0.0"))
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "3000"))
    parser.add_argument("--strictPort", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    with ThreadingHTTPServer((options.host, options.port), NeuroRouteHandler) as server:
        print(f"NeuroRoute listening at http://{options.host}:{options.port}", flush=True)
        server.serve_forever()
