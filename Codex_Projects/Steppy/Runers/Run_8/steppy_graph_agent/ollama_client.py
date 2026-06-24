from __future__ import annotations

import json
import time
import urllib.request
from typing import Any


class OllamaClient:
    def __init__(self, *, url: str = "http://127.0.0.1:11434/api/chat", model: str = "gemma4:e2b") -> None:
        self.url = url
        self.model = model

    def chat(self, prompt: str, *, timeout: int = 60, temperature: float = 0.0) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": temperature},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body.get("message", {}).get("content", "")
        return {"content": content, "latency_sec": time.perf_counter() - started, "raw": body}

