from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any


DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_URL = "http://127.0.0.1:11434/api/chat"


@dataclass
class OllamaResult:
    content: str
    elapsed_sec: float
    raw: dict[str, Any]


class OllamaClient:
    def __init__(self, *, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL) -> None:
        self.url = url
        self.model = model

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        timeout: int = 120,
        temperature: float = 0.0,
        seed: int = 8120,
        num_predict: int = 500,
        keep_alive: str = "30s",
    ) -> OllamaResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": num_predict,
            },
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = json.loads(response.read().decode("utf-8"))
        content = (raw.get("message", {}).get("content") or "").strip()
        return OllamaResult(content=content, elapsed_sec=time.perf_counter() - started, raw=raw)
