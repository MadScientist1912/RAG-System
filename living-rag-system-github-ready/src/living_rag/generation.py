from __future__ import annotations

import time
from dataclasses import dataclass

from .config import Settings
from .observability.tracing import get_tracer
from .observability.events import append_event

@dataclass
class SimpleGenerator:
    settings: Settings

    def generate(self, query: str, contexts: list[dict]) -> str:
        tracer = get_tracer(self.settings)
        t0 = time.time()
        with tracer.start_as_current_span("generation") as span:
            bullets = []
            for c in contexts[:5]:
                pl = c.get("payload", {}) or {}
                src = pl.get("source_path", "doc")
                bullets.append(f"- ({src}) {c.get('text','')[:240].replace('\n',' ')}")
            answer = (
                f"Query: {query}\n\n"
                "Top relevant snippets:\n"
                + "\n".join(bullets)
                + "\n\n"
                "Draft answer (extractive):\n"
                "Use the most recent policy/process above. If multiple policies conflict, follow the newest one."
            )
            gen_ms = (time.time() - t0) * 1000.0
            span.set_attribute("generation_latency_ms", gen_ms)
            append_event(self.settings, {"ts": time.time(), "type": "generate", "query": query, "generation_latency_ms": gen_ms})
            return answer
