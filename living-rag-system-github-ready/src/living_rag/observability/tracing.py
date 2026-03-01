from __future__ import annotations

from functools import lru_cache
from opentelemetry import trace
from ..config import Settings

@lru_cache(maxsize=1)
def _init_phoenix(project_name: str, endpoint: str):
    # Phoenix-aware OpenTelemetry setup
    # Docs: phoenix.otel.register reads PHOENIX_COLLECTOR_ENDPOINT etc.
    from phoenix.otel import register
    register(
        project_name=project_name,
        endpoint=endpoint,
        auto_instrument=False,
        batch=True,
        set_global_tracer_provider=True,
        verbose=False,
    )

def get_tracer(settings: Settings):
    if settings.enable_tracing:
        _init_phoenix(settings.phoenix_project_name, settings.phoenix_endpoint)
    return trace.get_tracer("living-rag")
