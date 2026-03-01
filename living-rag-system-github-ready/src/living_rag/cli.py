from __future__ import annotations

import subprocess
from pathlib import Path

import typer
from rich import print

from .config import get_settings
from .ingest.pipeline import ingest_incremental
from .ingest.watcher import watch_source

app = typer.Typer(help="Living RAG CLI")

@app.command()
def ingest(source: Path = typer.Option(None, help="Folder to ingest (markdown/text)")):
    settings = get_settings()
    src = (source or settings.source_path).resolve()
    res = ingest_incremental(settings, src)
    print({"status": "ok", **res.__dict__})

@app.command()
def watch(source: Path = typer.Option(None, help="Folder to watch")):
    settings = get_settings()
    src = (source or settings.source_path).resolve()
    print(f"[bold]Watching[/bold]: {src}")
    watch_source(settings, src)

@app.command("watch-git")
def watch_git(repo: Path = typer.Option(..., help="Local git repo path (e.g., a cloned GitHub wiki)"), poll_s: float = 5.0):
    """Watch a local git repo and re-ingest on new commits."""
    from .ingest.git_watch import watch_git_repo
    settings = get_settings()
    print(f"[bold]Watching git repo[/bold]: {repo} (poll {poll_s}s)")
    watch_git_repo(settings, repo, poll_s=poll_s)

@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    import uvicorn
    uvicorn.run("living_rag.api.app:app", host=host, port=port, reload=False)

@app.command()
def dashboard(port: int = 8501):
    subprocess.run(["streamlit", "run", "apps/dashboard.py", "--server.port", str(port)], check=False)

@app.command("docker-up")
def docker_up():
    subprocess.run(["docker", "compose", "up", "-d"], check=False)

@app.command("docker-down")
def docker_down():
    subprocess.run(["docker", "compose", "down"], check=False)
