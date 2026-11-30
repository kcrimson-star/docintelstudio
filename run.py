"""Unified single-command launcher for DocIntel Studio (FastAPI + Web UI + optional Streamlit)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent


def _open_browser_when_ready(url: str, delay: float = 1.4) -> None:
    def _runner() -> None:
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_runner, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified launcher for Document Intelligence Agent.")
    parser.add_argument("--host", default=os.getenv("API_HOST", "127.0.0.1"), help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=int(os.getenv("API_PORT", "8000")), help="FastAPI port (default 8000)")
    parser.add_argument("--streamlit", action="store_true", help="Also launch legacy Streamlit UI on port 8501")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for development")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("  DocIntel Studio — Unified Document Intelligence Server")
    print(f"  Web Console : {url}")
    print(f"  Swagger API : {url}/docs")
    if args.streamlit:
        print("  Streamlit UI: http://127.0.0.1:8501")
    print("  MCP (stdio) : .\\.venv\\Scripts\\python.exe -m app.mcp_server.server")
    print("=" * 64)

    streamlit_proc = None
    if args.streamlit:
        env = dict(os.environ)
        env["DOC_INTEL_API_URL"] = url
        streamlit_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(ROOT / "app" / "ui" / "streamlit_app.py"),
                "--server.headless",
                "true",
                "--server.port",
                "8501",
            ],
            cwd=str(ROOT),
            env=env,
        )

    if not args.no_browser:
        _open_browser_when_ready(url)

    try:
        uvicorn.run(
            "app.api.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level="info",
        )
    finally:
        if streamlit_proc is not None and streamlit_proc.poll() is None:
            streamlit_proc.terminate()


if __name__ == "__main__":
    main()
