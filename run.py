#!/usr/bin/env python3
"""CheckList Studio — one-command bootstrap and launcher.

Usage (from the repository root):

    python run.py              # set up if needed, then launch backend + UI
    python run.py --no-browser # launch without opening a browser tab
    python run.py --setup-only # create .venv and install dependencies only

First run creates ``.venv`` and installs ``requirements.txt`` (including the
spaCy ``en_core_web_sm`` model). Later runs skip installation. The FastAPI
backend serves on http://localhost:8000 (docs at /docs) and the Streamlit UI
on http://localhost:8501. Press Ctrl+C to stop both.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
MARKER = VENV / ".checklist-setup-complete"


def venv_python() -> Path:
    if os.name == "nt":  # Windows
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def requirements_hash() -> str:
    return hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()


def setup_complete() -> bool:
    return (
        venv_python().exists()
        and MARKER.exists()
        and MARKER.read_text(encoding="utf-8").strip() == requirements_hash()
    )


def ensure_setup() -> Path:
    python = venv_python()
    if setup_complete():
        return python
    if not python.exists():
        print("[run.py] Creating virtual environment in .venv ...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    print("[run.py] Installing dependencies (first run only, this can take a few minutes) ...")
    subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)],
        check=True,
        cwd=ROOT,
    )
    # The spaCy model ships via requirements.txt; verify it imports, and fall
    # back to spaCy's downloader if the wheel install did not register it.
    check = subprocess.run(
        [str(python), "-c", "import en_core_web_sm"], capture_output=True
    )
    if check.returncode != 0:
        print("[run.py] Downloading spaCy model en_core_web_sm ...")
        subprocess.run(
            [str(python), "-m", "spacy", "download", "en_core_web_sm"], check=True
        )
    MARKER.write_text(requirements_hash(), encoding="utf-8")
    print("[run.py] Setup complete.")
    return python


def wait_for_health(url: str, proc: subprocess.Popen, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def wait_for_port(port: int, proc: subprocess.Popen, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch CheckList Studio (backend + UI).")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument("--setup-only", action="store_true", help="install dependencies and exit")
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument("--frontend-port", type=int, default=8501)
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        print("[run.py] Python 3.10 or newer is required.", file=sys.stderr)
        return 2

    python = ensure_setup()
    if args.setup_only:
        print(f"[run.py] Ready. Interpreter: {python}")
        return 0

    env = os.environ.copy()
    env["CHECKLIST_API_URL"] = f"http://localhost:{args.backend_port}"
    env["CHECKLIST_BACKEND"] = env.get("CHECKLIST_BACKEND", "api")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    backend = frontend = None
    try:
        print(f"[run.py] Starting FastAPI backend on http://localhost:{args.backend_port} ...")
        backend = subprocess.Popen(
            [str(python), "-m", "uvicorn", "backend.main:app",
             "--host", "127.0.0.1", "--port", str(args.backend_port)],
            cwd=ROOT, env=env,
        )
        if not wait_for_health(f"http://127.0.0.1:{args.backend_port}/health", backend):
            print("[run.py] Backend failed to start. See the output above.", file=sys.stderr)
            return 1

        print(f"[run.py] Starting Streamlit UI on http://localhost:{args.frontend_port} ...")
        frontend = subprocess.Popen(
            [str(python), "-m", "streamlit", "run", str(ROOT / "frontend" / "app.py"),
             "--server.port", str(args.frontend_port),
             "--server.headless", "true",
             "--browser.gatherUsageStats", "false"],
            # cwd=frontend so Streamlit picks up frontend/.streamlit/config.toml
            cwd=ROOT / "frontend", env=env,
        )
        if not wait_for_port(args.frontend_port, frontend):
            print("[run.py] Frontend failed to start. See the output above.", file=sys.stderr)
            return 1

        url = f"http://localhost:{args.frontend_port}"
        print(f"[run.py] CheckList Studio is running at {url}  (API docs: "
              f"http://localhost:{args.backend_port}/docs)")
        print("[run.py] Press Ctrl+C to stop.")
        if not args.no_browser:
            webbrowser.open(url)

        while True:
            if backend.poll() is not None:
                print("[run.py] Backend exited.", file=sys.stderr)
                return backend.returncode or 1
            if frontend.poll() is not None:
                print("[run.py] Frontend exited.", file=sys.stderr)
                return frontend.returncode or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[run.py] Stopping ...")
        return 0
    finally:
        stop(frontend)
        stop(backend)


if __name__ == "__main__":
    raise SystemExit(main())
