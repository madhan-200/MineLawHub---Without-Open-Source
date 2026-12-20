"""Set up a project-local environment, build the UI and serve MineLawHub locally."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lite", action="store_true", help="Skip PyTorch and use keyword search")
    parser.add_argument("--rebuild", action="store_true", help="Install dependencies and build again")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or 3.12.")
    mode = "lexical" if args.lite else "hybrid"
    ready = ENV / (".ready-" + mode)
    if args.rebuild or not PYTHON.exists() or not ready.exists() or not (ROOT / "frontend/build/index.html").exists():
        npm = shutil.which("npm")
        if not npm:
            parser.error("Install Node.js 22.12+ with npm, then reopen the terminal.")
        if not PYTHON.exists():
            venv.create(ENV, with_pip=True)
        dependencies = "requirements-lite.txt" if args.lite else "requirements-local.txt"
        subprocess.run([PYTHON, "-m", "pip", "install", "-r", dependencies], cwd=ROOT, check=True)
        subprocess.run([npm, "ci"], cwd=ROOT / "frontend", check=True)
        subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", check=True)
        ready.touch()

    print(f"Starting {mode} search. After startup, open http://127.0.0.1:{args.port}", flush=True)
    os.chdir(ROOT)
    os.environ["MINELAW_MODE"] = mode
    os.execv(str(PYTHON), [str(PYTHON), "-m", "uvicorn", "backend.main:app",
                           "--host", "127.0.0.1", "--port", str(args.port)])


if __name__ == "__main__":
    run()
