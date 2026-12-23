"""``hermes phonon install|status`` — build the external sidecar venv."""
from __future__ import annotations
import os, shutil, subprocess
from pathlib import Path

def venv_dir() -> Path:
    # Contextvar override first (WebUI scopes via hermes_constants, not
    # the env var); env var / ~/.hermes are standalone fallbacks.
    try:
        from hermes_constants import get_hermes_home
        home = Path(get_hermes_home()).expanduser()
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()
    return home / "phonon-venv"

def _uv() -> str:
    for c in (shutil.which("uv"), "/opt/homebrew/bin/uv", str(Path.home() / ".local/bin/uv")):
        if c and Path(c).is_file(): return c
    raise RuntimeError("uv is required: brew install uv (or see https://docs.astral.sh/uv)")

def setup_parser(subparser) -> None:
    subs = subparser.add_subparsers(dest="phonon_command")
    subs.add_parser("install", help="Build ~/.hermes/phonon-venv with ptts==0.10.0 (idempotent)")
    subs.add_parser("status", help="Show sidecar venv Python and ptts version")

def install(venv: Path | None = None, run=subprocess.run) -> Path:
    venv = venv or venv_dir()
    py = venv / "bin" / "python"
    if not py.is_file():
        run([_uv(), "venv", str(venv), "--python", "3.12"], check=True)
    run([_uv(), "pip", "install", "--python", str(py), "-r",
         str(Path(__file__).resolve().parent / "requirements.txt")], check=True)
    return venv

def make_handler():
    def handler(args) -> int:
        try:
            if getattr(args, "phonon_command", None) == "install":
                venv = install(); print(f"Phonon sidecar installed: {venv / 'bin' / 'python'}")
                print("Next: hermes config set tts.provider phonon")
            elif getattr(args, "phonon_command", None) == "status":
                py = venv_dir() / "bin" / "python"
                if not py.is_file(): print(f"not installed: {py}"); return 1
                out = subprocess.run([str(py), "-c",
                    "import ptts, numpy, safetensors, huggingface_hub; "
                    "print(getattr(ptts, '__version__', 'ok'))"],
                                     capture_output=True, text=True,
                                     env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
                print(f"{py}: {out.stdout.strip() or out.stderr.strip()}")
                if out.returncode != 0: return 1
            else:
                print("Usage: hermes phonon {install|status}"); return 2
        except Exception as exc: print(f"error: {exc}"); return 1
        return 0
    return handler
