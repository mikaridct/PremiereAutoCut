import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _prepend_bin_to_path() -> None:
    bin_dir = BASE_DIR / "bin"
    if bin_dir.is_dir():
        cur_path = os.environ.get("PATH", "")
        bin_str = str(bin_dir)
        if bin_str.lower() not in cur_path.lower().split(os.pathsep):
            os.environ["PATH"] = bin_str + os.pathsep + cur_path


def _ollama_alive(timeout: float = 1.2) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _find_ollama_exe() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Programs" / "Ollama" / "ollama.exe" if local_app else None,
        Path(r"C:\Program Files\Ollama\ollama.exe"),
    ]
    for c in candidates:
        if c and c.exists():
            return str(c)
    return None


def ensure_ollama_running() -> None:
    if _ollama_alive():
        return
    ollama_exe = _find_ollama_exe()
    if not ollama_exe:
        print("[OLLAMA] Not installed on this PC — AI rewrite will fall back to raw VO text.", flush=True)
        return
    print(f"[OLLAMA] Starting background server ({ollama_exe})...", flush=True)
    try:
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
        subprocess.Popen(
            [ollama_exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
        for _ in range(16):
            time.sleep(0.5)
            if _ollama_alive(timeout=1.0):
                print("[OLLAMA] Server is ready on http://127.0.0.1:11434.", flush=True)
                return
        print("[OLLAMA] Started process, still warming up in the background.", flush=True)
    except Exception as e:
        print(f"[OLLAMA] Could not auto-start Ollama ({e}). You can launch it from the Start Menu.", flush=True)


def main() -> None:
    os.chdir(BASE_DIR)
    sys.path.insert(0, str(BASE_DIR))
    _prepend_bin_to_path()
    ensure_ollama_running()

    from app import main as app_main
    app_main()


if __name__ == "__main__":
    main()
