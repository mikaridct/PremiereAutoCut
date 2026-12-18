import json
import re
from pathlib import Path
from config import PRESETS_DIR, SETTINGS_PATH, get_default_settings


PRESET_FIELDS = [
    "c_ep_dir", "c_cookies", "c_resolution", "c_fps",
    "c_show", "c_hints", "c_whisper", "c_force_en",
    "c_retake_mode", "c_dead_air", "c_pad", "c_sil_db",
    "c_batched", "c_vision", "c_multiframe", "c_conf",
    "c_seed", "c_ollama", "c_ollama_model", "c_snap", "c_workers",
]


def load_settings() -> dict:
    defaults = get_default_settings()
    if not SETTINGS_PATH.exists():
        return defaults
    try:
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            defaults.update(stored)
    except Exception:
        pass
    return defaults


def save_settings(updates: dict) -> None:
    current = load_settings()
    current.update(updates)
    try:
        SETTINGS_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    except Exception:
        pass


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\- ]+", "", (name or "").strip()).strip()
    return re.sub(r"\s+", "_", slug)[:48]


def list_presets() -> list:
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.stem for p in PRESETS_DIR.glob("*.json"))


def load_preset(name: str) -> dict | None:
    if not name:
        return None
    path = PRESETS_DIR / f"{_slugify(name)}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_preset(name: str, values: dict) -> tuple[bool, str, list]:
    slug = _slugify(name)
    if not slug:
        return False, "Enter a preset name first.", list_presets()
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {k: values[k] for k in PRESET_FIELDS if k in values}
    (PRESETS_DIR / f"{slug}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return True, f"Saved preset '{slug}'.", list_presets()


def delete_preset(name: str) -> tuple[bool, str, list]:
    slug = _slugify(name)
    path = PRESETS_DIR / f"{slug}.json"
    if slug and path.exists():
        path.unlink(missing_ok=True)
        return True, f"Deleted preset '{slug}'.", list_presets()
    return False, "Select an existing preset to delete.", list_presets()
