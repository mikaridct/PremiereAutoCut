import os
import re
import sys
import logging
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

try:
    from rapidfuzz import fuzz as _rf_fuzz
    HAS_RAPIDFUZZ = True
except ImportError:
    _rf_fuzz = None
    HAS_RAPIDFUZZ = False

APP_VERSION = "6.8.0"
APP_TITLE = f"Premiere Pro Auto-Cut Builder v{APP_VERSION}"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 7860

BASE_DIR = Path(__file__).resolve().parent
PRESETS_DIR = BASE_DIR / "presets"
LOGS_DIR = BASE_DIR / "logs"
SETTINGS_PATH = BASE_DIR / "settings.json"

WIDTH = 1920
HEIGHT = 1080
EDGE_TRIM_SEC = 0.10  # Trimmed off both ends of B-roll shots to prevent flash cuts
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
NVENC_MAX_SESSIONS = 2

FPS_PRESETS = {
    "30 fps (NDF)": {"timebase": 30, "ntsc": "FALSE", "displayformat": "NDF", "rate": 30.0},
    "29.97 fps (DF)": {"timebase": 30, "ntsc": "TRUE", "displayformat": "DF", "rate": 30000.0 / 1001.0},
    "24 fps (NDF)": {"timebase": 24, "ntsc": "FALSE", "displayformat": "NDF", "rate": 24.0},
    "23.976 fps (NDF)": {"timebase": 24, "ntsc": "TRUE", "displayformat": "NDF", "rate": 24000.0 / 1001.0},
}
DEFAULT_FPS_LABEL = "30 fps (NDF)"

WHISPER_MODELS = {
    "large-v3-turbo (Fast & Accurate)": "large-v3-turbo",
    "distil-whisper-large-v3.5 (Fastest EN)": "deepdml/faster-distil-whisper-large-v3.5",
    "medium.en (Legacy EN)": "medium.en",
}
DEFAULT_WHISPER_LABEL = "large-v3-turbo (Fast & Accurate)"

VISION_MODELS = {
    "SigLIP2-SO400M-16 + TransNetV2 (Best & Faster)": {
        "arch": "ViT-SO400M-16-SigLIP2-384",
        "pretrained": "webli",
        "tag": "siglip2_so400m_16_384",
        "size": 384,
        "use_transnet": True,
        "is_siglip": True,
        "legacy_pkl": None,
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "credit_thresh": 0.11,
        "repeat_penalty": 0.06,
        "seed_margin": 0.025,
        "lead_bonus": 0.020,
        "typo_margin": 0.045,
        "intro_margin": 0.015,
    },
    "SigLIP-SO400M-14 + TransNetV2 (Legacy Cache)": {
        "arch": "ViT-SO400M-14-SigLIP-384",
        "pretrained": "webli",
        "tag": "siglip_so400m_14_384",
        "size": 384,
        "use_transnet": True,
        "is_siglip": True,
        "legacy_pkl": "broll_cache_siglip.pkl",
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "credit_thresh": 0.11,
        "repeat_penalty": 0.06,
        "seed_margin": 0.025,
        "lead_bonus": 0.020,
        "typo_margin": 0.045,
        "intro_margin": 0.015,
    },
    "OpenCLIP ViT-B-32 (Ultra Fast)": {
        "arch": "ViT-B-32",
        "pretrained": "laion2b_s34b_b79k",
        "tag": "clip_vit_b_32",
        "size": 224,
        "use_transnet": False,
        "is_siglip": False,
        "legacy_pkl": "broll_cache.pkl",
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
        "credit_thresh": 0.24,
        "repeat_penalty": 0.12,
        "seed_margin": 0.040,
        "lead_bonus": 0.035,
        "typo_margin": 0.065,
        "intro_margin": 0.025,
    },
}
DEFAULT_VISION_LABEL = "SigLIP2-SO400M-16 + TransNetV2 (Best & Faster)"

RESOLUTION_PRESETS = {
    "1080p (Recommended)": {
        "format": "bv*[height<=1080][vcodec^=avc]+ba[acodec^=mp4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "format_sort": ["res:1080", "fps", "vcodec:h264", "acodec:aac"],
    },
    "1440p": {
        "format": "bv*[height<=1440]+ba/b[height<=1440]/b",
        "format_sort": ["res:1440", "fps", "vcodec:h264", "acodec:aac"],
    },
    "Best / 4K Uncapped": {
        "format": "bv*+ba/b",
        "format_sort": ["res", "fps", "vcodec:h264", "acodec:aac"],
    },
}
DEFAULT_RESOLUTION_LABEL = "1080p (Recommended)"

RETAKE_MODES = [
    "Flag Only (Yellow Markers)",
    "Flag & Split Clip",
    "Auto-Cut Retakes (Safe - Keeps Laughs & Ad-Libs)",
    "Off",
]
DEFAULT_RETAKE_MODE = "Flag Only (Yellow Markers)"

COOKIE_OPTIONS = ["Firefox", "None", "Chrome", "Edge", "Brave", "cookies.txt"]

# ==========================================
# REGEX PATTERNS
# ==========================================
PLAY_CLIP_REGEX = re.compile(r"(?:clip@|@\s*editor\b.*?\bplay\s+clip)", re.IGNORECASE)
TS_RANGE_REGEX = re.compile(r"((?:\d{1,2}:)?\d{1,2}:\s*\d{2})\s*[-–—~]\s*((?:\d{1,2}:)?\d{1,2}:\s*\d{2})")
DOUBLE_END_TYPO_REGEX = re.compile(
    r"(?:\d{1,2}:)?\d{1,2}:\s*\d{2}\s*[-–—~]\s*(?:\d{1,2}:)?\d{1,2}:\s*\d{2}\s+(?:\d{1,2}:)?\d{1,2}:\s*\d{2}"
)
DRIVE_ID_REGEX = re.compile(r"(?:/d/|id=)([a-zA-Z0-9_-]{20,})")
YT_ID_REGEX = re.compile(r"(?:youtu\.be/|youtube\.com/(?:watch\?.*?v=|shorts/|embed/|live/))([a-zA-Z0-9_-]{11})")
EDITOR_NOTE_REGEX = re.compile(r"@\s*editor\b", re.IGNORECASE)
VO_NOTE_REGEX = re.compile(r"^@\s*vo\b", re.IGNORECASE)
DIVIDER_REGEX = re.compile(r"^[\s\-—–_=]{5,}$")
URL_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)

# Ex-Cop specific regexes
BG_CLIP_REGEX = re.compile(
    r"(?:play\s+(?:this\s+(?:portion\s+of\s+the\s+)?)?clip\s+(?:as\s+b-?roll|in\s+(?:the\s+)?background)|portion\s+of\s+the\s+clip\s+in\s+the\s+background)",
    re.IGNORECASE,
)
MUTE_CENSOR_REGEX = re.compile(r"\b(?:mute|blur|censor|bleep)\b", re.IGNORECASE)
OVERLAY_SOUND_REGEX = re.compile(
    r"from\s+((?:\d{1,2}:)?\d{1,2}:\s*\d{2}).*?overlay\s+(?:sound|audio).*?((?:\d{1,2}:)?\d{1,2}:\s*\d{2})\s*[-–—~]\s*((?:\d{1,2}:)?\d{1,2}:\s*\d{2})",
    re.IGNORECASE,
)
PRONUNCIATION_REGEX = re.compile(r"\((?!\s*\d{1,2}:)(?!\s*source\s*\))[^()]{2,45}\)", re.IGNORECASE)
EXCOP_HEADER_REGEX = re.compile(r"^(?:intro:?|case\s+\d+:?|clip\s+\d+:?|title:.*|\d+\.|\(source\))$", re.IGNORECASE)

# Laugh / chuckle / reaction protection patterns for safe VO retake cutting
LAUGH_REACTION_REGEX = re.compile(
    r"(?:\b(?:ha){2,}h?\b|\b(?:he){2,}h?\b|\b(?:hi){2,}h?\b|\b(?:ho){2,}h?\b|"
    r"\b(?:ah+a+|oh+a+|uh+a+|heh+|pff+t?|bwaha\w*|mwa?ha\w*|lol|lmao|lmfao|rofl)\b|"
    r"\b(?:laugh\w*|chuckl\w*|giggl\w*|snicker\w*|cackl\w*|wheez\w*|snort\w*|chortl\w*)\b|"
    r"\[(?:laughter|laughing|chuckles?|giggles?|sighs?|snorts?)\]|"
    r"\((?:laughter|laughing|laughs?|chuckles?|giggles?|sighs?|snorts?)\))",
    re.IGNORECASE,
)

# Common low-information filler words ignored when checking short 3-word prefix matches
FILLER_WORDS = {
    "and", "then", "the", "a", "an", "so", "but", "like", "you", "know",
    "i", "mean", "well", "um", "uh", "in", "on", "at", "to", "of", "it",
    "that", "this", "was", "were", "is", "are", "he", "she", "they", "we",
}


class PipelineCancelled(Exception):
    """Raised when the user clicks Stop mid-run."""


def check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise PipelineCancelled("Cancelled by user.")


def configure_torch() -> dict:
    """Enables TF32 Tensor Core acceleration on Ampere/Ada+ CUDA GPUs and returns hardware info."""
    info = {"cuda": False, "gpu_name": "CPU Mode", "vram_gb": 0.0, "rapidfuzz": HAS_RAPIDFUZZ}
    try:
        import torch
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            props = torch.cuda.get_device_properties(0)
            info["cuda"] = True
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024 ** 3), 1)
    except Exception:
        pass
    return info


def get_allowed_paths() -> list:
    """Returns mounted drive roots (Windows) or root so Gradio can serve output XMLs without duplicating them."""
    paths = [str(BASE_DIR)]
    if os.name == "nt":
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            drive = f"{letter}:\\"
            if os.path.exists(drive):
                paths.append(drive)
    else:
        paths.append("/")
    return paths


def setup_run_logger(prefix: str):
    """Creates a per-run logger writing both to console stdout and logs/<prefix>_YYYYMMDD_HHMMSS.log."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"{prefix}_{ts}.log"

    logger = logging.getLogger(f"autocut.{prefix}.{ts}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    def log(msg: str) -> None:
        print(msg, flush=True)
        logger.info(msg)

    def close() -> None:
        for h in list(logger.handlers):
            h.flush()
            h.close()
            logger.removeHandler(h)

    return log, close, log_path


def parse_ts_to_sec(ts: str) -> float:
    cleaned = re.sub(r"\s+", "", ts)
    parts = [int(p) for p in cleaned.split(":")]
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return float(parts[0] * 60 + parts[1])


def fmt_ts(sec: float) -> str:
    sec_i = int(round(max(0.0, sec)))
    h, rem = divmod(sec_i, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


def sec_to_frames(seconds: float, fps_rate: float = 30.0) -> int:
    return int(round(seconds * fps_rate))


def clean_word(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def text_ratio(a: str, b: str) -> float:
    """Fast normalized string similarity in [0.0, 1.0]."""
    if not a or not b:
        return 0.0
    if HAS_RAPIDFUZZ:
        return _rf_fuzz.ratio(a, b) / 100.0
    return SequenceMatcher(None, a, b).ratio()


def text_partial_ratio(short_s: str, long_s: str) -> float:
    """Fast local/substring fuzzy similarity in [0.0, 1.0] to avoid penalizing length mismatch."""
    if not short_s or not long_s:
        return 0.0
    if HAS_RAPIDFUZZ:
        return _rf_fuzz.partial_ratio(short_s, long_s) / 100.0
    if len(short_s) > len(long_s):
        short_s, long_s = long_s, short_s
    if short_s in long_s:
        return 1.0
    m = SequenceMatcher(None, short_s, long_s)
    best = 0.0
    n = len(short_s)
    for _, j, _ in m.get_matching_blocks():
        start = max(0, j - n // 2)
        window = long_s[start : start + n]
        if window:
            best = max(best, SequenceMatcher(None, short_s, window).ratio())
    return best


def get_default_settings() -> dict:
    default_cookie = "Firefox"
    return {
        # Cartoon tab
        "c_vo": "",
        "c_ep_dir": "",
        "c_cookies": default_cookie,
        "c_resolution": DEFAULT_RESOLUTION_LABEL,
        "c_fps": DEFAULT_FPS_LABEL,
        "c_show": "SpongeBob SquarePants",
        "c_hints": "SpongeBob, Mr. Krabs, Squidward, Patrick, Plankton, Mrs. Puff, Sandy, Krusty Krab, cash register, boat crash",
        "c_whisper": DEFAULT_WHISPER_LABEL,
        "c_force_en": True,
        "c_retake_mode": DEFAULT_RETAKE_MODE,
        "c_dead_air": 0.9,
        "c_pad": 0.14,
        "c_sil_db": -38,
        "c_batched": False,
        "c_vision": DEFAULT_VISION_LABEL,
        "c_multiframe": False,
        "c_conf": 0.10,
        "c_seed": 0,
        "c_ollama": True,
        "c_ollama_model": "qwen2.5:7b",
        "c_snap": True,
        "c_workers": 2,
        # Ex-Cop tab
        "e_vo": "",
        "e_dir": "",
        "e_cookies": default_cookie,
        "e_resolution": DEFAULT_RESOLUTION_LABEL,
        "e_fps": DEFAULT_FPS_LABEL,
        "e_whisper": DEFAULT_WHISPER_LABEL,
        "e_force_en": True,
        "e_retake_mode": DEFAULT_RETAKE_MODE,
        "e_dead_air": 0.9,
        "e_pad": 0.14,
        "e_sil_db": -38,
        "e_batched": False,
        "e_workers": 2,
    }
