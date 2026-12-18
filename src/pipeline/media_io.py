import gc
import os
import subprocess
import threading
import urllib.parse
from pathlib import Path

import numpy as np

from config import NVENC_MAX_SESSIONS, check_cancel

_PROBE_LOCK = threading.Lock()
_DURATION_CACHE: dict = {}
_CODEC_CACHE: dict = {}
_NVENC_SEMAPHORE = threading.Semaphore(NVENC_MAX_SESSIONS)


def _file_sig(p: Path) -> tuple | None:
    try:
        st = p.stat()
        return (str(p.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def to_premiere_pathurl(filepath: str) -> str:
    abs_path = Path(filepath).resolve().as_posix()
    encoded = urllib.parse.quote(abs_path, safe="/").replace("%3A", "%3a")
    return f"file://localhost/{encoded}"


def get_media_duration_sec(filepath: str) -> float:
    p = Path(filepath)
    sig = _file_sig(p)
    if sig is not None:
        with _PROBE_LOCK:
            if sig in _DURATION_CACHE:
                return _DURATION_CACHE[sig]
    try:
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(p),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        val = float(res.stdout.strip())
    except Exception:
        val = 1800.0
    if sig is not None:
        with _PROBE_LOCK:
            _DURATION_CACHE[sig] = val
    return val


def get_video_codec(filepath: str) -> str:
    p = Path(filepath)
    sig = _file_sig(p)
    if sig is not None:
        with _PROBE_LOCK:
            if sig in _CODEC_CACHE:
                return _CODEC_CACHE[sig]
    try:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name",
            "-of", "default=noprint_wrappers=1:nokey=1", str(p),
        ]
        codec = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout.strip().lower()
    except Exception:
        codec = ""
    if sig is not None:
        with _PROBE_LOCK:
            _CODEC_CACHE[sig] = codec
    return codec


def ensure_premiere_compatible_mp4(filepath: str, cancel_event=None, log=print) -> str:
    """Transcodes VP9/AV1/MKV/WEBM into Premiere-ready H.264 MP4 via NVENC (with CPU fallback)."""
    check_cancel(cancel_event)
    p = Path(filepath)
    if not p.exists():
        return filepath

    codec = get_video_codec(str(p))
    if not codec or (codec in {"h264", "hevc", "mpeg4", "prores"} and p.suffix.lower() in {".mp4", ".mov"}):
        return str(p.resolve())

    log(f"[CODEC FIX] '{p.name}' uses '{codec}' ({p.suffix}). Converting to H.264 NVENC...")
    tmp_out = p.with_name(f"{p.stem}_h264tmp_{threading.get_ident()}.mp4")

    with _NVENC_SEMAPHORE:
        check_cancel(cancel_event)
        nvenc_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(p),
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            str(tmp_out),
        ]
        res = subprocess.run(nvenc_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not tmp_out.exists():
            check_cancel(cancel_event)
            cpu_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(p),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                str(tmp_out),
            ]
            res = subprocess.run(cpu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    if res.returncode == 0 and tmp_out.exists():
        final_p = p.with_suffix(".mp4")
        os.replace(tmp_out, final_p)
        if final_p != p and p.exists():
            p.unlink(missing_ok=True)
        log(f"[CODEC FIXED] Ready for Premiere: {final_p.name}")
        return str(final_p.resolve())

    tmp_out.unlink(missing_ok=True)
    log(f"[CODEC FIX WARNING] Could not convert {p.name}; keeping original.")
    return str(p.resolve())


def decode_audio_pcm(filepath: str, start_sec: float = None, duration_sec: float = None, sr: int = 16000) -> np.ndarray:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start_sec is not None:
        cmd += ["-ss", f"{max(0.0, start_sec):.3f}"]
    cmd += ["-i", str(filepath)]
    if duration_sec is not None:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if not res.stdout:
        return np.array([], dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32)


def compute_rms_db(pcm: np.ndarray, sr: int = 16000, frame_sec: float = 0.02) -> np.ndarray:
    hop = max(1, int(round(sr * frame_sec)))
    n_frames = len(pcm) // hop
    if n_frames <= 0:
        return np.array([], dtype=np.float32)
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    return (20.0 * np.log10(rms)).astype(np.float32)


def decode_transnet_frames_gpu(video_path: str) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-hwaccel", "cuda", "-i", video_path,
        "-vf", "scale=48:27", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not res.stdout:
        fallback = [c for c in cmd if c not in ("-hwaccel", "cuda")]
        res = subprocess.run(fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = 27 * 48 * 3
    n_frames = len(res.stdout) // frame_bytes
    if n_frames == 0:
        return np.empty((0, 27, 48, 3), dtype=np.uint8)
    return np.frombuffer(res.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, 27, 48, 3)


def decode_frames_gpu(video_path: str, sample_fps: float = 0.5) -> np.ndarray:
    vf = f"fps={sample_fps},scale=224:224:force_original_aspect_ratio=increase,crop=224:224"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-hwaccel", "cuda", "-i", video_path,
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not res.stdout:
        fallback = [c for c in cmd if c not in ("-hwaccel", "cuda")]
        res = subprocess.run(fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = 224 * 224 * 3
    n_frames = len(res.stdout) // frame_bytes
    if n_frames == 0:
        return np.empty((0, 224, 224, 3), dtype=np.uint8)
    return np.frombuffer(res.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, 224, 224, 3)


def unload_cuda(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
