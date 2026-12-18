import hashlib
import json
from pathlib import Path

import numpy as np

from config import DEFAULT_WHISPER_LABEL, WHISPER_MODELS, check_cancel, clean_word, fmt_ts
from pipeline.media_io import compute_rms_db, decode_audio_pcm, get_media_duration_sec


def load_whisper_model(whisper_label: str = DEFAULT_WHISPER_LABEL, log=print):
    import torch
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"
    model_id = WHISPER_MODELS.get(whisper_label, whisper_label)

    try:
        log(f"[WHISPER] Loading '{model_id}' on {device} ({compute_type})...")
        return WhisperModel(model_id, device=device, compute_type=compute_type)
    except Exception as e:
        if model_id == "large-v3-turbo":
            fallback_id = "deepdml/faster-whisper-large-v3-turbo-ct2"
            log(f"[WHISPER] Alias '{model_id}' failed ({e}); loading '{fallback_id}'...")
            return WhisperModel(fallback_id, device=device, compute_type=compute_type)
        raise


def _transcript_cache_path(vo_path: str, model_id: str, lang_tag: str, batched: bool) -> Path:
    p = Path(vo_path).resolve()
    st = p.stat()
    sig = f"{p.name}|{st.st_size}|{st.st_mtime_ns}|{model_id}|{lang_tag}|{int(batched)}"
    h = hashlib.md5(sig.encode("utf-8")).hexdigest()[:12]
    cache_dir = p.parent / ".vo_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{p.stem[:32]}_{h}.json"


def transcribe_vo_and_detect_silences(
    vo_path: str,
    dead_air_threshold: float,
    silence_db: float = -38.0,
    whisper_label: str = DEFAULT_WHISPER_LABEL,
    force_english: bool = True,
    use_batched_whisper: bool = False,
    cancel_event=None,
    log=print,
):
    """Transcribes VO (with persistent .vo_cache JSON reuse) and computes 20ms RMS dB + silence intervals."""
    check_cancel(cancel_event)
    model_id = WHISPER_MODELS.get(whisper_label, whisper_label)
    lang = "en" if force_english else None
    lang_tag = lang or "auto"
    cache_file = _transcript_cache_path(vo_path, model_id, lang_tag, use_batched_whisper)

    model = None
    words = None
    if cache_file.exists():
        try:
            words = json.loads(cache_file.read_text(encoding="utf-8"))
            log(f"[WHISPER CACHE HIT] Loaded {len(words)} words from {cache_file.name}")
        except Exception:
            words = None

    if words is None:
        model = load_whisper_model(whisper_label, log=log)
        check_cancel(cancel_event)
        transcribe_kwargs = {"word_timestamps": True, "language": lang}
        if use_batched_whisper:
            try:
                from faster_whisper import BatchedInferencePipeline
                batched = BatchedInferencePipeline(model=model)
                segments_gen, _ = batched.transcribe(vo_path, batch_size=16, **transcribe_kwargs)
            except Exception as e:
                log(f"[WHISPER] Batched pipeline unavailable ({e}), falling back to standard.")
                segments_gen, _ = model.transcribe(vo_path, vad_filter=False, **transcribe_kwargs)
        else:
            segments_gen, _ = model.transcribe(vo_path, vad_filter=False, **transcribe_kwargs)

        words = []
        for seg in segments_gen:
            check_cancel(cancel_event)
            if seg.words:
                for w in seg.words:
                    txt = w.word.strip()
                    if txt:
                        words.append({
                            "word": txt,
                            "clean": clean_word(txt),
                            "start": round(float(w.start), 4),
                            "end": round(float(w.end), 4),
                        })
        try:
            cache_file.write_text(json.dumps(words), encoding="utf-8")
            log(f"[WHISPER] Transcribed & cached {len(words)} words -> {cache_file.name}")
        except Exception:
            pass

    check_cancel(cancel_event)
    pcm = decode_audio_pcm(vo_path, sr=16000)
    vo_dur = len(pcm) / 16000.0 if len(pcm) > 0 else get_media_duration_sec(vo_path)
    rms_db = compute_rms_db(pcm, sr=16000, frame_sec=0.02)

    silences = []
    if len(rms_db) > 0:
        is_silent = rms_db < silence_db
        in_sil, s_start = False, 0
        for idx, flag in enumerate(is_silent):
            if flag and not in_sil:
                in_sil, s_start = True, idx
            elif not flag and in_sil:
                in_sil = False
                if (idx - s_start) * 0.02 >= dead_air_threshold:
                    silences.append((s_start * 0.02, idx * 0.02))
        if in_sil and (len(rms_db) - s_start) * 0.02 >= dead_air_threshold:
            silences.append((s_start * 0.02, len(rms_db) * 0.02))

    return words, silences, vo_dur, rms_db, model


def build_speech_spans_preserving_audible(silences: list, vo_dur: float, pad_sec: float) -> list[tuple[float, float]]:
    if not silences:
        return [(0.0, vo_dur)]
    spans, cursor = [], 0.0
    for s_start, s_end in silences:
        cut_end = min(vo_dur, s_start + pad_sec)
        if cut_end - cursor > 0.15:
            spans.append((cursor, cut_end))
        cursor = max(0.0, s_end - pad_sec)
    if vo_dur - cursor > 0.15:
        spans.append((cursor, vo_dur))
    return spans


def refine_aroll_cut(ep_path: str, start_s: float, end_s: float, snap_edges: bool = True, max_dur_warn: float = 45.0):
    ep_dur = get_media_duration_sec(ep_path)
    warning = None
    too_long = (max_dur_warn is not None) and ((end_s - start_s) > max_dur_warn)
    if end_s <= start_s or start_s >= ep_dur or end_s > ep_dur + 2.0 or too_long:
        warning = f"Suspicious/mistyped timestamp ({fmt_ts(start_s)}-{fmt_ts(end_s)}, file is {fmt_ts(ep_dur)})"
        safe_start = max(0.0, min(start_s, max(0.0, ep_dur - 2.0)))
        safe_end = min(ep_dur, max(safe_start + 2.0, end_s))
        return safe_start, safe_end, warning

    if not snap_edges:
        return start_s, min(end_s, ep_dur), None

    def find_quiet_edge(target_s: float, search_before: float, search_after: float) -> float:
        win_start = max(0.0, target_s - search_before)
        win_dur = min(ep_dur - win_start, search_before + search_after)
        if win_dur < 0.2:
            return target_s
        pcm = decode_audio_pcm(ep_path, start_sec=win_start, duration_sec=win_dur, sr=16000)
        db = compute_rms_db(pcm, sr=16000, frame_sec=0.05)
        if len(db) == 0:
            return target_s
        target_idx = min(len(db) - 1, max(0, int(round((target_s - win_start) / 0.05))))
        if db[target_idx] < -28.0:
            return target_s
        dist_penalty = np.abs(np.arange(len(db)) - target_idx) * 0.35
        return win_start + int(np.argmin(db + dist_penalty)) * 0.05

    new_start = find_quiet_edge(start_s, 1.5, 0.3)
    new_end = find_quiet_edge(end_s, 0.3, 1.5)
    if new_end - new_start < 1.0:
        return start_s, end_s, warning
    return new_start, min(ep_dur, new_end), warning


def refine_arolls_with_whisper(
    timeline: list,
    whisper_model,
    force_english: bool = True,
    max_pull_start: float = 2.5,
    max_ext_end: float = 4.0,
    cancel_event=None,
    log=print,
) -> None:
    """Extends Cartoon A-roll edges past mid-word or mid-sentence cuts using Faster-Whisper."""
    lang = "en" if force_english else None
    for ev in timeline:
        check_cancel(cancel_event)
        if ev["type"] != "aroll" or ev.get("ts_warning") or ev.get("invalid_ts") or not ev.get("ep_path"):
            continue
        ep_path = ev["ep_path"]
        if not Path(ep_path).exists():
            continue

        ep_dur = get_media_duration_sec(ep_path)
        st, en = ev["start"], ev["end"]
        win_start = max(0.0, st - max_pull_start - 0.5)
        win_end = min(ep_dur, en + max_ext_end + 0.5)
        if win_end - win_start < 0.5:
            continue

        pcm = decode_audio_pcm(ep_path, start_sec=win_start, duration_sec=(win_end - win_start), sr=16000)
        if len(pcm) < 1600:
            continue

        segs, _ = whisper_model.transcribe(pcm, word_timestamps=True, vad_filter=True, language=lang)
        w_list = []
        for seg in segs:
            if seg.words:
                for w in seg.words:
                    txt = w.word.strip()
                    if txt:
                        w_list.append({"word": txt, "start": win_start + w.start, "end": win_start + w.end})
        if not w_list:
            continue

        new_st, new_en = st, en
        end_idx = None
        for i, w in enumerate(w_list):
            if w["start"] < en + 0.15:
                end_idx = i
        if end_idx is not None:
            cut_mid_word = w_list[end_idx]["end"] > en
            continues_clause = (
                end_idx + 1 < len(w_list)
                and w_list[end_idx]["word"][-1:] not in ".!?"
                and (w_list[end_idx + 1]["start"] - w_list[end_idx]["end"]) < 0.35
                and w_list[end_idx + 1]["start"] <= en + 0.35
            )
            if cut_mid_word or continues_clause:
                idx = end_idx
                while idx + 1 < len(w_list):
                    if w_list[idx]["word"][-1:] in ".!?":
                        break
                    if (w_list[idx + 1]["start"] - w_list[idx]["end"]) >= 0.35:
                        break
                    if w_list[idx + 1]["end"] > en + max_ext_end:
                        break
                    idx += 1
                new_en = min(ep_dur, max(en, w_list[idx]["end"] + 0.15))

        start_idx = next((i for i, w in enumerate(w_list) if w["end"] > st - 0.15), None)
        if start_idx is not None:
            cut_mid_word = w_list[start_idx]["start"] < st
            mid_clause = (
                start_idx > 0
                and w_list[start_idx - 1]["word"][-1:] not in ".!?"
                and (w_list[start_idx]["start"] - w_list[start_idx - 1]["end"]) < 0.30
                and w_list[start_idx - 1]["end"] >= st - 0.30
            )
            if cut_mid_word or mid_clause:
                idx = start_idx
                while idx > 0:
                    if w_list[idx - 1]["word"][-1:] in ".!?":
                        break
                    if (w_list[idx]["start"] - w_list[idx - 1]["end"]) >= 0.30:
                        break
                    if w_list[idx - 1]["start"] < st - max_pull_start:
                        break
                    idx -= 1
                new_st = max(0.0, min(st, w_list[idx]["start"] - 0.12))

        if (new_en - new_st) >= 0.8:
            if abs(new_st - st) > 0.05 or abs(new_en - en) > 0.05:
                log(
                    f"[A-ROLL DIALOGUE SNAP] {Path(ep_path).name}: "
                    f"{fmt_ts(st)}-{fmt_ts(en)} -> {fmt_ts(new_st)}-{fmt_ts(new_en)}"
                )
            ev["start"] = new_st
            ev["end"] = new_en
            ev["duration"] = new_en - new_st
