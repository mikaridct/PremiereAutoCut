import html
import threading
import time
from collections import deque
from pathlib import Path

import gradio as gr

from config import FPS_PRESETS, PipelineCancelled, check_cancel, setup_run_logger
from pipeline.aligner import align_timeline_monotonic, process_vo_retakes
from pipeline.audio_vo import (
    build_speech_spans_preserving_audible,
    load_whisper_model,
    refine_arolls_with_whisper,
    transcribe_vo_and_detect_silences,
)
from pipeline.downloader import resolve_all_media
from pipeline.llm_rewriter import rewrite_beats_with_ollama
from pipeline.media_io import unload_cuda
from pipeline.parsers import parse_cartoon_docx, parse_excop_docx
from pipeline.vision_broll import index_and_match_broll
from pipeline.xml_builder import build_premiere_xml
from settings_store import save_settings

_CANCEL_EVENT = threading.Event()

CARTOON_STAGES = [
    "Parse Script",
    "Download Media",
    "Whisper VO",
    "Align & Retakes",
    "Ollama Rewrite",
    "Vision B-Roll",
    "Export XML",
]

EXCOP_STAGES = [
    "Parse Script",
    "Download Media",
    "Whisper VO",
    "Align & Retakes",
    "Export XML",
]


def request_cancel() -> str:
    _CANCEL_EVENT.set()
    return "[STOP] Cancel requested — halting cleanly after the current chunk/step..."


def _fmt_elapsed(sec: float) -> str:
    sec_i = int(max(0.0, sec))
    h, rem = divmod(sec_i, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _fps_tag(fps_label: str) -> str:
    cfg = FPS_PRESETS.get(fps_label)
    if not cfg:
        return "30fps"
    r = cfg["rate"]
    return f"{int(r)}fps" if abs(r - round(r)) < 0.01 else f"{r:.3f}fps".replace(".", "_")


def _render_card(
    stages: list[str],
    stage_idx: int,
    overall_frac: float,
    sub_frac: float | None,
    headline: str,
    detail: str,
    elapsed_sec: float,
    status: str,
) -> str:
    pct = max(0.0, min(100.0, overall_frac * 100.0))
    fill_cls = {
        "idle": "pf-idle",
        "running": "pf-run",
        "done": "pf-done",
        "cancelled": "pf-warn",
        "error": "pf-err",
    }.get(status, "pf-run")
    dot_cls = {
        "idle": "pdot-idle",
        "running": "pdot-run",
        "done": "pdot-done",
        "cancelled": "pdot-warn",
        "error": "pdot-err",
    }.get(status, "pdot-run")

    pills = []
    for i, label in enumerate(stages):
        esc_lbl = html.escape(label)
        if status == "done" or i < stage_idx:
            pills.append(f'<span class="spill sp-done">&#10003; {esc_lbl}</span>')
        elif i == stage_idx and status == "running":
            pills.append(f'<span class="spill sp-active">&#9679; {esc_lbl}</span>')
        elif i == stage_idx and status == "error":
            pills.append(f'<span class="spill sp-err">&#10005; {esc_lbl}</span>')
        elif i == stage_idx and status == "cancelled":
            pills.append(f'<span class="spill sp-warn">&#9632; {esc_lbl}</span>')
        else:
            pills.append(f'<span class="spill sp-pend">{i + 1}. {esc_lbl}</span>')

    sub_html = ""
    if sub_frac is not None and status == "running":
        spct = max(0.0, min(100.0, sub_frac * 100.0))
        sub_html = (
            f'<div class="sub-track"><div class="sub-fill" style="width:{spct:.1f}%"></div></div>'
        )

    elapsed_txt = _fmt_elapsed(elapsed_sec) if status != "idle" else "00:00"
    pct_txt = f"{pct:.1f}%" if status != "idle" else "Ready"

    return f"""
    <div class="prog-card">
      <div class="prog-top">
        <div class="prog-title"><span class="pdot {dot_cls}"></span>{html.escape(headline)}</div>
        <div class="prog-meta">
          <span class="prog-elapsed">Elapsed {elapsed_txt}</span>
          <span class="prog-pct">{pct_txt}</span>
        </div>
      </div>
      <div class="prog-track"><div class="prog-fill {fill_cls}" style="width:{pct:.1f}%"></div></div>
      {sub_html}
      <div class="prog-detail">{html.escape(detail)}</div>
      <div class="stage-pills">{"".join(pills)}</div>
    </div>
    """


def idle_progress_html(mode: str = "cartoon") -> str:
    stages = CARTOON_STAGES if mode == "cartoon" else EXCOP_STAGES
    return _render_card(
        stages=stages,
        stage_idx=-1,
        overall_frac=0.0,
        sub_frac=None,
        headline="Idle — Waiting to start",
        detail="Select your script, voiceover, and media folder, then click Generate.",
        elapsed_sec=0.0,
        status="idle",
    )


class ProgressTracker:
    """Thread-safe live progress + rolling log buffer rendered into a single HTML card."""

    def __init__(self, stages: list[str], file_log=None):
        self.stages = stages
        self._file_log = file_log
        self._lock = threading.Lock()
        self.start_time = time.perf_counter()
        self.stage_idx = 0
        self.overall_frac = 0.0
        self.sub_frac: float | None = None
        self.headline = f"Stage 1/{len(stages)} · {stages[0]}"
        self.detail = "Initializing..."
        self.status = "running"
        self.lines: deque[str] = deque(maxlen=400)
        self.version = 0

    def set_stage(self, idx: int, overall_frac: float, detail: str, sub_frac: float | None = None) -> None:
        with self._lock:
            self.stage_idx = max(0, min(len(self.stages) - 1, idx))
            self.overall_frac = max(0.0, min(1.0, float(overall_frac)))
            self.sub_frac = None if sub_frac is None else max(0.0, min(1.0, float(sub_frac)))
            self.headline = f"Stage {self.stage_idx + 1}/{len(self.stages)} · {self.stages[self.stage_idx]}"
            self.detail = detail
            self.version += 1

    def sub_cb(self, stage_idx: int, start: float, end: float):
        def cb(frac: float, desc: str, sub_frac: float | None = None) -> None:
            clamped = max(0.0, min(1.0, float(frac)))
            self.set_stage(stage_idx, start + (end - start) * clamped, desc, sub_frac=clamped if sub_frac is None else sub_frac)
        return cb

    def log(self, msg: str) -> None:
        if self._file_log:
            self._file_log(msg)
        else:
            print(msg, flush=True)
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self.lines.append(f"[{stamp}] {msg}")
            self.version += 1

    def finish(self, status: str, headline: str, detail: str) -> None:
        with self._lock:
            self.status = status
            self.sub_frac = None
            if status == "done":
                self.overall_frac = 1.0
                self.stage_idx = len(self.stages)
            self.headline = headline
            self.detail = detail
            self.version += 1

    def snapshot(self) -> tuple[int, int, str, str]:
        with self._lock:
            elapsed = time.perf_counter() - self.start_time
            card = _render_card(
                self.stages,
                self.stage_idx,
                self.overall_frac,
                self.sub_frac,
                self.headline,
                self.detail,
                elapsed,
                self.status,
            )
            logs = "\n".join(self.lines)
            return self.version, int(elapsed), card, logs


def _stream_pipeline(stages: list[str], log_prefix: str, worker_fn):
    """Runs worker_fn(tracker) in a daemon thread and yields (progress_html, log_text, xml_file) cleanly."""
    file_log, close_log, log_path = setup_run_logger(log_prefix)
    tracker = ProgressTracker(stages, file_log=file_log)
    result = {"summary": None, "xml": None}

    def target():
        try:
            summary, xml_path = worker_fn(tracker, log_path)
            result["summary"] = summary
            result["xml"] = xml_path
        except PipelineCancelled:
            elapsed = time.perf_counter() - tracker.start_time
            tracker.log(f"[CANCELLED] Pipeline stopped by user after {elapsed:.1f}s.")
            tracker.finish("cancelled", "Cancelled by user", f"Stopped cleanly after {_fmt_elapsed(elapsed)}.")
            result["summary"] = tracker.snapshot()[3] + f"\n\nCANCELLED cleanly.\nLog: {log_path}"
            result["xml"] = None
        except Exception as e:
            tracker.log(f"[ERROR] {e}")
            tracker.finish("error", "Pipeline failed", str(e)[:180])
            result["summary"] = tracker.snapshot()[3] + f"\n\nERROR: {e}\nSee full log: {log_path}"
            result["xml"] = None
        finally:
            close_log()

    thread = threading.Thread(target=target, daemon=True)
    thread.start()

    last_ver = -1
    last_sec = -1
    while thread.is_alive():
        ver, sec, card, logs = tracker.snapshot()
        if ver != last_ver or sec != last_sec:
            last_ver, last_sec = ver, sec
            yield card, logs or "Starting...", gr.update()
        time.sleep(0.25)

    thread.join()
    _, _, final_card, final_logs = tracker.snapshot()
    yield final_card, (result["summary"] if result["summary"] is not None else final_logs), result["xml"]


def run_cartoon_pipeline(
    docx_file, vo_path_str, episodes_dir,
    show_name, char_hints,
    fps_label, browser_cookies, resolution_label,
    retake_mode, whisper_label, force_english,
    dead_air_sec, pad_sec, silence_db, use_batched_whisper,
    vision_label, multi_frame, broll_conf, broll_seed,
    use_ollama, ollama_model, snap_arolls, max_workers,
):
    _CANCEL_EVENT.clear()
    vo_path = (vo_path_str or "").strip().strip('"')
    ep_dir = (episodes_dir or "").strip().strip('"')

    save_settings({
        "c_vo": vo_path, "c_ep_dir": ep_dir, "c_show": show_name, "c_hints": char_hints,
        "c_fps": fps_label, "c_cookies": browser_cookies, "c_resolution": resolution_label,
        "c_retake_mode": retake_mode, "c_whisper": whisper_label, "c_force_en": force_english,
        "c_dead_air": dead_air_sec, "c_pad": pad_sec, "c_sil_db": silence_db, "c_batched": use_batched_whisper,
        "c_vision": vision_label, "c_multiframe": multi_frame, "c_conf": broll_conf, "c_seed": broll_seed,
        "c_ollama": use_ollama, "c_ollama_model": ollama_model, "c_snap": snap_arolls, "c_workers": max_workers,
    })

    if not docx_file or not vo_path or not Path(vo_path).exists() or not ep_dir:
        err_card = _render_card(CARTOON_STAGES, 0, 0.0, None, "Missing inputs", "Check .docx, Voiceover file, and Episodes folder.", 0.0, "error")
        yield err_card, "ERROR: Make sure the .docx script, Voiceover file path, and Episodes folder path all exist.", None
        return
    if Path(ep_dir).is_file():
        err_card = _render_card(CARTOON_STAGES, 0, 0.0, None, "Invalid folder", f"{Path(ep_dir).name} is a file, not a folder.", 0.0, "error")
        yield err_card, f"ERROR: Episodes Folder points to a file ({Path(ep_dir).name}) instead of a folder.", None
        return

    def worker(tracker: ProgressTracker, log_path: Path):
        whisper_model = None
        try:
            tracker.log(f"=== Cartoon Pipeline v6.8 | Show: {show_name or 'Generic'} | FPS: {fps_label} ===")
            tracker.set_stage(0, 0.03, "Parsing Cartoon .docx script...")
            script_blocks, drive_ids, web_urls = parse_cartoon_docx(docx_file)
            tracker.log(f"[PARSE] Found {len(drive_ids)} Drive link(s) and {len(web_urls)} web link(s).")
            check_cancel(_CANCEL_EVENT)

            if drive_ids or web_urls:
                tracker.set_stage(1, 0.08, "Resolving local cache & downloading missing clips...")
                media_map, dl_logs = resolve_all_media(
                    drive_ids, web_urls, ep_dir,
                    browser_cookies=browser_cookies,
                    resolution_label=resolution_label,
                    max_workers=max_workers,
                    progress_cb=tracker.sub_cb(1, 0.08, 0.28),
                    cancel_event=_CANCEL_EVENT,
                    log=tracker.log,
                )
            else:
                media_map, dl_logs = {}, []
                tracker.set_stage(1, 0.28, "No external links to download.")

            tracker.set_stage(2, 0.30, f"Transcribing VO with {whisper_label} & measuring silence...")
            words, silences, vo_dur, rms_db, whisper_model = transcribe_vo_and_detect_silences(
                vo_path, dead_air_sec, silence_db,
                whisper_label=whisper_label,
                force_english=force_english,
                use_batched_whisper=use_batched_whisper,
                cancel_event=_CANCEL_EVENT,
                log=tracker.log,
            )
            speech_spans = build_speech_spans_preserving_audible(silences, vo_dur, pad_sec)

            tracker.set_stage(3, 0.42, "Aligning A-rolls & @editor notes monotonically...")
            timeline = align_timeline_monotonic(
                words, speech_spans, script_blocks, media_map,
                snap_aroll_edges=False, exact_timestamps=False, cancel_event=_CANCEL_EVENT,
            )

            tracker.set_stage(3, 0.46, f"Processing VO retakes ({retake_mode})...")
            timeline, retake_stats = process_vo_retakes(
                timeline, words, script_blocks, rms_db, silence_db, mode=retake_mode, log=tracker.log
            )

            if snap_arolls and any(e["type"] == "aroll" and e.get("ep_path") for e in timeline):
                tracker.set_stage(3, 0.50, "Whisper dialogue-snapping A-roll edges...")
                if whisper_model is None:
                    whisper_model = load_whisper_model(whisper_label, log=tracker.log)
                refine_arolls_with_whisper(
                    timeline, whisper_model, force_english=force_english, cancel_event=_CANCEL_EVENT, log=tracker.log
                )

            if whisper_model is not None:
                unload_cuda(whisper_model)
                whisper_model = None

            if use_ollama:
                tracker.set_stage(4, 0.56, f"Rewriting B-roll queries via Ollama ({ollama_model})...")
                timeline = rewrite_beats_with_ollama(
                    timeline, ep_dir, show_name=show_name, char_hints=char_hints,
                    model_name=ollama_model,
                    progress_cb=tracker.sub_cb(4, 0.56, 0.69),
                    cancel_event=_CANCEL_EVENT,
                    log=tracker.log,
                )
            else:
                tracker.set_stage(4, 0.69, "Ollama rewrite skipped (disabled).")

            tracker.set_stage(5, 0.70, f"Indexing & matching B-roll ({vision_label})...")
            timeline = index_and_match_broll(
                ep_dir, timeline, broll_conf,
                vision_label=vision_label,
                multi_frame=multi_frame,
                broll_seed=broll_seed,
                show_name=show_name,
                progress_cb=tracker.sub_cb(5, 0.70, 0.94),
                cancel_event=_CANCEL_EVENT,
                log=tracker.log,
            )

            tracker.set_stage(6, 0.96, "Building FCP7 Premiere Pro XML...")
            tag = _fps_tag(fps_label)
            out_xml = str(Path(ep_dir) / f"Premiere_AutoCut_Cartoon_1080p_{tag}_v6.8.xml")
            resolved_xml = build_premiere_xml(
                vo_path, timeline, out_xml, seq_name=f"Auto_Cartoon_1080p_{tag}_v6.8", fps_label=fps_label
            )

            elapsed = time.perf_counter() - tracker.start_time
            arolls = sum(1 for e in timeline if e["type"] == "aroll")
            sugs = sum(1 for e in timeline if e["type"] == "aroll" and e.get("ts_suggestion"))
            beats = sum(len(e["beats"]) for e in timeline if e["type"] == "vo_span")
            tracker.finish("done", f"Completed in {_fmt_elapsed(elapsed)}", f"Saved: {Path(resolved_xml).name}")

            summary = (
                f"DONE in {elapsed:.1f}s\n"
                f"XML Saved : {resolved_xml}\n"
                f"Run Log   : {log_path}\n"
                f"------------------------------------------------------------\n"
                f"Show / FPS       : {show_name.strip() or 'Generic'} | {fps_label}\n"
                f"Models           : {whisper_label} | {vision_label}"
                + (" (3-frame)" if multi_frame else " (1-frame)") + "\n"
                f"A-Rolls Placed   : {arolls} (Blue typo suggestions: {sugs})\n"
                f"VO Retakes       : {retake_stats['cut']} auto-cut | {retake_stats['flagged']} flagged (Yellow) | "
                f"{retake_stats['preserved_reactions']} laughs/ad-libs protected | {retake_stats['scripted_ignored']} scripted repeats ignored\n"
                f"B-Roll Beats     : {beats} (Seed: {int(broll_seed)})"
            )
            if dl_logs:
                summary += "\n\nDownload Log (latest):\n" + "\n".join(dl_logs[-10:])
            tracker.log("Pipeline finished cleanly.")
            return summary, resolved_xml
        finally:
            if whisper_model is not None:
                unload_cuda(whisper_model)

    yield from _stream_pipeline(CARTOON_STAGES, "cartoon", worker)


def run_excop_pipeline(
    docx_file, vo_path_str, media_dir_str,
    fps_label, browser_cookies, resolution_label,
    retake_mode, whisper_label, force_english,
    dead_air_sec, pad_sec, silence_db, use_batched_whisper,
    max_workers,
):
    _CANCEL_EVENT.clear()
    vo_path = (vo_path_str or "").strip().strip('"')
    media_dir = (media_dir_str or "").strip().strip('"')

    save_settings({
        "e_vo": vo_path, "e_dir": media_dir,
        "e_fps": fps_label, "e_cookies": browser_cookies, "e_resolution": resolution_label,
        "e_retake_mode": retake_mode, "e_whisper": whisper_label, "e_force_en": force_english,
        "e_dead_air": dead_air_sec, "e_pad": pad_sec, "e_sil_db": silence_db,
        "e_batched": use_batched_whisper, "e_workers": max_workers,
    })

    if not docx_file or not vo_path or not Path(vo_path).exists() or not media_dir:
        err_card = _render_card(EXCOP_STAGES, 0, 0.0, None, "Missing inputs", "Check .docx, Voiceover file, and Media folder.", 0.0, "error")
        yield err_card, "ERROR: Make sure the .docx script, Voiceover file path, and Media Folder path all exist.", None
        return
    if Path(media_dir).is_file():
        err_card = _render_card(EXCOP_STAGES, 0, 0.0, None, "Invalid folder", f"{Path(media_dir).name} is a file, not a folder.", 0.0, "error")
        yield err_card, f"ERROR: Media Folder points to a file ({Path(media_dir).name}) instead of a folder.", None
        return

    def worker(tracker: ProgressTracker, log_path: Path):
        whisper_model = None
        try:
            tracker.log(f"=== Ex-Cop Pipeline v6.8 | FPS: {fps_label} | Res: {resolution_label} ===")
            tracker.set_stage(0, 0.04, "Parsing Ex-Cop .docx script...")
            script_blocks, drive_ids, web_urls = parse_excop_docx(docx_file)
            tracker.log(f"[PARSE] Found {len(drive_ids)} Drive link(s) and {len(web_urls)} web link(s).")
            check_cancel(_CANCEL_EVENT)

            if drive_ids or web_urls:
                tracker.set_stage(1, 0.08, "Resolving local cache & downloading clips via yt-dlp / Drive...")
                media_map, dl_logs = resolve_all_media(
                    drive_ids, web_urls, media_dir,
                    browser_cookies=browser_cookies,
                    resolution_label=resolution_label,
                    max_workers=max_workers,
                    progress_cb=tracker.sub_cb(1, 0.08, 0.56),
                    cancel_event=_CANCEL_EVENT,
                    log=tracker.log,
                )
            else:
                media_map, dl_logs = {}, []
                tracker.set_stage(1, 0.56, "No external links to download.")

            tracker.set_stage(2, 0.58, f"Transcribing VO with {whisper_label} & measuring silence...")
            words, silences, vo_dur, rms_db, whisper_model = transcribe_vo_and_detect_silences(
                vo_path, dead_air_sec, silence_db,
                whisper_label=whisper_label,
                force_english=force_english,
                use_batched_whisper=use_batched_whisper,
                cancel_event=_CANCEL_EVENT,
                log=tracker.log,
            )
            if whisper_model is not None:
                unload_cuda(whisper_model)
                whisper_model = None

            speech_spans = build_speech_spans_preserving_audible(silences, vo_dur, pad_sec)

            tracker.set_stage(3, 0.78, "Aligning exact-timestamp A-rolls & A3 audio overlays...")
            timeline = align_timeline_monotonic(
                words, speech_spans, script_blocks, media_map,
                snap_aroll_edges=False, exact_timestamps=True, cancel_event=_CANCEL_EVENT,
            )

            tracker.set_stage(3, 0.86, f"Processing VO retakes ({retake_mode})...")
            timeline, retake_stats = process_vo_retakes(
                timeline, words, script_blocks, rms_db, silence_db, mode=retake_mode, log=tracker.log
            )

            tracker.set_stage(4, 0.94, "Building FCP7 Premiere Pro XML...")
            tag = _fps_tag(fps_label)
            out_xml = str(Path(media_dir) / f"Premiere_AutoCut_ExCop_1080p_{tag}_v6.8.xml")
            resolved_xml = build_premiere_xml(
                vo_path, timeline, out_xml, seq_name=f"Auto_ExCop_1080p_{tag}_v6.8", fps_label=fps_label
            )

            elapsed = time.perf_counter() - tracker.start_time
            arolls_ok = sum(1 for e in timeline if e["type"] == "aroll" and not e.get("invalid_ts") and e.get("ep_path") and Path(e["ep_path"]).exists())
            arolls_gap = sum(1 for e in timeline if e["type"] == "aroll" and not e.get("invalid_ts") and not (e.get("ep_path") and Path(e["ep_path"]).exists()))
            arolls_inv = sum(1 for e in timeline if e["type"] == "aroll" and e.get("invalid_ts"))
            overlays = sum(1 for e in timeline if e["type"] == "aroll" and e.get("overlay_audio"))
            notes_cnt = sum(len(e.get("editor_notes", [])) for e in timeline if e["type"] == "vo_span")
            log_tail = "\n".join(dl_logs[-14:]) if dl_logs else "All referenced clips loaded from local cache."
            tracker.finish("done", f"Completed in {_fmt_elapsed(elapsed)}", f"Saved: {Path(resolved_xml).name}")

            summary = (
                f"DONE in {elapsed:.1f}s\n"
                f"XML Saved : {resolved_xml}\n"
                f"Run Log   : {log_path}\n"
                f"------------------------------------------------------------\n"
                f"FPS / Whisper    : {fps_label} | {whisper_label}\n"
                f"A-Rolls (V2/A2)  : {arolls_ok} placed | {arolls_gap} missing gaps (Red) | {arolls_inv} invalid TS (Red)\n"
                f"A3 Overlays      : {overlays} | Total timeline VO markers: {notes_cnt}\n"
                f"VO Retakes       : {retake_stats['cut']} auto-cut | {retake_stats['flagged']} flagged (Yellow) | "
                f"{retake_stats['preserved_reactions']} laughs/ad-libs protected | {retake_stats['scripted_ignored']} scripted repeats ignored\n\n"
                f"Download Log (latest):\n{log_tail}"
            )
            tracker.log("Pipeline finished cleanly.")
            return summary, resolved_xml
        finally:
            if whisper_model is not None:
                unload_cuda(whisper_model)

    yield from _stream_pipeline(EXCOP_STAGES, "excop", worker)
