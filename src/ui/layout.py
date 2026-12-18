import inspect
from pathlib import Path
import gradio as gr

from config import (
    APP_TITLE,
    APP_VERSION,
    COOKIE_OPTIONS,
    FPS_PRESETS,
    RESOLUTION_PRESETS,
    RETAKE_MODES,
    VISION_MODELS,
    WHISPER_MODELS,
)
from pipeline.parsers import audit_script, detect_show_and_hints
from pipeline.runners import idle_progress_html, request_cancel, run_cartoon_pipeline, run_excop_pipeline
from settings_store import load_settings

_DD_PARAMS = inspect.signature(gr.Dropdown.__init__).parameters


def _dropdown(choices, value, label, **kwargs):
    """Creates a strictly non-editable dropdown across Gradio 4/5/6."""
    if "allow_custom_value" in _DD_PARAMS:
        kwargs["allow_custom_value"] = False
    if "filterable" in _DD_PARAMS:
        kwargs["filterable"] = False
    return gr.Dropdown(choices=choices, value=value, label=label, **kwargs)


def _browse_audio(current_path: str) -> str:
    """Opens a native OS file picker in front of the browser for selecting a voiceover file."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return current_path

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        cur = Path((current_path or "").strip().strip('"'))
        init_dir = str(cur.parent) if cur.is_file() else (str(cur) if cur.is_dir() else "")
        picked = filedialog.askopenfilename(
            parent=root,
            title="Select Voiceover Audio File",
            initialdir=init_dir or None,
            filetypes=[
                ("Audio / Video Files", "*.mp3 *.wav *.m4a *.flac *.aac *.ogg *.wma *.mp4 *.mkv *.mov"),
                ("All Files", "*.*"),
            ],
        )
        return picked.replace("/", "\\") if picked else current_path
    finally:
        root.destroy()


def _browse_folder(current_path: str) -> str:
    """Opens a native OS folder picker in front of the browser."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return current_path

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        cur = Path((current_path or "").strip().strip('"'))
        init_dir = str(cur) if cur.is_dir() else (str(cur.parent) if cur.is_file() else "")
        picked = filedialog.askdirectory(
            parent=root,
            title="Select Media / Output Folder",
            initialdir=init_dir or None,
            mustexist=False,
        )
        return picked.replace("/", "\\") if picked else current_path
    finally:
        root.destroy()


CUSTOM_CSS = """
:root {
  --bg-root: #0e1116;
  --bg-card: #161b23;
  --bg-elev: #1d2430;
  --border-subtle: #283140;
  --text-main: #e6ebf2;
  --text-muted: #8f9bb0;
  --accent: #3b82f6;
}
body, .gradio-container {
  background: var(--bg-root) !important;
  color: var(--text-main) !important;
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}
.gradio-container {
  max-width: 1240px !important;
  margin: 0 auto !important;
  padding: 18px 22px 32px !important;
}
.app-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  padding: 16px 20px;
  background: linear-gradient(135deg, #161c26 0%, #11161f 100%);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  margin-bottom: 14px;
}
.app-title-wrap h1 {
  margin: 0;
  font-size: 19px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #f8fafc;
}
.app-title-wrap p {
  margin: 3px 0 0 0;
  font-size: 12px;
  color: var(--text-muted);
}
.pill-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.pill {
  font-size: 11px;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-elev);
  color: #cbd5e1;
}
.pill-accent { border-color: #2563eb66; background: #1d4ed826; color: #93c5fd; }
.pill-ok { border-color: #16a34a66; background: #15803d26; color: #86efac; }
.pill-warn { border-color: #d9770666; background: #b4530926; color: #fcd34d; }

.panel-card {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 10px !important;
  padding: 14px 16px !important;
}
.card-heading {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #93c5fd;
  margin: 0 0 8px 0;
}
.path-row {
  align-items: flex-end !important;
  gap: 8px !important;
}
.browse-btn {
  min-width: 88px !important;
  height: 42px !important;
  font-weight: 600 !important;
  font-size: 12px !important;
  border-radius: 8px !important;
}
.scan-row {
  align-items: center !important;
  gap: 10px !important;
  margin-top: 2px !important;
  margin-bottom: 4px !important;
}
.scan-msg p {
  margin: 0 !important;
  font-size: 11px !important;
  color: var(--text-muted) !important;
}
.action-bar {
  margin-top: 12px !important;
  margin-bottom: 12px !important;
  gap: 10px !important;
}
.action-bar button {
  min-height: 44px !important;
  font-weight: 600 !important;
  border-radius: 8px !important;
  font-size: 13px !important;
}
.mono-log textarea {
  font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace !important;
  font-size: 12px !important;
  line-height: 1.48 !important;
  background: #0b0e13 !important;
  border-color: var(--border-subtle) !important;
}
.marker-legend {
  font-size: 11px;
  color: var(--text-muted);
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 6px;
}
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }
.dot-y { background: #facc15; }
.dot-c { background: #22d3ee; }
.dot-g { background: #4ade80; }
.dot-o { background: #fb923c; }
.dot-b { background: #60a5fa; }
.dot-r { background: #f87171; }
.tabs > .tab-nav {
  border-bottom: 1px solid var(--border-subtle) !important;
  margin-bottom: 14px !important;
}
.tabs > .tab-nav button {
  font-weight: 600 !important;
  font-size: 13px !important;
  padding: 10px 18px !important;
}
/* Make non-filterable dropdowns feel like native select menus */
input[readonly] {
  cursor: pointer !important;
}

.prog-card {
  background: #131820;
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 13px 16px;
  margin-bottom: 12px;
}
.prog-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}
.prog-title {
  font-size: 13px;
  font-weight: 700;
  color: #f1f5f9;
  display: flex;
  align-items: center;
  gap: 8px;
}
.prog-meta {
  display: flex;
  align-items: center;
  gap: 12px;
  font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
  font-size: 12px;
}
.prog-elapsed { color: var(--text-muted); }
.prog-pct { color: #93c5fd; font-weight: 700; min-width: 48px; text-align: right; }
.prog-track {
  width: 100%;
  height: 10px;
  background: #0b0e13;
  border: 1px solid #222b38;
  border-radius: 999px;
  overflow: hidden;
}
.prog-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.2s ease;
}
.pf-idle { background: #334155; }
.pf-run  { background: linear-gradient(90deg, #2563eb, #38bdf8); }
.pf-done { background: linear-gradient(90deg, #16a34a, #4ade80); }
.pf-warn { background: #d97706; }
.pf-err  { background: #dc2626; }
.sub-track {
  width: 100%;
  height: 4px;
  background: #0b0e13;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 6px;
}
.sub-fill {
  height: 100%;
  background: #60a5fa;
  border-radius: 999px;
  transition: width 0.15s ease;
}
.prog-detail {
  margin-top: 7px;
  font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
  font-size: 11.5px;
  color: #cbd5e1;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.stage-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 9px;
}
.spill {
  font-size: 10.5px;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid #242d3b;
}
.sp-done   { background: #15803d24; border-color: #16a34a55; color: #86efac; }
.sp-active { background: #1d4ed833; border-color: #3b82f6aa; color: #93c5fd; }
.sp-pend   { background: #0f131a; color: #64748b; }
.sp-warn   { background: #b453092a; border-color: #f59e0b66; color: #fcd34d; }
.sp-err    { background: #991b1b33; border-color: #ef444488; color: #fca5a5; }
.pdot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.pdot-idle { background: #475569; }
.pdot-run  { background: #38bdf8; box-shadow: 0 0 8px #38bdf8; animation: pdotPulse 1.2s infinite; }
.pdot-done { background: #4ade80; }
.pdot-warn { background: #f59e0b; }
.pdot-err  { background: #ef4444; }
@keyframes pdotPulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
.prog-wrap-box { padding: 0 !important; background: transparent !important; border: none !important; }
footer { display: none !important; }
"""


def _build_theme():
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
    ).set(
        body_background_fill="#0e1116",
        block_background_fill="#161b23",
        block_border_color="#283140",
        block_label_text_color="#cbd5e1",
        block_title_text_color="#e2e8f0",
        input_background_fill="#0f131a",
        input_border_color="#2c3647",
        input_border_color_focus="#3b82f6",
        button_primary_background_fill="#2563eb",
        button_primary_background_fill_hover="#1d4ed8",
        button_cancel_background_fill="#991b1b",
        button_cancel_background_fill_hover="#7f1d1d",
    )


def _header_html(hw: dict) -> str:
    gpu_cls = "pill-ok" if hw.get("cuda") else "pill-warn"
    gpu_txt = f"GPU: {hw['gpu_name']} ({hw['vram_gb']} GB)" if hw.get("cuda") else "CPU Mode (No CUDA)"
    rf_cls = "pill-ok" if hw.get("rapidfuzz") else "pill-warn"
    rf_txt = "RapidFuzz: ON" if hw.get("rapidfuzz") else "RapidFuzz: fallback"
    return f"""
    <div class="app-header">
      <div class="app-title-wrap">
        <h1>Premiere Pro Auto-Cut Builder</h1>
        <p>Modular rough-cut assembler &middot; Whisper v3 Turbo &middot; SigLIP2 B-Roll &middot; Non-destructive FCP7 XML</p>
      </div>
      <div class="pill-row">
        <span class="pill pill-accent">v{APP_VERSION}</span>
        <span class="pill {gpu_cls}">{gpu_txt}</span>
        <span class="pill {rf_cls}">{rf_txt}</span>
      </div>
    </div>
    """


MARKER_LEGEND_HTML = """
<div class="marker-legend">
  <span><i class="dot dot-y"></i>Yellow: VO Retake / Auto-Cut splice</span>
  <span><i class="dot dot-c"></i>Cyan: Protected laugh/reaction</span>
  <span><i class="dot dot-g"></i>Green: Editor note / Ad-lib / Animation</span>
  <span><i class="dot dot-o"></i>Orange: Mute / Censor / AE B-Roll</span>
  <span><i class="dot dot-b"></i>Blue: Suggested A-Roll typo fix</span>
  <span><i class="dot dot-r"></i>Red: Missing download / Invalid TS</span>
</div>
"""


def build_app(hw_info: dict):
    s = load_settings()
    theme = _build_theme()
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": APP_TITLE}
    if "theme" in blocks_sig:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_sig:
        blocks_kwargs["css"] = CUSTOM_CSS

    audit_headers = ["#", "Type", "Timestamp", "Duration", "Status", "Source / Details"]

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(_header_html(hw_info))

        with gr.Tabs():
            # ======================================================
            # TAB 1: CARTOON / VIDEO ESSAY
            # ======================================================
            with gr.Tab("Cartoon / Video Essay"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, elem_classes=["panel-card"]):
                        gr.HTML('<div class="card-heading">Project Inputs</div>')
                        c_docx = gr.File(
                            label="Script (.docx with Clip@ or @editor play clip links)",
                            file_types=[".docx"], height=105,
                        )
                        with gr.Row(elem_classes=["scan-row"]):
                            c_scan_btn = gr.Button(
                                "Auto-Detect Show & Hints from Script",
                                variant="secondary", size="sm", scale=2,
                            )
                            c_scan_msg = gr.Markdown("", elem_classes=["scan-msg"], scale=3)

                        with gr.Row(elem_classes=["row-show"]):
                            c_show = gr.Textbox(label="Show / Movie Name", value=s["c_show"], scale=2)
                            c_hints = gr.Textbox(
                                label="Characters / Locations Hint (Optional)",
                                value=s["c_hints"], scale=3,
                            )

                        with gr.Row(elem_classes=["path-row"]):
                            c_vo = gr.Textbox(
                                label="Voiceover File Path",
                                value=s["c_vo"],
                                placeholder=r"X:\Projects\Cartoon\uncut_VO.mp3",
                                scale=5,
                            )
                            c_vo_browse = gr.Button("Browse...", variant="secondary", scale=1, elem_classes=["browse-btn"])

                        with gr.Row(elem_classes=["path-row"]):
                            c_ep_dir = gr.Textbox(
                                label="Local Episodes / Output Folder",
                                value=s["c_ep_dir"],
                                placeholder=r"X:\Projects\Cartoon\EPISODES",
                                scale=5,
                            )
                            c_ep_browse = gr.Button("Folder...", variant="secondary", scale=1, elem_classes=["browse-btn"])

                    with gr.Column(scale=5, elem_classes=["panel-card"]):
                        gr.HTML('<div class="card-heading">Core Pipeline</div>')
                        c_retake = _dropdown(
                            RETAKE_MODES, value=s["c_retake_mode"],
                            label="VO Retakes Handling",
                            info="Auto-Cut skips laughs, chuckles (RMS-checked), ad-libs & scripted repeats.",
                        )
                        c_whisper = _dropdown(
                            list(WHISPER_MODELS.keys()), value=s["c_whisper"],
                            label="Whisper Transcription Model (Cached)",
                        )
                        c_vision = _dropdown(
                            list(VISION_MODELS.keys()), value=s["c_vision"],
                            label="Vision B-Roll Model (Per-Video .npz Cache)",
                        )
                        with gr.Row():
                            c_fps = _dropdown(list(FPS_PRESETS.keys()), value=s["c_fps"], label="Sequence FPS")
                            c_res = _dropdown(list(RESOLUTION_PRESETS.keys()), value=s["c_resolution"], label="Max Download Res")
                            c_cookies = _dropdown(COOKIE_OPTIONS, value=s["c_cookies"], label="YT Cookies")

                with gr.Accordion("Audio & Silence Settings", open=False):
                    with gr.Row():
                        c_dead_air = gr.Slider(0.4, 2.5, value=s["c_dead_air"], step=0.1, label="Silence Cut Threshold (s)")
                        c_pad = gr.Slider(0.05, 0.30, value=s["c_pad"], step=0.01, label="Cut Padding (s)")
                        c_sil_db = gr.Slider(-50, -25, value=s["c_sil_db"], step=1, label="Silence Floor (dB)")
                    with gr.Row():
                        c_force_en = gr.Checkbox(value=s["c_force_en"], label="Force English (recommended for v3-turbo)")
                        c_batched = gr.Checkbox(value=s["c_batched"], label="Batched Whisper inference (2-4x faster)")

                with gr.Accordion("B-Roll, Ollama & Download Tuning", open=False):
                    with gr.Row():
                        c_conf = gr.Slider(0.05, 0.35, value=s["c_conf"], step=0.01, label="B-Roll Min Confidence")
                        c_seed = gr.Slider(0, 100, value=s["c_seed"], step=1, label="Variation Seed (0 = #1 Best)")
                        c_workers = gr.Slider(1, 4, value=s["c_workers"], step=1, label="Concurrent Downloads")
                    with gr.Row():
                        c_multiframe = gr.Checkbox(value=s["c_multiframe"], label="3-Frame Shot Embeddings (25/50/75% — sharper action match)")
                        c_snap = gr.Checkbox(value=s["c_snap"], label="Whisper A-Roll dialogue edge snapping")
                        c_ollama = gr.Checkbox(value=s["c_ollama"], label="Batched Ollama query rewrite")
                        c_ollama_model = gr.Textbox(value=s["c_ollama_model"], label="Ollama Model", scale=1)

                with gr.Row(elem_classes=["action-bar"]):
                    c_audit_btn = gr.Button("Audit Script (Dry Run)", variant="secondary", scale=2)
                    c_run_btn = gr.Button("Generate Cartoon XML", variant="primary", scale=5)
                    c_stop_btn = gr.Button("Stop", variant="stop", scale=1)

                with gr.Accordion("Dry-Run Script Audit", open=False) as c_audit_acc:
                    c_audit_summary = gr.Markdown("Click **Audit Script (Dry Run)** to inspect clips & timestamps before downloading.")
                    c_audit_table = gr.Dataframe(headers=audit_headers, interactive=False, wrap=True)

                c_prog = gr.HTML(value=idle_progress_html("cartoon"), elem_classes=["prog-wrap-box"])

                with gr.Row(elem_classes=["panel-card"]):
                    with gr.Column(scale=7):
                        gr.HTML('<div class="card-heading">Live Log & Summary</div>')
                        c_status = gr.Textbox(show_label=False, lines=9, elem_classes=["mono-log"], interactive=False)
                        gr.HTML(MARKER_LEGEND_HTML)
                    with gr.Column(scale=3):
                        gr.HTML('<div class="card-heading">Premiere Export</div>')
                        c_xml = gr.File(label="Generated .xml (saved in Episodes folder)")

                def _on_scan_script(docx_f, cur_show, cur_hints, ollama_mod):
                    show, hints, msg = detect_show_and_hints(docx_f, ollama_model=ollama_mod)
                    return (show if show else cur_show), (hints if hints else cur_hints), msg

                c_scan_btn.click(
                    _on_scan_script,
                    inputs=[c_docx, c_show, c_hints, c_ollama_model],
                    outputs=[c_show, c_hints, c_scan_msg],
                )
                c_vo_browse.click(_browse_audio, inputs=[c_vo], outputs=[c_vo], queue=False)
                c_ep_browse.click(_browse_folder, inputs=[c_ep_dir], outputs=[c_ep_dir], queue=False)

                def _audit_cartoon(docx_f, ep_dir):
                    summary, rows = audit_script(docx_f, ep_dir, mode="cartoon")
                    return gr.update(open=True), summary, rows

                c_audit_btn.click(_audit_cartoon, inputs=[c_docx, c_ep_dir], outputs=[c_audit_acc, c_audit_summary, c_audit_table])
                c_stop_btn.click(request_cancel, outputs=[c_status], queue=False)
                c_run_btn.click(
                    run_cartoon_pipeline,
                    inputs=[
                        c_docx, c_vo, c_ep_dir,
                        c_show, c_hints,
                        c_fps, c_cookies, c_res,
                        c_retake, c_whisper, c_force_en,
                        c_dead_air, c_pad, c_sil_db, c_batched,
                        c_vision, c_multiframe, c_conf, c_seed,
                        c_ollama, c_ollama_model, c_snap, c_workers,
                    ],
                    outputs=[c_prog, c_status, c_xml],
                    show_progress="hidden",
                )

            # ======================================================
            # TAB 2: EX-COP / TRUE CRIME (EXACT TIMESTAMPS, NO B-ROLL)
            # ======================================================
            with gr.Tab("Ex-Cop / True Crime"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, elem_classes=["panel-card"]):
                        gr.HTML('<div class="card-heading">Project Inputs</div>')
                        e_docx = gr.File(
                            label="Ex-Cop Script (.docx with hyperlinked timestamps)",
                            file_types=[".docx"], height=105,
                        )
                        with gr.Row(elem_classes=["path-row"]):
                            e_vo = gr.Textbox(
                                label="Voiceover File Path",
                                value=s["e_vo"],
                                placeholder=r"X:\Projects\ExCop\uncut_VO.mp3",
                                scale=5,
                            )
                            e_vo_browse = gr.Button("Browse...", variant="secondary", scale=1, elem_classes=["browse-btn"])

                        with gr.Row(elem_classes=["path-row"]):
                            e_dir = gr.Textbox(
                                label="Clip Download / Media Folder",
                                value=s["e_dir"],
                                placeholder=r"X:\Projects\ExCop\CLIPS",
                                scale=5,
                            )
                            e_dir_browse = gr.Button("Folder...", variant="secondary", scale=1, elem_classes=["browse-btn"])

                    with gr.Column(scale=5, elem_classes=["panel-card"]):
                        gr.HTML('<div class="card-heading">Core Pipeline</div>')
                        e_retake = _dropdown(
                            RETAKE_MODES, value=s["e_retake_mode"],
                            label="VO Retakes Handling",
                            info="Auto-Cut skips laughs, chuckles (RMS-checked), ad-libs & scripted repeats.",
                        )
                        e_whisper = _dropdown(
                            list(WHISPER_MODELS.keys()), value=s["e_whisper"],
                            label="Whisper Transcription Model (Cached)",
                        )
                        with gr.Row():
                            e_fps = _dropdown(list(FPS_PRESETS.keys()), value=s["e_fps"], label="Sequence FPS")
                            e_res = _dropdown(list(RESOLUTION_PRESETS.keys()), value=s["e_resolution"], label="Max Download Res")
                        with gr.Row():
                            e_cookies = _dropdown(COOKIE_OPTIONS, value=s["e_cookies"], label="Auth / Cookies", scale=2)
                            e_workers = gr.Slider(1, 4, value=s["e_workers"], step=1, label="Concurrent Downloads", scale=2)

                with gr.Accordion("Audio & Silence Settings", open=False):
                    with gr.Row():
                        e_dead_air = gr.Slider(0.4, 2.5, value=s["e_dead_air"], step=0.1, label="Silence Cut Threshold (s)")
                        e_pad = gr.Slider(0.05, 0.30, value=s["e_pad"], step=0.01, label="Cut Padding (s)")
                        e_sil_db = gr.Slider(-50, -25, value=s["e_sil_db"], step=1, label="Silence Floor (dB)")
                    with gr.Row():
                        e_force_en = gr.Checkbox(value=s["e_force_en"], label="Force English (recommended for v3-turbo)")
                        e_batched = gr.Checkbox(value=s["e_batched"], label="Batched Whisper inference (2-4x faster)")

                with gr.Row(elem_classes=["action-bar"]):
                    e_audit_btn = gr.Button("Audit Script (Dry Run)", variant="secondary", scale=2)
                    e_run_btn = gr.Button("Generate Ex-Cop XML", variant="primary", scale=5)
                    e_stop_btn = gr.Button("Stop", variant="stop", scale=1)

                with gr.Accordion("Dry-Run Script Audit", open=False) as e_audit_acc:
                    e_audit_summary = gr.Markdown("Click **Audit Script (Dry Run)** to inspect links, overlays & timestamps before downloading.")
                    e_audit_table = gr.Dataframe(headers=audit_headers, interactive=False, wrap=True)

                e_prog = gr.HTML(value=idle_progress_html("excop"), elem_classes=["prog-wrap-box"])

                with gr.Row(elem_classes=["panel-card"]):
                    with gr.Column(scale=7):
                        gr.HTML('<div class="card-heading">Live Log & Download Summary</div>')
                        e_status = gr.Textbox(show_label=False, lines=12, elem_classes=["mono-log"], interactive=False)
                        gr.HTML(MARKER_LEGEND_HTML)
                    with gr.Column(scale=3):
                        gr.HTML('<div class="card-heading">Premiere Export</div>')
                        e_xml = gr.File(label="Generated .xml (saved in Media folder)")

                e_vo_browse.click(_browse_audio, inputs=[e_vo], outputs=[e_vo], queue=False)
                e_dir_browse.click(_browse_folder, inputs=[e_dir], outputs=[e_dir], queue=False)

                def _audit_excop(docx_f, media_dir):
                    summary, rows = audit_script(docx_f, media_dir, mode="excop")
                    return gr.update(open=True), summary, rows

                e_audit_btn.click(_audit_excop, inputs=[e_docx, e_dir], outputs=[e_audit_acc, e_audit_summary, e_audit_table])
                e_stop_btn.click(request_cancel, outputs=[e_status], queue=False)
                e_run_btn.click(
                    run_excop_pipeline,
                    inputs=[
                        e_docx, e_vo, e_dir,
                        e_fps, e_cookies, e_res,
                        e_retake, e_whisper, e_force_en,
                        e_dead_air, e_pad, e_sil_db, e_batched,
                        e_workers,
                    ],
                    outputs=[e_prog, e_status, e_xml],
                    show_progress="hidden",
                )

    return demo, theme, CUSTOM_CSS
