import subprocess
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

from config import DEFAULT_FPS_LABEL, FPS_PRESETS, HEIGHT, WIDTH, sec_to_frames
from pipeline.media_io import get_media_duration_sec, to_premiere_pathurl


def _probe_audio_meta(filepath: str) -> tuple[int, int]:
    """Returns (channel_count, sample_rate) for the first audio stream so offline XML relinking matches mono/stereo."""
    p = Path(filepath)
    if p.suffix.lower() == ".wav" and p.exists():
        try:
            with wave.open(str(p), "rb") as wf:
                ch = int(wf.getnchannels())
                sr = int(wf.getframerate())
                if ch > 0 and sr > 0:
                    return ch, sr
        except Exception:
            pass
    try:
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=channels,sample_rate",
            "-of", "csv=p=0", str(p),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        line = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
        parts = [x.strip() for x in line.split(",") if x.strip()]
        if len(parts) >= 2:
            # ffprobe csv order follows stream header order (sample_rate,channels or channels,sample_rate);
            # distinguish cleanly by value magnitude (channels <= 16, sample_rate >= 8000).
            vals = [int(float(parts[0])), int(float(parts[1]))]
            ch = min(vals)
            sr = max(vals)
            if 1 <= ch <= 16 and sr >= 8000:
                return ch, sr
    except Exception:
        pass
    return 2, 48000


def build_premiere_xml(
    vo_path: str,
    timeline: list[dict],
    out_xml: str,
    seq_name: str = "Auto_RoughCut_1080p30_v6.0",
    fps_label: str = DEFAULT_FPS_LABEL,
) -> str:
    """Exports a clean FCP7 xmeml v4 XML timeline formatted with fast native ET.indent()."""
    fps_cfg = FPS_PRESETS.get(fps_label, FPS_PRESETS[DEFAULT_FPS_LABEL])
    timebase = int(fps_cfg["timebase"])
    ntsc = fps_cfg["ntsc"]
    displayformat = fps_cfg["displayformat"]
    rate = float(fps_cfg["rate"])
    tc_str = "00;00;00;00" if displayformat == "DF" else "00:00:00:00"

    xmeml = ET.Element("xmeml", version="4")
    seq = ET.SubElement(xmeml, "sequence", id="sequence-1")
    ET.SubElement(seq, "name").text = seq_name

    def add_rate(parent):
        r = ET.SubElement(parent, "rate")
        ET.SubElement(r, "timebase").text = str(timebase)
        ET.SubElement(r, "ntsc").text = ntsc

    def add_timecode(parent):
        tc = ET.SubElement(parent, "timecode")
        add_rate(tc)
        ET.SubElement(tc, "string").text = tc_str
        ET.SubElement(tc, "frame").text = "0"
        ET.SubElement(tc, "displayformat").text = displayformat

    add_rate(seq)
    add_timecode(seq)
    media = ET.SubElement(seq, "media")

    video = ET.SubElement(media, "video")
    v_sc = ET.SubElement(ET.SubElement(video, "format"), "samplecharacteristics")
    add_rate(v_sc)
    ET.SubElement(v_sc, "width").text = str(WIDTH)
    ET.SubElement(v_sc, "height").text = str(HEIGHT)
    ET.SubElement(v_sc, "anamorphic").text = "FALSE"
    ET.SubElement(v_sc, "pixelaspectratio").text = "square"
    ET.SubElement(v_sc, "fielddominance").text = "none"

    track_v1_broll = ET.SubElement(video, "track")
    track_v2_aroll = ET.SubElement(video, "track")

    audio = ET.SubElement(media, "audio")
    ET.SubElement(audio, "numOutputChannels").text = "2"
    a_sc = ET.SubElement(ET.SubElement(audio, "format"), "samplecharacteristics")
    ET.SubElement(a_sc, "depth").text = "16"
    ET.SubElement(a_sc, "samplerate").text = "48000"

    track_a1_vo = ET.SubElement(audio, "track")
    track_a2_aroll = ET.SubElement(audio, "track")
    track_a3_overlay = ET.SubElement(audio, "track")

    file_registry: dict[str, str] = {}
    file_durations: dict[str, int] = {}
    file_audio_meta: dict[str, tuple[int, int]] = {}
    file_counter, clip_counter, cursor = 1, 1, 0
    min_broll_frames = max(1, sec_to_frames(0.85, rate))
    hard_flash_frames = max(1, sec_to_frames(0.50, rate))
    pending_v1: list[dict] = []

    def flush_v1_block() -> None:
        """Merges frame-continuous carryover clips and absorbs jarring micro-cuts across consecutive VO spans."""
        if not pending_v1:
            return

        # Pass 1: Merge adjacent clips that are frame-continuous from the same source shot
        merged: list[dict] = [dict(pending_v1[0])]
        for item in pending_v1[1:]:
            prev = merged[-1]
            prev_out_f = prev["in_f"] + (prev["end_f"] - prev["start_f"])
            if (
                item["file"] == prev["file"]
                and item["start_f"] == prev["end_f"]
                and abs(item["in_f"] - prev_out_f) <= 2
            ):
                prev["end_f"] = item["end_f"]
                prev["shot_end_f"] = max(prev["shot_end_f"], item["shot_end_f"])
            else:
                merged.append(dict(item))

        # Pass 2: Absorb micro-clips shorter than min_broll_frames (~0.85s) preferring safe in-shot headroom
        while len(merged) > 1:
            durs = [it["end_f"] - it["start_f"] for it in merged]
            idx = min(range(len(merged)), key=lambda i: durs[i])
            dur_f = durs[idx]
            if dur_f >= min_broll_frames:
                break

            cur = merged[idx]
            prev = merged[idx - 1] if idx > 0 else None
            nxt = merged[idx + 1] if (idx + 1 < len(merged)) else None

            prev_head = max(0, prev["shot_end_f"] - (prev["in_f"] + (prev["end_f"] - prev["start_f"]))) if prev else -1
            nxt_back = max(0, nxt["in_f"] - nxt["shot_start_f"]) if nxt else -1
            nxt_fwd = max(0, nxt["shot_end_f"] - (nxt["in_f"] + (nxt["end_f"] - nxt["start_f"]))) if nxt else -1

            if prev is not None and prev_head >= dur_f:
                prev["end_f"] = cur["end_f"]
                merged.pop(idx)
            elif nxt is not None and nxt_back >= dur_f:
                nxt["in_f"] -= dur_f
                nxt["start_f"] = cur["start_f"]
                merged.pop(idx)
            elif prev is not None and nxt is not None and (prev_head + nxt_back) >= dur_f and prev_head > 0 and nxt_back > 0:
                take_prev = min(prev_head, dur_f)
                take_nxt = dur_f - take_prev
                prev["end_f"] += take_prev
                nxt["in_f"] -= take_nxt
                nxt["start_f"] -= take_nxt
                merged.pop(idx)
            elif nxt is not None and nxt_fwd >= dur_f:
                nxt["start_f"] = cur["start_f"]
                merged.pop(idx)
            elif dur_f <= hard_flash_frames:
                # Always eliminate sub-0.5s flash cuts (3-15 frames) using whichever neighbor has the most headroom
                if prev is not None and (nxt is None or prev_head >= max(nxt_back, nxt_fwd)):
                    prev["end_f"] = cur["end_f"]
                elif nxt is not None:
                    pull = min(max(0, nxt["in_f"]), dur_f)
                    nxt["in_f"] -= pull
                    nxt["start_f"] = cur["start_f"]
                merged.pop(idx)
            else:
                break

        for it in merged:
            actual_dur_f = it["end_f"] - it["start_f"]
            if actual_dur_f <= 0:
                continue
            add_clipitem(
                track_v1_broll,
                Path(it["file"]).stem,
                it["file"],
                it["start_f"],
                it["end_f"],
                it["in_f"],
                it["in_f"] + actual_dur_f,
            )

        pending_v1.clear()

    def add_clipitem(track, name, filepath, start_f, end_f, in_f, out_f, is_audio=False, audio_only=False):
        nonlocal file_counter, clip_counter
        resolved = str(Path(filepath).resolve())
        if resolved not in file_durations:
            file_durations[resolved] = max(timebase, sec_to_frames(get_media_duration_sec(resolved), rate))
        f_dur = max(file_durations[resolved], out_f + timebase)

        ci = ET.SubElement(track, "clipitem", id=f"clipitem-{clip_counter}")
        clip_counter += 1
        ET.SubElement(ci, "name").text = name
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(f_dur)
        add_rate(ci)
        ET.SubElement(ci, "start").text = str(start_f)
        ET.SubElement(ci, "end").text = str(end_f)
        ET.SubElement(ci, "in").text = str(in_f)
        ET.SubElement(ci, "out").text = str(out_f)

        if resolved in file_registry:
            ET.SubElement(ci, "file", id=file_registry[resolved])
        else:
            fid = f"file-{file_counter}"
            file_counter += 1
            file_registry[resolved] = fid
            f_el = ET.SubElement(ci, "file", id=fid)
            ET.SubElement(f_el, "name").text = Path(resolved).name
            ET.SubElement(f_el, "pathurl").text = to_premiere_pathurl(resolved)
            add_rate(f_el)
            ET.SubElement(f_el, "duration").text = str(f_dur)
            add_timecode(f_el)
            fm = ET.SubElement(f_el, "media")
            if not audio_only:
                fv_sc = ET.SubElement(ET.SubElement(fm, "video"), "samplecharacteristics")
                add_rate(fv_sc)
                ET.SubElement(fv_sc, "width").text = str(WIDTH)
                ET.SubElement(fv_sc, "height").text = str(HEIGHT)
            if resolved not in file_audio_meta:
                file_audio_meta[resolved] = _probe_audio_meta(resolved)
            a_ch, a_sr = file_audio_meta[resolved]
            fa = ET.SubElement(fm, "audio")
            fa_sc = ET.SubElement(fa, "samplecharacteristics")
            ET.SubElement(fa_sc, "depth").text = "16"
            ET.SubElement(fa_sc, "samplerate").text = str(a_sr)
            ET.SubElement(fa, "channelcount").text = str(a_ch)

        if is_audio:
            st = ET.SubElement(ci, "sourcetrack")
            ET.SubElement(st, "mediatype").text = "audio"
            ET.SubElement(st, "trackindex").text = "1"

    ppro_colors = {
        "red":    (255 << 24) | (0 << 16)   | (0 << 8)   | 255,  # Errors / Failed Downloads / Invalid TS
        "blue":   (255 << 24) | (255 << 16) | (0 << 8)   | 0,    # Suggested A-Roll Fix
        "green":  (255 << 24) | (0 << 16)   | (255 << 8) | 0,    # Editor Notes / Ad-Libs / Animations
        "orange": (255 << 24) | (0 << 16)   | (165 << 8) | 255,  # Mutes / Censors / [AE B-ROLL]
        "yellow": (255 << 24) | (0 << 16)   | (255 << 8) | 255,  # [VO RETAKE]
        "cyan":   (255 << 24) | (255 << 16) | (255 << 8) | 0,    # [KEPT REACTION] (protected chuckle/laugh)
    }

    def add_marker(frame_pos: int, name: str, comment: str, color: str = "green"):
        m = ET.SubElement(seq, "marker")
        ET.SubElement(m, "comment").text = comment
        ET.SubElement(m, "name").text = name
        ET.SubElement(m, "in").text = str(frame_pos)
        ET.SubElement(m, "out").text = "-1"
        ET.SubElement(m, "pproColor").text = str(ppro_colors.get(color, ppro_colors["green"]))

    for ev in timeline:
        if ev["type"] == "vo_span":
            dur_f = max(1, sec_to_frames(ev["duration"], rate))
            in_f = sec_to_frames(ev["src_start"], rate)
            span_end_f = cursor + dur_f
            add_clipitem(track_a1_vo, "VO_Clean", vo_path, cursor, span_end_f, in_f, in_f + dur_f, is_audio=True, audio_only=True)

            if ev.get("is_adlib"):
                add_marker(cursor, "[AD-LIB / ANIMATION]", f"Unscripted VO: {ev['text'][:120]}", color="green")

            for note in ev.get("editor_notes", []):
                title = note.get("marker_title", "")
                if not note.get("urls") and not title.startswith(("[VO RETAKE", "[KEPT REACTION]")):
                    continue
                n_frame = cursor + sec_to_frames(note["offset"], rate)
                url_str = f" | Links: {', '.join(note['urls'])}" if note.get("urls") else ""
                add_marker(
                    n_frame,
                    title or "[EDITOR NOTE]",
                    f"{note['text']}{url_str}",
                    color=note.get("color", "green"),
                )

            flat_brolls = [
                bc for beat in ev["beats"] for bc in beat.get("broll_clips", [])
            ]

            if flat_brolls:
                v1_cursor = cursor
                for i_bc, bc in enumerate(flat_brolls):
                    is_last = i_bc == len(flat_brolls) - 1
                    c_end = span_end_f if is_last else min(span_end_f, v1_cursor + max(1, sec_to_frames(bc["dur"], rate)))
                    actual_dur_f = c_end - v1_cursor
                    if actual_dur_f <= 0:
                        continue
                    c_in = sec_to_frames(bc["in_sec"], rate)
                    s_start_f = sec_to_frames(bc.get("shot_start", bc["in_sec"]), rate)
                    default_end = bc["in_sec"] + bc.get("max_avail", bc["dur"])
                    s_end_f = sec_to_frames(bc.get("shot_end", default_end), rate)
                    pending_v1.append({
                        "file": bc["file"],
                        "start_f": v1_cursor,
                        "end_f": c_end,
                        "in_f": c_in,
                        "shot_start_f": min(c_in, s_start_f),
                        "shot_end_f": max(c_in + actual_dur_f, s_end_f),
                    })
                    v1_cursor = c_end

            cursor = span_end_f

        elif ev["type"] == "aroll":
            if ev.get("invalid_ts"):
                add_marker(cursor, "[INVALID TIMESTAMP]", f"{ev['invalid_ts']} | Link: {ev.get('media_key') or 'none'}", color="red")
                continue

            flush_v1_block()
            dur_f = max(1, sec_to_frames(ev["duration"], rate))
            ep_path = ev.get("ep_path")

            if ep_path and Path(ep_path).exists():
                in_f = sec_to_frames(ev["start"], rate)
                ep_name = f"AROLL_{ev['raw']}"
                add_clipitem(track_v2_aroll, ep_name, ep_path, cursor, cursor + dur_f, in_f, in_f + dur_f)
                add_clipitem(track_a2_aroll, ep_name, ep_path, cursor, cursor + dur_f, in_f, in_f + dur_f, is_audio=True)

                for inote in ev.get("inline_notes", []):
                    add_marker(cursor, inote.get("marker_title", "[EDITOR NOTE]"), inote["text"], color=inote.get("color", "green"))

                ov = ev.get("overlay_audio")
                if ov:
                    ov_start_f = cursor + sec_to_frames(ov["offset_sec"], rate)
                    ov_dur_f = max(1, sec_to_frames(ov["duration"], rate))
                    if ov.get("ep_path") and Path(ov["ep_path"]).exists():
                        ov_in_f = sec_to_frames(ov["in_sec"], rate)
                        add_clipitem(
                            track_a3_overlay, f"OVERLAY_{ov['raw']}", ov["ep_path"],
                            ov_start_f, ov_start_f + ov_dur_f, ov_in_f, ov_in_f + ov_dur_f,
                            is_audio=True, audio_only=True,
                        )
                    else:
                        add_marker(ov_start_f, "[FAILED OVERLAY AUDIO]", f"{ov['raw']} | Link: {ov.get('media_key')}", color="red")

                if ev.get("ts_warning"):
                    add_marker(cursor, "[CHECK A-ROLL TIMESTAMP]", ev["ts_warning"], color="red")
                elif ev.get("ts_suggestion"):
                    add_marker(cursor, "[SUGGESTED A-ROLL FIX]", ev["ts_suggestion"], color="blue")
                elif ev.get("align_score", 1.0) < 0.65:
                    add_marker(cursor, "[CHECK A-ROLL POSITION]", f"Low script/VO match for {ev['raw']}", color="red")
            else:
                add_marker(
                    cursor,
                    "[FAILED A-ROLL DOWNLOAD]",
                    f"{ev['raw']} ({ev['duration']:.2f}s gap reserved) | Link: {ev.get('media_key') or 'missing link'}",
                    color="red",
                )

            cursor += dur_f

    flush_v1_block()
    ET.SubElement(seq, "duration").text = str(cursor)
    ET.indent(xmeml, space="  ")
    body = ET.tostring(xmeml, encoding="unicode")
    out_text = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + body + "\n"
    Path(out_xml).write_text(out_text, encoding="utf-8")
    return str(Path(out_xml).resolve())
