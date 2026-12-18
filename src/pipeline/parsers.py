import hashlib
import json
import re
from pathlib import Path

from docx import Document

from config import (
    BG_CLIP_REGEX,
    DIVIDER_REGEX,
    DOUBLE_END_TYPO_REGEX,
    DRIVE_ID_REGEX,
    EDITOR_NOTE_REGEX,
    EXCOP_HEADER_REGEX,
    MUTE_CENSOR_REGEX,
    OVERLAY_SOUND_REGEX,
    PLAY_CLIP_REGEX,
    PRONUNCIATION_REGEX,
    TS_RANGE_REGEX,
    URL_REGEX,
    VO_NOTE_REGEX,
    YT_ID_REGEX,
    fmt_ts,
    parse_ts_to_sec,
)
from pipeline.downloader import scan_local_videos


def extract_para_urls(para, rels) -> list[str]:
    """Returns ordered list of unique http(s) URLs from Word hyperlinks and inline raw text."""
    urls = []
    for elem in para._element.iter():
        if elem.tag.endswith("hyperlink"):
            r_id = elem.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            if r_id and r_id in rels:
                u = rels[r_id].target_ref.strip().rstrip(".,);]")
                if u.startswith("http") and u not in urls:
                    urls.append(u)
    for raw_u in URL_REGEX.findall(para.text):
        u = raw_u.strip().rstrip(".,);]")
        if u.startswith("http") and u not in urls:
            urls.append(u)
    return urls


def parse_cartoon_docx(docx_path: str) -> tuple[list[dict], set[str], set[str]]:
    """Parses Cartoon / Video Essay .docx scripts without performing any network calls."""
    doc = Document(docx_path)
    rels = doc.part.rels

    script_blocks = []
    needed_drive_ids = set()
    needed_urls = set()
    pending_media_key = None
    in_clip_block = False

    def classify_urls(raw_urls: list[str]) -> tuple[list[str], list[str]]:
        media_links, ref_urls = [], []
        for u in raw_urls:
            dm = DRIVE_ID_REGEX.search(u)
            if dm:
                key = f"drive:{dm.group(1)}"
                if key not in media_links:
                    media_links.append(key)
                continue
            ym = YT_ID_REGEX.search(u)
            if ym:
                norm_yt = f"https://www.youtube.com/watch?v={ym.group(1)}"
                if norm_yt not in media_links:
                    media_links.append(norm_yt)
                continue
            if u not in ref_urls:
                ref_urls.append(u)
        return media_links, ref_urls

    def emit_arolls(matches, link_list):
        for idx, m in enumerate(matches):
            start_s = parse_ts_to_sec(m.group(1))
            end_s = parse_ts_to_sec(m.group(2))
            m_key = link_list[idx] if idx < len(link_list) else (link_list[0] if link_list else pending_media_key)
            did = None
            if m_key:
                if m_key.startswith("drive:"):
                    did = m_key[6:]
                    needed_drive_ids.add(did)
                elif m_key.startswith("http"):
                    needed_urls.add(m_key)
            script_blocks.append({
                "type": "aroll",
                "start": start_s,
                "end": end_s,
                "duration": max(0.5, end_s - start_s),
                "drive_id": did,
                "media_key": m_key,
                "raw": f"Clip@ {m.group(1).strip()}-{m.group(2).strip()}",
                "invalid_ts": None if end_s > start_s else f"Backward/zero timestamp ({m.group(1)}-{m.group(2)})",
            })

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text or DIVIDER_REGEX.match(text) or VO_NOTE_REGEX.match(text):
            continue

        raw_urls = extract_para_urls(para, rels)
        media_links, ref_urls = classify_urls(raw_urls)
        ts_matches = list(TS_RANGE_REGEX.finditer(text))
        text_no_urls = URL_REGEX.sub("", text).strip()

        if PLAY_CLIP_REGEX.search(text):
            if media_links:
                pending_media_key = media_links[0]
            if ts_matches:
                emit_arolls(ts_matches, media_links)
                pending_media_key = None
                in_clip_block = False
            else:
                in_clip_block = True
        elif media_links and not ts_matches and not text_no_urls:
            pending_media_key = media_links[0]
            in_clip_block = True
        elif ts_matches and (in_clip_block or pending_media_key):
            emit_arolls(ts_matches, media_links)
            pending_media_key = None
            in_clip_block = False
        elif EDITOR_NOTE_REGEX.search(text):
            in_clip_block = False
            all_refs = ref_urls + [u for u in media_links if u.startswith("http") and u not in ref_urls]
            script_blocks.append({
                "type": "editor_note",
                "text": text,
                "urls": all_refs,
                "color": "orange" if MUTE_CENSOR_REGEX.search(text) else "green",
                "marker_title": "[MUTE / CENSOR]" if MUTE_CENSOR_REGEX.search(text) else "[EDITOR NOTE]",
            })
        else:
            in_clip_block = False
            pending_media_key = None
            script_blocks.append({"type": "narration", "text": text})
            all_refs = ref_urls + [u for u in media_links if u.startswith("http") and u not in ref_urls]
            if all_refs:
                script_blocks.append({
                    "type": "editor_note",
                    "text": f"Ref for: '{text[:80]}'",
                    "urls": all_refs,
                    "color": "green",
                    "marker_title": "[EDITOR NOTE]",
                })

    return script_blocks, needed_drive_ids, needed_urls


def parse_excop_docx(docx_path: str) -> tuple[list[dict], set[str], set[str]]:
    """Parses Ex-Cop / True Crime .docx scripts without performing any network calls."""
    doc = Document(docx_path)
    rels = doc.part.rels

    script_blocks = []
    needed_urls = set()
    needed_drive_ids = set()

    def register_media_ref(url: str | None) -> str | None:
        if not url:
            return None
        m = DRIVE_ID_REGEX.search(url)
        if m:
            did = m.group(1)
            needed_drive_ids.add(did)
            return f"drive:{did}"
        yt_m = YT_ID_REGEX.search(url)
        if yt_m:
            url = f"https://www.youtube.com/watch?v={yt_m.group(1)}"
        needed_urls.add(url)
        return url

    for para in doc.paragraphs:
        raw_text = para.text.strip()
        if not raw_text or DIVIDER_REGEX.match(raw_text) or EXCOP_HEADER_REGEX.match(raw_text):
            continue

        urls = extract_para_urls(para, rels)
        ts_matches = list(TS_RANGE_REGEX.finditer(raw_text))

        # 1. Retroactive background-clip line after bare timestamp(s)
        if BG_CLIP_REGEX.search(raw_text) and not ts_matches:
            converted = []
            while script_blocks and script_blocks[-1]["type"] == "aroll" and script_blocks[-1].get("from_prev_para"):
                converted.append(script_blocks.pop())
            if converted:
                converted.reverse()
                summary = ", ".join(f"{c['raw']} ({c.get('media_key') or 'no link'})" for c in converted)
                script_blocks.append({
                    "type": "editor_note",
                    "text": f"[AE B-ROLL] {raw_text} | Clips: {summary}",
                    "urls": [c["media_key"] for c in converted if c.get("media_key") and str(c["media_key"]).startswith("http")],
                    "color": "orange",
                    "marker_title": "[AE B-ROLL]",
                })
            else:
                script_blocks.append({
                    "type": "editor_note",
                    "text": raw_text,
                    "urls": urls,
                    "color": "orange",
                    "marker_title": "[AE B-ROLL]",
                })
            continue

        for blk in script_blocks[-5:]:
            blk["from_prev_para"] = False

        # 2. Inline background clip note
        if BG_CLIP_REGEX.search(raw_text) and ts_matches:
            script_blocks.append({
                "type": "editor_note",
                "text": raw_text,
                "urls": urls,
                "color": "orange",
                "marker_title": "[AE B-ROLL]",
            })
            continue

        # 3. Standalone @editor note
        if EDITOR_NOTE_REGEX.search(raw_text) and not ts_matches:
            is_censor = bool(MUTE_CENSOR_REGEX.search(raw_text))
            script_blocks.append({
                "type": "editor_note",
                "text": raw_text,
                "urls": urls,
                "color": "orange" if is_censor else "green",
                "marker_title": "[MUTE / CENSOR]" if is_censor else "[EDITOR NOTE]",
            })
            continue

        # 4. Clip / timestamp line
        text_stripped = URL_REGEX.sub("", raw_text)
        text_stripped = TS_RANGE_REGEX.sub("", text_stripped)
        text_stripped = re.sub(r"play\s+clip|cut\s+to|then\s+jump\s+to", "", text_stripped, flags=re.IGNORECASE)
        is_clip_line = bool(ts_matches) and (
            bool(urls)
            or raw_text.startswith("(")
            or re.match(r"^(?:play\s+clip\s+)?(?:\d{1,2}:)?\d{1,2}:\s*\d{2}", raw_text, re.IGNORECASE)
            or len(re.sub(r"[^a-zA-Z]", "", text_stripped)) < 25
        )

        if is_clip_line:
            if DOUBLE_END_TYPO_REGEX.search(raw_text):
                script_blocks.append({
                    "type": "aroll",
                    "start": 0.0,
                    "end": 0.0,
                    "duration": 0.0,
                    "media_key": register_media_ref(urls[0]) if urls else None,
                    "raw": raw_text[:80],
                    "invalid_ts": f"Ambiguous/malformed timestamp: {raw_text[:80]}",
                    "from_prev_para": True,
                })
                continue

            ov_match = OVERLAY_SOUND_REGEX.search(raw_text)
            if ov_match and len(ts_matches) >= 2:
                main_m = ts_matches[0]
                m_start = parse_ts_to_sec(main_m.group(1))
                m_end = parse_ts_to_sec(main_m.group(2))
                ov_at = parse_ts_to_sec(ov_match.group(1))
                ov_in = parse_ts_to_sec(ov_match.group(2))
                ov_out = parse_ts_to_sec(ov_match.group(3))
                main_key = register_media_ref(urls[0]) if len(urls) >= 1 else None
                ov_key = register_media_ref(urls[1]) if len(urls) >= 2 else main_key
                invalid_msg = None if m_end > m_start else f"Backward timestamp ({main_m.group(1)}-{main_m.group(2)})"
                script_blocks.append({
                    "type": "aroll",
                    "start": m_start,
                    "end": m_end,
                    "duration": max(0.0, m_end - m_start),
                    "media_key": main_key,
                    "raw": f"{main_m.group(1).strip()}-{main_m.group(2).strip()}",
                    "invalid_ts": invalid_msg,
                    "overlay_audio": {
                        "media_key": ov_key,
                        "offset_sec": max(0.0, ov_at - m_start),
                        "in_sec": ov_in,
                        "duration": max(0.5, ov_out - ov_in),
                        "raw": f"Overlay {ov_match.group(2).strip()}-{ov_match.group(3).strip()} @ {ov_match.group(1).strip()}",
                    } if ov_out > ov_in else None,
                    "from_prev_para": True,
                })
                continue

            inline_note_text = URL_REGEX.sub("", raw_text)
            inline_note_text = TS_RANGE_REGEX.sub("", inline_note_text)
            inline_note_text = re.sub(r"play\s+clip|cut\s+to", "", inline_note_text, flags=re.IGNORECASE)
            inline_note_text = re.sub(r"^[\s\(\)\[\]\-–—,:;]+|[\s\(\)\[\]\-–—,:;]+$", "", inline_note_text)

            for idx, m in enumerate(ts_matches):
                start_s = parse_ts_to_sec(m.group(1))
                end_s = parse_ts_to_sec(m.group(2))
                u = urls[idx] if idx < len(urls) else (urls[0] if urls else None)
                m_key = register_media_ref(u) if u else None
                invalid_msg = None if end_s > start_s else f"Backward/zero timestamp ({m.group(1)}-{m.group(2)})"

                inline_notes = []
                if idx == 0 and len(inline_note_text) >= 4:
                    is_censor = bool(MUTE_CENSOR_REGEX.search(inline_note_text))
                    inline_notes.append({
                        "text": inline_note_text,
                        "color": "orange" if is_censor else "green",
                        "marker_title": "[MUTE / CENSOR]" if is_censor else "[EDITOR NOTE]",
                    })

                script_blocks.append({
                    "type": "aroll",
                    "start": start_s,
                    "end": end_s,
                    "duration": max(0.0, end_s - start_s),
                    "media_key": m_key,
                    "raw": f"{m.group(1).strip()}-{m.group(2).strip()}",
                    "invalid_ts": invalid_msg,
                    "inline_notes": inline_notes,
                    "from_prev_para": True,
                })
            continue

        # 5. Spoken narration
        clean_narration = raw_text
        inline_ed = re.findall(r"\(\s*@\s*editor[^)]*\)", clean_narration, flags=re.IGNORECASE)
        for ed in inline_ed:
            clean_narration = clean_narration.replace(ed, " ")
            is_censor = bool(MUTE_CENSOR_REGEX.search(ed))
            script_blocks.append({
                "type": "editor_note",
                "text": ed.strip("() "),
                "urls": urls,
                "color": "orange" if is_censor else "green",
                "marker_title": "[MUTE / CENSOR]" if is_censor else "[EDITOR NOTE]",
            })

        clean_narration = PRONUNCIATION_REGEX.sub("", clean_narration)
        clean_narration = re.sub(r"\s{2,}", " ", clean_narration).strip()
        if clean_narration:
            script_blocks.append({"type": "narration", "text": clean_narration})

    return script_blocks, needed_drive_ids, needed_urls


def audit_script(docx_path: str, media_dir: str, mode: str = "cartoon") -> tuple[str, list[list]]:
    """Instant dry-run inspection of a .docx script against cached/local media without downloading."""
    if not docx_path or not Path(docx_path).exists():
        return "**Upload a `.docx` script first to run an audit.**", []

    blocks, drive_ids, web_urls = (
        parse_cartoon_docx(docx_path) if mode == "cartoon" else parse_excop_docx(docx_path)
    )

    m_dir = Path(media_dir.strip().strip('"')) if media_dir else None
    drive_cache = {}
    url_cache = {}
    local_videos = []
    if m_dir and m_dir.is_dir():
        dm = m_dir / "drive_id_map.json"
        um = m_dir / "url_id_map.json"
        if dm.exists():
            try:
                drive_cache = json.loads(dm.read_text(encoding="utf-8"))
            except Exception:
                pass
        if um.exists():
            try:
                url_cache = json.loads(um.read_text(encoding="utf-8"))
            except Exception:
                pass
        local_videos = scan_local_videos(str(m_dir))

    def is_cached(m_key: str | None) -> tuple[bool, str]:
        if not m_key:
            return False, "Missing link"
        if m_key.startswith("drive:"):
            did = m_key[6:]
            p = drive_cache.get(did)
            if p and Path(p).exists():
                return True, Path(p).name
            return False, f"Drive download ({did[:12]}...)"
        p = url_cache.get(m_key)
        if p and Path(p).exists():
            return True, Path(p).name
        u_hash = hashlib.md5(m_key.encode("utf-8")).hexdigest()[:10]
        yt_m = YT_ID_REGEX.search(m_key)
        yt_id = yt_m.group(1) if yt_m else None
        hit = next(
            (lv for lv in local_videos if lv.name.startswith(f"{u_hash}_") or (yt_id and yt_id in lv.name)),
            None,
        )
        if hit:
            return True, hit.name
        return False, f"Web download ({m_key[:46]})"

    rows = []
    n_aroll = n_cached = n_download = n_invalid = n_missing = n_notes = n_overlays = 0
    row_num = 0
    for blk in blocks:
        if blk["type"] == "aroll":
            n_aroll += 1
            row_num += 1
            m_key = blk.get("media_key")
            ts_lbl = f"{fmt_ts(blk['start'])} - {fmt_ts(blk['end'])}" if not blk.get("invalid_ts") else blk["raw"]
            dur_lbl = f"{blk['duration']:.1f}s" if not blk.get("invalid_ts") else "0.0s"
            if blk.get("invalid_ts"):
                n_invalid += 1
                status = "INVALID TS"
                detail = blk["invalid_ts"]
            elif not m_key:
                n_missing += 1
                status = "NO LINK"
                detail = "Attach a Drive or URL hyperlink in .docx"
            else:
                ok, detail = is_cached(m_key)
                if ok:
                    n_cached += 1
                    status = "LOCAL / CACHED"
                else:
                    n_download += 1
                    status = "TO DOWNLOAD"
            rows.append([row_num, "A-Roll", ts_lbl, dur_lbl, status, detail])
            if blk.get("overlay_audio"):
                n_overlays += 1
                row_num += 1
                ov = blk["overlay_audio"]
                ok_ov, det_ov = is_cached(ov.get("media_key"))
                rows.append([row_num, "A3 Overlay", ov["raw"], f"{ov['duration']:.1f}s", "LOCAL / CACHED" if ok_ov else "TO DOWNLOAD", det_ov])
        elif blk["type"] == "editor_note":
            n_notes += 1
            row_num += 1
            rows.append([row_num, blk.get("marker_title", "[NOTE]"), "—", "—", blk.get("color", "green").upper(), blk["text"][:90]])

    narr_words = sum(len(b["text"].split()) for b in blocks if b["type"] == "narration")
    summary = (
        f"**Audit Summary:** `{narr_words:,}` narration words · `{n_aroll}` A-rolls "
        f"(`{n_cached}` cached, `{n_download}` to download, `{n_invalid}` invalid TS, `{n_missing}` missing link) · "
        f"`{n_overlays}` A3 overlays · `{n_notes}` notes/markers · `{len(local_videos)}` local videos found."
    )
    return summary, rows


_PROPER_NOUN_STOP = {
    "The", "This", "That", "These", "Those", "When", "Where", "While", "What",
    "Which", "Who", "Whom", "Whose", "Why", "How", "Here", "There", "Then",
    "Than", "They", "Them", "Their", "There's", "They're", "After", "Before",
    "Because", "Since", "Although", "Though", "Unless", "Until", "However",
    "Meanwhile", "Instead", "Finally", "First", "Second", "Third", "Next",
    "Last", "Later", "Soon", "Now", "Just", "Even", "Still", "Also", "Only",
    "Very", "Much", "More", "Most", "Some", "Many", "Every", "Each", "Both",
    "Other", "Another", "Such", "Into", "From", "With", "Without", "About",
    "Over", "Under", "Again", "Back", "Down", "Well", "Like", "Yes", "Yeah",
    "But", "And", "For", "Not", "You", "Your", "You're", "Our", "His", "Her",
    "Its", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
    "Nine", "Ten", "Episode", "Season", "Scene", "Clip", "Intro", "Outro",
    "Part", "Video", "Show", "Movie", "Series", "Editor", "Script",
}


def _fallback_extract_hints(narr_text: str, max_items: int = 12) -> str:
    """Extracts frequent capitalized character/location phrases when Ollama is unavailable."""
    from collections import Counter

    # Grab mid-sentence capitalized 1-2 word phrases (skipping right after .!?)
    counts: Counter = Counter()
    pattern = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z']{2,}(?:\s+(?:of|the)\s+[A-Z][a-z']{2,}|\s+[A-Z][a-z']{2,})?)\b")
    for m in pattern.finditer(narr_text):
        phrase = m.group(1).strip()
        first_w = phrase.split()[0]
        if phrase in _PROPER_NOUN_STOP or first_w in _PROPER_NOUN_STOP:
            continue
        counts[phrase] += 1

    # Drop single-word entries already covered by a more frequent multi-word name
    ranked = [p for p, _ in counts.most_common(30)]
    chosen = []
    for item in ranked:
        if " " not in item and any(item in other.split() and other != item for other in chosen):
            continue
        chosen.append(item)
        if len(chosen) >= max_items:
            break
    return ", ".join(chosen)


def detect_show_and_hints(docx_path: str, ollama_model: str = "qwen2.5:7b") -> tuple[str | None, str | None, str]:
    """
    Scans a Cartoon/Essay .docx script (no downloads) and detects the show/movie name
    plus main characters, objects, and locations for B-roll hints.
    Uses local Ollama if running, otherwise falls back to proper-noun frequency extraction.
    """
    import urllib.request

    if not docx_path or not Path(docx_path).exists():
        return None, None, "*Upload a `.docx` script first before scanning.*"

    blocks, _, _ = parse_cartoon_docx(docx_path)
    narr_chunks = [b["text"] for b in blocks if b["type"] == "narration"]
    full_text = "\n".join(narr_chunks).strip()
    if not full_text:
        return None, None, "*No narration text found in the uploaded `.docx`.*"

    # Sample start, middle, and end so long scripts fit comfortably in a quick prompt
    if len(full_text) <= 3600:
        sample = full_text
    else:
        mid = len(full_text) // 2
        sample = (
            full_text[:1600]
            + "\n...\n"
            + full_text[mid - 500 : mid + 500]
            + "\n...\n"
            + full_text[-1000:]
        )

    clean_model = (ollama_model or "qwen2.5:7b").strip()
    url = "http://127.0.0.1:11434/api/generate"
    prompt = (
        "Read this YouTube video essay script excerpt and identify:\n"
        "1. show_name: the exact name of the main TV show, cartoon, anime, or movie being discussed.\n"
        "2. hints: a comma-separated list of 8 to 14 main characters, iconic objects, and recurring locations "
        "mentioned in the script (short visual names useful for B-roll search).\n"
        'Return ONLY valid JSON: {"show_name": "...", "hints": "item1, item2, item3"}\n\n'
        f"Script excerpt:\n{sample}"
    )
    payload = json.dumps({
        "model": clean_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }).encode("utf-8")

    try:
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = json.loads(resp.read().decode("utf-8")).get("response", "{}")
            parsed = json.loads(raw)
        show = str(parsed.get("show_name", "")).strip()
        raw_hints = parsed.get("hints", "")
        if isinstance(raw_hints, list):
            hints = ", ".join(str(x).strip() for x in raw_hints if str(x).strip())
        else:
            hints = str(raw_hints).strip()
        try:
            unload_req = urllib.request.Request(
                url,
                data=json.dumps({"model": clean_model, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(unload_req, timeout=5).read()
        except Exception:
            pass
        if show or hints:
            return show or None, hints or None, f"*Detected via Ollama (`{clean_model}`).*"
    except Exception:
        pass

    fallback_hints = _fallback_extract_hints(full_text)
    if fallback_hints:
        return None, fallback_hints, "*Ollama offline — filled character/place hints from script keywords (verify Show Name).*"
    return None, None, "*Ollama offline and no recurring proper nouns found — enter Show Name manually.*"
