import re
from pathlib import Path

import numpy as np

from config import (
    FILLER_WORDS,
    LAUGH_REACTION_REGEX,
    check_cancel,
    clean_word,
    fmt_ts,
    text_partial_ratio,
    text_ratio,
)
from pipeline.audio_vo import refine_aroll_cut
from pipeline.media_io import get_media_duration_sec


def _gather_context(script_blocks: list[dict], idx: int, window_words: int) -> tuple[str, str]:
    before_words, after_words = [], []
    for j in range(idx - 1, -1, -1):
        if script_blocks[j]["type"] == "narration":
            before_words = [clean_word(w) for w in script_blocks[j]["text"].split() if clean_word(w)] + before_words
            if len(before_words) >= window_words:
                break
    for j in range(idx + 1, len(script_blocks)):
        if script_blocks[j]["type"] == "narration":
            after_words += [clean_word(w) for w in script_blocks[j]["text"].split() if clean_word(w)]
            if len(after_words) >= window_words:
                break
    return " ".join(before_words[-window_words:]), " ".join(after_words[:window_words])


def _normalize_script_text(script_blocks: list[dict]) -> tuple[list[str], str]:
    narrations = []
    for b in script_blocks:
        if b["type"] == "narration":
            cleaned = " ".join(clean_word(w) for w in b["text"].split() if clean_word(w))
            if cleaned:
                narrations.append(cleaned)
    return narrations, " ".join(narrations)


def _best_script_match(phrase_clean: str, script_narrations: list[str]) -> float:
    if not phrase_clean or not script_narrations:
        return 1.0
    best = 0.0
    for n_text in script_narrations:
        if phrase_clean in n_text:
            return 1.0
        sc = text_partial_ratio(phrase_clean, n_text)
        if sc > best:
            best = sc
            if best >= 0.92:
                break
    return best


def _pick_beat_soft_cap(beat_idx: int, span_start: float) -> float:
    """Deterministic ~30/40/30 pacing cap (1s / 2s / 3s), reserving ~3.7s rarely for long unbroken clauses."""
    seed = (int(round(span_start * 100)) * 31 + beat_idx * 17) & 0xFFFFFFFF
    u = ((seed * 1664525 + 1013904223) & 0xFFFFFFFF) / 4294967296.0
    if u < 0.30:
        return 1.35 + (u / 0.30) * 0.35          # 1.35s – 1.70s (short)
    if u < 0.70:
        return 1.85 + ((u - 0.30) / 0.40) * 0.65 # 1.85s – 2.50s (ideal ~2s)
    if u < 0.96:
        return 2.60 + ((u - 0.70) / 0.26) * 0.60 # 2.60s – 3.20s (long)
    return 3.55 + ((u - 0.96) / 0.04) * 0.35     # 3.55s – 3.90s (sparing 4s)


def build_beats_for_span(words: list[dict], span_start: float, span_end: float) -> tuple[list[dict], str]:
    """
    Splits a VO span tightly on sentence boundaries, pauses, and clauses so B-roll never
    drags past a topic shift, targeting 1s-3s pacing (2s ideal, ~30/40/30, 4s sparingly).
    """
    span_words = [w for w in words if w["end"] > span_start and w["start"] < span_end]
    beats, b_start, b_words = [], span_start, []
    soft_cap = _pick_beat_soft_cap(0, span_start)
    n_sw = len(span_words)

    for i, w in enumerate(span_words):
        b_words.append(w)
        cur_dur = w["end"] - b_start
        next_w = span_words[i + 1] if (i + 1 < n_sw) else None
        next_gap = (next_w["start"] - w["end"]) if next_w is not None else 0.0
        rem_after = (span_end - w["end"])

        token_stripped = w["word"].rstrip('"\')]')
        last_ch = token_stripped[-1:] if token_stripped else ""
        is_sent_end = last_ch in ".!?"
        is_clause_end = last_ch in ",;:"
        is_pause = next_gap >= 0.28

        should_split = False
        if is_sent_end and cur_dur >= 0.85:
            should_split = True
        elif is_pause and cur_dur >= 1.15:
            should_split = True
        elif is_clause_end and cur_dur >= 1.45:
            should_split = True
        elif cur_dur >= soft_cap and rem_after >= 0.75:
            should_split = True
        elif cur_dur >= 3.25 and not (is_sent_end or rem_after < 0.55):
            should_split = True

        if should_split:
            # Snap cut to the pause midpoint (capped slightly past word end) for crisp audio-visual cuts
            pad_cut = min(next_gap * 0.5, 0.12) if next_gap > 0.0 else 0.0
            b_end = min(span_end, w["end"] + pad_cut)
            beats.append([b_start, b_end, " ".join(x["word"] for x in b_words), is_sent_end])
            b_start, b_words = b_end, []
            soft_cap = _pick_beat_soft_cap(len(beats), span_start)

    rem_dur = span_end - b_start
    rem_txt = " ".join(x["word"] for x in b_words)
    if rem_dur > 0.01:
        prev_was_sent = bool(beats and beats[-1][3])
        prev_dur = (beats[-1][1] - beats[-1][0]) if beats else 99.0
        merge_limit = 0.55 if prev_was_sent else 0.80
        if beats and rem_dur < merge_limit and (prev_dur + rem_dur) <= 3.85:
            beats[-1][1] = span_end
            if rem_txt:
                beats[-1][2] = (beats[-1][2] + " " + rem_txt).strip()
        else:
            beats.append([b_start, span_end, rem_txt, True])

    if not beats:
        beats.append([span_start, span_end, "", True])

    full_txt = " ".join(x["word"] for x in span_words)
    out = [
        {"start_offset": bs - span_start, "duration": be - bs, "text": bt or full_txt}
        for bs, be, bt, _ in beats
        if (be - bs) > 0.01
    ]
    return out, full_txt


def align_timeline_monotonic(
    words: list[dict],
    speech_spans: list[tuple[float, float]],
    script_blocks: list[dict],
    media_map: dict,
    snap_aroll_edges: bool = False,
    exact_timestamps: bool = False,
    cancel_event=None,
) -> list[dict]:
    """Monotonically sandwich-aligns A-rolls and @editor notes against Whisper VO words."""
    aroll_anchors = []
    for idx, blk in enumerate(script_blocks):
        if blk["type"] != "aroll":
            continue
        before_s, after_s = _gather_context(script_blocks, idx, window_words=25)
        aroll_anchors.append({"aroll": blk, "before": before_s, "after": after_s})

    vo_clean = [w["clean"] for w in words]
    n_words = len(words)
    placements = []
    min_idx = 0

    for a_i, anchor in enumerate(aroll_anchors):
        check_cancel(cancel_event)
        if not anchor["before"] and min_idx == 0:
            placements.append((0.0, anchor["aroll"], 1.0))
            continue

        remaining = len(aroll_anchors) - a_i
        max_idx = n_words if remaining == 1 else min(n_words, min_idx + max(250, int((n_words - min_idx) * 0.45)))

        best_idx, best_score = min_idx, -1.0
        for pos in range(min_idx, max_idx, 2):
            vo_before = " ".join(vo_clean[max(0, pos - 25) : pos])
            vo_after = " ".join(vo_clean[pos : min(n_words, pos + 25)])
            s_before = text_ratio(vo_before, anchor["before"]) if anchor["before"] else 0.0
            s_after = text_ratio(vo_after, anchor["after"]) if anchor["after"] else 0.0
            pause_gap = (words[pos]["start"] - words[pos - 1]["end"]) if (0 < pos < n_words) else 0.0
            pause_bonus = 0.12 if pause_gap >= 0.45 else (0.05 if pause_gap >= 0.25 else 0.0)
            total = s_before + s_after + pause_bonus
            if total > best_score:
                best_score, best_idx = total, pos

        snap_start = max(1, best_idx - 6, min_idx)
        snap_end = min(n_words - 1, best_idx + 6)
        best_pause_idx, best_pause = best_idx, -1.0
        for p in range(snap_start, snap_end + 1):
            gap = words[p]["start"] - words[p - 1]["end"]
            if gap > best_pause:
                best_pause, best_pause_idx = gap, p

        split_time = (
            (words[best_pause_idx - 1]["end"] + words[best_pause_idx]["start"]) / 2.0
            if (0 < best_pause_idx < n_words)
            else (words[-1]["end"] if words else 0.0)
        )
        min_idx = best_pause_idx
        placements.append((split_time, anchor["aroll"], best_score))

    note_placements = []
    note_min_idx = 0
    for idx, blk in enumerate(script_blocks):
        if blk["type"] != "editor_note":
            continue
        check_cancel(cancel_event)
        b_str, a_str = _gather_context(script_blocks, idx, window_words=20)
        best_idx, best_score = note_min_idx, -1.0
        for pos in range(note_min_idx, n_words, 2):
            vb = " ".join(vo_clean[max(0, pos - 20) : pos])
            va = " ".join(vo_clean[pos : min(n_words, pos + 20)])
            sc = (text_ratio(vb, b_str) if b_str else 0.0) + (text_ratio(va, a_str) if a_str else 0.0)
            if sc > best_score:
                best_score, best_idx = sc, pos
        note_time = words[best_idx]["start"] if best_idx < n_words else (words[-1]["end"] if words else 0.0)
        note_min_idx = best_idx
        note_placements.append({
            "time": note_time,
            "text": blk["text"],
            "urls": blk.get("urls", []),
            "color": blk.get("color", "green"),
            "marker_title": blk.get("marker_title", "[EDITOR NOTE]"),
        })

    script_narrations, _ = _normalize_script_text(script_blocks)

    def make_aroll_event(aroll: dict, score: float) -> dict:
        lookup_key = aroll.get("media_key") or aroll.get("drive_id")
        ep_path = media_map.get(lookup_key) if lookup_key else None
        a_start, a_end, ts_warn = aroll["start"], aroll["end"], None
        invalid_ts = aroll.get("invalid_ts")

        if not invalid_ts and ep_path and Path(ep_path).exists():
            if exact_timestamps:
                ep_dur = get_media_duration_sec(ep_path)
                if a_end <= a_start or a_start >= ep_dur:
                    invalid_ts = f"Timestamp out of bounds ({fmt_ts(a_start)}-{fmt_ts(a_end)}, file is {fmt_ts(ep_dur)})"
                elif a_end > ep_dur + 2.0:
                    ts_warn = f"End exceeds file ({fmt_ts(a_end)} > {fmt_ts(ep_dur)}); clamped."
                    a_end = ep_dur
            else:
                a_start, a_end, ts_warn = refine_aroll_cut(
                    ep_path, a_start, a_end, snap_edges=snap_aroll_edges, max_dur_warn=45.0
                )

        ov = aroll.get("overlay_audio")
        ov_resolved = None
        if ov:
            ov_resolved = dict(ov)
            ov_resolved["ep_path"] = media_map.get(ov.get("media_key")) if ov.get("media_key") else None

        return {
            "type": "aroll",
            "start": a_start,
            "end": a_end,
            "duration": 0.0 if invalid_ts else max(0.5, a_end - a_start),
            "drive_id": aroll.get("drive_id"),
            "media_key": lookup_key,
            "ep_path": ep_path,
            "raw": aroll["raw"],
            "align_score": score,
            "ts_warning": ts_warn,
            "ts_suggestion": None,
            "invalid_ts": invalid_ts,
            "inline_notes": aroll.get("inline_notes", []),
            "overlay_audio": ov_resolved,
        }

    def emit_vo_span(span_start: float, span_end: float, out_list: list) -> None:
        if span_end - span_start < 0.15:
            return
        beats, full_txt = build_beats_for_span(words, span_start, span_end)
        clean_span = " ".join(clean_word(w) for w in full_txt.split() if clean_word(w))
        if len(clean_span.split()) >= 5:
            best_sim = _best_script_match(clean_span, script_narrations)
        else:
            best_sim = 1.0
        out_list.append({
            "type": "vo_span",
            "src_start": span_start,
            "src_end": span_end,
            "duration": span_end - span_start,
            "text": full_txt,
            "is_adlib": (best_sim < 0.52) and (not exact_timestamps),
            "editor_notes": [],
            "beats": beats,
        })

    timeline, p_idx = [], 0
    for sp_start, sp_end in speech_spans:
        cur = sp_start
        while p_idx < len(placements) and placements[p_idx][0] <= sp_end:
            split_t, aroll, score = placements[p_idx]
            if split_t > cur + 0.15:
                emit_vo_span(cur, min(split_t, sp_end), timeline)
                cur = min(split_t, sp_end)
            timeline.append(make_aroll_event(aroll, score))
            p_idx += 1
        if sp_end > cur + 0.15:
            emit_vo_span(cur, sp_end, timeline)

    while p_idx < len(placements):
        _, aroll, score = placements[p_idx]
        timeline.append(make_aroll_event(aroll, score))
        p_idx += 1

    vo_spans = [ev for ev in timeline if ev["type"] == "vo_span"]
    if vo_spans and note_placements:
        for note in note_placements:
            t = note["time"]
            target = next((s for s in vo_spans if s["src_start"] <= t <= s["src_end"]), None)
            if target is None:
                target = min(vo_spans, key=lambda s: min(abs(s["src_start"] - t), abs(s["src_end"] - t)))
            offset = min(max(0.0, t - target["src_start"]), target["duration"])
            target["editor_notes"].append({
                "offset": offset,
                "text": note["text"],
                "urls": note["urls"],
                "color": note["color"],
                "marker_title": note["marker_title"],
            })

    return timeline


# ==========================================
# SAFE VO RETAKE DETECTOR / SPLITTER / AUTO-CUTTER
# ==========================================
def _has_laugh_or_reaction(raw_words: list[dict]) -> bool:
    joined = " ".join(w["word"] for w in raw_words)
    return bool(LAUGH_REACTION_REGEX.search(joined))


def _is_meaningful_prefix(tokens: list[str]) -> bool:
    """Rejects 3-word prefixes made purely of filler/stop words (e.g. 'and then he')."""
    if len(tokens) < 3:
        return False
    non_filler = sum(1 for t in tokens[:3] if t not in FILLER_WORDS)
    return non_filler >= 2


def _is_scripted_repetition(clean_i: list[str], clean_j: list[str], full_script_clean: str) -> bool:
    """Returns True if the repeated opening phrase legitimately appears twice near each other in the script."""
    if not full_script_clean or len(clean_i) < 3:
        return False
    anchor = " ".join(clean_i[:3])
    pattern = re.compile(r"\b" + re.escape(anchor) + r"\b")
    matches = [m.start() for m in pattern.finditer(full_script_clean)]
    if len(matches) < 2:
        return False
    for a, b in zip(matches, matches[1:]):
        if (b - a) <= 220:
            return True
    return False


def _find_audible_burst_in_gap(
    rms_db: np.ndarray,
    gap_start: float,
    gap_end: float,
    silence_db: float,
    frame_sec: float = 0.02,
    min_burst_sec: float = 0.10,
) -> float | None:
    """
    Returns the timestamp of the first audible un-transcribed vocal burst (chuckle, laugh, gasp, sigh)
    inside [gap_start, gap_end], or None if the gap is just quiet room tone.
    """
    if rms_db is None or len(rms_db) == 0 or (gap_end - gap_start) < min_burst_sec:
        return None
    i0 = max(0, int(gap_start / frame_sec))
    i1 = min(len(rms_db), int(gap_end / frame_sec))
    if i1 <= i0:
        return None
    thresh = silence_db + 4.5
    min_frames = max(2, int(round(min_burst_sec / frame_sec)))
    run = 0
    for idx in range(i0, i1):
        if rms_db[idx] >= thresh:
            run += 1
            if run >= min_frames:
                return (idx - run + 1) * frame_sec
        else:
            run = 0
    return None


def _is_adlib_riff(clean_i: list[str], clean_j: list[str], script_narrations: list[str]) -> bool:
    """Protects unscripted ad-lib riffs/jokes using both word-level script coverage and partial fuzzy ratio."""
    if not clean_i:
        return False
    if script_narrations:
        script_vocab = set()
        for n_text in script_narrations:
            script_vocab.update(n_text.split())
        content_tokens = [t for t in clean_i if t not in FILLER_WORDS]
        if content_tokens:
            vocab_overlap = sum(1 for t in content_tokens if t in script_vocab) / len(content_tokens)
            if vocab_overlap < 0.50:
                return True
        script_sim = _best_script_match(" ".join(clean_i), script_narrations)
        if script_sim < 0.65:
            return True
        set_j = set(clean_j)
        unique_non_filler = [t for t in clean_i if t not in set_j and t not in FILLER_WORDS]
        if (len(unique_non_filler) / max(1, len(clean_i))) > 0.40 and script_sim < 0.78:
            return True
    return False


def _detect_candidates_for_timeline(
    timeline: list[dict],
    words: list[dict],
    script_blocks: list[dict],
    max_window_sec: float = 25.0,
) -> tuple[dict[int, list[dict]], int]:
    """Finds both cross-pause and immediate intra-phrase VO retakes indexed by timeline event index."""
    script_narrations, full_script_clean = _normalize_script_text(script_blocks)
    phrases = []  # (ev_idx, word_list)

    for ev_idx, ev in enumerate(timeline):
        if ev["type"] != "vo_span":
            continue
        span_words = [w for w in words if w["end"] > ev["src_start"] and w["start"] < ev["src_end"]]
        if not span_words:
            continue
        cur = [span_words[0]]
        for w in span_words[1:]:
            gap = w["start"] - cur[-1]["end"]
            prev_punct = cur[-1]["word"][-1:] in ".!?"
            if gap >= 0.28 or prev_punct:
                phrases.append((ev_idx, cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            phrases.append((ev_idx, cur))

    by_ev: dict[int, list[dict]] = {}
    scripted_ignored = 0
    flagged_ranges: list[tuple[float, float]] = []

    def overlaps_flagged(s: float, e: float) -> bool:
        return any(s < fe and e > fs for fs, fe in flagged_ranges)

    # Pass 1: Cross-pause / cross-sentence retakes
    for i, (ev_i_idx, w_i) in enumerate(phrases):
        clean_i = [w["clean"] for w in w_i if w["clean"]]
        if len(clean_i) < 3:
            continue
        str_i = " ".join(clean_i)
        start_i = w_i[0]["start"]
        end_i = w_i[-1]["end"]

        for j in range(i + 1, min(len(phrases), i + 4)):
            _, w_j = phrases[j]
            if (w_j[0]["start"] - start_i) > max_window_sec:
                break
            clean_j = [w["clean"] for w in w_j if w["clean"]]
            if len(clean_j) < 3:
                continue

            exact_prefix3 = (clean_i[:3] == clean_j[:3]) and _is_meaningful_prefix(clean_i)
            prefix4_sim = (
                text_ratio(" ".join(clean_i[:4]), " ".join(clean_j[:4]))
                if (len(clean_i) >= 4 and len(clean_j) >= 4)
                else 0.0
            )
            full_sim = text_ratio(str_i, " ".join(clean_j))

            if exact_prefix3 or prefix4_sim >= 0.82 or full_sim >= 0.72:
                if _is_scripted_repetition(clean_i, clean_j, full_script_clean):
                    scripted_ignored += 1
                    break

                has_laugh = _has_laugh_or_reaction(w_i)
                is_adlib = _is_adlib_riff(clean_i, clean_j, script_narrations)
                high_conf = exact_prefix3 or prefix4_sim >= 0.85 or full_sim >= 0.78
                next_replaces = len(clean_j) >= max(3, len(clean_i) - 1)
                # Ensure the earlier take is either a restart/false start or near-duplicate of take 2
                safe_to_cut = high_conf and next_replaces and (not has_laugh) and (not is_adlib)

                reason = None
                if has_laugh:
                    reason = "laugh/reaction"
                elif is_adlib:
                    reason = "ad-lib/unscripted"
                elif not (high_conf and next_replaces):
                    reason = "borderline match"

                by_ev.setdefault(ev_i_idx, []).append({
                    "start": start_i,
                    "end": end_i,
                    "next_start": w_j[0]["start"],
                    "raw_i": " ".join(w["word"] for w in w_i),
                    "raw_j": " ".join(w["word"] for w in w_j),
                    "safe_to_cut": safe_to_cut,
                    "keep_reason": reason,
                    "sim": round(full_sim, 2),
                })
                flagged_ranges.append((start_i, end_i))
                break

    # Pass 2: Immediate intra-phrase false starts without a >= 0.28s pause
    # e.g., "when the officer when the officer walked inside"
    for ev_idx, w_list in phrases:
        n = len(w_list)
        if n < 6:
            continue
        cleans = [w["clean"] for w in w_list]
        k = 0
        while k <= n - 6:
            tri = cleans[k : k + 3]
            if not all(tri) or not _is_meaningful_prefix(tri):
                k += 1
                continue
            found_m = None
            for m in range(k + 3, min(n - 2, k + 9)):
                if cleans[m : m + 3] == tri:
                    found_m = m
                    break
            if found_m is not None:
                sub_i = w_list[k:found_m]
                sub_j = w_list[found_m : min(n, found_m + (found_m - k) + 3)]
                st, en = sub_i[0]["start"], sub_i[-1]["end"]
                if not overlaps_flagged(st, en):
                    ci = [w["clean"] for w in sub_i if w["clean"]]
                    cj = [w["clean"] for w in sub_j if w["clean"]]
                    if _is_scripted_repetition(ci, cj, full_script_clean):
                        scripted_ignored += 1
                    else:
                        has_laugh = _has_laugh_or_reaction(sub_i)
                        is_adlib = _is_adlib_riff(ci, cj, script_narrations)
                        safe = (not has_laugh) and (not is_adlib)
                        reason = "laugh/reaction" if has_laugh else ("ad-lib/unscripted" if is_adlib else None)
                        by_ev.setdefault(ev_idx, []).append({
                            "start": st,
                            "end": en,
                            "next_start": w_list[found_m]["start"],
                            "raw_i": " ".join(w["word"] for w in sub_i),
                            "raw_j": " ".join(w["word"] for w in sub_j),
                            "safe_to_cut": safe,
                            "keep_reason": reason,
                            "sim": 1.0,
                        })
                        flagged_ranges.append((st, en))
                k = found_m
            else:
                k += 1

    for ev_idx in by_ev:
        by_ev[ev_idx].sort(key=lambda c: c["start"])
    return by_ev, scripted_ignored


def _make_sub_span(template_ev: dict, words: list[dict], s: float, e: float, script_narrations: list[str]) -> dict:
    beats, full_txt = build_beats_for_span(words, s, e)
    clean_span = " ".join(clean_word(w) for w in full_txt.split() if clean_word(w))
    is_adlib = template_ev.get("is_adlib", False)
    if len(clean_span.split()) >= 5 and script_narrations:
        is_adlib = is_adlib and (_best_script_match(clean_span, script_narrations) < 0.52)
    return {
        "type": "vo_span",
        "src_start": s,
        "src_end": e,
        "duration": e - s,
        "text": full_txt,
        "is_adlib": is_adlib,
        "editor_notes": [],
        "beats": beats,
    }


def _reattach_notes(orig_start: float, notes: list[dict], sub_spans: list[dict]) -> None:
    if not sub_spans or not notes:
        return
    for note in notes:
        abs_t = orig_start + note["offset"]
        target = next((sp for sp in sub_spans if sp["src_start"] <= abs_t <= sp["src_end"]), None)
        if target is None:
            target = min(sub_spans, key=lambda sp: min(abs(sp["src_start"] - abs_t), abs(sp["src_end"] - abs_t)))
        new_note = dict(note)
        new_note["offset"] = min(max(0.0, abs_t - target["src_start"]), target["duration"])
        target["editor_notes"].append(new_note)


def process_vo_retakes(
    timeline: list[dict],
    words: list[dict],
    script_blocks: list[dict],
    rms_db: np.ndarray | None,
    silence_db: float,
    mode: str = "Flag Only (Yellow Markers)",
    max_window_sec: float = 25.0,
    log=print,
) -> tuple[list[dict], dict]:
    """
    Applies VO retake handling:
      - 'Off': untouched
      - 'Flag Only (Yellow Markers)': drops yellow [VO RETAKE] markers
      - 'Flag & Split Clip': blades vo_span tightly around each retake so it is one click to delete
      - 'Auto-Cut Retakes (Safe - Keeps Laughs & Ad-Libs)': removes high-confidence retakes while
        preserving laughs, chuckles (via lexical & RMS gap checks), ad-libs, and scripted repeats.
    """
    stats = {"flagged": 0, "cut": 0, "preserved_reactions": 0, "scripted_ignored": 0}
    if not mode or mode == "Off":
        return timeline, stats

    is_split = mode == "Flag & Split Clip"
    is_autocut = mode.startswith("Auto-Cut")
    candidates_by_ev, scripted_ignored = _detect_candidates_for_timeline(
        timeline, words, script_blocks, max_window_sec=max_window_sec
    )
    stats["scripted_ignored"] = scripted_ignored

    if not candidates_by_ev:
        return timeline, stats

    script_narrations, _ = _normalize_script_text(script_blocks)
    new_timeline = []

    for ev_idx, ev in enumerate(timeline):
        cands = candidates_by_ev.get(ev_idx)
        if ev["type"] != "vo_span" or not cands:
            new_timeline.append(ev)
            continue

        orig_start = ev["src_start"]
        orig_end = ev["src_end"]
        orig_notes = list(ev.get("editor_notes", []))

        if not is_split and not is_autocut:
            for c in cands:
                stats["flagged"] += 1
                tag = f" ({c['keep_reason']})" if c.get("keep_reason") else ""
                ev.setdefault("editor_notes", []).append({
                    "offset": max(0.0, c["start"] - orig_start),
                    "text": f"Repeated line{tag}: \"{c['raw_i'][:70]}\" -> \"{c['raw_j'][:70]}\"",
                    "urls": [],
                    "color": "yellow",
                    "marker_title": "[VO RETAKE]",
                })
            new_timeline.append(ev)
            continue

        # Build sorted, non-overlapping action intervals inside [orig_start, orig_end]
        cut_intervals = []   # (s, e, cand, kept_burst_ts)
        split_intervals = [] # (s, e, cand)
        marker_only = []

        span_words = [w for w in words if w["end"] > orig_start and w["start"] < orig_end]

        for c in cands:
            prev_w = next((w for w in reversed(span_words) if w["end"] <= c["start"] + 0.01), None)
            next_w = next((w for w in span_words if w["start"] >= c["end"] - 0.01), None)

            tight_s = max(orig_start, c["start"] - 0.03)
            if prev_w is not None:
                tight_s = max(tight_s, prev_w["end"] + 0.02)
            tight_e = min(orig_end, c["end"] + 0.04)
            if next_w is not None:
                tight_e = min(tight_e, next_w["start"] - 0.02)

            if tight_e - tight_s < 0.12:
                marker_only.append(c)
                continue

            if is_split:
                if split_intervals and tight_s < split_intervals[-1][1]:
                    marker_only.append(c)
                else:
                    split_intervals.append((tight_s, tight_e, c))
            else:
                if not c["safe_to_cut"]:
                    marker_only.append(c)
                    if c.get("keep_reason") in ("laugh/reaction", "ad-lib/unscripted"):
                        stats["preserved_reactions"] += 1
                    continue

                # Check trailing gap before the next spoken word for an un-transcribed laugh/chuckle/gasp
                gap_limit = min(orig_end, next_w["start"] - 0.09) if next_w is not None else orig_end
                burst_ts = None
                if gap_limit > tight_e + 0.12:
                    burst_ts = _find_audible_burst_in_gap(rms_db, tight_e + 0.02, gap_limit, silence_db)
                    if burst_ts is None:
                        # Pure silence between bad take and good take -> trim dead air cleanly
                        tight_e = gap_limit
                    else:
                        # Audible un-transcribed sound (possible laugh/chuckle) -> stop strictly before it!
                        tight_e = min(tight_e, max(c["end"] + 0.02, burst_ts - 0.03))
                        stats["preserved_reactions"] += 1

                if cut_intervals and tight_s < cut_intervals[-1][1]:
                    marker_only.append(c)
                else:
                    cut_intervals.append((tight_s, tight_e, c, burst_ts))

        extra_notes = []
        for c in marker_only:
            stats["flagged"] += 1
            reason_lbl = f"Kept ({c['keep_reason']}): " if c.get("keep_reason") else "Repeated line: "
            title = "[VO RETAKE - CHECK]" if c.get("keep_reason") else "[VO RETAKE]"
            extra_notes.append({
                "offset": max(0.0, c["start"] - orig_start),
                "text": f"{reason_lbl}\"{c['raw_i'][:65]}\" -> \"{c['raw_j'][:65]}\"",
                "urls": [],
                "color": "yellow",
                "marker_title": title,
            })

        sub_spans = []
        cursor = orig_start

        if is_split:
            for s, e, c in split_intervals:
                if s - cursor >= 0.08:
                    sub_spans.append(_make_sub_span(ev, words, cursor, s, script_narrations))
                bad_sp = _make_sub_span(ev, words, s, e, script_narrations)
                bad_sp["editor_notes"].append({
                    "offset": 0.0,
                    "text": f"Split retake ({fmt_ts(s)}-{fmt_ts(e)}): \"{c['raw_i'][:65]}\" -> \"{c['raw_j'][:65]}\"",
                    "urls": [],
                    "color": "yellow",
                    "marker_title": "[VO RETAKE - SPLIT]",
                })
                sub_spans.append(bad_sp)
                stats["flagged"] += 1
                cursor = e
            if orig_end - cursor >= 0.08:
                sub_spans.append(_make_sub_span(ev, words, cursor, orig_end, script_narrations))
        else:
            for s, e, c, burst_ts in cut_intervals:
                if s - cursor >= 0.08:
                    sub_spans.append(_make_sub_span(ev, words, cursor, s, script_narrations))
                stats["cut"] += 1
                extra_notes.append({
                    "offset": max(0.0, e - orig_start),
                    "text": f"Auto-cut {fmt_ts(s)}-{fmt_ts(e)} ({e - s:.2f}s) — drag edge to restore | \"{c['raw_i'][:65]}\"",
                    "urls": [],
                    "color": "yellow",
                    "marker_title": "[VO RETAKE CUT]",
                })
                if burst_ts is not None:
                    extra_notes.append({
                        "offset": max(0.0, burst_ts - orig_start),
                        "text": "Protected audible sound (possible chuckle/laugh/reaction) right after cut retake.",
                        "urls": [],
                        "color": "cyan",
                        "marker_title": "[KEPT REACTION]",
                    })
                cursor = e
            if orig_end - cursor >= 0.08:
                sub_spans.append(_make_sub_span(ev, words, cursor, orig_end, script_narrations))

        if sub_spans:
            _reattach_notes(orig_start, orig_notes + extra_notes, sub_spans)
            new_timeline.extend(sub_spans)
        else:
            # Never erase an entire vo_span completely without leaving a reference marker on the next/prev span
            new_timeline.append(ev)

    log(
        f"[VO RETAKE] Mode='{mode}' | Cut={stats['cut']} | Flagged={stats['flagged']} | "
        f"Laughs/Ad-libs protected={stats['preserved_reactions']} | Scripted repeats ignored={stats['scripted_ignored']}"
    )
    return new_timeline, stats
