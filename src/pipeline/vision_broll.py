import hashlib
import pickle
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

from config import DEFAULT_VISION_LABEL, EDGE_TRIM_SEC, VISION_MODELS, check_cancel, fmt_ts
from pipeline.downloader import scan_local_videos
from pipeline.media_io import decode_frames_gpu, decode_transnet_frames_gpu, unload_cuda


def _npz_path_for(cache_dir: Path, video_path: Path, multi_frame: bool) -> Path:
    st = video_path.stat()
    sig = f"{video_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|mf{int(multi_frame)}"
    h = hashlib.md5(sig.encode("utf-8")).hexdigest()[:12]
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in video_path.stem)[:36]
    return cache_dir / f"{safe_stem}_{h}.npz"


def _load_shot_npz(npz_path: Path, video_key: str) -> list[dict] | None:
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path) as data:
            starts = data["starts"]
            ends = data["ends"]
            embs = data["embeddings"].astype(np.float32)
        return [
            {"file": video_key, "start": float(starts[i]), "end": float(ends[i]), "embedding": embs[i]}
            for i in range(len(starts))
        ]
    except Exception:
        return None


def _save_shot_npz(npz_path: Path, shots: list[dict]) -> None:
    if not shots:
        np.savez(
            npz_path,
            starts=np.empty((0,), dtype=np.float32),
            ends=np.empty((0,), dtype=np.float32),
            embeddings=np.empty((0, 1), dtype=np.float16),
        )
        return
    starts = np.array([s["start"] for s in shots], dtype=np.float32)
    ends = np.array([s["end"] for s in shots], dtype=np.float32)
    embs = np.vstack([s["embedding"] for s in shots]).astype(np.float16)
    np.savez(npz_path, starts=starts, ends=ends, embeddings=embs)


def _read_frames_sequential(video_path: str, target_times_sec: list[float], cancel_event=None) -> list[np.ndarray | None]:
    """Reads sorted frame timestamps using fast cap.grab() for nearby jumps instead of repeated GOP hard-seeks."""
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out: list[np.ndarray | None] = [None] * len(target_times_sec)
    cur_frame = -1

    for i, t_sec in enumerate(target_times_sec):
        if cancel_event is not None and cancel_event.is_set():
            break
        target_f = max(0, int(round(t_sec * src_fps)))
        delta = target_f - cur_frame
        if 0 < delta <= 90:
            ok = True
            for _ in range(delta - 1):
                if not cap.grab():
                    ok = False
                    break
            ret, frame = cap.retrieve() if (ok and cap.grab()) else (False, None)
        elif delta == 0 and i > 0 and out[i - 1] is not None:
            out[i] = out[i - 1]
            continue
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
            ret, frame = cap.read()

        if ret and frame is not None:
            out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cur_frame = target_f
        else:
            cur_frame = -1

    cap.release()
    return out


def _load_openclip(spec: dict, device: str, log=print):
    import open_clip

    arch, pretrained = spec["arch"], spec["pretrained"]
    try:
        log(f"[VISION] Loading {arch} ({pretrained}) on {device}...")
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
        tokenizer = open_clip.get_tokenizer(arch)
        model.eval()
        return model, tokenizer
    except Exception as e:
        if "SigLIP2" in arch:
            raise RuntimeError(
                f"Failed to load {arch}: {e}\n"
                "Upgrade open_clip_torch and timm inside your venv:\n"
                "  pip install --upgrade-strategy only-if-needed \"open_clip_torch>=2.31.0\" \"timm>=1.0.15\"\n"
                "Or switch Vision Model to 'SigLIP-SO400M-14 + TransNetV2 (Legacy Cache)'."
            ) from e
        raise


def suggest_aroll_typo_fixes(timeline: list, cache: dict, model, tokenizer, device: str, spec: dict, show_name: str, log=print):
    import torch

    margin_needed = spec["typo_margin"]
    intro_margin = spec["intro_margin"]
    clean_show = show_name.strip() or "cartoon"

    def score_window(ep_shots, ep_embs, text_emb_np, w_start, w_end):
        mid = (w_start + w_end) / 2.0
        idxs = [i for i, s in enumerate(ep_shots) if s["end"] >= w_start and s["start"] <= w_end]
        if not idxs:
            closest = min(range(len(ep_shots)), key=lambda i: abs(((ep_shots[i]["start"] + ep_shots[i]["end"]) / 2.0) - mid))
            if abs(((ep_shots[closest]["start"] + ep_shots[closest]["end"]) / 2.0) - mid) <= 3.0:
                idxs = [closest]
        if not idxs:
            return -1.0
        return float(np.max(ep_embs[idxs] @ text_emb_np))

    for idx, ev in enumerate(timeline):
        if ev["type"] != "aroll" or not ev.get("ep_path"):
            continue
        ep_key = str(Path(ev["ep_path"]).resolve())
        ep_shots = cache.get(ep_key)
        if not ep_shots:
            continue

        lead_query = None
        if idx > 0 and timeline[idx - 1]["type"] == "vo_span" and timeline[idx - 1]["beats"]:
            last_beat = timeline[idx - 1]["beats"][-1]
            lead_query = last_beat.get("visual_query") or last_beat.get("text")
        if not lead_query:
            continue

        q = f"{clean_show} scene: {lead_query[:180]}"
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            tok = tokenizer([q]).to(device)
            te = model.encode_text(tok)
            te = te / te.norm(dim=-1, keepdim=True)
            text_emb_np = te.float().cpu().numpy()[0]

        ep_embs = np.vstack([s["embedding"] for s in ep_shots])
        orig_start, orig_end = ev["start"], ev["end"]
        dur = orig_end - orig_start
        ep_dur = max(s["end"] for s in ep_shots)

        orig_score = score_window(ep_shots, ep_embs, text_emb_np, orig_start, orig_end)
        sec_part = orig_start % 60.0
        orig_min = int(orig_start // 60)
        max_min = int((ep_dur - dur) // 60)

        best_min, best_score = orig_min, orig_score
        for m in range(0, max_min + 1):
            if m == orig_min:
                continue
            cand_start = m * 60.0 + sec_part
            if cand_start < 45.0:
                continue
            sc = score_window(ep_shots, ep_embs, text_emb_np, cand_start, cand_start + dur)
            if sc > best_score:
                best_score, best_min = sc, m

        in_intro_zone = orig_start < 45.0
        gain = best_score - orig_score
        if best_min != orig_min and ((in_intro_zone and gain >= intro_margin) or (gain >= margin_needed)):
            sug_start = best_min * 60.0 + sec_part
            sug_end = sug_start + dur
            old_lbl = f"{fmt_ts(orig_start)}-{fmt_ts(orig_end)}"
            sug_lbl = f"{fmt_ts(sug_start)}-{fmt_ts(sug_end)}"
            log(f"[SUGGESTED A-ROLL FIX] {Path(ep_key).name}: {old_lbl} -> {sug_lbl} ({orig_score:.3f} -> {best_score:.3f})")
            ev["ts_suggestion"] = f"Suggested timestamp: {sug_lbl} (script has {old_lbl}) | VO: '{lead_query[:60]}'"


def clean_aroll_visual_edges(timeline: list, cache: dict, snap_window: float = 0.35, inset: float = 0.07) -> None:
    for ev in timeline:
        if ev["type"] != "aroll" or not ev.get("ep_path"):
            continue
        ep_key = str(Path(ev["ep_path"]).resolve())
        ep_shots = cache.get(ep_key)
        if not ep_shots:
            continue
        cuts = sorted({s["start"] for s in ep_shots} | {s["end"] for s in ep_shots})
        st, en = ev["start"], ev["end"]
        for c in cuts:
            if 0.0 < (c - st) <= snap_window and (en - (c + inset)) >= 0.8:
                st = c + inset
                break
        for c in reversed(cuts):
            if 0.0 < (en - c) <= snap_window and ((c - inset) - st) >= 0.8:
                en = c - inset
                break
        ev["start"] = st
        ev["end"] = en
        ev["duration"] = max(0.5, en - st)


def find_shared_intro_outro_shots(cache: dict, intro_win: float = 180.0, outro_win: float = 150.0, sim_thresh: float = 0.92, log=print) -> set:
    ep_keys = [k for k, v in cache.items() if v and max(s["end"] for s in v) > 180.0]
    if len(ep_keys) < 2:
        return set()

    boundary_embs, boundary_meta = {}, {}
    for k in ep_keys:
        ep_dur = max(s["end"] for s in cache[k])
        b_shots = [s for s in cache[k] if s["start"] < intro_win or s["end"] > (ep_dur - outro_win)]
        if b_shots:
            boundary_embs[k] = np.vstack([s["embedding"] for s in b_shots])
            boundary_meta[k] = b_shots

    banned = set()
    for k in ep_keys:
        if k not in boundary_embs:
            continue
        other_embs = [boundary_embs[ok] for ok in ep_keys if ok != k and ok in boundary_embs]
        if not other_embs:
            continue
        max_sims = (boundary_embs[k] @ np.vstack(other_embs).T).max(axis=1)
        ep_dur = max(s["end"] for s in cache[k])
        intro_end, outro_start = 0.0, ep_dur
        for s, sim in zip(boundary_meta[k], max_sims):
            if sim >= sim_thresh:
                banned.add((k, s["start"]))
                if s["start"] < intro_win:
                    intro_end = max(intro_end, s["end"])
                if s["end"] > (ep_dur - outro_win):
                    outro_start = min(outro_start, s["start"])
        for s in cache[k]:
            if (intro_end > 5.0 and s["end"] <= intro_end) or (outro_start < ep_dur - 5.0 and s["start"] >= outro_start):
                banned.add((k, s["start"]))

    log(f"[INTRO/OUTRO AUTO-DETECT] Banned {len(banned)} shared intro/outro shots across {len(ep_keys)} episodes.")
    return banned


def index_and_match_broll(
    episodes_dir: str,
    timeline: list[dict],
    min_confidence: float,
    vision_label: str = DEFAULT_VISION_LABEL,
    multi_frame: bool = False,
    broll_seed: int = 0,
    show_name: str = "SpongeBob SquarePants",
    progress_cb=None,
    cancel_event=None,
    log=print,
) -> list[dict]:
    import torch
    import torch.nn.functional as F

    spec = VISION_MODELS.get(vision_label, VISION_MODELS[DEFAULT_VISION_LABEL])
    cache_dir = Path(episodes_dir) / ".broll_cache" / spec["tag"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clean_show = show_name.strip() or "cartoon"

    video_files = scan_local_videos(episodes_dir)
    if not video_files:
        log("[VISION] No local video files found for B-roll indexing.")
        return timeline

    # Optional read-only migration from legacy monolithic pickle caches (only for matching 1-frame legacy models)
    legacy_data = {}
    if spec.get("legacy_pkl") and not multi_frame:
        legacy_path = Path(episodes_dir) / spec["legacy_pkl"]
        if legacy_path.exists():
            try:
                legacy_data = pickle.loads(legacy_path.read_bytes())
            except Exception:
                legacy_data = {}

    cache: dict[str, list[dict]] = {}
    uncached: list[Path] = []
    for vf in video_files:
        key = str(vf.resolve())
        npz_p = _npz_path_for(cache_dir, vf, multi_frame)
        loaded = _load_shot_npz(npz_p, key)
        if loaded is not None:
            cache[key] = loaded
        elif key in legacy_data:
            cache[key] = legacy_data[key]
            _save_shot_npz(npz_p, legacy_data[key])
            log(f"[CACHE MIGRATED] {vf.name} -> {npz_p.name}")
        else:
            uncached.append(vf)
    legacy_data.clear()

    model = None
    try:
        if spec["use_transnet"]:
            pending_scenes: dict[str, list[tuple[float, float]]] = {}
            if uncached:
                from transnetv2_pytorch import TransNetV2
                tn2 = TransNetV2(device=device)
                tn2.eval()
                frame_q: queue.Queue = queue.Queue(maxsize=2)

                def tn2_producer():
                    try:
                        for vf in uncached:
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            key = str(vf.resolve())
                            cap = cv2.VideoCapture(key)
                            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                            cap.release()
                            frames = decode_transnet_frames_gpu(key)
                            frame_q.put((vf.name, key, src_fps, frames))
                    finally:
                        frame_q.put(None)

                t = threading.Thread(target=tn2_producer, daemon=True)
                t.start()
                idx = 0
                try:
                    while True:
                        item = frame_q.get()
                        if item is None:
                            break
                        check_cancel(cancel_event)
                        name, key, src_fps, frames = item
                        idx += 1
                        if progress_cb:
                            progress_cb(0.4 * (idx / len(uncached)), f"TransNetV2 ({idx}/{len(uncached)}): {name}")
                        if len(frames) == 0:
                            pending_scenes[key] = []
                            continue
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                            single_pred, _ = tn2.predict_frames(torch.from_numpy(frames.copy()).to(device), quiet=True)
                        preds_np = single_pred.float().detach().cpu().numpy() if torch.is_tensor(single_pred) else single_pred
                        raw = tn2.predictions_to_scenes(preds_np, threshold=0.45)
                        pending_scenes[key] = [
                            (float(s[0]) / src_fps, (float(s[1]) + 1.0) / src_fps)
                            for s in raw
                            if ((float(s[1]) + 1.0) - float(s[0])) / src_fps >= 1.2
                        ]
                        del frames
                finally:
                    t.join(timeout=5.0)
                    unload_cuda(tn2)

            check_cancel(cancel_event)
            model, tokenizer = _load_openclip(spec, device, log=log)

            if pending_scenes:
                kf_q: queue.Queue = queue.Queue(maxsize=2)
                scene_items = list(pending_scenes.items())
                sample_fracs = (0.25, 0.50, 0.75) if multi_frame else (0.50,)

                def kf_producer():
                    try:
                        for key, ranges in scene_items:
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            times, shot_ids = [], []
                            for si, (st, en) in enumerate(ranges):
                                for fr in sample_fracs:
                                    times.append(st + (en - st) * fr)
                                    shot_ids.append(si)
                            frames = _read_frames_sequential(key, times, cancel_event=cancel_event) if times else []
                            raw_frames, valid_ids = [], []
                            for si, fr_img in zip(shot_ids, frames):
                                if fr_img is not None:
                                    raw_frames.append(fr_img)
                                    valid_ids.append(si)
                            kf_q.put((key, ranges, raw_frames, valid_ids))
                    finally:
                        kf_q.put(None)

                kt = threading.Thread(target=kf_producer, daemon=True)
                kt.start()
                img_size = spec["size"]
                mean_t = torch.tensor(spec["mean"], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
                std_t = torch.tensor(spec["std"], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
                idx = 0
                try:
                    while True:
                        item = kf_q.get()
                        if item is None:
                            break
                        check_cancel(cancel_event)
                        key, ranges, raw_frames, valid_ids = item
                        idx += 1
                        if progress_cb:
                            progress_cb(
                                0.4 + 0.5 * (idx / len(scene_items)),
                                f"Encoding {spec['tag']} ({idx}/{len(scene_items)}): {Path(key).name}",
                            )
                        npz_p = _npz_path_for(cache_dir, Path(key), multi_frame)
                        if not raw_frames:
                            cache[key] = []
                            _save_shot_npz(npz_p, [])
                            continue

                        embs = []
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                            for i in range(0, len(raw_frames), 32):
                                check_cancel(cancel_event)
                                np_batch = np.stack(raw_frames[i : i + 32])
                                dtype = torch.bfloat16 if device == "cuda" else torch.float32
                                t_batch = torch.from_numpy(np_batch).to(device, non_blocking=True).permute(0, 3, 1, 2).to(dtype) / 255.0
                                t_batch = F.interpolate(t_batch, size=(img_size, img_size), mode="bilinear", align_corners=False)
                                t_batch = (t_batch - mean_t.to(dtype)) / std_t.to(dtype)
                                e = model.encode_image(t_batch)
                                e = e / e.norm(dim=-1, keepdim=True)
                                embs.append(e.float().cpu().numpy())

                        all_e = np.vstack(embs)
                        grouped: dict[int, list[np.ndarray]] = {}
                        for row_i, si in enumerate(valid_ids):
                            grouped.setdefault(si, []).append(all_e[row_i])

                        shots = []
                        for si in sorted(grouped):
                            st, en = ranges[si]
                            vec = np.mean(grouped[si], axis=0)
                            norm = float(np.linalg.norm(vec))
                            if norm > 0:
                                vec = vec / norm
                            shots.append({"file": key, "start": st, "end": en, "embedding": vec.astype(np.float32)})

                        cache[key] = shots
                        _save_shot_npz(npz_p, shots)
                        del raw_frames
                finally:
                    kt.join(timeout=5.0)
        else:
            model, tokenizer = _load_openclip(spec, device, log=log)
            clip_mean = torch.tensor(spec["mean"], device=device).view(1, 3, 1, 1)
            clip_std = torch.tensor(spec["std"], device=device).view(1, 3, 1, 1)
            for idx, vf in enumerate(uncached):
                check_cancel(cancel_event)
                key = str(vf.resolve())
                if progress_cb:
                    progress_cb(0.9 * ((idx + 1) / max(1, len(uncached))), f"OpenCLIP ({idx + 1}/{len(uncached)}): {vf.name}")
                frames = decode_frames_gpu(key, sample_fps=0.5)
                npz_p = _npz_path_for(cache_dir, vf, multi_frame)
                if len(frames) == 0:
                    cache[key] = []
                    _save_shot_npz(npz_p, [])
                    continue
                emb_chunks = []
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    for i in range(0, len(frames), 64):
                        b = torch.from_numpy(frames[i : i + 64].copy()).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
                        b = (b - clip_mean) / clip_std
                        e = model.encode_image(b)
                        e = e / e.norm(dim=-1, keepdim=True)
                        emb_chunks.append(e.float())
                all_e = torch.cat(emb_chunks, dim=0)
                sims = (all_e[:-1] * all_e[1:]).sum(dim=-1).cpu().numpy() if len(all_e) > 1 else []
                cuts = [0] + [i + 1 for i, s in enumerate(sims) if s < 0.85] + [len(all_e)]
                all_e_np = all_e.cpu().numpy()
                shots = []
                for cs, ce in zip(cuts[:-1], cuts[1:]):
                    st, en = cs * 2.0, ce * 2.0
                    if en - st >= 1.5:
                        vec = all_e_np[cs:ce].mean(axis=0) if multi_frame else all_e_np[(cs + ce) // 2]
                        norm = float(np.linalg.norm(vec))
                        if norm > 0:
                            vec = vec / norm
                        shots.append({"file": key, "start": st, "end": en, "embedding": vec.astype(np.float32)})
                cache[key] = shots
                _save_shot_npz(npz_p, shots)

        check_cancel(cancel_event)
        suggest_aroll_typo_fixes(timeline, cache, model, tokenizer, device, spec, show_name=clean_show, log=log)
        clean_aroll_visual_edges(timeline, cache)
        banned_intro_outro = find_shared_intro_outro_shots(cache, log=log)

        all_shots = [
            s for ep_key, shots in cache.items() for s in shots
            if (s["end"] - s["start"] - 2.0 * EDGE_TRIM_SEC) >= 1.0
            and (ep_key, s["start"]) not in banned_intro_outro
        ]
        if not all_shots:
            return timeline

        beat_refs, beat_queries = [], []
        for idx, ev in enumerate(timeline):
            if ev["type"] == "vo_span":
                for beat in ev["beats"]:
                    beat_refs.append((idx, beat))
                    q_text = beat.get("visual_query", beat["text"])
                    beat_queries.append(f"{clean_show} scene: {q_text[:180]}")

        emb_matrix_np = np.vstack([s["embedding"] for s in all_shots])
        if beat_queries:
            text_embs_list = []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                for i in range(0, len(beat_queries), 64):
                    tok = tokenizer(beat_queries[i : i + 64]).to(device)
                    te = model.encode_text(tok)
                    te = te / te.norm(dim=-1, keepdim=True)
                    text_embs_list.append(te)
                all_text_embs = torch.cat(text_embs_list, dim=0)
                emb_gpu = torch.from_numpy(emb_matrix_np).to(device, dtype=all_text_embs.dtype)
                sim_matrix = (all_text_embs @ emb_gpu.T).float().cpu().numpy()

                bad_prompts = [
                    "cartoon title card with big text",
                    "tv show opening credits with cast and crew text",
                    "end credits rolling white text on black screen",
                    "written by directed by storyboard text overlay",
                ]
                bad_tok = tokenizer(bad_prompts).to(device)
                bad_te = model.encode_text(bad_tok)
                bad_te = bad_te / bad_te.norm(dim=-1, keepdim=True)
                bad_scores = (bad_te @ emb_gpu.T).max(dim=0).values.float().cpu().numpy()
                is_credit_or_text = bad_scores >= spec["credit_thresh"]
                log(f"[FILTER] Blocked {int(is_credit_or_text.sum())}/{len(all_shots)} title-card/credit shots.")
            del emb_gpu, all_text_embs
        else:
            sim_matrix = np.empty((0, len(all_shots)), dtype=np.float32)
            is_credit_or_text = np.zeros(len(all_shots), dtype=bool)

        shot_files = np.array([str(Path(s["file"]).resolve()) for s in all_shots])
        shot_starts = np.array([s["start"] + EDGE_TRIM_SEC for s in all_shots], dtype=np.float32)
        shot_ends = np.array([s["end"] - EDGE_TRIM_SEC for s in all_shots], dtype=np.float32)
        shot_durs = shot_ends - shot_starts

        # Precompute vectorized masks for upcoming A-rolls (actual overlap vs +/-15s buffer)
        # and recently played A-rolls (internal replay shots + up to +15s aftermath + final shot).
        aroll_masks: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        next_aroll_map: dict[int, dict | None] = {}
        upcoming = None
        for idx in range(len(timeline) - 1, -1, -1):
            ev = timeline[idx]
            if ev["type"] == "aroll":
                upcoming = ev
                if ev.get("ep_path"):
                    ep_res = str(Path(ev["ep_path"]).resolve())
                    mk = (ep_res, round(ev["start"], 2), round(ev["end"], 2))
                    if mk not in aroll_masks:
                        same_ep = shot_files == ep_res
                        actual = same_ep & (shot_ends > (ev["start"] + 0.15)) & (shot_starts < (ev["end"] - 0.15))
                        near = same_ep & (shot_ends >= (ev["start"] - 15.0)) & (shot_starts <= (ev["end"] + 15.0))
                        buf = near & (~actual)
                        aroll_masks[mk] = (actual, buf, same_ep & (~near))
            else:
                next_aroll_map[idx] = upcoming

        prev_aroll_masks: dict[tuple, tuple[np.ndarray, np.ndarray, int | None]] = {}
        prev_aroll_map: dict[int, dict | None] = {}
        previous = None
        for idx, ev in enumerate(timeline):
            if ev["type"] == "aroll":
                previous = ev
                if ev.get("ep_path"):
                    ep_res = str(Path(ev["ep_path"]).resolve())
                    mk = (ep_res, round(ev["start"], 2), round(ev["end"], 2))
                    if mk not in prev_aroll_masks:
                        same_ep = shot_files == ep_res
                        inside = same_ep & (shot_ends > (ev["start"] + 0.15)) & (shot_starts < (ev["end"] - 0.15))
                        aftermath = same_ep & (~inside) & (shot_starts >= (ev["end"] - 0.15)) & (shot_starts <= (ev["end"] + 15.0))
                        inside_idxs = np.flatnonzero(inside)
                        last_shot_idx = int(inside_idxs[np.argmax(shot_ends[inside_idxs])]) if len(inside_idxs) > 0 else None
                        prev_aroll_masks[mk] = (inside, aftermath, last_shot_idx)
            else:
                prev_aroll_map[idx] = previous

        used_counts = np.zeros(len(all_shots), dtype=np.float32)
        recent_indices: list[int] = []
        rng = np.random.default_rng(int(broll_seed)) if int(broll_seed) > 0 else None
        pacing_rng = np.random.default_rng(int(broll_seed) + 1337)
        rep_pen = spec["repeat_penalty"]

        def sample_clip_target(base_scores: np.ndarray) -> tuple[float, float]:
            """
            Returns (target_dur, max_cap) targeting 1s-3s B-roll pacing with 2s ideal (~30/40/30).
            Allows up to 4.0s sparingly (~4-6%) only when the best available visual match is very strong.
            """
            u = float(pacing_rng.random())
            valid_sc = np.where(is_credit_or_text, -999.0, base_scores)
            peak_sc = float(np.max(valid_sc)) if len(valid_sc) > 0 else 0.0
            strong_margin = 0.07 if spec["is_siglip"] else 0.09
            if u < 0.30:
                t = float(pacing_rng.uniform(1.05, 1.55))
                return t, 1.65
            if u < 0.70:
                t = float(pacing_rng.uniform(1.65, 2.45))
                return t, 2.55
            if u < 0.94 or peak_sc < (min_confidence + strong_margin):
                t = float(pacing_rng.uniform(2.55, 3.15))
                return t, 3.25
            t = float(pacing_rng.uniform(3.40, 3.95))
            return t, 4.00
        seed_margin = spec["seed_margin"]
        lead_bonus = spec["lead_bonus"]
        prev_inside_bonus = 0.11 if spec["is_siglip"] else 0.16
        prev_aftermath_bonus = 0.085 if spec["is_siglip"] else 0.12
        active_ep_bonus = 0.055 if spec["is_siglip"] else 0.08
        ep_flip_margin = 0.03 if spec["is_siglip"] else 0.045
        prev_rel_margin = 0.04 if spec["is_siglip"] else 0.06
        prev_max_misses = 2

        ep_masks: dict[str, np.ndarray] = {
            ep_p: (shot_files == ep_p) for ep_p in np.unique(shot_files)
        }

        def get_prev_context(prev_aroll: dict | None, next_aroll: dict | None):
            """Returns (inside_mask, aftermath_mask, last_shot_idx) respecting close same-episode next_aroll rules."""
            if not prev_aroll or not prev_aroll.get("ep_path"):
                return None, None, None
            p_ep = str(Path(prev_aroll["ep_path"]).resolve())
            pmk = (p_ep, round(prev_aroll["start"], 2), round(prev_aroll["end"], 2))
            entry = prev_aroll_masks.get(pmk)
            if entry is None:
                return None, None, None
            inside, aftermath, last_shot_idx = entry
            allow_aftermath = True
            if next_aroll and next_aroll.get("ep_path"):
                n_ep = str(Path(next_aroll["ep_path"]).resolve())
                if n_ep == p_ep and next_aroll["start"] >= (prev_aroll["end"] - 0.5) and (next_aroll["start"] - prev_aroll["end"]) <= 15.0:
                    # Same episode and close together: allow internal replay (outside next actual), disable aftermath
                    allow_aftermath = False
            return inside, (aftermath if allow_aftermath else np.zeros(len(all_shots), dtype=bool)), last_shot_idx

        def pick_shot(
            base_scores: np.ndarray,
            need_dur: float,
            next_aroll: dict | None,
            prev_inside: np.ndarray | None = None,
            prev_aftermath: np.ndarray | None = None,
            block_shot_idx: int | None = None,
            active_ep_mask: np.ndarray | None = None,
        ) -> tuple[int, float]:
            scores = base_scores.copy()
            scores[is_credit_or_text] = -999.0
            scores -= used_counts * rep_pen

            prev_boosted = np.zeros(len(all_shots), dtype=bool)
            if prev_inside is not None and np.any(prev_inside):
                scores[prev_inside] += prev_inside_bonus
                prev_boosted |= prev_inside
            if prev_aftermath is not None and np.any(prev_aftermath):
                scores[prev_aftermath] += prev_aftermath_bonus
                prev_boosted |= prev_aftermath

            if active_ep_mask is not None:
                # Anchor to the active episode (prev_ep until Episode B clearly outscores it) without double-stacking
                scores[active_ep_mask & (~prev_boosted)] += active_ep_bonus

            if next_aroll and next_aroll.get("ep_path"):
                mk = (str(Path(next_aroll["ep_path"]).resolve()), round(next_aroll["start"], 2), round(next_aroll["end"], 2))
                triple = aroll_masks.get(mk)
                if triple is not None:
                    actual_mask, buf_mask, _ = triple
                    # Never play the actual upcoming A-roll clip as B-roll
                    scores[actual_mask] = -999.0
                    # Keep +/-15s buffer ban for everything EXCEPT the just-played A-roll's internal replay shots
                    effective_buf = buf_mask & (~prev_inside) if prev_inside is not None else buf_mask
                    scores[effective_buf] = -999.0

            if block_shot_idx is not None and 0 <= block_shot_idx < len(scores):
                scores[block_shot_idx] = -999.0

            if recent_indices:
                scores[recent_indices[-3:]] = -999.0

            target_dur = min(need_dur, 3.2)
            if 0.1 < need_dur < 1.70:
                # Strongly prefer a single shot that can cover the whole short beat without a flash-cut tail
                scores[shot_durs < need_dur] -= 0.25
            else:
                scores[shot_durs < target_dur] -= 0.06
                if target_dur >= 2.0:
                    scores[shot_durs < 1.6] -= 0.04

            if rng is None:
                best_idx = int(np.argmax(scores))
            else:
                k = min(5, len(scores))
                top_k = np.argpartition(scores, -k)[-k:]
                max_sc = float(np.max(scores[top_k]))
                valid_top = [int(i) for i in top_k if scores[i] >= (max_sc - seed_margin) and scores[i] > -500.0]
                best_idx = int(rng.choice(valid_top)) if valid_top else int(np.argmax(scores))

            best_score = float(scores[best_idx])
            used_counts[best_idx] += 1.0
            recent_indices.append(best_idx)
            return best_idx, best_score

        last_aroll_used_leadin = False
        active_span_idx = -1
        prev_window_active = False
        prev_misses = 0
        beat_in_span = 0
        first_clip_of_span = False
        ep_flipped_to_next = False
        span_prev_ep: str | None = None
        span_next_ep: str | None = None
        replay_internal_cnt = 0
        replay_aftermath_cnt = 0
        prev_ep_cnt = 0
        next_ep_cnt = 0
        other_ep_cnt = 0
        ep_flip_cnt = 0
        bridged_vo_cnt = 0
        prev_tl_idx: int | None = None
        carry: dict | None = None

        for b_i, (tl_idx, beat) in enumerate(beat_refs):
            # If an A-roll sits between the previous beat's span and this one, never carry B-roll across it
            if prev_tl_idx is not None and tl_idx != prev_tl_idx and tl_idx != (prev_tl_idx + 1):
                carry = None
            next_aroll = next_aroll_map.get(tl_idx)
            prev_aroll = prev_aroll_map.get(tl_idx)

            if tl_idx != active_span_idx:
                active_span_idx = tl_idx
                span_prev_ep = str(Path(prev_aroll["ep_path"]).resolve()) if (prev_aroll and prev_aroll.get("ep_path")) else None
                span_next_ep = str(Path(next_aroll["ep_path"]).resolve()) if (next_aroll and next_aroll.get("ep_path")) else None
                ep_flipped_to_next = span_prev_ep is None
                prev_window_active = span_prev_ep is not None
                prev_misses = 0
                beat_in_span = 0
                first_clip_of_span = True
            else:
                beat_in_span += 1

            is_last_beat = beat is timeline[tl_idx]["beats"][-1]
            next_ev = timeline[tl_idx + 1] if (tl_idx + 1 < len(timeline)) else None
            if (
                is_last_beat
                and next_ev
                and next_ev["type"] == "aroll"
                and next_ev.get("ep_path")
                and Path(next_ev["ep_path"]).exists()
            ):
                use_leadin = False
                lead_score = 0.0
                lead_in = next_ev["start"] - beat["duration"]
                if lead_in >= 0.0 and 1.0 <= beat["duration"] <= 3.2:
                    ep_res = str(Path(next_ev["ep_path"]).resolve())
                    lead_mask = (shot_files == ep_res) & (~is_credit_or_text) & (shot_ends >= lead_in) & (shot_starts <= next_ev["start"])
                    if np.any(lead_mask):
                        lead_score = float(np.max(sim_matrix[b_i, lead_mask]))
                        best_alt = float(np.max(np.where(is_credit_or_text, -999.0, sim_matrix[b_i])))
                        bonus = 0.0 if last_aroll_used_leadin else lead_bonus
                        if lead_score >= min_confidence and (lead_score + bonus) >= best_alt:
                            use_leadin = True

                last_aroll_used_leadin = use_leadin
                if use_leadin:
                    beat["broll_clips"] = [{
                        "file": next_ev["ep_path"],
                        "in_sec": float(lead_in),
                        "max_avail": float(beat["duration"]),
                        "dur": float(beat["duration"]),
                        "offset_in_beat": 0.0,
                        "score": lead_score,
                    }]
                    beat["broll_score"] = lead_score
                    beat["low_context"] = False
                    first_clip_of_span = False
                    carry = None
                    prev_tl_idx = tl_idx
                    continue

            # Score-based episode handoff (Option B): hold Episode A until Episode B clearly outscores it
            if (not ep_flipped_to_next) and span_prev_ep and span_next_ep and (span_prev_ep != span_next_ep):
                p_ep_m = ep_masks.get(span_prev_ep)
                n_ep_m = ep_masks.get(span_next_ep)
                if p_ep_m is not None and n_ep_m is not None:
                    p_elig = p_ep_m & (~is_credit_or_text)
                    n_elig = n_ep_m & (~is_credit_or_text)
                    if next_aroll and next_aroll.get("ep_path"):
                        nmk = (span_next_ep, round(next_aroll["start"], 2), round(next_aroll["end"], 2))
                        ntriple = aroll_masks.get(nmk)
                        if ntriple is not None:
                            # Don't let next A-roll's actual clip or +/-15s spoiler buffer trigger an early flip
                            n_elig = n_elig & (~ntriple[0]) & (~ntriple[1])
                    if np.any(p_elig) and np.any(n_elig):
                        best_prev_ep = float(np.max(sim_matrix[b_i, p_elig]))
                        best_next_ep = float(np.max(sim_matrix[b_i, n_elig]))
                        if best_next_ep >= (best_prev_ep + ep_flip_margin):
                            ep_flipped_to_next = True
                            prev_window_active = False
                            ep_flip_cnt += 1

            active_ep_key = span_next_ep if ep_flipped_to_next else span_prev_ep
            active_ep_mask = ep_masks.get(active_ep_key) if active_ep_key else None

            p_inside, p_aftermath, p_last_idx = (None, None, None)
            if prev_window_active:
                cand_in, cand_after, cand_last = get_prev_context(prev_aroll, next_aroll)
                if cand_in is not None:
                    elig = (cand_in | cand_after) & (~is_credit_or_text)
                    if next_aroll and next_aroll.get("ep_path"):
                        nmk = (str(Path(next_aroll["ep_path"]).resolve()), round(next_aroll["start"], 2), round(next_aroll["end"], 2))
                        ntriple = aroll_masks.get(nmk)
                        if ntriple is not None:
                            elig &= ~ntriple[0]
                    if np.any(elig):
                        valid_all = np.where(is_credit_or_text, -999.0, sim_matrix[b_i])
                        best_overall = float(np.max(valid_all))
                        best_prev = float(np.max(sim_matrix[b_i, elig]))
                        if best_prev >= (best_overall - prev_rel_margin):
                            p_inside, p_aftermath, p_last_idx = cand_in, cand_after, cand_last
                            prev_misses = 0
                        elif beat_in_span > 0:
                            prev_misses += 1
                            if prev_misses >= prev_max_misses:
                                # Sustained topic shift away from previous A-roll
                                prev_window_active = False
                    else:
                        prev_window_active = False
                else:
                    prev_window_active = False

            # Even if the boost window turned off on beat 1, never hard-cut back into the exact ending shot of prev_aroll
            end_block_idx = p_last_idx
            if first_clip_of_span and end_block_idx is None and prev_aroll is not None:
                _, _, end_block_idx = get_prev_context(prev_aroll, next_aroll)

            base_scores = sim_matrix[b_i]
            rem, offset = beat["duration"], 0.0
            beat["broll_clips"] = []
            min_score = 999.0

            # Bridge seamlessly across adjacent VO cuts (silence trim / retake cut) so V1 doesn't mirror every A1 cut
            is_new_adj_span = (prev_tl_idx is not None and tl_idx == (prev_tl_idx + 1))
            if is_new_adj_span and carry is not None:
                same_ep_ok = (active_ep_key is None) or (carry["ep_key"] == active_ep_key) or (not ep_flipped_to_next)
                span_dur = float(timeline[tl_idx]["duration"])
                room_left = carry["target_cap"] - carry["played_dur"]
                can_bridge_mid = (not carry["ended_sentence"]) and same_ep_ok and carry["rem_avail"] >= 0.35 and room_left >= 0.35
                must_bridge_tiny = (span_dur < 0.85) and (carry["rem_avail"] >= rem)
                if must_bridge_tiny or can_bridge_mid:
                    bridge = rem if must_bridge_tiny else min(rem, carry["rem_avail"], room_left)
                    leftover = rem - bridge
                    if 0.01 < leftover < 0.85:
                        if carry["rem_avail"] >= rem and (carry["played_dur"] + rem) <= 3.60:
                            bridge = rem
                        elif rem >= 1.70 and (rem - 0.85) >= 0.30:
                            bridge = min(carry["rem_avail"], rem - 0.85)
                        else:
                            bridge = 0.0
                    if bridge > 0.01:
                        beat["broll_clips"].append({
                            "file": carry["file"],
                            "in_sec": float(carry["next_in_sec"]),
                            "shot_start": float(carry["shot_start"]),
                            "shot_end": float(carry["shot_end"]),
                            "max_avail": float(carry["rem_avail"]),
                            "dur": float(bridge),
                            "offset_in_beat": 0.0,
                            "score": float(carry["score"]),
                        })
                        min_score = min(min_score, float(carry["score"]))
                        offset += bridge
                        rem -= bridge
                        carry["next_in_sec"] += bridge
                        carry["rem_avail"] -= bridge
                        carry["played_dur"] += bridge
                        first_clip_of_span = False
                        bridged_vo_cnt += 1

            while rem > 0.01:
                block_now = end_block_idx if first_clip_of_span else None
                tgt_dur, max_cap = sample_clip_target(base_scores)
                # Keep crisp beats (<= 2.6s) as one unbroken clip aligned to the VO phrase when possible
                desired = rem if (offset == 0.0 and rem <= 2.6) else min(rem, tgt_dur)
                best_idx, sc = pick_shot(base_scores, desired, next_aroll, p_inside, p_aftermath, block_now, active_ep_mask)
                if p_inside is not None and bool(p_inside[best_idx]):
                    replay_internal_cnt += 1
                elif p_aftermath is not None and bool(p_aftermath[best_idx]):
                    replay_aftermath_cnt += 1
                picked_ep = shot_files[best_idx]
                if span_prev_ep and picked_ep == span_prev_ep:
                    prev_ep_cnt += 1
                elif span_next_ep and picked_ep == span_next_ep:
                    next_ep_cnt += 1
                else:
                    other_ep_cnt += 1
                first_clip_of_span = False
                s_start = float(shot_starts[best_idx])
                s_end = float(shot_ends[best_idx])
                avail = max(0.85, float(shot_durs[best_idx]))
                cap = max(max_cap, rem) if (offset == 0.0 and rem <= 2.6) else max_cap
                take = min(rem, avail, cap)
                leftover = rem - take
                if 0.01 < leftover < 0.85:
                    if avail >= rem and rem <= 3.60:
                        take = rem
                    elif rem >= 1.70:
                        take = min(avail, rem - 0.85)

                beat["broll_clips"].append({
                    "file": all_shots[best_idx]["file"],
                    "in_sec": s_start,
                    "shot_start": s_start,
                    "shot_end": s_end,
                    "max_avail": avail,
                    "dur": take,
                    "offset_in_beat": offset,
                    "score": sc,
                })
                carry = {
                    "file": all_shots[best_idx]["file"],
                    "ep_key": picked_ep,
                    "shot_start": s_start,
                    "shot_end": s_end,
                    "next_in_sec": s_start + take,
                    "rem_avail": max(0.0, s_end - (s_start + take)),
                    "played_dur": take,
                    "target_cap": min(max_cap, 3.25),
                    "score": sc,
                    "ended_sentence": False,
                }
                min_score = min(min_score, sc)
                offset += take
                rem -= take

            if carry is not None:
                stripped_bt = beat.get("text", "").strip().rstrip('"\')]')
                carry["ended_sentence"] = bool(stripped_bt) and (stripped_bt[-1] in ".!?")
            prev_tl_idx = tl_idx

            beat["broll_score"] = min_score if min_score < 900.0 else 0.0
            beat["low_context"] = beat["broll_score"] < min_confidence

        log(
            f"[B-ROLL REPLAY] {replay_internal_cnt} internal | {replay_aftermath_cnt} aftermath "
            f"|| [EPISODE LOCK] {prev_ep_cnt} prev-ep | {next_ep_cnt} next-ep | {other_ep_cnt} other | {ep_flip_cnt} early handoff(s) "
            f"|| [VO BRIDGES] {bridged_vo_cnt}"
        )
        if progress_cb:
            progress_cb(1.0, "B-roll matching complete.")
        return timeline
    finally:
        if model is not None:
            unload_cuda(model)
