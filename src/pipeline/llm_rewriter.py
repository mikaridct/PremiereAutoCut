import json
import urllib.error
import urllib.request
from pathlib import Path

from config import check_cancel


def rewrite_beats_with_ollama(
    timeline: list[dict],
    episodes_dir: str,
    show_name: str = "SpongeBob SquarePants",
    char_hints: str = "",
    model_name: str = "qwen2.5:7b",
    progress_cb=None,
    cancel_event=None,
    log=print,
) -> list[dict]:
    cache_path = Path(episodes_dir) / "ollama_query_cache.json"
    q_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    clean_show = show_name.strip() or "animated cartoon"
    clean_model = (model_name or "qwen2.5:7b").strip()

    all_beats = [b for ev in timeline if ev["type"] == "vo_span" for b in ev["beats"]]
    uncached = []
    for beat in all_beats:
        raw_text = beat["text"].strip()
        if not raw_text:
            beat["visual_query"] = clean_show
            beat["needs_animation"] = False
            continue
        scoped_key = f"{clean_show}||{raw_text}"
        hit = q_cache.get(scoped_key) or q_cache.get(raw_text)
        if hit:
            beat["visual_query"] = hit["visual_query"]
            beat["needs_animation"] = hit["needs_animation"]
        else:
            uncached.append(beat)

    if not uncached:
        log(f"[LLM] Loaded all {len(all_beats)} visual queries from ollama_query_cache.json.")
        return timeline

    url = "http://127.0.0.1:11434/api/generate"
    tags_url = "http://127.0.0.1:11434/api/tags"

    # Fail fast instead of hammering a closed port or missing model beat-by-beat
    try:
        with urllib.request.urlopen(tags_url, timeout=2.5) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        installed = {m.get("name", "") for m in tags_data.get("models", [])}
        base_target = clean_model if ":" in clean_model else f"{clean_model}:latest"
        if installed and (clean_model not in installed and base_target not in installed):
            log(f"[LLM WARNING] Ollama is running, but model '{clean_model}' is not installed. Run 'ollama pull {clean_model}' (or repair_setup.bat). Using raw VO text.")
            for beat in uncached:
                beat["visual_query"] = beat["text"].strip()
                beat["needs_animation"] = False
            return timeline
    except Exception:
        log("[LLM WARNING] Ollama is not running on 127.0.0.1:11434 — skipping rewrite and using raw VO text.")
        for beat in uncached:
            beat["visual_query"] = beat["text"].strip()
            beat["needs_animation"] = False
        return timeline

    batch_size = 12
    hints_clause = (
        f"(name characters, objects, or locations like {char_hints.strip()})"
        if char_hints and char_hints.strip()
        else "(name the relevant characters, actions, expressions, or locations from the show)"
    )

    def call_single(beat_obj: dict) -> None:
        check_cancel(cancel_event)
        raw_text = beat_obj["text"].strip()
        scoped_key = f"{clean_show}||{raw_text}"
        prompt = (
            f"You are a {clean_show} video editor picking 2-4 second B-roll shots.\n"
            f"Turn this narration beat into a literal 5-9 word visual description of a {clean_show} scene "
            f"{hints_clause}.\n"
            "Set needs_animation to true ONLY for math formulas, charts, or jokes that cannot use show footage.\n"
            'Return ONLY valid JSON: {"visual_query": "...", "needs_animation": false}\n\n'
            f'Beat: "{raw_text}"'
        )
        payload = json.dumps({
            "model": clean_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
        }).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                parsed = json.loads(json.loads(resp.read().decode("utf-8")).get("response", "{}"))
                vq = str(parsed.get("visual_query", raw_text)).strip() or raw_text
                na = bool(parsed.get("needs_animation", False))
                beat_obj["visual_query"], beat_obj["needs_animation"] = vq, na
                q_cache[scoped_key] = {"visual_query": vq, "needs_animation": na}
        except Exception as e:
            log(f"[LLM WARNING] {e}")
            beat_obj["visual_query"], beat_obj["needs_animation"] = raw_text, False

    total_batches = (len(uncached) + batch_size - 1) // batch_size
    try:
        for b_idx in range(total_batches):
            check_cancel(cancel_event)
            chunk = uncached[b_idx * batch_size : (b_idx + 1) * batch_size]
            if progress_cb:
                progress_cb((b_idx + 1) / total_batches, f"Ollama visual rewrite ({b_idx + 1}/{total_batches} chunks)...")

            numbered = "\n".join(f'{i}: "{b["text"].strip()}"' for i, b in enumerate(chunk))
            prompt = (
                f"You are a {clean_show} video editor picking 2-4 second B-roll shots.\n"
                f"For EACH numbered narration beat below, write a literal 5-9 word visual description of a {clean_show} scene "
                f"{hints_clause}.\n"
                "Set needs_animation to true ONLY for math formulas, charts, or jokes that cannot use show footage.\n"
                'Return ONLY valid JSON: {"results": [{"id": 0, "visual_query": "...", "needs_animation": false}]}\n\n'
                f"Beats:\n{numbered}"
            )
            payload = json.dumps({
                "model": clean_model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2},
            }).encode("utf-8")

            try:
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw_out = json.loads(resp.read().decode("utf-8")).get("response", "{}")
                    results = json.loads(raw_out).get("results", [])
                    by_id = {int(r["id"]): r for r in results if "id" in r and "visual_query" in r}

                for i, b in enumerate(chunk):
                    if i in by_id:
                        raw_text = b["text"].strip()
                        vq = str(by_id[i]["visual_query"]).strip() or raw_text
                        na = bool(by_id[i].get("needs_animation", False))
                        b["visual_query"], b["needs_animation"] = vq, na
                        q_cache[f"{clean_show}||{raw_text}"] = {"visual_query": vq, "needs_animation": na}
                    else:
                        call_single(b)
            except Exception as e:
                log(f"[LLM BATCH FALLBACK] {e}")
                for b in chunk:
                    call_single(b)

            cache_path.write_text(json.dumps(q_cache, indent=2), encoding="utf-8")
    finally:
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps({"model": clean_model, "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=8).read()
            log("[LLM] Saved ollama_query_cache.json & unloaded Ollama from VRAM.")
        except Exception:
            pass

    return timeline
