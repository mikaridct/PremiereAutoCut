import hashlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from config import (
    BASE_DIR,
    DEFAULT_RESOLUTION_LABEL,
    DRIVE_SCOPES,
    RESOLUTION_PRESETS,
    VIDEO_EXTS,
    YT_ID_REGEX,
    PipelineCancelled,
    check_cancel,
)
from pipeline.media_io import ensure_premiere_compatible_mp4


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def get_drive_credentials(log=print):
    """Loads, refreshes (or re-authenticates on expiry/revocation) Google Drive OAuth credentials on the caller thread."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    token_path = BASE_DIR / "token.json"
    creds_path = BASE_DIR / "credentials.json"

    if token_path.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), DRIVE_SCOPES)
        except Exception as e:
            log(f"[DRIVE] Corrupted token.json ({e}). Removing and re-authenticating...")
            token_path.unlink(missing_ok=True)
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as e:
                log(f"[DRIVE] Token expired or revoked ({e}). Deleting token.json and opening Google login...")
                token_path.unlink(missing_ok=True)
                creds = None

        if not creds or not creds.valid:
            if not creds_path.exists():
                raise FileNotFoundError(f"Missing credentials.json in {BASE_DIR}.")
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), DRIVE_SCOPES)
            creds = flow.run_local_server(port=0)

        token_path.write_text(creds.to_json(), encoding="utf-8")

    return creds


def get_drive_service(log=print, creds_json: str | None = None):
    """Builds an independent Google Drive v3 client (one per worker thread for httplib2 thread safety)."""
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    if creds_json is not None:
        creds = Credentials.from_authorized_user_info(json.loads(creds_json), DRIVE_SCOPES)
    else:
        creds = get_drive_credentials(log=log)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def scan_local_videos(media_dir: str) -> list[Path]:
    root = Path(media_dir)
    if not root.exists():
        return []
    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and ".broll_cache" not in p.parts
    ]


def _fmt_eta(seconds: int) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    return f"{m}m {s:02d}s" if m > 0 else f"{s}s"


def resolve_drive_ids(
    needed_drive_ids: set,
    media_dir: str,
    max_workers: int = 2,
    progress_cb=None,
    cancel_event=None,
    log=print,
) -> tuple[dict, list[str]]:
    """Checks cache & local folder, then downloads missing Google Drive files in parallel (thread-safe)."""
    os.makedirs(media_dir, exist_ok=True)
    map_file = Path(media_dir) / "drive_id_map.json"
    drive_map = json.loads(map_file.read_text(encoding="utf-8")) if map_file.exists() else {}
    logs: list[str] = []
    if not needed_drive_ids:
        return drive_map, logs

    local_videos = scan_local_videos(media_dir)
    unmapped = [did for did in sorted(needed_drive_ids) if not (did in drive_map and Path(drive_map[did]).exists())]
    if not unmapped:
        return drive_map, logs

    from googleapiclient.http import MediaIoBaseDownload

    # Authenticate/refresh ONCE on the main thread before spawning workers
    creds_json = get_drive_credentials(log=log).to_json()
    thread_local = threading.local()

    def get_thread_service():
        svc = getattr(thread_local, "service", None)
        if svc is None:
            svc = get_drive_service(log=log, creds_json=creds_json)
            thread_local.service = svc
        return svc

    total = len(unmapped)
    workers = max(1, min(4, int(max_workers), total))
    state_lock = threading.Lock()
    fracs = {i: 0.0 for i in range(total)}
    speeds = {}  # idx -> MB/s for currently active downloads
    claimed_names: set[str] = set()
    completed = 0

    def report_progress(note: str, file_frac: float | None = None) -> None:
        if not progress_cb:
            return
        with state_lock:
            overall = sum(fracs.values()) / max(1, total)
            done_n = completed
            active_n = len(speeds)
            total_spd = sum(speeds.values())
        if workers == 1:
            progress_cb(overall, note, overall if file_frac is None else file_frac)
        else:
            spd_tag = f"  ·  {total_spd:.1f} MB/s total" if total_spd > 0 else ""
            progress_cb(overall, f"Drive [{done_n}/{total} done · {active_n} active]{spd_tag}  ·  {note}", overall)

    def reserve_output_path(remote_name: str | None, did: str) -> Path:
        base_name = Path(remote_name).name if remote_name else f"{did}.mp4"
        candidate = Path(media_dir) / base_name
        key = candidate.name.lower()
        with state_lock:
            if key in claimed_names:
                candidate = candidate.with_name(f"{candidate.stem}_{did[:6]}{candidate.suffix}")
                key = candidate.name.lower()
            claimed_names.add(key)
        return candidate

    def download_one(idx: int, did: str) -> str | None:
        nonlocal completed
        check_cancel(cancel_event)
        service = get_thread_service()
        report_progress(f"Checking #{idx + 1}...")

        try:
            meta = service.files().get(fileId=did, fields="name", supportsAllDrives=True).execute(num_retries=3)
            remote_name = meta.get("name")
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelled("Cancelled by user.")
            msg = f"[DRIVE WARNING] ({idx + 1}/{total}) Metadata failed for {did}: {e}"
            with state_lock:
                fracs[idx] = 1.0
                completed += 1
            log(msg)
            return msg

        if remote_name:
            remote_stem = Path(remote_name).stem.lower()
            match = next(
                (p for p in local_videos if p.name.lower() == remote_name.lower() or p.stem.lower() == remote_stem),
                None,
            )
            if match:
                resolved_match = str(match.resolve())
                msg = f"[DRIVE LOCAL MATCH] ({idx + 1}/{total}) {remote_name} -> {match.name}"
                with state_lock:
                    drive_map[did] = resolved_match
                    fracs[idx] = 1.0
                    completed += 1
                    _atomic_write_json(map_file, drive_map)
                log(msg)
                report_progress(f"Matched locally: {match.name}", 1.0)
                return msg

        out_path = reserve_output_path(remote_name, did)
        tmp_path = out_path.with_name(f"{out_path.name}.part")
        label_name = out_path.name
        dl_start = time.perf_counter()

        try:
            request = service.files().get_media(fileId=did, supportsAllDrives=True)
            with state_lock:
                speeds[idx] = 0.0
            with io.FileIO(tmp_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=10 * 1024 * 1024)
                done = False
                while not done:
                    check_cancel(cancel_event)
                    status, done = downloader.next_chunk(num_retries=3)
                    if status:
                        file_frac = float(status.progress())
                        pct = int(file_frac * 100)
                        got_b = getattr(status, "resumable_progress", 0) or 0
                        tot_b = getattr(status, "total_size", 0) or 0
                        elapsed = max(0.05, time.perf_counter() - dl_start)
                        spd_mbs = (got_b / (1024 * 1024)) / elapsed if got_b > 0 else 0.0
                        with state_lock:
                            fracs[idx] = min(0.99, file_frac)
                            speeds[idx] = spd_mbs
                        if tot_b > 0 and got_b > 0:
                            rem_b = max(0, tot_b - got_b)
                            eta_str = _fmt_eta(int(rem_b / (got_b / elapsed)))
                            size_str = f"{got_b / (1024 * 1024):.1f} / {tot_b / (1024 * 1024):.1f} MB"
                        else:
                            eta_str = "?"
                            size_str = f"{got_b / (1024 * 1024):.1f} MB"
                        spd_str = f"{spd_mbs:.1f} MB/s" if spd_mbs > 0 else "..."
                        if workers == 1:
                            note = f"Drive [{idx + 1}/{total}] {label_name}  ·  {pct}%  ·  {size_str}  ·  {spd_str}  ·  ETA {eta_str}"
                        else:
                            note = f"#{idx + 1} {label_name} ({pct}% · {size_str} · {spd_str} · ETA {eta_str})"
                        report_progress(note, file_frac)

            os.replace(tmp_path, out_path)
            resolved_out = str(out_path.resolve())
            msg = f"[DRIVE OK] ({idx + 1}/{total}) {label_name}"
            with state_lock:
                speeds.pop(idx, None)
                drive_map[did] = resolved_out
                fracs[idx] = 1.0
                completed += 1
                _atomic_write_json(map_file, drive_map)
            log(msg)
            report_progress(f"Finished: {label_name}", 1.0)
            return msg
        except PipelineCancelled:
            tmp_path.unlink(missing_ok=True)
            with state_lock:
                speeds.pop(idx, None)
            raise
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            if cancel_event is not None and cancel_event.is_set():
                with state_lock:
                    speeds.pop(idx, None)
                raise PipelineCancelled("Cancelled by user.")
            err_short = str(e).splitlines()[0][:140]
            msg = f"[DRIVE FAILED] ({idx + 1}/{total}) {remote_name or did}: {err_short}"
            with state_lock:
                speeds.pop(idx, None)
                fracs[idx] = 1.0
                completed += 1
            log(msg)
            return msg

    if workers == 1:
        for i, did in enumerate(unmapped):
            msg = download_one(i, did)
            if msg:
                logs.append(msg)
    else:
        log(f"[DRIVE] Downloading {total} file(s) using {workers} parallel worker(s)...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(download_one, i, did) for i, did in enumerate(unmapped)]
            try:
                for fut in as_completed(futures):
                    check_cancel(cancel_event)
                    msg = fut.result()
                    if msg:
                        logs.append(msg)
            except Exception:
                for fut in futures:
                    fut.cancel()
                raise

    return drive_map, logs


def resolve_web_urls(
    needed_urls: set,
    media_dir: str,
    browser_cookies: str = "None",
    resolution_label: str = DEFAULT_RESOLUTION_LABEL,
    max_workers: int = 2,
    progress_cb=None,
    cancel_event=None,
    log=print,
) -> tuple[dict, list[str]]:
    """Checks cache & local folder, then downloads missing web/YouTube URLs concurrently with NVENC codec fix."""
    media_map = {}
    logs = []
    if not needed_urls:
        return media_map, logs

    os.makedirs(media_dir, exist_ok=True)
    url_map_file = Path(media_dir) / "url_id_map.json"
    url_cache = json.loads(url_map_file.read_text(encoding="utf-8")) if url_map_file.exists() else {}
    local_videos = scan_local_videos(media_dir)

    to_download = []
    for u in sorted(needed_urls):
        check_cancel(cancel_event)
        cached_p = url_cache.get(u)
        if cached_p and Path(cached_p).exists():
            fixed_p = ensure_premiere_compatible_mp4(cached_p, cancel_event=cancel_event, log=log)
            url_cache[u] = fixed_p
            media_map[u] = fixed_p
            continue

        u_hash = hashlib.md5(u.encode("utf-8")).hexdigest()[:10]
        yt_m = YT_ID_REGEX.search(u)
        yt_id = yt_m.group(1) if yt_m else None
        match = next(
            (p for p in local_videos if p.name.startswith(f"{u_hash}_") or (yt_id and yt_id in p.name)),
            None,
        )
        if match:
            fixed_p = ensure_premiere_compatible_mp4(str(match.resolve()), cancel_event=cancel_event, log=log)
            url_cache[u] = fixed_p
            media_map[u] = fixed_p
            msg = f"[FOUND IN FOLDER] {Path(fixed_p).name}"
            log(msg)
            logs.append(msg)
            continue

        to_download.append(u)

    _atomic_write_json(url_map_file, url_cache)

    if not to_download:
        return media_map, logs

    try:
        import yt_dlp
    except ImportError:
        raise ImportError(
            'Missing \'yt-dlp\'. Run: venv\\Scripts\\pip install -U --pre "yt-dlp[default,deno]"'
        )

    res_cfg = RESOLUTION_PRESETS.get(resolution_label, RESOLUTION_PRESETS[DEFAULT_RESOLUTION_LABEL])
    cookie_file = BASE_DIR / "cookies.txt"
    if not cookie_file.exists():
        cookie_file = Path(media_dir) / "cookies.txt"
    if browser_cookies == "cookies.txt" and not cookie_file.exists():
        log(f"[WARNING] cookies.txt selected, but not found in {BASE_DIR} or {media_dir}.")

    total_dl = len(to_download)
    state_lock = threading.Lock()
    fracs = {i: 0.0 for i in range(total_dl)}
    completed = 0

    def report_progress(note: str) -> None:
        if not progress_cb:
            return
        with state_lock:
            overall = sum(fracs.values()) / max(1, total_dl)
            done_n = completed
        progress_cb(overall, f"Web [{done_n}/{total_dl}]  ·  {note}", overall)

    def download_one(idx: int, url: str) -> tuple[str, str | None, str]:
        nonlocal completed
        check_cancel(cancel_event)
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]

        def hook(d):
            if cancel_event is not None and cancel_event.is_set():
                raise yt_dlp.utils.DownloadCancelled("Cancelled by user.")
            st = d.get("status")
            if st == "downloading":
                tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                dl = d.get("downloaded_bytes") or 0
                frac = (dl / tot) if tot > 0 else 0.0
                speed = d.get("speed") or 0
                eta = d.get("eta")
                spd_str = f"{speed / (1024 * 1024):.1f} MB/s" if speed else "..."
                eta_str = _fmt_eta(int(eta)) if eta is not None else "?"
                with state_lock:
                    fracs[idx] = min(0.95, frac * 0.95)
                report_progress(f"#{idx + 1} {int(frac * 100)}% | {spd_str} | ETA {eta_str}")
            elif st == "finished":
                with state_lock:
                    fracs[idx] = 0.96
                report_progress(f"#{idx + 1} muxing & checking codec...")

        ydl_opts = {
            "format": res_cfg["format"],
            "format_sort": list(res_cfg["format_sort"]),
            "merge_output_format": "mp4",
            "outtmpl": str(Path(media_dir) / f"{url_hash}_%(title).50s.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 2,
            "progress_hooks": [hook],
        }
        if browser_cookies == "cookies.txt" and cookie_file.exists():
            ydl_opts["cookiefile"] = str(cookie_file.resolve())
        elif browser_cookies and browser_cookies not in ("None", "cookies.txt"):
            ydl_opts["cookiesfrombrowser"] = (browser_cookies.lower(),)

        report_progress(f"Connecting #{idx + 1}: {url[:48]}...")
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                final_path = ydl.prepare_filename(info)
                mp4_path = str(Path(final_path).with_suffix(".mp4"))
                resolved = mp4_path if Path(mp4_path).exists() else final_path
                if not Path(resolved).exists():
                    raise FileNotFoundError("Output file missing after yt-dlp finished.")
            fixed_p = ensure_premiere_compatible_mp4(str(Path(resolved).resolve()), cancel_event=cancel_event, log=log)
            msg = f"[OK] ({idx + 1}/{total_dl}) {Path(fixed_p).name}"
            result_path = fixed_p
        except Exception as e:
            if cancel_event is not None and cancel_event.is_set():
                raise PipelineCancelled("Cancelled by user.")
            err_short = str(e).splitlines()[0][:120]
            msg = f"[FAILED] ({idx + 1}/{total_dl}) {url} -> {err_short}"
            result_path = None

        with state_lock:
            fracs[idx] = 1.0
            completed += 1
            if result_path:
                url_cache[url] = result_path
            _atomic_write_json(url_map_file, url_cache)
        log(msg)
        return url, result_path, msg

    workers = max(1, min(4, int(max_workers), total_dl))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_one, i, u) for i, u in enumerate(to_download)]
        try:
            for fut in as_completed(futures):
                check_cancel(cancel_event)
                url, path, msg = fut.result()
                media_map[url] = path
                logs.append(msg)
        except Exception:
            for fut in futures:
                fut.cancel()
            raise

    return media_map, logs


def resolve_all_media(
    needed_drive_ids: set,
    needed_urls: set,
    media_dir: str,
    browser_cookies: str = "None",
    resolution_label: str = DEFAULT_RESOLUTION_LABEL,
    max_workers: int = 2,
    progress_cb=None,
    cancel_event=None,
    log=print,
) -> tuple[dict, list[str]]:
    """Unified Drive + web resolver shared by both Cartoon and Ex-Cop tabs (both honor max_workers)."""
    media_map = {}
    all_logs = []

    n_drive = len(needed_drive_ids or ())
    n_web = len(needed_urls or ())
    total = n_drive + n_web

    def slice_cb(start_f: float, span_f: float):
        if not progress_cb:
            return None
        def cb(frac: float, desc: str, sub_frac: float | None = None) -> None:
            clamped = max(0.0, min(1.0, float(frac)))
            progress_cb(start_f + span_f * clamped, desc, sub_frac)
        return cb

    drive_share = (n_drive / total) if total > 0 else 1.0

    if needed_drive_ids:
        d_map, d_logs = resolve_drive_ids(
            needed_drive_ids,
            media_dir,
            max_workers=max_workers,
            progress_cb=slice_cb(0.0, drive_share),
            cancel_event=cancel_event,
            log=log,
        )
        for did, path in d_map.items():
            media_map[f"drive:{did}"] = path
        all_logs.extend(d_logs)

    if needed_urls:
        w_map, w_logs = resolve_web_urls(
            needed_urls,
            media_dir,
            browser_cookies=browser_cookies,
            resolution_label=resolution_label,
            max_workers=max_workers,
            progress_cb=slice_cb(drive_share if needed_drive_ids else 0.0, 1.0 - (drive_share if needed_drive_ids else 0.0)),
            cancel_event=cancel_event,
            log=log,
        )
        media_map.update(w_map)
        all_logs.extend(w_logs)

    return media_map, all_logs
