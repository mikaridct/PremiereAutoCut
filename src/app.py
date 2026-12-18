import inspect

from config import (
    APP_VERSION,
    LOGS_DIR,
    PRESETS_DIR,
    SERVER_HOST,
    SERVER_PORT,
    configure_torch,
    get_allowed_paths,
)
from ui.layout import build_app


def main() -> None:
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    hw = configure_torch()
    print(f"[BOOT] Premiere Auto-Cut Builder v{APP_VERSION} | {hw['gpu_name']} | RapidFuzz={hw['rapidfuzz']}", flush=True)

    demo, theme, css = build_app(hw)
    launch_sig = inspect.signature(demo.launch).parameters
    launch_kwargs = {
        "server_name": SERVER_HOST,
        "server_port": SERVER_PORT,
        "inbrowser": True,
        "allowed_paths": get_allowed_paths(),
    }
    # Gradio 6+ accepts theme/css on launch() instead of Blocks()
    if "theme" in launch_sig:
        launch_kwargs["theme"] = theme
    if "css" in launch_sig:
        launch_kwargs["css"] = css

    demo.queue(default_concurrency_limit=1)
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
