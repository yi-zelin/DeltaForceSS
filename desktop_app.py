"""Windows desktop entry point for DeltaForceSS."""
import ctypes
import logging
import os
import sys
from pathlib import Path
from threading import Thread


def main():
    data_dir = Path(os.environ['LOCALAPPDATA']) / 'DeltaForceSS'
    data_dir.mkdir(parents=True, exist_ok=True)
    # Configure output before importing pywebview, which fills missing streams
    # with a system-encoded Windows stream on windowed builds.
    sys.stdout = open(data_dir / 'console.log', 'a', encoding='utf-8', errors='replace', buffering=1)
    sys.stderr = sys.stdout
    print('DeltaForceSS 桌面版已启动。', flush=True)

    root = Path(__file__).resolve().parent
    os.chdir(root)
    import webview
    import main as game
    from gui_backend import Controller
    from gui_server import configure_trace, create_server, stop_controller

    configure_trace(data_dir / 'trace.log', console=False)
    log = logging.getLogger('deltaforce.trace')
    frontend = root / 'frontend' / 'dist'
    if not (frontend / 'index.html').is_file():
        raise FileNotFoundError('未找到前端构建。')

    game.OUTPUT_DIR = str(data_dir / 'log')
    controller = Controller(data_dir / 'settings.json')
    with create_server(frontend, controller, port=0) as server:
        server_thread = Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            webview.create_window(
                'DeltaForceSS', url=server.origin, width=516, height=828, min_size=(450, 390),
            )
            log.info('Opening desktop window at %s', server.origin)
            webview.start(gui='edgechromium')
        finally:
            stop_controller(controller)
            server.shutdown()
            server_thread.join()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        logging.getLogger('deltaforce.trace').exception('Desktop startup failed')
        ctypes.windll.user32.MessageBoxW(None, str(error), 'DeltaForceSS 启动失败', 0x10)
        raise SystemExit(1) from error
