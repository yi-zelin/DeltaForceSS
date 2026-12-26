"""Serve the built UI and its Python API on loopback."""
import argparse
import json
import logging
import os
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from logging.handlers import RotatingFileHandler
from urllib.parse import urlsplit

from gui_backend import Controller


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.webp': 'image/webp', '.svg': 'image/svg+xml'}
    def __init__(self, request, client_address, server):
        super().__init__(request, client_address, server, directory=str(server.frontend))

    def log_request(self, code='-', size='-'):
        if sys.stderr is not None and not (self.path == '/api/state' and code == 200):
            super().log_request(code, size)

    def valid_host(self):
        allowed = self.headers.get('Host') == self.server.authority
        if not allowed:
            self.send_error(403)
        return allowed

    def send_json(self, body, status=200):
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.valid_host():
            return
        route = urlsplit(self.path).path
        if route == '/api/state':
            self.send_json(self.server.controller.snapshot())
        elif route in ('/', '/index.html'):
            index = (self.server.frontend / 'index.html').read_text(encoding='utf-8')
            data = index.replace('</head>', '<meta name="deltaforce-backend" content="connected"></head>').encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif route.startswith(('/assets/', '/thumbnails/')):
            super().do_GET()
        else:
            self.send_error(404)

    def do_HEAD(self):
        if self.valid_host():
            self.send_error(405)

    def do_POST(self):
        if not self.valid_host():
            return
        if self.path != '/api/command':
            self.send_error(404)
            return
        if (self.headers.get('Origin') != self.server.origin
                or self.headers.get_content_type() != 'application/json'):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 256_000:
                raise ValueError('请求大小无效。')
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError('请求格式无效。')
            self.send_json(self.server.controller.command(body))
        except (KeyError, TypeError, ValueError) as error:
            self.send_json({'message': str(error)}, 400)
        except OSError as error:
            self.send_json({'message': f'无法保存设置：{error}'}, 500)

    def list_directory(self, path):
        self.send_error(404)


def configure_trace(trace_path, console=True):
    trace = logging.getLogger('deltaforce.trace')
    trace.setLevel(logging.INFO)
    trace.propagate = False
    formatter = logging.Formatter('%(asctime)s.%(msecs)03d %(message)s', '%Y-%m-%d %H:%M:%S')
    handlers = [RotatingFileHandler(trace_path, maxBytes=2_000_000, backupCount=2, encoding='utf-8')]
    if console and sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    for handler in handlers:
        handler.setFormatter(formatter)
        trace.addHandler(handler)
    trace.info('Trace file: %s', trace_path)


def create_server(frontend, controller, port):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.controller = controller
    server.frontend = frontend
    server.authority = f'127.0.0.1:{server.server_port}'
    server.origin = f'http://{server.authority}'
    return server


def stop_controller(controller):
    controller.command({'action': 'stop'})
    if controller.worker:
        controller.worker.join()


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=4181)
    parser.add_argument('--open', action='store_true')
    options = parser.parse_args()
    root = Path(__file__).resolve().parent
    frontend = root / 'frontend' / 'dist'
    if not (frontend / 'index.html').is_file():
        parser.exit(1, 'Build frontend first: npm --prefix frontend run build\n')
    os.chdir(root)
    configure_trace(root / '.deltaforce-trace.log')
    controller = Controller()
    with create_server(frontend, controller, options.port) as server:
        print(f'DeltaForceSS: {server.origin}/', flush=True)
        if options.open:
            webbrowser.open(server.origin)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            stop_controller(controller)


if __name__ == '__main__':
    main()
