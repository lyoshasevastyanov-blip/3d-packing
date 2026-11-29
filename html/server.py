import argparse
import json
import random
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, urlparse


FOLDER = Path(__file__).resolve().parent
ROOT = FOLDER.parent
PYTHON = ROOT / '.venv311/bin/python'
if not PYTHON.is_file():
    PYTHON = Path(sys.executable)
RUN_LOCK = Lock()


class Handler(SimpleHTTPRequestHandler):
    def send_json(self, data, status=200):
        content = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == '/random':
            files = list((ROOT / 'dataset').glob('chunk_*/*.csv'))
            if not files:
                return self.send_json({'error': 'В dataset нет CSV.'}, 404)
            return self.send_json({'path': random.choice(files).relative_to(ROOT).as_posix()})
        if url.path != '/result':
            return super().do_GET()
        path = Path(parse_qs(url.query).get('path', ['result.json'])[0]).expanduser()
        if not path.is_absolute():
            path = FOLDER.parent / path
        try:
            content = path.read_bytes()
        except OSError:
            self.send_error(404, 'JSON file not found')
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        if self.path != '/run':
            return self.send_error(404)
        if not RUN_LOCK.acquire(blocking=False):
            return self.send_json({'error': 'Сборка уже выполняется.'}, 409)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            path = Path(body.get('path', '')).expanduser()
            if not path.is_absolute():
                path = ROOT / path
            if path.suffix.lower() != '.csv' or not path.is_file():
                return self.send_json({'error': 'Укажите существующий CSV паллеты.'}, 400)
            command = [str(PYTHON), 'run.py',
                       '--input', str(path), '--out', 'result.json']
            started = perf_counter()
            process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            output = process.stdout + process.stderr
            if process.returncode:
                return self.send_json({'error': output.strip() or 'Ошибка сборки.'}, 500)
            result = json.loads((ROOT / 'result.json').read_text())
            result['wall_seconds'] = perf_counter() - started
            print(f"{result['placed']}/{result['total']}, density={result['density']:.4f}, "
                  f"seconds={result['wall_seconds']:.2f}, top={result['top_mm']:.0f}", flush=True)
            self.send_json({'result': result})
        except (OSError, ValueError) as error:
            self.send_json({'error': str(error)}, 500)
        finally:
            RUN_LOCK.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8010)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=str(FOLDER)))
    print(f'http://127.0.0.1:{args.port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
