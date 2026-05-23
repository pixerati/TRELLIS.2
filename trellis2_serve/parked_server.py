#!/usr/bin/env python3
"""TRELLIS.2 "parked" server -- shown while the model server is unloaded to
free GPU VRAM for other applications.

This process uses NO GPU (stdlib only -- it never imports torch/CUDA). It holds
the web port and serves a small page with a Reload button; clicking Reload
exits the process with status 0, which makes the run_server.sh supervisor loop
restart the full GPU server.
"""
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST = os.environ.get('TRELLIS2_HOST', '0.0.0.0')
PORT = int(os.environ.get('TRELLIS2_PORT', '7860'))

_STYLE = (
    "body{background:#161616;color:#e8e8e8;font-family:system-ui,sans-serif;"
    "text-align:center;padding-top:16vh;margin:0}"
    "h1{font-weight:600}.s{color:#8a8a8a;max-width:34em;margin:0.6em auto}"
    "button{font-size:1.05rem;padding:.8em 2.2em;margin-top:1.4em;cursor:pointer;"
    "border:0;border-radius:9px;background:#3b82f6;color:#fff}"
    "button:hover{background:#2f6fd6}"
)

PARKED = (
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<title>TRELLIS.2 - unloaded</title><style>" + _STYLE + "</style></head><body>"
    "<h1>TRELLIS.2 &mdash; models unloaded</h1>"
    "<p class='s'>GPU memory has been freed for other applications.</p>"
    "<form method='POST' action='/reload'>"
    "<button type='submit'>Reload TRELLIS.2</button></form>"
    "<p class='s'>Reloading takes about 2 minutes.</p></body></html>"
)

RELOADING = (
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<title>TRELLIS.2 - reloading</title>"
    "<meta http-equiv='refresh' content='15'><style>" + _STYLE + "</style></head><body>"
    "<h1>Reloading TRELLIS.2&hellip;</h1>"
    "<p class='s'>The models are loading onto the GPU. This page refreshes "
    "itself; TRELLIS.2 will be ready in about 2 minutes.</p></body></html>"
)


class _Handler(BaseHTTPRequestHandler):
    def _reply(self, html, code=200):
        body = html.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def do_GET(self):
        self._reply(PARKED)

    def do_POST(self):
        if self.path.rstrip('/') == '/reload':
            self._reply(RELOADING)
            print('[parked] reload requested -- exiting so the server restarts',
                  flush=True)
            threading.Timer(0.4, lambda: os._exit(0)).start()
        else:
            self._reply(PARKED, 404)

    def log_message(self, *args):
        pass


def main():
    HTTPServer.allow_reuse_address = True
    srv = HTTPServer((HOST, PORT), _Handler)
    print('[parked] TRELLIS.2 unloaded -- GPU VRAM freed. Parked page on '
          'http://%s:%d (no GPU in use).' % (HOST, PORT), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
