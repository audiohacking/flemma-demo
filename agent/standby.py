"""FLEMMA standby: while FLEMMA sleeps (an hour without a call) nothing of it is loaded; this tiny server (standard
library only: no GPU, no models) holds the port. Opening the page ("/") wakes FLEMMA: the server answers with a
"waking up" page and exits, run_agent.sh starts everything again, and the page reloads itself once FLEMMA answers.
Other requests (an old tab's reconnects and status polls) get 503 and do not wake it."""
import http.server
import os
import ssl

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>FLEMMA</title><style>body{font-family:system-ui,sans-serif;background:#111;color:#ddd;display:grid;
place-items:center;height:100vh;margin:0}p{opacity:.7}</style></head><body><div><h2>FLEMMA is waking up</h2>
<p>It was asleep after an hour without a call. Loading takes about two minutes; this page reloads by itself.</p></div>
<script>setTimeout(function poll(){fetch('/api/status',{cache:'no-store'}).then(r=>r.ok?location.reload():
setTimeout(poll,2000)).catch(()=>setTimeout(poll,2000))},5000)</script></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    woke = False

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(PAGE)
            Handler.woke = True
        else:
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *a):
        pass


def main():
    srv = http.server.HTTPServer((os.environ.get("FLEMMA_HOST", "0.0.0.0"), int(os.environ.get("FLEMMA_PORT", "7860"))),
                                 Handler)
    cert, key = os.environ.get("FLEMMA_SSL_CERT"), os.environ.get("FLEMMA_SSL_KEY")
    if cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    srv.timeout = 1
    while not Handler.woke:
        try:
            srv.handle_request()
        except (ssl.SSLError, OSError):
            pass
    srv.server_close()
    print("FLEMMA: waking up", flush=True)


if __name__ == "__main__":
    main()
