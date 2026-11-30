#!/usr/bin/env python3
"""Start and stop the live Silently demo from your phone over Tailscale.

    python -m silently.demo.launcher
    python -m silently.demo.launcher --link usb

Holds 127.0.0.1:8790 (proxied via `tailscale serve`) with a Start demo button. When pressed,
launches silently.demo.runner and redirects to the phone stage view (`/?view=stage`).
Logs go to data/runs/demo/launcher.log.
"""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from silently.paths import RUNS_DIR

PORT = 8790
LOG = os.path.join(RUNS_DIR, "demo", "launcher.log")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Silently"><meta name="theme-color" content="#000">
<title>Silently</title>
<style>
  html, body { height: 100%; margin: 0; background: #000; color: #eceae4; font: 16px/1.4 system-ui, -apple-system, sans-serif; }
  body { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 22px; padding: 24px;
         box-sizing: border-box; text-align: center; }
  button { font: inherit; font-size: 22px; padding: 16px 40px; border-radius: 999px; border: 0; background: #7cc4ad;
           color: #000; min-height: 56px; touch-action: manipulation; }
  button:disabled { background: #2c2b28; color: #8d8a82; }
  #what { color: #8d8a82; max-width: 34em; }
  #last { color: #e39a74; font-size: 13px; white-space: pre-wrap; text-align: left; max-width: 40em; max-height: 40vh;
          overflow: auto; margin: 0; }
  #last:empty { display: none; }
</style></head><body>
<button id="go">Start demo</button>
<div id="what">Starts the recognizer and finds the band over Bluetooth (about a minute). Put the band on first.</div>
<pre id="last"></pre>
<script>
const $ = (id) => document.getElementById(id);
async function status() { return (await fetch("/launcher/status", {cache: "no-store"})).json(); }
function show(s) {
  $("go").disabled = s.state === "starting";
  $("go").textContent = s.state === "starting" ? "Starting..." : "Start demo";
  $("last").textContent = s.state === "starting" ? "" : s.last || "";
}
const DEMO_MARK = '<span id="tim' + 'er"';
async function waitForDemo() {
  const t0 = Date.now();
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    $("what").textContent = `Starting... ${Math.round((Date.now() - t0) / 1000)} s (deploying the recognizer, finding the band)`;
    try {
      const r = await fetch("/?view=stage", {cache: "no-store"});
      if (r.ok && (await r.text()).includes(DEMO_MARK)) return location.replace("/?view=stage");
      if (r.ok) {
        const s = await status();
        if (s.state !== "starting") { show(s); $("what").textContent = "It stopped. How it ended:"; return; }
      }
    } catch {}
  }
}
$("go").onclick = async () => {
  show({state: "starting"});
  await fetch("/launcher/start", {method: "POST"});
  waitForDemo();
};
status().then((s) => { show(s); if (s.state === "starting") waitForDemo(); }).catch(() => {});
</script></body></html>
"""


class Launcher:
    def __init__(self):
        self.start = threading.Event()
        self.last = ""
        self.child = None

    def serve_until_start(self):
        me = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, kind):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _drain_small_body(self):
                if self.command == "POST":
                    try:
                        n = int(self.headers.get("Content-Length") or 0)
                    except ValueError:
                        n = 0
                    if 0 < n <= 65536:
                        try:
                            self.rfile.read(n)
                        except Exception:
                            pass

            def _check_origin(self) -> bool:
                sec_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sec_site == "cross-site":
                    self._drain_small_body()
                    self.send(403, b'{"error":"Cross-site request blocked"}', "application/json")
                    return False
                if self.command == "POST" and sec_site and sec_site not in ("same-origin", "none"):
                    self._drain_small_body()
                    self.send(403, b'{"error":"Cross-site request blocked"}', "application/json")
                    return False
                host = (self.headers.get("Host") or "").strip().lower()
                fwd_host = (self.headers.get("X-Forwarded-Host") or "").strip().lower()
                local_hosts = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
                valid_host = host in local_hosts or host.endswith(".ts.net") or fwd_host.endswith(".ts.net")
                if not valid_host:
                    self._drain_small_body()
                    self.send(403, b'{"error":"Forbidden host"}', "application/json")
                    return False
                origin = (self.headers.get("Origin") or "").strip().lower()
                if origin:
                    o_host = urlsplit(origin).netloc
                    if not o_host or o_host not in (local_hosts | {host, fwd_host}):
                        self._drain_small_body()
                        self.send(403, b'{"error":"Forbidden origin"}', "application/json")
                        return False
                return True

            def do_GET(self):
                if not self._check_origin():
                    return
                if self.path.startswith("/launcher/status"):
                    st = "starting" if me.start.is_set() else "idle"
                    self.send(200, json.dumps({"state": st, "last": me.last}).encode(), "application/json")
                elif self.path.startswith("/ui"):
                    self.send(404, b"demo is off\n", "text/plain")
                else:
                    self.send(200, PAGE.encode(), "text/html; charset=utf-8")

            def do_POST(self):
                if not self._check_origin():
                    return
                if self.path.startswith("/launcher/start"):
                    me.start.set()
                    self.send(200, b'{"ok":true}', "application/json")
                else:
                    self.send(404, b"not found\n", "text/plain")

        srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
        srv.timeout = 0.5
        self.start.clear()
        try:
            while not self.start.is_set():
                srv.handle_request()
        finally:
            srv.server_close()

    def run_demo(self, extra):
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        cmd = [sys.executable, "-m", "silently.demo.runner", "--no-browser", *extra]
        print(f"\n[{time.strftime('%H:%M:%S')}] Starting demo: {' '.join(cmd)}", flush=True)
        lines = []
        with open(LOG, "w", encoding="utf-8") as log:
            p = self.child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, encoding="utf-8", errors="replace", env=env)
            for line in p.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
                lines.append(line)
            code = p.wait()
        self.child = None
        tail = "".join(lines[-20:]).strip()
        self.last = tail if code else ""
        print(f"[{time.strftime('%H:%M:%S')}] Demo stopped (code {code}). Back to launcher.", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    extra = sys.argv[1:]
    launcher = Launcher()
    print(f"Silently launcher ready on http://127.0.0.1:{PORT}/  (Ctrl+C to quit)", flush=True)
    try:
        while True:
            launcher.serve_until_start()
            launcher.run_demo(extra)
    except KeyboardInterrupt:
        if launcher.child:
            launcher.child.terminate()


if __name__ == "__main__":
    main()
