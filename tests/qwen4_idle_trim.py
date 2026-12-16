"""`qwen4 serve` returns memory soon after it goes quiet. One line per check.

Runs a server child (about 40 GB while the model is loaded) with `--idle-unload 0.5 --idle-trim 2` and checks:
  * after a request and 2 s quiet, MLX's buffer cache is back to (near) zero while the model stays loaded
  * the next request is answered, and the cache is trimmed again after it
  * POST /unload drops the model at once, and the log says it was asked for, not idle
  * after 30 s quiet the model is dropped on its own, and the log says "after 0.5 min idle"

    python tests/qwen4_idle_trim.py
"""
import http.client, json, os, re, socket, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="qwen4-idletrim-"))
FAILED = []


def line(ok, name, detail):
    if ok is False: FAILED.append(name)
    print(f"{'INFO' if ok is None else 'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def call(port, method, path, body=None, timeout=300):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        r = c.getresponse(); return r.status, json.loads(r.read() or b"{}")
    finally:
        c.close()


def ask(port, text):
    return call(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 48, "temperature": 0,
                                                       "reasoning_effort": "off"})


def wait_state(port, want, limit):
    t0 = time.time()
    while time.time() - t0 < limit:
        st, h = call(port, "GET", "/health", timeout=5)
        if h.get("state") == want: return h, time.time() - t0
        time.sleep(0.25)
    return h, None


port = free_port()
log_path = TMP / "server.log"
logf = open(log_path, "w")
p = subprocess.Popen([sys.executable, "-I", "-m", "qwen4.cli", "serve", "--port", str(port), "--memory-gb", "60", "--idle-unload", "0.5", "--idle-trim", "2"],
                     stdin=subprocess.PIPE, stdout=logf, stderr=subprocess.STDOUT, env=dict(os.environ, QWEN4_SERVE_LIFELINE="1"), cwd=str(ROOT))
try:
    t0 = time.time()
    while True:
        try:
            if call(port, "GET", "/health", timeout=2)[0] == 200: break
        except OSError: pass
        if p.poll() is not None or time.time() - t0 > 120: raise SystemExit(f"the server did not come up; see {log_path}")
        time.sleep(0.25)

    st, r = ask(port, "Write two sentences about rivers.")
    line(st == 200, "first request", f"{st}, {len(r.get('choices', [{}])[0].get('message', {}).get('content') or '')} chars")
    st, h = call(port, "GET", "/health")
    line(None, "just after", f"active {h['memory']['active'] / 1e9:.1f} GB, cache {h['memory']['cache'] / 1e9:.2f} GB")
    time.sleep(3.5)
    st, h = call(port, "GET", "/health")
    line(h["state"] == "ready" and h["memory"]["cache"] < 1e8, "trimmed after 2 s quiet, model kept",
         f"state {h['state']}, active {h['memory']['active'] / 1e9:.1f} GB, cache {h['memory']['cache'] / 1e9:.2f} GB")

    t1 = time.time(); st, r = ask(port, "Write two sentences about mountains.")
    line(st == 200, "a request after the trim", f"{st} in {time.time() - t1:.1f}s")
    time.sleep(3.5)
    st, h = call(port, "GET", "/health")
    line(h["memory"]["cache"] < 1e8, "trimmed again", f"cache {h['memory']['cache'] / 1e9:.2f} GB")

    call(port, "POST", "/unload")
    h, took = wait_state(port, "unloaded", 30)
    line(took is not None and h["memory"]["active"] < 1e9, "POST /unload", f"unloaded in {took}s, active {h['memory']['active'] / 1e9:.2f} GB")
    time.sleep(0.5)
    line("unloaded as asked" in log_path.read_text(), "log names the asked unload", re.findall(r"qwen4: unloaded[^\n]*", log_path.read_text())[-1:])

    st, r = ask(port, "Say hi.")
    line(st == 200, "reload on request", st)
    h, took = wait_state(port, "unloaded", 60)
    line(took is not None and took >= 25, "dropped on its own after 0.5 min", f"after {took and round(took, 1)}s")
    time.sleep(0.5)
    line("unloaded after 0.5 min idle" in log_path.read_text(), "log names the idle unload", re.findall(r"qwen4: unloaded[^\n]*", log_path.read_text())[-1:])
    line(None, "trim lines", re.findall(r"idle \d+s: returned[^\n]*", log_path.read_text()))
finally:
    p.terminate()
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill()
print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed", f"(log {log_path})")
sys.exit(1 if FAILED else 0)
