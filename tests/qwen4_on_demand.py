"""`qwen4 serve` on demand and with guests, end to end over HTTP. One line per check.

It runs the server as a child process (about 40 GB while the model is
loaded), which exits with this script even if the script is killed.

Checks, against `--idle-unload 0.1 --cache-dir-on-unload --cache-dir-min-tokens 512 --guest-port --guest-parallel 1 --guest-cache-gb 1`:
  * at start the server is up without the model: /health 200 "unloaded", under 1 GB of MLX memory
  * the first request loads it and is answered
  * guests: a guest sending the host's prompt gets none of the host's session, then its own; five
    more guest prompts keep the guests' shelf within 1 GB, and the host's session is still in memory
  * at most one guest in flight, and a host request sent after three guests' finishes first
  * after 6 s idle: "unloaded", under 1 GB again, and the host's conversation written to the cache dir
  * a follow-up after that loads the model again and takes the conversation from disk; a guest's
    prompt is never written
  * requests sent just before and just after the idle time runs out are all answered
  * SIGTERM while unloaded ends the server
  * SIGTERM with the model loaded writes the kept sessions to the cache dir before the server exits
And without --idle-unload: a request sent while the model is still loading waits and is answered.

    python tests/qwen4_on_demand.py [--keep-log]
"""
import http.client, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="qwen4-ondemand-"))
IDLE_S = 6.0  # --idle-unload 0.1
FAILED = []


def line(ok, name, detail):
    if ok is False: FAILED.append(name)
    print(f"{'INFO' if ok is None else 'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


class Srv:
    def __init__(self, *extra, wait=True):
        self.port, self.guest = free_port(), None  # guest: the --guest-port, set by the caller
        self.log_path = TMP / f"server-{self.port}.log"
        self.log = open(self.log_path, "w")
        env = dict(os.environ, QWEN4_SERVE_LIFELINE="1")
        self.p = subprocess.Popen([sys.executable, "-P", "-m", "qwen4.cli", "serve", "--port", str(self.port), "--memory-gb", "60", *extra],
                                  stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        t0 = time.time()
        while wait:
            if self.p.poll() is not None: raise SystemExit(f"the server exited with {self.p.returncode} while starting; see {self.log_path}")
            try:
                if self.health(timeout=2)[0] == 200: break
            except OSError: pass
            if time.time() - t0 > 180: self.stop(); raise SystemExit("the server did not come up in 180 s")
            time.sleep(0.25)

    def health(self, timeout=10):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("GET", "/health"); r = c.getresponse(); return r.status, json.loads(r.read())
        finally: c.close()

    def wait_state(self, state, limit=60):
        t0 = time.time()
        while time.time() - t0 < limit:
            h = self.health()[1]
            if h.get("state") == state: return h
            time.sleep(0.25)
        return self.health()[1]

    def ask(self, body, guest=False):
        """(status, cached prompt tokens, prompt tokens, cache source)."""
        c = http.client.HTTPConnection("127.0.0.1", self.guest if guest else self.port, timeout=600)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse(); d = json.loads(r.read() or b"null")
        finally: c.close()
        if r.status != 200: return r.status, 0, 0, None
        return 200, d["usage"]["prompt_tokens_details"]["cached_tokens"], d["usage"]["prompt_tokens"], d["timings"]["cache"]

    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(15)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        try: self.p.stdin.close()
        except OSError: pass
        self.log.close()
        return self.p.returncode


def facts(topic, n=120):
    return " ".join(f"Fact {i}: the {i}th {topic} of Velmora is numbered {i * 7 % 97}." for i in range(1, n))


def prompt(topic, tokens=8):
    return {"max_tokens": tokens, "reasoning_effort": "none", "temperature": 0,
            "messages": [{"role": "system", "content": facts(topic)}, {"role": "user", "content": f"Which number is {topic} 5?"}]}


def follow_up(body):
    return {**body, "messages": body["messages"] + [{"role": "assistant", "content": "35."}, {"role": "user", "content": "And number 6?"}]}


def mb(h): return h["memory"]["active"] / 1e6


def main():
    guest_port = free_port()
    srv = Srv("--idle-unload", str(IDLE_S / 60), "--cache-dir", str(TMP / "cache"), "--cache-dir-on-unload", "--cache-dir-min-tokens", "512",
              "--guest-port", str(guest_port), "--guest-parallel", "1", "--guest-cache-gb", "1")
    srv.guest = guest_port
    try:
        status, h = srv.health()
        line(status == 200 and h["state"] == "unloaded" and mb(h) < 1000, "up without the model", f"/health {status} {h['state']!r}, {mb(h):.1f} MB of MLX memory")

        a = prompt("lantern")
        t0 = time.time(); r = srv.ask(a)
        h = srv.health()[1]
        line(r[0] == 200 and h["state"] == "ready", "the first request loads it", f"status {r[0]} after {time.time() - t0:.1f}s, then {h['state']!r}")

        # --- guests ------------------------------------------------------------------------------------
        g1, g2 = srv.ask(a, guest=True), srv.ask(a, guest=True)
        line(g1[0] == 200 and g1[1] == 0, "a guest gets none of the host's session", f"{g1[1]} of {g1[2]} prompt tokens cached")
        line(g2[1] >= 0.9 * g2[2] and g2[3] == "prompt", "a guest gets its own", f"{g2[1]} of {g2[2]} cached, from {g2[3]}")
        for topic in ("bell", "mast", "gate", "bridge", "well"):
            srv.ask(prompt(topic), guest=True)
        h = srv.health()[1]
        r = srv.ask(a)
        line(h["guests"]["kept_bytes"] <= 1 << 30 and r[1] >= 0.9 * r[2] and r[3] == "prompt", "the host's session outlives the guests'",
             f"guests keep {h['guests']['kept']} sessions, {h['guests']['kept_bytes'] / 1e9:.2f} GB; the host's prompt again: {r[1]} of {r[2]} cached, from {r[3]}")

        done, peak, stop = {}, [0], threading.Event()

        def run(name, body, guest):
            srv.ask(body, guest=guest); done[name] = time.time()

        def watch():
            while not stop.is_set():
                h = srv.health()[1]
                if h.get("state") == "ready": peak[0] = max(peak[0], h["guests"]["in_flight"])
                time.sleep(0.05)

        count = {"max_tokens": 120, "reasoning_effort": "none", "temperature": 0, "messages": [{"role": "user", "content": "Count from 1 to 200."}]}
        threading.Thread(target=watch, daemon=True).start()
        ts = []
        for i in range(3):
            ts.append(threading.Thread(target=run, args=(f"guest{i}", count, True))); ts[-1].start(); time.sleep(0.2)
        time.sleep(0.5)
        ts.append(threading.Thread(target=run, args=("host", {**count, "max_tokens": 40}, False))); ts[-1].start()
        for t in ts: t.join()
        stop.set()
        order = sorted(done, key=done.get)
        line(peak[0] == 1 and order.index("host") < order.index("guest2"), "guest cap, host first", f"most guests in flight {peak[0]}; finished: {order}")

        # --- idle unload and the cache dir -------------------------------------------------------------
        secret = prompt("orchard")
        srv.ask(secret, guest=True)
        h = srv.wait_state("unloaded", limit=IDLE_S + 60)
        log = srv.log_path.read_text()
        wrote = re.findall(r"wrote (\d+) kept sessions", log)
        files = len(list((TMP / "cache").glob("*.qwen4")))
        line(h["state"] == "unloaded" and mb(h) < 1000 and wrote and int(wrote[-1]) >= 1, "unloaded when idle",
             f"{h['state']!r}, {mb(h):.1f} MB of MLX memory; wrote {wrote[-1] if wrote else 0} kept sessions, {files} files in the cache dir")

        t0 = time.time(); b = srv.ask(follow_up(a))
        line(b[0] == 200 and b[3] == "disk" and b[1] >= 0.9 * b[2], "a follow-up after the unload comes from disk",
             f"answered in {time.time() - t0:.1f}s, {b[1]} of {b[2]} prompt tokens from {b[3]}")
        s = srv.ask(secret)
        line(s[3] != "disk", "a guest's prompt is never written", f"the guest's prompt sent by the host: {s[1]} cached, from {s[3]}")

        # --- requests at the edge of an unload -----------------------------------------------------------
        statuses = []
        for offset in (-0.5, -0.1, 0.1, 0.5):
            srv.ask(prompt("lantern", 4))
            time.sleep(IDLE_S + offset)
            statuses.append(srv.ask(prompt("lantern", 4))[0])
        line(statuses == [200] * 4, "requests at the edge of an unload", f"sent {IDLE_S}s -0.5/-0.1/+0.1/+0.5 s after the last answer: {statuses}")

        h = srv.wait_state("unloaded", limit=IDLE_S + 60)
        t0 = time.time(); code = srv.stop()
        line(h["state"] == "unloaded" and code == 0, "SIGTERM while unloaded", f"exit code {code} after {time.time() - t0:.1f}s")
    finally:
        srv.stop()

    # --- SIGTERM with the model loaded: the kept sessions are written before the server exits ----------------
    held = Srv("--idle-unload", "30", "--cache-dir", str(TMP / "cache2"), "--cache-dir-on-unload", "--cache-dir-min-tokens", "512")
    try:
        r = held.ask(prompt("harbour", 4))
        h = held.health()[1]
    finally:
        t0 = time.time(); code = held.stop()
    wrote = re.findall(r"wrote (\d+) kept sessions", held.log_path.read_text())
    files = len(list((TMP / "cache2").glob("*.qwen4")))
    line(r[0] == 200 and h.get("state") == "ready" and code == 0 and bool(wrote) and int(wrote[-1]) >= 1 and files >= 1,
         "SIGTERM while loaded writes the kept sessions",
         f"{h.get('state')!r} when stopped, exit code {code} after {time.time() - t0:.1f}s; wrote {wrote[-1] if wrote else 0} kept sessions, {files} files in the cache dir")

    # --- without --idle-unload, a request during the load waits ------------------------------------------
    eager = Srv(wait=False)
    try:
        t0 = time.time()
        while True:
            try:
                status, h = eager.health(timeout=2)
                break
            except OSError:
                if time.time() - t0 > 60: raise SystemExit("no listener in 60 s")
                time.sleep(0.1)
        r = eager.ask(prompt("lantern", 4))
        line(status == 503 and r[0] == 200, "a request during the load waits", f"/health {status} {h.get('state')!r} when sent; the request: {r[0]} after {time.time() - t0:.1f}s")
    finally:
        code = eager.stop()
        line(code == 0, "server stopped", f"exit code {code}")


try:
    main()
finally:
    if "--keep-log" not in sys.argv: shutil.rmtree(TMP, ignore_errors=True)
    else: print(f"logs in {TMP}")
print("FAILED: " + ", ".join(FAILED) if FAILED else "all checks passed")
sys.exit(1 if FAILED else 0)
