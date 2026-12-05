"""FastBio desktop front end. Run: python server.py  then open http://localhost:8000

Real parts: SSH link to the GPU server (paramiko), 1 Hz nvidia-smi telemetry, and a
terminal bridged to the browser over a websocket. The run itself is played in the UI.
"""
import asyncio, codecs, json, os, sys, threading, time, webbrowser
from pathlib import Path

import paramiko
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))  # _MEIPASS when packaged as an app
STATIC = ROOT / "static"
DEFAULT_HOST = os.environ.get("FASTBIO_HOST", "100.81.175.9")
DEFAULT_USER = os.environ.get("FASTBIO_USER", "akk")
DEFAULT_PORT = int(os.environ.get("FASTBIO_SSH_PORT", "22"))
SMI = ("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,"
       "temperature.gpu,power.draw --format=csv,noheader,nounits")


def _num(s):
    try:
        return float(s)
    except ValueError:
        return None


class Link:
    """One SSH connection, one polling thread."""

    def __init__(self):
        self.client = None
        self.lock = threading.Lock()
        self.target = None
        self.sample = None
        self.seq = 0
        self.error = None
        self._stop = threading.Event()

    @property
    def connected(self):
        c = self.client
        t = c.get_transport() if c else None
        return bool(t and t.is_active())

    def connect(self, host, port, user, password=None, key_path=None, passphrase=None):
        self.disconnect()
        c = paramiko.SSHClient()
        c.load_system_host_keys()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kw = dict(hostname=host, port=port, username=user, timeout=8, banner_timeout=8, auth_timeout=8)
        if key_path:
            kw.update(key_filename=str(Path(key_path).expanduser()), passphrase=passphrase or None,
                      look_for_keys=False, allow_agent=False)
        elif password:
            kw.update(password=password, look_for_keys=False, allow_agent=False)
        c.connect(**kw)
        c.get_transport().set_keepalive(15)
        with self.lock:
            self.client, self.target, self.error, self.sample = c, f"{user}@{host}", None, None
        self._stop = threading.Event()
        threading.Thread(target=self._poll, args=(c, self._stop), daemon=True).start()

    def disconnect(self):
        self._stop.set()
        with self.lock:
            c, self.client = self.client, None
            self.sample = None
        if c:
            c.close()

    def _poll(self, c, stop):
        while not stop.is_set():
            t0 = time.time()
            try:
                _, out, _ = c.exec_command(SMI, timeout=5)
                line = out.read().decode(errors="replace").strip().splitlines()[0]
                p = [x.strip() for x in line.split(",")]
                if len(p) < 6:
                    raise RuntimeError(line or "nvidia-smi returned nothing")
                self.sample = dict(name=p[0], util=_num(p[1]), mem_used=_num(p[2]), mem_total=_num(p[3]),
                                   temp=_num(p[4]), power=_num(p[5]), t=time.time())
                self.seq += 1
                self.error = None
            except Exception as e:  # keep the link state honest, never fake a sample
                if stop.is_set():
                    return
                self.error = f"{type(e).__name__}: {e}"
                if not (c.get_transport() and c.get_transport().is_active()):
                    self.sample = None
                    return
            stop.wait(max(0.0, 1.0 - (time.time() - t0)))

    def state(self):
        return dict(connected=self.connected, target=self.target if self.connected else None,
                    sample=self.sample if self.connected else None, seq=self.seq, error=self.error,
                    defaults=dict(host=DEFAULT_HOST, user=DEFAULT_USER, port=DEFAULT_PORT))


link = Link()
app = FastAPI(title="FastBio")


class ConnectReq(BaseModel):
    host: str
    user: str
    port: int = 22
    password: str | None = None
    key_path: str | None = None
    passphrase: str | None = None


@app.get("/api/state")
def api_state():
    return link.state()


@app.post("/api/connect")
async def api_connect(r: ConnectReq):
    try:
        await asyncio.to_thread(link.connect, r.host.strip(), r.port, r.user.strip(),
                                r.password, (r.key_path or "").strip() or None, r.passphrase)
    except Exception as e:
        link.error = None
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"}, status_code=400)
    return {"ok": True, **link.state()}


@app.post("/api/disconnect")
def api_disconnect():
    link.disconnect()
    return link.state()


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket):
    await ws.accept()
    last = None
    try:
        while True:
            s = link.state()
            key = (s["connected"], s["seq"], s["error"])
            if key != last:
                await ws.send_json(s)
                last = key
            await asyncio.sleep(0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.websocket("/ws/terminal")
async def ws_terminal(ws: WebSocket):
    await ws.accept()
    if not link.connected:
        await ws.send_text("\r\nNot connected. Connect to the GPU server first.\r\n")
        await ws.close()
        return
    try:
        chan = await asyncio.to_thread(link.client.invoke_shell, "xterm-256color", 120, 30)
    except Exception as e:
        await ws.send_text(f"\r\nCould not open a shell: {e}\r\n")
        await ws.close()
        return
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def reader():
        try:
            while True:
                data = chan.recv(8192)
                if not data:
                    break
                loop.call_soon_threadsafe(q.put_nowait, data)
        except Exception:
            pass
        loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=reader, daemon=True).start()

    async def pump():
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            data = await q.get()
            if data is None:
                await ws.send_text("\r\n[session closed]\r\n")
                await ws.close()
                return
            await ws.send_text(dec.decode(data))

    task = asyncio.create_task(pump())
    try:
        while True:
            m = json.loads(await ws.receive_text())
            if m.get("type") == "input":
                chan.send(m["data"])
            elif m.get("type") == "resize":
                chan.resize_pty(width=max(2, int(m["cols"])), height=max(2, int(m["rows"])))
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass
    finally:
        task.cancel()
        chan.close()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    port = int(os.environ.get("FASTBIO_PORT", "8000"))
    if not os.environ.get("FASTBIO_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    print(f"FastBio  http://localhost:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
