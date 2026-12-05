"""Local stand-in for the GPU server, for testing the SSH path without the real box.
  python tools/fake_sshd.py [port]     user: any   password: demo   (any SSH key is accepted too)
Answers the nvidia-smi query with moving numbers and gives a real local shell (bash / cmd)."""
import math, os, random, socket, subprocess, sys, threading, time
import paramiko

HOST_KEY = paramiko.RSAKey.generate(2048)
T0 = time.time()


def smi_line():
    t = time.time() - T0
    util = max(0, min(100, 46 + 38 * math.sin(t / 5) + random.uniform(-6, 6)))
    mem = 5200 + 2600 * (0.5 + 0.5 * math.sin(t / 11)) + random.uniform(-40, 40)
    return f"NVIDIA RTX A4000, {util:.0f}, {mem:.0f}, 16376, {48 + util * 0.24:.0f}, {34 + util * 1.02:.2f}\n"


class Server(paramiko.ServerInterface):
    def __init__(self):
        self.size = (120, 30)
    def check_auth_password(self, u, p):
        return paramiko.AUTH_SUCCESSFUL if p == "demo" else paramiko.AUTH_FAILED
    def check_auth_publickey(self, u, key): return paramiko.AUTH_SUCCESSFUL  # any key, test only
    def get_allowed_auths(self, u): return "password,publickey"
    def check_channel_request(self, kind, cid):
        return paramiko.OPEN_SUCCEEDED if kind == "session" else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED
    def check_channel_pty_request(self, ch, term, w, h, pw, ph, modes):
        self.size = (w, h); return True
    def check_channel_window_change_request(self, ch, w, h, pw, ph):
        self.size = (w, h)
        fd = getattr(ch, "_pty_fd", None)
        if fd is not None:
            import fcntl, struct, termios
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", h, w, 0, 0))
        return True
    def check_channel_exec_request(self, ch, cmd):
        cmd = cmd.decode()
        def run():
            time.sleep(0.05)  # let the exec reply go out first
            if cmd.startswith("nvidia-smi"):
                ch.sendall(smi_line().encode()); ch.send_exit_status(0)
            else:
                ch.sendall_stderr(b"fake sshd: only nvidia-smi\n"); ch.send_exit_status(127)
            ch.close()
        threading.Thread(target=run, daemon=True).start(); return True
    def check_channel_shell_request(self, ch):
        threading.Thread(target=shell, args=(ch, self), daemon=True).start(); return True


def shell(ch, srv):
    if os.name == "nt":  # line mode is enough for a local test on Windows
        p = subprocess.Popen("cmd.exe", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=lambda: [ch.sendall(c.replace(b"\n", b"\r\n")) for c in iter(lambda: p.stdout.read1(4096), b"")], daemon=True).start()
        while (d := ch.recv(1024)):
            ch.sendall(d.replace(b"\r", b"\r\n")); p.stdin.write(d.replace(b"\r", b"\r\n")); p.stdin.flush()
        p.kill(); return
    import fcntl, pty, select, struct, termios
    bindir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fakebin")
    pid, fd = pty.fork()
    if pid == 0:
        os.environ.update(TERM="xterm-256color", PS1="akk@a4000:\\w$ ", PATH=bindir + ":" + os.environ.get("PATH", ""))
        os.execvp("bash", ["bash", "--norc", "-i"])
    ch._pty_fd = fd
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", srv.size[1], srv.size[0], 0, 0))
    try:
        while True:
            r, _, _ = select.select([fd, ch], [], [], 1)
            if fd in r:
                d = os.read(fd, 4096)
                if not d: break
                ch.sendall(d)
            if ch in r:
                d = ch.recv(4096)
                if not d: break
                os.write(fd, d)
    except OSError:
        pass
    finally:
        try: os.kill(pid, 9)
        except OSError: pass
        ch.close()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 2222
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port)); s.listen(20)
    print(f"fake sshd on 127.0.0.1:{port}  (password: demo)", flush=True)
    while True:
        c, _ = s.accept()
        t = paramiko.Transport(c); t.add_server_key(HOST_KEY)
        try: t.start_server(server=Server())
        except Exception as e: print("handshake failed", e)

if __name__ == "__main__":
    main()
