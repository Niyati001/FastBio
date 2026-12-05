"""FastBio as a desktop app: the same screen in its own native window, no browser.
Run: pip install pywebview && python app.py   (macOS uses the system WebKit, Windows uses WebView2)
Without pywebview it opens in the default browser instead."""
import socket, sys, threading, time

import uvicorn

try:
    import webview
except ImportError:
    webview = None

from server import app


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server():
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    t0 = time.time()
    while not srv.started:
        if time.time() - t0 > 15:
            sys.exit("FastBio server did not start")
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"


if __name__ == "__main__":
    url = start_server()
    if webview is None:
        import webbrowser
        print("pywebview is not installed, opening", url, "in the browser. Ctrl+C to quit.")
        webbrowser.open(url)
        while True:
            time.sleep(3600)
    webview.create_window("FastBio", url, width=1440, height=928, min_size=(1280, 888), background_color="#FAF7F1")
    webview.start()
