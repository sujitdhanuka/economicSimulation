"""Start the web page:  python -m model5.web"""
import argparse
import signal
import socket
import sys

from .app import app


def main():
    parser = argparse.ArgumentParser(prog="python -m model5.web", description=__doc__)
    parser.add_argument("--port", type=int, default=5005)
    a = parser.parse_args()
    with socket.socket() as test:
        if test.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"Port {a.port} is already in use, perhaps by this page in another window. Stop that one, or add --port {a.port + 1}")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so that the worker processes stop too
    print(f"Open http://127.0.0.1:{a.port} in your browser. Press Ctrl+C here to stop.")
    app.run("127.0.0.1", a.port, threaded=True)  # only reachable from this computer


if __name__ == "__main__":
    main()
