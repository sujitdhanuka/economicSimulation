"""Start the web app:  python -m model4.web"""
import argparse
import socket
import sys

from .app import app


def main():
    parser = argparse.ArgumentParser(prog="python -m model4.web", description=__doc__)
    parser.add_argument("--port", type=int, default=5004)
    a = parser.parse_args()
    with socket.socket() as test:
        if test.connect_ex(("127.0.0.1", a.port)) == 0:
            sys.exit(f"Port {a.port} is already in use, perhaps by this app in another window. Stop that one, or add --port {a.port + 1}")
    print(f"Open http://127.0.0.1:{a.port} in your browser. Press Ctrl+C here to stop.")
    app.run("127.0.0.1", a.port, threaded=True)  # only reachable from this computer


if __name__ == "__main__":
    main()
