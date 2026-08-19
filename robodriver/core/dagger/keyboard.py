from __future__ import annotations

import os
import select
import sys
import termios
import threading
import tty


class Keyboard:
    def __init__(self, callback):
        self.callback = callback
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="dagger-keyboard", daemon=True)

    def start(self):
        if not sys.stdin.isatty():
            raise RuntimeError("DAgger keyboard requires a local TTY")
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)

    def _run(self):
        fd, previous = sys.stdin.fileno(), termios.tcgetattr(sys.stdin)
        try:
            tty.setcbreak(fd)
            while not self.stop.is_set():
                if select.select([fd], [], [], 0.1)[0]:
                    data = os.read(fd, 1)
                    if data in (b" ", b"\r", b"\n", b"\x7f", b"\x08", b"\x1b"):
                        self.callback(data)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, previous)
