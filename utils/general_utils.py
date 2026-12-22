import random
import sys
import time
from datetime import datetime
import numpy as np
import torch


class TimestampedOutput:
    def __init__(self, stream, silent):
        self.stream = stream
        self.silent = silent
        self.at_line_start = True

    def write(self, text):
        if self.silent:
            return
        stamp = datetime.now().strftime("%d/%m %H:%M:%S")
        for line in text.splitlines(True):
            body = line.removesuffix("\n")
            self.stream.write(body)
            if body.strip():
                self.at_line_start = False
            if body != line:
                if not self.at_line_start:
                    self.stream.write(f" [{stamp}]\n")
                self.at_line_start = True

    def flush(self):
        self.stream.flush()


def safe_state(silent):
    if isinstance(sys.stdout, TimestampedOutput):
        sys.stdout.silent = silent
        sys.stdout.at_line_start = True
    else:
        sys.stdout = TimestampedOutput(sys.stdout, silent)
    random.seed(0)
    np.random.seed(0)
    torch.cuda.init()
    torch.manual_seed(0)
    torch.cuda.set_device(0)


def minutes_seconds(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def progress_line(desc, n, total, elapsed, width=40):
    rate = n / elapsed if elapsed > 0 else 0.0
    remaining = (total - n) / rate if rate > 0 else 0.0
    filled = width * n // total if total else width
    bar = "\u2588" * filled + " " * (width - filled)
    return (f"\r{desc}: {100 * n // total if total else 100:3d}%|{bar}| "
            f"{n}/{total} [{minutes_seconds(elapsed)}<{minutes_seconds(remaining)}, {rate:.2f}it/s]")


class ProgressBar:
    def __init__(self, total, desc, *, quiet=False):
        self.total, self.desc, self.quiet, self.n = total, desc, quiet, 0
        self.started = time.perf_counter()
        self.write()

    def write(self, end=""):
        if not self.quiet:
            sys.stderr.write(progress_line(self.desc, self.n, self.total, time.perf_counter() - self.started) + end)
            sys.stderr.flush()

    def update(self, n):
        self.n += n
        self.write()

    def close(self):
        self.n = self.total
        self.write("\n")
