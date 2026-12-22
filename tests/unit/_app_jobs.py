"""Tiny jobs for the JobRunner tests (imported by name in the worker process)."""

import time


def quick(params, progress):
    progress(0.5, "half")
    return {"echo": params["x"] * 2}


def slow(params, progress):
    for k in range(600):
        progress(k / 600, "sleeping")
        time.sleep(0.1)
    return None


def broken(params, progress):
    raise ValueError("deliberate failure")
