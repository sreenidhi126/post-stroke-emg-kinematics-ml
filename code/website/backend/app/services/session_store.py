"""In-memory store for uploads and analyses. Suitable for a single-machine
demo; data is lost on server restart and nothing is written to disk."""

import threading
import time
import uuid

from app import config

_lock = threading.Lock()
_store = {}


def _purge():
    cutoff = time.time() - config.SESSION_TTL_MINUTES * 60
    for k in [k for k, v in _store.items() if v["created"] < cutoff]:
        del _store[k]


def put(data, report):
    with _lock:
        _purge()
        uid = uuid.uuid4().hex[:12]
        _store[uid] = {"created": time.time(), "data": data, "report": report, "analyses": {}}
        return uid


def get(uid):
    with _lock:
        return _store.get(uid)


def delete(uid):
    with _lock:
        return _store.pop(uid, None) is not None
