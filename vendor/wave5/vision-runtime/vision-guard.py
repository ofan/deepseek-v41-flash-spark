#!/usr/bin/env python3
"""Run the pinned vision encoder with fail-closed CUDA stage-boundary checks.

Usage: python3 /vision-guard.py --sha256 SHA256 -- [encoder arguments]
Mount this file read-only in the encoder container in place of vision-stage.py;
pass the SHA-256 of /opt/pico/vision-tools/vision_encoder.py. Exactly one CUDA
GPU must be visible. Checks are snapshots, NOT a reservation or continuous
monitor: an operation can cross the floor or OOM between boundaries. Keep the
external host-memory/OOM checks and admission isolation; this is not a retry
or deployment authorization. A guard failure exits the whole process (70).
"""
import argparse
import ast
import faulthandler
import hashlib
import json
import os
import pathlib
import sys
import threading
import time

ENCODER = pathlib.Path('/opt/pico/vision-tools/vision_encoder.py')
FLOOR = 4 * 1024**3
PHASES = frozenset(('load', 'handle', 'encode', '_encode', 'encode_for_peer'))


def bind_and_activate_lines(source):
    """Require the expected encoder functions and a unique server bind site."""
    tree = ast.parse(source)
    funcs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if not PHASES <= funcs:
        raise ValueError('encoder stage functions do not match guard')
    sites = {}
    for method in ('server_bind', 'server_activate'):
        matches = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and n.func.attr == method
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == 'srv']
        if len(matches) != 1:
            raise ValueError('encoder site does not match guard: ' + method)
        sites[method] = matches[0]
    if not sites['server_bind'] < sites['server_activate']:
        raise ValueError('encoder activates before bind')
    return sites


class Guard:
    def __init__(self, torch, filename, bind, activate, fatal=None):
        self.torch, self.filename, self.bind = torch, filename, bind
        self.activate = activate
        self.fatal = fatal or os._exit
        self.lock = threading.Lock()

    def check(self, phase):
        # Failures must escape the server's broad Exception handler and terminate
        # all request threads; never continue serving after an unknown reading.
        with self.lock:
            try:
                free, total = self.torch.cuda.mem_get_info(0)
                if not isinstance(free, int) or not isinstance(total, int) or not 0 <= free <= total or total <= 0:
                    raise ValueError('invalid CUDA memory reading')
                ok = free >= FLOOR
                record = dict(phase=phase, free_bytes=free, total_bytes=total, floor_bytes=FLOOR, ok=ok)
            except Exception as exc:
                ok = False
                record = dict(phase=phase, floor_bytes=FLOOR, ok=False, error=type(exc).__name__)
            try:
                print('vision-guard ' + json.dumps(record, sort_keys=True), file=sys.stderr, flush=True)
            except Exception:
                ok = False
            if not ok:
                self.fatal(70)
                raise SystemExit(70)  # also fail closed if an injected fatal returns

    def trace(self, frame, event, arg):
        if frame.f_code.co_filename != self.filename:
            return None
        name = frame.f_code.co_name
        if event == 'call':
            if name in PHASES:
                frame.f_trace_lines = False
                self.check(name + ':enter')
                return self.trace
            if name == '<module>':
                return self.trace
            return None
        if event == 'return' and name in PHASES:
            self.check(name + ':exit')
        elif event == 'line' and name == '<module>' and frame.f_lineno == self.bind:
            self.check('server:before-bind')
        elif event == 'line' and name == '<module>' and frame.f_lineno == self.activate:
            if os.environ.get('VISION_PRELOAD') != '1' or frame.f_globals.get('_model') is None:
                self.fatal(70)
                raise SystemExit(70)
            self.check('server:before-activate')
        return self.trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sha256', required=True, help='expected SHA-256 of the encoder bytes')
    parser.add_argument('encoder_args', nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    expected = opts.sha256.lower()
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        parser.error('--sha256 must be 64 hexadecimal characters')
    source = ENCODER.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != expected:
        raise SystemExit('vision-guard: encoder SHA-256 mismatch')
    sites = bind_and_activate_lines(source)
    faulthandler.enable()
    faulthandler.dump_traceback_later(30, repeat=True)
    print('vision-guard importing torch', file=sys.stderr, flush=True)
    import torch
    if torch.cuda.device_count() != 1:
        raise SystemExit('vision-guard: exactly one CUDA device must be visible')
    torch.cuda.set_device(0)
    guard = Guard(torch, str(ENCODER), sites['server_bind'], sites['server_activate'])
    guard.check('startup')
    print('vision-guard encoder_sha256=' + digest, file=sys.stderr, flush=True)
    args = opts.encoder_args
    if args and args[0] == '--':
        args = args[1:]
    sys.argv = [str(ENCODER), *args]
    sys.path.insert(0, str(ENCODER.parent))
    threading.settrace(guard.trace)
    sys.settrace(guard.trace)
    exec(compile(source, str(ENCODER), 'exec'), {'__name__': '__main__', '__file__': str(ENCODER)})


if __name__ == '__main__':
    main()
