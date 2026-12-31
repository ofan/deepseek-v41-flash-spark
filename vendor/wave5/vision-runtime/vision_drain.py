"""Diagnostic-only connection accounting for the pinned Wave 5 encoder."""
import os
import sys
import threading
import time


class ObservedConnections:
    """Count accepted sockets until server teardown AND device synchronization.

    The frontend can disconnect before the image thread exits. Neither a
    frontend lease nor an empty listen queue proves GPU retirement. Install
    before activation; do not use with an independent idle unloader.
    """

    def observe_connections(self, synchronize):
        if hasattr(self, '_drain_mu'):
            raise RuntimeError('duplicate vision observer')
        self._drain_mu = threading.Lock()
        self._drain_live = set()
        self._drain_generation = 1
        self._drain_sync = synchronize
        self._drain_sync()  # preload must be complete before the first idle sample

    def _advance(self):
        if self._drain_generation:
            self._drain_generation = (self._drain_generation + 1) % (1 << 64)

    def get_request(self):
        request, address = super().get_request()
        with self._drain_mu:
            self._drain_live.add(request)
            self._advance()
        return request, address

    def shutdown_request(self, request):
        try:
            super().shutdown_request(request)
            self._drain_sync()
        except BaseException:
            with self._drain_mu:
                self._drain_generation = 0
            raise
        with self._drain_mu:
            if request not in self._drain_live:
                self._drain_generation = 0
            self._drain_live.discard(request)
            self._advance()

    def vision_observation(self):
        with self._drain_mu:
            return (f'wave5_vision_v1 pid={os.getpid()} mono_ns={time.monotonic_ns()} '
                    f'generation={self._drain_generation} connections={len(self._drain_live)}')

    def report_connections(self):
        while True:
            time.sleep(0.25)
            print(self.vision_observation(), file=sys.stderr, flush=True)
