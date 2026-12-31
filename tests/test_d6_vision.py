"""D6 sidecar retirement: real socketserver handoff, simulated GPU barrier."""
from pathlib import Path
import socket
import socketserver
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vendor/wave5/vision-runtime'))
from vision_drain import ObservedConnections


class Server(ObservedConnections, socketserver.ThreadingMixIn, socketserver.TCPServer):
    pass


class Fixture(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.recv(1)


class VisionObserver(unittest.TestCase):
    def test_lost_client_is_busy_until_retired(self):
        pending = threading.Event()
        release = threading.Event()
        count = 0

        def sync():
            nonlocal count
            count += 1
            if count > 1:
                pending.set()
                if not release.wait(5):
                    raise TimeoutError('fixture barrier')

        with Server(('127.0.0.1', 0), Fixture) as srv:
            srv.observe_connections(sync)
            self.assertTrue(srv.vision_observation().endswith('generation=1 connections=0'))
            srv.timeout = 1
            try:
                with socket.create_connection(srv.server_address, timeout=2):
                    srv.handle_request()
                    self.assertTrue(srv.vision_observation().endswith('generation=2 connections=1'))
                self.assertTrue(pending.wait(2))
                self.assertTrue(srv.vision_observation().endswith('generation=2 connections=1'))
            finally:
                release.set()
        self.assertTrue(srv.vision_observation().endswith('generation=3 connections=0'))
        self.assertEqual(count, 2)
        with self.assertRaises(RuntimeError):
            srv.observe_connections(sync)

    def test_barrier_fault_poisons(self):
        def fail():
            raise RuntimeError('fixture error')

        with Server(('127.0.0.1', 0), Fixture) as srv:
            srv.observe_connections(lambda: None)
            with socket.create_connection(srv.server_address, timeout=2):
                sock, _ = srv.get_request()
                srv._drain_sync = fail
                with self.assertRaises(RuntimeError):
                    srv.shutdown_request(sock)
            self.assertTrue(srv.vision_observation().endswith('generation=0 connections=1'))
            srv._advance()
            self.assertTrue(srv.vision_observation().endswith('generation=0 connections=1'))


if __name__ == '__main__':
    unittest.main()
