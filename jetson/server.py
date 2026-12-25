"""Decide on the Jetson for a simulation on another computer: python3 -m jetson.server

It only listens on the Jetson itself. The other computer connects through an SSH tunnel.
"""

import json
import os
import socket
import socketserver
import struct
import threading
import time
from pathlib import Path

import numpy as np

from jetson.engine import load_engines
from jetson.networks import to_input

PORT = 5600
LATEST = Path("/dev/shm/so101_latest.npz")  # the last decision, for jetson/window.py
gpu, loaded = threading.Lock(), {}


def decide(request: dict, front: np.ndarray, wrist: np.ndarray) -> tuple[np.ndarray, float]:
    state = np.array(request["state"], np.float32).reshape(-1, 6)
    noise = np.random.default_rng(request["seed"]).standard_normal((1, 64, 6)).astype(np.float32)
    key = request["model"], request["precision"]
    with gpu:
        if key not in loaded:
            loaded[key] = load_engines(Path("models") / Path(key[0]).name, key[1])
        start = time.perf_counter()
        actions = loaded[key].decide(
            to_input(front), to_input(wrist), state, noise, request.get("steps"), request.get("rounds")
        )
        return np.ascontiguousarray(actions, np.float32), time.perf_counter() - start


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        while size := self.rfile.read(4):
            request = json.loads(self.rfile.read(struct.unpack("<I", size)[0]))
            shape = (2, request["n"], 240, 320, 3)
            images = np.frombuffer(self.rfile.read(int(np.prod(shape))), np.uint8).reshape(shape)
            actions, seconds = decide(request, *images)
            self.wfile.write(struct.pack("<dI", seconds, len(actions)) + actions.tobytes())
            # After answering, so it takes no time from the robot.
            new = LATEST.with_name(f"so101_{threading.get_ident()}.npz")
            name = f"{request['model']} {request['precision']}"
            np.savez(new, images=images[:, -1], actions=actions, ms=1e3 * seconds, name=name, count=request["seed"])
            os.replace(new, LATEST)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = daemon_threads = True


if __name__ == "__main__":
    with Server(("127.0.0.1", PORT), Handler) as server:
        print(f"Waiting on port {PORT}", flush=True)
        server.serve_forever()
