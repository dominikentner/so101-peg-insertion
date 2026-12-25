"""A policy that runs on the Jetson while the simulation runs here."""

import json
import socket
import struct
import time
from collections import deque
from pathlib import Path

import numpy as np

CAMERAS = ("front", "wrist")
MODELS = Path("outputs/jetson/models")


class JetsonPolicy:
    """`source` is MODEL:PRECISION:DELAY or, for diffusion, MODEL:PRECISION:DELAY:ROUNDS.

    The arm keeps moving while the Jetson computes. The images are taken DELAY control steps before
    the new actions are needed, and the actions meant for those steps are skipped. The delay is
    counted in simulated time, so a slow network makes a test longer but does not change its result.
    """

    def __init__(self, source: str, port: int = 5600):
        model, precision, delay, *rounds = source.split(":")
        self.name = f"jetson_{model}_{precision}_delay_{delay}" + "".join(f"_rounds_{r}" for r in rounds)
        self.delay, self.port, self.socket = int(delay), port, None
        if not (MODELS / model).is_dir():
            raise FileNotFoundError(f"{MODELS / model} does not exist; convert the policy with jetson/export.py")
        sampler = MODELS / model / "sampler.npz"  # only a diffusion policy has one
        self.n = int(np.load(sampler)["start"]) + 1 if sampler.exists() else 1  # observations per decision
        self.request = {"model": model, "precision": precision, "n": self.n}
        if sampler.exists():  # some more actions, so that it still decides as often as without a delay
            self.request["steps"] = int(np.load(sampler)["n_action_steps"]) + self.delay
        if rounds:
            self.request["rounds"] = int(rounds[0])
        self.decision_times = []  # computing time on the Jetson, without the network
        self.decide(np.zeros((2, self.n, 240, 320, 3), np.uint8), np.zeros((self.n, 6)))  # loads the engines
        self.decision_times.clear()

    def reset(self) -> None:
        self.queue, self.history, self.started = deque(), deque(maxlen=self.n), False

    def act(self, observation) -> np.ndarray:
        if len(self.queue) < self.delay + self.n:  # only the last observations before a decision count
            self.history.append((*(observation.image(camera) for camera in CAMERAS), observation.state))
        if len(self.queue) == (self.delay if self.started else 0):
            past = [self.history[0]] * (self.n - len(self.history)) + list(self.history)
            images = np.stack([[moment[camera] for moment in past] for camera in (0, 1)])
            actions = self.decide(images, np.stack([moment[2] for moment in past]))
            if self.started:
                self.queue.extend(actions[self.delay :])
            else:  # the arm waits for its first decision
                self.queue.extend([observation.state] * self.delay + list(actions))
                self.started = True
        return self.queue.popleft()

    def decide(self, images: np.ndarray, state: np.ndarray) -> np.ndarray:
        request = {**self.request, "seed": len(self.decision_times), "state": state.ravel().tolist()}
        header = json.dumps(request).encode()
        seconds, actions = self._exchange(struct.pack("<I", len(header)) + header + images.tobytes())
        self.decision_times.append(seconds)
        return actions.astype(np.float64)

    def _exchange(self, message: bytes) -> tuple[float, np.ndarray]:
        """Ask again after a lost connection. The simulation waits, so this does not change a result."""
        for _ in range(100):
            try:
                if self.socket is None:
                    self.socket = socket.create_connection(("127.0.0.1", self.port), timeout=20)
                    self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.file = self.socket.makefile("rb")
                self.socket.sendall(message)
                seconds, steps = struct.unpack("<dI", self.file.read(12))
                return seconds, np.frombuffer(self.file.read(steps * 24), np.float32).reshape(steps, 6)
            except (OSError, struct.error, ValueError) as error:
                print(f"No answer from the Jetson ({error}), trying again", flush=True)
                if self.socket is not None:
                    self.socket.close()
                self.socket = None
                time.sleep(3)
        raise ConnectionError("The Jetson does not answer. Is the server running and the tunnel open?")
