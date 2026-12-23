"""Optional Core AI CLIP vision encoder, isolated from Keystone's main process."""

from __future__ import annotations

import asyncio
import os
import platform
import socket
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

COREAI_PROVIDER = "CoreAI"
CLIP_DIM = 768
CLIP_IMAGE_SIZE = 224
CLIP_MAX_BATCH = 16
_IMAGE_SHAPE = (3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)
_IMAGE_BYTES = 3 * CLIP_IMAGE_SIZE**2 * 4
_STARTUP_TIMEOUT = 120
_PREDICT_TIMEOUT = 20


def _receive(sock: socket.socket, size: int) -> bytearray:
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        count = sock.recv_into(remaining)
        if not count:
            raise EOFError("Core AI worker closed its connection")
        remaining = remaining[count:]
    return data


class CoreAIVisionSession:
    """Adapt the Core AI encoder to CLIP's existing session interface."""

    def __init__(self, model: Path, python: str = "") -> None:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("Core AI requires an Apple Silicon Mac")
        if int(platform.mac_ver()[0].split(".")[0] or 0) < 27:
            raise RuntimeError("Core AI requires macOS 27 or later")
        if not model.is_dir():
            raise FileNotFoundError(f"Core AI model package not found: {model}")

        # A native runtime abort or stalled inference should only lose the vision worker.
        self._lock = threading.Lock()
        self._socket, child = socket.socketpair()
        # coreai-core 1.0.0 can misidentify its wheel as a development install.
        # Use the OS framework so the worker can access hardware delegates.
        env = {**os.environ, "USE_OS_COREAI": "1"}
        env.pop("USE_LOCAL_COREAI", None)
        try:
            with child:
                self._process = subprocess.Popen(
                    [python or sys.executable, str(Path(__file__).resolve()), str(model), str(child.fileno())],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                    env=env,
                )
        except BaseException:
            self._socket.close()
            raise
        try:
            self._socket.settimeout(_STARTUP_TIMEOUT)
            _receive(self._socket, 1)  # Ready after the asset has loaded.
            self.run(None, {"pixel_values": np.zeros((1, *_IMAGE_SHAPE), dtype=np.float32)})
            self._socket.settimeout(_PREDICT_TIMEOUT)
        except BaseException:
            self.close()
            raise

    def run(self, _outputs: list[str] | None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        pixels = np.ascontiguousarray(inputs["pixel_values"], dtype=np.float32)
        results = []
        with self._lock:
            try:
                for start in range(0, len(pixels), CLIP_MAX_BATCH):
                    batch = pixels[start : start + CLIP_MAX_BATCH]
                    self._socket.sendall(bytes([len(batch)]))
                    self._socket.sendall(batch)
                    output = _receive(self._socket, len(batch) * CLIP_DIM * 4)
                    results.append(np.frombuffer(output, dtype=np.float32).reshape(len(batch), CLIP_DIM))
            except (OSError, EOFError):
                self._close()
                raise
        return [results[0] if len(results) == 1 else np.concatenate(results)]

    def close(self) -> None:
        with self._lock:
            self._close()

    def _close(self) -> None:
        self._socket.close()
        try:
            self._process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


async def _serve(model_path: Path, sock: socket.socket) -> None:
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

    if not SpecializationOptions.is_supported():
        raise RuntimeError("Core AI hardware delegates are unavailable")
    options = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    model = await AIModel.load(model_path, options)
    predict = model.load_function("main")
    sock.sendall(b"\x01")
    # Messages carry a one-byte batch size and contiguous float32 tensors. Socket EOF
    # ends the worker when Keystone shuts down or exits unexpectedly.
    while header := sock.recv(1):
        count = header[0]
        if not 1 <= count <= CLIP_MAX_BATCH:
            raise ValueError(f"Invalid Core AI batch size: {count}")
        pixels = np.frombuffer(_receive(sock, count * _IMAGE_BYTES), dtype=np.float32)
        result = await predict({"pixel_values": NDArray(pixels.reshape(count, *_IMAGE_SHAPE))})
        embeds = np.ascontiguousarray(result["image_embeds"].numpy(), dtype=np.float32)
        if embeds.shape != (count, CLIP_DIM) or not np.isfinite(embeds).all() or not embeds.any(axis=1).all():
            raise ValueError("Core AI CLIP returned invalid image embeddings")
        sock.sendall(embeds)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[2])) as channel:
        asyncio.run(_serve(Path(sys.argv[1]), channel))
