"""Run a TensorRT engine from NumPy arrays. Needs only the packages that come with JetPack."""

import ctypes
from pathlib import Path

import numpy as np
import tensorrt as trt

from jetson.networks import Networks

TO_GPU, FROM_GPU = 1, 2
cuda = ctypes.CDLL("libcudart.so")
cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cuda.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
logger = trt.Logger(trt.Logger.ERROR)


def check(error: int) -> None:
    if error:
        raise RuntimeError(f"CUDA error {error}")


class Engine:
    """Calling it copies the inputs to the GPU, runs the network and copies the output back."""

    def __init__(self, path: Path):
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
        self.context, self.stream = self.engine.create_execution_context(), ctypes.c_void_p()
        check(cuda.cudaStreamCreate(ctypes.byref(self.stream)))
        self.inputs, self.output = {}, None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host, pointer = np.empty(tuple(self.engine.get_tensor_shape(name)), dtype), ctypes.c_void_p()
            check(cuda.cudaMalloc(ctypes.byref(pointer), host.nbytes))
            self.context.set_tensor_address(name, pointer.value)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = host, pointer
            else:
                self.output = host, pointer

    def __call__(self, **inputs: np.ndarray) -> np.ndarray:
        for name, value in inputs.items():
            host, pointer = self.inputs[name]
            if host.shape != value.shape:
                raise ValueError(f"{name} has shape {value.shape} instead of {host.shape}")
            host[...] = value
            check(cuda.cudaMemcpy(pointer, host.ctypes.data, host.nbytes, TO_GPU))
        if not self.context.execute_async_v3(self.stream.value or 0):
            raise RuntimeError("TensorRT could not run the network")
        check(cuda.cudaStreamSynchronize(self.stream))
        host, pointer = self.output
        check(cuda.cudaMemcpy(host.ctypes.data, pointer, host.nbytes, FROM_GPU))
        return host.copy()


def load_engines(folder: Path, precision: str) -> Networks:
    return Networks(folder, lambda path: Engine(path.with_suffix(f".{precision}.engine")))
