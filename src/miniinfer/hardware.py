"""Execution capabilities and reproducibility metadata."""
import importlib.metadata
import platform

import torch

from . import __version__


def hardware_info():
    devices = []
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        devices.append(dict(index=i, name=prop.name, capability=[prop.major, prop.minor],
                            memory_bytes=prop.total_memory))
    packages = {"miniinfer": __version__}
    for name in ("torch", "transformers", "tokenizers", "safetensors", "triton", "fastapi"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return dict(python=platform.python_version(), platform=platform.platform(), packages=packages,
                torch_cuda=torch.version.cuda, cuda_devices=devices)
