"""Check the training and app dependencies and report the available device."""
from __future__ import annotations

import platform
import sys

import streamlit
import torch
import ultralytics


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({platform.python_implementation()})")
    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Streamlit: {streamlit.__version__}")
    print(f"CUDA build: {torch.version.cuda or 'CPU-only'}")

    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        print(f"Device: CUDA — {device.name} ({device.total_memory // (1024 ** 2)} MiB)")
    else:
        print("Device: CPU (CUDA unavailable to PyTorch)")


if __name__ == "__main__":
    main()
