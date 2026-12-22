"""The GPU tests once more through the CUDA driver interface. Without an NVIDIA chip, a stand-in
runs the translated kernels on the processor (fake_cuda.cpp)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import bourbon as bb

HERE = Path(__file__).parent


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("c++"), reason="needs a C++ compiler")
def test_cuda_with_a_stand_in(tmp_path):
    try:
        from bourbon._lib import gpu_engine
        gpu_engine()
    except bb.Error as e:
        pytest.skip(str(e))
    fake = str(tmp_path / "fake.so")
    subprocess.run(["c++", "-std=c++17", "-O1", "-shared", "-fPIC", "-pthread", "-o", fake,
                    str(HERE / "fake_cuda.cpp"), "-ldl"], check=True)
    env = {**os.environ, "BOURBON_GPU_DRIVER": "cuda", "BOURBON_CUDA": fake, "BOURBON_NVRTC": fake,
           "FAKE_CUDA_DIR": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", str(HERE / "test_gpu.py")],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "skipped" not in r.stdout, r.stdout[-4000:] + r.stderr[-1000:]
