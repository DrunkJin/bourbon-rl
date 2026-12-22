"""Builds the native library with cargo and puts it inside the wheel.

With BOURBON_GPU=1 in the environment, the library for device="gpu" goes in as well.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).resolve().parents[1]
PARTS = ["core", "gpu"] if os.environ.get("BOURBON_GPU") == "1" else ["core"]
NAME = {"darwin": "libbourbon_{}.dylib", "win32": "bourbon_{}.dll"}.get(sys.platform, "libbourbon_{}.so")


class Build(build_py):
    def run(self):
        super().run()
        for part in PARTS:
            subprocess.check_call(["cargo", "build", "--release", "-p", f"bourbon-{part}"], cwd=ROOT)
        target = Path(self.build_lib) / "bourbon"
        target.mkdir(parents=True, exist_ok=True)
        for part in ("core", "gpu"):  # An earlier build may have left other parts here.
            (target / NAME.format(part)).unlink(missing_ok=True)
        shutil.copytree(ROOT / "examples", target / "examples", dirs_exist_ok=True,
                        ignore=lambda _, names: [n for n in names if not n.endswith(".py")])
        for part in PARTS:
            name = NAME.format(part)
            shutil.copy2(ROOT / "target" / "release" / name, target / name)


class Wheel(bdist_wheel):
    """One wheel per platform, for every Python 3 version: there is no extension module."""

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class Native(Distribution):
    def has_ext_modules(self):
        return True  # Installs into the platform folder, as wheels with a library must.


setup(distclass=Native, cmdclass={"build_py": Build, "bdist_wheel": Wheel})
