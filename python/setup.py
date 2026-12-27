"""Builds the native libraries with cargo and puts them inside the wheel.

BOURBON_GPU=0 in the environment leaves out the library for device="gpu", which saves 5 MB.
"""
import json
import os
import platform
import re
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
PARTS = ["core"] if os.environ.get("BOURBON_GPU") == "0" else ["core", "gpu"]
NAME = {"darwin": "libbourbon_{}.dylib", "win32": "bourbon_{}.dll"}.get(sys.platform, "libbourbon_{}.so")
# A second build for x86 processors with AVX2, which bourbon loads where it can run.
V3 = platform.machine().lower() in ("x86_64", "amd64")
PAGE = "https://github.com/DrunkJin/bourbon-rl"


def readme():
    """The README with links that also work outside the repository."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r'src="(?!http)', f'src="{PAGE}/raw/main/', text)
    return re.sub(r"\]\((?!http|#)", f"]({PAGE}/blob/main/", text)


def licenses():
    """License texts of everything compiled into the libraries, each text once."""
    host = re.search(r"host: (\S+)", subprocess.check_output(["rustc", "-vV"], text=True))[1]
    data = json.loads(subprocess.check_output(  # Bytes: always UTF-8.
        ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", host], cwd=ROOT))
    packages = {p["id"]: p for p in data["packages"]}
    needs = {n["id"]: [d["pkg"] for d in n["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
             for n in data["resolve"]["nodes"]}
    todo = [i for i, p in packages.items() if p["name"] in {f"bourbon-{part}" for part in PARTS}]
    seen = set()
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo += needs[i]
    texts = {}
    for p in sorted((packages[i] for i in seen if packages[i]["source"]), key=lambda p: p["name"]):
        name = f"{p['name']} {p['version']} ({p['license']})"
        folder = Path(p["manifest_path"]).parent
        files = [f for f in sorted(folder.iterdir())
                 if f.is_file() and re.match(r"licen[sc]e|copying|notice|unlicense", f.name, re.I)]
        for text in [f.read_text(encoding="utf-8", errors="replace").strip() for f in files] or [""]:
            texts.setdefault(text, []).append(name)
    line = "\n" + "=" * 80 + "\n"
    return line.join("\n".join(names) + "\n\n" + text for text, names in texts.items()) + "\n"


class Build(build_py):
    def run(self):
        super().run()
        for part in PARTS:
            # Named, because CARGO_TARGET_DIR or the settings of the user may lead elsewhere.
            subprocess.check_call(["cargo", "build", "--release", "--locked", "-p", f"bourbon-{part}", "--target-dir", "target"], cwd=ROOT)
        if V3:
            flags = "-C target-cpu=x86-64-v3" + (" -C target-feature=+crt-static" if sys.platform == "win32" else "")
            subprocess.check_call(["cargo", "build", "--release", "--locked", "-p", "bourbon-core",
                                   "--target-dir", "target/v3"], cwd=ROOT, env={**os.environ, "RUSTFLAGS": flags})
        target = Path(self.build_lib) / "bourbon"
        target.mkdir(parents=True, exist_ok=True)
        for part in ("core", "core_v3", "gpu"):  # An earlier build may have left other parts here.
            (target / NAME.format(part)).unlink(missing_ok=True)
        shutil.copytree(ROOT / "examples", target / "examples", dirs_exist_ok=True,
                        ignore=lambda _, names: [n for n in names if not n.endswith(".py")])
        for part in PARTS:
            name = NAME.format(part)
            shutil.copy2(ROOT / "target" / "release" / name, target / name)
        if V3:
            shutil.copy2(ROOT / "target" / "v3" / "release" / NAME.format("core"), target / NAME.format("core_v3"))
        for name in ("LICENSE-MIT", "LICENSE-APACHE"):
            shutil.copy2(ROOT / name, target / name)
        (target / "LICENSE-THIRD-PARTY").write_text(licenses(), encoding="utf-8")


class Wheel(bdist_wheel):
    """One wheel per platform, for every Python 3 version: there is no extension module."""

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


class Native(Distribution):
    def has_ext_modules(self):
        return True  # Installs into the platform folder, as wheels with a library must.


setup(distclass=Native, cmdclass={"build_py": Build, "bdist_wheel": Wheel},
      long_description=readme(), long_description_content_type="text/markdown")
