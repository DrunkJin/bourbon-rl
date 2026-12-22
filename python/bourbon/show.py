"""Look at a world, a task, or a trained policy in the browser or a notebook."""
import html
import os
import socket
import sys
import tempfile
import webbrowser
from pathlib import Path

from .env import Recorder, Sim
from .gym import is_gym, play
from .train import Run, _player, _rollout, make
from .world import World


def show(what, policy=None, seconds=5, open=True, seed=1, threads=0):
    """Play a World, a task, or a Run for a few seconds and open the 3D result.

    A World moves on its own: bodies fall and servos hold their home position. A task uses
    `policy`, or stands still without one. In a notebook the result appears inline; otherwise a
    page opens in the browser. `open=False` only returns the path of the page.
    A Gymnasium environment plays in its own window instead.
    """
    if isinstance(what, World):
        recorder = _drop(what, seconds)
    else:
        if isinstance(what, Run):
            what, policy = what.task, policy or what
        if is_gym(what):
            return play(what, policy, seconds, seed)
        env = make(what, 1, seed, threads)
        recorder = _rollout(env, _player(policy, env, seed), seconds, env.name, seed)
    if open and "ipykernel" in sys.modules:
        return _inline(recorder)
    handle, path = tempfile.mkstemp(prefix="bourbon-", suffix=".html")
    os.close(handle)
    recorder.save(path)
    if open:
        open_page(Path(path).as_uri())
    return path


def _drop(world, seconds):
    sim = Sim(world)
    substeps = max(1, round(1 / (50 * world.dt)))
    recorder = sim.recorder(world.name, substeps * world.dt)
    recorder.push()
    for _ in range(max(1, round(seconds / (substeps * world.dt)))):
        sim.step(sim.home, substeps)
        recorder.push()
    return recorder


class Page(str):
    """HTML that a notebook shows as a picture."""

    def _repr_html_(self):
        return str(self)

    def __repr__(self):
        return "<3D replay>"


def _inline(recorder: Recorder):
    with tempfile.TemporaryDirectory() as d:
        page = Path(recorder.save(Path(d) / "a.html")).read_text(encoding="utf-8")
    return Page(f'<iframe srcdoc="{html.escape(page)}" width="100%" height="420" '
                'style="border:0"></iframe>')


def has_screen():
    """Can this process open a browser window that the user sees?"""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("CI"):
        return False
    return sys.platform in ("darwin", "win32") or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def open_page(url):
    if not (has_screen() and webbrowser.open(url)):
        print(f"open this in a browser: {url}")


def free_port(first=8080):
    """The first unused port from `first` on."""
    for port in range(first, first + 100):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass
    return 0
