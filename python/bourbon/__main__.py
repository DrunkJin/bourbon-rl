"""Command line: bourbon new | list | show | check | train | record | export"""
import argparse
import importlib.util
import re
import sys
import traceback
from pathlib import Path

import bourbon as bb
from bourbon.check import own_lines


def find(name):
    """A built-in name, path/to/file.py (with one task), or path/to/file.py:ClassName."""
    path, _, cls = name.partition(".py")
    if path == name:
        return name
    path, cls = path + ".py", cls.lstrip(":")
    if not Path(path).is_file():
        raise ValueError(f"there is no file {path}")
    spec = importlib.util.spec_from_file_location("user_task", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["user_task"] = module
    spec.loader.exec_module(module)
    if cls:
        if not hasattr(module, cls):
            raise ValueError(f"{path} has nothing named {cls}")
        return getattr(module, cls)
    found = list(dict.fromkeys(v for v in vars(module).values()
                               if isinstance(v, type) and hasattr(v, "_bourbon")))
    if len(found) != 1:
        names = ", ".join(v.__name__ for v in found) or "none"
        raise ValueError(f"{path} must have exactly one task (found: {names}); "
                         "or name one, as in file.py:Class")
    return found[0]


def examples():
    """Example files: inside an installed package, or in the source folder."""
    here = Path(__file__).resolve().parent
    folder = here / "examples" if (here / "examples").is_dir() else here.parents[1] / "examples"
    return {p.stem: p for p in folder.glob("*.py")}


def main(argv=None):
    p = argparse.ArgumentParser(prog="bourbon", description="Build worlds, train in them, and watch.")
    sub = p.add_subparsers(dest="command", required=True)
    n = sub.add_parser("new", help="write a small working task to start from")
    n.add_argument("file", nargs="?", default="my_task.py")
    n.add_argument("--example", choices=sorted(examples()), help="start from an example instead")
    s = sub.add_parser("show", help="look at a task in the browser")
    s.add_argument("task")
    s.add_argument("policy", nargs="?", help="policy file or run folder")
    s.add_argument("--seconds", type=float, default=5)
    sub.add_parser("list", help="show the built-in tasks")
    t = sub.add_parser("train", help="train a task (name or file.py:Class)")
    t.add_argument("task")
    t.add_argument("--iterations", type=int)
    t.add_argument("--minutes", type=float, help="stop after this time")
    t.add_argument("--num-envs", type=int)
    t.add_argument("--preset", default="normal", choices=["quick", "normal", "long"])
    t.add_argument("--live", nargs="?", const=True, metavar="PORT",
                   help="watch in the browser; optionally a port or address:port")
    t.add_argument("--record", default="off", choices=["off", "replay", "video", "both"])
    t.add_argument("--record-every", type=int, default=0)
    t.add_argument("--keep", type=int, default=0)
    t.add_argument("--resume")
    t.add_argument("--dir")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--threads", type=int, default=0, help="0 uses all cores")
    t.add_argument("--device", default="cpu", choices=["cpu", "gpu"], help="where to simulate your own tasks")
    r = sub.add_parser("record", help="save a clip of a policy")
    r.add_argument("task")
    r.add_argument("policy", help="policy file or run folder")
    r.add_argument("--out", default="replay.html", help=".html or .mp4")
    r.add_argument("--seconds", type=float, default=10)
    x = sub.add_parser("export", help="save a policy as ONNX, for other programs")
    x.add_argument("policy", help="policy file or run folder")
    x.add_argument("--out", default="policy.onnx")
    c = sub.add_parser("check", help="look for mistakes in a task")
    c.add_argument("task")
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, x in enumerate(argv[:-1]):  # `--live file.py:Task`: that is the task, not an address.
        if x == "--live" and argv[i + 1][0] != "-" and not re.fullmatch(r"(\S+:)?\d+", argv[i + 1]):
            argv[i] = "--live="
    a = vars(p.parse_args(argv))
    if a.get("live") == "":
        a["live"] = True
    command = a.pop("command")
    try:
        if command == "new":
            path = Path(a["file"])
            path = path if path.suffix else path.with_suffix(".py")
            if path.exists():
                raise ValueError(f"{path} already exists")
            source = examples().get(a["example"], Path(__file__).parent / "template.py")
            text = source.read_text(encoding="utf-8")
            path.write_text(text.replace("THIS_FILE", str(path)), encoding="utf-8")
            print(f"wrote {path}; now run: python {path}")
        elif command == "show":
            print(bb.show(find(a["task"]), a["policy"], a["seconds"]))
        elif command == "list":
            print("\n".join(bb.tasks()))
        elif command == "train":
            bb.train(find(a.pop("task")), **a)
        elif command == "record":
            print("saved", bb.record(find(a["task"]), a["policy"], a["out"], a["seconds"]))
        elif command == "export":
            print("saved", bb.Policy.load(a["policy"]).export(a["out"]))
        else:
            return int(any(level == "error" for level, _ in bb.check(find(a["task"]))))
    except SyntaxError as e:
        print(f"error: {e.msg} (line {e.lineno} of {e.filename})", file=sys.stderr)
        return 1
    except Exception as e:
        # A mistake in the task shows the lines of the task, without those of bourbon in between.
        lines = own_lines(e)
        if not lines and not isinstance(e, (bb.Error, ValueError, TypeError, OSError)):
            raise
        if lines:
            print("".join(traceback.format_list(lines)), end="", file=sys.stderr)
        known = isinstance(e, (bb.Error, ValueError, OSError))
        print(f"error: {e}" if known else f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
