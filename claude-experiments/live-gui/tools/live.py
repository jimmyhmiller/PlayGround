#!/usr/bin/env python3
"""Drive the running app from the shell.

  tools/live.py start                  build/live-gui in the background; waits for its nREPL port
  tools/live.py stop
  tools/live.py send FILE NAME...      send the named top-level forms of FILE, as one edit, to FILE's module
  tools/live.py eval NS EXPR           evaluate EXPR in module NS
  tools/live.py click X Y              click at UI pixel (X, Y)
  tools/live.py shot OUT.png           save the window's last frame as a PNG (gui.platform.macos/snapshot!)

Run from the project root: the app reads assets/ relative to it.
"""
import os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "live-coil-2", "tests", "running"))
import nrepl  # noqa: E402

APP = os.path.join(ROOT, "build", "live-gui")
PORT_FILE = os.path.join(ROOT, ".nrepl-port")


def pid():
    out = subprocess.run(["pgrep", "-x", "live-gui"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def port():
    return int(open(PORT_FILE).read().strip())


def top_level_forms(src):
    """(start, end) of each top-level form, skipping strings, comments and #\\ characters."""
    forms, depth, i, start = [], 0, 0, None
    while i < len(src):
        ch = src[i]
        if ch == ";":
            i = src.find("\n", i)
            if i < 0:
                break
            continue
        if ch == '"':
            i += 1
            while src[i] != '"':
                i += 2 if src[i] == "\\" else 1
        elif src.startswith("#\\", i):
            i += 2  # the character itself is never a delimiter
        elif ch in "([{":
            if depth == 0:
                start = i
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                forms.append((start, i + 1))
        i += 1
    if depth != 0:
        sys.exit(f"unbalanced source: depth {depth} at the end")
    return forms


def form_name(form):
    m = re.match(r"\(\S+\s+([^\s\[\]()]+)", form)
    return m.group(1) if m else None


def module_of(src):
    m = re.search(r"^\(module\s+([^\s)]+)\)", src, re.M)
    if not m:
        sys.exit("no (module ...) form")
    return m.group(1)


def reply(r, dt):
    for k in ("value", "ex", "err", "out", "notes"):
        if r.get(k):
            print(f"{k}: {r[k]}".rstrip())
    print(f"status: {' '.join(r.get('status', []))}  ({dt * 1000:.0f} ms)")
    return 1 if "eval-error" in r.get("status", []) else 0


def evaluate(ns, code):
    c = nrepl.Client(port(), timeout=600)
    t = time.time()
    r = c.eval(code, ns=ns)
    return reply(r, time.time() - t)


def main(argv):
    cmd, args = argv[1], argv[2:]
    if cmd == "start":
        if pid():
            sys.exit("already running")
        if os.path.exists(PORT_FILE):
            os.remove(PORT_FILE)
        log = open(os.path.join(ROOT, "build", "live-gui.log"), "w")
        subprocess.Popen([APP], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(120):
            if os.path.exists(PORT_FILE) and open(PORT_FILE).read().strip():
                print(f"running, pid {pid()}, nREPL on {port()}")
                return 0
            time.sleep(0.1)
        sys.exit("no nREPL port after 12 s; see build/live-gui.log")
    if cmd == "stop":
        p = pid()
        if p:
            os.kill(p, 15)
        return 0
    if cmd == "send":
        path, names = args[0], args[1:]
        src = open(path).read()
        by_name = {}
        for s, e in top_level_forms(src):
            by_name.setdefault(form_name(src[s:e]), []).append(src[s:e])
        missing = [n for n in names if n not in by_name]
        if missing:
            sys.exit(f"not in {path}: {' '.join(missing)}")
        code = "\n\n".join(f for n in names for f in by_name[n])
        return evaluate(module_of(src), code)
    if cmd == "eval":
        return evaluate(args[0], args[1])
    if cmd == "click":
        return evaluate("gui.app.entry", f"(click! {float(args[0])} {float(args[1])})")
    if cmd == "shot":
        out = os.path.abspath(args[0])
        time.sleep(0.1)  # a frame or two for the last edit or click to show
        return evaluate("gui.platform.macos", f'(snapshot! "{out}")')
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv) if len(sys.argv) > 1 else __doc__)
