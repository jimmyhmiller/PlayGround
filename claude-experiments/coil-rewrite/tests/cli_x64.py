"""Check the native x86-64 backend (--backend x64) against the reference compiler.

Locally: a program computing with i128 is refused with the original's message,
at the literal as the programmer wrote it (cli.sh section cross).

With --linux-host, every program is built for x86_64-unknown-linux-gnu on this
machine (the link is intercepted through COIL_CC, which keeps the ELF object),
the object is linked with cc on the host over ssh and run there, and its output
and exit status are compared:

  - the runtime corpus and src/examples of the original's test checkout
    (--tests), built by the reference's x64 backend and by the candidate's;
  - small programs whose semantics the original x64 backend gets wrong (narrow
    unsigned division and rotates), built by the candidate's LLVM and x64
    backends, which must agree.

Usage: cli_x64.py --reference COIL --candidate COIL [--tests DIR] [--linux-host HOST]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

TRIPLE = "x86_64-unknown-linux-gnu"
CAPTURE = """#!/bin/sh
for a in "$@"; do case "$a" in *.o) cp "$a" "$CAP_DIR/program.o";; esac; done
prev=; for a in "$@"; do [ "$prev" = "-o" ] && : > "$a"; prev="$a"; done
exit 0
"""
WIDE = """(module wide-int)
(defn main [] (-> i64)
  (let [big (: 18446744073709551616 i128)]
    (cast i64 (/ big (: 4294967296 i128)))))
"""
NARROW = """(module narrow)
(import "coil.primitive" :as p)
(defn id8 :inline (Never) [(x i8)] (-> i8) x)
(defn idu64 :inline (Never) [(x u64)] (-> u64) x)
(defn idf :inline (Never) [(x f64)] (-> f64) x)
(defn main [] (-> i64)
  (let [a (id8 -100) b (id8 7)]
    (println "{} {} {} {}" (/ a b) (% a b) (p/udiv a b) (p/urem a b))
    (println "{} {} {}" (p/rotl a (id8 1)) (p/rotr a (id8 3)) (p/rotl (: 0x81 u8) (: 9 u8)))
    (println "{} {}" (cast f64 (idu64 18446744073709551000)) (cast u64 (idf 1.8446744073709550e19)))
    (println "{} {} {}" (p/ctz (id8 0)) (p/clz (id8 0)) (p/mulhi (id8 -128) (id8 -128)))
    0))
"""


def build(coil: str, source: Path, backend: str, work: Path, cwd: Path) -> tuple[Path | None, str]:
    """The ELF object of SOURCE, or None and the compiler's output."""
    capture = work / f"cap-{uuid.uuid4().hex[:8]}"
    capture.mkdir()
    flags = ["--target", TRIPLE] + ([] if backend == "llvm" else ["--backend", backend])
    env = dict(os.environ, COIL_CC=str(work / "capture.sh"), CAP_DIR=str(capture))
    result = subprocess.run([coil, "build", str(source), *flags, "-o", str(capture / "program"), "--quiet"],
                            cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    obj = capture / "program.o"
    if result.returncode != 0 or not obj.exists():
        return None, (result.stdout + result.stderr).strip()
    return obj, ""


def run_remote(host: str, obj: Path) -> str:
    name = f"coil-x64-{uuid.uuid4().hex[:10]}"
    subprocess.run(["scp", "-q", str(obj), f"{host}:/tmp/{name}.o"], check=True, timeout=120)
    script = f"cd /tmp && cc {name}.o -o {name} -lm 2>&1 && timeout 120 ./{name} </dev/null 2>&1; echo \"exit=$?\"; rm -f {name} {name}.o"
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", host, script], capture_output=True, text=True, timeout=300)
    # a program printing its own path names the temporary executable
    return re.sub(r"coil-x64-[0-9a-f]{10}", "PROGRAM", result.stdout)


def outcome(coil: str, source: Path, backend: str, work: Path, cwd: Path, host: str) -> str:
    obj, message = build(coil, source, backend, work, cwd)
    return f"build failed:\n{message}" if obj is None else run_remote(host, obj)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--tests", default=str(Path(__file__).resolve().parents[3] / "build/original-fast-tier/run-rewrite"))
    parser.add_argument("--linux-host")
    args = parser.parse_args()
    tests = Path(args.tests)
    failures = 0
    with tempfile.TemporaryDirectory(prefix="cli-x64-") as raw:
        work = Path(raw)
        (work / "capture.sh").write_text(CAPTURE)
        (work / "capture.sh").chmod(0o755)
        wide = work / "wide.coil"
        wide.write_text(WIDE)
        result = subprocess.run([args.candidate, "build", wide.name, "--backend", "x64", "--target", TRIPLE, "-o", "w"],
                                cwd=work, capture_output=True, text=True, timeout=300)
        text = result.stdout + result.stderr
        if (result.returncode == 1 and "x64 backend does not support integers wider than 64 bits" in text
                and "--> wide.coil:3:16" in text):
            print("ok   the x64 backend refuses a 128-bit integer at its location")
        else:
            failures += 1
            print(f"FAIL the x64 backend refuses a 128-bit integer at its location: exit {result.returncode}\n{text}")
        if not args.linux_host:
            print("note: no --linux-host; programs are not run")
        else:
            # programs with an entry (suites and libraries are not run)
            programs = [p for p in sorted((tests / "tests/corpus").glob("*.coil")) + sorted((tests / "src/examples").glob("*.coil"))
                        if "(defn main " in p.read_text()]
            narrow = work / "narrow.coil"
            narrow.write_text(NARROW)
            jobs = [(p, args.reference, "x64", args.candidate, "x64") for p in programs]
            jobs.append((narrow, args.candidate, "llvm", args.candidate, "x64"))

            def compare(job):
                source, left, left_backend, right, right_backend = job
                expected = outcome(left, source, left_backend, work, tests, args.linux_host)
                got = outcome(right, source, right_backend, work, tests, args.linux_host)
                return source, expected == got, expected, got

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                for source, same, expected, got in pool.map(compare, jobs):
                    label = source.relative_to(tests) if source.is_relative_to(tests) else source.name
                    status = expected.strip().splitlines()[-1] if expected.strip() else ""
                    if expected.startswith("build failed"):
                        print(f"skip {label} (the {'reference' if source in programs else 'LLVM backend'} does not build it)")
                    elif same:
                        print(f"ok   {label} ({status})")
                    else:
                        failures += 1
                        print(f"FAIL {label}\n--- expected\n{expected[-1500:]}\n--- got\n{got[-1500:]}")
    print("cli-x64: " + ("PASS" if failures == 0 else f"{failures} FAILED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
