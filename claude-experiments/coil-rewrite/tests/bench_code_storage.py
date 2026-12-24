#!/usr/bin/env python3
"""Compare the slab index only; this is not a cold compiler-build benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "6c8bc9d"
FIXTURES = ("code_storage_allocator.coil", "code_storage_bench.coil")


def run(command, *, cwd=ROOT, log=None):
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if log:
        log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"{command!r}\n{result.stdout}{result.stderr}")
    return result


def measure(binary, mode):
    result = run(["/usr/bin/time", "-lp", str(binary), str(mode)])
    info = re.search(r"checksum=(\d+) block-bytes=(\d+) pool-bytes=(\d+) block-cap=(\d+)", result.stdout)
    if not info or int(info[1]) != 2199021158400:
        raise RuntimeError(f"Unexpected benchmark checksum/output: {result.stdout}")

    def metric(pattern):
        match = re.search(pattern, result.stderr, re.M)
        if not match:
            raise RuntimeError(f"Missing time metric {pattern!r}: {result.stderr}")
        return float(match[1])

    return dict(wall=metric(r"^real\s+(\S+)"), user=metric(r"^user\s+(\S+)"),
                rss=metric(r"^\s*(\d+)\s+maximum resident set size"),
                footprint=metric(r"^\s*(\d+)\s+peak memory footprint"),
                instructions=metric(r"^\s*(\d+)\s+instructions retired"),
                block_bytes=int(info[2]), pool_bytes=int(info[3]), block_cap=int(info[4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    output = ROOT / "build"
    output.mkdir(exist_ok=True)
    checkout = ROOT / ".worktrees" / f"slab-index-baseline-{os.getpid()}"
    # This project ignores .worktrees. A unique checkout is never reset/reused.
    run(["git", "check-ignore", str(checkout)])
    run(["git", "worktree", "add", "--detach", str(checkout), BASELINE])
    try:
        for name in FIXTURES:
            shutil.copyfile(ROOT / "tests" / name, checkout / "tests" / name)
        run(["coil", "build", "tests/code_storage_bench.coil", "-o", str(output / "slab-index-before"), "-O2"],
            cwd=checkout, log=output / "slab-index-before-build.log")
    finally:
        run(["git", "worktree", "remove", "--force", str(checkout)])
    run(["coil", "build", "tests/code_storage_bench.coil", "-o", str(output / "slab-index-after"), "-O2"],
        log=output / "slab-index-after-build.log")
    rows = []
    for mode in range(4):
        for trial in range(args.samples):
            for version in (["before", "after"] if trial % 2 == 0 else ["after", "before"]):
                row = measure(output / f"slab-index-{version}", mode)
                row.update(mode=mode, trial=trial, version=version)
                # Baseline pushes one order ID for every block using the same
                # doubling policy. Both capacities are 8192 in this workload.
                row["metadata"] = row["pool_bytes"] + row["block_cap"] * (row["block_bytes"] + (4 if version == "before" else 0))
                rows.append(row)
    summaries = []
    for mode in range(4):
        for version in ("before", "after"):
            group = [r for r in rows if r["mode"] == mode and r["version"] == version]
            summaries.append(dict(mode=mode, version=version, **{
                key: statistics.median(r[key] for r in group)
                for key in ("wall", "user", "rss", "footprint", "instructions", "metadata")}))
    source = "src/code_storage.coil"
    report = dict(baseline=run(["git", "rev-parse", BASELINE]).stdout.strip(),
                  after_source_sha256=hashlib.sha256((ROOT / source).read_bytes()).hexdigest(),
                  compiler=run(["coil", "--version"]).stdout.strip(),
                  machine=platform.machine(), macos=platform.mac_ver()[0],
                  node_count=1048576, lookup_count=4194304, samples=args.samples,
                  flags=["-O2"], rows=rows, summaries=summaries)
    (output / "slab-index-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
