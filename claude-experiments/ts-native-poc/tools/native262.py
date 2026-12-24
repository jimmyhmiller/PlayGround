#!/usr/bin/env python3
"""Execute a fixed positive Test262 sample through a native compiler and retain each outcome."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

PREFIXES = (
    "language/expressions/addition", "language/expressions/multiplication",
    "language/expressions/division", "language/expressions/less-than",
    "language/statements/let", "language/statements/const", "language/statements/for",
    "language/statements/if", "language/statements/while", "language/expressions/call",
    "built-ins/Array/prototype/push",
)
PIN = "d86b2294eb0a17eaa281ff12c73c473ec864c72f"
DONE = "9048326187"
RUBY = r"""
cases = ARGV.map do |name|
  text = File.read(name, encoding: "UTF-8")
  header = text[/\/\*---(.*?)---\*\//m, 1]
  begin
    meta = header ? YAML.safe_load(header) : nil
    [name, meta]
  rescue Psych::Exception => error
    [name, {"metadata_error" => error.message}]
  end
end
puts JSON.generate(cases)
"""


def run(cmd, *, cwd=None, timeout=12):
    try:
        proc = subprocess.run(cmd, cwd=cwd, text=True, encoding="utf-8",
                              errors="replace", capture_output=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"


def sample(suite, per_category):
    chosen = set()
    for category in PREFIXES:
        files = [p for p in (suite / "test" / category).rglob("*.js") if "_FIXTURE" not in p.name]
        files.sort(key=lambda p: hashlib.sha256(str(p.relative_to(suite)).encode()).digest())
        chosen.update(files[:per_category])
    code, output, errors = run(["/usr/bin/ruby", "-ryaml", "-rjson", "-e", RUBY, *map(str, sorted(chosen))])
    if code:
        raise RuntimeError(f"could not read Test262 metadata: {errors}")
    return json.loads(output)


def check(suite, compiler, scratch, entry):
    filename, metadata = entry
    path = Path(filename)
    row = {"test": str(path.relative_to(suite))}
    if not metadata or "metadata_error" in metadata:
        return [{**row, "outcome": "metadata-error"}]
    flags = set(metadata.get("flags", []))
    if metadata.get("negative"):
        return [{**row, "outcome": "negative-not-evaluated"}]
    if flags & {"module", "async", "CanBlockIsTrue"}:
        return [{**row, "outcome": "host-mode-not-evaluated", "flags": sorted(flags)}]
    modes = ["raw"] if "raw" in flags else (
        ["strict"] if "onlyStrict" in flags else ["sloppy"] if "noStrict" in flags else ["sloppy", "strict"])
    includes = [] if "raw" in flags else ["sta.js", "assert.js", *metadata.get("includes", [])]
    prelude = "\n".join((suite / "harness" / name).read_text() for name in dict.fromkeys(includes))
    result = []
    for mode in modes:
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            source = Path(temp) / "case.js"
            binary = Path(temp) / "case"
            directive = '"use strict";\n' if mode == "strict" else ""
            source.write_text(f"{directive}{prelude}\n{path.read_text()}\n;console.log({DONE});\n")
            node_code, node_out, node_err = run(["node", str(source)])
            if node_code or node_out.splitlines()[-1:] != [DONE]:
                result.append({**row, "mode": mode, "outcome": "reference-failed", "detail": node_err[-1600:]})
                continue
            code, _, err = run([str(compiler / "compile.sh"), str(source), str(binary)], cwd=compiler)
            if code:
                outcome = "compile-timeout" if code == -1 else "compile-failed"
                result.append({**row, "mode": mode, "outcome": outcome, "detail": err[-1600:]})
                continue
            if not binary.is_file() or binary.read_bytes()[:4] != b"\xcf\xfa\xed\xfe":
                result.append({**row, "mode": mode, "outcome": "invalid-native-artifact"})
                continue
            code, output, err = run([str(binary)], cwd=compiler)
            outcome = "native-pass" if code == 0 and output == node_out else "native-mismatch"
            result.append({**row, "mode": mode, "outcome": outcome, "detail": err[-1600:],
                           "native_status": code, "expected": node_out[-200:], "output": output[-200:]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--per-category", type=int, default=3)
    args = parser.parse_args()
    suite, compiler = args.suite.resolve(), args.compiler.resolve()
    code, rev, _ = run(["git", "-C", str(suite), "rev-parse", "HEAD"])
    clean, _, _ = run(["git", "-C", str(suite), "diff", "--quiet", "HEAD", "--", "harness", "test"])
    if code or rev.strip() != PIN or clean:
        raise SystemExit(f"Expected clean Test262 commit {PIN}")
    cases = sample(suite, args.per_category)
    if not cases:
        raise SystemExit("No Test262 cases were discovered")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.report.parent) as scratch:
        # Native builds share a package cache, so execute sequentially.
        rows = [case for entry in cases for case in check(suite, compiler, scratch, entry)]
    counts = collections.Counter(row["outcome"] for row in rows)
    args.report.write_text(json.dumps({"commit": PIN, "files": len(cases), "counts": counts, "cases": rows}, indent=2) + "\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
