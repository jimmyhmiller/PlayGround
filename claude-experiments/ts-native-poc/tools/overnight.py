#!/usr/bin/env python3
"""Run bounded implementation, native validation, and independent review on local worktrees."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PHASES = (
    ("call-arity", "Implement JS direct-call argument semantics. Evaluate all supplied arguments in order, ignore extras, and initialize omitted parameters to undefined. Validate generic and specialized calling conventions."),
    ("number-output", "Fix numeric console output with a properly licensed, tested shortest-round-trip conversion and ECMAScript formatting rules. Check signed zero, shortest decimals, exponent boundaries, ties and extreme doubles. A fixed precision change is insufficient."),
    ("array-writes", "Implement ordinary nonnegative indexed array assignment, aliases, growth and holes, representation transitions, and correct evaluation order. Preserve the guarded packed reduction when its assumptions hold."),
    ("test262-first", "Get a first genuine positive execution pass in the frozen Test262 sample, through full upstream harness files and original test bodies. Prefer implementing generally useful JavaScript features of the harness and cases on the same pipeline. If full harness support requires a distinct coherent prerequisite, implement it, add a Node differential test, and report the remaining blocker; the count gate will keep the phase unaccepted."),
    ("string-values", "Implement a coherent primitive string slice for the real CLI workload, with ECMAScript concatenation/coercion, UTF-16 length, and basic output. Handle memory ownership explicitly."),
    ("esm-app", "Build a small two-module real application into one standalone executable. Implement a coherent minimal static ESM linker with canonical identity and correct dependency initialization; reject unsupported module semantics explicitly. Preserve standalone native code and JS/TS semantics."),
    ("test262-more", "From the frozen Test262 evidence, choose the highest-leverage coherent JS behavior missing from real code. Improve the genuine native pass count and add a focused Node differential test. Prefer useful semantics over test count."),
    ("performance", "Profile compiler and runtime on owned workloads. Improve a measurable bottleneck and supply reproducible before/after compile and runtime measurements. Keep semantic checks and codegen evidence. If data is noisy, report it rather than claiming a speedup."),
)
PROTECTED = ("tools/", "benchmarks/", "baseline/", "vendor/", ".gitignore", "verify.sh", "build.sh", "compile.sh", "inspect.sh")


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], encoding="utf-8").strip()


class Run:
    def __init__(self, args):
        self.args = args
        self.name = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.logs = ROOT / "build" / "overnight" / self.name
        self.logs.mkdir(parents=True)
        self.deadline = time.monotonic() + args.hours * 3600
        self.accepted = git(ROOT, "rev-parse", "HEAD")
        self.ref = f"refs/heads/overnight/{self.name}"
        git(ROOT, "update-ref", self.ref, self.accepted)
        self.passed_probes = []
        self.probes = json.loads((ROOT / "tools/overnight-probes.json").read_text())
        self.rng = random.SystemRandom()
        self.history = []
        self.base_tests = set(git(ROOT, "ls-tree", "-r", "--name-only", self.accepted, "tests").splitlines())
        self.env = dict(os.environ, BACKEND_COIL=str(args.backend))
        self.keep_cases = set()
        self.phase = "baseline"

    def record(self, event, **extra):
        detail = {"time": datetime.now().isoformat(timespec="seconds"), "phase": self.phase,
                  "event": event, "accepted": self.accepted, **extra}
        self.history.append(detail)
        with (self.logs / "events.jsonl").open("a") as out:
            out.write(json.dumps(detail) + "\n")
        status = {"pid": os.getpid(), "branch": self.ref.removeprefix("refs/heads/"), **detail}
        temp = self.logs / "status.tmp"
        temp.write_text(json.dumps(status, indent=2) + "\n")
        temp.replace(self.logs / "status.json")
        print(json.dumps(detail), flush=True)

    def stopped(self):
        return time.monotonic() >= self.deadline or (self.logs / "STOP").exists()

    def command(self, args, cwd, log, *, task=None, timeout=300):
        deadline = min(self.deadline, time.monotonic() + timeout)
        with log.open("w") as out:
            proc = subprocess.Popen([str(x) for x in args], cwd=cwd, env=self.env,
                                    stdin=subprocess.PIPE if task is not None else subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            if task is not None:
                proc.stdin.write(task.encode())
                proc.stdin.close()
            while proc.poll() is None:
                if time.monotonic() >= deadline or self.stopped():
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    except ProcessLookupError:
                        proc.wait()
                    return 124
                time.sleep(0.25)
        return proc.returncode

    def codex(self, work, output, task, review=False):
        cmd = [self.args.codex, "-a", "never", "exec", "--ephemeral", "-s",
               "read-only" if review else "workspace-write", "-m", self.args.model,
               "-c", 'approval_policy="never"', "-c", 'model_reasoning_effort="high"',
               "--color", "never", "--json", "-o", output]
        if review:
            schema = self.logs / "review-schema.json"
            schema.write_text(json.dumps({"type": "object", "properties": {
                "approve": {"type": "boolean"}, "findings": {"type": "array", "items": {"type": "string"}}},
                "required": ["approve", "findings"], "additionalProperties": False}))
            cmd += ["--output-schema", schema]
        return self.command(cmd + ["-"], work, output.with_suffix(".jsonl"),
                            task=task, timeout=900 if review else 2100)

    def tests(self, work, out, key):
        probe_dir = out / key
        probe_dir.mkdir()
        config = self.probes[key]
        source = probe_dir / config.get("name", "main.js")
        source.write_text(config["source"])
        for name, code in config.get("files", {}).items():
            (probe_dir / name).write_text(code)
        for n, argv in enumerate(config["argv"]):
            if self.command(["node", source, *argv], work, probe_dir / f"node-{n}.txt"):
                return False
        for mode in ("specialized", "generic"):
            binary = probe_dir / mode
            compile_flag = ["--no-specialize"] if mode == "generic" else []
            if self.command([work / "compile.sh", *compile_flag, source, binary], work,
                            probe_dir / f"compile-{mode}.txt"):
                return False
            with binary.open("rb") as inp:
                if inp.read(4) != b"\xcf\xfa\xed\xfe":
                    return False
            for n, argv in enumerate(config["argv"]):
                actual = probe_dir / f"{mode}-{n}.txt"
                if self.command([binary, *argv], work, actual, timeout=20):
                    return False
                if actual.read_bytes() != (probe_dir / f"node-{n}.txt").read_bytes():
                    return False
        return True

    def check(self, work, out, keys):
        checks = {}
        checks["verify.sh"] = self.command([work / "verify.sh"], work, out / "verify.log") == 0
        if not checks["verify.sh"] or self.stopped():
            return checks, set()
        # Draw a fresh perturbation after code generation, so its output cannot come from a fixed answer.
        bias, stride = self.rng.randrange(1, 1000), self.rng.randrange(1000, 1800)
        key = "mutation"
        source = (ROOT / "benchmarks/sum.js").read_text()
        source = source.replace("x * x", f"x * x + {bias}").replace("1024", str(stride))
        self.probes[key] = {"source": source, "argv": [[]]}
        for name in [key, *dict.fromkeys(keys)]:
            checks[name] = self.tests(work, out, name)
        if not all(checks.values()) or self.stopped():
            return checks, set()
        report = out / "test262.json"
        checks["test262-report"] = self.command(
            [sys.executable, ROOT / "tools/native262.py", self.args.suite, work, report],
            work, out / "test262.log", timeout=600) == 0
        if not checks["test262-report"]:
            return checks, set()
        rows = json.loads(report.read_text())["cases"]
        cases = {(row["test"], row["mode"]) for row in rows if row["outcome"] == "native-pass"}
        checks["test262-no-loss"] = self.keep_cases <= cases
        return checks, cases

    def new_worktree(self, name):
        work = ROOT / ".worktrees" / self.name / name
        work.parent.mkdir(parents=True, exist_ok=True)
        git(ROOT, "worktree", "add", "--detach", str(work), self.accepted)
        return work

    def evaluate(self, work, out, name):
        changed = set(git(work, "diff", "--name-only", "HEAD").splitlines())
        changed.update(git(work, "ls-files", "--others", "--exclude-standard").splitlines())
        if not changed or any(
            path in self.base_tests or any(path.startswith(prefix) for prefix in PROTECTED) for path in changed
        ):
            return f"No patch or protected inputs modified: {sorted(changed)}", set()
        if git(work, "rev-parse", "HEAD") != self.accepted:
            return "The worker changed HEAD. Preserve the worktree for review.", set()
        if self.command(["git", "diff", "--check", "HEAD"], work, out / "whitespace.log"):
            return "git diff --check failed.", set()
        gate = [name] if name in self.probes else []
        checks, cases = self.check(work, out, [*self.passed_probes, *gate])
        self.record("checked", checks=checks, native_test262_passes=len(cases), evidence=str(out))
        if not all(checks.values()):
            return f"Failed checks: {checks}. Read the evidence files in {out}.", cases
        if name.startswith("test262-") and len(cases) <= len(self.keep_cases):
            return "No additional native Test262 pass in the frozen cohort.", cases
        review_file = out / "review.json"
        task = f"""Independently audit a JavaScript/TypeScript AOT patch for {name}.
Read committed baseline and uncommitted diff, including new files. This is a read-only workspace.
Mechanical validation and raw Test262 results are in {out}. Check them rather than trusting the implementer.
Reject incorrect ECMAScript behavior, silent coercion/skips, brittle special cases, benchmark or fixture recognition,
weakened errors/coverage, unjustified memory behavior, source substitution, or unsupported performance claims.
Check actual emitted code and whether the patch generalizes. For performance work require actual baseline and candidate
compile and runtime data with output parity. Judge only this bounded phase and new regressions.
Return approve as true only if ready for a local checkpoint, plus concrete findings or evidence.
Do not edit, commit, push, or run other agents.
"""
        status = self.codex(work, review_file, task, review=True)
        try:
            review = json.loads(review_file.read_text()) if status == 0 else {}
        except (FileNotFoundError, json.JSONDecodeError):
            review = {}
        if review.get("approve") is not True:
            return f"Independent review did not approve (exit {status}): {review.get('findings', [])}.", cases
        # The controller owns checkpointing. Re-read the protected paths before writing a new accepted ref.
        git(work, "add", "-A")
        paths = git(work, "diff", "--cached", "--name-only").splitlines()
        if set(paths) != changed:
            return "Changed paths moved during validation; checkpoint refused.", cases
        git(work, "commit", "-m", f"Compiler: {name}")
        new = git(work, "rev-parse", "HEAD")
        git(ROOT, "update-ref", self.ref, new, self.accepted)
        self.accepted = new
        self.passed_probes.extend(gate)
        return "", cases

    def start(self):
        self.record("started", model=self.args.model, test262=str(self.args.suite), duration_hours=self.args.hours)
        baseline = self.logs / "baseline"
        baseline.mkdir()
        work = self.new_worktree("baseline")
        checks, cases = self.check(work, baseline, [])
        self.record("baseline", checks=checks, native_test262_passes=len(cases))
        if not all(checks.values()):
            self.record("blocked", reason="Baseline did not pass its existing regressions or evidence collection.")
            return 1
        self.keep_cases = cases
        for name, objective in PHASES:
            if self.stopped():
                break
            self.phase = name
            work = self.new_worktree(name)
            feedback = ""
            for attempt in range(1, self.args.attempts + 1):
                if self.stopped():
                    break
                out = self.logs / f"{name}-{attempt}"
                out.mkdir()
                self.record("implementing", attempt=attempt, worktree=str(work), evidence=str(out))
                task = f"""Implement this bounded compiler phase in the current worktree.

{objective}

The project is a Coil-based AOT compiler for JS and TS. Build through source and CIR wherever possible.
Use existing declarative grammar, scope, facts, and flow machinery where applicable. Work locally on macOS.
Earlier verified checkpoint {self.accepted}. Prior attempt feedback: {feedback or "none"}.
Baseline evidence: {baseline}. Current accepted Test262 passes: {len(self.keep_cases)}.
The official Test262 checkout is read-only input at {self.args.suite}.
The controller verifies with its own frozen tooling, independently reviewed diffs, and fresh Node differential runs.
Do not alter existing tests, the benchmark inputs, build.sh, verify.sh, the vendored parser-reader libraries, tools/,
or the Test262 suite. Add focused tests in new files. No test recognition, fake passing claims, alternate guest engine,
blanket success or canned outputs, lossy stubs, skips presented as passes, or score inflation. Do not publish, push,
merge, commit, reset work, access unrelated repositories or data, spawn agents, or change the controller.
Stay in this worktree. Read src/program.rules, native/js.coil and relevant project files before editing.
Current toolchains are inherited via PATH and BACKEND_COIL. Leave a real patch, run focused tests yourself and report
actual commands and failure cases. An honest failure is preferable to weakening correctness.
"""
                code = self.codex(work, out / "implementation.txt", task)
                if code == 0 and not self.stopped():
                    feedback, cases = self.evaluate(work, out, name)
                    if not feedback:
                        self.keep_cases = cases
                        self.record("accepted", attempt=attempt, evidence=str(out), native_test262_passes=len(cases))
                        break
                else:
                    feedback = f"Implementation runner exited {code}; inspect {out / 'implementation.jsonl'}."
                self.record("needs-repair", attempt=attempt, reason=feedback)
            else:
                self.record("preserved-unaccepted", reason=feedback, worktree=str(work))
        self.record("finished", stop_requested=self.stopped(), native_test262_passes=len(self.keep_cases))
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--backend", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--model", default="gpt-6.2-astra")
    parser.add_argument("--codex", default="codex")
    args = parser.parse_args()
    if args.hours <= 0 or args.attempts < 1:
        parser.error("--hours and --attempts must be positive")
    run = Run(args)
    try:
        return run.start()
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        run.record("failed", reason=str(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
