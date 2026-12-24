#!/usr/bin/env python3
"""Random dyn programs, run interpreted and at each JIT level: every run must
print what the interpreter prints.

    tests/fuzz.py [COUNT] [START-SEED]

The programs never fail at run time. Integers that index arrays or meet `%`
are kept small (each is assigned the remainder of something by a constant);
every other number may become a float, by overflow or by a float literal, so
that compiled code trained on integers meets floats and gives up.
"""
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DYN = ROOT / "build" / "dyn"
RUNS = [["--jit", "0"], ["--jit", "1"], ["--jit", "2"],
        ["--jit", "1", "--hot", "1", "--osr", "1"], ["--jit", "2", "--hot", "1", "--osr", "1"],
        ["--jit", "2", "--hot", "5", "--osr", "13"]]


class Gen:
    def __init__(self, rng):
        self.r = rng
        self.funcs = []  # (name, nparams)

    def num_atom(self, ints, nums):
        r = self.r.random()
        if r < 0.3 and nums:
            return self.r.choice(nums)
        if r < 0.5 and ints:
            return self.r.choice(ints)
        if r < 0.6:
            return self.r.choice(["1.5", "-0.25", "4611686018427387000", "3"])
        return str(self.r.randint(-20, 20))

    def int_atom(self, ints):
        if ints and self.r.random() < 0.6:
            return self.r.choice(ints)
        return str(self.r.randint(-30, 30))

    def int_expr(self, ints, depth):
        if depth <= 0 or self.r.random() < 0.3:
            return self.int_atom(ints)
        op = self.r.choice(["+", "-", "*"])
        return f"({op} {self.int_expr(ints, depth - 1)} {self.int_expr(ints, depth - 1)})"

    def num_expr(self, ints, nums, objs, depth):
        if depth <= 0 or self.r.random() < 0.25:
            return self.num_atom(ints, nums)
        r = self.r.random()
        if r < 0.15 and objs:
            return f"(get {self.r.choice(objs)} {self.r.choice(['a', 'b'])})"
        if r < 0.3 and self.funcs:
            name, n = self.r.choice(self.funcs)
            args = " ".join(self.num_expr(ints, nums, objs, depth - 2) for _ in range(n))
            return f"({name} {args})"
        if r < 0.4:
            c = self.cond(ints, nums, depth - 1)
            return f"(if {c} {self.num_expr(ints, nums, objs, depth - 1)} {self.num_expr(ints, nums, objs, depth - 1)})"
        op = self.r.choice(["+", "-", "*", "+", "-"])
        return f"({op} {self.num_expr(ints, nums, objs, depth - 1)} {self.num_expr(ints, nums, objs, depth - 1)})"

    def cond(self, ints, nums, depth):
        r = self.r.random()
        if r < 0.5 and ints:
            op = self.r.choice(["<", "<=", ">", ">=", "=", "!="])
            return f"({op} {self.int_expr(ints, 1)} {self.int_expr(ints, 1)})"
        if r < 0.7:
            op = self.r.choice(["<", "<=", ">", ">="])
            return f"({op} {self.num_atom(ints, nums)} {self.num_atom(ints, nums)})"
        if r < 0.85:
            return f"(not {self.cond(ints, nums, depth - 1)})" if depth > 0 else "true"
        return f"({self.r.choice(['and', 'or'])} {self.cond(ints, nums, depth - 1)} {self.cond(ints, nums, depth - 1)})" if depth > 0 else "false"

    def stmt(self, ints, nums, objs, arrs, depth, budget):
        r = self.r.random()
        if r < 0.25 and nums:
            return f"(set {self.r.choice(nums)} {self.num_expr(ints, nums, objs, 3)})"
        assignable = [v for v in ints if v.startswith("i")]
        if r < 0.4 and assignable:
            return f"(set {self.r.choice(assignable)} (% {self.int_expr(ints, 2)} {self.r.randint(2, 50)}))"
        if r < 0.5 and objs:
            return f"(put {self.r.choice(objs)} {self.r.choice(['a', 'b', 'c'])} {self.num_expr(ints, nums, objs, 2)})"
        if r < 0.58 and arrs and nums:
            a, size = self.r.choice(arrs)
            i = f"(% (+ {self.int_atom(ints)} 1000) {size})"
            if self.r.random() < 0.5:
                return f"(aset {a} {i} {self.num_expr(ints, nums, objs, 2)})"
            return f"(set {self.r.choice(nums)} (+ {self.r.choice(nums)} (aget {a} {i})))"
        if r < 0.7 and depth > 0:
            return f"(if {self.cond(ints, nums, 2)} {self.block(ints, nums, objs, arrs, depth - 1, budget)} {self.block(ints, nums, objs, arrs, depth - 1, budget)})"
        if r < 0.85 and depth > 0 and budget > 4:
            k = f"k{self.r.randint(0, 10**6)}"
            n = self.r.randint(1, min(budget, 300))
            body = self.block(ints + [k], nums, objs, arrs, depth - 1, budget // n)
            return f"(let (({k} 0)) (while (< {k} {n}) {body} (set {k} (+ {k} 1))))"
        if r < 0.88 and depth > 0:
            v = f"i{self.r.randint(0, 10**6)}"
            body = self.block(ints + [v], nums, objs, arrs, depth - 1, budget)
            return f"(let (({v} (% {self.int_expr(ints, 2)} 97))) {body})"
        if r < 0.97 or budget < 300:
            v = f"v{self.r.randint(0, 10**6)}"
            body = self.block(ints, nums + [v], objs, arrs, depth - 1, budget)
            return f"(let (({v} {self.num_expr(ints, nums, objs, 2)})) {body})"
        return f"(print {self.num_expr(ints, nums, objs, 2)})"  # only where little runs

    def block(self, ints, nums, objs, arrs, depth, budget):
        n = self.r.randint(1, 3)
        return "(do " + " ".join(self.stmt(ints, nums, objs, arrs, depth, budget) for _ in range(n)) + ")"

    def function(self, i):
        name = f"f{i}"
        n = self.r.randint(1, 4)
        params = [f"p{j}" for j in range(n)]
        o = "o"
        mk = ["(put o a 1)", "(put o b 2)"]
        self.r.shuffle(mk)
        body = self.block([], params, [o], [("arr", 7)], 3, 2000)
        text = (f"(def ({name} {' '.join(params)})\n  (let ((o (obj)) (arr (array 7)) (z 0))\n"
                f"    {' '.join(mk)}\n    (while (< z 7) (aset arr z z) (set z (+ z 1)))\n"
                f"    {body}\n    (+ {self.num_expr([], params, [o], 2)} (get o a))))\n")
        self.funcs.append((name, n))
        return text

    def program(self):
        out = [self.function(i) for i in range(self.r.randint(1, 4))]
        name, n = self.funcs[-1]
        args = " ".join(f"(if (= (% k {self.r.randint(3, 40)}) 0) {self.r.choice(['1.5', '4611686018427387000', 'k'])} (- k {j}))"
                        for j in range(n))
        out.append(f"(let ((k 0) (s 0))\n  (while (< k {self.r.randint(50, 400)}) (set s (+ s ({name} {args}))) (set k (+ k 1)))\n  (print \"result\" s))\n")
        return "".join(out)


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    work = ROOT / "out" / "fuzz"
    work.mkdir(parents=True, exist_ok=True)
    failures = 0
    for seed in range(start, start + count):
        src = Gen(random.Random(seed)).program()
        path = work / f"p{seed}.dyn"
        path.write_text(src)
        outputs = []
        for args in RUNS:
            try:
                p = subprocess.run([str(DYN), str(path), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, timeout=60)
                outputs.append(p.stdout if p.returncode == 0 else f"exit {p.returncode}\n{p.stdout}")
            except subprocess.TimeoutExpired:
                outputs.append("timeout")
        if outputs[0].startswith(("exit", "timeout")):
            print(f"seed {seed}: the interpreter itself failed: {outputs[0][:300]}")
            failures += 1
            continue
        bad = [" ".join(RUNS[i]) for i in range(1, len(RUNS)) if outputs[i] != outputs[0]]
        if bad:
            failures += 1
            print(f"seed {seed}: differs under {bad}  ({path})")
        else:
            path.unlink()
    print(f"{count} programs, {failures} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
