#!/bin/sh
# Every test, interpreted and at each JIT level, with the default thresholds
# and with thresholds low enough that nearly everything is compiled at once:
# every run must print what the interpreter prints (tests/NAME.out).
cd "$(dirname "$0")/.." || exit 1
DYN=${DYN:-./build/dyn}
fail=0
for t in tests/*.dyn; do
  want="${t%.dyn}.out"
  for args in "--jit 0" "--jit 1" "--jit 2" "--jit 1 --hot 1 --osr 1" "--jit 2 --hot 1 --osr 1" "--jit 2 --hot 3 --osr 7"; do
    got=$($DYN "$t" $args 2>&1)
    if [ "$got" != "$(cat "$want")" ]; then
      echo "FAIL $t $args"
      echo "$got" | diff "$want" - | head -10
      fail=1
    fi
  done
done
[ $fail = 0 ] && echo "all tests pass"
exit $fail
