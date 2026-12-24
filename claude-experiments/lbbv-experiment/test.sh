#!/bin/sh
set -eu

diamond=$(./experiment --dump-ir examples/diamond.vm)
literal=$(./experiment --dump-ir examples/literal.vm)

printf '%s\n' "$diamond" | grep -Fx 'compile block 4 fixnum registers: r0'
printf '%s\n' "$diamond" | grep -Fx 'compile block 4 fixnum registers: (generic)'
test "$(printf '%s\n' "$diamond" | grep -c '^compile block 4 ')" -eq 2
printf '%s\n' "$diamond" | grep -Fx 'fixnum via left: result 8.00, add tag checks 16 -> 12, new versions 1'
printf '%s\n' "$diamond" | grep -Fx 'real via left: result 10.00, add tag checks 16 -> 16, new versions 4'
printf '%s\n' "$diamond" | grep -Fx 'fixnum replay: result 8.00, add tag checks 16 -> 12, new versions 0'
printf '%s\n' "$literal" | grep -Fx 'fixnum via right: result 24.00, add tag checks 2 -> 2, new versions 1'
printf '%s\n' "$literal" | grep -F 'real via left: result 24.50,'
if printf '%s\n' "$diamond" "$literal" | grep -E '@guest([.][0-9]+)?[ ,)]|^[[:space:]]+switch '; then
    echo 'Guest bytecode or opcode dispatch survived specialization' >&2
    exit 1
fi

# Edit the guest program after the executable and interpreter IR already exist.
changed=$(mktemp)
trap 'unlink "$changed"' EXIT
sed 's/literal 2 11/literal 2 19/' examples/literal.vm > "$changed"
updated=$(./experiment "$changed")
printf '%s\n' "$updated" | grep -F 'real via left: result 40.50,'

printf 'jump 1\n' > "$changed"
if ./experiment "$changed" 2>/dev/null; then
    echo 'Loader accepted a nonexistent jump target' >&2
    exit 1
fi

fib=$(./experiment --dump-ir --fix 20 examples/fibonacci.vm)
printf '%s\n' "$fib" | grep -Fx 'fixnum input: result 6765.00, add tag checks 61490 -> 0, new versions 9'
printf '%s\n' "$fib" | grep -Fx 'fixnum replay: result 6765.00, add tag checks 61490 -> 0, new versions 0'
test "$(printf '%s\n' "$fib" | grep -c '^peak call depth 20$')" -eq 2
if printf '%s\n' "$fib" | grep -E '@guest([.][0-9]+)?[ ,)]|^[[:space:]]+switch '; then
    echo 'Guest bytecode or opcode dispatch survived Fibonacci specialization' >&2
    exit 1
fi
test "$(printf '%s\n' "$fib" | grep -c 'musttail call')" -ge 9
test "$(printf '%s\n' "$fib" | grep -c '^define void @block_')" -eq 9
for n in 0 1; do
    base=$(./experiment --fix "$n" examples/fibonacci.vm)
    printf '%s\n' "$base" | grep -F "fixnum input: result $n.00,"
done
if ./experiment --fix 257 examples/fibonacci.vm > "$changed" 2>&1; then
    echo 'Recursive program should have reached the guest stack limit' >&2
    exit 1
fi
grep -Fx 'Guest call stack limit exceeded' "$changed"

# A call can overwrite a proven fixnum with a result of unknown type.
cat > "$changed" <<'PROGRAM'
literal 1 10
call 0 1 2 1
add 1 1 1
return 1
return 0
PROGRAM
call=$(./experiment "$changed")
printf '%s\n' "$call" | grep -F 'real via left: result 5.00,'


# Two calls can resume the same block with the same facts but different
# return destinations. Each landing must write the correct register.
cat > "$changed" <<'PROGRAM'
literal 1 5
literal 2 6
nonzero 4 1 2
call 1 1 4 3
call 1 2 4 3
add 3 1 2
return 3
return 0
PROGRAM
landings=$(./experiment "$changed")
printf '%s\n' "$landings" | grep -F 'fixnum via right: result 10.00,'
printf '%s\n' "$landings" | grep -F 'fixnum via left: result 11.00,'

fib_lt=$(./experiment --dump-ir --fix 20 examples/fibonacci-lt.vm)
printf '%s\n' "$fib_lt" | grep -Fx 'fixnum replay: result 6765.00, add tag checks 54725 -> 0, new versions 0'
test "$(printf '%s\n' "$fib_lt" | grep -c '^define void @block_')" -eq 8

# The longest path through the loop is more expensive than the path taken.
# Conservative JIT fuel must fall back and let the valid input finish.
cat > "$changed" <<'PROGRAM'
literal 1 30000
literal 2 4294967295
jump 1
add 1 1 2
nonzero 1 3 2
is-fix 1 4 1
return 1
jump 5
jump 6
jump 3
PROGRAM
fuel=$(./experiment --fix 0 "$changed")
printf '%s\n' "$fuel" | grep -Fx 'fixnum replay: result 0.00, add tag checks 60000 -> 60000, new versions 0'

# Build-time templates are reusable IR with symbolic register indices.
sed -n '/^define .*@template_add_1_1(/,/^}/p' templates.ll | grep -Eq '[[:space:]]add i(32|64)'
sed -n '/^define .*@template_add_2_2(/,/^}/p' templates.ll | grep -Eq '[[:space:]]fadd double'

# Float facts flow across ordinary edges and across a call and its return.
cat > "$changed" <<'PROGRAM'
is-real 0 1 2
literal 1 3
add 2 0 1
return 2
literal 1 3
add 2 0 0
add 3 0 1
add 4 1 0
add 4 2 4
call 4 1 4 3
add 1 1 1
return 1
return 0
PROGRAM
typed=$(./experiment --dump-ir "$changed")
for variant in 0_1 2_2 2_1 1_2; do
    printf '%s\n' "$typed" | grep -Fx "use template_add_$variant"
done
printf '%s\n' "$typed" | grep -F 'real via left: result 21.00, add tag checks 8 -> 0,'
./experiment --whole-block "$changed" | grep -F 'real via left: result 21.00, add tag checks 8 -> 0,'
