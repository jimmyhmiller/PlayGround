#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$root"
./build.sh
native/build/bench test
for mode in direct guarded generic; do
    [ "$(native/build/bench "$mode")" = 91620376576.0 ]
done

check_program() {
    ./compile.sh "$1" "native/build/$2"
    [ "$("native/build/$2")" = "$3" ]
}

check_program examples/proven.ts proven 30
check_program examples/mixed.js mixed 14
check_program tests/changed-reduction.ts changed 8
check_program tests/annotation-is-not-proof.ts hole NaN

build/ts-native-poc --kernel examples/proven.ts > native/build/proven.coil
build/ts-native-poc --kernel tests/annotation-is-not-proof.ts > native/build/hole.coil
grep -q 'Entry call: packed layout proved through local bindings' native/build/proven.coil
grep -q 'Entry call: generic layout' native/build/hole.coil

for name in mutation unsafe-add nested-unsafe-add; do
    if build/ts-native-poc --kernel "tests/$name.ts" > "native/build/$name.log" 2>&1; then
        printf 'unexpectedly accepted %s\n' "$name" >&2
        exit 1
    fi
done
grep -q 'expected a distinct const' native/build/mutation.log
grep -q 'can be non-numeric' native/build/unsafe-add.log
grep -q 'can be non-numeric' native/build/nested-unsafe-add.log
printf '%s\n' 'All proof, fallback, rejection, and checksum checks passed.'

# The full .js and .ts sources exercise the same compiler entry as other programs.
node_bin=${NODE:-node}
expected=$("$node_bin" benchmarks/sum.js)
[ "$expected" = 91620376576 ]
for extension in js ts; do
    ./compile.sh "benchmarks/sum.$extension" "native/build/sum-$extension"
    ./compile.sh --no-specialize "benchmarks/sum.$extension" "native/build/sum-$extension-generic"
    [ "$("native/build/sum-$extension")" = "$expected" ]
    [ "$("native/build/sum-$extension-generic")" = "$expected" ]
done

./compile.sh tests/runtime-layout.js native/build/runtime-layout
./compile.sh --no-specialize tests/runtime-layout.js native/build/runtime-layout-generic
for binary in native/build/runtime-layout native/build/runtime-layout-generic; do
    [ "$("$binary")" = "$("$node_bin" tests/runtime-layout.js)" ]
    [ "$("$binary" mixed)" = "$("$node_bin" tests/runtime-layout.js mixed)" ]
done
build/ts-native-poc tests/runtime-layout.js > native/build/runtime-layout.coil
grep -q 'js/packed-array?' native/build/runtime-layout.coil
build/ts-native-poc --no-specialize tests/runtime-layout.js > native/build/runtime-layout-generic.coil
if grep -q 'js/packed-array?' native/build/runtime-layout-generic.coil; then
    printf '%s\n' 'generic build unexpectedly contains a packed dispatch' >&2
    exit 1
fi
printf '%s\n' 'Full benchmark and runtime-layout checks agree with Node.'

./compile.sh tests/control-flow.js native/build/control-flow
"$node_bin" tests/control-flow.js > native/build/control-flow.expected
native/build/control-flow > native/build/control-flow.actual
diff -u native/build/control-flow.expected native/build/control-flow.actual
printf '%s\n' 'Control flow, lexical shadowing, evaluation order, and numeric edge cases agree with Node.'
