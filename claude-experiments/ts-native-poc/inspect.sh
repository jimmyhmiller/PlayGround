#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
backend=${BACKEND_COIL:-"$root/../coil/build/bin/coil"}
objdump=${OBJDUMP:-llvm-objdump}

cd "$root/native"
"$backend" emit-obj build/generated.coil --lib --release --backend native -o build/kernel.o
DECLARATIVE_SHOW=ts_poc_packed "$backend" build --release --backend native -o build/inspect > build/kernel-cir.txt
"$objdump" --disassemble-symbols=_ts_poc_packed build/kernel.o > build/packed.s

cd "$root/baseline"
mkdir -p build
"$backend" build --release --backend native -o build/emit
build/emit
"$objdump" --disassemble-symbols=_ts_poc_baseline build/baseline.o > build/baseline.s
awk '/^[[:space:]]*[[:xdigit:]]+:/ { print $2 }' build/baseline.s > build/baseline.words
awk '/^[[:space:]]*[[:xdigit:]]+:/ { print $2 }' "$root/native/build/packed.s" > build/generated.words
test -s build/baseline.words
test -s build/generated.words
diff -u build/baseline.words build/generated.words
printf '%s\n' 'Generated packed loop and direct CIR baseline have identical instruction words.'
