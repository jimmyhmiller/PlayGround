#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
frontend=${FRONTEND_COIL:-coil}
backend=${BACKEND_COIL:-"$root/../coil/build/bin/coil"}
cd "$root"
mkdir -p build native/build
"$frontend" build --release --backend native -o build/ts-native-poc
generated=$(mktemp "$root/native/build/generated.XXXXXX")
trap 'rm -f "$generated"' EXIT
build/ts-native-poc --kernel examples/sum.ts > "$generated"
mv "$generated" native/build/generated.coil
cd native
"$backend" build --release --backend native -o build/bench
