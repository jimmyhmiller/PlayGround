#!/bin/sh
set -eu

mode=
if [ "${1:-}" = "--no-specialize" ]; then
    mode=$1
    shift
fi

if [ "$#" -ne 2 ]; then
    printf '%s\n' 'usage: ./compile.sh [--no-specialize] INPUT.js|INPUT.ts OUTPUT' >&2
    exit 64
fi

root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
backend=${BACKEND_COIL:-"$root/../coil/build/bin/coil"}
input=$(realpath "$1")
case "$2" in
    /*) output=$2 ;;
    *) output=$PWD/$2 ;;
esac
mkdir -p "$root/native/build"
generated=$(mktemp "$root/native/build/program.XXXXXX")
trap 'rm -f "$generated" "$generated.coil"' EXIT
if [ -n "$mode" ]; then
    "$root/build/ts-native-poc" "$mode" "$input" > "$generated"
else
    "$root/build/ts-native-poc" "$input" > "$generated"
fi
mv "$generated" "$generated.coil"
cd "$root/native"
"$backend" build "$generated.coil" --release --backend native -o "$output"
