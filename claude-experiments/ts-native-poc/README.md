# JavaScript and TypeScript to native through Coil

This compiler builds a single-file JavaScript or TypeScript subset into a native executable. It reuses the parser and lexical scope rules from high-level-lang, and has both a generic tagged-value path and a guarded numeric-reduction specialization.

## Build and run

```sh
./build.sh
./compile.sh benchmarks/sum.js native/build/sum-js
./compile.sh benchmarks/sum.ts native/build/sum-ts
./compile.sh --no-specialize benchmarks/sum.js native/build/sum-js-generic
./native/build/sum-js
./verify.sh
./inspect.sh
```

Each benchmark executable prints `91620376576`. The array construction, both loops, and output are compiled from the benchmark source. `--no-specialize` disables function specialization while using the same generic runtime and array representation. Run `build/ts-native-poc benchmarks/sum.js` to inspect generated Coil. Coil lowers it to CIR and emits the native executable.

`./verify.sh` uses Node as a reference for the programs in the supported subset. It also checks the original kernel PoC. `./inspect.sh` requires `llvm-objdump` and compares the original generated packed kernel with the hand-written CIR baseline. The two kernels have identical instruction words. The original lowering can be inspected with `build/ts-native-poc --kernel examples/sum.ts`.

## Frontend and runtime

- [src/js.syntax](src/js.syntax) parses JavaScript and TypeScript, retaining annotation spans on supported declarations. [src/js.scopes](src/js.scopes) resolves references to lexical bindings.
- [src/program.rules](src/program.rules) lowers the bound program to a structured control-flow IR, then emits Coil. The generic path uses explicit operations for numeric coercion, reads, writes, property access, calls, branches, and returns.
- [native/js.coil](native/js.coil) owns array storage for the lifetime of a program. Appending numbers keeps an array packed. Appending a Boolean, null, undefined, or an array transitions that same object to tagged storage, visible through aliases. Array literals with holes start in tagged storage once the first hole is encountered.
- [src/types.facts](src/types.facts) and [src/lower.rules](src/lower.rules) choose the optional packed implementation for supported counted numeric reductions. An annotation or numeric usage can nominate it. The recognized loop supplies the bounds and layout stability conditions, and numeric facts check its expressions. The generated function checks the array's actual layout before it calls the packed kernel. All other functions lower through the generic path.

[tests/runtime-layout.js](tests/runtime-layout.js) calls the same compiled function with different layouts selected by the process arguments. It tests a packed append and an alias-triggered transition to tagged storage. Both the generic and specialized executables agree with Node.

## Supported subset

Top-level functions with named parameters and direct calls, `let` and `const`, lexical blocks, assignments, `if`, `while`, `for`, and `return`. Values include numbers, booleans, null, undefined, and arrays. The supported array operations are literals, numeric indexed reads, `length`, and single-value `push`. The host provides single-value `console.log` for supported primitives and `process.argv.length`. Primitive arithmetic supports `+`, `-`, `*`, `/`, `<`, and `&`. Supported TypeScript annotations and assertions use JavaScript runtime semantics.

Closures, modules, strings as runtime values, arbitrary property access, prototype mutation, general object coercions, catchable exceptions, and a complete TypeScript checker are outside this slice. Unsupported syntax is reported during compilation. Unsupported runtime operations produce an error. Heap allocation uses a program-lifetime arena.

## Toolchains

The frontend defaults to `coil` on PATH, verified with build `c192f40418f1`. The native stage defaults to `../coil/build/bin/coil`, verified with build `c82910a0c06c` from the local checkout. Override either with `FRONTEND_COIL` or `BACKEND_COIL` using an absolute executable path.

The source grammar and scope rules started from high-level-lang commit `79d1ef0be5c3510416113de10b20a428c756e7cd`. [vendor/hl](vendor/hl) contains the reader package and its source dependencies from the `hl` repository at commit `534d1979e5ce205fec59eaa2fc68477434e878fd`.

## Whole-program sum of squares

Apple M2 Max, nine Hyperfine samples per command after three warmups. The programs initialize 65,536 values, make 1,024 passes, and print the checksum. Times include process startup, source-level array construction, and the full workload, and exclude AOT compilation. The Hopc and Scriptc binaries were rebuilt from these benchmark sources in the earlier comparison.

| Build | Mean wall time | Standard deviation |
|:--|--:|--:|
| JavaScript, specialized | 65.7 ms | 0.3 ms |
| TypeScript, specialized | 65.8 ms | 0.3 ms |
| JavaScript, generic | 1,412 ms | 85 ms |
| Hopc JavaScript, `-O3` with Bigloo `-safe` | 173.8 ms | 1.3 ms |
| Scriptc 0.5.2, typed | 64.8 ms | 0.4 ms |
| Node 26.5.0, JavaScript | 134.9 ms | 10.0 ms |

```sh
hyperfine --warmup 3 --runs 9 \
  './native/build/sum-js' './native/build/sum-ts' './native/build/sum-js-generic' \
  'node benchmarks/sum.js'
```

The packed kernel in the whole-program JavaScript executable contains the same twelve ARM64 instructions as the direct CIR baseline. In the runtime-layout fixture, inspection shows a call to the representation check and separate calls to the packed and generic kernels. [Whole-program timings](native/build/whole-program-performance.md) · [Packed assembly](native/build/full-sum-packed.s) · [Runtime dispatch assembly](native/build/runtime-layout-dispatch.s)
