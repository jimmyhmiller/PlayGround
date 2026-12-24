# Coil compiler rewrite

An all-Coil compiler rewrite using LLVM. Public `build`, `run`, source-only
`check`, file/project `test`, `fmt`, `balance` and `edit` share the command and
project infrastructure. Public help, version/stdlib-path discovery, `doc`,
`namespace` and `namespaces` are also implemented. Code-signed entries,
registered transforms/checkers and native source readers use retained source
and semantic sessions.

The checked-execution checkpoint `5ec9c72` passes 1,099 groups across 131 files
with zero failures. Its full validation froze 469 source/test files and 223
bundled Coil dependencies. A final EOF-only formatting cleanup is recorded
separately; normal public O2 self-builds before and after it are byte-identical,
with caches and prebuilt units disabled. Fourteen focused suites pass 177 groups.
Strict comparisons include 59 information, 46 documentation, three SDK, 33
annotation/constant, 28 native-reader, four Brainfuck/JSON, 20 direct-reader and
122 formatter cases. Fifteen other CLI harnesses and three supplemental harnesses
retain their explicitly recorded differences. The 95-case Code-main corpus
remains 90 exact and 92 matching exit/stdout outcomes, with two documented original
correctness fixes. These bounded checks do not establish full compatibility.
Evidence is indexed in the `coil-rewrite` project pad and archived under
`build/code-main-checked-execution/v1`. Earlier checkpoints remain separately
scoped in `build/code-main-annotation-values/v1`, `build/code-main-public-cli/v1`
and `build/code-main-annotations/v1`.

Full drop-in compatibility remains unfinished. Open work includes remaining
public commands such as lint, provider/unit artifacts and the guide, broader SDK
and query contracts, reader transactions, target/debug/library modes, and
language/diagnostic gaps. Native helper validation now consumes proven annotation
publications without replaying their constant expressions. Public Code execution
now borrows the original completed model, typed bodies and constant snapshots;
its body effects match the original two evaluations, and reader statics retain
their command lifetime. The obsolete annotation-only copying path was removed.
Public artifact commands are under separate development and are not accepted here.
Public help text describes the compatibility target and does not implement every command or
flag it lists. All functionality, including the complete CLI and formatter,
takes priority before narrowing the work to speed. Native C inputs and selected
dependency links work; C object freshness reuse remains unfinished.

The verified local executable is `build/checked-code-prefix/bin/coil`, with its
matching `lib/coil` link. It does not replace the original compiler installation.
The compiler reuses the toolchain's generated namespace/path metadata; final
compiler LOC accounting must include that implementation dependency.

For an installed rewrite binary with its matching `lib/coil` directory:

```sh
coil build -O2
coil run -- argument
coil check
coil doc coil.arraylist
coil namespace coil.primitive --search alloc
```

The final requirements remain full compatibility, 10× faster uncached compilation
at equivalent optimization, at most half the compiler source lines, minimal memory,
and equivalent generated-program speed. All acceptance gates remain open; current
functional checks make no new performance claim. Development benchmarks that use
`bootstrap-build` are explicitly scoped backend regressions, not public-CLI
acceptance measurements. Older implementation notes follow.

See [architecture and acceptance](docs/architecture.md).

Public CLI differential checks accept `--reference`, `--candidate`, and
`--output` paths: `tests/cli_native.py`, `tests/cli_check.py`, and
`tests/cli_native_providers.py`. Their JSON reports preserve diagnostics, file
changes, provider effects and generated-program behavior. The latter two retain
explicit known discrepancies; their reported match counts do not count those
cases as passing. Existing formatter and balance/edit checks are in
`tests/cli_fmt.py`, `tests/cli_tools.py`, and the corresponding I/O scripts.


```sh
coil test tests/syntax.coil --debug-checks
```

`src/lexer.coil` streams tokens into the flat syntax tree in
`src/syntax.coil`, without retaining a token array. String scratch storage is
recycled per token. Numeric values and decoded string bytes are retained in
compact pools; reader prefixes become canonical lists with synthetic symbol
heads. General expansion and complete expression checking remain unfinished.

Validation includes 32,768 lexical differential cases, 7,776 structural cases
with exact diagnostics, 10,000 nested lists, and bounded scratch allocation
across 10,000 string literals. The corpus comparator checks canonical topology,
source spans and every scalar payload against the production reader.

```sh
coil test tests/lexer.coil --debug-checks
coil test tests/values.coil --debug-checks
mkdir -p build
coil build tests/corpus_reader.coil -o build/reader-corpus --debug-checks
rg --files -0 ../coil/src ../coil/tests -g '*.coil' | xargs -0 build/reader-corpus
```

The corpus command checks whatever original checkout is supplied at that path;
it does not pin a compatibility or performance baseline.

Name interning and direct declaration collection are available as internal
modules. IDs survive growth; declaration lookup separates modules and retains
same-name candidates. Forms requiring later processing remain recorded as
source sites, including macro calls and imports.

The name interner also supports distinct generated identities keyed by spelling,
scope and definition module. Scoped IDs share spelling bytes and stay out of
ordinary name lookup; their index is allocated only when first needed. Declaration
collection, aliases, exports, type/value lookup and macro selection retain these
identities. Exact introduced binders take precedence over definition-site free
globals. Datum declaration names enter the caller namespace. Top-level calls
publish declaration groups before runtime expression expansion. Function and
foreign headers and nominal fields can wait for generated types. Generic
metadata, fully demand-driven preparation and generated imports remain unfinished.

```sh
coil test tests/names.coil --debug-checks
coil test tests/declarations.coil --debug-checks
```

`rewrite.sources` owns source buffers and paths, retains successful and failed
reads, resolves stable file/node sites, and indexes line starts for diagnostics.
Loaders can transfer an existing buffer to avoid copying source bytes.

```sh
coil test tests/sources.coil --debug-checks
coil test tests/source_declarations.coil --debug-checks
```

Module discovery tracks the module active at each form, including multiple
modules in one file. Import metadata supports selection, exclusion, ordered
renaming and reexports. Declaration collection uses those per-form module IDs.
Manifest policy and complete semantic binding resolution remain unfinished.

```sh
coil test tests/modules.coil --debug-checks
coil build tests/module_corpus.coil -o build/module-corpus --debug-checks
rg --files -0 ../coil/src -g '*.coil' | xargs -0 build/module-corpus
```

Binding tables now resolve collected direct declarations through explicit
exports, aliases and renamed/transitive reexports. Local/import/core precedence,
ambiguity and cyclic reexports are covered by focused tests. Own-module full
qualification preserves private visibility and kind-specific local precedence.
Declaration aliases resolve one local hop to the target declaration's identity,
including through renamed reexports. Alias target existence awaits the later
post-expansion semantic check; alias diagnostic wording is not yet identical.
Generated and typed
semantic resolution remain incomplete.

```sh
coil test tests/bindings.coil --debug-checks
coil build tests/fixtures/imports -o build/import-oracle
coil build tests/fixtures/aliases -o build/alias-oracle --debug-checks
# build/import-oracle exits 42.
# build/alias-oracle exits 42 (type and function aliases through a facade).
# coil check tests/fixtures/imports/hidden.coil must fail (private declaration).
```

Namespace discovery and dependency loading now run through an inspection CLI.
It parses reachable sources, builds the module/declaration graph and binding
tables, and retains source-located failures. It does not compile programs yet.
Roots may be directories or individual `.coil` files. `--exclude` takes a basename;
automatic manifest/package/workspace policy remains to implement.

```sh
coil test tests/loader.coil --debug-checks
coil build -o build/rewrite --debug-checks
build/rewrite inspect tests/fixtures/imports/app.coil - tests/fixtures/imports
```

Discovery streams namespace headers without retaining candidate body buffers.
Prefix parsing is linear across completed top-level forms. A 2 MiB body fixture
requires at most 4 KiB from the reader during discovery. No whole-compiler
cold-build speedup is claimed from this partial frontend.

```sh
coil test tests/header_stream.coil --debug-checks
```

`rewrite.types` provides canonical structural type keys and parallel substitution
with stable IDs and shared unchanged subgraphs. Semantic type parsing/checking
and LLVM lowering are still unfinished.

```sh
coil test tests/types.coil --debug-checks
```

Written type annotations now parse into canonical IDs with scoped generic
parameters, constants, compound forms and written conventions. Nominal name
resolution binds struct/sum references, generic application heads and constant
references through session visibility and alias tables, rebuilding affected
canonical ancestors
with an explicit stack. Constant references retain declaration identities until
evaluation. Nominal headers borrow parameter/body node IDs and provide arity
checks for resolved applications. Unknown names and packs defer arity checking.
Parameter-kind metadata now distinguishes type and value parameters for direct
functions, structs and sums. Literal argument checks enforce integer ranges,
booleans and core Keyword identity; constant evaluation and missing scopes stay
pending. Trait bounds, conventions, constant evaluation, dynamic
descriptors, generated declarations and expression/type legality remain unfinished.
Canonical dotted module/member spellings also bind directly, including private
targets, matching the reference compiler. The corpus tool checks nominal/constant
binding, nominal arity and annotation syntax. It exits 1 for errors and 2 for
pending arity obligations; success does not imply complete semantic checking.
`rewrite.signatures` now collects direct, explicitly typed `defn` signatures
into a shared parameter pool. It retains body/convention syntax and records
positional-only, pack and macro-variadic parameters. The corpus runner consumes
this production collector; inferred signatures, bodies, conventions and ABI
lowering still need their semantic phases.

`rewrite.bodies` checks parameter references, immutable and mutable `let` bindings,
integer/boolean/float/string literals, type ascriptions, sequences, conditionals,
loops and direct monomorphic calls with scalar values or slice descriptors into
flat typed IR. Resolved `defprimitive` cast
opcodes support explicit numeric and raw-pointer conversions. Arithmetic, bitwise
operations, shifts and ordered numeric comparisons use resolved primitive opcodes
and shared literal type unification. Integer complement, zero counts, population
count and byte swap use LLVM integer operations/intrinsics. Rotates, high-half
multiplication and integer overflow predicates preserve width and signedness.
Scalar stack allocation and explicit loads/stores support raw pointers and
reference mutability checks; stores return canonical i64 zero. Scalar references
read implicitly in value contexts, and reference arguments preserve aliases or
spill values into entry-block slots as required. Scalar, slice and vector mutable initializers copy
values into independent slots; explicit borrows preserve aliases, and two-argument
`set!` assigns places. Calls share visibility/alias resolution with types.
Lexical scopes restore shadows without interning local names globally;
LLVM validates local initializer dominance before reusing SSA values.
Non-returning calls preserve `never` in the typed IR, terminate LLVM paths,
and omit terminated arms from conditional joins. Source after such calls is still
checked. Loops resolve lexical labels, `break` values and `continue` backedges;
exit PHIs receive only live predecessors, and scalar place/value joins read at
the break site. Labeled `block*` forms normalize to one-pass loops with implicit
tail breaks, preserving enclosing-loop targets for unlabelled control transfers. Void discards retain evaluation;
conditions accept bools and integers. Variadic `and`/`or` and unary `not` lower
to the same conditional IR with short-circuit evaluation. `rewrite.llvm_bodies` emits verified LLVM
control flow, PHI nodes and calls for this subset. A per-module prototype registry
supports forward and recursive calls. The shared source fixture produces
an executable returning 42 through the native build driver at optimization
levels 0 and 2, as well as through the independent original compiler.
Generic/indirect/named calls, method fallback, aggregate mutation, general coercions,
ownership, aggregates, metaprograms
and complete ABI lowering remain unfinished.

```sh
coil test tests/type_reader.coil --debug-checks
coil test tests/type_resolver.coil --debug-checks
coil test tests/nominal_headers.coil --debug-checks
coil test tests/parameter_kinds.coil --debug-checks
coil test tests/signatures.coil --debug-checks
coil test tests/bodies.coil --debug-checks
coil test tests/local_scopes.coil --debug-checks
coil test tests/llvm_bodies.coil --debug-checks
coil build tests/type_corpus.coil -o build/type-corpus --debug-checks
build/type-corpus ../coil/src/compiler/main.coil ../coil/src ../coil/src/compiler/prelude.coil
# Add --bodies to measure the explicitly supported body subset (exit 2 if incomplete).
```

LLVM type lowering now uses the LLVM C API directly from Coil. It handles
resolved scalar/pointer/slice/array/vector keys and structural function signatures,
rejecting unresolved types. Default nominal storage is prepared by the native
layout provider; ownership and complete ABI handling remain unfinished. `llvm-config` must be available.

```sh
coil test tests/llvm_types.coil --debug-checks
```


The native build command uses LLVM target data to select pointer width, sets the
module triple/layout, runs the requested LLVM default optimization pipeline and
emits an object through the LLVM C API. Only the final system-linker driver is a
child process; no Clang IR compilation or original compiler is used by this path.
Each invocation owns a fresh compilation session. Currently registered native
architectures are AArch64 and X86; validation has run locally on this Mac.

```sh
coil build -o build/rewrite --debug-checks
build/rewrite bootstrap-build tests/fixtures/bodies/main.coil - tests/fixtures/bodies/main.coil -o build/body-direct -O2
build/rewrite bootstrap-build tests/fixtures/native_driver/main.coil - tests/fixtures/native_driver -o build/modules-direct -O0
# Both executables exit 42.
build/rewrite bootstrap-build tests/fixtures/native_driver/main.coil - tests/fixtures/native_driver -o build/modules.o --emit-object -O2
cc build/modules.o -o build/modules-from-object
```

Backend-development syntax: `rewrite bootstrap-build ENTRY CORE ROOT... -o OUTPUT [-O0|-O1|-O2|-O3]
[--emit-object] [--cc PROGRAM] [--exclude BASENAME]`. Optimization defaults to 2;
`-` explicitly requests no core module. Roots/core discovery use the existing
loader policy. This internal command bypasses project manifests; public `build` interprets them. Unsupported foreign
ABI shapes, explicit conventions, metaprograms and other unfinished semantic
forms are rejected by this build path. Native entry currently
requires exactly one language-level `main` in the entry file, returning i32,
u32, i64, u64 or never. It may take no parameters, a 32/64-bit integer argc, or
argc followed by `(ptr (ptr i8))` / `(ptr (ptr u8))` argv. Other entry shapes
remain unsupported. Object-only output is the executable's
intermediate object, rather than a complete library/export facility.

Output is built inside an exclusive sibling directory and published by rename,
so a failed build or link preserves an existing output file. Linker arguments
are passed directly without a shell. Checked body IR is freed after each
function is emitted. These are implementation/functional checks; complete
compatibility, fair whole-build speed, compiler memory/LOC and generated-program
performance remain unproven.

```sh
coil test tests/llvm_target.coil --debug-checks
coil test tests/compiler.coil --debug-checks
coil test tests/artifacts.coil --debug-checks
```


Fixed-arity `extern` declarations now use their default C convention. Parameter
vectors contain types without binders, and `:as` selects a linker-symbol string.
The supported foreign ABI shapes are i32/u32/i64/u64, f32/f64 and raw pointers,
plus void/never results. Narrow integers, bool, references, aggregates, C varargs
and explicit calling-convention expressions still need their ABI/semantic phases.
Explicit conventions are retained for later resolution rather than guessed from
source spelling. Compatible declarations of one linker symbol share a prototype;
incompatible prototypes and conflicting noreturn contracts reject the build.

```sh
# The fixture includes abs/llabs, fabs/fabsf, memset, srand and an untaken abort.
build/rewrite bootstrap-build tests/fixtures/foreign/main.coil - tests/fixtures/foreign/main.coil -o build/foreign-direct -O0
# Exits 42; -O2 and an independent original build also exit 42.
```

Signature inspection now includes foreign declarations and their annotations.
The body corpus reports defined functions separately and skips foreign declarations
when counting checked/unsupported bodies.


The public C `main(i32, ptr) -> i32` is now an adapter calling the internal
language-level function. It widens argc without inventing upper bits, forwards
argv directly and converts a returning word-sized exit status to C int. A never
entry remains non-returning. Source calls and recursion use the ordinary language
signature, so they do not re-enter the process adapter. Argument strings are
borrowed from the operating system without copying.

```sh
build/rewrite bootstrap-build tests/fixtures/entry/argv.coil - tests/fixtures/entry/argv.coil -o build/entry-argv -O2
build/entry-argv one 'two with spaces'
# Exits 42. The fixture uses the documented argc/argv form and an i64 status.
coil test tests/llvm_entry.coil --debug-checks
```


Text literals now use the original compiler's concrete types: `c"text"` is
`(ptr i8)`, and `"text"` is `(slice u8)`. Both use private static constant backing
bytes with an added NUL terminator; ordinary strings also carry their decoded byte
length, including embedded NULs and excluding the added terminator. Immutable
slice descriptors can pass through bindings, calls, returns, branches and loops.
They do not implicitly become C pointers. Slice/vector references and mutable
storage use ordinary places; nominal storage, aggregate foreign ABI and
library slice methods still need their remaining phases.

Body IR borrows the immutable decoded syntax pools through LLVM emission, which
copies literal data into its own constants. This avoids another frontend literal
copy and keeps the per-expression IR record at 24 bytes. Equal literal occurrences
retain distinct address-significant globals, matching the original backend.
Unreachable later expressions do not materialize literal globals.

```sh
build/rewrite bootstrap-build tests/fixtures/strings.coil - tests/fixtures/strings.coil -o build/strings-direct -O2
# This fixture exits 42 and matches the original's stdout byte-for-byte,
# including quotes, newlines and an embedded NUL written through the C API.
```

Ordinary string operations (`len`, `data`, etc.) remain library/method work;
this path does not substitute builtins based on their names. The native path is
validated locally with LLVM 23.1.3; full compatibility and acceptance remain open.

LLVM IR primitives use the template/module builder in
`src/llvm_template.coil`. It handles typed operand placeholders and hoisted
declarations, with generated helpers checked by LLVM's parser and verifier:

```sh
coil test tests/llvm_template.coil --debug-checks
```

Source expressions resolving to a `defprimitive` with opcode `:llvm-ir` now
check and emit through this path. Scalar values, scalar references, slice
descriptors and vectors are supported. Operands synthesize their own types and
preserve reference pointers; source `void`/`never` results and void operands reject.

`src/llvm_helpers.coil` now parses, verifies, interns and links these helper
modules within one compilation. Identical substituted modules share a definition;
parse/verifier errors preserve the destination, and link errors return owned
diagnostics and stop further use of the affected compilation module. Native O0
and O2 helper checks match an independent original build (exit 42):

```sh
coil test tests/llvm_helpers.coil --debug-checks
```

Body IR retains a template range in the borrowed decoded-text pool. A lazily
created helper registry is shared across function emission and freed before the
module. Terminating operands stop evaluation before creating helpers or later
literal globals. Helper errors carry source sites and owned LLVM diagnostics.
Vectors can flow through value and reference bindings, calls, branches and loops.
Their foreign ABI remains unsupported.

```sh
build/rewrite bootstrap-build tests/fixtures/llvm_ir.coil - tests/fixtures/llvm_ir.coil -o build/llvm-ir -O2
# Exits 42 and prints "LLVM templates", matching the original compiler.
```

Generic methods and metaprograms remain unfinished. Array parameters now preserve
the original's implicit readonly-reference semantics; nominal aggregates and
ownership still need their remaining phases. Full compatibility and performance
gates remain open.


Slice descriptors and vectors now support mutable locals, readonly/mutable
references, explicit stack allocation and loads/stores. Bare initializers copy;
explicit `(mut place)` initializers alias with the binder's permissions. A value
load is a snapshot, while passing an explicit load to a readonly reference
parameter lends its original place, matching the original compiler. Mutable
arguments still require explicit intent, and immutable references cannot write.
Memory instructions use byte alignment, including unaligned aggregate pointers.
Loop-local slots live in the entry block and initialize on the live binding path.

```sh
build/rewrite bootstrap-build tests/fixtures/value_places.coil - tests/fixtures/value_places.coil -o build/value-places -O2
# Exits 42, matching the original: copies, aliases, borrows, snapshots,
# repeated initialization, vector storage and unaligned accesses.
```

Nominal aggregate places and plain-data values are also supported. Ownership
and foreign aggregate ABI remain unfinished.


Arrays with currently lowerable, non-owning elements now support places and
internal calls/returns. Source signatures retain their array types; body parameters
and plain-array call arguments become readonly references. Immutable bindings of
existing array places remain views, mutable bare bindings copy, and fresh array
values receive their own slots. LLVM IR operands therefore see the same array
places or values that the original exposes.

```sh
build/rewrite bootstrap-build tests/fixtures/array_places.coil - tests/fixtures/array_places.coil -o build/array-places -O2
# Exits 42: parameter views, copies, nested/zero-length arrays,
# recursion and a 1,024-byte returned array, matching the original.
```

Array literals and array-to-slice borrows are now supported for the current value
types. Library indexing methods, affine element ownership and foreign aggregate
ABI remain unfinished. The array-place fixture uses LLVM IR constructors; the literal fixture
below exercises ordinary source syntax.


Runtime array literals infer their first element's value type or use an expected
array/slice element type. Empty literals require that context. Inferred reference
elements copy values; explicitly requested reference elements keep exact reference
types. Context flows through `do`, conditionals and loops at call boundaries.
Array values, array references, and pointers to arrays borrow as slices. Explicit
array loads lend their original addresses when borrowed, avoiding temporary copies.

```sh
build/rewrite bootstrap-build tests/fixtures/array_literals.coil - tests/fixtures/array_literals.coil -o build/array-literals -O2
# Exits 42, matching the original: widths, nested/empty arrays,
# reference elements, snapshots, evaluation order and borrowed slices.
```

Literal lowering builds one constant base and inserts only runtime-valued
fields. Type-argument vector disambiguation follows the original parser; complete generic
inference and metaprograms still require their remaining phases.


The raw `:index` primitive forms unchecked addresses from pointers and references.
It preserves reference permissions, indexes fixed-array elements, and reads a
held pointer before evaluating the index. Indices must coerce to signed i64.
A reference to a slice indexes descriptor headers; use its data pointer for
raw element addresses. Library indexing methods and bounds checks remain unfinished.

```sh
build/rewrite bootstrap-build tests/fixtures/index.coil - tests/fixtures/index.coil -o build/index -O2
# Exits 42: nested arrays, mutation, pointer evaluation order and slice headers.
```


Explicit generic calls now reach native compilation through declaration instances.
Checked templates preserve pre-substitution decisions, and an iterative queue
handles nested, recursive and mutually recursive instances. Type arguments use
the original call-vector disambiguation; for example `(identity [i64] 42)`.

```sh
build/rewrite bootstrap-build tests/fixtures/generic_calls.coil - tests/fixtures/generic_calls.coil -o build/generic-calls -O2
# Exits 42, matching the original: nested instances, recursion, mutable refs,
# generic stack storage, type/constant arguments and array stride.
```

Complete inference, constraints, packs, runtime uses of constant parameters,
affine ownership and metaprograms remain unfinished.


A bare generic `T` instantiated as a copyable array retains value semantics:
its argument is copied before later arguments can mutate the source. Declared
array parameters and explicit references keep their existing borrowing behavior.

```sh
build/rewrite bootstrap-build tests/fixtures/generic_array_values.coil - tests/fixtures/generic_array_values.coil -o build/generic-array-values -O2
# Exits 42, matching the original: copying versus borrowing, evaluation order,
# forwarding, and nested, empty and larger array values.
```


Generic calls can also infer type and extent arguments from result context and
synthesized operands, for example `(identity 42)` or `(read-first pointer)`.
Typed operands constrain numeric literals before their defaults are used.
Pointer/reference distinctions and array-to-slice borrowing remain part of
inference; normal coercion still checks widths, ranges and permissions.

```sh
build/rewrite bootstrap-build tests/fixtures/generic_inference.coil - tests/fixtures/generic_inference.coil -o build/generic-inference -O2
build/rewrite bootstrap-build tests/fixtures/generic_array_inference.coil - tests/fixtures/generic_array_inference.coil -o build/generic-array-inference -O2
# Both exit 42 and match the original at O0/O2.
```

Arguments that need a later peer's type are deferred and retried under the
inferred parameter type. This covers `(second (zero) typed-value)`, nested calls
and contextual empty arrays. Failed attempts restore checker state; runtime
arguments still execute once in source order.

```sh
build/rewrite bootstrap-build tests/fixtures/deferred_inference.coil - tests/fixtures/deferred_inference.coil -o build/deferred-inference -O2
# Exits 42 and prints A then B once, matching the original at O0/O2.
```

Trait constraints, packs, method inference and function values remain unfinished.

Nominal field schemas are collected separately for upcoming struct/sum layout
and expression checking. The collector resolves 3,870 fields across 826 nominal
definitions in the loaded original compiler source graph and binds generic field
types through shared canonical substitution. This does not yet enable native
struct constructors, sum matching or aggregate ownership. Pointer/reference field
access is supported as described below.

```sh
coil build tests/nominal_corpus.coil -o build/nominal-corpus --debug-checks
build/nominal-corpus ../coil/src/compiler/main.coil ../coil/src ../coil/src/compiler/prelude.coil
```

The nominal corpus also checks finite storage dependencies. It currently proves
596 nongeneric roots finite and leaves 214 pending (exit 2), with no dependency
errors. The iterative graph detects inline cycles through structs, sums and
arrays while permitting recursive pointers and slices. Custom layouts remain unfinished.

The target layout library now lowers default C structs and reference-style sums
into structural LLVM storage types keyed by canonical nominal identities,
including generic fields and recursive
pointers. Its native corpus produces 563 nongeneric layouts and leaves 247
pending. The compiler driver accepts supported nominal declarations for layout
queries, field places and plain-data nominal loads/copies/stores/returns.
Sum matching and ownership integration remain unfinished.

```sh
coil build tests/native_layout_corpus.coil -o build/native-layout-corpus --debug-checks
build/native-layout-corpus ../coil/src/compiler/main.coil ../coil/src ../coil/src/compiler/prelude.coil
```


`sizeof`, `alignof` and `offsetof` now use target layouts in native builds,
including resolved primitive aliases and generic queried types. Queries resolve
after specialization to i64 constants. Unsupported layouts and invalid fields
fail before object publication.

```sh
build/rewrite bootstrap-build tests/fixtures/layout_queries.coil - tests/fixtures/layout_queries.coil -o build/layout-queries -O2
# Exits 42 and prints layouts, matching the original at O0/O2.
```


Native builds now support struct field addresses via the `:field` primitive and
scalar/view access through `(.field base)`. Stack-allocated structs, embedded
structs, pointer-valued fields, generic structs and arrays of structs retain
their pointer/reference permissions. Plain nominal parameters now use readonly
views, including generic struct parameters. Plain-data nominal copies, returns and named struct constructors now work;
ownership remains unfinished.

```sh
build/rewrite bootstrap-build tests/fixtures/struct_places.coil - tests/fixtures/struct_places.coil -o build/struct-places -O2
# Exits 42 and prints base once, matching the original at O0/O2.
```


Plain nominal parameter views preserve caller storage, including through
forwarded and nested field arguments. Specialized bare generic `T` parameters
retain a copy contract and use private storage rather than becoming views
implicitly.

```sh
build/rewrite bootstrap-build tests/fixtures/nominal_views.coil - tests/fixtures/nominal_views.coil -o build/nominal-views -O2
# Exits 42, matching the original at O0/O2.
```

The fixture covers ordinary struct parameters, a generic struct parameter, an
unused sum parameter, forwarding, nested field views and observing a mutation
performed by a later argument. The subsequent value-ABI work resolves the
38 nominal conversions exposed by these readonly parameter views.


Plain-data nominal values now support whole loads/stores, mutable copies, value
returns and specialized bare-T value parameters. Dot syntax reads a value in
expression contexts and preserves the field address in place contexts.
Immutable aggregate bindings keep existing reference initializers as views;
mutable bindings copy, while fresh aggregate values receive their own storage.

```sh
build/rewrite bootstrap-build tests/fixtures/nominal_values.coil - tests/fixtures/nominal_values.coil -o build/nominal-values -O2
# Exits 42, matching the original at O0/O2.
build/rewrite bootstrap-build tests/fixtures/nominal_llvm_ir.coil - tests/fixtures/nominal_llvm_ir.coil -o build/nominal-llvm-ir -O2
# Exits 42. The original compiler has a separately reported nominal LLVM operand bug.
```

The value fixture covers small, large and empty structs, sum copies, generic
returns, arrays of structs, nested fields, copied array fields, independent
mutable locals and snapshots before a later argument mutates the source. The
LLVM fixture covers nominal values, nested aggregate arrays, sums and empty
structs crossing helper boundaries. Canonical type IDs retain language identity
even when LLVM shares a structural storage type.

All 291 tests across 36 files pass with debug checks. The typed compiler-source
corpus checks 1,355 bodies, with 8,039 unsupported and zero conversions or source
errors. Sum matching, ownership,
metaprograms/JIT and self-hosting
remain incomplete. Full compatibility and fair performance/size/memory acceptance
gates remain unverified.


Named default struct construction is supported, including generic constructors
with explicit arguments, an expected nominal type or arguments inferred from
their field types. Every
field must appear exactly once. Expressions evaluate in source order even when
field names are reordered. The `:zeroed` primitive produces zero-initialized
supported values, including generic aggregates and empty structs.

```sh
build/rewrite bootstrap-build tests/fixtures/struct_constructors.coil - tests/fixtures/struct_constructors.coil -o build/struct-constructors -O2
# Exits 42 and prints tick twice, matching original O0/O2.
```

Constructor selectors share the operand pool without enlarging 24-byte IR nodes
or 44-byte checker frames. Tests include a 1,000-field reversed constructor,
deferred generic peers, invalid/duplicate selectors and canonical field types.
The full suite passes 297 tests in 37 files. The typed source corpus checks
1,465 bodies, with 7,929 unsupported and zero conversions/source errors.
Sum matching and ownership remain unfinished.


Constructor inference shares the scoped function solver and infers array element
types and constant extents. It preserves the original constructor rules:
unspecified numeric literals contribute their default type, and unresolved
generic field calls need explicit context. Function-call numeric defaults and
deferred arguments keep their existing behavior.

```sh
build/rewrite bootstrap-build tests/fixtures/constructor_inference.coil - tests/fixtures/constructor_inference.coil -o build/constructor-inference -O2
# Exits 42 and prints first, peer, peer, peer; matches original at O0/O2.
```

The fixture checks nested inference, caller type/constant parameter scopes,
array extent inference, source-order field snapshots, reversed named fields and
a constructor used as the successful peer of a deferred generic function call.
The frozen compiler-source corpus remains at 1,465 typed bodies, 7,929
unsupported and zero conversions/source errors. This is not self-hosting or
performance acceptance evidence.


Default sum variants now resolve through imports, renames and declaration
aliases. Constructors support positional or named payloads, explicit/expected
generic arguments, field inference and empty variants. Variant ordinals remain
source ordered; reordered named fields evaluate in source order. Type and
variant names may coexist, including a variant named after its sum.

```sh
build/rewrite bootstrap-build tests/fixtures/sum_constructors.coil - tests/fixtures/sum_constructors.coil -o build/sum-constructors -O2
# Exits 42 and prints tick twice; matches original O0/O2.
```

The fixture checks tags, padded integer fields, f32 and pointer payloads, nested
structs, arrays, generic empty variants and declaration aliases. Native validation
checks the selected variant and canonical field types before emission. Only the
tag and active payload fields are initialized; inactive payload and padding
remain unspecified, matching original runtime construction.

All 301 tests across 38 files pass. The frozen compiler-source corpus now checks
1,495 bodies, with 7,899 unsupported and zero conversions or source errors. A
separate original bug involving a nonreturning constructor operand is recorded
in coil-bugs; rewrite O0/O2 builds compile that repro and exit 42. Sum matching,
overloaded variant resolution, ownership, full metaprogramming/JIT, self-hosting
and final compatibility/performance/size/memory acceptance remain unfinished.

The supported source subset can also execute in process through LLVM ORC:
open a `rewrite.llvm_jit.Session`, compile with `rewrite.compiler/jit!`, look up
`main`, invoke its C entry ABI, then close the session. Addresses borrow the
session lifetime. The compiler releases frontend tables before execution and
transfers the LLVM module/context without serialization or cloning. This is a
JIT backend foundation; Code macros and the rest of the metaprogram APIs still
need implementation.

```bash
coil test tests/llvm_jit_ownership.coil --debug-checks
coil test tests/llvm_jit.coil
```

The execution test runs without debug checks because the bootstrap compiler's
loaded-image check rejects valid ORC addresses (reported in coil-bugs). The
ownership/failure tests run with debug checks. Both paths share the same source
lowering and optimization pipeline as object builds.

For a native function without a process main, `compiler/jit-function!` accepts
its declaration ID and exports the selected signature as `rewrite.entry`.
Use its exact calling convention and parameter/result ABI. `Code` can cross
this boundary as a borrowed opaque pointer. Read-only Code primitives are
supported through an attached invocation; quote/hygiene and macro expansion
remain unfinished. Code and raw pointers remain distinct
source types, and CodeBuilder remains unsupported.


`rewrite.code` provides checked, borrowed access to admitted source syntax:
node tags, indexed children, integer/float bits and literal text. Keep its source
Store alive until the Code context closes. `llvm_jit/bind!` can bind borrowed
Coil host callbacks or data into an ORC session. The source-access integration
test uses an explicit context. Public read-only code-* primitives use
`code_runtime/attach!` to bind a borrowed invocation to the engine.

```bash
coil test tests/code.coil --debug-checks
coil test tests/code_jit.coil
```

The native execution test has the same documented bootstrap debug-callptr
limitation as `tests/llvm_jit.coil`.


Public read-only Code primitives now lower from resolved `defprimitive` opcodes:
list/symbol/integer/keyword/vector/float/string predicates, count, nth, symbol and
keyword text, integer values and float bits. Attach a `code_runtime.Invocation`
before compilation, reset it with `begin!` before execution, then inspect
`finish` after the native call. Keep the invocation, Code context and source
Store alive throughout execution; one invocation is active per engine.

The first fault returns through generated functions and parsed LLVM helpers
before later effects run. Guards preserve loop PHIs, invoke/callbr destinations,
computed block addresses and musttail forwarding. The first-child path borrows
the reader's existing node link without building a child index; a 100,000-level
Code descent exercises this at O0/O2. This is runtime infrastructure for the
macro phase: generated Code, quote/hygiene, reflection, expansion scheduling,
ownership cleanup and full compatibility remain unfinished.

```bash
coil test tests/code_runtime.coil --debug-checks
coil test tests/code_primitives.coil
```


Current validation: 336 tests pass across 47 files, including 328 with debug
checks and eight native ORC tests under the documented bootstrap exception.
The debug driver builds; function-pointer and tail-call AOT fixtures return 42
at O0/O2. The frozen corpus checks 1,797 bodies, with 7,466 unsupported, 131
pending conversions and zero source errors. Full compatibility and the required
speed, size, memory and generated-program performance gates remain open.


`code-eq` now supports structural comparison of borrowed source Code. It matches
the original's tag/value rules, including exact float bits and normalized quote
prefix symbols. Both Code operands are checked before comparison. Traversal is
iterative, retains only branching sibling continuations, and builds no child
indexes; checked tests cover 100,000-level equal and unequal trees. Compiled
O0/O2 tests also check invalid second handles and semantic operand types.


Equality checkpoint validation: 339 tests pass across 47 files (330 with debug
checks and nine native ORC tests using the recorded bootstrap exception).
Focused final host, native and forgery tests also pass. The debug driver and
corpus tool build. Logs: `build/code-equality-full-suite.log`,
`build/code-equality-host.log`, `build/code-equality-native.log`,
`build/code-equality-validation.log` and `build/code-equality-driver-build.log`.


The checked Code context can now create owned numeric/text atoms and immutable
list/vector nodes through host APIs. Generated descriptors occupy 24 bytes in
stable typed slabs; child arrays share existing handles and text lives in a
segmented arena. Existing read primitives and equality accept mixed generated
and borrowed syntax, including native O0/O2 execution. A checked 100,000-level
mixed comparison builds no source child indexes. These host constructors are
infrastructure for quote and expansion; public CodeBuilder operations and full
macro construction/hygiene are still unfinished.

Generated-storage validation: 343 tests pass across 48 files (334 with debug
checks, nine native ORC tests under the documented bootstrap exception). The
debug driver builds and the function-pointer/tail-call AOT fixtures return 42
at O0/O2. See `build/generated-code-full-suite.log`,
`build/generated-code-host.log`, `build/generated-storage-test.log`,
`build/generated-code-native.log` and `build/generated-code-aot-runtime.log`.


Native metaprograms can now use `code-list-new`, `code-list-push!` and
`code-list-done`. CodeBuilder is a distinct checked type with an opaque-pointer
ABI. As in the original, done produces a Code view that aliases builder state:
later pushes are visible through earlier done values. Old buffers remain owned
until context closure. Builder-created syntax has an explicit optional source
origin; its 24-byte descriptor does not invent a source location.

The original-compiler oracle and native O0/O2 tests confirm aliasing across
100,000 tail-recursive appends. Invalid builders fault before later effects.
Validation now passes 345 tests across 48 files (335 with debug checks, ten native
ORC tests under the documented bootstrap exception). Frozen corpus: 1,799 checked,
7,464 unsupported, 131 pending conversions, zero source errors. Full quote,
hygiene, views and expansion scheduling remain unfinished, as do all final
compatibility/performance/size/memory gates.


`code-rest` and `code-slice` now execute natively. Views are list-typed, flatten
nested windows, and retain fixed bounds even when a builder-backed parent grows.
Source views share child-index offsets and survive index-buffer relocation;
generated views share stable handle arrays. A native O0/O2 test traverses 100,000
source elements with exactly one shared parent index and returns 42.

View validation covers 349 tests across 49 files, including the final query-ABI
regression. The 348-test full suite and final focused runtime tests pass. The
frozen corpus now checks 1,800 bodies, with 7,463 unsupported, 131 pending
conversions and zero source errors. The debug driver builds and AOT pointer/tail
fixtures return 42 at O0/O2. Descriptor-index metadata still has scaling work;
these results do not establish the full performance or memory gates.


Generated slab admission now uses an intrusive AVL tree rather than shifting a
sorted ID array. Membership and admission are logarithmic; block records stay
24 bytes, and the separate order array is gone. A reproducible index-only benchmark
is available as `python3 tests/bench_code_storage.py`. On this Mac, five paired
samples per address order measured roughly 1.3–1.5× faster slab operations and
14.3% less accounted index metadata. This is not a whole-build performance claim.
All 350 tests across 49 files pass. Full macro expansion and the final
compatibility, speed, size, memory and generated-code gates remain unfinished.


Staged syntax can now retain immutable frontend files without copying or reparsing
their buffers. `sources/share!` shares a lazily allocated owner; the last sharing
store frees the data. `code/import-source!` admits those existing nodes into a
Code context with correct receiving-store source IDs. Native O0/O2 tests retain
and read frontend syntax after frontend teardown, receiving-store growth and JIT
closure. Sharing/release are serialized, and backing allocators must outlive all
owners. This establishes the lifetime boundary for quote capture.

The host plain-quote operation now copies symbols and containers with a fresh
introduction identity and retained definition-module metadata, preserving origins
and sharing scalar literals and immutable spelling bytes. Its explicit traversal
stack handles 100,000 nested containers; focused tests also pass under
AddressSanitizer. Plain quote now also lowers through LLVM into an attached
metaprogram JIT: context-owned template indices retain source and lexical module
data after frontend cleanup, and repeated calls introduce fresh syntax. O0/O2
tests cover separate images, generic template reuse across modules, and faults
before later native side effects. Hygienic expansion, AOT quote
materialization and the final compatibility/performance/size/memory gates remain
unfinished.

Identifier comparison now distinguishes exact lexical scope (`bound-identifier=?`)
from shared definition-module identity (`free-identifier=?`), matching the original
compiler. `code-list-like` preserves the prototype's shape, source and lexical
context while taking a fixed view of replacement children. Slice/rest also retain
lexical context. Cross-file replacement keeps the child file separate from the
prototype's diagnostic origin without enlarging the 24-byte descriptor.

`fresh-identifier`, `datum->syntax` and `syntax->datum` now support explicit binder
creation, context derivation and stripping. Names can be byte strings or
symbol/string Code, including through generic calls. Sparse metadata retains
provenance without enlarging its 24-byte identity record. Fresh name bytes remain
valid after the caller buffer or JIT image closes. These operations expand the
checked frozen body subset; hygienic expansion remains open.

The typed LLVM backend now converts quasiquote operands to Code, including
integer/float widening, booleans, copied byte strings and checked failures after
operand evaluation. Quoted scalars have cached authored descriptors, and
transport flags preserve existing syntax context.

The quasiquote runtime now constructs lists/vectors with checked private builders.
Long splices retain fixed windows or immutable joins; the first list read lays out
one transported child array without forcing every shared tail. Tests cover 20,000
nested joins, builder-growth snapshots, ORC fault guards and values surviving JIT
closure.

Source quasiquote now lowers through typed LLVM into the attached metaprogram JIT.
A hidden lexical binding shares one fresh scope across template symbols, while
scalar literals retain cached descriptors and definition modules. Unquotes and
splices execute in source order; long splices snapshot their input before later
effects. Nested templates follow the original compiler’s behavior. Tests cover
generic operands, checked failures and results surviving frontend/JIT closure.
All 382 tests across 51 files pass. The frozen corpus checks 1,850 bodies with
zero source errors; full macro expansion and the final performance gates remain
unfinished.


Macro-result completion now snapshots live builder-backed Code into immutable
syntax while preserving lexical identities, origins and transport flags. The
iterative pass preserves DAG sharing and reports cycles; unchanged immutable
subgraphs are reused. Reader trees pass through without scratch allocation or
child indexing. Public done values retain their original live-alias behavior.
`finish-code!` preserves native faults before validating a returned handle. Host
tests include a 20,000-level binary DAG under debug checks and AddressSanitizer;
a native O0/O2 test covers returned quasiquote builders and later mutation.
All 386 tests across 52 files pass, and the debug driver builds. This completion
API does not yet schedule macro expansion or resolve generated identifiers in
the frontend. Full compatibility and all final performance gates remain open.

Native metaprograms now produce standalone frontend documents that compile and
run through LLVM while retaining scopes, definition modules and exact payloads.
An O0/O2 regression generates a function, proves caller names avoid introduced
bindings, resolves a private helper in its definition module, closes all producer
state, and compiles/runs the resulting function. Constructed datum is rejected as
a lexical name; explicit stripping permits ordinary source binding. Sparse tree
metadata leaves syntax nodes and local binding records unchanged in size.

All 395 tests across 53 files pass, including direct projection of 20,000 levels
under debug checks and AddressSanitizer. The frozen corpus still checks 1,850
bodies with zero source errors. Automatic inline macro expansion, its source
mapping and general hygienic type-name resolution remain unfinished, along with
the final compatibility/performance/size/memory requirements.

`rewrite build` now expands fixed and variadic monomorphic Code expression macros before
ordinary LLVM compilation. Imported and nested calls work, Code arguments remain
raw syntax, and lexical binding suppresses macro lookup at local call heads.
The pass handles sequential `let`/`let*`, match arms and wildcard bodies, while
leaving quoted data and metaprogram definitions intact. Canonical `defn*` and
`let*` forms are accepted too. A uniform LLVM argv adapter supports every fixed
arity without selecting host function-pointer types by argument count.

The command-line macro fixture returns 42 at O0/O2 and with the original compiler.
Source without a module declaration retains its implicit unit definition context.
Unchanged files share their original buffers; rewritten files use a virtual
`<expanded>/...` diagnostic document. Original call/template source mapping,
generic macros, generated declarations, full staging closure and the
remaining binder/type grammar forms remain unfinished. No final performance,
memory, size or compatibility gate is established by these fixtures.

Generated names in the supported type grammar now resolve in their definition
module and generic bindings compare complete syntax identities. Private types
avoid caller capture; unquoted caller type variables retain their bindings.
Datum type names select the caller's ordinary type namespace, while fresh
unbound type names fail, matching original-compiler oracles. Same-spelled
introduced generic parameters retain distinct signature types and field layouts.


Variadic macro entries pack the trailing raw forms into one unlocated Code list;
minimum arity is diagnosed before staging. Imported/nested variadic splices and
ignored arguments work in `tests/fixtures/variadic_macros`, whose executables
return 42 at rewrite O0/O2 and original LLVM O2/meta-O2. The native adapter remains
fixed and precisely typed. Inside metaprograms, physical-arity Code-valued calls
to these helpers are ordinary calls, including calls through function pointers;
they pass the declared parameters without automatic rest packing. Calls requiring
surface syntax expansion are prepared before native staging. The last recorded frozen corpus checks
1,881 bodies with zero source errors; 7,406 remain unsupported and 131 conversions
pending. Full compiler acceptance gates remain unproven.

The physical Code-call path is covered at O0/O2 by direct and indirect variadic
helpers and nested fixed helpers. Validation passes 41 compiler tests and 61
LLVM-body tests under debug checks, plus 15 macro tests under AddressSanitizer.
Explicit type argument vectors on nongeneric functions reject before emission. A known local value selects an array argument; a generic type binder takes precedence. A global value selects an array only when no type shares its name. Boolean-only vectors are values.

The body checker now distinguishes ordinary Code-valued calls from requests for
source expansion, preserving inner error sites and literal-driven outer choices.
Native staging borrows a prepared declaration index without replacing the
loader index; layout queries and quote capture use that view too. Preparation
expands one checker-selected call at a time, retaining original outer arguments
and completed effects while resolving staging dependencies. Quoted data stays
opaque; calls inside unquotes and local bindings are supported. Prepared bodies
project back into their original files, excluding temporary staging documents.
Signature tables copy only when an edit occurs. Generic macros, generated
declarations, full staging closure and remaining grammar forms stay unfinished.

All 421 tests across 54 files passed at that checkpoint. The 19 macro tests and five Code-projection
tests pass under AddressSanitizer. Original LLVM O2/meta-O2 oracles agree with
rewrite O0/O2 for raw outer arguments, dependency preparation, single execution
of completed effects, discarded inner calls, unquotes, local bindings and imports.

Runtime lowering now excludes the compile-time closure of signatures, syntax
operations and phase-only types, including nominal cycles and phantom Code type
arguments. Calls and function addresses propagate phase through a linear
worklist; concrete generic instances retain separate phase identities. Runtime
roots reaching this closure fail with a source diagnostic. Explicit staging JIT
entry points retain their native Code ABI. Layout queries are validated before
filtering, so unused metaprograms still report invalid types and fields.

Checked bodies are retained through phase analysis and reused for emission,
then released. All 448 tests across 55 files pass, with all 33 macro tests
also passing AddressSanitizer. Reference compiler
`c228dd539b4d` agrees with rewrite O0/O2 on scalar, transitive, indirect, generic,
shared-instance, recursive and Code-bearing nominal staging helpers. Full
compiler compatibility and all final performance, size and memory gates remain
open.

Monomorphic body binding validates types and query payloads without copying
identity substitutions. A seven-pair cold-build check with both compilers built
by the same pinned bootstrap is effectively neutral on the fixed workload:
0.68465 s versus 0.68502 s, and 88.39 MB versus 88.34 MB peak RSS. This is a
within-rewrite cost check, not the original-compiler 10× acceptance gate.


Top-level Code calls can now emit function/type declarations, aliases, externs,
generic functions/types and further metaprograms. Declaration groups flatten
without walking their headers or bodies as expressions. The staging engine and
its native images survive metadata additions, and completed preparation effects
are not repeated. Generated forms project back into the original loaded files;
synthetic staging files explicitly inherit their original unit identity for
quote capture. All 33 macro tests pass AddressSanitizer. Nine reference fixtures
agree with rewrite O0/O2 and pinned original O2/meta2.

Function/foreign headers waiting for generated types retain their diagnostics
and publish no callable signature. Failed reads rewind partial parameters and
linker writes; declaration additions retry pending owners. Pending signatures
fail on use or final completion. Foreign retries own linker metadata before
mutation. Four additional reference fixtures agree at rewrite O0/O2 and reference
O2/meta2, including generated nominal arguments/results and foreign pointers.

Nominal fields can also wait for missing declarations. Waiting definitions
publish no partial fields/variants, and strict validation follows top-level
generation. Selected staging images request layouts only when used; runtime
compilation still validates all nominal metadata. Seven additional field/layout
fixtures agree with reference O2/meta2 and rewrite O0/O2. A matched O2 cold
fixture with 1,024 unused structs and 32 staging images improves from 124 ms to
107 ms and 51.7 MB to 44.1 MB peak RSS against the preceding rewrite. This
isolates avoided staging layouts and does not establish the original 10× gate.

Metaprogram bodies can wait across declaration batches for missing metadata.
Raw-call mappings persist across retries; completed native effects are not
replayed. Blocked dependencies propagate their pending cause, and actual use or
final completion still diagnoses missing declarations. Checked scalar staging
helpers retain their typed physical Code calls. Five additional fixtures agree
with reference O2/meta2 and rewrite O0/O2.

Direct layout-query arguments decide the physical Code-call reading from their
integer result before resolving the queried type. An enclosing source macro can
therefore discard `(sizeof Missing)`, `(alignof Missing)` or
`(offsetof Missing field)` as raw syntax. Ordinary layout queries still resolve
and validate their types. Three fixtures agree with the pinned original and
rewrite O0/O2; ready-body elaboration order remains unchanged.

Generic-parameter metadata remains eager, and preparation still considers all
known Code bodies. A discriminating probe found earlier elaboration effects than
the reference, so effect ordering and fully demand-driven scheduling still need
work. Generated module/import discovery and complete top-level semantics remain
unfinished. Metadata rebuilds and repeated pending-header
retries between batches need performance work. These changes do not establish
the final compatibility, self-build, speed, line-count, memory or generated-code gates.

The current raw-body probe on frozen original commit `008ab97a49ca` examines
9,418 functions: 1,881 checked, 5,859 unsupported, 1,668 requiring macro
expansion, nine pending conversions and one source diagnostic. It exits 1.
The probe does not expand metaprograms; required expansion is counted separately
and never treated as a successful body check. The self-build probe with
the pinned library now passes the core primitive aliases and stops at the
prelude's `deftrait Eq` declaration (line 203).
At the method-signature checkpoint, all 467 unit tests across 57 files
passed, but full-program compatibility remains
incomplete. Detailed observations and cold-build samples are in the project pad.

Symbol-to-symbol `def` primitive aliases resolve to the original primitive
declaration, including forward chains and imported qualified targets. Resolution
uses the reference's 64-hop bound without allocating wrapper functions or alias
lookup tables. Runtime value definitions remain unfinished; a `def` referring
to an ordinary function does not become a function alias.

`tests/bench_cold_compilers.py` records direct original/rewrite cold builds for
four small supported fixtures. Supply `--reference`, `--rewrite`, `--stdlib`,
`--prelude` and a new `--output-dir`. The library paths must match the installed
reference compiler. Both drivers use the full language profile and first build a
probe using ambient `when` and `load`; a missing profile fails before timing.
Fresh processes/outputs, disabled metaprogram caches, binary/source hashes,
commands, output checks, wall/CPU time and wait4 peak RSS are retained.

The earlier 6–7x small-program figures were invalid: an environment-only prelude
override was replaced by the original's manifest, while the rewrite used a
core-free profile. Corrected full-profile trials (five alternating pairs, target
and meta O2) measured about 0.67s rewrite versus 0.33–0.34s original for
scalar/helper/generic sources, and 0.80s versus 0.34s for 64 macros. The rewrite is
currently slower on these workloads. Neither those results nor the separate
2.50x large self-source diagnostic establishes the 10x requirement.

`tests/bench_generated_programs.py` uses the same verified full profile for runtime
diagnostics, checksum checks, warmups and rotating order. Its three synthetic
workloads do not prove general generated-program parity; the partitioned scalar
case was approximately 2.4% slower in the corrected trial. Full compatibility,
minimum memory and the final compiler LOC scope remain open. Detailed evidence
and profile corrections are indexed in the project pad.

Native staging images now share nominal-field and generic-parameter metadata
within one cold build. Added declarations refresh the tables; a failed refresh
does not publish partial metadata. Layouts and native images remain local to
their existing compilation scopes, and staging metadata is freed before runtime
compilation. Seven alternating O2 pairs on 1,024 unused structs and 32 macros
measure about 9% lower median wall time with essentially flat peak RSS against
the preceding rewrite. Macro-heavy timing is less stable and does not establish
a general speedup. This introduces no cross-build artifact cache.

Successful staging declaration validation is also reused within a generation,
separately from field/parameter readiness. The guard includes the source session,
model, word size and declaration count; new declarations require another scan.
Body checks still run for each image. A 512-macro/1,024-helper cold fixture shows
4.6% lower median wall time in seven alternating O2 pairs against the preceding
rewrite, with every paired wall measurement improving and essentially flat RSS.
The fresh original comparison still measures about 6.8× on small scalar/helper/
generic inputs and 2.9× on 64 macros, below the required 10×.

Explicit function-pointer casts now support raw-pointer erasure/recovery and
function-signature reinterpretation. Direct numeric/function-pointer casts stay
invalid. Five legal and five illegal cases agree with the pinned original at
O0 and O2, including mutable function-pointer values and explicit storage borrows.
Native staging now interns concrete function identities by declaration and
ordered type arguments within a declaration generation. New images import
previously materialized helpers; their owning images remain live until engine
close. Addresses publish only after every export and the argv adapter resolve.
Seven identity/adapter fixtures agree with the pinned original at O0 and O2,
including generic instances, generation changes and cached Code functions.
The catalog resets for new declarations while existing root images retain their
old definitions, matching the observed reference behavior. This fixes the shared
helper address probe; complete staging compatibility remains unproven.

Trait compatibility fixtures live in `tests/fixtures/traits`: concrete method
dispatch, generic bound discharge, a conditional generic implementation, and
borrowed receivers. The pinned original builds all four at O0/meta-O0 and
O2/meta-O2, and each executable returns 42. The current rewrite rejects all
four; these fixtures are open compatibility requirements, not passing tests.
Use the fixture directory as the working directory for original builds and set
`COIL_PRELUDE` to the absolute `tests/fixtures/traits/empty.coil` path. The
rewrite uses its `-` core-free argument and the fixture directory as source root.

Trait methods now enter declaration collection with distinct identities and
owner/source-ordinal metadata, sharing the sum variant member map. Overloaded
method names retain their candidate chains, lexical modules and source nodes;
explicitly exported/imported method names resolve to their original declaration.
Trait signatures, implementation selection, bound discharge and method lowering
remain unfinished, so the trait fixtures still fail the rewrite driver.

Implementation declarations and their methods now have private owner-based
identities. Header collection distinguishes inherent methods from marker-trait
implementations using the reference grammar, retains target and bound syntax,
and binds generic parameters in the implementation owner's scope. Implementation
methods do not enter the module's ordinary name chain. Selection, method
signature checking, bound satisfaction and native lowering remain unfinished.

Trait and implementation method signatures now reuse the ordinary function
signature reader with inherited binder syntax and method-local type parameter
identities. Unconstrained generic implementation signatures specialize through
the existing registry; inherited bounds retain pending obligations. Trait
contracts retain no executable body. This does not yet validate implementation
contracts, select implementations, discharge bounds or emit trait calls.

Canonical implementation patterns now resolve trait identities and target types,
retaining every candidate in a per-trait chain. Exact inference shares the
iterative type walker while excluding call coercions and bottom-type relaxation.
Pattern matches retain ordered inferred arguments and pending bounds or missing
arguments. They are structural candidates, not validated or selected trait
implementations; contract checks, ambiguity handling and dispatch integration
remain unfinished.

Trait signature-shape checking now normalizes method-local binders into owner
namespaces, substitutes the implementation target for Self, and infers associated
types consistently across required methods. It checks missing methods, arity and
type mismatches, including the reference's aggregate-borrow and `call` receiver
rules. Ten fixtures match twenty pinned-original O0/O2 outcomes. Bounds,
annotations, trait/target legality, overlap and dispatch remain separate unfinished
obligations; this checker does not establish a fully valid implementation.

Trait bounds now resolve to canonical declaration IDs, indexed by generic owner
and parameter position. Inherited method bounds share their parent's immutable
trait-ID range. A separate specificity operation orders already-eligible
implementation candidates and verifies that its winner dominates every candidate;
incomparable overlaps remain ambiguous. Eight pinned-original O0/O2 outcomes
agree with the ordering cases. This operation does not decide eligibility or
satisfy bounds; recursive bound queries and driver dispatch remain unfinished.

Concrete trait queries now compose exact candidate matching, specificity and
bound obligations on explicit work stacks. Selection gates blanket bounds;
strict proof also checks the selected nonblanket implementation's bounds. Cycles
do not establish a bound, open types stay pending, and associated-only parameters
remain for method-call inference. One inference workspace and pooled frame data
are reused within each query. Tests cover a 10,000-level chain, cycles with and
without concrete evidence, multiple obligations and ambiguity in debug/native/O2
modes. Driver integration, abstract bound entailment and dispatch remain open.
The pinned original uses selection existence for ordinary generic bounds and
strict proof for trait reflection; these distinct behaviors are retained.

Trait method lookup now uses a per-name index, preserving global uniqueness,
import-based tie breaking, deliberate exclusion/rename suppression, explicit core
refer sets, trait qualification and lexical module preference. Renamed reexport
routes traverse cycles on an explicit stack. The unique-method path needs no
export-traversal workspace. Call routing preserves ordinary-function precedence
and the reference's implicit arity-directed fallback. Seven debug/native/O2 tests
and 28 pinned-original outcomes cover these components; expression-checker
integration, lexical head normalization and method-call lowering remain open.

Receiver selection now tries pointer/array implementations before autodereference
or array-to-slice borrowing, preserving the fully peeled original type for failed
lookup diagnostics. It reuses one query workspace across a receiver chain and
leaves argument conversion to the ordinary call checker. Query eligibility now
excludes references and non-values even from blanket implementations, matching
the reference's implementation-head rules. Debug/native/O2 checks cover deep
receiver chains; sixteen original outcomes preserve successful dispatch and
required conversion failures. Dynamic dispatch and call-checker wiring remain
unfinished.

Checked staging bodies can execute directly in the Coil compiler when their
entire typed IR uses supported Code values, signed 64-bit literals, booleans,
lexical bindings, branches, quotes, quasiquote construction, and ordinary runtime
queries returning Code, booleans, or signed 64-bit values. Query operands use
validated Code or signed 64-bit transport; other query shapes stay native. Selection occurs
after the existing declaration, type, trait, ownership, quote-template, and LLVM
emission checks. The generated LLVM module is verified; interpreted bodies skip
native optimization and materialization. Final program optimization is unchanged.
Unsupported bodies select native execution before any body effects occur.
Explicit native address requests still produce machine code.

Plans can own complete graphs of specialized helper bodies, including recursive
and mutually recursive calls with Code, bool, and i64 arguments and results.
Every call edge must resolve to an owned, supported body; foreign functions,
unsupported operations, cleanup glue, and reused native helpers without owned IR
select native execution before effects. An explicit activation stack separates
locals and parameters across calls and reclaims scratch on return. Supported
integer operations wrap at 64 bits; comparisons use signed i64 semantics.

Supported runtime queries accept never-returning operands, preserving the
inner failure before the outer query or later quote effects can execute. Signed
64-bit shifts support dynamic counts and arithmetic right shift. Out-of-range
shift results are concretized to zero inside the interpreter, as permitted by
[LLVM poison-value refinement](https://llvm.org/docs/LangRef.html#poison-values).
Native final-program lowering is unchanged.

Unsigned division and remainder interpret the 64-bit operand patterns when the
divisor is a nonzero integer literal in checked IR. Unproven divisors retain
native execution; selection never retries after evaluating a body prefix.

Text values preserve both pointer and byte length through locals and helper
calls. Decoded literals, supported text queries, byte conversion, text unquote,
fresh identifiers, and datum-to-syntax use the existing runtime callbacks.
Reported errors stop execution through the same owned fault boundary as native
code; a never-returning branch can join an ordinary value branch. Invocation
scratch uses two-word values and is reclaimed when calls return. Variable-length
`code-symbol` and `code-str` calls pack Code, signed i64, and byte-slice parts
using the same tagged records as native lowering. One invocation buffer is reused
after each synchronous callback; output bytes belong to the Code context.
Byte conversion also accepts quoted Code strings through the native text-or-Code
tag contract. Non-string Code values report the existing callback fault.
Tagged results and unsupported transports continue to select native.

Lexical mutable locals use private indices into activation storage, preserving
aliases while scratch arrays grow. Structured loops reset their operand trees
without clearing enclosing locals; labeled break and continue unwind to checked
lexical targets. Reference joins keep their places, while value joins load a
referenced place at the transfer. Reference interfaces and raw memory operations
continue through native compilation. Code builders use the existing creation,
push, and done callbacks; done lists alias builder state as in the language.

Each engine owns its interpreted plans and invocation scratch storage is fresh.
There is no persistent cache. Quasiquote builders process children in native
order, and runtime failures use the same query and diagnostic boundary. Focused
coverage in `tests/staging_eval.coil` compares interpreted and native containers,
splice error sites and scope effects, repeated calls, and native FFI fallback.
These checks and scoped timing results do not establish the whole-compiler speed,
compatibility, or memory goals.

Computed constant use regressions are preserved in
`tests/fixtures/constant_occurrences` and `tests/constant_occurrences.coil`.
Each checked source use keeps an immutable value snapshot. With
`COIL_REWRITE_CONSTANT_OCCURRENCE` absent from the compiler process, two uses
print `FIRST` then `SECOND` during compilation and produce a program returning
43 at O0 and O2, matching the pinned original. Unused initializers are validated
without executing them; checked uses in unused functions still evaluate.

Type-demand values have a separate declaration-scoped lifetime. A nonexecuting
analysis discovers body-local type demands as well as signature demands before
body values evaluate. It repeats only when a new type publication can resolve
previously deferred types; ordinary checking retains responsibility for errors
and emitted code. Value uses return snapshot IDs directly and cannot replace an
array length established by the type pass. The snapshot pool owns byte ranges,
and source provenance remains checked across evaluator suspension and reopening.
These cases establish scoped compatibility; the full rewrite goal remains open.


Staging compilation now defers eligible checked bodies until the complete helper
graph is known. The ordinary LLVM body validator still runs. An interpreted graph
owns the checked bodies directly and emits no LLVM function bodies or native macro
adapter. An unsupported body flushes the deferred prefix in encounter order before
native execution; reused native callees also force fallback before any effects.
Final-program and scalar-constant lowering retain their native paths.

Validation for this change: 266 focused groups, 230 original/rewrite oracle pairs,
four identical fixture objects, and identical bootstrap/self-produced compiler
bitcode. The preceding frozen revision completed 951 groups in all 99 top-level
unit files. Instrumentation confirms zero emitted bodies in 26 interpreted graphs
on the scalar fixture. Five alternating fresh uncached O2 object-build pairs showed
about 1.5–1.7% lower wall time on scalar and macro fixtures. This does not establish
the 10x target. The same diagnostic build still emits 679 bodies for the final
scalar program; separating final-program validation from emission is the next
larger opportunity. Evidence is archived under build/deferred-staging-emission.


Final process output now separates whole-program validation from LLVM body
emission. It checks all declarations and resolves/validates every native body,
including unused ones. Bodies with inline LLVM, machine code, or cleanup plans
still emit for backend validation. Forward dependency closure starts from the
entry, those emitted bodies, and actual LLVM uses, preserving function addresses
and ownership cleanup dependencies. Unused private declarations are removed only
when they have no LLVM uses. Extern declarations remain shared by compatible
aliases. Selected native APIs and scalar initializer paths retain their behavior.

Validation: 288 focused groups, 254 original/rewrite oracle pairs, four identical
optimized fixture objects, and identical successive new self-build bitcode.
Old/new pre-optimization bitcode intentionally differs because unused bodies are
omitted. Two negative controls verify dependency direction and unused backend
validation; malformed unused LLVM and wrong-target machine code still reject.
The preceding staging-emission revision completed 951 groups across 99 files.

The scalar fixture now emits 23 final-program bodies rather than 679. Five fresh
alternating uncached O2 object pairs showed about 6% lower wall time and about
5 MB lower peak RSS on scalar/macro fixtures. Fresh matched original/rewrite
executable builds are about 20–25% faster across four small fixtures, not 10x.
Nine rotating runtime trials per compiler mode (200 million iterations per argc)
matched outputs for scalar, aggregate, and sum programs; scalar/sum median times
were within 0.6% of the original and aggregate medians were about 4% lower. These
are scoped diagnostics, not a full compatibility or runtime-parity proof.
Evidence is archived under build/native-emission-selection.


Drop-in CLI compatibility is now the implementation priority. The pinned original
CLI has 47 dispatch entries, including aliases and internal commands; the current
explicit-root build/inspect interface is not yet a replacement for that surface.
The command/configuration inventory and outstanding gaps are tracked in the project
pad and build/cli-drop-in-compatibility.

Concrete trait calls now accept explicit type vectors using the selected
implementation method's generic binders. They share ordinary explicit-function
instantiation, arity/kind checks, bounds, argument coercions, and dispatch provenance.
The reference's existing abstract and dynamic dispatch behavior is preserved. The
original formatter's CST, Doc renderer, and layout rules are included as Coil
modules with namespace relocation only (source revision c228dd539b4d).

Validation includes 52 original/rewrite O0/O2 outcome pairs, 285 focused groups,
45 formatter output/idempotence comparisons, independent reader-form preservation
and golden tests, identical bootstrap/self compiler bitcode, and two negative
controls for rejected explicit calls and the incorrect trait-contract binder route.
The earlier borrowed-operand adaptation prototype was discarded; it is not part
of this implementation.

The `fmt` command now uses the Coil formatter directly, with stdin, `--check`,
checked in-place writes, width selection, project/workspace source discovery,
exclusions and project redirects. Shared pre-dispatch handling validates profiles,
macro diagnostics, reader-artifact options and explicit/environment prebuilt units.
The command-owned unit registry retains interface source and link metadata, checks
backend compatibility, and loads a unit's optional host dynamic library. Build's
existing explicit-root interface is unchanged and does not yet consume this registry.
Timing and tracing reports use actual rewrite measurements.

Validation: 121 exact original/rewrite formatter CLI comparisons cover statuses,
stdout/stderr, file contents, permissions, symlinks and unchanged mtimes; six new
unit groups check source selection, reader suffixes, argv boundaries, unit metadata
and stale-write rejection. Three I/O comparisons cover large nonblocking pipes and
closed descriptors. Four additional checks verify timing/tracing protocols while
allowing actual measurements to differ. The pinned formatter layout goldens pass.
The compiler builds itself to identical object bytes. The full unit suite completed 964 groups across 101 files with zero failures,
and every frozen source/test hash was rechecked after completion.
These results do not establish complete drop-in compatibility or the performance
objectives. The other CLI commands and full build/configuration integration remain
open. Reusable differential runners are `tests/cli_fmt.py` and `tests/cli_fmt_io.py`;
pass the pinned original and candidate binaries using `--reference` and `--candidate`.
On macOS, no extra LLVM linker rpath is needed: Homebrew's LLVM install names are
absolute. An extra rpath changes the native loader's search diagnostics.


The built-in `balance` and `edit` commands now run the pinned Coil delimiter and
form-addressing engines, with shared checked writes and stream I/O. Their CLI
handling preserves help/flag precedence, refusal diagnostics, nested addresses,
strict repair mode, permissions, links, logging and statistics. Balance releases
its temporary arena after each file. Formatting uses the same extracted I/O and
pre-dispatch helpers.

Validation: 127 exact original/rewrite balance/edit CLI comparisons and 121 exact
formatter comparisons pass. Ten additional cases cover closed descriptors,
nonblocking replacement pipes and real log records (timestamps checked against
actual wall time). Seven formatter I/O/protocol checks and 15 focused unit groups
pass. Bypassing replacement validation makes the expected unit group fail. Final
bootstrap/self-build objects are identical. The expanded full suite passed 971 groups across 102 files, with zero failures.
Every frozen source/test hash was verified after the runner exited successfully.
Two verified reference bugs are recorded in coil-bugs: clean balance output can
ignore a failed write, and refused repairs are omitted from the outcome log.
These behaviors are currently retained for compatibility. The original project
was not modified. Other CLI commands, full build/configuration integration and
all original performance/size/memory/runtime requirements remain open.
