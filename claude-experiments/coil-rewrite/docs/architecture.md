# Compiler rewrite acceptance and architecture

The checked annotation-publication checkpoint is source `8fb360e`, integrated
with 467 unchanged source/test files and a full 130-file/1,099-group unit run.
Archive `build/code-main-annotation-values/v1` records the exact compiler and bundled dependency
hashes, normal uncached public self-builds, CLI evidence and known gaps. Shared
SDK namespace/path metadata is compiler input and must be counted honestly in
final implementation-size accounting.

Reference commands share executable layout and option preparation. Version
identity comes from that executable's sidecar. Documentation parses source and
extracts adjacent comment blocks and written signatures; it never executes the
requested module. Compiler SDK providers use canonical namespace mappings, not
directory order, and cannot add a second provider for the selected prelude.
Annotation publication is phase-owned, and checked direct execution imports
owned values with source/schema/type validation. Native helper validation uses
those actual publications only after proving the current declaration, schema,
lexical expression and destination-model type. Invalid or partial proof never
causes a value to execute again. Direct checked body occurrences still replay
because their later execution recompiles against a separate model; proper
checked IR/model/value-pool reuse remains open. These mechanisms do not establish
complete metaprogram or SDK compatibility.


The current public build/run/check pipeline prepares manifests, profiles, native
providers and source roots before the shared compiler API. Semantic validation
has no final LLVM module or native entry contract. Native emission releases its
compiler session before atomic linking/publication. A selected language library
owns its provided namespace identities; unrelated project conflicts are deferred
until a namespace is demanded. Explicitly loaded source identities take priority.
The backend-only explicit-root protocol is named `bootstrap-build` and is not the
public-CLI performance acceptance path. Root and dependency C translation units
are prepared eagerly. Dependency native link inputs are selected after successful
native compilation from actual namespace resolutions and transitive package
requirements. Object freshness reuse, remaining modes/commands, and recorded
compatibility gaps still need completion.


Whole-program pipelines use import-resolved registrations, module-shaped Code
exchange and transactional structural projection. Source leases and stable
namespace identities survive snapshots, checked program passes and Code-signed
entries. Type/source query coverage is bounded by the tested contracts; the full
SDK and query surface remains incomplete.

Native readers return owned generated syntax through a command-owned loader
service. Definition-site import contexts are lexical metadata, independently of
program declarations and namespace admission. Snapshots and transforms preserve
those contexts through immutable source leases. Driver read-context syntax has
ordinary scope zero; constructed datum retains its separate noncapture rules.
Provider setup is an in-memory source importing the implementation, and each read
closes its real executable scope before the next input. Reader artifact and wider
workspace/phase contracts remain open.

The compiler implementation is Coil, including the driver, frontend,
metaprogram runtime glue and LLVM interface. The original compiler bootstraps
this implementation; invoking it to compile user programs is not a rewrite.
LLVM remains an external library, accessed through Coil FFI.

## Self-hosting checkpoint

At `6edc714`, the rewrite emits its own compiler object, which links with the LLVM
native dependency flags declared in `Coil.toml`. That compiler emits an identical
object from the same sources. Both linked generations compile and execute a core
arithmetic smoke program correctly. The frozen integration suite passes 918 tests
across 91 files. Evidence, source/binary hashes and commands are indexed in the
`coil-rewrite` project pad under `self-hosting-fixed-point`.

This fixed point does not establish the complete compatibility or performance
gates below. Three alternating, cache-disabled O2 self-source trials measured a
1.28× median compilation speedup, with median peak RSS reduced from 8,194 MiB to
522 MiB. These are one-workload diagnostics. A profiling copy emitted identical
object bytes and attributed roughly 84% of its time to LLVM optimization and
machine-code generation. Production pass pipelines remain at the requested O2.

## Acceptance

Full compatibility includes the original corpus, diagnostics, standard library,
compiler self-build, custom readers, macros, hygiene, reflection, comptime,
transforms, checkers, ownership, traits, specialization, ABI and JIT APIs.
Tests must come from an immutable original revision as well as added adversarial
cases. Passing a small subset does not establish compatibility.

Measure uncached full builds, not check-only time or a warmed incremental
session. Pin original revision, binary hashes, standard library, LLVM, host,
target, optimization, debug settings, native dependencies and environment.
Separate compiler bootstrap time from user-program compilation time. Run paired
alternating serial trials, report every sample, median and spread, wall time,
CPU time and peak RSS. Disable artifact/unit caches for both implementations;
ordinary OS page-cache effects must be balanced by alternating order. Include
small programs, metaprogram-heavy programs, real applications and compiler
self-build. A 10× claim requires the declared suite, not a selected example.
Generated programs need output checks and runtime comparisons at the same LLVM
optimization level. Compile speed cannot be purchased with runtime regressions.

Count physical and nonblank compiler lines with an explicit tracked-file
manifest for both versions. Include generated compiler code and compiler-owned
runtime/support code; report reused standard library separately. No compressed
formatting, moved compiler code disguised as a library, or external helper
implementation may satisfy the half-size gate. Record original and rewrite
counts with the same counter. Memory has no specified numeric threshold: report
absolute peak RSS and retained bytes per phase; investigate dominant live data.

## Representation

Use source buffers plus file-local 32-bit syntax indices, with an explicit size
limit diagnostic rather than truncation. Syntax nodes store spans, first-child,
next-sibling and kind: no allocator or growable list header per syntax node.
Node indices survive arena growth. File identity belongs to the owning tree.
Generated syntax needs separate identity and hygiene/provenance tables; source
spans alone cannot represent macro identity. Do not lose those semantics while
reducing source syntax storage.

Read and classify source once. Resolve declarations into stable IDs; subsequent
phases consume typed representations instead of printing and reparsing source.
Keep per-phase temporaries in reclaimable regions. Hash-cons types and intern
names; use compact references in expression and declaration tables. Measure
before deciding where interning pays for itself. Share immutable syntax across
metaprograms; mutations produce explicitly owned new nodes. LLVM optimization
and object emission must use the same settings as the reference.

## Current implementation

The structural reader streams tokens directly into compact syntax records.
No full token array is retained. It reuses standard-library string/character
helpers and reader configuration semantics. Temporary decoded strings live in a
segmented region recycled after each token and closed at the end of the read.
Diagnostic text is promoted into the tree allocator before temporary storage is
released. Lexing continues after a structural failure so later lexical errors
retain the production reader's diagnostic priority.

Tests compare token spans, kinds, decoded payloads and lexical errors with the
production tokenizer on 32,768 short inputs plus feature fixtures in both native
and Scheme configurations. Structural differential tests compare acceptance and
exact error messages/spans on 7,776 inputs. Other checks cover links, prefixes,
Scheme vector delimiters, deep nesting, lexical-error priority and bounded
literal scratch allocation. The standalone all-Coil corpus validator compares
acceptance/diagnostics to `coil.reader` and streaming tree fields to the token
adapter, including the original compiler and standard library sources.

Numeric atoms are classified once through the production reader's scalar
rules and retained in an eight-byte value array. Each decoded string is copied
once into a byte pool with an eight-byte offset/length record. The node's
existing `first` field stores a payload index for scalar nodes, keeping nodes
at 20 bytes. Source symbols and keywords borrow their spelling from source.
Reader prefixes become canonical lists with explicit synthetic symbol heads;
the head's kind encodes its fixed spelling without allocating name bytes.
This reproduces the original tree topology and source spans. Explicit bounds
checks cover node IDs as well as source and string-storage offsets.

The corpus comparator now checks canonical topology and all scalar payloads
(including float bits and embedded NUL bytes), not just acceptance. Value tests
use separate temporary allocation and inspect results after that region has
closed. A negative control corrupts numeric and string storage to prove the
comparator detects payload differences.

Next phases need manifest policy, generated-declaration resolution, type interning,
generated-syntax hygiene/provenance, expansion and semantic checking.
No user-program build command or complete LLVM backend is implemented yet. No full
compatibility, source-size or performance requirement is claimed achieved.

## Reference discovery, 2026-10-21

The neighboring original repository HEAD is
`33f493dedf38c7126f18ccc4ff68e61ec01655e4`. It has uncommitted changes in
`src/compiler/expander.coil`, `src/compiler/parser.coil` and an untracked
`docs/design/LAYERED_STAGING.md`; leave that work untouched.
The installed `coil --version` instead reports commit `e612ae13f944`, built
2026-10-21. Local `llvm-config --version` reports `23.1.3`.
These are discovery observations, not a pinned benchmark reference. A clean
reference checkout and its own built binary must be established before timing.
Do not compare the neighboring edited source with the installed binary as though
they were the same version.

## Name and declaration indexing

`rewrite.names` owns spelling bytes once per name and assigns stable 32-bit IDs.
An open-addressed table stores four-byte IDs; entries store a 64-bit hash and
32-bit offset/length, never pointers into resizable buffers. Full byte comparison
resolves collisions. Growth rehashes IDs without copying spelling bytes.
Interning an internally borrowed substring preserves its offset across byte-pool
relocation. The empty name has a nonzero ID; zero means lookup absence. Storage
limits return `None`, never silently truncate offsets or identifiers.

`rewrite.declarations` indexes direct, symbol-named source declarations using a
64-bit `(module ID, name ID)` key. Its 24-byte records retain file ID, syntax node
ID, declaration kind and a link to earlier candidates. Collection retains all
same-name candidates; it does not substitute a blanket duplicate rule for Coil's
signature, namespace, forward-declaration and extern rules. Unrecognized forms,
impls, imports, compound binders, macro invocations and malformed forms are
retained as deferred source sites. This is collection, not semantic validation.
The future loader must supply stable file/module IDs and keep the associated
source trees alive for resolution and diagnostics.

Tests exercise 5,000 stable names across repeated growth, buffer ownership,
embedded NUL/empty spelling, long probe chains, internally borrowed substrings
that force relocation, module isolation, same-name candidate chains, source
sites, and accounting for every top-level form. Manifest handling, generated declarations, complete semantic binding, expansion
and type checking remain to implement.

## Source ownership and diagnostic sites

`rewrite.sources` retains each source as separately allocated byte storage,
syntax, an owned path, and a four-byte line-start offset per line. The file
array can move without invalidating source bytes or syntax payloads. Sites are
explicit `(file ID, node ID)` pairs. Callers resolve sites through IDs instead
of retaining pointers to file-array entries. Source trees are parsed once and
stay available to declaration lookup and subsequent semantic phases.

`add!` copies borrowed input once before reading. `adopt!` transfers ownership
of an existing byte ArrayList, including on failure; this is the loader path
that avoids a second file-sized source allocation. The caller must not free or
mutate a transferred list. Store destruction releases every file's path, source,
line index and optional syntax tree through their owning allocators.

Failed source reads are retained with no syntax tree. Their diagnostics refer
to a real file ID and source buffer, preserving reporting after the caller has
released its input. File/source limit errors have source ID -1 because no file
can be retained for them. Diagnostic positions use binary search over line
starts; they are one-based byte columns, including positions at EOF. LF starts
a new line; CRLF therefore counts as one line break. Display-width handling is
separate from these raw positions.

Tests cover buffer ownership, file-array relocation, zero-copy adoption, empty
files, CRLF/UTF-8/EOF positions, failed-source retention, invalid sites, complete
linear-versus-binary location comparison over 2,049 positions, and declaration
site resolution after adding 100 other files. Manifest-driven loading and expansion/checking/code generation remain
unfinished.

## Module graph and import metadata

`rewrite.modules` walks retained syntax once and associates every top-level form
with the module active at that source site. Named module IDs are session-wide;
module zero is the anonymous entry context. Multiple module declarations in one
file and later returns to an earlier module follow the original loader. Import
syntax remains available to metaprograms. A failed file scan rolls back its
new graph forms, edges and module registrations; interned spellings remain valid
session names. The future file scheduler must schedule each source once.

`rewrite.imports` records namespace/alias IDs and source node IDs for selection,
exclusion and rename clauses. This avoids per-import child arrays and copied
spelling lists. Explicit aliases are distinguished from default aliases for the
later namespace resolution phase. Selection queries reproduce the original
ordered rename rule: renames can introduce a selected name even outside the
`:use` list, and hide the old spelling; renames precede exclusions. A reexport
without `:use` republishes exports but refers nothing locally. Repeated clauses
use their final values without allocating replacement clause arrays. As in the
original loader, symbol collection ignores nonsymbol entries within name lists;
rename pairs require exactly two collected symbols.

`rewrite.frontend` feeds each graph form's actual module into declaration
collection, avoiding the incorrect assumption that a whole source belongs to a
single module. It records direct declarations and defers other forms using the
same stable source sites; it neither prints nor reparses any source.

Validation on all 294 files under the original `src` directory discovered 293
named modules and 2,035 explicit imports, with no failed scans or unresolved
namespace targets within that supplied set. Collection retained 13,701 direct
declarations and 3,500 deferred forms, accounting for all 17,201 graph forms.
These are corpus discovery/collection results, not proof of visibility, full
resolution, expansion or compiler compatibility. Unit tests cover lexical
module changes, alias metadata, use/exclude/rename/reexport policy, malformed
imports, rollback and declaration module isolation.

Manifest policy, custom reader execution and complete
semantic resolution remain. The graph and clause records feed the binding
phase described below. There is still no user-program build or complete LLVM backend.

## Binding queries over collected declarations

`rewrite.bindings` builds module-indexed edge adjacency, resolved import targets,
qualified alias lookup and explicit export sets. It distinguishes absent export
lists from empty lists. Explicit export forms union their allowed names; invalid
forms retain diagnostic file/spans. Export-name existence validation must wait
until metaprograms have produced their declarations.

Export lookup checks visibility, then direct declarations, then ordered
reexports. Its explicit frame stack and visited `(module, name)` states terminate
cycles without native recursion. This removes the original resolver's fixed
64-level traversal cutoff; a 1,000-module chain is tested. This extension does
not itself establish full compatibility and must remain visible in differential
validation. Rename-source spellings are interned at table construction so queries
do not mutate names or rebuild declaration tables.

Unqualified lookup prefers direct definitions, then explicit ordinary uses,
then core. Two paths reaching the identical declaration do not create an
ambiguity; two different declarations produce an explicit competing pair.
Explicit core imports replace the default and later explicit core imports
replace earlier ones. Qualified aliases likewise use the latest alias binding;
full namespace qualification is available through an imported namespace or the
current module's own full name. Own qualification can access private local
declarations and wins over a same-spelled import alias when the requested kind
exists locally; otherwise lookup continues through the import.
Kinds are filtered by a caller-provided declaration-kind mask, preserving the
underlying candidate chain for the later semantic namespace checker.

Declaration aliases have a separate module/name-to-target-name table from
namespace import aliases. Lookup preserves the reference's qualification and
declaration stages, crossing at most two written alias steps and returning the
actual target ID. Alias membership comes from program declarations and earlier
aliases; primitives remain loader bindings. Kind filters still apply.
The alias name controls export visibility; an exported alias may expose a private
target without exporting the target's original name. Rename and reexport routes
therefore converge on one declaration identity. Alias records themselves are
excluded from concrete probes. Two-step chains resolve; used three-step chains
remain unresolved, matching the pinned original. Collection rejects malformed,
self-referential and duplicate aliases with retained source sites. Exact diagnostic
text is not yet compatible. Generated targets wait for declaration expansion;
strict validation then reports a located alias-target error. During staging,
invalid primitive targets and reverse-order chains fail lookup before native
metaprogram effects. Unused invalid aliases retain their later strict check.
The shared alias fixture exercises type and function aliases through a renamed
facade. The installed reference compiler builds it and the program exits 42;
the rewrite's binding tests check the same source's declaration identities.

Validation includes export privacy, empty exports, renamed facades, local
shadowing, ambiguity, diamonds, cycles, long chains, kind filtering, repeated
core imports and aliases, and located construction failures. Building tables
for all 294 original source files produced 870 explicit exported-name entries
and 2,027 qualified aliases. The parser's `read-all` binding resolves to the
collected `coil.reader` declaration. These are collection/binding observations,
not proof that every source expression or generated declaration is resolved.

The tracked `tests/fixtures/imports` program was also checked with installed
reference compiler `e612ae13f944`: the renamed-reexport app builds and exits 42;
`hidden.coil` is rejected for accessing the facade's private `secret` function.
The new binding tests read those same fixtures and choose/reject the same
underlying declarations. No performance comparison is inferred from this check.

Ambient core-provider activation/override policy, language profiles, generated
sum constructors and trait methods, semantic aliases, hygiene, export validation
after expansion, expression/type resolution and complete diagnostic fidelity
remain. Query tests over collected source declarations do not cover those gaps.

## Namespace catalog and dependency loading

`rewrite.catalog` discovers namespaces in explicit source roots (directories or
individual `.coil` files), walking iteratively and honoring caller-specified
basename exclusions. Paths are canonicalized with POSIX `realpath` through Coil
FFI, with owned C results released after interning. Directory entry names are
copied before advancing `readdir`. Canonical directory IDs stop symlink cycles;
unknown entry types are probed rather than assumed to be ordinary files.
Duplicate namespace declarations in different canonical files are diagnostics,
not directory-order-dependent choices. A repeated failed discovery still reports
the collision. Entry names with embedded NUL are rejected by canonicalization.

Header discovery uses the same lexer as parsing and ignores module-like strings,
comments, character literals, vectors and quoted data. It does not construct
body syntax and stops at the first actual module name. Unreadable lexical
headers cannot supply a namespace; malformed bodies after a valid module header
are reported only when that file becomes reachable. Storage-limit failure is
kept distinct from absence of a namespace.

Discovery now streams fixed-size chunks and accumulates only a top-level
prefix at a time. A small lexical boundary scanner preserves string, comment,
character and prefix behavior; the existing lexer classifies each completed
prefix once. Prefixes without a module are discarded. Reading stops after the
module header with at most one chunk of read-ahead. No growing prefix is
repeatedly rescanned. Memory depends on the longest pre-header form/leading text,
not the body after a complete header; arbitrarily large preambles are not yet a
constant-memory case. Discovery retains path/name IDs, not candidate body buffers
or syntax trees, and does not reuse persistent catalogs/artifacts across sessions.

Tests compare streamed and buffer discovery with 1, 2, 3, 7, 31 and 4,096-byte
chunks, including long comments/tokens, escaped strings, UTF-8 characters, quoted
data, malformed first module declarations and absolute error spans after earlier
forms. A file with a 2 MiB body after its header requests at most 4 KiB from the
reader and has a live prefix peak below 32 bytes. These are I/O/buffer checks,
not a claim of whole-compiler speed or RSS reduction.

`rewrite.loader` gives each compilation its own catalog, sources, module graph,
declaration index, binding table and canonical-path-to-file map. Files are read
in 4 KiB chunks into an owned growable buffer transferred directly to the source
store. Dependencies are loaded through a growing import worklist. Diamonds and
cycles do not parse a reachable canonical source twice. Imported reader failures
retain the imported file's own diagnostic location, and missing imports retain
the importing form's site. A session can start only once; a new compilation
requires fresh state. Core namespace preloading is explicit at this layer;
provider activation and language-profile policy are not yet implemented.

`rewrite inspect ENTRY CORE ROOT... [--exclude BASENAME]` exercises this pipeline,
using `-` to disable core preloading for intentionally core-free input. It reports
loaded/indexed metadata and does not typecheck expressions or compile programs.
CLI directory exclusions default to `.git`, `.coil`, `.worktrees`, `build` and
`target`; they are inspection-tool policy, not manifest compatibility.

Six focused tests cover header grammar, namespace collisions, canonical path
aliases and symlink cycles, reachable-only parsing, import diamonds/cycles,
missing imports and retained imported-file diagnostics. The renamed-reexport
fixture loads three reachable files from its four-file catalog. Inspecting the
original compiler entry with its source exclusions and embedded core source
supplied explicitly loads 119 files and records 119 modules, 1,263 imports,
10,825 direct declarations and 2,125 deferred forms.

Reproduce the original compiler's relevant source configuration explicitly:

```sh
coil build -o build/rewrite --debug-checks
build/rewrite inspect ../coil/src/compiler/main.coil coil.core \
  ../coil/src ../coil/src/compiler/prelude.coil \
  --exclude prelude.coil --exclude metashim.coil \
  --exclude metashim_wasm.coil --exclude sample.coil
```

The compiler package excludes both metashim variants, which deliberately declare
the same namespace. Its prelude is compiled into the original compiler as core;
passing that one file explicitly models this input without suppressing duplicate
namespace errors or silently dropping core. Automatic Coil.toml workspace,
package/dependency roots, exact path/glob exclusions, configured readers, units,
profiles and providers are still required. The current explicit-root interface
is not a claim of manifest or whole-compiler compatibility.

## Current source observation for streamed discovery

On this turn the neighboring original repository is at
`87d9e42300903e4e16ccf3084f614fb3b82b6504` with additional edits in
artifact_provider, artifact_wire, comptime, driver and expander. It is different
from earlier inspection inputs and remains unsuitable as an immutable benchmark
reference. The streamed loader currently reaches 119 files and 1,263 imports from
that compiler entry, collecting 10,831 direct declarations and 2,125 deferred
forms. Earlier declaration counts are historical observations, not comparable
performance samples. No original repository files were modified by this work.

## Canonical type keys and structural substitution

`rewrite.types` assigns stable, nonzero 32-bit IDs to structural keys. A key has
a kind, an opaque 64-bit identity/payload and canonical child IDs. Nodes occupy
24 bytes and store argument-pool offsets rather than pointers or per-node list
headers. Numeric/source spans and semantic declaration data do not belong in
these shared nodes: each use site retains its own diagnostic identity.

Nominal identities must come from declarations, not bare spellings. Parameter
identities must include their declaring scope and position. Semantic constructors
will define kind/payload interpretation and legality; the interner itself does
not pretend every arbitrary structural key is a valid Coil type. It can retain
constant/convention identities without replacing their semantic tables. Recursive
nominal fields belong in the declaration graph, keeping structural type-argument
edges acyclic. Existing-child validation enforces backward edges at insertion.

Fingerprint buckets retain collision chains and compare the entire key. An
actual 64-bit fingerprint collision is constructed in tests and remains two
separate types. Repeated keys append neither nodes nor argument entries. Interning
arguments borrowed from the table rebases their offsets if the argument pool
moves; tests force relocation and include a nonzero-offset borrowed suffix.

Parallel substitution uses an explicit worklist and per-operation memo table.
`substitute-many!` rewrites an ordered forest with one memo and reusable argument
buffer, sharing visits across signature/body roots. Each work frame holds a node
ID and child cursor (eight bytes), visiting one child at a time; stack storage
follows graph depth rather than fanout. Repeated roots preserve order and share
their canonical output IDs. Input roots are copied into the owned output list
before any interning, so roots borrowed from the argument pool survive relocation.
The single-root API delegates to this same implementation. Empty replacement maps
skip graph traversal after input validation.
Replacement values are inserted as-is rather than recursively substituted again;
unchanged subgraphs retain their original IDs. Specialization can therefore share
all unchanged types and reuse a previously canonical result. Source nodes are
never mutated. Invalid input/replacement IDs fail before any type node is
published. A storage-limit failure during an otherwise valid rewrite is fatal
for that checking operation; it is not a publishable semantic snapshot.

Ten focused tests pass with debug checks, including 5,000 IDs across growth,
full fingerprint collision handling, borrowed storage, parallel substitutions,
invalid inputs and a 10,000-level graph without native recursion. The batch tests
combine a 10,000-level graph, 10,000 repeated roots and a 10,000-child parent,
assert exact canonical node growth, force borrowed-root pool relocation and check
that a later invalid root prevents all publication. The generic-index LLVM test now binds the actual parameter through the instance
registry and typed-body binding phase, then verifies whole-array GEP stride. Source generic calls, binding constraints,
instance discovery and source specialization are still unfinished. These validate
the representation/rewrite layer only. Semantic type syntax, name/alias and
convention resolution, constraints, constant evaluation, type checking,
monomorphization and LLVM lowering are still required. No compiler speed, total
memory or source-size gate is claimed from the 24-byte record size. After batch
substitution, all 235 tests across 28 files pass with debug checks; the driver
rebuilds, and the index fixture exits 42 with empty output at O0 and O2.

## Written type syntax

`rewrite.type_kinds` defines the internal key schema used by the new semantic
reader. `rewrite.type_reader` consumes retained syntax into canonical type IDs.
It handles primitive widths, explicit target-dependent word types, pointer and
reference forms, slices, arrays/vectors/masks, function-pointer conventions,
nominal/application syntax, dyn syntax, packs and constant arguments. Written
and unresolved references have distinct kinds from resolved declarations; bare
spelling is not promoted into a resolved nominal identity.

A context supplies module/file identity, target word width and a map from bound
generic names to their declaration-owned parameter IDs. References encode scope
and interned name; parameters retain their declaring identity. Keywords and
integer/boolean constant arguments remain distinct. Integer constant payloads
preserve their i64 bit pattern, including negative values. Value-parameter
constraints and evaluation are checking work, not parser shortcuts.

`isize`/`usize` normalize to integer types for the explicit 32- or 64-bit target.
The original `(ptr)` shorthand defaults to `(ptr i64)` even on a 32-bit target;
that behavior is preserved. Only valid integer widths (1..65535) are recognized
as primitive names. Other spellings remain unresolved nominal names, matching
the original parser's primitive-lookup fallback instead of prematurely rejecting
possible declarations. Masks normalize to boolean vectors. Convention values
such as `(cc/C)` stay distinct from convention names such as `fast2` until the
convention resolver determines their identities.

Parsing uses explicit frames and a shared temporary child pool rather than host
recursion or a child-list allocation for each type. Completed frames rewind POD
child slots. Extent/convention/shape validation is scheduled in source order so
an earlier invalid element or convention is not hidden by a later arity/extent
error. Diagnostics carry the supplied file ID and selected syntax span. Exact
unsupported-syntax wording and complete diagnostic differential coverage remain
unfinished; successful grammar coverage is not diagnostic compatibility proof.

Five unit tests pass with debug checks. They cover target normalization, builtin
and constant distinctions, written conventions, compounds, scoped unresolved
names, generic substitution into concrete types, located/ordered failures and
10,000 nested pointers. The corpus tool binds generic parameter identities per
collected declaration and parses parameter/return/value-parameter annotations
from direct defn forms. It currently reports 9,359 functions, 31,832 annotations
and 4,257 canonical keys with no syntax failures over the loaded original
compiler entry. The neighboring source HEAD remains
`87d9e42300903e4e16ccf3084f614fb3b82b6504` with its existing local edits.

```sh
coil test tests/type_reader.coil --debug-checks
coil build tests/type_corpus.coil -o build/type-corpus --debug-checks
build/type-corpus ../coil/src/compiler/main.coil ../coil/src \
  ../coil/src/compiler/prelude.coil
```

The corpus tool checks annotation grammar, not complete declarations, bodies,
trait/value bounds, generated methods or macro-produced syntax. Name and alias
resolution, convention evaluation, dyn lowering, pack expansion, constant
constraints, hygiene and expression checking remain. Sharing canonical written
keys does not establish resolved type equivalence before those phases.

## LLVM type lowering

`rewrite.llvm_types` calls the LLVM C API directly from Coil; no C/C++ helper
implementation or original-compiler subprocess is involved in lowering. The
project now obtains its LLVM linkage from `llvm-config` through the native
dependency declaration. This implementation was built and tested against local
LLVM 23.1.3, with API declarations checked against that installation's headers.

A caller initializes a Lowerer in caller-owned storage with a borrowed type
model. The model struct must remain at a stable address until close; immutable
canonical nodes may be appended. LLVM contexts own the resulting type handles.
Closing disposes the context and handle/validation arrays, is idempotent, and
prevents subsequent lookups. Reinitializing an open context is an error. Handles
must not outlive their context. Modules/builders using the context must be
disposed first.

Supported shapes include integers, floats, booleans, void/never return types,
opaque pointers/references, slices, fixed arrays/vectors, and function-pointer
value types. Slices retain the original `{ptr, i64}` storage shape. Signed and
unsigned integers retain separate semantic IDs even where LLVM shares the same
integer type. Function-pointer values lower to opaque pointers; a separate
`raw-signature!` constructs the structural LLVM function type. It does not
classify Coil/C aggregate ABI parameters, attach calling conventions/attributes,
or emit function bodies. The later function emitter must perform those steps.

Validation traverses the complete structural dependency graph, including opaque
pointer pointees, and rejects unresolved parameters/names/conventions. Nominal
references behind pointers may be structurally resolved without emitting a
layout; nominal value layouts remain unsupported. Invalid vector extents,
integer widths and aggregate element shapes fail before LLVM constructors are
called. Structural key validation is not a replacement for semantic checking.
Comptime Code/CodeBuilder representations, target-specific externref lowering,
generic application monomorphization and nominal layout are still required.

Dependency validation/lowering uses explicit worklists. Review replaced repeated
argument-prefix rescans with per-frame child cursors, keeping traversal linear
in graph nodes/edges. Within a live LLVM context, canonical IDs index type
handles and validated-state bytes. Repeated successful lookups take a direct
handle path. This is per-emission context state, not a persistent artifact cache,
and no cold-build speedup is claimed from it.

Five LLVM tests pass with debug checks. They compare LLVM-rendered scalar,
pointer, slice, array/vector and function type shapes; reject unresolved or
malformed keys; exercise closed/reopened state restrictions and an append-growing
model; and lower 10,000 nested arrays without native recursion in the lowering
algorithm. A scalar function using the lowered signature and returning 42 is
constructed with LLVM builders and passes LLVM's module verifier. That test
uses manually formed type keys: it does not demonstrate compiling a source
program, C ABI compatibility, native object emission or generated-code speed.
Existing type-reader tests and the inspection CLI still build/run with the new
LLVM dependency.

### Nominal type-name binding

`rewrite.type_resolver` consumes a borrowed loader-session environment and a
canonical type root. It replaces unresolved struct/sum references and application
heads with declaration identities using the shared kind-filtered binding tables.
Bare and slash-qualified source names obey local/import/core visibility,
including own-module private qualification and declaration aliases. Structured
missing and ambiguity errors preserve the written module/name IDs; rendering
those errors at a specific annotation remains a caller responsibility.

A cursor stack and per-call memo visit reachable DAG edges without native
recursion. Resolved keys and unaffected ancestors keep their IDs. Changed paths
are interned without modifying written keys, so the same parsed key can be
resolved again after a session's declarations change. There is no persistent
name-resolution cache. Work storage is freed on success or failure; interned
partial results remain ordinary canonical nodes if a later sibling fails.

Four debug-check tests use the real loader and shared alias source fixture.
They cover alias identity across routes, generic application heads/arguments,
privacy and kind rejection, invalid roots, unchanged keys and 10,000 nested
pointers. Five existing type-reader tests also pass. The expanded generic alias
fixture still compiles with the installed reference compiler and exits 42.

This pass is not complete semantic checking or a complete compiler pipeline.
Generic arity/bounds, generated declarations, hygienic names,
conventions, constants, dynamic trait descriptors, body checking and layout are
not implemented here. Other written key kinds stay distinct for later passes.

Corpus validation exposed canonical dotted names in real source annotations
(`coil.compiler.ast.Program`, for example). After ordinary unqualified lookup
misses, `module.member` resolves directly against that module's own declarations
and declaration aliases, without import/export visibility. Slash qualification
continues to obey visibility. The final dot separates module and member;
slash, dollar and colon syntax is excluded from this canonical-name fallback,
following the original resolver's qualification rules. A shared source fixture
checks private dotted type annotations and aliases with the reference compiler.

The annotation corpus now runs nominal binding after parsing each annotation
and returns failure if syntax or nominal binding fails. On the current original
compiler tree, all 31,820 annotations from 9,359 direct functions pass nominal
binding (6,187 canonical keys, including written and resolved variants). Before
dotted lookup, 1,188 annotations failed. These are observations of a mutable
source checkout, not a pinned performance corpus. Success includes primitive
annotations and keys whose non-nominal written descriptors remain unresolved;
it does not establish convention, constant, trait or full semantic correctness.

### Constant reference binding in types

The name-binding entry point is now `resolve-names!`. In addition to nominal
references it binds `UNRESOLVED-CONSTANT` keys to `CONSTANT-REFERENCE` keys with
constant declaration IDs. The declaration-kind mask excludes functions, types
and mutable definitions. All bare/slash/canonical visibility and alias rules
are shared with nominal binding. Array/vector extents and explicit `(const N)`
arguments therefore converge on the same declaration identity. Literal values
and scoped generic parameter keys retain their identities.

This is binding, not evaluation: a named extent stays a constant-reference key
rather than being replaced with the constant's value. Evaluation must still
handle expression dependencies, computed constants, cycles, value kinds and
extent range checks before LLVM can consume such a type. Conventions and dynamic
trait descriptors remain written keys for separate semantic passes.

Six resolver tests pass with debug checks, including constant aliases through a
facade, canonical private constants, array/vector extents, idempotence and
private/wrong-kind rejection. The reference compiler accepts the shared fixture's
array annotations using bare and imported constant aliases; its executable exits
42. The 31,820 compiler annotations still pass the expanded name-binding pass;
this corpus observation does not establish constant evaluation or full checking.

### Nominal headers and application arity

`rewrite.nominal_headers` builds a declaration-ID-keyed map after collection.
Each 12-byte header retains a parameter-vector node, body node and parameter
count. Parameters/bounds/fields remain borrowed source syntax. Struct headers
recognize parameters only when two vectors are adjacent, after keyword/value
options; sum headers consume a leading parameter vector independently of their
variants. This extracts header shape, not parameter/bound, annotation, field,
variant or layout legality. Rebuild metadata after generated declarations change.

Arity checking walks the canonical DAG in postorder with cursor frames and a
visited map. Nominal/application keys must have metadata and match the target
parameter count, including aliases. Unresolved nominal names, parameter
applications and packs produce a pending result, rather than passing as checked.
A known application's header is still required when an argument is a pack.
Temporary stack/map storage is freed on every outcome; canonical keys are not
modified. Kind/bound checks and pack substitution remain separate obligations.

Four focused tests cover generic and nongeneric struct/sum headers, options,
constant parameters, aliases, missing/excess arguments, pending packs, invalid
identities and 10,000 nested pointers. Shared type-test setup now lives in
`tests/type_fixtures.coil`. The expanded shared source fixture builds with the
reference compiler and exits 42. Both the corpus runner and reference compiler
reject `tests/fixtures/arity/invalid.coil`, where Box expects one argument but
receives two. The corpus runner returns 1 for syntax/binding/arity errors and 2
when arity obligations remain pending.

On the current mutable compiler checkout, all 31,820 annotations from 9,359
functions pass name binding and arity checks, with no pending obligations. This
still excludes generated declarations, bodies, field checking, bound/kind rules,
constant evaluation, convention/dynamic resolution, layouts and LLVM emission.

### Generic parameter kinds

`rewrite.parameter_kinds` collects direct function/struct/sum parameter scopes
into a declaration/position map. Zero denotes a type parameter; a positive
canonical ID denotes a value parameter's declared type. The same key is used by
PARAMETER nodes, so a scoped argument's kind is recovered without its spelling.
All binder names are in scope before value-type annotations are parsed and
resolved. Target word size is explicit. The owning interner is refreshed in the
borrowed resolver environment after parsing to account for storage relocation.
The table owns only map storage and borrows canonical IDs from its type model.

Positional checks distinguish type arguments, value parameters, integer/bool/
keyword literals and unevaluated constant references. Literal integers follow
the original signed/unsigned width rules, including 1-bit and widths beyond 64;
no shift by the host word width is performed. Keyword value types use the
resolved core declaration identity. Kind/range errors preserve owner, parameter
position and argument/type IDs. Missing scopes and values needing evaluation
remain pending. Packs defer positional pairing for the entire application.
Arity must be checked separately before checking application kinds.

The corpus tool builds scope metadata once, then checks each resolved canonical
application once by scanning its topological node table; it does not rewalk all
roots for this pass. On the mutable original compiler tree it collects 144
parameter slots and checks 456 applications, with zero pending checks/failures.
All 31,820 annotations still pass name and arity checking. Seven focused tests
cover source scopes, signed/unsigned limits, 32/64-bit target widths, bool and
keyword arguments, invalid value types, cross-kind errors and pending evaluation.
Both reference and rewrite reject the shared kind/range negative fixtures.

This does not check trait bounds, declaration duplicates, every generic binder
form, methods/traits/generated scopes, all value-type declaration legality,
extent evaluation or complete generic type validity. Exact diagnostic rendering
and source-to-LLVM compilation remain incomplete. No final performance, memory
or line-count gate is established by this checkpoint.

### Function signature collection

`rewrite.signatures` collects direct explicitly typed `defn` signatures into a
single parameter pool and a declaration-keyed map. A parameter record carries
name/type/site IDs and positional/pack flags (four u32 fields); a signature
carries its parameter range, generic-vector node, return type/site, body node,
written convention node and macro-variadic flag (eight u32 fields). Sources and
canonical type IDs are borrowed from the owning session/model. No per-function
parameter arrays or copied body/annotation trees are allocated.

Type annotations are parsed and name-bound in their declaration's generic
scope. `parameter_kinds/bind-scope!` is shared between metadata and signature
collection, using the same owner/position identities. Ordinary parameter names
are interned directly from source; only pack names use a reusable spelling
buffer to append `...`, matching the original parser's binder normalization.
Positional-only syntax, `&`, pack ellipsis requirements and empty bodies are
retained. Conventions remain source syntax (zero means the default C convention)
until convention evaluation and ABI checking; they are not declared LLVM-ready.
Errors retain source diagnostics or declaration/node resolution context. Failed
builds discard their whole signature table and work storage; partial canonical
keys may remain in the caller's append-only model until its session is freed.

The corpus runner now consumes this collector instead of its independent
signature parser. It collects 9,359 functions and 22,461 parameters, checking
the same 31,820 annotations (including function value-parameter annotations).
Arity and the 456 canonical application-kind checks still pass. Four focused
signature tests cover real alias sources, generic identity, source sites,
positional/pack/macro forms, malformed signatures, target widths and error
context. Seven existing parameter-kind tests still pass. The arity/kind/range
negative fixtures remain rejected. A reference-built temporary program accepts
the positional/pack/macro signature forms and returns 42.

This collector is not a full function checker: inferred/macro-generated
signatures, declaration legality, annotations, convention evaluation, trait
bounds, body checking, calling ABI and source-to-LLVM emission remain incomplete.

### Typed bodies and structural LLVM control flow

`rewrite.bodies` checks a first expression subset: integer/bool literals,
parameter references, sequences and conditionals. Its IR nodes have six u32
fields (kind, type, source site, operand range, payload). Integer payloads share
canonical integer-value keys; expression types are separate. Operand IDs point
backward in a postorder tree. The owning declaration identifies the retained
source file. A cursor stack schedules left-to-right checking without native
recursion. Context supplies integer widths, and void contexts wrap values in
explicit discard nodes so evaluation remains represented. Bool/integer
conditions follow the original checker; place loads and additional conversions
remain unsupported rather than being silently assumed. Unknown forms/scopes
and conversions retain structured context, distinct from source errors.

`rewrite.llvm_bodies` calls LLVM's C API directly from Coil. It validates all
node shapes, type/operand ranges, single-use tree edges, signature consistency
and context ownership before adding a function to a caller-owned module. It
rejects unsupported kinds, custom conventions and duplicate function names.
An explicit emission stack constructs branch/join blocks and typed PHI nodes;
integer conditions compare against zero. Void joins have no PHI. Actual branch
end blocks are tracked through nested conditionals. Two reusable stack arrays
supply PHI inputs. SSA handles and work arrays are temporary; LLVM owns emitted
functions/blocks through the module. The module must be disposed before the
borrowed type-lowering context is closed.

Five body tests and four LLVM-body tests pass with debug checks. Tests exercise
contextual narrow literals, parameters, integer/bool conditions, void discards,
unsupported references/forms/conversions, source diagnostics, nested PHIs,
module validation, duplicate names, malformed sharing and 10,000 nested
sequences through checking and LLVM lowering. Five existing LLVM-type tests also
pass. `tests/fixtures/bodies/main.coil` flows through source reading, signature
collection, body checking and LLVM emission; the test writes `build/body-main.ll`.
LLVM Clang 23.1.3 compiles/links that IR and its executable exits 42. The installed
reference compiler builds the exact shared fixture and also exits 42. This is
functional evidence, not a fair full-compilation performance comparison.

The lowering is structural scalar lowering, not complete C/Coil ABI handling.
The validation command supplies the native target through Clang; production
target/object/link handling is not implemented in the rewrite driver. General
calls, local bindings, ownership, effects beyond this subset, aggregate ABI,
coercions, inferred/generated bodies, macro execution and custom conventions
remain unfinished. This stage does not establish complete function legality.

The corpus runner's optional `--bodies` mode returns 2 for unsupported bodies or
pending conversions. Against the newer mutable source checkout at
`de1b1de194dca747c358cced4de4189bdfb5fe66` plus local edits, it collected 9,366
functions / 31,834 annotations; signature/arity and 456 application-kind checks
passed. Body checking handled 136 functions and explicitly rejected 9,230 as
unsupported, with zero source errors or pending conversions. These counts are
partial coverage, not full compiler acceptance. An unclosed form was observed
during concurrent source edits and disappeared on the next run; it was not a
reproducible open compiler bug. The runner now prints loading-error context.

### Immutable lexical bindings

`rewrite.local_scopes` holds binding records keyed by hashes of borrowed symbol
sites. Each bucket retains an undo chain and lookup compares full source
spellings, so hashes do not define identity. Checkpoints restore prior heads and
remove newly introduced names. No local-name strings are copied into the global
interner. The body context borrows the stable scope object through a pointer;
internal array/hash storage can grow without leaving a stale copied descriptor.
Scope arrays and maps are freed when checking a function finishes or fails.

Body checking now supports immutable scalar `let` pairs, including sequential
initializers, repeated names, parameter shadowing and branch-local scopes.
Initializers are checked before their new names are published, without a forced
return-type expectation. The let body uses the surrounding expectation. Empty
bodies, odd binding vectors and void bindings are source errors. Mutable,
reference/aggregate and unresolved-generic binding behavior remains unsupported
until place/copy/ownership rules and inference are available.

LET operands retain initializer evaluation followed by the body sequence. LOCAL
nodes refer to completed initializer IDs, without duplicating their expression
trees. The checker restores its scope before returning a let's result. It keeps
one checkpoint and a source cursor per work frame; body syntax is recovered from
the retained let site rather than duplicated in every frame.

LLVM validation retains structural single-use checks while separately proving
LOCAL references are active lexical definitions. An explicit tree walk activates
each initializer only after checking it, removes inner definitions on scope exit,
and rejects sibling-branch or self-reference escapes before module mutation.
Emission evaluates initializers once and reuses their SSA handles. Nested
conditional initializer PHIs are checked with LLVM's verifier.

Two scope tests, eight body tests and five LLVM-body tests pass. Coverage adds
checkpoint restoration, collision-chain full-name equality, 1,000 distinct
bindings without global interning, 10,000 nested scopes, sequential shadowing,
invalid bindings and forged sibling-branch reads. The shared native fixture now
uses sequential bindings and nested shadows; both generated-IR/Clang and the
reference compiler executables return 42. This is functional subset validation,
not complete program/ABI validation or a performance comparison.

The latest corpus at original commit `0f078bc149e7428150d1bcad3934aa98518837be`
(clean before/after the observed run) has 9,374 functions and 31,855 annotations.
Signature/arity and all 456 application-kind checks pass. Body subset coverage
remains 136 checked and 9,238 unsupported, with no conversions pending or source
errors; the command returns 2. The new feature has not increased complete-body
coverage in this corpus yet. General calls, mutation, ownership, inference,
hygiene/generated identifiers and the remaining expression forms still need
implementation. Full compiler compatibility and acceptance gates remain open.

### Direct scalar calls

`type_resolver/lookup-text` shares the existing bare/slash/canonical visibility
and alias policy with body calls, without interning combined source spellings.
Body checking resolves call payloads to actual declaration IDs. Local bindings
shadow callable names; those indirect calls remain unsupported. Direct calls
currently require a monomorphic, non-macro, default-convention scalar signature.
Arguments are checked left-to-right with their parameter types as expectations;
call results use the declared return type. Named arguments, explicit type-argument
vectors, generic/pack/reference/aggregate calls and custom conventions remain
unsupported. An arity mismatch stays pending because the original language may
choose a method via its arity-directed fallback. Full call/trait resolution is
not established by accepting this direct-call subset.

Signature flags now identify a nonempty generic parameter list without enlarging
records. The body checker still accepts supported generic identity bodies, but
calling/LLVM emission must wait for specialization.

The LLVM backend has a per-module function registry. Prototypes may be declared
before bodies, allowing forward, self and mutual recursion. Emission can fill an
existing registered declaration once; duplicate bodies and name/owner mismatches
are rejected. Calls validate the declared signature, module, argument count,
return/parameter LLVM types, calling convention and non-variadic shape before
adding caller instructions. Missing callees and wrong prototypes leave a new
caller absent from the module. Call-site validation inspects native declarations
without allocating a temporary type array; emission reuses one argument buffer
per function and leaves temporary call results unnamed. The registry owns only
its hash storage; LLVM functions remain module-owned. Module/signature/model
state must remain alive and immutable throughout the compilation's emission.

Ten body tests, nine LLVM-body tests, six resolver tests and four signature tests
pass with debug checks. Tests cover renamed callable aliases, narrow argument
contexts, local shadowing, pending call forms, void calls, forward/mutual recursion,
missing/wrong prototypes and 10,000 nested call arguments without native recursion.
The shared native fixture now calls an alias of a self-recursive helper, while
retaining nested lexical shadows. Reference and generated-IR/Clang executables
both exit 42. Clang still performs native object/link validation; this does not
establish a complete build driver or foreign ABI compatibility.

The latest mutable original corpus has 9,378 functions / 31,876 annotations.
Signature/arity and 457 generic application checks pass. The body subset checks
328 functions, leaves 9,050 unsupported and returns 2, with zero pending
conversions or source errors. The input changed since the earlier 136-function
observation, so this is coverage evidence, not a fixed-input performance result.
Full generic/trait/macro call semantics, coercions, ownership, custom conventions,
target/object/link production and the final acceptance gates remain incomplete.

### Floating body literals

Body FLOAT nodes retain canonical binary64 source bits under FLOAT-CONSTANT keys,
separate from runtime FLOAT types. The expected float type selects f32 or f64;
without a float expectation, literals default to f64. LLVMConstReal performs the
same conversion as the reference backend, preserving negative zero and rounding
f32 halfway values to even. This adds no fields to body nodes or traversal frames
and uses the existing canonical-key pool. LLVM validation rejects payloads of the
wrong kind before adding a function or body. Float arithmetic and general numeric
coercions remain incomplete.

Validation covers source-bit preservation, contextual widths, float arguments,
conditional float results, inferred local types, LLVM verification, and malformed
payload rejection. `tests/fixtures/bodies/float_reference.coil` independently tests
rounding and signed zero with the original compiler. These checks establish no
whole-compiler speed, memory, size, or program-performance gate.

### Type ascriptions in bodies

The checker recognizes the reader's empty keyword head for `(: value Type)`,
parses Type with the shared iterative type reader, and resolves names with the
same resolver as signatures. Generic variables reuse signature scope identities.
The child receives the ascribed expected type, including literal range/width
checks and explicit void discards. The enclosing expression retains its own
expected type, so ascriptions do not bypass conversion checks.

`bodies/check!` now takes the owning mutable Names table and an explicit target
word size. The body context borrows that stable table object through a pointer;
name resolution refreshes the interner snapshot after annotation parsing may grow
its buffers. A body-local generic map is freed on success and failure. No syntax
or local names are copied into a second symbol table. ASCRIPTION is a unary typed
IR node; LLVM verifies its child's type and reuses the child's native value.

Fifteen body tests and twelve LLVM-body tests pass. New coverage includes generic
and imported nominal types, pointer types, void ascriptions, 32-bit isize context,
malformed ascriptions, literal overflow, conversions, missing types, 1,000 new
qualified annotation spellings followed by call resolution, and 10,000 nested
ascriptions through LLVM verification. The shared executable fixture returns 42
through candidate LLVM emission and the original compiler. Current mutable
compiler corpus observation remains 328 checked bodies and 9,050 unsupported
(exit 2); no coverage or performance improvement is inferred from this checkpoint.
Complete type legality, coercions, specialization and ownership remain unfinished.

### Resolved scalar cast primitives

Declaration kind 13 retains `defprimitive` forms. Body call lookup requests both
defn and primitive kinds, preserving module visibility, renames and reexports.
A resolved simple `(defprimitive NAME :cast)` dispatches the cast opcode, while a
normal function named cast remains a call. Other primitive opcodes and typed or
expanded declaration forms remain unsupported. Opcode dispatch borrows declaration
syntax; reading its opcode adds no allocation or opcode-name pool.

CAST uses the existing 24-byte node and iterative expression traversal. Its target
uses shared annotation parsing/name resolution; its operand is synthesized without
an expected type, matching explicit cast semantics (so casting integer 256 to u8
truncates rather than rejecting a contextual u8 literal). The initial supported
pairs are integer/integer, integer/float, float/integer, float/float, raw pointer/
integer and raw pointer/raw pointer. References, functions and other forms remain
explicitly unsupported. Implicit widening of numeric variables is not introduced.

LLVMBuildCast selects sign or zero extension using source signedness, float-to-int
using target signedness, and width-specific truncation/extension. Equal-width
integer and raw-pointer casts reuse the native value. Validation rejects malformed
pairs before adding a function or instructions. The checker also preserves an
existing error instead of overwriting it with an enclosing conversion failure.

Validation: 18 body, 14 LLVM-body, 2 declaration and 8 binding tests pass, plus the
independent original-compiler scalar-cast semantics test (43 total). The shared
alias/recursion/ascription/cast fixture returns 42 through both compiler paths.
Current compiler source observation at HEAD 3936847be1b873befc5626437c370ece19ef0244:
663 bodies checked, 8,715 unsupported, zero conversions pending or source errors;
the corpus command still exits 2. The observed compiler inputs have 9,378 function
signatures and 31,876 annotations. Full compilation remains unavailable; none of
the required speed, memory, compiler-size or generated-program-performance gates
is established by these checks.

### Numeric primitives and literal unification

Resolved simple defprimitive declarations now dispatch add/subtract/multiply,
signedness-directed divide/remainder, explicit unsigned divide/remainder, bitwise
and/or/xor, shifts and all six numeric comparisons. Float and integer spellings
share the reference compiler's numeric opcode semantics. The scalar_ops module
shares opcode validity and LLVM opcode/predicate selection with validation and
emission. Invalid combinations remain unsupported; unary/special/overflow and
vector primitives are unfinished.

Operands synthesize independently and unify at the first concrete type, or the
first operand's type when both are literal expressions. Only same-category
numeric literal expressions change width or signedness implicitly. Raw integer
literals retain range checks. Arithmetic, conditional and sequence/let tails
propagate literal eligibility with an ephemeral byte per node; casts, calls and local/parameter references are concrete. Ascriptions propagate
the checked child eligibility; contextual literal conversions are concrete. Unification inserts
explicit CAST nodes. This also fixes literal branch unification and permits a
literal arithmetic expression to convert to its surrounding expected width.
The flag array is freed on completion/failure and is absent from retained Body;
node/frame sizes remain unchanged. Traversal never recursively walks a subtree.

LLVM emits ordinary wrapping add/subtract/multiply without nsw/nuw, selects
signed/unsigned divide/remainder/right shift, and uses ordered float comparisons
including ordered-not-equal. Float arithmetic receives no fast-math flags. The
validator checks two equal operand types, opcode legality, and result type before
module mutation. A forged invalid opcode is rejected without adding its function.

Validation: 20 body tests, 17 LLVM-body tests and 1 independent reference-compiler
numeric semantics test pass. Coverage includes instruction selection, mixed-width
and signedness rejection, literal coercion on either side (including nested literal
expressions), range errors, narrow wrapping results, NaN comparison behavior, and
10,000 nested arithmetic expressions. The shared executable fixture uses calls,
recursion, ascriptions, casts, addition and comparison and returns 42 via both
compiler paths. Current mutable original compiler corpus: 684 checked bodies,
8,694 unsupported, zero pending conversions/source errors; exit 2. These tests do
not establish full compatibility or any whole-compiler acceptance/performance gate.

### Short-circuit logical source forms

Variadic and/or and unary not now reuse the existing conditional checker and LLVM
emitter. A temporary LOGIC frame borrows a suffix source cursor and records its
mode in the existing payload field. Each suffix is planned in constant time and
scheduled with the explicit work stack; there is no recursive syntax expansion
or copied source tree. Before publication, the frame becomes ordinary CONDITIONAL
IR, so LLVM needs no new logical opcode or traversal path. Node/frame sizes are
unchanged. Source cursors advance only after the condition, preserving the rest
when an implicit constant branch is scheduled first (or).

The semantics follow the original parser: empty and is true, empty or is false,
and a singleton returns its operand unchanged. Multiple operands become nested
conditionals with implicit Boolean arms. Nonterminal conditions accept bools and
integers, while a terminal operand is checked as a branch result; void contexts
can discard it. Not is exactly a conditional with false/true arms and requires
one operand. Shared type, range, scope and reference-condition checks still apply.

Validation: 23 body tests, 19 LLVM-body tests and 1 independent original-compiler
logical-semantics test pass (43 total). Body checking covers a 10,001-operand form;
LLVM verification covers 2,001 operands. Tests cover identities, singleton values,
integer conditions, branch/result types, malformed not, scope failures, implicit
branch cursor ordering and Boolean PHIs. The shared executable contains diverging
calls in skipped and/or operands and returns 42 through candidate LLVM compiled at
-O0 and -O2 and the original compiler. Those runs use five-second timeouts and are
correctness checks, not optimization-level performance comparisons.

Current mutable compiler source observation: 9,379 function signatures, 31,879
annotations, 698 checked bodies, 8,681 unsupported, zero pending conversions/source
errors; corpus exit 2. The original source changed during this turn (artifact_provider
has an uncommitted edit at HEAD 3936847be1b873befc5626437c370ece19ef0244), so these
counts are not a fixed-input comparison. Full compilation, metaprogramming and all
whole-compiler speed/memory/size/generated-program-performance gates remain open.

### Unary integer primitives

Resolved primitive opcodes now cover inot, clz, ctz, popcount and bswap. A unary
node retains the operand's integer type and synthesizes the operand independently
of its surrounding expected type. Unary expressions are concrete for numeric
coercion, matching the original checker. Known scalar nonintegers and malformed
arity produce source errors; generic/reference semantics remain unsupported.
Byte swap accepts 8-bit integers or widths divisible by 16, with 8-bit identity.

LLVMBuildNot emits complement. The other operations use LLVMLookupIntrinsicID and
LLVMGetIntrinsicDeclaration with one overload type. Constant base-name slices
and stack arrays avoid per-operation Coil heap arrays or generated names. LLVM
owns/reuses the overloaded declarations. ctlz/cttz receive is_zero_poison=false,
so zero returns the integer width. The validator checks arity, integer type,
width/opcode legality and exact result/operand type before adding the caller.
Node/frame sizes are unchanged; no intrinsic table or cross-compilation cache
was added.

Validation: 25 body tests, 21 LLVM-body tests and 1 independent original-compiler
unary semantics test pass (47 total). Width coverage includes i7, u8, i16, u32,
i48 and u128, with rejection of i7 byte swap and noninteger operands. The tests
also verify renamed primitive imports, concrete result types, defined zero flags,
8-bit byte-swap identity and forged invalid IR rejection before module mutation.
The shared native fixture exercises all five unary operations, including zero
counts, and returns 42 through candidate LLVM compiled at -O0 and -O2 and the
original compiler. These are functional checks, not speed comparisons.

Current compiler corpus observation: 700 checked bodies, 8,679 unsupported,
zero pending conversions/source errors, with 9,379 signatures and 31,879 source
annotations. Exit 2 still denotes incomplete compilation. Full compatibility,
metaprogramming, specialization/ownership, production compilation and every
whole-compiler acceptance/performance target remain unfinished or unproven.

### Rotates, high-half multiplication and overflow predicates

The shared binary opcode table now includes rotl, rotr, mulhi and integer
add/subtract/multiply overflow predicates. The existing operand unifier supplies
one integer width and signedness; rotates and mulhi preserve that type, while
overflow operations return bool. Floating operands produce source errors. No
node/frame fields or new IR kinds were required.

Rotates use overloaded llvm.fshl/fshr with identical left/right data operands,
retaining modulo-width shift counts. Mulhi extends both operands to twice their
width using source signedness, multiplies, logically shifts by the original width
and truncates. Overflow uses signed/unsigned with.overflow intrinsics and extracts
the Boolean field. Overloaded declaration lookup is shared with unary intrinsics;
constant name slices and stack argument/overload arrays avoid Coil scratch heap
buffers and generated intrinsic names. LLVM owns the declarations. Validation
checks integer operand types and the special Boolean result contract before
caller mutation.

Validation: 27 body tests, 23 LLVM-body tests and 1 independent original-compiler
special-integer semantics test pass (51 total). Tests cover renamed imports,
float rejection, i7/u8/i64/u128 IR, signed/unsigned overloads, widened i14/i256
multiplication and invalid overflow result types. The reference fixture checks
rotation by zero, width and greater-than-width counts, signed negative high
products, unsigned high products, and overflow boundaries. The shared executable
checks all six operations and returns 42 through candidate -O0/-O2 and original
compiler paths under five-second execution timeouts. These are functional tests,
not optimization-level performance comparisons.

The current corpus at original source HEAD 9a27caad462dfd661bb6c64a88a618e19cd09bcb
still checks 700 of 9,379 function bodies; 8,679 remain unsupported, zero pending
conversions/source errors. It checks 31,879 annotations and exits 2. Full compiler
compatibility, ownership/specialization/metaprogramming and production compilation
remain incomplete; the uncached speed, compiler LOC, memory and generated-program
performance acceptance gates remain unproven.

### Explicit scalar memory operations

Resolved primitive opcodes now support scalar alloc-stack, load and store!.
Primitive declaration lookup reads the final keyword after borrowed descriptive
metadata, matching typed alloc-stack declarations. Known runtime operations reject
a bare named answer type reserved for compile-time code operations. Generated
primitive declarations, global declaration validation and code-operation answers
remain part of unfinished expansion/semantic work.

Pointee types come from canonical pointer/ref/mut-ref keys. Loads accept raw
pointers and either reference kind; stores require raw pointers or mutable
references, validate the place before checking the value, and check the value
against the pointee type. Store's expression result is canonical i64 zero, matching
the reference checker/backend, rather than the stored value or void. Scalar
integer/float/bool/raw-pointer cells are supported. Aggregate/owning values,
reference-valued cells, implicit place reads/borrows, and reference-parameter call
coercions remain incomplete.

ALLOC/LOAD/STORE fit the existing node and explicit work frames. LLVM allocation
is emitted at the expression's evaluation point, preserving explicit alloc-stack
behavior. Load/store use alignment 1, matching the reference's conservative
alignment for arbitrary places. A scalar load is its SSA snapshot; later stores
do not replace it. Store traversal evaluates the destination before its value.
Validation checks pointees, exact value types, mutability and canonical result
type before caller mutation. Allocation pointee types are lowered during
validation even when opaque-pointer lowering did not otherwise populate them.
Node/frame sizes are unchanged; syntax and type metadata remain borrowed/shared.

Validation: 29 body tests, 25 LLVM-body tests and 1 original-compiler memory test
pass (55 total). Tests cover typed primitive metadata, read-only/mutable reference
bodies, stack cells, nested pointer cells, branch-local allocation and pointer
PHIs, scalar alignment, literal range/type failures, and rejection of forged
read-only stores before function creation. The shared executable checks retained
load values, destination-before-value side effects and store-result zero. It
returns 42 via candidate -O0/-O2 and original compiler builds under five-second
timeouts; these are functional checks, not performance comparisons.

Current mutable compiler corpus: 9,380 signatures, 31,883 annotations, 700 bodies
checked, 8,680 unsupported, zero pending conversions/source errors; exit 2.
The original source changed during this turn, so no fixed-input delta is claimed.
Full compatibility/metaprogramming/production builds and all uncached speed,
compiler LOC, compiler memory and generated-program performance gates remain open.

### Scalar reference value contexts and call borrowing

Scalar references now read through explicit LOAD IR in expected-value coercions,
conditions, binary primitives, scalar casts and bare immutable initializers.
Branch joins handle a scalar place/value pair and references differing only in
mutability. Raw pointers remain values/addresses according to the operation; they
are not implicitly dereferenced as numeric values. Reference parameters/results
are supported for scalar pointees in direct calls. Explicit mut borrowing checks
writability and preserves address semantics when cast to a raw pointer. A bare
immutable initializer copies a scalar reference; an explicit mut initializer
keeps a read-only alias to its place.

BORROW nodes use existing payload storage to distinguish address views, read-only
value spills and explicit mut borrows. Call coercion requires explicit mut intent
for mutable-reference arguments unless the source is a raw pointer. Writable
references can supply matching raw-pointer parameters; read-only references
cannot. A raw pointer lent as a pointer value is spilled rather than confused
with borrowing its pointee. Read-only scalar values use entry-block spill slots,
with the initializing store at the argument's evaluation point, preserving
snapshot and argument evaluation order without per-iteration implicit allocation.
Node/frame sizes remain unchanged. The scalar recursive coercion call has a fixed
one-level bound: its target is a non-reference scalar and argument borrowing is
disabled for that call; source traversal remains iterative.

Two reference-compiler details are covered explicitly. A matching direct load
lent to a read-only parameter lends the original place; an arithmetic value using
that load gets a snapshot spill. The checker reuses the load's fresh IR node as
an address borrow when applicable, preserving the structural-tree contract.
Compound reference arguments synthesize first and borrow at their root, so an
if/not argument's branches never inherit an invalid reference-result expectation.
Cast operands preserve explicit borrow addresses while bare scalar references
read their values before conversion.

Validation: 31 body tests, 26 LLVM-body tests and 1 independent original-compiler
reference-value test pass (58 total). Coverage includes conditions, numeric and
cast reads, branch joins, immutable copies/aliases, mutable forwarding, pointer
value borrowing, compound arguments and mutability rejection. LLVM verifies
reference calls/results, value spills and entry-block alloca placement. The native
shared fixture distinguishes direct-load aliases from expression snapshots,
reads before later arguments mutate storage, checks explicit address casts and
raw-pointer forwarding, and returns 42 via candidate -O0/-O2 and original
compiler paths under execution timeouts. These are correctness checks only.

Current mutable original corpus: 9,380 signatures, 31,883 annotations; 700 checked
bodies, 8,680 unsupported, zero pending conversions/source errors, exit 2. Full
aggregate/affine borrowing and ownership, mutable local bindings, specialization,
metaprogramming and production compilation remain incomplete. The required
uncached 10x speed, half compiler LOC, minimal compiler memory and generated-program
performance gates remain unproven.

### Mutable scalar locals and reserved assignment

Mutable let binders now store the actual symbol site in lexical scope entries,
so lookup, shadowing and rollback keep borrowing names from source. A bare
initializer reads a scalar reference when needed and initializes an independent
mutable slot. An explicit mut initializer preserves an alias, with the binder's
mutability selecting writable or read-only view semantics. Copying from a read-only
reference is legal; forming a writable alias of it remains illegal. Integer,
float, bool and raw-pointer values are supported; aggregate/affine bindings and
ownership remain unfinished.

BORROW payload 3 represents a mutable local slot using the existing node/frame
layout. Its result is a mutable reference to its scalar child's type. LLVM reuses
the spill helper: branch-local allocations move to entry, while initialization
stores remain at the binding's evaluation point. Existing entry-block instruction
order is preserved for local slots. Bare pointer initializers copy pointer values
into their own cells, rather than aliasing the pointed-to data. LLVM validation
checks the local slot's mutable result type and exact scalar initializer type.

Two-argument bare or dot-qualified set! lowers to the existing STORE operation;
other arities retain normal call resolution. Reference testing also confirmed that
numeric/unary primitive dispatch has priority when a primitive is named set!,
and similarly for and/or/not/if/do/mut parser heads. This priority is now handled
before those core parser forms. Macro expansion, including let's descriptive
source behavior, is still a separate unfinished compiler phase.

Validation: 33 body tests, 28 LLVM-body tests and 3 independent original-compiler
reference tests pass (64 total). Coverage includes copy/alias semantics, read-only
source copies, shadowed initializer lookup, pointer cells, Boolean/float slots,
assignment permissions/types, ordinary three-argument set! calls, primitive
priority and entry-block allocation of branch-local slots. The shared executable
checks these interactions and returns 42 through candidate -O0/-O2 and original
compiler builds under execution timeouts. These remain functional checks rather
than speed comparisons.

Current source corpus at original HEAD dadb586f12c8f674b90171dd47d4a1f51a088809:
9,380 signatures and 31,883 annotations; 716 checked bodies, 8,664 unsupported,
zero pending conversions/source errors; exit 2. Full compilation, metaprogramming,
ownership and specialization remain incomplete, and every whole-compiler speed,
LOC, memory and generated-program-performance acceptance gate is still unproven.

### Non-returning calls and branch joins

The scalar body subset now accepts `never` function results. Calls retain their
logical bottom type while LLVM uses a void prototype with the `noreturn`
attribute and an explicit unreachable terminator. Registered callee contracts
are checked before emission. Bottom values coerce into scalar and void result
contexts; reference arguments still reject them, matching the original compiler.
Conditional joins choose the surviving arm's type, or the contextual result type
when both arms are bottom. Arithmetic with bottom operands follows the existing
numeric unification rules. Immutable bottom initializers are supported; mutable
bottom slots remain outside this subset.

The iterative emitter stops visiting subsequent operands on a terminated path,
but still visits the other arm of a conditional. Only live predecessors reach the
merge. Two live scalar arms use a PHI; one live arm reuses its dominating value;
no live arms end the merge with unreachable. Source traversal continues checking
all expressions, including unreachable tails, before emission. Ascriptions may
contain a bottom child without inventing a runtime value. No loop, break, continue
or explicit return forms are implemented by this change.

Validation: 34 body-checker tests and 29 LLVM-body tests pass. The new verifier
coverage includes both branch orientations, no surviving arms, void contexts,
non-returning call arguments and conditions, sequence tails, immutable bindings,
ascriptions and arithmetic/comparisons. It checks that later calls are absent
from the emitted module. Three invalid source cases are rejected both by the
rewrite and by independent original-compiler builds: a returning never body,
an invalid unreachable sequence tail, and a bottom reference argument. The
shared executable's surviving branches return 42 through candidate LLVM -O0,
-O2 and original builds under five-second execution timeouts.

Current corpus at original HEAD dadb586f12c8f674b90171dd47d4a1f51a088809:
9,380 signatures, 31,883 annotations, 717 checked bodies, 8,663 unsupported,
zero pending conversions/source errors; exit 2. This remains incomplete subset
coverage, with no whole-compiler acceptance or performance claim.

### Loop targets, exits and backedges

The flat body IR now includes LOOP, BREAK and CONTINUE. Structural operands
remain backward-only and tree-shaped. Each body owns a compact u32 target-to-loop
node table, populated as loops enter and finish; this requires no second tree
traversal. Control IDs are allocated before checking children and remain distinct
from final postorder node IDs. Checking adds a 20-byte record per loop and uses
the existing borrowed-name hash/undo scope representation for labels. Unlabelled
transfers use the current target directly. Shadowed labels restore on loop exit;
neither lookup nor source traversal recursively walks nested loops.

Each loop statement is checked in discard context, including unreachable tails.
Break values use the target's expected type when available. Otherwise exits join
concrete equal types or scalar places and values, matching the original compiler;
numeric literals from different inferred widths do not silently unify. Bare
breaks carry canonical i64 zero, or no value for an expected-void loop. A loop
without an expected type or a value-delivering exit has type never. When a context
supplies a type, even a non-exiting loop retains that contextual type, as in the
original. Expected never still rejects returning breaks.

A BREAK's place operand can decay to its final target value type at the transfer
site. This is explicit in the IR's transfer contract and validator; it lets later
exits establish a value join without rewriting already-emitted structural edges
or loading a place after the loop exits. Place-only equal-type joins preserve the
pointer. LLVM creates exit PHIs lazily when the first live break is emitted and
adds one incoming value per transfer with fixed stack scratch. Fallthrough and
continue branch to the loop header. No live exits means an unreachable exit
block. Nested loops may transfer directly to any active enclosing target.

Validation first checks the entire target table, including forward target result
keys. Structural and lexical passes reject missing/duplicate targets, sibling
control edges, invalid break result types and invalid backedges before mutating
the LLVM module. Existing 24-byte IR nodes, 44-byte checker frames and 32-byte
LLVM frames retain their sizes; target metadata is separate.

Tests cover 3,000 nested shadowed labels in checking and 1,001 nested loops in
LLVM verification, scalar/void and inferred exits, place joins, explicit and
fallthrough backedges, nested outer break/continue, malformed forward type keys,
and sibling-edge rejection. The shared executable returns 42 through candidate
LLVM -O0/-O2 and original builds with five-second execution limits. Twelve invalid
loop programs independently reject under the installed original compiler.
Resolved numeric primitive declarations named loop/break/continue retain their
priority over parser core forms, verified against the original compiler.

This implements scalar loop control within the existing body subset. Block*,
return-from/macros, cleanup/defer exits, affine/aggregate ownership, specialization
and full compilation remain unfinished. The whole-compiler speed, LOC, memory
and generated-program-performance acceptance gates remain unproven.

Checkpoint validation: all 153 tests across 21 project unit-test files pass with
debug checks, plus the independent original numeric-core-priority test. The loop
LLVM test also verifies i7, f32, bool and raw-pointer exits. Latest mutable-source
corpus observation: 9,390 signatures / 31,910 annotations, 720 checked bodies /
8,670 unsupported, zero pending conversions or source errors; exit 2. Original
HEAD remains dadb586f12c8f674b90171dd47d4a1f51a088809 with concurrent uncommitted
edits. These counts are neither a pinned baseline nor an isolated coverage delta.


### Labeled blocks

The checker now implements the core block* form using a checking-only BLOCK
frame. Its entire body is checked as a sequence in the target's result context,
then wrapped in an implicit BREAK and published as the existing LOOP IR. Explicit
early exits and the implicit tail join through the same concrete/place-value
rules. Empty blocks are valid in void context; a value context still requires a
value. Unreachable tail expressions continue to be checked. No new LLVM emitter
path or structural edge direction is needed, and the published IR contains no
BLOCK nodes. Planning a block does not scan its body before scheduling the one
sequence check.

Blocks enter the label scope without replacing the current unlabelled loop
ID. A control record now retains its label site (20 bytes total) so a transfer
can detect an intervening block shadowing the nearest loop's label with one
hash lookup rather than scanning the nesting stack. A labeled continue may
restart a block, matching the original compiler. Shadowed labels restore on
scope exit, and unlabelled control cannot leave a block without an enclosing
loop. These rules match the original parser's lexical block behavior.

The standard library's block and return-from forms remain ordinary Code
metaprograms. Their expansion to block*/break must be performed by the future
general metaprogram phase; no name-specific macro substitution is added here.
Defer/cleanup exits and ownership also remain unfinished.

Validation covers 3,000 nested blocks with backward structural edges, early
and tail exits, empty void blocks, inferred place/value joins, nested label
shadowing, block restarts, and break/continue through blocks to an outer loop.
The shared executable returns 42 through candidate LLVM -O0/-O2 and original
builds under five-second execution limits. Eleven invalid block programs reject
both in the rewrite and in independent original builds. The independent numeric
primitive priority test now includes block* and passes.

Checkpoint validation: all 156 tests across 21 project unit-test files pass with
debug checks. Latest mutable original corpus: 9,391 signatures / 31,921 annotations,
720 checked bodies / 8,671 unsupported, zero pending conversions or source errors;
exit 2. Original HEAD remains dadb586f12c8f674b90171dd47d4a1f51a088809 with concurrent
uncommitted edits. No isolated coverage delta, full compatibility or performance
claim follows from these observations.

### Native object generation and executable publication

The CLI now provides an end-to-end native build path for the implemented scalar
subset. It uses the existing discovery/loader, signature collector, body checker
and LLVM emitter; the original compiler is not invoked by the resulting build
command. The compiler executable itself still needs bootstrapping with the
original compiler because full self-hosting is unfinished.

llvm_target owns a native target machine, LLVM target data and LLVM-owned triple.
It registers AArch64 or X86 from the native triple and uses LLVM's host CPU and
feature strings. The target-data pointer size drives signature/body checking,
and the module receives its triple and data layout before lowering. PIC object
code supports native executable linking. LLVM's default O0/O1/O2/O3 pipeline and
matching code-generation level are selected explicitly, with O2 the CLI default.
Modules are verified before and after optimization. Verification is not repeated
after every individual optimization pass. Object emission returns an LLVM-owned
memory buffer which remains valid after disposing the IR module/context.

compiler owns one fresh type model, signature table, lowering context and native
module. It declares prototypes first, using unique declaration-ID symbols for
helpers and internal LLVM linkage. This preserves forward/mutual recursion and
avoids collisions between equal source names in different modules. Each body is
checked, emitted and freed before moving to the next function; the whole body
IR set is never retained. Fresh environment snapshots account for interner growth.
The module, type cache/model and signatures are released before artifact linking.
Unsupported top-level forms/declarations, unresolved exports, unsupported
primitive opcodes, invalid helpers and unsupported entry signatures produce
errors rather than being omitted or hidden by optimization/dead-code removal.

The initial driver accepted only a parameterless i32 entry. The native entry
adapter described below now handles the documented i64 and argc/argv forms too.
Complete foreign/aggregate ABI, expansion/specialization, ownership and full
semantic checking remain unfinished. Object-only output is the executable's intermediate object,
not a completed library/export mode. Roots and core selection remain explicit;
package manifest policy and cross-target selection are not implemented here.

artifacts creates an exclusive private directory beside the output. It writes
an object there, invokes the requested system linker driver with exact argv
(default cc), and renames only the completed artifact into place. Object-only
mode skips linking. Failed compilation/write/spawn/link/publication preserves
existing output. Temporary files/directories and process resources are cleaned
up; a wait failure requests child termination/reaping before finalization.
Relative temporary paths start with ./ so a basename beginning '-' is not a
linker option. No shell command string is constructed. LLVM diagnostics are copied
into allocator-owned errors and disposed through the correct LLVM message APIs.

Validation: all 161 tests across 24 project unit-test files pass. Added tests
exercise repeated target lifetime, O0/O2 objects, invalid IR verifier diagnostics,
closed/reopened machines, unsupported forms and entry ABI, unused invalid helper
bodies, atomic failure preservation, literal paths containing whitespace/shell
metacharacters, and successful direct linking/execution. The shared scalar
fixture and a new multi-module fixture with duplicate helper names return 42
through direct native builds at O0/O2; the multi-module original build also returns
42. Object-only output links independently with cc and returns 42. CLI integration
checks cover failing/missing linker drivers, invalid entry ABI, preservation of
existing outputs and removal of temporary build directories. All validation ran
locally on this Mac; other native hosts are not yet verified.

These establish an executable path for a partial compiler, not self-hosting,
complete compatibility or whole-compiler acceptance. No build-speed, minimum
memory, source-LOC or generated-program-performance gate is established here.

### Fixed foreign C declarations

The signature collector now reads extern declarations with unnamed parameter
types, strict return/trailing-form validation, optional linker-symbol strings
and written convention expressions. Default convention is C, as in the original
parser. Signature flags add foreign (4) and C varargs (8); the shared signature
record remains 32 bytes. Explicit linker strings are sparse owner-to-source-site
metadata and borrow already-decoded source bytes. No parameter binder names are
invented or interned. Option duplicates, malformed convention syntax, invalid
linker strings (including empty/NUL), misplaced ellipses and declaration bodies
are source errors. Written conventions and varargs remain recorded for later
semantic/ABI resolution rather than being interpreted by spelling.

Calls use the shared declaration resolver with extern included in its kind mask.
The implemented C ABI supports signed/unsigned 32/64-bit integers, f32/f64, raw
pointers and void/never results. Narrow integers/bool need ABI extension attributes;
i128, references and aggregates need additional ABI rules; all remain explicitly
unsupported here. The registered native AArch64/X86 targets use direct LLVM/C
signatures for the supported scalar shapes. No ABI behavior on other targets is
claimed. Explicit conventions and C varargs likewise remain unsupported.

LLVM prototypes use actual foreign linker names, while defined helpers keep
internal declaration-ID symbols. Compatible foreign aliases share a native
function only when types, C convention, external linkage, empty body and noreturn
contract agree. Incompatible declarations reject compilation, and compiler entry/
helper symbol conflicts reject before emission. Foreign declarations have no
checked/emitted body. Calls preserve void evaluation and never terminators using
the existing IR/emission paths. The validator also bounds-checks callee return
and parameter type keys before following them, including caller-supplied registries.

All 165 tests across 24 project unit-test files pass with debug checks. Added
coverage includes declaration metadata/options, varargs retention, malformed
source, compatible/incompatible shared linker prototypes, unsupported ABI shapes,
conflicting noreturn contracts, reserved-symbol collisions and invalid callee
keys rejected before adding a caller. The foreign fixture returns 42 via direct
native O0/O2 and independent installed-original builds. It exercises abs/llabs,
fabs/fabsf, memset pointer arguments/results, a void srand and an untaken abort.
The O0 object imports the expected C symbols, with exactly one abs symbol for all
aliases. Twelve malformed declaration cases independently reject in the original,
including a linker string containing NUL. These are functional checks, not timing
or generated-program-performance comparisons.

Latest mutable-source inspection: 9,392 defined functions plus 537 foreign
declarations, 33,495 annotations, 23,566 parameters and 6,495 canonical keys;
all arity/kind checks complete. Defined body subset: 721 checked, 8,671 unsupported,
zero pending conversions/source errors; exit 2. Foreign declarations are excluded
from body counts. The original checkout was concurrently changing (observed HEAD
bc0f84cbb84a492c2c8a423914c12d9940cba285 with uncommitted edits), so these numbers
are not a pinned baseline or an isolated coverage delta. Reference compiler
validation used the installed dadb586f12c8 build.

A reproducible original-compiler issue was recorded in coil-bugs under
for-direct-boolean-vector-parsed-as-type-arguments: iterating a direct Boolean
vector fails with an iter arity error, while binding the vector first works.
The original project was not edited; the test uses a named collection. General
convention evaluation, varargs, complete ABI/ownership, expansion, specialization,
metaprograms, full compilation/self-hosting and all acceptance gates remain open.

### Native process entry adaptation

The language guide documents an i64 process status, and existing programs use
argc/argv parameters. llvm_entry now separates that language callable from the
public C entry. Every defined function, including the selected source main,
receives an internal declaration-ID symbol. After the bodies are emitted, an
external C main with i32 argc, opaque argv pointer and i32 result calls the
selected internal function using its ordinary signature. The source-call registry
is unchanged by the adapter, so recursive/source calls never re-enter the
process boundary or accidentally truncate their intermediate result.

Supported source entry results are i32/u32/i64/u64 or never. Parameters may be
empty, one i32/u32/i64/u64 argc, or argc followed by a pointer to pointers to i8/u8.
Non-generic default-convention entries are supported; other return/argument
shapes and explicit conventions remain unsupported. The source file must still
define exactly one main. Existing positional-only parameter metadata is allowed;
pack parameters are not.

The C argc value is forwarded directly for 32-bit source parameters and
zero-extended for 64-bit ones, using the operating system's nonnegative count.
argv is forwarded directly, borrowing the OS argument vector/strings without
copying or allocation. A returning 64-bit status is truncated to C int; 32-bit
statuses retain their bits. A never entry instead emits an unreachable terminator
and marks the public adapter noreturn. The ordinary internal function's declared
return type remains intact for all language calls.

Before adding the public symbol, the adapter validates the entry shape, model
keys, registry entry, module/context ownership, exact LLVM prototype, default
convention, required noreturn contract and absence of an existing main symbol.
Invalid entries/keys and duplicate emission add no public function. The adapter
uses one LLVM builder and fixed stack arrays for two parameter/argument handles;
no expression IR records or per-source-body metadata are added.

Validation: all 169 tests across 25 project unit-test files pass with debug
checks. New LLVM tests inspect the C prototype, internal language callable,
recursive call target, argc extension/status truncation, noreturn contract and
failure-before-publication behavior. Six executable fixtures match independent
installed-original builds at candidate O0/O2: argc/argv with strlen on argv[0],
recursive main with signed argc/unsigned argv bytes, a single unsigned argc,
non-returning exit, a status above 32 bits and a negative status. Expected exits
are 42 and 255 respectively, with additional varied-argument checks returning
2, 40 and 41 identically in original and candidate executables. Earlier shared
scalar, multi-module and foreign-call fixtures still return 42 at both levels.
Every execution has a five-second timeout. These are compatibility/correctness
checks rather than timing comparisons.

This removes the initial parameterless-i32 restriction, including supporting the
rewrite's own source-level entry signature. It does not establish self-hosting:
full expansion, aggregate/ownership semantics, specialization, metaprograms,
conventions/ABI, complete compilation and every whole-compiler acceptance gate
remain unfinished. Other native hosts remain unverified.

### Static text literals and first-class slice descriptors

The body IR now includes STRING and CSTRING leaf nodes. Their payload is a
source decoded-text range ID, not a type/constant key. Types match the original
checker: ordinary text is (slice u8), C text is (ptr i8). String types stay
concrete; they do not participate in numeric literal inference or silently decay
to pointers. The validator checks type shape, range index and offset/length bounds
before adding LLVM functions or globals. Offset arithmetic widens to i64 before
addition, preventing u32 range wraparound from passing validation.

Body retains two borrowed views of the source's immutable decoded text/range
pools. Sources must remain alive and immutable through body emission. No literal
bytes/range records are copied into typed IR, and the 24-byte expression node
layout is unchanged. The per-body views are fixed overhead, not per-literal
allocation. The existing production pipeline checks/emits/frees one body at a
time and retains the owning source session. LLVM copies the byte span into its
own constants during emission, so subsequent source-buffer changes cannot alter
the emitted data. Borrowed views are never freed by free-body!.

Both literal kinds use private constant byte-array globals with one added NUL,
preserving embedded NULs and all decoded bytes. Ordinary string values are a
first-class {ptr, i64 length} constant. Length counts decoded bytes, includes
embedded NULs and excludes the compiler-added terminator. UTF-8 ordinary strings
therefore count bytes rather than code points. Globals retain address significance
and are not deduplicated or marked unnamed_addr by the emitter, matching the
original backend. Literal creation is scheduled with expression emission, so
terminated paths do not create globals for later expressions.

Internal signatures/IR now accept resolved slice descriptors as first-class
values, allowing immutable bindings, direct calls/returns, conditionals and loop
exits to reuse existing SSA/control lowering. A non-returning call argument also
works in slice-value context without inventing a descriptor on a terminated path.
Scalar borrowing/storage remains separate: mutable aggregate locals, aggregate
loads/stores, aggregate reference coercions and foreign aggregate ABI are not
silently enabled. In particular foreign slice arguments/results still reject.
Library operations such as len/data need the later method/LLVM-IR/metaprogram
phases, rather than name-specific substitutions in this literal implementation.

All 176 tests across 25 project unit-test files pass with debug checks. Added
coverage verifies concrete string types, zero-copy source views, embedded NULs,
UTF-8 byte lengths, empty strings, slice calls/PHIs/loop exits, LLVM-owned copies,
address-significant globals, invalid range/index rejection without module mutation,
unreachable literal suppression and unsupported ABI/storage boundaries. The native
fixture exercises CString puts/strlen/strcmp/write, aliases versus distinct literal
addresses and slice forwarding. Candidate O0/O2 builds and an independent original
build return 42 with identical stdout bytes, including a literal NUL. Executions
use five-second timeouts. Invalid string/slice/pointer type conversions also
reject under the original compiler; mutable slice binding is a known unfinished
feature in this rewrite, not claimed supported.

Latest mutable corpus observation: 9,393 defined functions, 537 foreign
declarations, 33,498 annotations, 23,568 parameters and 6,505 canonical keys;
459 generic applications checked, zero pending/failed arity/kind obligations.
Body checker: 800 checked, 8,593 unsupported, zero pending conversions/source
errors; exit 2. The original checkout was concurrently changing near observed
HEAD fdb3f505ab7e6e3ef96ed019481fc2fda9fbd5f8, so this is not a pinned baseline or
isolated coverage delta. This is checker coverage, not full native compilation.
The original installed compiler supplied the reference builds; LLVM 23.1.3 was
used locally. No whole-build speed, minimum memory, LOC or generated-program
performance acceptance gate is established. Full expansion, ownership,
specialization, metaprograms, ABI, complete compilation and self-hosting remain
unfinished.

## LLVM IR templates: standalone construction stage

`llvm_template.coil` expands the general `primitive/llvm-ir` template syntax and
constructs a standalone internal, alwaysinline helper module. It takes borrowed
LLVM structural type spellings and a compiler-generated helper name, appending
to caller-owned output. Expansion does not retain per-operand rewritten copies
of the body: it scans the template and writes substitutions directly. Module
construction temporarily owns one expanded body and traverses its lines twice
to hoist declarations without allocating a line array. All scratch is freed.
Inputs must not alias the output buffer. Type spellings must not contain template
placeholders; currently lowered structural LLVM types meet this restriction.

Compatibility includes textual substitution in comments and quoted IR, unchanged
unknown placeholders, leading-zero prefixes and descending numeric-index
replacement behavior. With two operands `$t10` means operand 1's type followed
by `0`; an installed-original probe using two i64 operands successfully compiles
an i640 computation and exits 42. Numeric scanning is bounded by operand count,
so long decimal suffixes cannot overflow. Declaration hoisting preserves the
original space-only trim and `declare` prefix rule, leaving grammar diagnosis
to LLVM. Templates are not restricted to particular slice library operations.

Eight tests cover substitution, actual slice construction/extraction text,
module construction, declaration hoisting and LLVM parsing/verification, including
an intrinsic declaration and void helper. This is a tested component, not source
language support: body checking, helper parsing diagnostics, verification,
interning, linking, calls and generic method/metaprogram integration remain.
The original backend already interns helpers by substituted module text to avoid
quadratic repeated linking; the rewrite must preserve that property. Interning
within a compilation does not establish any uncached whole-build speed claim.

All 184 tests across 26 unit-test files pass with debug checks at this checkpoint.

## LLVM helper parsing, interning and linking

`llvm_helpers.coil` owns a compilation-local registry over a borrowed destination
LLVM module. Canonical substituted module text, with the helper name elided, is
interned in the existing byte-pool/name table with full hash collision equality.
Distinct original templates producing identical substituted text share a linked
definition. Key bytes are retained once per distinct helper; handles borrow LLVM
definitions. The registry must be released before its module/context and must
not be used after optimization, which can delete or replace LLVM functions.
This is in-memory compilation work sharing, not persistent build caching.

New helpers are parsed in the destination's context and verified in an isolated
module before mutation of the destination. Parse and verifier failures return
owned diagnostics without publishing keys. The helper receives external linkage
during linking so LLVM retains it even before callers exist, then internal linkage
in the destination. Its parsed module receives the destination target triple and
data layout. Generated names skip occupied functions, globals, aliases and ifuncs.

Linking temporarily installs a Coil C-convention diagnostic callback and restores
the context's previous callback and opaque context afterward. LLVM diagnostic
messages are copied into allocator-owned errors and disposed through LLVM's API.
The linker consumes the source module on either outcome. Since linking can
partially mutate its destination, failure poisons the registry: no subsequent
lookup can return cached handles from that compilation. The caller must discard
the compilation module on that error. Registry destruction frees its key/handle
storage, leaving the LLVM module alive under its caller's ownership.

Six tests cover repeated reuse, substituted-text equivalence, separate signatures,
parse and verifier failures without module mutation, actual slice IR, shared
intrinsic declarations, all four kinds of global-name collision and owned linker
errors without process termination. A custom prior diagnostic context is restored
after linking. A native intrinsic helper called by an LLVM-built public main
produces objects through the rewrite target pipeline at O0 and O2. Both linked
programs and an independent original source build exit 42 with empty stdout and
stderr under five-second execution timeouts (LLVM 23.1.3; installed original
008ab97a49ca). These are functional checks, not performance comparisons.

The registry still needs connection to source body checking, IR schema validation
and call emission, including source diagnostics and non-returning operands.
General source `primitive/llvm-ir`, generic library methods and metaprograms remain
unsupported. The complete compatibility, speed, LOC and memory gates remain open.

All 190 tests across 27 unit-test files pass with debug checks at this checkpoint.

## Source LLVM IR expressions and native helper calls

Body checking now resolves a `:llvm-ir` primitive through the normal declaration
and import machinery. It checks `(operation RESULT [operands...] "BODY")`, reads
the result annotation, synthesizes each operand without a contextual result type,
and retains the template's decoded-text range ID in a new LLVM-IR node. The node
remains 24 bytes; its operands use the existing postorder pool and its template
borrows the source syntax pools. Index zero is a valid template range ID.

Operands preserve their synthesized reference types, including bare mutable
locals: `$tN` is `ptr` and `$N` is the place address. An ordinary value read must
be explicit when the template expects a scalar value. This matches the original
backend and avoids applying call-argument coercions to this primitive. Void
operands and source `void`/`never` result types reject, matching the original type
validator. Numeric, pointer, scalar-reference, slice and vector types currently
use this path; unresolved nominal/array places remain incomplete.

The native function registry lazily creates one helper registry for its module,
shared across emitted function bodies and released before LLVM module/context
cleanup. Functions without LLVM IR expressions incur no helper-registry heap
allocation. Only after all operands finish on a live path does emission print
their LLVM types, retrieve/link a verified helper and emit the call. It reuses the
function's argument scratch buffer; one temporary spelling array borrows complete
LLVM-owned type messages and frees them through LLVMDisposeMessage on both error
and success. There is no redundant array of message pointers. A terminating
operand skips later operands, their literal globals and helper materialization.

Whole-body schema validation checks operand/result kinds and widened template
bounds before body/module mutation. Helper parse, verify and link errors retain
the Coil expression's source site and an owned LLVM diagnostic. Error propagation
releases builders and scratch; compiler error destruction releases the diagnostic.
The CLI renders the source location and preserves existing output artifacts.
A failed or wrong-module helper registry cannot be reused for body emission.

Vectors now pass as immutable first-class values through bindings, calls, returns,
branches and loop exits. Scalar borrowing/storage and the foreign C ABI gate stay
separate: this does not enable vector foreign arguments/results or mutable vector
storage. Array support needs further place semantics. The original's
`param-body-ref-type` exposes array parameters as immutable references in bodies;
provisionally treating those parameters as SSA arrays would change `$tN` from ptr
to an aggregate and miscompile valid templates. That provisional path was removed;
array parameters, array places, aggregate borrowing and ownership remain required
work. Slice descriptor values and vector parameters do not have that array rule.

Eight new tests cover reference operands, zero-copy template text, imports and
renames, ordinary functions named llvm-ir, malformed shapes, return-only/void
rejection, shared helpers across bodies, source-owned diagnostics, terminating
operands, invalid range/index rejection before module mutation and object builds.
All 198 tests across 27 unit-test files pass with debug checks. The native fixture
`tests/fixtures/llvm_ir.coil` constructs/extracts slice descriptors, mutates and
loads a scalar place, shares an intrinsic helper and computes with vectors through
internal functions and a conditional. Direct candidate O0/O2 builds and an
independent installed-original build exit 42 and print `LLVM templates\n` under
five-second execution timeouts. A failed CLI template build reports its source
line and preserves a sentinel prior output. These are functional checks.

The non-returning operand probe uncovered an original-compiler verifier failure
(instructions after a terminator); it is filed in coil-bugs as
`llvm-ir-never-operand-emits-after-terminator`. The rewrite independently compiles
and runs that probe with exit 42. Original source was not changed.

Latest mutable original-corpus observation near HEAD
008ab97a49cab28dbd8d4b27af197328f74a1b96: 9,394 defined functions, 537 foreign
declarations, 33,507 annotations, 23,576 parameters and 6,505 canonical keys;
459 generic applications and 144 parameter slots; zero pending/failed nominal
arity or generic-kind checks. Body checker: 813 checked, 8,581 unsupported, zero
pending conversions/source errors; exit 2. This is checker coverage, not native
compiler coverage or an isolated delta against a pinned baseline. Installed
original 008ab97a49ca and LLVM 23.1.3 supplied local validation. Full methods,
expansion, specialization, ownership, ABI, metaprograms and self-hosting remain
unfinished. None of the complete-build performance, LOC, memory or generated-code
performance acceptance gates is established.

## Slice and vector places

Storage and reference operations now use the supported direct-value predicate
(scalar, slice descriptor or vector), consistently in body checking and whole-body
LLVM schema validation. This enables mutable descriptor/vector locals, readonly
and mutable references, explicit stack allocation and aggregate loads/stores.
No new IR kind, per-expression field or compiler-side retained pool is needed.
The existing LLVM alloca/load/store and entry-spill implementation handles these
values with their already-lowered LLVM types.

Bare mutable initializers copy the current value, so subsequent writes affect
independent slots. Explicit `(mut place)` initializers alias; the binder decides
whether that alias is readonly or writable. Reference reads load values in value
contexts, while mutable arguments still require explicit mutation intent and
readonly references cannot store. A completed load passed by value is a snapshot;
when passed to a matching readonly-reference argument, the explicit load instead
lends its original place. Slice and vector runtime probes confirm both cases
against the original. Pointer-valued loads retain the existing separate spill rule.

Every memory load/store retains alignment 1. Tests inspect all load/store
instructions in the place fixture's generated main and require byte alignment;
a native probe uses deliberately unaligned descriptor and vector pointers inside
a malloc-owned buffer, then frees it. Loop slots are hoisted to the entry block,
while initialization remains on the current binding path. A verifier test checks
both properties, and a repeated-runtime-binding fixture checks updated values.
This avoids allocating a fresh slot on every loop iteration.

Store validation also accepts a non-returning right-hand side when the destination
is a supported writable place. The destination type and permission still validate;
emission stops when evaluation terminates and does not emit the store. A readonly
descriptor store forged below the checker rejects before native module mutation.
Foreign aggregate arguments/results remain behind the unchanged C ABI gate.
Array/nominal places, aggregate ownership and custom ABI remain unfinished.

Seven new tests exercise body types/permissions, exact shape matching, native
objects, per-instruction alignment, readonly-store schema rejection, loop-slot
placement and terminating store values. All 205 tests across 27 unit-test files
pass with debug checks. Direct candidate O0/O2 and an independent original build
of `tests/fixtures/value_places.coil` exit 42 with empty output under five-second
execution timeouts. Runtime checks include copy independence, explicit alias
permissions, readonly temporary spills, place identity for borrowed loads,
snapshots across later operand mutation, slice control joins, vector references,
loop reinitialization and unaligned accesses. Candidate O0/O2 also compile and run
a descriptor assignment whose value exits 42. The installed original rejects
that program during LLVM verification; it is recorded in coil-bugs.

Two external issues were recorded after reading coil-bugs rules and checking for
existing reports: `mutable-pointer-equality-infers-an-extra-pointee` and
`descriptor-assignment-never-value-emits-after-terminator`. The former arose while
comparing mutable LLVM block-pointer locals to immutable pointers in a test;
explicit usize address comparisons keep the test's intended checks valid. The
original checkout was not modified. Local installed original 008ab97a49ca and LLVM
23.1.3 supplied validation.

Latest mutable corpus near original HEAD
008ab97a49cab28dbd8d4b27af197328f74a1b96: 9,394 defined functions, 537 foreign
declarations, 33,507 annotations, 23,576 parameters, 6,506 canonical keys; 459
generic applications, 144 parameter slots, zero pending/failed arity or kind
checks. Body checker: 813 checked, 8,581 unsupported, zero pending conversions or
source errors; exit 2. This remains front-end coverage rather than native compiler
coverage. Full expansion, specialization, methods, ownership, metaprograms and
self-hosting are incomplete; no final speed, LOC, memory or generated-program
performance gate is established.

## Copyable array places and parameter boundaries

Arrays whose elements currently lower to non-owning LLVM runtime values are now
accepted by value/storage eligibility. Source signatures retain their canonical
array parameter types. `bodies/parameter-type!` derives a canonical readonly
reference for a plain array parameter at body/call boundaries, without rewriting
the signature. `llvm_bodies/parameter-native` lowers that parameter to an LLVM
pointer while validating its full source array type through the existing lowerer.
Explicit array references already lower to pointers. Call validation checks both
the readonly-reference operand schema and the actual callee prototype. Parameter
nodes cannot forge plain array values or mutable references for readonly parameters.

The source distinction matters even though both representations are LLVM pointers:
copyable plain array arguments borrow existing places, including mutations observed
through a second explicit alias. A newly returned array value receives a readonly
spill when passed to a plain array parameter. Immutable bindings initialized from
existing array references preserve readonly legacy views; bare mutable bindings
read and copy into independent slots. Fresh immutable array values receive their
own readonly slots. These rules reuse existing BORROW/LOAD/STORE kinds and the
24-byte node layout. Array values travel through explicit loads, stores, returns,
conditionals and loop exits using the existing structural LLVM array type.

Native internal array results remain first-class LLVM aggregate results. The LLVM
target backend handles their machine return convention consistently at callers
and callees; the runtime fixture reads both ends of a 1,024-byte returned array at
O0/O2. Array parameters use pointers and do not copy or allocate on callee entry.
No whole body or per-use source tree is retained. Canonical derived readonly types
are interned once per distinct array type and reused across checks.

Seven new tests cover signature preservation, body/call reference modes, immutable
views, mutable copies, permission failures, extent mismatches, native prototypes,
forged value/mutable parameter rejection, nested and zero-length arrays, native
object generation and continued foreign-aggregate rejection. All 212 tests across
27 unit-test files pass with debug checks. The native fixture
`tests/fixtures/array_places.coil` uses the general LLVM IR primitive to construct
arrays. Candidate O0/O2 and an independent original build all exit 42 with empty
output under five-second timeouts. It checks place identity, mutation observed
through plain array parameters, independent copies, snapshots returned into fresh
bindings, explicit array loads, value/control joins, nested/empty arrays, recursive
calls and the large return boundary. No new external bug was encountered.

This is array place/boundary support, not complete array language support. Source
array literals, contextual element checking, array-to-slice coercions and indexing
remain required. Affine nominal elements are still rejected by unresolved/nominal
native type lowering; array modes must account for ownership before those layouts
are enabled. Function-pointer call/signature lowering must reuse these parameter
modes when that pipeline is introduced. Foreign aggregate ABI, nominal places,
methods, specialization, expansion/metaprograms and self-hosting remain incomplete.

Latest mutable corpus near original HEAD
008ab97a49cab28dbd8d4b27af197328f74a1b96: 9,394 defined functions, 537 foreign
declarations, 33,507 annotations, 23,576 parameters, 6,513 canonical keys; 459
generic applications and 144 parameter slots; zero pending/failed arity/kind
checks. Body checker: 813 checked, 8,581 unsupported, zero pending conversions or
source errors; exit 2. This remains checker coverage, not native compiler coverage
or an isolated delta against a pinned baseline. Local LLVM 23.1.3 and installed
original 008ab97a49ca supplied validation. The full speed, LOC, minimum-memory and
generated-program performance acceptance gates remain unproven.

## Array literals and array-to-slice borrows

Runtime vector syntax now checks as an array literal when it is a value rather
than a call's type-argument vector. `type_syntax.coil` mirrors the original parser's
syntactic distinction using an iterative worklist; it does not resolve/intern types
or copy syntax. Flat symbols/constants need no worklist heap allocation. Quoted
forms and boolean-only vectors stay values. Call planning then resolves ambiguous
symbol vectors without building speculative types or evaluating expressions:
generic type binders retain the type reading, local values select arrays, and
global values select arrays only when no declared type shares their name. Other
type-shaped vectors retain the type reading; a named-field tail also forces it. The
same decision serves methods, constructors, ordinary calls and argument retries;
lexical identities also preserve caller-local names in generated vectors.

The first inferred element determines the value type. Inferred places are read as
values, so literals copy their elements; explicitly requested reference element
types are checked exactly. Array/slice contexts provide element types and array
extents. Empty literals require that context; empty slices are null descriptors.
Non-storable void/never element types reject. A dependent extent that still needs
specialization defers as unsupported rather than inventing a numeric length.

Contextual array/slice types reach direct call arguments and value-producing
wrappers (`do`, conditionals, loops). The argument expression synthesizes before
its call-boundary borrow, while its children are checked in their value context.
The context is recovered from the immediate parent call's typed parameter, so the
checking frame is 44 bytes. This distinction preserves observable behavior:
a bare array argument borrows its existing place; a `do` expression checked to an
array produces a snapshot before a later argument mutates the original place.
The native fixture verifies both rules against the original.

Three new IR kinds use the existing 24-byte record and operand pool: ARRAY (28),
ARRAY-SLICE (29), EMPTY-SLICE (30). Checking temporarily uses the array frame's
payload for its inferred element type; published nodes clear it to zero. No
per-expression retained pool is added. Native schema validation checks array
extents, operand types and slice element compatibility before module mutation.
Terminating elements suppress aggregate construction and later literal globals.

Array lowering constructs one LLVM constant base containing all constant fields
and undef placeholders for runtime fields, then inserts only those runtime fields.
This avoids repeated whole-array constant insertion/folding and keeps construction
linear in element count. The function's argument scratch is reused. There is no
intermediate array of rewritten source or per-element compiler callback recursion.
Arrays borrowing as slices use their static extent and original array address;
a true rvalue gets backing storage. An explicit array load is rewritten to borrow
its original address, avoiding a full copied array and a slice into a temporary.
References and pointers to arrays both use their existing addresses.

Twelve new tests cover source vector disambiguation (including 3,000 nested type
forms), contextual widths and empty types, inferred/reference elements, invalid
lengths/types, unresolved extents, 2,000-deep and 2,000-wide literal checking,
constant/dynamic LLVM insertion counts, copied-load suppression, malformed literal
schema rejection, non-returning elements and source-to-object compilation.
All 224 tests across 28 files pass with debug checks. Candidate O0/O2 and an
independent original build of `tests/fixtures/array_literals.coil` exit 42 with
empty output under five-second timeouts. The fixture verifies nested/empty arrays,
contexts through wrappers, exact reference elements, evaluation order, snapshots,
borrowed-load mutation and pointer/reference array-to-slice conversions. A
separate 2,048-element literal with one runtime field also returns 42 at candidate
O0/O2 and in an independent original build. These are functional/structural
checks, not complete-build timing or memory acceptance measurements.

The negative probes uncovered an original checker hole: a void array element
reaches `codegen/basic_ty` and reports an internal UNIMPLEMENTED failure. It was
filed in coil-bugs as `void-array-element-reaches-backend-type-hole` after reading
the reporting rules and searching existing reports. The rewrite rejects it at
its source site. Original checkout was not modified. Local LLVM 23.1.3 and
installed original 008ab97a49ca supplied verification.

Indexing, affine element ownership, nominal layouts, generic specialization,
methods, expansion/metaprograms, foreign aggregate ABI and self-hosting remain
unfinished. The full speed, LOC, minimum-memory and generated-code performance
gates remain unproven.

Latest mutable corpus near original HEAD
008ab97a49cab28dbd8d4b27af197328f74a1b96: 9,394 defined functions, 537 foreign
declarations, 33,507 annotations, 23,576 parameters, 6,577 canonical keys; 459
generic applications, 144 parameter slots, zero pending/failed arity or kind
checks. Body checker: 814 checked, 8,580 unsupported, zero pending conversions or
source errors; exit 2. This is front-end coverage rather than full native compiler
coverage or an isolated delta against a pinned baseline.


## Raw index addresses

Resolved `:index` primitives now check two independent operands: a pointer or
reference base and a signed-i64 index. References holding raw pointers are read
before index evaluation; array references retain their places. Results preserve
the normalized base's pointer/reference kind and reference permissions. Array
storage yields its element; other supported storage yields the same storage type.
Slice headers therefore stride as descriptors, without implicit data extraction.

INDEX (31) retains two structural operands and an address-step mode in the existing
24-byte node. Mode 1 selects a fixed-array element with GEP indices `[0,index]`;
mode 0 steps whole storage with `[index]`. The latter records a generic element's
stride before substitution. A typed-IR substitution regression checks T becoming
an array; full source generic specialization remains unfinished. Checker frames
remain 40 bytes. Emission uses two LLVM-value stack slots, without per-index heap
arrays, and LLVMBuildGEP2 without inbounds or bounds checks. Validation checks
operand types, modes and permissions and lowers source storage before emission,
since opaque pointers alone do not populate that LLVM type-cache entry.

All 232 tests across 28 files pass with debug checks. The native index fixture
covers nested arrays, mutable places, held-pointer evaluation order, negative
indices within an allocation, array pointers and slice-header/data-pointer strides.
A terminating index operand stops emission before GEP. The equivalent original
probe produces invalid IR after a terminator; the open report is
`primitive-index-never-value-emits-after-terminator` in coil-bugs. Original source
was not modified.

Current mutable corpus at original HEAD
008ab97a49cab28dbd8d4b27af197328f74a1b96: 9,394 defined functions, 537 foreign
declarations, 33,507 annotations, 23,576 parameters and 6,581 canonical keys;
459 generic applications and 144 parameter slots. Arity/kind checks have zero
pending or failed entries. Body checking accepts 821 bodies, with 8,573 unsupported,
zero pending conversions and zero source errors (exit 2). This measures frontend
coverage, not complete native builds or performance acceptance. Library methods,
affine ownership, nominal layouts, source specialization, metaprograms and
self-hosting remain unfinished; all final performance and size gates remain open.


## Declaration instances and typed-template binding

`specializations` assigns instance IDs in a namespace distinct from source
declaration IDs. A 16-byte instance record stores its source owner and offsets
into a shared ordered argument pool. Fingerprint collision chains compare the
complete owner/tuple; argument order and phantom parameters remain part of
identity even when two resulting native signatures would be identical. These
are compilation-local semantic identities, not a persistent artifact cache.

Requests check source arity and the existing parameter-kind/range rules.
Trait bounds, packs and unevaluated value arguments remain pending and publish
neither an instance nor a callable signature. Successful binding can still be
symbolic: Ready does not prove layout, ownership, ABI or body legality. Type
and constant parameters are substituted in parallel into all parameter/result
types. The registry owns a separate signature/parameter pool and retains source
sites, parameter flags, calling-convention metadata and foreign linker aliases.
The original source signature table remains immutable. Arguments borrowed from
either the canonical type pool or the registry pool are copied before mutation.

`specialization_bodies/bind!` applies an instance's bindings to an already checked
template. It preserves node IDs, operand/control edges, borrowed source text and
index stride decisions. Existing direct-call payloads are translated from source
declaration IDs into instance IDs, requesting callee signatures as needed. Type
rewrites and sparse call patches are prepared before changing any body fields;
failure leaves the source body unchanged. Registry/type pools are monotonic within
a compilation and may retain successfully discovered entries after later failure.
Native validation remains mandatory after binding.

The LLVM regressions now use these production APIs to materialize a generic
pointer-to-array instance and a generic template that calls a non-generic helper.
The latter deliberately assigns source/instance IDs differently and verifies
that the emitted call reaches the registered callee. Registry tests cover
constant/type substitution, range/kind/arity errors, pending obligations, ordered
and phantom arguments, collision chains, foreign aliases, and pool growth across
256 instances. A failed callee binding test checks that body owner/types/payloads
remain unchanged.

Source-call planning and production-driver integration are described below.
Inferred generic calls, constraints and pack/value evaluation remain required. Copyable bare-T array boundaries are now normalized as described below;
affine array ownership remains unfinished, and structural substitution alone
does not establish its rules. Metaprogram
expansion/JIT, full compatibility, self-hosting, and all fair speed/size/memory
and generated-code acceptance gates remain unfinished.

Validation for the instance layer: all 241 tests across 30 files pass with debug
checks using installed original 008ab97a49ca and LLVM 23.1.3 on macOS. Original
source HEAD remained 008ab97a49cab28dbd8d4b27af197328f74a1b96 and was not modified.
These are type/binding/native-verifier regressions, not a claim that the driver
now compiles generic source calls or that the full performance gates are met.


## Explicit generic calls and native instance discovery

Source checking has an optional compilation-local instance registry and immutable
parameter-kind table. The production driver supplies them; the standalone subset
checker still defers generic calls without them. A resolved explicit type-argument
vector is parsed in the caller's type scope, bound against its target declaration,
and checked against the resulting signature. GENERIC-CALL (32) stores an instance
ID; ordinary CALL (9) still stores a source declaration ID during template checking.
Call context/coercion always reloads the proper signature pool, since nested calls
can grow the instance registry and parameter storage. Symbolic runtime parameter
types now carry generic loads, stores, borrowing and LLVM IR through checking;
native legality is still checked after substitution. Node/frame sizes remain
24/40 bytes.

Binding substitutes an instance-call's ordered argument tuple through its enclosing
bindings, requests the callee instance, and converts both call forms into native
CALL nodes with instance IDs. This preserves the earlier generic index decision
when T becomes an array. Published tuple identities return immediately on later
requests without allocating binding/traversal scratch. That is same-build semantic
canonicalization, not a persistent build cache or a speed acceptance measurement.

The production driver checks each generic template once per compilation and retains
its compact typed body. One transient copied/bound body is emitted at a time;
copy storage reserves each owned pool once and borrows source text. Non-generic
bodies remain checked/emitted/freed individually. The driver starts with all
ordinary definitions/externs, preserving their earlier validation behavior, then
queues only concrete instances reached from bound native bodies. Merely checking
an unused template does not force its concrete callees into native output. Existing
LLVM handle ownership supplies queue deduplication without a second visited map.
Every referenced function prototype exists before its caller is emitted, supporting
forward, recursive and mutually recursive instances. Entry adaptation uses the
native instance ID while all diagnostics retain source declaration/site identities.

Native queue entry enforces the original compiler's 64-level structural type-depth
guard using an iterative memoized traversal. It follows function result depth, as
the reference does; array/vector extents are not nested runtime element types.
Binding readiness remains independent of concreteness and this emission guard, so
unused/symbolic requests are not rejected as runaway native expansion. Canonical
nominal applications retain structural depth rather than hiding it in a growing
mangled source name; compatibility with the original's separate textual name-size
limit has not been established.

The generic native fixture verifies type and constant-extent arguments, distinct
scalar instances, nested calls, generic allocation/load/store, explicit mutable
references, direct and mutual recursion, and whole-array pointer stride. Generic
calls through aliases also produce native objects. Compiler tests include valid
unused templates and ensure malformed unused templates still fail source checking. A growing pointer-type recursion is rejected at the
depth guard in both the original and rewrite under a 20-second timeout.

The bare-T array parameter mismatch discovered at this checkpoint is resolved by
the value-mode metadata and native adaptation described below.
Inference, trait constraints, packs, runtime constant-parameter expressions,
metaprogram expansion/JIT, nominal layouts, ownership and self-hosting remain open.
No complete-build speed, minimum-memory, half-LOC or generated-code speed gate is
established by this feature.

Validation: all 245 tests across 30 files pass with debug checks. Seven native
fixtures (array places/literals, indexing, slice/vector places, LLVM IR, strings,
and explicit generic calls) match independently built originals at O0/O2,
including exit status and exact stdout/stderr, under five-second runtime timeouts.
Latest mutable compiler corpus remains 821 checked / 8,573 unsupported bodies,
zero pending conversions or source errors (exit 2); its standalone checker does
not supply the optional instance registry. Source HEAD is
008ab97a49cab28dbd8d4b27af197328f74a1b96, installed original 008ab97a49ca, LLVM
23.1.3 on macOS. These are functional and coverage checks, not whole-build
performance acceptance results.

Final driver checks also match the original at O0/O2 for the multi-module native
fixture and entry adapters for argc, argv, recursive entry calls, wide status,
nonreturning entry and negative status (exit 255 for the latter, 42 otherwise).


## Bare generic array value boundaries

A bare source parameter T is checked as a value. Substituting a copyable array
must retain that meaning, rather than turn the parameter into the readonly view
used for a declared array parameter. Reference probes show the distinction:
a generic `f[T](x T, alias mut T, next T)` still sees the old array after alias
writes the caller's source, even when x is first read after that write. Plain
array parameters and explicit references observe the new array.

Instance materialization sets COPY-VALUE (parameter flag 4) when a bare
PARAMETER type becomes ARRAY, NOMINAL or APPLICATION. Native copying is currently
implemented only for arrays; nominal copy-mode parameters are rejected. The existing 16-byte parameter record is
unchanged. Declared arrays, references and scalar instantiations retain their
previous modes. Source signatures remain immutable. Argument checking uses the
value array type for this mode, so existing reference-to-value coercion captures
the array before evaluation of later operands. Symbolic template calls acquire
the same mode when their callee tuples are bound.

Native signatures still pass array storage as a pointer. A value-mode call
requires an array value (or a terminating operand), never a borrowed array place.
After operand evaluation, emission stores the captured SSA value in a private
entry slot and passes its address. Store placement after later operands does not
change the captured value. The callee reads that private copy as a value; normal
array parameters keep readonly-place nodes. Entry slots are reused by repeated
loop execution, with a fresh store for each call. No new IR node kind, retained
per-expression metadata or per-call compiler heap array is added. LLVM's existing
argument scratch is reused. Full aggregate memory-value lowering and its compile
and runtime performance measurements remain future work.

Validation rejects value-array mode on scalars, invalid type IDs and foreign
parameters before module mutation. It also rejects borrowed operands for a
value-mode call, preserving the copy guarantee. The old forged plain-array
parameter tests still reject value/mutable-place substitutions. The new runtime
fixture compares saved and late reads, first-argument snapshots before mutation,
normal array views, explicit reference views, declared generic array parameters,
forwarding, nested arrays, empty arrays and a 1,024-byte array.

A terminating generic array argument compiles and exits 42 in the rewrite at
O0/O2. The original aborts with `codegen: an aggregate argument is not in memory`.
After reading reporting rules and searching existing reports, this was filed in
coil-bugs as `generic-array-never-argument-aborts-lowering`; original source was
not modified. The tracked regression is `tests/fixtures/generic_array_never.coil`.
The prior project issue `generic-plain-array-parameter-abi` is resolved for the
currently supported copyable array element types. Affine elements, generic
inference, constraints, metaprograms/JIT and full compatibility remain unfinished,
as do all fair whole-build speed, compiler LOC, minimum-memory and generated-code
performance gates.

Validation for this boundary fix: all 249 tests across 30 files pass with debug
checks. The generic-array-value, generic-call, array-place, array-literal, index
and slice/vector-place runtime fixtures match independently built originals at
O0/O2 (exit 42, empty output). The terminating generic-array fixture exits 42 at
both rewrite levels; the original abort is recorded separately. The mutable
compiler corpus remains 821 checked / 8,573 unsupported bodies, zero pending
conversions or source errors, exit 2. Original source HEAD remains
008ab97a49cab28dbd8d4b27af197328f74a1b96; installed original 008ab97a49ca and LLVM
23.1.3 supplied local macOS verification. These checks establish this copying
behavior, not the whole-compiler acceptance targets.


## Structural inference for generic calls

`type_inference` matches canonical type equations using scoped parameter IDs.
Only parameters belonging to the target declaration become variables; caller
parameters remain rigid types which can themselves be inferred as arguments.
Cursor frames use an explicit worklist, and completed pattern/actual pairs are
memoized. New or refined bindings invalidate the memo because reference/pointer
matching can depend on an earlier binding. All state is owned by one inference
operation and freed after call checking. The type graph is not copied or mutated
by matching. Tests include 10,000 pointer levels and a 32-level shared binary DAG
whose expansion as a tree would exceed four billion leaves.

Matching follows pointer/reference place rules, including mutable pointer cells,
reference parameters borrowing whole pointer values, and a known type parameter
which lets a pointer satisfy a reference to its pointee. Arrays/vectors constrain
element and extent types; constants must agree. Arrays and array pointers also
infer slice elements. Structural applications and function parameter/result keys
are matched without implementing their remaining source-level method/function-value
phases. A function-result variable can bind void. Ordinary void arguments reject,
and never bindings yield to concrete evidence. Kind/range validation remains in
the instance binder; inference alone never proves native layout or ownership.

A source call without explicit type arguments gets an INFER-CALL (33) checking
frame. Its operands synthesize independently, without coercing against unknown
parameters. Once their IR exists, the expected result supplies a constraint,
typed operands are processed before numeric literal defaults, and already numeric
bindings do not get overwritten by literal defaults. The resulting ordered tuple
is passed through the existing instance binder. Normal argument coercion then
checks numeric representability and reference permissions and inserts borrows,
reads or slice descriptors. The frame becomes a GENERIC-CALL before publication;
INFER-CALL does not enter retained body IR or LLVM emission. Node/frame sizes
remain 24/40 bytes. New coercion nodes may have later IDs than sibling expressions,
but structural operand traversal preserves left-to-right runtime evaluation.

Borrowing intentionally leaves an argument root's coercion context empty. A
separate inference-only hint reads expected value types from existing parent
frames, following value-producing sequence/let/conditional positions. This lets
a result-only generic call inside `(show (do (zero)))` infer from a readonly
reference parameter without forcing existing places through value snapshots.
The hint stops at unresolved calls and independent expression contexts.

The runtime inference fixture covers result context, borrowed result context,
strong/weak operand order, narrow integer and f32 constraints, scalar/pointer
loads, array lengths, slices, generic memory, and direct/mutual recursion. The
second fixture removes explicit arguments from the generic-array value cases,
preserving snapshots versus views, forwarding, typed empty arrays, nested arrays
and the 1,024-byte array. Negative checks retain conflicting-type/extent errors,
constant-range rejection, literal-range rejection and explicit mutable-borrow
requirements. Signed-result probes match the original's existing whole-expression
literal coercions; no arithmetic narrowing policy was changed.

Arguments that cannot synthesize before a peer supplies their type now use
transactional checking. Each active speculative argument has a 36-byte
checkpoint of pool lengths, lexical marks, the current loop and journal marks.
Failure rewinds typed nodes, literal flags, operands, controls, loop targets,
locals, labels, work frames and nested deferred diagnostics. Changes to existing
control result joins have a separate undo trail. Canonical types, names and
instance tuples remain interned; discarded attempts do not become native roots.

Successfully checked peers are retained and constrain the generic tuple before
failed arguments are retried under resolved parameter types. Only source,
unsupported-expression and conversion errors can defer; storage, limit and
annotation failures remain fatal. A failed retry returns its saved initial
error. Both phases use the existing iterative worklist. `RETRY-CALL` and
`INFER-CALL` are checker-only; completed bodies contain neither holes nor these
kinds. Runtime evaluation follows structural operand order even when an earlier
argument's nodes are published after a later peer's nodes. Body nodes remain
24 bytes and checker frames are 44 bytes; no retained inference pool is added.
Deeply nested retries may repeat checking work; this is not a complexity or
memory acceptance claim.

The verified `(second (zero) typed-i32)` probe now compiles and exits 42. The
project pad marks `inference-deferred-peer` resolved for the supported expression
subset. Contextual empty arrays, loops, blocks, local shadowing and nested
unresolved calls are covered. Complete never-dependent context handling,
trait/associated-type constraints, packs, method inference and function values
still need their remaining phases. Generic inference is therefore not claimed
complete, nor are metaprograms/JIT, self-hosting or the full performance gates.

Prior inference phase validation: all 257 tests across 31 files passed with debug checks.
Six native fixtures (inferred calls, inferred array values, explicit generic
calls, explicit generic array values, indexing and slice/vector places) match
independently built originals at O0/O2, with exit 42 and empty output under
five-second runtime timeouts. The final rebuilt driver also passes both inferred
fixtures at both levels. The standalone subset corpus remains 821 checked /
8,573 unsupported bodies, zero pending conversions or source errors (exit 2);
that checker deliberately runs without the optional instance registry. Original
source HEAD remains 008ab97a49cab28dbd8d4b27af197328f74a1b96, installed original
008ab97a49ca, LLVM 23.1.3 on macOS. Original source was not changed. These are
functional/type-checking results, not complete-build performance acceptance.


## Deferred peer inference validation

All 262 tests across 31 files pass with debug checks.
The deferred runtime fixture matches independently built original executables
at O0 and O2: exit 42, stdout `A\nB\n`, empty stderr, five-second execution
timeouts. It checks nested retries, empty arrays, loop/block scope recovery,
local shadowing and observable argument evaluation order. A structural body test
requires every non-root node to have exactly one structural use, one marker call,
and one live loop target; failed attempts leave no orphaned nodes. Negative tests
keep unknown calls, conflicting types and leaked local/block names as body-checker
errors. A retry that fails differently preserves the original source diagnostic.
A hundred nested deferred calls check through the iterative worklist.

The standalone corpus remains 821 checked / 8,573 unsupported bodies, with zero
pending conversions or source errors. Original source remains unchanged at
008ab97a49cab28dbd8d4b27af197328f74a1b96. No full-build speed, compiler size,
peak-memory or generated-program speed acceptance gate is established.

## Nominal field schemas and parameter binding

`nominal_fields` collects struct and sum fields using the existing nominal
header reader, parameter-scope binder and signature type reader/resolver. It
stores fields and variants in shared ordered pools. Each 16-byte field contains
its interned name, canonical type ID, borrowed name site and borrowed trailing
annotation site. Each 16-byte variant contains its name, field span and borrowed
source site. Structs have one unnamed variant; sums keep declaration order for
future tag assignment. Duplicate-name maps are reused across declarations and
variants, giving field-name checks expected linear work without per-field heap
objects or quadratic scans. The source session must outlive these borrowed sites.

Declaration options, field annotations and bitfield widths stay in retained
source. Bounds and bitfields mark pending obligations. Bitfield type IDs are
zero until a later layout phase resolves them; they cannot pass field binding.
Collection does not claim reference-field legality, evaluated annotations,
finite storage, ownership or a target ABI. The native driver continues to reject
nominal declarations until those phases and expression lowering are available.

The field instance table is owned by one compilation and keyed by canonical
nominal type IDs, including ordered generic arguments. It reuses source metadata
and stores only flattened substituted type IDs and a span per bound tuple.
Binding checks arity and positional parameter kinds/ranges before publishing.
Bounds, bitfields and argument packs remain pending and publish nothing. Type
substitution processes every variant's fields in one batch, preserving shared
subgraphs and simultaneous parameter replacement. Borrowed arguments are copied
before canonical interning can relocate their storage. Repeated completed tuples
return their existing span without new substitution scratch. `Ready` proves
parameter binding only; symbolic fields and unresolved layout obligations still
need later validation. The source schemas, kind table and append-only type model
must belong to the same session and remain consistent throughout its lifetime.

The standalone field corpus command is:

```sh
coil build tests/nominal_corpus.coil -o build/nominal-corpus --debug-checks
build/nominal-corpus ../coil/src/compiler/main.coil ../coil/src ../coil/src/compiler/prelude.coil
```

On original source 008ab97a49cab28dbd8d4b27af197328f74a1b96, it collects 826
nominal definitions, 1,239 variants and 3,870 fields; all 3,870 field types pass
nominal arity checks. All 810 nongeneric definitions bind their field types.
There are no collection, arity or binding errors in that run. This covers the
loaded original compiler source graph, not generated declarations or full
nominal runtime support. Unit tests additionally cover generic type/constant
arguments, recursive pointer fields, sum variants, empty variants, aliases,
shared roots, parameter swaps, cached tuples, malformed source, bounds/bitfield
pending results and failed kind/range checks with no partial publication.

Native struct/sum layouts, finite-storage cycle detection, evaluated layout
annotations, constructors, field places, sum matching and ownership remain the
next consumers of this model. No full-build performance or compatibility
acceptance requirement is established by field collection alone.

Field-model validation: all 268 tests across 32 files pass with debug checks.
The final rebuilt nominal corpus exits 0 for collection/arity/binding; pending
obligations yield exit 2 and failures yield exit 1. This is not native layout
validation. Original source and the installed bootstrap compiler are unchanged.

## Finite-storage dependency graph

`storage_graph` walks inline storage dependencies before target layout. Its
20-byte frames use an explicit worklist; no source/type/nominal recursion uses
the host call stack. Struct and sum fields come from the shared, substituted
field instance spans. Arrays and vectors depend on their element storage,
including zero-length arrays because element alignment still matters. Pointer,
reference, slice and function representations stop storage traversal; their
pointees and signature arguments remain separate type-legality obligations.
Every sum variant participates, even if another variant has no fields.

An active-path map detects exact canonical type cycles, including mutual cycles
and generic parameter permutations. It does not reject a declaration merely for
appearing twice: `(Box (Box i32))` is finite when `Box[T]` contains `T`. Growing
generic instances use the existing structural instantiation-depth guard of 64;
ordinary deep nominal chains do not consume that structural type-argument limit.
Root shape and extent checks precede dependency indexing. Unresolved fields,
bounds, bitfields, dynamic representations, Code/CodeBuilder and externref remain
pending rather than receiving invented layouts. A pending field does not stop
checking independent fields for a definite cycle.

The table memoizes proven finite nodes and appends each once in dependency-first
order. Reusable scratch holds active paths, pending results and work frames.
Scratch is cleared on success, pending results and errors. Proven finite children
can survive an unsuccessful request, but its unresolved/cyclic root is never
published as finite. Repeating an already finite root returns before creating
work. Tables and field instances belong to one append-only type model and
immutable declaration/kind snapshots; generated declaration changes require
rebuilding the affected semantic tables.

This graph proves storage dependencies only. It neither computes byte offsets
nor validates all source types, reference fields, annotations, ownership,
concreteness, LLVM representations or ABI. The native driver still rejects
nominal declarations pending layout and expression support. Structural depth
guards inspect generic argument DAGs separately; no global linear-time or peak
memory acceptance claim follows from dependency memoization.

Validation: all 275 tests across 33 files pass with debug checks. Tests cover
pointer-recursive structs/sums, dependency ordering, direct and mutual cycles,
sum payload cycles, zero-length array cycles, generic parameter permutations,
finite repeated declarations, growing generic storage, pending fields alongside
cycles, invalid shapes and request-state cleanup. A 2,001-struct chain with two
shared edges per level produces exactly 2,002 unique ordered dependency nodes
(including its scalar leaf), then reuses the existing plan for a shared root.

The rebuilt nominal corpus command now also checks finite storage. On original
source 008ab97a49cab28dbd8d4b27af197328f74a1b96, 596 of its 810 nongeneric
nominal roots have proven finite dependencies, 214 remain pending, and 1,115
individual dependency nodes are proven finite. There are no dependency errors;
exit 2 reflects the unresolved obligations. The preceding collection/arity and
field-binding counts remain unchanged. This is not full compiler compatibility
or native layout validation.

A reference control with pointer/slice-recursive structs and a pointer-recursive
sum builds with the original compiler and exits 42. Direct inline recursion and
recursion through `(array Self 0)` abort original code generation with status
134/SIGABRT. The rewrite returns recoverable `Cycle` errors. The original issue
is recorded as `recursive-struct-layout-aborts-codegen` in the `coil-bugs` pad;
original source remains untouched. No performance acceptance gate is established.

Corpus CLI controls return 0 for finite pointer/slice recursion, 2 for an
unresolved dynamic field, and 1 for direct or zero-array inline cycles. The
symbolic-array test also detects a cycle without waiting for its extent to
resolve, while a nonrecursive symbolic array remains pending.

## Target layouts for default structs and sums

`native_layout` combines the finite-storage graph, canonical type validation and
LLVM target data into one context-owned layout table. It emits structural
LLVM storage types keyed by canonical nominal IDs, reusing the scalar/view/array
lowerer and its handle cache. It records ABI allocation size, alignment and field
offsets in shared pools. Sizes and offsets come from LLVM target data; explicit
checked size arithmetic prevents array or aggregate overflow before LLVM type
construction. Repeated roots reuse existing layouts and offsets.

Default structs use C field layout. Sum representation follows the original:
a four-byte tag followed by an array of sum words, sized from the maximum
conservative payload measure. This measure differs from allocation size: struct
fields contribute eight-byte-rounded conservative sizes, arrays multiply their
element measure, and sums contribute a word plus their payload. Variant field
offsets use an ordinary C struct view at the sum payload base. Sum word size is
an explicit four/eight-byte policy supplied at context initialization, separately
from pointer width. The layer checks the actual LLVM payload base and sum size
against that policy, and rejects a variant whose physical size exceeds the
reference payload capacity. Loads/stores of sum fields must respect the possibly
smaller alignment of the enclosing sum; field alignment is not permission to
assume the payload address has that alignment.

The iterative storage walk creates only the requested root's uncached inline
dependencies. It does not scan unrelated cached plans or eagerly expand fields
behind recursive pointers. Canonical argument DAGs are validated even behind
opaque pointers, including nominal arity/kinds, unresolved parameters and
constant arguments. Context-free `llvm_types` still rejects nominal applications
without a provider; its runtime-shape classification now recognizes that nominal
applications can be runtime values, while its unsupported application check
remains in force. Source metadata, field binding, type IDs and LLVM handles belong to one
consistent compilation. The type model must outlive the layout context. Target
data is cloned from its string representation at initialization and owned by the
context, because its cached struct layouts cannot safely span disposed LLVM
contexts. Closing frees the clone, owned pools and LLVM context.

Unevaluated declaration options and field annotations remain pending. Direct
reference fields, infinite storage and invalid runtime shapes are rejected.
Failed parent layouts publish no parent record or orphaned field offsets;
individually completed child layouts remain reusable. This is physical layout
support, not full source legality, ownership, ABI classification or expression
support. The compiler driver now accepts supported nominal declarations for
layout queries, as described below. Constructors, field places, sum operations
and their ownership rules still need checking and code generation. Custom/packed/overaligned/explicit/bitfield
layouts still require annotation evaluation and dedicated representations.

The target layout corpus command is:

```sh
coil build tests/native_layout_corpus.coil -o build/native-layout-corpus --debug-checks
build/native-layout-corpus ../coil/src/compiler/main.coil ../coil/src ../coil/src/compiler/prelude.coil
```

For original source 008ab97a49cab28dbd8d4b27af197328f74a1b96 on native macOS,
it reports 563 nongeneric roots ready, 247 pending, zero unsupported and zero
errors; 756 individual layouts and 2,185 field offsets are cached. Exit 2 reports
the unresolved obligations. Six unit tests cover default/empty/recursive structs,
generic types and integer/boolean constant arguments, arrays, sums and variant
offsets, distinct nominal identities, repeated requests, pending annotations,
reference rejection, cycle/overflow failures and cleanup. A 1,001-struct chain
lays out iteratively with size four, 1,002 records and 1,001 offsets. A supplied
32-bit target-data layout gives a pointer-containing struct size 12 versus 24
under the native layout; an explicit four-byte sum-word policy gives size 12
versus native size 16. These are target-data tests, not proof of complete 32-bit
backend support.

Reference O0/O2 probes agree with the supported native layout sizes: padded
struct 24, pointer/slice-recursive struct 32, Box[i32] 4, Sized[i64,3] 24,
Choice sum 32 and a payload-free sum 8. Both reference executables exit 42 and
print the same sizes. They also expose a reference bug: a struct containing
100 u24 elements occupies 400 bytes, yet its enclosing sum reports only 312.
The issue is recorded in `coil-bugs` as `sum-payload-u24-array-underallocation`.
The new layer returns `Representation` for that case instead of emitting the
undersized sum. Compatibility for it remains unresolved; no silent ABI change
is made. Original source is untouched, and no full-build performance gate is
established by these metadata checks.

Final target-layout validation: all 281 tests across 34 files pass with debug
checks. The rebuilt corpus retains the counts above. CLI controls return 0 for
supported finite layouts, 2 for unresolved dynamic storage, and 1 for inline
cycles. All compiler implementation changes are Coil. The native driver has not
been switched to accept nominal source forms yet, and the full compatibility,
metaprogramming/JIT, size, memory and fair uncached-build performance gates remain
open.


## Native layout queries and driver integration

The native driver owns one `native_layout` context and a shared nominal field
schema table per build. It prepares prototype types through that context, then
uses the same LLVM lowerer/cache for declaration, body emission and the public
entry wrapper. It validates nongeneric nominal declarations even when unused;
unsupported annotations, bounds, direct reference fields and cyclic storage do
not disappear merely because a declaration is not called. Generic layouts are
materialized when a concrete signature or query needs them. Nominal constructors, whole nominal value operations, sum matching and aggregate
ownership remain unfinished. Non-owning field places are described below.

`sizeof`, `alignof` and `offsetof` are typed as i64, matching the original.
Resolved primitive declarations with those opcodes, including aliases, use the
same planner as the builtin spellings. An arithmetic primitive bound to a query
keyword still dispatches as the primitive; ordinary functions cannot use those
reserved names. Malformed operands, invalid fields and unsupported layouts fail
without producing an object. `offsetof` requires a struct and a source field
symbol; sums and scalar types are not silently treated as field containers.

Three checker IR kinds carry the canonical queried type in their payload. They
have no runtime operands and reuse the existing 24-byte node and 44-byte frame.
Instance binding adds these queried types to the same batch substitution as
expression types, preserving generic and constant-parameter context. The
`layout_queries` pass resolves them only after binding, then replaces them with
ordinary integer nodes. It stages all patches before mutating a body; a later
invalid query cannot leave an earlier query half-lowered. Canonical interning
and valid child layout caches remain append-only within that build. LLVM body
validation still rejects unresolved checker/query kinds.

Driver integration exposed a lifecycle bug in the preceding layout layer:
borrowing one LLVM target-data object across multiple disposed LLVM type
contexts allowed its `StructType*`-keyed cache to return stale layouts when type
addresses were reused. A valid sum could be rejected after earlier builds using
the same target machine. Each layout context now owns a target-data clone,
disposed before its LLVM context. A regression repeats 50 layout contexts against
one machine with distinct struct/sum sizes; compiler object tests also reuse a
single machine across independent source sessions. The project pad records the
bug and fix; this was a rewrite bug, not an original-compiler report.

The runtime query fixture covers padded and pointer/slice-recursive structs,
alias opcodes, generic type and constant arguments, arrays, empty arrays,
struct field offsets and sum sizes. Original and rewrite builds at O0/O2 all
exit 42, print exactly `layouts\n` and produce empty stderr under five-second
runtime timeouts. Seven existing fixtures (inferred calls, inferred array values,
explicit array values, deferred inference, array places, raw LLVM and strings)
also match independently built originals at both levels. These are functional
checks, not fair whole-build performance acceptance. Original source remains
unchanged, and all compiler implementation is Coil.

Validation for query integration: all 285 tests across 35 files pass with debug
checks. The standalone source-body subset remains 821 checked / 8,573
unsupported, with zero pending conversions and zero source errors (exit 2).
That subset checker has no instance registry/layout resolution and does not
prove native coverage. Full compatibility, metaprogramming/JIT and every fair
build-speed, compiler-size, memory and generated-program performance gate remain
open.

Nominal type aliases are accepted by the driver for these queries, preserving
the underlying declaration identity and field metadata rather than creating a
second nominal type. The final fixture and compiler object tests cover this
path as well.


## Struct field places through pointers and references

The checker accepts struct field addresses through the resolved `:field`
primitive and dot accessors. It shares the driver-owned nominal schema and
canonical field instance registry. A field lookup returns the source ordinal and
substituted canonical field type; it neither copies syntax nor invents layout.
Readonly/mutable reference parameters can name nominal storage without enabling
nominal SSA values or assuming a new aggregate-copy ABI. Stack allocation and
pointer indexing also accept nominal storage. Plain nominal value parameters,
whole nominal loads/stores, constructors and value returns remain unfinished.

A published `FIELD` node has one structural base operand, a canonical pointer/
reference result type and a source field ordinal in its payload. Nodes remain
24 bytes and work frames 44 bytes. Dot accessors normalize to field projections
and reference borrows. Existing coercion contexts load scalar values, keep views
for reference arguments, and preserve places for assignment. Nested embedded
structs project directly into their owner. An accessor following a pointer-valued
field reads that pointer value once before selecting the next field. Explicit
field-address operations retain the base pointer/reference kind. Readonly field
places cannot become mutable merely by nesting an accessor or borrowing again.

After instance binding, native preparation resolves storage types for field
projections, stack allocations and indexing, including generic/array parents.
The LLVM lowerer borrows the source schema and field instance metadata for its
context lifetime. Native validation checks exact canonical field types, ordinal
bounds, struct declaration shape, base/result permission kinds and availability
of the concrete parent layout before emitting a GEP. LLVM type equality alone
cannot prove the signedness of a field. The backend rejects missing metadata
and forged selectors/types before adding a function body. Lowerer closure clears
its borrowed metadata without freeing the owning schema or instance registry.

The runtime fixture covers padded/nested structs, readonly and mutable parameter
views, pointer fields, held pointers, array fields, arrays of generic structs,
struct pointer arithmetic and generic scalar/array field helpers. It checks that
a value argument snapshots a scalar field before a later argument mutates it,
while a readonly-reference argument sees the subsequent mutation. A side-effecting
base expression prints `base` once. Original and rewrite builds at O0/O2 all
exit 42, produce exactly `base\n` and empty stderr under five-second execution
timeouts. Layout queries, generic array values, deferred inference and raw LLVM
regressions also match original executables at both levels.

Validation: all 288 tests across 36 files pass with debug checks. New tests cover
native object emission and permission rejection, plus forged field ordinals,
signedness and absent-provider rejection. The final body checker/source corpus
now uses the nominal schema and shared field instance registry, but still has no
function instance registry, target layout resolution or ownership analysis. It
reports 1,109 typed bodies, 8,277 unsupported, eight conversions pending and zero
source errors (exit 2), versus the preceding 821 / 8,573 / zero / zero. Canonical
keys increase to 7,993 because this run now includes field collection/binding.
Signature counts and annotation arity/kind results remain unchanged.

The eight pending conversions are nominal value returns from field places:
`node-kind` (formatter/cst), `jit-session-backend`, `av-ty` (a64/x64/wasm),
`tv-ty` (LLVM codegen), `checker-reg-save` and `use-spec`. They require the
remaining nominal copy/return rules; the checker does not silently replace the
returned value with an address. This is expanded typed-IR coverage, not native
coverage of the compiler or a performance acceptance result. Original source
remains unchanged at 008ab97a49cab28dbd8d4b27af197328f74a1b96. Full compatibility,
metaprograms/JIT, compiler size, memory and fair whole-build performance gates
remain open.


### Plain nominal parameter views

Plain NOMINAL and APPLICATION parameters now have the same readonly-place
contract as declared array parameters. Source signatures retain the canonical
nominal type; checker parameter nodes and call operands use a readonly reference
to that type. Native prototypes pass a pointer, PARAMETER validation requires
the exact readonly reference, and call validation checks its canonical pointee.
Existing field selection preserves that permission, so mutation and mutable
borrows through these parameters are rejected. Foreign aggregates and nominal
returns remain unsupported. No additional retained IR or signature fields are
needed.

Bare generic T parameters preserve a distinct copy contract after substitution.
Flag 4 is renamed COPY-VALUE and covers instantiated arrays and nominal types.
The checker and native prototype validator reject nominal copy mode until its
value/ownership ABI exists, even when the callee never reads its parameter.
Declared generic `(Box T)` parameters remain readonly views; they are not bare
T value parameters. Existing generic array snapshot behavior is unchanged.

The nominal_views runtime fixture matches independently built original
executables at O0 and O2 (exit 42, empty output). It checks nested/forwarded
views, generic nominal parameters, an unused sum parameter and an earlier view
observing a later argument's mutation. Two earlier annotation-resolution tests
now use explicit reference annotations to test imported nominal names without
requiring an unsupported nominal value copy. Separate negative tests cover
nominal returns, readonly mutation and accidental generic view substitution.

The body corpus now reports 1,224 checked / 8,132 unsupported / 38 conversions
pending / zero source errors, with 8,414 canonical keys. The new conversions
include copies from readonly nominal parameter views, such as `av-kind`'s
mutable local initialized from `(: x AVal)`. They require whole-value support;
this count is not a native compilation or self-hosting result.


### Plain-data nominal value ABI

Whole NOMINAL/APPLICATION loads, stores and returns now use LLVM aggregate
values. The driver prepares their concrete storage after specialization,
including generic arrays of nominal values. Ordinary aggregate parameters keep
the readonly pointer contract; specialized bare-T COPY-VALUE parameters receive
a private caller slot containing an already evaluated aggregate value, and the
callee loads that slot as a value. The captured value therefore precedes later
argument mutations. Internal value returns use the exact prepared aggregate
LLVM type. Foreign aggregate ABI, ownership and custom conventions remain
unimplemented; the driver still refuses impl/method/ownership declarations.
No new IR node kind or retained per-expression metadata is added.

Immutable aggregate bindings preserve reference initializers as legacy views.
Mutable bare bindings load a separate copy into their own storage; explicit
mutable borrows still alias. Fresh immutable aggregate values get readonly
storage. Dot field access matches the original parser's split: ordinary dot
expressions read the field, while nested accessor receivers, mutation and store
places retain its address. Reference arguments can turn a matching load back
into a borrow of its original place. Value temporary receivers spill once to a
readonly slot, so projecting a returned struct works without permitting writes
through the temporary. These distinctions were checked against original
executables, including field snapshots and later-argument mutations.

Default struct and sum layouts now reuse the literal structural LLVM type
already created for target size/offset queries. This removes the redundant
named type and generated name allocation. Canonical type IDs remain distinct
and are checked for arguments, returns and field pointees; equal LLVM storage
handles never prove source type equality. Existing forged signedness/ordinal
validation and a new equal-layout nominal mismatch rejection cover this rule.
Structural storage also allows existing textual LLVM helpers to accept and
return nominal values, nested aggregate arrays and empty structs. This does not
establish minimal compiler memory; deeply expanded structural LLVM spellings
still need measurement as part of the full memory gate.

The original compiler fails a minimal empty-struct llvm-ir operand by inserting
`%Name = type {}` into the function parameter list. The bug is reported in
coil-bugs as llvm-ir-nominal-type-spelling-includes-definition; original source
is unchanged. The rewrite's nominal_llvm_ir fixture passes O0/O2 independently;
it is not counted as an original/rewrite runtime match. The common
nominal_values fixture matches original O0/O2, covering 16-byte, 64-byte and
empty structs, sum copy/return, array element copies, generic value returns,
branch results and immutable/mutable binding semantics. Six earlier regression
fixtures are also compared at O0/O2.

Validation: 291 tests in 36 files pass with debug checks. The source body corpus
now checks 1,355 bodies, with 8,039 unsupported, zero pending conversions and
zero source errors (8,444 canonical keys). It still lacks function instance
discovery, ownership and native emission, and is not self-hosting evidence.
The previously tracked 38 nominal conversions are resolved by these value rules.
Constructors, sum matching, owning/move/drop semantics, full metaprogramming/JIT,
self-hosting and all final performance/size/memory gates remain open.


### Named struct construction and zero initialization

Default structs now resolve in call position through the existing import/alias
resolver. Named constructors validate the complete field set before scheduling
any operand. A temporary name-to-ordinal map detects unknown or duplicate fields
without repeated field-list scans. Explicit generic arguments use the shared
annotation reader and nominal field binder; absent arguments can come from an
expected nominal type with the same declaration identity. Inference from constructor fields is implemented in the subsequent section. Compiler-known ownership declarations,
custom layouts and sums still require their remaining semantic support.

STRUCT nodes retain operands in source evaluation order. Their payload points
to a parallel span of field ordinals in the existing u32 operand pool. Only the
first span contains structural expression edges. The checker context borrows
the pool while planning; body copies and argument checkpoints already copy or
rewind its length, so no separate selector owner or transaction pool is needed.
Node and Frame sizes are 24 and 44 bytes. Generic body substitution changes
the constructor type and its expression types while retaining ordinal metadata.
Field types supply the expected context for each expression.

Native validation proves a ready struct declaration, exact field count, bounded
metadata, disjoint value/selector spans, a permutation of valid ordinals and
canonical field types. A temporary byte mark per field detects duplicates. It
rejects bad metadata before native body emission. Emission forms one constant
struct base using field-ordered constants or undef, then inserts dynamic values
at their selected ordinals. It reuses the function's existing argument scratch
and avoids repeated LLVM constant insertion for wide constant constructors.
All child expressions have already evaluated in source order.

The :zeroed primitive carries a canonical value type and emits LLVMConstNull.
Concrete aggregate storage is prepared after specialization by the existing
layout pass. It supports the currently lowerable value kinds, including generic
nominals, arrays and empty structs; unsupported reference/function/ownership
shapes remain separate obligations. The original language uses named struct
construction, not positional struct calls; empty structs can use zeroed. A
constant-only call vector is an array value: explicit constant type arguments
are written [(const 2)], matching the original parser. These syntax findings
were not original compiler bugs.

Validation: 295 tests across 37 files pass, with final focused checks after the
constant-vector disambiguation refinement. Tests cover a reversed 1,000-field
constructor, generic/constant fields, expected-type construction, deferred peers
and forged ordinal/type/provider metadata. The struct_constructors fixture
matches independently rebuilt original O0/O2 executables: exit 42, exactly two
tick lines, empty stderr. Reversed named fields observe an incrementing counter
and prove evaluation order. Generic zero initialization and nested array fields
are checked too. Seven earlier runtime fixtures also match at O0/O2.

The typed source-body corpus reports 1,465 checked / 7,929 unsupported / zero
conversions pending / zero source errors, with 8,473 canonical keys. This is
typed checking without function instance discovery, ownership or native
emission, not self-hosting. Full metaprograms/JIT, sum construction/matching,
ownership and fair compatibility/performance/size/memory gates remain open.


The final constructor corpus result is reproduced from a git archive of original
commit 008ab97a49cab28dbd8d4b27af197328f74a1b96 in
build/constructors-reference. Other sessions modified the original expander and
resolver during validation; this session did not change them. The frozen
reference command is:

```sh
build/type-corpus build/constructors-reference/compiler/main.coil build/constructors-reference build/constructors-reference/compiler/prelude.coil --bodies
```

It exits 2 for the remaining unsupported bodies; output is recorded in
build/constructors-corpus-reference.log. This source archive is validation input,
not a compiler build cache or a performance comparison.


### Generic struct inference from field equations

A constructor without explicit or expected type arguments now checks a symbolic
application whose parameter keys belong to its struct declaration. Bound field
schemas supply the formal equations; expression operands retain source order
and the existing ordinal metadata selects the appropriate field pattern. The
shared function inference driver uses the same scoped solver and parallel
argument bindings for both call kinds. Constructor operands synthesize without
a concrete field context, then their equations determine type/constant arguments.
The inferred application is interned and validated by the existing nominal
field binder before field values are coerced. The checker-only INFER-STRUCT
state is replaced by STRUCT; native IR records and emission are unchanged.

Constructor numeric constraints match the original construct-infer-args path:
every field contributes its synthesized type, including the default i64 of an
unannotated integer literal. A mixed implicit-i64/u32 constructor is rejected
unless a known expected constructor type supplies the context. Stranded generic
field calls also remain errors rather than acquiring a new constructor retry
rule. Function calls retain their separate strong-before-default numeric
policy and transactional argument retries. A successful inferred constructor
can participate in an enclosing function retry without being mistaken for a
callee or using its ordinal payload as a function ID.

The shared driver releases solver scratch once ordered type arguments have been
collected, before instance/field materialization and coercion. Constructors use
one constraint pass; function calls keep two passes. No new retained solver,
IR field or selector pool is introduced. This does not establish the final
compiler memory minimum or performance gate.

Validation: 297 tests across 37 files passed, with final compiler-focused tests
covering successful/failed inference. Negative cases include both directions of
implicit-i64/u32 conflict, bool/integer conflict, mismatched array extents, a
stranded generic field call and a phantom parameter; the original also rejects
all six at O0/O2. The constructor_inference runtime fixture matches independently
built original O0/O2 executables (exit 42, first then three peer lines, no stderr).
It covers nested applications, outer generic type/constant scopes, fixed array
extents, source-order snapshots and reversed fields. Seven existing constructor,
function-inference, deferred-inference and value/LLVM runtime fixtures also match.

The frozen 008ab97a49cab28dbd8d4b27af197328f74a1b96 source archive remains the
corpus input: 1,465 checked / 7,929 unsupported / zero conversions pending / zero
source errors, 8,473 canonical keys. More supported constructor expressions do
not increase the complete-body count in this corpus because other operations
still stop those bodies. Sum construction/matching, ownership, full
metaprogramming/JIT, self-hosting and the compatibility, performance, line-count
and memory acceptance gates remain open.


### Sum variant declarations and construction

Source collection indexes each sum variant as a kind-14 value declaration, with
a sparse mapping to its sum declaration and source variant ordinal. This keeps
imports, exports, renames and declaration aliases on the existing resolver path.
Nominal type and variant value declarations can share a name. Form validation
selects the source declaration kind, and call resolution prefers a variant in
the already-resolved namespace over a same-named struct, matching the original
named-constructor rule. Unsupported collisions within a namespace still defer
to the remaining overload work. Ordinary function signature collection ignores
variant declarations.

The constructor checker shares explicit/contextual type arguments, field
validation and scoped inference with structs. Sums additionally accept positional
payloads and empty variants. A complete :name/value shape selects named syntax;
other argument sequences remain positional. Positional constructors do not
allocate the temporary field-name map. Bound field tuples stay flattened across
all variants; source field offsets select a variant's slice in constant time.

SUM nodes use count expression operands in source evaluation order. Their
payload names [variant ordinal, field ordinals...] in the existing operand pool.
Only expression operands form structural edges. Generic specialization rewrites
canonical types while preserving selector metadata. Checker-only INFER-SUM
normalizes to SUM. Node remains 24 bytes and Frame 44 bytes. The constructor
frame's mark records named versus positional cursor stepping; it is separate
from function argument transaction marks.

Native validation proves that the selected variant exists, matches the node's
field count and has the exact canonical argument types. It checks selector span
bounds, non-overlap, ordinal permutations and metadata availability before body
emission. Low-level tests forge tags, field ordinals, signedness and providers,
including selecting a differently shaped or empty variant.

An empty variant is an aggregate constant with its i32 tag and unspecified
payload. Other variants use an entry slot of the prepared physical sum type.
GEPs address its tag/payload and a structural LLVM type for the selected variant;
field stores use alignment 1. Emission writes the tag and active fields, then
loads the sum value. It does not clear inactive payload or variant padding.
The existing spill helper now shares allocation with a storage-only stack-slot
helper, so constructors do not introduce an initializer store. Source layout
queries still determine physical size, payload representation and field offsets;
no hardcoded payload byte offset appears in construction. Aggregate destination passing and return-ABI tuning remain future
performance work.

Validation: 301 tests / 38 files pass; final focused compiler tests contain 33
cases and cover imports, renames, aliases, type/variant name coexistence, expected
and inferred generic payloads, empty variants and malformed input. The runtime
sum_constructors fixture matches independently built original O0/O2 executables:
exit 42, two tick lines, no stderr. It inspects defined tag/payload fields through
Coil representation views and checks reordered evaluation, u8 padding layouts,
f32, pointers, nested structs and arrays. Six previous runtime fixtures also
match at both levels. Padding bytes are not compared.

A nonreturning payload is independently verified by the rewrite at O0/O2:
(Value (exit 42)) compiles and exits 42. The installed original fails LLVM
verification with a terminator in the middle of a block. This is reported as
sum-constructor-never-field-emits-after-terminator in coil-bugs, with full source
and logs; it is not counted as an original/rewrite runtime match. The original
source tree was not modified by this session.

The frozen 008ab97a49cab28dbd8d4b27af197328f74a1b96 corpus now reports 1,495
checked / 7,899 unsupported / zero conversions pending / zero source errors,
with 8,483 canonical keys. The 9,394 defined functions, 537 foreign declarations
and all annotation/arity/kind checks remain unchanged. The corpus does not
discover function instances, validate ownership or emit native code. Sum
matching, overloaded variant resolution, ownership, full metaprograms/JIT,
self-hosting and all final acceptance gates remain open.

### Native sum matching and payload snapshots

The body checker now resolves sum match arms against the scrutinee's canonical
nominal application, checks exhaustive coverage and wildcard ordering, and binds
payloads in separate lexical scopes. Qualified names and aliases use the value
resolver; nested constructor patterns remain unsupported pending pattern expansion.
A value scrutinee gets one private readonly slot; an existing reference preserves
its original place. Every plain payload binding is copied before the arm runs,
including aggregate payloads, so replacing the scrutinee cannot change a bound
snapshot. Ownership and Drop-bearing payloads still require the ownership phase.

MATCH nodes retain the scrutinee and arm bodies as structural operands and a
source-order variant ordinal table as metadata. Synthetic arm LET nodes establish
payload locals. PAYLOAD nodes carry the scrutinee, variant and field ordinals as
lexical metadata edges. Native validation checks exact canonical field types,
metadata bounds, duplicate/exhaustive cases, and projection dominance within the
selected arm before mutating the LLVM module. The scope walker keeps an arm stack
proportional to nesting depth. Node and checker Frame are 24 and 44 bytes.

Native emission evaluates the scrutinee once and emits an LLVM switch, arm blocks
and a merge PHI for live value-producing arms. Terminating arms contribute no
incoming value; an entirely terminating match leaves an unreachable merge. Cached
physical variant LLVM types are shared by construction and payload projection,
avoiding repeated member-list construction for each field access. Layout comes
from the native representation rather than hardcoded payload byte offsets.

A discovered rewrite bug let synthetic arm wrappers hide a single integer
literal from coercion's bounds check. The shared range-check helper now also
checks that source body before coercing the scoped arm. Arithmetic retains the
original compiler's existing cast semantics; explicit multi-expression bodies
retain their ordinary sequence semantics. Regression coverage includes rejecting
256 as a u8 arm result and preserving the original result for narrowing an
arithmetic expression whose intermediate value exceeds i8.

The original and rewrite both return 42 and print exactly `scrutinee\n` for
`tests/fixtures/sum_matches.coil` at -O0 and -O2. The fixture exercises nested and
generic matches, wildcard dispatch, aggregate snapshotting, mutation visibility,
nonreturning arms, loop control, arithmetic narrowing and one scrutinee evaluation.
Forged metadata tests reject cross-arm/out-of-arm projections, incorrect field
ordinals/types and duplicate switch tags before native emission.

On the same frozen original source archive documented above, the typed corpus
reports 1,713 checked / 7,681 unsupported / zero conversions pending / zero source
errors and 8,524 canonical keys (`build/match-corpus.log`). This is typed subset
coverage, not self-hosting or a performance result. Nested patterns, complete
ownership, metaprograms/JIT and the final compatibility, uncached speed, compiler
size, memory and generated-code performance gates remain open.

Final local debug-check validation passes all 304 tests across 39 test files
(`build/match-full-suite.log`, suite runner exit 0). The driver and corpus tool
also build with debug checks. `git diff --check` is clean.

### Typed function addresses and indirect calls

Resolved `:fnptr-of` and `:call-ptr` primitives now produce canonical function
pointer values and indirect calls. FUNCTION-ADDRESS retains a source declaration
ID; GENERIC-ADDRESS retains a requested instance ID while checking. The existing
specialization pass substitutes the pointer's complete structural type and binds
its target to the compilation's instance namespace, preserving address nodes as
addresses. Reachability discovery enqueues addressed functions even when they
have no direct calls. Native declaration/forward-recursion handling is shared
with ordinary calls. No function names are reconstructed to discover a target.

The callable type is `[convention, parameters..., result]`. Ordinary nominal
parameters expose readonly references, matching direct-call borrowing. Explicit
scalar generic instances work, including type arguments from an enclosing
instance. Generic aggregate copy parameters need an entry ABI and remain
unsupported; contextual inference for a generic address is not implemented.
Indirect calls synthesize their callee before scheduling arguments, validate
arity, synthesize contextual literals, and use ordinary shared-reference lending.
Mutable pointer storage requires an explicit load, as in the original checker.
Never results terminate the block after the call.

Native validation compares canonical types, not merely equal opaque LLVM pointer
handles. It validates the target signature, module, convention, return contract,
argument types and arity before function emission. Missing callees, forged
function types with physically identical i32/u32 parameters, and wrong indirect
arguments are rejected. LLVMBuildCall2 uses the structural function signature.
One LLVM signature per canonical function type is retained in a context-owned
sparse map, avoiding a temporary parameter array at every repeated call site.
The map is freed when the lowering context closes; this is within-compilation
canonical reuse and not a persisted compiler build cache. Node remains 24 bytes,
checker Frame 44 bytes, and the native work Frame layout is unchanged.

Written direct NativeCc constructor values now resolve through the normal value
resolver, including aliases and qualified imports, after verifying the owner is
coil.cc.NativeCc. Their canonical convention keys retain LLVM convention IDs
(C 0, Fast 8, Cold 9, Tail 18, SwiftTail 20). Native pointer calls currently require
C; custom convention expressions, defcc evaluation and other calling conventions
remain unfinished. Written convention names are not mistaken for constructor
values. A same-named NativeCc in another module is not the intrinsic type.

Function pointer comparison in the frozen corpus exposed dynamic trait keys
that still encoded the use site's module. Known dynamic trait names now bind to
DYNAMIC-TRAIT, a distinct key whose identity is the trait declaration. Imports,
aliases and fully qualified spellings converge, while unrelated same-named
traits stay distinct. Unknown/generated/bound traits remain written for their
semantic pass. This establishes trait name identity, not dynamic descriptor
layout, implementations or method dispatch.

`tests/fixtures/function_pointers.coil` agrees with the installed original at
-O0 and -O2: exit 42, stdout exactly `pointer\n`, empty stderr. It covers recursive
addresses, callbacks in parameters/results/struct fields/arrays, one callee
expression evaluation, mutable storage with explicit load, readonly nominal
parameters and scalar generic instances. Exact commands/results are recorded
in `build/function-pointer-runtime.log`. The rewrite command uses core `-`,
roots `tests/fixtures` and `build/constructors-reference/stdlib`, and the same
optimization level as the original.

The frozen compiler body corpus reports 1,736 checked / 7,658 unsupported / zero
conversions pending / zero source errors, with 8,591 canonical keys. The new
optional `--unsupported-sites` after `--bodies` traces each first unsupported
source node and canonical conversion parts for investigation. This evidence is
in `build/function-pointer-corpus.log`; it is typed subset coverage, not native
self-hosting, complete compatibility or a performance comparison.

An additional open rewrite compatibility issue was verified: an entry file with
an import and no explicit module compiles in the original but the rewrite's
module scanner rejects it. Reproduction and output are in
`build/anonymous-import-reference.coil` and `.log`; the project pad tracks it as
`anonymous-entry-imports`. A fix must address anonymous entry/file scope rather
than merge unrelated anonymous files into module zero. The pointer fixture uses
an explicit module to test pointer behavior independently. Full metaprograms/JIT,
ownership, C aggregate ABI and final speed/LOC/memory/generated-code gates remain
open.

Final validation passes 309 tests across 40 files with debug checks; the suite
runner exits 0 (`build/function-pointer-full-suite.log`). Driver and corpus tool
build with debug checks. Final runtime matrix passes after the last changes.
`git diff --check` is clean. Original sources were read-only; the installed
reference remains 008ab97a49ca and the observed moving original HEAD remains
927f35a32e12bbaab1bd298bae32886b13d8b6a8.

### Anonymous entry imports and dependency-prefix lookup contexts

The entry loader now explicitly enables imports in its unnamed context, matching
standalone source accepted by the original. The existing module-zero binding
arrays handle aliases, renames, selective imports, core policy and visibility.
The in-memory source fixture helper uses the entry scanner too. Normal scanner
and loader interfaces remain available; dependency loading uses an isolated scan.

Simply enabling entry imports was insufficient. A differential probe found that
a function before a dependency's first module form could inherit entry imports.
The original rejected the program, while the initial uncommitted rewrite change
accepted it. Conversely, the original accepts calling a constant-valued unnamed
prefix function from the entry: these declarations occupy a shared unnamed
namespace, rather than a private declaration namespace.

The graph therefore gives such a dependency prefix a private lookup context.
Its module slot has no public name or by-name entry. The declaration index has a
sparse context-to-namespace map: prefix declarations remain globally discoverable
in namespace zero, but their Declaration.module retains the private context for
annotation and body lookup. This preserves the shared names without inheriting
entry imports. Declaration records, body nodes and work frames do not grow.
Only files with unnamed dependency prefixes need private slots/map entries.
The map is freed with the declaration index. Rollback removes unnamed slots
without touching a public by-name entry and also removes later named modules.
Anonymous dependency imports remain rejected by testing context anonymity rather
than merely comparing its numeric ID to zero. Named modules stay independent.

Two standalone fixtures validate actual import use at O0/O2 against the original:
`tests/fixtures/anonymous_imports.coil` resolves a function-pointer convention
through an anonymous import; `tests/fixtures/anonymous_scope/entry.coil` exercises
multi-file aliases/renames, visibility, a named dependency's own import and a
globally visible dependency-prefix function. Both return 42 with empty stdout
and stderr; commands/results are in `build/anonymous-runtime.log`. Additional
positive/negative prefix probes are in `build/anonymous-prefix-runtime.log`.
Both compilers also reject an entry alias used after a named module transition
(`build/anonymous-scope-reference.log`). Unit tests cover separate lookup scopes,
private visibility, scanner policy and rollback of private/named context slots.

Additional alias probes establish that prefix aliases remain local to their
lookup context: a prefix function can call its own alias, while the entry cannot
use that alias. Their underlying ordinary function declarations remain globally
visible. Alias storage therefore uses lexical context, while declaration lookup
uses the index's namespace mapping. A dedicated prefix probe exercises a global function that calls its local
alias; the negative alias-leak probe rejects use from the entry, matching the
original at both optimization levels.

The probes also found an original compiler discrepancy: an alias to an imported
unnamed-prefix function named `global-helper` fails, while the equivalent target
named `value` succeeds. Both optimization levels reproduce it; both rewrite
variants return 42. The entry-only hyphenated alias control also succeeds in the
original. The open report is `imported-prefix-alias-hyphenated-target` in coil-bugs,
following that pad's reporting rules. Minimal project and matrix output are in
`build/anonymous-alias-probe` and `build/anonymous-alias-imported-prefix.log`.
No original source was changed.

Final validation passes 312 tests across 40 files with debug checks, suite exit
0 (`build/anonymous-full-suite.log`). Driver/corpus tool builds pass; both runtime
fixtures and all five prefix acceptance/rejection probes agree with the original
at O0/O2. The frozen corpus is unchanged at 1,736 checked / 7,658 unsupported /
zero conversions pending / zero source errors, with 8,591 canonical keys
(`build/anonymous-corpus.log`). `git diff --check` is clean. Full compatibility,
metaprograms/JIT, ownership and final speed/size/memory/generated-code gates
remain unachieved.

### Native conventions in function signatures and call instructions

Signature.convention now retains a canonical convention key rather than a source
syntax node ID; zero preserves implicit C. Signature remains 32 bytes. The source
collector reads :cc options, rejects duplicate options, resolves direct NativeCc
constructor values in the declaration's lexical context, and preserves custom
names/unevaluated constructor-like values as written keys. Native selection
recognizes C 0, Fast 8, Cold 9, Tail 18 and SwiftTail 20. Generic instances retain
this immutable key while substituting parameters/results. Computed conventions,
defcc/shims and register conventions still need their semantic/ABI stages.

The body checker propagates resolved conventions through direct calls, function
addresses and indirect calls. Native validation checks both canonical convention
identity and the actual LLVM registry function convention; physical LLVM type
identity alone cannot distinguish ABIs. Function declarations/definitions and
all generated call instructions receive the convention explicitly. A language
main under another native convention still has a public C process adapter; that
adapter checks the internal prototype/convention and marks its call accordingly.

The runtime fixtures native_conventions.coil and native_convention_main.coil
match the original at -O0 and -O2: exit 42 with empty stdout/stderr. They cover
C/Fast/Tail/SwiftTail, a foreign C labs call, direct/indirect calls, recursion,
explicit scalar generic instances, function-pointer parameters and a Fast main
with argc/argv. Exact commands and results: build/native-cc-runtime.log. Forged
pointer tests reject a wrong convention with identical physical parameter types,
a mismatched registry handle and a malformed signature key before body emission.

AArch64 lacks Cold ABI assignment in the installed backend. Both compilers'
unoptimized Cold probes reached an LLVM fatal error; the optimized probe removes
the Cold call/function and runs normally. The rewrite now walks surviving IR
*after* optimization/verification and before object emission. On AArch64 it
returns an owned object-phase error for a remaining Cold definition or indirect
Call/Invoke/CallBr, preserving the host process and artifact publication protocol.
An unused Cold declaration is allowed. The walk retains no additional storage;
no Cold ABI is replaced with C. Object tests cover definitions, indirect calls
and unused declarations at O0/O2, and the source probe retains original acceptance
when optimization removes unsupported code (build/native-cc-cold-runtime.log).
The lowering constraint is also visible in LLVM's AArch64 convention selection:
https://llvm.googlesource.com/llvm-project/+/82b51a14280414a53413ed62c001d2c589c649c3/llvm/lib/Target/AArch64/AArch64ISelLowering.cpp

The frozen compiler corpus now reports 1,786 checked / 7,608 unsupported / zero
conversions pending / zero source errors and 8,608 canonical keys
(build/native-cc-corpus.log), versus 1,736 checked previously. This is typed
subset coverage, not complete native compilation, compatibility or self-hosting.
Full metaprograms/JIT, ownership/C aggregate ABI and fair uncached compiler speed,
size, memory and generated-code acceptance gates remain open.

### Tail-position calls and frame lifetime

A deep-recursion differential probe showed that carrying Tail convention metadata
alone was insufficient: one million recursive calls returned 42 in the original
at O0, while the initial rewrite change exhausted the stack. Native lowering now
prepares guaranteed-tail-call sites after validation and function registration.
It walks value-forwarding sequence/let/ascription nodes and the value branches of
conditionals/matches. Eligible calls must agree on convention and return ABI;
ordinary conventions additionally require identical LLVM prototypes, while Tail
and SwiftTail permit differing parameter lists. Outgoing aggregate-copy slots
are excluded. The emitter adds musttail and returns immediately in that block;
existing conditional/match joins recognize terminated arms and stay valid.

A lazy postorder origin proof distinguishes incoming places/global data from
frame-owned borrows. It follows backward local edges and address-preserving
operations and loads through proven incoming places, provided the full-body
escape check succeeds. Unknown pointer-returning calls remain unproven. Stored
frame addresses, raw casts of private addresses and unproven pointer-bearing
call/LLVM-IR operands block the transformation.
Embedded LLVM helpers are inspected through the existing parsed helper memo
when their calls are emitted. An instruction whitelist permits pure computation,
control flow and reads; allocations, writes and unproven calls disable later
musttail selection, even for an operand-free helper. Arithmetic helpers can
still precede musttail. This follows emission order: tails are outside loops,
while loop bodies and the path leading to a tail site have already been emitted.
The effect flag conservatively accumulates across previously emitted branches.
Unreachable helpers after nonreturning operands remain unparsed.
Tests cover both parsed helper effects and inspect the emitted call instructions.
Pointers into an outgoing private copy/slot cannot become tail arguments. On x86
(or an unspecified target), aggregate-return musttail is conservatively excluded.
Full ownership/effect analysis and target-specific tail hints remain future work;
this pass does not bypass reference lifetime requirements to force a tail jump.

No IR records or native work frames grow. A cursor stack skips wrappers in place,
and the full-body escape scan runs only after the first ABI-compatible candidate.
Tail flags use one bit per node only in functions with eligible sites; pointer
origin bits are lazy scratch and are freed before emission. Functions without
source/ABI-eligible candidates keep an empty flag buffer. Helper effects can
further disable candidates during emission. Tests inspect the actual LLVM tail kind
and verify that incoming references qualify while borrowed local/escaped frame
addresses retain their call frames (tests/llvm_tail.coil).

The regular tail fixture performs million-deep recursion using ordinary C,
Tail, SwiftTail, indirect calls, differing-arity mutual calls and mutable scalar
locals. All return 42 in original/rewrite O0/O2; a borrowed-local call also returns
42 without musttail (build/native-tail-runtime.log). A separate never-returning
Tail fixture returns 42 in the rewrite at both levels; the original overflows at
O0 and succeeds at O2 (build/native-tail-never-runtime.log). The initial failing
rewrite probe and corrected output are retained in build/native-cc-tail-depth.log
and build/native-cc-tail-fixed.log. A heap-linked million-node pointer walk also
returns 42 at both levels in the rewrite. Original O0 exhausts the stack after
building the list; original O2 and a thousand-node O0 control succeed. Both
original defects are recorded in coil-bugs. Current-driver runtime results for
all five fixtures are in build/native-cc-final-runtime.log.
No broad generated-program performance gate
is inferred from these targeted tests.

Final validation of native conventions/tail calls: 317 tests pass across 41
files with debug checks, suite exit 0 (build/native-cc-full-suite.log). The driver
build, ten final runtime fixture runs, Cold O0/O2 handling and frozen corpus
checks pass their stated expectations. The corpus intentionally exits 2 for its
remaining unsupported bodies. Source/ABI candidate flags remain conditional on
helper effects at emission; no full-compiler acceptance gate is claimed.

### Native ORC execution and context ownership

`rewrite.llvm_jit` owns LLVM ORC LLJIT sessions. `compiler/jit!` shares the complete
supported-source path with object generation: declaration/signature checks,
reachability, specialization, layouts, body lowering and `target/prepare!`.
The latter performs the same requested O0–O3 LLVM pipeline and validation as
object builds. ORC's target builder inherits a native target machine's CPU,
features and code-generation level. The source API rejects a different engine
optimization level. No original compiler subprocess executes a user program.

`jit/add!` checks an open engine, module/context identity, target/data-layout
agreement, LLVM validity and native convention support before transferring
ownership. The same zero-allocation Cold/AArch64 scan protects raw JIT
insertion and optimized object builds. Rejected preconditions
leave both caller handles intact. After wrapping, the module and context belong
to ORC even if insertion fails; the caller module is explicitly nulled and the
lowerer is reset. `llvm/take-context!` frees type caches and semantic borrows
without destroying the transferred LLVM context. It requires no other live
modules in that context. No bitcode serialization, reparsing or cloned module is
used. Compiler source/model/layout tables are freed before lookup/execution.
The reset lowerer can be reused while ORC retains its previous context.

Lookup returns an executable address borrowing the session's lifetime. Closing
a session releases generated code and pending modules, consumes LLVM disposal
errors, and is idempotent. LLVM error strings are copied into the existing owned
target-error protocol and released with their proper LLVM disposal functions.
A process-symbol generator resolves foreign declarations with the platform's
mangling prefix. Duplicate insertion is an owned error; the first definition
remains usable. Tests cover closed/reopened engines, unknown symbols, level
mismatch, rejected layout/context, invalid IR, transfer and lowerer reuse.

The execution test performs six source-program runs: ordinary direct calls,
foreign `labs` and indirect Fast calls through a Fast main/C adapter, each at
O0/O2. The source session is destroyed before lookup or execution. This is
native JIT execution of the currently supported subset, not macro compatibility:
Code/CodeBuilder representation and primitives, quote/quasiquote with hygiene,
metaprogram roots, expansion scheduling, reflection and transforms remain open.

The bootstrap compiler's debug callptr guard requires `dladdr` to identify a
loaded image and rejects valid ORC executable allocations. The execution test
therefore runs without `--debug-checks`; ownership/failure tests and all existing
tests retain debug checks. This is an explicit instrumentation limitation, not
a skipped failing JIT operation. Reproduction and affected original code are
recorded in coil-bugs (`debug-callptr-rejects-orc-jit-addresses`). Original source
and the globally installed compiler remain unchanged. This increment makes no
full compatibility, compiler speed/size/memory or generated-runtime gate claim.

Final ORC increment validation: 320 tests pass across 43 files (319 tests with
debug checks; the ORC execution test uninstrumented for the recorded bootstrap
defect). The native driver builds with debug checks. Eight existing AOT fixture
runs at O0/O2 return 42, covering function pointers, native conventions, deep tail
recursion and the million-node pointer walk. Logs: build/jit-full-suite.log,
build/jit-execution.log, build/jit-ownership.log, build/jit-target.log,
build/jit-driver-build.log and build/jit-aot-runtime.log. Final focused ownership,
execution and target checks also pass after sharing the Cold capability guard.
The full-compiler acceptance gates remain unachieved.

### Selected native roots and opaque Code handles

`compiler/jit-function!` selects a loaded source declaration and exports its
native function as `rewrite.entry`; it requires no process main and emits no
argc/argv adapter. Root selection rejects zero/out-of-range IDs, non-functions,
generic/unsupported native signatures, a closed engine or a mismatched
optimization level. A preexisting export-name collision rejects before LLVM can
silently rename the function. Process compilation still uses its existing entry
selection and C adapter through the same shared source/lowering pipeline.
The selected function retains its actual convention, parameters and return type;
a caller must use that ABI. Renaming the LLVM global preserves references from
recursive and direct calls. Each compiled module currently exports one root.
Batching staged functions and expansion scheduling remain separate work.

Code now lowers to an opaque pointer, with exact zero-identity/no-argument
canonical shape. Storage and native layout treat it as one pointer-sized borrowed
handle. Function parameters, returns and calls preserve the semantic Code key;
equal physical LLVM pointer types do not permit Code/raw-pointer conversion.
The external C scalar boundary recognizes the pointer representation as well.
CodeBuilder remains unsupported until its affine construction/freeze semantics
are implemented. This change does not manufacture a syntax payload layout,
Code constructors, quote/quasiquote, hygiene metadata or compiler-environment
operations. Native code can forward a borrowed Code handle without owning or
copying its payload. Host-supplied handle storage must outlive those uses.

The execution test selects a `(Code, i64) -> Code` function without main, invokes
an identity helper through a typed function pointer and performs one million tail-recursive iterations at O0/O2.
The loaded source session is destroyed before lookup/execution; host token
storage remains live and is returned exactly, with contents unchanged. This is
an ABI/lifetime test, not a claim that arbitrary token storage implements syntax.
Canonical-shape tests reject malformed Code keys; negative root tests specifically
require type-conversion failures for Code/raw-pointer interchange and reject
CodeBuilder, generic/foreign/invalid roots and export collisions without adding
a partial executable module. Instrumentation retains the documented upstream
ORC indirect-call limitation: execution tests are uninstrumented; other tests
keep debug checks.

The frozen compiler corpus reports 1,789 checked / 7,474 unsupported / 131
conversions pending / zero source errors, with 8,608 canonical keys
(build/code-root-corpus.log). Previously 1,786 checked and zero conversions.
Code signatures now permit checking further into calls like `box! a …`, exposing
an expected-Code/actual-Allocator mismatch. The original definition-time tower
uses such type-directed failures to select a macro call for expansion; the
rewrite has not implemented that tower. These 131 conversions remain explicit
pending work, not successful compatible compilation or source errors. Full
metaprogram semantics and the final compatibility/speed/LOC/memory/runtime gates
remain unachieved.

Validation: 323 tests pass across 43 files, with debug checks on 321 tests and
the two ORC execution tests uninstrumented for the recorded upstream defect.
The driver/corpus tools build with debug checks; four AOT O0/O2 fixture runs
return 42. Final focused canonical-type, root rejection and execution tests
also pass. Logs: build/code-root-full-suite.log, build/code-root-ownership.log,
build/code-root-execution.log, build/code-root-types.log,
build/code-root-driver-build.log and build/code-root-aot-runtime.log.

### Borrowed source Code access and explicit host symbols

`rewrite.code.Context` admits immutable trees from a borrowed source Store.
A source Code handle is the stable address of the existing 20-byte syntax node;
no S-expression copy or per-access wrapper is allocated. Sorted source-buffer
regions recover the exact `(file, node)` identity with binary search, and reject
unknown, null, out-of-range or misaligned handles before dereferencing them.
Appending files may move Store metadata but leaves admitted node buffers valid.
The Store and its immutable node/byte buffers must outlive the context. Context
closure invalidates access and frees its indexes without freeing borrowed syntax.
These contracts concern source nodes; generated nodes, views and hygiene
introduction still need their own stable lifetime/provenance representation.

The checked access API returns Result values for tag, count, nth, integer,
float-bit and textual access. Lists include vectors (and the reader's root
container); tag retains vector and prefix-symbol distinctions. Text borrows the
original spelling or retained decoded literal bytes. Floating-point values
retain exact bits. On first access to a container, a shared child-ID pool and
sparse span index are built. Subsequent count/nth operations reuse them; nth
returns the original node address. Reading a child repeatedly does not allocate
another Code wrapper. Admission costs O(files) for sorted insertion, region
lookup O(log admitted files), and a first container access O(children), followed
by expected O(1) indexed count/nth after region resolution. Memory beyond the
borrowed Store is per-admitted-file metadata plus indexes for accessed containers.
This is a representation/complexity statement, not a measured minimum-RSS claim.

`llvm_jit/bind!` installs explicit host function/data addresses with LLVM ORC
absolute symbols, using the target's mangling. Its flags/evaluated-symbol/pair
records mirror llvm-c/Orc.h. Interned names transfer into the materialization
unit; failed definitions dispose that unit, while successful definitions transfer
it to the dylib. The host address/state remains borrowed. Closed engines,
null/empty names, null addresses and duplicates return owned errors. Tests prove
that a failed replacement preserves the first binding, and closing the engine
leaves host-owned storage alive.

An integration test binds three ordinary Coil callbacks for checked child,
integer and count access. A compiled selected function reads `(answer 42)` at
O0/O2 and returns 42 after its compiler source session has been destroyed; the
input syntax Store/context remain live until execution ends. The callbacks are
test adapters with an explicit context argument. Public code-* primitive lowering,
implicit invocation context and metaprogram error propagation are still pending;
no production failure protocol is replaced by the adapters' test assertions.
Native execution keeps the known bootstrap debug-callptr exception. Host Code
access and binding error/ownership tests retain debug checks. Additional access
tests cover bounds/type errors, invalid/closed handles, repeated access without
index growth, 64-file Store growth, exact float bits, decoded strings, keywords,
cstrings and synthetic quote symbols.

Validation: 327 tests pass across 45 files, 324 with debug checks and three
native ORC execution tests uninstrumented for the recorded bootstrap defect.
The driver builds with debug checks. The final focused integration test also
verifies symbol-record sizes/offsets against the C API layout. Logs:
build/code-access-full-suite.log, build/code-access.log,
build/code-access-jit.log, build/code-access-binding.log and
build/code-access-driver.log. No frontend semantic coverage or final performance
acceptance gate is inferred from this runtime-access increment.


### Public read-only Code primitives and invocation faults

Thirteen resolved primitive opcodes lower to one compact CODE-OP node. Its
result and argument semantic keys are validated before native mutation: Code
is distinct from a raw pointer, and indexes/results use signed i64 even when
an unsigned key has the same physical representation. No head-name macro
substitution is introduced. The typed node remains 24 bytes and native work
frames remain 32 bytes.

`code_runtime.Invocation` borrows a Code context and holds the first fault,
including compiled instance owner, source call site, operation and checked Code
error. Its first two u64 words form the native header (failure flag and borrowed
text length). Atomic ORC symbol binding installs the state and query callback
together; failed attachment publishes neither a partial capability nor a stray
state binding. Existing host symbols remain borrowed and target-mangled.

Metaprogram-enabled native functions check the state at entry and after Code
operations and ordinary/indirect calls. A shared error block returns zero for
ordinary native results; callers check status before consuming the value.
Source `never` functions may return only through this error protocol, so their
native noreturn contract is relaxed in this mode. Foreign never functions retain
their contract. Musttail directly forwards the same invocation status. A process
adapter checks status before its source-never unreachable terminator.

LLVM template helpers receive the same protocol by transforming parsed LLVM
instructions, not template strings. Calls are snapshotted before CFG mutation.
A guarded prefix takes incoming branches and computed block addresses, moving
its original instructions and PHIs intact; the suffix retains outgoing edges
and predecessor identity. This preserves self-loop and successor PHIs. Invoke
normal destinations and all callbr destinations receive guards before later
call splits. Ordinary tail hints are cleared when a guard must follow, while
musttail remains adjacent to its return. Added status reads/error returns
invalidate purity, noreturn and return facts (including parameter `returned`);
ABI attributes and calling conventions remain intact. LLVM verification runs
both before transformation and before consuming module linking.

Access to child zero uses the reader's existing first-child link after checked
handle/type validation, allocating no child table. A 100,000-level syntax descent
returns the original leaf Code through guaranteed tail calls with zero child-ID
pool growth at O0/O2. Other indexed accesses reuse the existing shared sparse
index. This reduces unnecessary indexing; it is not a measured minimum-memory
acceptance claim.

Runtime regressions check first-fault propagation through ordinary, indirect,
never and LLVM-helper calls, raw musttail, looping PHIs and observer effects,
borrowed text/predicates, and the process adapter. Separate debug-check tests
verify atomic symbol ownership, forged semantic keys, and transformed invoke,
callbr, indirectbr/blockaddress and attribute cases. Native ORC execution still
uses the documented bootstrap debug-callptr exception. One invocation is active
per engine; concurrent/nested execution, generated syntax, full diagnostic origin
maps, arbitrary foreign-library interruption, ownership cleanup, quote/hygiene,
reflection and the actual expansion scheduler remain future work.


Validation: 336 tests pass across 47 files (328 with debug checks, eight native
ORC tests without them for the recorded bootstrap defect). The final focused
runtime/CFG and native suites also pass. The debug driver builds; function-pointer
and native-tail AOT fixtures return 42 at O0/O2. Logs: `build/meta-full-suite.log`,
`build/meta-runtime.log`, `build/meta-execution.log`,
`build/meta-driver-build.log` and `build/meta-aot-runtime.log`.
The frozen corpus checks 1,797 bodies, with 7,466 unsupported, 131 pending
conversions and zero source errors (`build/meta-corpus.log`, exit 2 for the
incomplete subset). These are compatibility-progress measurements. The final
full-compatibility, fair uncached 10× speed, half-LOC, compiler-memory and
generated-program speed gates remain unmet.


### Structural Code equality

Opcode 10 (`code-eq`) adds a second semantically typed Code operand and returns
Boolean. The existing query ABI's second argument word carries the Code pointer
bits for this opcode; nth retains its signed i64 index. The checker and native
validator both consult the operation's operand roles, so a physically identical
raw-pointer or unsigned operand cannot impersonate Code. Both handles are
resolved before the immutable identity fast path or any content access. Direct
checked operations perform their own handle lookup; the dispatcher avoids an
extra tag lookup for these paths.

Equality normalizes the source root to a list and synthetic prefix symbols to
ordinary symbol spelling. Otherwise it compares tags, numeric payloads (including
exact floating bits), decoded text and recursively denoted children. Source
locations/hygiene do not participate. A local original-compiler oracle confirms
these rules at commit 008ab97a49ca, including positive/negative zero, alternate
numeric spellings, explicit versus prefixed quote, list/vector and string/C-string
distinctions (`build/code-equality-oracle.coil` and its `.log`).

Traversal follows immutable first/next links iteratively, retaining only paired
sibling continuations at branching ancestors (8 bytes each). It creates no child
index or syntax copy, uses constant native stack, and needs no continuation
allocation for a single-child nesting chain or a flat list. Time is linear in
visited nodes/text; temporary heap space is O(branching depth), with no retained
cache. Checked tests compare distinct 100,000-level equal and unequal trees and
assert that both child-ID and sparse-index pools remain empty. Native O0/O2 tests
exercise the oracle matrix and invalid second operands; forged native-body tests
reject raw-pointer and unsigned second operands before module mutation.

The frozen corpus now checks 1,798 bodies, with 7,465 unsupported, 131 pending
conversions and zero source errors (`build/code-equality-corpus.log`, exit 2).
Generated Code, views, quote/hygiene, reflection and actual macro expansion remain
unfinished; no final compatibility, uncached-speed, LOC, compiler-memory or
generated-program performance gate is claimed.


Equality checkpoint validation: 339 tests pass across 47 files (330 with debug
checks and nine native ORC tests using the recorded bootstrap exception).
Focused final host, native and forgery tests also pass. The debug driver and
corpus tool build. Logs: `build/code-equality-full-suite.log`,
`build/code-equality-host.log`, `build/code-equality-native.log`,
`build/code-equality-validation.log` and `build/code-equality-driver-build.log`.


### Owned generated syntax and mixed Code handles

Host Code handles are opaque pointers, covering both admitted reader-node
addresses and owned generated descriptors. Native Code remains semantically
distinct from raw pointers; its ABI remains one opaque pointer. The source-only
region validator remains available as `source-site`; general `resolve` returns
the source origin of either kind. Callers read through checked accessors rather
than casting handles to reader nodes. The runtime callback uses the accessor's
tag for symbol predicates and never dereferences a generated handle as a source
node.

`code_storage.Pool` allocates immutable 24-byte descriptors in 128-node typed
slabs. Each descriptor holds an origin Site, tag, count and numeric bits or a
stable payload address. Slab metadata may move; slabs do not. A sorted block
index validates membership, initialized length and exact stride before any load.
Lookup is O(log slabs); a new slab also inserts its block ID into that index.
No descriptor or syntax wrapper is allocated when reading an existing child.
Source syntax remains the existing 20-byte reader node, without duplication.

The pool's segmented arena holds copied text and contiguous immutable child
handle arrays. List construction copies the reference array once, retaining
existing source/generated subtrees. Numeric atoms retain exact bits. Constructors
validate the prototype/source origin and every child handle before publication.
Generated symbols are unscoped data names; origin retention does not claim
hygiene introduction or preservation of binder context. Readonly context/pool
arguments use references to avoid passing their growing headers by value.

Text and handles survive later slab/segment growth. The context owns all generated
storage until closure, borrowing the source Store throughout. Failed descriptor
publication rewinds unpublished arena payloads. A controlled allocator test
rejects descriptor allocations after payload allocation, checks that the failure
leaves zero live allocations, then allows publication and verifies full cleanup
on closure. Empty payloads, unused slab slots, misalignment, payload-buffer
addresses, foreign-context generated handles and closed contexts have explicit
regressions. Payload arrays/text are never mistaken for descriptors.

Read operations, count/nth, numeric/text access and equality dispatch over both
representations. Source-only equality keeps its compact paired-ID fast path.
Mixed equality uses linked source cursors and contiguous generated-handle cursors,
retaining only branching cursor continuations. Neither path recursively walks
the native stack or creates source child indexes. A checked regression constructs
100,000 generated nesting levels and compares them against equivalent source
syntax in both directions with zero child-ID/index pool growth. Generated/source
child handles remain exact identities. Native O0/O2 regressions read generated
numeric/text values and predicates and compare mixed containers after releasing
the compiler session; the Code context and its source Store remain live.

Validation: 343 tests pass across 48 files, 334 with debug checks and nine native
ORC tests under the recorded bootstrap exception. Final focused host/storage,
runtime, native and bound-callback suites pass. The driver builds with debug
checks; function-pointer and native-tail AOT fixtures return 42 at O0/O2. Logs:
`build/generated-code-full-suite.log`, `build/generated-code-host.log`,
`build/generated-storage-test.log`, `build/generated-code-native.log`,
`build/generated-code-runtime.log`, `build/generated-code-integration.log`,
`build/generated-code-driver-build.log`, `build/generated-code-aot-runtime.log`.
The frontend supported subset is unchanged by this storage work; the previous
frozen corpus result remains 1,798 checked, 7,465 unsupported, 131 pending
conversions and zero source errors. Public affine builders, views, quote/hygiene,
generated declaration insertion, reflection, macro expansion and self-hosting
remain unfinished. Full compatibility and the fair uncached-speed, half-LOC,
compiler-memory and generated-program performance gates remain open.


### Native CodeBuilder operations and optional origins

The shared Code operation catalogue describes opcodes 60/61/62 and their semantic
argument kinds. New takes zero arguments and returns CodeBuilder; push takes
Builder/Code and returns Builder; done takes Builder and returns Code. The checker,
native validator and emitter use the same roles. A zero-argument query passes a
null unused operand without reading an IR operand slot. CodeBuilder has a distinct
canonical zero-identity/no-argument key, finite pointer storage and native
parameter/result support. It shares physical pointer representation with Code
while retaining semantic type checks, including forged-IR rejection.

An original-compiler oracle corrected the initial implementation before commit:
done is an aliasing Code view, not a fixed prefix snapshot. After two pushes,
both earlier done results report length two in original 008ab97a49ca. The
reproduction and evidence are `build/code-builder-oracle.coil` and `.log`.
No affine/freeze-once restriction is imposed. The rewrite keeps a 16-byte mutable
builder state on this LP64 host and 24-byte Builder/Code-view descriptors. Done
shares the state, so reads observe later growth. Appends retain old arena buffers,
preserving their storage until context closure; growth copies handle references,
not child syntax. This retains geometrically grown buffers and is not a claim
of minimal compiler RSS. General linear ownership remains separate unfinished
work. Aliasing builders can form cyclic graphs; eventual promotion/expansion
must account for this rather than assume a tree.

Builder-created syntax may be unlocated. A high descriptor-tag bit represents
origin absence without enlarging the 24-byte record or reserving a source ID.
Public tags mask that metadata and normalize an aliasing builder-list descriptor
to list. `origin-of` returns a checked optional Site; `resolve` returns MissingSource
when a valid Code value has no location. Code readers and child validation use
the optional-origin API, so absence is not mistaken for an invalid handle.
Bounds/type errors carry optional origins. Constructors preserve absence through
new atoms/containers rather than attributing them to an unrelated file.

Native O0/O2 tests grow a builder with 100,000 typed tail calls and verify that
earlier done aliases see the final length and return the exact original child.
A zero/malformed builder faults at operation 61 and skips a following abort.
Checked host tests create builders with an empty source Store, verify unlocated
reads/errors and reject builders as Code, Code as Builder, self-insertion of a
builder handle and closed handles. Allocation-failure tests ensure unpublished
builder state is rewound. Canonical-shape tests reject malformed Builder keys;
source and forged native-body tests cover arity and physically identical
Code/Builder/raw-pointer operands and results before LLVM mutation.

Validation: 345 tests pass across 48 files (335 with debug checks and ten native
ORC tests under the recorded bootstrap exception), with final focused native and
forgery tests passing after catalogue cleanup. The debug driver and corpus tool
build. Frozen compiler inputs now check 1,799 bodies, with 7,464 unsupported,
131 pending conversions, zero source errors and 8,609 canonical keys; exit 2
remains the incomplete-subset result. Logs: `build/code-builder-full-suite.log`,
`build/code-builder-host.log`, `build/code-builder-native.log`,
`build/code-builder-runtime.log`, `build/code-builder-storage.log`,
`build/code-builder-types.log`, `build/code-builder-driver-build.log`,
`build/code-builder-corpus-build.log`, `build/code-builder-corpus.log`.
Quote/quasiquote, hygiene, views, generated declaration insertion, reflection,
macro expansion and self-hosting remain unfinished. Full compatibility and all
fair uncached-speed, half-LOC, compiler-memory and generated-program speed gates
remain open.


### Source and generated Code views

Opcodes 7 and 63 implement rest and slice from resolved primitive declarations.
Slice accepts Code/i64/i64; the shared catalogue drives argument checking,
three-operand native validation and emission. The internal C query ABI now has
seven arguments: invocation, opcode, node, lower/secondary word, upper word,
call-site node and instance owner. Its exact declaration and all parameter
attributes are validated. The final ABI regression rejects an old six-argument
declaration and an attribute on parameter seven. The status header stays two u64
words; existing read/builder operations pass an unused upper word of zero.

Every view is list-typed, including a full or empty vector slice. Bounds require
0 <= lo <= hi <= count; rest of an empty container yields an empty list view.
An original 008ab97a49ca compiler oracle confirms shape, nested composition and
fixed view length after growth of a builder-backed parent
(`build/code-view-oracle.coil`, `build/code-view-oracle.log`). Invalid bounds
produce an owned Slice fault with optional origin and actual bounds/count.

Views retain the 24-byte descriptor representation. A source view records its
origin, shared child-index offset and extent. The first parent access builds the
existing child-ID index once; further windows adjust offsets without copying
children or retaining a chain of parent views. The child-ID array may move as
other containers are indexed. Descriptors and range cursors retain offsets, so
they continue to resolve through the current array. A checked regression forces
an actual buffer replacement and resumes an already-created cursor.

Generated windows retain a pointer into a stable handle array plus a fixed
extent. Slicing a builder done-list captures the array/extent at that moment;
later growth retains the old arena buffer, so the window remains valid while
the parent done-list observes the new length. Nested windows compose directly.
Child reads return the existing handles. Original source nodes remain 20 bytes.

The 16-byte cursor stores a u64 data word, file ID and remaining count. Aligned
node/handle-array addresses are even; a source-index cursor encodes its global
offset as 2*offset+1. The odd value is cursor data, never a Code handle or an
address to dereference. The u64 word preserves the full u32 offset space on
32-bit hosts; no source ID is reserved as a mode marker. Source link cursors
retain the original no-index traversal. Mixed equality uses these cursors.

The representation avoids repeated suffix copies, but total creation time also
includes descriptor validation/admission: the existing slab index looks up in
O(log slabs) and may shift O(slabs) block IDs on a new slab. This scaling concern
is recorded in project pad cell `generated-slab-index-scaling`; no linear total
time or minimum-RSS result is inferred from the representation alone.

Native O0/O2 tests traverse 100,000 source elements with slice/rest and guaranteed
tail calls, return 42 and assert exactly 100,000 child IDs / one indexed parent.
The same compiled function reads generated builder views. Invalid bounds record
operation 63 before a subsequent abort. Source/forged-IR tests cover all three
argument roles, arity and physically identical unsigned/raw-pointer impostors.

Validation covers 349 tests across 49 files (338 with debug checks, eleven native
ORC tests under the recorded bootstrap exception). The 348-test full suite passes,
followed by the final five-test runtime suite including the additional ABI test.
The debug driver and corpus tool build; pointer and tail-call AOT fixtures return
42 at O0/O2. Frozen corpus: 1,800 checked bodies, 7,463 unsupported, 131 pending
conversions, zero source errors, 8,609 canonical keys; exit 2 remains the incomplete
subset status. Logs: `build/code-view-full-suite.log`, `build/code-view-host.log`,
`build/code-view-native.log`, `build/code-view-runtime.log`,
`build/code-view-driver-build.log`, `build/code-view-corpus.log`,
`build/code-view-aot-runtime.log`. Quote/hygiene, promotion, reflection, expansion,
ownership/self-hosting and all final compatibility/speed/size/memory gates remain
unfinished.


### Balanced generated-slab address index

The descriptor pool now uses an intrusive AVL tree for slab addresses. One-based
block IDs make links stable when the block metadata vector moves; zero denotes
an empty subtree. Each block stores its base pointer, child IDs, used length and
height. A slab always has 128 nodes, so its redundant slice length is reconstructed
when freeing. This recovers the space needed for links: a block remains 24 bytes
on this LP64 host. The order vector is removed and the pool header falls from
160 to 128 bytes. Code descriptors and source nodes stay 24 and 20 bytes.

Address ordering, AVL balance and exact heights are maintained on admission.
Recursive insertion has bounded AVL depth; no metadata-vector allocation occurs
while borrowed block pointers are active. Rotations update IDs/heights in place.
Lookup follows address ranges and still checks initialized length and exact
record stride before dereferencing a supplied handle. Admission and lookup are
O(log slabs), eliminating the old O(slabs) shifts per admission. Closing frees
all slab leases and metadata without traversing Code child graphs.

Checked tests force ascending, descending, alternating and permuted addresses.
After every new slab they verify strict ordering, exact heights, balance, unique
reachability and valid used lengths. Scrambled lookups verify all payloads and
reject uninitialized tail slots. Failure to allocate the next slab preserves the
existing root/records. Allocator accounting verifies all leases and metadata are
released. Tests retain the native 100,000-element view and builder traversals.

`python3 tests/bench_code_storage.py` reproducibly builds baseline 6c8bc9d in an
isolated `.worktrees` checkout, copies the same Coil harness/allocator fixture,
builds both versions with original coil 008ab97a49ca at O2, then removes the
checkout. Each process appends 1,048,576 records and performs 4,194,304 permuted
lookups with a checked checksum. Five before/after pairs alternate process order
for each address pattern. This measures slab operations including setup/cleanup;
it does not measure compiler builds, incremental compilation or artifact caching.

Final arm64 Mac medians (milliseconds, before/after): ascending 170/120,
descending 190/130, alternating 180/140 and permuted 180/130. Retired instructions
fall by about 21–41%. Accounted metadata capacity drops from 229,536 to 196,736
bytes: a 32,800-byte (14.3%) saving. Both vectors had capacity 8,192 in the baseline;
accounting includes their capacity and pool header, excluding the unchanged node
backing store. RSS/footprint are recorded in the raw report but are not used to
claim a precise whole-compiler memory reduction. Timing granularity and the small
workload limit precision; the result is approximately 1.3–1.5× for this workload.
Raw results, compiler/host details and the current source hash are in
`build/slab-index-comparison.json`; summaries are in `.log` and the project pad.

Validation: 350 tests pass across 49 files (339 with debug checks, eleven native
ORC tests under the documented bootstrap exception). The debug driver builds.
Logs: `build/slab-index-tests.log`, `build/slab-index-full-suite.log`,
`build/slab-index-driver-build.log`. No frontend semantics change, so the prior
frozen corpus result remains 1,800 checked, 7,463 unsupported, 131 pending
conversions and zero source errors. Full compatibility, macro expansion,
self-hosting and all whole-compiler uncached-speed, half-LOC, minimum-memory and
generated-program performance gates remain open.


### Retained immutable source buffers for staged constants

Original quote lowering does more than return a syntax pointer: each plain-quote
evaluation introduces a fresh identity through symbols/containers and retains its
lexical definition module. The literal registry is shared, while stamping copies
introduced syntax rather than mutating it. That behavior remains to implement.
The lifetime prerequisite is now available: immutable source files can be shared
into the Code context's store without copying or reparsing their contents.

A File has a nullable FileLease pointer; unshared files allocate no lease. First
sharing creates an owner record with a reference count and its allocator. File
headers in receiving stores share the original path, source bytes, line index,
node array, literal pools and decoded bytes. The source header is updated to the
same lease, and duplicate imports find the existing receiving-store file ID.
Self-sharing returns the original ID without allocation. The last owner frees
all arrays and then the lease; store metadata can close in any order.

This adds one pointer per File header and one small allocation per actually
shared file. It is a zero-copy data-lifetime mechanism, not a claim of zero
metadata overhead or globally minimal compiler RSS. Buffer/lease allocators are
borrowed capabilities and must outlive all participating stores. Sharing and
release are serialized compiler operations; this is not a thread-safe reference
count API. Referenced file buffers remain immutable.

`code/import-source!` validates a source file, shares it into the context's
borrowed Store and admits its existing node region. Receiving-store IDs become
the Code origin IDs, preserving real paths and positions rather than fabricating
locations or using IDs from a dead frontend store. Missing/unparsed files are
rejected before alias publication; a closed context returns Closed. Repeated
import retains one file and one syntax region. Admission makes no node wrappers.

Tests compare all buffer addresses, close source/destination in either order,
chain/deduplicate owners and preserve failed-file diagnostic buffers. Controlled
allocator tests reject lease allocation without partial publication, check the
reference-count boundary and verify that final closure releases every allocation.
A native O0/O2 integration imports a literal from compiler syntax, compiles a Code
reader, frees the full frontend session, grows the receiving store and reads 42.
It then closes the JIT and reads the same Code through the checked host API.

The original bootstrap incorrectly joins a u32 match value with transfers out of
try as mixed 32/64-bit arms. A minimized repro is recorded in coil-bugs under
`try-match-transfer-width`; the import implementation returns the full Result
from its match arms rather than adding dead/dummy expressions. No original
project files were modified. Evidence is in `build/match-transfer-width.coil`
and `.log`.

Validation for this checkpoint: 356 tests across 49 files pass (344 with debug
checks, 12 native ORC tests without instrumentation due to the recorded original
compiler address-check issue). The final strengthened native source-retention
test also passes at O0 and O2. The debug driver builds, and the function-pointer
and native-tail-call AOT fixtures return 42 at both optimization levels. The
frozen corpus remains at 1,800 checked bodies, 7,463 unsupported bodies, 131
pending conversions, zero source errors, and 8,609 canonical keys. Logs are in
`build/shared-source-*.log`. These results establish this lifetime checkpoint;
full compatibility and the performance, memory, and compiler-size gates remain
open.

### Host quote introduction

`code_quote/evaluate!` now implements the host-side plain-quote copy/stamp
operation. Each successful evaluation reserves a fresh nonzero context-local
64-bit introduction identity. Symbols (including synthetic reader prefixes) and
containers get distinct generated descriptors and sparse `code/Identity` entries;
scalar evaluations share cached authored descriptors. Identity metadata tracks
scope, definition module, provenance and transport flags; raw reader nodes remain
unmarked. Definition module bytes are copied into the context arena; re-quoting preserves a nonempty
existing definition module while replacing the introduction scope. Source origins
are preserved. Structural equality deliberately ignores lexical metadata.

Traversal uses an explicit postorder frame stack and one reusable vector of
completed children. Native stack use is independent of syntax depth; symbols
share their immutable spelling bytes with their validated template. Generated
containers own their child arrays. Closing the Code context frees the metadata
map and generated storage. Ordinary syntax has no identity entry and reader and
generated node layouts remain unchanged. This is a lifetime-safe host operation,
not yet guest quote lowering, a JIT quote registry, quasiquote, or hygienic name
resolution. Introduction exhaustion and invalid/closed handles return checked
errors; unsuccessful copies can retain context-owned partial allocations until
context closure, as other generated operations do.

`tests/code_quote.coil` checks fresh scopes, nested identities, definition-module
preservation, scalar sharing, structural equality, invalid and closed handles,
identity exhaustion, and traversal at 100,000 levels of nesting.

Validation: all 358 tests across 50 files pass (346 debug-checked, 12 native
ORC tests with the previously recorded instrumentation exception). The debug
driver builds. Final quote traversal frames use 32 bytes on LP64, with u32 child
counters and an i64 workspace offset; focused debug tests pass after that layout
reduction. Both quote tests also pass under AddressSanitizer. Evidence:
`build/quote-full-suite.log`, `build/quote-tests.log`, `build/quote-asan.log`,
and `build/quote-driver-build.log`. No whole-compiler memory or performance result
is inferred from the frame layout.

### Plain quote in attached native metaprograms

Plain quote expressions now become zero-operand `bodies/QUOTE` nodes of type
Code. Their payload initially identifies the literal syntax node in the owner's
source file. Body checking validates arity and does not typecheck the quoted
contents as expressions. The IR node remains 24 bytes.

Before emitting an instantiated body, `compiler/bind-quotes!` captures each
literal into the attached invocation's Code context. It derives the source file
and lexical module from the original declaration, including for generic instances
and callers in another module. `code_quote/capture!` validates the source node,
retains its immutable file through `code/import-source!`, and registers the mapped
handle with owned module text. Capture failures retain their checked Code error
in `compiler/Quote`. Quote without an attached invocation is explicitly rejected.
AOT quote materialization remains unfinished.

Template IDs belong to one Code context, so separately compiled images can use
the same invocation without collisions. A root-address hash indexes short linked
module chains in the template array; repeated `(root, module)` registration,
including generic instances, returns the existing ID. Module bytes are copied
once per registered template, rather than on every evaluation. Registry entries
and retained source buffers live until context/store closure according to the
existing ownership contracts; JIT closure does not invalidate returned syntax.
Failed compilations can leave retained templates in that context until closure.

An attached ORC session now borrows the invocation pointer in addition to its
native bindings. Attachment publishes that pointer only after atomic symbol
installation succeeds. The invocation and Code context must outlive compiler
capture and native calls. LLVM emits a private quote query carrying the template
ID plus the source site and instantiated body owner. That opcode is absent from
public primitive metadata. The runtime validates template bounds, allocates a
fresh introduction and stamps through the stack-safe host operation. LLVM checks
that the quote result has canonical Code shape, rejects quote in a non-meta
emission, and guards the query result using the existing first-failure protocol.
A failed quote returns before subsequent source calls or helper effects.

Validation: 362 tests pass across 50 files (348 with debug checks, 14 native ORC
tests using the documented original-compiler instrumentation exception). Final
focused native O0/O2 tests additionally cover lexical definition-module capture
through a different caller module and two generic instantiations sharing a
single template. Registry tests include empty containers, repeated deduplication,
source closure, origin remapping and invalid indices; all three host quote tests
pass under AddressSanitizer. The debug driver builds. The frozen corpus remains
1,800 checked / 7,463 unsupported / 131 conversions pending / zero source errors,
with 8,609 canonical keys. Logs: `build/native-quote-full-suite.log`,
`build/native-quotes-final.log`, `build/quote-registry-tests.log`,
`build/quote-registry-asan.log`, `build/native-quote-driver-build.log` and
`build/native-quote-corpus.log`.

This establishes plain-quote execution in an attached JIT. Quasiquote, hygienic
identifier resolution, promotion and expansion compatibility remain unfinished;
none of the overall build-speed, compiler-size, minimum-memory or generated-code
performance gates is inferred from these focused results.

The existing function-pointer and native-tail-call AOT fixtures also return 42
at O0 and O2 (`build/native-quote-aot-runtime.log`). A core-free AOT input
containing plain quote reaches the quote expression, reports an unfinished phase
and creates no executable (`build/native-quote-aot-rejection.log`). The first
rejection probe omitted a required source root and only reached the CLI usage
check; the separate rejection log is the corrected semantic check.

### Identifier comparison and context-preserving replacement

The public primitive catalogue now supports `free-identifier=?` (69),
`bound-identifier=?` (70), and `code-list-like` (74). Semantic argument checking,
LLVM verification/emission and invocation dispatch use the same catalogue.
Identifier comparison validates both operands as symbols. Both operations compare
spelling; bound equality additionally requires equal scopes, treating ordinary
unmarked source syntax as scope zero. Free equality accepts equal scopes or an
equal nonempty definition module. These are the original `cop-hygiene` rules;
this does not yet implement hygiene-aware name resolution or expansion.

`code-list-like` retains the prototype's list/vector shape, optional diagnostic
origin and lexical identity, replacing its children with a fixed window over the
items argument. Child nodes are shared exactly, including their identities.
Immutable generated arrays and builder prefixes remain stable, so later builder
growth changes neither snapshot length nor existing elements. Source children
use the existing shared lazy child-ID index. Neither case copies a child-handle
array; nested views flatten to backing ranges rather than retain view chains.

Generated descriptors remain 24 bytes. Internal kinds 20/21 represent vector
source/array views and normalize to public vector tag 6. Source-view payloads pack
a u32 child file ID and u32 shared-index offset into the existing u64 payload.
The diagnostic origin stays independent, including when it belongs to another
file or is absent. Checked nth and cursor traversal decode the child file from
the payload. This separation is required for cross-file container replacement.
Slice/rest continue producing list views and now copy the parent's sparse lexical
identity; the earlier implementation dropped that metadata after plain quote
introduced it. The project pad records the defect and repair.

Focused tests cover scopes, module fallback, nonsymbol errors, container shape,
cross-file child origins versus container origins, equality against independently
built vectors, nested windows and builder growth. Native LLVM/ORC tests return 42
at O0/O2 after freeing the frontend. An original-compiler macro oracle also
returns 42 for the core free/bound comparison and replacement cases
(`build/identifier-oracle.coil` and `.log`). A comptime value initializer cannot
run original Code operations, so the oracle correctly uses a Code-to-Code macro.
Five host tests pass under AddressSanitizer; the strengthened cross-file cursor
case is checked separately. The debug driver builds. The frozen corpus remains
1,800 checked / 7,463 unsupported / 131 pending conversions / zero source errors,
with 8,609 canonical keys. Logs are `build/identifier-*.log`.

All 365 tests across 50 files pass for this checkpoint: 350 debug-checked and
15 native ORC tests with the documented original-compiler instrumentation
exception. The final strengthened cross-file equality test passes again with
debug checks and AddressSanitizer. Full-suite evidence is in
`build/identifier-full-suite.log`; this validates these operations and does not
establish overall compatibility or the speed, memory and compiler-size gates.

### Explicit identifier construction and conversion

The primitive catalogue now includes `fresh-identifier` (66), `datum->syntax`
(67), and `syntax->datum` (68). Their behavior follows original `cop-hygiene`:
fresh identifiers get a unique module-neutral scope; derivation copies context
from any Code prototype and preserves fresh-binder provenance; stripping requires
a symbol, keeps spelling/source and clears lexical scope/module. The sparse
metadata records authored/fresh/derived/stripped provenance as 1/2/4/5. Provenance
is distinct from diagnostic source origin and does not itself resolve bindings.

Identity records still occupy 24 bytes on LP64. Their module representation is a
pointer plus u32 length, leaving room for separate u8 provenance and flag
fields alongside the u64 scope. `definition-module` reconstructs a byte slice. Quote registration
checks module length before narrowing, and quotation stamps authored provenance.
Quote and explicit fresh identifiers share one checked scope allocator so their
identities cannot collide within a context. Deriving from a fresh identifier
retains fresh provenance; other derivation records explicit introduction.
Stripping records explicit removal even at scope zero.

A name operand accepts canonical Code or a byte slice. Body checking infers the
choice, loads mutable references and rejects incompatible concrete types;
generic parameters defer the choice to instantiation. LLVM validates the bound
operand before emission. The existing seven-argument query ABI remains unchanged:
name operations use the argument word as a pointer and the upper word as byte
length, or -1 to select a checked Code name. Code names must be symbols or string
literals. Cstrings, keywords, numbers and containers are not identifier names.
The runtime rejects malformed lengths/null nonempty text, copies caller-owned
name bytes and preserves context-owned immutable spelling when stripping syntax.

Focused native O0/O2 tests cover generic text/Code callers, mutable names,
prototype scalars and returned names read after frontend/JIT closure. A matched
original macro oracle returns 42 (`build/identifier-create-oracle.coil` and
`.log`). Six host quote/hygiene tests pass with debug checks and AddressSanitizer,
covering provenance, ownership, scope/module rules, checked exhaustion and
closure. Query tests cover invalid Code, malformed transport and empty names;
source tests reject invalid arity/types. The debug driver builds. The frozen
corpus improves from 1,800 to 1,805 checked bodies, reducing unsupported bodies
from 7,463 to 7,458, with 131 pending conversions and zero source errors. The
canonical-key count remains 8,609. Evidence: `build/identifier-create-*.log`.

These primitives supply explicit syntax-context operations; quasiquote,
hygiene-aware binding/promotion and macro expansion remain unfinished. No final
build-speed, compiler-size, minimum-memory or generated-code performance gate
is established by this checkpoint.

Checkpoint validation: all 368 tests across 50 files pass (352 debug-checked,
16 native ORC tests retaining the documented original-compiler instrumentation
exception). The final provenance-constant cleanup also passes all six focused
host tests with debug checks. Full-suite evidence is in
`build/identifier-create-full-suite.log`; focused native, runtime, sanitizer,
driver and oracle evidence is in the corresponding `identifier-create-*.log`
files. These results establish the operations above, not the full rewrite goal.

### Quasiquote conversion boundary and scalar provenance repair

The original `ml-mark-introduced!` marks scalar literals as authored before they
enter the image registry. Returning raw reader scalars, as the earlier rewrite
did, therefore lost information used by `sexp-transported`. Quoted constants now
share one cached shallow authored descriptor per literal, distinct from the raw
reader handle. Spelling bytes and source buffers remain shared. A direct leaf
path avoids traversal vectors for root constants and symbols; a scalar cache hit
allocates no descriptor or temporary vector. The original still consumes a fresh
scope per plain-quote evaluation, including scalar quotes; the rewrite preserves
that behavior without putting the scope on the scalar.

Transport is a flag, not a new provenance. It leaves authored nodes unchanged;
other nodes keep their scope/module/provenance and gain flag bit 0. Derivation,
stripping and quote stamping preserve flags. Identity records remain 24 bytes
with separate u8 provenance/flags and the existing u64 scope, module pointer and
u32 module length. A context-owned wrapper cache keys validated, at-least-four-byte
aligned handles with distinct role tags in the low two bits. These are internal
hash keys, never Code handles. Inputs and reader nodes are not modified.

Outer copies of generated descriptors preserve their exact aliasing behavior,
including live done-builders; reader containers can share immutable child
windows. A subsequent slice/replacement is still a fixed snapshot. Tests exercise
this distinction, idempotent marking, independent authored/transport wrappers,
shared scalar handles across 10,000 evaluations and flag preservation through
context conversion.

`bodies/UNQUOTE` is now a one-operand, Code-valued backend node. Native validation
requires canonical Code output and zero reserved payload. LLVM widens integers
with signedness, widens f32 to f64 and preserves f64 bits, extracts byte slices,
and calls private conversion queries through the existing seven-argument ABI.
Code is returned unchanged; a checked CodeBuilder is frozen through its distinct
builder API. Unquoted strings are copied into context storage. Unsupported
operands are evaluated before the query reports an Unquote fault; the emitted
first-fault guard returns before subsequent work. New scalar values are unlocated
and unmarked until a surrounding template transports them.

The native typed-IR integration test runs at O0/O2 and covers i8/u8/u64, bool,
f32/f64 (including negative zero), byte strings, Code identity, CodeBuilder and
unsupported pointer values. The unsupported operand writes 42 before conversion
fails. Text is read after caller-byte and JIT cleanup. A matched original
quasiquote macro oracle returns 42 for the scalar cases. Seven host tests pass
with debug checks and AddressSanitizer; the final focused transport check also
covers the live-builder repair and the root scalar fast path. The full suite
passes 371 tests across 50 files: 354 debug-checked, 17 native ORC tests using the
existing original-compiler instrumentation exception. The frozen corpus remains
1,805 checked / 7,458 unsupported / 131 pending conversions / zero source errors,
with 8,609 canonical keys. Evidence: `build/quasi-conversion-*.log`,
`build/quasi-provenance-*.log` and `build/quasi-transport-asan.log`.

Source quasiquote planning does not yet produce this IR. The backend test builds
its conversion node directly after checking a fixture's operand. Nested depth,
one scope per template evaluation, source lowering, splice accumulation with
shared long tails and hygienic expansion remain unfinished. This checkpoint
establishes the conversion/transport boundary, not quasiquote language support
or any final compatibility/performance/size/memory gate.

### Quasiquote builders and shared splice representation

`code_quasi` now provides checked private construction operations: new builder,
item push, splice, list finish and vector finish. The private query catalogue does
not expose these as source primitives. Builder handles use storage kind 23 and
are rejected by ordinary Code and CodeBuilder accessors. Finish seals the builder;
subsequent mutation or repeated finish is an InvalidBuilder error. Capacity and
source/type validation occur before publication. Failed short splices restore
the run length; unused context-owned allocations can remain until closure.

The original's threshold of 32 selects the representation. Short splices append
transported child handles to the current run. Long splices close the run and keep
a fixed source/array window; an already joined list is kept directly. A list
finish retains its immutable parts and total in a lazy joined descriptor (kind
22, normalized to public list tag 5). A vector finish eagerly flattens its parts
into a vector array. Empty and short results need no join state. All constructed
roots are unlocated authored containers with scope zero and empty module context,
as original `mh-qq-list`/`mh-qq-vec` produce.

Generated descriptors remain 24 bytes. Join state is 24 bytes and the private
builder state is 40 bytes with inline run/part builder metadata. Count uses the
stored total without forcing layout. First nth/cursor/equality/slice access
materializes the requested join's array. An iterative 16-byte frame stack walks
unforced descendants directly, reusing cached descendants when present; it does
not materialize every intermediate tail. Each emitted child is transported through
the existing idempotent wrapper mechanism. Cache publication follows complete
successful layout. A single backing array is retained per forced join; pointer
validation still incurs the existing logarithmic slab-index lookup cost.

Cursor creation and structural equality now explicitly borrow mutable Context,
since forcing can allocate arrays, wrappers and metadata. Reader-only equality
still uses its existing source fast path. No const-cast or hidden allocator
pointer tied to a movable Context is used. Ordinary cursor records remain 16
bytes, and the source child-file/index encoding is unchanged. Code values and
source buffers retain their existing context/store lifetime contracts.

The LLVM private-call helper now emits the common seven-argument ABI for public
Code operations, quote, unquote and construction. A direct ORC test constructs
long-splice list/vector outputs at O0/O2, checks a bad splice's located fault,
proves a following store does not execute on failure, and reads the successful
result after JIT closure. The first version of this manual fixture put an LLVM
null constant into a block-reference slot and crashed verification; that test
setup was corrected, without changing the production guard implementation.

Four host tests pass under debug checks and AddressSanitizer: empty shapes,
transport/order and sealed states, builder-growth snapshots, lazy cache reuse,
20,000 nested shared joins with descendant caches unforced, source-index growth
and capacity limits. All 377 tests across 51 files pass (359 debug-checked, 18
native ORC tests retaining the documented original-compiler instrumentation
exception). The debug driver builds. Frozen corpus results remain 1,805 checked /
7,458 unsupported / 131 pending conversions / zero source errors / 8,609 canonical
keys. Evidence is in `build/quasi-builder-*.log`.

The original builder macro oracle returns 42 for snapshots, vector shape, a
20,000-step shared-tail chain and zero-scope container context. A second oracle
confirms a source-planning compatibility detail: this original snapshot evaluates
the inner unquote in `(quasiquote (quasiquote ((unquote (+ 1 2)))))`, yielding Code
equal to `'(quasiquote (3))`. Do not impose Scheme-style depth suppression without
matching the original. This is an observed behavior, not a defect report against
an established specification. Repros are `build/quasi-builder-oracle.coil` and
`build/quasi-nesting-oracle.coil`, with their corresponding logs.

At this stage source quasiquote planning and literal/scope callbacks were not yet
connected to this runtime. Actual hygiene-aware promotion/expansion, full compatibility and
the fair cold-build speed, compiler-size, minimum-memory and generated-code-speed
gates remain unproven. Lazy syntax layout is an internal representation choice,
not an incremental-build cache or a measured whole-build speed claim.


### Source quasiquote planning and shared literal scopes

Source quasiquote now produces typed IR for the attached metaprogram JIT. A
checker-only template node normalizes to a hidden lexical LET after source-scope
cleanup. Its first initializer allocates one fresh scope; literal symbols refer
to that initializer through ordinary LOCAL nodes, preserving the existing strict
lexical-dominance validator. Iterative template planning recognizes unquote and
splice operands, including inside nested templates as the original compiler does.
Wrong-arity unquote forms remain ordinary data. No source gensym is required.

The retained 32-byte quote registry entry now packs its module pointer/length and
adds a separate scalar cache. Scoped symbol callbacks produce authored syntax
with the shared scope and definition module. Scalar callbacks reuse a descriptor
per registered template/module, with scope zero and the definition module. Scope
zero and future scope identifiers are rejected. Public Code primitive dispatch
continues to reject the private callbacks.

Container lowering allocates a private builder and appends each completed child
before evaluating the next. Splices therefore snapshot before later mutation.
The existing per-node LLVM value slot holds the unfinished builder and is replaced
by the final Code; strict postorder and LOCAL dominance prevent child access to
that temporary. A top-level splice retains its checked operand structurally but
does not emit its evaluation, matching the original error-before-abort oracle.
Unsupported splice operands evaluate before their checked failure; fault guards
suppress subsequent work.

All 382 tests in 51 files pass: 360 debug-checked and 22 native tests under the
previously documented ORC instrumentation exception. Eight quote host tests also
pass AddressSanitizer. Four source-native tests run at O0/O2, covering generic
unquotes, nesting, shared/fresh scopes, scalar reuse, long-splice snapshots,
failure ordering, and values surviving frontend and JIT closure. The original
source oracle exits 42 and its top-level splice oracle reports the expected
diagnostic without evaluating abort. Logs: `build/quasi-source-*.log` and
`build/quasi-scope-*.log`.

The frozen corpus now has 1,850 checked bodies, 7,413 unsupported bodies, 131
pending conversions, zero source errors and 8,613 canonical keys. This adds 45
checked bodies. The debug driver builds. Hygiene-aware promotion/expansion, AOT
quote materialization, full compatibility and all whole-compiler performance,
size and memory gates remain open.

### Immutable macro-result promotion

`code_promote/snapshot!` establishes an immutable graph for expansion without
changing public `code-list-done` semantics. Done values remain live aliases of
their builders. The promotion pass copies those views and every ancestor whose
child changes, preserving origins, sparse lexical identities and transport flags.
Unchanged immutable nodes and leaf bytes remain shared within the Code context.
This is an ownership boundary inside that context, not a transfer to another
context or permission to release its source store.

The iterative traversal uses 32-byte frames, one shared completed-child vector
and a temporary handle-to-result memo for generated containers. A null memo value
marks an active container; revisiting it reports `Cyclic` with its optional source
origin. Completed entries preserve DAG sharing, so exponentially many paths do
not cause repeated subtree copying. Leaves need no memo entry. Reader trees and
source-only views cannot contain live builders and pass through without child
indexing; those roots require no promotion scratch allocation. Scratch vectors
and the memo are released on success or failure. Context-owned copies follow the
existing arena lifetime.

`code_runtime/finish-code!` checks the invocation's first native fault before
examining the returned handle. Its error distinguishes a native runtime fault
from invalid returned syntax or a cycle. Successful completion calls the same
promotion pass. This explicit API is exercised on source-generated native Code;
it does not yet schedule macro calls or feed promoted Code into hygienic frontend
resolution. Existing generic `finish` remains available for non-Code native calls.

Host regressions exercise source-tree reuse without indexing, vector shape,
transported metadata, immutable sibling reuse, repeated completed subgraphs,
located/unlocated cycles, later builder mutation and a 20,000-level binary DAG.
A native O0/O2 test compiles a quasiquote returning repeated live builder views,
frees its frontend, completes the result, mutates the original builder, rejects
a later cyclic result and reads retained syntax after closing the JIT. Focused
host checks pass debug checks and AddressSanitizer together. Evidence is in
`build/code-promote-*.log`.

The full suite passes 386 tests across 52 files (363 debug-checked and 23 native
under the existing documented ORC instrumentation exception). The final debug
driver builds. Focused final host validation uses `--debug-runtime`, combining
debug checks and AddressSanitizer. The typed source-body checker is unchanged in
this step; the previous frozen-corpus result remains the last corpus measurement.

### Generated syntax reaches frontend compilation

A native metaprogram can now produce a standalone frontend document that compiles
and runs through LLVM with lexical context intact. The O0/O2 regression executes
a source quasiquote that creates `run`, passes the caller's `x` into its parameter
and body, and introduces a separate `let [x 7]`. The emitted reference still binds
the caller-supplied parameter. Its helper call resolves to the private definition
module. After projection, the producer JIT, Code context and source store close;
the generated function then compiles, survives its own frontend cleanup and
returns 42. Constructed datum in the same binder/reference positions is rejected;
explicit `syntax->datum` opts into ordinary scope-zero binding and succeeds.

`syntax_context` is a lazily allocated per-tree table. Ordinary parsed trees own
only a null pointer; their 20-byte syntax nodes and 20-byte local binding records
are unchanged. Sparse 16-byte identities retain scope, interned definition-module
text, provenance, transport flags and datum identity. Module text belongs to the
tree and is interned once per distinct spelling, independent of loader module
IDs. Immutable source leases retain and release this table with the tree; an
allocation-audited test closes the original store before its sharing store and
verifies every allocation is released.

Local lookup, parameter duplicate checks, labels and body call/primitive lookup
now use reference sites. Local keys include lexical scope and definition module;
collision chains still compare the complete identity and spelling. Scope-zero
source/stripped names use ordinary source binding. Unscoped constructed datum is
not a lexical binder/reference, even if one Code object appears at both positions.
Positive-scope global references resolve in their definition module; fresh names
without one and references to an unknown definition module do not fall back to
caller globals. This is not yet general hygiene-aware nominal/generic type-name
resolution or a complete expansion scheduler.

Code metadata lookup now consults immutable frontend context as well as context
owned overrides. Admission reserves existing scope numbers before minting a new
one. A datum bit uses existing padding, keeping the runtime identity at 24 bytes
and retaining all 64 positive scope bits. This repairs a rewrite compatibility
gap: the original distinguishes negative datum scope from ordinary zero scope,
and `datum->syntax` can preserve that datum identity while changing provenance.
Stripping clears it. The original oracle at `build/syntax-context-oracle.coil`
exits 42 for these comparisons and lexical non-capture. No original-project bug
is asserted.

`code_syntax/materialize!` constructs the frontend tree directly. Numeric bits,
decoded string bytes and lexical identities are copied without a reader round
trip; accompanying diagnostic spelling is owned by the resulting document.
`sources/adopt-tree!` transfers both buffers on success and failure. The iterative
projection uses 32-byte frames and active-container cycle detection. It unfolds
DAGs into occurrence nodes because sibling links and binder positions belong to
each occurrence. An explicit node limit bounds that unfolding. Source cursors
avoid child indexes, and projection does not create intermediate Code nodes.
Host tests cover exact payloads, independent ownership, empty source roots,
cycle/limit failures and 20,000 levels under debug checks plus AddressSanitizer.

This API creates a new document whose diagnostic spans refer to its generated
spelling. Inline macro expansion still needs call-site/original-template source
mapping, automatic scheduling, generated declaration insertion and the remaining
hygienic type resolution. Scope import currently reserves numeric IDs; merging
syntax from independent Code identity namespaces still requires an explicit
namespace/remapping contract. These are remaining compatibility work, not
properties established by the standalone generated-function regression.

All 395 tests across 53 files pass (369 debug-checked and 26 native under the
recorded ORC instrumentation exception). Final Code regressions also pass after
the scope-zero inheritance correction. The frozen corpus remains 1,850 checked /
7,413 unsupported / 131 pending conversions / zero source errors / 8,613 canonical
keys. Logs are `build/syntax-context-*.log` and `build/code-syntax-*.log`. Final
whole-compiler speed, size, memory, self-build and generated-program-speed gates
remain unproven.

### Fixed expression macros in the build pipeline

The build driver now calls `macro_expand/session!` before ordinary object
compilation. Direct fixed Code-to-Code signatures identify expression macros.
A macro receives raw Code arguments before any traversal of its arguments, so
an ignored nested macro does not execute. Its successful result passes through
immutable result completion and re-enters expansion. Expansion has an explicit
invocation budget; arity, native Code faults, invalid results and recursive
expansion stop the pass before later work.

`macro_engine` owns one staged image per invoked declaration for the lifetime of
one cold compilation. Source, signatures, model, target and invocation remain
borrowed until image closure. There is no persistent program/artifact cache in
the rewrite. `compiler/jit-macro!` stages only the selected macro's reachable
function graph, lazily retaining generic helper templates. Ordinary selected
function JIT behavior is unchanged. Ordinary program builds still check unused
ordinary definitions, and syntax-bearing definitions are checked but omitted
from native program emission.

`llvm_macro` emits a uniform C adapter `(Code* argv) -> Code` which loads the
fixed arguments and calls the precisely typed source function with its LLVM
calling convention. Zero and five argument cases and a generic native helper
are covered at O0/O2. Existing functions, globals, aliases and ifuncs cannot take
the reserved adapter symbol. The host never selects a guessed function type or
imposes a small fixed arity ceiling.

The expression walker is iterative. Binding positions stay literal; let names
enter scope after their initializer, and match-arm names have arm-local lifetime.
Wildcard arms have no binder vector. Local lookup compares scope, definition
module and spelling, while datum identifiers do not establish lexical identity.
Only candidate macro names require local-shadow searching. Head inspection and
child traversal use cursors without source child indexing. A 20,000-level source
regression with an unused macro retains the original tree buffer and performs no
projection. Canonical `defn*` and `let*` share the same declaration/checking path.

Changed functions rebuild immutable Code ancestors. A changed file projects to a
new owned tree; unchanged files use immutable source leases. Staging images close
before source replacement. Module IDs, catalog/name IDs and loaded-file IDs stay
stable. Form roots and import clauses are remapped, then declarations and import
bindings are rebuilt. This avoids copying every source file after each macro
invocation and avoids retaining producer-owned bytes in the resulting program.
Rewritten diagnostics explicitly identify a virtual `<expanded>/...` document.
They do not yet provide original call/template spans or a complete expansion
backtrace.

Implicit unit labels use a separate module-context map, including the valid zero
entry namespace. Ambiguous labels are not allowed to select a quote definition
context. Declared-module and anonymous-prefix loading remain unchanged. The
original compiler oracles establish implicit-unit references and an important
namespace distinction: fresh identifiers cannot resolve ordinary functions, but
primitive parser aliases still resolve by spelling. Primitive fallback is mask
restricted; it cannot capture function globals. No original defect is asserted.

The CLI fixture `tests/fixtures/macros` imports an increment macro, nests another
macro and avoids capturing the caller's variable. Its executables return 42 at
rewrite O0/O2 and original LLVM O2/meta-O2. Native tests additionally cover raw
ignored arguments, match/wildcard behavior, arity failures, recursion budgets,
first-failure ordering before an aborting later macro, implicit units and canonical
core forms. Evidence is in `build/macro-*.log`.

This completes a fixed expression-macro path, not full metaprogramming. Remaining
work includes top-level/generated declarations and imports, variadic/generic
macro selection, complete compile-time dependency closure, all grammar/type
positions, general hygienic nominal/generic type lookup, canonical implicit-unit
identity for conflicting basenames, source maps and complete expansion traces.
Signature/model rebuilding for each staged root and duplicate reachable helper
images also remain compiler-time/peak-memory costs to address. All final cold-build,
size, memory, self-build and generated-program-speed requirements remain unproven.

A minimal-profile benchmark experiment is not accepted as performance evidence.
The original custom prelude needed calling-convention and metashim primitive
support; the attempted stripped profile failed before a comparable full build.
Comparing the rewrite's core-free input with an original auto-prelude build would
not establish equivalent work. The failed alignment probes remain in
`build/macro-cold-fixture` and `build/macro-cold-original*.log`; no speed ratio is
claimed from them.

Final validation for this change: **404 tests across 54 files pass**. The final
native macro suite contributes nine tests. Both release and debug-checked drivers
build successfully; the CLI fixture returns 42 at rewrite O0/O2 and original LLVM
O2/meta-O2. The refreshed frozen corpus recognizes 9,418 defined functions and
537 foreign declarations, with 8,613 canonical keys: **1,860 checked / 7,427
unsupported / 131 pending conversions / zero source errors**. Recognizing `defn*`
adds 24 definitions to the previous corpus denominator, of which ten check and
fourteen remain unsupported. Corpus exit status 2 correctly indicates incomplete
coverage. Logs: `build/macro-full-suite-accepted.log`,
`build/macro-driver-accepted-debug.log`, `build/macro-cli-accepted-*.log`, and
`build/macro-corpus-accepted.log`. These results do not establish the final gates.

### Borrowing expansion metadata while compiling macro images

Macro image compilation now borrows expansion's canonical type table and source
signature table. `compile-context!` owns only invocation-local field/layout,
specialization, body and LLVM state; `compile!` remains the standalone owning
wrapper. The engine uses `jit-macro-context!`, which retains target/image/root
validation and the deferred-source-form guard. Closing or failing an image never
frees the borrowed tables. Interning appends type IDs, so existing signatures
remain valid as later roots add canonical types. This removes signature collection
and a second canonical type arena for each staged root within a cold build. It
introduces no reuse across builds. Layout/field/parameter metadata and reachable
helper machine code are still rebuilt for separate images, and the post-expansion
ordinary compilation still rebuilds its frontend metadata.

The native regression stages an invalid root, checks that its image was not
retained, then stages and repeatedly invokes a valid root with the same metadata
at O0/O2. Borrowed signature/type identities remain usable after image closure.
All ten native macro tests and forty debug-checked compiler tests pass; the built
CLI macro fixture returns 42 at O0/O2. No whole-build time or peak-RSS improvement
is claimed without measurement. Full compile-time dependency/phase closure remains
open; sharing metadata alone does not classify helpers as compile-time-only.

The final full suite passes **405 tests across 54 files**, with the existing
native ORC instrumentation exception. A matched within-rewrite experiment used
baseline commit `93cbc08` and the changed compiler, each built at O2 by original
Coil `008ab97a49ca`, on macOS 26.5.2 arm64. `tests/bench_macro_metadata.py` generates
identical core-free inputs, alternates seven pairs of fresh process/output builds
at target O2, verifies every program exits 42, and retains source/binary SHA-256,
commands and per-sample wall/CPU/wait4 peak RSS. There is no cross-build artifact
cache; OS page caches are not flushed.

For 32 macros / 256 ordinary helpers, median wall time was 0.115873s before and
0.110963s after; the short duration does not support a useful speed conclusion.
For 512 macros / 1,024 helpers, medians were **1.136697s → 0.977340s wall** and
**1.163247s → 1.004020s CPU**, approximately 14% lower. Median peak RSS stayed
essentially unchanged: **523,288,576 → 523,141,120 bytes**. The separate per-root
native images remain a major memory investigation target; the experiment does
not isolate their allocation cost. Both complete sample sets are retained in
`build/macro-metadata-measurement/results.json` and
`build/macro-metadata-large-measurement/results.json`. This synthetic comparison
measures one change inside the rewrite and proves none of the original-compiler
acceptance gates.

### Shared native engine with isolated macro symbol namespaces

Macro staging now opens one LLJIT owner lazily per cold compilation. Each image
borrows that engine and owns a separate JITDylib namespace. Module addition,
absolute host binding and symbol lookup target that namespace, preserving the
previous isolation of `rewrite.entry`, `rewrite.macro`, generated helper names
and foreign declarations. Each namespace has its own process search generator
and runtime attachment. Reachable helper machine code is still duplicated between
images; this change shares LLJIT's target/compiler machinery, not compiled bodies.

`llvm_jit/Session` records owner versus borrowed namespace lifetime. Closing a
child clears its resources without disposing the parent; the engine closes all
images before closing its LLJIT owner. Failed images clear independently and are
not published in the image map. Namespace names use a monotonically increasing
identity, including failed attempts. Cleared JITDylib metadata stays owned by LLVM
until the parent closes. A child must never outlive its parent.

The LLJIT C lookup function searches only the main JITDylib. Borrowed sessions
therefore use `LLVMOrcExecutionSessionLookup` with a one-namespace search order.
`llvm_jit_lookup` supplies the exact C ABI lookup/result layouts and an Event-backed
completion context. Completion can happen inline or asynchronously: generation
checking prevents lost notifications, publication is synchronized, and callback
storage survives until completion. ORC consumes interned query names and errors
are consumed once. Event initialization failure returns a compiler diagnostic;
synchronization failure after scheduling terminates rather than returning stack
storage still reachable by a callback. Owning sessions retain the existing
synchronous main-namespace lookup path.

Native regressions cover identical exported names with distinct results, host
process extern resolution, image closure without closing its owner, failed
materialization without poisoning another image, and invoking an earlier
five-argument macro after staging a zero-argument macro in the same engine.

Final validation: **406 tests / 54 files pass** (369 debug-checked tests and 37
native tests under the existing bootstrap ORC call-pointer exception). The three
native JIT tests and ten macro tests also pass under AddressSanitizer. The O2
compiler driver builds; its imported/nested macro fixture executables return 42
at target O0/O2. The 512-macro stress executable returns 42. Logs are
`build/macro-shared-engine-suite.log`, `build/jit-shared-namespaces-asan.log`,
`build/macro-shared-engine-asan.log`, and `build/macro-shared-engine-*.log`.

Matched within-rewrite measurements compare the O2 compiler from `15c80ab`
(verified by its previously retained binary SHA-256) with this O2 compiler. Both
use original Coil `008ab97a49ca` as bootstrap on macOS arm64. Sampling starts after
validation processes terminate. The existing harness alternates seven pairs of
fresh processes/outputs at target O2, retains hashes and every sample, and checks
every executable exits 42. The generated source is identical for both binaries;
there is no cross-build artifact cache.

| Fixture | Median wall before → after | Median CPU before → after | Median peak RSS before → after |
| --- | --- | --- | --- |
| 32 macros / 256 helpers | 0.112873s → 0.096617s | 0.139552s → 0.123393s | 69,992,448 → 43,941,888 bytes |
| 512 macros / 1,024 helpers | 0.973071s → 0.710727s | 0.992951s → 0.736675s | 523,239,424 → 88,457,216 bytes |

The large fixture's median peak RSS is approximately **83% lower**, wall time
**27% lower**, and CPU **26% lower**. Small-fixture wall samples overlap, so the
larger case is stronger timing evidence. Retained records:
`build/macro-shared-engine-small-measurement/results.json` and
`build/macro-shared-engine-large-measurement/results.json`. These are synthetic
regression measurements inside the rewrite, not the required original-compiler
10×/half-LOC/generated-speed gates. Minimum memory remains unproven; per-image
helper code, layout/field/parameter rebuilding, cleared namespace metadata and
post-expansion frontend rebuilding remain costs.

### Hygienic type names and generic parameter scopes

A reproduced wrong-code case is now corrected: `defs` defines a private one-byte
`Secret`, a caller defines an eight-byte `Secret`, and a Code macro returns
`(sizeof Secret)`. Original Coil returns 1; the rewrite previously returned 8.
The new CLI returns 1 at O0/O2. The reader now retains definition-module context
when constructing written named-type keys, including application heads, named
constants, trait names and written conventions. Missing or unknown introduction
contexts cannot select caller types by spelling. Builtin type syntax keeps its
existing parser rules.

`type_reader/Context` borrows an optional immutable module graph and a lexical
scope table. These references live only during the synchronous signature, field
or body read. The graph is not copied or allocated. `borrow-graph` introduces an
explicit reference-valued argument for the bootstrap compiler. No borrowed graph
or binder table survives in canonical type IDs. Generic binding reuses
`local_scopes` hash buckets, collision chains and full identity checks; parameter
IDs remain declaration/position keys. Reset retains allocated scope capacity.
Generic binding no longer interns spellings solely to index parameter scopes.
Signatures, nominal fields, constant-parameter kind annotations and body type
annotations all use the same representation.

Original oracles establish a type-grammar distinction: authored names use their
introduction module; fresh unbound names fail; datum names use the caller's
ordinary nominal and generic namespaces. `compatible-type?` normalizes datum
identities to source scope zero, while ordinary value-binding compatibility
continues rejecting datum capture. Hashing puts datum and source-zero identifiers
in the same bucket; full comparison determines whether that namespace permits a
match. Unquoted caller type variables retain their source identity. Introduced
generic binders with identical spelling but distinct scopes remain distinct,
including in nominal field layout.

New regressions cover private type lookup despite caller nominal/generic
shadowing, generic nominal applications, fresh rejection, authored generic
non-capture, caller unquote, datum generic lookup, same-spelled introduced generic
parameters and a record whose two type arguments must produce a 16-byte layout
rather than collapse to 2 bytes. The introduced declaration tests attach the same
sparse identity metadata produced by Code materialization; they do not establish
top-level macro expansion. Twelve native macro/layout tests pass with
AddressSanitizer, and eight debug-checked signature tests pass. Full final suite,
refreshed frozen corpus and cold-build cost verification are recorded separately.

Original oracle logs are `build/type-hygiene-*-original.log`; final CLI logs are
`build/type-hygiene-cli-*.log`. Rewrite at O0/O2 agrees with original LLVM O2/meta-O2 for the tested
private/application/generic cases; both reject the tested fresh/unbound references.
The existing generic missing-type diagnostic still falls back to `body checking
failed`; original call/template source mapping and richer annotation errors remain
open. Full compatibility and all original compiler acceptance gates remain open.

Final validation for type hygiene: **409 tests / 54 files pass** (370 debug checked,
39 native under the existing bootstrap ORC instrumentation exception). All twelve
macro/layout tests also pass under AddressSanitizer. The final O2 driver builds.
The refreshed frozen corpus retains **1,860 checked / 7,427 unsupported / 131
pending conversions / zero source errors / 8,613 canonical keys**, with 9,418
defined functions and 537 foreign declarations. Corpus exit 2 denotes incomplete
coverage. Logs: `build/type-hygiene-suite-accepted.log`,
`build/type-hygiene-macros-asan.log`, `build/type-hygiene-driver-accepted.log`, and
`build/type-hygiene-corpus-accepted.log`.

A matched within-rewrite cost check uses baseline `e63f1e1` (verified retained
binary SHA-256), both compiler binaries at O2, target O2, 512 macros / 1,024 helpers,
seven alternating fresh-process/output pairs after validation terminates. Every
program exits 42. Median wall is **0.676030s before / 0.682876s after** (~1% higher),
CPU **0.697800s / 0.704992s**, and peak RSS **88,391,680 / 88,260,608 bytes**.
Wall samples overlap; no speed improvement is claimed from this correctness
change. Commands, hashes and all samples are retained in
`build/type-hygiene-cost-measurement/results.json`. Generic-reference interning
before successful scope lookup and eager per-body scope sentinels remain possible
cost reductions to measure. Full compiler speed, size, memory, compatibility,
self-build and generated-program-speed requirements remain unproven.

### Variadic Code expression macro entry

Monomorphic Code-to-Code macros may now use the source variadic marker. The last
declared Code parameter receives one unlocated list of trailing raw forms; the
preceding parameters form the fixed prefix. The minimum arity is checked before
packing or opening an image. Packing validates children, preserves their handles
and identity metadata, and publishes a flat immutable list with no source origin.
It does not introduce a builder or expand/evaluate the trailing forms. A reusable
physical argv buffer belongs to the current engine and is freed at its closure.

This source feature uses the existing fixed LLVM argv adapter. Native instances
clear the macro-variadic bit only for a validated monomorphic Code signature, so
LLVM sees exactly the declared number of Code pointer parameters, including the
packed remainder. Source signatures keep their variadic metadata. This lowering does not enable
C varargs or generic packs. Macro classification checks table/type
bounds before examining parameter types. The generic instance registry does not
publish other unsupported variadic shapes.

Source call/address selection cannot bypass expansion by supplying an empty type
vector and selecting this packed entry as an ordinary native call. This does not
implement general macro expansion inside metaprogram bodies. The original accepts
`take` as a variadic identity macro and expands `(take x)` in `outer` to the source
expression `x`; rewrite still cannot prepare that body. The valid original repro
returns 42 and is retained in `build/variadic-macro-probe/helper-positive.coil`.
Source preparation must distinguish macro syntax expansion from metaprogram value
contexts, including quotation/unquotation, and preserve dependencies, scopes,
source ownership and error order. Blind runtime packing of unexpanded source
macro calls would implement the wrong phase semantics.

New native tests cover empty and nonempty remainder, minimum arity before image
creation, invalid rest handles before JIT opening, unlocated list origin, reuse
of the same native image across argument counts, 10,000 trailing arguments, raw
ignored aborting forms, imported splices and lexical caller non-capture. A compiler
regression protects source/native entry selection. The committed project fixture
`tests/fixtures/variadic_macros` returns 42 with rewrite O0/O2 and original LLVM
O2/meta-O2. Too-few arguments produce a located `expected at least 1, got 0` error.

Final validation: **412 tests / 54 files pass** (371 debug checked, 41 native under
the existing bootstrap ORC instrumentation exception). All fourteen native macro
tests also pass AddressSanitizer. The refreshed frozen corpus checks **1,881
bodies / 7,406 unsupported / 131 pending conversions / zero source errors**:
21 formerly unsupported bodies now check. Signature totals remain 9,418 defined
functions and 537 foreign declarations, with 8,613 canonical keys. Corpus exit 2
still denotes incomplete coverage. Logs: `build/variadic-macro-suite.log`,
`build/variadic-macro-asan.log`, `build/variadic-macro-corpus.log`,
`build/variadic-macro-fixture-*.log`, and `build/variadic-macro-short.log`.

A fixed-macro regression cost check against rewrite `a4b1a19` uses both O2 compiler
binaries, target O2, 512 fixed macros / 1,024 helpers and seven alternating fresh
process/output pairs. Median wall is **0.722124s → 0.724522s**, CPU
**0.743299s → 0.749536s**, and peak RSS **88,424,448 → 88,539,136 bytes**. No speed
improvement is claimed; this checks existing fixed-macro workload cost and does
not measure a previously unsupported variadic workload. Hashes, commands and all
samples are in `build/variadic-macro-cost-measurement/results.json`. It proves none
of the original-compiler speed, LOC, memory, compatibility or runtime gates.

The source/native audit also confirmed a separate pre-existing acceptance bug:
ordinary nongeneric `fnptr-of NAME []` is accepted by both rewrite `a4b1a19` and
this change, while original Coil rejects it. The variadic-entry guards address
only the macro-variadic path. The general issue is recorded in the project pad as
`nongeneric-address-type-argument-bug`, with original/before/after logs.

Core arithmetic/bitwise calls with more than two operands are planned as a left
chain of ordinary binary method calls only after resolution identifies a method
in `coil.core`. Unary core minus routes to `neg`. Operator prefixes retain their
final source operand in the checking frame (44 bytes); that source boundary
survives callee inference and argument retries. One forward source walk builds
the initial work frames and opens nested argument transactions outside-in.
Published IR uses the existing binary call representation and contains no fold
nodes or duplicated syntax trees.

A lexically bound function pointer is called through the existing indirect-call
path. The callee is checked before its arguments, and a borrowed pointer payload
is read once before validating its native convention and signature. Lexical
non-callable bindings continue to shadow globals; argument counts and types use
the same checks as explicit `call-ptr`.

## Native LLVM partitioning

`bootstrap-build ... --llvm-jobs N` accepts 1 through 16 backend workers. One worker retains
the serial in-process LLVM pipeline. With more workers, the frontend emits verified
pre-optimization bitcode, closes its target machine and source session, then runs
`rewrite.llvm_partition` in a private same-filesystem artifact directory. Public IR
and bitcode outputs remain pre-optimization artifacts regardless of worker count.
The default is still one worker while generated-program performance is evaluated.

The partition backend uses official LLVM tools: `llvm-extract`, `opt` with
`thinlto-pre-link<O2>` and module summaries, and `llvm-lto2` with optimization and
code generation explicitly O2. No cache directories are enabled. Definitions are
balanced by instruction count. Union-by-size groups preserve direct musttail
caller/callee boundaries. Unnamed globals receive stable LLVM names; original
private/internal definitions become hidden symbols. Explicit per-file prevailing,
local and externally-visible resolutions preserve original public exports. Large
resolution lists use quoted response files. The compiler links LLVM and libLTO.

Before any linkage/name changes, the backend checks eligibility. Non-O2 modules,
aliases, ifuncs, COMDAT, nonordinary linkage, module assembly, block-address
constants, unnamed functions and comma-containing resolution names/paths take the
serial LLVM path at the requested level. An iterative constant-operand walk detects
block addresses in global initializers and instructions, including nested values.
These fallbacks preserve supported program behavior while partition support grows.
Indirect/external musttail calls keep their original IR; native ABI validation is
still bounded by the compiler's existing implementation.

Actual numbered object files are enumerated rather than assuming one per worker
or a fixed LLVM numbering scheme. A relocatable link combines them into a native
object. Executable output uses the normal subsequent application link. Child
spawn/wait failures stop the phase and kill/wait remaining children. Existing output
is replaced only after all requested backend and link steps succeed. Flat staging
files are removed on normal success/error paths. External termination can still
leave staging directories, as with the earlier serial publisher.

`experiments/llvm_partition_probe.coil` now delegates to this backend; it retains a
standalone runner for native LLVM IR/bitcode investigations. The original verified
backend-only trial took 4.38s, and its generated compiler reproduced the serial
self-hosting object. The first complete experimental pipeline measured 2.55x on
compiler source. These historical diagnostics do not establish general runtime
performance, memory minimality or the 10x cold-build requirement. Current integrated
validation is indexed in the project pad under `integrated-llvm-partitioning`.

## Verified LLVM serialization

`bootstrap-build ... --emit-ir` and `--emit-bitcode` publish pre-optimization LLVM artifacts
instead of native objects. Output selection belongs to the compiler request, not
the target machine. All modes share source loading, macro expansion, declaration
validation, constant evaluation, specialization and native IR lowering. LLVM
verifies the module before serialization. Text is copied into an LLVM-owned buffer;
bitcode uses LLVM's owned memory buffer API. Either buffer remains valid after the
module, context and frontend scratch are released. Publication uses the existing
atomic file path without invoking a native linker. Conflicting explicit output
modes fail before compilation. Existing object/JIT API wrappers retain object mode.

The compiler's bootstrap-built and self-built generations emitted byte-identical
bitcode for the same complete compiler source. LLVM accepted the emitted IR and
bitcode; decoded bitcode matches text IR after ignoring module-name and predecessor
comments. The serializer lifetime regression disposes the module/context before
reading either buffer. Commands and results: `build/output-modes-validation.json`.

A subsequent fresh-process diagnostic included public bitcode emission, partition
extraction/preparation, O2 ThinLTO code generation and a relocatable native link.
Three alternating serial trials on identical compiler source measured median
15.363 seconds for the pinned original's O2 object output and 6.033 seconds for
the complete partitioned path (2.55x). Cache and compile-time units were disabled.
The resulting executable rebuilt the source to the same object as the serial
rewrite. This is one workload with different O2 pipelines; aggregate memory and
general generated-program performance remain unmeasured. This trial predated the integrated `--llvm-jobs` option. Evidence: `build/full-partition-measurement.json`.


Integrated `--llvm-jobs 4` cold self-source diagnostic on the final source with
stable object ordering (three paired fresh-process trials, cache/CT units disabled):
median 6.084s versus the pinned original's 15.191s, or 2.50x. Separately sampled
simultaneous process-tree RSS sums peaked at 711MiB (four workers), 539MiB (serial
rewrite), and 8219MiB (original). Sampling may miss brief peaks and counts shared
resident pages in multiple processes; these figures do not prove unique physical
memory usage or minimality. The integrated four-way compiler emitted bitcode
identical to its original-built generation. Evidence:
`build/integrated-partition-measurement.json` and `build/partition-cli-validation.json`.
General compatibility/runtime performance, full size scope and the 10x goal remain
open. The preceding 2.59x result before stable ordering is retained separately in
`build/integrated-partition-measurement-before-ordering.json`.

## Equivalent foreign redeclarations

Repeated extern declarations retain their source identities and share normal
name resolution. Every written or generated declaration still loads its own
signature. Before publishing a foreign signature, the checker compares it with
already resolved same-module, same-name extern declarations: parameter/result type
keys, native convention identity (including implicit/explicit C), varargs and the
resolved linker name must agree. Other duplicate declaration kinds remain errors.
A conflict follows the existing signature transaction rollback, removing partial
parameter/linker writes. Unused conflicting declarations are checked as well.
Staging additions use this same path, so generated equivalent externs work and
conflicting additions cannot publish partial signature state.

Validation includes 90 exact-source native oracle rows against the pinned original
(15 cases, O0/O2, original/serial rewrite/four-worker rewrite), 183 focused tests,
and self-generation bitcode equality. Diagnostic cold self-source pre/post medians
were 5.993s/5.926s; this verifies no observed regression on that workload, not the
10x requirement. Evidence: `build/extern-redeclaration-oracle/results.json` and
`build/extern-self-validation.json`.

## Benchmark profile validation

The original manifest owns language-profile selection and overrides inherited
`COIL_PRELUDE`. That variable denotes a namespace, not a prelude file path.
Earlier standalone comparisons that set it to an empty file path while leaving a
plain package manifest actually used full original core and core-free rewrite.
Their small-program speed/memory ratios and generated-runtime ratios are withdrawn
as matched-profile evidence. Full-profile self-source trials are separate.

Both benchmark drivers now require matching installed reference stdlib/prelude
paths and explicitly supply them to the rewrite with `coil.core`. Fixture manifests
select `[language] stdlib="full"`. A shared preflight builds and executes an ambient
`when`/`load` program through both compilers before any timing; it must return 42.
The alleged implicit when/load compatibility gap is withdrawn: both pass with the
actual full profile. Empty original core experiments lacked required binding and
metashim dependencies and do not justify extra compiler fallbacks.

Corrected full-profile cold diagnostic: five alternating pairs for each of four
small sources, target/meta O2, fresh processes and outputs, cache/CT units disabled.
Rewrite medians are 0.665–0.670s for scalar/helpers/generic and 0.804s for 64 macros;
original medians are 0.331–0.344s. This reveals a startup cost rather than a speedup.
Evidence: `build/cold-matched-full/results.json`.

Corrected generated runtime diagnostic: identical scalar, four-word aggregate
return and tagged-sum recurrences, runtime seeds/bounds, checksum validation, warmups
and nine rotating rounds. Original/serial/partitioned medians in milliseconds:
scalar 662.733/664.149/678.502; aggregate 546.947/520.068/518.194; sum
789.574/775.765/776.833. Partitioned scalar is about 2.4% slower in this trial.
Disassembly shows the same recurrence loop instructions at a different address and
a retained out-of-line helper; this is not proof of the slowdown's cause. General
runtime parity remains unproven. Evidence: `build/generated-runtime-matched-full/`.

An instrumented source copy attributes roughly 0.57s of a small full-profile build
to expansion, with 30 native staging compilations before final compilation. The
final semantic/lowering/LLVM stage takes about 43ms. Instrumentation is diagnostic,
not a performance score. The public compiler source is unchanged by profiling.
See `benchmark-profile-audit` in the project pad for commands, raw stamps and the
next optimization target.

## Expansion detail and prepared parameter storage

Finer instrumentation separates the small full-profile expansion: about 316ms in
JIT lookups/materialization, 88ms in preparation outside nested compilation, 77ms
LLVM IR optimization, 38ms IR lowering, 39ms invocation setup, 19ms macro bodies
and 58ms elsewhere. Of 147 symbol lookups, 30 materializing lookups account for
313ms; the other 117 total 3ms. Instrumentation adds overhead, so these are
attribution figures. Emitting object buffers with the existing target machine
instead of handing IR to ORC did not improve five paired trials and was reverted.

Prepared body projection reparses the signature to preserve header validation and
fresh source/name metadata. It now validates the complete header first, copies the
new parameter descriptors into the existing range, and releases the temporary
suffix. Parsing and validation failures release that suffix without partially
replacing existing parameter descriptors. Signature starts stay stable across
body rewrites; storage grows with live declarations rather than projection count.

A negative-control test fails on the preceding implementation. Repeated generic
and monomorphic projections, partial parse failure and a later-parameter mismatch
pass the bounded-storage tests; the 99 macro tests also pass. The full-profile
probe uses 1976 stored/live parameter descriptors instead of 2066 stored/1976 live,
with identical native object output. Cold pre/post medians are 615.629/615.711ms:
no measurable speed change is claimed. Single RSS samples are not a memory gate.
Self-generation and three generated-runtime fixtures retain byte-identical bitcode.
The large native materialization and preparation costs remain optimization targets.


## Shared metaprogram failure boundary

Metaprogram guards keep their shared zero-on-failure return block through LLVM
CFG simplification using `llvm.sideeffect` on the failure path. This intrinsic
has no machine instructions; it prevents the shared boundary from becoming
hundreds of separate inputs to a common return PHI. Every status check and its
ordering remains present. Zero-on-failure results also remain observable through
selected JIT entries and native callbacks; an unspecified-return prototype was
rejected because it changes that ABI. Production still uses the requested O2
pipeline, with no persistent cache or skipped body expansion.

For the matched full-profile scalar staging diagnostic, total return-PHI inputs
fell from 3470 to 514; the largest PHI fell from 204 inputs to 12. Five paired
fresh-process object trials measured 628.941ms before / 500.412ms after, with
identical output objects. This is a pre/post diagnostic, not the 10x acceptance
comparison. The 27 Code primitive, 99 macro and 67 JIT tests pass. Bootstrap-built
and self-built generations emit identical compiler bitcode. Three generated
runtime fixture bitcodes remain identical before/after; general runtime parity
and the full compatibility suite remain unproven.

The corrected matched-full comparison against the pinned original uses five
alternating pairs per fixture, O2 for both target and metaprogram code, disabled
metadata/CT caches, fresh processes/outputs, and a full-profile execution guard.
All 40 fixture executions return 42. Original / self-built rewrite medians (ms):
scalar 343.962 / 561.194; 64 helpers 355.301 / 564.201; generic 347.785 / 562.842;
64 macros 329.577 / 673.811. The rewrite remains slower on these small workloads.
The 10x cold-build, full compatibility, minimum memory, half-LOC and general
runtime-speed requirements remain open. Evidence is indexed in the project pad
under `staging-failure-boundary`; archive `build/staging-failure-boundary/`.


## Trait tables shared within one staging generation

Staging metadata now owns at most one complete immutable trait context. Native
images borrow it only while the declaration generation and signature, constant
and annotation table identities match. Refresh releases it before any fallible
rebuild; disposal also releases it. Incomplete routing contexts and failures are
not retained, so pending declarations and errors keep their existing retries.
Ownership legality and declaration policy checks still run for every image.
No semantic table survives a cold compiler process.

The full-profile scalar trace found 19 of 30 images after the final metadata
refresh. Sharing these tables reduced a five-pair object diagnostic from
501.155ms to 488.740ms. A separate nine-pair repetition measured
503.824ms /492.035ms (~2.3% less time); all 18 objects were identical and the
candidate was faster in every pair. Median process RSS was 71,499,776 /71,647,232
bytes: essentially unchanged, with no minimum-memory claim. Both use the same
original-built O2 compiler generation, fresh processes/outputs, disabled metadata
and CT caches, and no concurrent compiler jobs during measurements.

The 99 macro and 67 JIT tests pass. An additional O0/O2 fixture first executes a
macro using a blanket trait implementation, generates a more-specific bool
implementation, then executes a later macro that must select the new method.
Self-built and bootstrap-built generations emit identical compiler bitcode;
three generated runtime fixture bitcodes remain identical before/after. These
checks do not establish general compatibility, generated speed parity or 10x.
The last full suite and matched-original benchmark remain the earlier recorded
checkpoints. Evidence: project pad `staging-trait-sharing`, archive
`build/staging-trait-sharing/`.

## Reproducible compiler source-size census

`tests/audit_compiler_size.py` counts every `.coil` file under the pinned
original's `src/compiler` and the rewrite's `src`. It excludes files outside
those trees, including standard libraries, tests and audit tools. It does not
remove alternate backends, CLI tools or other modules from either compiler tree.
The report inventories non-Coil files too, and retains per-file source hashes.
The rewrite tree contains no non-Coil files. The original also contains three
non-code files: `.gitignore`, `Coil.toml` and `formatter/README.md`; these are
inventoried and excluded from Coil source counts.

At original revision `c228dd539b4d` and rewrite implementation `c309a77`, the
98 original files contain 202,200 physical lines; 121 rewrite files contain
27,543. Formatting both with the same pinned original formatter at width80 gives
232,380 /55,372 lines: the rewrite is **23.83%** of the original normalized lines.
Lexical token counts are 1,500,945 /408,951 (**27.25%**). Tokens exclude comments
and whitespace and count each string as one token; source-byte and physical-line
metrics also retain embedded program strings. Neither normalized formatting nor
token counts depend on packing several forms onto a source line.

These are complete tree censuses, not complete feature-equivalence evidence.
The original includes functionality not yet verified in the rewrite. Thus the
current source is below half size by both raw and normalized line counts, but the
final half-size acceptance gate remains conditional on full compatibility.
Do not infer implementation coverage from these ratios. Audit tools are not
included in compiler source counts; the token counter itself is Coil and uses
`rewrite.lexer`, with scratch storage reclaimed after each token.

Reproduce from the repository root (choose a new output directory for each run):

```sh
build/reference-phase-prefix/bin/coil build tests/compiler_size_tokens.coil -O2 -o build/compiler-size-tokens
/usr/bin/python3 tests/audit_compiler_size.py --reference-repo ../coil --reference-revision c228dd539b4d --reference-compiler build/reference-phase-prefix/bin/coil --token-counter build/compiler-size-tokens --output-dir build/compiler-size-audit-new
```

The pinned formatter SHA256 is
`884b055fe39567e0f9ea96c2db9f3d81e214a96b5716a7ff054b1f1909a27fcf`.
The report verifies unchanged source and tool binaries during measurement and
records the audit script, token-helper source and binary hashes. All 219 source
files successfully formatted and tokenized. Main evidence archive:
`build/compiler-size-audit/results.json`; project pad `compiler-size-audit`.
This audit changes no production compiler behavior or performance result.


## Declaration alias compatibility and staging order

Alias eligibility now uses the program declaration namespaces instead of a mask
that admitted primitives but omitted constants and traits. The raw written target
map remains intact. Qualification/declaration lookup crosses two alias steps,
with source-order membership checked before crossing an earlier alias. Strict
validation propagates membership in source order, including longer unused chains,
and permits forward program declarations and caller-authored generated targets.
No import is treated as the module's own declaration. This preserves the pinned
original's accepted two-step chains, rejection of reverse chains, and unresolved
used three-step chains instead of introducing recursive alias canonicalization.

Both ordinary and staged lookup exclude loader primitives from `defalias`.
A used primitive alias must fail before a preceding native effect can run;
an unused invalid alias can fail only after a valid metaprogram has executed.
The same early boundary applies to reverse-order chains. O0/O2 effect probes
and regression tests cover these distinctions. Independently disabling either
the primitive namespace filter or the source-order check makes its corresponding
effect assertion fail. Ordinary `(def alias primitive)` symbol bindings still work.

The matched-full O0/O2 oracle checks 74 acceptance/runtime/effect outcomes, using
the pinned original, explicit shared core/prelude, profile-execution guards and
fresh outputs with metadata/CT caches disabled. 66 match; the eight remaining
outcomes cover preexisting numeric `def` declarations and constants read inside
prepared metaprograms. Direct controls without aliases fail on both the prior
rewrite and this candidate while the original succeeds. These remain open;
initializer/native-helper dependency support does not establish dependency
support during source-macro preparation. Diagnostics are recorded with source
sites, but are not compared verbatim by this oracle.

Validation: 230 focused tests (9 binding, 81 body, 11 trait, 99 macro, 27 Code,
3 new alias groups) pass. The new groups cover 48 ordinary O0/O2 cases and eight
staging-order cases. Self-built and bootstrap-built generations emit identical
compiler bitcode. Three runtime fixture bitcodes remain unchanged. A separate
five-pair full-profile scalar cold-object diagnostic measured 489.518ms before /
490.701ms after, with identical object bytes: no speed improvement is claimed.
This is not a full-suite, full compatibility, minimum-memory, runtime parity or
10x result. Evidence: project pad `primitive-defalias-contract`; archive
`build/declaration-alias-compatibility/`.


### Constants during source-macro preparation

Macro preparation and native macro lowering now borrow the live staging
signature table and use the compiler's synchronous ConstantResolver boundary.
The resolver opens the staging value engine on demand, retains suspended
checking state, and uses existing dependency/cycle diagnostics. It does not
restart checked prefixes or transfer cached values across compilation phases.
A computed initializer used by two calls to one macro executes once during
expansion and again during final compilation, matching the reference control.

The prior matched-full oracle improves from 66/74 to 70/74 outcomes; its four
remaining mismatches concern numeric `def` values. New tests cover 28 O0/O2
scalar acceptance/rejection cases and computed initialization in both phases.
Bootstrap/self generations emit identical compiler bitcode, and three runtime
fixture bitcodes are unchanged. These checks do not establish full compatibility.

Two preexisting constant-effect policies remain incompatible with the reference.
In a diamond dependency, per-declaration value memoization executes a shared
initializer once where the reference executes it twice. Final compilation also
eagerly publishes an unused computed constant that the reference leaves
unevaluated. Both differences reproduce on the pre-change compiler. The earlier
once-per-generation invariant describes rewrite behavior, not reference parity.
The reference binary also crashes with SIGBUS on a constant/helper cycle; the
rewrite reports an error. This is recorded in coil-bugs, cell
`constant-helper-cycle-sigbus`, scoped to the tested c228dd539b4d binary.
Evidence: `build/macro-constant-preparation/` and project pad
`metaprogram-constant-preparation`, `constant-evaluation-effect-policy`.


### Scalar runtime definitions

`def` now has a runtime-value path separate from loader primitive aliases.
Exactly `(def NAME SYMBOL)` stays an alias; the declaration index records other
`def` forms as runtime definitions. Namespace lookup admits runtime definitions
through `defalias` and value expressions while keeping primitive bindings out of
that declaration namespace. Type-level constant lookup continues to admit only
`const`.

Preparation can check a runtime definition's type without executing its
initializer. These unpublished type results occupy a separate generation-local
map, which is cleared on evaluator detachment; no placeholder value bits are
published. Final compilation evaluates scalar runtime initializers, including
unused ones, then lowers immutable scalar reads from their bits. Runtime values
retain fixed types rather than inheriting literal narrowing. The native
metaprogram boundary rejects reads of runtime definitions, including helper
reads and reads from constant/def initializers. A def initializer may read consts.

The initializer expression walker also handles runtime defs. It expands only
the final operand, preserving annotation/type headers and source identity, and
allocates replacement child storage only when expansion changes the expression.
Inferred, explicitly typed, nested and annotated macro initializers are covered.

Validation at O0/O2: 46 new acceptance/runtime/effect outcomes match the pinned
reference; the prior 74-outcome oracle now matches all 74. 339 focused test groups
pass. Bootstrap/self compiler bitcodes match and three runtime fixture bitcodes
are unchanged. These are bounded checks, not a full-suite or full-compatibility
claim. Address-bearing and aggregate runtime defs still require shared static
storage and remain unsupported; known const dependency-effect policy mismatches
also remain open. Evidence: `build/scalar-runtime-definitions/`, project pad
`runtime-value-definitions` and `constant-evaluation-effect-policy`.


### Derive-registration scans during staging

Successful nonfinal registration collection is now reused until generated
forms refresh the declaration environment. Refresh invalidates the proof even
when the generated output adds only a registration and no declaration IDs.
Body-only projection preserves registration forms and checked function headers,
so it does not invalidate this query. Collection errors never publish a ready
proof, and final unresolved-trait validation still runs.

An instrumented scalar control counts44 registry scans before and11 after, with
identical output objects. Five uninstrumented paired cold-object medians are
488.976ms before /487.188ms after: no meaningful whole-build speed improvement
is established.100 macro tests and3 registration tests pass. Disabling refresh
invalidation makes the new generated-registration test fail on a stale registry.
Bootstrap/self compiler bitcodes match and three runtime fixture bitcodes are
unchanged. This reuses work only within an actual cold build, without disk or
cross-build caches.

The bounded original/rewrite oracle matches4/8 O0/O2 outcomes. Two mismatches
are a preexisting generated-duplicate-registration over-rejection: the reference
accepts and executes a following native effect, while both prior b17185c and the
candidate reject before it. General replacement semantics need investigation;
the optimization preserves existing behavior rather than fixing that policy.
The other two mismatches concern unresolved registrations: both compilers reject,
but the reference executes an ordinary body macro first while both rewrite
versions reject before its effect. This final-validation ordering is separately
recorded in project pad `unresolved-derive-effect-order`.
Evidence: project pad `derive-registration-generation`,
`generated-registration-duplicate-policy`; archive
`build/derive-registration-generation/`.

A separate batched ORC symbol-lookup prototype was rejected and reverted:
479.622ms before /479.564ms after, identical objects, no measurable improvement.
See project pad `batched-staging-lookup` and `build/batched-staging-lookup/`.


### Registration provenance and diagnostic phases

The initial, normalized pipeline and tower-generated registration forms have
separate roles. An engine records the initial file boundary. Registry gathering
processes those initial registrations first, then uses valid generated forms to
seed missing entries. Authored duplicates remain errors. Generated duplicates
keep the first valid registration; generated invalid or unresolved directives
can be ignored when unused. A zero-operand `(register-derive)` is not recognized
as a pipeline directive and remains an invalid top-level call.

Tower seeding ignores registration diagnostics until the authoritative pipeline
pass after top-level generators. That pass rejects authored syntax/arm errors
and duplicates before body macros. An authored trait that remains unresolved is
reported after body expansion, preserving preceding native effects. A body error
takes precedence over that deferred diagnostic. Removed directives are retained
as ordinal/form pairs and restored backwards on pre-commit expansion failure,
so retrying a failed unresolved registration cannot silently lose the check.
No whole-form-list clone or execution replay is needed for this rollback.

Validation: 174 focused groups (100 macros, 67 native JIT, 3 registry, 4 phase groups)
pass. 30 matched-full O0/O2 reference outcomes match acceptance, normal exit
status, runtime results and initializer/macro effects, including all eight prior
controls. Negative controls independently disable provenance, deferred-error
ordering and directive rollback; each fails its corresponding native regression.
Bootstrap/self compiler bitcodes match; three runtime fixture bitcodes are
unchanged. Five paired fresh-process O2 scalar-object trials measured 479.602ms
before /482.934ms after, with identical objects. Median peak RSS was 68.1/67.9MiB.
These small differences do not establish a speed or memory improvement.

The two recorded registration policy gaps are fixed for these cases. This is
not a current full-suite, complete compatibility, generated-program parity,
minimum-memory or 10x result. Evidence: project pad
`registration-provenance-and-phases`; archive `build/registration-provenance/`.


### Native input ownership and selected dependency linking

Checkpoint `22c63bb` distinguishes authored object inputs from newly compiled C
objects. Root and dependency C preparation uses supervised child processes,
ordered SHA-256 identities, private temporary output and atomic publication.
Failures preserve the child status and earlier output. Clang Make prerequisite
parsing handles escaped paths and phony rules, but freshness reuse is unfinished;
current commands rebuild C inputs. No caching-based speed claim follows.

A command-owned package registry retains literal namespace roots, adjacency-indexed
requirements, first nonempty diagnostic names and a globally ordered stream of
native link/provider entries. Loader snapshots borrow the same activation state
without retaining their source buffers. Newly resolved namespaces activate all
matching package roots; an already admitted entry namespace does not activate a
package merely through self-import or `--use`. Iterative closure handles cycles.
Only a successful native compile queries the selected providers and appends their
inputs in authored order. Semantic checks and earlier compilation failures do not
query them. Test wrappers forward this protocol through ordinary public flags.

Provider requests distinguish shell recipes from package names, including empty
values. Capture redirection covers an entire shell recipe or both pkg-config
queries. Real static-library controls document an original compiler defect that
loses the first query/command's output; this deliberate correctness difference is
reported in `coil-bugs` as `dependency-provider-capture-scope`.

Validation: the complete 121-file suite passes 1,064 groups with zero failures;
all 416 recursive source/test hashes match integrated main. Public optimized
self-builds are byte-identical. The focused native-input and dependency-link
contracts pass 18 and 38 outcomes, respectively. Broad checks match 99 native,
78 test, 23 mapping and 40 workspace outcomes, with some diagnostic differences;
122 formatter and 127 balance/edit comparisons are exact. This checkpoint also
repairs discarded-block result context and corrects a generic-inference unit
expectation against the original public compiler. Full compatibility and all
speed, compiler-size, memory and generated-program runtime gates remain open.
Evidence: project pad `selected-native-dependency-implementation`, archive
`build/selected-native-dependency-implementation/v1`.


### Code entries and native readers checkpoint

Source checkpoint `6bcd222` passes all 130 root test suites, 1,091 groups and zero
failures. The 460 recursive source/test file hashes match the committed source.
Public cache-disabled O2 compiler generations14–16 have identical SHA-256
`8de8d2c236f235b6df103b206245eaae47a2f1bbc6c546f047da0ddd735a4df4`.
The focused run passes 178 groups in11 suites; strict CLI coverage includes28
native readers,4 original reader corpus cases,18 direct reader entries and122
formatter comparisons. Fifteen other CLI harnesses pass, including127 exact
balance/edit comparisons. The previous95 Code-main cases retain90 exact matches,
92 exit/stdout matches and two documented original fixes. Loaded-program output
and some diagnostics remain different. Development attempts are archived
separately from accepted evidence in `build/code-main-native-readers/v1`.

Native-reader annotation phase parity is being implemented separately. The
original checks an expansion closure independently from its final target and
excludes later-phase entry symbols from closure seeds. That successor is not in
this checkpoint. Full language/stdlib/SDK/CLI compatibility, uncached10x speed at
matched optimization, half compiler LOC, minimal compiler memory and original-speed
generated programs all remain required and unproved.
