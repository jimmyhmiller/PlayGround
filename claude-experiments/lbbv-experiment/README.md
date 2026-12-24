# Deriving an LBBV JIT from a C interpreter

Run `make test` on macOS with Homebrew LLVM 23 or newer. Set `LLVM_BIN` to an absolute
path to another compatible LLVM installation's bin directory if needed.

```sh
./experiment examples/diamond.vm
./experiment --dump-ir examples/literal.vm
./experiment --fix 10 examples/fibonacci.vm
./experiment --fix 20 examples/fibonacci-lt.vm
```

The executable and its interpreter IR are built once. The guest program is
read from the file passed on the command line. Edit a literal or instruction
and rerun the same executable to see the changed result.

## Guest bytecode

Instructions use decimal register numbers from 0 through 4. Blank lines and
`#` comments are allowed. Each terminator ends a block. Jumps refer to blocks
by their zero-based position in the file, starting with the entry block.

| Instruction | Effect |
| --- | --- |
| `literal dst value` | Write an unsigned 32-bit fixnum |
| `add dst lhs rhs` | Add two registers, wrapping for fixnums and promoting mixed operands to double |
| `jump target` | Jump unconditionally |
| `is-fix reg false true` | Branch on whether the register holds a fixnum |
| `is-real reg false true` | Branch on whether the register holds a real |
| `nonzero reg false true` | Branch on whether the value is nonzero |
| `less-literal reg limit false true` | Branch on a numeric comparison against an unsigned 32-bit literal |
| `call arg dst callee continuation` | Call a block with one argument and return its result into a caller register |
| `return reg` | Return the register's value to the caller, or finish at the top level |

The harness runs both execution modes on each file. With `--fix N`, it
runs and replays a single fixnum input. Otherwise, it puts either fixnum 2
or real 2.5 in register 0 and selects either diamond arm with register 4.
Registers 1, 2, and 3 start at 4, 4294967295, and 0. Replaying the first case
uses the same version cache. The loader supports up to 64 blocks and 16
instructions per block. The harness limits execution to 100,000 block steps and 256 guest frames.

## Recursive calls

Each guest frame owns its registers. Calls leave the caller's register file
in place, initialize the callee's frame, and record the call site's return-link
slots in that frame. The interpreter and JIT use the same frame protocol.

The JIT passes arguments and return values in a native register and tail-jumps
through a cached continuation address. The continuation places the value in
its destination register. First use resolves the continuation using that
destination and the restored caller facts. A normal branch to the same guest
block uses an entry without a pending return.

## Derivation

At build time, Clang generates [`templates.ll`](templates.ll) from the
shared interpreter handlers and the catalog in [templates.c](templates.c).
Each template supplies constant abstract operand types. Register indices,
literals, and operand values are still parameters. LLVM specializes the
handler under those assumptions. `ADD` has a template for each combination
of unknown, fixnum, and real operands. For example, `template_add_1_1` has
integer arithmetic and `template_add_2_2` has floating-point arithmetic.
Unresolved runtime decisions stay in the generated IR.

At runtime, the JIT walks one loaded bytecode block and propagates abstract
register facts using the interpreter's transfer rules. It selects a
prebuilt template for each instruction and gives it that instruction's
register indices and immediate. A missing typed template can use the generic
one. The JIT inlines and optimizes the stitched LLVM IR, then uses LLVM ORC
to emit one native block version. The block optimizer can still remove
redundant work across neighboring template instances.

Use `--dump-ir` to see the selected templates and the resulting optimized
block. Use `--whole-block` to compare with the original approach, which
specializes the interpreter dispatch over the block as a whole.

```sh
./experiment --dump-ir --fix 20 examples/fibonacci-lt.vm
./experiment --dump-ir --whole-block --fix 20 examples/fibonacci-lt.vm
```

The interpreter reports the edge taken and the fixnum facts that hold there.
A cold edge returns to the dispatcher, which resolves and caches its
successor version. Linked edges tail-jump through native function pointers,
including guest call and return edges. This keeps long runs from growing the
host stack or returning to the dispatcher between linked blocks. The cache
keys versions by block ID, incoming fixnum and real facts, and optional return destination.
Each block and destination pair has room for three specialized versions and
one generic fallback.

This adapts yk's interpreter-to-native derivation idea through partial
evaluation at explicit guest block boundaries. yk records host execution
traces. This demo supplies bytecode and type facts explicitly.

The JIT charges the step budget at call entries, return continuations,
and backward targets, using an upper bound on the number of blocks in each
span. A limit exit replays the side-effect-free guest in the interpreter
with exact per-block checks. Near the budget, a valid run can therefore
finish in the interpreter.

## What the test verifies

- The diamond's two arms reuse one fixnum join, and the real input gets a
  generic join. Fixnum runs execute 12 addition tag checks versus 16 in the
  interpreter. A replay compiles zero new versions.
- The second program uses a different instruction sequence and literal.
  Changing that literal after the build changes the result in both modes.
- Fibonacci with input 20 uses two recursive calls per non-base frame
  and returns 6765. The JIT derives nine block versions, reaches twenty guest
  frames, and executes zero addition tag checks versus 61,490 in the interpreter.
  Replaying it compiles no new block versions. The test checks one
  native function per block version and also exercises both base cases,
  the call-depth limit, and a call whose return invalidates a fixnum fact.
- Float and mixed addition templates are selected from type facts, including
  across a call and return.
- The optimized IR for the bytecode examples has no guest bytecode loads or opcode
  switches. Both execution modes agree on each result.
