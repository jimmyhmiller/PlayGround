# hl-scopes

Where a grammar's names bind. A `.scopes` file says which nodes refer to a name, which introduce
one, which open a scope and of what kind, and where each binding lands. Reading it gives you a
resolver for that grammar that fills an `hl.symtab` table: the scopes, the symbols, and which symbol
each name means, by its offset. Every kind of scope is the file's own, so nothing in the language
knows any particular programming language.

```
scopes let.grammar
ref Var ;
bind Bind ;
scope let Let LetStmt ;
scope block Block ;
program block ;
name Let LetStmt in own ;
outside init of Let LetStmt ;
sequential LetStmt ;
```

This file gives ML's `let … in`, where the value sees the names around the `let`, and a block's
`let` statements, each shadowing the last. A scopes module gives you `analysis(tree, outer)`,
`declarations`, `analyze` and `part-analysis`, which analyses a big program in parts, plus what it
says of each kind (`opens?`, `ref?`, `bind?`, `scope-kind`).

## Use it alone

```toml
[dependencies]
hl-scopes = { path = "…/hl/packages/scopes" }

[readers]
".syntax" = "hl.syntax"
".scopes" = "hl.scopes"
```

[example/](example) shows which `let` each name means.

## Reference

See the header of [src/hl/scopes.coil](src/hl/scopes.coil). The tables are
[src/hl/symtab.coil](src/hl/symtab.coil).

It depends on [hl-core](../core) and [hl-syntax](../syntax), and on [hl-pipeline](../pipeline)'s
reading of a program's pipeline: a pipeline can name a scopes module (`inside`) to divide a big
program's analysis on its threads, which the scopes compiler reads from it. Compiling the scopes
reader does not compile the incremental engine: only what a pipeline's own code runs on needs it.
