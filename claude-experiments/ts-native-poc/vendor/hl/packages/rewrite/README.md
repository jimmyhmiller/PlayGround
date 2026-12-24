# hl-rewrite

Tree rewrite rules over a grammar's nodes. A `.rewrite` file names a grammar, and reading it gives you
`run(node) -> Node`. It rewrites the tree from its leaves up, each node by the first rule that holds,
and what a rule makes is not rewritten again.

```
rewrite let.grammar
leaves Num ;
rule zero-right : Add(x, Num("0")) => x ;
rule zero-left : Add(Num("0"), x) => x ;
```

- Patterns are checked against the grammar's node shapes when the rewrite compiles, so a wrong
  arity or an unknown node is an error at its place.
- `name...` matches a run of children, and windows rewrite a run in the middle of a list.
- `when` adds guards. A `host` module provides Coil predicates and builders (`@name(…)`).

## Use it alone

```toml
[dependencies]
hl-rewrite = { path = "…/hl/packages/rewrite" }

[readers]
".syntax" = "hl.syntax"
".rewrite" = "hl.rewrite"
```

[example/](example) folds `x + 0` away in a small language.

## Reference

See the header of [src/hl/rewrite.coil](src/hl/rewrite.coil), and the grammar in
[languages/rewrite.syntax](languages/rewrite.syntax).

It depends on [hl-core](../core) and [hl-syntax](../syntax).
