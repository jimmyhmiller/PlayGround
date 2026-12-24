# hl-rules

The rules language: the rest of a program, between a grammar and a Datalog program. A `.rules` file
is typed functional code:

- records, enums and `match`, with patterns over any grammar's nodes, checked against the grammar
- comprehensions, folds and `where`
- `memo fn`, `state`, `context` and settings, which the incremental engine keeps and checks
- queries over any `.facts` database (`for db.edge(?a, ?b)`)
- `foreign` Coil modules

`.attrs` files are attribute grammars over a grammar's tree in the same language: one traversal
computes every attribute and can rewrite the tree.

```
rules reach.main
use reach.graph as g
use reach.facts as rf
main run

fn run() -> Void {
  let lines = g.parse(read-file(arg-at(1)), "graph").kids[0].kids
  ...
}
```

`.rules` uses every other language's modules. Each language says what its modules offer (its
`interface-of`), and the compiler type-checks the uses against that, so a mistake is reported at
its place in the `.rules` file.

The compiler also owns the analysis of what code writes and reads (`hl.rules.effects`). That
analysis decides what kept functions depend on, and whether a pipeline's plans may run stages in
parallel (`hl.rules.plans`).

## The standard library

Every `.rules` and `.attrs` file calls these by bare name, with no `use`. A module's own function
by the same name comes first, and a module can still name one through its module
(`use hl.numbers as num`, then `num.sign(x)`). They are written in `.rules`, under
[languages/std](languages/std):

- `hl.chars`: bytes. `digit?`, `hex-digit?`, `alpha?`, `alnum?`, `lower?`, `upper?`,
  `ascii-whitespace?` (the web's: tab, LF, FF, CR, space), `ascii-space?` (C's `isspace`),
  `upper-byte`, `lower-byte`, `hex-char`, and `byte-or(s, i, outside)`.
- `hl.numbers`: `abs`, `sign`, `clamp`, `pow`, `wrap-u32`, `wrap-i32`, `hex-text`,
  `hex-of-width` and `signed-text`.
- `hl.text`: `plural`, `or-if-empty`, `without-prefix`, `without-suffix`, `replace-first`,
  `unused-name`, `trim-start-of`, `trim-end-of`, `pad-start`, `pad-end`, `split-nonempty`, `bytes-of`,
  `ascii-upper`, `capitalized`, `line-end`, `line-after`, `text-lines`, `utf8-length-at`,
  `utf8-size` and `utf16-units`.
- `hl.paths`: `relative-path`, `path-join`, `inside?` and `path-below`.

Under them is the runtime the prelude declares
([languages/rules_prelude.rules](languages/rules_prelude.rules)): files, `split`, `index-of`,
`trim`, `dir-of`, `path-normalize`, JSON and doubles, implemented in Coil. The built-ins are
`len`, `keys`, `last`, `min`, `max`, `reversed` and the comprehension clauses (`distinct`,
`while`, `sort … by`). `==` compares lists item by item, maps by their keys and values, and
options by what they hold.

## Reference

- The grammar: [languages/rules.syntax](languages/rules.syntax). Its comments say what each form is.
- The prelude every `.rules` file can call: [languages/rules_prelude.rules](languages/rules_prelude.rules).
- What each form means, one check at a time: hl's [tests/langtest.rules](../../tests/langtest.rules).
- Library modules in the language, used by name: `hl.graph` (graph algorithms) and `hl.doc`.

It depends on every other package but [hl-std](../std), whose libraries a program declares when
it uses them. hl's [examples/reach](../../examples/reach) is a program in three languages.
