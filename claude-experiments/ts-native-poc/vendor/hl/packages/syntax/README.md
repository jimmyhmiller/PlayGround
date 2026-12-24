# hl-syntax

The grammar language. A `.syntax` file is a scannerless PEG grammar, and reading it gives you a parser,
the tree's types, and a printer that writes a tree back as text. Precedence, grouping and named
children are declared in the grammar. Other hl languages check their patterns against the grammar's
node shapes.

```
syntax
start Expr
space Space
precedence Expr Sum Atom ;
fragment Space = [ \t\n\r]* ;
token Var = [a-z_]+ ;
token Num = [0-9]+ ;
rule Expr = "let" Var "=" Expr "in" Expr -> Let(name, init, body) | Sum ;
infix Sum over Atom  left "+" Add ;
rule Atom = Num | Var | "(" Expr ")" -> Paren(inner) ;
```

A grammar module gives you:

- `Node`, with `kind`, `text`, `kids`, `lo` and `hi`
- `Kind`, with one `K…` constant per kind
- `parse(src, path) -> Node`, which stops the program with the line and column where the text
  fails to match
- `parse-opt`, `parse-piece` and `parse-tries`, the forms that can fail without stopping
- `render(node, pretty) -> Text`
- `alike?(a, b)`: the same kinds, text and children, wherever each tree is (`==` on nodes compares
  places too)
- `kind-name`

## Standard fragments

A grammar can name these without declaring them ([languages/std.syntax](languages/std.syntax)):
`Nothing`, `Digit`, `HexDigit`, `Letter`, `Whitespace` (`[ \t\n\r]*`), `HashSpace` (white space
and `#` comments), `BlockComment` (`/* … */`) and `DoubleQuoted` (backslash escapes). A grammar's
own declaration by one of those names comes first, so `token BlockComment = BlockComment ;`
names itself, not the standard fragment. That is an error: a declaration that comes back to
itself before reading anything would never end. With no `space` or `word` line, a grammar
skips no space and guards no word literal (`Nothing`).

## Use it alone

```toml
[dependencies]
hl-syntax = { path = "…/hl/packages/syntax" }

[readers]
".syntax" = "hl.syntax"

[modules]
"let.grammar" = "let.syntax"
```

[example/](example) parses a program, shows its tree and prints it back. It is built and run by
hl's `tools/test.sh`.

## Reference

The header of [src/hl/syntax.coil](src/hl/syntax.coil) lists every directive, kind of rule and
item. Grammars written in the language include each hl language's own (`../*/languages/*.syntax`),
and high-level-lang's JavaScript, TypeScript, JSX and CSS.

`.syntax` is the bootstrap: its own parser is written by hand. It depends on [hl-core](../core).
