# hl-facts

Datalog. A `.facts` file declares relations and rules, and reading it gives you a database type, a
solver compiled to nested loops over hash indexes, and explanations of why each row holds.

- Negation is stratified.
- Bodies can use `!=`.
- Heads can aggregate with `count`, `sum`, `min` and `max`.
- Evaluation is semi-naive.
- Nothing is interpreted at run time.

```
facts
relation root(n)
relation edge(f, g)
relation reach(n)
reach(N) :- root(N) ;
reach(G) :- reach(F), edge(F, G) ;
```

A facts module gives you:

- `Db` and `Fact`
- `fact-REL(a, …)`, a row as a value
- `solved(facts) -> Db`, plus `solved-blocks`, `solved-from` and `add-facts!`, which bring a
  database up to date rather than solving again
- `has-REL?(db, …)` and `add-REL!(db, …)`
- `why-REL(db, …)`, the derivation, step by step
- the schema (`relation-names`, `relation-arity`, `relation-columns`)

## Use it alone

```toml
[dependencies]
hl-facts = { path = "…/hl/packages/facts" }

[readers]
".facts" = "hl.facts"

[modules]
"reach" = "reach.facts"
```

[example/](example) solves a reachability database from Coil and asks it questions.

## Reference

See the header of [src/hl/facts.coil](src/hl/facts.coil). The language's grammar is
[languages/facts.syntax](languages/facts.syntax). The relations the generated code runs on are
`hl.facts.rt`.

It depends on [hl-core](../core), and on [hl-syntax](../syntax) for its grammar.
