# hl-pipeline

How a program divides its work, said once and checked. A `.pipeline` file names stages, each working
per file, per part or on the whole program, and the functions that do the work. Plans then choose
serial or parallel per stage, the number of threads, and sizes. Strategies say what a run keeps
between builds and how.

```
pipeline tools.workplans
stage calculate per item tools.work/square
plan single
  threads 1
  calculate serial
end
plan concurrent
  threads 3
  calculate parallel
end
```

The `.rules` code that does the work says nothing of threads. Where it makes a list of a stage
function's answers, the rules compiler makes the list on as many threads as the run's plan gives
the stage.

A plan may run a stage in parallel only if nothing the stage runs writes state shared between
threads. What code writes is the rules language's to know, so the rules compiler checks each plan
where a `.rules` module uses the pipeline ([hl-rules](../rules)' `hl.rules.plans`). A plan that
breaks the rule does not compile. Checks that need no knowledge of the code happen here: the stages
and sizes a plan names, a whole-program stage run in parallel, and a function two stages share.

A pipeline module gives you `use-plan!`, `use-threads!`, `use-size!`, `plan-names`, and the run's
choice of strategy.

## Reference

See the header of [src/hl/pipeline.coil](src/hl/pipeline.coil) and the grammar
[languages/pipeline.syntax](languages/pipeline.syntax). [hl's tests/plans](../../tests/plans) are
three programs whose plans are checked against their code.

It depends on [hl-core](../core), [hl-syntax](../syntax), and [hl-engine](../engine), which its code
runs on.
