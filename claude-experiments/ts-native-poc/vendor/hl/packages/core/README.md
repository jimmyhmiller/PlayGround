# hl-core

What every hl language's code runs on, and what their readers share. It holds no language of its
own.

`hl.rt`, the runtime:

- regions and scratch space, which give memory back by lifetime
- tokens, the parser's state and memo, and the printer
- text, paths and files, which tell a watcher what they read (`watch-with!`); the incremental
  engine is one such watcher
- the cache's binary encoding, and the thread pool and a run's plan of threads per stage
- graphs, JSON, 32-bit floats, recording
- dependency tracking, which isn't here: its switch and frame depth live here, and the engine
  ([hl-engine](../engine)) installs the watcher

What the readers share:

- `hl.dsl`: located errors, a token cursor, the manifest's modules (read with `coil.project`),
  and `Interface`. Each language describes what its modules offer code in another language with
  an `Interface`.
- `hl.quote`: templates.
- `hl.check`: checking another language's node patterns against a grammar's table.
