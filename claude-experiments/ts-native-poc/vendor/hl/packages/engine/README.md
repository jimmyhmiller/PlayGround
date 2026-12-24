# hl-engine

The incremental engine `.rules` and `.pipeline` programs run on:

- what each kept answer read (files, settings, relations, other answers), and when it is out of date
- the cache on disk, read lazily
- contexts
- a run's strategy: what it keeps and how, and what it trusts
- the memo audit, and versions of answers

It watches what [hl-core](../core) reads: `dep-track!` installs itself as core's watcher. A program
gets it through the code [hl-rules](../rules) and [hl-pipeline](../pipeline) write. It depends on
hl-core, and on [hl-facts](../facts)' relations, whose changes it tracks.
