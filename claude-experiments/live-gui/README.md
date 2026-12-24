# live-gui

A small GUI app made live: a window of immediate-mode widgets (buttons, a
checkbox, a slider, tabs, a task list) that was grown while it ran, one
definition at a time over nREPL, with [live-coil-2](../live-coil-2)'s `live`.
The window, input and Metal renderer come from game-attempt-1's platform
layer; the app layer (`src/app`) is its own.

## Run it

```sh
coil build --release -o build/live-gui --emit-state build/live-gui.state
LIVE_WATCH=1 ./build/live-gui   # from the project root: assets/ is relative to it
```

The app serves nREPL from its first frame and writes `.nrepl-port`. With
`LIVE_WATCH=1` it follows its own files: a saved file lands between two
frames, and the app keeps its state. (`tools/live.py start` and `stop` run it
in the background.)

To check that the files build fresh while the app runs, build somewhere else
(`coil build --release -o build/check/live-gui`), never over the binary that
is running.

## Change it while it runs

Edit the files. Each save is sent to the running app, and the app says what
it took, or Coil's diagnostic for what it did not. The commands below come
from `live`, live-coil-2's command (`coil install` in `../live-coil-2/tools/live`):

```sh
live sync                                         # send what the files say; say what landed and what did not
live eval '(.clicks (the-app-state))' gui.app.entry   # any value, as the app has it now
live eval '(get (.todos (the-app-state)) 0)' gui.app.entry   # a struct prints as its fields
live eval '(click! 60.0 62.0)' gui.app.entry      # a click at UI pixel (60, 62)
live eval '(snapshot! "out.png")' gui.platform.macos   # the window's last frame, as a PNG
live hold                                         # a change over several saves: check each, land none…
live land                                         # …until it lands as one edit
```

Without `LIVE_WATCH=1`, run `live sync` after saving. An agent working with
live-coil-2's Claude Code plugin (`../live-coil-2/claude-plugin`) is sent each
of its saves, and told what landed, as it edits.

`click!` drives a scripted pointer (`gui.platform.script`), not the real
cursor, and `snapshot!` draws the last frame again offscreen, so neither needs
the window in front. (`tools/live.py click` and `shot` do the same; its
`send`, which sent forms by name, is what following the files replaced.)

## What an edit does here

- **A function** is used from the next frame.
- **A struct** (`AppState`, `Todo`) is rebuilt wherever the app holds it,
  inside the heap list of tasks too. A new field takes its `:default`. A field
  whose value must come from the old object takes a migration, a file of its
  own in `.live/migrations/` (`(module gui.app.state)` and
  `(live/init Todo field VALUE)`), sent with the struct's save; the app's
  files never hold one.
- **A sum that gains a variant** pauses every match that no longer covers it.
  The frame thread waits in the paused function, and the window stops, until
  the function is saved fixed. Hold the files (`live hold`) while you add the
  variant and its matches, and none of that happens: they land together.
- **A function whose signature changes** pauses each caller that no longer
  type checks, in the same way.
- **A mistake** gets Coil's diagnostic back, at its file and line, and nothing
  of that form changes.
- **A new module** joins the app when a saved file imports it:
  `gui.platform.png` was added this way.
- **`main` and the loop's `defn*`s** are compiled once, for good: a change to
  one takes effect on the next start.

## Keep a fresh start and a live one the same

`AppState` lives in storage the app owns (`the-app-state`), which starts
zeroed. The first frame builds it with `AppState`'s constructor, which leaves
the defaulted fields out. That way a field's `:default` is its first value
both in a fresh build and in a running app the field was added to. When this
was a plain zeroed struct, a fresh build started the slider at 0 while the
live app had it at 25%.

`shots/` is the session that grew the app, in order (not committed).
