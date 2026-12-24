# hl-std

Libraries a `.rules` program may call. hl's languages use none of them:

- `hl.std.js`: JavaScript's numbers, for ports of programs written in it: `String(Number(text))`,
  `parseFloat`, and comparison.
- `hl.std.css`: what CSS engines do with numbers: cssparser's reading of a number token
  (`css-number-of`, `css-percent-of`, `css-int-of`) and dtoa-short's text of an `F32`
  (`f32-short-text`). An `F32` itself, its arithmetic and libm's single-precision functions, are
  the language's and core's.
- `hl.std.serve`: a static-file and event-stream server, for a program's development mode.

A `.rules` file that uses one says so, as it would of any Coil module, and calls through the alias:

```
foreign hl.std.js as js {
  fn js-number-text(text: Text) -> Text
}

fn positive-integer?(v: Text) -> Bool = js.js-number-text(v) == v
```

The functions each library offers, with their signatures, are in its module's header and
definitions (`src/hl/std/*.coil`). It depends on [hl-core](../core).
