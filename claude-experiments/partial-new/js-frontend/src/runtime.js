// Runtime helpers a residual program may use. Codegen prepends each helper
// the residual calls (and only those): a helper runs from its
// `// helper: <name>` line to the next one.

// helper: __pe_forInKeys
// The keys a `for..in` over `o` visits, snapshotted when the loop starts.
function __pe_forInKeys(o) {
  const keys = [];
  for (const k in o) keys.push(k);
  return keys;
}

// helper: __pe_args
// A fresh (sloppy) arguments object of the arguments given.
function __pe_args() {
  return arguments;
}

// helper: __pe_strictArgs
// A fresh strict arguments object of the arguments given.
function __pe_strictArgs() {
  "use strict";
  return arguments;
}

// helper: __pe_inc
// `++` of a value that may be a BigInt.
function __pe_inc(v) {
  return ++v;
}

// helper: __pe_dec
// `--` of a value that may be a BigInt.
function __pe_dec(v) {
  return --v;
}

// helper: __pe_asyncIter
// GetIterator(o, async): `o`'s async iterator, or its sync iterator wrapped
// as one (CreateAsyncFromSyncIterator: each step's value awaited, a
// rejection or an abrupt step a rejected promise).
function __pe_asyncIter(o) {
  const method = o[Symbol.asyncIterator];
  if (method != null) return method.call(o);
  const it = o[Symbol.iterator]();
  const next = it.next;
  const settle = (step) => {
    try {
      const r = step();
      if (Object(r) !== r) throw new TypeError("Iterator result " + String(r) + " is not an object");
      const done = !!r.done;
      return Promise.resolve(r.value).then((value) => ({ value, done }));
    } catch (e) {
      return Promise.reject(e);
    }
  };
  return {
    next(v) {
      return settle(() => next.call(it, v));
    },
    return(v) {
      const f = it.return;
      return f == null ? Promise.resolve({ value: v, done: true }) : settle(() => f.call(it, v));
    },
    throw(v) {
      const f = it.throw;
      return f == null ? Promise.reject(v) : settle(() => f.call(it, v));
    },
    [Symbol.asyncIterator]() {
      return this;
    },
  };
}
