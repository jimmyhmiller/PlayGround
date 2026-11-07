#!/usr/bin/env node
//
// Run prepack-revived's hard-case corpus (test/serializer/hard) through
// partial-new and score it the way its own scoreboard does.
//
//   node tools/prepack-hard.js <path-to-prepack-revived> [--json out.json] [filter...]
//
// A test is a script defining `inspect()`; unknown values are written
// `__abstract(type, "src")` (usually as `global.__abstract ? __abstract(...) : v`),
// and `__optimize(fn)` marks functions to specialize. partial-new specializes
// a `main(input)`, so each test becomes
//
//   function main(input) {
//     var __ai = 0; function __abstract(type, src) { return input[__ai++]; }
//     <the script>
//     return inspect();
//   }
//
// with `global.__abstract ? X : fallback` reduced to `X`, so every abstract
// value is a dynamic input. The residual runs with the concrete values the
// test itself names (each `__abstract`'s source string, evaluated in the
// residual's context), and its `inspect()` must equal the plain script's.
// `__optimize` is a no-op here: partial-new specializes everything.
//
// Status per test (as in prepack's hard-scoreboard): PASS (correct, markers
// and size ratio hold), CRASH (the specializer failed or panicked, or the
// residual failed to load/run where the original did not), WRONG (a
// different result), BLOAT (correct but a marker failed or the residual is
// over the size ratio). UNSUPPORTED is reported separately from CRASH when the
// front end rejected the program (a language feature not lowered).

const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const argv = process.argv.slice(2);
const root = argv.shift();
if (!root) {
  console.error('usage: node tools/prepack-hard.js <prepack-revived> [--json out.json] [filter...]');
  process.exit(2);
}
let jsonOut = null;
const filters = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--json') jsonOut = argv[++i];
  else filters.push(argv[i]);
}
const bin = path.resolve(__dirname, '../target/release/js-frontend');
const hardDir = path.join(root, 'test/serializer/hard');

function walk(d) {
  let out = [];
  for (const e of fs.readdirSync(d, { withFileTypes: true })) {
    const p = path.join(d, e.name);
    if (e.isDirectory()) out = out.concat(walk(p));
    else if (e.name.endsWith('.js')) out.push(p);
  }
  return out;
}

function markers(src) {
  const m = { contain: [], notContain: [], runtime: [], ratio: 2 };
  for (const line of src.split('\n')) {
    let r;
    if ((r = line.match(/^\s*\/\/\s*does contain:(.*)$/))) m.contain.push(r[1].trim());
    else if ((r = line.match(/^\s*\/\/\s*does not contain:(.*)$/))) m.notContain.push(r[1].trim());
    else if ((r = line.match(/^\s*\/\/\s*add at runtime:(.*)$/))) m.runtime.push(r[1]);
    else if ((r = line.match(/^\s*\/\/\s*max size ratio:\s*([\d.]+)/))) m.ratio = Number(r[1]);
  }
  return m;
}

// `global.__abstract ? __abstract(...) : fallback` -> `__abstract(...)`.
function reduceAbstracts(src) {
  let out = '';
  let i = 0;
  const re = /global\.__abstract\s*\?\s*__abstract\(/g;
  let m;
  while ((m = re.exec(src))) {
    out += src.slice(i, m.index);
    // Copy the `__abstract(...)` call (balanced parentheses, strings).
    let j = m.index + m[0].length;
    let depth = 1;
    let str = null;
    while (j < src.length && depth > 0) {
      const c = src[j];
      if (str) {
        if (c === '\\') j++;
        else if (c === str) str = null;
      } else if (c === '"' || c === "'" || c === '`') str = c;
      else if (c === '(') depth++;
      else if (c === ')') depth--;
      j++;
    }
    const call = '__abstract(' + src.slice(m.index + m[0].length, j);
    // Skip `: fallback` up to the end of the conditional expression.
    let k = j;
    while (/\s/.test(src[k])) k++;
    if (src[k] === ':') {
      k++;
      let d = 0;
      str = null;
      while (k < src.length) {
        const c = src[k];
        if (str) {
          if (c === '\\') k++;
          else if (c === str) str = null;
        } else if (c === '"' || c === "'" || c === '`') str = c;
        else if ('([{'.includes(c)) d++;
        else if (')]}'.includes(c)) {
          if (d === 0) break;
          d--;
        } else if ((c === ';' || c === ',' || c === '\n') && d === 0) break;
        k++;
      }
    }
    out += call;
    i = k;
    re.lastIndex = k;
  }
  return out + src.slice(i);
}

// The source strings of the `__abstract` calls in evaluation order, by
// running the reduced script once with a recording `__abstract`.
function abstractSources(reduced, runtime) {
  const srcs = [];
  const ctx = vm.createContext({ console: { log() {}, error() {}, warn() {} }, setTimeout, setInterval, clearTimeout, clearInterval, queueMicrotask });
  ctx.global = ctx;
  ctx.__abstract = (t, s) => {
    srcs.push(s);
    return evalSource(s, ctx);
  };
  ctx.__optimize = () => {};
  try {
    vm.runInContext(runtime.join('\n') + '\n' + reduced + '\n;inspect();', ctx, { timeout: 5000 });
  } catch (e) {
    return { error: String((e && e.message) || e) };
  }
  return { srcs };
}

// Run the script and call `inspect()` twice: the second call is what the
// residual's own `inspect` (the residual function main leaves behind) must
// give after main has run the first.
// An abstract value's source string evaluated in `ctx`. A source naming a
// binding not defined yet (a nested `__abstract` inside an outer one's
// template, such as "obj1.x" while obj1 is being defined) is undefined: the
// reduced script ignores templates, so that value is never used.
function evalSource(s, ctx) {
  try {
    return vm.runInContext(s === undefined ? 'undefined' : s, ctx);
  } catch (e) {
    return undefined;
  }
}

function runPlain(src, runtime) {
  const ctx = vm.createContext({ console: { log() {}, error() {}, warn() {} }, setTimeout, setInterval, clearTimeout, clearInterval, queueMicrotask });
  ctx.global = ctx;
  let r;
  try {
    vm.runInContext(runtime.join('\n') + '\n' + src, ctx, { timeout: 5000 });
    r = { ok: String(vm.runInContext('inspect()', ctx, { timeout: 5000 })) };
  } catch (e) {
    return { threw: String((e && e.message) || e) };
  }
  try {
    r.second = String(vm.runInContext('inspect()', ctx, { timeout: 5000 }));
  } catch (e) {
    r.second = 'throw: ' + String((e && e.message) || e);
  }
  return r;
}

function runResidual(residual, srcs, runtime) {
  const ctx = vm.createContext({ console: { log() {}, error() {}, warn() {} }, setTimeout, setInterval, clearTimeout, clearInterval, queueMicrotask });
  ctx.global = ctx;
  try {
    vm.runInContext(runtime.join('\n') + '\n' + residual + '\n;globalThis.__main = main;', ctx, { timeout: 5000 });
  } catch (e) {
    return { loaderr: String((e && e.message) || e) };
  }
  let r;
  try {
    const inputs = srcs.map((s) => evalSource(s, ctx));
    ctx.__inputs = inputs;
    r = { ok: String(vm.runInContext('__main(__inputs)', ctx, { timeout: 5000 })) };
  } catch (e) {
    return { threw: String((e && e.message) || e) };
  }
  try {
    r.second = String(vm.runInContext('inspect()', ctx, { timeout: 5000 }));
  } catch (e) {
    r.second = 'throw: ' + String((e && e.message) || e);
  }
  return r;
}

// Size without comments and whitespace (a rough stand-in for minified size).
function size(code) {
  return code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '').replace(/\s+/g, '').length;
}

const files = walk(hardDir)
  .filter((f) => !f.includes('/fuzz/'))
  .filter((f) => filters.length === 0 || filters.some((x) => f.includes(x)))
  .sort();
const results = [];
const tmp = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'pphard-'));
for (const file of files) {
  const rel = path.relative(hardDir, file);
  const src = fs.readFileSync(file, 'utf8');
  const mk = markers(src);
  const expected = runPlain(src, mk.runtime);
  const reduced = reduceAbstracts(src);
  const rec = abstractSources(reduced, mk.runtime);
  if (rec.error) {
    results.push({ test: rel, status: 'SKIP', detail: 'reduced script fails in Node: ' + rec.error });
    continue;
  }
  const wrapped =
    'function __pe_entry(__pe_input) {\n  var __pe_ai = 0;\n  function __abstract(type, src) { return __pe_input[__pe_ai++]; }\n  function __optimize(f) { return f; }\n' +
    reduced +
    '\n  return inspect();\n}\n';
  const wfile = path.join(tmp, rel.replace(/[\/]/g, '__'));
  fs.writeFileSync(wfile, wrapped);
  const r = spawnSync(bin, ['--js', '--entry', '__pe_entry', wfile], { encoding: 'utf8', timeout: 60000 });
  if (r.status !== 0) {
    const err = ((r.stderr || '') + (r.error ? String(r.error) : '')).trim().split('\n').filter((l) => l && !l.startsWith('note:'));
    const last = err[err.length - 1] || 'exit ' + r.status;
    const panicked = /panicked/.test(r.stderr || '') || r.signal || r.error;
    results.push({ test: rel, status: panicked ? 'CRASH' : 'UNSUPPORTED', detail: last.slice(0, 200) });
    continue;
  }
  const residual = r.stdout.replace(/^--- residual as JavaScript.*\n/, '');
  const got = runResidual(residual, rec.srcs, mk.runtime);
  let status = 'PASS';
  let detail = '';
  const show = (o) => (o.loaderr ? 'loaderr: ' + o.loaderr : o.threw ? 'throw: ' + o.threw : o.ok);
  if (got.loaderr) {
    status = 'CRASH';
    detail = 'residual failed to load: ' + got.loaderr;
  } else if (!!expected.threw !== !!got.threw || (expected.ok !== undefined && expected.ok !== got.ok)) {
    status = 'WRONG';
    detail = `expected ${show(expected).slice(0, 80)}, got ${show(got).slice(0, 80)}`;
  } else if (expected.second !== undefined && expected.second !== got.second) {
    // The residual's escaped `inspect` (a residual function) ran wrong.
    status = 'WRONG';
    detail = `second inspect(): expected ${String(expected.second).slice(0, 70)}, got ${String(got.second).slice(0, 70)}`;
  } else {
    const ratio = size(residual) / Math.max(1, size(src));
    const failedMarker =
      mk.contain.find((x) => !residual.includes(x)) ? 'missing: ' + mk.contain.find((x) => !residual.includes(x)) :
      mk.notContain.find((x) => residual.includes(x)) ? 'contains: ' + mk.notContain.find((x) => residual.includes(x)) : null;
    if (failedMarker) {
      status = 'BLOAT';
      detail = failedMarker;
    } else if (ratio > mk.ratio) {
      status = 'BLOAT';
      detail = `size ratio ${ratio.toFixed(2)} > ${mk.ratio}`;
    } else {
      detail = `ratio ${ratio.toFixed(2)}`;
    }
  }
  results.push({ test: rel, status, detail });
}

const counts = {};
for (const r of results) counts[r.status] = (counts[r.status] || 0) + 1;
const w = Math.max(...results.map((r) => r.test.length), 10);
for (const r of results) console.log(`${r.status.padEnd(11)} ${r.test.padEnd(w)} ${r.detail || ''}`);
// per folder table
const folders = {};
for (const r of results) {
  const f = r.test.split('/')[0];
  folders[f] = folders[f] || {};
  folders[f][r.status] = (folders[f][r.status] || 0) + 1;
}
console.log('\nfolder               PASS BLOAT WRONG CRASH UNSUP SKIP');
for (const [f, c] of Object.entries(folders)) {
  console.log(
    f.padEnd(20),
    ...['PASS', 'BLOAT', 'WRONG', 'CRASH', 'UNSUPPORTED', 'SKIP'].map((k) => String(c[k] || 0).padStart(5)),
  );
}
console.log(
  '\n' + ['PASS', 'BLOAT', 'WRONG', 'CRASH', 'UNSUPPORTED', 'SKIP'].map((k) => `${k} ${counts[k] || 0}`).join('  ') + `  (of ${results.length})`,
);
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(results, null, 2));
// A test's timers (setInterval in its context) would keep Node running.
process.exit(0);
