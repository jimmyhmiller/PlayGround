#!/usr/bin/env node
//
// Run prepack-revived's hard-case corpus (test/serializer/hard) through
// partial-new and score it the way its own scoreboard does.
//
//   node tools/prepack-hard.js <path-to-prepack-revived> [--suite hard] [--json out.json] [filter...]
//
// `--suite` picks another test/serializer directory (basic, abstract, ...).
//
// A test is a script defining `inspect()`; unknown values are written
// `__abstract(type, "src")` (usually as `global.__abstract ? __abstract(...) : v`),
// and `__optimize(fn)` marks functions to specialize. partial-new specializes
// a script with an entry function, so each test becomes
//
//   <the script>
//   function __pe_entry() {}
//
// with `global.__abstract ? X : fallback` reduced to `X` written as
// `__pe_abstract(type, "src")`: a runtime global whose value is the source
// evaluated in the global scope (once per source), so every abstract value is
// unknown to the specializer. The residual script runs; then, as in Prepack's
// protocol, the test calls the
// residual's `inspect()` (twice), which must equal the plain script's calls.
// `inspect` is not run at specialization time: it is a function the residual
// defines.
// `global.__optimize` is unset (as when the plain script runs): partial-new
// specializes everything.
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
let suite = 'hard';
const filters = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--json') jsonOut = argv[++i];
  else if (argv[i] === '--suite') suite = argv[++i];
  else filters.push(argv[i]);
}
const bin = path.resolve(__dirname, '../target/release/js-frontend');
const hardDir = path.join(root, 'test/serializer', suite);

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

// `global.__abstract ? __abstract(...) : fallback` -> `__pe_abstract(...)`
// (a runtime global the harness defines: `global.__abstract` stays unset);
// the same for `__abstractOrNull`, `__abstractOrUndefined` and
// `__abstractOrNullOrUndefined`.
function reduceAbstracts(src) {
  let out = '';
  let i = 0;
  // (`__abstractOrNull` and the like too: their value is the source's as
  // well; the call may be written `global.__abstract(...)`.)
  const re = /global\.(__abstract(?:OrNull|OrUndefined|OrNullOrUndefined)?)\s*\?\s*(?:global\.)?\1\(/g;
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
    const args = src.slice(m.index + m[0].length, j);
    // (A source naming the function's own `this` cannot be evaluated in the
    // global scope: that one keeps its fallback.)
    if (/,\s*(["'])this\1\s*\)$/.test(args)) {
      out += src.slice(m.index, j);
      i = j;
      re.lastIndex = j;
      continue;
    }
    const call = '__pe_abstract(' + args;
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

// The distinct source strings of the `__abstract` calls in first-evaluation
// order, by running the reduced script once with a recording `__abstract`.
// (An abstract value is one value per source: a call inside a function that
// runs again gets the same one.)
function abstractSources(reduced, runtime) {
  const srcs = [];
  const ctx = vm.createContext({ console: { log() {}, error() {}, warn() {} }, setTimeout, setInterval, clearTimeout, clearInterval, queueMicrotask });
  ctx.global = ctx;
  ctx.__pe_abstract = abstractValues(ctx, (s) => {
    if (!srcs.includes(s)) srcs.push(s);
  });
  try {
    vm.runInContext(runtime.join('\n') + '\n' + reduced + '\n;inspect();', ctx, { timeout: 5000 });
  } catch (e) {
    return { error: String((e && e.message) || e) };
  }
  return { srcs };
}

// `__pe_abstract(type, src)` in `ctx`: an abstract value is its source
// evaluated (in the global scope, when first asked for), one value per
// source. With a template in place of the type (`__abstract({}, "obj")`, an
// abstract object shaped like it) whose source names nothing yet (the binding
// being defined), the value is the template itself, as the test's fallback is.
function abstractValues(ctx, onNew) {
  const values = new Map();
  return (type, src) => {
    if (typeof type !== 'string' && evalSource(src, ctx) === undefined) return type;
    if (!values.has(src)) {
      if (onNew) onNew(src);
      values.set(src, evalSource(src, ctx));
    }
    return values.get(src);
  };
}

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

// Execution mirrors prepack-revived's scripts/hard-scoreboard.js
// (execInContext): run the code, drain microtasks, call `inspect()`; a
// promise result is awaited (5 s); the value compared is the result followed
// by everything logged to the console. `inspect()` is called a second time
// too (the residual's escaped functions must keep working).
function makeContext() {
  const st = { log: '' };
  const write = (prefix, values) => {
    st.log += '\n' + prefix + values.join('');
  };
  const ctx = vm.createContext({
    setTimeout, setInterval, clearTimeout, clearInterval, queueMicrotask,
    console: { log: (...v) => write('', v), warn: (...v) => write('WARN:', v), error: (...v) => write('ERROR:', v) },
  });
  vm.runInContext('var global = this;\nvar self = this;', ctx);
  return { ctx, st };
}

function drainMicrotasks() {
  if (typeof process._tickCallback === 'function') process._tickCallback();
}

async function settle(result, st) {
  if (result && typeof result.then === 'function') {
    let timer;
    const timeout = new Promise((resolve) => {
      timer = setTimeout(() => resolve({ value: 'Error: inspect() promise timed out', threw: true }), 5000);
    });
    const done = result.then(
      (v) => ({ value: (v + st.log).trim(), threw: false }),
      (e) => ({ value: '' + e, threw: true }),
    );
    const r = await Promise.race([done, timeout]);
    clearTimeout(timer);
    return r;
  }
  return { value: (result + st.log).trim(), threw: false };
}

async function callInspect(ctx, st) {
  let result;
  try {
    result = vm.runInContext('inspect()', ctx, { timeout: 5000 });
    drainMicrotasks();
  } catch (e) {
    return { value: '' + e, threw: true };
  }
  return settle(result, st);
}

async function runPlain(src, runtime) {
  const { ctx, st } = makeContext();
  try {
    vm.runInContext(runtime.join('\n') + '\n' + src, ctx, { timeout: 5000 });
    drainMicrotasks();
  } catch (e) {
    return { first: { value: '' + e, threw: true } };
  }
  const first = await callInspect(ctx, st);
  st.log = '';
  const second = await callInspect(ctx, st);
  return { first, second };
}

// The residual's entry (named __pe_entry, after the script's) runs the script with the inputs; then the test
// calls the residual's `inspect()`.
async function runResidual(residual, srcs, runtime) {
  const { ctx, st } = makeContext();
  ctx.__pe_abstract = abstractValues(ctx);
  try {
    vm.runInContext(runtime.join('\n') + '\n' + residual + '\n;globalThis.__main = __pe_entry;', ctx, { timeout: 5000 });
  } catch (e) {
    return { loaderr: String((e && e.message) || e) };
  }
  try {
    vm.runInContext('__main()', ctx, { timeout: 5000 });
    drainMicrotasks();
  } catch (e) {
    return { first: { value: '' + e, threw: true } };
  }
  const first = await callInspect(ctx, st);
  st.log = '';
  const second = await callInspect(ctx, st);
  return { first, second };
}

// Minified size, as prepack-revived measures it (Babel's compact, minified
// output, from the checkout's own Babel when present); otherwise without
// comments and whitespace.
let babel = null;
try {
  babel = {
    parse: require(require.resolve('@babel/parser', { paths: [root] })).parse,
    generate: require(require.resolve('@babel/generator', { paths: [root] })).default,
  };
} catch (e) {
  babel = null;
}
function size(code) {
  if (babel) {
    try {
      const ast = babel.parse(code, { sourceType: 'script', allowReturnOutsideFunction: true });
      return babel.generate(ast, { comments: false, compact: true, minified: true }).code.length;
    } catch (e) {}
  }
  return code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '').replace(/\s+/g, '').length;
}

const files = walk(hardDir)
  .filter((f) => filters.length === 0 || filters.some((x) => f.includes(x)))
  .sort();
const results = [];
const tmp = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'pphard-'));
(async () => {
for (const file of files) {
  const rel = path.relative(hardDir, file);
  const src = fs.readFileSync(file, 'utf8');
  const mk = markers(src);
  const expected = await runPlain(src, mk.runtime);
  const reduced = reduceAbstracts(src);
  const rec = abstractSources(reduced, mk.runtime);
  if (rec.error) {
    results.push({ test: rel, status: 'SKIP', detail: 'reduced script fails in Node: ' + rec.error });
    continue;
  }
  // The test runs as a script (its top-level declarations are globals),
  // then an empty entry.
  const wrapped = reduced + '\nfunction __pe_entry() {}\n';
  const wfile = path.join(tmp, rel.replace(/[\/]/g, '__'));
  fs.writeFileSync(wfile, wrapped);
  // (Wall time of the specializer process, startup included.)
  const t0 = process.hrtime.bigint();
  const r = spawnSync(bin, ['--js', '--entry', '__pe_entry', wfile], { encoding: 'utf8', timeout: 60000 });
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  if (r.status !== 0) {
    const err = ((r.stderr || '') + (r.error ? String(r.error) : '')).trim().split('\n').filter((l) => l && !l.startsWith('note:'));
    const last = err[err.length - 1] || 'exit ' + r.status;
    const panicked = /panicked/.test(r.stderr || '') || r.signal || r.error;
    results.push({ test: rel, status: panicked ? 'CRASH' : 'UNSUPPORTED', detail: last.slice(0, 200), ms });
    continue;
  }
  const residual = r.stdout.replace(/^--- residual as JavaScript.*\n/, '');
  const got = await runResidual(residual, rec.srcs, mk.runtime);
  let status = 'PASS';
  let detail = '';
  if (got.loaderr) {
    status = 'CRASH';
    detail = 'residual failed to load: ' + got.loaderr;
  } else if (expected.first.value !== got.first.value) {
    status = 'WRONG';
    detail = `expected ${JSON.stringify(expected.first.value.slice(0, 70))}, got ${JSON.stringify(got.first.value.slice(0, 70))}`;
    // (PPH_FULL=1: the whole of both values.)
    if (process.env.PPH_FULL) console.error(`--- ${rel}\nexpected: ${expected.first.value}\ngot:      ${got.first.value}`);
  } else if (expected.second && got.second && expected.second.value !== got.second.value) {
    status = 'WRONG';
    detail = `second inspect(): expected ${JSON.stringify(expected.second.value.slice(0, 60))}, got ${JSON.stringify(got.second.value.slice(0, 60))}`;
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
  results.push({ test: rel, status, detail, ms });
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
const times = results.filter((r) => r.ms !== undefined).map((r) => r.ms).sort((a, b) => a - b);
if (times.length > 0) {
  const at = (q) => times[Math.min(times.length - 1, Math.floor(q * times.length))].toFixed(1);
  const total = times.reduce((a, b) => a + b, 0);
  console.log(`\nspecializer wall time (${times.length} runs): total ${(total / 1000).toFixed(2)} s, median ${at(0.5)} ms, p90 ${at(0.9)} ms, max ${at(1)} ms`);
}
console.log(
  '\n' + ['PASS', 'BLOAT', 'WRONG', 'CRASH', 'UNSUPPORTED', 'SKIP'].map((k) => `${k} ${counts[k] || 0}`).join('  ') + `  (of ${results.length})`,
);
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(results, null, 2));
// A test's timers (setInterval in its context) would keep Node running.
process.exit(0);
})();
