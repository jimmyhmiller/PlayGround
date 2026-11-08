// React's rendering, as code the specializer runs (`--react`: see the
// engine's `js/react.rs`). Appended to the program; nothing else calls these.
//
// A component tree root's residual function is `__pe_react_render`'s code:
// the root's code runs on the props (and legacy context) React passes it,
// then the elements it returns are rendered as far as the specializer can:
// an element of a function component with neither key nor ref is what that
// component returns for its props (React's contract), any other element
// keeps its type and has its children rendered so. The decisions
// (`__pe_react_is_element`, ...) are the specializer's, and static: a value
// not known to be what one asks is left as it is, for React to render.
//
// The decisions' own bodies are what they mean for a value the specializer
// knows nothing of, should one ever run.

function __pe_react_render(props, context) {
  "use strict";
  var tree = __pe_react_root(props, context);
  return __pe_react_is_static(tree) ? __pe_react_reconcile(tree, 0, null) : tree;
}

// (A root of at most one parameter: React's legacy context is not passed on.)
function __pe_react_render1(props) {
  "use strict";
  var tree = __pe_react_root(props);
  return __pe_react_is_static(tree) ? __pe_react_reconcile(tree, 0, null) : tree;
}

// A class's `render` (`this` the instance React renders).
function __pe_react_render_method() {
  "use strict";
  var tree = __pe_react_root_method();
  return __pe_react_is_static(tree) ? __pe_react_reconcile(tree, 0, null) : tree;
}

// `node` an element or array of the specializer's (`__pe_react_is_static`),
// in slot `slot` of its parent's children (a lone child is slot 0, as React
// reconciles it with the first of an array). `env`: the values of the
// contexts the Providers rendered here above it give (`{context, value,
// next}`, innermost first), or `null`.
function __pe_react_reconcile(node, slot, env) {
  "use strict";
  // (A choice of two: each side rendered on the path its condition takes.)
  if (__pe_react_is_choice(node)) {
    if (__pe_react_choice_cond(node)) return __pe_react_reconcile_any(__pe_react_choice_side(node, true), slot, env);
    return __pe_react_reconcile_any(__pe_react_choice_side(node, false), slot, env);
  }
  if (__pe_react_is_array(node)) {
    return __pe_react_items(node, 0, [], env);
  }
  if (__pe_react_inlinable(node)) {
    // (As React renders it: its function called with its props, no `this`;
    // or a simple class's `render` on an instance.)
    var rendered = __pe_react_render_now(node);
    if (!__pe_react_renderable(rendered, node)) return node;
    // (Keyed for the component and its slot: what another component renders
    // there is another element to React, and siblings keep apart.)
    return __pe_react_keyed(__pe_react_is_static(rendered) ? __pe_react_reconcile(rendered, slot, env) : rendered, node, slot);
  }
  // A context's Provider: its children rendered with its value for that
  // context. (It stays: what is not rendered here below it reads it.)
  var provided = __pe_react_provider_of(node);
  if (provided !== false) {
    if (!__pe_react_has_children(node)) return node;
    var inner = { context: provided, value: node.props.value, next: env };
    var within = node.props.children;
    var done = __pe_react_is_static(within) ? __pe_react_reconcile(within, 0, inner) : within;
    // (Nothing left below it that reads a context at runtime: it goes.)
    return __pe_react_needs_no_context(done) ? done : __pe_react_with_children(node, done);
  }
  // A context's Consumer under a Provider of it rendered here: what its
  // render prop returns for that Provider's value (React calls it with no
  // `this`), keyed for the context and its slot.
  var consumed = __pe_react_consumer_of(node);
  if (consumed !== false) {
    var found = __pe_react_find(env, consumed);
    var render = node.props.children;
    if (found === null || !__pe_react_is_known_fn(render)) return node;
    var out = render(found.value);
    if (!__pe_react_consumable(out, node)) return node;
    return __pe_react_keyed(__pe_react_is_static(out) ? __pe_react_reconcile(out, slot, env) : out, node, slot);
  }
  if (!__pe_react_has_children(node)) return node;
  var children = node.props.children;
  return __pe_react_with_children(node, __pe_react_is_static(children) ? __pe_react_reconcile(children, 0, env) : children);
}

// The innermost entry of `env` for `context`, or `null`.
function __pe_react_find(env, context) {
  "use strict";
  if (env === null) return null;
  if (env.context === context) return env;
  return __pe_react_find(env.next, context);
}

// The children of array `node` from `i` on, rendered into `out`. (A
// recursion on a static index, not a loop: under dynamic control a loop is
// generalized, its array made the runtime's.)
function __pe_react_items(node, i, out, env) {
  "use strict";
  if (i >= node.length) return out;
  var child = node[i];
  out[i] = __pe_react_is_static(child) ? __pe_react_reconcile(child, i, env) : child;
  return __pe_react_items(node, i + 1, out, env);
}

// `value` rendered when it is the specializer's (`__pe_react_is_static`).
function __pe_react_reconcile_any(value, slot, env) {
  "use strict";
  return __pe_react_is_static(value) ? __pe_react_reconcile(value, slot, env) : value;
}

function __pe_react_root() {
  "use strict";
  throw new Error("__pe_react_root runs only as the specializer's");
}

function __pe_react_root_method() {
  "use strict";
  throw new Error("__pe_react_root_method runs only as the specializer's");
}

function __pe_react_is_array(node) {
  "use strict";
  return false;
}

function __pe_react_is_static(node) {
  "use strict";
  return false;
}

function __pe_react_inlinable(node) {
  "use strict";
  return false;
}

function __pe_react_renderable(value) {
  "use strict";
  return false;
}

function __pe_react_keyed(rendered, node, slot) {
  "use strict";
  return rendered;
}

// Whether `parent` is React's `Component` (or `PureComponent`) as the
// specializer knows it: a class extending it is then modeled (see
// `lower_class`).
function __pe_react_extends_component(parent) {
  "use strict";
  throw new Error("__pe_react_extends_component runs only as the specializer's");
}

function __pe_react_render_now(node) {
  "use strict";
  throw new Error("__pe_react_render_now runs only as the specializer's");
}

function __pe_react_is_choice(node) {
  "use strict";
  return false;
}

function __pe_react_choice_cond(node) {
  "use strict";
  throw new Error("__pe_react_choice_cond runs only as the specializer's");
}

function __pe_react_choice_side(node, side) {
  "use strict";
  throw new Error("__pe_react_choice_side runs only as the specializer's");
}

// The context (its id) whose Provider `node` is an element of, else false.
function __pe_react_provider_of(node) {
  "use strict";
  return false;
}

// The context (its id) whose Consumer `node` is an element of and that may
// be rendered in place in this root, else false.
function __pe_react_consumer_of(node) {
  "use strict";
  return false;
}

// Whether `value` is one element, or a primitive, that nothing below reads
// a context at runtime from: host elements and fragments all the way down.
function __pe_react_needs_no_context(value) {
  "use strict";
  return false;
}

// Whether `value` is a function whose code the specializer knows.
function __pe_react_is_known_fn(value) {
  "use strict";
  return false;
}

// Whether what a Consumer's render prop returned (`value`) renders in place
// of the Consumer (`node`); see `__pe_react_renderable`.
function __pe_react_consumable(value, node) {
  "use strict";
  return false;
}

function __pe_react_has_children(node) {
  "use strict";
  return false;
}

function __pe_react_with_children(node, children) {
  "use strict";
  return node;
}
