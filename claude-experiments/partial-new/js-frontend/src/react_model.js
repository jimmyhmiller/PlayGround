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
  return __pe_react_is_static(tree) ? __pe_react_reconcile(tree, 0) : tree;
}

// (A root of at most one parameter: React's legacy context is not passed on.)
function __pe_react_render1(props) {
  "use strict";
  var tree = __pe_react_root(props);
  return __pe_react_is_static(tree) ? __pe_react_reconcile(tree, 0) : tree;
}

// A class's `render` (`this` the instance React renders).
function __pe_react_render_method() {
  "use strict";
  var tree = __pe_react_root_method();
  return __pe_react_is_static(tree) ? __pe_react_reconcile(tree, 0) : tree;
}

// `node` an element or array of the specializer's (`__pe_react_is_static`),
// in slot `slot` of its parent's children (a lone child is slot 0, as React
// reconciles it with the first of an array).
function __pe_react_reconcile(node, slot) {
  "use strict";
  if (__pe_react_is_array(node)) {
    return __pe_react_items(node, 0, []);
  }
  if (__pe_react_inlinable(node)) {
    // (Called as React calls it: with no `this`.)
    var type = node.type;
    var rendered = type(node.props);
    if (!__pe_react_renderable(rendered, node)) return node;
    // (Keyed for the component and its slot: what another component renders
    // there is another element to React, and siblings keep apart.)
    return __pe_react_keyed(__pe_react_is_static(rendered) ? __pe_react_reconcile(rendered, slot) : rendered, node, slot);
  }
  if (!__pe_react_has_children(node)) return node;
  var children = node.props.children;
  return __pe_react_with_children(node, __pe_react_is_static(children) ? __pe_react_reconcile(children, 0) : children);
}

// The children of array `node` from `i` on, rendered into `out`. (A
// recursion on a static index, not a loop: under dynamic control a loop is
// generalized, its array made the runtime's.)
function __pe_react_items(node, i, out) {
  "use strict";
  if (i >= node.length) return out;
  var child = node[i];
  out[i] = __pe_react_is_static(child) ? __pe_react_reconcile(child, i) : child;
  return __pe_react_items(node, i + 1, out);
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

function __pe_react_has_children(node) {
  "use strict";
  return false;
}

function __pe_react_with_children(node, children) {
  "use strict";
  return node;
}
