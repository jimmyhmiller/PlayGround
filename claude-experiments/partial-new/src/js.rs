//! A JS-subset partial evaluator with objects, arrays, and closures.
//!
//! The memory model is a **precise abstract heap of partially-static objects**
//! (partial escape analysis). Every tracked object/array/closure has a static
//! identity; references are `Ref(addr)` into the abstract heap, so aliasing and
//! mutation among static objects is exact. Objects consumed entirely at
//! specialization time are scalar-replaced away (they never appear in the
//! residual); a dynamic *primitive* stored in them residualizes.
//!
//! This is what makes the Futamura projection compelling on JS: an interpreter
//! whose AST is a static object tree specializes to compiled code, the objects,
//! property dispatch, and the interpreter itself all vanish.
//!
//! Scope of this subset:
//!   * Values: number (i64 here; full f64/NaN semantics deferred), string,
//!     boolean, undefined, and heap refs (object / array / closure).
//!   * Static object/array/closure structure folds; dynamic primitives
//!     residualize. Calls whose arguments are static (including static object
//!     refs) inline; closures capturing static values inline.
//!   * Out of scope (clear errors, not silent): an object/array/closure
//!     escaping into the residual as a runtime value; a dynamic property key or
//!     array index; dynamic-depth recursion (use `fun`).

use crate::jsnum::JsNum;
/// Whether the environment variable `name` is set (looked up once per use:
/// the specializer checks its debugging switches on every step).
macro_rules! env_flag {
    ($name:literal) => {{
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| std::env::var_os($name).is_some())
    }};
}

use std::collections::HashMap;

use crate::engine::{Client, Step};
use crate::facts::Info;
use crate::residual::{BlockId, Program, Terminator};
use std::cell::RefCell;

/// React as a model the specializer relies on (`Js::set_react`, `--react`).
mod react;

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

// The enums below describe the full JS-subset language surface; the demos do
// not exercise every form (e.g. `!==`, `Bool`/`Undefined` literals), so we
// allow the unused variants rather than trim the language.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bop {
    Add,
    Sub,
    Mul,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,  // ===
    Ne,  // !==
    // Bitwise / shift. JS evaluates these with 32-bit integer semantics
    // (`ToInt32`/`ToUint32`), so they fold to constants on static integers,
    // which is essential for specializing bytecode interpreters whose dispatch
    // is `switch (pc & mask)`.
    BitAnd, // &
    BitOr,  // |
    BitXor, // ^
    Shl,    // <<
    Shr,    // >>  (arithmetic / sign-propagating)
    UShr,   // >>> (logical / zero-fill)
}

impl Bop {
    fn sym(self) -> &'static str {
        match self {
            Bop::Add => "+",
            Bop::Sub => "-",
            Bop::Mul => "*",
            Bop::Lt => "<",
            Bop::Le => "<=",
            Bop::Gt => ">",
            Bop::Ge => ">=",
            Bop::Eq => "===",
            Bop::Ne => "!==",
            Bop::BitAnd => "&",
            Bop::BitOr => "|",
            Bop::BitXor => "^",
            Bop::Shl => "<<",
            Bop::Shr => ">>",
            Bop::UShr => ">>>",
        }
    }
}

// ---------------------------------------------------------------------------
// Source AST
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum Expr {
    Num(JsNum),
    Str(String),
    /// A BigInt literal (its decimal digits): a runtime value here, as no
    /// BigInt arithmetic is modeled.
    BigInt(String),
    /// A function the specializer runs as is (its source text, an
    /// expression): each evaluation a new function object, called at
    /// runtime (a function with a direct `eval` of code it cannot see).
    /// With the globals it names.
    Verbatim(String, Vec<String>),
    /// The class `e` evaluates to, just defined: remembered as its
    /// definition left it (`Instr::MarkClass`); its value is the class.
    MarkClass(Box<Expr>),
    Bool(bool),
    Undefined,
    Null,
    This,                             // `this` — sound only in a non-inlined (residual) function
    Var(usize),                       // local slot
    Bin(Bop, Box<Expr>, Box<Expr>),
    Object(Vec<(String, Expr)>),      // { k: e, ... }
    Array(Vec<Expr>),
    Get(Box<Expr>, String),           // e.k
    Index(Box<Expr>, Box<Expr>),      // e[i]
    Func(usize),                      // reference a global function as a value
    Closure(usize, Vec<Expr>),        // make closure of function #fid capturing these
    Call(Box<Expr>, Vec<Expr>),       // callee(args); a `Get`/`Index` callee is a method call
    /// A plain call (`this` undefined) even when the callee expression is a
    /// property read: the lowerer reads a boxed variable as `cell.value`, and
    /// calling that variable must not pass the cell as `this`.
    CallPlain(Box<Expr>, Vec<Expr>),
    New(Box<Expr>, Vec<Expr>),        // new callee(args) — passes through as a residual
    /// An operation the evaluator does not model (e.g. `/`, `%`, `&&`, `~`).
    /// The operands are still specialized; the operation itself passes through
    /// verbatim into the residual. Must be a *pure* operation over *primitive*
    /// operands (a heap reference reaching one is a hard error). `op` is the
    /// JS operator token; arity is encoded by `args.len()` (1 = prefix unary,
    /// 2 = infix, 3 = `?:`).
    Opaque(String, Vec<Expr>),
    /// A free identifier the evaluator has no binding for (e.g. `Math`,
    /// `parseInt`, `console`). It is treated as an opaque runtime global and
    /// passes through into the residual verbatim.
    Global(String),
    /// `place++` / `++place` / `place--` / `--place` used for its *value*. The
    /// place is read, written back as `place ± 1`, and the expression yields the
    /// old value (postfix) or the new value (prefix). The place (and any index)
    /// must be a *pure*, re-evaluable expression (a `Var`, or a `Get`/`Index`
    /// chain over pure bases): it is evaluated more than once, so a call/`new`/
    /// closure inside it is rejected at compile time.
    Update { place: Box<Expr>, op: Bop, prefix: bool },
    /// Run the statements, then evaluate the expression (its value is the
    /// result). Lets the lowerer express constructs that need statements in
    /// expression position (a class expression, destructuring).
    Seq(Vec<Stmt>, Box<Expr>),
    /// Evaluate the object, then apply the property definitions in order;
    /// the value is the object. Object literals with methods, accessors,
    /// computed keys, spread or `__proto__`, and class bodies, lower to this.
    DefineProps(Box<Expr>, Vec<PropDef>),
    /// `Object.getPrototypeOf(e)` (for `super.m` lookups and `extends`).
    ProtoOf(Box<Expr>),
    /// `super(args)` in a derived constructor, with the parent constructor
    /// given explicitly. Binds and yields `this`.
    SuperCall(Box<Expr>, Vec<Expr>),
    /// `super(...args)` with the arguments as an array (a derived class's
    /// default constructor forwards its `arguments`).
    SuperCallSpread(Box<Expr>, Box<Expr>),
    /// `new.target`.
    NewTarget,
    /// `GetIterator(e)`: `e[Symbol.iterator]()` (arrays and strings get a
    /// modeled iterator that folds).
    GetIter(Box<Expr>),
    /// `delete obj[key]` for its value (whether the property is gone).
    DeleteValue(Box<Expr>, Box<Expr>),
    /// `IteratorClose(it)`: call `it.return()` if the iterator has one (a
    /// loop or pattern that stops before the iterator is done).
    IterClose(Box<Expr>),
    /// `yield e` in a generator: suspend with `e`; the value is what the
    /// resuming `next(v)` passes.
    Yield(Box<Expr>),
    /// `await e` in an async function (whose body only ever runs as a residual
    /// function): the value is what the awaited promise settles to.
    Await(Box<Expr>),
    /// A regular expression literal `/source/flags` (a new object each time).
    Regex(String, String),
}

/// A property key in a definition: static, or computed at runtime.
#[derive(Clone, Debug)]
pub enum PropKey {
    Static(String),
    Computed(Expr),
}

/// One property definition of `Expr::DefineProps`.
#[derive(Clone, Debug)]
pub enum PropDef {
    /// Define a data property (`CreateDataProperty`, not assignment: no
    /// setter runs) with the given attribute bits.
    Data { key: PropKey, value: Expr, attrs: u8 },
    /// Define (or extend) an accessor property with a getter or setter.
    Accessor { key: PropKey, getter: bool, func: Expr, attrs: u8 },
    /// `...e`: copy `e`'s own enumerable properties as data properties.
    Spread(Expr),
    /// `__proto__: e` in a literal: set the prototype if `e` is an object or
    /// `null` (anything else is ignored).
    Proto(Expr),
}

/// Property attribute bits for `PropDef` (`[[Enumerable]]`, `[[Writable]]`,
/// `[[Configurable]]`).
pub const ATTR_ENUMERABLE: u8 = ENUMERABLE;
pub const ATTR_WRITABLE: u8 = WRITABLE;
pub const ATTR_CONFIGURABLE: u8 = CONFIGURABLE;

pub fn num(n: i64) -> Expr {
    Expr::Num(JsNum::int(n))
}
pub fn str_(s: &str) -> Expr {
    Expr::Str(s.to_string())
}
pub fn var(slot: usize) -> Expr {
    Expr::Var(slot)
}
pub fn bin(op: Bop, a: Expr, b: Expr) -> Expr {
    Expr::Bin(op, Box::new(a), Box::new(b))
}
pub fn obj(fields: Vec<(&str, Expr)>) -> Expr {
    Expr::Object(fields.into_iter().map(|(k, e)| (k.to_string(), e)).collect())
}
pub fn arr(es: Vec<Expr>) -> Expr {
    Expr::Array(es)
}
pub fn get(e: Expr, k: &str) -> Expr {
    Expr::Get(Box::new(e), k.to_string())
}
pub fn index(e: Expr, i: Expr) -> Expr {
    Expr::Index(Box::new(e), Box::new(i))
}
pub fn func(fid: usize) -> Expr {
    Expr::Func(fid)
}
pub fn closure(fid: usize, caps: Vec<Expr>) -> Expr {
    Expr::Closure(fid, caps)
}
pub fn call(callee: Expr, args: Vec<Expr>) -> Expr {
    Expr::Call(Box::new(callee), args)
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum Stmt {
    Let(usize, Expr),
    Set(usize, Expr),
    SetProp(Expr, String, Expr),  // o.k = v
    SetIndex(Expr, Expr, Expr),   // arr[i] = v
    DeleteProp(Expr, String),     // delete o.k
    DeleteIndex(Expr, Expr),      // delete arr[i]
    SetGlobal(String, Expr),      // name = v  (assignment to an undeclared/global name)
    Push(Expr, Expr),             // arr.push(v)
    Return(Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    /// `for (...; cond; update) { body }`. Kept distinct from `While` so
    /// `continue` runs `update` before re-testing `cond` (the init is emitted
    /// before this statement).
    For { cond: Expr, body: Vec<Stmt>, update: Vec<Stmt> },
    /// Skip to the next iteration of the innermost enclosing loop.
    Continue,
    /// `switch (disc) { clauses }`. Real JS semantics: the discriminant is
    /// evaluated once, the first `case` strictly-equal (`===`) to it becomes the
    /// entry point, and execution falls through subsequent clauses until a
    /// `break` or the end. `default` may appear in any position.
    Switch(Expr, Vec<Clause>),
    /// Exit the innermost enclosing `switch` (or `while`).
    Break,
    /// `break label`: exit the `n`-th enclosing breakable statement (0 is the
    /// innermost; loops, switches and labeled blocks count).
    BreakOuter(usize),
    /// `continue label`: continue the `n`-th enclosing loop (0 innermost).
    ContinueOuter(usize),
    /// A labeled block: a `break` target that runs once.
    BreakableBlock(Vec<Stmt>),
    /// `throw expr` — transfer control to the nearest enclosing `catch`,
    /// unwinding inlined call frames, binding the value to the catch parameter.
    Throw(Expr),
    /// The local `slot` holds a value of one of the types `mask` (`facts`
    /// bits) from here on: a trusted TypeScript annotation. Nothing runs.
    AssumeType(usize, u16),
    /// The function's `return eval(...)` (see the frontend's
    /// `rerun_eval_ok`): nothing the program can see has happened in this
    /// call, which is made again at runtime, with the same `this` and
    /// arguments, as the function's own source; its value is returned.
    RerunAtRuntime,
    /// The local `slot` holds the cell of a captured variable that nothing
    /// assigns from here on (a `let`/`const` just initialized that no code
    /// assigns): its value is final. Nothing runs.
    FinalCell(usize),
    /// `try { body } catch (e?) { handler }`. Exceptions are modeled as control
    /// flow: a `throw` reached during specialization becomes a jump to the
    /// catch. `finally` is not yet modeled.
    Try { body: Vec<Stmt>, catch_slot: Option<usize>, catch_body: Vec<Stmt> },
    /// `try { body } finally { finally_body }` kept as a native JS `finally`:
    /// only in a generator, around a `yield` (a consumer's `return()` at that
    /// `yield` runs the `finally`, which the completion-record lowering used
    /// for every other `finally` cannot see). Generators with a `try` always
    /// run as residual functions, where this becomes a residual `try` with a
    /// `finally`.
    TryFinally { body: Vec<Stmt>, finally_body: Vec<Stmt> },
    ExprStmt(Expr),
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum Clause {
    Case(Expr, Vec<Stmt>),
    Default(Vec<Stmt>),
}

pub struct FuncDef {
    pub name: &'static str,
    /// total slots = captured ++ params ++ locals
    pub nslots: usize,
    /// how many leading slots are captured (filled from the closure)
    pub ncaptured: usize,
    /// how many slots after captures are parameters
    pub nparams: usize,
    /// The function's `length`: its parameters before the first one with a
    /// default value or a rest parameter (ExpectedArgumentCount).
    pub length: usize,
    #[allow(dead_code)] // documentation for demo readers
    pub slot_names: Vec<&'static str>,
    /// If this function references `arguments`, the slot the lowerer reserved
    /// for it. The engine fills it with an array of the actual call arguments on
    /// the inline path (`arguments.length` / `arguments[i]` then read it).
    pub arguments_slot: Option<usize>,
    /// The parameters alias the elements of `arguments` (a sloppy function
    /// with simple parameters; the lowerer reads and writes them through the
    /// arguments object): deleting or redefining a mapped element would
    /// break that, so it is a hard error.
    pub mapped_arguments: bool,
    /// For the body of a whole script: its top-level declarations, (name,
    /// lexical), which the residual declares at its own top level (the
    /// specialized code writes them as globals).
    pub script_globals: Vec<(String, bool)>,
    /// For the body of a whole script: its entry function's name, which the
    /// residual's entry takes (the script defines no global of that name, so
    /// the two cannot collide).
    pub script_entry: Option<String>,
    /// A class constructor whose class the residual may emit from its
    /// source when the class is as its definition left it (see
    /// `Instr::MarkClass`): the source is passed these of its captures, in
    /// order (the variables it names, see `RExpr::ClassSrc`).
    pub class_source: Option<ClassSourceCaps>,
    /// Per capture: it is a variable's `{value}` cell (made by the
    /// lowering; reading its `value` runs nothing and cannot throw).
    pub cell_captures: Vec<bool>,
    /// For a class's constructor: the methods its definition gives its
    /// prototype, by name (a static name), and their functions.
    pub proto_methods: Vec<(String, usize)>,
    /// How the function uses its own `this`: `Some(names)` when every use
    /// reads `this.<name>` (a static name, never written, `this` never
    /// passed on), else `None` (or not known).
    pub this_reads: Option<Vec<String>>,
    /// A function whose body is only `x.apply(this, arguments)`, `x` its
    /// capture at this index: it constructs as `x` does (an ES5 class's
    /// constructor calling its parent's).
    pub this_forward: Option<usize>,
    pub kind: FnKind,
    /// An async function (or async arrow or method): calls of it are never
    /// inlined, its body is a residual `async` function.
    pub is_async: bool,
    /// Strict-mode code (a `"use strict"` directive, or a class body): `this`
    /// is passed as is. In sloppy code an `undefined`/`null` `this` becomes
    /// the global object.
    pub strict: bool,
    pub body: Vec<Stmt>,
}

/// What kind of function a `FuncDef` is, which decides how it binds `this`
/// and whether `new` may call it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FnKind {
    /// A `function` declaration or expression: `this` from the call, may be
    /// constructed (`new`), has a `prototype` object.
    Normal,
    /// An arrow function: `this` is lexical (the lowerer captures it), cannot
    /// be constructed, has no `prototype`.
    Arrow,
    /// A method, getter or setter (object literal or class body): `this` from
    /// the call, cannot be constructed, has no `prototype`.
    Method,
    /// A class constructor: may only be called with `new`; `derived` when the
    /// class has an `extends` clause (then `this` is bound by `super(...)`).
    ClassCtor { derived: bool },
    /// A generator function (`function*`): a call creates a generator object
    /// holding the suspended activation; `next()` runs it to the next `yield`.
    Generator,
}

// ---------------------------------------------------------------------------
// Bytecode
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Instr {
    PushNum(JsNum),
    PushStr(String),
    /// Push the BigInt literal with these decimal digits (a runtime value).
    PushBigInt(String),
    PushVerbatim(String, Vec<String>),
    PushBool(bool),
    PushUndef,
    PushNull,
    PushThis,
    Load(usize),
    Store(usize),
    /// Duplicate the top of the operand stack. Used to compile short-circuit
    /// `&&`/`||`: the left value is both tested and (on the short-circuit path)
    /// kept as the result. Duplicating copies the abstract *value* (an effectful
    /// operand has already run and been bound to a temp), so no effect repeats.
    Dup,
    /// Bind the top-of-stack value to a fresh residual temp if it is dynamic, so
    /// it is stable across a following effect. Used for the result of a *postfix*
    /// `x++` whose place residualizes: the old value must be captured before the
    /// write, otherwise the residual re-reads the (already-incremented) place.
    Snapshot,
    /// Peek at a class just defined (its constructor on top) and remember
    /// its objects as its definition left them (see `Js::class_snapshots`).
    MarkClass,
    Bin(Bop),
    NewObject(Vec<String>),
    NewArray(usize),
    GetProp(String),
    SetPropOp(String),
    SetIndexOp,
    DeletePropOp(String),
    DeleteIndexOp,
    /// `[obj, key] -> [bool]`: `delete obj[key]` for its value.
    DeleteValue,
    SetGlobalOp(String),
    PushArr,
    /// Coercibility check on the receiver of a method call / `push` that is on
    /// top of the operand stack: if the receiver is `null`/`undefined` the member
    /// access (`recv.key`) throws HERE — before the call's arguments are
    /// evaluated. JS evaluates a call's callee (including the member access that
    /// can throw) before its arguments, but the residual evaluates an impure
    /// argument's side effects eagerly (as a preceding statement), which would
    /// move them ahead of the receiver-throw. Emitted by `compile` only when an
    /// argument is impure (a pure argument stays an in-place sub-expression of
    /// the call, so no reordering is possible and no check is needed). Peeks the
    /// receiver, never pops it. `key` is the member name, used to build the
    /// faithful guard expression `recv.key`.
    ChkCoercible(String),
    GetIndex,
    PushFunc(usize),
    MakeClosure(usize, usize), // fid, ncaptures
    Call(usize),               // nargs
    /// `[obj, key, val] -> [obj]`: define a data property (see `PropDef`).
    DefineProp { attrs: u8 },
    /// `[obj, key, fn] -> [obj]`: define a getter or setter.
    DefineAccessor { getter: bool, attrs: u8 },
    /// `[obj, src] -> [obj]`: copy `src`'s own enumerable properties.
    CopyProps,
    /// `[obj, proto] -> [obj]`: set the prototype (object or `null`; other
    /// values are ignored, as `__proto__: v` in a literal does).
    SetProto,
    /// `[obj] -> [proto]`: `Object.getPrototypeOf(obj)`.
    GetProto,
    /// `[parent, args...] -> [this]`: `super(args)`.
    SuperCall(usize),
    /// `[parent, argsArray] -> [this]`: `super(...args)`.
    SuperCallSpread,
    /// `[] -> [new.target]`.
    PushNewTarget,
    /// `[v] -> [iterator]`: `GetIterator(v)`.
    GetIter,
    /// `[iterator] -> []`: `IteratorClose`.
    IterClose,
    /// `[v] -> [received]`: suspend the generator activation with `v`.
    Yield,
    /// `[v] -> [settled]`: `await v` (a residual async function's body).
    Await,
    /// `[] -> [regexp]`: a fresh `RegExp` object.
    NewRegExp { source: String, flags: String },
    /// `recv.m(args)`: pops the args, the method value and the receiver below
    /// it (pushed by `Dup` before the member read), and calls with
    /// `this = recv`.
    CallMethod(usize),
    NewOp(usize),              // new callee(args), nargs — pops args then callee
    /// Begin a try region. `catch_pc` is where the catch starts, `body_end` is
    /// the `PopHandler` pc (normal-completion boundary of the body), and `end` is
    /// the pc just past the catch (the join after the whole try). The latter two
    /// bound the body/catch sub-programs when a try must residualize.
    PushHandler { catch_pc: usize, exc_slot: Option<usize>, body_end: usize, end: usize },
    /// A native `try { body } finally { .. }` region (see `Stmt::TryFinally`):
    /// the body runs to `body_end`, the finally from there to `end`.
    TryFinally { body_end: usize, end: usize },
    PopHandler,                // end a try region (normal completion)
    Throw,                     // pop a value and unwind to the nearest handler
    PushGlobal(String),        // push an opaque runtime global by name
    OpaqueOp { op: String, arity: usize }, // unmodeled pure op over `arity` operands
    Jmp(usize),
    JmpIfFalsy(usize),
    Ret,
    Pop,
    /// `[] -> []`: see `Stmt::AssumeType`.
    AssumeType(usize, u16),
    /// `[] -> []`: see `Stmt::FinalCell`.
    FinalCell(usize),
    /// `[] -> (returns)`: see `Stmt::RerunAtRuntime`.
    RerunAtRuntime,
}

// ---------------------------------------------------------------------------
// Residual IR (primitives only; objects fold away)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RExpr {
    Num(JsNum),
    Str(String),
    Bool(bool),
    Undef,
    Null,
    This,
    Var(usize),
    Bin(Bop, Box<RExpr>, Box<RExpr>),
    /// Read element `index` of a residual (escaped) array variable.
    Index(Box<RExpr>, Box<RExpr>),
    /// An unmodeled pure operation passed through verbatim (e.g. `/`, `&&`,
    /// `~`). `op` is the JS operator token; `args.len()` gives the arity
    /// (1 = prefix unary, 2 = infix, 3 = `?:`). The Rust interpreters cannot
    /// evaluate these (that is the point); such programs are validated by Node.
    Opaque(String, Vec<RExpr>),
    /// A free runtime global by name (e.g. `Math`, `parseInt`).
    Global(String),
    /// Property read on a runtime value: `base.key`.
    Get(Box<RExpr>, String),
    /// A call of a runtime (unmodeled) callee. To keep effects single-evaluated
    /// and in program order, this only ever appears as the rhs of an `Op::Eval`;
    /// the call's value is then referenced as that variable.
    Call(Box<RExpr>, Vec<RExpr>),
    /// `new callee(args)` — like `Call`, only ever the rhs of an `Op::Eval`.
    New(Box<RExpr>, Vec<RExpr>),
    /// A reference to a generated residual function with its captured values
    /// bound: renders as `__rf{rfid}.bind(null, caps...)` (or `__rf{rfid}` when
    /// there are no captures).
    FnRef { rfid: usize, caps: Vec<RExpr> },
    /// A method access (`recv.m` / `recv[i]`) that has been snapshotted by the
    /// freeze pass while pending as a CALLEE on the operand stack. `func` is the
    /// snapshotted method *value* (a frozen temp), `recv` the snapshotted
    /// receiver. As a plain value it decays to `func` (JS detaches `this` once a
    /// method is read into a value); as a call callee, `do_call` emits
    /// `func.call(recv, args)`, which preserves BOTH the pre-call snapshot
    /// (`func` was captured before any intervening effect) AND the correct
    /// `this`. Without this, freezing a pending method callee to a bare temp and
    /// calling it would run with `this === undefined` — an over-throw for
    /// `Function.prototype.call`/`.apply`, a wrong `this` for other methods.
    BoundMethod { func: Box<RExpr>, recv: Box<RExpr> },
    /// An array literal `[e, ...]`: only made by `inline::inline_temps`, which
    /// folds a fresh array assigned to a temporary into its single use.
    ArrayLit(Vec<RExpr>),
    /// An object literal `{k: e, ...}` (own data properties, in order): only
    /// made by `inline::inline_temps`, like `ArrayLit`.
    ObjectLit(Vec<(String, RExpr)>),
    /// `yield e` in a residual generator function: its value is what the
    /// runtime `next(v)` passes. Only the rhs of an `Op::Eval` (an effect).
    Yield(Box<RExpr>),
    /// `await e` in a residual async function: its value is what the promise
    /// settles to (other code runs meanwhile). Only the rhs of an `Op::Eval`.
    Await(Box<RExpr>),
    /// A regular expression literal `/pattern/flags` (a fresh RegExp each
    /// evaluation; the pattern as given, escaped when printed).
    RegexLit(String, String),
    /// `delete target` for its value (a `Get` or `Index` target): whether the
    /// property is gone. Only the rhs of an `Op::Eval` (an effect).
    Delete(Box<RExpr>),
    /// A BigInt literal (decimal digits).
    BigInt(String),
    /// An elision in an array literal (`[1, , 3]`): only an element of
    /// `ArrayLit` / `Op::NewArray`.
    Hole,
    /// A function expression's source text, run as is (see `Expr::Verbatim`),
    /// with the globals it names.
    Verbatim(String, Vec<String>),
    /// The class of constructor `fid` made from its source (with `parent`
    /// as its heritage): it is as its definition left it (see
    /// `Instr::MarkClass`).
    /// `keep`: per variable its source names, whether it is passed (one only
    /// the methods `omit` leaves out name is not); `caps` and `unboxed` are
    /// those passed.
    ClassSrc { fid: usize, parent: Option<Box<RExpr>>, caps: Vec<RExpr>, unboxed: Vec<bool>, omit: Vec<String>, keep: Vec<bool> },
    /// A method (`kind` 0), getter (1) or setter (2) a class definition put
    /// on `obj` under `key`: reading it has no effect.
    OwnMember { obj: Box<RExpr>, key: String, kind: u8 },
    /// A fresh function object of a capture-free residual function (its
    /// factory of no captures, called): each evaluation a new object.
    NewFn { rfid: usize },
}

#[derive(Clone, Debug)]
pub enum Op {
    Assign { var: usize, expr: RExpr },
    Return(RExpr),
    /// Construct an object into a residual variable (a materialized escape).
    NewObject { dst: usize, fields: Vec<(String, RExpr)> },
    NewArray { dst: usize, elems: Vec<RExpr> },
    /// Append to a residual (runtime) array value (`arr` is any object
    /// expression: an escaped var, a global, a property chain).
    PushOp { arr: RExpr, val: RExpr },
    /// Write `val` to element `index` of a residual array/object value.
    SetIndex { arr: RExpr, index: RExpr, val: RExpr },
    /// Evaluate a possibly-effectful residual expression (an unmodeled call)
    /// once into `dst`, in program order. The value is referenced as `v{dst}`.
    Eval { dst: usize, expr: RExpr },
    /// Write `val` to property `key` of a residual object value.
    SetProp { obj: RExpr, key: String, val: RExpr },
    /// `delete <obj>.key` on a residual object value.
    DeleteProp { obj: RExpr, key: String },
    /// `delete <arr>[index]` on a residual array/object value.
    DeleteIndex { arr: RExpr, index: RExpr },
    /// `throw expr` that escaped all handlers (an uncaught exception on this path).
    Throw(RExpr),
    /// `name = expr` — write to a runtime global (an undeclared assignment).
    AssignGlobal { name: String, expr: RExpr },
    /// `expr;` — evaluated for its effects, the value unused (made by
    /// `inline::drop_dead_defs` from a definition nothing reads).
    Effect(RExpr),
    /// A residual `try { body } catch (vN?) { catch_body }`. Emitted when a `try`
    /// body cannot fully specialize (it contains an operation that may throw at
    /// runtime), so the catch must run at runtime. `body`/`catch_body` are nested
    /// residual programs; the exception binds to slot `catch_slot`.
    Try {
        body: Program<Op, Cond>,
        catch_slot: Option<usize>,
        catch_body: Program<Op, Cond>,
        /// A native `finally` (a generator's region holding a `yield`, whose
        /// `return()` only a real `finally` sees; see `Stmt::TryFinally`).
        finally_body: Option<Program<Op, Cond>>,
    },
}

#[derive(Clone, Debug)]
pub enum Cond {
    Falsy(RExpr), // the `t` edge is taken when this value is falsy (0)
}

// ---------------------------------------------------------------------------
// Abstract values and heap
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Abs {
    Num(JsNum),
    Str(String),
    Bool(bool),
    Undef,
    Null,
    Dyn(RExpr),
    Ref(usize),
}

impl Abs {
    /// The abstract value of a primitive constant expression.
    fn from_const_rexpr(e: &RExpr) -> Option<Abs> {
        Some(match e {
            RExpr::Num(n) => Abs::Num(*n),
            RExpr::Str(x) => Abs::Str(x.clone()),
            RExpr::Bool(b) => Abs::Bool(*b),
            RExpr::Undef => Abs::Undef,
            RExpr::Null => Abs::Null,
            _ => return None,
        })
    }

    fn is_dynamic(&self) -> bool {
        matches!(self, Abs::Dyn(_))
    }
    /// Convert a *primitive* abstract value to a residual expression. Panics on
    /// a heap reference; use `Js::materialize_value` for escape points.
    fn to_rexpr(&self) -> RExpr {
        match self {
            Abs::Num(n) => RExpr::Num(*n),
            Abs::Str(s) => RExpr::Str(s.clone()),
            Abs::Bool(b) => RExpr::Bool(*b),
            Abs::Undef => RExpr::Undef,
            Abs::Null => RExpr::Null,
            Abs::Dyn(r) => r.clone(),
            Abs::Ref(_) => panic!(
                "a heap reference reached a primitive context (e.g. an arithmetic \
                 operand or a loop-carried object); unsupported in this subset"
            ),
        }
    }
    /// JS-ish truthiness for statics; None if it must be decided at runtime.
    fn truthy(&self) -> Option<bool> {
        match self {
            Abs::Num(n) => Some(n.truthy()),
            Abs::Str(s) => Some(!s.is_empty()),
            Abs::Bool(b) => Some(*b),
            Abs::Undef => Some(false),
            Abs::Null => Some(false),
            Abs::Ref(_) => Some(true),
            Abs::Dyn(_) => None,
        }
    }
}

/// Property attribute bits (`[[Enumerable]]`, `[[Writable]]`, `[[Configurable]]`).
const ENUMERABLE: u8 = 1;
const WRITABLE: u8 = 2;
const CONFIGURABLE: u8 = 4;
/// The attributes of a property created by assignment or an object literal.
const DEFAULT_ATTRS: u8 = ENUMERABLE | WRITABLE | CONFIGURABLE;

/// A property's value: a data value, or an accessor pair (`Undef` where a
/// getter or setter is absent).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum PVal {
    Data(Abs),
    Accessor { get: Abs, set: Abs },
}

/// An own property: key, value and attribute bits. Kept in creation order,
/// which is what `Object.keys`, `for..in` and `JSON.stringify` observe (after
/// integer keys, which `own_keys` sorts first).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Prop {
    key: String,
    val: PVal,
    attrs: u8,
}

impl Prop {
    fn data(key: String, v: Abs) -> Prop {
        Prop { key, val: PVal::Data(v), attrs: DEFAULT_ATTRS }
    }
}

/// An array's elements (it dereferences to them) and named own properties.
/// `holes` are the indices below the length with no element (a hole reads
/// as `undefined` but is not a property: `k in a` is false, the iteration
/// methods skip it); their `elems` entry is `undefined`.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
struct ArrayObj {
    elems: Vec<Abs>,
    props: Vec<Prop>,
    holes: std::collections::BTreeSet<usize>,
}

impl ArrayObj {
    /// `a[k] = v` at an index: past the end the gap becomes holes.
    fn set(&mut self, k: usize, v: Abs) {
        if k >= self.elems.len() {
            for gap in self.elems.len()..k {
                self.holes.insert(gap);
            }
            self.elems.resize(k + 1, Abs::Undef);
        }
        self.holes.remove(&k);
        self.elems[k] = v;
    }

    /// `delete a[k]`: an element becomes a hole.
    fn delete(&mut self, k: usize) {
        if k < self.elems.len() {
            self.elems[k] = Abs::Undef;
            self.holes.insert(k);
        }
    }

    /// Is `k` an element (not a hole, below the length)?
    fn has(&self, k: usize) -> bool {
        k < self.elems.len() && !self.holes.contains(&k)
    }

    /// An array of `n` holes (`new Array(n)`).
    fn holes(n: usize) -> ArrayObj {
        ArrayObj { elems: vec![Abs::Undef; n], props: Vec::new(), holes: (0..n).collect() }
    }
}

impl std::ops::Deref for ArrayObj {
    type Target = Vec<Abs>;
    fn deref(&self) -> &Vec<Abs> {
        &self.elems
    }
}
impl std::ops::DerefMut for ArrayObj {
    fn deref_mut(&mut self) -> &mut Vec<Abs> {
        &mut self.elems
    }
}
impl From<Vec<Abs>> for ArrayObj {
    fn from(elems: Vec<Abs>) -> Self {
        ArrayObj { elems, props: Vec::new(), holes: Default::default() }
    }
}

/// The default prototype of an object, meaning the realm's intrinsic one:
/// `%Object.prototype%` for an ordinary object, `%Function.prototype%` for a
/// function. This model treats the intrinsics as unmodified, which is what
/// lets a missing property fold to `undefined`. A `[[Prototype]]` field is
/// otherwise `Abs::Null` (no prototype) or `Abs::Ref` (a modeled object).
const INTRINSIC_PROTO: Abs = Abs::Undef;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum HeapObj {
    /// An ordinary object: own properties, `[[Prototype]]`, and its class
    /// (an arguments object is an ordinary object tagged `Arguments`).
    Object { props: Vec<Prop>, proto: Abs, class: ObjClass },
    /// An array (prototype `%Array.prototype%`): its elements, and any named
    /// own properties (a match result's `index`/`input`/`groups`, `arr.k = v`).
    Array(ArrayObj),
    /// A function object: the code (`fid`) with its captured values, plus its
    /// own properties (`prototype` once materialized, anything assigned) and
    /// `[[Prototype]]` (a superclass for `class B extends A`).
    ///
    /// `known` is false for a top-level function's object whose properties
    /// and prototype this specialization cannot know: inside a residual
    /// function's body (which runs at any time, after any changes), and in
    /// the entry function once code that could change it has run at runtime.
    /// Its code is still known (calls inline); every property access happens
    /// at runtime on the residual function object.
    ///
    /// `once`: this object is the only one its creation makes in a run of the
    /// program (a top-level function, or a closure `main` creates under static
    /// control), so the residual may share one function object for it.
    ///
    /// `ident`: the residual variable that is this function at runtime (a
    /// runtime function whose code is known: see `facts::KnownFn`). It is
    /// that variable wherever it is materialized; its properties are the
    /// runtime's (`known` is false).
    Closure { fid: usize, captured: Vec<Abs>, props: Vec<Prop>, proto: Abs, known: bool, once: bool, ident: Option<usize> },
    /// A modeled built-in value (e.g. a `TextDecoder` instance, or a bound
    /// method like `TextDecoder.decode`). `kind` selects the Rust model and
    /// `data` carries any captured static state. Built-ins fold at
    /// specialization time when their inputs are static; they have no residual
    /// form, so one reaching a runtime (escape) context is a hard error.
    Builtin { kind: String, data: BData },
    /// A generator object: its suspended activation (`None` while running or
    /// once completed) and state (`GEN_START`, `GEN_SUSPENDED`, `GEN_RUNNING`,
    /// `GEN_DONE`). Its prototype is `%GeneratorPrototype%`.
    Generator { frame: Option<Box<Frame>>, state: u8, func: usize },
    /// One of two values, chosen at runtime by `cond` (an if-converted
    /// join of paths holding different objects: see `merge_arms`): `a`
    /// when `cond` is truthy, else `b`. A side is an object (an `Object`,
    /// an `Array` or another `Choice`) or a static primitive, at least one
    /// an object. Only the steps that know choices meet one (see
    /// `Js::guard_choices`); anything else makes it escape as
    /// `cond ? a : b`. An object a step changed only under conditions (see
    /// `Js::choice_delete`) is one in place: every reference to it is then
    /// one to a choice of what it may be, whose sides are only its own.
    Choice { cond: Abs, a: Abs, b: Abs },
    /// An ordinary object (`base`, held only here) after writes whose keys
    /// may be known only at runtime, in order (a key a static string or a
    /// runtime string). Only ever a side of a choice in place (see
    /// `Js::choice_set_dyn`): its own steps alone meet one, as a choice's.
    Log { base: Abs, writes: Vec<(Abs, Abs)> },
}

/// What a property read of a choice of objects finds (see
/// `Js::choice_read`).
enum ChoiceRead {
    Val(Abs),
    /// The intrinsic `Array.prototype` method of this name.
    Method(String),
    /// One of two, by the condition.
    Pick(Abs, Box<ChoiceRead>, Box<ChoiceRead>),
}

/// `e` where condition `c` is known to be `truthy` or not: each choice
/// `c ? x : y` in it is the side `c` picks. (Residual expressions are
/// values: `c` has the same value everywhere in `e`.)
fn assume_cond(e: &RExpr, c: &RExpr, truthy: bool) -> RExpr {
    match e {
        RExpr::Opaque(op, xs) if op == "?:" && xs.len() == 3 && xs[0] == *c => assume_cond(&xs[if truthy { 1 } else { 2 }], c, truthy),
        RExpr::Opaque(op, xs) => RExpr::Opaque(op.clone(), xs.iter().map(|x| assume_cond(x, c, truthy)).collect()),
        RExpr::Bin(op, a, b) => RExpr::Bin(*op, Box::new(assume_cond(a, c, truthy)), Box::new(assume_cond(b, c, truthy))),
        _ => e.clone(),
    }
}

/// A write of a log (see `HeapObj::Log`) to the object `obj`.
fn log_write(obj: &RExpr, key: &Abs, val: RExpr) -> Op {
    match key {
        Abs::Str(k) => Op::SetProp { obj: obj.clone(), key: k.clone(), val },
        k => Op::SetIndex { arr: obj.clone(), index: k.to_rexpr(), val },
    }
}

/// Whether every value the object at `addr` may be is an object (it is
/// one, or a choice whose sides all are).
fn choice_objects_only(heap: &Heap, addr: usize) -> bool {
    match heap.get(&addr) {
        Some(HeapObj::Choice { a, b, .. }) => [a, b].iter().all(|v| matches!(v, Abs::Ref(x) if choice_objects_only(heap, *x))),
        Some(_) => true,
        None => false,
    }
}

/// How many values on top of the operand stack an instruction reads.
fn stack_operands(i: &Instr) -> usize {
    match i {
        Instr::Dup | Instr::Snapshot | Instr::MarkClass | Instr::ChkCoercible(_) => 1,
        Instr::Pop | Instr::Store(_) | Instr::SetGlobalOp(_) | Instr::Throw | Instr::Ret => 1,
        Instr::Bin(_) | Instr::GetIndex => 2,
        Instr::GetProp(_) | Instr::DeletePropOp(_) | Instr::GetProto | Instr::GetIter | Instr::IterClose => 1,
        Instr::Yield | Instr::Await | Instr::JmpIfFalsy(_) => 1,
        Instr::OpaqueOp { arity, .. } => *arity,
        Instr::NewObject(keys) => keys.len(),
        Instr::NewArray(n) => *n,
        Instr::MakeClosure(_, ncap) => *ncap,
        Instr::Call(n) | Instr::NewOp(n) | Instr::SuperCall(n) => n + 1,
        Instr::CallMethod(n) => n + 2,
        Instr::SetIndexOp | Instr::DefineProp { .. } | Instr::DefineAccessor { .. } => 3,
        Instr::SetPropOp(_) | Instr::PushArr | Instr::DeleteIndexOp | Instr::DeleteValue => 2,
        Instr::CopyProps | Instr::SetProto | Instr::SuperCallSpread => 2,
        Instr::Load(_)
        | Instr::PushNum(_)
        | Instr::PushStr(_)
        | Instr::PushBigInt(_)
        | Instr::PushVerbatim(..)
        | Instr::PushBool(_)
        | Instr::PushUndef
        | Instr::PushNull
        | Instr::PushThis
        | Instr::PushGlobal(_)
        | Instr::PushFunc(_)
        | Instr::PushNewTarget
        | Instr::NewRegExp { .. }
        | Instr::Jmp(_)
        | Instr::PushHandler { .. }
        | Instr::TryFinally { .. }
        | Instr::PopHandler
        | Instr::AssumeType(..)
        | Instr::FinalCell(_)
        | Instr::RerunAtRuntime => 0,
    }
}

/// A built-in value's state (`HeapObj::Builtin::data`): a persistent
/// vector, shared between the states that hold it (a write copies a small
/// piece of it, not a buffer's thousands of elements), with its hash and
/// whether it holds a heap reference kept up to date by `set` and `push`
/// (other changes have them recomputed once).
#[derive(Clone)]
struct BData {
    v: im::Vector<Abs>,
    /// The sum of each element's hash mixed with its index, and how many
    /// elements are references and runtime values, when `tallied`.
    sum: u64,
    refs: usize,
    dyns: usize,
    tallied: std::cell::Cell<bool>,
    cache: std::cell::Cell<Option<(u64, usize, usize)>>,
}

/// An element's part of a `BData`'s hash.
fn bdata_part(i: usize, x: &Abs) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FxHasher::default();
    h.write_usize(i);
    x.hash(&mut h);
    h.finish().wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

impl BData {
    fn new(v: Vec<Abs>) -> BData {
        let mut d = BData { v: im::Vector::new(), sum: 0, refs: 0, dyns: 0, tallied: std::cell::Cell::new(true), cache: std::cell::Cell::new(None) };
        for x in v {
            d.push(x);
        }
        d
    }
    /// `(sum, refs, dyns)`, recounted when a change was not tallied.
    fn tally(&self) -> (u64, usize, usize) {
        if self.tallied.get() {
            return (self.sum, self.refs, self.dyns);
        }
        if let Some(t) = self.cache.get() {
            return t;
        }
        let mut t = (0u64, 0usize, 0usize);
        for (i, x) in self.v.iter().enumerate() {
            t.0 = t.0.wrapping_add(bdata_part(i, x));
            t.1 += matches!(x, Abs::Ref(_)) as usize;
            t.2 += matches!(x, Abs::Dyn(_)) as usize;
        }
        self.cache.set(Some(t));
        t
    }
    /// Make the tally current again before a tallied change.
    fn retally(&mut self) {
        if !self.tallied.get() {
            let (s, r, d) = self.tally();
            self.sum = s;
            self.refs = r;
            self.dyns = d;
            self.tallied.set(true);
            self.cache.set(None);
        }
    }
    /// Whether any element is a runtime value.
    fn has_dyns(&self) -> bool {
        self.tally().2 > 0
    }
    fn len(&self) -> usize {
        self.v.len()
    }
    fn is_empty(&self) -> bool {
        self.v.is_empty()
    }
    fn iter(&self) -> im::vector::Iter<'_, Abs> {
        self.v.iter()
    }
    /// Its elements `r` as a vector.
    fn slice(&self, r: std::ops::Range<usize>) -> Vec<Abs> {
        self.v.iter().skip(r.start).take(r.end - r.start).cloned().collect()
    }
    fn to_vec(&self) -> Vec<Abs> {
        self.v.iter().cloned().collect()
    }
    fn get(&self, i: usize) -> Option<&Abs> {
        self.v.get(i)
    }
    fn first(&self) -> Option<&Abs> {
        self.v.front()
    }
    /// Element `i` becomes `x` (tallied).
    fn set(&mut self, i: usize, x: Abs) {
        self.retally();
        let old = &self.v[i];
        self.sum = self.sum.wrapping_sub(bdata_part(i, old)).wrapping_add(bdata_part(i, &x));
        self.refs = self.refs - matches!(old, Abs::Ref(_)) as usize + matches!(x, Abs::Ref(_)) as usize;
        self.dyns = self.dyns - matches!(old, Abs::Dyn(_)) as usize + matches!(x, Abs::Dyn(_)) as usize;
        self.v.set(i, x);
    }
    fn push(&mut self, x: Abs) {
        self.retally();
        self.sum = self.sum.wrapping_add(bdata_part(self.v.len(), &x));
        self.refs += matches!(x, Abs::Ref(_)) as usize;
        self.dyns += matches!(x, Abs::Dyn(_)) as usize;
        self.v.push_back(x);
    }
    /// Mutable access to every element (not tallied: recounted on need).
    fn iter_mut(&mut self) -> im::vector::IterMut<'_, Abs> {
        self.tallied.set(false);
        self.cache.set(None);
        self.v.iter_mut()
    }
    /// `chunks(n)` as vectors.
    fn chunks(&self, n: usize) -> Vec<Vec<Abs>> {
        self.to_vec().chunks(n).map(|c| c.to_vec()).collect()
    }
    /// Whether any element is a heap reference.
    fn has_refs(&self) -> bool {
        self.tally().1 > 0
    }
}

impl std::ops::Index<usize> for BData {
    type Output = Abs;
    fn index(&self, i: usize) -> &Abs {
        &self.v[i]
    }
}

impl std::ops::IndexMut<usize> for BData {
    /// (Not tallied: recounted on need. `set` is.)
    fn index_mut(&mut self, i: usize) -> &mut Abs {
        self.tallied.set(false);
        self.cache.set(None);
        &mut self.v[i]
    }
}

impl<'a> IntoIterator for &'a BData {
    type Item = &'a Abs;
    type IntoIter = im::vector::Iter<'a, Abs>;
    fn into_iter(self) -> Self::IntoIter {
        self.v.iter()
    }
}

/// A fast non-cryptographic hasher (the multiply-rotate one rustc uses) for
/// the specializer's own tables: states are hashed constantly.
#[derive(Default)]
pub struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u8(&mut self, x: u8) {
        self.write_u64(x as u64);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}


impl From<Vec<Abs>> for BData {
    fn from(v: Vec<Abs>) -> BData {
        BData::new(v)
    }
}

impl PartialEq for BData {
    fn eq(&self, o: &BData) -> bool {
        self.v.ptr_eq(&o.v) || (self.v.len() == o.v.len() && self.tally() == o.tally() && self.v == o.v)
    }
}

impl Eq for BData {}

impl std::hash::Hash for BData {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        h.write_usize(self.v.len());
        h.write_u64(self.tally().0);
    }
}

impl std::fmt::Debug for BData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.v.iter()).finish()
    }
}

/// What kind of ordinary object this is, where that is observable: an
/// arguments object reports `[object Arguments]`, iterates like an array,
/// and is rebuilt by a function returning its `arguments`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
enum ObjClass {
    #[default]
    Ordinary,
    /// The arguments object of a call: `strict` (unmapped, `callee` a
    /// throwing accessor) or sloppy (`callee` the function); `mapped`
    /// indices alias parameters (see `lower`'s mapped-parameter rewrite),
    /// which deleting or redefining one would break.
    Arguments { strict: bool, mapped: usize },
    /// The cell (`{value}`) of a captured variable nothing assigns after
    /// its initialization (see `Stmt::FinalCell`): its value is final.
    /// Otherwise an ordinary object. `made`: the variable runtime code got
    /// it as, once it escaped (it stays modeled: no code writes it, see
    /// `Js::escape`), which every later reference is.
    FinalCell { made: Option<usize> },
}

/// A dynamic `if` whose arms assign primitive slots differently: on reaching
/// its join (`end`) the slots `mods` merge, and the tracked globals it
/// assigns (`globals`) are written out and no longer tracked. It is pending while control is in
/// the `if` (after the branch at `start`, up to `end`) of the activation at
/// `depth`; control leaving it otherwise (a `break`, `continue` or `return` in
/// an arm) never reaches the join, so the entry is dropped then.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct PendingJoin {
    start: usize,
    end: usize,
    depth: usize,
    mods: Vec<usize>,
    globals: Vec<String>,
}

/// The objects of the class whose constructor is at `c`: the constructor,
/// its prototype, then the functions on either (its methods and accessors).
fn class_objects(heap: &Heap, c: usize) -> Option<Vec<(usize, HeapObj)>> {
    let co = heap.get(&c)?;
    let HeapObj::Closure { props, .. } = co else { return None };
    let p = props.iter().find_map(|pr| match (&*pr.key, &pr.val) {
        ("prototype", PVal::Data(Abs::Ref(p))) => Some(*p),
        _ => None,
    })?;
    let po = heap.get(&p)?;
    let HeapObj::Object { props: pprops, .. } = po else { return None };
    let mut out = vec![(c, co.clone()), (p, po.clone())];
    for pr in props.iter().filter(|pr| pr.key != "prototype").chain(pprops.iter().filter(|pr| pr.key != "constructor")) {
        let vals: Vec<&Abs> = match &pr.val {
            PVal::Data(v) => vec![v],
            PVal::Accessor { get, set } => vec![get, set],
        };
        for v in vals {
            if let Abs::Ref(m) = v {
                if let Some(o @ HeapObj::Closure { .. }) = heap.get(m) {
                    out.push((*m, o.clone()));
                }
            }
        }
    }
    Some(out)
}

/// A loop's context (see `Js::loop_ctx`).
type LoopCtx = (usize, bool, std::rc::Rc<[Skel]>);

/// How much data a static loop may build before it is a runtime loop (see
/// `Js::loop_diverges`).
const LOOP_GROWTH_LIMIT: usize = 64;

/// The data built from `seen` to `cand`: the elements and properties the
/// objects in both heaps gained, and those of the objects made since.
fn heap_growth(seen: &Heap, cand: &Heap) -> usize {
    let mut n = 0;
    for (addr, c) in cand.iter() {
        let size = |o: &HeapObj| match o {
            HeapObj::Array(a) => a.len(),
            HeapObj::Object { props, .. } => props.len(),
            _ => 0,
        };
        n += match seen.get(addr) {
            Some(s) => size(c).saturating_sub(size(s)),
            None => size(c),
        };
    }
    n
}

/// The data `heap_growth` counts in `heap`: its arrays' elements and its
/// objects' properties (a bound on the growth of any heap into it).
fn heap_data(heap: &Heap) -> usize {
    heap.iter()
        .map(|(_, o)| match o {
            HeapObj::Array(a) => a.len(),
            HeapObj::Object { props, .. } => props.len(),
            _ => 0,
        })
        .sum()
}

/// Drop the pending joins `s`'s control has left (see `PendingJoin`).
fn prune_joins(s: &mut State) {
    let depth = s.frames.len();
    let pc = s.top().pc;
    s.pending_joins.retain(|j| j.depth < depth || (j.depth == depth && j.start < pc && pc <= j.end));
}

const GEN_START: u8 = 0;
const GEN_SUSPENDED: u8 = 1;
const GEN_RUNNING: u8 = 2;
const GEN_DONE: u8 = 3;

impl HeapObj {
    fn object(props: Vec<Prop>) -> HeapObj {
        HeapObj::Object { props, proto: INTRINSIC_PROTO, class: ObjClass::Ordinary }
    }
    fn closure(fid: usize, captured: Vec<Abs>) -> HeapObj {
        HeapObj::Closure { fid, captured, props: Vec::new(), proto: INTRINSIC_PROTO, known: true, once: false, ident: None }
    }
    /// Every value this object holds, in a fixed order: an object's property
    /// values (a getter then a setter for an accessor) then its prototype; an
    /// array's elements; a closure's captures, property values, prototype; a
    /// built-in's data. Index `i` into this order names a heap "cell" (used by
    /// field generalization and freezing).
    fn children(&self) -> Vec<&Abs> {
        let mut out = Vec::new();
        fn props<'a>(ps: &'a [Prop], out: &mut Vec<&'a Abs>) {
            for p in ps {
                match &p.val {
                    PVal::Data(v) => out.push(v),
                    PVal::Accessor { get, set } => {
                        out.push(get);
                        out.push(set);
                    }
                }
            }
        }
        match self {
            HeapObj::Object { props: ps, proto, .. } => {
                props(ps, &mut out);
                out.push(proto);
            }
            HeapObj::Array(a) => {
                out.extend(a.elems.iter());
                props(&a.props, &mut out);
            }
            HeapObj::Builtin { data: xs, .. } => out.extend(xs.iter()),
            HeapObj::Closure { captured, props: ps, proto, .. } => {
                out.extend(captured.iter());
                props(ps, &mut out);
                out.push(proto);
            }
            HeapObj::Generator { frame, .. } => {
                if let Some(f) = frame {
                    out.extend(f.values());
                }
            }
            HeapObj::Choice { cond, a, b } => out.extend([cond, a, b]),
            HeapObj::Log { base, writes } => {
                out.push(base);
                for (k, v) in writes {
                    out.push(k);
                    out.push(v);
                }
            }
        }
        out
    }
    /// `children`, mutably, in the same order.
    fn children_mut(&mut self) -> Vec<&mut Abs> {
        let mut out = Vec::new();
        fn props<'a>(ps: &'a mut [Prop], out: &mut Vec<&'a mut Abs>) {
            for p in ps {
                match &mut p.val {
                    PVal::Data(v) => out.push(v),
                    PVal::Accessor { get, set } => {
                        out.push(get);
                        out.push(set);
                    }
                }
            }
        }
        match self {
            HeapObj::Object { props: ps, proto, .. } => {
                props(ps, &mut out);
                out.push(proto);
            }
            HeapObj::Array(a) => {
                out.extend(a.elems.iter_mut());
                props(&mut a.props, &mut out);
            }
            HeapObj::Builtin { data: xs, .. } => out.extend(xs.iter_mut()),
            HeapObj::Closure { captured, props: ps, proto, .. } => {
                out.extend(captured.iter_mut());
                props(ps, &mut out);
                out.push(proto);
            }
            HeapObj::Generator { frame, .. } => {
                if let Some(f) = frame {
                    out.extend(f.values_mut());
                }
            }
            HeapObj::Choice { cond, a, b } => out.extend([cond, a, b]),
            HeapObj::Log { base, writes } => {
                out.push(base);
                for (k, v) in writes {
                    out.push(k);
                    out.push(v);
                }
            }
        }
        out
    }
    /// Whether it holds no runtime value (`Abs::Dyn`): a built-in's
    /// elements counted, not listed.
    fn holds_no_dyn(&self) -> bool {
        matches!(self, HeapObj::Builtin { data, .. } if !data.has_dyns())
    }
    /// The heap addresses this object references directly.
    fn child_refs(&self) -> Vec<usize> {
        if let HeapObj::Builtin { data, .. } = self {
            if !data.has_refs() {
                return Vec::new();
            }
        }
        self.children().into_iter().filter_map(as_ref_addr).collect()
    }
    /// The same object with every child value mapped through `f`.
    fn map_children(&self, f: &dyn Fn(&Abs) -> Abs) -> HeapObj {
        // (Unchanged: shares what it holds.)
        if self.children().into_iter().all(|c| f(c) == *c) {
            return self.clone();
        }
        let mut o = self.clone();
        for c in o.children_mut() {
            *c = f(c);
        }
        o
    }
    /// The object's own properties, if it can have any.
    fn props(&self) -> Option<&Vec<Prop>> {
        match self {
            HeapObj::Object { props, .. } | HeapObj::Closure { props, .. } => Some(props),
            HeapObj::Array(a) => Some(&a.props),
            _ => None,
        }
    }
    fn props_mut(&mut self) -> Option<&mut Vec<Prop>> {
        match self {
            HeapObj::Object { props, .. } | HeapObj::Closure { props, .. } => Some(props),
            _ => None,
        }
    }
    /// The own property `k`, if present.
    fn own(&self, k: &str) -> Option<&Prop> {
        self.props()?.iter().find(|p| p.key == k)
    }
    /// The own data property `k`'s value, if `k` is an own data property.
    fn own_data(&self, k: &str) -> Option<&Abs> {
        match &self.own(k)?.val {
            PVal::Data(v) => Some(v),
            PVal::Accessor { .. } => None,
        }
    }
    /// A plain data object: intrinsic prototype, only default-attribute data
    /// properties. The common case, materialized as an object literal.
    fn is_plain_object(&self) -> bool {
        matches!(self, HeapObj::Object { props, proto: Abs::Undef, class: ObjClass::Ordinary | ObjClass::FinalCell { .. } }
            if props.iter().all(|p| p.attrs == DEFAULT_ATTRS && matches!(p.val, PVal::Data(_))))
    }
}

/// The abstract heap: a *persistent* map from address to object. Persistent so
/// that cloning a `State` (at every branch, jump, loop probe, and memo insert)
/// shares structure instead of deep-copying (clone O(1), update O(log n)).
///
/// A *map* rather than a vector because the heap is garbage-collected: dead
/// objects are reclaimed (see `State::gc`) so it stays bounded by the live set.
/// Addresses come from a monotonic counter and are NEVER reused, so reclaiming
/// an object can never alias its address (and hence its `escape_var` residual
/// name) to a later, different object.
/// The abstract heap: a persistent map from address to object, each object
/// shared between the states (and memo keys) that hold it until one changes
/// it (a path copy then copies small entries, not whole objects).
#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct Heap {
    m: im::OrdMap<usize, std::rc::Rc<HeapObj>>,
}

impl Heap {
    fn new() -> Heap {
        Heap::default()
    }
    fn get(&self, k: &usize) -> Option<&HeapObj> {
        self.m.get(k).map(|r| &**r)
    }
    fn get_mut(&mut self, k: &usize) -> Option<&mut HeapObj> {
        self.m.get_mut(k).map(std::rc::Rc::make_mut)
    }
    fn insert(&mut self, k: usize, v: HeapObj) -> Option<HeapObj> {
        self.m.insert(k, std::rc::Rc::new(v)).map(|r| std::rc::Rc::unwrap_or_clone(r))
    }
    /// Insert an object another heap holds, sharing it.
    fn insert_shared(&mut self, k: usize, v: std::rc::Rc<HeapObj>) {
        self.m.insert(k, v);
    }
    /// The shared object at `k`.
    fn get_shared(&self, k: &usize) -> Option<&std::rc::Rc<HeapObj>> {
        self.m.get(k)
    }
    fn len(&self) -> usize {
        self.m.len()
    }
    fn contains_key(&self, k: &usize) -> bool {
        self.m.contains_key(k)
    }
    fn iter(&self) -> impl Iterator<Item = (&usize, &HeapObj)> + '_ {
        self.m.iter().map(|(k, v)| (k, &**v))
    }
    fn keys(&self) -> impl Iterator<Item = &usize> + '_ {
        self.m.keys()
    }
    fn values(&self) -> impl Iterator<Item = &HeapObj> + '_ {
        self.m.values().map(|v| &**v)
    }
}

impl std::ops::Index<&usize> for Heap {
    type Output = HeapObj;
    fn index(&self, k: &usize) -> &HeapObj {
        &self.m[k]
    }
}

impl FromIterator<(usize, HeapObj)> for Heap {
    fn from_iter<I: IntoIterator<Item = (usize, HeapObj)>>(it: I) -> Heap {
        Heap { m: it.into_iter().map(|(k, v)| (k, std::rc::Rc::new(v))).collect() }
    }
}

impl std::fmt::Debug for Heap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

#[derive(Clone, Debug)]
struct Frame {
    pc: usize,
    func: usize,
    locals: Vec<Abs>,
    ostack: Vec<Abs>,
    /// This activation runs under dynamic control: a dynamic branch was taken
    /// in it, or it was called from a frame that was. A recursive call it makes
    /// may follow runtime data, so it is checked for static progress (see
    /// `do_call`). Not part of the frame's identity (excluded from
    /// `PartialEq`/`Hash`): it steers that one decision and must not split
    /// otherwise-equal states.
    dyn_ctl: bool,
    /// A dynamic branch was taken in this activation itself (not inherited
    /// from its caller). A recursive call is checked for static progress
    /// against an earlier activation of its function only when some activation
    /// from that one up to the call branched dynamically: otherwise every
    /// decision on the way from one activation to the next was static, so the
    /// recursion is the concrete program's own and terminates exactly when it
    /// does. Not part of the frame's identity.
    branched: bool,
    /// How many runtime `yield`s this activation (a residual generator
    /// function's body) has emitted. A `yield` hands control to the consumer,
    /// which decides at runtime whether to resume (`next`, `throw`, `return`),
    /// so a loop that went around a `yield` is under runtime control (see
    /// `whistle`). Not part of the frame's identity.
    yields: u32,
    /// The static skeleton of the arguments this activation was entered with,
    /// for the repetition test on recursive calls (see `do_call`). A snapshot,
    /// since the heap objects behind the arguments may be gone by then. Not
    /// part of the frame's identity.
    entry_skel: std::rc::Rc<[Skel]>,
    /// The activation's `this`. `Dyn(This)` for the entry function and for a
    /// residual function's body (the runtime `this`).
    this: Abs,
    /// What the caller does with this activation's return value.
    ret: RetMode,
    /// `new.target`: the constructor `new` was applied to, in a constructor
    /// activation (and the parent constructors `super(...)` runs); otherwise
    /// `undefined`. (Shared: rarely anything else, and frames are copied
    /// with every state.)
    new_target: std::rc::Rc<Abs>,
    /// In a running generator activation, its generator object (where a
    /// `yield` suspends it and a `return` completes it); otherwise `undefined`.
    generator: std::rc::Rc<Abs>,
    /// The pc its dead locals were last cleared at (`Js::clear_dead`), or
    /// `usize::MAX`. An activation at that pc has run nothing since: its
    /// pc moves on as it runs, and comes back to one only by a jump, which
    /// clears it. Not part of the frame's identity.
    cleared_at: usize,
}

/// `undefined`, shared (a frame's `new.target` and generator mostly are).
fn rc_undef() -> std::rc::Rc<Abs> {
    thread_local! {
        static UNDEF: std::rc::Rc<Abs> = std::rc::Rc::new(Abs::Undef);
    }
    UNDEF.with(|u| u.clone())
}

/// How a returning activation hands its value to the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RetMode {
    /// Push it on the caller's operand stack (an ordinary call or a getter).
    Value,
    /// Drop it (a setter called by an assignment statement).
    Discard,
    /// A `[[Construct]]`: an object return value replaces `this`, anything
    /// else yields `this` (the object `new` allocated).
    Construct,
    /// A parent constructor run by `super(...)`: like `Construct`, and the
    /// result also becomes the calling constructor's `this`.
    SuperConstruct,
}

impl Frame {
    /// Every value the frame holds: locals, operand stack, `this`.
    fn values(&self) -> impl Iterator<Item = &Abs> {
        self.locals
            .iter()
            .chain(self.ostack.iter())
            .chain(std::iter::once(&self.this))
            .chain(std::iter::once(&*self.new_target))
            .chain(std::iter::once(&*self.generator))
    }
    fn values_mut(&mut self) -> impl Iterator<Item = &mut Abs> {
        self.locals
            .iter_mut()
            .chain(self.ostack.iter_mut())
            .chain(std::iter::once(&mut self.this))
            .chain(std::iter::once(std::rc::Rc::make_mut(&mut self.new_target)))
            .chain(std::iter::once(std::rc::Rc::make_mut(&mut self.generator)))
    }
}
impl PartialEq for Frame {
    fn eq(&self, o: &Self) -> bool {
        self.pc == o.pc
            && self.func == o.func
            && self.locals == o.locals
            && self.ostack == o.ostack
            && self.this == o.this
            && self.ret == o.ret
            && self.new_target == o.new_target
            && self.generator == o.generator
    }
}
impl Eq for Frame {}
impl std::hash::Hash for Frame {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.pc.hash(h);
        self.func.hash(h);
        self.locals.hash(h);
        self.ostack.hash(h);
        self.this.hash(h);
        self.ret.hash(h);
        self.new_target.hash(h);
        self.generator.hash(h);
    }
}

/// An active `try`: where to transfer on `throw`, which slot binds the
/// exception, and how far to unwind (the frame depth and that frame's operand
/// stack height when the `try` was entered).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Handler {
    catch_pc: usize,
    exc_slot: Option<usize>,
    frame_depth: usize,
    ostack_depth: usize,
}

#[derive(Clone, Debug)]
pub struct State {
    frames: Vec<Frame>,
    heap: Heap,
    /// Next heap address to hand out. Monotonic: never reset, never reused, so a
    /// reclaimed address is gone for good and its `escape_var` name is unique.
    /// NOT part of the state's identity (see `PartialEq`/`Hash` below): it is an
    /// allocation-numbering detail, so two otherwise-equal states must memoize to
    /// the same residual block regardless of how many addresses they have spent.
    next_addr: usize,
    pending_joins: Vec<PendingJoin>,
    /// Stack of active `try` handlers (innermost last).
    handlers: Vec<Handler>,
    /// The object of each top-level function (by fid): one per function, so
    /// `f === f`, and a property set on it (`F.prototype.m = ...`) is seen by
    /// every later mention. A heap reference, or the runtime value once the
    /// object has escaped. Allocated at the start of each specialization.
    fns: im::OrdMap<usize, Abs>,
    /// Global variables the program assigned (`x = v` to an undeclared name,
    /// `globalThis.x = v`), with whether the value is not yet written at
    /// runtime (dirty). Reads of these names fold. Dirty values are written
    /// out before any runtime code runs (which could read them) and at the
    /// end; runtime code may change globals, so the map is then forgotten.
    globals: im::OrdMap<String, (Abs, bool)>,
    /// The objects escaped on this path (their runtime variables assigned):
    /// a reference a step still holds after an escape names the same runtime
    /// object, not a second copy. NOT part of the state's identity.
    escaped: im::OrdSet<usize>,
    /// Whether this path has taken a dynamic branch since it last passed a
    /// loop head (see `Js::counter_only_loop`). NOT part of the state's
    /// identity.
    branched_since_head: bool,
    /// What this path knows about residual variables' values (see `facts`):
    /// learned from the branches it took and the expressions it assigned.
    facts: crate::facts::Facts,
}

impl PartialEq for State {
    fn eq(&self, o: &Self) -> bool {
        self.frames == o.frames
            && self.heap == o.heap
            && self.pending_joins == o.pending_joins
            && self.handlers == o.handlers
            && self.fns == o.fns
            && self.globals == o.globals
            && self.facts == o.facts
    }
}
impl Eq for State {}
impl std::hash::Hash for State {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.frames.hash(h);
        self.heap.hash(h);
        self.pending_joins.hash(h);
        self.handlers.hash(h);
        self.fns.hash(h);
        self.globals.hash(h);
        self.facts.hash(h);
    }
}

impl State {
    fn top(&self) -> &Frame {
        self.frames.last().unwrap()
    }
    fn top_mut(&mut self) -> &mut Frame {
        self.frames.last_mut().unwrap()
    }

    /// Allocate `obj` at a fresh, never-reused address.
    fn alloc(&mut self, obj: HeapObj) -> usize {
        let addr = self.next_addr;
        self.next_addr += 1;
        self.heap.insert(addr, obj);
        addr
    }

    /// Reclaim heap objects unreachable from the frames so the abstract heap
    /// stays bounded by the live set (the append-only growth is what made
    /// specializing long static computations quadratic). Addresses are not
    /// renumbered: survivors keep their address, so no residual variable name
    /// shifts. Roots are every `Ref` in the frames' locals and operand stacks;
    /// reachability follows object/array/closure/built-in children.
    fn gc(&mut self) {
        let mut live = std::collections::HashSet::new();
        for v in self.frames.iter().flat_map(|f| f.values()).chain(self.fns.values()).chain(self.globals.values().map(|(v, _)| v)) {
            if let Abs::Ref(addr) = v {
                Js::reachable(&self.heap, *addr, &mut live);
            }
        }
        if live.len() != self.heap.len() {
            self.heap = self
                .heap
                .iter()
                .filter(|(addr, _)| live.contains(*addr))
                .map(|(k, v)| (*k, v.clone()))
                .collect();
        }
        self.prune_facts();
    }

    /// Drop the entries of modeled `WeakMap`s and `WeakSet`s whose key no
    /// one can reach any more (not the state, not runtime code, which holds
    /// what escaped): no code can ever look them up. A key held only as a
    /// weak key is not reached through it; an entry's value is reached only
    /// once its key is.
    fn prune_weak_entries(&mut self) {
        let weak = |o: &HeapObj| matches!(o, HeapObj::Builtin { kind, .. } if kind == "WeakMap" || kind == "WeakSet");
        if !self.heap.iter().any(|(_, o)| weak(o)) {
            return;
        }
        let mut live: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut work: Vec<usize> = Vec::new();
        let roots = self
            .frames
            .iter()
            .flat_map(|f| f.values())
            .chain(self.fns.values())
            .chain(self.globals.values().map(|(v, _)| v));
        for v in roots {
            if let Abs::Ref(a) = v {
                work.push(*a);
            }
        }
        work.extend(self.escaped.iter().copied());
        loop {
            while let Some(a) = work.pop() {
                if !live.insert(a) {
                    continue;
                }
                let Some(o) = self.heap.get(&a) else { continue };
                if weak(o) {
                    continue;
                }
                work.extend(o.child_refs());
            }
            // (An entry of a live weak collection whose key is live: its
            // value is live too.)
            let mut more = false;
            for (a, o) in self.heap.iter() {
                if !live.contains(a) || !weak(o) {
                    continue;
                }
                let HeapObj::Builtin { kind, data } = o else { continue };
                let stride = collection_stride(kind);
                for c in data.chunks(stride) {
                    if c[stride - 1] != Abs::Bool(true) {
                        continue;
                    }
                    let key_live = match &c[0] {
                        Abs::Ref(k) => live.contains(k),
                        _ => true,
                    };
                    if key_live && stride == 3 {
                        if let Abs::Ref(v) = &c[1] {
                            if !live.contains(v) {
                                work.push(*v);
                                more = true;
                            }
                        }
                    }
                }
            }
            if !more {
                break;
            }
        }
        let addrs: Vec<usize> = self.heap.iter().filter(|(_, o)| weak(o)).map(|(a, _)| *a).collect();
        for a in addrs {
            if let Some(HeapObj::Builtin { kind, data }) = self.heap.get_mut(&a) {
                let stride = collection_stride(kind);
                for i in (0..data.len()).step_by(stride) {
                    if matches!(&data[i], Abs::Ref(k) if !live.contains(k)) {
                        data.set(i + stride - 1, Abs::Bool(false));
                    }
                }
            }
        }
    }

    /// Keep only the facts about variables some value of the state still
    /// names (the others can never be consulted, and would only tell
    /// otherwise equal states apart).
    fn prune_facts(&mut self) {
        if self.facts.is_empty() {
            return;
        }
        self.prune_facts_inner();
    }
    fn prune_facts_inner(&mut self) {
        let mut vars = Vec::new();
        let mut add = |v: &Abs| {
            if let Abs::Dyn(e) = v {
                crate::coalesce::rexpr_vars(e, &mut vars);
            }
        };
        for v in self.frames.iter().flat_map(|f| f.values()).chain(self.fns.values()).chain(self.globals.values().map(|(v, _)| v)) {
            add(v);
        }
        for (_, o) in self.heap.iter() {
            if o.holds_no_dyn() {
                continue;
            }
            for c in o.children() {
                add(c);
            }
        }
        let mut named: std::collections::HashSet<usize> = vars.into_iter().collect();
        // (And what a kept fact names: a known function's captures, its
        // methods and its [[Prototype]].)
        let mut todo: Vec<usize> = named.iter().copied().collect();
        while let Some(v) = todo.pop() {
            let Some(kf) = self.facts.get(&v).and_then(|i| i.callee.clone()) else { continue };
            let known = kf.caps.iter().map(|c| &c.value).chain(kf.methods.iter().map(|(_, m)| m)).chain(kf.statics.iter().map(|(_, m)| m));
            let mut vs = Vec::new();
            for k in known {
                match k {
                    crate::facts::KnownVal::Expr(e) => crate::coalesce::rexpr_vars(e, &mut vs),
                    // (A handle's value parts are variables too.)
                    crate::facts::KnownVal::Handle(_, statics, e) => {
                        crate::coalesce::rexpr_vars(e, &mut vs);
                        for x in statics {
                            crate::coalesce::rexpr_vars(x, &mut vs);
                        }
                    }
                }
            }
            if let Some(p) = &kf.object.parent {
                crate::coalesce::rexpr_vars(p, &mut vs);
            }
            for w in vs {
                if named.insert(w) {
                    todo.push(w);
                }
            }
        }
        if self.facts.keys().any(|v| !named.contains(v)) {
            self.facts = self.facts.iter().filter(|(v, _)| named.contains(*v)).map(|(k, v)| (*k, v.clone())).collect();
        }
    }

    /// A cheap proxy for this state's memory footprint: the total number of
    /// residual-expression nodes held across all live abstract values (frame
    /// locals/operand stacks plus heap objects). Residualized abstract values
    /// (`Abs::Dyn`) carry `RExpr` trees that can grow without bound when a
    /// program branch-explodes (e.g. each `x++` wraps the prior tree), so this is
    /// what actually blows up — block and live-object counts stay small while the
    /// trees, cloned into every memoized state, dominate memory. Used only to
    /// enforce `SPEC_WEIGHT_BUDGET`.
    fn weight(&self) -> u64 {
        let mut w = 0u64;
        for f in &self.frames {
            for v in f.values() {
                w += abs_weight(v);
            }
        }
        for (_, o) in self.heap.iter() {
            w += match o {
                // (Each value not a runtime one weighs 1.)
                HeapObj::Builtin { data, .. } if !data.has_dyns() => data.len() as u64,
                o => o.children().into_iter().map(abs_weight).sum::<u64>(),
            };
        }
        w
    }
}

/// Number of `RExpr` nodes an abstract value carries (1 for any non-residual
/// value; the full tree size for `Abs::Dyn`). See `State::weight`.
fn abs_weight(a: &Abs) -> u64 {
    match a {
        Abs::Dyn(e) => rexpr_weight(e),
        _ => 1,
    }
}

/// Can evaluating this residual expression throw at runtime? A member/index read
/// throws when its base is null/undefined; a call/`new` can throw; `in` and
/// `instanceof` throw on a non-object operand. Used so a *discarded* expression
/// that can throw is still emitted for effect (a discarded one that cannot throw
/// is dropped). Conservative over-approximation is safe: emitting a discarded
/// expression that turns out not to throw is a harmless extra read.
pub fn may_throw(e: &RExpr) -> bool {
    may_throw_typed(e).0
}

/// `rexpr_typeof` of an operator's result from its operands' types.
fn typeof_from(e: &RExpr, ta: Option<&'static str>, tb: Option<&'static str>) -> Option<&'static str> {
    match e {
        RExpr::Bin(op, ..) => match op {
            Bop::Lt | Bop::Le | Bop::Gt | Bop::Ge | Bop::Eq | Bop::Ne => Some("boolean"),
            _ => match (op, ta, tb) {
                (Bop::Add, Some("string"), _) | (Bop::Add, _, Some("string")) => Some("string"),
                (Bop::UShr, _, _) => (ta == Some("number") && tb == Some("number")).then_some("number"),
                (_, Some("bigint"), Some("bigint")) => Some("bigint"),
                (_, Some("number"), Some("number")) => Some("number"),
                _ => None,
            },
        },
        RExpr::Opaque(op, xs) => match (op.as_str(), xs.len()) {
            ("typeof", _) => Some("string"),
            ("!", 1) => Some("boolean"),
            ("/" | "%" | "**", 2) => match (ta, tb) {
                (Some("bigint"), Some("bigint")) => Some("bigint"),
                (Some("number"), Some("number")) => Some("number"),
                _ => None,
            },
            ("tonumeric" | "inc" | "dec" | "-" | "~", 1) => match ta {
                t @ Some("bigint" | "number") => t,
                _ => None,
            },
            _ => None,
        },
        e => rexpr_typeof(e),
    }
}

/// `(may_throw(e), rexpr_typeof(e))` in one pass (each operand's type is
/// computed once: these trees can be long chains).
fn may_throw_typed(e: &RExpr) -> (bool, Option<&'static str>) {
    match e {
        RExpr::Bin(op, a, b) => {
            let ((xa, ta), (xb, tb)) = (may_throw_typed(a), may_throw_typed(b));
            let mixes = !matches!(op, Bop::Lt | Bop::Le | Bop::Gt | Bop::Ge | Bop::Eq | Bop::Ne)
                && match op {
                    Bop::Add if ta == Some("string") || tb == Some("string") => false,
                    Bop::UShr => ta == Some("bigint") || tb == Some("bigint"),
                    _ => types_mix_bigint(ta, tb),
                };
            (xa || xb || mixes, typeof_from(e, ta, tb))
        }
        RExpr::Opaque(op, args) => {
            let typed: Vec<(bool, Option<&'static str>)> = args.iter().map(may_throw_typed).collect();
            let t = |i: usize| typed.get(i).and_then(|x| x.1);
            let by_types = match (op.as_str(), args.len()) {
                ("/" | "%" | "**", 2) => types_mix_bigint(t(0), t(1)),
                (">>>", 2) => t(0) == Some("bigint") || t(1) == Some("bigint"),
                _ => false,
            };
            (op == "in" || op == "instanceof" || typed.iter().any(|x| x.0) || by_types, typeof_from(e, t(0), t(1)))
        }
        e => (may_throw_shallow(e), rexpr_typeof(e)),
    }
}

/// `may_throw` of an expression other than an operator.
fn may_throw_shallow(e: &RExpr) -> bool {
    match e {
        // Reading a global: an undeclared name throws, and the global
        // object can hold a getter; a standard built-in is assumed present.
        RExpr::Global(g) => {
            let head: String = g.chars().take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '$').collect();
            !crate::pristine::BUILTIN_GLOBALS.contains(&head.as_str()) && !matches!(head.as_str(), "globalThis" | "new")
        }
        RExpr::Get(..) | RExpr::Index(..) | RExpr::Call(..) | RExpr::New(..) => true,
        RExpr::Bin(..) | RExpr::Opaque(..) => unreachable!("an operator is weighed by may_throw_typed"),
        RExpr::FnRef { caps, .. } => caps.iter().any(may_throw),
        RExpr::BoundMethod { func, recv } => may_throw(func) || may_throw(recv),
        RExpr::Yield(_) | RExpr::Await(_) | RExpr::Delete(_) => true,
        RExpr::ArrayLit(xs) => xs.iter().any(may_throw),
        RExpr::ObjectLit(fs) => fs.iter().any(|(_, x)| may_throw(x)),
        _ => false,
    }
}

/// Is this residual expression PROVABLY never `null`/`undefined`? Used to decide
/// whether a method-call receiver needs a coercibility guard (`Instr::ChkCoercible`):
/// a provably-coercible receiver (`Math.foo()`, `new X().foo()`, a literal) cannot
/// throw at the member access, so no guard is emitted (it would wrongly throw-check
/// a fine receiver and bloat the residual). Conservative: anything that could be
/// nullish (a variable, a property/index read, a call result) returns false, so it
/// gets the guard. A free global is treated as coercible (a method call on a
/// standard global like `Math`/`JSON` is the common case; a genuinely-undefined
/// global is the rare unguarded gap).
fn rexpr_coercible(e: &RExpr) -> bool {
    matches!(
        e,
        RExpr::Num(_)
            | RExpr::BigInt(_)
            | RExpr::Str(_)
            | RExpr::Bool(_)
            | RExpr::This
            | RExpr::Global(_)
            | RExpr::New(..)
            | RExpr::FnRef { .. }
            | RExpr::BoundMethod { .. }
    )
}

fn rexpr_weight(e: &RExpr) -> u64 {
    match e {
        RExpr::Bin(_, a, b) | RExpr::Index(a, b) => 1 + rexpr_weight(a) + rexpr_weight(b),
        RExpr::Get(a, _) => 1 + rexpr_weight(a),
        RExpr::Opaque(_, xs) => 1 + xs.iter().map(rexpr_weight).sum::<u64>(),
        RExpr::Call(c, xs) | RExpr::New(c, xs) => {
            1 + rexpr_weight(c) + xs.iter().map(rexpr_weight).sum::<u64>()
        }
        RExpr::FnRef { caps, .. } => 1 + caps.iter().map(rexpr_weight).sum::<u64>(),
        RExpr::BoundMethod { func, recv } => 1 + rexpr_weight(func) + rexpr_weight(recv),
        RExpr::Yield(e) | RExpr::Await(e) | RExpr::Delete(e) => 1 + rexpr_weight(e),
        RExpr::ArrayLit(xs) => 1 + xs.iter().map(rexpr_weight).sum::<u64>(),
        RExpr::ObjectLit(fs) => 1 + fs.iter().map(|(_, x)| rexpr_weight(x)).sum::<u64>(),
        _ => 1,
    }
}

/// For a loop body `[lo, hi)`, find which local slots are mutation BASES (the
/// object written by a `SetIndex`/`SetProp`/`PushArr`/`Delete`), via a per-block
/// abstract stack that tracks each operand's slot provenance. Returns
/// `(base_slots, all_attributed)`: a slot that is never a base, never reassigned,
/// in a loop where EVERY mutation's base was attributed to a slot is provably
/// loop-invariant read-only and may stay STATIC across the residualizing loop (so
/// a tree-walk interpreter's static AST `node` is not dragged dynamic). If any
/// mutation base is unknown — or any instruction is one whose stack effect we do
/// not model — `all_attributed` is false and the caller falls back to
/// materializing every Ref (the original, safe behavior).
fn analyze_loop_mutations(
    code: &[Instr],
    lo: usize,
    hi: usize,
    leaders: &[bool],
    nslots: usize,
) -> (Vec<bool>, bool) {
    let mut bases = vec![false; nslots];
    let mut stack: Vec<Option<usize>> = Vec::new();
    // The base operand of a mutation is the DEEPEST popped value: `depth` from the
    // top (0 = top). Returns None on underflow.
    let base = |stack: &[Option<usize>], depth: usize| -> Option<Option<usize>> {
        stack.len().checked_sub(1 + depth).map(|i| stack[i])
    };
    for pc in lo..hi {
        if leaders[pc] {
            stack.clear(); // statements are stack-balanced; reset at block boundaries
        }
        macro_rules! popn {
            ($n:expr) => {{
                for _ in 0..$n {
                    if stack.pop().is_none() {
                        return (bases, false);
                    }
                }
            }};
        }
        macro_rules! record {
            ($depth:expr) => {{
                match base(&stack, $depth) {
                    Some(Some(slot)) => {
                        if slot < bases.len() {
                            bases[slot] = true;
                        }
                    }
                    _ => return (bases, false), // base not a known slot → bail
                }
            }};
        }
        match &code[pc] {
            Instr::Load(s) => stack.push(Some(*s)),
            Instr::PushNum(_) | Instr::PushStr(_) | Instr::PushBigInt(_) | Instr::PushVerbatim(..) | Instr::PushBool(_) | Instr::PushUndef
            | Instr::PushNull | Instr::PushThis | Instr::PushGlobal(_) | Instr::PushFunc(_) => {
                stack.push(None)
            }
            Instr::Dup => {
                let t = stack.last().copied().unwrap_or(None);
                stack.push(t);
            }
            Instr::Snapshot | Instr::MarkClass | Instr::ChkCoercible(_) => {} // peek/transform top in place
            Instr::Pop | Instr::Store(_) | Instr::SetGlobalOp(_) | Instr::Throw | Instr::Ret => {
                popn!(1)
            }
            Instr::Bin(_) | Instr::GetIndex => {
                popn!(2);
                stack.push(None);
            }
            Instr::GetProp(_) => {
                popn!(1);
                stack.push(None);
            }
            Instr::OpaqueOp { arity, .. } => {
                popn!(*arity);
                stack.push(None);
            }
            Instr::NewObject(keys) => {
                popn!(keys.len());
                stack.push(None);
            }
            Instr::NewArray(n) => {
                popn!(*n);
                stack.push(None);
            }
            Instr::MakeClosure(_, ncap) => {
                popn!(*ncap);
                stack.push(None);
            }
            Instr::Call(nargs) | Instr::NewOp(nargs) => {
                popn!(nargs + 1);
                stack.push(None);
            }
            Instr::CallMethod(nargs) => {
                popn!(nargs + 2);
                stack.push(None);
            }
            Instr::SetIndexOp => {
                record!(2);
                popn!(3);
            }
            Instr::SetPropOp(_) => {
                record!(1);
                popn!(2);
            }
            Instr::PushArr | Instr::DeleteIndexOp => {
                record!(1);
                popn!(2);
            }
            Instr::DeleteValue => {
                record!(1);
                popn!(2);
                stack.push(None);
            }
            Instr::DeletePropOp(_) => {
                record!(0);
                popn!(1);
            }
            Instr::DefineProp { .. } | Instr::DefineAccessor { .. } => {
                record!(2);
                let b = base(&stack, 2).unwrap_or(None);
                popn!(3);
                stack.push(b);
            }
            Instr::CopyProps | Instr::SetProto => {
                record!(1);
                let b = base(&stack, 1).unwrap_or(None);
                popn!(2);
                stack.push(b);
            }
            Instr::GetProto => {
                popn!(1);
                stack.push(None);
            }
            Instr::SuperCall(nargs) => {
                popn!(nargs + 1);
                stack.push(None);
            }
            Instr::SuperCallSpread => {
                popn!(2);
                stack.push(None);
            }
            Instr::PushNewTarget => stack.push(None),
            Instr::GetIter => {
                popn!(1);
                stack.push(None);
            }
            Instr::IterClose => popn!(1),
            Instr::Yield | Instr::Await => {
                popn!(1);
                stack.push(None);
            }
            Instr::NewRegExp { .. } => stack.push(None),
            Instr::JmpIfFalsy(_) => popn!(1),
            Instr::Jmp(_) | Instr::PushHandler { .. } | Instr::TryFinally { .. } | Instr::PopHandler | Instr::AssumeType(..) | Instr::FinalCell(_) | Instr::RerunAtRuntime => {}
        }
    }
    (bases, true)
}

/// Which slots *drive dispatch* in a loop body: a slot whose value, after at
/// least one field/element access (`obj.field` / `arr[i]`), reaches a branch
/// condition. This is the tree-walk interpreter's `node` in `switch (node.op)`
/// or `i < node.body.length` — keeping it STATIC lets the dispatch fold away.
/// A slot used only as opaque data (read, concatenated, returned — never feeding
/// a branch) is NOT a driver, so keeping it static would only duplicate the
/// literal at each use; such slots are materialized to a runtime variable.
///
/// Each abstract-stack entry tracks `slot` (the bare slot of a `Load`, before any
/// field access) and `ff` (the set of slots a value is derived from THROUGH a
/// field/index access). At every consuming op the operands' `slot` folds into
/// `ff`; a `JmpIfFalsy` marks every slot in the popped value's `ff`.
fn analyze_dispatch_drivers(
    code: &[Instr],
    lo: usize,
    hi: usize,
    leaders: &[bool],
    nslots: usize,
) -> Vec<bool> {
    use std::collections::BTreeSet;
    #[derive(Clone, Default)]
    struct Ent {
        slot: Option<usize>,
        ff: BTreeSet<usize>,
    }
    let mut drivers = vec![false; nslots];
    let mut stack: Vec<Ent> = Vec::new();
    // Fold a consumed operand's bare slot into its field-derived set.
    let consumed = |e: Ent| -> BTreeSet<usize> {
        let mut s = e.ff;
        if let Some(x) = e.slot {
            s.insert(x);
        }
        s
    };
    for pc in lo..hi {
        if leaders[pc] {
            stack.clear();
        }
        macro_rules! pop {
            () => {
                stack.pop().unwrap_or_default()
            };
        }
        match &code[pc] {
            Instr::Load(s) => stack.push(Ent { slot: Some(*s), ff: BTreeSet::new() }),
            Instr::PushNum(_) | Instr::PushStr(_) | Instr::PushBigInt(_) | Instr::PushVerbatim(..) | Instr::PushBool(_) | Instr::PushUndef
            | Instr::PushNull | Instr::PushThis | Instr::PushGlobal(_) | Instr::PushFunc(_) => {
                stack.push(Ent::default())
            }
            Instr::Dup => {
                let t = stack.last().cloned().unwrap_or_default();
                stack.push(t);
            }
            Instr::Snapshot | Instr::MarkClass | Instr::ChkCoercible(_) => {}
            Instr::GetProp(_) => {
                let e = pop!();
                stack.push(Ent { slot: None, ff: consumed(e) });
            }
            Instr::GetIndex => {
                let idx = pop!();
                let base = pop!();
                let mut ff = consumed(base);
                ff.extend(consumed(idx));
                stack.push(Ent { slot: None, ff });
            }
            Instr::Bin(_) => {
                let b = pop!();
                let a = pop!();
                let mut ff = consumed(a);
                ff.extend(consumed(b));
                stack.push(Ent { slot: None, ff });
            }
            Instr::JmpIfFalsy(_) => {
                let e = pop!();
                for s in &e.ff {
                    if *s < drivers.len() {
                        drivers[*s] = true;
                    }
                }
            }
            Instr::Pop | Instr::Store(_) | Instr::SetGlobalOp(_) | Instr::Throw | Instr::Ret => {
                let _ = pop!();
            }
            Instr::OpaqueOp { arity, .. } => {
                for _ in 0..*arity {
                    let _ = pop!();
                }
                stack.push(Ent::default());
            }
            Instr::NewObject(keys) => {
                for _ in 0..keys.len() {
                    let _ = pop!();
                }
                stack.push(Ent::default());
            }
            Instr::NewArray(n) => {
                for _ in 0..*n {
                    let _ = pop!();
                }
                stack.push(Ent::default());
            }
            Instr::MakeClosure(_, ncap) => {
                for _ in 0..*ncap {
                    let _ = pop!();
                }
                stack.push(Ent::default());
            }
            Instr::Call(nargs) | Instr::NewOp(nargs) => {
                // A field-derived value flowing into a call argument (or callee)
                // is a dispatch driver: this is the tree-walk descent
                // `exec(node.seq, ...)` / `exec(node.body[i], ...)`, where a
                // sub-object of `node` becomes the next recursion subject. Keeping
                // `node` static is what lets that recursion bottom out and fold.
                for _ in 0..nargs + 1 {
                    let e = pop!();
                    for s in consumed(e) {
                        if s < drivers.len() {
                            drivers[s] = true;
                        }
                    }
                }
                stack.push(Ent::default());
            }
            Instr::CallMethod(nargs) => {
                // As for `Call`, plus the receiver.
                for _ in 0..nargs + 2 {
                    let e = pop!();
                    for s in consumed(e) {
                        if s < drivers.len() {
                            drivers[s] = true;
                        }
                    }
                }
                stack.push(Ent::default());
            }
            Instr::SetIndexOp => {
                let _ = pop!();
                let _ = pop!();
                let _ = pop!();
            }
            Instr::DefineProp { .. } | Instr::DefineAccessor { .. } => {
                let _ = pop!();
                let _ = pop!();
                let o = pop!();
                stack.push(o);
            }
            Instr::CopyProps | Instr::SetProto => {
                let _ = pop!();
                let o = pop!();
                stack.push(o);
            }
            Instr::GetProto => {
                let e = pop!();
                stack.push(Ent { slot: None, ff: consumed(e) });
            }
            Instr::SuperCall(nargs) => {
                for _ in 0..nargs + 1 {
                    let e = pop!();
                    for s in consumed(e) {
                        if s < drivers.len() {
                            drivers[s] = true;
                        }
                    }
                }
                stack.push(Ent::default());
            }
            Instr::SuperCallSpread => {
                let _ = pop!();
                let _ = pop!();
                stack.push(Ent::default());
            }
            Instr::PushNewTarget => stack.push(Ent::default()),
            Instr::GetIter => {
                let e = pop!();
                stack.push(Ent { slot: None, ff: consumed(e) });
            }
            Instr::IterClose => {
                let _ = pop!();
            }
            Instr::Yield | Instr::Await => {
                let _ = pop!();
                stack.push(Ent::default());
            }
            Instr::NewRegExp { .. } => stack.push(Ent::default()),
            Instr::SetPropOp(_) | Instr::PushArr | Instr::DeleteIndexOp => {
                let _ = pop!();
                let _ = pop!();
            }
            Instr::DeleteValue => {
                let _ = pop!();
                let _ = pop!();
                stack.push(Ent::default());
            }
            Instr::DeletePropOp(_) => {
                let _ = pop!();
            }
            Instr::Jmp(_) | Instr::PushHandler { .. } | Instr::TryFinally { .. } | Instr::PopHandler | Instr::AssumeType(..) | Instr::FinalCell(_) | Instr::RerunAtRuntime => {}
        }
    }
    drivers
}

/// Does `small` occur as a subterm of `big`? The termination whistle uses this to
/// detect loop-carried GROWTH: a data loop carries `acc -> acc - 1 ->
/// (acc - 1) - 1 -> ...`, where each value strictly contains the previous, so the
/// loop must residualize (and the growing slot generalize) rather than unroll
/// forever. A static-count loop instead carries a distinguishing static induction
/// variable (`i = 0, 1, 2, ...`) whose values do NOT contain each other, so it is
/// correctly NOT flagged and still unrolls. (A weaker, decidable stand-in for
/// homeomorphic embedding; the engine's `UNROLL_BOUND` remains the hard backstop.)
fn rexpr_subterm(small: &RExpr, big: &RExpr) -> bool {
    if small == big {
        return true;
    }
    match big {
        RExpr::Bin(_, a, b) | RExpr::Index(a, b) => {
            rexpr_subterm(small, a) || rexpr_subterm(small, b)
        }
        RExpr::Get(a, _) => rexpr_subterm(small, a),
        RExpr::Opaque(_, xs) => xs.iter().any(|c| rexpr_subterm(small, c)),
        RExpr::Call(c, xs) | RExpr::New(c, xs) => {
            rexpr_subterm(small, c) || xs.iter().any(|x| rexpr_subterm(small, x))
        }
        RExpr::FnRef { caps, .. } => caps.iter().any(|c| rexpr_subterm(small, c)),
        RExpr::Yield(e) | RExpr::Await(e) | RExpr::Delete(e) => rexpr_subterm(small, e),
        RExpr::ArrayLit(xs) => xs.iter().any(|x| rexpr_subterm(small, x)),
        RExpr::ObjectLit(fs) => fs.iter().any(|(_, x)| rexpr_subterm(small, x)),
        RExpr::BoundMethod { func, recv } => {
            rexpr_subterm(small, func) || rexpr_subterm(small, recv)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

/// Threaded compiler state. `ifs`/`heap_mods`/`switch_ends` accumulate across
/// the whole program (global pcs); `next_slot`/`max_slot` are reset per function
/// and `breaks` is a stack of unpatched `break` jumps for enclosing constructs.
#[derive(Default)]
struct CompileAux {
    ifs: Vec<(usize, usize)>,
    heap_mods: Vec<(usize, Vec<usize>)>,
    /// pcs that are the join after a `switch`; marked leaders so the arms of a
    /// dynamic-discriminant switch merge there instead of path-splitting.
    switch_ends: Vec<usize>,
    /// stack of pending `break` jumps, one Vec per enclosing switch/loop.
    breaks: Vec<Vec<usize>>,
    /// stack of pending `continue` jumps, one Vec per enclosing *loop* (not
    /// switch, which `continue` skips past).
    continues: Vec<Vec<usize>>,
    /// `catch` entry pcs; marked leaders so a `throw` transferring there starts a
    /// fresh residual block.
    catch_pcs: Vec<usize>,
    /// Count of `try` handlers currently open (active over the body being
    /// compiled). A `break`/`continue` jumps out of its enclosing loop/switch
    /// WITHOUT running the body's `PopHandler`, so it must first pop every handler
    /// opened between its target loop/switch and itself — otherwise the handler
    /// leaks past the loop and a later residual op trips the in-try guard.
    handler_depth: usize,
    /// `handler_depth` captured when each enclosing switch/loop opened (parallel
    /// to `breaks`): a `break` emits `handler_depth - breaks_hd.last()`
    /// `PopHandler`s before its jump.
    breaks_hd: Vec<usize>,
    /// `handler_depth` captured when each enclosing loop opened (parallel to
    /// `continues`).
    continues_hd: Vec<usize>,
    /// next free local slot for switch-discriminant scratch (per function).
    next_slot: usize,
    /// high-water mark of slots used (becomes the function's nslots).
    max_slot: usize,
}

fn compile_stmts(stmts: &[Stmt], code: &mut Vec<Instr>, aux: &mut CompileAux) {
    for s in stmts {
        match s {
            Stmt::Let(slot, e) | Stmt::Set(slot, e) => {
                compile_expr(e, code, aux);
                code.push(Instr::Store(*slot));
            }
            Stmt::SetProp(o, k, v) => {
                compile_expr(o, code, aux);
                compile_expr(v, code, aux);
                code.push(Instr::SetPropOp(k.clone()));
            }
            Stmt::SetIndex(a, i, v) => {
                compile_expr(a, code, aux);
                compile_expr(i, code, aux);
                compile_expr(v, code, aux);
                code.push(Instr::SetIndexOp);
            }
            Stmt::DeleteProp(o, k) => {
                compile_expr(o, code, aux);
                code.push(Instr::DeletePropOp(k.clone()));
            }
            Stmt::DeleteIndex(a, i) => {
                compile_expr(a, code, aux);
                compile_expr(i, code, aux);
                code.push(Instr::DeleteIndexOp);
            }
            Stmt::SetGlobal(name, v) => {
                compile_expr(v, code, aux);
                code.push(Instr::SetGlobalOp(name.clone()));
            }
            Stmt::Push(a, v) => {
                compile_expr(a, code, aux);
                // `arr.push(x)`: the `.push` member access throws if `arr` is
                // null/undefined, BEFORE `x` runs. When `x` is impure its effects
                // are emitted eagerly (before the push), so guard the receiver's
                // coercibility first to keep the throw ahead of them. A pure `x`
                // needs no guard (it cannot be reordered).
                if !is_pure(v) {
                    code.push(Instr::ChkCoercible("push".to_string()));
                }
                compile_expr(v, code, aux);
                code.push(Instr::PushArr);
            }
            Stmt::Return(e) => {
                compile_expr(e, code, aux);
                code.push(Instr::Ret);
            }
            Stmt::ExprStmt(e) => {
                compile_expr(e, code, aux);
                code.push(Instr::Pop);
            }
            Stmt::Break => {
                // Leaving the target loop/switch via `break` exits every `try`
                // opened inside it: pop those handlers before the jump.
                let target_hd = *aux.breaks_hd.last().expect("`break` outside of a switch or loop");
                for _ in 0..(aux.handler_depth - target_hd) {
                    code.push(Instr::PopHandler);
                }
                let j = code.len();
                code.push(Instr::Jmp(0));
                aux.breaks
                    .last_mut()
                    .expect("`break` outside of a switch or loop")
                    .push(j);
            }
            Stmt::If(c, t, e) => {
                compile_expr(c, code, aux);
                let jz = code.len();
                code.push(Instr::JmpIfFalsy(0));
                compile_stmts(t, code, aux);
                let jmp = code.len();
                code.push(Instr::Jmp(0));
                let else_pc = code.len();
                compile_stmts(e, code, aux);
                let end = code.len();
                patch(&mut code[jz], else_pc);
                patch(&mut code[jmp], end);
                aux.ifs.push((jz, end));
                // Which slots hold arrays/objects mutated in either arm? They
                // must escape *before* the branch so conditional mutations
                // residualize and the arms merge at the join.
                let mut hm = Vec::new();
                collect_heap_mods(t, &mut hm);
                collect_heap_mods(e, &mut hm);
                hm.sort_unstable();
                hm.dedup();
                aux.heap_mods.push((jz, hm));
            }
            Stmt::While(c, body) => {
                let head = code.len();
                compile_expr(c, code, aux);
                let jz = code.len();
                code.push(Instr::JmpIfFalsy(0));
                aux.breaks.push(Vec::new());
                aux.continues.push(Vec::new());
                aux.breaks_hd.push(aux.handler_depth);
                aux.continues_hd.push(aux.handler_depth);
                compile_stmts(body, code, aux);
                code.push(Instr::Jmp(head));
                let end = code.len();
                patch(&mut code[jz], end);
                aux.breaks_hd.pop();
                aux.continues_hd.pop();
                for b in aux.breaks.pop().unwrap() {
                    patch(&mut code[b], end);
                }
                // `continue` in a while re-tests the condition (the head).
                for c in aux.continues.pop().unwrap() {
                    patch(&mut code[c], head);
                }
            }
            Stmt::For { cond, body, update } => {
                let head = code.len();
                compile_expr(cond, code, aux);
                let jz = code.len();
                code.push(Instr::JmpIfFalsy(0));
                aux.breaks.push(Vec::new());
                aux.continues.push(Vec::new());
                aux.breaks_hd.push(aux.handler_depth);
                aux.continues_hd.push(aux.handler_depth);
                compile_stmts(body, code, aux);
                // `continue` jumps here, so the update still runs before re-test.
                let update_pc = code.len();
                compile_stmts(update, code, aux);
                code.push(Instr::Jmp(head));
                let end = code.len();
                patch(&mut code[jz], end);
                aux.breaks_hd.pop();
                aux.continues_hd.pop();
                for b in aux.breaks.pop().unwrap() {
                    patch(&mut code[b], end);
                }
                for c in aux.continues.pop().unwrap() {
                    patch(&mut code[c], update_pc);
                }
            }
            Stmt::BreakOuter(n) => {
                let idx = aux.breaks.len() - 1 - n;
                let target_hd = aux.breaks_hd[idx];
                for _ in 0..(aux.handler_depth - target_hd) {
                    code.push(Instr::PopHandler);
                }
                let j = code.len();
                code.push(Instr::Jmp(0));
                aux.breaks[idx].push(j);
            }
            Stmt::ContinueOuter(n) => {
                let idx = aux.continues.len() - 1 - n;
                let target_hd = aux.continues_hd[idx];
                for _ in 0..(aux.handler_depth - target_hd) {
                    code.push(Instr::PopHandler);
                }
                let j = code.len();
                code.push(Instr::Jmp(0));
                aux.continues[idx].push(j);
            }
            Stmt::BreakableBlock(body) => {
                aux.breaks.push(Vec::new());
                aux.breaks_hd.push(aux.handler_depth);
                compile_stmts(body, code, aux);
                let end = code.len();
                for j in aux.breaks.pop().unwrap() {
                    patch(&mut code[j], end);
                }
                aux.breaks_hd.pop();
            }
            Stmt::Continue => {
                // Leaving the loop body via `continue` exits every `try` opened
                // inside it: pop those handlers before the jump.
                let target_hd = *aux.continues_hd.last().expect("`continue` outside of a loop");
                for _ in 0..(aux.handler_depth - target_hd) {
                    code.push(Instr::PopHandler);
                }
                let j = code.len();
                code.push(Instr::Jmp(0));
                aux.continues
                    .last_mut()
                    .expect("`continue` outside of a loop")
                    .push(j);
            }
            Stmt::Switch(disc, clauses) => compile_switch(disc, clauses, code, aux),
            Stmt::AssumeType(slot, mask) => code.push(Instr::AssumeType(*slot, *mask)),
            Stmt::FinalCell(slot) => code.push(Instr::FinalCell(*slot)),
            Stmt::RerunAtRuntime => code.push(Instr::RerunAtRuntime),
            Stmt::Throw(e) => {
                compile_expr(e, code, aux);
                code.push(Instr::Throw);
            }
            Stmt::TryFinally { body, finally_body } => {
                let at = code.len();
                code.push(Instr::TryFinally { body_end: 0, end: 0 });
                compile_stmts(body, code, aux);
                let body_end = code.len();
                compile_stmts(finally_body, code, aux);
                let end = code.len();
                code[at] = Instr::TryFinally { body_end, end };
            }
            Stmt::Try { body, catch_slot, catch_body } => {
                let ph = code.len();
                code.push(Instr::PushHandler {
                    catch_pc: 0,
                    exc_slot: *catch_slot,
                    body_end: 0,
                    end: 0,
                });
                // The handler is active only over the body (a `break`/`continue`
                // out of the body must pop it; the catch runs with it already
                // gone). Track that for the break/continue handler-pop count.
                aux.handler_depth += 1;
                compile_stmts(body, code, aux);
                aux.handler_depth -= 1;
                let body_end = code.len();
                code.push(Instr::PopHandler);
                let jmp = code.len();
                code.push(Instr::Jmp(0)); // normal completion skips the catch
                let catch_pc = code.len();
                aux.catch_pcs.push(catch_pc);
                compile_stmts(catch_body, code, aux);
                let end = code.len();
                patch(&mut code[jmp], end);
                if let Instr::PushHandler { catch_pc: cp, body_end: be, end: en, .. } =
                    &mut code[ph]
                {
                    *cp = catch_pc;
                    *be = body_end;
                    *en = end;
                }
            }
        }
    }
}

fn compile_switch(disc: &Expr, clauses: &[Clause], code: &mut Vec<Instr>, aux: &mut CompileAux) {
    // The discriminant is evaluated once into a fresh scratch slot, so it is not
    // recomputed per case test (JS evaluates it exactly once).
    let sd = aux.next_slot;
    aux.next_slot += 1;
    aux.max_slot = aux.max_slot.max(aux.next_slot);
    compile_expr(disc, code, aux);
    code.push(Instr::Store(sd));

    // Dispatch: test each `case` in order; the first strict-equal match jumps
    // into that clause's body. Bodies are laid out in source order, so reaching
    // the end of one falls through into the next (JS fall-through); a `break`
    // jumps past the whole switch.
    let mut match_jmps: Vec<usize> = Vec::new(); // Jmp-into-body, one per Case (in order)
    let mut dispatch_jzs: Vec<usize> = Vec::new();
    for clause in clauses {
        if let Clause::Case(test, _) = clause {
            code.push(Instr::Load(sd));
            compile_expr(test, code, aux);
            code.push(Instr::Bin(Bop::Eq));
            let jz = code.len();
            code.push(Instr::JmpIfFalsy(0)); // not equal -> next test
            dispatch_jzs.push(jz);
            match_jmps.push(code.len());
            code.push(Instr::Jmp(0)); // equal -> this clause body
            let next = code.len();
            patch(&mut code[jz], next);
        }
    }
    // No case matched: jump to `default` (wherever it is) if present, else past
    // the switch.
    let fallthrough = code.len();
    code.push(Instr::Jmp(0));

    // Clause bodies, in source order.
    aux.breaks.push(Vec::new());
    aux.breaks_hd.push(aux.handler_depth);
    let mut default_label: Option<usize> = None;
    let mut case_i = 0;
    for clause in clauses {
        let label = code.len();
        match clause {
            Clause::Case(_, body) => {
                patch(&mut code[match_jmps[case_i]], label);
                case_i += 1;
                compile_stmts(body, code, aux);
            }
            Clause::Default(body) => {
                default_label = Some(label);
                compile_stmts(body, code, aux);
            }
        }
    }
    let end = code.len();
    patch(&mut code[fallthrough], default_label.unwrap_or(end));
    aux.breaks_hd.pop();
    for b in aux.breaks.pop().unwrap() {
        patch(&mut code[b], end);
    }

    // The join after the switch must be a leader so the arms of a dynamic
    // discriminant merge there rather than path-splitting.
    aux.switch_ends.push(end);

    // For a dynamic discriminant, treat each dispatch test like an `if` whose
    // join is the switch end: slots/heap mutated in any clause escape before the
    // branch and the arms merge, keeping the residual linear (as with `filter`).
    let mut hm = Vec::new();
    for clause in clauses {
        match clause {
            Clause::Case(_, body) | Clause::Default(body) => collect_heap_mods(body, &mut hm),
        }
    }
    hm.sort_unstable();
    hm.dedup();
    for jz in dispatch_jzs {
        aux.ifs.push((jz, end));
        aux.heap_mods.push((jz, hm.clone()));
    }
}

/// Local slots that are the base of a `push` or property write anywhere in
/// these statements (the heap objects they hold get mutated).
fn collect_heap_mods(stmts: &[Stmt], out: &mut Vec<usize>) {
    for s in stmts {
        match s {
            Stmt::Push(Expr::Var(slot), _)
            | Stmt::SetProp(Expr::Var(slot), _, _)
            | Stmt::SetIndex(Expr::Var(slot), _, _)
            | Stmt::DeleteProp(Expr::Var(slot), _)
            | Stmt::DeleteIndex(Expr::Var(slot), _) => out.push(*slot),
            Stmt::If(_, t, e) => {
                collect_heap_mods(t, out);
                collect_heap_mods(e, out);
            }
            Stmt::ExprStmt(Expr::DefineProps(o, _)) if matches!(**o, Expr::Var(_)) => {
                if let Expr::Var(slot) = **o {
                    out.push(slot);
                }
            }
            Stmt::While(_, b) | Stmt::BreakableBlock(b) => collect_heap_mods(b, out),
            Stmt::For { body, update, .. } => {
                collect_heap_mods(body, out);
                collect_heap_mods(update, out);
            }
            Stmt::Switch(_, clauses) => {
                for clause in clauses {
                    match clause {
                        Clause::Case(_, b) | Clause::Default(b) => collect_heap_mods(b, out),
                    }
                }
            }
            Stmt::Try { body, catch_body, .. } => {
                collect_heap_mods(body, out);
                collect_heap_mods(catch_body, out);
            }
            Stmt::TryFinally { body, finally_body } => {
                collect_heap_mods(body, out);
                collect_heap_mods(finally_body, out);
            }
            _ => {}
        }
    }
}

fn compile_expr(e: &Expr, code: &mut Vec<Instr>, aux: &mut CompileAux) {
    match e {
        Expr::Num(n) => code.push(Instr::PushNum(*n)),
        Expr::Str(s) => code.push(Instr::PushStr(s.clone())),
        Expr::BigInt(d) => code.push(Instr::PushBigInt(d.clone())),
        Expr::Verbatim(t, g) => code.push(Instr::PushVerbatim(t.clone(), g.clone())),
        Expr::MarkClass(e) => {
            compile_expr(e, code, aux);
            code.push(Instr::MarkClass);
        }
        Expr::Bool(b) => code.push(Instr::PushBool(*b)),
        Expr::Undefined => code.push(Instr::PushUndef),
        Expr::Null => code.push(Instr::PushNull),
        Expr::This => code.push(Instr::PushThis),
        Expr::Var(slot) => code.push(Instr::Load(*slot)),
        Expr::Bin(op, a, b) => {
            compile_expr(a, code, aux);
            compile_expr(b, code, aux);
            code.push(Instr::Bin(*op));
        }
        Expr::Object(fields) => {
            let mut keys = Vec::with_capacity(fields.len());
            for (k, v) in fields {
                compile_expr(v, code, aux);
                keys.push(k.clone());
            }
            code.push(Instr::NewObject(keys));
        }
        Expr::Array(es) => {
            for e in es {
                compile_expr(e, code, aux);
            }
            code.push(Instr::NewArray(es.len()));
        }
        Expr::Get(o, k) => {
            compile_expr(o, code, aux);
            code.push(Instr::GetProp(k.clone()));
        }
        Expr::Index(a, i) => {
            compile_expr(a, code, aux);
            compile_expr(i, code, aux);
            code.push(Instr::GetIndex);
        }
        Expr::Func(fid) => code.push(Instr::PushFunc(*fid)),
        Expr::Closure(fid, caps) => {
            for c in caps {
                compile_expr(c, code, aux);
            }
            code.push(Instr::MakeClosure(*fid, caps.len()));
        }
        Expr::Call(callee, args) => {
            // A method call `recv.m(args)` evaluates the callee — including the
            // `recv.m` member access, which throws if `recv` is null/undefined —
            // BEFORE the arguments. When an argument is impure its side effects
            // are residualized eagerly (a preceding statement), which would move
            // them ahead of that receiver-throw. Guard the receiver's
            // coercibility first so the throw stays ahead of the argument effects.
            // Pure arguments stay in-place sub-expressions of the call (no
            // reordering), so the guard is only needed — and only emitted — when
            // some argument is impure.
            //
            // A member callee is a method call: the receiver is evaluated
            // once, kept below the method value (`Dup`), and becomes `this`.
            let guarded = matches!(callee.as_ref(), Expr::Get(..))
                && args.iter().any(|a| !is_pure(a));
            match callee.as_ref() {
                Expr::Get(base, k) => {
                    compile_expr(base, code, aux);
                    if guarded {
                        code.push(Instr::ChkCoercible(k.clone()));
                    }
                    code.push(Instr::Dup);
                    code.push(Instr::GetProp(k.clone()));
                }
                Expr::Index(base, i) => {
                    compile_expr(base, code, aux);
                    code.push(Instr::Dup);
                    compile_expr(i, code, aux);
                    code.push(Instr::GetIndex);
                }
                _ => compile_expr(callee, code, aux),
            }
            for a in args {
                compile_expr(a, code, aux);
            }
            if matches!(callee.as_ref(), Expr::Get(..) | Expr::Index(..)) {
                code.push(Instr::CallMethod(args.len()));
            } else {
                code.push(Instr::Call(args.len()));
            }
        }
        Expr::CallPlain(callee, args) => {
            compile_expr(callee, code, aux);
            for a in args {
                compile_expr(a, code, aux);
            }
            code.push(Instr::Call(args.len()));
        }
        Expr::New(callee, args) => {
            compile_expr(callee, code, aux);
            for a in args {
                compile_expr(a, code, aux);
            }
            code.push(Instr::NewOp(args.len()));
        }
        Expr::Opaque(op, args) => {
            // `&&`, `||`, `??`, and `?:` short-circuit: an operand that is only
            // *conditionally* evaluated must not have its side effects applied on
            // the path where it is skipped. When that operand is pure, the compact
            // pass-through `Opaque` is correct (and is what real inputs rely on for
            // a small residual); when it has side effects, compile real
            // short-circuit control flow so only the operand actually taken runs.
            let needs_branch = match op.as_str() {
                "&&" | "||" | "??" => args.len() == 2 && !is_pure(&args[1]),
                "?:" => args.len() == 3 && (!is_pure(&args[1]) || !is_pure(&args[2])),
                _ => false,
            };
            if needs_branch {
                compile_short_circuit(op, args, code, aux);
            } else {
                for a in args {
                    compile_expr(a, code, aux);
                }
                code.push(Instr::OpaqueOp { op: op.clone(), arity: args.len() });
            }
        }
        Expr::Global(name) => code.push(Instr::PushGlobal(name.clone())),
        Expr::Seq(stmts, e) => {
            compile_stmts(stmts, code, aux);
            compile_expr(e, code, aux);
        }
        Expr::DefineProps(obj, defs) => {
            compile_expr(obj, code, aux);
            for d in defs {
                let key = |k: &PropKey, code: &mut Vec<Instr>, aux: &mut CompileAux| match k {
                    PropKey::Static(s) => code.push(Instr::PushStr(s.clone())),
                    PropKey::Computed(e) => compile_expr(e, code, aux),
                };
                match d {
                    PropDef::Data { key: k, value, attrs } => {
                        key(k, code, aux);
                        compile_expr(value, code, aux);
                        code.push(Instr::DefineProp { attrs: *attrs });
                    }
                    PropDef::Accessor { key: k, getter, func, attrs } => {
                        key(k, code, aux);
                        compile_expr(func, code, aux);
                        code.push(Instr::DefineAccessor { getter: *getter, attrs: *attrs });
                    }
                    PropDef::Spread(e) => {
                        compile_expr(e, code, aux);
                        code.push(Instr::CopyProps);
                    }
                    PropDef::Proto(e) => {
                        compile_expr(e, code, aux);
                        code.push(Instr::SetProto);
                    }
                }
            }
        }
        Expr::ProtoOf(e) => {
            compile_expr(e, code, aux);
            code.push(Instr::GetProto);
        }
        Expr::SuperCall(parent, args) => {
            compile_expr(parent, code, aux);
            for a in args {
                compile_expr(a, code, aux);
            }
            code.push(Instr::SuperCall(args.len()));
        }
        Expr::SuperCallSpread(parent, arr) => {
            compile_expr(parent, code, aux);
            compile_expr(arr, code, aux);
            code.push(Instr::SuperCallSpread);
        }
        Expr::NewTarget => code.push(Instr::PushNewTarget),
        Expr::GetIter(e) => {
            compile_expr(e, code, aux);
            code.push(Instr::GetIter);
        }
        Expr::DeleteValue(o, k) => {
            compile_expr(o, code, aux);
            compile_expr(k, code, aux);
            code.push(Instr::DeleteValue);
        }
        Expr::IterClose(e) => {
            compile_expr(e, code, aux);
            code.push(Instr::IterClose);
            code.push(Instr::PushUndef);
        }
        Expr::Yield(e) => {
            compile_expr(e, code, aux);
            code.push(Instr::Yield);
        }
        Expr::Await(e) => {
            compile_expr(e, code, aux);
            code.push(Instr::Await);
        }
        Expr::Regex(source, flags) => code.push(Instr::NewRegExp { source: source.clone(), flags: flags.clone() }),
        Expr::Update { place, op, prefix } => compile_update(place, *op, *prefix, code, aux),
    }
}

/// Compile a short-circuiting `&&`/`||`/`??`/`?:` whose conditionally-evaluated
/// operand has side effects, as real control flow so the skipped operand never
/// runs (and never applies its effects). Leaves the operator's value on the
/// stack. Used only when the compact pass-through `Opaque` form would be unsound;
/// see `compile_expr`.
fn compile_short_circuit(op: &str, args: &[Expr], code: &mut Vec<Instr>, aux: &mut CompileAux) {
    // The value goes through a scratch slot, and the branch registers its
    // join like an `if` statement's: both paths then reach the end with the
    // same operand stack and only that slot (merged there) differing, instead
    // of each specializing the rest of the enclosing expression on its own.
    let t = aux.next_slot;
    aux.next_slot += 1;
    aux.max_slot = aux.max_slot.max(aux.next_slot);
    match op {
        // a && b  ≡  let t = a; if (t) t = b; t
        "&&" => {
            compile_expr(&args[0], code, aux);
            code.push(Instr::Store(t));
            code.push(Instr::Load(t));
            let jz = code.len();
            code.push(Instr::JmpIfFalsy(0)); // a falsy: the result is a
            compile_expr(&args[1], code, aux);
            code.push(Instr::Store(t));
            let end = code.len();
            patch(&mut code[jz], end);
            code.push(Instr::Load(t));
            aux.ifs.push((jz, end));
        }
        // a || b  ≡  let t = a; if (!t) t = b; t
        "||" => {
            compile_expr(&args[0], code, aux);
            code.push(Instr::Store(t));
            code.push(Instr::Load(t));
            let jz = code.len();
            code.push(Instr::JmpIfFalsy(0)); // a falsy: evaluate b
            let jend = code.len();
            code.push(Instr::Jmp(0)); // a truthy: the result is a
            let els = code.len();
            compile_expr(&args[1], code, aux);
            code.push(Instr::Store(t));
            let end = code.len();
            patch(&mut code[jz], els);
            patch(&mut code[jend], end);
            code.push(Instr::Load(t));
            aux.ifs.push((jz, end));
        }
        // a ?? b  ≡  let t = a; if (t == null) t = b; t  (`== null` is true
        // iff `t` is null or undefined: exactly the nullish test).
        "??" => {
            compile_expr(&args[0], code, aux);
            code.push(Instr::Store(t));
            code.push(Instr::Load(t));
            code.push(Instr::PushNull);
            code.push(Instr::OpaqueOp { op: "==".to_string(), arity: 2 });
            let jz = code.len();
            code.push(Instr::JmpIfFalsy(0)); // not nullish: the result is a
            compile_expr(&args[1], code, aux);
            code.push(Instr::Store(t));
            let end = code.len();
            patch(&mut code[jz], end);
            code.push(Instr::Load(t));
            aux.ifs.push((jz, end));
        }
        // a ? b : c
        "?:" => {
            compile_expr(&args[0], code, aux);
            let jz = code.len();
            code.push(Instr::JmpIfFalsy(0));
            compile_expr(&args[1], code, aux); // then
            code.push(Instr::Store(t));
            let jend = code.len();
            code.push(Instr::Jmp(0));
            let els = code.len();
            compile_expr(&args[2], code, aux); // else
            code.push(Instr::Store(t));
            let end = code.len();
            patch(&mut code[jz], els);
            patch(&mut code[jend], end);
            code.push(Instr::Load(t));
            aux.ifs.push((jz, end));
        }
        _ => unreachable!("compile_short_circuit on {op}"),
    }
}

/// Is `e` safe to evaluate more than once (no observable side effect, same value
/// each time)? Used to guard the re-evaluation in `compile_update`.
fn is_pure(e: &Expr) -> bool {
    match e {
        Expr::Num(_) | Expr::Str(_) | Expr::Bool(_) | Expr::Undefined | Expr::Null
        | Expr::This | Expr::Var(_) | Expr::Func(_) | Expr::Global(_) => true,
        Expr::Bin(_, a, b) => is_pure(a) && is_pure(b),
        Expr::Get(o, _) => is_pure(o),
        Expr::Index(a, i) => is_pure(a) && is_pure(i),
        Expr::Opaque(_, args) => args.iter().all(is_pure),
        // Calls, `new`, closures, and object/array literals are not re-evaluable
        // (effects / fresh identity).
        _ => false,
    }
}

/// Compile `place++` / `++place` (and the `--` forms) used for its value. The
/// place is read once for the result, and the increment re-evaluates the (pure)
/// place to write back `place ± 1`, so no extra stack-shuffling instructions are
/// needed. Pre-increment re-reads after the store to yield the new value.
/// `[v] -> [ToNumeric(v) ± 1]` (`op` is `Add` for `++`, `Sub` for `--`).
fn push_increment(code: &mut Vec<Instr>, op: Bop) {
    code.push(Instr::OpaqueOp { op: "tonumeric".into(), arity: 1 });
    let name = if op == Bop::Add { "inc" } else { "dec" };
    code.push(Instr::OpaqueOp { op: name.into(), arity: 1 });
}

fn compile_update(place: &Expr, op: Bop, prefix: bool, code: &mut Vec<Instr>, aux: &mut CompileAux) {
    // Emit `place = place ± 1` (consumes nothing, leaves nothing).
    let emit_store = |code: &mut Vec<Instr>, aux: &mut CompileAux| match place {
        Expr::Var(slot) => {
            code.push(Instr::Load(*slot));
            // `++`/`--` coerce the place to a number first: `obj++` stores
            // `ToNumber(obj) + 1` (NaN), not `obj + 1` (string concat). `x - 0`
            // is `ToNumber(x)` and folds to nothing when `x` is already numeric.
            push_increment(code, op);
            code.push(Instr::Store(*slot));
        }
        Expr::Get(o, k) => {
            assert!(is_pure(o), "update of a property on a non-pure base");
            compile_expr(o, code, aux); // obj (for the write)
            compile_expr(o, code, aux); // obj (for the read)
            code.push(Instr::GetProp(k.clone()));
            // `++`/`--` coerce the place to a number first: `obj++` stores
            // `ToNumber(obj) + 1` (NaN), not `obj + 1` (string concat). `x - 0`
            // is `ToNumber(x)` and folds to nothing when `x` is already numeric.
            push_increment(code, op);
            code.push(Instr::SetPropOp(k.clone()));
        }
        Expr::Index(a, i) => {
            assert!(is_pure(a) && is_pure(i), "update of an index on a non-pure base");
            compile_expr(a, code, aux); // arr (for the write)
            compile_expr(i, code, aux); // index (for the write)
            compile_expr(a, code, aux); // arr (for the read)
            compile_expr(i, code, aux); // index (for the read)
            code.push(Instr::GetIndex);
            // `++`/`--` coerce the place to a number first: `obj++` stores
            // `ToNumber(obj) + 1` (NaN), not `obj + 1` (string concat). `x - 0`
            // is `ToNumber(x)` and folds to nothing when `x` is already numeric.
            push_increment(code, op);
            code.push(Instr::SetIndexOp);
        }
        _ => unreachable!("compile_update place must be Var/Get/Index"),
    };

    if prefix {
        emit_store(code, aux);
        compile_expr(place, code, aux); // read the new value (the result)
        // Single-evaluate the result: the new value is read back from the place,
        // so it is a live expression aliasing that place (e.g. `(input - 0) - 1`).
        // If the place is later reassigned — most commonly the loop-carried
        // materialization of the very slot just stored — an un-snapshotted result
        // re-reads the new value and re-applies the `± 1`, diverging. Capturing it
        // here pins the result to the value at the update site (mirrors the
        // postfix snapshot of the old value).
        code.push(Instr::Snapshot);
    } else {
        compile_expr(place, code, aux); // read the old value (the result)
        // The result of a *postfix* `x++`/`x--` is `ToNumber(old)`, not the raw
        // old value: `false--` yields 0 and `"3"--` yields 3, not `false`/`"3"`.
        // `x - 0` is exactly `ToNumber(x)` (and folds to a no-op when `x` is
        // already a number). The prefix form needs no coercion: its result is the
        // stored `place ± 1`, which the `Bin` already coerces.
        code.push(Instr::OpaqueOp { op: "tonumeric".into(), arity: 1 });
        // Capture it before the store: if the place residualizes, the store
        // mutates it, and an un-snapshotted dynamic old value would re-read the
        // new value at runtime.
        code.push(Instr::Snapshot);
        emit_store(code, aux);
    }
}

fn patch(i: &mut Instr, target: usize) {
    match i {
        Instr::Jmp(t) | Instr::JmpIfFalsy(t) => *t = target,
        _ => unreachable!("patch on non-jump"),
    }
}

// ---------------------------------------------------------------------------
// The client
// ---------------------------------------------------------------------------

const MAX_DEPTH: usize = 512;

/// A dynamic value heavier than this many expression nodes is bound to the
/// slot's residual variable when stored, instead of being copied into every use
/// (see the `Store` handler). Small enough to stop runaway duplication, large
/// enough that short arithmetic still prints as one expression.
const LET_WEIGHT: u64 = 32;



/// Upper bound on accumulated `State::weight` (residual-expression nodes summed
/// over residual block entries) in one specialization. This is the
/// memory-proportional bound: each memoized block clones its state, and the
/// abstract values' `RExpr` trees are what grow without bound in a
/// branch-exploding program.
///
/// The default suits direct CLI use on real inputs: the simple.js deobfuscation,
/// the hardest real input, accumulates ~141M and peaks under 700 MB, so 300M
/// clears it with headroom. The fuzzer only ever specializes small generated
/// programs (the largest observed weight is ~1.4k), so it lowers this to ~1M via
/// the `SPEC_WEIGHT_BUDGET` env var; a generated branch-exploder then refuses at
/// a few hundred MB instead of exhausting memory. (A blowup and simple.js are
/// within ~1.4x on every cheap count metric — steps, blocks, live heap — so only
/// a budget tuned to the workload separates them; there is no single threshold
/// that fits both, hence the env knob.)
const SPEC_WEIGHT_BUDGET: u64 = 300_000_000;

pub struct Js {
    code: Vec<Instr>,
    leaders: Vec<bool>,
    /// Per pc: the local slots LIVE on entry to that instruction (read on some
    /// path before being overwritten), as a bitset; `None` = treat every slot as
    /// live (functions with a `try`, whose `throw` edges the analysis doesn't
    /// model). A dead slot's value can never be observed, so it is cleared at
    /// block boundaries: otherwise a stale temporary from the previous loop
    /// iteration (a VM's `ins`/`op`) makes otherwise-identical loop states
    /// differ, which blocks memo-tying and moves generalization off the loop head.
    live_in: Vec<Option<Vec<u64>>>,
    loop_head: Vec<bool>,
    loop_modified: Vec<Vec<usize>>,
    if_join: Vec<Option<(usize, Vec<usize>)>>,
    /// Per `if` (by its branch pc): the globals its arms assign.
    if_global_mods: Vec<Vec<String>>,
    /// Per `if`: the later joins of its paths a forward jump out of it makes
    /// (a `continue`'s target), outermost first: (pc, slots, globals) the
    /// paths assign up to there.
    if_forward_joins: Vec<Vec<(usize, Vec<usize>, Vec<String>)>>,
    /// Per `if` branch pc: an arm calls a function (which, run at runtime,
    /// may change what a pending read reads: see `Instr::JmpIfFalsy`).
    if_arm_calls: Vec<bool>,
    /// per `if` branch pc, the slots whose heap object is mutated in an arm;
    /// these escape to residual variables before a dynamic branch so the arms
    /// merge instead of path-splitting.
    if_heap_modified: Vec<Vec<usize>>,
    /// Per (func, slot): the slot is used as an array index (`a[slot]`), i.e. it
    /// drives dispatch. A static-valued dispatch slot stays SPLIT at a join.
    drives_dispatch: Vec<Vec<bool>>,
    /// Per loop-head pc: slots in the loop's header condition (induction-variable
    /// candidates). The growth whistle keeps a differing static guard UNROLLING.
    loop_guards: Vec<Vec<usize>>,
    /// Per loop-head pc: the globals its header condition reads (a guard that
    /// is a script's global).
    loop_guard_globals: Vec<Vec<String>>,
    /// Per loop-head pc: its counters, guards used only by its test and
    /// their own increments (see `Js::new`).
    loop_counters: Vec<Vec<usize>>,
    /// Per function, the slots that guard some loop in it (the union of its
    /// loop heads' `loop_guards`).
    fn_guards: Vec<Vec<bool>>,
    /// Per loop-head pc, per slot: provably loop-invariant read-only — may stay
    /// STATIC across a residualizing loop (keeps a tree-walk interpreter's AST
    /// static). Empty for a loop the mutation analysis couldn't attribute.
    loop_invariant: Vec<Vec<bool>>,
    /// Per loop-head pc, per slot: the loop reads the slot.
    loop_reads: Vec<Vec<bool>>,
    /// Per loop-head pc: slots that are the base of a mutation in the loop body.
    /// At materialize time these resolve to the heap ids mutated in the loop; a
    /// candidate-invariant slot is only kept static if its transitive heap closure
    /// is disjoint from those ids (else it aliases mutated state, like a closure
    /// that captured a mutated array).
    loop_mut_bases: Vec<Vec<usize>>,
    entries: Vec<usize>,
    nslots: Vec<usize>,
    ncaptured: Vec<usize>,
    nparams: Vec<usize>,
    /// Per function, the slot to fill with an `arguments` array on inline (if the
    /// function references `arguments`).
    arguments_slot: Vec<Option<usize>>,
    /// Per function, its kind (how it binds `this`, whether `new` applies).
    fn_kinds: Vec<FnKind>,
    /// Each function's JS `length`.
    lengths: Vec<usize>,
    /// Which functions are async (never inlined; see `do_call`).
    is_async: Vec<bool>,
    /// Built-in global names not to assume standard (the program may write
    /// them; see `pristine`), and whether that holds for all of them.
    unpristine: std::cell::RefCell<std::collections::BTreeSet<String>>,
    all_unpristine: std::cell::Cell<bool>,
    /// Built-in names the specialization assumed standard.
    assumed_pristine: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// Counter for the fresh variables of `freeze_readers` outside the top frame.
    fresh_freezes: std::cell::Cell<usize>,
    /// The top-level functions mentioned by `PushFunc`, ascending.
    pushed_fns: Vec<usize>,
    /// Self-hosted array methods (`__pe_Array_<m>` in the prelude), by name.
    array_prelude: HashMap<String, usize>,
    /// Self-hosted `Map`/`Set` methods (`__pe_Map_<m>`), by `"Map.<m>"`.
    collection_prelude: HashMap<String, usize>,
    /// For a loop head whose condition the dry run cannot evaluate: whether
    /// that condition has ever been dynamic when it really ran (see
    /// `dynamically_controlled`).
    loop_cond_seen: std::cell::RefCell<HashMap<LoopCtx, bool>>,
    /// The loop head whose condition each `JmpIfFalsy` decides (the first
    /// branch after the head).
    loop_cond_of: HashMap<usize, usize>,
    /// The conditional jumps guarding an exit from a loop whose own test is a
    /// constant, with the loop heads (see `Js::new`).
    loop_exit_branch_of: HashMap<usize, Vec<usize>>,
    /// The loop heads one of whose exit branches has decided dynamically.
    loop_exit_dynamic: std::cell::RefCell<std::collections::HashSet<LoopCtx>>,
    /// Specializing a residual function's body (its globals are runtime).
    in_residual_body: std::cell::Cell<bool>,
    /// Compiled regular expressions by (source, flags).
    regex_cache: std::cell::RefCell<HashMap<(String, String), Option<std::rc::Rc<crate::jsregex::Re>>>>,
    /// Per function, the top-level functions its code can name, directly or
    /// through the functions it names (transitively). Code that runs at
    /// runtime can change exactly these functions' objects.
    fn_reach: Vec<Vec<usize>>,
    /// Functions whose closures have been materialized as runtime values:
    /// runtime code (an opaque call) may call them at any time.
    materialized_fids: std::cell::RefCell<std::collections::BTreeSet<usize>>,
    /// Top-level functions whose object has been materialized somewhere (see
    /// `forget_fns`).
    exposed_fns: std::cell::RefCell<std::collections::BTreeSet<usize>>,
    /// An accessor whose getter or setter is a modeled closure has been
    /// materialized, so a runtime property access may run user code too.
    escaped_accessors: std::cell::Cell<bool>,
    /// Per function, whether it is strict-mode code.
    fn_strict: Vec<bool>,
    /// Per function: its parameters alias its `arguments` (`FuncDef::mapped_arguments`).
    mapped_arguments: Vec<bool>,
    /// The script's top-level declarations (see `FuncDef::script_globals`).
    script_decls: Vec<(String, bool)>,
    /// What the residual names its entry (see `FuncDef::script_entry`).
    entry_name: String,
    /// Residual temps known to hold objects (results of `new`,
    /// `Object.create`): a coercion of one can run user code (`valueOf`).
    object_temps: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// A straight-line probe is running (`prelude_unfolds`), and it met a
    /// conditional transfer: its paths then stop.
    straight_probe: std::cell::Cell<bool>,
    straight_failed: std::cell::Cell<bool>,
    /// Residual variables holding a variable's `{value}` cell (a residual
    /// function's capture of one): reading their `value` runs nothing.
    cell_vars: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Residual functions whose bodies are being built, and those a closure
    /// was made of meanwhile (they take all their captures).
    building_fns: std::cell::RefCell<std::collections::HashSet<usize>>,
    referenced_building: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Per function: `FuncDef::cell_captures`.
    fn_cell_captures: Vec<Vec<bool>>,
    /// Per function: `FuncDef::proto_methods`.
    proto_methods: Vec<Vec<(String, usize)>>,
    /// Per function: `FuncDef::this_reads`.
    this_reads: Vec<Option<Vec<String>>>,
    /// Escape variables that may hold a primitive: a choice with a
    /// primitive side materialized (any other escape variable holds an
    /// object).
    maybe_primitive_escapes: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Temps that only ever hold a fresh symbol (`Symbol()` results).
    symbol_temps: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Per function: a class constructor whose class may be emitted from
    /// its source (`FuncDef::class_source`).
    fn_class_source: Vec<Option<ClassSourceCaps>>,
    /// Per function: `FuncDef::this_forward`.
    fn_this_forward: Vec<Option<usize>>,
    /// While a function's own prototype is being materialized: that
    /// prototype, which the function's materialization may then take from
    /// it (`proto_taken` set when it did). See `mat_obj`.
    pending_proto: std::cell::Cell<Option<usize>>,
    proto_taken: std::cell::Cell<bool>,
    /// Two-phase materialization: how many closures are having their
    /// captures materialized now, and the objects (residual var, address)
    /// whose contents wait until none is. See `mat_obj`.
    mat_closure_depth: std::cell::Cell<usize>,
    /// React's model (`react`), when asked for.
    react: Option<react::React>,
    /// A component tree root's model body being made (its residual
    /// function): see `react::react_root_fn`.
    react_building: std::cell::Cell<Option<usize>>,
    /// The roots' model bodies, by function and capture forms.
    react_root_memo: RefCell<HashMap<(usize, Vec<CapForm>), usize>>,
    /// The strictness of the residual function being made (its residual
    /// writes are its: see `do_call`'s known callees).
    residual_strict: std::cell::Cell<bool>,
    /// The residual function whose body is being made (`None`: the entry).
    current_body: std::cell::Cell<Option<usize>>,
    /// A probe (`call_unfolds`) is making the call it probes: that call is
    /// made inline.
    probing_known_call: std::cell::Cell<bool>,
    mat_deferred: std::cell::RefCell<Vec<(usize, usize)>>,
    /// The closures whose captures are being materialized now.
    mat_in_progress: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// The objects of each class just defined (by its constructor's address:
    /// the constructor, its prototype, then its member functions), as its
    /// definition left them.
    class_snapshots: std::cell::RefCell<HashMap<usize, Vec<(usize, HeapObj)>>>,
    /// Per function: the capture-free closure object (by address) the residual
    /// shares one function object for; any other is made fresh.
    shared_fn_objects: std::cell::RefCell<HashMap<usize, usize>>,
    is_recursive: Vec<bool>,
    /// Whether each function contains a `try`. Such a function is never inlined:
    /// it is residualized as a function so a `return` in its body is a real
    /// function return, not a `return` from whatever inlined it (which would, for
    /// a residual `try`, exit the caller early).
    has_try: Vec<bool>,
    /// Source name of each function (for recognizing built-ins overridden by a
    /// user definition, e.g. a hand-rolled `TextDecoder`).
    names: Vec<String>,
    main: usize,
    /// Residual functions emitted for closures that ESCAPE into the residual
    /// (returned, stored, passed to unmodeled code) instead of inlining. Built
    /// during specialization via reentrant `engine::specialize`; rendered as
    /// top-level `function __rf{i}(...)` by the back-end. (Interior mutability:
    /// `step`/`materialize` take `&self`.)
    residual_fns: std::cell::RefCell<Vec<ResidualFn>>,
    /// Memo: source fid -> residual fid (captures are passed as runtime args, so
    /// one residual function per source function).
    fn_memo: std::cell::RefCell<HashMap<usize, usize>>,
    /// The residual functions specialized for a closure's static captures
    /// (see `residual_fn_for_closure`), by function and those values.
    fn_variant_memo: std::cell::RefCell<HashMap<(usize, Vec<CapForm>), usize>>,
    /// Functions whose closures pass final cells as cells after all: a pass
    /// made one of them a residual function taking a cell's value and also
    /// another form (two copies of its code). Persists across passes.
    no_unbox_fids: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Residual generator functions resuming a suspended generator activation,
    /// by (function, resume pc, operand stack depth); see `resume_fn_for`.
    resume_memo: std::cell::RefCell<HashMap<(usize, usize, usize), usize>>,
    /// Stack of `pc`s at which the current (sub-)specialization must stop (treat
    /// as `Halt`). Used to bound a residual `try`'s body/catch sub-programs and
    /// the foldability probe to their region. Empty for the main run.
    halt_at: std::cell::RefCell<Vec<usize>>,
    /// Catch-`pc`s of residual `try`s currently being specialized (innermost
    /// last). A residual `try`'s `catch`/`body` is specialized as a fresh nested
    /// `specialize` call; if a `continue`/`break` inside it jumps back to an
    /// enclosing loop head, that nested call re-enters the *same* residual `try`,
    /// which would recurse forever (each nested call has its own memo, so it
    /// never converges). We detect the re-entry and raise a clear, bounded error
    /// instead of overflowing the stack. (Properly threading the non-local exit
    /// out of the residual sub-program is future work.)
    residual_try_stack: std::cell::RefCell<Vec<usize>>,
    /// True while running the foldability probe for a `try`: a would-be
    /// `forbid_residual_in_try` records taint instead of aborting.
    probing: std::cell::Cell<bool>,
    /// Set by the probe when the try body would emit a may-throw residual op, so
    /// the engine knows the try must residualize instead of fold inline.
    try_taint: std::cell::Cell<bool>,
    /// True while specializing a residual `try`'s body/catch: a write to a
    /// *top-frame* local emits a residual assignment immediately (in source
    /// order) rather than only updating the abstract local. This keeps effects
    /// ordered with respect to may-throw residual ops, so a throw partway through
    /// the body leaves the same partial state as the original. (Inlined callees,
    /// at greater frame depth, still fold normally.)
    eager_stores: std::cell::Cell<bool>,
    /// Total `step` calls during this specialization. A program whose driving
    /// branch-explodes (e.g. a depth-bounded recursion whose body forks on
    /// dynamic values inside a loop) can produce a finite but astronomically
    /// large residual, exhausting memory before any depth/loop bound trips. When
    /// the count crosses `SPEC_STEP_BUDGET` we stop with a clear, catchable
    /// refusal rather than OOM. This is a resource bound, not a soundness
    /// mechanism: it lives in the JS client, never the generic engine.
    spec_steps: std::cell::Cell<u64>,
    /// Count of *block entries* (a `step` with `at_entry`), i.e. residual blocks
    /// created (diagnostic).
    spec_blocks: std::cell::Cell<u64>,
    /// Accumulated `State::weight` (residual-expression nodes) across all block
    /// entries. Each memoized block holds a clone of its state, so total memory
    /// tracks the sum of per-state weights. A branch-exploding program grows its
    /// abstract values' `RExpr` trees without bound, so this sum dwarfs the
    /// largest legitimate program's even when block, step, and live-object counts
    /// look comparable. This is the budgeted metric.
    spec_weight: std::cell::Cell<u64>,
    /// The weight budget (defaults to `SPEC_WEIGHT_BUDGET`, override with the
    /// `SPEC_WEIGHT_BUDGET` env var for calibration).
    spec_budget: u64,
    /// Prepack's intrinsics the runtime environment defines with their
    /// runtime meaning (`set_prepack_intrinsics`): `__abstract(type, name)`
    /// is an unknown value of that type, `__optimize(f)` and the other
    /// annotations do nothing, `__evaluatePureFunction(f)` calls `f`.
    intrinsics: Vec<&'static str>,
    /// `PE_NO_FACTS`: learn no facts (for debugging).
    facts_off: bool,
    /// `PE_NO_CHOICES`: make no choices of objects (`HeapObj::Choice`) at
    /// an if-converted join (for debugging).
    choices_off: bool,
    /// What is known of the value a variable is assigned, with the
    /// expression assigned (see `track_defs`): the type a `__abstract(type,
    /// ...)` call declares, the sides of an if-converted choice.
    declared_types: std::cell::RefCell<HashMap<usize, (RExpr, Info)>>,
    /// The fixed properties (see `Info::fixed`) of an object frozen in the
    /// current step, by its runtime variable: `track_defs` keeps them when it
    /// sees the object made.
    pending_fixed: std::cell::RefCell<HashMap<usize, Vec<(String, RExpr)>>>,
    /// What a step knows of variables its ops define, beyond their
    /// expressions (applied by `track_defs` as it meets their definitions).
    pending_info: std::cell::RefCell<HashMap<usize, Info>>,
    /// The runtime variables `__makeSimple` declared to hold objects with no
    /// getters or setters (reading their properties runs nothing).
    simple_vars: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Per heap address, the bytecode `pc` of the `NewArray`/`NewObject` that
    /// created it. Addresses are never reused, so this is unambiguous. Used by
    /// the duplication profiler to map a duplicated abstract object back to the
    /// single creation site that dominates all of its uses.
    creation_pc: std::cell::RefCell<HashMap<usize, usize>>,
    /// Stable residual variable per (creation pc, field index) of a heap object
    /// whose primitive field is generalized at a loop head (see
    /// `heap_field_changes`). Interned so every iteration's state names the field
    /// the same way and the loop memo-ties.
    heap_field_ids: std::cell::RefCell<HashMap<(usize, usize), usize>>,
    /// The leader a jump went on to in its block (`jump_to`), for the step
    /// that starts there.
    passed_leader: std::cell::Cell<Option<usize>>,
    /// Residual functions' parameter variables (see `residual_var`).
    residual_var_ids: std::cell::RefCell<HashMap<(u8, usize, usize), usize>>,
    /// Residual temps named by a (tag, a, b) key, e.g. a property descriptor
    /// built while materializing object `a`'s property `b`. See `aux_var`.
    aux_ids: std::cell::RefCell<HashMap<(u8, usize, usize), usize>>,
    /// Residual temp per (pc, location) for `freeze_refs_to`, interned so the
    /// same freeze in every iteration of a loop names the same variable.
    clobber_ids: std::cell::RefCell<HashMap<(usize, u8, usize, usize), usize>>,
    /// BUDGET_DEBUG: block entries per (function, pc), to see where a runaway
    /// specialization spends its blocks.
    block_hist: std::cell::RefCell<HashMap<(usize, usize), usize>>,
    /// Inlining contexts (function, static skeleton of its arguments) in which
    /// a dynamic branch was taken, in this specialization. A later call in the
    /// same context shares a residual function (see `do_call`).
    branched_contexts: std::cell::RefCell<std::collections::HashSet<(usize, std::rc::Rc<[Skel]>)>>,
    /// Per heap address, how many DISTINCT `materialize` calls reconstructed it
    /// (a fresh `NewArray`/`NewObject` each). Filled during specialization. An
    /// address reconstructed by >= 2 materialize calls is realized as that many
    /// distinct runtime objects — an identity bug (a write to one copy is
    /// invisible to a read of another). Its creation pc is then escaped eagerly.
    dup_counts: std::cell::RefCell<HashMap<usize, usize>>,
    /// Creation pcs (`NewArray`/`NewObject`) whose objects must be escaped
    /// EAGERLY at construction (built once as a runtime variable that dominates
    /// every use) rather than kept as a foldable static object that `materialize`
    /// could reconstruct at multiple merge points. Grown to a fixpoint by
    /// `specialize_program`: each pass flags the creation pcs of objects that
    /// still duplicated, then re-specializes. Escaping at creation is always
    /// sound — it only costs folding — so over-flagging cannot break correctness.
    escape_at_creation: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Stress/verification mode (env `FORCE_ESCAPE_ALL`): escape EVERY object at
    /// its creation, not just the duplicating ones. This forgoes all object
    /// folding, so it is never used in production — but because escape-at-creation
    /// must be observationally transparent (it only changes whether an object is
    /// a static literal or a runtime variable, never its behavior), the residual
    /// must stay equivalent to the original under it. A test runs varied programs
    /// in this mode and checks node-equivalence; that is the soundness guard for
    /// the dominance property (a non-dominating construction would throw or read
    /// `undefined`, exactly the failure of the rejected flat-memo approach).
    /// A `Cell` so a test can toggle it on a freshly built client without racy
    /// process-global env mutation; defaults from the env at construction.
    force_escape_all: std::cell::Cell<bool>,
}

impl Js {
    /// Total `step` calls consumed by the last `specialize` over this client
    /// (diagnostic; used to calibrate the budgets).
    pub fn spec_steps_used(&self) -> u64 {
        self.spec_steps.get()
    }
    /// Residual blocks created by the last `specialize` (diagnostic).
    pub fn spec_blocks_used(&self) -> u64 {
        self.spec_blocks.get()
    }
    /// Accumulated state weight over the last `specialize` (the budgeted metric).
    pub fn spec_weight_used(&self) -> u64 {
        self.spec_weight.get()
    }
    /// Override the specialization weight budget for this client (the embedder's
    /// equivalent of the `SPEC_WEIGHT_BUDGET` env var, for hosts without an
    /// environment such as wasm).
    pub fn set_spec_budget(&mut self, budget: u64) {
        self.spec_budget = budget;
    }

    /// The environment defines Prepack's intrinsics (see `intrinsics`).
    pub fn set_prepack_intrinsics(&mut self) {
        self.intrinsics = PREPACK_INTRINSICS.to_vec();
    }

    /// Rely on React's contract (see `react`); the program must hold the
    /// model's functions (`react_model.js`).
    pub fn set_react(&mut self) {
        self.react = Some(react::React::new(&self.names));
    }
}

/// Prepack's intrinsic functions (see `Js::intrinsics`). (Not `__isAbstract`
/// and `__isIntegral`: they ask about Prepack's own abstract values, and
/// mean nothing at runtime.)
const PREPACK_INTRINSICS: &[&str] = &[
    "__abstract",
    "__abstractOrNull",
    "__abstractOrUndefined",
    "__abstractOrNullOrUndefined",
    "__optimize",
    "__optimizeReactComponentTree",
    "__makeSimple",
    "__makePartial",
    "__makeFinal",
    "__assumeDataProperty",
    "__assume",
    "__debugValue",
    "__evaluatePureFunction",
    "__eagerlyRequireModuleDependencies",
    "__residual",
];

/// The intrinsics whose call is an unknown value of the type they name.
const TYPED_INTRINSICS: &[&str] = &["__abstract", "__abstractOrNull", "__abstractOrUndefined", "__abstractOrNullOrUndefined"];

/// What a closure made once gives the residual function made for it
/// (`Js::residual_fn_for_closure`) for one of its captures: the value, or
/// the value a variable's final cell (`ObjClass::FinalCell`: its one write
/// done) holds, the cell then a cell of the body's own.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum CapForm {
    Value(Shape),
    FinalCell(Shape),
}

/// What the body of a closure's residual function knows of a value it is
/// given (see `CapForm`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Shape {
    /// A runtime value, passed in.
    Runtime,
    /// A static primitive (a binding never reassigned), not passed.
    Static(Abs),
    /// A function, passed in, whose code (`fid`) and captures are known:
    /// calls of it run that code (`facts::KnownFn`; `object` its). Its
    /// captures' runtime values are passed in too (after the closure's own
    /// captures, in the order `Js::import_paths` gives).
    /// `statics`: the static methods of its own a host model reads (see
    /// `Js::carried_statics`).
    Fn { fid: usize, caps: Vec<CapForm>, object: crate::facts::FnObject, methods: Vec<(String, Shape)>, statics: Vec<(String, Shape)> },
    /// A handle of a host model (see `react::is_handle`), passed in: of
    /// this kind and static parts (the module `require(name)` gave, ...);
    /// its parts that are values (`react::handle_value_parts`: the function
    /// `React.forwardRef` was given, ...), by index, passed in too (after
    /// it, in the order `Js::import_paths` gives), what is known of each.
    Handle(String, Vec<RExpr>, Vec<(usize, Shape)>),
    /// The value taken at `index` (the closure's own captures, then the
    /// values `Js::import_paths` locates), met again: not passed again (a
    /// handle's kind and static parts in `handle`).
    Alias { index: usize, handle: Option<(String, Vec<RExpr>)> },
}

/// The values a residual function is given so far, by identity (see
/// `Shape::Alias`): a heap object, or a runtime variable.
struct Taker {
    next: usize,
    ids: HashMap<TakeKey, (usize, Option<(String, Vec<RExpr>)>)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TakeKey {
    Addr(usize),
    Var(usize),
}

impl Taker {
    fn key(v: &Abs) -> Option<TakeKey> {
        match v {
            Abs::Ref(a) => Some(TakeKey::Addr(*a)),
            Abs::Dyn(RExpr::Var(x)) => Some(TakeKey::Var(*x)),
            _ => None,
        }
    }

    /// `v` given at the next index (a handle's kind and static parts, see
    /// `Js::handle_parts`).
    fn take(&mut self, v: &Abs, heap: &Heap) {
        // (A handle with value parts met again is its runtime value only:
        // its parts' variables are its first form's.)
        let handle = match v {
            Abs::Ref(a) => Js::handle_parts(heap, *a).filter(|(k, _)| react::handle_value_parts(k).is_empty()),
            _ => None,
        };
        if let Some(k) = Taker::key(v) {
            self.ids.entry(k).or_insert((self.next, handle));
        }
        self.next += 1;
    }

    fn alias(&self, v: &Abs) -> Option<Shape> {
        let (index, handle) = self.ids.get(&Taker::key(v)?)?.clone();
        Some(Shape::Alias { index, handle })
    }
}

impl CapForm {
    const PASSED: CapForm = CapForm::Value(Shape::Runtime);
}

/// A value a residual function's body is given for one of a closure's
/// captures (see `Js::taken_values`).
struct Taken {
    cell: bool,
    value: crate::facts::KnownVal,
}

/// Where a value a closure passes its residual function lies, from the
/// closure's captures: capture `top` (the value of the final cell it is when
/// `top_cell`), then each step into the function there.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct ImportPath {
    top: usize,
    top_cell: bool,
    steps: Vec<PathStep>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum PathStep {
    /// Its `j`th capture (the value of the final cell it is when `cell`).
    Cap(usize, bool),
    /// The method its prototype has of this name (a class's).
    Method(String),
    /// Its own property of this name (a static method a host model reads:
    /// see `Js::carried_statics`).
    Static(String),
    /// A host model handle's part at this index (see `Shape::Handle`).
    Part(usize),
}

/// The captures of a class constructor its source is passed (see
/// `FuncDef::class_source`).
#[derive(Clone, Debug)]
pub struct ClassSourceCaps {
    /// The variables its source names, as the constructor's captures, in
    /// order.
    pub caps: Vec<usize>,
    /// Per variable: the members whose code names it (a prototype method by
    /// its name; `constructor` for the constructor and instance fields,
    /// `static` for any other member). A source leaving some methods out
    /// is passed only those another member names (`RExpr::ClassSrc::keep`).
    pub users: Vec<Vec<String>>,
}

/// A generated residual function: `function __rf{id}(cap.., param..) { body }`.
pub struct ResidualFn {
    /// The source function it specializes (`None` for a generator's resume
    /// function, which starts mid-body).
    pub fid: Option<usize>,
    pub ncaptured: usize,
    pub nparams: usize,
    /// The residual variables bound to its parameters, in order: the
    /// `ncaptured` captures, then the `nparams` parameters.
    pub param_vars: Vec<usize>,
    /// Which of the source function's captures it takes, when its body
    /// reads only some (`ncaptured` counts those): a closure made of it
    /// passes only these. `None`: all.
    pub cap_keep: Option<Vec<bool>>,
    /// Per capture of the source function: it is a variable's final cell
    /// (`ObjClass::FinalCell`) passed as its value, not as the cell (see
    /// `CapForm::FinalCell`). Its body reads the cell's value as the
    /// capture itself.
    pub unboxed: Vec<bool>,
    /// How many values it takes after the source function's captures:
    /// what functions it knows the code of captured (see `Shape::Fn`).
    pub imports: usize,
    /// How many values it takes after those (`react`'s hoisted elements).
    pub hoisted: usize,
    pub body: Program<Op, Cond>,
    /// The function's JS `name` (what `f.name` reads in the original).
    pub js_name: String,
    /// The function's JS `length`.
    pub js_length: usize,
    /// What kind of function it is (whether it can be constructed, how it
    /// binds `this`).
    pub kind: FnKind,
    /// The function is materialized as a runtime value somewhere (so its
    /// residual form needs its `name`, and a factory when it captures).
    pub used_as_value: bool,
    /// A generator function (`function*`).
    pub generator: bool,
    /// An async function.
    pub is_async: bool,
    /// Strict code (its residual must be too: `this`, writes to undeclared or
    /// read-only targets).
    pub strict: bool,
    /// A function that captures and reads `arguments`: the variable its
    /// arguments object arrives in. Its flat form takes it as a parameter
    /// right after the captures (a direct call passes a fresh arguments
    /// object; the factory's function passes its own `arguments`); its nested
    /// form binds it to the native `arguments`. (A capture-free function reads
    /// the native `arguments` itself.)
    pub args_var: Option<usize>,
    /// Some value of it is a fresh function object (`RExpr::NewFn`): it has
    /// a factory of no captures.
    pub fresh_values: bool,
    /// A base class's constructor without captures, materialized with its
    /// own prototype as `C.prototype` (see `Js::class_own_prototype`): the
    /// residual's value is a `class`. `as_function`: also materialized as a
    /// plain function (its prototype defined).
    pub as_class: bool,
    pub as_function: bool,
}

impl Js {
    pub fn new(program: &[FuncDef]) -> Self {
        let mut code = Vec::new();
        let mut entries = vec![0; program.len()];
        let mut nslots = vec![0; program.len()];
        let mut ncaptured = vec![0; program.len()];
        let mut nparams = vec![0; program.len()];
        let arguments_slot: Vec<Option<usize>> = program.iter().map(|f| f.arguments_slot).collect();
        let mut aux = CompileAux::default();

        for (fid, f) in program.iter().enumerate() {
            entries[fid] = code.len();
            ncaptured[fid] = f.ncaptured;
            nparams[fid] = f.nparams;
            // Scratch slots for switch discriminants are appended after the
            // declared locals; the high-water mark becomes the real slot count.
            aux.next_slot = f.nslots;
            aux.max_slot = f.nslots;
            compile_stmts(&f.body, &mut code, &mut aux);
            nslots[fid] = aux.max_slot;
            code.push(Instr::PushUndef);
            code.push(Instr::Ret);
        }

        let mut leaders = vec![false; code.len()];
        let mut loop_head = vec![false; code.len()];
        let mut loop_modified: Vec<Vec<usize>> = vec![Vec::new(); code.len()];
        let mut loop_back: Vec<usize> = vec![0; code.len()];
        for (j, i) in code.iter().enumerate() {
            match i {
                Instr::Jmp(t) => {
                    leaders[*t] = true;
                    if *t <= j {
                        loop_head[*t] = true;
                        loop_back[*t] = j;
                        let mut m: Vec<usize> = code[*t..=j]
                            .iter()
                            .filter_map(|ins| match ins {
                                Instr::Store(s) => Some(*s),
                                _ => None,
                            })
                            .collect();
                        m.sort_unstable();
                        m.dedup();
                        loop_modified[*t] = m;
                    }
                }
                Instr::JmpIfFalsy(t) => leaders[*t] = true,
                _ => {}
            }
        }
        // A switch join is reached by fall-through (no jump targets it), so mark
        // it a leader explicitly; otherwise dynamic-switch arms would not merge.
        for &e in &aux.switch_ends {
            if e < leaders.len() {
                leaders[e] = true;
            }
        }
        // A `catch` is entered by a (dynamic) `throw` transferring control, not a
        // static jump, so mark catch entries as leaders too.
        for &c in &aux.catch_pcs {
            if c < leaders.len() {
                leaders[c] = true;
            }
        }

        // Per loop-head pc: slots whose object is provably loop-INVARIANT read-only
        // (never mutated nor reassigned in the loop, with all mutations attributed),
        // so they may stay STATIC across a residualizing loop instead of being
        // materialized to a runtime variable. This keeps a tree-walk interpreter's
        // static AST `node` foldable; the mutated tape/byte arrays are still
        // materialized. `analyze_loop_mutations` bails (→ no invariants → original
        // behavior) on any loop it can't analyze precisely.
        let max_slots = nslots.iter().copied().max().unwrap_or(0);
        // Per loop head: the slots the loop reads.
        let mut loop_reads: Vec<Vec<bool>> = vec![Vec::new(); code.len()];
        for pc in 0..code.len() {
            if loop_head[pc] {
                let mut read = vec![false; max_slots];
                for ins in &code[pc..=loop_back[pc]] {
                    if let Instr::Load(sl) = ins {
                        if *sl < max_slots {
                            read[*sl] = true;
                        }
                    }
                }
                loop_reads[pc] = read;
            }
        }
        let mut loop_invariant: Vec<Vec<bool>> = vec![Vec::new(); code.len()];
        let mut loop_mut_bases: Vec<Vec<usize>> = vec![Vec::new(); code.len()];
        for pc in 0..code.len() {
            if loop_head[pc] {
                let (bases, all_attributed) =
                    analyze_loop_mutations(&code, pc, loop_back[pc] + 1, &leaders, max_slots);
                if all_attributed {
                    let modified = &loop_modified[pc];
                    // Keep an object STATIC only when it both (a) is loop-invariant
                    // read-only AND (b) drives dispatch (its fields feed a branch) —
                    // the tree-walk interpreter's `node`. A loop-invariant object
                    // that is mere data (never branched on) is materialized instead,
                    // so its literal is emitted once, not duplicated at every use.
                    let drivers =
                        analyze_dispatch_drivers(&code, pc, loop_back[pc] + 1, &leaders, max_slots);
                    let inv: Vec<bool> = (0..max_slots)
                        .map(|slot| !bases[slot] && !modified.contains(&slot) && drivers[slot])
                        .collect();
                    loop_invariant[pc] = inv;
                    loop_mut_bases[pc] = (0..max_slots).filter(|&s| bases[s]).collect();
                }
            }
        }

        let mut if_join: Vec<Option<(usize, Vec<usize>)>> = vec![None; code.len()];
        let mut if_global_mods: Vec<Vec<String>> = vec![Vec::new(); code.len()];
        let mut if_forward_joins: Vec<Vec<(usize, Vec<usize>, Vec<String>)>> = vec![Vec::new(); code.len()];
        let mut if_arm_calls: Vec<bool> = vec![false; code.len()];
        for (jz, end) in aux.ifs {
            if_arm_calls[jz] = code[jz + 1..end].iter().any(|ins| matches!(ins, Instr::Call(_) | Instr::CallMethod(_) | Instr::NewOp(_)));
            let mut m: Vec<usize> = code[jz + 1..end]
                .iter()
                .filter_map(|ins| match ins {
                    Instr::Store(s) => Some(*s),
                    _ => None,
                })
                .collect();
            m.sort_unstable();
            m.dedup();
            if_join[jz] = Some((end, m));
            let mut gm: Vec<String> = code[jz + 1..end]
                .iter()
                .filter_map(|ins| match ins {
                    Instr::SetGlobalOp(n) => Some(n.clone()),
                    _ => None,
                })
                .collect();
            gm.sort_unstable();
            gm.dedup();
            if_global_mods[jz] = gm;
            // A forward jump out of the `if` to a point its fall-through path
            // also reaches without going around a loop (a `continue`'s target,
            // a labeled block's end): another join of the same paths.
            let mut targets: Vec<usize> = code[jz + 1..end]
                .iter()
                .filter_map(|ins| match ins {
                    Instr::Jmp(t) if *t > end && *t <= code.len() && !code[end..*t].iter().any(|i| matches!(i, Instr::Jmp(b) if *b <= jz) || matches!(i, Instr::Ret | Instr::RerunAtRuntime)) => Some(*t),
                    _ => None,
                })
                .collect();
            targets.sort_unstable();
            targets.dedup();
            for t in targets.into_iter().rev() {
                let collect_stores = |range: &[Instr]| {
                    let mut m: Vec<usize> = range.iter().filter_map(|ins| match ins { Instr::Store(s) => Some(*s), _ => None }).collect();
                    m.sort_unstable();
                    m.dedup();
                    m
                };
                let mut g: Vec<String> = code[jz + 1..t].iter().filter_map(|ins| match ins { Instr::SetGlobalOp(n) => Some(n.clone()), _ => None }).collect();
                g.sort_unstable();
                g.dedup();
                let m = collect_stores(&code[jz + 1..t]);
                if !m.is_empty() || !g.is_empty() {
                    if_forward_joins[jz].push((t, m, g));
                }
            }
        }

        let mut if_heap_modified: Vec<Vec<usize>> = vec![Vec::new(); code.len()];
        for (jz, mods) in aux.heap_mods {
            if_heap_modified[jz] = mods;
        }

        // Per (func, slot): does the slot's value flow into an array-INDEX
        // position (`a[slot]`)? Such a slot is a *dispatch index* — if it is also
        // STATIC at a control-flow join it must stay SPLIT (polyvariant) rather
        // than merge to one dynamic variable, or the dispatch (`a[slot]`) could
        // never fold and the interpreter never compiles away. Computed coarsely:
        // a `Load(slot)` immediately preceding a `GetIndex` (the direct `a[slot]`
        // shape). Missing a computed index (`a[slot+1]`) only forgoes a fold, so
        // the approximation is safe.
        let drives_dispatch: Vec<Vec<bool>> = (0..program.len())
            .map(|fid| {
                let lo = entries[fid];
                let hi = entries.get(fid + 1).copied().unwrap_or(code.len());
                let mut dd = vec![false; nslots[fid]];
                for pc in (lo + 1)..hi {
                    if matches!(code[pc], Instr::GetIndex) {
                        if let Instr::Load(slot) = code[pc - 1] {
                            if slot < dd.len() {
                                dd[slot] = true;
                            }
                        }
                    }
                }
                dd
            })
            .collect();

        // Per loop-head pc: the slots referenced in the loop's HEADER condition
        // (the `Load`s from the head up to its exit `JmpIfFalsy`, within a short
        // window). These are the loop's *guard* slots — a static-valued guard that
        // changes across iterations is an INDUCTION variable bounding the loop, so
        // the loop must keep unrolling (`for (i=0;i<10;i++)` stays static). A
        // differing static value that is NOT a guard is an ACCUMULATOR, which in a
        // data-dependent loop grows unboundedly and must generalize. Used by the
        // growth whistle to tell the two apart.
        let mut loop_guards: Vec<Vec<usize>> = vec![Vec::new(); code.len()];
        // (And the globals the condition reads: a script's top-level loop
        // counts in a global.)
        let mut loop_guard_globals: Vec<Vec<String>> = vec![Vec::new(); code.len()];
        for pc in 0..code.len() {
            if loop_head[pc] {
                let mut g = Vec::new();
                let mut gg = Vec::new();
                for j in pc..(pc + 16).min(code.len()) {
                    match &code[j] {
                        Instr::Load(s) => g.push(*s),
                        Instr::PushGlobal(n) => gg.push(n.clone()),
                        Instr::JmpIfFalsy(_) => break,
                        _ => {}
                    }
                }
                g.sort_unstable();
                g.dedup();
                gg.sort_unstable();
                gg.dedup();
                loop_guard_globals[pc] = gg;
                if env_flag!("GUARD_DEBUG") {
                    eprintln!("[GUARD] loop_head pc={} guards={:?} window={:?}", pc, g,
                        (pc..(pc+16).min(code.len())).map(|j| (j, &code[j])).collect::<Vec<_>>());
                }
                loop_guards[pc] = g;
            }
        }

        // A loop's exit test: the first conditional jump after its head that
        // leaves the loop (its target follows the back edge `Jmp(head)`), not
        // a short-circuit inside a compound condition (`first || test`, how a
        // `do..while` lowers).
        let loop_cond_of: HashMap<usize, usize> = {
            let mut m = HashMap::new();
            for pc in 0..code.len() {
                if loop_head[pc] {
                    let exits = |j: usize| match code[j] {
                        Instr::JmpIfFalsy(t) => t > 0 && t <= code.len() && matches!(code[t - 1], Instr::Jmp(h) if h == pc),
                        _ => false,
                    };
                    let found = (pc..(pc + 64).min(code.len()))
                        .find(|&j| exits(j))
                        .or_else(|| (pc..(pc + 64).min(code.len())).find(|&j| matches!(code[j], Instr::JmpIfFalsy(_))));
                    if let Some(j) = found {
                        m.insert(j, pc);
                    }
                }
            }
            m
        };
        // For a loop whose own test is a constant (`for (;;)`, `while (true)`),
        // the conditional jumps in its body that guard an exit from it (a
        // `break` or `return` in the `if`): only those end it, so one deciding
        // dynamically puts the loop under dynamic control.
        let mut loop_exit_branch_of: HashMap<usize, Vec<usize>> = HashMap::new();
        for (&test, &head) in &loop_cond_of {
            let constant = test == head + 1 && matches!(code[head], Instr::PushBool(true));
            if !constant {
                continue;
            }
            let back = loop_back[head];
            for jz in head..=back {
                if jz == test {
                    continue;
                }
                let Some((end, _)) = &if_join[jz] else { continue };
                let exits = code[jz + 1..*end].iter().any(|ins| match ins {
                    Instr::Jmp(t) => *t < head || *t > back,
                    Instr::Ret | Instr::RerunAtRuntime => true,
                    _ => false,
                });
                if exits {
                    loop_exit_branch_of.entry(jz).or_default().push(head);
                }
            }
        }
        // Per loop head: the guard slots used for nothing but the loop's test
        // and their own `++`/`--`/`+= c` (a counter that only bounds the
        // loop: `for (var k = 0; k < 8; k++)` around a body not reading k).
        let mut loop_counters: Vec<Vec<usize>> = vec![Vec::new(); code.len()];
        for (&test, &head) in &loop_cond_of {
            let back = loop_back[head];
            for &g in &loop_guards[head] {
                let mut only_counting = true;
                let mut j = head;
                while j <= back {
                    if let Instr::Load(sl) = &code[j] {
                        if *sl == g && j > test {
                            let step = |a: &Instr, b: &Instr, c: &Instr| {
                                matches!((a, b, c), (Instr::OpaqueOp { op: o1, .. }, Instr::OpaqueOp { op: o2, .. }, Instr::Store(s2)) if o1 == "tonumeric" && (o2 == "inc" || o2 == "dec") && *s2 == g)
                                    || matches!((a, b, c), (Instr::PushNum(_), Instr::Bin(Bop::Add | Bop::Sub), Instr::Store(s2)) if *s2 == g)
                            };
                            if j + 3 <= back && step(&code[j + 1], &code[j + 2], &code[j + 3]) {
                                j += 4;
                                continue;
                            }
                            only_counting = false;
                            break;
                        }
                    }
                    j += 1;
                }
                if only_counting {
                    loop_counters[head].push(g);
                }
            }
        }
        let fn_guards: Vec<Vec<bool>> = (0..program.len())
            .map(|f| {
                let lo = entries[f];
                let hi = if f + 1 < program.len() { entries[f + 1] } else { code.len() };
                let mut g = vec![false; program[f].nslots.max(1)];
                for pc in lo..hi {
                    for &sl in &loop_guards[pc] {
                        if sl < g.len() {
                            g[sl] = true;
                        }
                    }
                }
                g
            })
            .collect();
        let is_recursive = compute_recursive(&entries, &code, program.len());
        let fn_reach = compute_fn_reach(&entries, &code, program.len());
        let pushed_fns: Vec<usize> = {
            let set: std::collections::BTreeSet<usize> =
                code.iter().filter_map(|i| if let Instr::PushFunc(f) = i { Some(*f) } else { None }).collect();
            set.into_iter().collect()
        };
        let main = program.iter().position(|f| f.name == "main").expect("need main");
        let names = program.iter().map(|f| f.name.to_string()).collect();
        // A function "has a try" if its own code (not callees) contains a handler.
        let has_try: Vec<bool> = (0..program.len())
            .map(|fid| {
                let lo = entries[fid];
                let hi = entries.get(fid + 1).copied().unwrap_or(code.len());
                code[lo..hi].iter().any(|i| matches!(i, Instr::PushHandler { .. } | Instr::TryFinally { .. }))
            })
            .collect();

        let nargs_in: Vec<usize> = program.iter().map(|f| f.ncaptured + f.nparams).collect();
        let live_in = compute_liveness(&code, &entries, &nslots, &has_try, &nargs_in);

        Js {
            code,
            leaders,
            live_in,
            loop_head,
            loop_modified,
            if_join,
            if_global_mods,
            if_arm_calls,
            if_forward_joins,
            if_heap_modified,
            drives_dispatch,
            loop_guards,
            loop_guard_globals,
            loop_counters,
            fn_guards,
            loop_invariant,
            loop_reads,
            loop_mut_bases,
            entries,
            nslots,
            ncaptured,
            nparams,
            arguments_slot,
            fn_kinds: program.iter().map(|f| f.kind).collect(),
            lengths: program.iter().map(|f| f.length).collect(),
            is_async: program.iter().map(|f| f.is_async).collect(),
            unpristine: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            // (`PE_NO_PRISTINE`: assume nothing about built-ins, for debugging.)
            all_unpristine: std::cell::Cell::new(env_flag!("PE_NO_PRISTINE")),
            assumed_pristine: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            fresh_freezes: std::cell::Cell::new(0),
            pushed_fns,
            array_prelude: program
                .iter()
                .enumerate()
                .filter_map(|(fid, f)| f.name.strip_prefix("__pe_Array_").map(|m| (m.to_string(), fid)))
                .collect(),
            regex_cache: std::cell::RefCell::new(HashMap::new()),
            in_residual_body: std::cell::Cell::new(false),
            loop_cond_seen: std::cell::RefCell::new(HashMap::new()),
            loop_cond_of,
            loop_exit_branch_of,
            loop_exit_dynamic: std::cell::RefCell::new(std::collections::HashSet::new()),
            collection_prelude: program
                .iter()
                .enumerate()
                .filter_map(|(fid, f)| {
                    let rest = f.name.strip_prefix("__pe_")?;
                    let (kind, m) = rest.split_once('_')?;
                    matches!(kind, "Map" | "Set").then(|| (format!("{kind}.{m}"), fid))
                })
                .collect(),
            fn_reach,
            materialized_fids: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            exposed_fns: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            escaped_accessors: std::cell::Cell::new(false),
            fn_strict: program.iter().map(|f| f.strict).collect(),
            mapped_arguments: program.iter().map(|f| f.mapped_arguments).collect(),
            script_decls: program.iter().flat_map(|f| f.script_globals.iter().cloned()).collect(),
            entry_name: program.iter().find_map(|f| f.script_entry.clone()).unwrap_or_else(|| "main".to_string()),
            object_temps: std::cell::RefCell::new(std::collections::HashSet::new()),
            maybe_primitive_escapes: std::cell::RefCell::new(std::collections::HashSet::new()),
            cell_vars: std::cell::RefCell::new(std::collections::HashSet::new()),
            straight_probe: std::cell::Cell::new(false),
            straight_failed: std::cell::Cell::new(false),
            building_fns: std::cell::RefCell::new(std::collections::HashSet::new()),
            referenced_building: std::cell::RefCell::new(std::collections::HashSet::new()),
            fn_cell_captures: program.iter().map(|f| f.cell_captures.clone()).collect(),
            proto_methods: program.iter().map(|f| f.proto_methods.clone()).collect(),
            this_reads: program.iter().map(|f| f.this_reads.clone()).collect(),
            symbol_temps: std::cell::RefCell::new(std::collections::HashSet::new()),
            fn_class_source: program.iter().map(|f| f.class_source.clone()).collect(),
            fn_this_forward: program.iter().map(|f| f.this_forward).collect(),
            pending_proto: std::cell::Cell::new(None),
            proto_taken: std::cell::Cell::new(false),
            mat_closure_depth: std::cell::Cell::new(0),
            react: None,
            react_building: std::cell::Cell::new(None),
            react_root_memo: RefCell::new(HashMap::new()),
            residual_strict: std::cell::Cell::new(false),
            current_body: std::cell::Cell::new(None),
            probing_known_call: std::cell::Cell::new(false),
            mat_deferred: std::cell::RefCell::new(Vec::new()),
            mat_in_progress: std::cell::RefCell::new(std::collections::HashSet::new()),
            class_snapshots: std::cell::RefCell::new(HashMap::new()),
            shared_fn_objects: std::cell::RefCell::new(HashMap::new()),
            is_recursive,
            has_try,
            names,
            main,
            residual_fns: std::cell::RefCell::new(Vec::new()),
            fn_memo: std::cell::RefCell::new(HashMap::new()),
            fn_variant_memo: std::cell::RefCell::new(HashMap::new()),
            no_unbox_fids: std::cell::RefCell::new(std::collections::HashSet::new()),
            resume_memo: std::cell::RefCell::new(HashMap::new()),
            halt_at: std::cell::RefCell::new(Vec::new()),
            residual_try_stack: std::cell::RefCell::new(Vec::new()),
            probing: std::cell::Cell::new(false),
            try_taint: std::cell::Cell::new(false),
            spec_steps: std::cell::Cell::new(0),
            spec_blocks: std::cell::Cell::new(0),
            spec_weight: std::cell::Cell::new(0),
            spec_budget: std::env::var("SPEC_WEIGHT_BUDGET")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(SPEC_WEIGHT_BUDGET),
            intrinsics: Vec::new(),
            facts_off: env_flag!("PE_NO_FACTS"),
            choices_off: env_flag!("PE_NO_CHOICES"),
            declared_types: std::cell::RefCell::new(HashMap::new()),
            pending_fixed: std::cell::RefCell::new(HashMap::new()),
            pending_info: std::cell::RefCell::new(HashMap::new()),
            simple_vars: std::cell::RefCell::new(std::collections::HashSet::new()),
            eager_stores: std::cell::Cell::new(false),
            creation_pc: std::cell::RefCell::new(HashMap::new()),
            heap_field_ids: std::cell::RefCell::new(HashMap::new()),
            aux_ids: std::cell::RefCell::new(HashMap::new()),
            residual_var_ids: std::cell::RefCell::new(HashMap::new()),
            passed_leader: std::cell::Cell::new(None),
            clobber_ids: std::cell::RefCell::new(HashMap::new()),
            block_hist: std::cell::RefCell::new(HashMap::new()),
            branched_contexts: std::cell::RefCell::new(std::collections::HashSet::new()),
            dup_counts: std::cell::RefCell::new(HashMap::new()),
            escape_at_creation: std::cell::RefCell::new(std::collections::HashSet::new()),
            force_escape_all: std::cell::Cell::new(env_flag!("FORCE_ESCAPE_ALL")),
        }
    }

    /// Test/verification hook: force EVERY object to escape at its creation site
    /// (see the `force_escape_all` field). Used by the escape-at-creation
    /// transparency test; never called in production.
    pub fn set_force_escape_all(&self, v: bool) {
        self.force_escape_all.set(v);
    }

    /// Residual functions generated during specialization (for the back-end).
    /// Treat these built-in names (or, with `all`, every built-in) as unknown
    /// runtime values: the program may replace them (see `pristine`).
    pub fn set_unpristine(&self, names: &std::collections::BTreeSet<String>, all: bool) {
        *self.unpristine.borrow_mut() = names.clone();
        self.all_unpristine.set(all);
    }

    /// The built-in names this specialization assumed standard.
    pub fn assumed_pristine(&self) -> std::collections::BTreeSet<String> {
        self.assumed_pristine.borrow().clone()
    }

    /// May the specialization assume the built-in `name` (a global such as
    /// `String`, or the root of `Array.prototype.map`) is the standard one?
    /// Yes unless the driver found that the program may write it (see
    /// `crate::pristine`); the assumption is recorded so the driver can check
    /// it against the residual's writes. Names that are not built-ins carry no
    /// assumption.
    fn pristine(&self, name: &str) -> bool {
        if !crate::pristine::tracked(name) {
            return true;
        }
        if self.all_unpristine.get() || self.unpristine.borrow().contains(name) {
            return false;
        }
        self.assumed_pristine.borrow_mut().insert(name.to_string());
        true
    }

    /// Is the entry function strict code (then `main` is emitted strict)?
    pub fn main_is_strict(&self) -> bool {
        self.fn_strict[self.main]
    }

    /// Is the entry function async (then `main` is emitted `async`)?
    pub fn main_is_async(&self) -> bool {
        self.is_async[self.main]
    }

    /// The script's top-level declarations the residual declares, (name,
    /// lexical).
    pub fn script_decls(&self) -> &[(String, bool)] {
        &self.script_decls
    }

    /// The name of the residual's entry function.
    pub fn entry_name(&self) -> &str {
        &self.entry_name
    }

    /// Is `name` a script's top-level `let`/`const`/`class` (a global
    /// binding that is not a property of the global object)?
    fn is_lexical_global(&self, name: &str) -> bool {
        self.script_decls.iter().any(|(n, lexical)| *lexical && n == name)
    }

    pub fn residual_fns(&self) -> std::cell::Ref<'_, Vec<ResidualFn>> {
        self.residual_fns.borrow()
    }

    /// Coalesce residual variables (see `coalesce`) in the specialized `main`
    /// program and in every generated residual function, keeping each one's
    /// parameters (and the input) as they are.
    /// Clean up the residual for output: fold single-use temporaries into
    /// their uses (`inline::inline_temps`), then coalesce variables, in `main`
    /// and every residual function.
    /// (`PE_NO_CLEANUP` skips it, to debug the raw residual.)
    pub fn coalesce(&self, main: &mut Program<Op, Cond>) {
        if env_flag!("PE_NO_CLEANUP") {
            return;
        }
        let mut keep: std::collections::HashSet<usize> = std::collections::HashSet::new();
        keep.insert(self.input_var());
        keep.insert(ARGUMENTS_VAR_ID);
        crate::inline::strip_bound_methods(main);
        crate::inline::drop_number_coercions(main, &keep);
        crate::inline::drop_dead_defs(main, &keep, &|e, num, defs| self.pure_builtin_call(e, num, defs));
        crate::inline::hoist_common_prefix(main);
        crate::inline::inline_temps(main, &keep);
        // (Inlining can leave a definition dead that was not: a call whose
        // fresh target is now the literal it was made from.)
        crate::inline::drop_dead_defs(main, &keep, &|e, num, defs| self.pure_builtin_call(e, num, defs));
        crate::inline::fold_global_base(main, &keep);
        // (Until nothing more folds: a value folded to a literal may then be
        // propagated.)
        for _ in 0..4 {
            if !crate::inline::fold_literals(main, &keep) {
                break;
            }
            crate::inline::drop_dead_defs(main, &keep, &|e, num, defs| self.pure_builtin_call(e, num, defs));
            crate::inline::inline_temps(main, &keep);
        }
        crate::inline::trim_holes_before_length(main);
        crate::coalesce::coalesce_vars(main, &keep);
        for rf in self.residual_fns.borrow_mut().iter_mut() {
            let keep = Js::residual_fn_keep(rf);
            self.clean_up(&mut rf.body, &keep);
            crate::coalesce::coalesce_vars(&mut rf.body, &keep);
        }
    }

    /// The variables a residual function's cleanup keeps: its parameters
    /// and `arguments`.
    fn residual_fn_keep(rf: &ResidualFn) -> std::collections::HashSet<usize> {
        let mut keep: std::collections::HashSet<usize> = std::collections::HashSet::new();
        keep.insert(ARGUMENTS_VAR_ID);
        keep.extend(rf.param_vars.iter().copied());
        keep.extend(rf.args_var);
        keep
    }

    /// The cleanup of a residual function's body for output (see
    /// `coalesce`), but coalescing its variables.
    fn clean_up(&self, body: &mut Program<Op, Cond>, keep: &std::collections::HashSet<usize>) {
        crate::inline::strip_bound_methods(body);
        crate::inline::drop_number_coercions(body, keep);
        crate::inline::drop_dead_defs(body, keep, &|e, num, defs| self.pure_builtin_call(e, num, defs));
        crate::inline::hoist_common_prefix(body);
        crate::inline::inline_temps(body, keep);
        crate::inline::drop_dead_defs(body, keep, &|e, num, defs| self.pure_builtin_call(e, num, defs));
        crate::inline::fold_global_base(body, keep);
        for _ in 0..4 {
            if !crate::inline::fold_literals(body, keep) {
                break;
            }
            crate::inline::drop_dead_defs(body, keep, &|e, num, defs| self.pure_builtin_call(e, num, defs));
            crate::inline::inline_temps(body, keep);
        }
        crate::inline::trim_holes_before_length(body);
    }


    /// Stable residual var for a residual function's i-th captured param / j-th
    /// real param. Disjoint id bands so distinct residual functions don't clash.
    fn residual_cap_var(&self, rfid: usize, i: usize) -> usize {
        self.residual_var(0, rfid, i)
    }
    fn residual_param_var(&self, rfid: usize, j: usize) -> usize {
        self.residual_var(1, rfid, j)
    }

    /// The variable of a residual function's explicit `arguments` parameter
    /// (see `ResidualFn::args_var`).
    fn residual_args_var(&self, rfid: usize) -> usize {
        self.residual_var(2, rfid, 0)
    }

    /// A residual function's parameter variable, interned by `(kind,
    /// rfid, i)` (0: its `i`-th taken value, 1: its `i`-th parameter, 2: its
    /// `arguments`, 3: a root's own value, see `react`): one id each, apart
    /// from every other band.
    fn residual_var(&self, kind: u8, rfid: usize, i: usize) -> usize {
        let mut ids = self.residual_var_ids.borrow_mut();
        let n = ids.len();
        *ids.entry((kind, rfid, i)).or_insert(3_650_000_000 + n)
    }

    /// Get-or-generate the residual function for source `fid`. Captures are
    /// passed as runtime args, so one residual function per source fid. The body
    /// is produced by a reentrant `engine::specialize` with captured/param slots
    /// bound to the residual function's parameter variables.
    fn residual_fn_for(&self, fid: usize) -> usize {
        if let Some(&r) = self.fn_memo.borrow().get(&fid) {
            return r;
        }
        let rfid = self.residual_fns.borrow().len();
        self.fn_memo.borrow_mut().insert(fid, rfid);
        self.make_residual_fn(fid, rfid, &[])
    }


    /// How a closure of `fid` made once (`once`) at `addr` passes each of
    /// its `captured` values (see `CapForm`). A final cell is passed as its
    /// value, and a function's code is known, only when that value reaches
    /// neither the closure nor one being made (it is then made first, as a
    /// capture by value: see `mat_contents`).
    fn cap_forms(&self, fid: usize, addr: usize, captured: &[Abs], once: bool, heap: &Heap) -> Vec<CapForm> {
        self.cap_forms_with(fid, addr, captured, once, heap, false)
    }

    /// `cap_forms`, then (`with_self`) what the residual function knows of
    /// the closure itself (its code, methods, ...: `Shape::Fn`), as a form
    /// after its captures': the closure is no value it takes, but what that
    /// knows of it is (see `passed_values`).
    fn cap_forms_with(&self, fid: usize, addr: usize, captured: &[Abs], once: bool, heap: &Heap, with_self: bool) -> Vec<CapForm> {
        if !once {
            return vec![CapForm::PASSED; captured.len()];
        }
        let plain = self.no_unbox_fids.borrow().contains(&fid) || env_flag!("PE_NO_UNBOX_CELLS");
        // (What the residual function may take besides its captures: see
        // `MAX_TAKEN`.)
        // (Nor, for a function reading `arguments`, any: unless its residual
        // function is a model body knowing the closure itself, which does
        // not run its code.)
        let mut budget = if plain || (self.arguments_slot[fid].is_some() && !with_self) { 0 } else { MAX_TAKEN.saturating_sub(captured.len()) };
        let reaches_made = |v: &Abs| match v {
            Abs::Ref(r) => {
                let mut reach = std::collections::HashSet::new();
                Js::reachable(heap, *r, &mut reach);
                let making = self.mat_in_progress.borrow();
                reach.contains(&addr) || reach.iter().any(|x| making.contains(x))
            }
            _ => false,
        };
        // (How each is passed: its final cell's value, or as it is.)
        let unboxed: Vec<Option<Abs>> = captured
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let cell = self.fn_cell_captures[fid].get(i).copied().unwrap_or(false);
                Js::final_cell_value(heap, c).filter(|v| cell && !plain && !reaches_made(v))
            })
            .collect();
        // (The values it is given, its captures first: one met again in
        // what it knows is not given again, see `Shape::Alias`.)
        let mut taker = Taker { next: 0, ids: HashMap::new() };
        for (c, u) in captured.iter().zip(&unboxed) {
            taker.take(u.as_ref().unwrap_or(c), heap);
        }
        let mut forms = Vec::with_capacity(captured.len());
        for (i, c) in captured.iter().enumerate() {
            let cell = self.fn_cell_captures[fid].get(i).copied().unwrap_or(false);
            let form = match (cell, &unboxed[i]) {
                (true, Some(v)) => CapForm::FinalCell(self.shape_of(v, heap, &mut budget, &mut Vec::new(), &mut taker)),
                (true, None) => CapForm::PASSED,
                (false, _) if reaches_made(c) => CapForm::PASSED,
                // (A capture that is no cell and no primitive is passed in
                // any case; what is known of a function needs room.)
                (false, _) => CapForm::Value(self.shape_of(c, heap, &mut budget, &mut Vec::new(), &mut taker)),
            };
            forms.push(form);
        }
        if with_self {
            forms.push(CapForm::Value(self.shape_of(&Abs::Ref(addr), heap, &mut budget, &mut Vec::new(), &mut taker)));
        }
        forms
    }

    /// The value of the final cell `c` is, if it is one.
    fn final_cell_value(heap: &Heap, c: &Abs) -> Option<Abs> {
        let Abs::Ref(a) = c else { return None };
        let Some(HeapObj::Object { props, class: ObjClass::FinalCell { .. }, .. }) = heap.get(a) else { return None };
        match props.first().map(|p| &p.val) {
            Some(PVal::Data(v)) => Some(v.clone()),
            _ => None,
        }
    }

    /// What a residual function's body may know of `v` (see `Shape`), each
    /// value it is then passed besides counted against `budget`. `path`: the
    /// functions whose captures lead here (a function among them is a
    /// runtime value here). `taker`: what it is given so far (`v` among it).
    fn shape_of(&self, v: &Abs, heap: &Heap, budget: &mut usize, path: &mut Vec<usize>, taker: &mut Taker) -> Shape {
        match v {
            Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef | Abs::Null => Shape::Static(v.clone()),
            Abs::Ref(a) if Js::handle_parts(heap, *a).is_some() => {
                let (kind, statics) = Js::handle_parts(heap, *a).expect("a handle");
                let mut parts = Vec::new();
                if let Some(HeapObj::Builtin { data, .. }) = heap.get(a) {
                    for &j in react::handle_value_parts(&kind) {
                        let part = data[j].clone();
                        let sh = if let Some(al) = taker.alias(&part) {
                            al
                        } else if *budget == 0 {
                            break;
                        } else {
                            *budget -= 1;
                            taker.take(&part, heap);
                            self.shape_of(&part, heap, budget, path, taker)
                        };
                        parts.push((j, sh));
                    }
                }
                Shape::Handle(kind, statics, parts)
            }
            Abs::Ref(a) if !path.contains(a) => {
                let Some(HeapObj::Closure { fid, captured, .. }) = heap.get(a) else { return Shape::Runtime };
                let object = self.fn_object(*a, heap);
                let (fid, captured) = (*fid, captured.clone());
                // (What each capture passes: its final cell's value, or as
                // it is.)
                let given: Vec<(bool, Abs)> = captured
                    .iter()
                    .enumerate()
                    .map(|(j, c)| {
                        let cell = self.fn_cell_captures[fid].get(j).copied().unwrap_or(false);
                        match (cell, Js::final_cell_value(heap, c)) {
                            (true, Some(w)) => (true, w),
                            _ => (false, c.clone()),
                        }
                    })
                    .collect();
                // (Its captures' values are passed, but those given already:
                // room for them.)
                let prim = |c: &Abs| matches!(c, Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef | Abs::Null);
                let need = given.iter().filter(|(_, c)| !prim(c) && taker.alias(c).is_none()).count();
                if *budget < need {
                    return Shape::Runtime;
                }
                *budget -= need;
                path.push(*a);
                let mut caps = Vec::with_capacity(given.len());
                for (cell, c) in &given {
                    let sh = if prim(c) {
                        Shape::Static(c.clone())
                    } else if let Some(al) = taker.alias(c) {
                        // (Given already: by an earlier capture of this
                        // function's, the room reserved is not needed.)
                        al
                    } else {
                        taker.take(c, heap);
                        self.shape_of(c, heap, budget, path, taker)
                    };
                    caps.push(if *cell { CapForm::FinalCell(sh) } else { CapForm::Value(sh) });
                }
                // (Room reserved for a capture given meanwhile, as another's
                // capture, is left.)
                let used = caps.iter().filter(|f| !matches!(f, CapForm::Value(Shape::Static(_) | Shape::Alias { .. }) | CapForm::FinalCell(Shape::Static(_) | Shape::Alias { .. }))).count();
                *budget += need.saturating_sub(used);
                // (A class's methods, as its definition gave its prototype.)
                let mut methods = Vec::new();
                if let Some(HeapObj::Closure { props, .. }) = heap.get(a) {
                    let proto = props.iter().find(|p| p.key == "prototype").and_then(|p| match &p.val {
                        PVal::Data(Abs::Ref(r)) => Some(*r),
                        _ => None,
                    });
                    // (An ES5 class's: what its `prototype` holds.)
                    let names: Vec<String> = match self.es5_methods(*a, heap) {
                        Some(ms) => ms.into_iter().map(|(n, _)| n).collect(),
                        None => self.proto_methods[fid].iter().map(|(n, _)| n.clone()).collect(),
                    };
                    for name in &names {
                        let m = proto.and_then(|r| heap.get(&r)).and_then(|o| o.own(name)).and_then(|p| match &p.val {
                            PVal::Data(v @ Abs::Ref(_)) => Some(v.clone()),
                            _ => None,
                        });
                        if let Some(m) = m {
                            if let Some(al) = taker.alias(&m) {
                                methods.push((name.clone(), al));
                                continue;
                            }
                            if *budget == 0 {
                                break;
                            }
                            *budget -= 1;
                            taker.take(&m, heap);
                            methods.push((name.clone(), self.shape_of(&m, heap, budget, path, taker)));
                        }
                    }
                }
                // (Its static methods a host model reads.)
                let mut statics = Vec::new();
                if let Some(HeapObj::Closure { props, .. }) = heap.get(a) {
                    for name in self.carried_statics(fid) {
                        let m = props.iter().find(|p| p.key == *name).and_then(|p| match &p.val {
                            PVal::Data(v @ Abs::Ref(r)) if matches!(heap.get(r), Some(HeapObj::Closure { .. })) => Some(v.clone()),
                            _ => None,
                        });
                        if let Some(m) = m {
                            if let Some(al) = taker.alias(&m) {
                                statics.push((name.to_string(), al));
                                continue;
                            }
                            if *budget == 0 {
                                break;
                            }
                            *budget -= 1;
                            taker.take(&m, heap);
                            statics.push((name.to_string(), self.shape_of(&m, heap, budget, path, taker)));
                        }
                    }
                }
                path.pop();
                Shape::Fn { fid, caps, object, methods, statics }
            }
            _ => Shape::Runtime,
        }
    }

    /// When the function at `addr` is an ES5 class (see
    /// `facts::FnObject::es5_class`): the methods its `prototype` holds
    /// (its own data properties holding functions, but `constructor`), by
    /// name. Its [[Prototype]] is a runtime value (its parent), its body
    /// passes `this` and its arguments to its capture holding that value, and
    /// its `prototype` (an own data property) inherits from that parent's
    /// `prototype` as read (a variable declared so).
    fn es5_methods(&self, addr: usize, heap: &Heap) -> Option<Vec<(String, Abs)>> {
        let HeapObj::Closure { fid, captured, props, proto: Abs::Dyn(RExpr::Var(parent)), known: true, ident: None, .. } = heap.get(&addr)? else { return None };
        let i = self.fn_this_forward[*fid]?;
        let forwarded = Js::final_cell_value(heap, &captured[i]).unwrap_or_else(|| captured[i].clone());
        if forwarded != Abs::Dyn(RExpr::Var(*parent)) {
            return None;
        }
        let PVal::Data(Abs::Ref(p)) = &props.iter().find(|pr| pr.key == "prototype")?.val else { return None };
        let HeapObj::Object { props: pprops, proto: Abs::Dyn(RExpr::Var(pp)), class: ObjClass::Ordinary } = heap.get(p)? else { return None };
        let inherits = matches!(self.declared_types.borrow().get(pp), Some((RExpr::Get(b, k), _)) if k == "prototype" && **b == RExpr::Var(*parent));
        if !inherits {
            return None;
        }
        Some(
            pprops
                .iter()
                .filter(|pr| pr.key != "constructor")
                .filter_map(|pr| match &pr.val {
                    PVal::Data(v @ Abs::Ref(m)) if matches!(heap.get(m), Some(HeapObj::Closure { .. })) => Some((pr.key.clone(), v.clone())),
                    _ => None,
                })
                .collect(),
        )
    }

    /// Whether the closure at `addr` is a class whose `prototype` holds its
    /// `constructor` and the methods its definition gave it (as data
    /// properties holding functions), nothing else, and inherits from its
    /// parent's `prototype` as read (see `facts::FnObject::class_proto`).
    fn class_proto_as_made(&self, addr: usize, heap: &Heap) -> bool {
        let Some(HeapObj::Closure { fid, props, proto: Abs::Dyn(parent), .. }) = heap.get(&addr) else { return false };
        if !matches!(self.fn_kinds[*fid], FnKind::ClassCtor { derived: true }) {
            return false;
        }
        let Some(PVal::Data(Abs::Ref(p))) = props.iter().find(|p| p.key == "prototype").map(|p| &p.val) else { return false };
        let Some(HeapObj::Object { props: pp, proto: Abs::Dyn(pe), class: ObjClass::Ordinary }) = heap.get(p) else { return false };
        let inherits = match pe {
            RExpr::Get(b, k) => k == "prototype" && **b == *parent,
            RExpr::Var(t) => matches!(self.declared_types.borrow().get(t), Some((RExpr::Get(b, k), _)) if k == "prototype" && **b == *parent),
            _ => false,
        };
        let methods = &self.proto_methods[*fid];
        inherits
            && pp.len() == 1 + methods.len()
            && pp.first().is_some_and(|c| c.key == "constructor" && c.val == PVal::Data(Abs::Ref(addr)))
            && pp[1..].iter().all(|q| methods.iter().any(|(n, _)| *n == q.key) && matches!(&q.val, PVal::Data(Abs::Ref(m)) if matches!(heap.get(m), Some(HeapObj::Closure { .. }))))
    }

    /// What the function object at `addr` holds (see `facts::FnObject`).
    fn fn_object(&self, addr: usize, heap: &Heap) -> crate::facts::FnObject {
        use crate::facts::{FnObject, FnObjectValue};
        let Some(HeapObj::Closure { props, ident: None, known: true, .. }) = heap.get(&addr) else {
            return FnObject { proto_as_made: false, props: vec![("?".into(), None)], parent: None, es5_class: false, class_proto: false };
        };
        let own = self.own_prototype(addr, heap, WRITABLE);
        let proto_as_made = own.is_some_and(|o| matches!(heap.get(&o), Some(HeapObj::Object { props, .. }) if props.len() == 1))
            || (own.is_none() && !props.iter().any(|p| p.key == "prototype"));
        let prim = |v: &Abs| matches!(v, Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Null | Abs::Undef).then(|| v.to_rexpr());
        let out = props
            .iter()
            .filter(|p| p.key != "prototype")
            .map(|p| {
                let v = match &p.val {
                    PVal::Data(v) => prim(v).map(FnObjectValue::Prim).or_else(|| match v {
                        Abs::Ref(r) => match heap.get(r) {
                            Some(HeapObj::Object { props: rp, proto, class: ObjClass::Ordinary }) if *proto == INTRINSIC_PROTO => rp
                                .iter()
                                .map(|q| match &q.val {
                                    PVal::Data(x) if q.attrs & ENUMERABLE != 0 => prim(x).map(|e| (q.key.clone(), e)),
                                    _ => None,
                                })
                                .collect::<Option<Vec<_>>>()
                                .map(FnObjectValue::Record),
                            _ => None,
                        },
                        _ => None,
                    }),
                    PVal::Accessor { .. } => None,
                };
                (p.key.clone(), v)
            })
            .collect();
        let parent = match heap.get(&addr) {
            Some(HeapObj::Closure { proto: Abs::Dyn(e), .. }) => Some(e.clone()),
            _ => None,
        };
        let es5_class = self.es5_methods(addr, heap).is_some();
        let class_proto = self.class_proto_as_made(addr, heap);
        FnObject { proto_as_made, props: out, parent, es5_class, class_proto }
    }

    /// The values a closure passes its residual function after its own
    /// captures (see `Shape::Fn`), in order: where each lies.
    fn import_paths(forms: &[CapForm]) -> Vec<ImportPath> {
        fn walk(shape: &Shape, at: &ImportPath, out: &mut Vec<ImportPath>) {
            if let Shape::Handle(_, _, parts) = shape {
                for (j, sh) in parts {
                    let mut p = at.clone();
                    p.steps.push(PathStep::Part(*j));
                    if !matches!(sh, Shape::Static(_) | Shape::Alias { .. }) {
                        out.push(p.clone());
                    }
                    walk(sh, &p, out);
                }
                return;
            }
            let Shape::Fn { caps, methods, statics, .. } = shape else { return };
            for (j, f) in caps.iter().enumerate() {
                let (sh, cell) = match f {
                    CapForm::Value(sh) => (sh, false),
                    CapForm::FinalCell(sh) => (sh, true),
                };
                let mut p = at.clone();
                p.steps.push(PathStep::Cap(j, cell));
                if !matches!(sh, Shape::Static(_) | Shape::Alias { .. }) {
                    out.push(p.clone());
                }
                walk(sh, &p, out);
            }
            for (name, sh) in methods {
                let mut p = at.clone();
                p.steps.push(PathStep::Method(name.clone()));
                if !matches!(sh, Shape::Alias { .. }) {
                    out.push(p.clone());
                }
                walk(sh, &p, out);
            }
            for (name, sh) in statics {
                let mut p = at.clone();
                p.steps.push(PathStep::Static(name.clone()));
                if !matches!(sh, Shape::Alias { .. }) {
                    out.push(p.clone());
                }
                walk(sh, &p, out);
            }
        }
        let mut out = Vec::new();
        for (i, f) in forms.iter().enumerate() {
            let (sh, cell) = match f {
                CapForm::Value(sh) => (sh, false),
                CapForm::FinalCell(sh) => (sh, true),
            };
            walk(sh, &ImportPath { top: i, top_cell: cell, steps: Vec::new() }, &mut out);
        }
        out
    }

    /// The residual function of a closure value: for one made once whose
    /// captures include static primitives (a captured binding never
    /// reassigned: its copy is the value for good), final cells or functions
    /// whose code is known, one specialized with them (`forms`: its branches
    /// on them fold, its calls of them run their code); otherwise
    /// `residual_fn_for`.
    fn residual_fn_for_closure(&self, fid: usize, forms: &[CapForm]) -> usize {
        if forms.iter().all(|f| *f == CapForm::PASSED) || env_flag!("PE_NO_CAPTURE_VARIANTS") {
            return self.residual_fn_for(fid);
        }
        let key = (fid, forms.to_vec());
        if let Some(&r) = self.fn_variant_memo.borrow().get(&key) {
            return r;
        }
        // (One copy of a function's code: a variant only when no other form
        // of it exists, so that instances with other values share one.)
        if self.fn_memo.borrow().contains_key(&fid) || self.fn_variant_memo.borrow().keys().any(|(f, _)| *f == fid) {
            return self.residual_fn_for(fid);
        }
        let rfid = self.residual_fns.borrow().len();
        self.fn_variant_memo.borrow_mut().insert(key, rfid);
        self.make_residual_fn(fid, rfid, forms)
    }

    /// What a closure with `captured` passes residual function `rfid` made
    /// with `forms`: each capture (the value of the final cell it is, when
    /// passed so), then the values `import_paths` locates.
    fn passed_values(&self, captured: &[Abs], me: Option<&Abs>, forms: &[CapForm], heap: &Heap) -> Vec<Abs> {
        let cell_value = |c: &Abs| Js::final_cell_value(heap, c).unwrap_or_else(|| unreachable!("a capture passed as its cell's value is a final cell: {c:?}"));
        let mut out: Vec<Abs> = captured
            .iter()
            .zip(forms)
            .map(|(c, f)| match f {
                CapForm::FinalCell(_) => cell_value(c),
                CapForm::Value(_) => c.clone(),
            })
            .collect();
        for p in Js::import_paths(forms) {
            // (What is known of the closure itself, after its captures: see
            // `cap_forms_with`.)
            let top = if p.top == captured.len() { me.expect("a form of the closure itself, with the closure").clone() } else { captured[p.top].clone() };
            let mut v = if p.top_cell { cell_value(&top) } else { top };
            for step in &p.steps {
                let Abs::Ref(a) = &v else { unreachable!("a function a shape knows is a heap closure: {v:?}") };
                // (A handle's part.)
                if let PathStep::Part(j) = step {
                    let Some(HeapObj::Builtin { data, .. }) = heap.get(a) else { unreachable!("a handle a shape knows is a heap value") };
                    v = data[*j].clone();
                    continue;
                }
                let Some(HeapObj::Closure { captured, props, .. }) = heap.get(a) else { unreachable!("a function a shape knows is a heap closure") };
                v = match step {
                    PathStep::Cap(j, true) => cell_value(&captured[*j]),
                    PathStep::Cap(j, false) => captured[*j].clone(),
                    PathStep::Method(name) => {
                        let proto = props.iter().find(|p| p.key == "prototype").and_then(|p| match &p.val {
                            PVal::Data(Abs::Ref(r)) => Some(*r),
                            _ => None,
                        });
                        match proto.and_then(|r| heap.get(&r)).and_then(|o| o.own(name)).map(|p| p.val.clone()) {
                            Some(PVal::Data(m)) => m,
                            _ => unreachable!("a class's method a shape knows is on its prototype"),
                        }
                    }
                    PathStep::Static(name) => match props.iter().find(|p| p.key == *name).map(|p| p.val.clone()) {
                        Some(PVal::Data(m)) => m,
                        _ => unreachable!("a static method a shape knows is its function's own"),
                    },
                    PathStep::Part(_) => unreachable!("a handle's part, above"),
                };
            }
            out.push(v);
        }
        out
    }

    /// What a closure with `captured` passes residual function `rfid`: its
    /// captures as they are when `rfid` is the function's generic one, else
    /// as `forms` (which `rfid` was made with) says (`passed_values`).
    fn passed_for(&self, rfid: usize, captured: &[Abs], me: Option<&Abs>, forms: &[CapForm], heap: &Heap) -> Vec<Abs> {
        let (unboxed, imports) = {
            let rfs = self.residual_fns.borrow();
            (rfs[rfid].unboxed.iter().any(|u| *u), rfs[rfid].imports)
        };
        if !unboxed && imports == 0 {
            return captured.to_vec();
        }
        self.passed_values(captured, me, forms, heap)
    }

    /// Make residual function `rfid` for source `fid`, the captures as
    /// `forms` says (the rest, and the parameters, bound to the function's
    /// parameter variables).
    fn make_residual_fn(&self, fid: usize, rfid: usize, forms: &[CapForm]) -> usize {
        let ncap = self.ncaptured[fid];
        let nparams = self.nparams[fid];
        let ntake = ncap + Js::import_paths(forms).len();
        self.push_residual_fn(fid, Some(fid), rfid, forms, ntake, nparams);
        let (facts, caps) = self.taken_values(rfid, forms, ncap);
        let mut start = self.body_start(fid, rfid, facts, nparams);
        for (i, c) in caps.into_iter().enumerate() {
            let v = self.taken_abs(&mut start, c);
            // (A capture that is a variable's cell: see
            // `FuncDef::cell_captures`.)
            if matches!(forms.get(i), None | Some(CapForm::Value(Shape::Runtime))) && self.fn_cell_captures[fid].get(i).copied().unwrap_or(false) {
                self.cell_vars.borrow_mut().insert(self.residual_cap_var(rfid, i));
            }
            start.frames[0].locals[i] = v;
        }
        for j in 0..nparams {
            start.frames[0].locals[ncap + j] = Abs::Dyn(RExpr::Var(self.residual_param_var(rfid, j)));
        }
        let body = self.specialize_body(rfid, start, self.fn_strict[fid]);
        self.drop_unread_captures(fid, rfid, ntake, nparams, &body);
        self.residual_fns.borrow_mut()[rfid].body = body;
        rfid
    }

    /// Reserve residual function `rfid`: `fid`'s name, length, kind and
    /// strictness, its body made of `source`'s code (`None`: no one source
    /// function's), taking `ntake` captured values (`forms`) and `nparams`
    /// parameters. (Reserved first, so a (mutually) recursive closure can
    /// reference it.)
    fn push_residual_fn(&self, fid: usize, source: Option<usize>, rfid: usize, forms: &[CapForm], ntake: usize, nparams: usize) {
        let ncap = self.ncaptured[fid];
        assert!(ntake <= MAX_TAKEN, "a residual function taking more than {MAX_TAKEN} values ({ntake})");
        let mut param_vars: Vec<usize> = (0..ntake).map(|i| self.residual_cap_var(rfid, i)).collect();
        param_vars.extend((0..nparams).map(|j| self.residual_param_var(rfid, j)));
        self.residual_fns.borrow_mut().push(ResidualFn {
            fid: source,
            ncaptured: ntake,
            nparams,
            param_vars,
            body: Program { blocks: Vec::new(), entry: BlockId(0) },
            cap_keep: None,
            unboxed: forms.iter().take(ncap).map(|f| matches!(f, CapForm::FinalCell(_))).collect(),
            imports: ntake - ncap,
            hoisted: 0,
            js_name: self.names[fid].clone(),
            js_length: self.lengths[fid],
            kind: self.fn_kinds[fid],
            used_as_value: false,
            generator: self.fn_kinds[fid] == FnKind::Generator,
            is_async: self.is_async[fid],
            strict: self.fn_strict[fid],
            args_var: source.and_then(|f| self.args_var(f, rfid)),
            fresh_values: false,
            as_class: false,
            as_function: false,
        });
    }

    /// What residual function `rfid`'s body knows of the values a closure
    /// passes it as `forms` says (see `Shape`): facts of the variables the
    /// functions among them arrive in, and the first `ncap` (the closure's
    /// own captures) as `Taken` values.
    fn taken_values(&self, rfid: usize, forms: &[CapForm], ncap: usize) -> (crate::facts::Facts, Vec<Taken>) {
        let imports = Js::import_paths(forms);
        let import_var: HashMap<ImportPath, usize> =
            imports.iter().enumerate().map(|(k, p)| (p.clone(), self.residual_cap_var(rfid, ncap + k))).collect();
        let mut facts = crate::facts::Facts::new();
        let mut caps = Vec::with_capacity(ncap);
        for i in 0..ncap {
            let var = self.residual_cap_var(rfid, i);
            let form = forms.get(i).cloned().unwrap_or(CapForm::PASSED);
            let (sh, cell) = match &form {
                CapForm::Value(sh) => (sh, false),
                CapForm::FinalCell(sh) => (sh, true),
            };
            let at = ImportPath { top: i, top_cell: cell, steps: Vec::new() };
            self.known_fn_facts(sh, &at, &import_var, &mut facts, var, rfid);
            caps.push(Taken { cell, value: self.known_val(sh, var, &at, &import_var, rfid) });
        }
        (facts, caps)
    }

    /// What the body knows of a value of shape `sh` arriving in `var`.
    /// (`at`: where it lies; a handle's value parts are the variables
    /// they arrive in, see `Shape::Handle`.)
    fn known_val(&self, sh: &Shape, var: usize, at: &ImportPath, import_var: &HashMap<ImportPath, usize>, rfid: usize) -> crate::facts::KnownVal {
        match sh {
            Shape::Static(v) => crate::facts::KnownVal::Expr(v.to_rexpr()),
            Shape::Handle(kind, statics, parts) => {
                let mut statics = statics.clone();
                for (j, psh) in parts {
                    let mut p = at.clone();
                    p.steps.push(PathStep::Part(*j));
                    statics[*j] = match psh {
                        Shape::Static(v) => v.to_rexpr(),
                        Shape::Alias { index, .. } => RExpr::Var(self.residual_cap_var(rfid, *index)),
                        _ => RExpr::Var(import_var[&p]),
                    };
                }
                crate::facts::KnownVal::Handle(kind.clone(), statics, RExpr::Var(var))
            }
            Shape::Alias { handle: Some((kind, statics)), .. } => crate::facts::KnownVal::Handle(kind.clone(), statics.clone(), RExpr::Var(var)),
            Shape::Runtime | Shape::Fn { .. } | Shape::Alias { handle: None, .. } => crate::facts::KnownVal::Expr(RExpr::Var(var)),
        }
    }

    /// Facts of `var` (and the variables of what it captured, at `at`) when
    /// `shape` is a function of known code.
    fn known_fn_facts(&self, shape: &Shape, at: &ImportPath, import_var: &HashMap<ImportPath, usize>, facts: &mut crate::facts::Facts, var: usize, rfid: usize) {
        // (A handle's value parts: what is known of each.)
        if let Shape::Handle(_, _, parts) = shape {
            for (j, sh) in parts {
                let mut p = at.clone();
                p.steps.push(PathStep::Part(*j));
                let w = match sh {
                    Shape::Static(_) => continue,
                    Shape::Alias { index, .. } => self.residual_cap_var(rfid, *index),
                    _ => import_var[&p],
                };
                self.known_fn_facts(sh, &p, import_var, facts, w, rfid);
            }
            return;
        }
        let Shape::Fn { fid, caps, object, methods, statics } = shape else { return };
        let mut kcaps = Vec::with_capacity(caps.len());
        for (j, f) in caps.iter().enumerate() {
            let (sh, cell) = match f {
                CapForm::Value(sh) => (sh, false),
                CapForm::FinalCell(sh) => (sh, true),
            };
            let mut p = at.clone();
            p.steps.push(PathStep::Cap(j, cell));
            let w = match sh {
                Shape::Static(_) => 0,
                Shape::Alias { index, .. } => self.residual_cap_var(rfid, *index),
                _ => import_var[&p],
            };
            self.known_fn_facts(sh, &p, import_var, facts, w, rfid);
            kcaps.push(crate::facts::KnownCap { cell, value: self.known_val(sh, w, &p, import_var, rfid) });
        }
        let mut kmethods = Vec::with_capacity(methods.len());
        for (name, sh) in methods {
            let mut p = at.clone();
            p.steps.push(PathStep::Method(name.clone()));
            let w = match sh {
                Shape::Alias { index, .. } => self.residual_cap_var(rfid, *index),
                _ => import_var[&p],
            };
            self.known_fn_facts(sh, &p, import_var, facts, w, rfid);
            kmethods.push((name.clone(), self.known_val(sh, w, &p, import_var, rfid)));
        }
        let mut kstatics = Vec::with_capacity(statics.len());
        for (name, sh) in statics {
            let mut p = at.clone();
            p.steps.push(PathStep::Static(name.clone()));
            let w = match sh {
                Shape::Alias { index, .. } => self.residual_cap_var(rfid, *index),
                _ => import_var[&p],
            };
            self.known_fn_facts(sh, &p, import_var, facts, w, rfid);
            kstatics.push((name.clone(), self.known_val(sh, w, &p, import_var, rfid)));
        }
        let kf = crate::facts::KnownFn { fid: *fid, caps: kcaps, object: object.clone(), methods: kmethods, statics: kstatics };
        facts.insert(var, Info { types: crate::facts::T_FUNC, truthy: Some(true), callee: Some(std::rc::Rc::new(kf)), ..Info::top() });
    }

    /// A value a body knows (`Taken`) as an abstract value of `s` (a final
    /// cell or module handle made in its heap).
    fn taken_abs(&self, s: &mut State, t: Taken) -> Abs {
        let v = match t.value {
            crate::facts::KnownVal::Expr(e) => Abs::from_const_rexpr(&e).unwrap_or(Abs::Dyn(e)),
            crate::facts::KnownVal::Handle(kind, statics, e) => {
                // (A static part a constant; a value part the variable it
                // arrives in, see `Shape::Handle`.)
                let mut data: Vec<Abs> = statics.iter().map(|x| Abs::from_const_rexpr(x).unwrap_or_else(|| Abs::Dyn(x.clone()))).collect();
                data.push(Abs::Dyn(e));
                Abs::Ref(s.alloc(HeapObj::Builtin { kind, data: data.into() }))
            }
        };
        if !t.cell {
            return v;
        }
        Abs::Ref(s.alloc(HeapObj::Object {
            props: vec![Prop { key: "value".to_string(), val: PVal::Data(v), attrs: DEFAULT_ATTRS }],
            proto: Abs::Undef,
            class: ObjClass::FinalCell { made: None },
        }))
    }

    /// The state a residual function's body starts in: an activation of
    /// `fid` (its locals undefined but `arguments`), `facts` known.
    fn body_start(&self, fid: usize, rfid: usize, facts: crate::facts::Facts, nparams: usize) -> State {
        let mut locals = vec![Abs::Undef; self.nslots[fid]];
        // A residualized function runs as a real JS function, so its `arguments`
        // is the native one. (Codegen emits a function reading `arguments` so
        // that its captures are not parameters: the native object holds exactly
        // the call's arguments, and is the call's own, mapped or not.)
        if let Some(aslot) = self.arguments_slot[fid] {
            if aslot < locals.len() {
                let v = self.args_var(fid, rfid).unwrap_or(ARGUMENTS_VAR_ID);
                locals[aslot] = Abs::Dyn(RExpr::Var(v));
            }
        }
        let mut start = State {
            frames: vec![Frame {
                pc: self.entries[fid],
                func: fid,
                locals,
                ostack: Vec::new(),
                dyn_ctl: false,
                branched: false,
                yields: 0,
                // A residual function's parameters are all dynamic.
                entry_skel: vec![Skel::Dyn; nparams + self.ncaptured[fid]].into(),
                // A derived constructor has no `this` until its `super(...)`.
                this: if matches!(self.fn_kinds[fid], FnKind::ClassCtor { derived: true }) {
                    Abs::Undef
                } else {
                    Abs::Dyn(RExpr::This)
                },
                ret: RetMode::Value,
                // The runtime `new.target` meta-property.
                new_target: std::rc::Rc::new(Abs::Dyn(RExpr::Global("new.target".to_string()))),
                generator: rc_undef(),
                cleared_at: usize::MAX,
            }],
            heap: Heap::new(),
            next_addr: 0,
            pending_joins: Vec::new(),
            handlers: Vec::new(),
            fns: im::OrdMap::new(),
            globals: im::OrdMap::new(),
            escaped: im::OrdSet::new(),
            branched_since_head: false,
            facts: if self.facts_off { crate::facts::Facts::new() } else { facts },
        };
        // The body runs at runtime, at any point: what the top-level
        // functions' objects hold then is not known here.
        self.alloc_fn_objects(&mut start, false);
        start
    }

    /// Specialize residual function `rfid`'s body from `start`, `strict` its
    /// strictness.
    fn specialize_body(&self, rfid: usize, start: State, strict: bool) -> Program<Op, Cond> {
        // The body is an independent program: specialize it in a clean context.
        // `residual_fn_for` can be reached *while* the caller is mid-probe or
        // mid-residual-try (e.g. `f.call(x)` inside a `try`), and the inherited
        // `halt_at` / `probing` / `eager_stores` / residual-try state would
        // corrupt the body (it was producing an empty `__rf0`, silently dropping
        // a throwing call). Save, clear, specialize, restore.
        let saved_probing = self.probing.replace(false);
        let saved_taint = self.try_taint.get();
        let saved_eager = self.eager_stores.replace(false);
        let saved_halt = std::mem::take(&mut *self.halt_at.borrow_mut());
        let saved_try_stack = std::mem::take(&mut *self.residual_try_stack.borrow_mut());
        let saved_resid = self.in_residual_body.replace(true);
        let saved_strict = self.residual_strict.replace(strict);
        let saved_body = self.current_body.replace(Some(rfid));
        self.building_fns.borrow_mut().insert(rfid);
        let body = self.specialize_nested(start);
        self.building_fns.borrow_mut().remove(&rfid);
        self.current_body.set(saved_body);
        self.residual_strict.set(saved_strict);
        self.in_residual_body.set(saved_resid);
        self.probing.set(saved_probing);
        self.try_taint.set(saved_taint);
        self.eager_stores.set(saved_eager);
        *self.halt_at.borrow_mut() = saved_halt;
        *self.residual_try_stack.borrow_mut() = saved_try_stack;
        body
    }

    /// The values residual function `rfid`'s `body` never reads are not
    /// passed to it (unless a closure of it was made while it was being
    /// built, with them all).
    fn drop_unread_captures(&self, fid: usize, rfid: usize, ntake: usize, nparams: usize, body: &Program<Op, Cond>) {
        if ntake > 0 && self.args_var(fid, rfid).is_none() && !self.referenced_building.borrow().contains(&rfid) && !env_flag!("PE_KEEP_CAPTURES") {
            let used = crate::inline::used_vars(body);
            let keep: Vec<bool> = (0..ntake).map(|i| used.contains(&self.residual_cap_var(rfid, i))).collect();
            if keep.iter().any(|k| !k) {
                let mut rfs = self.residual_fns.borrow_mut();
                let rf = &mut rfs[rfid];
                rf.ncaptured = keep.iter().filter(|k| **k).count();
                rf.param_vars = (0..ntake)
                    .filter(|i| keep[*i])
                    .map(|i| self.residual_cap_var(rfid, i))
                    .chain((0..nparams).map(|j| self.residual_param_var(rfid, j)))
                    .collect();
                rf.cap_keep = Some(keep);
            }
        }
    }

    /// Make residual function `rfid` for a closure of `fid` (captures as
    /// `forms`) whose body is `model`'s code instead (a host model's: see
    /// `react`), with the closure's function a runtime function of known
    /// code in `me` (`facts::KnownFn`): what `model` calls it through.
    /// `param_facts`: what is known of its parameters (by index). `false`
    /// (the function unusable) when the body needs `me` itself, which no
    /// variable of the residual function holds.
    fn make_model_body_fn(&self, fid: usize, rfid: usize, forms: &[CapForm], model: usize, me: usize, param_facts: &[(usize, Info)]) -> bool {
        let ncap = self.ncaptured[fid];
        let nparams = self.nparams[model];
        let ntake = ncap + Js::import_paths(forms).len();
        self.push_residual_fn(fid, None, rfid, forms, ntake, nparams);
        // The closure's function: its code, its captures what it is given.
        let (mut facts, caps) = self.taken_values(rfid, forms, ncap);
        match forms.get(ncap) {
            // (What is known of it itself: see `cap_forms_with`.)
            Some(CapForm::Value(sh)) => {
                let import_var: HashMap<ImportPath, usize> =
                    Js::import_paths(forms).iter().enumerate().map(|(k, p)| (p.clone(), self.residual_cap_var(rfid, ncap + k))).collect();
                self.known_fn_facts(sh, &ImportPath { top: ncap, top_cell: false, steps: Vec::new() }, &import_var, &mut facts, me, rfid);
            }
            _ => {
                let kcaps: Vec<crate::facts::KnownCap> = caps.into_iter().map(|t| crate::facts::KnownCap { cell: t.cell, value: t.value }).collect();
                let kf = crate::facts::KnownFn { fid, caps: kcaps, object: crate::facts::FnObject { proto_as_made: false, props: vec![("?".into(), None)], parent: None, es5_class: false, class_proto: false }, methods: Vec::new(), statics: Vec::new() };
                facts.insert(me, Info { types: crate::facts::T_FUNC, truthy: Some(true), callee: Some(std::rc::Rc::new(kf)), ..Info::top() });
            }
        }
        // (What the model's contract says of its parameters.)
        for (j, info) in param_facts {
            facts.insert(self.residual_param_var(rfid, *j), info.clone());
        }
        let mut start = self.body_start(model, rfid, facts, nparams);
        for j in 0..nparams {
            start.frames[0].locals[self.ncaptured[model] + j] = Abs::Dyn(RExpr::Var(self.residual_param_var(rfid, j)));
        }
        let body = self.specialize_body(rfid, start, self.fn_strict[fid]);
        if crate::inline::used_vars(&body).contains(&me) {
            // (The function stays, a program nothing refers to.)
            self.residual_fns.borrow_mut()[rfid].body = body;
            return false;
        }
        self.drop_unread_captures(model, rfid, ntake, nparams, &body);
        // (The static elements it is given, after the values it takes.)
        let nh = self.react_hoists(rfid).len();
        if nh > 0 {
            let mut rfs = self.residual_fns.borrow_mut();
            let rf = &mut rfs[rfid];
            let at = rf.ncaptured;
            for k in 0..nh {
                rf.param_vars.insert(at + k, self.residual_cap_var(rfid, ntake + k));
            }
            rf.ncaptured += nh;
            rf.hoisted = nh;
        }
        self.residual_fns.borrow_mut()[rfid].body = body;
        true
    }

    /// The captures to pass to a closure of residual function `rfid` (see
    /// `ResidualFn::cap_keep`), of `captured`: whether each is passed.
    fn caps_kept(&self, rfid: usize, n: usize) -> Vec<bool> {
        if self.building_fns.borrow().contains(&rfid) {
            self.referenced_building.borrow_mut().insert(rfid);
        }
        match &self.residual_fns.borrow()[rfid].cap_keep {
            Some(keep) => keep.clone(),
            None => vec![true; n],
        }
    }

    /// A residual generator function that continues an activation of `fid`
    /// suspended at the `yield` before `pc`, with `nostack` values on its
    /// operand stack. Its parameters are the activation's locals, then those
    /// values; its body begins with a bare `yield`, whose result is what the
    /// suspended `yield` evaluates to, then runs from `pc`. Called (with the
    /// activation's `this`) and advanced once to that first `yield`, it is a
    /// generator object in the activation's state: the consumer's `next(v)`
    /// resumes it with `v`, `return`/`throw` act at that `yield`.
    fn resume_fn_for(&self, fid: usize, pc: usize, nostack: usize) -> usize {
        if let Some(&r) = self.resume_memo.borrow().get(&(fid, pc, nostack)) {
            return r;
        }
        let rfid = self.residual_fns.borrow().len();
        self.resume_memo.borrow_mut().insert((fid, pc, nostack), rfid);
        let nslots = self.nslots[fid];
        let param_vars: Vec<usize> = (0..nslots + nostack).map(|j| self.aux_var(30, rfid, j)).collect();
        let sent = self.aux_var(31, rfid, 0);
        self.residual_fns.borrow_mut().push(ResidualFn {
            fid: None,
            ncaptured: 0,
            nparams: nslots + nostack,
            param_vars: param_vars.clone(),
            body: Program { blocks: Vec::new(), entry: BlockId(0) },
            cap_keep: None,
            unboxed: Vec::new(),
            imports: 0,
            hoisted: 0,
            js_name: self.names[fid].clone(),
            js_length: 0,
            kind: FnKind::Generator,
            used_as_value: false,
            generator: true,
            is_async: false,
            strict: self.fn_strict[fid],
            args_var: None,
            fresh_values: false,
            as_class: false,
            as_function: false,
        });
        let locals: Vec<Abs> = param_vars[..nslots].iter().map(|v| Abs::Dyn(RExpr::Var(*v))).collect();
        let mut ostack: Vec<Abs> = param_vars[nslots..].iter().map(|v| Abs::Dyn(RExpr::Var(*v))).collect();
        ostack.push(Abs::Dyn(RExpr::Var(sent)));
        let mut start = State {
            frames: vec![Frame {
                pc,
                func: fid,
                locals,
                ostack,
                dyn_ctl: false,
                branched: false,
                yields: 0,
                entry_skel: vec![Skel::Dyn; nslots + nostack].into(),
                this: Abs::Dyn(RExpr::This),
                ret: RetMode::Value,
                new_target: rc_undef(),
                generator: rc_undef(),
                cleared_at: usize::MAX,
            }],
            heap: Heap::new(),
            next_addr: 0,
            pending_joins: Vec::new(),
            handlers: Vec::new(),
            fns: im::OrdMap::new(),
            globals: im::OrdMap::new(),
            escaped: im::OrdSet::new(),
            branched_since_head: false,
            facts: crate::facts::Facts::new(),
        };
        self.alloc_fn_objects(&mut start, false);
        let saved_probing = self.probing.replace(false);
        let saved_taint = self.try_taint.get();
        let saved_eager = self.eager_stores.replace(false);
        let saved_halt = std::mem::take(&mut *self.halt_at.borrow_mut());
        let saved_try_stack = std::mem::take(&mut *self.residual_try_stack.borrow_mut());
        let saved_resid = self.in_residual_body.replace(true);
        let mut body = self.specialize_nested(start);
        self.in_residual_body.set(saved_resid);
        self.probing.set(saved_probing);
        self.try_taint.set(saved_taint);
        self.eager_stores.set(saved_eager);
        *self.halt_at.borrow_mut() = saved_halt;
        *self.residual_try_stack.borrow_mut() = saved_try_stack;
        // A new entry block: the bare `yield`, then the specialized body.
        let entry = body.entry;
        body.blocks.push(crate::residual::Block {
            ops: vec![Op::Eval { dst: sent, expr: RExpr::Yield(Box::new(RExpr::Undef)) }],
            term: Terminator::Br(entry),
        });
        body.entry = BlockId(body.blocks.len() - 1);
        self.residual_fns.borrow_mut()[rfid].body = body;
        rfid
    }

    /// The well-known symbol `v` is (`Symbol.iterator` read from the
    /// unmodified `Symbol`), by name.
    fn well_known_symbol<'v>(&self, v: &'v Abs) -> Option<&'v str> {
        const WELL_KNOWN: &[&str] = &[
            "asyncIterator", "hasInstance", "isConcatSpreadable", "iterator", "match", "matchAll", "replace", "search",
            "species", "split", "toPrimitive", "toStringTag", "unscopables",
        ];
        match v {
            Abs::Dyn(RExpr::Get(b, k)) if matches!(&**b, RExpr::Global(g) if g == "Symbol") && WELL_KNOWN.contains(&k.as_str()) && self.pristine("Symbol") => {
                Some(k.as_str())
            }
            _ => None,
        }
    }

    /// A runtime value the path knows is an object (or a function).
    fn runtime_object(&self, s: &State, v: &Abs) -> bool {
        let Abs::Dyn(RExpr::Var(x)) = v else { return false };
        !self.facts_off
            && s.facts.get(x).is_some_and(|i| i.types != 0 && i.types & !(crate::facts::T_OBJ | crate::facts::T_FUNC) == 0)
    }

    /// A runtime value known to be an ordinary function as made (see
    /// `facts::Info::ordinary`): a variable it was read into, its info
    /// declared where it was read (no code changes it).
    fn ordinary_value(&self, e: &RExpr) -> bool {
        let RExpr::Var(x) = e else { return false };
        !self.facts_off && self.pristine("Function") && self.declared_types.borrow().get(x).is_some_and(|(_, i)| i.ordinary)
    }

    /// Is `v` an unmodified built-in object: a standard global function or
    /// namespace, or a standard constructor's `prototype`?
    fn builtin_object(&self, v: &Abs) -> bool {
        match v {
            Abs::Dyn(RExpr::Global(g)) => matches!(builtin_typeof(g), Some("function" | "object")) && self.pristine(g),
            Abs::Dyn(RExpr::Get(c, k)) => matches!((&**c, k.as_str()), (RExpr::Global(g), "prototype")
                if builtin_prototype_typeof(g).is_some() && self.pristine(g)),
            _ => false,
        }
    }

    /// `throws`, inside a `try` (of this frame or a caller): there a
    /// conversion of a value of unknown type also counts, so it runs inside
    /// the try and its catch sees what it throws (a Symbol operand, an
    /// object whose `valueOf` throws). (Outside a try such a throw propagates
    /// from the residual expression as it would from the original.)
    fn throws_in(&self, s: &State, e: &RExpr) -> bool {
        self.throws(e) || (!s.handlers.is_empty() && self.converts_unknown_in(s, e))
    }

    /// `may_throw`, knowing the built-ins assumed unmodified: reading a
    /// standard constructor's `prototype` (a data property of a function)
    /// cannot throw then.
    fn throws(&self, e: &RExpr) -> bool {
        // (Reading an intrinsic the environment defines.)
        if let RExpr::Global(g) = e {
            if self.intrinsics.contains(&g.as_str()) {
                return false;
            }
        }
        // (A standard built-in cannot throw on reading only while the program
        // changes nothing of it, a getter put in its place included: an
        // assumption, recorded, for every one the expression reads.)
        let mut replaced = false;
        visit_rexpr(e, &mut |x| {
            if let RExpr::Global(g) = x {
                let head: String = g.chars().take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '$').collect();
                if crate::pristine::BUILTIN_GLOBALS.contains(&head.as_str()) && !self.pristine(&head) {
                    replaced = true;
                }
            }
        });
        if replaced {
            return true;
        }
        if let RExpr::Get(c, k) = e {
            if let (RExpr::Global(g), "prototype") = (&**c, k.as_str()) {
                if builtin_prototype_typeof(g).is_some() && self.pristine(g) {
                    return false;
                }
            }
            // (A variable's cell: its `value` is a data property.)
            if let (RExpr::Var(v), "value") = (&**c, k.as_str()) {
                if self.cell_vars.borrow().contains(v) {
                    return false;
                }
            }
            // (A well-known symbol: a data property of `Symbol`.)
            if self.well_known_symbol(&Abs::Dyn(e.clone())).is_some() {
                return false;
            }
        }
        may_throw(e)
    }

    /// Can `delete obj[key]` on the modeled object at `addr` be done here: an
    /// array element (always configurable here), or an own configurable
    /// property (or none) of an ordinary object or known function?
    fn delete_is_static(&self, s: &State, addr: usize, key: &Abs) -> bool {
        match (&s.heap[&addr], key) {
            (HeapObj::Array(_), Abs::Num(n)) => n.as_index().is_some(),
            (HeapObj::Object { .. } | HeapObj::Closure { known: true, .. }, Abs::Str(k)) => delete_resolves_statically(&s.heap, addr, k),
            _ => false,
        }
    }

    /// The residual value of the closure object `o` at `addr`: its factory
    /// called with its captures; a capture-free one is the shared residual
    /// function only when it is the one object of its function made in a run
    /// (else a fresh function object, from a factory of no captures).
    fn closure_value(&self, rfid: usize, addr: usize, o: &HeapObj, caps: Vec<RExpr>) -> RExpr {
        let HeapObj::Closure { fid, once, .. } = o else { unreachable!("not a closure") };
        if !caps.is_empty() {
            return RExpr::FnRef { rfid, caps };
        }
        // (A top-level function's object, whatever its address now, is the
        // program's one function.)
        let top_level = self.creation_pc.borrow().get(&addr).is_some_and(|pc| *pc >= self.code.len());
        let shared = top_level || (*once && *self.shared_fn_objects.borrow_mut().entry(*fid).or_insert(addr) == addr);
        if shared {
            RExpr::FnRef { rfid, caps }
        } else {
            self.residual_fns.borrow_mut()[rfid].fresh_values = true;
            RExpr::NewFn { rfid }
        }
    }

    /// See `ResidualFn::args_var`.
    fn args_var(&self, fid: usize, rfid: usize) -> Option<usize> {
        if self.arguments_slot[fid].is_none() || self.ncaptured[fid] == 0 {
            return None;
        }
        assert!(self.ncaptured[fid] < 63, "a function capturing 63 or more variables is not supported");
        Some(self.residual_args_var(rfid))
    }

    /// A fresh arguments object for a call of `fid` with `args` (CreateMappedArgumentsObject /
    /// CreateUnmappedArgumentsObject): the elements, a non-enumerable `length`,
    /// and `callee` (the function, or in strict code `%ThrowTypeError%` as an
    /// accessor). Its `@@iterator` (`%Array.prototype.values%`) is implied by
    /// its class.
    fn new_arguments(&self, s: &mut State, fid: usize, args: &[Abs], callee: &Abs) -> usize {
        let strict = self.fn_strict[fid];
        let mut props: Vec<Prop> = args.iter().enumerate().map(|(i, a)| Prop::data(i.to_string(), a.clone())).collect();
        props.push(Prop {
            key: "length".into(),
            val: PVal::Data(Abs::Num(JsNum::int(args.len() as i64))),
            attrs: WRITABLE | CONFIGURABLE,
        });
        if strict {
            let t = Abs::Ref(s.alloc(HeapObj::Builtin { kind: "%ThrowTypeError%".into(), data: vec![].into() }));
            props.push(Prop { key: "callee".into(), val: PVal::Accessor { get: t.clone(), set: t }, attrs: 0 });
        } else {
            props.push(Prop { key: "callee".into(), val: PVal::Data(callee.clone()), attrs: WRITABLE | CONFIGURABLE });
        }
        let mapped = if self.mapped_arguments[fid] { args.len().min(self.nparams[fid]) } else { 0 };
        s.alloc(HeapObj::Object { props, proto: INTRINSIC_PROTO, class: ObjClass::Arguments { strict, mapped } })
    }

    /// The ops rebuilding the suspended generator activation `f` as a runtime
    /// generator object bound to `dst`: the call of its resume function, then
    /// the `next()` that advances it to the resume function's first `yield`.
    /// `mat` materializes each value the activation holds.
    fn rebuild_suspended(&self, dst: usize, f: &Frame, mat: &mut dyn FnMut(&Abs) -> RExpr) -> Vec<Op> {
        let rfid = self.resume_fn_for(f.func, f.pc, f.ostack.len());
        let mut call_args = vec![mat(&f.this)];
        call_args.extend(f.locals.iter().map(|v| mat(v)));
        call_args.extend(f.ostack.iter().map(|v| mat(v)));
        let callee = RExpr::Get(Box::new(RExpr::FnRef { rfid, caps: vec![] }), "call".into());
        vec![
            Op::Eval { dst, expr: RExpr::Call(Box::new(callee), call_args) },
            Op::Effect(RExpr::Call(Box::new(RExpr::Get(Box::new(RExpr::Var(dst)), "next".into())), vec![])),
        ]
    }

    /// The ops rebuilding a completed generator of `fid` bound to `dst`: a
    /// generator of its residual generator function, completed by `return()`
    /// before it starts, so its body never runs (no arguments needed).
    fn rebuild_completed(&self, dst: usize, fid: usize) -> Vec<Op> {
        let rfid = self.residual_fn_for(fid);
        let callee = RExpr::Get(Box::new(RExpr::FnRef { rfid, caps: vec![] }), "call".into());
        vec![
            Op::Eval { dst, expr: RExpr::Call(Box::new(callee), vec![RExpr::Undef]) },
            Op::Effect(RExpr::Call(Box::new(RExpr::Get(Box::new(RExpr::Var(dst)), "return".into())), vec![])),
        ]
    }

    /// Is `e` a call of a standard built-in with no effect at all: `Date.now()`,
    /// `Math.random()` (its generator state is unobservable), or a `Math`
    /// function of Numbers (`num`: variables certainly holding one)? Or a
    /// read with none (a typed array's geometry, an ordinary function's
    /// property)? Unread, such a call or read can go.
    fn pure_builtin_call(
        &self,
        e: &RExpr,
        num: &std::collections::HashSet<usize>,
        defs: &std::collections::HashMap<usize, RExpr>,
    ) -> bool {
        // The geometry or buffer of a typed array the residual made itself.
        if let RExpr::Get(o, k) = e {
            // (A property of an ordinary function as made, none an
            // accessor but `Function.prototype`'s `caller` and `arguments`.)
            if self.ordinary_value(o) && !matches!(k.as_str(), "caller" | "arguments") {
                return true;
            }
            // (A member of a host model's module: see `react`.)
            if self.react.is_some() && self.react_pure_read(o, defs) {
                return true;
            }
            if let RExpr::Var(v) = &**o {
                if let Some(RExpr::New(c, _)) = defs.get(v) {
                    if let RExpr::Global(g) = &**c {
                        return TYPED_ARRAYS.contains(&g.as_str())
                            && matches!(k.as_str(), "buffer" | "length" | "byteLength" | "byteOffset")
                            && self.pristine(g);
                    }
                }
            }
            return false;
        }
        let RExpr::Call(c, args) = e else { return false };
        // A declared unknown value (`__abstract(type, name)`): reading it
        // does nothing else.
        if let RExpr::Global(g) = &**c {
            return !self.intrinsics.is_empty() && TYPED_INTRINSICS.contains(&g.as_str());
        }
        let RExpr::Get(o, m) = &**c else { return false };
        let RExpr::Global(g) = &**o else { return false };
        // `Object.assign({...}, simple...)`: copies own data properties of
        // objects without getters into a fresh object (sources null or
        // undefined are skipped): nothing runs.
        if g == "Object" && m == "assign" && self.pristine("Object") {
            let literal = |x: &RExpr| matches!(x, RExpr::ObjectLit(fs) if fs.iter().all(|(_, x)| matches!(x, RExpr::Num(_) | RExpr::Str(_) | RExpr::Bool(_) | RExpr::Undef | RExpr::Null)));
            let fresh = args.first().is_some_and(literal);
            // (A source: a simple object, a literal one of primitives, or
            // nothing.)
            let simple = |x: &RExpr| match x {
                RExpr::Var(v) => self.simple_vars.borrow().contains(v),
                RExpr::Undef | RExpr::Null => true,
                x => literal(x),
            };
            return fresh && args[1..].iter().all(simple);
        }
        let pure = match (g.as_str(), m.as_str()) {
            ("Date", "now") | ("Math", "random") => args.is_empty(),
            ("Math", m) => {
                matches!(
                    m,
                    "abs" | "acos" | "acosh" | "asin" | "asinh" | "atan" | "atan2" | "atanh" | "cbrt" | "ceil" | "clz32"
                        | "cos" | "cosh" | "exp" | "expm1" | "floor" | "fround" | "hypot" | "imul" | "log" | "log10"
                        | "log1p" | "log2" | "max" | "min" | "pow" | "round" | "sign" | "sin" | "sinh" | "sqrt" | "tan"
                        | "tanh" | "trunc"
                ) && args.iter().all(|a| crate::inline::is_number(a, num))
            }
            _ => false,
        };
        pure && self.pristine(g)
    }

    /// main's single parameter is the dynamic input (residual variable 0).
    pub fn start(&self) -> State {
        let mut locals = vec![Abs::Undef; self.nslots[self.main]];
        if self.nparams[self.main] >= 1 {
            locals[self.ncaptured[self.main]] = Abs::Dyn(RExpr::Var(self.input_var()));
        }
        let mut s = State {
            frames: vec![Frame {
                pc: self.entries[self.main],
                func: self.main,
                locals,
                ostack: Vec::new(),
                dyn_ctl: false,
                branched: false,
                yields: 0,
                entry_skel: Vec::new().into(),
                this: Abs::Dyn(RExpr::This),
                ret: RetMode::Value,
                new_target: rc_undef(),
                generator: rc_undef(),
                cleared_at: usize::MAX,
            }],
            heap: Heap::new(),
            next_addr: 0,
            pending_joins: Vec::new(),
            handlers: Vec::new(),
            fns: im::OrdMap::new(),
            globals: im::OrdMap::new(),
            escaped: im::OrdSet::new(),
            branched_since_head: false,
            facts: crate::facts::Facts::new(),
        };
        self.alloc_fn_objects(&mut s, true);
        s
    }

    /// Allocate the object of every top-level function the program mentions
    /// (see `State::fns`), in fid order.
    fn alloc_fn_objects(&self, s: &mut State, known: bool) {
        for &fid in &self.pushed_fns {
            let mut obj = HeapObj::closure(fid, Vec::new());
            if let HeapObj::Closure { known: k, once, .. } = &mut obj {
                *k = known;
                *once = true;
            }
            let addr = s.alloc(obj);
            self.creation_pc.borrow_mut().insert(addr, self.code.len() + 2 * fid);
            s.fns.insert(fid, Abs::Ref(addr));
        }
    }

    /// (Sizes of the specializer's values, for `SIZE_DEBUG`.)
    pub fn print_sizes() {
        eprintln!(
            "[SIZE] Abs={} RExpr={} HeapObj={} BData={} Frame={} State={} Prop={} imVector={}",
            std::mem::size_of::<Abs>(),
            std::mem::size_of::<RExpr>(),
            std::mem::size_of::<HeapObj>(),
            std::mem::size_of::<BData>(),
            std::mem::size_of::<Frame>(),
            std::mem::size_of::<State>(),
            std::mem::size_of::<Prop>(),
            std::mem::size_of::<im::Vector<Abs>>()
        );
    }

    pub fn input_var(&self) -> usize {
        0
    }

    /// Specialize the whole program with eager-escape duplication repair.
    ///
    /// The partial-static heap model can realize ONE abstract heap object as
    /// SEVERAL distinct runtime objects: an object carried through multiple
    /// control-flow merge points is reconstructed (`materialize`) at each, so a
    /// runtime write to one copy is invisible to a read of another (this is what
    /// broke `simple.js`'s byte array — the decrypt and the decode hit different
    /// arrays). A flat "materialize once, reuse the var" memo is unsound: the one
    /// construction does not dominate the later references.
    ///
    /// The sound repair is to construct such an object exactly once, at its
    /// CREATION site — the one program point that provably dominates every use —
    /// and represent it as a runtime variable from then on (`escape`), so no
    /// merge point can reconstruct it. We discover precisely which creation sites
    /// need this by specializing and counting, per abstract object, how many
    /// distinct `materialize` constructions it received (`dup_counts`); any with
    /// >= 2 are flagged by creation pc and the program is re-specialized. Escaping
    /// at creation is always sound (it only forgoes folding), so over-flagging
    /// cannot break correctness; the loop runs to a fixpoint because escaping one
    /// object can reveal another that only duplicated behind it.
    pub fn specialize_program(&self) -> Program<Op, Cond> {
        if env_flag!("SIZE_DEBUG") {
            Js::print_sizes();
        }
        // A hard cap so a pathological non-converging program fails loudly rather
        // than looping forever; in practice one or two passes suffice.
        const MAX_PASSES: usize = 16;
        let mut last = None;
        for _ in 0..MAX_PASSES {
            self.reset_for_respecialization();
            let prog = crate::engine::specialize(self, self.start());
            // Flag the creation pc of every object realized as >= 2 runtime
            // objects this pass. `flagged.insert` returns false for an already
            // known site, so a site that keeps duplicating does not loop forever.
            let mut added = false;
            {
                let counts = self.dup_counts.borrow();
                let creation = self.creation_pc.borrow();
                let mut flagged = self.escape_at_creation.borrow_mut();
                for (addr, &cnt) in counts.iter() {
                    if cnt >= 2 {
                        if let Some(&cpc) = creation.get(addr) {
                            if flagged.insert(cpc) {
                                added = true;
                            }
                        }
                    }
                }
            }
            if env_flag!("DUP_DEBUG") {
                let counts = self.dup_counts.borrow();
                let mx = counts.values().copied().max().unwrap_or(0);
                let ndup = counts.values().filter(|&&c| c >= 2).count();
                eprintln!(
                    "[DUP] pass: max_construct={mx} duplicated_addrs={ndup} flagged_pcs={:?} added={added}",
                    self.escape_at_creation.borrow()
                );
            }
            // (The residual functions the residual has: those it reaches.
            // Others were made on a path given up, or to be measured.)
            let live = reachable_residual_fns(&prog, &self.residual_fns.borrow());
            // Built-ins assumed standard that the residual may write: treat
            // them as unknown and specialize again (see `crate::pristine`).
            {
                let w = {
                    let fns = self.residual_fns.borrow();
                    let mut progs: Vec<&Program<Op, Cond>> = vec![&prog];
                    progs.extend(fns.iter().enumerate().filter(|(r, _)| live.contains(r)).map(|(_, rf)| &rf.body));
                    crate::pristine::scan_all(&progs)
                };
                let mut assumed = self.assumed_pristine.borrow().clone();
                // (The residual cleanup deletes unread `Date.now()` and `Math`
                // calls, relying on these: see `pure_builtin_call`.)
                assumed.insert("Date".to_string());
                assumed.insert("Math".to_string());
                if env_flag!("PRISTINE_DEBUG") {
                    eprintln!("[PRISTINE] assumed={assumed:?} written={:?} wild={}", w.names, w.wild);
                }
                if w.wild && !assumed.is_empty() && !self.all_unpristine.get() {
                    self.all_unpristine.set(true);
                    added = true;
                } else {
                    let conflict: Vec<String> = assumed.intersection(&w.names).cloned().collect();
                    if !conflict.is_empty() {
                        self.unpristine.borrow_mut().extend(conflict);
                        added = true;
                    }
                }
            }
            // A component tree root's `render` found after it was made.
            if self.react_again() {
                added = true;
            }
            // A function made both as one taking final cells' values and in
            // another form: its closures pass cells, and specialize again.
            {
                let fns = self.residual_fns.borrow();
                let mut forms: HashMap<usize, (usize, bool)> = HashMap::new();
                for (_, rf) in fns.iter().enumerate().filter(|(r, _)| live.contains(r)) {
                    if let Some(f) = rf.fid {
                        let e = forms.entry(f).or_insert((0, false));
                        e.0 += 1;
                        e.1 |= rf.unboxed.iter().any(|u| *u) || rf.imports > 0;
                    }
                }
                let mut no = self.no_unbox_fids.borrow_mut();
                for (f, (n, unboxed)) in forms {
                    if n >= 2 && unboxed && no.insert(f) {
                        added = true;
                    }
                }
            }
            if !added {
                // Converged: this residual already escaped everything that
                // duplicated, so no abstract object is realized more than once,
                // and assumed no built-in it may replace.
                return prog;
            }
            last = Some(prog);
        }
        // Did not converge within the cap. The last residual is still sound; any
        // residual duplication would surface in the differential oracle/fuzzer.
        last.expect("at least one specialization pass ran")
    }

    /// Clear all per-specialization mutable state so a fresh `engine::specialize`
    /// pass starts from scratch. The `escape_at_creation` flags PERSIST (they
    /// accumulate toward the fixpoint); everything else is rebuilt each pass.
    fn reset_for_respecialization(&self) {
        self.residual_fns.borrow_mut().clear();
        self.fn_memo.borrow_mut().clear();
        self.fn_variant_memo.borrow_mut().clear();
        self.react_root_memo.borrow_mut().clear();
        if let Some(r) = &self.react {
            r.reset();
        }
        self.residual_strict.set(self.fn_strict[self.main]);
        self.simple_vars.borrow_mut().clear();
        self.resume_memo.borrow_mut().clear();
        self.assumed_pristine.borrow_mut().clear();
        self.fresh_freezes.set(0);
        self.shared_fn_objects.borrow_mut().clear();
        self.halt_at.borrow_mut().clear();
        self.residual_try_stack.borrow_mut().clear();
        self.probing.set(false);
        self.try_taint.set(false);
        self.eager_stores.set(false);
        self.spec_steps.set(0);
        self.spec_blocks.set(0);
        self.spec_weight.set(0);
        self.creation_pc.borrow_mut().clear();
        self.dup_counts.borrow_mut().clear();
        self.branched_contexts.borrow_mut().clear();
    }

    /// Fold a binary operator over abstract operands. Total: any combination it
    /// cannot fold to a static value (mixed/coerced primitive types, a dynamic
    /// operand, an unsupported operator on a known type) **residualizes** to a
    /// runtime `Bin`, so Node evaluates the real JS coercion semantics and the
    /// residual stays observationally equivalent. Heap references must be escaped
    /// to `Dyn` by the caller before reaching here (`to_rexpr` cannot serialize a
    /// live object); see `Instr::Bin`.
    fn eval_bin(op: Bop, a: &Abs, b: &Abs) -> Abs {
        use Abs::*;
        match (a, b) {
            (Num(x), Num(y)) => match num_bin(op, *x, *y) {
                NumRes::Num(n) => Num(n),
                NumRes::Bool(b) => Bool(b),
            },
            (Str(x), Str(y)) if matches!(op, Bop::Lt | Bop::Le | Bop::Gt | Bop::Ge) => {
                Bool(str_rel(op, x, y))
            }
            (Str(x), Str(y)) if op == Bop::Add => Str(format!("{x}{y}")),
            (Str(x), Str(y)) if op == Bop::Eq => Bool(x == y),
            (Str(x), Str(y)) if op == Bop::Ne => Bool(x != y),
            (Bool(x), Bool(y)) if op == Bop::Eq => Bool(x == y),
            (Bool(x), Bool(y)) if op == Bop::Ne => Bool(x != y),
            // Any dynamic operand: residualize. (Static prims convert to literals.)
            _ if a.is_dynamic() || b.is_dynamic() => {
                Dyn(RExpr::Bin(op, Box::new(a.to_rexpr()), Box::new(b.to_rexpr())))
            }
            // Bitwise/shift over mixed static primitive types: JS `ToInt32`-coerces
            // both operands (e.g. the `x | 0` idiom, where a non-numeric string
            // coerces to 0). This is common in interpreter dispatch and keeps the
            // result static.
            _ if is_bitwise(op) => match (to_int32(a), to_int32(b)) {
                (Some(x), Some(y)) => Num(JsNum::int(int32_bitwise(op, x, y))),
                // a non-coercible operand (a `Dyn` is already handled above):
                // fall through to residualize.
                _ => Dyn(RExpr::Bin(op, Box::new(a.to_rexpr()), Box::new(b.to_rexpr()))),
            },
            // Strict equality involving statically-known null/undefined/other
            // primitives: decide by type+value identity.
            (_, _) if matches!(op, Bop::Eq | Bop::Ne) => {
                let eq = static_strict_eq(a, b);
                Bool(if op == Bop::Eq { eq } else { !eq })
            }
            // Any other mixed-primitive combination (e.g. `1 - "y"` → NaN,
            // `1 + null` → 1, `"a" < "b"`, `undefined + 1` → NaN): JS resolves it
            // by coercion. We do not model every coercion statically (the number
            // model is integer-only), so residualize and let the runtime decide.
            // Always sound; a fold for the common cases can come later.
            _ => Dyn(RExpr::Bin(op, Box::new(a.to_rexpr()), Box::new(b.to_rexpr()))),
        }
    }
}

/// The result of a modeled binary operator on two numbers.
enum NumRes {
    Num(JsNum),
    Bool(bool),
}

/// A modeled binary operator on two JS numbers, with JS semantics: IEEE
/// arithmetic, comparisons false on NaN, and 32-bit integer bitwise/shift
/// operators over `ToInt32`/`ToUint32` (shift count masked to 5 bits).
fn num_bin(op: Bop, x: JsNum, y: JsNum) -> NumRes {
    let (a, b) = (x.f(), y.f());
    match op {
        Bop::Add => NumRes::Num(JsNum(a + b)),
        Bop::Sub => NumRes::Num(JsNum(a - b)),
        Bop::Mul => NumRes::Num(JsNum(a * b)),
        Bop::Lt => NumRes::Bool(a < b),
        Bop::Le => NumRes::Bool(a <= b),
        Bop::Gt => NumRes::Bool(a > b),
        Bop::Ge => NumRes::Bool(a >= b),
        Bop::Eq => NumRes::Bool(a == b),
        Bop::Ne => NumRes::Bool(a != b),
        Bop::UShr => NumRes::Num(JsNum((x.to_uint32() >> (y.to_uint32() & 31)) as f64)),
        _ => NumRes::Num(JsNum::int(int32_bitwise(op, x.to_int32(), y.to_int32()))),
    }
}

/// `<`/`<=`/`>`/`>=` on two strings: JS compares UTF-16 code unit sequences.
fn str_rel(op: Bop, x: &str, y: &str) -> bool {
    let o = x.encode_utf16().cmp(y.encode_utf16());
    match op {
        Bop::Lt => o.is_lt(),
        Bop::Le => o.is_le(),
        Bop::Gt => o.is_gt(),
        Bop::Ge => o.is_ge(),
        _ => unreachable!("not a relational operator: {op:?}"),
    }
}

/// JS strict equality (`===`) over statically-known values: equal iff same type
/// and same value (object identity for heap refs).
fn static_strict_eq(a: &Abs, b: &Abs) -> bool {
    match (a, b) {
        (Abs::Null, Abs::Null) | (Abs::Undef, Abs::Undef) => true,
        (Abs::Num(x), Abs::Num(y)) => x.js_eq(*y),
        (Abs::Str(x), Abs::Str(y)) => x == y,
        (Abs::Bool(x), Abs::Bool(y)) => x == y,
        (Abs::Ref(x), Abs::Ref(y)) => x == y,
        _ => false,
    }
}

/// An atom needs no freezing: a residual variable or literal denotes a stable
/// value at a program point (a write elsewhere cannot change it).
fn rexpr_is_atom(e: &RExpr) -> bool {
    matches!(
        e,
        RExpr::Var(_)
            | RExpr::Num(_)
            | RExpr::BigInt(_)
            | RExpr::Str(_)
            | RExpr::Bool(_)
            | RExpr::Undef
            | RExpr::Null
            | RExpr::This
    )
}

/// Does `e` read array `arr` in a way a write/push to it could change: an
/// element (`arr[_]`) or its `.length`?
/// Could `e` read what an index write to an array changes? Any element or
/// `length` read: another expression may name the same array (an alias), so
/// the base is not compared.
fn reads_array(e: &RExpr, _arr: &RExpr) -> bool {
    match e {
        RExpr::Index(..) => true,
        RExpr::Get(_, k) => k == "length" || JsNum::parse(k).as_index().is_some_and(|i| JsNum::int(i as i64).to_js_string() == *k),
        _ => false,
    }
}

/// Could `e` read what a write of property `key` changes? A read of that key
/// on any base (another expression may name the same object), or a computed
/// read whose key could be it.
fn reads_prop(e: &RExpr, key: &str) -> bool {
    match e {
        RExpr::Get(_, k) => k == key,
        RExpr::Index(_, i) => match &**i {
            RExpr::Str(k) => k == key,
            RExpr::Num(n) => n.to_js_string() == key,
            _ => true,
        },
        _ => false,
    }
}

/// Does `e` contain a subexpression satisfying `pred` (e.g. a read of a location
/// that is about to be written)?
fn rexpr_contains(e: &RExpr, pred: &dyn Fn(&RExpr) -> bool) -> bool {
    if pred(e) {
        return true;
    }
    match e {
        RExpr::Bin(_, a, b) => rexpr_contains(a, pred) || rexpr_contains(b, pred),
        RExpr::Index(a, b) => rexpr_contains(a, pred) || rexpr_contains(b, pred),
        RExpr::Get(o, _) => rexpr_contains(o, pred),
        RExpr::Opaque(_, args) => args.iter().any(|a| rexpr_contains(a, pred)),
        RExpr::Call(callee, args) | RExpr::New(callee, args) => {
            rexpr_contains(callee, pred) || args.iter().any(|a| rexpr_contains(a, pred))
        }
        RExpr::FnRef { caps, .. } => caps.iter().any(|c| rexpr_contains(c, pred)),
        RExpr::BoundMethod { func, recv } => rexpr_contains(func, pred) || rexpr_contains(recv, pred),
        RExpr::Yield(e) | RExpr::Await(e) | RExpr::Delete(e) => rexpr_contains(e, pred),
        RExpr::ArrayLit(xs) => xs.iter().any(|x| rexpr_contains(x, pred)),
        RExpr::ObjectLit(fs) => fs.iter().any(|(_, x)| rexpr_contains(x, pred)),
        _ => false,
    }
}

/// Names inherited from `Object.prototype` that resolve to functions on any
/// plain object. Reading one off a static object (when it is not shadowed by an
/// own field) must residualize, since the abstract object models only own data
/// fields. Also includes `__proto__` (an accessor) and `constructor`.
/// JS `ToNumber` applied to a string, restricted to integers this model can
/// hold. JS trims whitespace, treats the empty/blank string as `0`, and parses a
/// numeric literal (else `NaN`). We fold only the integer cases (decimal); a
/// blank string is `0`, a fractional / non-numeric string yields `None` (it
/// would be `NaN` or a float, which stays residualized).
/// The ASCII members of JS's `trim` whitespace set (note `\v` = U+000B, which
/// Rust's `char::is_ascii_whitespace` omits but JS trims).
/// A string's JS `length`: its UTF-16 code unit count.
fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// The UTF-16 code unit at index `n` of `s`, as a one-character string:
/// `Some(None)` past the end, `None` when the unit is half of a surrogate pair
/// (a lone surrogate has no Rust `String` form, so the caller residualizes).
fn utf16_unit_at(s: &str, n: usize) -> Option<Option<String>> {
    let mut i = 0;
    for c in s.chars() {
        let w = c.len_utf16();
        if n < i + w {
            return if w == 1 { Some(Some(c.to_string())) } else { None };
        }
        i += w;
    }
    Some(None)
}

/// JS `Math.round`: round half up (toward +Infinity), keeping `-0` for
/// inputs in `[-0.5, -0]`.
fn js_round(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    if x < 0.0 && x >= -0.5 {
        return -0.0;
    }
    let f = x.floor();
    // `x - f` is exact (f and x are within 1 of each other).
    if x - f >= 0.5 { f + 1.0 } else { f }
}


/// JS `ToIntegerOrInfinity` on a number: NaN is 0, others truncate.
fn to_integer_or_inf(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.trunc() + 0.0 }
}

/// The pass-through operator for a template literal substitution's
/// `ToString` (renders as `` `${x}` ``).
pub const TEMPLATE_TO_STRING: &str = "`${}`";

/// What a property lookup along the prototype chain found.
#[derive(Debug)]
enum Found {
    /// A data property's value.
    Data(Abs),
    /// An accessor property: its getter and setter (`Undef` if absent).
    Accessor { get: Abs, set: Abs },
    /// No such property anywhere on the chain: the read is `undefined`.
    Missing,
    /// The property lives on an intrinsic this model does not represent (an
    /// `Object.prototype` / `Function.prototype` / `Array.prototype` member,
    /// a function's `name`/`length`): the read must happen at runtime.
    Unknown,
}

/// `[[Get]]`'s lookup of `k` starting at heap object `addr`: own property,
/// then up the prototype chain.
fn lookup_prop(heap: &Heap, addr: usize, k: &str) -> Found {
    let mut cur = addr;
    for _ in 0..10_000 {
        let o = &heap[&cur];
        if matches!(o, HeapObj::Closure { known: false, .. }) {
            return Found::Unknown;
        }
        if let Some(p) = o.own(k) {
            return match &p.val {
                PVal::Data(v) => Found::Data(v.clone()),
                PVal::Accessor { get, set } => Found::Accessor { get: get.clone(), set: set.clone() },
            };
        }
        let proto = match o {
            HeapObj::Object { proto, .. } => match proto {
                Abs::Undef => {
                    return if is_object_proto_member(k) { Found::Unknown } else { Found::Missing };
                }
                p => p,
            },
            HeapObj::Closure { proto, .. } => match proto {
                Abs::Undef => {
                    return if is_function_own_or_proto_member(k) || is_object_proto_member(k) {
                        Found::Unknown
                    } else {
                        Found::Missing
                    };
                }
                p => p,
            },
            HeapObj::Array(elems) => {
                return if k == "length" {
                    Found::Data(Abs::Num(JsNum::int(elems.len() as i64)))
                } else {
                    Found::Unknown
                };
            }
            HeapObj::Builtin { .. } | HeapObj::Choice { .. } | HeapObj::Log { .. } => return Found::Unknown,
            // `%GeneratorPrototype%` (next/return/throw, served by `GetProp`),
            // `%IteratorPrototype%` (its helpers) and `Object.prototype`.
            HeapObj::Generator { .. } => {
                let iterator_helper = matches!(
                    k,
                    "next" | "return" | "throw" | "map" | "filter" | "take" | "drop" | "flatMap" | "reduce"
                        | "toArray" | "forEach" | "some" | "every" | "find" | "constructor"
                );
                return if iterator_helper || is_object_proto_member(k) { Found::Unknown } else { Found::Missing };
            }
        };
        match proto {
            Abs::Null => return Found::Missing,
            Abs::Ref(p) => cur = *p,
            // A prototype that escaped is a runtime object: unknown here.
            Abs::Dyn(_) => return Found::Unknown,
            other => panic!("malformed [[Prototype]] {other:?}"),
        }
    }
    panic!("prototype chain too long (a cycle?)")
}

/// Does `[[Set]]` of `k` on heap object `addr` resolve without running code or
/// consulting an unmodeled intrinsic? True when `k` is an own writable data
/// property, or is absent all the way up a modeled chain (or shadows a
/// writable data member of an intrinsic prototype, or of a runtime one known
/// to be an ordinary function as made: `ordinary`, see
/// `facts::Info::ordinary`), so the assignment just updates or creates an
/// own data property. False for an accessor (a setter runs), a read-only
/// property, `__proto__`, a function's `name`/`length` and
/// `Function.prototype`'s `caller`/`arguments`.
fn set_resolves_statically(heap: &Heap, addr: usize, k: &str, ordinary: &dyn Fn(&RExpr) -> bool) -> bool {
    if k == "__proto__" {
        return false;
    }
    let mut cur = addr;
    for _ in 0..10_000 {
        let o = &heap[&cur];
        if matches!(o, HeapObj::Closure { known: false, .. }) {
            return false;
        }
        if let Some(p) = o.own(k) {
            return matches!(p.val, PVal::Data(_)) && p.attrs & WRITABLE != 0;
        }
        let proto = match o {
            HeapObj::Object { proto, .. } => proto,
            HeapObj::Closure { proto, .. } => {
                // (A function's own `name` and `length`, not modeled, are
                // read-only.)
                if matches!(k, "name" | "length") {
                    return false;
                }
                // (`Function.prototype`'s `caller` and `arguments` are
                // accessors: their setter throws for a strict function.)
                if *proto == INTRINSIC_PROTO && matches!(k, "caller" | "arguments") {
                    return false;
                }
                proto
            }
            _ => return false,
        };
        match proto {
            // The intrinsic prototypes' members (other than `__proto__`, and
            // `Function.prototype`'s above) are writable data properties, so
            // an assignment shadows them.
            Abs::Undef | Abs::Null => return true,
            Abs::Ref(p) => cur = *p,
            Abs::Dyn(e) => return ordinary(e) && !matches!(k, "name" | "length" | "caller" | "arguments"),
            other => panic!("malformed [[Prototype]] {other:?}"),
        }
    }
    panic!("prototype chain too long (a cycle?)")
}

/// Does `delete o.k` on heap object `addr` resolve statically: `k` is an own
/// configurable property or not an own property at all? (A function's own
/// `name`/`length` exist but are not modeled.)
fn delete_resolves_statically(heap: &Heap, addr: usize, k: &str) -> bool {
    match &heap[&addr] {
        o @ HeapObj::Object { .. } => o.own(k).map_or(true, |p| p.attrs & CONFIGURABLE != 0),
        o @ HeapObj::Closure { known: true, .. } => {
            !matches!(k, "name" | "length") && o.own(k).map_or(true, |p| p.attrs & CONFIGURABLE != 0)
        }
        _ => false,
    }
}

/// JSON string quoting (`QuoteJSONString`).
fn json_quote(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Define own property `k` of `o` (replacing value and attributes, keeping
/// its position), or append it.
fn define_own(o: &mut HeapObj, k: &str, val: PVal, attrs: u8) {
    let props = o.props_mut().expect("define_own on an object without properties");
    match props.iter_mut().find(|p| p.key == k) {
        Some(p) => {
            p.val = val;
            p.attrs = attrs;
        }
        None => props.push(Prop { key: k.to_string(), val, attrs }),
    }
}

/// Is `k` a canonical array index ("0", "1", ... below 2^32 - 1)? Such keys
/// come first in own-property order, ascending.
fn array_index_key(k: &str) -> Option<u32> {
    let n: u32 = k.parse().ok()?;
    (n != u32::MAX && n.to_string() == k).then_some(n)
}

/// Own properties in JS `OrdinaryOwnPropertyKeys` order: integer keys
/// ascending, then the rest in creation order.
fn own_keys_order(props: &[Prop]) -> Vec<&Prop> {
    let mut ints: Vec<&Prop> = props.iter().filter(|p| array_index_key(&p.key).is_some()).collect();
    ints.sort_by_key(|p| array_index_key(&p.key));
    ints.extend(props.iter().filter(|p| array_index_key(&p.key).is_none()));
    ints
}

/// Update own data property `k` of `o`, or append it with default attributes.
/// The caller has checked `set_resolves_statically`.
fn set_data_prop(o: &mut HeapObj, k: &str, v: Abs) {
    let props = o.props_mut().expect("set_data_prop on an object without properties");
    if let Some(p) = props.iter_mut().find(|p| p.key == k) {
        p.val = PVal::Data(v);
    } else {
        props.push(Prop::data(k.to_string(), v));
    }
}

/// The global object by one of its global names (`globalThis`, `global`,
/// `window`, `self`), assumed unshadowed and pristine.
fn is_global_object(v: &Abs) -> bool {
    matches!(v, Abs::Dyn(RExpr::Global(g)) if matches!(g.as_str(), "globalThis" | "global" | "window" | "self"))
}

/// The modeled iterator kinds (`HeapObj::Builtin`): `ArrayIterator` holds
/// `[array, nextIndex]` (`-1` once exhausted), `StringIterator` holds
/// `[string, nextUtf16Index, codePointsConsumed]`.
fn is_iterator_kind(kind: &str) -> bool {
    matches!(kind, "ArrayIterator" | "StringIterator" | "MapIterator" | "SetIterator")
}

/// A modeled `Map` holds `[key, value, alive, ...]` and a `Set` holds
/// `[value, alive, ...]`, in insertion order. A deleted entry stays, dead
/// (`alive` false), so a live iterator's position is unaffected, as in the
/// spec's entry list.
fn collection_stride(kind: &str) -> usize {
    if matches!(kind, "Map" | "WeakMap") { 3 } else { 2 }
}

/// The modeled collections: `Map` and `Set`, and `WeakMap` and `WeakSet`
/// (the same entry lists; their keys are objects, and they are neither
/// iterable nor sized).
fn is_collection(kind: &str) -> bool {
    matches!(kind, "Map" | "Set" | "WeakMap" | "WeakSet")
}

/// The strong collection whose entry layout and semantics a collection uses.
fn collection_base(kind: &str) -> &str {
    kind.strip_prefix("Weak").unwrap_or(kind)
}

/// `SameValueZero` of two static values; `None` when one is dynamic.
fn same_value_zero(a: &Abs, b: &Abs) -> Option<bool> {
    match (a, b) {
        (Abs::Dyn(_), _) | (_, Abs::Dyn(_)) => None,
        (Abs::Num(x), Abs::Num(y)) => Some(x.js_eq(*y) || (x.f().is_nan() && y.f().is_nan())),
        _ => Some(static_strict_eq(a, b)),
    }
}

/// The entry index holding key `k` in a modeled `Map`/`Set`'s data:
/// `Some(Some(i))` found, `Some(None)` absent, `None` when undecidable (a
/// dynamic key on either side).
fn collection_find(kind: &str, data: &[Abs], k: &Abs) -> Option<Option<usize>> {
    let stride = collection_stride(kind);
    let mut i = 0;
    while i < data.len() {
        if data[i + stride - 1] == Abs::Bool(true) && same_value_zero(&data[i], k)? {
            return Some(Some(i));
        }
        i += stride;
    }
    Some(None)
}

/// A `Map` key or `Set` value as stored: `-0` becomes `+0`.
fn collection_key(k: Abs) -> Abs {
    match k {
        Abs::Num(n) if n.f() == 0.0 => Abs::Num(JsNum(0.0)),
        k => k,
    }
}

/// The intrinsic prototype methods modeled as built-in values (read from a
/// static object, they fold when called on one). Kind `"Object.prototype.m"`.
const MODELED_OBJECT_PROTO_METHODS: &[&str] =
    &["hasOwnProperty", "propertyIsEnumerable", "isPrototypeOf", "toString", "valueOf"];
const MODELED_FUNCTION_PROTO_METHODS: &[&str] = &["call", "apply"];

/// The runtime expression for an intrinsic method built-in
/// (`Object.prototype.hasOwnProperty`, ...), if `kind` names one.
/// A RegExp pattern as the body of a literal (`EscapeRegExpPattern`): a `/`
/// outside a character class and line terminators are escaped, and an empty
/// pattern is `(?:)`.
pub fn regex_literal_source(p: &str) -> String {
    if p.is_empty() {
        return "(?:)".into();
    }
    let mut out = String::new();
    let mut in_class = false;
    let mut cs = p.chars();
    while let Some(c) = cs.next() {
        match c {
            '\\' => {
                out.push('\\');
                if let Some(n) = cs.next() {
                    out.push(n);
                }
            }
            '[' => {
                in_class = true;
                out.push(c);
            }
            ']' => {
                in_class = false;
                out.push(c);
            }
            '/' if !in_class => out.push_str("\\/"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Typed arrays
//
// A view is `Builtin "TypedArray"` with data `[ctor, buffer, offset, length]`
// (`offset`/`length` in elements); its buffer is `Builtin "ArrayBuffer"` with
// data `[element ctor, elements...]` (a raw `new ArrayBuffer(n)` not viewed yet
// has element ctor "" and n zero bytes). Views of one buffer share its
// elements; a view of another element type than the buffer's is not modeled
// (it is made at runtime). Once a buffer escapes, every view of it is a
// runtime value too (its buffer slot is then not a reference).
// ---------------------------------------------------------------------------

/// Typed array methods this model runs (natively, or self-hosted for the
/// ones that only read).
const TYPED_ARRAY_METHODS: &[&str] = &[
    "subarray", "slice", "fill", "set", "reverse", "sort", "join", "toString", "forEach", "reduce", "reduceRight",
    "some", "every", "find", "findIndex", "findLast", "findLastIndex", "indexOf", "lastIndexOf", "includes", "at",
];

/// The modeled typed array constructors.
const TYPED_ARRAYS: &[&str] = &[
    "Int8Array", "Uint8Array", "Uint8ClampedArray", "Int16Array", "Uint16Array", "Int32Array", "Uint32Array",
    "Float32Array", "Float64Array",
];

/// Bytes per element of a typed array constructor.
fn ta_bpe(ctor: &str) -> usize {
    match ctor {
        "Int8Array" | "Uint8Array" | "Uint8ClampedArray" => 1,
        "Int16Array" | "Uint16Array" => 2,
        "Int32Array" | "Uint32Array" | "Float32Array" => 4,
        "Float64Array" => 8,
        _ => unreachable!("not a typed array constructor: {ctor}"),
    }
}

/// A Number stored into a typed array of `ctor` (the element conversion).
fn ta_convert(ctor: &str, n: JsNum) -> JsNum {
    let f = n.f();
    match ctor {
        "Int8Array" => JsNum::int(((n.to_int32() << 24) >> 24) as i64),
        "Uint8Array" => JsNum::int((n.to_uint32() & 0xff) as i64),
        "Uint8ClampedArray" => {
            // ToUint8Clamp: NaN to 0, clamp, round half to even.
            if f.is_nan() || f <= 0.0 {
                JsNum::int(0)
            } else if f >= 255.0 {
                JsNum::int(255)
            } else {
                let fl = f.floor();
                let r = if f - fl < 0.5 {
                    fl
                } else if f - fl > 0.5 {
                    fl + 1.0
                } else if fl % 2.0 == 0.0 {
                    fl
                } else {
                    fl + 1.0
                };
                JsNum(r)
            }
        }
        "Int16Array" => JsNum::int(((n.to_int32() << 16) >> 16) as i64),
        "Uint16Array" => JsNum::int((n.to_uint32() & 0xffff) as i64),
        "Int32Array" => JsNum::int(n.to_int32() as i64),
        "Uint32Array" => JsNum::int(n.to_uint32() as i64),
        "Float32Array" => JsNum(f as f32 as f64),
        "Float64Array" => JsNum(f),
        _ => unreachable!("not a typed array constructor: {ctor}"),
    }
}

/// The element conversion as an expression over a runtime value (`None`
/// where none is exact: `Uint8ClampedArray` rounds half to even).
fn ta_convert_expr(ctor: &str, e: RExpr) -> Option<RExpr> {
    let num = |n: i64| Box::new(RExpr::Num(JsNum::int(n)));
    let b = Box::new(e.clone());
    Some(match ctor {
        "Int8Array" => RExpr::Bin(Bop::Shr, Box::new(RExpr::Bin(Bop::Shl, b, num(24))), num(24)),
        "Uint8Array" => RExpr::Bin(Bop::BitAnd, b, num(255)),
        "Int16Array" => RExpr::Bin(Bop::Shr, Box::new(RExpr::Bin(Bop::Shl, b, num(16))), num(16)),
        "Uint16Array" => RExpr::Bin(Bop::BitAnd, b, num(65535)),
        "Int32Array" => RExpr::Bin(Bop::BitOr, b, num(0)),
        "Uint32Array" => RExpr::Bin(Bop::UShr, b, num(0)),
        "Float32Array" => RExpr::Call(
            Box::new(RExpr::Get(Box::new(RExpr::Global("Math".into())), "fround".into())),
            vec![e],
        ),
        "Float64Array" => RExpr::Opaque("+".into(), vec![e]),
        _ => return None,
    })
}

/// A view's parts `(ctor, buffer, offset, length)`, or `None` when its
/// buffer is a runtime value (escaped).
fn ta_view(heap: &Heap, addr: usize) -> Option<(String, usize, usize, usize)> {
    let HeapObj::Builtin { kind, data } = &heap[&addr] else { return None };
    if kind != "TypedArray" {
        return None;
    }
    let (Abs::Str(ctor), Abs::Ref(buf), Abs::Num(off), Abs::Num(len)) = (&data[0], &data[1], &data[2], &data[3]) else {
        return None;
    };
    Some((ctor.clone(), *buf, off.as_index()?, len.as_index()?))
}

/// `new C([elements])` (or `new C(n)` when every element is 0).
fn typed_array_literal(ctor: &str, elems: &[Abs]) -> RExpr {
    let zero = elems.iter().all(|e| matches!(e, Abs::Num(n) if n.f() == 0.0 && !n.f().is_sign_negative()));
    let arg = if zero {
        RExpr::Num(JsNum::int(elems.len() as i64))
    } else {
        RExpr::ArrayLit(elems.iter().map(|e| e.to_rexpr()).collect())
    };
    RExpr::New(Box::new(RExpr::Global(ctor.to_string())), vec![arg])
}

/// The runtime form of a modeled `ArrayBuffer` (its data): a raw one is
/// `new ArrayBuffer(n)`, a typed one the buffer of a typed array of its
/// elements.
fn typed_buffer_expr(data: &[Abs]) -> RExpr {
    match &data[0] {
        Abs::Str(c) if c.is_empty() => {
            RExpr::New(Box::new(RExpr::Global("ArrayBuffer".into())), vec![RExpr::Num(JsNum::int((data.len() - 1) as i64))])
        }
        Abs::Str(c) => RExpr::Get(Box::new(typed_array_literal(c, &data[1..])), "buffer".into()),
        _ => unreachable!("an ArrayBuffer's element type is a string"),
    }
}

fn is_typed_view(heap: &Heap, addr: usize) -> bool {
    matches!(&heap[&addr], HeapObj::Builtin { kind, .. } if kind == "TypedArray")
}

/// `typeof` of the standard built-in global `g`.
fn builtin_typeof(g: &str) -> Option<&'static str> {
    match g {
        "JSON" | "Math" | "Intl" | "Atomics" | "Reflect" | "console" => Some("object"),
        "Infinity" | "NaN" => Some("number"),
        "undefined" => Some("undefined"),
        g if crate::pristine::BUILTIN_GLOBALS.contains(&g) => Some("function"),
        _ => None,
    }
}

/// The `typeof` of a residual expression's value when its form decides it:
/// a `+` with a string operand is a string, a comparison a boolean, `typeof`
/// a string. (The operands still run; this is only the result's type.)
/// An arithmetic `op` that throws a TypeError because one operand is a
/// BigInt and the other provably is not (a comparison or equality does not).
/// (A runtime value of unknown type is assumed not to make arithmetic throw:
/// see the known gap about Symbols and BigInts in variables.)
fn bigint_mix(op: Bop, a: &RExpr, b: &RExpr) -> bool {
    if matches!(op, Bop::Lt | Bop::Le | Bop::Gt | Bop::Ge | Bop::Eq | Bop::Ne) {
        return false;
    }
    let (ta, tb) = (rexpr_typeof(a), rexpr_typeof(b));
    match op {
        // `+` with a string concatenates.
        Bop::Add if ta == Some("string") || tb == Some("string") => false,
        Bop::UShr => ta == Some("bigint") || tb == Some("bigint"),
        _ => types_mix_bigint(ta, tb),
    }
}

/// Does `e` evaluate to a fresh object (a `new`, a literal, a function, a
/// regular expression, `Object.create`)?
pub fn makes_object(e: &RExpr) -> bool {
    match e {
        RExpr::New(..) | RExpr::ObjectLit(_) | RExpr::ArrayLit(_) | RExpr::FnRef { .. } | RExpr::NewFn { .. } | RExpr::RegexLit(..) | RExpr::Verbatim(..) => true,
        RExpr::Call(c, _) => matches!(&**c, RExpr::Get(o, m) if m == "create" && matches!(&**o, RExpr::Global(g) if g == "Object")),
        _ => false,
    }
}

/// Does evaluating `e` coerce (ToPrimitive, which runs a user `valueOf` /
/// `toString` / `@@toPrimitive`) a value `is_object` says is an object? Such
/// an evaluation has effects even when its value is unused.
pub fn coerces_object(e: &RExpr, is_object: &dyn Fn(&RExpr) -> bool) -> bool {
    let here = match e {
        RExpr::Bin(op, a, b) => !matches!(op, Bop::Eq | Bop::Ne) && (is_object(a) || is_object(b)),
        RExpr::Opaque(op, args) => {
            !matches!(op.as_str(), "!" | "typeof" | "void" | "?:" | "&&" | "||" | "??" | "," | "in" | "instanceof")
                && args.iter().any(|a| is_object(a))
        }
        _ => false,
    };
    if here {
        return true;
    }
    let mut found = false;
    match e {
        RExpr::Bin(_, a, b) | RExpr::Index(a, b) => found = coerces_object(a, is_object) || coerces_object(b, is_object),
        RExpr::Opaque(_, xs) | RExpr::ArrayLit(xs) => found = xs.iter().any(|x| coerces_object(x, is_object)),
        RExpr::Get(o, _) => found = coerces_object(o, is_object),
        _ => {}
    }
    found
}

/// Does this operator node (not its operands) throw because of its operands'
/// known types (a BigInt mixed with a Number)?
pub fn throws_by_types(e: &RExpr) -> bool {
    match e {
        RExpr::Bin(op, a, b) => bigint_mix(*op, a, b),
        RExpr::Opaque(op, args) => {
            matches!((op.as_str(), args.as_slice()), ("/" | "%" | "**", [a, b]) if mixes_bigint(a, b))
                || matches!((op.as_str(), args.as_slice()), (">>>", [a, b]) if rexpr_typeof(a) == Some("bigint") || rexpr_typeof(b) == Some("bigint"))
        }
        _ => false,
    }
}

/// Does evaluating `e` convert (ToPrimitive / ToNumeric / ToString) a value
/// whose type is not known, which can throw (a Symbol, a BigInt mixed with a
/// Number) or run user code (an object's `valueOf`)?
pub fn converts_unknown(e: &RExpr) -> bool {
    converts_unknown_typed(e).0
}

/// `(converts_unknown(e), rexpr_typeof(e))` in one pass.
fn converts_unknown_typed(e: &RExpr) -> (bool, Option<&'static str>) {
    let unknown = |t: Option<&str>| !matches!(t, Some("number" | "string" | "boolean" | "undefined"));
    match e {
        RExpr::Bin(op, a, b) => {
            let ((ca, ta), (cb, tb)) = (converts_unknown_typed(a), converts_unknown_typed(b));
            let here = !matches!(op, Bop::Eq | Bop::Ne) && (unknown(ta) || unknown(tb));
            (here || ca || cb, typeof_from(e, ta, tb))
        }
        RExpr::Opaque(op, args) => {
            let typed: Vec<(bool, Option<&'static str>)> = args.iter().map(converts_unknown_typed).collect();
            let any_unknown = typed.iter().any(|x| unknown(x.1));
            let here = !matches!(op.as_str(), "!" | "typeof" | "void" | "?:" | "&&" | "||" | "??" | "," | "in" | "instanceof" | "==" | "!=")
                && any_unknown
                || (matches!(op.as_str(), "==" | "!=") && any_unknown && !args.iter().any(|a| matches!(a, RExpr::Null | RExpr::Undef)));
            let t = |i: usize| typed.get(i).and_then(|x| x.1);
            (here || typed.iter().any(|x| x.0), typeof_from(e, t(0), t(1)))
        }
        RExpr::Index(a, b) => (converts_unknown_typed(a).0 || converts_unknown_typed(b).0, None),
        RExpr::ArrayLit(xs) => (xs.iter().any(|x| converts_unknown_typed(x).0), None),
        RExpr::Get(o, _) => (converts_unknown_typed(o).0, None),
        e => (false, rexpr_typeof(e)),
    }
}

/// One operand a BigInt, the other a value of another known type.
fn mixes_bigint(a: &RExpr, b: &RExpr) -> bool {
    types_mix_bigint(rexpr_typeof(a), rexpr_typeof(b))
}

fn types_mix_bigint(ta: Option<&str>, tb: Option<&str>) -> bool {
    match (ta, tb) {
        (Some("bigint"), Some(t)) | (Some(t), Some("bigint")) => t != "bigint",
        _ => false,
    }
}

fn rexpr_typeof(e: &RExpr) -> Option<&'static str> {
    // (Each operand's type is computed once: these trees can be deep.)
    match e {
        RExpr::Str(_) => Some("string"),
        RExpr::BigInt(_) => Some("bigint"),
        RExpr::Num(_) => Some("number"),
        RExpr::Bool(_) => Some("boolean"),
        RExpr::Undef => Some("undefined"),
        RExpr::Bin(op, a, b) => match op {
            Bop::Lt | Bop::Le | Bop::Gt | Bop::Ge | Bop::Eq | Bop::Ne => Some("boolean"),
            _ => {
                let (ta, tb) = (rexpr_typeof(a), rexpr_typeof(b));
                match (op, ta, tb) {
                    // A `+` with a string operand concatenates.
                    (Bop::Add, Some("string"), _) | (Bop::Add, _, Some("string")) => Some("string"),
                    // Arithmetic on two BigInts is a BigInt; on two Numbers a Number.
                    (Bop::UShr, _, _) => (ta == Some("number") && tb == Some("number")).then_some("number"),
                    (_, Some("bigint"), Some("bigint")) => Some("bigint"),
                    (_, Some("number"), Some("number")) => Some("number"),
                    _ => None,
                }
            }
        },
        RExpr::Opaque(op, xs) => match (op.as_str(), xs.as_slice()) {
            ("typeof", _) => Some("string"),
            ("!", [_]) => Some("boolean"),
            ("/" | "%" | "**", [a, b]) => match (rexpr_typeof(a), rexpr_typeof(b)) {
                (Some("bigint"), Some("bigint")) => Some("bigint"),
                (Some("number"), Some("number")) => Some("number"),
                _ => None,
            },
            // ToNumeric, `++`/`--`, unary `-` and `~` keep a BigInt or a Number.
            ("tonumeric" | "inc" | "dec" | "-" | "~", [a]) => match rexpr_typeof(a) {
                t @ Some("bigint" | "number") => t,
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// `typeof C.prototype` for a standard built-in constructor `C` (a plain
/// built-in function has no `prototype`; `Function.prototype` is a function).
fn builtin_prototype_typeof(g: &str) -> Option<&'static str> {
    match g {
        "Function" => Some("function"),
        "Object" | "Array" | "Number" | "Boolean" | "String" | "Symbol" | "Date" | "Promise" | "RegExp" | "Error"
        | "AggregateError" | "EvalError" | "RangeError" | "ReferenceError" | "SyntaxError" | "TypeError" | "URIError"
        | "ArrayBuffer" | "Uint8Array" | "Int8Array" | "Uint16Array" | "Int16Array" | "Uint32Array" | "Int32Array"
        | "Float32Array" | "Float64Array" | "Uint8ClampedArray" | "BigUint64Array" | "BigInt64Array" | "DataView"
        | "Map" | "BigInt" | "Set" | "WeakMap" | "WeakSet" | "WeakRef" | "TextDecoder" | "TextEncoder" => Some("object"),
        _ => None,
    }
}

/// The elements of an array-like whose list this model knows
/// (CreateListFromArrayLike): an array's elements (a hole reads `undefined`),
/// or an arguments object's while its `length` is a static index and every
/// element below it a data property (or absent: `undefined`).
fn array_like_elems(heap: &Heap, a: usize) -> Option<Vec<Abs>> {
    match &heap[&a] {
        HeapObj::Array(xs) => Some(xs.elems.clone()),
        o @ HeapObj::Object { class: ObjClass::Arguments { .. }, .. } => {
            let n = match o.own("length")? {
                Prop { val: PVal::Data(Abs::Num(n)), .. } => n.as_index()?,
                _ => return None,
            };
            (0..n)
                .map(|i| match o.own(&i.to_string()) {
                    None => Some(Abs::Undef),
                    Some(Prop { val: PVal::Data(v), .. }) => Some(v.clone()),
                    Some(_) => None,
                })
                .collect()
        }
        _ => None,
    }
}

/// A primitive key of an ordinary object or function, as the property key
/// it names (ToPropertyKey): `o[0]` is `o["0"]`. Other keys and bases are
/// returned as they are.
fn object_key(heap: &Heap, base: &Abs, key: Abs) -> Abs {
    let Abs::Ref(a) = base else { return key };
    // An array's index named by its canonical string (`a["2"]`) is the index.
    if matches!(heap.get(a), Some(HeapObj::Array(_))) {
        if let Abs::Str(k) = &key {
            if let Some(i) = JsNum::parse(k).as_index().filter(|i| JsNum::int(*i as i64).to_js_string() == *k) {
                return Abs::Num(JsNum::int(i as i64));
            }
        }
        return key;
    }
    if !matches!(heap.get(a), Some(HeapObj::Object { .. } | HeapObj::Closure { .. })) {
        return key;
    }
    match key {
        Abs::Num(n) => Abs::Str(n.to_js_string()),
        Abs::Bool(b) => Abs::Str(b.to_string()),
        Abs::Null => Abs::Str("null".into()),
        Abs::Undef => Abs::Str("undefined".into()),
        k => k,
    }
}

/// A module handle or a value a host model made (see `react`).
fn is_model_value(kind: &str) -> bool {
    react::is_handle(kind) || kind == react::ELEMENT || react::is_callable_model(kind)
}

/// Is `v` `%ThrowTypeError%`?
fn is_thrower(heap: &Heap, v: &Abs) -> bool {
    matches!(v, Abs::Ref(t) if matches!(heap.get(t), Some(HeapObj::Builtin { kind, .. }) if kind == "%ThrowTypeError%"))
}

/// Is `a` an arguments object?
fn is_arguments_obj(heap: &Heap, a: usize) -> bool {
    matches!(&heap[&a], HeapObj::Object { class: ObjClass::Arguments { .. }, .. })
}

/// Deleting or redefining a mapped element of an arguments object would
/// unmap it from its parameter, which the lowerer's model (the parameter
/// read and written through the object) cannot follow.
fn assert_unmapped(o: &HeapObj, k: &str) {
    if let HeapObj::Object { class: ObjClass::Arguments { mapped, .. }, .. } = o {
        if k.parse::<usize>().is_ok_and(|i| i < *mapped && i.to_string() == k) {
            panic!(
                "deleting or redefining element {k} of a mapped arguments object (a sloppy function \
                 with simple parameters, whose elements alias the parameters) is not supported"
            );
        }
    }
}

/// `%ThrowTypeError%`, the getter and setter of a strict arguments object's
/// `callee`: read from a fresh strict arguments object.
fn throw_type_error_expr() -> RExpr {
    let gopd = RExpr::Get(Box::new(RExpr::Global("Object".into())), "getOwnPropertyDescriptor".into());
    let args = RExpr::Call(Box::new(RExpr::Global(STRICT_ARGUMENTS_HELPER.into())), vec![]);
    RExpr::Get(Box::new(RExpr::Call(Box::new(gopd), vec![args, RExpr::Str("callee".into())])), "get".into())
}

/// Residual helpers returning a fresh (empty) arguments object: sloppy (its
/// `callee` the helper) and strict. Codegen defines whichever is used.
pub const SLOPPY_ARGUMENTS_HELPER: &str = "__pe_args";
pub const STRICT_ARGUMENTS_HELPER: &str = "__pe_strictArgs";

fn intrinsic_method_expr(kind: &str) -> Option<RExpr> {
    if kind == "%ThrowTypeError%" {
        return Some(throw_type_error_expr());
    }
    let (base, method) = kind.split_once(".prototype.")?;
    // %TypedArray%.prototype, which every typed array prototype inherits.
    if base == "TypedArray" {
        let get_proto = RExpr::Get(Box::new(RExpr::Global("Object".into())), "getPrototypeOf".into());
        let i8proto = RExpr::Get(Box::new(RExpr::Global("Int8Array".into())), "prototype".into());
        return Some(RExpr::Get(Box::new(RExpr::Call(Box::new(get_proto), vec![i8proto])), method.to_string()));
    }
    if !matches!(base, "Object" | "Function" | "Array" | "String" | "Map" | "Set" | "WeakMap" | "WeakSet" | "RegExp") {
        return None;
    }
    Some(RExpr::Get(
        Box::new(RExpr::Get(Box::new(RExpr::Global(base.to_string())), "prototype".to_string())),
        method.to_string(),
    ))
}

/// Members of `Function.prototype`, plus the `name`/`length` own properties
/// every function has (not modeled: read at runtime).
fn is_function_own_or_proto_member(k: &str) -> bool {
    matches!(k, "call" | "apply" | "bind" | "name" | "length" | "caller" | "arguments")
        || k == "toString"
}

fn is_object_proto_member(k: &str) -> bool {
    matches!(
        k,
        "toString"
            | "toLocaleString"
            | "valueOf"
            | "hasOwnProperty"
            | "isPrototypeOf"
            | "propertyIsEnumerable"
            | "constructor"
            | "__proto__"
            | "__defineGetter__"
            | "__defineSetter__"
            | "__lookupGetter__"
            | "__lookupSetter__"
    )
}

fn is_bitwise(op: Bop) -> bool {
    matches!(
        op,
        Bop::BitAnd | Bop::BitOr | Bop::BitXor | Bop::Shl | Bop::Shr | Bop::UShr
    )
}

fn int32_bitwise(op: Bop, x: i32, y: i32) -> i64 {
    match op {
        Bop::BitAnd => (x & y) as i64,
        Bop::BitOr => (x | y) as i64,
        Bop::BitXor => (x ^ y) as i64,
        Bop::Shl => (x << ((y as u32) & 31)) as i64,
        Bop::Shr => (x >> ((y as u32) & 31)) as i64,
        Bop::UShr => ((x as u32) >> ((y as u32) & 31)) as i64,
        _ => unreachable!("not a bitwise op: {op:?}"),
    }
}

/// JS `ToInt32` for static primitives: numbers truncate, booleans are 0/1,
/// null/undefined are 0, and a string is parsed as a number (non-numeric → 0).
/// `None` for a heap reference (object coercion is not modeled).
fn to_int32(a: &Abs) -> Option<i32> {
    prim_to_number(a).map(|n| n.to_int32())
}

/// JS `ToNumber` for a static primitive: booleans are 0/1, `null` is 0,
/// `undefined` is NaN, a string goes through `StringToNumber`. `None` for a
/// heap reference (that coercion runs user code) or a dynamic value.
fn prim_to_number(a: &Abs) -> Option<JsNum> {
    match a {
        Abs::Num(n) => Some(*n),
        Abs::Bool(b) => Some(JsNum::int(*b as i64)),
        Abs::Null => Some(JsNum::int(0)),
        Abs::Undef => Some(JsNum(f64::NAN)),
        Abs::Str(s) => Some(JsNum::parse(s)),
        Abs::Ref(_) | Abs::Dyn(_) => None,
    }
}

/// JS `Number ** Number` (`Number::exponentiate`). Folded only when the
/// result is exact: an integer power of an integer with an exactly
/// representable result, or one of the cases the spec pins down (NaN, a zero
/// or infinite operand, exponent 0 or 1). Everything else is implementation-
/// approximated, so it is left for the runtime to compute.
fn js_pow(x: JsNum, y: JsNum) -> Option<JsNum> {
    let (a, b) = (x.f(), y.f());
    if b.is_nan() {
        return Some(JsNum(f64::NAN));
    }
    if b == 0.0 {
        return Some(JsNum(1.0));
    }
    if a.is_nan() {
        return Some(JsNum(f64::NAN));
    }
    if b == 1.0 {
        return Some(x);
    }
    if a.abs() == 1.0 && b.is_infinite() {
        return Some(JsNum(f64::NAN));
    }
    if a.is_infinite() || a == 0.0 || b.is_infinite() {
        // The spec's case table; `powf` follows the same IEEE pow rules here.
        return Some(JsNum(a.powf(b)));
    }
    let (xi, yi) = (x.as_i64()?, y.as_i64()?);
    if yi < 0 || yi > 1100 {
        return None;
    }
    let mut acc: i128 = 1;
    for _ in 0..yi {
        acc = acc.checked_mul(xi as i128)?;
        if acc.unsigned_abs() > 1u128 << 53 {
            return None;
        }
    }
    Some(JsNum(acc as f64))
}

/// JS loose equality (`==`) restricted to cases we can decide statically and
/// soundly: same-type primitives (then `==` matches `===`), object identity, and
/// the null/undefined rule (they are loosely equal only to each other). Mixed
/// primitive types invoke coercion (`5 == "5"`), which we don't model, so those
/// return `None` and stay residual.
fn loose_eq_static(a: &Abs, b: &Abs) -> Option<bool> {
    use Abs::*;
    match (a, b) {
        (Dyn(_), _) | (_, Dyn(_)) => None,
        (Num(x), Num(y)) => Some(x.js_eq(*y)),
        (Str(x), Str(y)) => Some(x == y),
        (Bool(x), Bool(y)) => Some(x == y),
        (Ref(x), Ref(y)) => Some(x == y),
        (Null | Undef, Null | Undef) => Some(true),
        // null/undefined are loosely equal only to each other.
        (Null | Undef, _) | (_, Null | Undef) => Some(false),
        // mixed primitive types (or object-vs-primitive) coerce: don't fold.
        _ => None,
    }
}

/// Fold an otherwise pass-through operator when its operands are static, so a
/// static computation stays static (essential for interpreter dispatch built
/// from `!`, `~`, `?:`, `&&`, `||`, `??`). Returns `None` to residualize.
fn fold_opaque(op: &str, xs: &[Abs]) -> Option<Abs> {
    use Abs::*;
    match (op, xs) {
        // `++`/`--`: ToNumeric of the old value, then plus or minus one (a
        // BigInt stays a BigInt, so this is not `x - 0` and `+ 1`).
        ("tonumeric", [x]) => prim_to_number(x).map(Num),
        ("inc", [x]) => prim_to_number(x).map(|n| Num(JsNum(n.f() + 1.0))),
        ("dec", [x]) => prim_to_number(x).map(|n| Num(JsNum(n.f() - 1.0))),
        ("?:", [c, a, b]) => c.truthy().map(|t| if t { a.clone() } else { b.clone() }),
        ("!", [x]) => x.truthy().map(|t| Bool(!t)),
        ("~", [x]) => prim_to_number(x).map(|n| Num(JsNum::int(!n.to_int32() as i64))),
        ("-", [x]) => prim_to_number(x).map(|n| Num(JsNum(-n.f()))),
        // `void e` yields undefined; fold only a static operand (a dynamic one
        // may have a side effect that must be preserved in the residual).
        ("void", [x]) if !x.is_dynamic() => Some(Undef),
        (TEMPLATE_TO_STRING, [x]) => match x {
            Num(n) => Some(Str(n.to_js_string())),
            Str(st) => Some(Str(st.clone())),
            Bool(b) => Some(Str(b.to_string())),
            Undef => Some(Str("undefined".into())),
            Null => Some(Str("null".into())),
            Ref(_) | Dyn(_) => None,
        },
        ("typeof", [x]) => match x {
            Num(_) => Some(Str("number".to_string())),
            Str(_) => Some(Str("string".to_string())),
            Bool(_) => Some(Str("boolean".to_string())),
            Undef => Some(Str("undefined".to_string())),
            Null => Some(Str("object".to_string())),
            _ => None, // object/function need the heap; dynamic is unknown
        },
        // Short-circuit operators yield one operand (both are already evaluated
        // here, so this matches JS only for side-effect-free branches, which is
        // the existing pass-through behavior; we just fold the result).
        ("&&", [a, b]) => a.truthy().map(|t| if t { b.clone() } else { a.clone() }),
        ("||", [a, b]) => a.truthy().map(|t| if t { a.clone() } else { b.clone() }),
        ("??", [a, b]) => match a {
            Null | Undef => Some(b.clone()),
            Dyn(_) => None,
            _ => Some(a.clone()),
        },
        ("==", [a, b]) => loose_eq_static(a, b).map(Bool),
        ("!=", [a, b]) => loose_eq_static(a, b).map(|e| Bool(!e)),
        // IEEE division and remainder are exactly JS's `/` and `%` (Rust's
        // `%` on f64 is C `fmod`: the sign of the dividend, NaN for a zero
        // divisor). Operands are coerced only when both are static primitives.
        ("/", [a, b]) => Some(Num(JsNum(prim_to_number(a)?.f() / prim_to_number(b)?.f()))),
        ("%", [a, b]) => Some(Num(JsNum(prim_to_number(a)?.f() % prim_to_number(b)?.f()))),
        ("**", [a, b]) => Some(Num(js_pow(prim_to_number(a)?, prim_to_number(b)?)?)),
        _ => None,
    }
}

/// The static skeleton of a value: what is known about it at specialization
/// time, with dynamic parts as holes. Used to compare a call's arguments with
/// those of an active activation (the progress test on recursive calls) and as
/// the memo key of an inlining context (see `branched_contexts`). Below depth
/// `SKEL_DEPTH`, or for an array longer than `SKEL_WIDTH`, an object is
/// represented by its identity (`Ref`, its heap address) instead of its
/// contents, which keeps skeletons small and is still exact: two skeletons are
/// equal only for the same structure down to the same objects.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Skel {
    Dyn,
    Num,
    Prim(Abs),
    Arr(usize, Vec<Skel>),
    Obj(Vec<(String, Skel)>),
    Clo(usize, Vec<Skel>),
    Ref(usize),
}

const SKEL_DEPTH: usize = 4;
const SKEL_WIDTH: usize = 16;

fn skel_of(heap: &Heap, v: &Abs, depth: usize) -> Skel {
    match v {
        Abs::Dyn(_) => Skel::Dyn,
        Abs::Num(_) => Skel::Num,
        Abs::Ref(p) if depth >= SKEL_DEPTH => Skel::Ref(*p),
        Abs::Ref(p) => match heap.get(p) {
            Some(HeapObj::Array(xs)) if xs.len() <= SKEL_WIDTH => {
                Skel::Arr(xs.len(), xs.iter().map(|x| skel_of(heap, x, depth + 1)).collect())
            }
            Some(o @ HeapObj::Object { props, .. }) if props.len() <= SKEL_WIDTH => {
                // Labeled by property key (and kind and attributes), so two
                // skeletons agree only on the same shape; the prototype last.
                let labels = obj_cell_labels(o);
                Skel::Obj(
                    labels.into_iter().zip(o.children()).map(|(k, x)| (k, skel_of(heap, x, depth + 1))).collect(),
                )
            }
            Some(o @ HeapObj::Closure { fid, captured, props, .. }) if captured.len() + props.len() <= SKEL_WIDTH => {
                Skel::Clo(*fid, o.children().into_iter().map(|x| skel_of(heap, x, depth + 1)).collect())
            }
            _ => Skel::Ref(*p),
        },
        other => Skel::Prim(other.clone()),
    }
}

/// Is `new` exactly `old` with more added: an array extended at the end, an
/// object with extra properties (the old ones unchanged)? (An accumulation,
/// as opposed to a structure that also shrank or changed.)
fn pure_growth(old: &HeapObj, new: &HeapObj) -> bool {
    match (old, new) {
        (HeapObj::Array(a), HeapObj::Array(b)) => b.len() > a.len() && b[..a.len()] == a[..],
        (HeapObj::Object { props: a, proto: pa, class: ca }, HeapObj::Object { props: b, proto: pb, class: cb }) => {
            pa == pb && ca == cb && b.len() > a.len() && a.iter().all(|p| b.contains(p))
        }
        (HeapObj::Builtin { kind: k1, data: a }, HeapObj::Builtin { kind: k2, data: b }) => {
            k1 == k2 && b.len() > a.len() && b.slice(0..a.len()) == a.to_vec()
        }
        _ => false,
    }
}

/// A label per `HeapObj::children` cell of an ordinary object: the property
/// key with its kind and attributes, then `[[Prototype]]`. Two objects with
/// equal label lists have the same shape, so their cells correspond.
fn obj_cell_labels(o: &HeapObj) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(props) = o.props() {
        for p in props {
            match p.val {
                PVal::Data(_) => out.push(format!("{}#{}", p.key, p.attrs)),
                PVal::Accessor { .. } => {
                    out.push(format!("get {}#{}", p.key, p.attrs));
                    out.push(format!("set {}#{}", p.key, p.attrs));
                }
            }
        }
    }
    // (The class rides on the prototype's label, so objects of different
    // classes never share a shape.)
    match o {
        HeapObj::Object { class: ObjClass::Arguments { strict, mapped }, .. } => {
            out.push(format!("[[Prototype]] Arguments {strict} {mapped}"))
        }
        _ => out.push("[[Prototype]]".to_string()),
    }
    out
}

fn skeleton_of(heap: &Heap, args: &[Abs]) -> Vec<Skel> {
    args.iter().map(|a| skel_of(heap, a, 0)).collect()
}

/// Is `new` an instance of `old`: everything static in `old` recurs in `new`
/// (numbers match any number), and a dynamic part of `old` matches anything?
fn skel_instance(old: &Skel, new: &Skel) -> bool {
    match (old, new) {
        (Skel::Dyn, _) => true,
        (Skel::Ref(a), Skel::Ref(b)) => a == b,
        (Skel::Num, Skel::Num) => true,
        (Skel::Prim(x), Skel::Prim(y)) => x == y,
        (Skel::Arr(n, xs), Skel::Arr(m, ys)) => n == m && skel_list_instance(xs, ys),
        (Skel::Obj(xs), Skel::Obj(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(u, v)| u.0 == v.0 && skel_instance(&u.1, &v.1))
        }
        (Skel::Clo(f, xs), Skel::Clo(g, ys)) => f == g && skel_list_instance(xs, ys),
        _ => false,
    }
}

fn skel_list_instance(old: &[Skel], new: &[Skel]) -> bool {
    old.len() == new.len() && old.iter().zip(new).all(|(o, n)| skel_instance(o, n))
}

/// Does a recursive call with argument skeletons `new` make static progress
/// over an activation entered with `old`: some argument moved to a different
/// static STRUCTURE (both arrays/objects/closures, neither an instance of the
/// other), like a walk into another AST node? A changed primitive (a flag, a
/// name) is not progress. Different argument counts count as progress (not the
/// same kind of call).
fn skel_progress(old: &[Skel], new: &[Skel]) -> bool {
    let structured = |k: &Skel| matches!(k, Skel::Arr(..) | Skel::Obj(..) | Skel::Clo(..) | Skel::Ref(_));
    old.len() != new.len()
        || old.iter().zip(new).any(|(o, n)| {
            structured(o) && structured(n) && !skel_instance(o, n) && !skel_instance(n, o)
        })
}

/// Does any value in the state (frames' locals and operand stacks, heap
/// fields) read the residual variable `id`?
fn state_reads_var(s: &State, id: usize) -> bool {
    let reads = |v: &Abs| matches!(v, Abs::Dyn(e) if rexpr_contains(e, &|x| matches!(x, RExpr::Var(w) if *w == id)));
    s.frames.iter().any(|f| f.values().any(&reads))
        || s.fns.values().any(&reads)
        || s.globals.values().any(|(v, _)| reads(v))
        || s.heap.values().any(|o| !o.holds_no_dyn() && o.children().into_iter().any(&reads))
}

/// Backward liveness of local slots over each function's bytecode. Slots are
/// read only by `Load` and written only by `Store` (captured-and-mutated
/// variables live in heap cells, reached through a `Load` of the cell). A
/// function containing a `try` gets `None` everywhere (all slots live), since a
/// `throw` can transfer to its catch from any instruction in the protected
/// region and that edge isn't modeled here.
fn compute_liveness(
    code: &[Instr],
    entries: &[usize],
    nslots: &[usize],
    has_try: &[bool],
    nargs_in: &[usize],
) -> Vec<Option<Vec<u64>>> {
    let mut live: Vec<Option<Vec<u64>>> = vec![None; code.len()];
    for fid in 0..entries.len() {
        if has_try[fid] {
            continue;
        }
        let lo = entries[fid];
        let hi = entries.get(fid + 1).copied().unwrap_or(code.len());
        let words = nslots[fid].div_ceil(64).max(1);
        for pc in lo..hi {
            live[pc] = Some(vec![0u64; words]);
        }
        let set = |v: &mut Vec<u64>, slot: usize| v[slot / 64] |= 1u64 << (slot % 64);
        let clear = |v: &mut Vec<u64>, slot: usize| v[slot / 64] &= !(1u64 << (slot % 64));
        let mut changed = true;
        while changed {
            changed = false;
            for pc in (lo..hi).rev() {
                let succs: [Option<usize>; 2] = match &code[pc] {
                    Instr::Jmp(t) => [Some(*t), None],
                    Instr::JmpIfFalsy(t) => [Some(*t), Some(pc + 1)],
                    Instr::Ret | Instr::Throw | Instr::RerunAtRuntime => [None, None],
                    _ => [Some(pc + 1), None],
                };
                let mut v = vec![0u64; words];
                for succ in succs.into_iter().flatten() {
                    if (lo..hi).contains(&succ) {
                        if let Some(sv) = &live[succ] {
                            for (w, x) in v.iter_mut().zip(sv) {
                                *w |= *x;
                            }
                        }
                    }
                }
                match &code[pc] {
                    // (Marking a cell final reads its slot: see `Stmt::FinalCell`.)
                    Instr::Load(slot) | Instr::FinalCell(slot) if *slot < nslots[fid] => set(&mut v, *slot),
                    Instr::Store(slot) if *slot < nslots[fid] => clear(&mut v, *slot),
                    // (The call made again reads its captures and arguments.)
                    Instr::RerunAtRuntime => {
                        for slot in 0..nargs_in[fid].min(nslots[fid]) {
                            set(&mut v, slot);
                        }
                    }
                    _ => {}
                }
                if live[pc].as_ref() != Some(&v) {
                    live[pc] = Some(v);
                    changed = true;
                }
            }
        }
    }
    live
}

/// For each function, the top-level functions (`PushFunc` targets) its code
/// names directly or through any function it names (`PushFunc` /
/// `MakeClosure` edges, transitively).
fn compute_fn_reach(entries: &[usize], code: &[Instr], nfuncs: usize) -> Vec<Vec<usize>> {
    use std::collections::BTreeSet;
    let mut edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); nfuncs];
    let mut pushes: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); nfuncs];
    for f in 0..nfuncs {
        let lo = entries[f];
        let hi = if f + 1 < nfuncs { entries[f + 1] } else { code.len() };
        for ins in &code[lo..hi] {
            match ins {
                Instr::PushFunc(g) => {
                    edges[f].insert(*g);
                    pushes[f].insert(*g);
                }
                Instr::MakeClosure(g, _) => {
                    edges[f].insert(*g);
                }
                _ => {}
            }
        }
    }
    (0..nfuncs)
        .map(|f| {
            let mut seen = BTreeSet::new();
            let mut stack = vec![f];
            let mut out = BTreeSet::new();
            while let Some(g) = stack.pop() {
                if seen.insert(g) {
                    out.extend(pushes[g].iter().copied());
                    stack.extend(edges[g].iter().copied());
                }
            }
            out.into_iter().collect()
        })
        .collect()
}

fn compute_recursive(entries: &[usize], code: &[Instr], nfuncs: usize) -> Vec<bool> {
    use std::collections::HashSet;
    let mut calls: Vec<HashSet<usize>> = vec![HashSet::new(); nfuncs];
    for f in 0..nfuncs {
        let lo = entries[f];
        let hi = if f + 1 < nfuncs { entries[f + 1] } else { code.len() };
        for ins in &code[lo..hi] {
            match ins {
                Instr::PushFunc(g) | Instr::MakeClosure(g, _) => {
                    calls[f].insert(*g);
                }
                _ => {}
            }
        }
    }
    let mut rec = vec![false; nfuncs];
    for f in 0..nfuncs {
        let mut stack: Vec<usize> = calls[f].iter().copied().collect();
        let mut seen = HashSet::new();
        while let Some(g) = stack.pop() {
            if g == f {
                rec[f] = true;
                break;
            }
            if seen.insert(g) {
                stack.extend(calls[g].iter().copied());
            }
        }
    }
    rec
}

/// What the whistle needs of a candidate state alone (see `whistle_given`).
pub struct JsCandFacts {
    /// `dynamically_controlled(cand)`.
    dynamic: bool,
    /// The data `heap_growth` counts in the candidate's heap: with less
    /// than `LOOP_GROWTH_LIMIT`, no earlier heap grew by that much into it.
    data: usize,
}

impl Client for Js {
    type CandFacts = JsCandFacts;
    fn cand_facts(&self, cand: &State) -> JsCandFacts {
        JsCandFacts { dynamic: self.dynamically_controlled(cand), data: heap_data(&cand.heap) }
    }
    fn whistle_given(&self, seen: &State, cand: &State, facts: &JsCandFacts) -> bool {
        self.whistle_with(seen, cand, facts, true)
    }
    /// The activation shape and the static values of the loop guards of its
    /// function, for a state with no pending join, no handler and no
    /// `yield` behind it whose guards are all static primitives (`None`
    /// otherwise). Two such states that differ fire no whistle: a guard
    /// with two static values is two bounded states (`loop_diverges`: no
    /// growth, the guard rule), and two values that are not one cannot join
    /// (`join_mergeable`). (`cand_class` leaves out a candidate that could
    /// fire otherwise.)
    fn whistle_class(&self, s: &State) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        if !s.pending_joins.is_empty() || !s.handlers.is_empty() || s.top().yields != 0 {
            return None;
        }
        let f = s.top();
        let guards = self.fn_guards.get(f.func)?;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (s.frames.len(), f.func, f.pc, f.locals.len()).hash(&mut h);
        for (slot, v) in f.locals.iter().enumerate() {
            if !guards.get(slot).copied().unwrap_or(false) {
                continue;
            }
            match v {
                Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef | Abs::Null => (slot, v).hash(&mut h),
                _ => return None,
            }
        }
        Some(h.finish())
    }
    /// `whistle_class(cand)`, unless it fires against any state (a dynamic
    /// loop), may have grown enough data since one, or may be a loop only
    /// its counters change (see `loop_diverges`).
    fn cand_class(&self, cand: &State, facts: &JsCandFacts) -> Option<u64> {
        let counters = self.loop_counters.get(cand.top().pc).is_some_and(|c| !c.is_empty());
        if facts.dynamic || facts.data >= LOOP_GROWTH_LIMIT || (cand.branched_since_head && counters) {
            return None;
        }
        self.whistle_class(cand)
    }

    type State = State;
    type Key = State;
    type Point = Vec<usize>;
    type Op = Op;
    type Cond = Cond;

    fn key(&self, s: &State) -> State {
        // Memoize UP TO HEAP ISOMORPHISM: two states whose reachable heaps have the
        // same shape but different concrete addresses (or differ only by unreachable
        // garbage) are behaviorally identical and must share a residual block. A raw
        // address comparison treats them as distinct, so a loop that allocates fresh
        // objects each iteration (e.g. a partial-evaluator-in-the-subset building
        // code, where the input constant `["rin"]` drifts in and out of the live set)
        // never memo-ties and unrolls forever. Canonicalizing addresses by
        // reachability order — and dropping unreachable objects — makes those
        // isomorphic states equal keys, so the loop ties.
        canonicalize_state(s)
    }
    fn point(&self, s: &State) -> Vec<usize> {
        s.frames.iter().map(|f| f.pc).collect()
    }

    fn step(&self, s: &mut State, out: &mut Vec<Op>, at_entry: bool) -> Step<Self> {
        // Facts follow the ops each step emits (an assigned variable's value
        // is its expression's) and the branch each arm took.
        let n0 = out.len();
        // (A straight-line probe stops all its paths once one branched.)
        if self.straight_probe.get() && self.straight_failed.get() {
            return Step::Halt;
        }
        self.guard_choices(s, out);
        let r = self.step_inner(s, out, at_entry);
        if self.straight_probe.get() && matches!(r, Step::Branch { .. }) {
            self.straight_failed.set(true);
            return Step::Halt;
        }
        match r {
            Step::Continue => {
                self.track_defs(s, &out[n0..]);
                Step::Continue
            }
            Step::Jump(mut next) => {
                self.track_defs(&mut next, &out[n0..]);
                next.prune_facts();
                Step::Jump(next)
            }
            Step::Branch { cond, mut t, mut f } => {
                self.track_defs(&mut t, &out[n0..]);
                self.track_defs(&mut f, &out[n0..]);
                let Cond::Falsy(r) = &cond;
                if !self.facts_off && !env_flag!("PE_NO_LEARN") {
                    crate::facts::learn(&mut t.facts, r, false, TYPED_INTRINSICS);
                    crate::facts::learn(&mut f.facts, r, true, TYPED_INTRINSICS);
                }
                t.prune_facts();
                f.prune_facts();
                Step::Branch { cond, t, f }
            }
            Step::Halt => Step::Halt,
        }
    }

    fn whistle(&self, seen: &State, cand: &State) -> bool {
        // Generalize a loop either when its CONTROL is dynamic (the original
        // criterion) or when its DATA is growing unboundedly (`seen` embeds into
        // `cand`). The growth case is what lets a data loop with a STATIC dispatch
        // condition — an interpreter whose `pc` stays static while the tape/acc
        // grows — residualize (stabilizing the data) while keeping the dispatch
        // static, instead of unrolling forever.
        // (A loop that went around a runtime `yield` since `seen` continues
        // only if the consumer resumes it: runtime control, like a dynamic
        // condition.)
        let facts = self.cand_facts(cand);
        self.whistle_with(seen, cand, &facts, false)
    }

    fn generalize(&self, seen: &State, from: &State, out: &mut Vec<Op>) -> State {
        self.generalize_inner(seen, from, out)
    }
}

impl Js {
    /// `whistle(seen, cand)`, given what it needs of `cand` alone (and,
    /// with `differ`, that the two differ).
    fn whistle_with(&self, seen: &State, cand: &State, facts: &JsCandFacts, differ: bool) -> bool {
        let yielded = seen.frames.len() == cand.frames.len() && seen.top().yields != cand.top().yields;
        let fired = (differ || seen != cand) && (yielded || facts.dynamic || self.loop_diverges(seen, cand, facts.data) || self.join_mergeable(seen, cand));
        if fired && env_flag!("FACTS_DEBUG") {
            eprintln!("[FACTS] pc={} same_but_facts={} seen={:?}\n        cand={:?}", cand.top().pc, same_but_facts(seen, cand), seen.facts, cand.facts);
        }
        if fired && env_flag!("WHISTLE_DEBUG") {
            eprintln!(
                "[WHISTLE] pc={} dyn_ctl={} diverges={} instr={:?}",
                cand.top().pc,
                self.dynamically_controlled(cand),
                self.loop_diverges(seen, cand, facts.data),
                self.code.get(cand.top().pc)
            );
        }
        fired
    }
}

impl Js {
    fn step_inner(&self, s: &mut State, out: &mut Vec<Op>, at_entry: bool) -> Step<Js> {
        // Resource guard: bound the number of residual blocks so a
        // branch-exploding program fails with a clear refusal instead of
        // exhausting memory. Block count (not raw step count) is the bound,
        // because each block memoizes a full `State`/heap snapshot — that is
        // where the memory goes. (Not a soundness mechanism; see
        // `SPEC_BLOCK_BUDGET`.)
        self.spec_steps.set(self.spec_steps.get() + 1);
        if at_entry {
            self.spec_blocks.set(self.spec_blocks.get() + 1);
            if env_flag!("BUDGET_DEBUG") {
                *self.block_hist.borrow_mut().entry((s.top().func, s.top().pc)).or_insert(0) += 1;
            }
            let accum = self.spec_weight.get() + s.weight();
            self.spec_weight.set(accum);
            if accum > self.spec_budget {
                if env_flag!("BUDGET_DEBUG") {
                    let names: Vec<String> = s.frames.iter().map(|f| format!("{}{}", self.names[f.func], if f.dyn_ctl { "*" } else { "" })).collect();
                    eprintln!("[BUDGET] depth={} frames: {}", s.frames.len(), names.join(" > "));
                    for f in s.frames.iter().rev().take(6) {
                        eprintln!("  {} skel: {:?}", self.names[f.func], f.entry_skel);
                    }
                    let h = self.block_hist.borrow();
                    let mut v: Vec<_> = h.iter().collect();
                    v.sort_by(|a, b| b.1.cmp(a.1));
                    eprintln!("  blocks={} weight-per-block={}", self.spec_blocks.get(), accum / self.spec_blocks.get().max(1));
                    for ((f, pc), n) in v.iter().take(12) {
                        eprintln!("  {n:>7} entries at {}:pc{} {:?}", self.names[*f], pc, self.code.get(*pc));
                    }
                }
                let budget = self.spec_budget;
                panic!(
                    "specialization budget exceeded ({budget} residual-expression nodes): the \
                     program drives the partial evaluator into runaway (branch-exploding) \
                     residual growth"
                );
            }
        }
        let pc = s.top().pc;
        // The else-arm of an `if` with no `else` STARTS at the join pc rather than
        // jumping to it, so consume any pending join for the current pc here at
        // block entry (the then-arm consumed its copy in `jump_to`). Otherwise the
        // stale marker persists and, inside a loop, keeps the state from ever
        // memo-tying. Only at a real block boundary (`at_entry`).
        if at_entry && s.pending_joins.last().map(|j| j.end) == Some(pc) {
            self.consume_pending_joins(s, pc, out);
        }
        // (Passing a loop head starts a new iteration.)
        if self.loop_head[pc] {
            s.branched_since_head = false;
        }
        // Straight-line code reaching a pending join (the fall-through path
        // of an `if` reaching the target of a `continue` in it): a block
        // boundary there, where the paths merge.
        if !at_entry && s.pending_joins.last().is_some_and(|j| j.end == pc && j.depth == s.frames.len()) {
            return self.jump_to(pc.wrapping_sub(1), pc, s, out);
        }
        // The foldability probe only needs to learn *whether* the region taints;
        // once it has, stop immediately instead of specializing the rest.
        if self.probing.get() && self.try_taint.get() {
            return Step::Halt;
        }
        // A bounded sub-specialization (a residual `try`'s body/catch, or the
        // foldability probe) stops when it reaches its region's end pc.
        if s.frames.len() == 1 {
            if self.halt_at.borrow().last() == Some(&pc) {
                // For a real residual-try sub-program (not the throwaway probe),
                // write any locals the body/catch modified back to their stable
                // variables so the continuation after the `try` observes them.
                if !self.probing.get() {
                    let slots: Vec<usize> = (0..s.top().locals.len()).collect();
                    self.materialize(s, &slots, out);
                }
                return Step::Halt;
            }
        }
        if env_flag!("JS_TRACE") {
            use std::sync::atomic::{AtomicU64, Ordering};
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            if n % 1_000_000 == 0 {
                eprintln!(
                    "step {n}: pc={pc} func={} depth={} heap={}",
                    s.top().func,
                    s.frames.len(),
                    s.heap.len()
                );
            }
        }
        // (A leader this block reached by a jump that went on in it: see
        // `jump_to`.)
        let passed = self.passed_leader.replace(None) == Some(pc);
        if !at_entry && self.leaders[pc] && !passed {
            return self.jump_to(pc.wrapping_sub(1), pc, s, out);
        }

        match &self.code[pc] {
            Instr::PushNum(n) => self.push(s, Abs::Num(*n)),
            Instr::PushStr(st) => self.push(s, Abs::Str(st.clone())),
            Instr::PushBigInt(d) => self.push(s, Abs::Dyn(RExpr::BigInt(d.clone()))),
            Instr::MarkClass => {
                if let Some(Abs::Ref(c)) = s.top().ostack.last().cloned() {
                    if matches!(s.heap.get(&c), Some(HeapObj::Closure { fid, .. }) if self.fn_class_source[*fid].is_some()) {
                        if let Some(objs) = class_objects(&s.heap, c) {
                            self.class_snapshots.borrow_mut().insert(c, objs);
                        }
                    }
                }
                self.advance(s)
            }
            // A function run as is: made here, at runtime.
            Instr::PushVerbatim(t, g) => {
                let dst = self.aux_var(47, pc, 0);
                self.emit_temp(s, dst, RExpr::Verbatim(t.clone(), g.clone()), pc, out);
                self.push(s, Abs::Dyn(RExpr::Var(dst)))
            }
            Instr::PushBool(b) => self.push(s, Abs::Bool(*b)),
            Instr::PushUndef => self.push(s, Abs::Undef),
            Instr::PushNull => self.push(s, Abs::Null),
            Instr::PushThis => {
                // Sloppy-mode code sees the global object for an undefined or
                // null `this` (`OrdinaryCallBindThis`).
                let t = s.top().this.clone();
                let t = match t {
                    Abs::Undef | Abs::Null if !self.fn_strict[s.top().func] => {
                        Abs::Dyn(RExpr::Global("globalThis".to_string()))
                    }
                    t => t,
                };
                self.push(s, t)
            }
            Instr::PushGlobal(name) => {
                // (A fold that relies on a built-in global being the standard
                // one checks `pristine` itself.)
                let v = match s.globals.get(name) {
                    Some((v, _)) => v.clone(),
                    None => Abs::Dyn(RExpr::Global(name.clone())),
                };
                self.push(s, v)
            }
            // A native `finally` region: only in a residual generator body
            // (generators with a `try` are never inlined), where it is a
            // residual `try { } finally { }`.
            Instr::TryFinally { body_end, end } => {
                if !(s.frames.len() == 1 && self.in_residual_body.get()) {
                    panic!("internal: a native `finally` region outside a residual generator body");
                }
                self.residualize_try_finally(s, *body_end, *end, out)
            }
            Instr::PushHandler { catch_pc, exc_slot, body_end, end } => {
                let frame_depth = s.frames.len();
                let ostack_depth = s.top().ostack.len();
                let handler = Handler {
                    catch_pc: *catch_pc,
                    exc_slot: *exc_slot,
                    frame_depth,
                    ostack_depth,
                };
                // Decide whether the try body fully specializes (model `throw` as
                // control flow, exceptions vanish) or must residualize a runtime
                // `try`/`catch` (the body has a may-throw residual op). The probe
                // re-specializes the region; if it would trip the soundness guard,
                // residualize. (Already inside a probe: just push and continue.)
                if self.probing.get() || self.try_folds(s, &handler, *body_end, *end) {
                    s.handlers.push(handler);
                    self.advance(s)
                } else {
                    self.residualize_try(s, *catch_pc, *exc_slot, *body_end, *end, out)
                }
            }
            Instr::PopHandler => {
                s.handlers.pop();
                self.advance(s)
            }
            Instr::Throw => {
                let v = s.top_mut().ostack.pop().unwrap();
                self.do_throw(s, v, out)
            }
            Instr::NewRegExp { source, flags } => {

                let r = s.alloc(HeapObj::Builtin {
                    kind: "RegExp".into(),
                    data: vec![Abs::Str(source.clone()), Abs::Str(flags.clone()), Abs::Num(JsNum::int(0))].into(),
                });
                self.creation_pc.borrow_mut().insert(r, pc);
                self.push(s, Abs::Ref(r))
            }
            Instr::Await => {
                let v = s.top_mut().ostack.pop().unwrap();
                // Async functions are never inlined (see `do_call`): `await`
                // only runs in an async function's own body, emitted as a
                // residual async function (or as an async entry `main`).
                if !(s.frames.len() == 1 && self.is_async[s.top().func]) {
                    panic!("internal: `await` outside an async function's own residual body");
                }
                // Other code runs before it settles: like a call of unknown
                // code, and a point of runtime control (see `whistle`).
                self.sync_globals(s, true, out);
                self.forbid_residual_in_try(s, "an await");
                self.freeze_before_opaque_call(s, pc, out);
                let fids = self.runtime_reachable_fns(false);
                self.forget_fns(s, &fids, out);
                let mut escaped = std::collections::HashSet::new();
                let e = self.operand_rexpr(s, &v, &mut escaped, out);
                let dst = Js::opaque_call_var(pc);
                self.emit_temp(s, dst, RExpr::Await(Box::new(e)), pc, out);
                s.top_mut().yields += 1;
                self.push(s, Abs::Dyn(RExpr::Var(dst)))
            }
            Instr::Yield => {
                let v = s.top_mut().ostack.pop().unwrap();
                // In a residual generator function's own body: a runtime
                // `yield` (the consumer runs, then resumes with a value).
                if s.top().generator == rc_undef() && s.frames.len() == 1 && self.in_residual_body.get() {
                    self.sync_globals(s, true, out);
                    self.forbid_residual_in_try(s, "a yield");
                    self.freeze_before_opaque_call(s, pc, out);
                    let fids = self.runtime_reachable_fns(false);
                    self.forget_fns(s, &fids, out);
                    let mut escaped = std::collections::HashSet::new();
                    let e = self.operand_rexpr(s, &v, &mut escaped, out);
                    let dst = Js::opaque_call_var(pc);
                    self.emit_temp(s, dst, RExpr::Yield(Box::new(e)), pc, out);
                    s.top_mut().yields += 1;
                    return self.push(s, Abs::Dyn(RExpr::Var(dst)));
                }
                let Abs::Ref(g) = (*s.top().generator).clone() else {
                    panic!("`yield` outside a running generator activation");
                };
                let depth = s.frames.len();
                if s.handlers.iter().any(|h| h.frame_depth >= depth) {
                    panic!("`yield` inside `try` is not supported yet");
                }
                // Suspend: the activation goes back into its generator object
                // (resuming after the `yield`, where `next(v)` pushes `v`).
                let mut f = s.frames.pop().unwrap();
                f.pc += 1;
                f.generator = rc_undef();
                if let Some(HeapObj::Generator { frame, state, .. }) = s.heap.get_mut(&g) {
                    *frame = Some(Box::new(f));
                    *state = GEN_SUSPENDED;
                }
                let r = self.iter_result(s, v, false, pc);
                s.top_mut().ostack.push(r);
                Step::Continue
            }
            Instr::Load(slot) => {
                let v = s.top().locals[*slot].clone();
                self.push(s, v)
            }
            Instr::Store(slot) => {
                let v = s.top_mut().ostack.pop().unwrap();
                // Two reasons to commit a top-frame store as a residual assignment
                // in program order (then read the slot back as that var):
                //  1. eager_stores: inside a residual `try`, the write must commit
                //     before any following may-throw op.
                //  2. a may-throw RHS (`x = a.b`, `x = a[i]` with a runtime/null
                //     base): the read happens *at the assignment* in the original,
                //     so its potential exception must be emitted there. Otherwise a
                //     dead store (`x` never read) drops the throw entirely, and a
                //     conditionally/late-read store delays it past intervening
                //     effects — both observable divergences. Emitting the whole RHS
                //     (not the inner access) keeps short-circuiting intact.
                let throws = matches!(&v, Abs::Dyn(e) if self.throws_in(s, e));
                let eager = self.eager_stores.get() && s.frames.len() == 1;
                //  3. a LARGE dynamic RHS: binding it once keeps every later use of
                //     the slot from copying the whole expression (copies multiply,
                //     exponentially when a function re-reads values it built).
                let large = matches!(&v, Abs::Dyn(e) if !rexpr_is_atom(e) && rexpr_weight(e) > LET_WEIGHT);
                if eager || throws || large {
                    // A may-throw store inside a source `try` must mark that try
                    // un-foldable (so it is residualized and the exception is
                    // caught at runtime); without this the emitted throw escapes
                    // the catch (an over-throw). `forbid_residual_in_try` taints
                    // the foldability probe; on the residualized path the handler
                    // set is empty, so this is a no-op there.
                    if throws {
                        self.forbid_residual_in_try(s, "a may-throw store");
                    }
                    let func = s.top().func;
                    let id = self.stable_id(func, *slot);
                    let heap = s.heap.clone();
                    let expr = self.materialize_value(&v, &heap, out);
                    // Reassigning this slot rebinds its residual var `id`. Any
                    // operand still on the stack that reads `id` must be snapshotted
                    // to its pre-reassignment value first: in `a[i]` where `i`
                    // mutates `a` (`a0[a0--]`), the base `a` was evaluated to
                    // `Var(id)` and pushed before `i` ran, so without this it would
                    // read the post-mutation value. (Unlike `freeze_readers`, a bare
                    // `Var(id)` IS frozen here — it is exactly the stale reference.)
                    // Every other live reader of `id`, anywhere in the state, is
                    // frozen too (see `freeze_refs_to`).
                    let fi = s.frames.len() - 1;
                    self.freeze_refs_to(s, &[id], &[(fi, *slot)], &[], pc, out);
                    out.push(Op::Assign { var: id, expr });
                    s.top_mut().locals[*slot] = Abs::Dyn(RExpr::Var(id));
                } else {
                    s.top_mut().locals[*slot] = v;
                }
                self.advance(s)
            }
            Instr::Snapshot => {
                let v = s.top_mut().ostack.pop().unwrap();
                // A dynamic value is bound to a stable temp so it survives a
                // following store unchanged; a static value needs no snapshot.
                let v = if let Abs::Dyn(expr) = v {
                    let dst = Js::snapshot_var(pc);
                    self.emit_temp(s, dst, expr, pc, out);
                    Abs::Dyn(RExpr::Var(dst))
                } else {
                    v
                };
                self.push(s, v)
            }
            Instr::FinalCell(slot) => {
                if let Abs::Ref(a) = s.top().locals[*slot] {
                    if let Some(HeapObj::Object { props, class: class @ ObjClass::Ordinary, .. }) = s.heap.get_mut(&a) {
                        if props.len() == 1 && props[0].key == "value" {
                            *class = ObjClass::FinalCell { made: None };
                        }
                    }
                }
                self.advance(s)
            }
            Instr::AssumeType(slot, mask) => {
                // What the variable's value is known to be (a residual
                // variable's facts; a static value already is what it is).
                if let Abs::Dyn(RExpr::Var(v)) = &s.top().locals[*slot] {
                    let v = *v;
                    let mut i = s.facts.get(&v).cloned().unwrap_or_else(Info::top);
                    i.types &= *mask;
                    if !i.is_top() {
                        s.facts.insert(v, i);
                    }
                }
                self.advance(s)
            }
            Instr::Pop => {
                let v = s.top_mut().ostack.pop().unwrap();
                // A discarded expression that can throw (e.g. `undefined.length;`
                // as a statement) must still run for effect, in program order, or
                // the residual would silently skip the exception the original
                // raises. A discarded value that cannot throw is dropped as before.
                // (A conversion of a value of unknown type counts everywhere,
                // not only inside a try: `-v;` throws for a Symbol and runs an
                // object's `valueOf`, and nothing else would evaluate it.)
                if let Abs::Dyn(rexpr) = &v {
                    if self.throws(rexpr) || self.converts_unknown_in(s, rexpr) {
                        self.forbid_residual_in_try(s, "a discarded may-throw expression");
                        let dst = Js::discard_var(pc);
                        out.push(Op::Eval { dst, expr: rexpr.clone() });
                    } else if coerces_object(rexpr, &|x| self.known_object(x)) {
                        // (Converting an object runs its `valueOf`/`toString`.)
                        self.forbid_residual_in_try(s, "a discarded object conversion");
                        out.push(Op::Effect(rexpr.clone()));
                    }
                }
                self.advance(s)
            }
            Instr::Dup => {
                let v = s.top().ostack.last().cloned().expect("Dup on empty stack");
                self.push(s, v)
            }
            Instr::Bin(op) => {
                // `===` / `!==` of a choice and a static value: of each side.
                if matches!(op, Bop::Eq | Bop::Ne) {
                    if let Some(r) = self.compare_choice(s, *op == Bop::Ne, true, out) {
                        return self.push(s, r);
                    }
                }
                let b = s.top_mut().ostack.pop().unwrap();
                let a = s.top_mut().ostack.pop().unwrap();
                // First try to fold with full JS coercion over static operands
                // (`ToPrimitive`/`ToNumber`/`ToString`): this collapses the
                // coercion soup that obfuscators like JSFuck are built from
                // (`+[]` → 0, `[]+[]` → "", `![]+[]` → "false", ...).
                if let Some(folded) = self.try_fold_bin_coerced(s, *op, &a, &b) {
                    return self.push(s, folded);
                }
                // Strict (in)equality with an object is identity: decided here
                // when the other side is static, without escaping either.
                if matches!(op, Bop::Eq | Bop::Ne)
                    && (matches!(a, Abs::Ref(_)) || matches!(b, Abs::Ref(_)))
                    && !a.is_dynamic()
                    && !b.is_dynamic()
                {
                    let eq = static_strict_eq(&a, &b);
                    return self.push(s, Abs::Bool(if *op == Bop::Eq { eq } else { !eq }));
                }
                // A modeled object that never escaped has no runtime
                // identity: no runtime value is it.
                if matches!(op, Bop::Eq | Bop::Ne) {
                    // (An object or array a literal in the code made: a
                    // function's object or prototype has a runtime identity
                    // of its own.)
                    let fresh = |v: &Abs| match v {
                        Abs::Ref(a) => {
                            !s.escaped.contains(a)
                                && matches!(s.heap.get(a), Some(HeapObj::Object { .. } | HeapObj::Array(_)))
                                && self.creation_pc.borrow().get(a).is_some_and(|pc| *pc < self.code.len() && matches!(self.code[*pc], Instr::NewObject(_) | Instr::NewArray(_)))
                        }
                        _ => false,
                    };
                    if (fresh(&a) && b.is_dynamic()) || (fresh(&b) && a.is_dynamic()) {
                        let (other, _) = if a.is_dynamic() { (&a, &b) } else { (&b, &a) };
                        self.keep_effects(s, &[other], pc, out);
                        return self.push(s, Abs::Bool(*op == Bop::Ne));
                    }
                }
                // An unmodified built-in function or namespace object is no
                // primitive: strictly unequal to every one.
                if matches!(op, Bop::Eq | Bop::Ne) {
                    let builtin_obj = |v: &Abs| self.builtin_object(v);
                    let primitive = |v: &Abs| matches!(v, Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef | Abs::Null);
                    if (builtin_obj(&a) && primitive(&b)) || (primitive(&a) && builtin_obj(&b)) {
                        return self.push(s, Abs::Bool(*op == Bop::Ne));
                    }
                }
                // Converting an object whose `valueOf`/`toString` is the
                // program's own runs that code: the operator is a runtime call,
                // in program order (strict equality converts nothing).
                if !matches!(op, Bop::Eq | Bop::Ne) && (self.user_conversion(s, &a) || self.user_conversion(s, &b)) {
                    let mut escaped = std::collections::HashSet::new();
                    let ar = self.operand_rexpr(s, &a, &mut escaped, out);
                    let br = self.operand_rexpr(s, &b, &mut escaped, out);
                    let r = self.runtime_eval(s, RExpr::Bin(*op, Box::new(ar), Box::new(br)), pc, out);
                    return self.push(s, r);
                }
                // `(c ? "x" : "y") === "x"`: a test of `c` itself.
                if matches!(op, Bop::Eq | Bop::Ne) {
                    let choice = |v: &Abs| match v {
                        Abs::Dyn(RExpr::Opaque(o, xs)) if o == "?:" && xs.len() == 3 => {
                            let (x, y) = (Abs::from_const_rexpr(&xs[1])?, Abs::from_const_rexpr(&xs[2])?);
                            Some((xs[0].clone(), x, y))
                        }
                        _ => None,
                    };
                    let (ch, k) = match (choice(&a), choice(&b)) {
                        (Some(ch), None) if !b.is_dynamic() && !matches!(b, Abs::Ref(_)) => (Some(ch), b.clone()),
                        (None, Some(ch)) if !a.is_dynamic() && !matches!(a, Abs::Ref(_)) => (Some(ch), a.clone()),
                        _ => (None, Abs::Undef),
                    };
                    if let Some((c, x, y)) = ch {
                        let (rx, ry) = (static_strict_eq(&x, &k), static_strict_eq(&y, &k));
                        let (rx, ry) = if *op == Bop::Eq { (rx, ry) } else { (!rx, !ry) };
                        let v = match (rx, ry) {
                            (true, true) => Abs::Bool(true),
                            (false, false) => Abs::Bool(false),
                            (true, false) => Abs::Dyn(RExpr::Opaque("!".into(), vec![RExpr::Opaque("!".into(), vec![c])])),
                            (false, true) => Abs::Dyn(RExpr::Opaque("!".into(), vec![c])),
                        };
                        let v = match v {
                            // (`!!c` is `c` when `c` is a boolean already.)
                            Abs::Dyn(RExpr::Opaque(n, xs)) if n == "!" && matches!(&xs[0], RExpr::Opaque(m, ys) if m == "!" && rexpr_typeof(&ys[0]) == Some("boolean")) => {
                                let RExpr::Opaque(_, ys) = &xs[0] else { unreachable!() };
                                Abs::Dyn(ys[0].clone())
                            }
                            v => v,
                        };
                        return self.push(s, v);
                    }
                }
                // Decided by what the path knows of the operands.
                if let Some(v) = self.decide_bin(s, *op, &a, &b) {
                    self.keep_effects(s, &[&a, &b], pc, out);
                    return self.push(s, v);
                }
                // Otherwise a heap object reaching a primitive context escapes to
                // a residual reference and the operator residualizes.
                let a = self.escape_if_ref(s, a, out);
                let b = self.escape_if_ref(s, b, out);
                let r = Js::eval_bin(*op, &a, &b);
                self.push(s, r)
            }
            Instr::NewObject(keys) => {
                let n = keys.len();
                let base = s.top().ostack.len() - n;
                let vals: Vec<Abs> = s.top_mut().ostack.split_off(base);
                let vals = self.emit_maythrow_elems(s, pc, vals, out);
                // A repeated key keeps its first position with the last value.
                let mut props: Vec<Prop> = Vec::with_capacity(n);
                for (k, v) in keys.iter().cloned().zip(vals) {
                    match props.iter_mut().find(|p| p.key == k) {
                        Some(p) => p.val = PVal::Data(v),
                        None => props.push(Prop::data(k, v)),
                    }
                }
                let addr = s.alloc(HeapObj::object(props));
                self.creation_pc.borrow_mut().insert(addr, pc);
                if self.force_escape_all.get() || self.escape_at_creation.borrow().contains(&pc) {
                    let r = self.escape(s, addr, &mut std::collections::HashSet::new(), out);
                    return self.push(s, Abs::Dyn(r));
                }
                self.push(s, Abs::Ref(addr))
            }
            Instr::NewArray(n) => {
                let base = s.top().ostack.len() - *n;
                let vals: Vec<Abs> = s.top_mut().ostack.split_off(base);
                let vals = self.emit_maythrow_elems(s, pc, vals, out);
                let addr = s.alloc(HeapObj::Array(ArrayObj::from(vals)));
                self.creation_pc.borrow_mut().insert(addr, pc);
                if self.force_escape_all.get() || self.escape_at_creation.borrow().contains(&pc) {
                    let r = self.escape(s, addr, &mut std::collections::HashSet::new(), out);
                    return self.push(s, Abs::Dyn(r));
                }
                self.push(s, Abs::Ref(addr))
            }
            Instr::GetProp(k) => {
                // A choice of objects: the property of each, chosen.
                if let Some(c) = Js::choice_at(s, 0) {
                    if let Some(r) = self.choice_read(s, c, k) {
                        if let Some(v) = self.build_choice_read(s, r) {
                            s.top_mut().ostack.pop();
                            return self.push(s, v);
                        }
                    }
                    self.escape_choice_at(s, 0, out);
                }
                let o = s.top_mut().ostack.pop().unwrap();
                // A well-known symbol's `description` (`Symbol.iterator`).
                if k == "description" && self.well_known_symbol(&o).is_some() {
                    let name = self.well_known_symbol(&o).unwrap();
                    return self.push(s, Abs::Str(format!("Symbol.{name}")));
                }
                // `globalThis.x` for a tracked global `x` (a script's lexical
                // global is no property).
                if is_global_object(&o) && !self.is_lexical_global(k) {
                    if let Some((v, _)) = s.globals.get(k) {
                        let v = v.clone();
                        return self.push(s, v);
                    }
                    // `global.__optimize`: the intrinsic the environment
                    // defines (a data property of the global object).
                    if self.intrinsics.contains(&k.as_str()) {
                        return self.push(s, Abs::Dyn(RExpr::Global(k.clone())));
                    }
                }
                // A property of a frozen object the path knows.
                if let Abs::Dyn(RExpr::Var(v)) = &o {
                    if let Some(e) = s.facts.get(v).and_then(|i| i.fixed.iter().find(|(pk, _)| pk == k).map(|(_, e)| e.clone())) {
                        let val = Abs::from_const_rexpr(&e).unwrap_or(Abs::Dyn(e));
                        return self.push(s, val);
                    }
                    // A data property the path knows something of (nothing
                    // has changed it since): its constant, or read with what
                    // is known.
                    let known = s.facts.get(v).and_then(|i| i.props.iter().find(|(pk, _)| pk == k).map(|(_, pi)| pi.clone()));
                    if let Some(c) = known.as_ref().and_then(|pi| pi.eq.as_ref()).and_then(Abs::from_const_rexpr) {
                        return self.push(s, c);
                    }
                    // (React's props, read-only: read once.)
                    if let Some(val) = self.react.as_ref().and_then(|_| self.react_props_read(s, *v, k, known.clone(), pc, out)) {
                        return self.push(s, val);
                    }
                    if let Some(pi) = known {
                        let t = self.aux_var(52, pc, *v);
                        let read = RExpr::Get(Box::new(RExpr::Var(*v)), k.clone());
                        self.declared_types.borrow_mut().insert(t, (read.clone(), pi));
                        self.emit_temp(s, t, read, pc, out);
                        return self.push(s, Abs::Dyn(RExpr::Var(t)));
                    }
                }
                // `Object.prototype.m` (pristine): the modeled intrinsic.
                if let Abs::Dyn(RExpr::Get(base, p)) = &o {
                    if p == "prototype"
                        && matches!(&**base, RExpr::Global(g) if g == "Object")
                        && MODELED_OBJECT_PROTO_METHODS.contains(&k.as_str())
                        && self.pristine("Object")
                    {
                        let b = s.alloc(HeapObj::Builtin { kind: format!("Object.prototype.{k}"), data: vec![].into() });
                        return self.push(s, Abs::Ref(b));
                    }
                }
                // `.call` / `.apply` of an intrinsic method value.
                if let Abs::Ref(a) = &o {
                    if let HeapObj::Builtin { kind, .. } = &s.heap[a] {
                        if intrinsic_method_expr(kind).is_some() && (k == "call" || k == "apply") && self.pristine("Function") {
                            let b = s.alloc(HeapObj::Builtin { kind: format!("Function.prototype.{k}"), data: vec![].into() });
                            return self.push(s, Abs::Ref(b));
                        }
                        // Any other property of an intrinsic function value
                        // (`bind`, `name`, `length`, ...): read at runtime from
                        // the intrinsic itself (it is no modeled instance with
                        // bound methods).
                        if let Some(f) = intrinsic_method_expr(kind) {
                            return self.push(s, Abs::Dyn(RExpr::Get(Box::new(f), k.clone())));
                        }
                    }
                }
                // A module handle's member; a modeled element's type, key, ref
                // or props (see `react`).
                if let Abs::Ref(addr) = &o {
                    let addr = *addr;
                    match &s.heap[&addr] {
                        HeapObj::Builtin { kind, .. } if kind == react::MODULE => {
                            let v = self.module_member(s, addr, k, pc, out);
                            return self.push(s, v);
                        }
                        HeapObj::Builtin { kind, .. } if kind == react::CONTEXT => {
                            let v = self.context_member(s, addr, k);
                            return self.push(s, v);
                        }
                        HeapObj::Builtin { kind, .. } if kind == react::ELEMENT => {
                            if let Some(v) = Js::element_member(&s.heap, addr, k) {
                                return self.push(s, v);
                            }
                            if k == "props" {
                                if let Some(v) = self.element_props(s, addr, pc, out) {
                                    return self.push(s, v);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // A property the abstract heap can't serve (an array method like
                // `.slice`, or anything on a function value such as `.prototype`)
                // makes the value escape to a residual variable; the access then
                // passes through as `base.key`. Object fields and array `.length`
                // stay modeled. A modeled built-in instance yields a bound method
                // (itself a built-in value) so the following call can fold.
                if let Abs::Ref(addr) = &o {
                    let addr = *addr;
                    // A function's `prototype` object is created on first use.
                    if k == "prototype" {
                        self.ensure_prototype(s, addr);
                    }
                    let needs_escape = match &s.heap[&addr] {
                        HeapObj::Choice { .. } | HeapObj::Log { .. } => true,
                        // A generator's `next`/`return`/`throw`.
                        HeapObj::Generator { .. } if matches!(k.as_str(), "next" | "return" | "throw") => {
                            let b = s.alloc(HeapObj::Builtin { kind: format!("Generator.prototype.{k}"), data: vec![].into() });
                            return self.push(s, Abs::Ref(b));
                        }
                        HeapObj::Generator { .. } => match lookup_prop(&s.heap, addr, k) {
                            Found::Missing => return self.push(s, Abs::Undef),
                            _ => true,
                        },
                        // An array's own named property (a match's `index`, ...).
                        HeapObj::Array(a) if a.props.iter().any(|p| p.key == *k && matches!(p.val, PVal::Data(_))) => {
                            let v = match &a.props.iter().find(|p| p.key == *k).unwrap().val {
                                PVal::Data(v) => v.clone(),
                                _ => unreachable!(),
                            };
                            return self.push(s, v);
                        }
                        HeapObj::Array(_) => {
                            // `length` stays modeled. The mutating accessors we
                            // model (`pop`, `shift`) become a bound-array-method
                            // marker so the call site can fold them on a static
                            // array (keeps a worklist-driven loop static — the
                            // self-application memo driver). Anything else escapes.
                            if matches!(k.as_str(), "pop" | "shift") && self.pristine("Array") {
                                let baddr = s.alloc(HeapObj::Builtin {
                                    kind: format!("Array.{k}"),
                                    data: vec![Abs::Ref(addr)].into(),
                                });
                                return self.push(s, Abs::Ref(baddr));
                            }
                            // A self-hosted method: `Array.prototype.<k>`. Unfolded
                            // only under static control, where it terminates with
                            // the (static) array; under dynamic control the
                            // call stays a runtime call (the array escapes), so a
                            // data-driven loop or recursion cannot keep building
                            // fresh static arrays through it.
                            //
                            // Built-ins fold under static control. Under dynamic
                            // control (a loop or recursion following runtime
                            // data) the array escapes and the call happens at
                            // runtime instead: folding there makes fresh static
                            // arrays that multiply the specializer's states
                            // without bound (a specializer running over an
                            // unknown program walks its static tables this way).
                            if self.array_prelude.contains_key(k.as_str()) && self.may_fold_builtins(s) && self.pristine("Array") {
                                let baddr = s.alloc(HeapObj::Builtin { kind: format!("Array.prototype.{k}"), data: vec![].into() });
                                return self.push(s, Abs::Ref(baddr));
                            }
                            k != "length"
                        }
                        // A modeled RegExp: its flags/source accessors, `lastIndex`,
                        // and `exec`/`test`.
                        // (Its accessors and methods are RegExp.prototype's.)
                        HeapObj::Builtin { kind, .. } if kind == "RegExp" && k != "lastIndex" && !self.pristine("RegExp") => true,
                        // A typed array: its geometry, its buffer, and its methods.
                        HeapObj::Builtin { kind, .. } if kind == "TypedArray" => match ta_view(&s.heap, addr) {
                            Some((ctor, buf, off, len)) => {
                                let bpe = ta_bpe(&ctor);
                                let num = |n: usize| Abs::Num(JsNum::int(n as i64));
                                let v = match k.as_str() {
                                    "length" => Some(num(len)),
                                    "byteLength" => Some(num(len * bpe)),
                                    "byteOffset" => Some(num(off * bpe)),
                                    "BYTES_PER_ELEMENT" => Some(num(bpe)),
                                    "buffer" => Some(Abs::Ref(buf)),
                                    _ => None,
                                };
                                if let Some(v) = v {
                                    return self.push(s, v);
                                }
                                if TYPED_ARRAY_METHODS.contains(&k.as_str()) && self.pristine(&ctor) {
                                    let b = s.alloc(HeapObj::Builtin { kind: format!("TypedArray.prototype.{k}"), data: vec![].into() });
                                    return self.push(s, Abs::Ref(b));
                                }
                                true
                            }
                            None => true,
                        },
                        HeapObj::Builtin { kind, data } if kind == "ArrayBuffer" => {
                            if k == "byteLength" {
                                let n = data.len() - 1;
                                let bytes = match &data[0] {
                                    Abs::Str(c) if !c.is_empty() => n * ta_bpe(c),
                                    _ => n,
                                };
                                return self.push(s, Abs::Num(JsNum::int(bytes as i64)));
                            }
                            true
                        }
                        HeapObj::Builtin { kind, data } if kind == "RegExp" => {
                            let (Abs::Str(src), Abs::Str(flags)) = (&data[0], &data[1]) else { unreachable!() };
                            let flag = |c: char| Abs::Bool(flags.contains(c));
                            let v = match k.as_str() {
                                "lastIndex" => Some(data[2].clone()),
                                "source" => Some(Abs::Str(if src.is_empty() { "(?:)".into() } else { src.clone() })),
                                "flags" => Some(Abs::Str("dgimsuvy".chars().filter(|c| flags.contains(*c)).collect())),
                                "global" => Some(flag('g')),
                                "ignoreCase" => Some(flag('i')),
                                "multiline" => Some(flag('m')),
                                "dotAll" => Some(flag('s')),
                                "unicode" => Some(flag('u')),
                                "unicodeSets" => Some(flag('v')),
                                "sticky" => Some(flag('y')),
                                "hasIndices" => Some(flag('d')),
                                _ => None,
                            };
                            if let Some(v) = v {
                                return self.push(s, v);
                            }
                            if matches!(k.as_str(), "exec" | "test") {
                                let b = s.alloc(HeapObj::Builtin { kind: format!("RegExp.prototype.{k}"), data: vec![].into() });
                                return self.push(s, Abs::Ref(b));
                            }
                            true
                        }
                        // A modeled Map/Set: `size`, and its methods.
                        HeapObj::Builtin { kind, data } if is_collection(kind) => {
                            let stride = collection_stride(kind);
                            if k == "size" && !kind.starts_with("Weak") {
                                let n = data.chunks(stride).iter().filter(|c| c[stride - 1] == Abs::Bool(true)).count();
                                return self.push(s, Abs::Num(JsNum::int(n as i64)));
                            }
                            let methods: &[&str] = match kind.as_str() {
                                "Map" => &["get", "set", "has", "delete", "clear", "forEach", "keys", "values", "entries"],
                                "Set" => &["add", "has", "delete", "clear", "forEach", "keys", "values", "entries"],
                                "WeakMap" => &["get", "set", "has", "delete"],
                                _ => &["add", "has", "delete"],
                            };
                            if methods.contains(&k.as_str()) {
                                let b = s.alloc(HeapObj::Builtin { kind: format!("{kind}.prototype.{k}"), data: vec![].into() });
                                return self.push(s, Abs::Ref(b));
                            }
                            true
                        }
                        // A modeled iterator's `next` (called with the iterator
                        // as `this`). Any other member is read at runtime.
                        HeapObj::Builtin { kind, .. } if is_iterator_kind(kind) => {
                            if k == "next" {
                                let baddr = s.alloc(HeapObj::Builtin { kind: format!("{kind}.prototype.next"), data: vec![].into() });
                                return self.push(s, Abs::Ref(baddr));
                            }
                            true
                        }
                        // (Any other member of a model's value: read at
                        // runtime from it.)
                        HeapObj::Builtin { kind, .. } if kind == react::ELEMENT || react::is_handle(kind) || react::is_callable_model(kind) => true,
                        HeapObj::Builtin { kind, data } => {
                            let bound = HeapObj::Builtin {
                                kind: format!("{kind}.{k}"),
                                data: data.clone(),
                            };
                            let baddr = s.alloc(bound);
                            return self.push(s, Abs::Ref(baddr));
                        }
                        // An own or inherited data property folds, as does a
                        // genuine miss (`undefined`). A member of an intrinsic
                        // prototype (`toString`, `call`, ...) or an accessor
                        // makes the object escape so the read happens at
                        // runtime.
                        HeapObj::Object { .. } | HeapObj::Closure { .. } => {
                            match lookup_prop(&s.heap, addr, k) {
                                Found::Unknown => {
                                    // (Read from React's `Component`, as it
                                    // defines it.)
                                    if let Some(v) = self.react.as_ref().and_then(|_| self.react_proto_member(s, addr, k)) {
                                        return self.push(s, v);
                                    }
                                    // A modeled intrinsic method (`hasOwnProperty`,
                                    // `call`, ...) is a built-in value; the call
                                    // folds when it can.
                                    let is_fn = matches!(&s.heap[&addr], HeapObj::Closure { .. });
                                    let kind = if is_fn && MODELED_FUNCTION_PROTO_METHODS.contains(&k.as_str()) && self.pristine("Function") {
                                        Some(format!("Function.prototype.{k}"))
                                    } else if MODELED_OBJECT_PROTO_METHODS.contains(&k.as_str())
                                        && !(is_fn && k == "toString")
                                        && self.pristine("Object")
                                    {
                                        Some(format!("Object.prototype.{k}"))
                                    } else {
                                        None
                                    };
                                    match kind {
                                        Some(kind) => {
                                            let b = s.alloc(HeapObj::Builtin { kind, data: vec![].into() });
                                            return self.push(s, Abs::Ref(b));
                                        }
                                        None => true,
                                    }
                                }
                                // A getter runs with the original receiver as
                                // `this`; a missing getter reads `undefined`.
                                Found::Accessor { get, .. } => {
                                    if get == Abs::Undef {
                                        return self.push(s, Abs::Undef);
                                    }
                                    s.top_mut().ostack.push(get);
                                    return self.do_call(s, 0, pc, out, Abs::Ref(addr), RetMode::Value, Abs::Undef);
                                }
                                _ => false,
                            }
                        }
                    };
                    if needs_escape {
                        let mut escaped = std::collections::HashSet::new();
                        let base_r = self.escape(s, addr, &mut escaped, out);
                        let v = Abs::Dyn(RExpr::Get(Box::new(base_r), k.clone()));
                        return self.push(s, v);
                    }
                }
                let v = self.get_prop(s, &o, k);
                self.push(s, v)
            }
            Instr::SetPropOp(k) => {
                // A choice of objects: each written, as it is the one.
                if let Some(c) = Js::choice_at(s, 1) {
                    let v = s.top().ostack.last().unwrap().clone();
                    if self.choice_set(s, c, k, v, pc, out) {
                        let n = s.top().ostack.len();
                        s.top_mut().ostack.truncate(n - 2);
                        return self.advance(s);
                    }
                    self.escape_choice_at(s, 1, out);
                }
                let v = s.top_mut().ostack.pop().unwrap();
                let o = s.top_mut().ostack.pop().unwrap();
                // `globalThis.x = v`: a tracked global (in the entry function).
                // (Not a script's top-level `let`/`const`/`class` name: that
                // global binding is no property of the global object.)
                if is_global_object(&o) && !self.in_residual_body.get() && !self.is_lexical_global(k) {
                    s.globals.insert(k.clone(), (v, true));
                    return self.advance(s);
                }
                // A RegExp's `lastIndex` is a plain writable property.
                if let Abs::Ref(addr) = &o {
                    if k == "lastIndex" {
                        if let Some(HeapObj::Builtin { kind, data }) = s.heap.get_mut(addr) {
                            if kind == "RegExp" {
                                data.set(2, v);
                                return self.advance(s);
                            }
                        }
                    }
                }
                // `o.__proto__ = p` on an ordinary object whose chain ends in
                // the unmodified `Object.prototype` (whose accessor it is):
                // `p` an object or null is the new prototype (unless that
                // makes a cycle, a TypeError); anything else is ignored.
                if k == "__proto__" && self.pristine("Object") {
                    if let Abs::Ref(addr) = &o {
                        let addr = *addr;
                        if let Some(true) = self.proto_accessor_reaches(s, addr) {
                            match &v {
                                // (A runtime object: no cycle through this
                                // modeled one.)
                                v @ Abs::Dyn(_) if self.runtime_object(s, v) => {
                                    if let HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } = s.heap.get_mut(&addr).unwrap() {
                                        *proto = v.clone();
                                    }
                                    return self.advance(s);
                                }
                                Abs::Ref(_) | Abs::Null => {
                                    let mut cur = v.clone();
                                    let mut cycle = false;
                                    while let Abs::Ref(c) = cur {
                                        if c == addr {
                                            cycle = true;
                                            break;
                                        }
                                        cur = match &s.heap[&c] {
                                            HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } => proto.clone(),
                                            _ => Abs::Null,
                                        };
                                    }
                                    if !cycle {
                                        if let HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } = s.heap.get_mut(&addr).unwrap() {
                                            *proto = v;
                                        }
                                        return self.advance(s);
                                    }
                                }
                                Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef => return self.advance(s),
                                _ => {}
                            }
                        }
                    }
                }
                // An accessor on the chain: the setter runs with the receiver
                // as `this` (its result is dropped). Without a setter the write
                // is ignored in sloppy code and throws in strict code.
                if let Abs::Ref(addr) = &o {
                    let addr = *addr;
                    if matches!(&s.heap[&addr], HeapObj::Object { .. } | HeapObj::Closure { known: true, .. }) {
                        if let Found::Accessor { set, .. } = lookup_prop(&s.heap, addr, k) {
                            let strict = self.fn_strict[s.top().func];
                            if set != Abs::Undef {
                                s.top_mut().ostack.push(set);
                                s.top_mut().ostack.push(v);
                                return self.do_call(s, 1, pc, out, Abs::Ref(addr), RetMode::Discard, Abs::Undef);
                            } else if !strict {
                                return self.advance(s);
                            }
                        }
                    }
                }
                match o {
                    // Static object: update or append the field in the abstract
                    // heap (stays scalar-replaced). A may-throw RHS is committed
                    // first, so a dead object can't drop the exception.
                    Abs::Ref(addr)
                        if matches!(&s.heap[&addr], HeapObj::Object { .. } | HeapObj::Closure { .. })
                            && {
                                if k == "prototype" {
                                    self.ensure_prototype(s, addr);
                                }
                                set_resolves_statically(&s.heap, addr, k, &|e| self.ordinary_value(e) || self.react_data_proto(s, e))
                            } =>
                    {
                        let v = self.emit_if_maythrow(s, pc, 0, v, out);
                        set_data_prop(s.heap.get_mut(&addr).unwrap(), k, v);
                    }
                    // A named-property write on a non-object ref (e.g. `arr.foo =
                    // v`, `arr.length = n`): the abstract heap doesn't model it,
                    // so the container escapes and the write residualizes.
                    Abs::Ref(addr) => {
                        let obj_r = self.escape(s, addr, &mut std::collections::HashSet::new(), out);
                        self.forbid_residual_in_try(s, "a property write");
                        let mut escaped = std::collections::HashSet::new();
                        let val = self.operand_rexpr(s, &v, &mut escaped, out);
                        let key = k.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_prop(e, &key));
                        out.push(self.in_mode(s, Op::SetProp { obj: obj_r, key: k.clone(), val }));
                    }
                    // A write to a dynamic object — or a primitive base, where JS
                    // either silently ignores the write (`(5).a = v`) or throws
                    // (`null.a = v`) — residualizes. The value, if itself an
                    // object, escapes too.
                    other => {
                        let obj_r = other.to_rexpr();
                        self.forbid_residual_in_try(s, "a property write");
                        self.react_note_write(s, &obj_r, k, &v);
                        let mut escaped = std::collections::HashSet::new();
                        let val = self.operand_rexpr(s, &v, &mut escaped, out);
                        let key = k.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_prop(e, &key));
                        out.push(self.in_mode(s, Op::SetProp { obj: obj_r, key: k.clone(), val }));
                    }
                }
                self.advance(s)
            }
            Instr::SetIndexOp => {
                // A choice of objects (or a write log): each written, as it
                // is the one (a key known now, or a string one at runtime).
                if let Some(c) = Js::choice_at(s, 2) {
                    let len = s.top().ostack.len();
                    let (key, v) = (s.top().ostack[len - 2].clone(), s.top().ostack[len - 1].clone());
                    let done = match &key {
                        Abs::Ref(_) => false,
                        Abs::Dyn(e) => {
                            self.info_abs(s, &key).is_some_and(|i| i.types == crate::facts::T_STR) && self.choice_set_dyn(s, c, e, v, pc, out)
                        }
                        k => match self.prop_key_static(s, k) {
                            Some(k) if !matches!(s.heap.get(&c), Some(HeapObj::Log { .. })) => self.choice_set(s, c, &k, v, pc, out),
                            _ => false,
                        },
                    };
                    if done {
                        s.top_mut().ostack.truncate(len - 3);
                        return self.advance(s);
                    }
                    self.escape_choice_at(s, 2, out);
                }
                let v = s.top_mut().ostack.pop().unwrap();
                let i = s.top_mut().ostack.pop().unwrap();
                let a = s.top_mut().ostack.pop().unwrap();
                let i = object_key(&s.heap, &a, i);
                // A modeled typed array with a static index: the value converts
                // to the element type (always, as `ToNumber`; it is stored
                // only at a valid index).
                if let (Abs::Ref(addr), Abs::Num(n)) = (&a, &i) {
                    if let Some((ctor, buf, off, len)) = ta_view(&s.heap, *addr) {
                        let converted = match &v {
                            Abs::Dyn(e) => ta_convert_expr(&ctor, e.clone()).map(|ce| {
                                let t = self.aux_var(44, pc, 0);
                                self.emit_temp(s, t, ce, pc, out);
                                Abs::Dyn(RExpr::Var(t))
                            }),
                            Abs::Ref(_) => None,
                            other => prim_to_number(other).map(|x| Abs::Num(ta_convert(&ctor, x))),
                        };
                        if let Some(cv) = converted {
                            if let Some(k) = n.as_index().filter(|k| *k < len && JsNum::int(*k as i64) == *n) {
                                if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&buf) {
                                    data.set(1 + off + k, cv);
                                }
                            }
                            return self.advance(s);
                        }
                    }
                }
                let served = matches!(&a, Abs::Ref(_)) && self.index_is_static(s, &a, &i) && !matches!(&a, Abs::Ref(x) if is_typed_view(&s.heap, *x));
                match a {
                    // Static container with a static, type-matched index: mutate
                    // the abstract heap in place (it stays scalar-replaced). An
                    // array grows with `undefined` holes past its end; an object
                    // key write updates or appends a field (the `obj["k"] = v`
                    // form, equivalent to `obj.k = v`).
                    Abs::Ref(addr) if served => {
                        let v = self.emit_if_maythrow(s, pc, 0, v, out);
                        match (s.heap.get_mut(&addr).unwrap(), &i) {
                            (HeapObj::Array(elems), Abs::Num(n)) => {
                                let n = n.as_index().expect("index_is_static admits only array indices");
                                elems.set(n, v);
                            }
                            (o @ HeapObj::Object { .. }, Abs::Str(k)) => set_data_prop(o, k, v),
                            _ => unreachable!(),
                        }
                    }
                    // Static container with a dynamic index or a type-mismatched
                    // key (`arr[dyn] = v`, `arr["x"] = v`, `obj[5] = v`): the
                    // container escapes and the write residualizes.
                    Abs::Ref(addr) => {
                        // (The stored object escapes too: stored, it is the
                        // runtime's, and a copy would make it two objects.)
                        let mut escaped = std::collections::HashSet::new();
                        let arr_r = self.escape(s, addr, &mut escaped, out);
                        self.forbid_residual_in_try(s, "an indexed write");
                        let r = self.operand_rexpr(s, &v, &mut escaped, out);
                        let idx = self.escape_if_ref(s, i, out);
                        let a = arr_r.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_array(e, &a));
                        out.push(self.in_mode(s, Op::SetIndex { arr: arr_r, index: idx.to_rexpr(), val: r }));
                    }
                    // Dynamic array/object, or a primitive base (`(5)[0] = v` is
                    // a silent no-op, `null[0] = v` throws): residualize the
                    // indexed write. An object index escapes to a string key.
                    other => {
                        let arr_r = other.to_rexpr();
                        self.forbid_residual_in_try(s, "an indexed write");
                        let r = self.operand_rexpr(s, &v, &mut std::collections::HashSet::new(), out);
                        let idx = self.escape_if_ref(s, i, out);
                        let a = arr_r.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_array(e, &a));
                        out.push(self.in_mode(s, Op::SetIndex { arr: arr_r, index: idx.to_rexpr(), val: r }));
                    }
                }
                self.advance(s)
            }
            Instr::DeletePropOp(k) => {
                // A choice of objects: deleted from each, as it is the one.
                if let Some(c) = Js::choice_at(s, 0) {
                    if self.choice_delete(s, c, k) {
                        s.top_mut().ostack.pop();
                        return self.advance(s);
                    }
                    self.escape_choice_at(s, 0, out);
                }
                let o = s.top_mut().ostack.pop().unwrap();
                match o {
                    // Static object: drop the field from the abstract heap.
                    // (An own configurable property, or a miss: `delete` of an
                    // inherited or absent key is a no-op.)
                    Abs::Ref(addr) if delete_resolves_statically(&s.heap, addr, k) => {
                        if let Some(props) = s.heap.get_mut(&addr).unwrap().props_mut() {
                            props.retain(|p| p.key != *k);
                        }
                    }
                    Abs::Ref(addr) => {
                        let obj_r = self.escape(s, addr, &mut std::collections::HashSet::new(), out);
                        self.forbid_residual_in_try(s, "a property delete");
                        out.push(self.in_mode(s, Op::DeleteProp { obj: obj_r, key: k.clone() }));
                    }
                    // Dynamic object, or a primitive base (`delete (5).a` → true,
                    // a no-op): residualize the delete.
                    other => {
                        let obj_r = other.to_rexpr();
                        self.forbid_residual_in_try(s, "a property delete");
                        let key = k.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_prop(e, &key));
                        out.push(self.in_mode(s, Op::DeleteProp { obj: obj_r, key: k.clone() }));
                    }
                }
                self.advance(s)
            }
            // Only in the entry function (a residual function's globals are
            // the runtime's): the value is tracked, written out later.
            // (Inside a residual `try` a write is emitted in place, below.)
            Instr::SetGlobalOp(name) if !self.in_residual_body.get() && !self.eager_stores.get() => {
                let v = s.top_mut().ostack.pop().unwrap();
                // (A value that may throw is evaluated here, in program order:
                // the write itself is emitted later.)
                let v = self.emit_if_maythrow(s, pc, 0, v, out);
                // A pending read of the global (`let re = RegExp`) is of its
                // value before this write: frozen now (the write itself is
                // tracked and emitted later).
                let nm = name.clone();
                self.freeze_readers(s, pc, out, &|e| matches!(e, RExpr::Global(n) if *n == nm));
                s.globals.insert(name.clone(), (v, true));
                self.advance(s)
            }
            Instr::SetGlobalOp(name) => {
                self.forbid_residual_in_try(s, "a global assignment");
                let v = s.top_mut().ostack.pop().unwrap();
                let mut escaped = std::collections::HashSet::new();
                let expr = self.operand_rexpr(s, &v, &mut escaped, out);
                let nm = name.clone();
                self.freeze_readers(s, pc, out, &|e| matches!(e, RExpr::Global(n) if *n == nm));
                out.push(self.in_mode(s, Op::AssignGlobal { name: name.clone(), expr }));
                // (No longer tracked: it is the runtime's from here.)
                s.globals.remove(name);
                self.advance(s)
            }
            Instr::DeleteValue => {
                let i = s.top_mut().ostack.pop().unwrap();
                let a = s.top_mut().ostack.pop().unwrap();
                let i = object_key(&s.heap, &a, i);
                // A modeled object's own configurable property (or none), or
                // an array element: deleted here, `true`.
                if let Abs::Ref(addr) = &a {
                    let addr = *addr;
                    if self.delete_is_static(s, addr, &i) {
                        match (s.heap.get_mut(&addr).unwrap(), &i) {
                            (HeapObj::Array(elems), Abs::Num(n)) => elems.delete(n.as_index().unwrap()),
                            (o, Abs::Str(k)) => {
                                assert_unmapped(o, k);
                                if let Some(props) = o.props_mut() {
                                    props.retain(|p| p.key != *k);
                                }
                            }
                            _ => unreachable!(),
                        }
                        return self.push(s, Abs::Bool(true));
                    }
                }
                // Otherwise at runtime (a non-configurable property: `false`,
                // or a TypeError in strict code).
                let obj_r = match a {
                    Abs::Ref(addr) => self.escape(s, addr, &mut std::collections::HashSet::new(), out),
                    other => other.to_rexpr(),
                };
                self.forbid_residual_in_try(s, "a delete");
                let idx = self.escape_if_ref(s, i, out).to_rexpr();
                let o = obj_r.clone();
                let key = match &idx {
                    RExpr::Str(k) => Some(k.clone()),
                    RExpr::Num(n) => Some(n.to_js_string()),
                    _ => None,
                };
                self.freeze_readers(s, pc, out, &|e| match &key {
                    Some(k) => reads_prop(e, k),
                    None => reads_array(e, &o) || matches!(e, RExpr::Get(..)),
                });
                let dst = Js::opaque_call_var(pc);
                self.emit_temp(s, dst, RExpr::Delete(Box::new(RExpr::Index(Box::new(obj_r), Box::new(idx)))), pc, out);
                self.push(s, Abs::Dyn(RExpr::Var(dst)))
            }
            Instr::DeleteIndexOp => {
                let i = s.top_mut().ostack.pop().unwrap();
                let a = s.top_mut().ostack.pop().unwrap();
                let i = object_key(&s.heap, &a, i);
                let served = matches!(&a, Abs::Ref(_))
                    && self.index_is_static(s, &a, &i)
                    && matches!(&a, Abs::Ref(addr) if self.delete_is_static(s, *addr, &i));
                match a {
                    // Static array/object with a static, type-matched index: a
                    // deleted element becomes a hole (reads as `undefined`),
                    // matching JS `delete arr[i]`.
                    Abs::Ref(addr) if served => {
                        match (s.heap.get_mut(&addr).unwrap(), &i) {
                            (HeapObj::Array(elems), Abs::Num(n)) => {
                                let n = n.as_index().expect("index_is_static admits only array indices");
                                elems.delete(n);
                            }
                            (o @ HeapObj::Object { .. }, Abs::Str(k)) => {
                                assert_unmapped(o, k);
                                if let Some(props) = o.props_mut() {
                                    props.retain(|p| p.key != *k);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                    // Static container with a dynamic / mismatched index: it
                    // escapes and the delete residualizes.
                    Abs::Ref(addr) => {
                        let arr_r = self.escape(s, addr, &mut std::collections::HashSet::new(), out);
                        self.forbid_residual_in_try(s, "an indexed delete");
                        let idx = self.escape_if_ref(s, i, out);
                        let a = arr_r.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_array(e, &a));
                        out.push(self.in_mode(s, Op::DeleteIndex { arr: arr_r, index: idx.to_rexpr() }));
                    }
                    // Dynamic array, or a primitive base (`delete (5)[0]` → true,
                    // a no-op): residualize the delete.
                    other => {
                        let arr_r = other.to_rexpr();
                        self.forbid_residual_in_try(s, "an indexed delete");
                        let idx = self.escape_if_ref(s, i, out);
                        let a = arr_r.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_array(e, &a));
                        out.push(self.in_mode(s, Op::DeleteIndex { arr: arr_r, index: idx.to_rexpr() }));
                    }
                }
                self.advance(s)
            }
            Instr::ChkCoercible(k) => {
                // Peek the receiver (left on the stack for the following
                // GetProp/PushArr). Only null/undefined/dynamic receivers can
                // throw at the member access; commit that throw HERE, before the
                // (impure) arguments that follow. A statically-coercible receiver
                // (object/array/number/string/bool) cannot throw at member access,
                // so the check folds away and the call still folds.
                let a = s.top().ostack.last().cloned().unwrap();
                let needs_guard = match &a {
                    // A statically-coercible receiver (object/array/primitive)
                    // cannot throw at member access — fold the check away.
                    Abs::Ref(_) | Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) => false,
                    // Statically null/undefined: the member access throws for
                    // certain. A dynamic receiver might be null/undefined at
                    // runtime unless it is provably coercible (`Math`, `new X()`,
                    // a literal); guard those that could be nullish.
                    Abs::Null | Abs::Undef => true,
                    // (One the facts know is neither cannot throw either.)
                    Abs::Dyn(RExpr::Var(v)) if !self.facts_off && s.facts.get(v).is_some_and(|i| i.types & (crate::facts::T_NULL | crate::facts::T_UNDEF) == 0) => false,
                    Abs::Dyn(e) => !rexpr_coercible(e),
                };
                if needs_guard {
                    // Commit the receiver-throw as the real `recv.key` read, before
                    // the impure arguments that follow: it throws iff the receiver
                    // is null/undefined (matching `recv.key`).
                    self.forbid_residual_in_try(s, "a receiver coercibility check");
                    let recv = a.to_rexpr();
                    let dst = Js::coerce_var(pc);
                    out.push(Op::Eval { dst, expr: RExpr::Get(Box::new(recv), k.clone()) });
                    // (A method call's `recv.key`, which follows: this read is
                    // it, the method called, not read again: a getter runs
                    // once, as in the original.)
                    if matches!(a, Abs::Dyn(_)) && matches!(self.code.get(pc + 1), Some(Instr::Dup)) && matches!(self.code.get(pc + 2), Some(Instr::GetProp(g)) if g == k) {
                        s.top_mut().ostack.push(Abs::Dyn(RExpr::Var(dst)));
                        s.top_mut().pc += 2;
                    }
                }
                self.advance(s)
            }
            Instr::PushArr => {
                let v = s.top_mut().ostack.pop().unwrap();
                let a = s.top_mut().ostack.pop().unwrap();
                match a {
                    // Static array: mutate the abstract heap (still scalar).
                    Abs::Ref(addr) if matches!(&s.heap[&addr], HeapObj::Array(_)) => {
                        if let HeapObj::Array(elems) = s.heap.get_mut(&addr).unwrap() {
                            elems.push(v);
                        }
                    }
                    // A non-array static object reaching `.push` (`{}.push(v)`
                    // throws at runtime): escape and residualize so the runtime
                    // throws identically.
                    Abs::Ref(addr) => {
                        let mut escaped = std::collections::HashSet::new();
                        let arr_r = self.escape(s, addr, &mut escaped, out);
                        self.forbid_residual_in_try(s, "an array push");
                        let r = self.operand_rexpr(s, &v, &mut escaped, out);
                        let a = arr_r.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_array(e, &a));
                        out.push(Op::PushOp { arr: arr_r, val: r });
                    }
                    // Dynamic array, or a primitive base (`(5).push(v)` throws):
                    // residualize the push.
                    other => {
                        let arr_r = other.to_rexpr();
                        self.forbid_residual_in_try(s, "an array push");
                        let r = self.operand_rexpr(s, &v, &mut std::collections::HashSet::new(), out);
                        let a = arr_r.clone();
                        self.freeze_readers(s, pc, out, &|e| reads_array(e, &a));
                        out.push(Op::PushOp { arr: arr_r, val: r });
                    }
                }
                self.advance(s)
            }
            Instr::GetIndex => {
                // A choice of objects: the property of each, chosen (for a
                // key known now, or a string one known at runtime).
                if let Some(c) = Js::choice_at(s, 1) {
                    let key = s.top().ostack.last().unwrap().clone();
                    let v = match &key {
                        Abs::Ref(_) => None,
                        Abs::Dyn(e) => {
                            let string = self.info_abs(s, &key).is_some_and(|i| i.types == crate::facts::T_STR);
                            if string { self.choice_read_dyn(s, c, e).map(Abs::Dyn) } else { None }
                        }
                        k => match self.prop_key_static(s, k) {
                            Some(k) => self.choice_read(s, c, &k).and_then(|r| self.build_choice_read(s, r)),
                            None => None,
                        },
                    };
                    if let Some(v) = v {
                        let n = s.top().ostack.len();
                        s.top_mut().ostack.truncate(n - 2);
                        return self.push(s, v);
                    }
                    self.escape_choice_at(s, 1, out);
                }
                let i = s.top_mut().ostack.pop().unwrap();
                let a = s.top_mut().ostack.pop().unwrap();
                let i = object_key(&s.heap, &a, i);
                // If the abstract heap can't serve this index statically (a
                // dynamic index, or a type-mismatched key like `arr["x"]` /
                // `obj[5]`), the container and the index escape and the read
                // residualizes. An object used as an index coerces to a string
                // key at runtime, so it escapes too.
                let (a, i) = if self.index_is_static(s, &a, &i) {
                    (a, i)
                } else {
                    let a = self.escape_if_ref(s, a, out);
                    let i = self.escape_if_ref(s, i, out);
                    (a, i)
                };
                let v = self.get_index(s, &a, &i);
                self.push(s, v)
            }
            Instr::PushFunc(fid) => {
                let v = s.fns.get(fid).cloned().expect("every mentioned top-level function has an object");
                // Once its object has escaped, the function is the residual
                // function object at runtime: keep calling its known code, with
                // its properties unknown.
                let v = match v {
                    Abs::Ref(_) => v,
                    _ => {
                        let mut obj = HeapObj::closure(*fid, Vec::new());
                        if let HeapObj::Closure { known, once, .. } = &mut obj {
                            *known = false;
                            *once = true;
                        }
                        let fresh = s.alloc(obj);
                        self.creation_pc.borrow_mut().insert(fresh, self.code.len() + 2 * fid);
                        s.fns.insert(*fid, Abs::Ref(fresh));
                        Abs::Ref(fresh)
                    }
                };
                self.push(s, v)
            }
            Instr::MakeClosure(fid, ncap) => {
                let base = s.top().ostack.len() - *ncap;
                let captured: Vec<Abs> = s.top_mut().ostack.split_off(base);
                let mut obj = HeapObj::closure(*fid, captured);
                // (Made at most once per run: in `main`, every decision on the
                // way here static.)
                if let HeapObj::Closure { once, .. } = &mut obj {
                    *once = !self.in_residual_body.get() && s.frames.iter().all(|f| !f.dyn_ctl);
                }
                let addr = s.alloc(obj);
                self.push(s, Abs::Ref(addr))
            }
            Instr::DefineProp { attrs } => {
                let v = s.top_mut().ostack.pop().unwrap();
                let key = s.top_mut().ostack.pop().unwrap();
                let obj = s.top().ostack.last().cloned().unwrap();
                let v = self.emit_if_maythrow(s, pc, 0, v, out);
                if let (Abs::Ref(a), Some(k)) = (&obj, self.prop_key_static(s, &key)) {
                    if s.heap[a].props().is_some() && !matches!(&s.heap[a], HeapObj::Closure { known: false, .. }) {
                        if k == "prototype" {
                            self.ensure_prototype(s, *a);
                        }
                        define_own(s.heap.get_mut(a).unwrap(), &k, PVal::Data(v), *attrs);
                        return self.advance(s);
                    }
                }
                // (A method a class made at runtime gets: see `react`.)
                if let (Abs::Dyn(o), Some(k)) = (&obj, self.prop_key_static(s, &key)) {
                    self.react_note_write(s, o, &k, &v);
                }
                let fields = vec![
                    ("value".to_string(), v),
                    ("writable".to_string(), Abs::Bool(attrs & WRITABLE != 0)),
                    ("enumerable".to_string(), Abs::Bool(attrs & ENUMERABLE != 0)),
                    ("configurable".to_string(), Abs::Bool(attrs & CONFIGURABLE != 0)),
                ];
                self.residual_define(s, pc, key, fields, out);
                self.advance(s)
            }
            Instr::DefineAccessor { getter, attrs } => {
                let f = s.top_mut().ostack.pop().unwrap();
                let key = s.top_mut().ostack.pop().unwrap();
                let obj = s.top().ostack.last().cloned().unwrap();
                if let (Abs::Ref(a), Some(k)) = (&obj, self.prop_key_static(s, &key)) {
                    if s.heap[a].props().is_some() && !matches!(&s.heap[a], HeapObj::Closure { known: false, .. }) {
                        let o = s.heap.get_mut(a).unwrap();
                        let (get, set) = match o.own(&k).map(|p| &p.val) {
                            Some(PVal::Accessor { get, set }) => (get.clone(), set.clone()),
                            _ => (Abs::Undef, Abs::Undef),
                        };
                        let val = if *getter { PVal::Accessor { get: f, set } } else { PVal::Accessor { get, set: f } };
                        define_own(o, &k, val, *attrs);
                        return self.advance(s);
                    }
                }
                let fields = vec![
                    ((if *getter { "get" } else { "set" }).to_string(), f),
                    ("enumerable".to_string(), Abs::Bool(attrs & ENUMERABLE != 0)),
                    ("configurable".to_string(), Abs::Bool(attrs & CONFIGURABLE != 0)),
                ];
                self.residual_define(s, pc, key, fields, out);
                self.advance(s)
            }
            Instr::CopyProps => {
                let src = s.top_mut().ostack.pop().unwrap();
                let obj = s.top().ostack.last().cloned().unwrap();
                if let Abs::Ref(a) = &obj {
                    if matches!(&s.heap[a], HeapObj::Object { .. }) {
                        if let Some(entries) = self.copyable_props(s, &src) {
                            let o = s.heap.get_mut(a).unwrap();
                            for (k, v) in entries {
                                define_own(o, &k, PVal::Data(v), DEFAULT_ATTRS);
                            }
                            return self.advance(s);
                        }
                    }
                }
                // At runtime. (`Object.assign` assigns where spread defines;
                // the two differ only for a `__proto__` own key in the source.)
                self.forbid_residual_in_try(s, "an object spread");
                let mut escaped = std::collections::HashSet::new();
                let obj_r = self.operand_rexpr(s, &obj, &mut escaped, out);
                let src_r = self.operand_rexpr(s, &src, &mut escaped, out);
                let assign = RExpr::Get(Box::new(RExpr::Global("Object".into())), "assign".into());
                out.push(Op::Eval { dst: self.aux_var(8, pc, 0), expr: RExpr::Call(Box::new(assign), vec![obj_r.clone(), src_r]) });
                *s.top_mut().ostack.last_mut().unwrap() = Abs::Dyn(obj_r);
                self.advance(s)
            }
            Instr::SetProto => {
                let proto = s.top_mut().ostack.pop().unwrap();
                let obj = s.top().ostack.last().cloned().unwrap();
                match (&obj, &proto) {
                    // A non-object, non-null prototype is ignored.
                    (_, Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef) => {}
                    // (Also a standard built-in object, unmodified: `class C
                    // extends Map`. Its members are read at runtime.)
                    // (Or a runtime value known to be an object: what the
                    // chain holds past it is read at runtime.)
                    (Abs::Ref(a), p)
                        if (matches!(p, Abs::Null | Abs::Ref(_)) || self.builtin_object(p) || self.runtime_object(s, p))
                            && matches!(&s.heap[a], HeapObj::Object { .. } | HeapObj::Closure { known: true, .. }) =>
                    {
                        if let Abs::Ref(p) = &proto {
                            // A modeled function becomes a prototype: it needs
                            // its own `prototype` decided first (`extends`).
                            let _ = p;
                        }
                        match s.heap.get_mut(a).unwrap() {
                            HeapObj::Object { proto: pr, .. } | HeapObj::Closure { proto: pr, .. } => *pr = proto,
                            _ => unreachable!(),
                        }
                    }
                    _ => {
                        self.forbid_residual_in_try(s, "a prototype change");
                        let mut escaped = std::collections::HashSet::new();
                        let obj_r = self.operand_rexpr(s, &obj, &mut escaped, out);
                        let p_r = self.operand_rexpr(s, &proto, &mut escaped, out);
                        let set = RExpr::Get(Box::new(RExpr::Global("Object".into())), "setPrototypeOf".into());
                        let call = RExpr::Call(Box::new(set), vec![obj_r.clone(), p_r.clone()]);
                        // Only objects and `null` are applied.
                        let ty = |k: &str| {
                            RExpr::Bin(Bop::Eq, Box::new(RExpr::Opaque("typeof".into(), vec![p_r.clone()])), Box::new(RExpr::Str(k.into())))
                        };
                        let guard = RExpr::Opaque("||".into(), vec![ty("object"), ty("function")]);
                        let expr = if self.builtin_object(&proto) { call } else { RExpr::Opaque("&&".into(), vec![guard, call]) };
                        out.push(Op::Eval { dst: self.aux_var(9, pc, 0), expr });
                        *s.top_mut().ostack.last_mut().unwrap() = Abs::Dyn(obj_r);
                    }
                }
                self.advance(s)
            }
            Instr::GetProto => {
                let obj = s.top_mut().ostack.pop().unwrap();
                let intrinsic = |name: &str| {
                    Abs::Dyn(RExpr::Get(Box::new(RExpr::Global(name.into())), "prototype".into()))
                };
                let v = match &obj {
                    Abs::Ref(a) => match &s.heap[a] {
                        HeapObj::Object { proto: Abs::Undef, .. } => Some(intrinsic("Object")),
                        HeapObj::Object { proto, .. } => Some(proto.clone()),
                        HeapObj::Closure { known: true, proto: Abs::Undef, .. } => Some(intrinsic("Function")),
                        HeapObj::Closure { known: true, proto, .. } => Some(proto.clone()),
                        HeapObj::Array(_) => Some(intrinsic("Array")),
                        _ => None,
                    },
                    _ => None,
                };
                let v = match v {
                    Some(v) => v,
                    None => {
                        let mut escaped = std::collections::HashSet::new();
                        let obj_r = self.operand_rexpr(s, &obj, &mut escaped, out);
                        let get = RExpr::Get(Box::new(RExpr::Global("Object".into())), "getPrototypeOf".into());
                        let t = self.aux_var(10, pc, 0);
                        self.emit_temp(s, t, RExpr::Call(Box::new(get), vec![obj_r]), pc, out);
                        Abs::Dyn(RExpr::Var(t))
                    }
                };
                self.push(s, v)
            }
            Instr::PushNewTarget => {
                let v = s.top().new_target.clone();
                self.push(s, (*v).clone())
            }
            Instr::GetIter => {
                let v = s.top_mut().ostack.pop().unwrap();
                let it = match &v {
                    // (An arguments object's `@@iterator` is `%Array.prototype.values%`.)
                    Abs::Ref(a) if matches!(&s.heap[a], HeapObj::Array(_)) || ta_view(&s.heap, *a).is_some() || is_arguments_obj(&s.heap, *a) => {
                        Some(HeapObj::Builtin { kind: "ArrayIterator".into(), data: vec![v.clone(), Abs::Num(JsNum::int(0))].into() })
                    }
                    Abs::Str(_) => Some(HeapObj::Builtin {
                        kind: "StringIterator".into(),
                        data: vec![v.clone(), Abs::Num(JsNum::int(0)), Abs::Num(JsNum::int(0))].into(),
                    }),
                    // A Map iterates its entries; a Set its values.
                    Abs::Ref(a) if matches!(&s.heap[a], HeapObj::Builtin { kind, .. } if kind == "Map" || kind == "Set") => {
                        let (ik, mode) = match &s.heap[a] {
                            HeapObj::Builtin { kind, .. } if kind == "Map" => ("MapIterator", "entries"),
                            _ => ("SetIterator", "values"),
                        };
                        Some(HeapObj::Builtin {
                            kind: ik.into(),
                            data: vec![v.clone(), Abs::Num(JsNum::int(0)), Abs::Str(mode.into()), Abs::Num(JsNum::int(0))].into(),
                        })
                    }
                    // An iterator (a generator too) is its own iterable.
                    Abs::Ref(a)
                        if matches!(&s.heap[a], HeapObj::Builtin { kind, .. } if is_iterator_kind(kind))
                            || matches!(&s.heap[a], HeapObj::Generator { .. }) =>
                    {
                        return self.push(s, v);
                    }
                    _ => None,
                };
                match it {
                    Some(obj) => {
                        let a = s.alloc(obj);
                        self.creation_pc.borrow_mut().insert(a, pc);
                        self.push(s, Abs::Ref(a))
                    }
                    None => {
                        // At runtime: `v[Symbol.iterator]()`.
                        let mut escaped = std::collections::HashSet::new();
                        let v_r = self.operand_rexpr(s, &v, &mut escaped, out);
                        let key = RExpr::Get(Box::new(RExpr::Global("Symbol".into())), "iterator".into());
                        let r = self.runtime_call(s, RExpr::Index(Box::new(v_r), Box::new(key)), vec![], pc, out);
                        self.push(s, r)
                    }
                }
            }
            Instr::IterClose => {
                let it = s.top_mut().ostack.pop().unwrap();
                match &it {
                    // Array and string iterators have no `return`.
                    Abs::Ref(a) if matches!(&s.heap[a], HeapObj::Builtin { kind, .. } if is_iterator_kind(kind)) => {}
                    // A generator's `return()`: it completes (no `finally` runs).
                    Abs::Ref(a) if matches!(&s.heap[a], HeapObj::Generator { state, .. } if *state != GEN_RUNNING) => {
                        let a = *a;
                        if let Some(HeapObj::Generator { frame, state, .. }) = s.heap.get_mut(&a) {
                            *frame = None;
                            *state = GEN_DONE;
                        }
                    }
                    _ => {
                        let mut escaped = std::collections::HashSet::new();
                        let it_r = self.operand_rexpr(s, &it, &mut escaped, out);
                        self.forbid_residual_in_try(s, "closing an iterator");
                        self.freeze_before_opaque_call(s, pc, out);
                        let ret = RExpr::Get(Box::new(it_r), "return".into());
                        let has = RExpr::Opaque("!=".into(), vec![ret.clone(), RExpr::Null]);
                        out.push(Op::Eval {
                            dst: self.aux_var(14, pc, 0),
                            expr: RExpr::Opaque("&&".into(), vec![has, RExpr::Call(Box::new(ret), vec![])]),
                        });
                    }
                }
                self.advance(s)
            }
            Instr::SuperCall(nargs) => {
                let base = s.top().ostack.len() - nargs;
                let args: Vec<Abs> = s.top_mut().ostack.split_off(base);
                let parent = s.top_mut().ostack.pop().unwrap();
                self.super_call(s, parent, args, pc, out)
            }
            Instr::SuperCallSpread => {
                let arr = s.top_mut().ostack.pop().unwrap();
                let parent = s.top_mut().ostack.pop().unwrap();
                match &arr {
                    Abs::Ref(a) if array_like_elems(&s.heap, *a).is_some() => {
                        let args = array_like_elems(&s.heap, *a).unwrap();
                        self.super_call(s, parent, args, pc, out)
                    }
                    _ => {
                        let mut escaped = std::collections::HashSet::new();
                        let arr_r = self.operand_rexpr(s, &arr, &mut escaped, out);
                        self.runtime_super(s, parent, arr_r, pc, out)
                    }
                }
            }
            Instr::Call(nargs) => {
                // A standard global function of a choice (`Boolean(c ? o : null)`).
                if let Some(step) = self.call_on_choice(s, *nargs, false, pc, out) {
                    return step;
                }
                self.do_call(s, *nargs, pc, out, Abs::Undef, RetMode::Value, Abs::Undef)
            }
            Instr::CallMethod(nargs) => {
                // `Object.defineProperty` of a choice of objects.
                if let (3, Some(c)) = (*nargs, Js::choice_at(s, 2)) {
                    let len = s.top().ostack.len();
                    if self.is_object_define_property(&s.top().ostack[len - 4]) {
                        let (key, desc) = (s.top().ostack[len - 2].clone(), s.top().ostack[len - 1].clone());
                        if self.choice_define(s, c, &key, &desc, pc, out) {
                            s.top_mut().ostack.truncate(len - 5);
                            return self.push(s, Abs::Ref(c));
                        }
                    }
                    self.escape_choice_at(s, 2, out);
                }
                // A standard global's static method of a choice
                // (`Array.isArray(c ? [1] : null)`).
                if let Some(step) = self.call_on_choice(s, *nargs, true, pc, out) {
                    return step;
                }
                // An intrinsic array method of a choice of arrays.
                if let Some(c) = Js::choice_at(s, nargs + 1) {
                    let len = s.top().ostack.len();
                    let m = match &s.top().ostack[len - nargs - 1] {
                        Abs::Ref(f) => match s.heap.get(f) {
                            Some(HeapObj::Builtin { kind, .. }) => kind.strip_prefix("Array.prototype.").map(str::to_string),
                            _ => None,
                        },
                        _ => None,
                    };
                    let args: Vec<Abs> = s.top().ostack[len - nargs..].to_vec();
                    if let Some(m) = m {
                        if let Some(v) = self.choice_array_call(s, &m, c, &args, pc) {
                            s.top_mut().ostack.truncate(len - nargs - 2);
                            return self.push(s, v);
                        }
                    }
                    self.escape_choice_at(s, nargs + 1, out);
                }
                // Lift the receiver out from under the method value and args.
                let at = s.top().ostack.len() - nargs - 2;
                let recv = s.top_mut().ostack.remove(at);
                self.do_call(s, *nargs, pc, out, recv, RetMode::Value, Abs::Undef)
            }
            Instr::NewOp(nargs) => {
                // `new callee(args)` passes through: bind once to a temp (it is
                // effectful and yields a fresh runtime object), referenced as a
                // dynamic value thereafter. Object args escape.
                let base = s.top().ostack.len() - *nargs;
                let args: Vec<Abs> = s.top_mut().ostack.split_off(base);
                let callee = s.top_mut().ostack.pop().unwrap();
                // A modeled built-in constructor (e.g. `new TextDecoder()`,
                // `new Uint8Array(staticBytes)`): fold to a modeled value when
                // inputs are static, instead of residualizing a `new` call.
                if let Some(name) = self.builtin_ctor_name(&callee, s) {
                    if let Some(v) = self.try_builtin_new(name, &args, s) {
                        s.top_mut().pc += 1;
                        s.top_mut().ostack.push(v);
                        return Step::Continue;
                    }
                }
                let (callee, args) = match self.try_construct(s, callee, args, pc, out) {
                    Ok(step) => return step,
                    Err(back) => back,
                };
                self.sync_globals(s, true, out);
                self.forbid_residual_in_try(s, "a `new` expression");
                let callee_r = match callee {
                    Abs::Dyn(r) => r,
                    // `new` of a known function/closure: it becomes a residual
                    // function (constructors use `this`, so they must not inline).
                    Abs::Ref(addr) => match &s.heap[&addr] {
                        HeapObj::Closure { fid, captured, .. } => {
                            let captured = captured.clone();
                            let rfid = self.residual_fn_for(*fid);
                            let keep = self.caps_kept(rfid, captured.len());
                            let caps: Vec<RExpr> = captured
                                .iter()
                                .zip(&keep)
                                .filter(|(_, k)| **k)
                                .map(|(c, _)| self.materialize_value(c, &s.heap.clone(), out))
                                .collect();
                            RExpr::FnRef { rfid, caps }
                        }
                        _ => panic!("`new` of a non-function object"),
                    },
                    other => panic!("`new` of a non-constructor value: {other:?}"),
                };
                let mut escaped = std::collections::HashSet::new();
                let mut arg_rs = Vec::with_capacity(args.len());
                for a in args {
                    arg_rs.push(self.operand_rexpr(s, &a, &mut escaped, out));
                }
                let dst = Js::opaque_call_var(pc);
                self.emit_temp(s, dst, RExpr::New(Box::new(callee_r), arg_rs), pc, out);
                s.top_mut().pc += 1;
                s.top_mut().ostack.push(Abs::Dyn(RExpr::Var(dst)));
                Step::Continue
            }
            Instr::OpaqueOp { op, arity } => {
                // A choice as the condition of `?:`.
                if *arity == 3 && op == "?:" {
                    self.choice_as_condition(s, 2, out);
                    // A runtime condition choosing an object: a choice (see
                    // `HeapObj::Choice`), when reading the condition again
                    // does nothing.
                    let len = s.top().ostack.len();
                    let (c, t, f) = (s.top().ostack[len - 3].clone(), s.top().ostack[len - 2].clone(), s.top().ostack[len - 1].clone());
                    // (A side that is a choice on the same condition is the
                    // side of it that condition takes there: `c ? (c ? x :
                    // y) : z` is `c ? x : z`.)
                    let settle = |v: Abs, truthy: bool| match &v {
                        Abs::Ref(x) => match s.heap.get(x) {
                            Some(HeapObj::Choice { cond, a, b }) if *cond == c => if truthy { a.clone() } else { b.clone() },
                            _ => v,
                        },
                        _ => v,
                    };
                    let (t, f) = (settle(t, true), settle(f, false));
                    s.top_mut().ostack[len - 2] = t.clone();
                    s.top_mut().ostack[len - 1] = f.clone();
                    let quiet = matches!(&c, Abs::Dyn(e) if !self.throws(e) && !self.converts_unknown_in(s, e));
                    // (Two functions of known code, to a host model that
                    // renders each: a choice of the two, see
                    // `react::Js::react_fn_choice`.)
                    if c.is_dynamic() && !self.choices_off && self.truthy_in(s, &c).is_none() {
                        if let Some((a, b)) = self.react_fn_choice(s, &t, &f) {
                            s.top_mut().ostack.truncate(len - 3);
                            // (The condition read once, where it was.)
                            let c = if quiet {
                                c
                            } else {
                                let v = self.aux_var(60, pc, 0);
                                self.emit_temp(s, v, c.to_rexpr(), pc, out);
                                Abs::Dyn(RExpr::Var(v))
                            };
                            let ch = s.alloc(HeapObj::Choice { cond: c, a, b });
                            return self.push(s, Abs::Ref(ch));
                        }
                    }
                    if quiet && !self.choices_off && self.truthy_in(s, &c).is_none() && self.choosable_pair(s, &t, &f) {
                        s.top_mut().ostack.truncate(len - 3);
                        let ch = s.alloc(HeapObj::Choice { cond: c, a: t, b: f });
                        return self.push(s, Abs::Ref(ch));
                    }
                }
                // `==` / `!=` of a choice and a static value: of each side.
                if *arity == 2 && (op == "==" || op == "!=") {
                    if let Some(r) = self.compare_choice(s, op == "!=", false, out) {
                        return self.push(s, r);
                    }
                }
                // `!` and `typeof` of a choice: of each side.
                if let (1, Some(ch)) = (*arity, Js::choice_at(s, 0)) {
                    let r = match op.as_str() {
                        "!" => self.choice_map(s, ch, &|st, v| self.side_truthy(st, v).map(|t| Abs::Bool(!t))),
                        "typeof" => self.choice_map(s, ch, &|st, v| self.side_typeof(st, v).map(|t| Abs::Str(t.into()))),
                        _ => None,
                    };
                    if let Some(r) = r {
                        s.top_mut().ostack.pop();
                        return self.push(s, r);
                    }
                    self.escape_choice_at(s, 0, out);
                }
                let base = s.top().ostack.len() - *arity;
                let operands: Vec<Abs> = s.top_mut().ostack.split_off(base);
                // ToNumeric of a modeled object: its ToPrimitive, as `x - 0`
                // would (a number either way).
                if op == "tonumeric" && matches!(operands.as_slice(), [Abs::Ref(_)]) {
                    if let Some(folded) = self.try_fold_bin_coerced(s, Bop::Sub, &operands[0], &Abs::Num(JsNum::int(0))) {
                        return self.push(s, folded);
                    }
                }
                // (Of a number: itself.)
                if op == "tonumeric" {
                    if let [Abs::Dyn(e)] = operands.as_slice() {
                        if rexpr_typeof(e) == Some("number") {
                            return self.push(s, operands[0].clone());
                        }
                    }
                }
                // `typeof` of a standard built-in.
                if op == "typeof" {
                    if let [Abs::Dyn(RExpr::Global(g))] = operands.as_slice() {
                        if let Some(t) = builtin_typeof(g).filter(|_| self.pristine(g)) {
                            return self.push(s, Abs::Str(t.to_string()));
                        }
                    }
                    // An expression whose result type is known.
                    if let [Abs::Dyn(e)] = operands.as_slice() {
                        if let Some(t) = rexpr_typeof(e) {
                            return self.push(s, Abs::Str(t.to_string()));
                        }
                        if matches!(e, RExpr::Var(v) if self.symbol_temps.borrow().contains(v)) {
                            return self.push(s, Abs::Str("symbol".into()));
                        }
                    }
                    // A well-known symbol.
                    if let [v] = operands.as_slice() {
                        if self.well_known_symbol(v).is_some() {
                            return self.push(s, Abs::Str("symbol".into()));
                        }
                    }
                    // A built-in constructor's `prototype`.
                    if let [Abs::Dyn(RExpr::Get(c, k))] = operands.as_slice() {
                        if let (RExpr::Global(g), "prototype") = (&**c, k.as_str()) {
                            if let Some(t) = builtin_prototype_typeof(g).filter(|_| self.pristine(g)) {
                                return self.push(s, Abs::Str(t.to_string()));
                            }
                        }
                    }
                }
                // `key in obj` folds to a static boolean when both are static:
                // the membership decision is exactly what an interpreter's memo
                // lookup needs to decide control flow at specialization time
                // (`if (k in memo) ...`). Own data fields count, as do the
                // `Object.prototype` members the own-fields model can't represent
                // (`toString`, ...) — matching `Instr::GetProp`'s escape rule, so
                // this is sound. A dynamic key or a non-object base falls through
                // to residualize. (Array `in` is left to residualize: a hole vs a
                // present `undefined` are indistinguishable in the abstract model.)
                if op == "in" && operands.len() == 2 && is_global_object(&operands[1]) {
                    // `"x" in globalThis` for a global the program assigned:
                    // there. Otherwise the test reads the global object at
                    // runtime: the assigned globals are written out first.
                    if let Abs::Str(k) = &operands[0] {
                        if s.globals.contains_key(k) && !self.is_lexical_global(k) {
                            return self.push(s, Abs::Bool(true));
                        }
                    }
                    self.sync_globals(s, false, out);
                }
                if op == "in" && operands.len() == 2 {
                    // An index of a modeled array: an element, not a hole.
                    if let Abs::Ref(addr) = &operands[1] {
                        if let HeapObj::Array(xs) = &s.heap[addr] {
                            let idx = match &operands[0] {
                                Abs::Num(n) => n.as_index().filter(|i| JsNum::int(*i as i64) == *n),
                                Abs::Str(k) => JsNum::parse(k).as_index().filter(|i| JsNum::int(*i as i64).to_js_string() == *k),
                                _ => None,
                            };
                            if let Some(i) = idx {
                                return self.push(s, Abs::Bool(xs.has(i)));
                            }
                            if matches!(&operands[0], Abs::Str(k) if k == "length") {
                                return self.push(s, Abs::Bool(true));
                            }
                        }
                    }
                    let key = object_key(&s.heap, &operands[1], operands[0].clone());
                    if let (Abs::Str(k), Abs::Ref(addr)) = (&key, &operands[1]) {
                        if matches!(&s.heap[addr], HeapObj::Object { .. } | HeapObj::Closure { .. }) {
                            if k == "prototype" {
                                self.ensure_prototype(s, *addr);
                            }
                            let present = match lookup_prop(&s.heap, *addr, k) {
                                Found::Data(_) | Found::Accessor { .. } => Some(true),
                                Found::Missing => Some(false),
                                // On an intrinsic prototype: present (those
                                // are real members), except a function's
                                // `caller`/`arguments`, which depend on mode.
                                Found::Unknown => (!matches!(k.as_str(), "caller" | "arguments")).then_some(true),
                            };
                            if let Some(p) = present {
                                return self.push(s, Abs::Bool(p));
                            }
                        }
                    }
                }
                if op == TEMPLATE_TO_STRING && operands.len() == 1 && matches!(operands[0], Abs::Ref(_)) {
                    if let Some(st) = self.to_string_static(s, &operands[0]) {
                        return self.push(s, Abs::Str(st));
                    }
                }
                if op == "typeof" && operands.len() == 1 {
                    if let Abs::Ref(a) = &operands[0] {
                        let t = match &s.heap[a] {
                            HeapObj::Closure { .. } => "function",
                            HeapObj::Builtin { kind, .. } if kind.contains(".prototype.") || kind.starts_with("Array.") || react::is_callable_model(kind) => "function",
                            HeapObj::Builtin { .. } => "object",
                            _ => "object",
                        };
                        return self.push(s, Abs::Str(t.to_string()));
                    }
                }
                if op == "instanceof" && operands.len() == 2 {
                    if let Some(b) = self.static_instanceof(s, &operands[0], &operands[1]) {
                        return self.push(s, Abs::Bool(b));
                    }
                }
                // Operators we pass through verbatim but can still *fold* when
                // their operands are static (`!`, `~`, `?:`, `&&`, `||`, `??`,
                // loose `==`/`!=`). This keeps a static computation static: an
                // interpreter's `pc = !flag ? L1 : L2` must not go dynamic just
                // because `!`/`?:` aren't arithmetic, or the dispatch loop
                // residualizes and unrolls forever.
                if let Some(folded) = fold_opaque(op, &operands) {
                    return self.push(s, folded);
                }
                // `c ? x : y`: each side as its side of `c` makes it.
                let operands = if op == "?:" && operands.len() == 3 && !self.facts_off {
                    let mut operands = operands;
                    if let Abs::Dyn(c) = &operands[0] {
                        if let Some(c2) = self.condition_through_cases(&s.facts, c) {
                            operands[0] = Abs::Dyn(c2);
                        }
                    }
                    if let Abs::Dyn(c) = &operands[0] {
                        let side = |v: &Abs, truth: bool| -> Abs {
                            let Abs::Dyn(e) = v else { return v.clone() };
                            let mut f = s.facts.clone();
                            crate::facts::learn(&mut f, c, truth, self.typed_intrinsics());
                            let e2 = self.simplify_with(&f, e);
                            if e2 == *e {
                                return v.clone();
                            }
                            match Info::of_const(&e2) {
                                Some(_) => Abs::from_const_rexpr(&e2).unwrap_or(Abs::Dyn(e2)),
                                None => Abs::Dyn(e2),
                            }
                        };
                        vec![operands[0].clone(), side(&operands[1], true), side(&operands[2], false)]
                    } else {
                        operands
                    }
                } else {
                    operands
                };
                if let Some(v) = self.decide_opaque(s, op, &operands) {
                    // (The operands not kept as the value still run.)
                    let dropped: Vec<&Abs> = operands.iter().filter(|x| **x != v).collect();
                    self.keep_effects(s, &dropped, pc, out);
                    return self.push(s, v);
                }
                // An operator converting an object whose `valueOf`/`toString`
                // is the program's own runs that code (`in` converts only its
                // key): a runtime call, in program order.
                let converted: &[Abs] = match op.as_str() {
                    "typeof" | "!" | "&&" | "||" | "??" | "?:" | "void" | "instanceof" => &[],
                    "in" => &operands[..1],
                    _ => &operands,
                };
                if converted.iter().any(|v| self.user_conversion(s, v)) {
                    let mut escaped = std::collections::HashSet::new();
                    let mut args = Vec::with_capacity(operands.len());
                    for a in operands {
                        args.push(self.operand_rexpr(s, &a, &mut escaped, out));
                    }
                    let r = self.runtime_eval(s, RExpr::Opaque(op.clone(), args), pc, out);
                    return self.push(s, r);
                }
                // Otherwise the operation is unmodeled, so the result is dynamic.
                // A heap object operand escapes (it could be mutated by the op).
                let mut escaped = std::collections::HashSet::new();
                let mut args = Vec::with_capacity(operands.len());
                for a in operands {
                    args.push(self.operand_rexpr(s, &a, &mut escaped, out));
                }
                self.push(s, Abs::Dyn(RExpr::Opaque(op.clone(), args)))
            }
            Instr::Jmp(t) => self.jump_to(pc, *t, s, out),
            Instr::JmpIfFalsy(t) => {
                // A choice: its condition, when the sides' truthiness is
                // known (the same, or one each way).
                self.choice_as_condition(s, 0, out);
                let c = s.top_mut().ostack.pop().unwrap();
                let c = match &c {
                    Abs::Dyn(e) if !self.facts_off => self.condition_through_cases(&s.facts, e).map(Abs::Dyn).unwrap_or(c),
                    _ => c,
                };
                let truth = self.truthy_in(s, &c);
                // (A runtime condition the facts decide still runs for what
                // it does: it may throw, or convert a value with user code.)
                if truth.is_some() && c.truthy().is_none() {
                    self.keep_effects(s, &[&c], pc, out);
                }
                if let Some(&head) = self.loop_cond_of.get(&pc) {
                    let dynamic = truth.is_none();
                    let key = self.loop_ctx(s, head);
                    let mut seen = self.loop_cond_seen.borrow_mut();
                    let e = seen.entry(key).or_insert(false);
                    *e = *e || dynamic;
                }
                if truth.is_none() {
                    if let Some(heads) = self.loop_exit_branch_of.get(&pc) {
                        let keys: Vec<LoopCtx> = heads.iter().map(|&h| self.loop_ctx(s, h)).collect();
                        self.loop_exit_dynamic.borrow_mut().extend(keys);
                    }
                }
                match truth {
                    Some(falsy) => {
                        // falsy => take the jump (to else / past loop)
                        s.top_mut().pc = if !falsy { *t } else { pc + 1 };
                        Step::Continue
                    }
                    None => {
                        // Arms that do nothing at runtime need no branch.
                        if let Some(merged) = self.try_if_convert(s, &c, pc, *t, out) {
                            *s = merged;
                            return Step::Continue;
                        }
                        // Arrays/objects mutated in either arm must escape to a
                        // residual variable *before* we split, so the conditional
                        // mutations residualize and both arms rejoin identically.
                        // The condition stays on the operand stack meanwhile, so
                        // if that reassigns a variable it reads, it is frozen to
                        // the old value like any other live reader.
                        let hm = self.if_heap_modified[pc].clone();
                        let c = if hm.is_empty() {
                            c
                        } else {
                            s.top_mut().ostack.push(c);
                            self.materialize(s, &hm, out);
                            s.top_mut().ostack.pop().unwrap()
                        };
                        // Likewise a read still pending (`o.k` on the operand
                        // stack or in a slot) when an arm calls a function: the
                        // arm whose call runs at runtime freezes it, the other
                        // would keep it, and the two would not rejoin. Read
                        // now, before either.
                        let c = if self.if_arm_calls[pc] {
                            s.top_mut().ostack.push(c);
                            self.freeze_before_opaque_call(s, pc, out);
                            s.top_mut().ostack.pop().unwrap()
                        } else {
                            c
                        };
                        let r = c.to_rexpr();
                        // (Evaluating the condition may throw inside a try: a
                        // read of a property of a value that may be nullish, a
                        // call. A comparison's conversion is not counted here,
                        // as before: a Symbol compared inside a try is a known
                        // gap.)
                        if self.throws(&r) {
                            self.forbid_residual_in_try(s, "a may-throw branch condition");
                        }
                        if env_flag!("DYNBR_DEBUG") {
                            eprintln!("[DYNBR] {} pc={} cond={:?}", self.names[s.top().func], pc, r);
                        }
                        // Every inlined activation on the stack has now branched
                        // dynamically: remember its context (see `do_call`).
                        {
                            let mut bc = self.branched_contexts.borrow_mut();
                            for f in s.frames.iter().skip(1) {
                                bc.insert((f.func, f.entry_skel.clone()));
                            }
                        }
                        let mut tstate = s.clone();
                        tstate.top_mut().pc = *t; // falsy branch
                        tstate.top_mut().dyn_ctl = true;
                        tstate.top_mut().branched = true;
                        tstate.branched_since_head = true;
                        let mut fstate = s.clone();
                        fstate.top_mut().pc = pc + 1; // truthy branch
                        fstate.top_mut().dyn_ctl = true;
                        fstate.top_mut().branched = true;
                        fstate.branched_since_head = true;
                        // Only schedule a join merge when arms assign primitive
                        // slots differently. With nothing to merge (e.g. an empty
                        // else, or arms that only push to an already-escaped
                        // array), a marker would just make the arms' states differ
                        // by the un-popped stack and block the natural merge.
                        for (end, mods, globals) in &self.if_forward_joins[pc] {
                            let j = PendingJoin { start: pc, end: *end, depth: s.frames.len(), mods: mods.clone(), globals: globals.clone() };
                            tstate.pending_joins.push(j.clone());
                            fstate.pending_joins.push(j);
                        }
                        if let Some((end, mods)) = &self.if_join[pc] {
                            let globals = &self.if_global_mods[pc];
                            if !mods.is_empty() || !globals.is_empty() {
                                let j = PendingJoin { start: pc, end: *end, depth: s.frames.len(), mods: mods.clone(), globals: globals.clone() };
                                tstate.pending_joins.push(j.clone());
                                fstate.pending_joins.push(j);
                            }
                        }
                        // Block boundary: drop dead locals, then reclaim heap
                        // garbage in each successor.
                        self.clear_dead(&mut tstate);
                        self.clear_dead(&mut fstate);
                        tstate.gc();
                        fstate.gc();
                        Step::Branch {
                            cond: Cond::Falsy(r),
                            t: tstate,
                            f: fstate,
                        }
                    }
                }
            }
            Instr::Ret => self.ret_step(s, pc, out),
            Instr::RerunAtRuntime => {
                // The call again, at runtime: the function's own source
                // (with its captures) called with this frame's `this` and
                // arguments; its value is returned.
                let f = s.top().clone();
                let fid = f.func;
                let (ncap, nparams) = (self.ncaptured[fid], self.nparams[fid]);
                let mut escaped = std::collections::HashSet::new();
                let caps: Vec<RExpr> = (0..ncap).map(|i| self.operand_rexpr(s, &f.locals[i].clone(), &mut escaped, out)).collect();
                let rfid = self.residual_fn_for(fid);
                let mut args = vec![self.operand_rexpr(s, &f.this.clone(), &mut escaped, out)];
                for j in 0..nparams {
                    let a = s.top().locals[ncap + j].clone();
                    args.push(self.operand_rexpr(s, &a, &mut escaped, out));
                }
                let callee = RExpr::Get(Box::new(RExpr::FnRef { rfid, caps }), "call".into());
                let v = self.runtime_call(s, callee, args, pc, out);
                s.top_mut().ostack.push(v);
                self.ret_step(s, pc, out)
            }
        }
    }

    fn generalize_inner(&self, seen: &State, from: &State, out: &mut Vec<Op>) -> State {
        // Two paths that differ only in what they know: the facts both hold.
        if same_but_facts(seen, from) {
            let mut g = from.clone();
            self.merge_facts(seen, &mut g, &[]);
            return g;
        }
        // Two paths that differ only in what runtime code may have done on
        // one of them (escapes, forgotten functions, globals): the precise
        // forward join.
        if self.join_mergeable(seen, from) {
            return self.join_generalize(seen, from, out);
        }
        let n0 = out.len();
        // Only local primitive slots of the top frame are generalized (loop
        // induction variables). Heap divergence is out of scope.
        let mut g = from.clone();
        if g.globals != seen.globals {
            self.sync_globals(&mut g, true, out);
        }
        let fi = g.frames.len() - 1;
        let slots: Vec<usize> = (0..g.frames[fi].locals.len())
            .filter(|&slot| seen.frames[fi].locals[slot] != from.frames[fi].locals[slot])
            .collect();
        if env_flag!("GENSTATE_DEBUG") {
            let gs = |st: &State| -> Vec<(usize, u8, Option<usize>)> {
                st.heap
                    .iter()
                    .filter_map(|(a, o)| match o {
                        HeapObj::Generator { state, frame, .. } => Some((*a, *state, frame.as_ref().map(|f| f.pc))),
                        _ => None,
                    })
                    .collect()
            };
            eprintln!("[GENSTATE] pc={} seen={:?} from={:?}", from.frames[from.frames.len() - 1].pc, gs(seen), gs(from));
        }
        if env_flag!("GEN_DEBUG") {
            eprintln!(
                "[GEN] pc={} chslots={:?} | from.locals={:?} ostack={} heap={} | seen.locals={:?} sheap={}",
                from.frames[fi].pc,
                slots,
                from.frames[fi].locals,
                from.frames[fi].ostack.len(),
                from.heap.len(),
                seen.frames[fi].locals,
                seen.heap.len(),
            );
            if slots.is_empty() {
                let sk: std::collections::BTreeSet<usize> = seen.heap.keys().copied().collect();
                let fk: std::collections::BTreeSet<usize> = from.heap.keys().copied().collect();
                let only_from: Vec<usize> = fk.difference(&sk).copied().collect();
                let only_seen: Vec<usize> = sk.difference(&fk).copied().collect();
                eprintln!(
                    "[GEN-HEAP] only in from={:?} | only in seen={:?}",
                    only_from
                        .iter()
                        .map(|a| (a, from.heap.get(a)))
                        .collect::<Vec<_>>(),
                    only_seen
                        .iter()
                        .map(|a| (a, seen.heap.get(a)))
                        .collect::<Vec<_>>(),
                );
                if env_flag!("HEAP_DUMP") {
                    let dump = |label: &str, st: &State| {
                        let fi3 = st.frames.len() - 1;
                        for (slot, v) in st.frames[fi3].locals.iter().enumerate() {
                            if let Abs::Ref(a) = v {
                                eprintln!("  {label} slot{slot} -> @{a} = {:?}", st.heap.get(a));
                            }
                        }
                    };
                    dump("FROM", from);
                    dump("SEEN", seen);
                }
            }
        }
        // Primitive fields of heap objects updated in place (an array of
        // registers) generalize alongside the locals, in the same simultaneous
        // assignment. Skipped when a heap ref slot is itself being materialized.
        let fields = if slots.iter().any(|&sl| matches!(g.frames[fi].locals[sl], Abs::Ref(_)))
            || seen.frames.len() != from.frames.len()
            || seen.frames[..fi] != from.frames[..fi]
        {
            Vec::new()
        } else {
            self.heap_field_changes(&seen.heap, &from.heap).map(|(c, _)| c).unwrap_or_default()
        };
        if env_flag!("GEN_DEBUG") && !fields.is_empty() {
            for &(addr, idx) in &fields {
                let get = |h: &Heap| match h.get(&addr) {
                    Some(HeapObj::Array(xs)) => format!("{:?}", xs.get(idx)),
                    Some(o @ HeapObj::Object { .. }) => format!("{:?}", o.children().get(idx)),
                    _ => "?".into(),
                };
                let callers_equal = seen.frames[..fi] == from.frames[..fi];
                eprintln!("[GEN-FIELD] @{addr}[{idx}] seen={} from={} frames={}/{} callers_equal={callers_equal}", get(&seen.heap), get(&from.heap), seen.frames.len(), from.frames.len());
            }
        }
        // Objects that changed SHAPE between the two visits (an array that
        // grew, an object that gained a property), typically through a call
        // in the loop body that mutates state the loop's own code never
        // names: the loop builds them up without bound, so they become
        // runtime values here and their mutations residualize.
        if seen.frames.len() == from.frames.len() && seen.frames[..fi] == from.frames[..fi] {
            // Only objects the state can still reach: an unreachable one (a
            // generator completed on this path, say) is garbage, and escaping
            // it would materialize a dead object into the variable of a live
            // one.
            g.gc();
            for addr in self.heap_shape_changes(&seen.heap, &g.heap) {
                if g.heap.contains_key(&addr) {
                    if env_flag!("GEN_DEBUG") {
                        eprintln!("[GEN-SHAPE] escape @{addr}");
                    }
                    let before = out.len();
                    self.escape(&mut g, addr, &mut std::collections::HashSet::new(), out);
                    if env_flag!("GEN_DEBUG") {
                        eprintln!("[GEN-SHAPE] ops {:?} -> locals {:?}", &out[before..], g.frames[fi].locals);
                    }
                }
            }
        }
        self.materialize_with_fields(&mut g, &slots, &fields, out);
        self.merge_facts(seen, &mut g, &out[n0..]);
        // An escaped object is garbage now (its references became its runtime
        // variable): left in the heap, a later freeze would still find the
        // pending reads it held (reading a variable the loop has not assigned
        // yet on entry).
        g.gc();
        g
    }

    /// Update `st`'s facts for the variables `ops` define, in order: an
    /// assigned variable holds its expression's value; one a residual `try`
    /// may have assigned is no longer known.
    fn track_defs(&self, st: &mut State, ops: &[Op]) {
        if self.facts_off || env_flag!("PE_NO_TRACK") {
            self.pending_fixed.borrow_mut().clear();
            self.pending_info.borrow_mut().clear();
            return;
        }
        self.track_defs_inner(st, ops);
        self.pending_fixed.borrow_mut().clear();
        self.pending_info.borrow_mut().clear();
    }

    fn track_defs_inner(&self, st: &mut State, ops: &[Op]) {
        for op in ops {
            // (A fact whose cases name a variable this assigns no longer
            // holds.)
            let mut defs = Vec::new();
            op_defs_deep(op, &mut defs);
            for d in &defs {
                if st.facts.values().any(|i| i.mentions(*d)) {
                    st.facts = st.facts.iter().filter(|(_, i)| !i.mentions(*d)).map(|(k, i)| (*k, i.clone())).collect();
                }
            }
            match op {
                Op::Assign { var, expr } | Op::Eval { dst: var, expr } => {
                    // (Only the type: a value's exact constant or range would
                    // tell a loop's first iteration from its later ones, where
                    // the states are otherwise the same and the loop ties.)
                    let info = {
                        let facts = &st.facts;
                        let lookup = |v: usize| facts.get(&v).cloned();
                        let full = crate::facts::info_of(expr, &lookup, self.typed_intrinsics());
                        // (A declared unknown value: what is declared.)
                        match self.declared_types.borrow().get(var) {
                            Some((e, info)) if e == expr => info.clone(),
                            _ => crate::facts::Info { types: full.types, ..crate::facts::Info::top() },
                        }
                    };
                    let info = self.pending_info.borrow().get(var).cloned().unwrap_or(info);
                    if info.is_top() {
                        st.facts.remove(var);
                    } else {
                        st.facts.insert(*var, info);
                    }
                }
                Op::NewObject { dst, .. } | Op::NewArray { dst, .. } if self.pending_info.borrow().contains_key(dst) => {
                    let info = self.pending_info.borrow()[dst].clone();
                    st.facts.insert(*dst, info);
                }
                Op::NewObject { dst, .. } | Op::NewArray { dst, .. } => match self.pending_fixed.borrow().get(dst) {
                    Some(fixed) => {
                        st.facts.insert(*dst, Info { types: crate::facts::T_OBJ, truthy: Some(true), fixed: fixed.clone(), ..Info::top() });
                    }
                    None => {
                        st.facts.remove(dst);
                    }
                },
                Op::Try { .. } => {
                    let mut defs = Vec::new();
                    op_defs_deep(op, &mut defs);
                    for d in defs {
                        st.facts.remove(&d);
                    }
                }
                _ => {}
            }
        }
    }

    /// The typed intrinsics, when the environment defines them.
    fn typed_intrinsics(&self) -> &'static [&'static str] {
        if self.intrinsics.is_empty() {
            &[]
        } else {
            TYPED_INTRINSICS
        }
    }

    /// Weaken `g`'s facts to those `seen` shares (a merge of two paths at
    /// one point), leaving out the variables `ops` (the bridge into the
    /// merged state) assign. At a loop head a bound the two disagree on is
    /// dropped, so a loop's facts settle.
    fn merge_facts(&self, seen: &State, g: &mut State, ops: &[Op]) {
        let mut defs = Vec::new();
        for op in ops {
            op_defs_deep(op, &mut defs);
        }
        let mut a = seen.facts.clone();
        let mut b = g.facts.clone();
        for d in &defs {
            a.remove(d);
            b.remove(d);
        }
        let widen = self.loop_head.get(g.top().pc).copied().unwrap_or(false);
        g.facts = crate::facts::merge(&a, &b, widen);
    }

    /// The facts' info about an abstract value (`None` for a heap object).
    fn info_abs(&self, s: &State, v: &Abs) -> Option<crate::facts::Info> {
        match v {
            Abs::Ref(_) => None,
            Abs::Dyn(e) => {
                if self.env_intrinsic(v).is_some() {
                    return Some(crate::facts::Info { truthy: Some(true), ..crate::facts::Info::top() }).map(|mut i| {
                        i.types = crate::facts::T_FUNC;
                        i
                    });
                }
                let lookup = |x: usize| {
                    s.facts.get(&x).cloned().or_else(|| {
                        // (An escaped object's variable.)
                        (x >= 100_000
                            && s.escaped.contains(&(x - 100_000))
                            && Js::escape_var(x - 100_000) == x
                            && !self.maybe_primitive_escapes.borrow().contains(&x))
                            .then(|| Info { types: crate::facts::T_OBJ | crate::facts::T_FUNC, truthy: Some(true), ..Info::top() })
                    })
                };
                Some(crate::facts::info_of(e, &lookup, self.typed_intrinsics()))
            }
            prim => crate::facts::Info::of_const(&prim.to_rexpr()),
        }
    }

    /// Truthiness, from the value or what the path knows of it.
    fn truthy_in(&self, s: &State, v: &Abs) -> Option<bool> {
        if let Some(t) = v.truthy() {
            return Some(t);
        }
        self.info_abs(s, v).and_then(|i| i.truthiness())
    }

    /// `a op b` decided by what the path knows of the operands (`x > 3`
    /// after `x > 5`, `x === "a"` after `x !== "a"`).
    fn decide_bin(&self, s: &State, op: Bop, a: &Abs, b: &Abs) -> Option<Abs> {
        if !a.is_dynamic() && !b.is_dynamic() {
            return None;
        }
        // (The global object is itself.)
        if matches!(op, Bop::Eq | Bop::Ne) && is_global_object(a) && is_global_object(b) {
            return Some(Abs::Bool(op == Bop::Eq));
        }
        let (ia, ib) = (self.info_abs(s, a)?, self.info_abs(s, b)?);
        let r = match op {
            Bop::Lt | Bop::Le | Bop::Gt | Bop::Ge => crate::facts::decide_rel(op, &ia, &ib)?,
            Bop::Eq => crate::facts::decide_strict_eq(&ia, &ib)?,
            Bop::Ne => !crate::facts::decide_strict_eq(&ia, &ib)?,
            _ => return None,
        };
        Some(Abs::Bool(r))
    }

    /// An unmodeled operator decided by what the path knows of its operands:
    /// `typeof`, `!`, `== null`, and `?:`/`&&`/`||` with a settled condition.
    fn decide_opaque(&self, s: &State, op: &str, xs: &[Abs]) -> Option<Abs> {
        if !xs.iter().any(|x| x.is_dynamic()) {
            return None;
        }
        match (op, xs) {
            ("typeof", [x]) => self.info_abs(s, x)?.typeof_name().map(|t| Abs::Str(t.to_string())),
            ("!", [x]) => self.truthy_in(s, x).map(|t| Abs::Bool(!t)),
            ("==" | "!=", [x, y]) => {
                let nullish = |v: &Abs| matches!(v, Abs::Null | Abs::Undef);
                let other = if nullish(y) { x } else if nullish(x) { y } else { return None };
                let r = crate::facts::decide_nullish(&self.info_abs(s, other)?)?;
                Some(Abs::Bool(if op == "==" { r } else { !r }))
            }
            ("?:", [c, t, f]) => self.truthy_in(s, c).map(|b| if b { t.clone() } else { f.clone() }),
            ("&&", [a, b]) => self.truthy_in(s, a).map(|t| if t { b.clone() } else { a.clone() }),
            ("||", [a, b]) => self.truthy_in(s, a).map(|t| if t { a.clone() } else { b.clone() }),
            _ => None,
        }
    }

    /// If-conversion. A dynamic branch of an `if` (or `?:`, `&&`, `||`, `??`)
    /// whose two arms reach the join doing nothing at runtime (no residual
    /// operation: they only compute values and make fresh objects) needs no
    /// residual branch. Each arm runs on its own copy of the state (knowing
    /// its side of the condition); the two meet at the join with every live
    /// value that differs chosen by the condition (`c ? a : b`), an object an
    /// arm made written as a literal there. `None` (nothing changed) when an
    /// arm does anything else or takes more than a few steps.
    fn try_if_convert(&self, s: &State, c: &Abs, pc: usize, else_pc: usize, out: &mut Vec<Op>) -> Option<State> {
        const ARM_STEPS: usize = 64;
        if env_flag!("IFCONV_DEBUG") {
            eprintln!("[IFCONV] try pc={pc} probing={} handlers={} join={:?}", self.probing.get(), s.handlers.len(), self.if_join.get(pc).and_then(|j| j.as_ref()).map(|j| j.0));
        }
        if self.facts_off || self.probing.get() || !s.handlers.is_empty() || env_flag!("PE_NO_IFCONV") {
            return None;
        }
        let (end, _) = self.if_join.get(pc)?.as_ref()?;
        let end = *end;
        if self.halt_at.borrow().iter().any(|&h| h > pc && h <= end) {
            return None;
        }
        let Abs::Dyn(r) = c else { return None };
        // (Arms that call code are left alone: a call's specialization would
        // record side tables an abandoned attempt could not take back. A
        // call of a host model's function that only makes a value, decided
        // as the arm runs, is no such call: see `pure_model_callee`.)
        if self.code[pc + 1..end].iter().any(|i| {
            matches!(
                i,
                Instr::NewOp(_)
                    | Instr::SuperCall(_)
                    | Instr::SuperCallSpread
                    | Instr::Yield
                    | Instr::Await
                    | Instr::PushHandler { .. }
                    | Instr::TryFinally { .. }
                    | Instr::Throw
                    | Instr::Ret
                    | Instr::RerunAtRuntime
                    | Instr::GetIter
                    | Instr::IterClose
            )
        }) {
            return None;
        }
        let depth = s.frames.len();
        let saved = (
            self.materialized_fids.borrow().clone(),
            self.shared_fn_objects.borrow().clone(),
            self.try_taint.get(),
            self.branched_contexts.borrow().clone(),
            self.loop_cond_seen.borrow().clone(),
            self.loop_exit_dynamic.borrow().clone(),
        );
        let restore = || {
            *self.materialized_fids.borrow_mut() = saved.0.clone();
            *self.shared_fn_objects.borrow_mut() = saved.1.clone();
            self.try_taint.set(saved.2);
            *self.branched_contexts.borrow_mut() = saved.3.clone();
            *self.loop_cond_seen.borrow_mut() = saved.4.clone();
            *self.loop_exit_dynamic.borrow_mut() = saved.5.clone();
        };
        // (In a root's model body, an arm may do at runtime what each of its
        // ops guarded by the condition does: see `guard_arm_ops`.)
        let guarded = self.react.is_some() && self.react_building.get().is_some();
        let saved_types = guarded.then(|| self.declared_types.borrow().clone());
        // Run an arm to the join, its runtime ops into `ops`; false if it
        // does anything at runtime (but what `guarded` allows) or leaves the
        // `if` (a `break`, a `continue`, a loop).
        let run = |st: &mut State, ops: &mut Vec<Op>| -> bool {
            let mut at_entry = false;
            for _ in 0..ARM_STEPS {
                if st.frames.len() == depth && st.top().pc == end {
                    return true;
                }
                let at = st.top().pc;
                if st.frames.len() != depth || !(at > pc && at < end) {
                    return false;
                }
                if env_flag!("IFCONV_TRACE") {
                    eprintln!("[IFCONV]   pc={at} depth={} {:?}", st.frames.len(), self.code.get(at));
                }
                if let Some(Instr::Call(n) | Instr::CallMethod(n)) = self.code.get(at) {
                    let len = st.top().ostack.len();
                    let pure = len > *n && self.pure_model_callee(st, &st.top().ostack[len - n - 1]);
                    if !pure {
                        if env_flag!("IFCONV_DEBUG") {
                            eprintln!("[IFCONV]   call at pc={at}: not a host model's value-making function");
                        }
                        return false;
                    }
                }
                let n0 = ops.len();
                let step = self.step(st, ops, at_entry);
                let quiet = ops.len() == n0 || (guarded && ops[n0..].iter().all(Js::guardable_op));
                match step {
                    Step::Continue if quiet => at_entry = false,
                    // (A jump within the arm, or a block boundary: the next
                    // step starts a block, as the engine's would.)
                    Step::Jump(next) if quiet => {
                        *st = next;
                        at_entry = true;
                    }
                    other => {
                        if env_flag!("IFCONV_DEBUG") {
                            let kind = match other {
                                Step::Continue => "continue",
                                Step::Jump(_) => "jump",
                                Step::Branch { .. } => "branch",
                                Step::Halt => "halt",
                            };
                            eprintln!("[IFCONV]   step at pc={at} {:?}: {kind}, ops {:?}", self.code.get(at), ops);
                        }
                        return false;
                    }
                }
            }
            false
        };
        let restore_all = || {
            restore();
            if let Some(t) = &saved_types {
                *self.declared_types.borrow_mut() = t.clone();
            }
        };
        let base = s.next_addr;
        let dbg = env_flag!("IFCONV_DEBUG");
        let (mut ops_t, mut ops_f) = (Vec::new(), Vec::new());
        let mut st_t = s.clone();
        st_t.top_mut().pc = pc + 1;
        crate::facts::learn(&mut st_t.facts, r, true, self.typed_intrinsics());
        if !run(&mut st_t, &mut ops_t) {
            if dbg {
                eprintln!("[IFCONV] pc={pc} end={end}: truthy arm stopped at pc={} {:?}", st_t.top().pc, self.code.get(st_t.top().pc));
            }
            restore_all();
            return None;
        }
        let mut st_f = s.clone();
        st_f.top_mut().pc = else_pc;
        st_f.next_addr = st_t.next_addr;
        crate::facts::learn(&mut st_f.facts, r, false, self.typed_intrinsics());
        if !run(&mut st_f, &mut ops_f) {
            if dbg {
                eprintln!("[IFCONV] pc={pc} end={end}: falsy arm stopped at pc={} {:?}", st_f.top().pc, self.code.get(st_f.top().pc));
            }
            restore_all();
            return None;
        }
        // (Arms that did something at runtime: the condition read once,
        // first, then each arm's ops guarded by it.)
        let mut pre = Vec::new();
        let mut defined = std::collections::HashSet::new();
        let cond = if ops_t.is_empty() && ops_f.is_empty() {
            r.clone()
        } else {
            let c = match r {
                RExpr::Var(_) | RExpr::Global(_) => r.clone(),
                e if Info::of_const(e).is_some() => r.clone(),
                _ => {
                    let t = self.aux_var(61, pc, 0);
                    pre.push(Op::Assign { var: t, expr: r.clone() });
                    RExpr::Var(t)
                }
            };
            for op in ops_t.iter().chain(ops_f.iter()) {
                let mut d = Vec::new();
                op_defs_deep(op, &mut d);
                defined.extend(d);
            }
            pre.extend(ops_t.into_iter().map(|op| Js::guard_op(op, &c, true)));
            pre.extend(ops_f.into_iter().map(|op| Js::guard_op(op, &c, false)));
            c
        };
        let mut merged_out = Vec::new();
        match self.merge_arms(s, &st_t, &st_f, &cond, base, pc, end, &defined, &mut merged_out) {
            Ok(m) => {
                out.extend(pre);
                out.extend(merged_out);
                Some(m)
            }
            Err(why) => {
                if dbg {
                    eprintln!("[IFCONV] pc={pc} end={end}: arms do not merge: {why}");
                }
                restore_all();
                None
            }
        }
    }

    /// Whether a runtime op an if-converted arm made can run guarded by the
    /// branch's condition (see `guard_op`): an assignment, an evaluation, an
    /// effect, or a fresh literal object or array.
    fn guardable_op(op: &Op) -> bool {
        matches!(op, Op::Assign { .. } | Op::Eval { .. } | Op::Effect(_) | Op::NewObject { .. } | Op::NewArray { .. })
    }

    /// `op`, which an arm of a branch on `c` made (the truthy one when
    /// `truthy`), run only where that arm is: `v = e` as `v = c ? e : v`,
    /// `e;` as `c && e;` (`c || e;` for the falsy arm). Its effects and
    /// exceptions happen where the arm's did; a variable it does not assign
    /// keeps its value.
    fn guard_op(op: Op, c: &RExpr, truthy: bool) -> Op {
        let pick = |v: usize, e: RExpr| {
            let (a, b) = if truthy { (e, RExpr::Var(v)) } else { (RExpr::Var(v), e) };
            Op::Assign { var: v, expr: RExpr::Opaque("?:".into(), vec![c.clone(), a, b]) }
        };
        match op {
            Op::Assign { var, expr } | Op::Eval { dst: var, expr } => pick(var, expr),
            Op::NewObject { dst, fields } => pick(dst, RExpr::ObjectLit(fields)),
            Op::NewArray { dst, elems } => pick(dst, RExpr::ArrayLit(elems)),
            Op::Effect(e) => Op::Effect(RExpr::Opaque(if truthy { "&&" } else { "||" }.into(), vec![c.clone(), e])),
            other => unreachable!("an op guardable_op allows: {other:?}"),
        }
    }

    /// The state after an if-converted branch (see `try_if_convert`): `a`
    /// (the truthy arm) and `b` (the falsy one) meet at `end`.
    #[allow(clippy::too_many_arguments)]
    ///
    /// `defined`: the variables the arms' runtime ops assign (what is known
    /// of one before the branch no longer holds).
    #[allow(clippy::too_many_arguments)]
    fn merge_arms(&self, s: &State, a: &State, b: &State, cond: &RExpr, base: usize, pc: usize, end: usize, defined: &std::collections::HashSet<usize>, out: &mut Vec<Op>) -> Result<State, &'static str> {
        let fi = a.frames.len() - 1;
        if a.frames.len() != b.frames.len() || a.frames[..fi] != b.frames[..fi] {
            return Err("frames differ");
        }
        let (fa, fb) = (&a.frames[fi], &b.frames[fi]);
        if fa.func != fb.func || fa.ostack != fb.ostack || fa.this != fb.this || fa.ret != fb.ret || fa.new_target != fb.new_target || fa.generator != fb.generator || fa.locals.len() != fb.locals.len() {
            return Err("top frame differs");
        }
        if a.globals != b.globals || a.fns != b.fns || a.pending_joins != b.pending_joins || a.handlers != b.handlers || a.escaped != b.escaped {
            return Err("globals/fns/joins differ");
        }
        // The objects that existed before are as they were on both paths.
        // (One a path collected is one nothing there reaches: whatever
        // reaches it after the join is the other path's.)
        for (addr, o) in a.heap.iter() {
            if *addr < base && b.heap.get(addr).is_some_and(|ob| ob != o) {
                return Err("an object that existed changed");
            }
        }

        // How often each fresh object is referenced (once, to be a literal).
        let refs = |st: &State| -> HashMap<usize, usize> {
            let mut n: HashMap<usize, usize> = HashMap::new();
            let mut count = |v: &Abs| {
                if let Abs::Ref(x) = v {
                    if *x >= base {
                        *n.entry(*x).or_insert(0) += 1;
                    }
                }
            };
            for f in &st.frames {
                for v in f.values() {
                    count(v);
                }
            }
            for v in st.globals.values().map(|(v, _)| v).chain(st.fns.values()) {
                count(v);
            }
            for (_, o) in st.heap.iter() {
                for c in o.children() {
                    count(c);
                }
            }
            n
        };
        let (ra, rb) = (refs(a), refs(b));
        let live = self.live_in.get(end).and_then(|l| l.as_ref());
        let is_live = |slot: usize| live.map_or(true, |bits| bits.get(slot / 64).is_some_and(|w| w & (1u64 << (slot % 64)) != 0));
        // (An object one arm no longer references may be collected there:
        // the merged heap has the ones that existed from either.)
        let mut m = a.clone();
        m.heap = a.heap.iter().chain(b.heap.iter()).filter(|(addr, _)| **addr < base).map(|(k, v)| (*k, v.clone())).collect();
        m.next_addr = b.next_addr;
        // (What an arm no longer knows only because it no longer reached
        // the variable, collected, it knew before the branch: but for a
        // variable an arm's runtime ops assign, `defined`.)
        let filled = |arm: &State| {
            let mut f = arm.facts.clone();
            for (v, i) in s.facts.iter() {
                if f.get(v).is_none() && !defined.contains(v) {
                    f.insert(*v, i.clone());
                }
            }
            f
        };
        m.facts = crate::facts::merge(&filled(a), &filled(b), false);
        {
            let mf = m.top_mut();
            let sf = s.top();
            mf.dyn_ctl = sf.dyn_ctl;
            mf.branched = sf.branched;
        }
        m.branched_since_head = s.branched_since_head;
        // (Every value that differs is unset until its choice is made: the
        // truthy arm's fresh objects are not in the merged heap.)
        for slot in 0..fa.locals.len() {
            if fa.locals[slot] != fb.locals[slot] {
                m.top_mut().locals[slot] = Abs::Undef;
            }
        }
        // The choices to make: each live slot that differs, its two sides.
        let mut choices: Vec<(usize, RExpr, RExpr, bool)> = Vec::new();
        // (A slot holding an object on both paths holds a choice of the
        // two: see `HeapObj::Choice`. The objects either path made stay.)
        let mut object_choices: Vec<(usize, Abs, Abs)> = Vec::new();
        // (Or an immutable value of a host model's: a React element.)
        let object = |st: &State, v: &Abs| match v {
            Abs::Ref(x) => match st.heap.get(x) {
                Some(HeapObj::Object { class: ObjClass::Ordinary, .. } | HeapObj::Array(_) | HeapObj::Choice { .. }) => true,
                Some(HeapObj::Builtin { kind, .. }) => react::is_choice_side(kind),
                _ => false,
            },
            _ => false,
        };
        let static_prim = |v: &Abs| matches!(v, Abs::Null | Abs::Undef | Abs::Bool(_) | Abs::Num(_) | Abs::Str(_));
        // (A side an object, the other one too or a static primitive; in a
        // root's model body, an element and a runtime value, which its
        // reconciler renders each of, see `react::is_choice_side`.)
        let element = |st: &State, v: &Abs| matches!(v, Abs::Ref(x) if matches!(st.heap.get(x), Some(HeapObj::Builtin { kind, .. }) if react::is_choice_side(kind)));
        let in_root = self.react.is_some() && self.react_building.get().is_some();
        let choosable = |va: &Abs, vb: &Abs| {
            (object(a, va) && (object(b, vb) || static_prim(vb)))
                || (static_prim(va) && object(b, vb))
                || (in_root && ((element(a, va) && vb.is_dynamic()) || (va.is_dynamic() && element(b, vb))))
        };
        for slot in 0..fa.locals.len() {
            let (va, vb) = (&fa.locals[slot], &fb.locals[slot]);
            if va == vb || !is_live(slot) {
                continue;
            }
            // (A static value of a slot that drives dispatch stays split, as
            // at an `if`'s join: merged it would leave the dispatch dynamic.)
            if self.drives_dispatch[fa.func].get(slot).copied().unwrap_or(false) && (!va.is_dynamic() || !vb.is_dynamic()) {
                return Err("a static dispatch value stays split");
            }
            if choosable(va, vb) && !self.choices_off {
                object_choices.push((slot, va.clone(), vb.clone()));
                continue;
            }
            // (Two functions of known code, to a host model: see
            // `react_fn_choice`.)
            if !self.choices_off {
                if let Some((x, y)) = self.react_fn_choice(&mut m, va, vb) {
                    object_choices.push((slot, x, y));
                    continue;
                }
            }
            let (ea, oa) = self.ite_operand(&mut m, a, va, base, &ra, out).ok_or("a value is no operand")?;
            let (eb, ob) = self.ite_operand(&mut m, b, vb, base, &rb, out).ok_or("a value is no operand")?;
            choices.push((slot, ea, eb, oa || ob));
        }
        // The objects the paths made that a choice holds (and what they
        // hold), from the path that made them.
        if !object_choices.is_empty() {
            let mut keep = std::collections::HashSet::new();
            for (_, x, y) in &object_choices {
                for (st, root) in [(a, x), (b, y)] {
                    let Abs::Ref(root) = root else { continue };
                    let root = *root;
                    // (One made in the merged state already, as a function's
                    // closure: see `react_fn_choice`.)
                    if !st.heap.contains_key(&root) {
                        continue;
                    }
                    let mut reach = std::collections::HashSet::new();
                    Js::reachable(&st.heap, root, &mut reach);
                    for r in reach {
                        if r >= base && keep.insert(r) {
                            m.heap.insert(r, st.heap[&r].clone());
                        }
                    }
                }
            }
        }
        if choices.is_empty() && object_choices.is_empty() {
            // (The condition still runs for what it does: it may throw.)
            if self.throws(cond) || self.converts_unknown_in(&m, cond) {
                self.forbid_residual_in_try(&mut m, "a discarded may-throw expression");
                out.push(Op::Eval { dst: Js::discard_var(pc), expr: cond.clone() });
            }
            m.prune_facts();
            return Ok(m);
        }
        // A temp assigned here is one no side still to be used reads (its
        // previous value may be one of them).
        let mut busy: Vec<usize> = Vec::new();
        crate::coalesce::rexpr_vars(cond, &mut busy);
        for (_, ea, eb, _) in &choices {
            crate::coalesce::rexpr_vars(ea, &mut busy);
            crate::coalesce::rexpr_vars(eb, &mut busy);
        }
        let mut fresh = |tag: u8, a: usize, busy: &mut Vec<usize>| -> usize {
            let mut k = 0;
            loop {
                let v = self.aux_var(tag, pc, a * 8 + k);
                if !busy.contains(&v) {
                    busy.push(v);
                    return v;
                }
                k += 1;
            }
        };
        // (The condition is read once.)
        let c = match cond {
            RExpr::Var(_) | RExpr::Global(_) => cond.clone(),
            e if Info::of_const(e).is_some() => cond.clone(),
            // (Reading it again does nothing: it stays itself, so what later
            // branches learn of its parts applies.)
            e if !self.throws(e) && !self.converts_unknown_in(&m, e) => cond.clone(),
            e => {
                if self.throws(e) {
                    self.forbid_residual_in_try(&mut m, "a may-throw branch condition");
                }
                let t = fresh(49, 0, &mut busy);
                self.emit_temp(&mut m, t, e.clone(), pc, out);
                RExpr::Var(t)
            }
        };
        for (slot, x, y) in object_choices {
            let cond = Abs::from_const_rexpr(&c).unwrap_or_else(|| Abs::Dyn(c.clone()));
            let ch = m.alloc(HeapObj::Choice { cond, a: x, b: y });
            m.top_mut().locals[slot] = Abs::Ref(ch);
        }
        let atom = |e: &RExpr| matches!(e, RExpr::Var(_) | RExpr::Global(_)) || Info::of_const(e).is_some();
        for (slot, ea, eb, object) in choices {
            let small = atom(&c) && atom(&ea) && atom(&eb);
            let ite = RExpr::Opaque("?:".into(), vec![c.clone(), ea, eb]);
            // (An object literal is made once, where the original made it;
            // a larger choice is computed once, not again at each use.)
            m.top_mut().locals[slot] = if object || !small {
                let t = fresh(48, slot, &mut busy);
                let info = {
                    let facts = &m.facts;
                    let lookup = |v: usize| facts.get(&v).cloned();
                    crate::facts::info_of(&ite, &lookup, self.typed_intrinsics())
                };
                self.declared_types.borrow_mut().insert(t, (ite.clone(), info));
                self.emit_temp(&mut m, t, ite, pc, out);
                Abs::Dyn(RExpr::Var(t))
            } else {
                Abs::Dyn(ite)
            };
        }
        // (No fresh object is referenced but by a value now a literal.)
        let mut left = Vec::new();
        for f in &m.frames {
            for v in f.values() {
                if matches!(v, Abs::Ref(x) if *x >= base && !m.heap.contains_key(x)) {
                    left.push(());
                }
            }
        }
        if !left.is_empty() {
            return Err("?");
        }
        m.prune_facts();
        Ok(m)
    }

    /// A value as an operand of an if-converted choice: its residual
    /// expression, or, for an object the arm made (referenced once), a
    /// literal (and whether one was made).
    fn ite_operand(&self, m: &mut State, st: &State, v: &Abs, base: usize, refs: &HashMap<usize, usize>, out: &mut Vec<Op>) -> Option<(RExpr, bool)> {
        match v {
            Abs::Ref(x) if *x >= base => {
                if refs.get(x) != Some(&1) {
                    return None;
                }
                match st.heap.get(x)? {
                    HeapObj::Object { props, proto, class } if *proto == INTRINSIC_PROTO && *class == ObjClass::Ordinary => {
                        let mut fields = Vec::with_capacity(props.len());
                        for p in props {
                            let PVal::Data(pv) = &p.val else { return None };
                            if p.attrs != DEFAULT_ATTRS || p.key == "__proto__" {
                                return None;
                            }
                            fields.push((p.key.clone(), self.ite_operand(m, st, pv, base, refs, out)?.0));
                        }
                        Some((RExpr::ObjectLit(fields), true))
                    }
                    HeapObj::Array(arr) if arr.props.is_empty() => {
                        let mut elems = Vec::with_capacity(arr.elems.len());
                        for (i, e) in arr.elems.iter().enumerate() {
                            if arr.holes.contains(&i) {
                                elems.push(RExpr::Hole);
                            } else {
                                elems.push(self.ite_operand(m, st, e, base, refs, out)?.0);
                            }
                        }
                        Some((RExpr::ArrayLit(elems), true))
                    }
                    _ => None,
                }
            }
            // An object that existed before the branch: its runtime value
            // (it escapes here, at the join).
            Abs::Ref(x) => {
                if !matches!(m.heap.get(x), Some(HeapObj::Object { .. } | HeapObj::Array(_) | HeapObj::Closure { .. })) {
                    return None;
                }
                let mut escaped = std::collections::HashSet::new();
                let e = self.operand_rexpr(m, v, &mut escaped, out);
                Some((e, false))
            }
            Abs::Dyn(e) => Some((self.simplify_under(st, e), false)),
            prim => Some((prim.to_rexpr(), false)),
        }
    }

    /// `return` of the value on top of the stack from the top frame.
    fn ret_step(&self, s: &mut State, pc: usize, out: &mut Vec<Op>) -> Step<Js> {
            let v = s.top_mut().ostack.pop().unwrap_or(Abs::Undef);
            // The return expression is evaluated *inside* any enclosing `try`,
            // so a may-throw return value must mark that try un-foldable (it is
            // residualized and the exception caught at runtime). Taint the
            // probe before the handlers are discarded below; a no-op when no
            // handler is active.
            if matches!(&v, Abs::Dyn(e) if self.throws_in(s, e)) {
                self.forbid_residual_in_try(s, "a may-throw return value");
            }
            // A `return` out of a `try` discards that frame's handlers.
            let depth = s.frames.len();
            s.handlers.retain(|h| h.frame_depth < depth);
            let f = s.frames.pop().unwrap();
            if let Abs::Ref(g) = &*f.generator {
                // A generator's `return`: it completes with `{value, done: true}`.
                if let Some(HeapObj::Generator { frame, state, .. }) = s.heap.get_mut(g) {
                    *frame = None;
                    *state = GEN_DONE;
                }
                let r = self.iter_result(s, v, true, pc);
                s.top_mut().ostack.push(r);
                return Step::Continue;
            }
            if s.frames.is_empty() {
                let mut v = v;
                // A derived class constructor's body (a residual function
                // called through `Reflect.construct`): its result is the
                // `this` its `super(...)` produced unless it returns an
                // object, so return that explicitly (a plain function's own
                // `this` is not the object `super` built).
                if matches!(self.fn_kinds[f.func], FnKind::ClassCtor { derived: true }) {
                    s.frames.push(f.clone());
                    v = self.construct_result(s, v, f.this.clone(), pc, out);
                    s.frames.pop();
                }
                // The program's globals are written out before it ends.
                if !s.globals.is_empty() {
                    s.frames.push(f.clone());
                    s.top_mut().ostack.push(v);
                    self.sync_globals(s, false, out);
                    v = s.top_mut().ostack.pop().unwrap();
                    s.frames.pop();
                }
                let r = self.materialize_value(&v, &s.heap, out);
                out.push(Op::Return(r));
                Step::Halt
            } else {
                match f.ret {
                    RetMode::Value => s.top_mut().ostack.push(v),
                    RetMode::Discard => {}
                    RetMode::Construct => {
                        let r = self.construct_result(s, v, f.this, pc, out);
                        s.top_mut().ostack.push(r);
                    }
                    RetMode::SuperConstruct => {
                        let r = self.construct_result(s, v, f.this, pc, out);
                        s.top_mut().this = r.clone();
                        s.top_mut().ostack.push(r);
                    }
                }
                Step::Continue
            }
    }

    /// Choices of objects (`HeapObj::Choice`) are known only to the steps
    /// that serve them: a property read (`GetProp`) or write (`SetPropOp`,
    /// the choice the object) and a call of an intrinsic array method on
    /// one (`CallMethod`, the choice the receiver). A choice is otherwise
    /// moved only between the stack, locals and the value returned; any
    /// other operation on one (an operator, a call, storing it in an
    /// object) makes it escape first, as `cond ? a : b`. So no other code
    /// ever meets one. (Objects hold one only when an object they hold
    /// became one in place, see `choice_delete`: it is the same object, and
    /// reading it puts the choice on the stack.)
    fn guard_choices(&self, s: &mut State, out: &mut Vec<Op>) {
        let pc = s.top().pc;
        let Some(instr) = self.code.get(pc) else { return };
        let n = stack_operands(instr);
        let len = s.top().ostack.len();
        if n == 0 || n > len {
            return;
        }
        let base = len - n;
        let eager = self.eager_stores.get() && s.frames.len() == 1;
        let mut esc = Vec::new();
        for i in base..len {
            let Abs::Ref(a) = &s.top().ostack[i] else { continue };
            if !matches!(s.heap.get(a), Some(HeapObj::Choice { .. } | HeapObj::Log { .. })) {
                continue;
            }
            let pos = i - base;
            let kept = match instr {
                Instr::Store(_) => !eager,
                Instr::Pop | Instr::Dup | Instr::Snapshot | Instr::JmpIfFalsy(_) | Instr::GetProp(_) => true,
                // (An inlined call's value goes to its caller as it is; a
                // constructor's result counts only if it is an object.)
                Instr::Ret => match s.top().ret {
                    RetMode::Construct | RetMode::SuperConstruct => self.choice_objects_only(s, *a),
                    RetMode::Value | RetMode::Discard => s.frames.len() > 1,
                },
                Instr::OpaqueOp { op, arity: 1 } => op == "!" || op == "typeof",
                Instr::OpaqueOp { op, arity: 2 } => op == "==" || op == "!=",
                // (`?:` meets a choice as its condition, and as a side: a
                // choice of it, or the side of it its condition takes.)
                Instr::OpaqueOp { op, arity: 3 } => op == "?:",
                Instr::Bin(Bop::Eq | Bop::Ne) => true,
                Instr::GetIndex => pos == 0,
                Instr::SetPropOp(_) | Instr::DeletePropOp(_) | Instr::SetIndexOp => pos == 0,
                Instr::CallMethod(n) => {
                    pos == 0
                        || (*n == 3 && pos == 2 && self.is_object_define_property(&s.top().ostack[base + 1]))
                        // (`React.createElement(type, config, ...children)`:
                        // a child that is a choice is the element's; a type
                        // that is one, a choice of elements.)
                        || ((pos == 2 || pos >= 4) && self.react_choice_child_callee(s, &s.top().ostack[base + 1]))
                        || (pos >= 2 && self.static_global_method(&s.top().ostack[base], &s.top().ostack[base + 1]).is_some())
                }
                Instr::Call(_) => {
                    pos >= 1
                        && (matches!(&s.top().ostack[base], Abs::Dyn(RExpr::Global(g)) if self.pristine(g))
                            // (A host model's function: it knows choices.)
                            || self.react_model_callee(s, &s.top().ostack[base])
                            || ((pos == 1 || pos >= 3) && self.react_choice_child_callee(s, &s.top().ostack[base])))
                }
                _ => false,
            };
            if !kept {
                esc.push(*a);
            }
        }
        if env_flag!("CHOICE_DEBUG") && !esc.is_empty() {
            eprintln!("[CHOICE] pc={pc} {instr:?}: escape {esc:?} stack={:?}", s.top().ostack);
        }
        let mut escaped = std::collections::HashSet::new();
        for a in esc {
            self.escape(s, a, &mut escaped, out);
        }
        if env_flag!("CHOICE_DEBUG") {
            eprintln!("[CHOICE]   after: stack={:?}", s.top().ostack);
        }
    }

    /// Escape the choice on the stack at `i` (counted from the top), if
    /// one is there.
    fn escape_choice_at(&self, s: &mut State, i: usize, out: &mut Vec<Op>) {
        let len = s.top().ostack.len();
        if let Abs::Ref(a) = s.top().ostack[len - 1 - i] {
            if matches!(s.heap.get(&a), Some(HeapObj::Choice { .. } | HeapObj::Log { .. })) {
                self.escape(s, a, &mut std::collections::HashSet::new(), out);
            }
        }
    }

    /// The choice at stack position `i` (from the top), if one is there.
    fn choice_at(s: &State, i: usize) -> Option<usize> {
        let st = &s.top().ostack;
        match st.get(st.len().checked_sub(1 + i)?)? {
            Abs::Ref(a) if matches!(s.heap.get(a), Some(HeapObj::Choice { .. } | HeapObj::Log { .. })) => Some(*a),
            _ => None,
        }
    }

    /// `o.k` of the object `addr` when the heap serves it without running
    /// code, through choices: a data property (own or from a modeled
    /// prototype), a missing one (`undefined`), an array's `length`, an
    /// element or own property, or an intrinsic array method. A side the
    /// path rules out is not read.
    fn choice_read(&self, s: &State, addr: usize, k: &str) -> Option<ChoiceRead> {
        match s.heap.get(&addr)? {
            HeapObj::Choice { cond, a, b } => {
                if let Some(t) = self.truthy_in(s, cond) {
                    let Abs::Ref(x) = (if t { a } else { b }) else { return None };
                    return self.choice_read(s, *x, k);
                }
                let (Abs::Ref(x), Abs::Ref(y)) = (a, b) else { return None };
                let (rx, ry) = (self.choice_read(s, *x, k)?, self.choice_read(s, *y, k)?);
                Some(ChoiceRead::Pick(cond.clone(), Box::new(rx), Box::new(ry)))
            }
            HeapObj::Object { .. } => match lookup_prop(&s.heap, addr, k) {
                Found::Data(v) => Some(ChoiceRead::Val(v)),
                Found::Missing => Some(ChoiceRead::Val(Abs::Undef)),
                _ => None,
            },
            // A write log: the last write that may be of `k`, else the
            // base's own data property. (Not an inherited one: a write with
            // a runtime key may have been to `__proto__`.)
            HeapObj::Log { base: Abs::Ref(b), writes } => {
                let mut r = match s.heap.get(b)?.own(k)? {
                    Prop { val: PVal::Data(v), .. } => ChoiceRead::Val(v.clone()),
                    _ => return None,
                };
                for (key, v) in writes {
                    r = match key {
                        Abs::Str(k2) if k2 == k => ChoiceRead::Val(v.clone()),
                        Abs::Str(_) => r,
                        Abs::Dyn(e) => ChoiceRead::Pick(
                            Abs::Dyn(RExpr::Bin(Bop::Eq, Box::new(e.clone()), Box::new(RExpr::Str(k.to_string())))),
                            Box::new(ChoiceRead::Val(v.clone())),
                            Box::new(r),
                        ),
                        _ => return None,
                    };
                }
                Some(r)
            }
            HeapObj::Array(arr) => {
                if let Some(p) = arr.props.iter().find(|p| p.key == k) {
                    return match &p.val {
                        PVal::Data(v) => Some(ChoiceRead::Val(v.clone())),
                        PVal::Accessor { .. } => None,
                    };
                }
                if k == "length" {
                    return Some(ChoiceRead::Val(Abs::Num(JsNum::int(arr.len() as i64))));
                }
                if let Some(i) = JsNum::parse(k).as_index().filter(|i| JsNum::int(*i as i64).to_js_string() == k) {
                    return (i < arr.len() && !arr.holes.contains(&i)).then(|| ChoiceRead::Val(arr.elems[i].clone()));
                }
                (self.array_prelude.contains_key(k) && self.may_fold_builtins(s) && self.pristine("Array")).then(|| ChoiceRead::Method(k.to_string()))
            }
            _ => None,
        }
    }

    /// `o[key]` of the object `addr` for a runtime string `key`, through
    /// choices: on an ordinary object whose prototype is the unmodified
    /// `Object.prototype` and whose own properties are data properties
    /// holding no object, `key === "p" ? v : ...` over them, then
    /// `Object.prototype[key]` (its `__proto__` read on the object is
    /// `Object.prototype` itself).
    fn choice_read_dyn(&self, s: &State, addr: usize, key: &RExpr) -> Option<RExpr> {
        const MAX_PROPS: usize = 16;
        match s.heap.get(&addr)? {
            HeapObj::Choice { cond, a, b } => {
                if let Some(t) = self.truthy_in(s, cond) {
                    let Abs::Ref(x) = (if t { a } else { b }) else { return None };
                    return self.choice_read_dyn(s, *x, key);
                }
                let (Abs::Ref(x), Abs::Ref(y)) = (a, b) else { return None };
                let c = cond.to_rexpr();
                let (ex, ey) = (self.choice_read_dyn(s, *x, key)?, self.choice_read_dyn(s, *y, key)?);
                Some(RExpr::Opaque("?:".into(), vec![c.clone(), assume_cond(&ex, &c, true), assume_cond(&ey, &c, false)]))
            }
            HeapObj::Object { props, proto, class: ObjClass::Ordinary } if *proto == INTRINSIC_PROTO && props.len() <= MAX_PROPS && self.pristine("Object") => {
                let op = RExpr::Get(Box::new(RExpr::Global("Object".into())), "prototype".into());
                let is = |k: &str| RExpr::Bin(Bop::Eq, Box::new(key.clone()), Box::new(RExpr::Str(k.to_string())));
                let mut e = RExpr::Opaque("?:".into(), vec![is("__proto__"), op.clone(), RExpr::Index(Box::new(op), Box::new(key.clone()))]);
                for p in props.iter().rev() {
                    let PVal::Data(v) = &p.val else { return None };
                    if matches!(v, Abs::Ref(_)) {
                        return None;
                    }
                    e = RExpr::Opaque("?:".into(), vec![is(&p.key), v.to_rexpr(), e]);
                }
                Some(e)
            }
            _ => None,
        }
    }

    /// The value a `choice_read` found (`None` when its sides cannot be
    /// one value: a method of one and not the other, an object and a
    /// primitive).
    fn build_choice_read(&self, s: &mut State, r: ChoiceRead) -> Option<Abs> {
        match r {
            ChoiceRead::Val(v) => Some(v),
            ChoiceRead::Method(m) => Some(Abs::Ref(s.alloc(HeapObj::Builtin { kind: format!("Array.prototype.{m}"), data: vec![].into() }))),
            ChoiceRead::Pick(c, x, y) => match (*x, *y) {
                (ChoiceRead::Method(m1), ChoiceRead::Method(m2)) if m1 == m2 => self.build_choice_read(s, ChoiceRead::Method(m1)),
                (ChoiceRead::Method(_), _) | (_, ChoiceRead::Method(_)) => None,
                (x, y) => {
                    let vx = self.build_choice_read(s, x)?;
                    let vy = self.build_choice_read(s, y)?;
                    self.choice_join(s, &c, vx, vy)
                }
            },
        }
    }

    /// `c ? t : f` as a value: one of them when they are the same, a
    /// choice of two objects, or a runtime choice of two primitive or
    /// runtime values (`None` for an object and a primitive).
    fn choice_join(&self, s: &mut State, c: &Abs, t: Abs, f: Abs) -> Option<Abs> {
        if t == f {
            return Some(t);
        }
        match (&t, &f) {
            (Abs::Ref(_), Abs::Ref(_)) => Some(Abs::Ref(s.alloc(HeapObj::Choice { cond: c.clone(), a: t, b: f }))),
            (Abs::Ref(_), _) | (_, Abs::Ref(_)) => None,
            _ => {
                let c = c.to_rexpr();
                let (t, f) = (assume_cond(&t.to_rexpr(), &c, true), assume_cond(&f.to_rexpr(), &c, false));
                if t == f {
                    return Some(Abs::from_const_rexpr(&t).unwrap_or(Abs::Dyn(t)));
                }
                Some(Abs::Dyn(RExpr::Opaque("?:".into(), vec![c, t, f])))
            }
        }
    }

    /// The objects the choice at `addr` may be, each with the conditions
    /// that select it (outermost first, with the side taken); a side the
    /// path rules out is left out. `false` when a side is no modeled
    /// object.
    fn choice_leaves(&self, s: &State, addr: usize, path: &mut Vec<(Abs, bool)>, out: &mut Vec<(usize, Vec<(Abs, bool)>)>) -> bool {
        match s.heap.get(&addr) {
            Some(HeapObj::Choice { cond, a, b }) => {
                let known = self.truthy_in(s, cond);
                for (side, v) in [(true, a), (false, b)] {
                    if known.is_some_and(|t| t != side) {
                        continue;
                    }
                    let Abs::Ref(x) = v else { return false };
                    if known.is_none() {
                        path.push((cond.clone(), side));
                    }
                    let ok = self.choice_leaves(s, *x, path, out);
                    if known.is_none() {
                        path.pop();
                    }
                    if !ok {
                        return false;
                    }
                }
                true
            }
            Some(_) => {
                out.push((addr, path.clone()));
                true
            }
            None => false,
        }
    }

    /// `o.k = v` on the choice at `addr`: each object it may be gets
    /// `cond ? v : old` (its conditions nested). Only when each has `k` as
    /// its own writable data property (so it stays there whichever object
    /// was written) and neither `v` nor an old value is an object (unless
    /// it is that same object); `false` (nothing done) otherwise.
    fn choice_set(&self, s: &mut State, addr: usize, k: &str, v: Abs, pc: usize, out: &mut Vec<Op>) -> bool {
        if k == "__proto__" {
            return false;
        }
        let mut leaves = Vec::new();
        if !self.choice_leaves(s, addr, &mut Vec::new(), &mut leaves) {
            return false;
        }
        for (leaf, _) in &leaves {
            // (A write log's base keeps its own `k` whatever was written.)
            let o = match s.heap.get(leaf) {
                Some(o @ HeapObj::Object { class: ObjClass::Ordinary, .. }) => o,
                Some(HeapObj::Log { base: Abs::Ref(b), .. }) => match s.heap.get(b) {
                    Some(o @ HeapObj::Object { class: ObjClass::Ordinary, .. }) => o,
                    _ => return false,
                },
                _ => return false,
            };
            let Some(p) = o.own(k) else { return false };
            if !matches!(p.val, PVal::Data(_)) || p.attrs & WRITABLE == 0 {
                return false;
            }
            let Some(old) = self.leaf_value(s, *leaf, k) else { return false };
            if old != v && (matches!(old, Abs::Ref(_)) || matches!(v, Abs::Ref(_))) {
                return false;
            }
        }
        self.choice_write(s, leaves, k, v, pc, out);
        true
    }

    /// The value of `k`, an own data property, of the object or write log
    /// at `leaf` (`None` when it takes an object to be one value).
    fn leaf_value(&self, s: &State, leaf: usize, k: &str) -> Option<Abs> {
        match s.heap.get(&leaf)? {
            HeapObj::Log { .. } => {
                let r = self.choice_read(s, leaf, k)?;
                let mut probe = s.clone();
                self.build_choice_read(&mut probe, r).filter(|v| !matches!(v, Abs::Ref(_)))
            }
            o => match &o.own(k)?.val {
                PVal::Data(v) => Some(v.clone()),
                _ => None,
            },
        }
    }

    /// Write `v` to property `k` of each object a choice may be (`leaves`,
    /// from `choice_leaves`; each has `k` as its own data property): each
    /// gets `cond ? v : old`, its conditions nested.
    fn choice_write(&self, s: &mut State, leaves: Vec<(usize, Vec<(Abs, bool)>)>, k: &str, v: Abs, pc: usize, out: &mut Vec<Op>) {
        let v = self.emit_if_maythrow(s, pc, 0, v, out);
        // (A value written to more than one object is computed once.)
        let v = match v {
            Abs::Dyn(e) if leaves.len() > 1 && !rexpr_is_atom(&e) && !matches!(e, RExpr::Global(_)) => {
                let t = self.aux_var(50, pc, 0);
                self.emit_temp(s, t, e, pc, out);
                Abs::Dyn(RExpr::Var(t))
            }
            v => v,
        };
        for (leaf, path) in leaves {
            let old = self.leaf_value(s, leaf, k).expect("checked by the caller");
            let mut new = v.clone();
            for (c, side) in path.iter().rev() {
                let (t, f) = if *side { (new, old.clone()) } else { (old.clone(), new) };
                new = self.choice_join(s, c, t, f).expect("primitive sides join");
            }
            match s.heap.get_mut(&leaf).unwrap() {
                HeapObj::Log { writes, .. } => writes.push((Abs::Str(k.to_string()), new)),
                o => set_data_prop(o, k, new),
            }
        }
    }

    /// `o[key] = v` on the choice (or write log) at `addr`, for a runtime
    /// string `key`: each ordinary object it may be (its prototype the
    /// unmodified `Object.prototype`, only writable data properties of its
    /// own) or write log gets the write logged (see `HeapObj::Log`), the
    /// object becoming a log in place; one it is only under conditions
    /// becomes, in place, a choice by those conditions of the logged copy
    /// and the one as it was. `false` (nothing done) otherwise.
    fn choice_set_dyn(&self, s: &mut State, addr: usize, key: &RExpr, v: Abs, pc: usize, out: &mut Vec<Op>) -> bool {
        let mut leaves = Vec::new();
        if matches!(s.heap.get(&addr), Some(HeapObj::Log { .. })) {
            leaves.push((addr, Vec::new()));
        } else if !self.choice_leaves(s, addr, &mut Vec::new(), &mut leaves) {
            return false;
        }
        let mut seen = std::collections::HashSet::new();
        for (leaf, _) in &leaves {
            let plain = |o: &HeapObj| {
                matches!(o, HeapObj::Object { props, proto, class: ObjClass::Ordinary }
                    if *proto == INTRINSIC_PROTO && props.iter().all(|p| matches!(p.val, PVal::Data(_)) && p.attrs & WRITABLE != 0))
            };
            let ok = match s.heap.get(leaf) {
                Some(HeapObj::Log { base: Abs::Ref(b), .. }) => s.heap.get(b).is_some_and(plain),
                Some(o) => plain(o),
                None => false,
            };
            if !ok || !seen.insert(*leaf) || !self.pristine("Object") {
                return false;
            }
        }
        let v = self.emit_if_maythrow(s, pc, 0, v, out);
        let v = match v {
            Abs::Dyn(e) if leaves.len() > 1 && !rexpr_is_atom(&e) && !matches!(e, RExpr::Global(_)) => {
                let t = self.aux_var(50, pc, 1);
                self.emit_temp(s, t, e, pc, out);
                Abs::Dyn(RExpr::Var(t))
            }
            v => v,
        };
        let write = (Abs::Dyn(key.clone()), v);
        for (leaf, path) in leaves {
            let o = s.heap[&leaf].clone();
            let logged = match &o {
                // (A log's base is its own: the copy logged gets a copy of
                // it, unless it replaces the log.)
                HeapObj::Log { base, writes } => {
                    let mut writes = writes.clone();
                    writes.push(write.clone());
                    let base = match base {
                        Abs::Ref(b) if !path.is_empty() => Abs::Ref(s.alloc(s.heap[b].clone())),
                        b => b.clone(),
                    };
                    HeapObj::Log { base, writes }
                }
                o => HeapObj::Log { base: Abs::Ref(s.alloc(o.clone())), writes: vec![write.clone()] },
            };
            if path.is_empty() {
                s.heap.insert(leaf, logged);
                continue;
            }
            let logged = Abs::Ref(s.alloc(logged));
            let kept = Abs::Ref(s.alloc(o));
            let mut inner = logged;
            for (i, (c, side)) in path.iter().enumerate().rev() {
                let (a, b) = if *side { (inner, kept.clone()) } else { (kept.clone(), inner) };
                let ch = HeapObj::Choice { cond: c.clone(), a, b };
                if i == 0 {
                    s.heap.insert(leaf, ch);
                    inner = Abs::Ref(leaf);
                } else {
                    inner = Abs::Ref(s.alloc(ch));
                }
            }
        }
        true
    }

    /// Whether every value the choice at `addr` may be is an object.
    fn choice_objects_only(&self, s: &State, addr: usize) -> bool {
        choice_objects_only(&s.heap, addr)
    }

    /// `(global, method)` when `recv.f` is the static method `f` of an
    /// unmodified standard global, called on that global.
    fn static_global_method(&self, recv: &Abs, f: &Abs) -> Option<(String, String)> {
        let Abs::Dyn(RExpr::Get(o, m)) = f else { return None };
        let RExpr::Global(g) = &**o else { return None };
        (matches!(recv, Abs::Dyn(RExpr::Global(r)) if r == g) && self.pristine(g)).then(|| (g.clone(), m.clone()))
    }

    /// `f(v)` for each value `v` the choice at `addr` may be, the results
    /// chosen as the values are: when `f` decides each without changing
    /// any object that exists (it may make new ones). `None` (the state as
    /// it was) otherwise.
    fn choice_map(&self, s: &mut State, addr: usize, f: &dyn Fn(&mut State, &Abs) -> Option<Abs>) -> Option<Abs> {
        let (cond, a, b) = match s.heap.get(&addr)? {
            HeapObj::Choice { cond, a, b } => (cond.clone(), a.clone(), b.clone()),
            _ => return None,
        };
        let side = |st: &mut State, v: &Abs| -> Option<Abs> {
            match v {
                Abs::Ref(x) if matches!(st.heap.get(x), Some(HeapObj::Choice { .. })) => self.choice_map(st, *x, f),
                Abs::Dyn(_) => None,
                v => {
                    let before = st.heap.clone();
                    let r = f(st, v)?;
                    before.iter().all(|(k, o)| st.heap.get(k) == Some(o)).then_some(r)
                }
            }
        };
        if let Some(t) = self.truthy_in(s, &cond) {
            let mut st = s.clone();
            let r = side(&mut st, if t { &a } else { &b })?;
            *s = st;
            return Some(r);
        }
        let mut st = s.clone();
        let ra = side(&mut st, &a)?;
        let rb = side(&mut st, &b)?;
        let r = self.choice_join(&mut st, &cond, ra, rb)?;
        *s = st;
        Some(r)
    }

    /// Whether the value `v` (a side of a choice) is truthy.
    fn side_truthy(&self, s: &State, v: &Abs) -> Option<bool> {
        match v {
            Abs::Ref(x) if matches!(s.heap.get(x), Some(HeapObj::Choice { .. })) => None,
            Abs::Ref(_) => Some(true),
            v => v.truthy(),
        }
    }

    /// `typeof v` for a side of a choice.
    fn side_typeof(&self, s: &State, v: &Abs) -> Option<&'static str> {
        match v {
            Abs::Ref(x) => match s.heap.get(x)? {
                HeapObj::Object { .. } | HeapObj::Array(_) => Some("object"),
                _ => None,
            },
            Abs::Null => Some("object"),
            Abs::Undef => Some("undefined"),
            Abs::Bool(_) => Some("boolean"),
            Abs::Num(_) => Some("number"),
            Abs::Str(_) => Some("string"),
            Abs::Dyn(_) => None,
        }
    }

    /// A call of a standard global function (`method` false: `[f, args]`
    /// on the stack) or of a standard global's static method (`method`:
    /// `[g, g.f, args]`) with a choice among its arguments: the call on
    /// each value the choice may be, when the models decide each (see
    /// `choice_map`). `None` with the choices escaped otherwise, or
    /// with nothing done when the callee is no such function.
    fn call_on_choice(&self, s: &mut State, nargs: usize, method: bool, pc: usize, out: &mut Vec<Op>) -> Option<Step<Js>> {
        let len = s.top().ostack.len();
        let args_at = len - nargs;
        let positions: Vec<usize> = (0..nargs).filter(|&i| Js::choice_at(s, nargs - 1 - i).is_some()).collect();
        if positions.is_empty() {
            return None;
        }
        let callee = if method {
            let (g, m) = self.static_global_method(&s.top().ostack[args_at - 2], &s.top().ostack[args_at - 1])?;
            (g, Some(m))
        } else {
            match &s.top().ostack[args_at - 1] {
                Abs::Dyn(RExpr::Global(g)) if self.pristine(g) => (g.clone(), None),
                _ => return None,
            }
        };
        if positions.len() == 1 {
            let i = positions[0];
            let Abs::Ref(ch) = s.top().ostack[args_at + i] else { unreachable!() };
            let args: Vec<Abs> = s.top().ostack[args_at..].to_vec();
            let eval = |st: &mut State, v: &Abs| -> Option<Abs> {
                let mut a = args.clone();
                a[i] = v.clone();
                match &callee {
                    (g, Some(m)) => self.try_builtin_static(g, m, &a).or_else(|| self.try_builtin_on_heap(st, g, m, &a, pc)),
                    (g, None) => self.fold_global_call(st, g, &a),
                }
            };
            if let Some(v) = self.choice_map(s, ch, &eval) {
                s.top_mut().ostack.truncate(args_at - if method { 2 } else { 1 });
                return Some(self.push(s, v));
            }
        }
        for i in positions {
            self.escape_choice_at(s, nargs - 1 - i, out);
        }
        None
    }

    /// Whether a choice of `t` and `f` can be made: one is an ordinary
    /// object, an array or a choice, the other one too or a static
    /// primitive.
    fn choosable_pair(&self, s: &State, t: &Abs, f: &Abs) -> bool {
        let object = |v: &Abs| match v {
            Abs::Ref(x) => matches!(s.heap.get(x), Some(HeapObj::Object { class: ObjClass::Ordinary, .. } | HeapObj::Array(_) | HeapObj::Choice { .. })),
            _ => false,
        };
        let prim = |v: &Abs| matches!(v, Abs::Null | Abs::Undef | Abs::Bool(_) | Abs::Num(_) | Abs::Str(_));
        (object(t) && (object(f) || prim(f))) || (prim(t) && object(f))
    }

    /// A choice at stack position `i` (from the top) tested as a
    /// condition: replaced by its condition when the sides' truthiness is
    /// known (the same, or one each way), escaped otherwise.
    fn choice_as_condition(&self, s: &mut State, i: usize, out: &mut Vec<Op>) {
        let Some(ch) = Js::choice_at(s, i) else { return };
        let truth = self.choice_map(s, ch, &|st, v| self.side_truthy(st, v).map(Abs::Bool)).map(|t| match t {
            Abs::Dyn(RExpr::Opaque(op, xs)) if op == "?:" && xs[1] == RExpr::Bool(true) && xs[2] == RExpr::Bool(false) => Abs::Dyn(xs[0].clone()),
            Abs::Dyn(RExpr::Opaque(op, xs)) if op == "?:" && xs[1] == RExpr::Bool(false) && xs[2] == RExpr::Bool(true) => {
                Abs::Dyn(RExpr::Opaque("!".into(), vec![xs[0].clone()]))
            }
            t => t,
        });
        match truth {
            Some(t) => {
                let len = s.top().ostack.len();
                s.top_mut().ostack[len - 1 - i] = t;
            }
            None => self.escape_choice_at(s, i, out),
        }
    }

    /// The top two stack values compared (`strict`: `===`, else `==`;
    /// negated for `!==`/`!=`) when one is a choice and the other a static
    /// value, each side deciding it: popped, the result returned. With a
    /// choice there otherwise, the choices escape and `None`.
    fn compare_choice(&self, s: &mut State, negate: bool, strict: bool, out: &mut Vec<Op>) -> Option<Abs> {
        let (c0, c1) = (Js::choice_at(s, 0), Js::choice_at(s, 1));
        if c0.is_none() && c1.is_none() {
            return None;
        }
        let len = s.top().ostack.len();
        let r = match (c0, c1) {
            (Some(ch), None) | (None, Some(ch)) => {
                let other = s.top().ostack[if c0.is_some() { len - 2 } else { len - 1 }].clone();
                if other.is_dynamic() {
                    None
                } else {
                    self.choice_map(s, ch, &|_, v| {
                        let eq = if strict { Some(static_strict_eq(v, &other)) } else { loose_eq_static(v, &other) };
                        eq.map(|e| Abs::Bool(e != negate))
                    })
                }
            }
            _ => None,
        };
        match r {
            Some(r) => {
                s.top_mut().ostack.truncate(len - 2);
                Some(r)
            }
            None => {
                self.escape_choice_at(s, 0, out);
                self.escape_choice_at(s, 1, out);
                None
            }
        }
    }

    /// A copy of the modeled value `v` that `JSON.stringify` prints as it
    /// prints `v`, made of what it prints: an ordinary object's own
    /// enumerable data properties but those holding `undefined` or a
    /// function, an array's elements (`null` for a hole, `undefined` or a
    /// function); a runtime value as it is. `None` for anything printed by
    /// running code or not at all (a `toJSON`, an accessor, a cycle, a
    /// built-in value).
    fn json_copy(&self, s: &mut State, v: &Abs, stack: &mut Vec<usize>) -> Option<Abs> {
        let Abs::Ref(a) = v else { return Some(v.clone()) };
        if stack.contains(a) {
            return None;
        }
        let is_fn = |s: &State, v: &Abs| matches!(v, Abs::Ref(c) if matches!(s.heap.get(c), Some(HeapObj::Closure { .. })));
        stack.push(*a);
        let r = match s.heap.get(a)?.clone() {
            HeapObj::Object { props, proto, class: ObjClass::Ordinary } if proto == INTRINSIC_PROTO && props.iter().all(|p| p.key != "toJSON") => {
                let mut kept = Vec::new();
                for p in own_keys_order(&props) {
                    if p.attrs & ENUMERABLE == 0 {
                        continue;
                    }
                    let PVal::Data(val) = &p.val else { return None };
                    if *val == Abs::Undef || is_fn(s, val) {
                        continue;
                    }
                    kept.push(Prop::data(p.key.clone(), self.json_copy(s, val, stack)?));
                }
                Some(Abs::Ref(s.alloc(HeapObj::object(kept))))
            }
            HeapObj::Array(arr) if arr.props.is_empty() => {
                let mut elems = Vec::with_capacity(arr.len());
                for (i, e) in arr.elems.iter().enumerate() {
                    elems.push(if arr.holes.contains(&i) || *e == Abs::Undef || is_fn(s, e) { Abs::Null } else { self.json_copy(s, e, stack)? });
                }
                Some(Abs::Ref(s.alloc(HeapObj::Array(ArrayObj::from(elems)))))
            }
            _ => None,
        };
        stack.pop();
        r
    }

    /// `delete o.k` on the choice at `addr`: deleted from each ordinary
    /// object it may be that has `k` as its own configurable property. One
    /// it is only under conditions becomes, at its own address (so every
    /// reference to it stays one), a choice by those conditions of a copy
    /// without `k` and one with it. `false` (nothing done) when a side is
    /// no ordinary object, or its `k` is not configurable.
    fn choice_delete(&self, s: &mut State, addr: usize, k: &str) -> bool {
        let mut leaves = Vec::new();
        if !self.choice_leaves(s, addr, &mut Vec::new(), &mut leaves) {
            return false;
        }
        // (An object it may be under two sets of conditions is not done
        // here.)
        let mut seen = std::collections::HashSet::new();
        for (leaf, _) in &leaves {
            let Some(o @ HeapObj::Object { class: ObjClass::Ordinary, .. }) = s.heap.get(leaf) else { return false };
            if o.own(k).is_some_and(|p| p.attrs & CONFIGURABLE == 0) || !seen.insert(*leaf) {
                return false;
            }
        }
        for (leaf, path) in leaves {
            let Some(o) = s.heap.get(&leaf).cloned() else { continue };
            let HeapObj::Object { props, proto, class } = &o else { continue };
            if !props.iter().any(|p| p.key == k) {
                continue;
            }
            let without = HeapObj::Object { props: props.iter().filter(|p| p.key != k).cloned().collect(), proto: proto.clone(), class: *class };
            if path.is_empty() {
                s.heap.insert(leaf, without);
                continue;
            }
            let gone = Abs::Ref(s.alloc(without));
            let kept = Abs::Ref(s.alloc(o.clone()));
            // (Innermost condition first: each level picks the deleted copy
            // on its side, the kept one on the other.)
            let mut inner = gone;
            for (i, (c, side)) in path.iter().enumerate().rev() {
                let (a, b) = if *side { (inner, kept.clone()) } else { (kept.clone(), inner) };
                let ch = HeapObj::Choice { cond: c.clone(), a, b };
                if i == 0 {
                    s.heap.insert(leaf, ch);
                    inner = Abs::Ref(leaf);
                } else {
                    inner = Abs::Ref(s.alloc(ch));
                }
            }
        }
        true
    }

    /// Whether `f` is the unmodified `Object.defineProperty`.
    fn is_object_define_property(&self, f: &Abs) -> bool {
        matches!(f, Abs::Dyn(RExpr::Get(o, m)) if m == "defineProperty" && matches!(&**o, RExpr::Global(g) if g == "Object")) && self.pristine("Object")
    }

    /// `Object.defineProperty(o, key, desc)` on the choice at `addr`, when
    /// on each object it may be it only sets the value: `desc` is a plain
    /// data descriptor, and each object has `key` as its own configurable
    /// data property whose attributes `desc` leaves as they are. Each then
    /// gets `cond ? value : old` (as `choice_set`). `false` (nothing done)
    /// otherwise.
    fn choice_define(&self, s: &mut State, addr: usize, key: &Abs, desc: &Abs, pc: usize, out: &mut Vec<Op>) -> bool {
        let Some(k) = self.prop_key_static(s, key) else { return false };
        let Abs::Ref(d) = desc else { return false };
        let Some(HeapObj::Object { props: dp, proto, class: ObjClass::Ordinary }) = s.heap.get(d) else { return false };
        if *proto != INTRINSIC_PROTO || k == "__proto__" {
            return false;
        }
        let mut value = None;
        let mut set_attrs: Vec<(u8, bool)> = Vec::new();
        for p in dp {
            let PVal::Data(v) = &p.val else { return false };
            match p.key.as_str() {
                "value" => value = Some(v.clone()),
                "writable" | "enumerable" | "configurable" => {
                    let Some(t) = v.truthy() else { return false };
                    let bit = match p.key.as_str() {
                        "writable" => WRITABLE,
                        "enumerable" => ENUMERABLE,
                        _ => CONFIGURABLE,
                    };
                    set_attrs.push((bit, t));
                }
                "get" | "set" => return false,
                _ => {}
            }
        }
        let mut leaves = Vec::new();
        if !self.choice_leaves(s, addr, &mut Vec::new(), &mut leaves) {
            return false;
        }
        for (leaf, _) in &leaves {
            let Some(o @ HeapObj::Object { class: ObjClass::Ordinary, .. }) = s.heap.get(leaf) else { return false };
            let Some(p) = o.own(&k) else { return false };
            let PVal::Data(old) = &p.val else { return false };
            if p.attrs & CONFIGURABLE == 0 || set_attrs.iter().any(|&(bit, t)| (p.attrs & bit != 0) != t) {
                return false;
            }
            if let Some(v) = &value {
                if old != v && (matches!(old, Abs::Ref(_)) || matches!(v, Abs::Ref(_))) {
                    return false;
                }
            }
        }
        if let Some(v) = value {
            self.choice_write(s, leaves, &k, v, pc, out);
        }
        true
    }

    /// The intrinsic array method `m` called on the choice at `addr`: on
    /// each array it may be, when the method changes no object that
    /// exists (it may make new ones), the results chosen as the arrays
    /// are. `None` (the state as it was) otherwise.
    fn choice_array_call(&self, s: &mut State, m: &str, addr: usize, args: &[Abs], pc: usize) -> Option<Abs> {
        match s.heap.get(&addr)?.clone() {
            HeapObj::Choice { cond, a, b } => {
                if let Some(t) = self.truthy_in(s, &cond) {
                    let Abs::Ref(x) = (if t { a } else { b }) else { return None };
                    return self.choice_array_call(s, m, x, args, pc);
                }
                let (Abs::Ref(x), Abs::Ref(y)) = (a, b) else { return None };
                let mut st = s.clone();
                let vx = self.choice_array_call(&mut st, m, x, args, pc)?;
                let vy = self.choice_array_call(&mut st, m, y, args, pc)?;
                let r = self.choice_join(&mut st, &cond, vx, vy)?;
                *s = st;
                Some(r)
            }
            HeapObj::Array(_) => {
                let before = s.heap.clone();
                let r = self.try_array_native(s, m, addr, args, pc)?;
                before.iter().all(|(a, o)| s.heap.get(a) == Some(o)).then_some(r)
            }
            _ => None,
        }
    }

    /// `e` as what the path `st` knows makes it: a choice whose condition
    /// it settles is that side (a variable holding one, that side's
    /// constant).
    fn simplify_under(&self, st: &State, e: &RExpr) -> RExpr {
        self.simplify_with(&st.facts, e)
    }

    /// A condition that is a choice whose sides have opposite truthiness
    /// (`ob = c ? null : {...}` tested as `ob`): the choice's own condition
    /// (or its negation), so the choice itself may go unused.
    fn condition_through_cases(&self, facts: &crate::facts::Facts, e: &RExpr) -> Option<RExpr> {
        let RExpr::Var(v) = e else { return None };
        let cases = facts.get(v)?.cases.clone()?;
        match (cases.1.truthiness(), cases.2.truthiness()) {
            (Some(true), Some(false)) => Some(cases.0.clone()),
            (Some(false), Some(true)) => Some(RExpr::Opaque("!".into(), vec![cases.0.clone()])),
            _ => None,
        }
    }

    /// `simplify_under`, with the facts given.
    fn simplify_with(&self, facts: &crate::facts::Facts, e: &RExpr) -> RExpr {
        let lookup = |v: usize| facts.get(&v).cloned();
        let settled = |c: &RExpr| crate::facts::info_of(c, &lookup, self.typed_intrinsics()).truthiness();
        match e {
            RExpr::Opaque(op, xs) if op == "?:" && xs.len() == 3 => match settled(&xs[0]) {
                Some(true) => self.simplify_with(facts, &xs[1]),
                Some(false) => self.simplify_with(facts, &xs[2]),
                None => e.clone(),
            },
            RExpr::Var(v) => {
                if let Some(cases) = facts.get(v).and_then(|i| i.cases.clone()) {
                    let side = match settled(&cases.0) {
                        Some(true) => &cases.1,
                        Some(false) => &cases.2,
                        None => return e.clone(),
                    };
                    if let Some(c) = &side.eq {
                        return c.clone();
                    }
                }
                e.clone()
            }
            _ => e.clone(),
        }
    }

    /// `converts_unknown`, where what the path knows of a value's type
    /// counts: converting a value that cannot be an object, a function, a
    /// Symbol or a BigInt runs no code and cannot throw.
    fn converts_unknown_in(&self, s: &State, e: &RExpr) -> bool {
        if !converts_unknown(e) {
            return false;
        }
        let lookup = |x: usize| s.facts.get(&x).cloned();
        let risky = |x: &RExpr| {
            crate::facts::info_of(x, &lookup, self.typed_intrinsics()).types
                & (crate::facts::T_OBJ | crate::facts::T_FUNC | crate::facts::T_SYM | crate::facts::T_BIGINT)
                != 0
        };
        fn walk(e: &RExpr, risky: &dyn Fn(&RExpr) -> bool) -> bool {
            let here = match e {
                RExpr::Bin(op, a, b) => !matches!(op, Bop::Eq | Bop::Ne) && (risky(a) || risky(b)),
                RExpr::Opaque(op, args) => {
                    !matches!(op.as_str(), "!" | "typeof" | "void" | "?:" | "&&" | "||" | "??" | "," | "in" | "instanceof")
                        && args.iter().any(|a| risky(a))
                }
                _ => false,
            };
            here || match e {
                RExpr::Bin(_, a, b) | RExpr::Index(a, b) => walk(a, risky) || walk(b, risky),
                RExpr::Opaque(_, xs) | RExpr::ArrayLit(xs) => xs.iter().any(|x| walk(x, risky)),
                RExpr::Get(o, _) => walk(o, risky),
                _ => false,
            }
        }
        walk(e, &risky)
    }

    /// Run the operands a decision drops for what they do: one that can
    /// throw or converts a value of unknown type (its `valueOf` runs).
    fn keep_effects(&self, s: &mut State, operands: &[&Abs], pc: usize, out: &mut Vec<Op>) {
        for v in operands {
            if let Abs::Dyn(e) = v {
                if self.throws(e) || self.converts_unknown_in(s, e) {
                    self.forbid_residual_in_try(s, "a discarded may-throw expression");
                    out.push(Op::Eval { dst: Js::discard_var(pc), expr: e.clone() });
                }
            }
        }
    }

    /// For an ordinary object: whether its `__proto__` is the accessor of
    /// `Object.prototype` (no object on its chain has its own `__proto__`,
    /// and the chain ends in `Object.prototype`). `None` when the chain is
    /// not all modeled.
    fn proto_accessor_reaches(&self, s: &State, addr: usize) -> Option<bool> {
        let mut cur = addr;
        for _ in 0..64 {
            // (A function of known code inherits from `Function.prototype`,
            // which, unmodified, inherits the accessor too.)
            let (props, proto) = match s.heap.get(&cur)? {
                HeapObj::Object { props, proto, class } if *class == ObjClass::Ordinary => (props, proto),
                HeapObj::Closure { props, proto, known: true, .. } if self.pristine("Function") => (props, proto),
                HeapObj::Object { .. } | HeapObj::Closure { .. } => return Some(false),
                _ => return None,
            };
            if props.iter().any(|p| p.key == "__proto__") {
                return Some(false);
            }
            match proto {
                p if *p == INTRINSIC_PROTO => return Some(true),
                Abs::Ref(next) => cur = *next,
                Abs::Null => return Some(false),
                _ => return None,
            }
        }
        None
    }

    /// The Prepack intrinsic `v` names, when the environment defines them
    /// (`__abstract`, or `global.__abstract`).
    fn env_intrinsic(&self, v: &Abs) -> Option<&'static str> {
        if self.intrinsics.is_empty() {
            return None;
        }
        let name = match v {
            Abs::Dyn(RExpr::Global(g)) => g.as_str(),
            Abs::Dyn(RExpr::Get(b, k)) if is_global_object(&Abs::Dyn((**b).clone())) => k.as_str(),
            _ => return None,
        };
        self.intrinsics.iter().copied().find(|n| *n == name)
    }

    /// A call of a Prepack intrinsic (see `intrinsics`).
    fn call_intrinsic(&self, s: &mut State, name: &str, args: Vec<Abs>, pc: usize, out: &mut Vec<Op>, ret: RetMode) -> Step<Js> {
        match name {
            n if TYPED_INTRINSICS.contains(&n) => {
                // An unknown value of the named type (or the template's
                // shape), read once, in program order. `__abstract(type,
                // name, value)` is `value` at runtime (the value a program
                // run without Prepack has there); `__abstract(type, name)`
                // is the expression `name` evaluated in the global scope,
                // which reads the globals: they are written out first.
                // (A template object's properties are the value's: what is
                // known of each, read before it is passed on.)
                let tprops: Vec<(String, Info)> = match args.first() {
                    Some(Abs::Ref(t)) => match s.heap.get(t) {
                        Some(HeapObj::Object { props, .. }) => props
                            .iter()
                            .filter_map(|p| {
                                let PVal::Data(v) = &p.val else { return None };
                                let info = match v {
                                    Abs::Ref(_) => return None,
                                    Abs::Dyn(RExpr::Var(w)) => s
                                        .facts
                                        .get(w)
                                        .cloned()
                                        .or_else(|| self.declared_types.borrow().get(w).map(|(_, i)| i.clone()))?,
                                    v => self.info_abs(s, v)?,
                                };
                                Some((p.key.clone(), info))
                            })
                            .collect(),
                        _ => Vec::new(),
                    },
                    _ => Vec::new(),
                };
                let mut escaped = std::collections::HashSet::new();
                let expr = if args.len() >= 3 {
                    self.operand_rexpr(s, &args[2], &mut escaped, out)
                } else {
                    self.sync_globals(s, false, out);
                    let mut rargs = Vec::with_capacity(args.len());
                    for a in &args {
                        rargs.push(self.operand_rexpr(s, a, &mut escaped, out));
                    }
                    RExpr::Call(Box::new(RExpr::Global(n.to_string())), rargs)
                };
                let mut mask = match args.first() {
                    Some(Abs::Str(t)) => crate::facts::declared_type_mask(t).unwrap_or(crate::facts::T_ALL),
                    Some(Abs::Ref(a)) => match &s.heap[a] {
                        HeapObj::Closure { .. } => crate::facts::T_FUNC,
                        _ => crate::facts::T_OBJ,
                    },
                    _ => crate::facts::T_ALL,
                };
                if n.ends_with("OrNull") || n.ends_with("OrNullOrUndefined") {
                    mask |= crate::facts::T_NULL;
                }
                if n.ends_with("OrUndefined") || n.ends_with("OrNullOrUndefined") {
                    mask |= crate::facts::T_UNDEF;
                }
                let dst = Js::opaque_call_var(pc);
                let info = Info { types: mask, props: if self.facts_off { Vec::new() } else { tprops }, ..Info::top() };
                self.declared_types.borrow_mut().insert(dst, (expr.clone(), info));
                self.emit_temp(s, dst, expr, pc, out);
                s.top_mut().pc += 1;
                self.finish_call(s, Abs::Dyn(RExpr::Var(dst)), Abs::Undef, ret, pc, out);
                Step::Continue
            }
            "__makeFinal" => {
                // At runtime the object is frozen.
                let n = args.len();
                s.top_mut().ostack.push(Abs::Dyn(RExpr::Get(Box::new(RExpr::Global("Object".into())), "freeze".into())));
                s.top_mut().ostack.extend(args);
                self.do_call(s, n, pc, out, Abs::Dyn(RExpr::Global("Object".into())), ret, Abs::Undef)
            }
            "__evaluatePureFunction" | "__eagerlyRequireModuleDependencies" | "__residual" => {
                // `f()` / `f(...args)`: what the runtime does.
                let mut args = args;
                let f = if name == "__residual" {
                    if args.len() < 2 {
                        panic!("__residual(type, f, ...args) needs a function");
                    }
                    args.remove(0);
                    args.remove(0)
                } else {
                    if args.is_empty() {
                        panic!("__evaluatePureFunction(f) needs a function");
                    }
                    args.truncate(1);
                    args.remove(0)
                };
                let n = args.len();
                s.top_mut().ostack.push(f);
                s.top_mut().ostack.extend(args);
                self.do_call(s, n, pc, out, Abs::Undef, ret, Abs::Undef)
            }
            "__assume" => {
                // The condition holds from here on.
                if let Some(Abs::Dyn(c)) = args.first() {
                    crate::facts::learn(&mut s.facts, c, true, self.typed_intrinsics());
                }
                s.top_mut().pc += 1;
                self.finish_call(s, Abs::Undef, Abs::Undef, ret, pc, out);
                Step::Continue
            }
            _ => {
                // An annotation for Prepack: nothing happens at runtime.
                // (`__optimize(f)` and `__makeSimple(o)` and the like return
                // their argument.)
                // `__assumeDataProperty(global, "g", v)`: the global `g` is a
                // data property holding the value `v` describes (read now;
                // what is known of `v` is known of it while it is tracked).
                if name == "__assumeDataProperty" && !self.facts_off && !self.in_residual_body.get() {
                    if let (Some(o), Some(Abs::Str(g)), Some(Abs::Dyn(RExpr::Var(v)))) = (args.first(), args.get(1), args.get(2)) {
                        let info = s.facts.get(v).cloned().or_else(|| self.declared_types.borrow().get(v).map(|(_, i)| i.clone()));
                        if let (true, Some(info)) = (is_global_object(o), info) {
                            let t = self.aux_var(51, pc, 0);
                            let read = RExpr::Global(g.clone());
                            self.declared_types.borrow_mut().insert(t, (read.clone(), info));
                            self.emit_temp(s, t, read, pc, out);
                            s.globals.insert(g.clone(), (Abs::Dyn(RExpr::Var(t)), false));
                        }
                    }
                }
                if name == "__makeSimple" {
                    if let Some(Abs::Dyn(RExpr::Var(v))) = args.first() {
                        self.simple_vars.borrow_mut().insert(*v);
                        // (The variable it was read from, too.)
                        if let Some((RExpr::Var(e), _)) = self.declared_types.borrow().get(v) {
                            self.simple_vars.borrow_mut().insert(*e);
                        }
                    }
                }
                if name == "__optimizeReactComponentTree" {
                    self.react_mark_root(s, &args);
                }
                let v = match name {
                    "__optimize" | "__makeSimple" | "__makePartial" => args.into_iter().next().unwrap_or(Abs::Undef),
                    _ => Abs::Undef,
                };
                s.top_mut().pc += 1;
                self.finish_call(s, v, Abs::Undef, ret, pc, out);
                Step::Continue
            }
        }
    }
}

impl Js {
    /// Does re-entering this loop point with `cand` indicate UNBOUNDED divergence
    /// (so it must residualize), as opposed to a bounded static loop that should
    /// keep unrolling? Same control point/heap, and every changed local is either:
    ///   - a `Dyn` value growing as a superterm (`acc -> acc - 1`) — unbounded
    ///     data accumulation (at least one such is required: the growth signal), or
    ///   - a non-`Dyn` ACCUMULATOR (a static value not in the loop's header
    ///     condition) — which a data loop also grows without bound; it will be
    ///     generalized (materialized to a runtime variable) along with the loop.
    /// Does the transitive heap closure of `start` reach any id in `targets`?
    /// Used to reject keeping an object static when it (transitively) aliases an
    /// object mutated in the loop (e.g. a closure that captured a mutated array).
    fn heap_touches(
        heap: &Heap,
        start: usize,
        targets: &std::collections::HashSet<usize>,
    ) -> bool {
        let mut seen: std::collections::HashSet<usize> = Default::default();
        let mut stack = vec![start];
        while let Some(id) = stack.pop() {
            if targets.contains(&id) {
                return true;
            }
            if !seen.insert(id) {
                continue;
            }
            let obj = match heap.get(&id) {
                Some(o) => o,
                None => continue,
            };
            let push = |a: &Abs, stack: &mut Vec<usize>| {
                if let Abs::Ref(r) = a {
                    stack.push(*r);
                }
            };
            obj.children().into_iter().for_each(|a| push(a, &mut stack));
        }
        false
    }

    /// A changed slot that is a loop GUARD (an induction variable in the header
    /// condition, e.g. `i` in `i < 10`) means the loop is statically bounded —
    /// return false so it keeps unrolling. This is what distinguishes an
    /// accumulator (generalize) from an inductor (unroll).
    /// Two visits of a loop head that differ only in the loop's counters (see
    /// `loop_counters`), on a path that took a dynamic branch in the
    /// iteration: each unrolled iteration would be the same residual code
    /// (nothing in the body reads the counter), so the loop runs at runtime.
    fn counter_only_loop(&self, seen: &State, cand: &State) -> bool {
        if !cand.branched_since_head || seen.frames.len() != cand.frames.len() {
            return false;
        }
        let fi = cand.frames.len() - 1;
        let (sf, cf) = (&seen.frames[fi], &cand.frames[fi]);
        let counters = match self.loop_counters.get(cf.pc) {
            Some(c) if !c.is_empty() => c,
            _ => return false,
        };
        if seen.frames[..fi] != cand.frames[..fi] || sf.locals.len() != cf.locals.len() || sf.ostack != cf.ostack {
            return false;
        }
        let mut differs = false;
        for slot in 0..cf.locals.len() {
            if sf.locals[slot] != cf.locals[slot] {
                if !counters.contains(&slot) {
                    return false;
                }
                differs = true;
            }
        }
        differs && seen.globals == cand.globals && seen.heap == cand.heap
    }

    fn loop_diverges(&self, seen: &State, cand: &State, cand_data: usize) -> bool {
        // Cheap structural checks first; the O(heap) `heap ==` is done LAST.
        if seen.frames.len() != cand.frames.len() {
            return false;
        }
        let fi = cand.frames.len() - 1;
        let sf = &seen.frames[fi];
        let cf = &cand.frames[fi];
        if sf.pc != cf.pc || sf.locals.len() != cf.locals.len() || sf.ostack != cf.ostack {
            return false;
        }
        // A loop that has built LOOP_GROWTH_LIMIT elements or properties of
        // data since an earlier visit (in the same calling context): even
        // when bounded, unrolling it spells the data out element by element
        // in the residual (a 1000-entry table as a 1000-element literal),
        // where the loop itself is a few lines. It runs at runtime.
        // (Growth is at most all the candidate's data: see `heap_data`.)
        if cand_data >= LOOP_GROWTH_LIMIT && seen.frames[..fi] == cand.frames[..fi] && heap_growth(&seen.heap, &cand.heap) >= LOOP_GROWTH_LIMIT {
            return true;
        }
        if self.counter_only_loop(seen, cand) {
            return true;
        }
        let guards = self.loop_guards.get(cf.pc).map(Vec::as_slice).unwrap_or(&[]);
        let dispatch = self.drives_dispatch.get(cf.func).map(Vec::as_slice).unwrap_or(&[]);
        let mut grew = false;
        // A local that changed to or from a static value: static progress.
        let mut static_change = false;
        for slot in 0..cf.locals.len() {
            let (s, c) = (&sf.locals[slot], &cf.locals[slot]);
            if s == c {
                continue;
            }
            if !s.is_dynamic() || !c.is_dynamic() {
                static_change = true;
            }
            // Two different STATIC values of a slot that guards some loop of
            // this function: a different, bounded state (an outer loop's
            // counter seen from an inner loop's head), not growth. (A static
            // value that only accumulates data, never deciding control, is
            // an accumulator: tolerated below, and generalized with the loop.)
            if !s.is_dynamic()
                && !c.is_dynamic()
                && !matches!(s, Abs::Ref(_))
                && !matches!(c, Abs::Ref(_))
                && self.fn_guards.get(cf.func).is_some_and(|g| g.get(slot).copied().unwrap_or(false))
            {
                return false;
            }
            if let (Abs::Dyn(a), Abs::Dyn(b)) = (s, c) {
                if rexpr_subterm(a, b) {
                    grew = true;
                    continue;
                }
            }
            // A changed slot that did not grow as a `Dyn` superterm. A loop GUARD
            // (induction variable in the header condition) keeps the loop bounded →
            // unroll. A changed DISPATCH slot (used as `a[slot]`, e.g. a VM program
            // counter) means the two states are at DIFFERENT control positions — not
            // the same loop iteration — which happens at a BRANCH JOIN (the two arms
            // carry distinct static pcs). Generalizing it there would merge the
            // dispatch index to one runtime variable and escape the static block
            // table; keep them split instead. A changed HEAP REF likewise
            // distinguishes real structure. Only a changed PRIMITIVE that is neither
            // a guard nor a dispatch index is an accumulator (`sum`), tolerated and
            // generalized along with the loop.
            let is_dispatch = slot < dispatch.len() && dispatch[slot];
            if guards.contains(&slot)
                || is_dispatch
                || matches!(s, Abs::Ref(_))
                || matches!(c, Abs::Ref(_))
            {
                return false;
            }
        }
        // A guard that is a tracked global with two different static values:
        // an induction variable, as for a guard slot.
        let guard_globals = self.loop_guard_globals.get(cf.pc).map(Vec::as_slice).unwrap_or(&[]);
        for name in guard_globals {
            if let (Some((a, _)), Some((b, _))) = (seen.globals.get(name), cand.globals.get(name)) {
                if a != b && !a.is_dynamic() && !b.is_dynamic() && !matches!(a, Abs::Ref(_)) && !matches!(b, Abs::Ref(_)) {
                    return false;
                }
            }
        }
        if seen.heap == cand.heap {
            return grew;
        }
        // Heap growth only counts between two iterations of the same loop in the
        // same calling context. With different caller frames (a recursive walk
        // reaching this point for a different node), a field that changed once
        // in between (a Brainfuck `add` on a tape cell) is not loop growth.
        if seen.frames[..fi] != cand.frames[..fi] {
            return false;
        }
        match self.heap_field_changes(&seen.heap, &cand.heap) {
            Some((_, heap_grew)) => grew || heap_grew,
            // Structures changed shape (an array grew, an object gained a
            // property). With static progress elsewhere (a counter, an
            // iterator's index, a field moving between static values) the
            // loop is bounded by that and keeps unrolling, as a worklist
            // traversal unrolls to its fixpoint. With none, the loop just
            // builds up data under control it does not decide statically
            // (a dynamic `break`): that is unbounded growth. `generalize`
            // turns the growing objects into runtime values.
            None => {
                let shapes = self.heap_shape_changes(&seen.heap, &cand.heap);
                !static_change
                    && !self.heap_static_progress(&seen.heap, &cand.heap)
                    && !shapes.is_empty()
                    && shapes.iter().all(|a| pure_growth(&seen.heap[a], &cand.heap[a]))
            }
        }
    }

    /// Did some object present in both heaps, with the same shape, change a
    /// value between two static values (a counter field, an iterator index)?
    fn heap_static_progress(&self, seen: &Heap, cand: &Heap) -> bool {
        for (addr, c) in cand.iter() {
            let Some(s) = seen.get(addr) else { continue };
            if s == c {
                continue;
            }
            let same_shape = match (s, c) {
                (HeapObj::Array(a), HeapObj::Array(b)) => a.len() == b.len(),
                (HeapObj::Builtin { kind: k1, data: d1 }, HeapObj::Builtin { kind: k2, data: d2 }) => {
                    k1 == k2 && d1.len() == d2.len()
                }
                (HeapObj::Object { .. }, HeapObj::Object { .. }) | (HeapObj::Closure { .. }, HeapObj::Closure { .. }) => {
                    obj_cell_labels(s) == obj_cell_labels(c)
                }
                // A generator that moved to another suspension point (or
                // finished) made static progress.
                (HeapObj::Generator { frame: f1, state: s1, .. }, HeapObj::Generator { frame: f2, state: s2, .. }) => {
                    if s1 != s2 || f1.as_ref().map(|f| f.pc) != f2.as_ref().map(|f| f.pc) {
                        return true;
                    }
                    f1.as_ref().map(|f| f.values().count()) == f2.as_ref().map(|f| f.values().count())
                }
                _ => false,
            };
            if same_shape
                && s.children().into_iter().zip(c.children()).any(|(x, y)| x != y && (!x.is_dynamic() || !y.is_dynamic()))
            {
                return true;
            }
        }
        false
    }

    /// Heap objects present in both heaps whose shape differs: an array's
    /// length, an object's or function's property list, or the kind.
    fn heap_shape_changes(&self, seen: &Heap, cand: &Heap) -> Vec<usize> {
        let mut out = Vec::new();
        for (addr, c) in cand.iter() {
            let Some(s) = seen.get(addr) else { continue };
            if s == c {
                continue;
            }
            let differs = match (s, c) {
                (HeapObj::Array(a), HeapObj::Array(b)) => a.len() != b.len(),
                (HeapObj::Object { .. }, HeapObj::Object { .. }) | (HeapObj::Closure { .. }, HeapObj::Closure { .. }) => {
                    obj_cell_labels(s) != obj_cell_labels(c)
                }
                // (A typed array's buffer whose elements changed: written by
                // the loop, it is a runtime buffer from here.)
                (HeapObj::Builtin { kind: k1, data: d1 }, HeapObj::Builtin { kind: k2, data: d2 }) if k1 == "ArrayBuffer" && k2 == "ArrayBuffer" => {
                    d1 != d2
                }
                (HeapObj::Builtin { kind: k1, data: d1 }, HeapObj::Builtin { kind: k2, data: d2 }) => k1 != k2 || d1.len() != d2.len(),
                // A generator that moved on (another state or suspension
                // point, other values in its activation): a runtime generator
                // from here (rebuilt by its resume function when suspended).
                (HeapObj::Generator { .. }, HeapObj::Generator { .. }) => true,
                _ => true,
            };
            if differs {
                out.push(*addr);
            }
        }
        out
    }

    /// Compare two heaps that should hold the SAME objects (same addresses, same
    /// kinds, same array lengths / object keys) and differ only in PRIMITIVE
    /// fields, as when a loop updates an array of registers in place. Returns the
    /// changed `(addr, field index)` pairs and whether any changed field grew as
    /// a `Dyn` superterm (the growth signal, as for locals), or `None` when the
    /// heaps differ in structure (an added/removed object, a changed length, a
    /// changed reference), which is left to the existing materialization rules.
    fn heap_field_changes(
        &self,
        seen: &Heap,
        cand: &Heap,
    ) -> Option<(Vec<(usize, usize)>, bool)> {
        if seen.len() != cand.len() {
            return None;
        }
        let creation = self.creation_pc.borrow();
        let mut changes = Vec::new();
        let mut grew = false;
        for (addr, c) in cand.iter() {
            let s = seen.get(addr)?;
            if s == c {
                continue;
            }
            let pairs: Vec<(&Abs, &Abs)> = match (s, c) {
                (HeapObj::Array(a), HeapObj::Array(b)) if a.len() == b.len() && a.props == b.props => {
                    a.iter().zip(b.iter()).collect()
                }
                (HeapObj::Object { .. }, HeapObj::Object { .. }) if obj_cell_labels(s) == obj_cell_labels(c) => {
                    s.children().into_iter().zip(c.children()).collect()
                }
                _ => return None,
            };
            // The field's residual name is keyed by the object's creation site.
            creation.get(addr)?;
            for (idx, (a, b)) in pairs.into_iter().enumerate() {
                if a == b {
                    continue;
                }
                if matches!(a, Abs::Ref(_)) || matches!(b, Abs::Ref(_)) {
                    return None;
                }
                // A field moving between two STATIC values may be what bounds the
                // loop (a Brainfuck tape cell counted down by `while (tape[p])`),
                // the heap analogue of a loop guard; which fields the condition
                // reads isn't tracked, so keep unrolling, as before.
                if !a.is_dynamic() && !b.is_dynamic() {
                    return None;
                }
                if let (Abs::Dyn(x), Abs::Dyn(y)) = (a, b) {
                    if rexpr_subterm(x, y) {
                        grew = true;
                    }
                }
                changes.push((*addr, idx));
            }
        }
        Some((changes, grew))
    }

    /// A residual temp interned by `(tag, a, b)`, so the same purpose at the
    /// same place always gets the same name.
    fn aux_var(&self, tag: u8, a: usize, b: usize) -> usize {
        let mut ids = self.aux_ids.borrow_mut();
        let n = ids.len();
        *ids.entry((tag, a, b)).or_insert(3_800_000_000 + 2 * n)
    }

    /// Emit the property definitions (and prototype) of a materialized object
    /// or function bound to `dst`, given its children already converted to
    /// residual expressions (`kids`, in `HeapObj::children` order). An
    /// ordinary assignment `dst.k = v` is used when it is equivalent to
    /// defining the property (default attributes, a data property, and no
    /// setter it could hit on the prototype); otherwise
    /// `Object.defineProperty(dst, k, descriptor)`.
    fn emit_props(&self, dst: usize, addr: usize, obj: &HeapObj, kids: &[RExpr], heap: &Heap, out: &mut Vec<Op>) {
        let (props, proto_r, skip) = match obj {
            // The residual function object itself: nothing known to add.
            HeapObj::Closure { known: false, .. } => return,
            HeapObj::Object { props, .. } => (props, &kids[kids.len() - 1], 0),
            HeapObj::Array(a) => (&a.props, &RExpr::Undef, a.elems.len()),
            HeapObj::Closure { captured, props, .. } => (props, &kids[kids.len() - 1], captured.len()),
            _ => return,
        };
        // (Assignment defines an own data property exactly when nothing up
        // the prototype chain intercepts it: see `assignment_defines`.)
        let proto = match obj {
            HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } => proto,
            HeapObj::Array(_) => &INTRINSIC_PROTO,
            _ => unreachable!(),
        };
        let chain_clear = |key: &str| self.assignment_defines(heap, matches!(obj, HeapObj::Closure { .. }), proto, key);
        let mut k = skip;
        // Consecutive definitions go out as one `Object.defineProperties`
        // (in key order; a plain assignment between them flushes the batch).
        let mut batch: Vec<(String, RExpr)> = Vec::new();
        let flush = |batch: &mut Vec<(String, RExpr)>, out: &mut Vec<Op>, i: usize| {
            if batch.is_empty() {
                return;
            }
            let (expr, tag) = if batch.len() == 1 {
                let (key, desc) = batch.pop().unwrap();
                let define = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "defineProperty".to_string());
                (RExpr::Call(Box::new(define), vec![RExpr::Var(dst), RExpr::Str(key), desc]), 2)
            } else {
                let define = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "defineProperties".to_string());
                (RExpr::Call(Box::new(define), vec![RExpr::Var(dst), RExpr::ObjectLit(std::mem::take(batch))]), 2)
            };
            out.push(Op::Eval { dst: self.aux_var(tag, addr, i), expr });
        };
        for (i, p) in props.iter().enumerate() {
            // An ordinary function's own `prototype` (writable, not
            // enumerable or configurable) already exists on the residual
            // function (a `function`, whatever its captures) with those
            // attributes: assigning keeps them.
            let fn_prototype = matches!(obj, HeapObj::Closure { fid, .. } if self.fn_kinds[*fid] == FnKind::Normal && !self.is_async[*fid])
                && p.key == "prototype"
                && p.attrs == WRITABLE;
            let simple = fn_prototype
                || (p.attrs == DEFAULT_ATTRS
                    && matches!(p.val, PVal::Data(_))
                    && p.key != "__proto__"
                    && chain_clear(&p.key)
                    && !matches!(obj, HeapObj::Closure { .. } if matches!(p.key.as_str(), "name" | "length")));
            let mut fields: Vec<(String, RExpr)> = Vec::new();
            match p.val {
                PVal::Data(_) => {
                    if simple {
                        flush(&mut batch, out, i);
                        out.push(Op::SetProp { obj: RExpr::Var(dst), key: p.key.clone(), val: kids[k].clone() });
                        k += 1;
                        continue;
                    }
                    fields.push(("value".to_string(), kids[k].clone()));
                    fields.push(("writable".to_string(), RExpr::Bool(p.attrs & WRITABLE != 0)));
                    k += 1;
                }
                PVal::Accessor { .. } => {
                    self.escaped_accessors.set(true);
                    fields.push(("get".to_string(), kids[k].clone()));
                    fields.push(("set".to_string(), kids[k + 1].clone()));
                    k += 2;
                }
            }
            fields.push(("enumerable".to_string(), RExpr::Bool(p.attrs & ENUMERABLE != 0)));
            fields.push(("configurable".to_string(), RExpr::Bool(p.attrs & CONFIGURABLE != 0)));
            // An ordinary object's shell has no own properties, so this
            // defines a new one: a field at its default (`false`,
            // `undefined`) can go. (A function or array has intrinsic own
            // properties a definition could be updating.)
            if matches!(obj, HeapObj::Object { .. }) {
                fields.retain(|(_, v)| !matches!(v, RExpr::Bool(false) | RExpr::Undef));
            }
            // (A repeated key in one batch would be one definition: flush.)
            if batch.iter().any(|(bk, _)| *bk == p.key) {
                flush(&mut batch, out, i);
            }
            batch.push((p.key.clone(), RExpr::ObjectLit(fields)));
        }
        flush(&mut batch, out, props.len());
        // A function's non-default prototype (`class B extends A`). An
        // object's prototype is set when its shell is created.
        if let HeapObj::Closure { proto, props: own, .. } = obj {
            if *proto != INTRINSIC_PROTO {
                // (`f.__proto__ = p`: `Object.prototype`'s accessor, which
                // unmodified sets it, for an object or null as `p` is, when
                // nothing on the function's chain has a `__proto__` of its
                // own.)
                if self.pristine("Object") && self.pristine("Function") && !own.iter().any(|p| p.key == "__proto__") {
                    out.push(Op::SetProp { obj: RExpr::Var(dst), key: "__proto__".into(), val: proto_r.clone() });
                } else {
                    let set = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "setPrototypeOf".to_string());
                    out.push(Op::Eval {
                        dst: self.aux_var(3, addr, 0),
                        expr: RExpr::Call(Box::new(set), vec![RExpr::Var(dst), proto_r.clone()]),
                    });
                }
            }
        }
    }

    /// Does assigning `key` to an object without it (a function's when
    /// `function`) whose [[Prototype]] is `proto` define an own data
    /// property: nothing up the chain intercepts it (a setter or a read-only
    /// property)? The chain is checked in its final modeled state, which is
    /// a superset of whatever the runtime chain holds while it is built.
    fn assignment_defines(&self, heap: &Heap, function: bool, proto: &Abs, key: &str) -> bool {
        // (A function's own `name` and `length` are read-only, and
        // `Function.prototype`'s `caller` and `arguments` accessors.)
        let fn_key = matches!(key, "name" | "length" | "caller" | "arguments");
        if fn_key && function {
            return false;
        }
        let mut cur = proto.clone();
        for _ in 0..10_000 {
            match cur {
                Abs::Undef => return true,
                Abs::Null => return true,
                // (A runtime ordinary function: see `set_resolves_statically`.)
                Abs::Dyn(e) => return self.ordinary_value(&e) && !fn_key,
                Abs::Ref(p) => match &heap[&p] {
                    o @ (HeapObj::Object { .. } | HeapObj::Closure { .. }) => {
                        if let Some(pr) = o.own(key) {
                            return matches!(pr.val, PVal::Data(_)) && pr.attrs & WRITABLE != 0;
                        }
                        if fn_key && matches!(o, HeapObj::Closure { .. }) {
                            return false;
                        }
                        cur = match o {
                            HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } => proto.clone(),
                            _ => unreachable!(),
                        };
                    }
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// A fresh arguments object of `elems` (sloppy or strict), from a residual
    /// helper that returns its `arguments`.
    fn arguments_shell(strict: bool, elems: Vec<RExpr>) -> RExpr {
        let helper = if strict { STRICT_ARGUMENTS_HELPER } else { SLOPPY_ARGUMENTS_HELPER };
        RExpr::Call(Box::new(RExpr::Global(helper.into())), elems)
    }

    /// The ops that make the arguments shell `dst` (holding the first
    /// `npassed` elements, its `length` `npassed`, its `callee` the helper or
    /// `%ThrowTypeError%`) into the arguments object `o`: each other own
    /// property set or defined, `length`/`callee` redefined unless they
    /// already match, deleted if `o` lacks them; its prototype if changed.
    /// `kids` are `o`'s materialized children.
    fn arguments_props(&self, dst: usize, addr: usize, o: &HeapObj, kids: &[RExpr], npassed: usize, heap: &Heap) -> Vec<Op> {
        let HeapObj::Object { props, proto, class: ObjClass::Arguments { strict, .. } } = o else {
            unreachable!("not an arguments object")
        };
        let thrower = |v: &Abs| is_thrower(heap, v);
        let mut out = Vec::new();
        let mut k = 0;
        let mut define = |out: &mut Vec<Op>, i: usize, key: &str, fields: Vec<(String, RExpr)>| {
            let desc = self.aux_var(1, addr, i);
            out.push(Op::NewObject { dst: desc, fields });
            let define = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "defineProperty".to_string());
            out.push(Op::Eval {
                dst: self.aux_var(2, addr, i),
                expr: RExpr::Call(Box::new(define), vec![RExpr::Var(dst), RExpr::Str(key.to_string()), RExpr::Var(desc)]),
            });
        };
        for (i, p) in props.iter().enumerate() {
            let flags = |attrs: u8| {
                vec![
                    ("enumerable".to_string(), RExpr::Bool(attrs & ENUMERABLE != 0)),
                    ("configurable".to_string(), RExpr::Bool(attrs & CONFIGURABLE != 0)),
                ]
            };
            match &p.val {
                PVal::Data(v) => {
                    let val = kids[k].clone();
                    k += 1;
                    if i < npassed {
                        continue;
                    }
                    let fresh_length = p.key == "length" && p.attrs == WRITABLE | CONFIGURABLE && *v == Abs::Num(JsNum::int(npassed as i64));
                    if fresh_length {
                        continue;
                    }
                    let own = matches!(p.key.as_str(), "length" | "callee");
                    // (The shell's own `length`, and a sloppy one's `callee`,
                    // are writable, configurable, not enumerable: assigning
                    // keeps that.)
                    let shell_attrs = p.key == "length" || (p.key == "callee" && !*strict);
                    if (p.attrs == DEFAULT_ATTRS && !own) || (shell_attrs && p.attrs == WRITABLE | CONFIGURABLE) {
                        out.push(Op::SetProp { obj: RExpr::Var(dst), key: p.key.clone(), val });
                        continue;
                    }
                    let mut fields = vec![("value".to_string(), val), ("writable".to_string(), RExpr::Bool(p.attrs & WRITABLE != 0))];
                    fields.extend(flags(p.attrs));
                    define(&mut out, i, &p.key, fields);
                }
                PVal::Accessor { get, set } => {
                    let (g, st) = (kids[k].clone(), kids[k + 1].clone());
                    k += 2;
                    if p.key == "callee" && *strict && p.attrs == 0 && thrower(get) && thrower(set) {
                        continue;
                    }
                    self.escaped_accessors.set(true);
                    let mut fields = vec![("get".to_string(), g), ("set".to_string(), st)];
                    fields.extend(flags(p.attrs));
                    define(&mut out, i, &p.key, fields);
                }
            }
        }
        for own in ["length", "callee"] {
            if !props.iter().any(|p| p.key == own) {
                out.push(Op::DeleteIndex { arr: RExpr::Var(dst), index: RExpr::Str(own.to_string()) });
            }
        }
        if *proto != INTRINSIC_PROTO {
            let set = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "setPrototypeOf".to_string());
            out.push(Op::Eval { dst: self.aux_var(3, addr, 0), expr: RExpr::Call(Box::new(set), vec![RExpr::Var(dst), kids[k].clone()]) });
        }
        out
    }

    /// The shell of a non-plain ordinary object: `Object.create(proto)`.
    fn object_shell(&self, dst: usize, proto: &Abs, proto_r: RExpr) -> Op {
        if *proto == INTRINSIC_PROTO {
            // `Object.create(Object.prototype)` is `{}`.
            return Op::NewObject { dst, fields: vec![] };
        }
        let proto_r = if *proto == INTRINSIC_PROTO {
            RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "prototype".to_string())
        } else {
            proto_r
        };
        let create = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "create".to_string());
        Op::Eval { dst, expr: RExpr::Call(Box::new(create), vec![proto_r]) }
    }

    fn heap_field_id(&self, cpc: usize, idx: usize) -> usize {
        let mut ids = self.heap_field_ids.borrow_mut();
        let n = ids.len();
        *ids.entry((cpc, idx)).or_insert(3_200_000_000 + 2 * n)
    }

    fn push(&self, s: &mut State, v: Abs) -> Step<Js> {
        s.top_mut().ostack.push(v);
        self.advance(s)
    }
    fn advance(&self, s: &mut State) -> Step<Js> {
        s.top_mut().pc += 1;
        Step::Continue
    }

    /// Give the function object at `addr` its `prototype` property if it is
    /// constructible and does not have one yet: a fresh object whose
    /// `constructor` points back at the function. Created lazily (on the first
    /// read, write or `new`), which nothing can observe: every access goes
    /// through here first.
    fn ensure_prototype(&self, s: &mut State, addr: usize) {
        let HeapObj::Closure { fid, props, known: true, .. } = &s.heap[&addr] else { return };
        let fid = *fid;
        let kind = self.fn_kinds[fid];
        if !matches!(kind, FnKind::Normal | FnKind::ClassCtor { .. }) || props.iter().any(|p| p.key == "prototype") {
            return;
        }
        let proto = s.alloc(HeapObj::object(vec![Prop {
            key: "constructor".to_string(),
            val: PVal::Data(Abs::Ref(addr)),
            attrs: WRITABLE | CONFIGURABLE,
        }]));
        self.creation_pc.borrow_mut().insert(proto, self.code.len() + 2 * fid + 1);
        // A class's `prototype` is read-only; a function's is writable.
        let attrs = if matches!(kind, FnKind::ClassCtor { .. }) { 0 } else { WRITABLE };
        if let Some(props) = s.heap.get_mut(&addr).unwrap().props_mut() {
            props.push(Prop { key: "prototype".to_string(), val: PVal::Data(Abs::Ref(proto)), attrs });
        }
    }

    fn get_prop(&self, s: &State, o: &Abs, k: &str) -> Abs {
        self.get_prop_opt(s, o, k).unwrap_or_else(|| {
            // An unmodeled property read on a static primitive (`(5).toString`,
            // `"".length`, `undefined.x`): residualize as an opaque `base.key`
            // read. Node then applies real JS semantics, including throwing for
            // `null`/`undefined` bases, so the residual stays equivalent. (Heap
            // refs are intercepted and escaped by `Instr::GetProp` before here.)
            Abs::Dyn(RExpr::Get(Box::new(o.to_rexpr()), k.to_string()))
        })
    }

    /// Resolve a property read that the abstract heap can serve, or `None` for an
    /// unmodeled case (e.g. an array method, a property on a primitive) that the
    /// caller must residualize (or, in the loop probe, treat as dynamic).
    fn get_prop_opt(&self, s: &State, o: &Abs, k: &str) -> Option<Abs> {
        match o {
            Abs::Ref(addr) => match lookup_prop(&s.heap, *addr, k) {
                Found::Data(v) => Some(v),
                Found::Missing => Some(Abs::Undef),
                Found::Accessor { .. } | Found::Unknown => None,
            },
            // A static string's `.length` (UTF-16 code units) folds (JSFuck
            // uses it for digits).
            Abs::Str(st) if k == "length" => Some(Abs::Num(JsNum::int(utf16_len(st) as i64))),
            // A property read on a dynamic value (a runtime global, a string,
            // an escaped object) passes through as an opaque `base.key` read.
            Abs::Dyn(r) => Some(Abs::Dyn(RExpr::Get(Box::new(r.clone()), k.to_string()))),
            _ => None,
        }
    }

    fn get_index(&self, s: &State, a: &Abs, i: &Abs) -> Abs {
        // String character access (`"false"[1]` → "a") folds to a one-character
        // string, or `undefined` out of range — this is how JSFuck harvests
        // letters out of coerced primitive strings.
        if let (Abs::Str(st), Abs::Num(n)) = (a, i) {
            if let Some(n) = n.as_index() {
                match utf16_unit_at(st, n) {
                    Some(Some(c)) => return Abs::Str(c),
                    Some(None) => return Abs::Undef,
                    // half of a surrogate pair: not representable statically
                    None => {}
                }
            }
        }
        let addr = match a {
            Abs::Ref(addr) => *addr,
            // A dynamic (escaped) array still supports element reads: the read
            // residualizes to an indexed load. The element value is a runtime
            // value, so the result is dynamic.
            Abs::Dyn(r) => {
                return Abs::Dyn(RExpr::Index(Box::new(r.clone()), Box::new(i.to_rexpr())));
            }
            // Indexing a primitive (`(5)[0]` → undefined, `"ab"[0]` → "a",
            // `null[0]` throws): residualize and let the runtime decide.
            _ => return Abs::Dyn(RExpr::Index(Box::new(a.to_rexpr()), Box::new(i.to_rexpr()))),
        };
        match (&s.heap[&addr], i) {
            (HeapObj::Array(elems), Abs::Num(n)) => {
                n.as_index().and_then(|n| elems.get(n).cloned()).unwrap_or(Abs::Undef)
            }
            (HeapObj::Builtin { kind, .. }, Abs::Num(n)) if kind == "TypedArray" => {
                self.ta_get(&s.heap, addr, *n).expect("index_is_static admits only modeled typed arrays")
            }
            (HeapObj::Object { .. }, Abs::Str(k)) => match lookup_prop(&s.heap, addr, k) {
                Found::Data(v) => v,
                Found::Missing => Abs::Undef,
                // `index_is_static` admits only data properties and misses.
                other => unreachable!("get_index: unservable property {k:?}: {other:?}"),
            },
            // A static container indexed by a value it can't serve statically (a
            // dynamic index, or a type-mismatched key such as `arr["x"]` /
            // `obj[5]`): the caller (`Instr::GetIndex`) escapes the container
            // first so the read residualizes. Reaching here means a ref slipped
            // through unescaped, which is a bug.
            _ => unreachable!("get_index: unescaped static container with unservable index"),
        }
    }

    /// JS `ToString` for a statically-known value (recursive for arrays). `None`
    /// if it would touch a dynamic value or a function (which we don't statically
    /// stringify). This is what lets JSFuck-style coercion soup fold to literals.
    fn to_string_static(&self, s: &State, v: &Abs) -> Option<String> {
        self.to_string_rec(s, v, &mut std::collections::HashSet::new())
    }

    fn to_string_rec(
        &self,
        s: &State,
        v: &Abs,
        on_stack: &mut std::collections::HashSet<usize>,
    ) -> Option<String> {
        Some(match v {
            Abs::Num(n) => n.to_js_string(),
            Abs::Str(st) => st.clone(),
            Abs::Bool(b) => b.to_string(),
            Abs::Null => "null".to_string(),
            Abs::Undef => "undefined".to_string(),
            Abs::Ref(addr) => {
                // A cycle (an array reachable from itself) makes `toString`
                // non-trivial in JS (`Array.join` emits "" for the revisited
                // entry). Rather than model that, bail so the `+`/coercion
                // residualizes and the runtime computes it. Always sound.
                if !on_stack.insert(*addr) {
                    return None;
                }
                let out = match &s.heap[addr] {
                    // `Array.prototype.toString` is `join(",")`, where `null` and
                    // `undefined` elements stringify to the empty string.
                    HeapObj::Array(elems) => {
                        let parts: Option<Vec<String>> = elems
                            .iter()
                            .map(|e| match e {
                                Abs::Null | Abs::Undef => Some(String::new()),
                                _ => self.to_string_rec(s, e, on_stack),
                            })
                            .collect();
                        parts?.join(",")
                    }
                    // A plain object stringifies to "[object Object]" unless it
                    // carries its own `toString`/`valueOf` (user code runs
                    // then: not folded).
                    // (Both conversions must resolve to `Object.prototype`'s.)
                    HeapObj::Object { .. }
                        if matches!(lookup_prop(&s.heap, *addr, "toString"), Found::Unknown)
                            && matches!(lookup_prop(&s.heap, *addr, "valueOf"), Found::Unknown) =>
                    {
                        match &s.heap[addr] {
                            HeapObj::Object { class: ObjClass::Arguments { .. }, .. } => "[object Arguments]".to_string(),
                            _ => "[object Object]".to_string(),
                        }
                    }
                    _ => {
                        on_stack.remove(addr);
                        return None; // closure / builtin
                    }
                };
                on_stack.remove(addr);
                out
            }
            Abs::Dyn(_) => return None,
        })
    }

    /// JS `ToNumber` for a statically-known value. `None` if dynamic or a
    /// value whose conversion this model does not fold (a function, an object
    /// with its own `toString`/`valueOf`).
    /// A call of the standard global function `g` (`String(v)`, `Number(v)`,
    /// `Boolean(v)`, `parseInt`, `parseFloat`, `isNaN`, `isFinite`, not
    /// constructed) when its result is static.
    fn fold_global_call(&self, s: &State, g: &str, args: &[Abs]) -> Option<Abs> {
        if !matches!(g, "String" | "Number" | "Boolean" | "parseInt" | "parseFloat" | "isNaN" | "isFinite") || !self.pristine(g) {
            return None;
        }
        match (g, args.first()) {
            ("String", None) => Some(Abs::Str(String::new())),
            // (A runtime string is itself.)
            ("String", Some(v @ Abs::Dyn(e))) if rexpr_typeof(e) == Some("string") => Some(v.clone()),
            ("String", Some(v)) => self.to_string_static(s, v).map(Abs::Str),
            ("Number", None) => Some(Abs::Num(JsNum::int(0))),
            ("Number", Some(v)) => self.to_number_static(s, v).map(Abs::Num),
            ("Boolean", None) => Some(Abs::Bool(false)),
            ("Boolean", Some(v)) => v.truthy().map(Abs::Bool),
            ("parseInt", _) => self.parse_int_static(s, args),
            ("parseFloat", v) => {
                self.to_string_static(s, v.unwrap_or(&Abs::Undef)).map(|t| Abs::Num(crate::jsnum::parse_float(&t)))
            }
            ("isNaN", v) => self.to_number_static(s, v.unwrap_or(&Abs::Undef)).map(|n| Abs::Bool(n.f().is_nan())),
            ("isFinite", v) => self.to_number_static(s, v.unwrap_or(&Abs::Undef)).map(|n| Abs::Bool(n.f().is_finite())),
            _ => None,
        }
    }

    /// `parseInt(string, radix)` when both conversions are static.
    fn parse_int_static(&self, s: &State, args: &[Abs]) -> Option<Abs> {
        let t = self.to_string_static(s, args.first().unwrap_or(&Abs::Undef))?;
        let r = self.to_number_static(s, args.get(1).unwrap_or(&Abs::Undef))?;
        crate::jsnum::parse_int(&t, r.to_int32()).map(Abs::Num)
    }

    fn to_number_static(&self, s: &State, v: &Abs) -> Option<JsNum> {
        match v {
            Abs::Ref(_) => Some(JsNum::parse(&self.to_string_static(s, v)?)),
            other => prim_to_number(other),
        }
    }

    /// `ToPrimitive` (default hint, as used by `+`): a heap array/object becomes
    /// its string form; a primitive is itself. `None` if dynamic / a function.
    fn to_primitive_static(&self, s: &State, v: &Abs) -> Option<Abs> {
        match v {
            Abs::Ref(_) => Some(Abs::Str(self.to_string_static(s, v)?)),
            Abs::Dyn(_) => None,
            prim => Some(prim.clone()),
        }
    }

    /// Fold a binary operator that requires JS coercion over *static* operands
    /// (the cases `eval_bin` leaves alone): `+` with `ToPrimitive`/string-concat,
    /// numeric `-`/`*`, and relational comparisons. Returns `None` when an
    /// operand is dynamic or the numeric result isn't representable (so the
    /// caller residualizes). This is the core of JSFuck decoding.
    fn try_fold_bin_coerced(&self, s: &State, op: Bop, a: &Abs, b: &Abs) -> Option<Abs> {
        use Bop::*;
        if a.is_dynamic() || b.is_dynamic() {
            return None;
        }
        match op {
            Add => {
                let pa = self.to_primitive_static(s, a)?;
                let pb = self.to_primitive_static(s, b)?;
                // If either primitive is a string, `+` is string concatenation;
                // otherwise it is numeric addition.
                if matches!(pa, Abs::Str(_)) || matches!(pb, Abs::Str(_)) {
                    let sa = self.to_string_static(s, &pa)?;
                    let sb = self.to_string_static(s, &pb)?;
                    Some(Abs::Str(format!("{sa}{sb}")))
                } else {
                    Some(Abs::Num(JsNum(
                        self.to_number_static(s, &pa)?.f() + self.to_number_static(s, &pb)?.f(),
                    )))
                }
            }
            Sub => Some(Abs::Num(JsNum(
                self.to_number_static(s, a)?.f() - self.to_number_static(s, b)?.f(),
            ))),
            Mul => Some(Abs::Num(JsNum(
                self.to_number_static(s, a)?.f() * self.to_number_static(s, b)?.f(),
            ))),
            Lt | Le | Gt | Ge => {
                let pa = self.to_primitive_static(s, a)?;
                let pb = self.to_primitive_static(s, b)?;
                if let (Abs::Str(sa), Abs::Str(sb)) = (&pa, &pb) {
                    Some(Abs::Bool(str_rel(op, sa, sb)))
                } else {
                    let (na, nb) = (self.to_number_static(s, &pa)?, self.to_number_static(s, &pb)?);
                    match num_bin(op, na, nb) {
                        NumRes::Bool(b) => Some(Abs::Bool(b)),
                        NumRes::Num(_) => unreachable!("relational operators yield booleans"),
                    }
                }
            }
            // Bitwise/shift already coerce via `to_int32` in `eval_bin`; strict
            // equality is decided there too.
            _ => None,
        }
    }

    /// Can `get_index` serve this `(container, index)` from the abstract heap
    /// without escaping? Used to decide when to escape before residualizing. An
    /// object used as an index coerces to a string key at runtime, so it always
    /// forces escape. A negative array index is a named property (not an
    /// element), which the element-list model can't serve.
    fn index_is_static(&self, s: &State, a: &Abs, i: &Abs) -> bool {
        if matches!(i, Abs::Ref(_)) {
            return false;
        }
        match a {
            Abs::Ref(addr) => match (&s.heap[addr], i) {
                (HeapObj::Array(_), Abs::Num(n)) => n.as_index().is_some(),
                // Any number reads a typed array statically (an element, or
                // `undefined`), while its buffer is modeled.
                (HeapObj::Builtin { kind, .. }, Abs::Num(_)) if kind == "TypedArray" => ta_view(&s.heap, *addr).is_some(),
                (o @ HeapObj::Object { .. }, Abs::Str(k)) => matches!(lookup_prop(&s.heap, *addr, k), Found::Data(_) | Found::Missing) && o.own(k).map_or(true, |p| matches!(p.val, PVal::Data(_))),
                _ => false,
            },
            _ => true, // primitive/dynamic bases residualize purely
        }
    }

    // -- Built-in modeling -------------------------------------------------
    //
    // A small registry of standard library values the evaluator understands
    // semantically. When such a value is constructed or called with *static*
    // inputs, the evaluator computes the result directly (folding it to a
    // constant) instead of residualizing an opaque call. This is what lets,
    // e.g., `new TextDecoder().decode(staticBytes)` collapse to a string
    // literal. Adding a built-in is local: extend the match arms below.

    /// If `callee` names a modeled built-in constructor (whether a free global
    /// like `Uint8Array` or a user function shadowing one like a hand-rolled
    /// `TextDecoder`), return its canonical name.
    fn builtin_ctor_name(&self, callee: &Abs, s: &State) -> Option<&'static str> {
        let raw = match callee {
            Abs::Dyn(RExpr::Global(name)) if self.pristine(name) => name.as_str(),
            Abs::Ref(addr) => match &s.heap[addr] {
                HeapObj::Closure { fid, .. } => self.names.get(*fid)?.as_str(),
                _ => return None,
            },
            _ => return None,
        };
        match raw {
            "TextDecoder" => Some("TextDecoder"),
            // (Only the standard ones: a user function of that name is not.)
            t if matches!(callee, Abs::Dyn(_)) && TYPED_ARRAYS.contains(&t) => TYPED_ARRAYS.iter().copied().find(|x| *x == t),
            "ArrayBuffer" if matches!(callee, Abs::Dyn(_)) => Some("ArrayBuffer"),
            "Array" if matches!(callee, Abs::Dyn(_)) => Some("Array"),
            "Map" if matches!(callee, Abs::Dyn(_)) => Some("Map"),
            "RegExp" if matches!(callee, Abs::Dyn(_)) => Some("RegExp"),
            "Set" if matches!(callee, Abs::Dyn(_)) => Some("Set"),
            "WeakMap" if matches!(callee, Abs::Dyn(_)) => Some("WeakMap"),
            "WeakSet" if matches!(callee, Abs::Dyn(_)) => Some("WeakSet"),
            "Object" if matches!(callee, Abs::Dyn(_)) => Some("Object"),
            "String" if matches!(callee, Abs::Dyn(_)) => Some("String"),
            _ => None,
        }
    }

    /// Construct a modeled built-in (`new Name(args)`). Returns `None` (so the
    /// caller residualizes) when the inputs are not static enough to fold.
    fn try_builtin_new(&self, name: &str, args: &[Abs], s: &mut State) -> Option<Abs> {
        match name {
            // `new Object()` (or of `undefined`/`null`): a fresh ordinary object.
            "Object" => match args.first() {
                None | Some(Abs::Undef | Abs::Null) => Some(Abs::Ref(s.alloc(HeapObj::object(vec![])))),
                _ => None,
            },
            // `new String(v)` of a static primitive: a String object (a
            // runtime value once anything but its identity is used).
            "String" => {
                let text = match args.first() {
                    None => String::new(),
                    Some(v @ (Abs::Str(_) | Abs::Num(_) | Abs::Bool(_) | Abs::Undef | Abs::Null)) => self.to_string_static(s, v)?,
                    _ => return None,
                };
                Some(Abs::Ref(s.alloc(HeapObj::Builtin { kind: "StringObject".into(), data: vec![Abs::Str(text)].into() })))
            }
            "TextDecoder" => {
                let addr = s.alloc(HeapObj::Builtin { kind: "TextDecoder".into(), data: vec![].into() });
                Some(Abs::Ref(addr))
            }
            // `new Uint8Array(arr | length)` -> a static byte array (modeled as a
            // plain array of numbers so element/length reads work as usual).
            t if TYPED_ARRAYS.contains(&t) => self.try_typed_array_new(t, args, s),
            // `new Array(n)`: n holes; `new Array(a, b)` / `new Array("x")`:
            // those elements. (A runtime single argument may be either.)
            "Array" => {
                let obj = match args {
                    [Abs::Num(n)] => ArrayObj::holes(n.as_index().filter(|l| *l <= 1 << 24)?),
                    [Abs::Dyn(_)] => return None,
                    xs => ArrayObj::from(xs.to_vec()),
                };
                Some(Abs::Ref(s.alloc(HeapObj::Array(obj))))
            }
            // `new ArrayBuffer(n)`: n zero bytes, typed by its first view.
            "ArrayBuffer" => {
                let n = match args.first() {
                    None | Some(Abs::Undef) => 0,
                    Some(Abs::Num(n)) => n.as_index().filter(|l| *l <= 1 << 24)?,
                    _ => return None,
                };
                let mut data = vec![Abs::Str(String::new())];
                data.extend(std::iter::repeat_n(Abs::Num(JsNum::int(0)), n));
                Some(Abs::Ref(s.alloc(HeapObj::Builtin { kind: "ArrayBuffer".into(), data: data.into() })))
            }
            // `new RegExp(pattern, flags)` with static strings (or a RegExp).
            "RegExp" => {
                let (src, mut flags) = match args.first() {
                    Some(Abs::Ref(r)) => match &s.heap[r] {
                        HeapObj::Builtin { kind, data } if kind == "RegExp" => (data[0].clone(), data[1].clone()),
                        _ => return None,
                    },
                    None | Some(Abs::Undef) => (Abs::Str(String::new()), Abs::Str(String::new())),
                    Some(v @ Abs::Str(_)) => (v.clone(), Abs::Str(String::new())),
                    _ => return None,
                };
                match args.get(1) {
                    None | Some(Abs::Undef) => {}
                    Some(f @ Abs::Str(_)) => flags = f.clone(),
                    _ => return None,
                }
                let (Abs::Str(sv), Abs::Str(fv)) = (&src, &flags) else { return None };
                crate::jsregex::Re::new(sv, fv)?; // an invalid pattern throws at runtime
                let addr = s.alloc(HeapObj::Builtin { kind: "RegExp".into(), data: vec![src, flags, Abs::Num(JsNum::int(0))].into() });
                Some(Abs::Ref(addr))
            }
            // `new Map(entries)` / `new Set(values)` from nothing or a static
            // array (of static `[key, value]` arrays for a Map).
            "Map" | "Set" | "WeakMap" | "WeakSet" => {
                let weak = name.starts_with("Weak");
                let name = collection_base(name);
                let items: Vec<Abs> = match args.first() {
                    None | Some(Abs::Undef) | Some(Abs::Null) => vec![],
                    Some(Abs::Ref(a)) => match &s.heap[a] {
                        HeapObj::Array(xs) => xs.elems.clone(),
                        _ => return None,
                    },
                    _ => return None,
                };
                let mut data: Vec<Abs> = Vec::new();
                for it in items {
                    let (k, v) = if name == "Map" {
                        let Abs::Ref(e) = &it else { return None };
                        let HeapObj::Array(kv) = &s.heap[e] else { return None };
                        (kv.first().cloned().unwrap_or(Abs::Undef), kv.get(1).cloned().unwrap_or(Abs::Undef))
                    } else {
                        (it, Abs::Undef)
                    };
                    if weak && !matches!(k, Abs::Ref(_)) {
                        return None; // a TypeError at runtime
                    }
                    let k = collection_key(k);
                    match collection_find(name, &data, &k)? {
                        Some(i) => {
                            if name == "Map" {
                                data[i + 1] = v;
                            }
                        }
                        None => {
                            data.push(k);
                            if name == "Map" {
                                data.push(v);
                            }
                            data.push(Abs::Bool(true));
                        }
                    }
                }
                let kind = if weak { format!("Weak{name}") } else { name.to_string() };
                let addr = s.alloc(HeapObj::Builtin { kind, data: data.into() });
                Some(Abs::Ref(addr))
            }
            _ => None,
        }
    }

    /// A new typed array of `ctor` over a fresh buffer of `elems` (already
    /// converted).
    fn new_typed_array(&self, s: &mut State, ctor: &str, elems: Vec<Abs>) -> Abs {
        let n = elems.len();
        let mut data = vec![Abs::Str(ctor.to_string())];
        data.extend(elems);
        let buf = s.alloc(HeapObj::Builtin { kind: "ArrayBuffer".into(), data: data.into() });
        let view = s.alloc(HeapObj::Builtin {
            kind: "TypedArray".into(),
            data: vec![Abs::Str(ctor.to_string()), Abs::Ref(buf), Abs::Num(JsNum::int(0)), Abs::Num(JsNum::int(n as i64))].into(),
        });
        Abs::Ref(view)
    }

    /// `new <ctor>(args)` for a typed array, when the arguments are static: a
    /// length, an array or typed array of static numbers, or a modeled buffer
    /// (with an aligned offset and a length) whose elements are this type's.
    fn try_typed_array_new(&self, ctor: &str, args: &[Abs], s: &mut State) -> Option<Abs> {
        const MAX_ELEMS: usize = 1 << 24;
        match args.first() {
            None | Some(Abs::Undef) => Some(self.new_typed_array(s, ctor, vec![])),
            Some(Abs::Num(n)) => {
                let len = n.as_index().filter(|l| *l <= MAX_ELEMS)?;
                Some(self.new_typed_array(s, ctor, vec![Abs::Num(JsNum::int(0)); len]))
            }
            Some(Abs::Ref(a)) => {
                let a = *a;
                let src: Vec<Abs> = match &s.heap[&a] {
                    HeapObj::Array(xs) => xs.elems.clone(),
                    HeapObj::Builtin { kind, .. } if kind == "TypedArray" => {
                        let (_, buf, off, len) = ta_view(&s.heap, a)?;
                        let HeapObj::Builtin { data, .. } = &s.heap[&buf] else { return None };
                        data.slice(1 + off..1 + off + len)
                    }
                    HeapObj::Builtin { kind, data } if kind == "ArrayBuffer" => {
                        // A view of an existing buffer.
                        let bpe = ta_bpe(ctor);
                        let Abs::Str(ek) = &data[0] else { return None };
                        let (ek, bytes) = (ek.clone(), data.len() - 1);
                        let elems_total = if ek.is_empty() {
                            // A raw buffer takes this view's element type.
                            if bytes % bpe != 0 {
                                return None;
                            }
                            let n = bytes / bpe;
                            let mut nd = vec![Abs::Str(ctor.to_string())];
                            nd.extend(std::iter::repeat_n(Abs::Num(JsNum::int(0)), n));
                            *s.heap.get_mut(&a).unwrap() = HeapObj::Builtin { kind: "ArrayBuffer".into(), data: nd.into() };
                            n
                        } else if ek == ctor {
                            bytes
                        } else {
                            return None;
                        };
                        let off_bytes = match args.get(1) {
                            None | Some(Abs::Undef) => 0,
                            Some(Abs::Num(o)) => o.as_index()?,
                            _ => return None,
                        };
                        if off_bytes % bpe != 0 || off_bytes / bpe > elems_total {
                            return None;
                        }
                        let off = off_bytes / bpe;
                        let len = match args.get(2) {
                            None | Some(Abs::Undef) => elems_total - off,
                            Some(Abs::Num(l)) => l.as_index().filter(|l| off + l <= elems_total)?,
                            _ => return None,
                        };
                        let view = s.alloc(HeapObj::Builtin {
                            kind: "TypedArray".into(),
                            data: vec![Abs::Str(ctor.to_string()), Abs::Ref(a), Abs::Num(JsNum::int(off as i64)), Abs::Num(JsNum::int(len as i64))].into(),
                        });
                        return Some(Abs::Ref(view));
                    }
                    _ => return None,
                };
                if src.len() > MAX_ELEMS {
                    return None;
                }
                let mut elems = Vec::with_capacity(src.len());
                for e in &src {
                    elems.push(Abs::Num(ta_convert(ctor, prim_to_number(e)?)));
                }
                Some(self.new_typed_array(s, ctor, elems))
            }
            _ => None,
        }
    }

    /// A typed array method run natively on the view `recv`, when its
    /// arguments are static enough: `subarray` (a view of the same buffer),
    /// `slice` (a copy), `fill`, `set` (from a static array or typed array),
    /// `reverse`, and `sort` without a comparator (numeric, NaN last).
    fn try_typed_array_method(&self, s: &mut State, m: &str, recv: usize, args: &[Abs], pc: usize, out: &mut Vec<Op>) -> Option<Abs> {
        let (ctor, buf, off, len) = ta_view(&s.heap, recv)?;
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Abs::Undef);
        // `ToIntegerOrInfinity` relative to the length.
        let relative = |v: &Abs, dflt: usize| -> Option<usize> {
            if *v == Abs::Undef {
                return Some(dflt);
            }
            let n = to_integer_or_inf(prim_to_number(v)?.f());
            let l = len as f64;
            Some(if n < 0.0 { (l + n).max(0.0) } else { n.min(l) } as usize)
        };
        let elems = |s: &State| -> Vec<Abs> {
            let HeapObj::Builtin { data, .. } = &s.heap[&buf] else { unreachable!("a modeled view's buffer") };
            data.slice(1 + off..1 + off + len)
        };
        let write = |s: &mut State, k: usize, v: Abs| {
            if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&buf) {
                data.set(1 + off + k, v);
            }
        };
        match m {
            "subarray" => {
                let b = relative(&arg(0), 0)?;
                let e = relative(&arg(1), len)?;
                let n = e.saturating_sub(b);
                let view = s.alloc(HeapObj::Builtin {
                    kind: "TypedArray".into(),
                    data: vec![Abs::Str(ctor.clone()), Abs::Ref(buf), Abs::Num(JsNum::int((off + b) as i64)), Abs::Num(JsNum::int(n as i64))].into(),
                });
                self.creation_pc.borrow_mut().insert(view, pc);
                Some(Abs::Ref(view))
            }
            "slice" => {
                let b = relative(&arg(0), 0)?;
                let e = relative(&arg(1), len)?;
                let xs = elems(s);
                let part = if e > b { xs[b..e].to_vec() } else { vec![] };
                Some(self.new_typed_array(s, &ctor, part))
            }
            "fill" => {
                let v = match arg(0) {
                    Abs::Dyn(e) => {
                        let ce = ta_convert_expr(&ctor, e)?;
                        let t = self.aux_var(45, pc, 0);
                        self.emit_temp(s, t, ce, pc, out);
                        Abs::Dyn(RExpr::Var(t))
                    }
                    Abs::Ref(_) => return None,
                    other => Abs::Num(ta_convert(&ctor, prim_to_number(&other)?)),
                };
                let b = relative(&arg(1), 0)?;
                let e = relative(&arg(2), len)?;
                for k in b..e.max(b) {
                    write(s, k, v.clone());
                }
                Some(Abs::Ref(recv))
            }
            "set" => {
                let at: f64 = match arg(1) {
                    Abs::Undef => 0.0,
                    v => to_integer_or_inf(prim_to_number(&v)?.f()),
                };
                let Abs::Ref(src) = arg(0) else { return None };
                let items: Vec<Abs> = match &s.heap[&src] {
                    HeapObj::Array(xs) => xs.elems.clone(),
                    HeapObj::Builtin { kind, .. } if kind == "TypedArray" => {
                        let (_, sb, so, sl) = ta_view(&s.heap, src)?;
                        let HeapObj::Builtin { data, .. } = &s.heap[&sb] else { return None };
                        data.slice(1 + so..1 + so + sl)
                    }
                    _ => return None,
                };
                // (Out of range is a RangeError: left to the runtime.)
                if at < 0.0 || at + items.len() as f64 > len as f64 {
                    return None;
                }
                let mut converted = Vec::with_capacity(items.len());
                for it in &items {
                    converted.push(match it {
                        Abs::Num(n) => Abs::Num(ta_convert(&ctor, *n)),
                        Abs::Dyn(_) | Abs::Ref(_) => return None,
                        other => Abs::Num(ta_convert(&ctor, prim_to_number(other)?)),
                    });
                }
                // (A source sharing the buffer is read before any write.)
                for (k, v) in converted.into_iter().enumerate() {
                    write(s, at as usize + k, v);
                }
                Some(Abs::Undef)
            }
            "reverse" => {
                let mut xs = elems(s);
                xs.reverse();
                for (k, v) in xs.into_iter().enumerate() {
                    write(s, k, v);
                }
                Some(Abs::Ref(recv))
            }
            "sort" if arg(0) == Abs::Undef => {
                let mut xs: Vec<JsNum> = Vec::with_capacity(len);
                for e in elems(s) {
                    let Abs::Num(n) = e else { return None };
                    xs.push(n);
                }
                // Numeric order, -0 before +0, NaN last.
                xs.sort_by(|a, b| {
                    let (x, y) = (a.f(), b.f());
                    match (x.is_nan(), y.is_nan()) {
                        (true, true) => std::cmp::Ordering::Equal,
                        (true, false) => std::cmp::Ordering::Greater,
                        (false, true) => std::cmp::Ordering::Less,
                        _ => x.partial_cmp(&y).unwrap().then_with(|| y.is_sign_negative().cmp(&x.is_sign_negative())),
                    }
                });
                for (k, v) in xs.into_iter().enumerate() {
                    write(s, k, Abs::Num(v));
                }
                Some(Abs::Ref(recv))
            }
            _ => None,
        }
    }

    /// Read element `i` of the typed array view `addr` (`undefined` out of
    /// range or for a non-index number), `None` if its buffer is not modeled.
    fn ta_get(&self, heap: &Heap, addr: usize, i: JsNum) -> Option<Abs> {
        let (_, buf, off, len) = ta_view(heap, addr)?;
        let HeapObj::Builtin { data, .. } = &heap[&buf] else { return None };
        Some(match i.as_index().filter(|k| *k < len && JsNum::int(*k as i64) == i) {
            Some(k) => data[1 + off + k].clone(),
            None => Abs::Undef,
        })
    }

    /// Evaluate a modeled bound method (e.g. `TextDecoder.decode`). Returns
    /// `None` when arguments are not static.
    fn try_builtin_method(&self, kind: &str, _data: &[Abs], args: &[Abs], s: &State) -> Option<Abs> {
        match kind {
            "TextDecoder.decode" => {
                let bytes = self.static_bytes(args.first(), s)?;
                Some(Abs::Str(String::from_utf8_lossy(&bytes).into_owned()))
            }
            _ => None,
        }
    }

    /// Evaluate a modeled static method on a global (e.g. `String.fromCharCode`,
    /// `Math.floor`). Returns the folded value, or `None` to residualize (dynamic
    /// or non-numeric args, or a method this model doesn't cover — which then
    /// passes through to Node unchanged). Adding a static-method built-in is local:
    /// add an arm here.
    ///
    /// Math: only methods whose result the spec pins down exactly are folded
    /// (rounding, `abs`, `sign`, `sqrt`, which IEEE rounds correctly,
    /// `fround`, `max`/`min`, `imul`, `clz32`, and exact `pow`). The
    /// transcendental ones (`sin`, `exp`, `log`, ...) are implementation-
    /// approximated, so a value folded here could differ in the last bit from
    /// the engine that runs the residual; they stay runtime calls, as does the
    /// non-deterministic `random`.
    fn try_builtin_static(&self, obj: &str, method: &str, args: &[Abs]) -> Option<Abs> {
        // Every argument as a static number (`ToNumber` on static primitives),
        // missing ones as `undefined` up to `arity`.
        let nums = |arity: usize| -> Option<Vec<f64>> {
            let mut v = Vec::new();
            for i in 0..args.len().max(arity) {
                v.push(prim_to_number(args.get(i).unwrap_or(&Abs::Undef))?.f());
            }
            Some(v)
        };
        let num = |f: f64| Some(Abs::Num(JsNum(f)));
        match (obj, method) {
            ("String", "fromCharCode") => {
                let mut st = String::new();
                for a in args {
                    let u = prim_to_number(a)?.to_uint32() & 0xffff;
                    st.push(char::from_u32(u)?); // a lone surrogate: residualize
                }
                Some(Abs::Str(st))
            }
            ("Math", "floor") => num(nums(1)?[0].floor()),
            ("Math", "ceil") => num(nums(1)?[0].ceil()),
            ("Math", "trunc") => num(nums(1)?[0].trunc()),
            ("Math", "round") => num(js_round(nums(1)?[0])),
            ("Math", "abs") => num(nums(1)?[0].abs()),
            ("Math", "sqrt") => num(nums(1)?[0].sqrt()),
            ("Math", "fround") => num(nums(1)?[0] as f32 as f64),
            ("Math", "sign") => {
                let x = nums(1)?[0];
                num(if x.is_nan() || x == 0.0 { x } else { x.signum() })
            }
            ("Math", "max") | ("Math", "min") => {
                let xs = nums(0)?;
                let max = method == "max";
                let mut r = if max { f64::NEG_INFINITY } else { f64::INFINITY };
                for x in xs {
                    if x.is_nan() {
                        return num(f64::NAN);
                    }
                    // `+0` is larger than `-0` for these two.
                    let better = if max {
                        x > r || (x == 0.0 && r == 0.0 && r.is_sign_negative())
                    } else {
                        x < r || (x == 0.0 && r == 0.0 && x.is_sign_negative())
                    };
                    if better {
                        r = x;
                    }
                }
                num(r)
            }
            ("Math", "imul") => {
                let v = nums(2)?;
                num(JsNum(v[0]).to_int32().wrapping_mul(JsNum(v[1]).to_int32()) as f64)
            }
            ("Math", "clz32") => num(JsNum(nums(1)?[0]).to_uint32().leading_zeros() as f64),
            ("Math", "pow") => {
                let v = nums(2)?;
                Some(Abs::Num(js_pow(JsNum(v[0]), JsNum(v[1]))?))
            }
            _ => None,
        }
    }

    /// Fold a deterministic `String.prototype` method called on a static
    /// string with static arguments. Strings are handled as JS sees them, as
    /// UTF-16 code units: indices, lengths and searches are in units. A result
    /// that would hold a lone surrogate (which a Rust `String` cannot) is left
    /// to the runtime, as are locale- or Unicode-version-dependent methods
    /// (case mapping outside ASCII, `localeCompare`, `normalize`). Returns
    /// `None` to residualize. `split` (which allocates) is `try_string_split`.
    fn try_string_method(&self, recv: &str, method: &str, args: &[Abs], s: &State) -> Option<Abs> {
        let u: Vec<u16> = recv.encode_utf16().collect();
        let n = u.len() as f64;
        // `ToIntegerOrInfinity` of argument `i`, or `default` when absent.
        let int_arg = |i: usize, default: f64| -> Option<f64> {
            match args.get(i) {
                None | Some(Abs::Undef) => Some(default),
                Some(a) => Some(to_integer_or_inf(self.to_number_static(s, a)?.f())),
            }
        };
        let str_arg = |i: usize| -> Option<Vec<u16>> {
            Some(self.to_string_static(s, args.get(i).unwrap_or(&Abs::Undef))?.encode_utf16().collect())
        };
        let clamp = |x: f64| -> usize { x.max(0.0).min(n) as usize };
        let rel = |x: f64| -> usize { if x < 0.0 { clamp(n + x) } else { clamp(x) } };
        let text = |units: &[u16]| -> Option<Abs> { String::from_utf16(units).ok().map(Abs::Str) };
        let find = |needle: &[u16], from: usize| -> Option<usize> {
            (from..=u.len().checked_sub(needle.len())?).find(|&k| &u[k..k + needle.len()] == needle)
        };
        Some(match method {
            "charAt" => {
                let p = int_arg(0, 0.0)?;
                if p >= 0.0 && p < n { return text(&u[p as usize..p as usize + 1]) }
                Abs::Str(String::new())
            }
            "at" => {
                let mut p = int_arg(0, 0.0)?;
                if p < 0.0 {
                    p += n;
                }
                if p >= 0.0 && p < n { return text(&u[p as usize..p as usize + 1]) }
                Abs::Undef
            }
            "charCodeAt" => {
                let p = int_arg(0, 0.0)?;
                Abs::Num(JsNum(if p >= 0.0 && p < n { u[p as usize] as f64 } else { f64::NAN }))
            }
            "codePointAt" => {
                let p = int_arg(0, 0.0)?;
                if !(p >= 0.0 && p < n) {
                    return Some(Abs::Undef);
                }
                let i = p as usize;
                let c = match char::decode_utf16(u[i..].iter().copied()).next()? {
                    Ok(c) => c as u32,
                    Err(e) => e.unpaired_surrogate() as u32,
                };
                Abs::Num(JsNum(c as f64))
            }
            "slice" => {
                let (from, to) = (rel(int_arg(0, 0.0)?), rel(int_arg(1, n)?));
                return text(if to > from { &u[from..to] } else { &[] });
            }
            "substring" => {
                let (a, b) = (clamp(int_arg(0, 0.0)?), clamp(int_arg(1, n)?));
                return text(&u[a.min(b)..a.max(b)]);
            }
            "substr" => {
                let start = rel(int_arg(0, 0.0)?);
                let len = int_arg(1, f64::INFINITY)?.max(0.0).min(n - start as f64) as usize;
                return text(&u[start..start + len]);
            }
            "toUpperCase" | "toLowerCase" if recv.is_ascii() => Abs::Str(if method == "toUpperCase" {
                recv.to_ascii_uppercase()
            } else {
                recv.to_ascii_lowercase()
            }),
            "trim" => Abs::Str(recv.trim_matches(crate::jsnum::is_js_whitespace).to_string()),
            "trimStart" => Abs::Str(recv.trim_start_matches(crate::jsnum::is_js_whitespace).to_string()),
            "trimEnd" => Abs::Str(recv.trim_end_matches(crate::jsnum::is_js_whitespace).to_string()),
            "indexOf" => {
                let needle = str_arg(0)?;
                let from = clamp(int_arg(1, 0.0)?);
                Abs::Num(JsNum(find(&needle, from).map_or(-1.0, |k| k as f64)))
            }
            "lastIndexOf" => {
                let needle = str_arg(0)?;
                let pos = match args.get(1) {
                    None => f64::INFINITY,
                    Some(a) => {
                        let x = self.to_number_static(s, a)?.f();
                        if x.is_nan() { f64::INFINITY } else { to_integer_or_inf(x) }
                    }
                };
                let start = clamp(pos);
                let last = u.len().checked_sub(needle.len());
                let k = last.and_then(|last| (0..=start.min(last)).rev().find(|&k| u[k..k + needle.len()] == needle[..]));
                Abs::Num(JsNum(k.map_or(-1.0, |k| k as f64)))
            }
            "includes" => {
                let needle = str_arg(0)?;
                Abs::Bool(find(&needle, clamp(int_arg(1, 0.0)?)).is_some())
            }
            "startsWith" => {
                let needle = str_arg(0)?;
                let p = clamp(int_arg(1, 0.0)?);
                Abs::Bool(u[p..].starts_with(&needle))
            }
            "endsWith" => {
                let needle = str_arg(0)?;
                let e = clamp(int_arg(1, n)?);
                Abs::Bool(u[..e].ends_with(&needle))
            }
            "repeat" => {
                let c = int_arg(0, 0.0)?;
                // A negative or infinite count throws a RangeError at runtime;
                // a huge result is not worth materializing at specialization.
                if c < 0.0 || c.is_infinite() || c * n > (1 << 20) as f64 {
                    return None;
                }
                Abs::Str(recv.repeat(c as usize))
            }
            "padStart" | "padEnd" => {
                let max = int_arg(0, 0.0)?;
                let fill = match args.get(1) {
                    None | Some(Abs::Undef) => vec![b' ' as u16],
                    Some(_) => str_arg(1)?,
                };
                if max <= n || fill.is_empty() {
                    return Some(Abs::Str(recv.to_string()));
                }
                if max > (1 << 20) as f64 {
                    return None;
                }
                let pad: Vec<u16> = fill.iter().copied().cycle().take(max as usize - u.len()).collect();
                let all: Vec<u16> = if method == "padStart" {
                    pad.iter().chain(u.iter()).copied().collect()
                } else {
                    u.iter().chain(pad.iter()).copied().collect()
                };
                return text(&all);
            }
            "concat" => {
                let mut out = recv.to_string();
                for a in args {
                    out.push_str(&self.to_string_static(s, a)?);
                }
                Abs::Str(out)
            }
            // A string pattern and a replacement without `$` substitutions
            // (and not a function): plain substring replacement.
            "replace" | "replaceAll" => {
                let pat = match args.first()? {
                    Abs::Ref(_) | Abs::Dyn(_) => return None,
                    a => self.to_string_static(s, a)?,
                };
                let rep = match args.get(1)? {
                    Abs::Ref(_) | Abs::Dyn(_) => return None,
                    a => self.to_string_static(s, a)?,
                };
                if rep.contains('$') {
                    return None;
                }
                Abs::Str(if method == "replace" { recv.replacen(&pat, &rep, 1) } else if pat.is_empty() {
                    // `"ab".replaceAll("", "-")` is "-a-b-" (between units).
                    let mut out = rep.clone();
                    for c in recv.chars() {
                        if c.len_utf16() != 1 {
                            return None;
                        }
                        out.push(c);
                        out.push_str(&rep);
                    }
                    out
                } else {
                    recv.replace(&pat, &rep)
                })
            }
            "toString" | "valueOf" => Abs::Str(recv.to_string()),
            _ => return None,
        })
    }

    /// Fold `"...".split(sep, limit?)` on a static string into a freshly
    /// allocated static array of substrings. `None` for a non-string
    /// separator (a regex, an object with `Symbol.split`) or dynamic arguments.
    /// Matches JS: `""` splits into UTF-16 units; an absent separator yields a
    /// one-element array of the whole string.
    fn try_string_split(&self, recv: &str, args: &[Abs], s: &mut State) -> Option<Abs> {
        let limit = match args.get(1) {
            None | Some(Abs::Undef) => u32::MAX,
            Some(a) => prim_to_number(a)?.to_uint32(),
        } as usize;
        let parts: Vec<String> = match args.first() {
            None | Some(Abs::Undef) => vec![recv.to_string()],
            Some(Abs::Ref(_)) | Some(Abs::Dyn(_)) => return None,
            Some(a) => {
                let sep = self.to_string_static(s, a)?;
                if sep.is_empty() {
                    let mut out = Vec::new();
                    for c in recv.chars() {
                        if c.len_utf16() != 1 {
                            return None; // would split a surrogate pair
                        }
                        out.push(c.to_string());
                    }
                    out
                } else {
                    recv.split(&sep).map(|p| p.to_string()).collect()
                }
            }
        };
        let elems: Vec<Abs> = parts.into_iter().take(limit).map(Abs::Str).collect();
        let addr = s.alloc(HeapObj::Array(ArrayObj::from(elems)));
        Some(Abs::Ref(addr))
    }

    /// A static byte vector from a numeric array (or a string's bytes); `None`
    /// when the value is dynamic or not byte-like.
    fn static_bytes(&self, arg: Option<&Abs>, s: &State) -> Option<Vec<u8>> {
        match arg {
            // A Uint8Array's bytes.
            Some(Abs::Ref(addr)) if is_typed_view(&s.heap, *addr) => {
                let (ctor, buf, off, len) = ta_view(&s.heap, *addr)?;
                if ctor != "Uint8Array" {
                    return None;
                }
                let HeapObj::Builtin { data, .. } = &s.heap[&buf] else { return None };
                data.slice(1 + off..1 + off + len).iter().map(|e| match e {
                    Abs::Num(n) => n.as_index().and_then(|b| u8::try_from(b).ok()),
                    _ => None,
                }).collect()
            }
            Some(Abs::Ref(addr)) => match &s.heap[addr] {
                HeapObj::Array(elems) => {
                    let mut out = Vec::with_capacity(elems.len());
                    for e in elems.iter() {
                        match e {
                            Abs::Num(n) => out.push((n.to_uint32() & 0xff) as u8),
                            _ => return None,
                        }
                    }
                    Some(out)
                }
                _ => None,
            },
            Some(Abs::Str(st)) => Some(st.clone().into_bytes()),
            _ => None,
        }
    }

    /// A runtime function value whose code is known (`facts::KnownFn`) as a
    /// closure of that code and those captures that is the value
    /// (`HeapObj::Closure::ident`), so calling it runs the code here; any
    /// other value as it is.
    fn known_callee(&self, s: &mut State, callee: Abs) -> Abs {
        if self.facts_off {
            return callee;
        }
        let Abs::Dyn(RExpr::Var(v)) = &callee else { return callee };
        let Some(kf) = s.facts.get(v).and_then(|i| i.callee.clone()) else { return callee };
        let v = *v;
        let mut captured = Vec::with_capacity(kf.caps.len());
        for c in &kf.caps {
            captured.push(self.taken_abs(s, Taken { cell: c.cell, value: c.value.clone() }));
        }
        Abs::Ref(s.alloc(HeapObj::Closure {
            fid: kf.fid,
            captured,
            props: Vec::new(),
            proto: INTRINSIC_PROTO,
            known: false,
            once: true,
            ident: Some(v),
        }))
    }

    fn do_call(
        &self,
        s: &mut State,
        nargs: usize,
        pc: usize,
        out: &mut Vec<Op>,
        this: Abs,
        ret: RetMode,
        new_target: Abs,
    ) -> Step<Js> {
        let base = s.top().ostack.len() - nargs;
        let args: Vec<Abs> = s.top_mut().ostack.split_off(base);
        let callee = s.top_mut().ostack.pop().unwrap();

        // A Prepack intrinsic the environment defines.
        if let Some(name) = self.env_intrinsic(&callee) {
            return self.call_intrinsic(s, name, args, pc, out, ret);
        }
        // A call a host model makes (see `react`).
        if let Some(step) = self.react_call(s, &callee, &args, pc, out, ret) {
            return step;
        }
        // A runtime function whose code is known: that code runs.
        let callee = self.known_callee(s, callee);
        // `Object.freeze(o)` of a modeled object: the call runs at runtime;
        // its own data properties can never change after, whatever runtime
        // code does with it, so the path knows them (`Info::fixed`).
        let mut args = args;
        if let (Abs::Dyn(RExpr::Get(ob, m)), Some(Abs::Ref(addr))) = (&callee, args.first().cloned()) {
            if m == "freeze" && matches!(&**ob, RExpr::Global(g) if g == "Object") && self.pristine("Object") && !self.facts_off {
                if let Some(HeapObj::Object { .. }) = s.heap.get(&addr) {
                    let mut escaped = std::collections::HashSet::new();
                    let r = self.operand_rexpr(s, &Abs::Ref(addr), &mut escaped, out);
                    if let (RExpr::Var(v), Some(HeapObj::Object { props, .. })) = (&r, s.heap.get(&addr).cloned()) {
                        let mut fixed = Vec::new();
                        for p in &props {
                            if let PVal::Data(val) = &p.val {
                                let e = match val {
                                    Abs::Ref(c) if s.escaped.contains(c) => Some(RExpr::Var(Js::escape_var(*c))),
                                    Abs::Ref(_) => None,
                                    Abs::Dyn(e) => Some(e.clone()),
                                    prim => Some(prim.to_rexpr()),
                                };
                                if let Some(e) = e {
                                    fixed.push((p.key.clone(), e));
                                }
                            }
                        }
                        let info = Info { types: crate::facts::T_OBJ, truthy: Some(true), fixed: fixed.clone(), ..Info::top() };
                        s.facts.insert(*v, info);
                        self.pending_fixed.borrow_mut().insert(*v, fixed);
                    }
                    args[0] = Abs::Dyn(r);
                }
            }
        }
        // `Array.prototype.indexOf/lastIndexOf/includes.call(list, x, ...)`
        // (unmodified) on a runtime `list`: `x` is only compared by
        // identity with what `list` holds, never kept nor handed to code
        // `list` runs. A modeled object there is passed as a copy made for
        // the call (no runtime value holds it, so none is it) and stays
        // modeled.
        if let (Abs::Dyn(RExpr::Get(f, call)), Some(Abs::Dyn(_)), Some(Abs::Ref(x))) = (&callee, args.first(), args.get(1).cloned()) {
            let search = match &**f {
                RExpr::Get(p, m) if matches!(m.as_str(), "indexOf" | "lastIndexOf" | "includes") => {
                    matches!(&**p, RExpr::Get(g, pr) if pr == "prototype" && matches!(&**g, RExpr::Global(a) if a == "Array"))
                }
                _ => false,
            };
            if call == "call"
                && search
                && self.pristine("Array")
                && self.pristine("Function")
                && matches!(s.heap.get(&x), Some(HeapObj::Object { .. } | HeapObj::Array(_)))
            {
                let heap = s.heap.clone();
                let copy = self.materialize_value(&Abs::Ref(x), &heap, out);
                args[1] = Abs::Dyn(copy);
            }
        }
        // `Object.assign(t, ...sources)` (unmodified) of a modeled ordinary
        // object `t` with a runtime source, each runtime source one
        // `__makeSimple` declared (plain data properties, none of them
        // `__proto__`): at runtime. Each source is copied in turn by plain
        // writes `t` has no setter for, so after it the properties the
        // modeled sources after the last runtime one write are known of `t`
        // (until something may change them).
        if let (Abs::Dyn(RExpr::Get(f, m)), Some(Abs::Ref(t))) = (&callee, args.first().cloned()) {
            let plain_target = matches!(s.heap.get(&t), Some(HeapObj::Object { props, proto, class: ObjClass::Ordinary })
                if *proto == INTRINSIC_PROTO && props.iter().all(|p| matches!(p.val, PVal::Data(_)) && p.attrs & WRITABLE != 0 && p.key != "__proto__"));
            if m == "assign"
                && matches!(&**f, RExpr::Global(g) if g == "Object")
                && self.pristine("Object")
                && !self.facts_off
                && plain_target
                && args[1..].iter().any(|a| matches!(a, Abs::Dyn(_)))
                && args[1..].iter().all(|a| match a {
                    Abs::Dyn(RExpr::Var(v)) => self.simple_vars.borrow().contains(v),
                    Abs::Dyn(_) => false,
                    _ => true,
                })
            {
                let mut known: Vec<(String, Info)> = Vec::new();
                let mut ok = true;
                for src in &args[1..] {
                    match src {
                        Abs::Dyn(_) => known.clear(),
                        _ => match self.copyable_props(s, src) {
                            Some(list) => {
                                for (k, v) in list {
                                    if k == "__proto__" {
                                        ok = false;
                                    }
                                    known.retain(|(k2, _)| *k2 != k);
                                    if let Some(i) = self.info_abs(s, &v) {
                                        known.push((k, i));
                                    }
                                }
                            }
                            None => ok = false,
                        },
                    }
                }
                if ok {
                    let mut escaped = std::collections::HashSet::new();
                    let rargs: Vec<RExpr> = args.iter().map(|a| self.operand_rexpr(s, a, &mut escaped, out)).collect();
                    let target = rargs[0].clone();
                    let r = self.runtime_call(s, callee.to_rexpr(), rargs, pc, out);
                    let info = Info { types: crate::facts::T_OBJ, truthy: Some(true), props: known, ..Info::top() };
                    for e in [target, r.to_rexpr()] {
                        if let RExpr::Var(v) = e {
                            s.facts.insert(v, info.clone());
                            self.pending_info.borrow_mut().insert(v, info.clone());
                        }
                    }
                    s.top_mut().pc += 1;
                    self.finish_call(s, r, Abs::Undef, ret, pc, out);
                    return Step::Continue;
                }
            }
        }
        // `JSON.stringify(o)` (unmodified) of a modeled object holding
        // runtime values (which only the runtime prints): passed a copy of
        // what it prints (no property it skips, `null` for an array
        // element it prints as `null`); `o` itself stays modeled.
        if let (Abs::Dyn(RExpr::Get(f, m)), [Abs::Ref(root)]) = (&callee, args.as_slice()) {
            let root = *root;
            if m == "stringify"
                && matches!(&**f, RExpr::Global(g) if g == "JSON")
                && self.pristine("JSON")
                && self.pristine("Object")
                && self.pristine("Array")
                && self.json_stringify(s, &Abs::Ref(root), &mut String::new(), &mut vec![]).is_none()
            {
                let mut probe = s.clone();
                if let Some(copy @ Abs::Ref(_)) = self.json_copy(&mut probe, &Abs::Ref(root), &mut vec![]) {
                    let heap = probe.heap.clone();
                    let r = self.materialize_value(&copy, &heap, out);
                    args[0] = Abs::Dyn(r);
                }
            }
        }
        // `console.log(...)` (an unmodified console) of values that print
        // without running code (primitives): it only writes output, so
        // nothing of the program's state is touched.
        if let Abs::Dyn(RExpr::Get(ob, m)) = &callee {
            if matches!(&**ob, RExpr::Global(g) if g == "console")
                && matches!(m.as_str(), "log" | "info" | "warn" | "error" | "debug")
                && self.pristine("console")
                && !self.facts_off
            {
                let printable = |v: &Abs| match v {
                    Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef | Abs::Null => true,
                    Abs::Dyn(_) => self.info_abs(s, v).is_some_and(|i| i.types & (crate::facts::T_OBJ | crate::facts::T_FUNC) == 0),
                    Abs::Ref(_) => false,
                };
                if args.iter().all(printable) {
                    let rargs: Vec<RExpr> = args.iter().map(|a| a.to_rexpr()).collect();
                    out.push(Op::Effect(RExpr::Call(Box::new(callee.to_rexpr()), rargs)));
                    s.top_mut().pc += 1;
                    self.finish_call(s, Abs::Undef, Abs::Undef, ret, pc, out);
                    return Step::Continue;
                }
            }
        }
        // `s.toString()` / `s.valueOf()` of a string: the string.
        if args.is_empty() && !self.facts_off {
            if let (Abs::Dyn(RExpr::Get(o, m)), Abs::Dyn(t)) = (&callee, &this) {
                if **o == *t && (m == "toString" || m == "valueOf") && self.pristine("String") {
                    if self.info_abs(s, &this).is_some_and(|i| i.types == crate::facts::T_STR) {
                        s.top_mut().pc += 1;
                        self.finish_call(s, this.clone(), Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                }
            }
        }

        // A pending method-access callee that the freeze pass snapshotted (its
        // receiver was preserved as a `BoundMethod`): emit `func.call(recv, args)`.
        // This invokes the snapshotted method `func` with the snapshotted receiver
        // `recv` as `this` — the universal "uncurry this" form, correct even when
        // the method is itself `.call`/`.apply` (`(f.call).call(f, a, b)` ===
        // `f.call(a, b)`). Both `func` and `recv` are already frozen temps/atoms,
        // so neither needs escaping.
        if let Abs::Dyn(RExpr::BoundMethod { func, recv }) = &callee {
            let callee_fn = RExpr::Get(Box::new((**func).clone()), "call".to_string());
            let recv = (**recv).clone();
            self.forbid_residual_in_try(s, "an unmodeled call");
            self.freeze_before_opaque_call(s, pc, out);
            let mut escaped = std::collections::HashSet::new();
            let mut call_args = Vec::with_capacity(args.len() + 1);
            call_args.push(recv);
            for a in &args {
                call_args.push(self.operand_rexpr(s, a, &mut escaped, out));
            }
            let dst = Js::opaque_call_var(pc);
            self.emit_temp(s, dst, RExpr::Call(Box::new(callee_fn), call_args), pc, out);
            s.top_mut().pc += 1;
            s.top_mut().ostack.push(Abs::Dyn(RExpr::Var(dst)));
            return Step::Continue;
        }

        // An array method on a modeled array: one atomic step when it needs no
        // user code (`slice`, `indexOf`, ...); otherwise its self-hosted
        // prelude function runs with the array as `this`.
        if let (Abs::Ref(addr), Abs::Ref(recv)) = (&callee, &this) {
            if let (HeapObj::Builtin { kind, .. }, HeapObj::Array(_)) = (&s.heap[addr], &s.heap[recv]) {
                if let Some(m) = kind.strip_prefix("Array.prototype.") {
                    let (m, recv) = (m.to_string(), *recv);
                    if let Some(v) = self.try_array_native(s, &m, recv, &args, pc) {
                        s.top_mut().pc += 1;
                        self.finish_call(s, v, Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                    let m = m.as_str();
                    // `join` with an element or separator whose string is not
                    // static: the runtime's own `join` (unrolling it would only
                    // spell the same conversions out longer).
                    let native_only = matches!(m, "join" | "toString");
                    // (Self-hosted with user callbacks: unfolded only under
                    // static control, where it terminates with the static
                    // array; under dynamic control a data-driven loop or
                    // recursion could keep building fresh static arrays
                    // through it, so the call stays a runtime call.)
                    if let (Some(&fid), true, false) = (self.array_prelude.get(m), self.may_fold_builtins(s), native_only) {
                      if self.prelude_unfolds(s, fid, &args, &this, pc) {
                        let f = s.alloc(HeapObj::closure(fid, vec![]));
                        let n = args.len();
                        s.top_mut().ostack.push(Abs::Ref(f));
                        s.top_mut().ostack.extend(args);
                        return self.do_call(s, n, pc, out, this, ret, Abs::Undef);
                      }
                    }
                }
            }
        }
        // A method of a modeled typed array.
        if let (Abs::Ref(addr), Abs::Ref(recv)) = (&callee, &this) {
            if let HeapObj::Builtin { kind, .. } = &s.heap[addr] {
                if let (Some(m), true) = (kind.strip_prefix("TypedArray.prototype."), ta_view(&s.heap, *recv).is_some()) {
                    let (m, recv) = (m.to_string(), *recv);
                    if let Some(v) = self.try_typed_array_method(s, &m, recv, &args, pc, out) {
                        s.top_mut().pc += 1;
                        self.finish_call(s, v, Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                    // The ones that only read run self-hosted, like an array's.
                    let read_only = !matches!(m.as_str(), "subarray" | "slice" | "fill" | "set" | "reverse" | "sort");
                    if let (Some(&fid), true, true) = (self.array_prelude.get(m.as_str()), read_only, self.may_fold_builtins(s)) {
                        if self.prelude_unfolds(s, fid, &args, &this, pc) {
                            let f = s.alloc(HeapObj::closure(fid, vec![]));
                            let n = args.len();
                            s.top_mut().ostack.push(Abs::Ref(f));
                            s.top_mut().ostack.extend(args);
                            return self.do_call(s, n, pc, out, this, ret, Abs::Undef);
                        }
                    }
                }
            }
        }
        // `exec` / `test` of a modeled RegExp on a static string.
        if let (Abs::Ref(addr), Abs::Ref(re)) = (&callee, &this) {
            if let (HeapObj::Builtin { kind, .. }, HeapObj::Builtin { kind: rk, .. }) = (&s.heap[addr], &s.heap[re]) {
                if rk == "RegExp" && (kind == "RegExp.prototype.exec" || kind == "RegExp.prototype.test") {
                    let (test, re) = (kind.ends_with("test"), *re);
                    let text = self.to_string_static(s, args.first().unwrap_or(&Abs::Undef));
                    if let Some(text) = text {
                        if let Some(r) = self.regexp_exec(s, re, &text, pc) {
                            let v = if test { Abs::Bool(r != Abs::Null) } else { r };
                            s.top_mut().pc += 1;
                            self.finish_call(s, v, Abs::Undef, ret, pc, out);
                            return Step::Continue;
                        }
                    }
                }
            }
        }
        // `next` / `return` / `throw` of a modeled generator.
        if let (Abs::Ref(addr), Abs::Ref(g)) = (&callee, &this) {
            if let (HeapObj::Builtin { kind, .. }, HeapObj::Generator { frame, state, .. }) = (&s.heap[addr], &s.heap[g]) {
                if let Some(m) = kind.strip_prefix("Generator.prototype.") {
                    let (m, g, frame, state) = (m.to_string(), *g, frame.clone(), *state);
                    let arg = args.first().cloned().unwrap_or(Abs::Undef);
                    s.top_mut().pc += 1;
                    let done = |s: &mut State| {
                        if let Some(HeapObj::Generator { frame, state, .. }) = s.heap.get_mut(&g) {
                            *frame = None;
                            *state = GEN_DONE;
                        }
                    };
                    match (m.as_str(), state) {
                        (_, GEN_RUNNING) => panic!("a generator resumed while it is running (a TypeError) is not supported"),
                        ("next", GEN_DONE) | ("return", _) => {
                            // (No `finally` to run: `return` just completes.)
                            done(s);
                            let v = if m == "return" { arg } else { Abs::Undef };
                            let r = self.iter_result(s, v, true, pc);
                            self.finish_call(s, r, Abs::Undef, ret, pc, out);
                            return Step::Continue;
                        }
                        ("throw", GEN_DONE) | ("throw", GEN_START) => {
                            done(s);
                            return self.do_throw(s, arg, out);
                        }
                        (_, _) => {
                            // Resume the activation; `next(v)` makes the paused
                            // `yield` evaluate to `v`, `throw(e)` throws there.
                            let mut f = *frame.expect("a suspended generator has its activation");
                            f.generator = std::rc::Rc::new(Abs::Ref(g));
                            f.ret = ret;
                            if let Some(HeapObj::Generator { frame, state, .. }) = s.heap.get_mut(&g) {
                                *frame = None;
                                *state = GEN_RUNNING;
                            }
                            let resume_with = state == GEN_SUSPENDED;
                            s.frames.push(f);
                            if m == "throw" {
                                return self.do_throw(s, arg, out);
                            }
                            if resume_with {
                                s.top_mut().ostack.push(arg);
                            }
                            return Step::Continue;
                        }
                    }
                }
            }
        }
        // A method of a modeled Map/Set.
        if let (Abs::Ref(addr), Abs::Ref(recv)) = (&callee, &this) {
            if let (HeapObj::Builtin { kind: mk, .. }, HeapObj::Builtin { kind: ck, .. }) = (&s.heap[addr], &s.heap[recv]) {
                if is_collection(ck) && mk.starts_with(&format!("{ck}.prototype.")) {
                    let (ck, m, recv) = (ck.clone(), mk[ck.len() + ".prototype.".len()..].to_string(), *recv);
                    // (A weak collection's key must be an object: anything
                    // else is a TypeError for `set`/`add`, left to runtime.)
                    let weak_key_ok = !ck.starts_with("Weak") || !matches!(m.as_str(), "set" | "add") || matches!(args.first(), Some(Abs::Ref(_)));
                    let ck = collection_base(&ck).to_string();
                    if !weak_key_ok {
                        // (falls through to the runtime call)
                    } else if m == "forEach" {
                        if let Some(&fid) = self.collection_prelude.get(&format!("{ck}.forEach")) {
                            let f = s.alloc(HeapObj::closure(fid, vec![]));
                            let n = args.len();
                            s.top_mut().ostack.push(Abs::Ref(f));
                            s.top_mut().ostack.extend(args);
                            return self.do_call(s, n, pc, out, this, ret, Abs::Undef);
                        }
                    } else if let Some(v) = self.try_collection_method(s, &ck, &m, recv, &args, pc) {
                        s.top_mut().pc += 1;
                        self.finish_call(s, v, Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                }
            }
        }
        // A modeled iterator's `next()`: advance it and return `{value, done}`.
        if let Abs::Ref(addr) = &callee {
            if let HeapObj::Builtin { kind, .. } = &s.heap[addr] {
                if kind.ends_with("Iterator.prototype.next") {
                    if let Abs::Ref(it) = &this {
                        let r = match self.iterator_step(s, *it, pc, out) {
                            Some(r) => r,
                            // The iterated value went to runtime: so does the
                            // iterator.
                            None => {
                                let mut escaped = std::collections::HashSet::new();
                                let it_r = self.operand_rexpr(s, &this, &mut escaped, out);
                                self.runtime_call(s, RExpr::Get(Box::new(it_r), "next".into()), vec![], pc, out)
                            }
                        };
                        s.top_mut().pc += 1;
                        self.finish_call(s, r, Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                }
            }
        }
        // An intrinsic prototype method called on a receiver this model knows.
        if let Abs::Ref(addr) = &callee {
            if let HeapObj::Builtin { kind, .. } = &s.heap[addr].clone() {
                if let Some(method) = kind.strip_prefix("Function.prototype.") {
                    // `Object.prototype.m.call(t, ...args)`: the intrinsic on `t`.
                    if let Abs::Ref(f) = &this {
                        if let HeapObj::Builtin { kind: fk, .. } = &s.heap[f] {
                            if let Some(m) = fk.strip_prefix("Object.prototype.") {
                                let list: Option<Vec<Abs>> = match method {
                                    "call" => Some(args.iter().skip(1).cloned().collect()),
                                    "apply" => match args.get(1) {
                                        None | Some(Abs::Undef) | Some(Abs::Null) => Some(vec![]),
                                        Some(Abs::Ref(a)) => array_like_elems(&s.heap, *a),
                                        _ => None,
                                    },
                                    _ => None,
                                };
                                let t = args.first().cloned().unwrap_or(Abs::Undef);
                                if let Some(list) = list {
                                    let m = m.to_string();
                                    if let Some(v) = self.try_object_proto_method(s, &m, &t, &list) {
                                        s.top_mut().pc += 1;
                                        self.finish_call(s, v, Abs::Undef, ret, pc, out);
                                        return Step::Continue;
                                    }
                                }
                            }
                        }
                    }
                    // `f.call(t, ...args)` / `f.apply(t, [args])` on a modeled
                    // function: an ordinary call of `f` with `this = t`.
                    if let Abs::Ref(f) = &this {
                        if matches!(&s.heap[f], HeapObj::Closure { .. }) {
                            let new_this = args.first().cloned().unwrap_or(Abs::Undef);
                            let spread: Option<Vec<Abs>> = match method {
                                "call" => Some(args.iter().skip(1).cloned().collect()),
                                "apply" => match args.get(1) {
                                    None | Some(Abs::Undef) | Some(Abs::Null) => Some(vec![]),
                                    Some(Abs::Ref(a)) => array_like_elems(&s.heap, *a),
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some(spread) = spread {
                                let n = spread.len();
                                s.top_mut().ostack.push(this.clone());
                                s.top_mut().ostack.extend(spread);
                                return self.do_call(s, n, pc, out, new_this, ret, Abs::Undef);
                            }
                        }
                    }
                } else if let Some(method) = kind.strip_prefix("Object.prototype.") {
                    if let Some(v) = self.try_object_proto_method(s, method, &this, &args) {
                        s.top_mut().pc += 1;
                        self.finish_call(s, v, this, ret, pc, out);
                        return Step::Continue;
                    }
                }
            }
        }
        // A modeled built-in bound method (e.g. `TextDecoder.decode`): fold to a
        // constant when its arguments are static.
        if let Abs::Ref(addr) = &callee {
            if let HeapObj::Builtin { kind, data } = &s.heap[addr].clone() {
              // (A model's value it did not make the call of is a runtime call.)
              if intrinsic_method_expr(kind).is_none() && !is_model_value(kind) {
                let (kind, data) = (kind.clone(), data.clone());
                // A bound array mutator (`Array.pop` / `Array.shift`) on a static
                // array: mutate the abstract array and return the removed element,
                // so the array stays static (the marker is only created for a
                // static-array receiver in `GetProp`).
                if let Some(method) = kind.strip_prefix("Array.") {
                    if let Some(Abs::Ref(arr_addr)) = data.first() {
                        let arr_addr = *arr_addr;
                        let v = match (s.heap.get_mut(&arr_addr), method) {
                            (Some(HeapObj::Array(elems)), "pop") => {
                                elems.pop().unwrap_or(Abs::Undef)
                            }
                            (Some(HeapObj::Array(elems)), "shift") => {
                                if elems.is_empty() { Abs::Undef } else { elems.remove(0) }
                            }
                            _ => panic!("bound array method on a non-array: {kind}"),
                        };
                        s.top_mut().pc += 1;
                        s.top_mut().ostack.push(v);
                        return Step::Continue;
                    }
                }
                // Static inputs: fold to a constant. Otherwise residualize the
                // built-in as a runtime call (e.g. `new TextDecoder().decode(x)`),
                // so a dynamic argument is handled rather than rejected.
                if let Some(v) = self.try_builtin_method(&kind, &data.to_vec(), &args, s) {
                    s.top_mut().pc += 1;
                    s.top_mut().ostack.push(v);
                    return Step::Continue;
                }
                let (base, method) = kind
                    .split_once('.')
                    .unwrap_or_else(|| panic!("built-in method without a receiver: {kind}"));
                self.forbid_residual_in_try(s, "a built-in call");
                self.freeze_before_opaque_call(s, pc, out);
                let mut escaped = std::collections::HashSet::new();
                let arg_rs: Vec<RExpr> =
                    args.iter().map(|a| self.operand_rexpr(s, a, &mut escaped, out)).collect();
                let recv = RExpr::New(Box::new(RExpr::Global(base.to_string())), vec![]);
                let dst = Js::opaque_call_var(pc);
                let expr = RExpr::Call(Box::new(RExpr::Get(Box::new(recv), method.to_string())), arg_rs);
                self.emit_temp(s, dst, expr, pc, out);
                s.top_mut().pc += 1;
                s.top_mut().ostack.push(Abs::Dyn(RExpr::Var(dst)));
                return Step::Continue;
              }
            }
        }
        // `Reflect.construct(C, args)` / `Reflect.apply(f, this, args)` with a
        // static argument list: an ordinary construct / call.
        if let Abs::Dyn(RExpr::Get(obj, method)) = &callee {
            if matches!(&**obj, RExpr::Global(g) if g == "Reflect") && self.pristine("Reflect") {
                let arr_of = |s: &State, v: Option<&Abs>| -> Option<Vec<Abs>> {
                    match v? {
                        Abs::Ref(a) => array_like_elems(&s.heap, *a),
                        _ => None,
                    }
                };
                if method == "construct" && (args.len() == 2 || (args.len() == 3 && args[2] == args[0])) {
                    if let Some(list) = arr_of(s, args.get(1)) {
                        match self.try_construct(s, args[0].clone(), list, pc, out) {
                            Ok(step) => return step,
                            Err(_) => {}
                        }
                    }
                }
                if method == "apply" && args.len() == 3 && matches!(&args[0], Abs::Ref(a) if matches!(&s.heap[a], HeapObj::Closure { .. })) {
                    if let Some(list) = arr_of(s, args.get(2)) {
                        let n = list.len();
                        s.top_mut().ostack.push(args[0].clone());
                        s.top_mut().ostack.extend(list);
                        return self.do_call(s, n, pc, out, args[1].clone(), ret, Abs::Undef);
                    }
                }
            }
        }
        // `String.call(t, v)` / `String.apply(t, [v])` (how a callback such
        // as `map(String)` is invoked): the conversion of the arguments.
        if let Abs::Dyn(RExpr::Get(f, m)) = &callee {
            if let (RExpr::Global(g), "call" | "apply") = (&**f, m.as_str()) {
                let list: Option<Vec<Abs>> = match m.as_str() {
                    "call" => Some(args.iter().skip(1).cloned().collect()),
                    _ => match args.get(1) {
                        None | Some(Abs::Undef) | Some(Abs::Null) => Some(vec![]),
                        Some(Abs::Ref(a)) => match &s.heap[a] {
                            HeapObj::Array(xs) => Some(xs.elems.clone()),
                            _ => None,
                        },
                        _ => None,
                    },
                };
                if let Some(list) = list {
                    if let Some(v) = self.fold_global_call(s, g, &list) {
                        s.top_mut().pc += 1;
                        self.finish_call(s, v, Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                    // Not static: a plain call of the function, which ignores
                    // `this` and its extra arguments (so an array passed as
                    // the third argument of a `map` callback stays modeled).
                    // Only arguments that cost nothing to drop are dropped.
                    let used = match g.as_str() {
                        "String" | "Number" | "Boolean" | "parseFloat" | "isNaN" | "isFinite" => 1,
                        "parseInt" => 2,
                        _ => usize::MAX,
                    };
                    let droppable = |a: &Abs| !matches!(a, Abs::Dyn(e) if self.throws(e));
                    if used != usize::MAX
                        && self.pristine(g)
                        && list.iter().skip(used).all(droppable)
                        && args.first().is_none_or(droppable)
                    {
                        let g = g.clone();
                        let trimmed: Vec<Abs> = list.into_iter().take(used).collect();
                        let mut escaped = std::collections::HashSet::new();
                        let arg_rs: Vec<RExpr> = trimmed.iter().map(|a| self.operand_rexpr(s, a, &mut escaped, out)).collect();
                        self.freeze_before_opaque_call(s, pc, out);
                        let dst = Js::opaque_call_var(pc);
                        self.emit_temp(s, dst, RExpr::Call(Box::new(RExpr::Global(g)), arg_rs), pc, out);
                        s.top_mut().pc += 1;
                        self.finish_call(s, Abs::Dyn(RExpr::Var(dst)), Abs::Undef, ret, pc, out);
                        return Step::Continue;
                    }
                }
            }
        }
        if let Abs::Dyn(RExpr::Global(g)) = &callee {
            if let Some(v) = self.fold_global_call(s, g, &args) {
                s.top_mut().pc += 1;
                self.finish_call(s, v, Abs::Undef, ret, pc, out);
                return Step::Continue;
            }
            if g == "__pe_forInKeys" {
                if let Some(keys) = self.for_in_keys(s, args.first().unwrap_or(&Abs::Undef)) {
                    let a = s.alloc(HeapObj::Array(ArrayObj::from(keys.into_iter().map(Abs::Str).collect::<Vec<_>>())));
                    self.creation_pc.borrow_mut().insert(a, pc);
                    s.top_mut().pc += 1;
                    self.finish_call(s, Abs::Ref(a), Abs::Undef, ret, pc, out);
                    return Step::Continue;
                }
            }
        }
        // A modeled static method on a global (e.g. `String.fromCharCode`): fold
        // when static, otherwise fall through to a pass-through call.
        if let Abs::Dyn(RExpr::Get(obj, method)) = &callee {
            if let (RExpr::Global(g), true) = (&**obj, matches!(&**obj, RExpr::Global(g) if self.pristine(g))) {
                // `Number.parseInt`/`parseFloat` are the global functions; the
                // `Number.is*` predicates do not coerce, so any static
                // primitive decides them.
                let a0 = args.first().unwrap_or(&Abs::Undef);
                let is_num = |f: fn(f64) -> bool| -> Option<Abs> {
                    match a0 {
                        Abs::Num(n) => Some(Abs::Bool(f(n.f()))),
                        Abs::Undef | Abs::Null | Abs::Bool(_) | Abs::Str(_) | Abs::Ref(_) => Some(Abs::Bool(false)),
                        _ => None,
                    }
                };
                let folded = match (g.as_str(), method.as_str()) {
                    ("Number", "parseInt") => self.parse_int_static(s, &args),
                    ("Number", "parseFloat") => {
                        self.to_string_static(s, a0).map(|t| Abs::Num(crate::jsnum::parse_float(&t)))
                    }
                    ("Number", "isNaN") => is_num(|f| f.is_nan()),
                    ("Number", "isFinite") => is_num(|f| f.is_finite()),
                    ("Number", "isInteger") => is_num(|f| f.is_finite() && f.trunc() == f),
                    ("Number", "isSafeInteger") => {
                        is_num(|f| f.is_finite() && f.trunc() == f && f.abs() <= 9007199254740991.0)
                    }
                    _ => None,
                };
                if let Some(v) = folded {
                    s.top_mut().pc += 1;
                    self.finish_call(s, v, Abs::Undef, ret, pc, out);
                    return Step::Continue;
                }
                if let Some(v) = self.try_builtin_static(g, method, &args) {
                    s.top_mut().pc += 1;
                    s.top_mut().ostack.push(v);
                    return Step::Continue;
                }
                let (g, method) = (g.clone(), method.clone());
                if let Some(v) = self.try_builtin_on_heap(s, &g, &method, &args, pc) {
                    s.top_mut().pc += 1;
                    s.top_mut().ostack.push(v);
                    return Step::Continue;
                }
            }
            // A `String.prototype` method on a static string literal receiver
            // (`"abc".charAt(0)`, `"a,b".split(",")`, ...): the receiver survives
            // as `RExpr::Str` because `get_prop` residualizes primitive reads to
            // `base.key`. Fold deterministic methods so deobfuscated/JSFuck string
            // pipelines collapse to literals.
            if let (RExpr::Str(recv), true) = (&**obj, self.pristine("String")) {
                let recv = recv.clone();
                let method = method.clone();
                if let Some(Abs::Ref(re)) = args.first() {
                    if matches!(&s.heap[re], HeapObj::Builtin { kind, .. } if kind == "RegExp") && self.pristine("RegExp") {
                        let re = *re;
                        if let Some(v) = self.try_string_regex_method(s, &recv, &method, re, &args[1..], pc) {
                            s.top_mut().pc += 1;
                            s.top_mut().ostack.push(v);
                            return Step::Continue;
                        }
                    }
                }
                if method == "split" {
                    if let Some(v) = self.try_string_split(&recv, &args, s) {
                        s.top_mut().pc += 1;
                        s.top_mut().ostack.push(v);
                        return Step::Continue;
                    }
                } else if let Some(v) = self.try_string_method(&recv, &method, &args, s) {
                    s.top_mut().pc += 1;
                    s.top_mut().ostack.push(v);
                    return Step::Continue;
                }
            }
        }

        // A runtime function of known code (`known_callee`) runs inline when
        // that makes straight-line code; otherwise the call is that
        // function's runtime call. (Its runtime writes keep its strictness:
        // see `in_mode`.)
        let callee = match &callee {
            Abs::Ref(a) => match &s.heap[a] {
                HeapObj::Closure { ident: Some(v), .. } => {
                    let v = *v;
                    let inline = self.probing_known_call.get() || self.straight_probe.get() || self.call_unfolds(s.clone(), callee.clone(), &args, &this, pc);
                    if inline {
                        callee
                    } else {
                        Abs::Dyn(RExpr::Var(v))
                    }
                }
                _ => callee,
            },
            _ => callee,
        };
        let (fid, captured) = match &callee {
            Abs::Ref(addr) if matches!(&s.heap[addr], HeapObj::Closure { .. }) => {
                match &s.heap[addr] {
                    HeapObj::Closure { fid, captured, .. } => (*fid, captured.clone()),
                    _ => unreachable!(),
                }
            }
            // Any other callee passes the call through to the residual:
            //   - a dynamic (unmodeled) callee — an opaque, possibly effectful
            //     call;
            //   - a non-callable value (a non-closure heap object like `({})()`,
            //     or a primitive like `(5)()` / `undefined()`), which throws
            //     `TypeError` at runtime — the residual throws identically.
            // The call is bound to a temp once, in program order, so it is never
            // duplicated; the callee and any heap-object arguments escape (the
            // callee may read or mutate them).
            _ => {
                // A provably-total host builtin (`Date.now()`, `Math.*`) never
                // throws, so it must not force an enclosing `try` to residualize
                // (which would runtime-ize everything the try touches — the
                // simple.js byte array). The call is still emitted as a residual
                // effect; only the throw-into-the-catch concern is waived.
                // (What is known of `Object.assign`'s result, from its
                // arguments as they are before the call: it only reads them.)
                let assign_info = self.object_assign_info(s, &callee, &args).or_else(|| self.react_call_result_info(s, &callee));
                let nonthrow = matches!(&callee, Abs::Dyn(e) if self.call_nonthrowing(s, e, &args));
                let symbol_call = matches!(&callee, Abs::Dyn(e) if self.is_symbol_call(e, &args)) && this == Abs::Undef;
                if env_flag!("CALL_DEBUG") && !s.handlers.is_empty() && !nonthrow {
                    eprintln!("[CALL] pc={pc} nonthrow={nonthrow} callee={:?} nargs={}", callee, args.len());
                }
                if !nonthrow {
                    self.forbid_residual_in_try(s, "an unmodeled call");
                }
                // (A fresh symbol runs no code: nothing it could change.)
                if !symbol_call {
                    self.freeze_before_opaque_call(s, pc, out);
                }
                // An intrinsic method (`Map.prototype.get`, ...) called on a
                // receiver is that receiver's method call: `recv.get(k)`.
                let intrinsic_name = match &callee {
                    Abs::Ref(a) => match &s.heap[a] {
                        HeapObj::Builtin { kind, .. } if intrinsic_method_expr(kind).is_some() && this != Abs::Undef => {
                            kind.split_once(".prototype.").map(|(_, m)| m.to_string())
                        }
                        _ => None,
                    },
                    _ => None,
                };
                let mut escaped = std::collections::HashSet::new();
                let this_r = match &this {
                    Abs::Undef => None,
                    t => Some(self.operand_rexpr(s, t, &mut escaped, out)),
                };
                let callee_r = match (&intrinsic_name, &this_r) {
                    (Some(m), Some(t)) => RExpr::Get(Box::new(t.clone()), m.clone()),
                    _ => self.escape_if_ref(s, callee, out).to_rexpr(),
                };
                // (An escaped receiver is the runtime value from here on.)
                let this = this_r.clone().map_or(this, Abs::Dyn);
                let mut arg_rs = Vec::with_capacity(args.len());
                for a in args {
                    arg_rs.push(self.operand_rexpr(s, &a, &mut escaped, out));
                }
                if !symbol_call {
                    let fids = self.runtime_reachable_fns(false);
                    self.forget_fns(s, &fids, out);
                }
                // (A provably total built-in neither reads nor writes globals.)
                if !nonthrow {
                    self.sync_globals(s, true, out);
                }
                // A member callee read from the receiver renders as the method
                // call `recv.m(args)` itself; any other callee with a receiver
                // is called through `.call(recv, args)`.
                let expr = match this_r {
                    Some(t) if !matches!(&callee_r, RExpr::Get(b, _) | RExpr::Index(b, _) if **b == t) => {
                        let mut a = vec![t];
                        a.extend(arg_rs);
                        RExpr::Call(Box::new(RExpr::Get(Box::new(callee_r), "call".to_string())), a)
                    }
                    // A call without a receiver whose callee is a member read
                    // (a function held in a cell, `var f = o.m; f()`) is a
                    // plain call: `(0, o.m)(args)`, not the method call.
                    None if matches!(&callee_r, RExpr::Get(..) | RExpr::Index(..)) => RExpr::Call(
                        Box::new(RExpr::Opaque(",".into(), vec![RExpr::Num(JsNum::int(0)), callee_r])),
                        arg_rs,
                    ),
                    _ => RExpr::Call(Box::new(callee_r), arg_rs),
                };
                // (A fresh symbol goes to a variable only symbols are held in.)
                let dst = if symbol_call {
                    let v = self.aux_var(46, pc, 0);
                    self.symbol_temps.borrow_mut().insert(v);
                    v
                } else {
                    Js::opaque_call_var(pc)
                };
                // (What a host model says the result is: `require("react")`.)
                let result = match &expr {
                    RExpr::Call(c, a) => self.react_runtime_result(c, a, dst, s),
                    _ => None,
                };
                // (Known of the variable it defines: see `track_defs`.)
                if let Some(info) = assign_info {
                    self.declared_types.borrow_mut().insert(dst, (expr.clone(), info));
                }
                self.emit_temp(s, dst, expr, pc, out);
                s.top_mut().pc += 1;
                self.finish_call(s, result.unwrap_or(Abs::Dyn(RExpr::Var(dst))), this, ret, pc, out);
                return Step::Continue;
            }
        };

        // A function that contains a `try` is never inlined: it becomes a
        // residual function and is called at runtime, so a `return` in its body
        // returns from *it*, not from whatever inlined it. (Inlining it and
        // residualizing the inner `try` would turn its `return` into a return
        // from the caller, exiting the caller early.)
        //
        // A recursive function called with every argument dynamic can't be
        // unfolded (its depth depends on runtime data), so it is residualized the
        // same way: one residual function specialized with dynamic parameters,
        // whose own recursive calls then call itself.
        //
        // Likewise a recursive call made under dynamic control (see
        // `Frame::dyn_ctl`) that makes no static progress relative to some
        // active activation of `fid`. Progress means some argument moved to a
        // genuinely different static value (two static skeletons, neither an
        // instance of the other: a walk into a subexpression, into another
        // function's body). An argument that only stays the same, gains static
        // information or loses it is no progress: unfolding would just repeat
        // or generalize the earlier activation's work, and does not terminate
        // when the recursion follows runtime data. Its arguments escape to
        // runtime values.
        // (Recursive: statically, through named references, or now, with an
        // activation of `fid` already on the stack, which also covers
        // recursion through closures and boxed variables.)
        //
        // The static context of a call is its arguments AND the closure's
        // captured values: a function of no arguments that walks state it
        // closes over (a recursive-descent parser advancing a captured `pos`)
        // recurses with the same context when that state is dynamic.
        let recursive = self.is_recursive[fid] || s.frames.iter().any(|f| f.func == fid);
        let context: Vec<Abs> = args.iter().chain(captured.iter()).cloned().collect();
        let now = skeleton_of(&s.heap, &context);
        let dynamic_recursion = recursive
            && ((!args.is_empty() && args.iter().all(|a| a.is_dynamic()))
                || (s.top().dyn_ctl
                    && !context.is_empty()
                    && s.frames.iter().enumerate().any(|(i, f)| {
                        f.func == fid && !skel_progress(&f.entry_skel, &now) && s.frames[i..].iter().any(|g| g.branched)
                    })));
        //
        // Shared specializations: a call under dynamic control whose context
        // (function and static skeleton of its arguments) was already inlined
        // once, where that inlining took a dynamic branch, becomes a call to a
        // residual function instead of a second inlined copy. Re-inlining it
        // would specialize the same callee for the same static information
        // again and duplicate its residual control flow; when such contexts
        // repeat across many paths (a specializer running over an unknown
        // program calls its small helpers everywhere), that duplication is
        // unbounded. A context whose inlining folded to straight-line code
        // keeps being inlined: there is nothing to share.
        let dynamic_recursion = dynamic_recursion
            || (s.top().dyn_ctl && !context.is_empty() && self.branched_contexts.borrow().contains(&(fid, std::rc::Rc::from(now.as_slice()))))
            // Static recursion deeper than the inliner goes (it may terminate
            // deeper, or never: either way the runtime does what the original
            // does) continues as a runtime call.
            || s.frames.len() >= MAX_DEPTH;
        if dynamic_recursion && env_flag!("RESID_DEBUG") {
            eprintln!("[RESID] {} depth={}", self.names[fid], s.frames.len());
        }
        // An async function's body runs partly after the script (its awaits
        // resume from the microtask queue): it is always a residual call.
        if self.has_try[fid] || dynamic_recursion || self.is_async[fid] {
            self.forbid_residual_in_try(s, "a call to a residual function");
            self.freeze_before_opaque_call(s, pc, out);
            let mut escaped = std::collections::HashSet::new();
            // The residual function holds its captures *by reference* and may
            // mutate them when called, so each captured heap object ESCAPES (its
            // references throughout the caller's state are invalidated). Using
            // `materialize_value` here instead would leave the caller's abstract
            // copy live, so a later read would re-materialize the stale,
            // pre-call value — dropping mutations the callee made through the
            // capture. (This is the self-modifying-bytecode bug in simple.js: a
            // loader closure decrypts the captured byte array, but the reader
            // re-materialized the undecrypted literal.)
            // (Only the captures it reads: one it does not cannot change.)
            let rfid = self.residual_fn_for(fid);
            let keep = self.caps_kept(rfid, captured.len());
            let caps: Vec<RExpr> =
                captured.iter().zip(&keep).filter(|(_, k)| **k).map(|(c, _)| self.operand_rexpr(s, c, &mut escaped, out)).collect();
            let this_r = match &this {
                _ if self.fn_kinds[fid] == FnKind::Arrow => None,
                Abs::Undef => None,
                t => Some(self.operand_rexpr(s, t, &mut escaped, out)),
            };
            let this = this_r.clone().map_or(this, Abs::Dyn);
            let arg_rs: Vec<RExpr> =
                args.iter().map(|a| self.operand_rexpr(s, a, &mut escaped, out)).collect();
            // A residual function takes its captures as leading parameters, so
            // a direct call passes them before the arguments (and a receiver
            // through `.call`).
            // The callee runs at runtime: what it (or any escaped closure it
            // calls) can change about top-level functions is unknown after.
            let mut fids = self.fn_reach[fid].clone();
            fids.extend(self.runtime_reachable_fns(false));
            self.forget_fns(s, &fids, out);
            self.sync_globals(s, true, out);
            let fref = RExpr::FnRef { rfid, caps: vec![] };
            let mut call_args = caps;
            if self.args_var(fid, rfid).is_some() {
                // The call's arguments object, explicitly.
                let a = self.new_arguments(s, fid, &args, &callee);
                self.creation_pc.borrow_mut().insert(a, pc);
                call_args.push(self.operand_rexpr(s, &Abs::Ref(a), &mut escaped, out));
            }
            call_args.extend(arg_rs);
            let expr = match this_r {
                None => RExpr::Call(Box::new(fref), call_args),
                Some(t) => {
                    call_args.insert(0, t);
                    RExpr::Call(Box::new(RExpr::Get(Box::new(fref), "call".to_string())), call_args)
                }
            };
            let dst = Js::opaque_call_var(pc);
            self.emit_temp(s, dst, expr, pc, out);
            s.top_mut().pc += 1;
            self.finish_call(s, Abs::Dyn(RExpr::Var(dst)), this, ret, pc, out);
            return Step::Continue;
        }


        // Arguments are evaluated even when the inlined callee ignores them (an
        // unused parameter, an extra arg reachable only via `arguments`, or a body
        // that folds away entirely). Commit any may-throw argument for effect in
        // program order so its exception is not dropped (seed 10125:
        // `r0(3, input[input[-31]], 8)` with the result dead and `r0` ignoring its
        // args). The opaque-call arms already keep arg throws (they reside in the
        // residual call); only this inline path can drop them.
        let args: Vec<Abs> = args
            .into_iter()
            .enumerate()
            .map(|(i, a)| self.emit_if_maythrow(s, pc, i, a, out))
            .collect();

        let mut locals = vec![Abs::Undef; self.nslots[fid]];
        for (i, c) in captured.into_iter().enumerate() {
            locals[i] = c;
        }
        // If the callee references `arguments`, build it from the actual args
        // (an array-like the body reads via `.length` / `[i]`) before the args
        // are moved into the param slots.
        if let Some(aslot) = self.arguments_slot[fid] {
            let addr = self.new_arguments(s, fid, &args, &callee);
            self.creation_pc.borrow_mut().insert(addr, pc);
            if aslot < locals.len() {
                locals[aslot] = Abs::Ref(addr);
            }
        }
        let entry_skel: std::rc::Rc<[Skel]> = now.into();
        // Only the declared parameters bind to slots; any extra arguments are
        // reachable solely through `arguments` (and must not clobber locals or
        // the `arguments` slot).
        for (i, a) in args.into_iter().enumerate().take(self.nparams[fid]) {
            let slot = self.ncaptured[fid] + i;
            if slot < locals.len() {
                locals[slot] = a;
            }
        }
        s.top_mut().pc += 1; // resume after the call
        let dyn_ctl = s.top().dyn_ctl;
        // An arrow's `this` is lexical (captured by the lowerer); calling it
        // passes none.
        let this = if self.fn_kinds[fid] == FnKind::Arrow { Abs::Undef } else { this };
        // Calling a generator function creates its generator object, holding
        // the activation suspended at the start.
        if self.fn_kinds[fid] == FnKind::Generator {
            let frame = Frame {
                pc: self.entries[fid],
                func: fid,
                locals,
                ostack: Vec::new(),
                dyn_ctl,
                branched: false,
                yields: 0,
                entry_skel,
                this,
                ret: RetMode::Value,
                new_target: rc_undef(),
                generator: rc_undef(),
                cleared_at: usize::MAX,
            };
            let g = s.alloc(HeapObj::Generator { frame: Some(Box::new(frame)), state: GEN_START, func: fid });
            self.creation_pc.borrow_mut().insert(g, pc);
            self.finish_call(s, Abs::Ref(g), Abs::Undef, ret, pc, out);
            return Step::Continue;
        }
        s.frames.push(Frame {
            pc: self.entries[fid],
            func: fid,
            locals,
            ostack: Vec::new(),
            dyn_ctl,
            branched: false,
            yields: 0,
            entry_skel,
            this,
            ret,
            new_target: std::rc::Rc::new(new_target),
            generator: rc_undef(),
            cleared_at: usize::MAX,
        });
        Step::Continue
    }

    /// `o instanceof c` when it is decided statically (`OrdinaryHasInstance`:
    /// is `c.prototype` on `o`'s prototype chain?), for a modeled function `c`
    /// or the global constructors `Object`/`Array`/`Function`. (Functions with
    /// a custom `Symbol.hasInstance` cannot be written in this subset.)
    fn static_instanceof(&self, s: &mut State, o: &Abs, c: &Abs) -> Option<bool> {
        // The chain of `o`'s prototypes that are modeled objects, and how it
        // ends: at `null`, or at an intrinsic prototype.
        let chain = |s: &State, o: &Abs| -> Option<(Vec<usize>, Abs)> {
            let mut cur = match o {
                Abs::Ref(a) => *a,
                Abs::Dyn(_) => return None,
                _ => return Some((vec![], Abs::Null)), // a primitive has no chain
            };
            let mut out = vec![];
            for _ in 0..10_000 {
                let proto = match &s.heap[&cur] {
                    HeapObj::Closure { known: false, .. } | HeapObj::Generator { .. } => return None,
                    HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } => proto.clone(),
                    HeapObj::Array(_) => return Some((out, Abs::Undef)),
                    HeapObj::Builtin { .. } | HeapObj::Choice { .. } | HeapObj::Log { .. } => return None,
                };
                match proto {
                    Abs::Ref(p) => {
                        out.push(p);
                        cur = p;
                    }
                    Abs::Dyn(_) => return None, // an escaped prototype
                    end => return Some((out, end)),
                }
            }
            None
        };
        match c {
            Abs::Ref(caddr) if matches!(&s.heap[caddr], HeapObj::Closure { .. }) => {
                self.ensure_prototype(s, *caddr);
                let Found::Data(Abs::Ref(p)) = lookup_prop(&s.heap, *caddr, "prototype") else {
                    return None; // a non-object `prototype` throws at runtime
                };
                let (protos, _) = chain(s, o)?;
                Some(protos.contains(&p))
            }
            Abs::Dyn(RExpr::Global(g)) if matches!(g.as_str(), "Object" | "Array" | "Function") => {
                let (protos, end) = chain(s, o)?;
                if !matches!(o, Abs::Ref(_)) {
                    return Some(false);
                }
                // Which intrinsic prototypes the chain passes: the object's own
                // kind's (an array's or function's), then `Object.prototype`.
                let Abs::Ref(a) = o else { unreachable!() };
                let kind_of = |addr: usize| match &s.heap[&addr] {
                    HeapObj::Array(_) => "Array",
                    HeapObj::Closure { .. } => "Function",
                    _ => "Object",
                };
                // Only an object whose chain ends at an intrinsic reaches
                // `Object.prototype`; the last modeled object's kind says which
                // intrinsic it ends at.
                let last = *protos.last().unwrap_or(a);
                match (g.as_str(), end) {
                    (_, Abs::Null) => Some(false),
                    ("Object", _) => Some(true),
                    (k, _) => {
                        // Any modeled object on the chain of another kind
                        // would need its own intrinsic: only the last one ends
                        // at an intrinsic prototype.
                        if std::iter::once(*a).chain(protos.iter().copied()).any(|x| kind_of(x) != "Object" && x != last) {
                            return None;
                        }
                        Some(kind_of(last) == k)
                    }
                }
            }
            _ => None,
        }
    }

    /// Fold a static built-in that reads or builds modeled objects
    /// (`Object.keys`, `JSON.stringify`, ...), or `None` to call it at
    /// runtime. Never runs user code: anything that would (a getter, a
    /// `toJSON`, a `valueOf`) is left to the runtime.
    fn try_builtin_on_heap(&self, s: &mut State, g: &str, method: &str, args: &[Abs], pc: usize) -> Option<Abs> {
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Abs::Undef);
        let new_array = |s: &mut State, elems: Vec<Abs>| -> Abs {
            let a = s.alloc(HeapObj::Array(ArrayObj::from(elems)));
            self.creation_pc.borrow_mut().insert(a, pc);
            Abs::Ref(a)
        };
        match (g, method) {
            // Keys alone never run a getter.
            ("Object", "keys") if matches!(arg(0), Abs::Ref(a) if matches!(&s.heap[&a], HeapObj::Object { .. })) => {
                let Abs::Ref(a) = arg(0) else { unreachable!() };
                let keys: Vec<Abs> = own_keys_order(s.heap[&a].props().unwrap())
                    .into_iter()
                    .filter(|p| p.attrs & ENUMERABLE != 0)
                    .map(|p| Abs::Str(p.key.clone()))
                    .collect();
                Some(new_array(s, keys))
            }
            ("Object", "keys") | ("Object", "values") | ("Object", "entries") => {
                let entries = self.copyable_props(s, &arg(0))?;
                // A primitive argument is coerced (`Object.keys(5)` is `[]`);
                // `null`/`undefined` throw.
                if matches!(arg(0), Abs::Undef | Abs::Null) {
                    return None;
                }
                let elems: Vec<Abs> = match method {
                    "keys" => entries.into_iter().map(|(k, _)| Abs::Str(k)).collect(),
                    "values" => entries.into_iter().map(|(_, v)| v).collect(),
                    _ => entries
                        .into_iter()
                        .map(|(k, v)| new_array(s, vec![Abs::Str(k), v]))
                        .collect(),
                };
                Some(new_array(s, elems))
            }
            ("Object", "getPrototypeOf") => match &arg(0) {
                Abs::Ref(a) => match &s.heap[a] {
                    HeapObj::Object { proto: Abs::Undef, .. } => None,
                    HeapObj::Object { proto, .. } => Some(proto.clone()),
                    HeapObj::Closure { known: true, proto, .. } if *proto != INTRINSIC_PROTO => Some(proto.clone()),
                    _ => None,
                },
                _ => None,
            },
            ("Object", "create") if args.len() == 1 => match arg(0) {
                p @ (Abs::Null | Abs::Ref(_)) => {
                    if let Abs::Ref(a) = &p {
                        if !matches!(&s.heap[a], HeapObj::Object { .. } | HeapObj::Closure { known: true, .. }) {
                            return None;
                        }
                    }
                    let o = s.alloc(HeapObj::Object { props: vec![], proto: p, class: ObjClass::Ordinary });
                    self.creation_pc.borrow_mut().insert(o, pc);
                    Some(Abs::Ref(o))
                }
                // (A runtime object the path knows is one: a modeled object
                // inheriting from it, as `SetProto` makes one.)
                p @ Abs::Dyn(_) if self.runtime_object(s, &p) => {
                    let o = s.alloc(HeapObj::Object { props: vec![], proto: p, class: ObjClass::Ordinary });
                    self.creation_pc.borrow_mut().insert(o, pc);
                    Some(Abs::Ref(o))
                }
                _ => None,
            },
            ("Object", "setPrototypeOf") if args.len() == 2 => match (arg(0), arg(1)) {
                (Abs::Ref(a), p @ (Abs::Null | Abs::Ref(_))) if matches!(&s.heap[&a], HeapObj::Object { .. }) => {
                    // A cycle would throw.
                    let mut cur = p.clone();
                    while let Abs::Ref(c) = cur {
                        if c == a {
                            return None;
                        }
                        cur = match &s.heap[&c] {
                            HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } => proto.clone(),
                            _ => Abs::Null,
                        };
                    }
                    if let HeapObj::Object { proto, .. } = s.heap.get_mut(&a).unwrap() {
                        *proto = p;
                    }
                    Some(Abs::Ref(a))
                }
                _ => None,
            },
            ("Object", "assign") => {
                let Abs::Ref(t) = arg(0) else { return None };
                if !matches!(&s.heap[&t], HeapObj::Object { .. }) {
                    return None;
                }
                let mut all = vec![];
                for src in args.iter().skip(1) {
                    all.extend(self.copyable_props(s, src)?);
                }
                // `Object.assign` assigns (setters on the target run): only
                // when every key assigns plainly.
                if !all.iter().all(|(k, _)| set_resolves_statically(&s.heap, t, k, &|e| self.ordinary_value(e) || self.react_data_proto(s, e))) {
                    return None;
                }
                for (k, v) in all {
                    set_data_prop(s.heap.get_mut(&t).unwrap(), &k, v);
                }
                Some(Abs::Ref(t))
            }
            ("Object", "defineProperty") if args.len() == 3 => {
                let Abs::Ref(o) = arg(0) else { return None };
                if !matches!(&s.heap[&o], HeapObj::Object { .. }) {
                    return None;
                }
                let k = self.prop_key_static(s, &arg(1))?;
                assert_unmapped(&s.heap[&o], &k);
                let Abs::Ref(d) = arg(2) else { return None };
                let HeapObj::Object { props: dp, .. } = &s.heap[&d] else { return None };
                // Only a plain descriptor's own data fields.
                let field = |name: &str| -> Option<Option<Abs>> {
                    match dp.iter().find(|p| p.key == name) {
                        None => Some(None),
                        Some(Prop { val: PVal::Data(v), .. }) => Some(Some(v.clone())),
                        Some(_) => None,
                    }
                };
                let truthy = |v: Option<Abs>| -> Option<bool> { v.map_or(Some(false), |v| v.truthy()) };
                let (value, get, set) = (field("value")?, field("get")?, field("set")?);
                let mut attrs = 0;
                if truthy(field("enumerable")?)? {
                    attrs |= ENUMERABLE;
                }
                if truthy(field("configurable")?)? {
                    attrs |= CONFIGURABLE;
                }
                let writable = truthy(field("writable")?)?;
                // Redefining an existing property merges with it; only a
                // fresh one is modeled.
                if s.heap[&o].own(&k).is_some() {
                    return None;
                }
                let val = if get.is_some() || set.is_some() {
                    if value.is_some() || writable {
                        return None; // a TypeError
                    }
                    PVal::Accessor { get: get.unwrap_or(Abs::Undef), set: set.unwrap_or(Abs::Undef) }
                } else {
                    if writable {
                        attrs |= WRITABLE;
                    }
                    PVal::Data(value.unwrap_or(Abs::Undef))
                };
                define_own(s.heap.get_mut(&o).unwrap(), &k, val, attrs);
                Some(Abs::Ref(o))
            }
            ("Object", "is") if args.len() == 2 => match (arg(0), arg(1)) {
                (Abs::Num(a), Abs::Num(b)) => Some(Abs::Bool(a == b)), // identity: NaN is NaN, -0 is not 0
                (a, b) if !a.is_dynamic() && !b.is_dynamic() => Some(Abs::Bool(static_strict_eq(&a, &b))),
                _ => None,
            },
            ("Reflect", "ownKeys") => match arg(0) {
                Abs::Ref(a) if matches!(&s.heap[&a], HeapObj::Object { .. }) => {
                    let keys: Vec<Abs> =
                        own_keys_order(s.heap[&a].props().unwrap()).into_iter().map(|p| Abs::Str(p.key.clone())).collect();
                    Some(new_array(s, keys))
                }
                _ => None,
            },
            ("Array", "isArray") => match arg(0) {
                Abs::Ref(a) => Some(Abs::Bool(matches!(&s.heap[&a], HeapObj::Array(_)))),
                Abs::Dyn(_) => None,
                _ => Some(Abs::Bool(false)),
            },
            ("JSON", "stringify") if args.len() == 1 => {
                let mut out = String::new();
                let mut stack = vec![];
                match self.json_stringify(s, &arg(0), &mut out, &mut stack)? {
                    true => Some(Abs::Str(out)),
                    false => Some(Abs::Undef),
                }
            }
            _ => None,
        }
    }

    /// Whether array built-ins fold in the current activation: under static
    /// control and outside recursion. A recursive walk that rebuilds arrays
    /// with them (`f(xs.slice(1))`, `[x].concat(env)`) under a specializer's
    /// unknown input multiplies its static work and states; there, as under
    /// dynamic control, the array escapes and the call happens at runtime.
    fn may_fold_builtins(&self, s: &State) -> bool {
        let f = s.top();
        !self.is_recursive[f.func] && !s.frames[..s.frames.len() - 1].iter().any(|g| g.func == f.func)
    }

    /// An `Array.prototype` method that runs no user code, on the modeled
    /// array at `recv`, with static arguments: the result in one step, or
    /// `None` (then the self-hosted version runs). Same algorithms as the
    /// prelude (`prelude.js`).
    fn try_array_native(&self, s: &mut State, m: &str, recv: usize, args: &[Abs], pc: usize) -> Option<Abs> {
        let HeapObj::Array(xs) = s.heap[&recv].clone() else { return None };
        // With holes, only the methods that read a hole as `undefined` are
        // native; the others (which skip or move holes) run self-hosted.
        if !xs.holes.is_empty() && !matches!(m, "join" | "toString" | "at" | "includes" | "toReversed" | "push") {
            return None;
        }
        let xs = xs.elems;
        let len = xs.len() as f64;
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Abs::Undef);
        // `ToIntegerOrInfinity` of a static argument, relative to `len`.
        let relative = |v: &Abs, dflt: f64| -> Option<f64> {
            if *v == Abs::Undef {
                return Some(dflt);
            }
            let n = to_integer_or_inf(prim_to_number(v)?.f());
            Some(if n < 0.0 { (len + n).max(0.0) } else { n.min(len) })
        };
        let new_array = |s: &mut State, elems: Vec<Abs>| -> Abs {
            let a = s.alloc(HeapObj::Array(ArrayObj::from(elems)));
            self.creation_pc.borrow_mut().insert(a, pc);
            Abs::Ref(a)
        };
        // Static-value equality for searches: `None` if undecidable.
        let strict_eq = |a: &Abs, b: &Abs| -> Option<bool> {
            if a.is_dynamic() || b.is_dynamic() {
                return None;
            }
            Some(static_strict_eq(a, b))
        };
        match m {
            "slice" => {
                let k = relative(&arg(0), 0.0)? as usize;
                let fin = relative(&arg(1), len)? as usize;
                Some(new_array(s, if fin > k { xs[k..fin].to_vec() } else { vec![] }))
            }
            "concat" => {
                let mut out = xs.clone();
                for a in args {
                    match a {
                        Abs::Ref(r) => match &s.heap[r] {
                            HeapObj::Array(ys) => out.extend(ys.iter().cloned()),
                            // (A non-array object could be `Symbol.isConcatSpreadable`.)
                            HeapObj::Object { .. } => return None,
                            _ => out.push(a.clone()),
                        },
                        Abs::Dyn(_) => return None, // might be an array
                        _ => out.push(a.clone()),
                    }
                }
                Some(new_array(s, out))
            }
            "indexOf" | "includes" => {
                let k = relative(&arg(1), 0.0)? as usize;
                let search = arg(0);
                for (i, x) in xs.iter().enumerate().skip(k) {
                    let eq = if m == "includes" {
                        // SameValueZero: NaN matches NaN.
                        match (x, &search) {
                            (Abs::Num(a), Abs::Num(b)) if a.f().is_nan() && b.f().is_nan() => Some(true),
                            _ => strict_eq(x, &search),
                        }
                    } else {
                        strict_eq(x, &search)
                    };
                    match eq? {
                        true => {
                            return Some(if m == "includes" { Abs::Bool(true) } else { Abs::Num(JsNum::int(i as i64)) })
                        }
                        false => {}
                    }
                }
                Some(if m == "includes" { Abs::Bool(false) } else { Abs::Num(JsNum::int(-1)) })
            }
            "lastIndexOf" => {
                let search = arg(0);
                let start = if args.len() > 1 {
                    let n = to_integer_or_inf(prim_to_number(&arg(1))?.f());
                    if n < 0.0 { len + n } else { n.min(len - 1.0) }
                } else {
                    len - 1.0
                };
                let mut k = start;
                while k >= 0.0 {
                    if strict_eq(&xs[k as usize], &search)? {
                        return Some(Abs::Num(JsNum(k)));
                    }
                    k -= 1.0;
                }
                Some(Abs::Num(JsNum::int(-1)))
            }
            "join" | "toString" => {
                let sep = match (m, arg(0)) {
                    ("toString", _) | (_, Abs::Undef) => ",".to_string(),
                    (_, v) => self.to_string_static(s, &v)?,
                };
                let mut out = String::new();
                for (i, x) in xs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&sep);
                    }
                    match x {
                        Abs::Undef | Abs::Null => {}
                        x => out.push_str(&self.to_string_static(s, x)?),
                    }
                }
                Some(Abs::Str(out))
            }
            "at" => {
                let n = to_integer_or_inf(prim_to_number(&arg(0))?.f());
                let k = if n < 0.0 { len + n } else { n };
                Some(if k >= 0.0 && k < len { xs[k as usize].clone() } else { Abs::Undef })
            }
            "reverse" => {
                let mut ys = xs.clone();
                ys.reverse();
                if let Some(HeapObj::Array(a)) = s.heap.get_mut(&recv) {
                    a.elems = ys;
                }
                Some(Abs::Ref(recv))
            }
            "toReversed" => {
                let mut ys = xs.clone();
                ys.reverse();
                Some(new_array(s, ys))
            }
            "fill" => {
                let k = relative(&arg(1), 0.0)? as usize;
                let fin = relative(&arg(2), len)? as usize;
                let mut ys = xs.clone();
                for y in ys.iter_mut().take(fin).skip(k) {
                    *y = arg(0);
                }
                if let Some(HeapObj::Array(a)) = s.heap.get_mut(&recv) {
                    a.elems = ys;
                }
                Some(Abs::Ref(recv))
            }
            "flat" => {
                let depth = match arg(0) {
                    Abs::Undef => 1.0,
                    v => to_integer_or_inf(prim_to_number(&v)?.f()),
                };
                fn flatten(s: &State, out: &mut Vec<Abs>, xs: &[Abs], depth: f64) -> Option<()> {
                    for x in xs {
                        match x {
                            Abs::Ref(r) if depth > 0.0 => match &s.heap[r] {
                                HeapObj::Array(ys) => flatten(s, out, ys, depth - 1.0)?,
                                _ => out.push(x.clone()),
                            },
                            Abs::Dyn(_) if depth > 0.0 => return None, // might be an array
                            _ => out.push(x.clone()),
                        }
                    }
                    Some(())
                }
                let mut out = vec![];
                flatten(s, &mut out, &xs, depth)?;
                Some(new_array(s, out))
            }
            "push" => {
                let mut ys = xs.clone();
                ys.extend(args.iter().cloned());
                let n = ys.len();
                if let Some(HeapObj::Array(a)) = s.heap.get_mut(&recv) {
                    a.elems = ys;
                }
                Some(Abs::Num(JsNum::int(n as i64)))
            }
            // Without a comparator, elements compare as strings (`undefined`
            // last); a stable sort.
            "sort" | "toSorted" if arg(0) == Abs::Undef => {
                let mut keyed: Vec<(Option<String>, Abs)> = Vec::new();
                for x in xs.iter() {
                    let k = match x {
                        Abs::Undef => None,
                        x => Some(self.to_string_static(s, x)?),
                    };
                    keyed.push((k, x.clone()));
                }
                keyed.sort_by(|(a, _), (b, _)| match (a, b) {
                    (None, None) => std::cmp::Ordering::Equal,
                    (None, _) => std::cmp::Ordering::Greater,
                    (_, None) => std::cmp::Ordering::Less,
                    (Some(a), Some(b)) => a.encode_utf16().cmp(b.encode_utf16()),
                });
                let ys: Vec<Abs> = keyed.into_iter().map(|(_, v)| v).collect();
                if m == "sort" {
                    if let Some(HeapObj::Array(a)) = s.heap.get_mut(&recv) {
                    a.elems = ys;
                }
                    Some(Abs::Ref(recv))
                } else {
                    Some(new_array(s, ys))
                }
            }
            _ => None,
        }
    }

    /// A `Map`/`Set` method on the modeled collection at `recv`: the result,
    /// or `None` when a key is dynamic (then the call happens at runtime).
    fn try_collection_method(&self, s: &mut State, kind: &str, m: &str, recv: usize, args: &[Abs], pc: usize) -> Option<Abs> {
        let HeapObj::Builtin { data, .. } = s.heap[&recv].clone() else { return None };
        let stride = collection_stride(kind);
        let arg = |i: usize| args.get(i).cloned().unwrap_or(Abs::Undef);
        let set_data = |s: &mut State, d: BData| {
            if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&recv) {
                *data = d;
            }
        };
        match m {
            "get" => Some(match collection_find(kind, &data.to_vec(), &arg(0))? {
                Some(i) => data[i + 1].clone(),
                None => Abs::Undef,
            }),
            "has" => Some(Abs::Bool(collection_find(kind, &data.to_vec(), &arg(0))?.is_some())),
            "set" | "add" => {
                let k = collection_key(arg(0));
                let mut d = data.clone();
                match collection_find(kind, &d.to_vec(), &k)? {
                    Some(i) => {
                        if kind == "Map" {
                            d.set(i + 1, arg(1));
                        }
                    }
                    None => {
                        d.push(k);
                        if kind == "Map" {
                            d.push(arg(1));
                        }
                        d.push(Abs::Bool(true));
                    }
                }
                set_data(s, d);
                Some(Abs::Ref(recv))
            }
            "delete" => {
                let mut d = data.clone();
                match collection_find(kind, &d.to_vec(), &arg(0))? {
                    Some(i) => {
                        d.set(i + stride - 1, Abs::Bool(false));
                        set_data(s, d);
                        Some(Abs::Bool(true))
                    }
                    None => Some(Abs::Bool(false)),
                }
            }
            "clear" => {
                let mut d = data.clone();
                for i in (0..d.len()).step_by(stride) {
                    d.set(i + stride - 1, Abs::Bool(false));
                }
                set_data(s, d);
                Some(Abs::Undef)
            }
            "keys" | "values" | "entries" => {
                let ik = if kind == "Map" { "MapIterator" } else { "SetIterator" };
                let it = s.alloc(HeapObj::Builtin {
                    kind: ik.into(),
                    data: vec![Abs::Ref(recv), Abs::Num(JsNum::int(0)), Abs::Str(m.into()), Abs::Num(JsNum::int(0))].into(),
                });
                self.creation_pc.borrow_mut().insert(it, pc);
                Some(Abs::Ref(it))
            }
            _ => None,
        }
    }

    /// The compiled pattern of a modeled RegExp (cached), or `None` when this
    /// model cannot run it (an unsupported flag or pattern).
    fn regexp_of(&self, s: &State, re: usize) -> Option<std::rc::Rc<crate::jsregex::Re>> {
        let HeapObj::Builtin { data, .. } = &s.heap[&re] else { return None };
        let (Abs::Str(src), Abs::Str(flags)) = (&data[0], &data[1]) else { return None };
        let key = (src.clone(), flags.clone());
        if let Some(r) = self.regex_cache.borrow().get(&key) {
            return r.clone();
        }
        let r = crate::jsregex::Re::new(src, flags).map(std::rc::Rc::new);
        self.regex_cache.borrow_mut().insert(key, r.clone());
        r
    }

    fn set_last_index(&self, s: &mut State, re: usize, v: usize) {
        if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&re) {
            data.set(2, Abs::Num(JsNum::int(v as i64)));
        }
    }

    /// The match array of `m` over `text` (`index`, `input`, `groups`).
    fn match_array(&self, s: &mut State, rx: &crate::jsregex::Re, m: &crate::jsregex::Match, u: &[u16], text: &str, pc: usize) -> Option<Abs> {
        let piece = |a: usize, b: usize| String::from_utf16(&u[a..b]).ok().map(Abs::Str);
        let mut elems = vec![piece(m.start, m.end)?];
        for c in &m.captures {
            elems.push(match c {
                Some((a, b)) => piece(*a, *b)?,
                None => Abs::Undef,
            });
        }
        let groups = if rx.has_named_groups() {
            let mut props = Vec::new();
            for (i, name) in m.names.iter().enumerate() {
                if !name.is_empty() {
                    props.push(Prop::data(name.clone(), elems[i + 1].clone()));
                }
            }
            // (A match's `groups` object has no prototype.)
            let g = s.alloc(HeapObj::Object { props, proto: Abs::Null, class: ObjClass::Ordinary });
            self.creation_pc.borrow_mut().insert(g, pc);
            Abs::Ref(g)
        } else {
            Abs::Undef
        };
        let arr = s.alloc(HeapObj::Array(ArrayObj {
            elems,
            props: vec![
                Prop::data("index".into(), Abs::Num(JsNum::int(m.start as i64))),
                Prop::data("input".into(), Abs::Str(text.to_string())),
                Prop::data("groups".into(), groups),
            ],
            holes: Default::default(),
        }));
        self.creation_pc.borrow_mut().insert(arr, pc);
        Some(Abs::Ref(arr))
    }

    /// `RegExpBuiltinExec(re, text)`: the match array or `null`, updating
    /// `lastIndex` for a global or sticky pattern. `None` when it cannot be
    /// folded (a dynamic `lastIndex`, an unsupported pattern).
    fn regexp_exec(&self, s: &mut State, re: usize, text: &str, pc: usize) -> Option<Abs> {
        let rx = self.regexp_of(s, re)?;
        let HeapObj::Builtin { data, .. } = &s.heap[&re] else { return None };
        let li = prim_to_number(&data[2])?;
        let li = to_integer_or_inf(li.f()).max(0.0);
        let li = if rx.global || rx.sticky { li } else { 0.0 };
        let u: Vec<u16> = text.encode_utf16().collect();
        let found = if li > u.len() as f64 { None } else { rx.find(&u, li as usize, rx.sticky) };
        match found {
            None => {
                if rx.global || rx.sticky {
                    self.set_last_index(s, re, 0);
                }
                Some(Abs::Null)
            }
            Some(m) => {
                if rx.global || rx.sticky {
                    self.set_last_index(s, re, m.end);
                }
                self.match_array(s, &rx, &m, &u, text, pc)
            }
        }
    }

    /// `String.prototype` methods taking a modeled RegExp (`match`,
    /// `matchAll`, `replace`, `replaceAll`, `split`, `search`) on a static
    /// string, or `None` to make the call at runtime (a function replacement,
    /// a dynamic argument).
    fn try_string_regex_method(&self, s: &mut State, text: &str, method: &str, re: usize, rest: &[Abs], pc: usize) -> Option<Abs> {
        let rx = self.regexp_of(s, re)?;
        let u: Vec<u16> = text.encode_utf16().collect();
        let advance = |i: usize| -> usize {
            // AdvanceStringIndex: a code point in a unicode pattern.
            if rx.unicode_mode() && i + 1 < u.len() && (0xD800..0xDC00).contains(&u[i]) && (0xDC00..0xE000).contains(&u[i + 1]) {
                i + 2
            } else {
                i + 1
            }
        };
        // Every match from position 0 (a global pattern's loop).
        let all = |from: usize| -> Vec<crate::jsregex::Match> {
            let mut out = Vec::new();
            let mut i = from;
            while i <= u.len() {
                match rx.find(&u, i, rx.sticky) {
                    Some(m) => {
                        i = if m.end == m.start { advance(m.end) } else { m.end };
                        out.push(m);
                    }
                    None => break,
                }
            }
            out
        };
        match method {
            "match" if !rx.global => self.regexp_exec(s, re, text, pc),
            "match" => {
                let ms = all(0);
                self.set_last_index(s, re, 0);
                if ms.is_empty() {
                    return Some(Abs::Null);
                }
                let mut elems = Vec::new();
                for m in &ms {
                    elems.push(Abs::Str(String::from_utf16(&u[m.start..m.end]).ok()?));
                }
                let a = s.alloc(HeapObj::Array(ArrayObj::from(elems)));
                self.creation_pc.borrow_mut().insert(a, pc);
                Some(Abs::Ref(a))
            }
            // (On a clone: the RegExp's own `lastIndex` is untouched.)
            "matchAll" if rx.global => {
                let HeapObj::Builtin { data, .. } = &s.heap[&re] else { return None };
                let start = to_integer_or_inf(prim_to_number(&data[2])?.f()).max(0.0) as usize;
                let ms = all(start);
                let mut results = Vec::new();
                for m in &ms {
                    results.push(self.match_array(s, &rx, m, &u, text, pc)?);
                }
                let a = s.alloc(HeapObj::Array(ArrayObj::from(results)));
                self.creation_pc.borrow_mut().insert(a, pc);
                let it = s.alloc(HeapObj::Builtin { kind: "ArrayIterator".into(), data: vec![Abs::Ref(a), Abs::Num(JsNum::int(0))].into() });
                self.creation_pc.borrow_mut().insert(it, pc);
                Some(Abs::Ref(it))
            }
            "replace" | "replaceAll" => {
                if method == "replaceAll" && !rx.global {
                    return None; // a TypeError
                }
                let rep: Vec<u16> = match rest.first() {
                    Some(Abs::Ref(_)) | Some(Abs::Dyn(_)) => return None,
                    Some(v) => self.to_string_static(s, v)?.encode_utf16().collect(),
                    None => "undefined".encode_utf16().collect(),
                };
                let ms = if rx.global {
                    self.set_last_index(s, re, 0);
                    all(0)
                } else {
                    let HeapObj::Builtin { data, .. } = &s.heap[&re] else { return None };
                    let li = if rx.sticky { to_integer_or_inf(prim_to_number(&data[2])?.f()).max(0.0) as usize } else { 0 };
                    let m = if li > u.len() { None } else { rx.find(&u, li, rx.sticky) };
                    if rx.sticky {
                        self.set_last_index(s, re, m.as_ref().map_or(0, |m| m.end));
                    }
                    m.into_iter().collect()
                };
                let mut out: Vec<u16> = Vec::new();
                let mut pos = 0;
                for m in &ms {
                    out.extend_from_slice(&u[pos..m.start]);
                    out.extend(crate::jsregex::substitute(&u, m, &rep, rx.has_named_groups()));
                    pos = m.end;
                }
                out.extend_from_slice(&u[pos..]);
                Some(Abs::Str(String::from_utf16(&out).ok()?))
            }
            "split" => {
                let limit = match rest.first() {
                    None | Some(Abs::Undef) => u32::MAX,
                    Some(v) => prim_to_number(v)?.to_uint32(),
                };
                let pieces = crate::jsregex::split(&rx, &u, limit);
                let mut elems = Vec::new();
                for p in pieces {
                    elems.push(match p {
                        Some(units) => Abs::Str(String::from_utf16(&units).ok()?),
                        None => Abs::Undef,
                    });
                }
                let a = s.alloc(HeapObj::Array(ArrayObj::from(elems)));
                self.creation_pc.borrow_mut().insert(a, pc);
                Some(Abs::Ref(a))
            }
            "search" => {
                // From 0, `lastIndex` restored.
                let m = rx.find(&u, 0, rx.sticky);
                Some(Abs::Num(JsNum::int(m.map_or(-1, |m| m.start as i64))))
            }
            _ => None,
        }
    }

    /// The keys `for..in` visits for a static value: enumerable string keys of
    /// the object and its prototypes, each once (a shadowing property hides
    /// an inherited one even when not enumerable), integer keys first per
    /// object. `None` when part of it is not modeled.
    fn for_in_keys(&self, s: &State, v: &Abs) -> Option<Vec<String>> {
        let mut out: Vec<String> = Vec::new();
        let mut seen: std::collections::HashSet<String> = Default::default();
        let mut cur = match v {
            Abs::Undef | Abs::Null | Abs::Num(_) | Abs::Bool(_) => return Some(vec![]),
            Abs::Str(st) => return Some((0..utf16_len(st)).map(|i| i.to_string()).collect()),
            Abs::Dyn(_) => return None,
            Abs::Ref(a) => *a,
        };
        for _ in 0..10_000 {
            let proto = match &s.heap[&cur] {
                HeapObj::Array(xs) => {
                    // (Holes are not keys; named own properties are not
                    // modeled here.)
                    if !xs.props.is_empty() {
                        return None;
                    }
                    for i in (0..xs.len()).filter(|i| xs.has(*i)) {
                        if seen.insert(i.to_string()) {
                            out.push(i.to_string());
                        }
                    }
                    return Some(out);
                }
                o @ (HeapObj::Object { proto, .. } | HeapObj::Closure { known: true, proto, .. }) => {
                    for p in own_keys_order(o.props().unwrap()) {
                        if seen.insert(p.key.clone()) && p.attrs & ENUMERABLE != 0 {
                            out.push(p.key.clone());
                        }
                    }
                    proto.clone()
                }
                _ => return None,
            };
            match proto {
                // The intrinsic prototypes have no enumerable properties.
                Abs::Undef | Abs::Null => return Some(out),
                Abs::Ref(p) => cur = p,
                _ => return None,
            }
        }
        None
    }

    /// `JSON.stringify` of a static value into `out`; `Some(false)` when the
    /// value serializes to nothing (`undefined`, a function), `None` when it
    /// needs the runtime (a `toJSON` method, a getter, a cycle, a dynamic
    /// part).
    fn json_stringify(&self, s: &State, v: &Abs, out: &mut String, stack: &mut Vec<usize>) -> Option<bool> {
        match v {
            Abs::Null => out.push_str("null"),
            Abs::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Abs::Num(n) => out.push_str(&if n.f().is_finite() { n.to_js_string() } else { "null".to_string() }),
            Abs::Str(st) => json_quote(st, out),
            Abs::Undef => return Some(false),
            Abs::Dyn(_) => return None,
            Abs::Ref(a) => {
                if stack.contains(a) {
                    return None; // a TypeError at runtime
                }
                match &s.heap[a] {
                    HeapObj::Closure { .. } => return Some(false),
                    HeapObj::Builtin { .. } | HeapObj::Generator { .. } | HeapObj::Choice { .. } | HeapObj::Log { .. } => return None,
                    HeapObj::Array(xs) => {
                        // (Arrays have no own `toJSON`; `Array.prototype` has none.)
                        stack.push(*a);
                        out.push('[');
                        for (i, x) in xs.iter().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            if !self.json_stringify(s, x, out, stack)? {
                                out.push_str("null");
                            }
                        }
                        out.push(']');
                        stack.pop();
                    }
                    o @ HeapObj::Object { props, .. } => {
                        if !matches!(lookup_prop(&s.heap, *a, "toJSON"), Found::Missing) {
                            return None;
                        }
                        let _ = o;
                        stack.push(*a);
                        out.push('{');
                        let mut first = true;
                        for p in own_keys_order(props) {
                            if p.attrs & ENUMERABLE == 0 {
                                continue;
                            }
                            let PVal::Data(val) = &p.val else { return None };
                            let mut item = String::new();
                            json_quote(&p.key, &mut item);
                            item.push(':');
                            if self.json_stringify(s, val, &mut item, stack)? {
                                if !first {
                                    out.push(',');
                                }
                                first = false;
                                out.push_str(&item);
                            }
                        }
                        out.push('}');
                        stack.pop();
                    }
                }
            }
        }
        Some(true)
    }

    /// Fold `Object.prototype.<method>` called with receiver `this` and static
    /// arguments, or `None` to make the call at runtime.
    fn try_object_proto_method(&self, s: &State, method: &str, this: &Abs, args: &[Abs]) -> Option<Abs> {
        let key = || -> Option<String> {
            match args.first().unwrap_or(&Abs::Undef) {
                Abs::Ref(_) | Abs::Dyn(_) => None,
                Abs::Num(n) => Some(n.to_js_string()),
                Abs::Str(k) => Some(k.clone()),
                Abs::Bool(b) => Some(b.to_string()),
                Abs::Undef => Some("undefined".into()),
                Abs::Null => Some("null".into()),
            }
        };
        let addr = match this {
            Abs::Ref(a) => *a,
            _ => return None,
        };
        let obj = &s.heap[&addr];
        match method {
            "hasOwnProperty" | "propertyIsEnumerable" => {
                let k = key()?;
                let enumerable = method == "propertyIsEnumerable";
                match obj {
                    HeapObj::Object { .. } | HeapObj::Closure { .. } => {
                        if matches!(obj, HeapObj::Closure { known: false, .. })
                            || matches!(obj, HeapObj::Closure { .. }) && matches!(k.as_str(), "name" | "length" | "prototype")
                        {
                            return None;
                        }
                        Some(Abs::Bool(obj.own(&k).is_some_and(|p| !enumerable || p.attrs & ENUMERABLE != 0)))
                    }
                    HeapObj::Array(xs) => {
                        if k == "length" {
                            return Some(Abs::Bool(!enumerable));
                        }
                        // A hole and a present `undefined` look the same here.
                        match JsNum::parse(&k).as_index().filter(|i| JsNum::int(*i as i64).to_js_string() == k) {
                            Some(i) if i >= xs.len() => Some(Abs::Bool(false)),
                            Some(i) if xs[i] != Abs::Undef => Some(Abs::Bool(true)),
                            Some(_) => None,
                            None => Some(Abs::Bool(false)),
                        }
                    }
                    HeapObj::Builtin { .. } | HeapObj::Generator { .. } | HeapObj::Choice { .. } | HeapObj::Log { .. } => None,
                }
            }
            "isPrototypeOf" => {
                let Abs::Ref(mut cur) = args.first()?.clone() else {
                    return match args.first()? {
                        Abs::Dyn(_) => None,
                        _ => Some(Abs::Bool(false)),
                    };
                };
                for _ in 0..10_000 {
                    let proto = match &s.heap[&cur] {
                        HeapObj::Object { proto, .. } | HeapObj::Closure { proto, .. } => proto.clone(),
                        _ => return None,
                    };
                    match proto {
                        Abs::Ref(p) if p == addr => return Some(Abs::Bool(true)),
                        Abs::Ref(p) => cur = p,
                        Abs::Null => return Some(Abs::Bool(false)),
                        Abs::Dyn(_) => return None, // an escaped prototype
                        // An intrinsic prototype is not a modeled object.
                        _ => return Some(Abs::Bool(false)),
                    }
                }
                None
            }
            "toString" => match obj {
                HeapObj::Generator { .. } => Some(Abs::Str("[object Generator]".into())),
                HeapObj::Array(_) => Some(Abs::Str("[object Array]".into())),
                HeapObj::Closure { .. } => Some(Abs::Str("[object Function]".into())),
                // (`Symbol.toStringTag` is not modeled; a modeled object has none.)
                HeapObj::Object { class: ObjClass::Arguments { .. }, .. } => Some(Abs::Str("[object Arguments]".into())),
                HeapObj::Object { .. } => Some(Abs::Str("[object Object]".into())),
                HeapObj::Builtin { .. } | HeapObj::Choice { .. } | HeapObj::Log { .. } => None,
            },
            "valueOf" => Some(this.clone()),
            _ => None,
        }
    }

    /// Before runtime code runs that may change top-level function objects
    /// (`fids`), hand what this specialization knows about them to the
    /// runtime: a function object with properties is materialized onto its
    /// residual function (and its modeled objects escape), and every one of
    /// them becomes `known: false` from here on (calls still inline; property
    /// accesses happen at runtime).
    /// After top-level function `fid`'s object escaped: its object from
    /// now on, one whose code is known (calls inline) and whose properties
    /// are the runtime's.
    fn refresh_fn(&self, s: &mut State, fid: usize) -> Abs {
        let fresh = self.fresh_fn_object(s, fid);
        s.fns.insert(fid, fresh.clone());
        fresh
    }

    /// The program's one object of function `fid` (capture-free), once it
    /// escaped: one whose code is known and whose properties are the
    /// runtime's, materialized as that same object.
    fn fresh_fn_object(&self, s: &mut State, fid: usize) -> Abs {
        let mut obj = HeapObj::closure(fid, Vec::new());
        if let HeapObj::Closure { known, once, .. } = &mut obj {
            *known = false;
            *once = true;
        }
        let fresh = s.alloc(obj);
        self.creation_pc.borrow_mut().insert(fresh, self.code.len() + 2 * fid);
        Abs::Ref(fresh)
    }

    fn forget_fns(&self, s: &mut State, fids: &[usize], out: &mut Vec<Op>) {
        for &fid in fids {
            // Runtime code can read or change a top-level function's object
            // only once it has been materialized somewhere (any property
            // access to it in residual code materializes it first). Until
            // then this specialization's view of it stays exact.
            if !self.exposed_fns.borrow().contains(&fid) {
                continue;
            }
            let Some(Abs::Ref(addr)) = s.fns.get(&fid).cloned() else { continue };
            let (has_props, known) = match &s.heap[&addr] {
                HeapObj::Closure { props, proto, known, .. } => (!props.is_empty() || *proto != INTRINSIC_PROTO, *known),
                _ => continue,
            };
            if !known {
                continue;
            }
            if has_props {
                self.escape(s, addr, &mut std::collections::HashSet::new(), out);
                self.refresh_fn(s, fid);
            } else if let Some(HeapObj::Closure { known, .. }) = s.heap.get_mut(&addr) {
                *known = false;
            }
        }
    }

    /// Can two states at the same point merge by a forward join (see
    /// `join_generalize`)? A cheap test first: the same activations (functions
    /// and pcs), no active `try`, and every local and stack value equal, or a
    /// modeled object in one where the other has it escaped (the object's
    /// escape variable). Then the real test: weakening each toward the other
    /// reaches the same key.
    fn join_mergeable(&self, a: &State, b: &State) -> bool {
        if a.frames.len() != b.frames.len() || a.frames.iter().zip(b.frames.iter()).any(|(fa, fb)| fa.func != fb.func || fa.pc != fb.pc) {
            return false;
        }
        // (With the same pending joins, each way to merge below needs every
        // local and stack value the same, or a modeled object in one where
        // the other has it escaped: a cheap test first.)
        let compat = |x: &Abs, y: &Abs| {
            x == y
                || matches!((x, y), (Abs::Ref(r), Abs::Dyn(RExpr::Var(v))) | (Abs::Dyn(RExpr::Var(v)), Abs::Ref(r)) if *v == Js::escape_var(*r))
        };
        if a.pending_joins == b.pending_joins
            && a.frames.iter().zip(b.frames.iter()).any(|(fa, fb)| {
                fa.locals.len() != fb.locals.len()
                    || fa.ostack.len() != fb.ostack.len()
                    || !fa.locals.iter().zip(fb.locals.iter()).all(|(x, y)| compat(x, y))
                    || !fa.ostack.iter().zip(fb.ostack.iter()).all(|(x, y)| compat(x, y))
            })
        {
            return false;
        }
        // (Two paths that differ only in what they know merge by keeping
        // the facts both hold: see `generalize`.)
        if same_but_facts(a, b) {
            return true;
        }
        // (A path that starts at the join has not yet merged the slots of the
        // `if` it leaves, which happens at its block's entry: merge them
        // first, as the path that jumped here did.)
        let (ja, jb);
        let unjoined = a.pending_joins != b.pending_joins;
        let (a, b) = if unjoined {
            let joined = |st: &State| {
                let mut st = st.clone();
                let pc = st.top().pc;
                self.consume_pending_joins(&mut st, pc, &mut Vec::new());
                st
            };
            ja = joined(a);
            jb = joined(b);
            (&ja, &jb)
        } else {
            (a, b)
        };
        if !a.handlers.is_empty() || !b.handlers.is_empty() || a.pending_joins != b.pending_joins {
            return false;
        }
        // (The same state once both have merged the `if`'s slots: mergeable.)
        if a == b {
            return unjoined;
        }
        for (fa, fb) in a.frames.iter().zip(b.frames.iter()) {
            if fa.locals.len() != fb.locals.len() || fa.ostack.len() != fb.ostack.len() {
                return false;
            }
            if !fa.locals.iter().zip(fb.locals.iter()).all(|(x, y)| compat(x, y)) || !fa.ostack.iter().zip(fb.ostack.iter()).all(|(x, y)| compat(x, y)) {
                return false;
            }
        }
        // A global both know must be the same, as a local must: two different
        // known values are two different states (two iterations of a script's
        // loop counting in a global), not a path on which runtime code may
        // have changed it. (The arms of an `if` that assign a global stop
        // tracking it at their join: see `PendingJoin::globals`.)
        for (k, (va, _)) in a.globals.iter() {
            if let Some((vb, _)) = b.globals.get(k) {
                if !compat(va, vb) {
                    return false;
                }
            }
        }
        // (A dry run: the weakening's ops are discarded, and the side tables
        // it records into are restored.)
        let saved_materialized = self.materialized_fids.borrow().clone();
        let saved_shared = self.shared_fn_objects.borrow().clone();
        let mut scratch = Vec::new();
        let ga = self.join_generalize(b, a, &mut scratch);
        let gb = self.join_generalize(a, b, &mut scratch);
        *self.materialized_fids.borrow_mut() = saved_materialized;
        *self.shared_fn_objects.borrow_mut() = saved_shared;
        let (ca, cb) = (canonicalize_state(&ga), canonicalize_state(&gb));
        if env_flag!("JOIN_DEBUG") && ca != cb {
            eprintln!("[JOIN-MISS]\n  A={:?}\n  B={:?}", ca, cb);
        }
        ca == cb
    }

    /// Weaken `from` toward `seen` at a forward join (two paths reaching one
    /// point): what runtime code may have done on `seen`'s path happens on
    /// `from`'s too, with its residual ops in `out`. Objects `seen` escaped
    /// escape here (each into its escape variable, as there), top-level
    /// function objects `seen` forgot are forgotten, and the tracked globals
    /// are written out and forgotten when the two differ. Locals are left
    /// alone: states that differ in them do not merge this way.
    /// A tracked global the two disagree about (one does not track it, or
    /// tracks another value) is written out and no longer tracked; one both
    /// track with the same value but only this path has yet to write is
    /// written out.
    fn join_generalize(&self, seen: &State, from: &State, out: &mut Vec<Op>) -> State {
        let n0 = out.len();
        let mut g = from.clone();
        let pc = g.top().pc;
        self.consume_pending_joins(&mut g, pc, out);
        let addrs: Vec<usize> = seen.escaped.iter().filter(|a| !g.escaped.contains(a) && g.heap.contains_key(a)).copied().collect();
        for a in addrs {
            if g.heap.contains_key(&a) && !g.escaped.contains(&a) {
                self.escape(&mut g, a, &mut std::collections::HashSet::new(), out);
            }
        }
        let known = |st: &State, fid: usize| match st.fns.get(&fid) {
            Some(Abs::Ref(a)) => matches!(st.heap.get(a), Some(HeapObj::Closure { known: true, .. })),
            _ => false,
        };
        let forgotten: Vec<usize> = g.fns.keys().copied().filter(|&fid| known(&g, fid) && !known(seen, fid)).collect();
        if !forgotten.is_empty() {
            self.forget_fns(&mut g, &forgotten, out);
        }
        let names: Vec<String> = g.globals.keys().cloned().collect();
        for name in names {
            let (v, dirty) = g.globals.get(&name).cloned().unwrap();
            match seen.globals.get(&name) {
                Some((sv, sdirty)) if *sv == v => {
                    if dirty && !sdirty {
                        self.write_global(&mut g, &name, out);
                    }
                }
                _ => {
                    if dirty {
                        self.write_global(&mut g, &name, out);
                    }
                    g.globals.remove(&name);
                }
            }
        }
        self.merge_facts(seen, &mut g, &out[n0..]);
        g.gc();
        g
    }

    /// Write every dirty tracked global out at runtime (in assignment order of
    /// names), keeping them known (`forget` false: the end of the program) or
    /// forgetting all of them (`forget` true: runtime code runs next and may
    /// read or change any global).
    fn sync_globals(&self, s: &mut State, forget: bool, out: &mut Vec<Op>) {
        if s.globals.is_empty() {
            return;
        }
        let names: Vec<String> = s.globals.iter().filter(|(_, (_, d))| *d).map(|(k, _)| k.clone()).collect();
        for name in names {
            self.write_global(s, &name, out);
        }
        if forget {
            s.globals = im::OrdMap::new();
        }
    }

    /// Write the tracked global `name`'s value out at runtime (it stays
    /// tracked, as written: a primitive keeps its static value, an object is
    /// its runtime variable from now on).
    fn write_global(&self, s: &mut State, name: &str, out: &mut Vec<Op>) {
        let v = s.globals.get(name).unwrap().0.clone();
        // (The program's one object of a function, a top-level one or a
        // capture-free one made once: its code stays known.)
        let top_fn = match &v {
            Abs::Ref(a) => match s.heap.get(a) {
                Some(HeapObj::Closure { fid, captured, once, .. }) => {
                    let top_level = self.creation_pc.borrow().get(a).is_some_and(|pc| *pc >= self.code.len());
                    let shared = *once && captured.is_empty() && self.shared_fn_objects.borrow().get(fid).is_none_or(|x| x == a);
                    (top_level || shared).then_some(*fid)
                }
                _ => None,
            },
            _ => None,
        };
        let mut escaped = std::collections::HashSet::new();
        let expr = self.operand_rexpr(s, &v, &mut escaped, out);
        self.freeze_readers(s, 0, out, &|e| matches!(e, RExpr::Global(n) if n == name));
        out.push(Op::AssignGlobal { name: name.to_string(), expr: expr.clone() });
        let was_fns = top_fn.is_some_and(|fid| s.fns.get(&fid) == Some(&Abs::Dyn(expr.clone())) || s.fns.get(&fid) == Some(&v));
        let kept = match (v, top_fn) {
            (_, Some(fid)) if was_fns => self.refresh_fn(s, fid),
            (_, Some(fid)) => self.fresh_fn_object(s, fid),
            (Abs::Ref(_) | Abs::Dyn(_), None) => Abs::Dyn(expr),
            (prim, None) => prim,
        };
        s.globals.insert(name.to_string(), (kept, false));
    }

    /// The top-level functions runtime code may have changed once an opaque
    /// call (or, with `accessors`, a runtime property access) returns: those
    /// reachable from any closure materialized so far.
    fn runtime_reachable_fns(&self, accessors: bool) -> Vec<usize> {
        if accessors && !self.escaped_accessors.get() {
            return Vec::new();
        }
        let mut out = std::collections::BTreeSet::new();
        for &f in self.materialized_fids.borrow().iter() {
            out.extend(self.fn_reach[f].iter().copied());
        }
        out.into_iter().collect()
    }

    /// JS `ToPropertyKey` of a static key: a primitive's string form, or a
    /// modeled object's static string form. `None` when it needs runtime work.
    fn prop_key_static(&self, s: &State, key: &Abs) -> Option<String> {
        match key {
            Abs::Dyn(_) => None,
            Abs::Ref(_) => self.to_string_static(s, key),
            other => self.to_string_static(s, other),
        }
    }

    /// Define a property at runtime on the object on top of the stack:
    /// `Object.defineProperty(obj, key, {fields})`. The object escapes.
    fn residual_define(&self, s: &mut State, pc: usize, key: Abs, fields: Vec<(String, Abs)>, out: &mut Vec<Op>) {
        self.forbid_residual_in_try(s, "a property definition");
        let obj = s.top().ostack.last().cloned().unwrap();
        let mut escaped = std::collections::HashSet::new();
        let obj_r = self.operand_rexpr(s, &obj, &mut escaped, out);
        let key_r = self.operand_rexpr(s, &key, &mut escaped, out);
        let fields_r: Vec<(String, RExpr)> =
            fields.into_iter().map(|(k, v)| (k, self.operand_rexpr(s, &v, &mut escaped, out))).collect();
        let desc = self.aux_var(6, pc, 0);
        out.push(Op::NewObject { dst: desc, fields: fields_r });
        let define = RExpr::Get(Box::new(RExpr::Global("Object".into())), "defineProperty".into());
        out.push(Op::Eval {
            dst: self.aux_var(7, pc, 0),
            expr: RExpr::Call(Box::new(define), vec![obj_r.clone(), key_r, RExpr::Var(desc)]),
        });
        *s.top_mut().ostack.last_mut().unwrap() = Abs::Dyn(obj_r);
    }

    /// The (key, value) pairs object spread copies from `src` (its own
    /// enumerable properties, in property order), when known statically:
    /// `None` if any must be computed at runtime (a getter, a dynamic value
    /// source, an array hole).
    fn copyable_props(&self, s: &State, src: &Abs) -> Option<Vec<(String, Abs)>> {
        match src {
            Abs::Undef | Abs::Null | Abs::Num(_) | Abs::Bool(_) => Some(vec![]),
            Abs::Str(st) => {
                let mut out = vec![];
                for (i, c) in st.chars().enumerate() {
                    if c.len_utf16() != 1 {
                        return None;
                    }
                    out.push((i.to_string(), Abs::Str(c.to_string())));
                }
                Some(out)
            }
            Abs::Ref(a) => match &s.heap[a] {
                HeapObj::Array(xs) => {
                    // A hole is skipped, a present `undefined` copied.
                    if !xs.props.is_empty() {
                        return None;
                    }
                    Some(xs.iter().enumerate().filter(|(i, _)| xs.has(*i)).map(|(i, x)| (i.to_string(), x.clone())).collect())
                }
                HeapObj::Closure { known: false, .. } | HeapObj::Builtin { .. } => None,
                o => {
                    let mut out = vec![];
                    for p in own_keys_order(o.props().unwrap()) {
                        if p.attrs & ENUMERABLE == 0 {
                            continue;
                        }
                        match &p.val {
                            PVal::Data(v) => out.push((p.key.clone(), v.clone())),
                            PVal::Accessor { .. } => return None,
                        }
                    }
                    Some(out)
                }
            },
            Abs::Dyn(_) => None,
        }
    }

    /// `super(args)`: run the parent constructor as a `[[Construct]]` with the
    /// current `new.target`; its result becomes this frame's `this`. A modeled
    /// base-class parent gets a fresh object whose prototype is
    /// `new.target.prototype`; a derived parent binds it with its own `super`.
    fn super_call(&self, s: &mut State, parent: Abs, args: Vec<Abs>, pc: usize, out: &mut Vec<Op>) -> Step<Js> {
        // (React's `Component` in a class a first render mounts: its model.)
        if let Some(step) = self.react.as_ref().and_then(|_| self.react_super(s, &parent, &args, pc, out)) {
            return step;
        }
        let nt = s.top().new_target.clone();
        if let (Abs::Ref(paddr), Abs::Ref(ntaddr)) = (&parent, &*nt) {
            let (paddr, ntaddr) = (*paddr, *ntaddr);
            if let HeapObj::Closure { fid, known: true, .. } = &s.heap[&paddr] {
                let kind = self.fn_kinds[*fid];
                let nargs = args.len();
                match kind {
                    FnKind::ClassCtor { derived: true } => {
                        s.top_mut().ostack.push(parent.clone());
                        s.top_mut().ostack.extend(args);
                        return self.do_call(s, nargs, pc, out, Abs::Undef, RetMode::SuperConstruct, (*nt).clone());
                    }
                    FnKind::Normal | FnKind::ClassCtor { derived: false } => {
                        self.ensure_prototype(s, ntaddr);
                        let proto = match lookup_prop(&s.heap, ntaddr, "prototype") {
                            Found::Data(p @ (Abs::Ref(_) | Abs::Dyn(_))) => p,
                            Found::Unknown => {
                                let mut escaped = std::collections::HashSet::new();
                                let nt_r = self.operand_rexpr(s, &nt, &mut escaped, out);
                                let t = self.aux_var(11, pc, 0);
                                self.emit_temp(s, t, RExpr::Get(Box::new(nt_r), "prototype".into()), pc, out);
                                Abs::Dyn(RExpr::Var(t))
                            }
                            _ => INTRINSIC_PROTO,
                        };
                        let obj = s.alloc(HeapObj::Object { props: Vec::new(), proto, class: ObjClass::Ordinary });
                        self.creation_pc.borrow_mut().insert(obj, pc);
                        let nt = s.top().new_target.clone();
                        s.top_mut().ostack.push(parent.clone());
                        s.top_mut().ostack.extend(args);
                        return self.do_call(s, nargs, pc, out, Abs::Ref(obj), RetMode::SuperConstruct, (*nt).clone());
                    }
                    _ => {}
                }
            }
        }
        // A runtime parent (a built-in like `Error`, or one not modeled):
        // `Reflect.construct(parent, args, new.target)`.
        let mut escaped = std::collections::HashSet::new();
        let arg_rs: Vec<RExpr> = args.iter().map(|a| self.operand_rexpr(s, a, &mut escaped, out)).collect();
        let arr = self.aux_var(12, pc, 0);
        out.push(Op::NewArray { dst: arr, elems: arg_rs });
        self.runtime_super(s, parent, RExpr::Var(arr), pc, out)
    }

    /// `super(...)` at runtime: `this = Reflect.construct(parent, args, new.target)`.
    fn runtime_super(&self, s: &mut State, parent: Abs, args_r: RExpr, pc: usize, out: &mut Vec<Op>) -> Step<Js> {
        self.sync_globals(s, true, out);
        self.forbid_residual_in_try(s, "a runtime super call");
        self.freeze_before_opaque_call(s, pc, out);
        let fids = self.runtime_reachable_fns(false);
        self.forget_fns(s, &fids, out);
        let mut escaped = std::collections::HashSet::new();
        let parent_r = self.operand_rexpr(s, &parent, &mut escaped, out);
        let nt = s.top().new_target.clone();
        let nt_r = self.operand_rexpr(s, &nt, &mut escaped, out);
        let construct = RExpr::Get(Box::new(RExpr::Global("Reflect".into())), "construct".into());
        let dst = Js::opaque_call_var(pc);
        self.emit_temp(s, dst, RExpr::Call(Box::new(construct), vec![parent_r, args_r, nt_r]), pc, out);
        s.top_mut().pc += 1;
        let this = Abs::Dyn(RExpr::Var(dst));
        s.top_mut().this = this.clone();
        s.top_mut().ostack.push(this);
        Step::Continue
    }

    /// One step of a modeled iterator: a fresh `{value, done}` object, or
    /// `None` when the iterated value is no longer modeled (the caller then
    /// makes the call at runtime, which materializes the iterator).
    fn iterator_step(&self, s: &mut State, it: usize, pc: usize, out: &mut Vec<Op>) -> Option<Abs> {
        let _ = out;
        let HeapObj::Builtin { kind, data } = s.heap[&it].clone() else { return None };
        let (value, done) = match kind.as_str() {
            "ArrayIterator" => {
                let Abs::Num(i) = data[1] else { return None };
                let i = i.as_i64()?;
                if i < 0 {
                    (Abs::Undef, true)
                } else {
                    let Abs::Ref(arr) = &data[0] else { return None };
                    // (An array, or a typed array: its elements.)
                    let xs: Vec<Abs> = match &s.heap[arr] {
                        HeapObj::Array(xs) => xs.elems.clone(),
                        HeapObj::Object { .. } => array_like_elems(&s.heap, *arr)?,
                        HeapObj::Builtin { kind, .. } if kind == "TypedArray" => {
                            let (_, buf, off, len) = ta_view(&s.heap, *arr)?;
                            let HeapObj::Builtin { data: bd, .. } = &s.heap[&buf] else { return None };
                            bd.slice(1 + off..1 + off + len)
                        }
                        _ => return None,
                    };
                    if (i as usize) < xs.len() {
                        let v = xs[i as usize].clone();
                        if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&it) {
                            data.set(1, Abs::Num(JsNum::int(i + 1)));
                        }
                        (v, false)
                    } else {
                        if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&it) {
                            data.set(1, Abs::Num(JsNum::int(-1))); // exhausted for good
                        }
                        (Abs::Undef, true)
                    }
                }
            }
            "StringIterator" => {
                let (Abs::Str(st), Abs::Num(i), Abs::Num(n)) = (&data[0], &data[1], &data[2]) else { return None };
                let i = i.as_index()?;
                let n = n.as_i64()?;
                // `i` is a UTF-16 index; iteration is by code point.
                let mut pos = 0;
                let mut found = None;
                for c in st.chars() {
                    if pos == i {
                        found = Some(c);
                        break;
                    }
                    pos += c.len_utf16();
                }
                match found {
                    Some(c) => {
                        if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&it) {
                            data.set(1, Abs::Num(JsNum::int((i + c.len_utf16()) as i64)));
                            data.set(2, Abs::Num(JsNum::int(n + 1)));
                        }
                        (Abs::Str(c.to_string()), false)
                    }
                    None => (Abs::Undef, true),
                }
            }
            "MapIterator" | "SetIterator" => {
                let (Abs::Ref(c), Abs::Num(i), Abs::Str(mode), Abs::Num(n)) = (&data[0], &data[1], &data[2], &data[3]) else {
                    return None;
                };
                let HeapObj::Builtin { kind: ck, data: cd } = &s.heap[c] else { return None };
                let stride = collection_stride(ck);
                let mut i = i.as_index()?;
                // Skip deleted entries.
                while i < cd.len() && cd[i + stride - 1] != Abs::Bool(true) {
                    i += stride;
                }
                if i >= cd.len() {
                    if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&it) {
                        data.set(1, Abs::Num(JsNum::int(i as i64)));
                    }
                    (Abs::Undef, true)
                } else {
                    let (k, v) = if ck == "Map" { (cd[i].clone(), cd[i + 1].clone()) } else { (cd[i].clone(), cd[i].clone()) };
                    let n = n.as_i64()?;
                    let value = match mode.as_str() {
                        "keys" => k,
                        "values" => v,
                        _ => {
                            let pair = s.alloc(HeapObj::Array(ArrayObj::from(vec![k, v])));
                            self.creation_pc.borrow_mut().insert(pair, pc);
                            Abs::Ref(pair)
                        }
                    };
                    if let Some(HeapObj::Builtin { data, .. }) = s.heap.get_mut(&it) {
                        data.set(1, Abs::Num(JsNum::int((i + stride) as i64)));
                        data.set(3, Abs::Num(JsNum::int(n + 1)));
                    }
                    (value, false)
                }
            }
            _ => return None,
        };
        let r = s.alloc(HeapObj::object(vec![
            Prop::data("value".into(), value),
            Prop::data("done".into(), Abs::Bool(done)),
        ]));
        self.creation_pc.borrow_mut().insert(r, pc);
        Some(Abs::Ref(r))
    }

    /// The ops that rebuild a modeled iterator at runtime into `dst`: a fresh
    /// iterator over the (materialized) iterated value, advanced as far as
    /// this one has been. `data_r` are the materialized `data` children.
    fn iterator_rebuild(&self, dst: usize, addr: usize, kind: &str, data: &[Abs], data_r: &[RExpr]) -> Vec<Op> {
        let key = RExpr::Get(Box::new(RExpr::Global("Symbol".into())), "iterator".into());
        let (source, steps) = match kind {
            "ArrayIterator" => match data[1] {
                // An exhausted array iterator behaves like an empty one.
                Abs::Num(i) if i.as_i64() == Some(-1) => (RExpr::Var(self.aux_var(15, addr, 0)), 0),
                Abs::Num(i) => (data_r[0].clone(), i.as_i64().unwrap_or(0)),
                _ => (data_r[0].clone(), 0),
            },
            "StringIterator" => (data_r[0].clone(), match data[2] { Abs::Num(n) => n.as_i64().unwrap_or(0), _ => 0 }),
            "MapIterator" | "SetIterator" => {
                // `collection.entries()` / `.keys()` / `.values()`, advanced.
                let Abs::Str(mode) = &data[2] else { panic!("malformed collection iterator") };
                let steps = match data[3] { Abs::Num(n) => n.as_i64().unwrap_or(0), _ => 0 };
                let mut ops = Vec::new();
                ops.push(Op::Eval {
                    dst,
                    expr: RExpr::Call(Box::new(RExpr::Get(Box::new(data_r[0].clone()), mode.clone())), vec![]),
                });
                for k in 0..steps {
                    ops.push(Op::Eval {
                        dst: self.aux_var(13, addr, k as usize),
                        expr: RExpr::Call(Box::new(RExpr::Get(Box::new(RExpr::Var(dst)), "next".into())), vec![]),
                    });
                }
                return ops;
            }
            _ => panic!("not an iterator kind: {kind}"),
        };
        let mut ops = Vec::new();
        if let RExpr::Var(v) = &source {
            if *v == self.aux_var(15, addr, 0) {
                ops.push(Op::NewArray { dst: *v, elems: vec![] });
            }
        }
        ops.push(Op::Eval { dst, expr: RExpr::Call(Box::new(RExpr::Index(Box::new(source), Box::new(key))), vec![]) });
        for k in 0..steps {
            ops.push(Op::Eval {
                dst: self.aux_var(13, addr, k as usize),
                expr: RExpr::Call(Box::new(RExpr::Get(Box::new(RExpr::Var(dst)), "next".into())), vec![]),
            });
        }
        ops
    }

    /// Does converting `v` to a primitive run the program's own code (an
    /// object whose `valueOf` or `toString`, own or inherited from a modeled
    /// prototype, is a modeled function; an array with such an element), or
    /// may it (a runtime value certainly an object: an escaped one)?
    fn user_conversion(&self, s: &State, v: &Abs) -> bool {
        fn rec(s: &State, addr: usize, seen: &mut std::collections::HashSet<usize>) -> bool {
            if !seen.insert(addr) {
                return false;
            }
            match &s.heap[&addr] {
                HeapObj::Array(elems) => elems.iter().any(|e| matches!(e, Abs::Ref(a) if rec(s, *a, seen))),
                HeapObj::Object { .. } | HeapObj::Closure { .. } => ["valueOf", "toString"]
                    .iter()
                    .any(|k| matches!(lookup_prop(&s.heap, addr, k), Found::Data(_) | Found::Accessor { .. })),
                _ => false,
            }
        }
        match v {
            Abs::Ref(addr) => rec(s, *addr, &mut std::collections::HashSet::new()),
            Abs::Dyn(e) => self.known_object(e),
            _ => false,
        }
    }

    /// Evaluate `expr`, which runs runtime code (a conversion calling the
    /// program's own method), in program order as a runtime call does; its
    /// value is a fresh temp.
    fn runtime_eval(&self, s: &mut State, expr: RExpr, pc: usize, out: &mut Vec<Op>) -> Abs {
        self.sync_globals(s, true, out);
        self.forbid_residual_in_try(s, "a conversion running the program's code");
        self.freeze_before_opaque_call(s, pc, out);
        let fids = self.runtime_reachable_fns(false);
        self.forget_fns(s, &fids, out);
        let dst = Js::opaque_call_var(pc);
        self.emit_temp(s, dst, expr, pc, out);
        Abs::Dyn(RExpr::Var(dst))
    }

    /// Emit a call of a runtime callee in program order (freezing what it may
    /// change first); its value is a fresh temp.
    fn runtime_call(&self, s: &mut State, callee: RExpr, args: Vec<RExpr>, pc: usize, out: &mut Vec<Op>) -> Abs {
        self.sync_globals(s, true, out);
        self.forbid_residual_in_try(s, "an unmodeled call");
        self.freeze_before_opaque_call(s, pc, out);
        let fids = self.runtime_reachable_fns(false);
        self.forget_fns(s, &fids, out);
        let dst = Js::opaque_call_var(pc);
        self.emit_temp(s, dst, RExpr::Call(Box::new(callee), args), pc, out);
        Abs::Dyn(RExpr::Var(dst))
    }

    /// `new callee(args)` for a modeled constructor: the step that runs it, or
    /// the operands back when the constructor is not modeled.
    fn try_construct(
        &self,
        s: &mut State,
        callee: Abs,
        args: Vec<Abs>,
        pc: usize,
        out: &mut Vec<Op>,
    ) -> Result<Step<Js>, (Abs, Vec<Abs>)> {
        let nargs = args.len();
                // `new F(args)` of a modeled constructor (a `function` or a base
                // class): allocate `this` with `F.prototype` as its prototype
                // and call `F` on it; the result is `this` unless `F` returns
                // an object (`RetMode::Construct`). The call itself is an
                // ordinary call (inlined, or a residual function call).
                if let Abs::Ref(addr) = &callee {
                    let addr = *addr;
                    if let HeapObj::Closure { fid, .. } = &s.heap[&addr] {
                        // A derived class's `this` is bound by `super(...)`,
                        // which allocates it from `new.target`.
                        if self.fn_kinds[*fid] == (FnKind::ClassCtor { derived: true }) {
                            let callee_v = callee.clone();
                            s.top_mut().ostack.push(callee);
                            s.top_mut().ostack.extend(args);
                            return Ok(self.do_call(s, nargs, pc, out, Abs::Undef, RetMode::Construct, callee_v));
                        }
                        if matches!(self.fn_kinds[*fid], FnKind::Normal | FnKind::ClassCtor { derived: false }) {
                            let fid = *fid;
                            self.ensure_prototype(s, addr);
                            let proto = match lookup_prop(&s.heap, addr, "prototype") {
                                Found::Data(p @ (Abs::Ref(_) | Abs::Dyn(_))) => p,
                                // A function whose properties are not known
                                // here: its runtime `prototype`, read now.
                                Found::Unknown => {
                                    // A runtime read of the function's
                                    // properties: it is exposed.
                                    self.exposed_fns.borrow_mut().insert(fid);
                                    let rfid = self.residual_fn_for(fid);
                                    let t = self.aux_var(5, pc, 0);
                                    let get = RExpr::Get(
                                        Box::new(RExpr::FnRef { rfid, caps: vec![] }),
                                        "prototype".to_string(),
                                    );
                                    self.emit_temp(s, t, get, pc, out);
                                    Abs::Dyn(RExpr::Var(t))
                                }
                                _ => INTRINSIC_PROTO,
                            };
                            let obj = s.alloc(HeapObj::Object { props: Vec::new(), proto, class: ObjClass::Ordinary });
                            self.creation_pc.borrow_mut().insert(obj, pc);
                            let callee_v = callee.clone();
                            s.top_mut().ostack.push(callee);
                            s.top_mut().ostack.extend(args);
                            return Ok(self.do_call(s, nargs, pc, out, Abs::Ref(obj), RetMode::Construct, callee_v));
                        }
                    }
                }
        Err((callee, args))
    }

    /// `throw v`: transfer to the nearest handler (unwinding inlined frames,
    /// restoring that frame's operand stack, binding the exception) as
    /// ordinary control flow, or, with none on this path, an uncaught throw.
    fn do_throw(&self, s: &mut State, v: Abs, out: &mut Vec<Op>) -> Step<Js> {
        match s.handlers.pop() {
            Some(h) => {
                s.frames.truncate(h.frame_depth);
                let f = s.frames.last_mut().unwrap();
                f.ostack.truncate(h.ostack_depth);
                if let Some(slot) = h.exc_slot {
                    f.locals[slot] = v;
                }
                f.pc = h.catch_pc;
                Step::Continue
            }
            None => {
                let mut v = v;
                if !s.globals.is_empty() {
                    s.top_mut().ostack.push(v);
                    self.sync_globals(s, false, out);
                    v = s.top_mut().ostack.pop().unwrap();
                }
                let heap = s.heap.clone();
                let r = self.materialize_value(&v, &heap, out);
                out.push(Op::Throw(r));
                Step::Halt
            }
        }
    }

    /// A fresh `{value, done}` iterator result object.
    fn iter_result(&self, s: &mut State, value: Abs, done: bool, pc: usize) -> Abs {
        let r = s.alloc(HeapObj::object(vec![Prop::data("value".into(), value), Prop::data("done".into(), Abs::Bool(done))]));
        self.creation_pc.borrow_mut().insert(r, pc);
        Abs::Ref(r)
    }

    /// Hand a call's result `v` to the caller per `ret` (a call that completed
    /// without pushing a frame: residual or opaque).
    fn finish_call(&self, s: &mut State, v: Abs, this: Abs, ret: RetMode, pc: usize, out: &mut Vec<Op>) {
        match ret {
            RetMode::Value => s.top_mut().ostack.push(v),
            RetMode::Discard => {}
            RetMode::Construct => {
                // `this` may have escaped into the call: re-read it as such.
                let r = self.construct_result(s, v, this, pc, out);
                s.top_mut().ostack.push(r);
            }
            RetMode::SuperConstruct => {
                let r = self.construct_result(s, v, this, pc, out);
                s.top_mut().this = r.clone();
                s.top_mut().ostack.push(r);
            }
        }
    }

    /// The value of `new C(...)` when the constructor returned `v` and `this`
    /// was the object `new` allocated: an object return value wins, anything
    /// else yields `this`. A dynamic `v` is decided at runtime.
    fn construct_result(&self, s: &mut State, v: Abs, this: Abs, pc: usize, out: &mut Vec<Op>) -> Abs {
        match &v {
            Abs::Ref(_) => v,
            Abs::Dyn(e) => {
                let e = if rexpr_is_atom(e) {
                    e.clone()
                } else {
                    let t = self.aux_var(4, pc, 0);
                    self.emit_temp(s, t, e.clone(), pc, out);
                    RExpr::Var(t)
                };
                let this_r = self.escape_if_ref(s, this, out).to_rexpr();
                let ty = |k: &str| {
                    RExpr::Bin(Bop::Eq, Box::new(RExpr::Opaque("typeof".into(), vec![e.clone()])), Box::new(RExpr::Str(k.into())))
                };
                let is_obj = RExpr::Opaque(
                    "||".into(),
                    vec![
                        RExpr::Opaque("&&".into(), vec![ty("object"), RExpr::Bin(Bop::Ne, Box::new(e.clone()), Box::new(RExpr::Null))]),
                        ty("function"),
                    ],
                );
                Abs::Dyn(RExpr::Opaque("?:".into(), vec![is_obj, e, this_r]))
            }
            _ => this,
        }
    }

    /// Materialize an abstract value into a residual expression, emitting
    /// construction ops for any heap object/array it references (escape). This
    /// is the second half of partial escape analysis: objects that cannot be
    /// scalar-replaced (because they become runtime values) are reconstructed in
    /// the residual.
    ///
    /// Construction is *two-phase* so that cyclic object graphs are sound: every
    /// object/array is first created as an empty **shell**, then its
    /// fields/elements/captures are **filled** in. Because the shells all exist
    /// before any fill runs, a closure can capture a cell that is filled later
    /// (objects are shared by reference), which is exactly the capture-by-
    /// reference boxing pattern (`var c = {value: ...}` captured by a closure
    /// whose own value is stored back into `c`).
    fn materialize_value(&self, v: &Abs, heap: &Heap, out: &mut Vec<Op>) -> RExpr {
        self.materialize_value_made(v, heap, out).0
    }

    /// `materialize_value`, and the objects it made (by address).
    fn materialize_value_made(&self, v: &Abs, heap: &Heap, out: &mut Vec<Op>) -> (RExpr, HashMap<usize, usize>) {
        let mut seen = HashMap::new();
        // Acyclic graphs use the compact inline form (`{a: 1}`, `[1, 2]`); only a
        // genuinely cyclic graph needs the verbose two-phase shell+fill form.
        let r = if matches!(v, Abs::Ref(a) if Self::graph_cyclic(heap, *a)) {
            let mut shells = Vec::new();
            let mut fills = Vec::new();
            let r = self.mat_value(v, heap, &mut shells, &mut fills, &mut seen);
            out.append(&mut shells);
            out.append(&mut fills);
            r
        } else {
            self.mat_inline(v, heap, out, &mut seen)
        };
        (r, seen)
    }

    /// Materialize `v` into the residual variable `dst`, reusing an external
    /// `seen` map so an object reachable from more than one root (e.g. a slot held
    /// directly AND a slot captured by a closure) is materialized ONCE and the
    /// second reference aliases the first — preserving sharing. Without this, the
    /// loop/branch materializer copies a captured array separately from the same
    /// array held directly, so a write to one is invisible to the other.
    fn materialize_into_seen(
        &self,
        dst: usize,
        v: &Abs,
        heap: &Heap,
        out: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) {
        match v {
            Abs::Ref(addr) if Self::graph_cyclic(heap, *addr) => {
                seen.insert(*addr, dst); // a cycle back to this object reuses `dst`
                let mut shells = Vec::new();
                let mut fills = Vec::new();
                self.mat_obj(dst, *addr, heap, &mut shells, &mut fills, seen);
                out.append(&mut shells);
                out.append(&mut fills);
            }
            Abs::Ref(addr) => {
                seen.insert(*addr, dst);
                self.mat_inline_obj(dst, *addr, heap, out, seen);
            }
            _ => out.push(Op::Assign { var: dst, expr: v.to_rexpr() }),
        }
    }

    /// Is the heap graph rooted at `start` cyclic? (Then materialization must be
    /// two-phase so a closure can capture a cell whose value is filled later.)
    fn graph_cyclic(heap: &Heap, start: usize) -> bool {
        fn dfs(
            heap: &Heap,
            addr: usize,
            on_path: &mut std::collections::HashSet<usize>,
            done: &mut std::collections::HashSet<usize>,
        ) -> bool {
            if on_path.contains(&addr) {
                return true;
            }
            if !done.insert(addr) {
                return false;
            }
            on_path.insert(addr);
            let kids: Vec<usize> = heap[&addr].child_refs();
            for k in kids {
                if dfs(heap, k, on_path, done) {
                    return true;
                }
            }
            on_path.remove(&addr);
            false
        }
        let mut on_path = std::collections::HashSet::new();
        let mut done = std::collections::HashSet::new();
        dfs(heap, start, &mut on_path, &mut done)
    }

    /// Inline (compact) materialization for an acyclic graph: nested objects are
    /// constructed depth-first as object/array literals.
    fn mat_inline(
        &self,
        v: &Abs,
        heap: &Heap,
        out: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) -> RExpr {
        match v {
            Abs::Ref(addr) => {
                if let Some(&var) = seen.get(addr) {
                    return RExpr::Var(var);
                }
                // (A handle of a runtime value: that value. A static element a
                // root's body is given: that value.)
                if let Some(e) = Js::handle_expr(heap, *addr).or_else(|| self.react_hoist(heap, *addr)) {
                    return e;
                }
                let dst = Js::escape_var(*addr);
                seen.insert(*addr, dst);
                self.mat_inline_obj(dst, *addr, heap, out, seen);
                RExpr::Var(dst)
            }
            _ => v.to_rexpr(),
        }
    }

    fn mat_inline_obj(
        &self,
        dst: usize,
        addr: usize,
        heap: &Heap,
        out: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) {
        match &heap[&addr] {
            // A choice of objects: both sides, chosen at runtime.
            HeapObj::Choice { cond, a, b } => {
                if !choice_objects_only(heap, addr) {
                    self.maybe_primitive_escapes.borrow_mut().insert(dst);
                }
                let (ea, eb) = (self.mat_inline(a, heap, out, seen), self.mat_inline(b, heap, out, seen));
                out.push(Op::Assign { var: dst, expr: RExpr::Opaque("?:".into(), vec![cond.to_rexpr(), ea, eb]) });
            }
            // A write log: its base, then the writes in order.
            HeapObj::Log { base, writes } => {
                let b = self.mat_inline(base, heap, out, seen);
                for (k, v) in writes {
                    let val = self.mat_inline(v, heap, out, seen);
                    out.push(log_write(&b, k, val));
                }
                out.push(Op::Assign { var: dst, expr: b });
            }
            // A generator not started yet is the residual generator function
            // called with its arguments; a suspended one cannot be rebuilt.
            HeapObj::Generator { frame: Some(f), state: GEN_START, .. } => {
                let f = (**f).clone();
                let rfid = self.residual_fn_for(f.func);
                let ncap = self.ncaptured[f.func];
                let keep = self.caps_kept(rfid, ncap);
                let n = ncap + self.nparams[f.func];
                let mut args: Vec<RExpr> =
                    f.locals[..n].iter().enumerate().filter(|(i, _)| *i >= ncap || keep[*i]).map(|(_, v)| self.mat_inline(v, heap, out, seen)).collect();
                // (A generator capturing and reading `arguments` takes the
                // activation's arguments object after its captures.)
                if self.args_var(f.func, rfid).is_some() {
                    let a = self.arguments_slot[f.func].map_or(Abs::Undef, |s| f.locals[s].clone());
                    let a = self.mat_inline(&a, heap, out, seen);
                    args.insert(self.ncaptured[f.func], a);
                }
                let this = self.mat_inline(&f.this, heap, out, seen);
                let mut call_args = vec![this];
                call_args.extend(args);
                let callee = RExpr::Get(Box::new(RExpr::FnRef { rfid, caps: vec![] }), "call".into());
                out.push(Op::Eval { dst, expr: RExpr::Call(Box::new(callee), call_args) });
            }
            // A suspended one is its resume function's generator, advanced to
            // the point it resumes from.
            HeapObj::Generator { frame: Some(f), state: GEN_SUSPENDED, .. } => {
                let f = (**f).clone();
                let ops = self.rebuild_suspended(dst, &f, &mut |v| self.mat_inline(v, heap, out, seen));
                out.extend(ops);
            }
            // A completed one: its generator function's generator, completed
            // by `return()` before it starts (its body never runs).
            HeapObj::Generator { state: GEN_DONE, func, .. } => {
                out.extend(self.rebuild_completed(dst, *func));
            }
            HeapObj::Generator { .. } => panic!(
                "a running generator object reaching runtime code (from inside its own activation) is not supported yet"
            ),
            o @ HeapObj::Object { props, .. } if o.is_plain_object() => {
                let rf: Vec<(String, RExpr)> = props
                    .clone()
                    .into_iter()
                    .map(|p| match p.val {
                        PVal::Data(fv) => (p.key, self.mat_inline(&fv, heap, out, seen)),
                        PVal::Accessor { .. } => unreachable!("plain objects hold data properties"),
                    })
                    .collect();
                out.push(Op::NewObject { dst, fields: rf });
            }
            o @ HeapObj::Object { class: ObjClass::Arguments { strict, .. }, .. } => {
                // A fresh arguments object of the leading elements, then the
                // rest of what differs from one.
                let (o, strict) = (o.clone(), *strict);
                let kids: Vec<RExpr> = o
                    .children()
                    .into_iter()
                    .map(|c| if is_thrower(heap, c) { throw_type_error_expr() } else { self.mat_inline(c, heap, out, seen) })
                    .collect();
                let props = o.props().unwrap();
                let npassed = props
                    .iter()
                    .enumerate()
                    .take_while(|(i, p)| p.key == i.to_string() && p.attrs == DEFAULT_ATTRS && matches!(p.val, PVal::Data(_)))
                    .count();
                out.push(Op::Eval { dst, expr: Js::arguments_shell(strict, kids[..npassed].to_vec()) });
                out.extend(self.arguments_props(dst, addr, &o, &kids, npassed, heap));
            }
            o @ HeapObj::Object { proto, .. } => {
                let o = o.clone();
                let proto_r = self.mat_inline(proto, heap, out, seen);
                out.push(self.object_shell(dst, proto, proto_r));
                let kids: Vec<RExpr> = o.children().into_iter().map(|c| self.mat_inline(c, heap, out, seen)).collect();
                self.emit_props(dst, addr, &o, &kids, heap, out);
            }
            HeapObj::Array(arr) => {
                let arr = arr.clone();
                // (A hole is an elision of the literal.)
                let re: Vec<RExpr> = arr
                    .elems
                    .iter()
                    .enumerate()
                    .map(|(i, e)| if arr.holes.contains(&i) { RExpr::Hole } else { self.mat_inline(e, heap, out, seen) })
                    .collect();
                out.push(Op::NewArray { dst, elems: re });
                if !arr.props.is_empty() {
                    let o = HeapObj::Array(arr);
                    let kids: Vec<RExpr> = o.children().into_iter().map(|c| self.mat_inline(c, heap, out, seen)).collect();
                    self.emit_props(dst, addr, &o, &kids, heap, out);
                }
            }
            // (A runtime function of known code: that function.)
            HeapObj::Closure { ident: Some(v), .. } => {
                out.push(Op::Assign { var: dst, expr: RExpr::Var(*v) });
            }
            HeapObj::Closure { fid, captured, once, .. } => {
                let (fid, captured, once) = (*fid, captured.clone(), *once);
                let (forms, rfid, me) = match self.react_class_root_fn(fid, addr, &captured, once, heap) {
                    Some((forms, rfid)) => (forms, rfid, Some(Abs::Ref(addr))),
                    None => {
                        let forms = self.cap_forms(fid, addr, &captured, once, heap);
                        let rfid = self.react_root_fn(fid, &forms).unwrap_or_else(|| self.residual_fn_for_closure(fid, &forms));
                        (forms, rfid, None)
                    }
                };
                let passed = self.passed_for(rfid, &captured, me.as_ref(), &forms, heap);
                // (A class root rendered as a function: see
                // `react_function_view`.)
                let view = self.react_function_view(rfid, addr, heap);
                let heap = view.as_ref().unwrap_or(heap);
                let o = heap[&addr].clone();
                let keep = self.caps_kept(rfid, passed.len());
                let all_passed = passed.clone();
                let captured: Vec<Abs> = passed.into_iter().zip(&keep).filter(|(_, k)| **k).map(|(c, _)| c).collect();
                let mut caps: Vec<RExpr> = captured.iter().map(|c| self.mat_inline(c, heap, out, seen)).collect();
                if self.residual_fns.borrow()[rfid].hoisted > 0 {
                    let mut pre = Vec::new();
                    let hs = {
                        let mut mat = |v: &Abs| self.mat_inline(v, heap, out, seen);
                        self.hoisted_values(rfid, &all_passed, &keep, &caps, &mut mat, &mut pre)
                    };
                    out.extend(pre);
                    caps.extend(hs);
                }
                self.residual_fns.borrow_mut()[rfid].used_as_value = true;
                self.materialized_fids.borrow_mut().insert(fid);
                if self.pushed_fns.binary_search(&fid).is_ok() && captured.is_empty() {
                    self.exposed_fns.borrow_mut().insert(fid);
                }
                // (A base class materialized as a plain function here: see
                // `ResidualFn::as_function`.)
                if captured.is_empty() && matches!(self.fn_kinds[fid], FnKind::ClassCtor { derived: false }) {
                    self.residual_fns.borrow_mut()[rfid].as_function = true;
                }
                let value = self.closure_value(rfid, addr, &o, caps);
                out.push(Op::Assign { var: dst, expr: value });
                let kids: Vec<RExpr> = Js::emitted_children(&o).into_iter().map(|c| c.map_or(RExpr::Undef, |c| self.mat_inline(c, heap, out, seen))).collect();
                self.emit_props(dst, addr, &o, &kids, heap, out);
            }
            // A module handle, or a value a host model made (see `react`).
            HeapObj::Builtin { kind, data } if is_model_value(kind) => {
                let (kind, data) = (kind.clone(), data.clone());
                let mut pre = Vec::new();
                let expr = {
                    let mut mat = |v: &Abs| self.mat_inline(v, heap, out, seen);
                    self.react_value_expr(&kind, addr, &data, heap, &mut pre, &mut mat)
                };
                out.extend(pre);
                out.push(Op::Eval { dst, expr });
            }
            HeapObj::Builtin { kind, data } if is_iterator_kind(kind) => {
                let (kind, data) = (kind.clone(), data.clone());
                let data_r: Vec<RExpr> = data.iter().map(|d| self.mat_inline(d, heap, out, seen)).collect();
                out.extend(self.iterator_rebuild(dst, addr, &kind, &data.to_vec(), &data_r));
            }
            // `new Map([[k, v], ...])` / `new Set([v, ...])` of the live entries.
            HeapObj::Builtin { kind, data } if is_collection(kind) => {
                let (kind, data) = (kind.clone(), data.clone());
                let stride = collection_stride(&kind);
                let mut items = Vec::new();
                for (j, c) in data.chunks(stride).iter().enumerate() {
                    if c[stride - 1] != Abs::Bool(true) {
                        continue;
                    }
                    let k = self.mat_inline(&c[0], heap, out, seen);
                    if stride == 3 {
                        let v = self.mat_inline(&c[1], heap, out, seen);
                        let pair = self.aux_var(17, addr, j);
                        out.push(Op::NewArray { dst: pair, elems: vec![k, v] });
                        items.push(RExpr::Var(pair));
                    } else {
                        items.push(k);
                    }
                }
                let arr = self.aux_var(18, addr, 0);
                out.push(Op::NewArray { dst: arr, elems: items });
                out.push(Op::Eval { dst, expr: RExpr::New(Box::new(RExpr::Global(kind)), vec![RExpr::Var(arr)]) });
            }
            HeapObj::Builtin { kind, .. } if kind.ends_with("Iterator.prototype.next") => {
                // `Object.getPrototypeOf([][Symbol.iterator]()).next` (or `""`).
                let src = if kind.starts_with("Array") { RExpr::Var(self.aux_var(16, addr, 0)) } else { RExpr::Str(String::new()) };
                if let RExpr::Var(v) = &src {
                    out.push(Op::NewArray { dst: *v, elems: vec![] });
                }
                let key = RExpr::Get(Box::new(RExpr::Global("Symbol".into())), "iterator".into());
                let it = self.aux_var(16, addr, 1);
                out.push(Op::Eval { dst: it, expr: RExpr::Call(Box::new(RExpr::Index(Box::new(src), Box::new(key))), vec![]) });
                let gp = RExpr::Get(Box::new(RExpr::Global("Object".into())), "getPrototypeOf".into());
                let proto = self.aux_var(16, addr, 2);
                out.push(Op::Eval { dst: proto, expr: RExpr::Call(Box::new(gp), vec![RExpr::Var(it)]) });
                out.push(Op::Assign { var: dst, expr: RExpr::Get(Box::new(RExpr::Var(proto)), "next".into()) });
            }
            HeapObj::Builtin { kind, data } if kind == "ArrayBuffer" => {
                let expr = typed_buffer_expr(&data.to_vec());
                out.push(Op::Eval { dst, expr });
            }
            HeapObj::Builtin { kind, data } if kind == "TypedArray" => {
                let data = data.clone();
                let Abs::Str(ctor) = &data[0] else { unreachable!() };
                let (Abs::Num(off), Abs::Num(len)) = (&data[2], &data[3]) else { unreachable!() };
                let (off, len) = (off.as_index().unwrap(), len.as_index().unwrap());
                match &data[1] {
                    // The whole of a buffer not built yet: the typed array of
                    // its elements, and the buffer is its `.buffer`.
                    Abs::Ref(buf) if !seen.contains_key(buf) && off == 0 && matches!(&heap[buf], HeapObj::Builtin { data: bd, .. } if bd.len() - 1 == len) => {
                        let HeapObj::Builtin { data: bd, .. } = &heap[buf] else { unreachable!() };
                        out.push(Op::Eval { dst, expr: typed_array_literal(ctor, &bd.slice(1..bd.len())) });
                        let bvar = Js::escape_var(*buf);
                        seen.insert(*buf, bvar);
                        out.push(Op::Eval { dst: bvar, expr: RExpr::Get(Box::new(RExpr::Var(dst)), "buffer".into()) });
                    }
                    b => {
                        let bexpr = self.mat_inline(b, heap, out, seen);
                        let bpe = ta_bpe(ctor);
                        out.push(Op::Eval {
                            dst,
                            expr: RExpr::New(
                                Box::new(RExpr::Global(ctor.clone())),
                                vec![bexpr, RExpr::Num(JsNum::int((off * bpe) as i64)), RExpr::Num(JsNum::int(len as i64))],
                            ),
                        });
                    }
                }
            }
            HeapObj::Builtin { kind, data } if kind == "StringObject" => {
                out.push(Op::Eval { dst, expr: RExpr::New(Box::new(RExpr::Global("String".into())), vec![data[0].to_rexpr()]) });
            }
            HeapObj::Builtin { kind, data } if kind == "RegExp" => {
                let data = data.clone();
                // A literal: a fresh intrinsic RegExp whatever `RegExp` names.
                let (Abs::Str(src), Abs::Str(flags)) = (&data[0], &data[1]) else {
                    unreachable!("a modeled RegExp has a static pattern and flags")
                };
                let mut ops = vec![Op::Eval { dst, expr: RExpr::RegexLit(src.clone(), flags.clone()) }];
                if data[2] != Abs::Num(JsNum::int(0)) {
                    let li = match &data[2] {
                        Abs::Ref(_) => RExpr::Num(JsNum::int(0)),
                        v => v.to_rexpr(),
                    };
                    ops.push(Op::SetProp { obj: RExpr::Var(dst), key: "lastIndex".into(), val: li });
                }
                out.extend(ops);
            }
            HeapObj::Builtin { kind, data } => {
                let expr = if let Some(e) = intrinsic_method_expr(kind) {
                    e
                } else if let Some((base, method)) = kind.split_once('.') {
                    RExpr::Get(
                        Box::new(RExpr::New(Box::new(RExpr::Global(base.to_string())), vec![])),
                        method.to_string(),
                    )
                } else if data.is_empty() {
                    RExpr::New(Box::new(RExpr::Global(kind.clone())), vec![])
                } else {
                    panic!("cannot residualize built-in `{kind}` with captured state");
                };
                out.push(Op::Assign { var: dst, expr });
            }
        }
    }

    /// Convert an abstract value to a residual expression. `seen` maps each
    /// already-created heap address to the residual variable holding its shell,
    /// so a cyclic or shared graph references the existing variable.
    fn mat_value(
        &self,
        v: &Abs,
        heap: &Heap,
        shells: &mut Vec<Op>,
        fills: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) -> RExpr {
        match v {
            Abs::Ref(addr) => {
                if let Some(&var) = seen.get(addr) {
                    return RExpr::Var(var);
                }
                // (A handle of a runtime value: that value. A static element a
                // root's body is given: that value.)
                if let Some(e) = Js::handle_expr(heap, *addr).or_else(|| self.react_hoist(heap, *addr)) {
                    return e;
                }
                let dst = Js::escape_var(*addr);
                seen.insert(*addr, dst);
                self.mat_obj(dst, *addr, heap, shells, fills, seen);
                RExpr::Var(dst)
            }
            _ => v.to_rexpr(),
        }
    }

    /// Materialize the class whose constructor is at `addr` from its source
    /// (`RExpr::ClassSrc`, passed the constructor's captures its source
    /// names: `FuncDef::class_source`) when its objects are as its
    /// definition left them (see `class_snapshots`), but for static
    /// properties the constructor got since, and none of them is
    /// materialized yet: its prototype and member functions are then read
    /// from it, and those static properties written on it. `false` when it
    /// is not.
    #[allow(clippy::too_many_arguments)]
    fn class_from_source(
        &self,
        dst: usize,
        addr: usize,
        o: &HeapObj,
        fid: usize,
        heap: &Heap,
        shells: &mut Vec<Op>,
        fills: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) -> bool {
        let Some(objs) = self.class_snapshots.borrow().get(&addr).cloned() else {
            if env_flag!("CLASS_DEBUG") {
                eprintln!("[CLASS] fid {fid} @{addr}: no snapshot");
            }
            return false;
        };
        // (An object it refers to that has escaped since is the same object:
        // its escape variable.)
        let same = |then: &HeapObj, now: Option<&HeapObj>| {
            let unescape = |o: &HeapObj| {
                let mut o = o.clone();
                for v in o.children_mut() {
                    if let Abs::Dyn(RExpr::Var(var)) = v {
                        if (Js::escape_var(0)..Js::escape_var(400_000)).contains(var) {
                            *v = Abs::Ref(*var - Js::escape_var(0));
                        }
                    }
                }
                o
            };
            now.is_some_and(|now| unescape(then) == unescape(now))
        };
        // (The constructor: as it was made, and the properties added since,
        // after those.)
        let (ctor_now, added): (Option<HeapObj>, Vec<Prop>) = match (&objs[0].1, heap.get(&addr)) {
            (HeapObj::Closure { props: then, .. }, Some(now @ HeapObj::Closure { props, .. }))
                if props.len() > then.len() && props.iter().skip(then.len()).all(|p| !then.iter().any(|q| q.key == p.key)) =>
            {
                let mut c = now.clone();
                let HeapObj::Closure { props: cp, .. } = &mut c else { unreachable!() };
                let added = cp.split_off(then.len());
                (Some(c), added)
            }
            (_, now) => (now.cloned(), Vec::new()),
        };
        let pending = self.pending_proto.get();
        let as_made = objs.iter().enumerate().all(|(i, (a, ob))| if i == 0 { same(ob, ctor_now.as_ref()) } else { same(ob, heap.get(a)) });
        if !as_made || objs.iter().skip(1).any(|(a, _)| seen.contains_key(a) && pending != Some(*a)) {
            if env_flag!("CLASS_DEBUG") {
                for (a, ob) in &objs {
                    if !same(ob, heap.get(a)) {
                        eprintln!("[CLASS] fid {fid}: @{a} changed: {:?}\n   now {:?}", ob, heap.get(a));
                    }
                }
            }
            return false;
        }
        // (`extends null`: the prototype has no parent, the constructor
        // keeps Function.prototype.)
        let extends_null = matches!(&objs[1].1, HeapObj::Object { proto: Abs::Null, .. });
        let parent = match (o, &self.fn_kinds[fid]) {
            (HeapObj::Closure { .. }, FnKind::ClassCtor { derived: true }) if extends_null => Some(Box::new(RExpr::Null)),
            (HeapObj::Closure { proto, .. }, FnKind::ClassCtor { derived: true }) => {
                // (Made aside: when the parent's fills would have to come
                // first, it is not made from source, and nothing of it was
                // made here.)
                let (mut parent_seen, mut parent_shells, mut no_fills) = (seen.clone(), Vec::new(), Vec::new());
                let r = self.mat_value(proto, heap, &mut parent_shells, &mut no_fills, &mut parent_seen);
                if !no_fills.is_empty() {
                    return false;
                }
                shells.extend(parent_shells);
                *seen = parent_seen;
                Some(Box::new(r))
            }
            _ => None,
        };
        // (The variables its source names: the constructor's captures. The
        // class reads none of them while it is made: no computed key, no
        // static initializer; what a cell holds may be filled after it. A
        // value passed as is (a variable no code assigns, a final cell's
        // value) is one made before it: none reaching an object being made,
        // which may be filled later; such a final cell is passed as the
        // cell.)
        let HeapObj::Closure { captured, .. } = o else { unreachable!("a class constructor is a closure") };
        let source = self.fn_class_source[fid].clone().expect("a class made from its source");
        // (A root's `render` its model body replaces: left out of the
        // source, defined after it: see `react_class_made`. Only what the
        // rest of the class names is passed.)
        let omit: Vec<String> = if self.react_replaced_render(addr, heap).is_some() { vec!["render".to_string()] } else { Vec::new() };
        let keep: Vec<bool> = source.users.iter().map(|us| us.iter().any(|u| !omit.contains(u))).collect();
        let which: Vec<usize> = source.caps.iter().zip(&keep).filter(|(_, k)| **k).map(|(c, _)| *c).collect();
        let in_progress = |v: &Abs| match v {
            Abs::Ref(r) => {
                let mut reach = std::collections::HashSet::new();
                Js::reachable(heap, *r, &mut reach);
                let making = self.mat_in_progress.borrow();
                reach.contains(&addr) || reach.iter().any(|x| making.contains(x))
            }
            _ => false,
        };
        let cells = &self.fn_cell_captures[fid];
        if which.iter().any(|&i| !cells.get(i).copied().unwrap_or(false) && in_progress(&captured[i])) {
            return false;
        }
        let mut caps = Vec::with_capacity(which.len());
        let mut unboxed = Vec::with_capacity(which.len());
        for &i in &which {
            let cell = cells.get(i).copied().unwrap_or(false);
            match Js::final_cell_value(heap, &captured[i]).filter(|v| cell && !in_progress(v)) {
                Some(v) => {
                    caps.push(self.mat_value(&v, heap, shells, fills, seen));
                    unboxed.push(true);
                }
                None => {
                    caps.push(self.mat_value(&captured[i], heap, shells, fills, seen));
                    unboxed.push(false);
                }
            }
        }
        shells.push(Op::Assign { var: dst, expr: RExpr::ClassSrc { fid, parent, caps, unboxed, omit: omit.clone(), keep } });
        let p = objs[1].0;
        let pvar = Js::escape_var(p);
        seen.insert(p, pvar);
        if pending == Some(p) {
            self.proto_taken.set(true);
        }
        shells.push(Op::Eval { dst: pvar, expr: RExpr::OwnMember { obj: Box::new(RExpr::Var(dst)), key: "prototype".into(), kind: 0 } });
        for (holder, var, skip) in [(addr, dst, "prototype"), (p, pvar, "constructor")] {
            // (What the definition made: the constructor without the static
            // properties added since, written below.)
            let props = match if holder == addr { ctor_now.as_ref() } else { heap.get(&holder) } {
                Some(HeapObj::Closure { props, .. } | HeapObj::Object { props, .. }) => props.clone(),
                _ => Vec::new(),
            };
            for pr in props.iter().filter(|pr| pr.key != skip && !(holder == p && omit.contains(&pr.key))) {
                let vals: Vec<(&Abs, u8)> = match &pr.val {
                    PVal::Data(v) => vec![(v, 0)],
                    PVal::Accessor { get, set } => vec![(get, 1), (set, 2)],
                };
                for (v, kind) in vals {
                    if let Abs::Ref(m) = v {
                        if !seen.contains_key(m) {
                            let mv = Js::escape_var(*m);
                            seen.insert(*m, mv);
                            shells.push(Op::Eval { dst: mv, expr: RExpr::OwnMember { obj: Box::new(RExpr::Var(var)), key: pr.key.clone(), kind } });
                        }
                    }
                }
            }
        }
        // (The static properties the class got after its definition.)
        let HeapObj::Closure { proto, .. } = o else { unreachable!("a class constructor is a closure") };
        for (i, pr) in added.iter().enumerate() {
            match &pr.val {
                PVal::Data(v) => {
                    let val = self.mat_value(v, heap, shells, fills, seen);
                    if pr.attrs == DEFAULT_ATTRS && self.assignment_defines(heap, true, proto, &pr.key) {
                        fills.push(Op::SetProp { obj: RExpr::Var(dst), key: pr.key.clone(), val });
                        continue;
                    }
                    let desc = vec![
                        ("value".to_string(), val),
                        ("writable".to_string(), RExpr::Bool(pr.attrs & WRITABLE != 0)),
                        ("enumerable".to_string(), RExpr::Bool(pr.attrs & ENUMERABLE != 0)),
                        ("configurable".to_string(), RExpr::Bool(pr.attrs & CONFIGURABLE != 0)),
                    ];
                    let define = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "defineProperty".to_string());
                    let call = RExpr::Call(Box::new(define), vec![RExpr::Var(dst), RExpr::Str(pr.key.clone()), RExpr::ObjectLit(desc)]);
                    fills.push(Op::Eval { dst: self.aux_var(2, addr, 1000 + i), expr: call });
                }
                PVal::Accessor { get, set } => {
                    self.escaped_accessors.set(true);
                    let (g, st) = (self.mat_value(get, heap, shells, fills, seen), self.mat_value(set, heap, shells, fills, seen));
                    let desc = vec![
                        ("get".to_string(), g),
                        ("set".to_string(), st),
                        ("enumerable".to_string(), RExpr::Bool(pr.attrs & ENUMERABLE != 0)),
                        ("configurable".to_string(), RExpr::Bool(pr.attrs & CONFIGURABLE != 0)),
                    ];
                    let define = RExpr::Get(Box::new(RExpr::Global("Object".to_string())), "defineProperty".to_string());
                    let call = RExpr::Call(Box::new(define), vec![RExpr::Var(dst), RExpr::Str(pr.key.clone()), RExpr::ObjectLit(desc)]);
                    fills.push(Op::Eval { dst: self.aux_var(2, addr, 1000 + i), expr: call });
                }
            }
        }
        true
    }

    /// The function whose own prototype (as it was made: see
    /// `own_prototype`) the object at `p` is: an ordinary function, or a
    /// class the residual makes as a class.
    fn proto_owner(&self, p: usize, heap: &Heap) -> Option<usize> {
        let HeapObj::Object { props, .. } = &heap[&p] else { return None };
        let c = match props.first() {
            Some(Prop { key, val: PVal::Data(Abs::Ref(c)), attrs }) if key == "constructor" && *attrs == WRITABLE | CONFIGURABLE => *c,
            _ => return None,
        };
        let HeapObj::Closure { fid, .. } = heap.get(&c)? else { return None };
        let owns = match self.fn_kinds[*fid] {
            FnKind::Normal if !self.is_async[*fid] => self.own_prototype(c, heap, WRITABLE) == Some(p),
            FnKind::ClassCtor { .. } => self.class_own_prototype(c, heap) == Some(p),
            _ => false,
        };
        owns.then_some(c)
    }

    /// The prototype of the class constructor at `addr` when it is still the
    /// one its class definition made: `C.prototype` non-writable, an
    /// ordinary object whose first own property is `constructor`, `C`,
    /// writable and configurable, inheriting from `Object.prototype`.
    fn class_own_prototype(&self, addr: usize, heap: &Heap) -> Option<usize> {
        self.own_prototype(addr, heap, 0)
    }

    /// The prototype of the function at `addr` when it is still the object
    /// the function was made with (`own_prototype` attributes `attrs`: a
    /// class's is read-only, an ordinary function's writable): see
    /// `class_own_prototype`.
    fn own_prototype(&self, addr: usize, heap: &Heap, attrs: u8) -> Option<usize> {
        let HeapObj::Closure { props, .. } = &heap[&addr] else { return None };
        let pr = props.iter().find(|p| p.key == "prototype")?;
        let PVal::Data(Abs::Ref(p)) = &pr.val else { return None };
        if pr.attrs != attrs {
            return None;
        }
        match &heap[p] {
            HeapObj::Object { props, proto, class: ObjClass::Ordinary }
                if *proto == INTRINSIC_PROTO
                    && props.first().is_some_and(|c| {
                        c.key == "constructor" && c.val == PVal::Data(Abs::Ref(addr)) && c.attrs == WRITABLE | CONFIGURABLE
                    }) =>
            {
                Some(*p)
            }
            _ => None,
        }
    }

    /// The contents (properties, elements) of the object or array at `addr`,
    /// whose shell `dst` exists. While a closure's captures are being
    /// materialized they wait until none is (`drain_mat_deferred`): what they
    /// reach may capture that closure by value, which then has to exist first.
    /// (`var a = ...; var c = {value: f}` where `f` reads `a` and `a`'s
    /// function writes `c.value`: `c`'s shell is what `a`'s function takes,
    /// and `f` is made after `a`'s function.)
    fn mat_contents(
        &self,
        dst: usize,
        addr: usize,
        heap: &Heap,
        shells: &mut Vec<Op>,
        fills: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) {
        if self.mat_closure_depth.get() > 0 {
            self.mat_deferred.borrow_mut().push((dst, addr));
            return;
        }
        match &heap[&addr] {
            HeapObj::Array(arr) => {
                let arr = arr.clone();
                if !arr.props.is_empty() {
                    let o = HeapObj::Array(arr.clone());
                    let kids: Vec<RExpr> =
                        o.children().into_iter().map(|c| self.mat_value(c, heap, shells, fills, seen)).collect();
                    let mut ops = Vec::new();
                    self.emit_props(dst, addr, &o, &kids, heap, &mut ops);
                    fills.extend(ops);
                }
                for (i, e) in arr.elems.clone().into_iter().enumerate() {
                    // (A hole is an index left unwritten.)
                    if arr.holes.contains(&i) {
                        continue;
                    }
                    let rv = self.mat_value(&e, heap, shells, fills, seen);
                    fills.push(Op::SetIndex {
                        arr: RExpr::Var(dst),
                        index: RExpr::Num(JsNum::int(i as i64)),
                        val: rv,
                    });
                }
                // Trailing holes: the length is longer than the last element.
                if arr.holes.contains(&arr.elems.len().wrapping_sub(1)) {
                    fills.push(Op::SetProp {
                        obj: RExpr::Var(dst),
                        key: "length".into(),
                        val: RExpr::Num(JsNum::int(arr.elems.len() as i64)),
                    });
                }
            }
            o @ HeapObj::Object { .. } => {
                let o = o.clone();
                let kids: Vec<RExpr> =
                    o.children().into_iter().map(|c| self.mat_value(c, heap, shells, fills, seen)).collect();
                let mut ops = Vec::new();
                self.emit_props(dst, addr, &o, &kids, heap, &mut ops);
                fills.extend(ops);
            }
            o => unreachable!("only objects and arrays have deferred contents: {o:?}"),
        }
    }

    /// The contents `mat_contents` deferred, once no closure's captures are
    /// being materialized (more may be deferred meanwhile: a closure they
    /// reach).
    fn drain_mat_deferred(&self, heap: &Heap, shells: &mut Vec<Op>, fills: &mut Vec<Op>, seen: &mut HashMap<usize, usize>) {
        if self.mat_closure_depth.get() > 0 {
            return;
        }
        loop {
            let next = {
                let mut d = self.mat_deferred.borrow_mut();
                if d.is_empty() {
                    break;
                }
                d.remove(0)
            };
            self.mat_contents(next.0, next.1, heap, shells, fills, seen);
        }
    }

    /// Emit the shell (into `shells`) and fill ops (into `fills`) for the heap
    /// object at `addr`, bound to residual variable `dst`. (Once a closure is
    /// made, with what its making takes from it, its own prototype, the
    /// contents its captures' objects deferred follow: see `mat_contents`.)
    fn mat_obj(
        &self,
        dst: usize,
        addr: usize,
        heap: &Heap,
        shells: &mut Vec<Op>,
        fills: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) {
        let closure = matches!(heap.get(&addr), Some(HeapObj::Closure { .. }));
        self.mat_obj_now(dst, addr, heap, shells, fills, seen);
        if closure {
            self.drain_mat_deferred(heap, shells, fills, seen);
        }
    }

    fn mat_obj_now(
        &self,
        dst: usize,
        addr: usize,
        heap: &Heap,
        shells: &mut Vec<Op>,
        fills: &mut Vec<Op>,
        seen: &mut HashMap<usize, usize>,
    ) {
        match &heap[&addr] {
            // (A choice is no shell: it is its sides, which are.)
            HeapObj::Choice { cond, a, b } => {
                if !choice_objects_only(heap, addr) {
                    self.maybe_primitive_escapes.borrow_mut().insert(dst);
                }
                let (ea, eb) = (self.mat_value(a, heap, shells, fills, seen), self.mat_value(b, heap, shells, fills, seen));
                shells.push(Op::Assign { var: dst, expr: RExpr::Opaque("?:".into(), vec![cond.to_rexpr(), ea, eb]) });
            }
            // (Its base is a shell; the writes come after the base's fills.)
            HeapObj::Log { base, writes } => {
                let b = self.mat_value(base, heap, shells, fills, seen);
                shells.push(Op::Assign { var: dst, expr: b.clone() });
                for (k, v) in writes {
                    let val = self.mat_value(v, heap, shells, fills, seen);
                    fills.push(log_write(&b, k, val));
                }
            }
            HeapObj::Generator { frame: Some(f), state: GEN_START, .. } => {
                let f = (**f).clone();
                let rfid = self.residual_fn_for(f.func);
                let ncap = self.ncaptured[f.func];
                let keep = self.caps_kept(rfid, ncap);
                let n = ncap + self.nparams[f.func];
                let mut args: Vec<RExpr> = f.locals[..n]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i >= ncap || keep[*i])
                    .map(|(_, v)| self.mat_value(v, heap, shells, fills, seen))
                    .collect();
                // (A generator capturing and reading `arguments` takes the
                // activation's arguments object after its captures.)
                if self.args_var(f.func, rfid).is_some() {
                    let a = self.arguments_slot[f.func].map_or(Abs::Undef, |s| f.locals[s].clone());
                    let a = self.mat_value(&a, heap, shells, fills, seen);
                    args.insert(self.ncaptured[f.func], a);
                }
                let this = self.mat_value(&f.this, heap, shells, fills, seen);
                let mut call_args = vec![this];
                call_args.extend(args);
                let callee = RExpr::Get(Box::new(RExpr::FnRef { rfid, caps: vec![] }), "call".into());
                fills.push(Op::Eval { dst, expr: RExpr::Call(Box::new(callee), call_args) });
            }
            HeapObj::Generator { frame: Some(f), state: GEN_SUSPENDED, .. } => {
                let f = (**f).clone();
                let mut ops = Vec::new();
                {
                    let mut mat = |v: &Abs| self.mat_value(v, heap, shells, fills, seen);
                    ops.extend(self.rebuild_suspended(dst, &f, &mut mat));
                }
                fills.extend(ops);
            }
            HeapObj::Generator { state: GEN_DONE, func, .. } => {
                fills.extend(self.rebuild_completed(dst, *func));
            }
            HeapObj::Generator { .. } => panic!(
                "a running generator object reaching runtime code (from inside its own activation) is not supported yet"
            ),
            o @ HeapObj::Object { class: ObjClass::Arguments { strict, .. }, .. } => {
                // A fresh arguments object, its elements and the rest filled in.
                let o = o.clone();
                shells.push(Op::Eval { dst, expr: Js::arguments_shell(*strict, vec![]) });
                let kids: Vec<RExpr> = o
                    .children()
                    .into_iter()
                    .map(|c| if is_thrower(heap, c) { throw_type_error_expr() } else { self.mat_value(c, heap, shells, fills, seen) })
                    .collect();
                fills.extend(self.arguments_props(dst, addr, &o, &kids, 0, heap));
            }
            o @ HeapObj::Object { proto, .. } => {
                // A function's own prototype reached before the function:
                // the function first, which takes the prototype from itself.
                if let Some(c) = self.proto_owner(addr, heap).filter(|c| !seen.contains_key(c)) {
                    self.pending_proto.set(Some(addr));
                    let _ = self.mat_value(&Abs::Ref(c), heap, shells, fills, seen);
                    self.pending_proto.set(None);
                    if self.proto_taken.replace(false) {
                        return;
                    }
                }
                if o.is_plain_object() {
                    shells.push(Op::NewObject { dst, fields: vec![] });
                } else {
                    // The prototype's shell exists before this one's (chains
                    // are acyclic), so `Object.create` can name it.
                    let proto_r = self.mat_value(proto, heap, shells, fills, seen);
                    shells.push(self.object_shell(dst, proto, proto_r));
                }
                self.mat_contents(dst, addr, heap, shells, fills, seen);
            }
            HeapObj::Array(_) => {
                shells.push(Op::NewArray { dst, elems: vec![] });
                self.mat_contents(dst, addr, heap, shells, fills, seen);
            }
            // A closure that escapes becomes a generated residual function,
            // referenced with its captured values bound. Emitted in the fill
            // phase so the cells it captures already exist as shells.
            HeapObj::Closure { ident: Some(v), .. } => {
                shells.push(Op::Assign { var: dst, expr: RExpr::Var(*v) });
            }
            o @ HeapObj::Closure { fid, captured, once, .. } => {
                let (o, fid, captured, once) = (o.clone(), *fid, captured.clone(), *once);
                // (A class root rendered as a function component: see
                // `react_class_root_fn`.)
                let class_fn = self.react_class_root_fn(fid, addr, &captured, once, heap);
                // A class as its definition left it: made from its source.
                if class_fn.is_none() && self.fn_class_source[fid].is_some() && self.class_from_source(dst, addr, &o, fid, heap, shells, fills, seen) {
                    // (A component tree root's `render`: see `react`.)
                    self.react_class_made(dst, addr, heap, shells, fills, seen);
                    return;
                }
                // (Only the captures its residual function reads.)
                let (forms, rfid, me) = match class_fn {
                    Some((forms, rfid)) => (forms, rfid, Some(Abs::Ref(addr))),
                    None => {
                        let forms = self.cap_forms(fid, addr, &captured, once, heap);
                        let rfid = self.react_root_fn(fid, &forms).unwrap_or_else(|| self.residual_fn_for_closure(fid, &forms));
                        (forms, rfid, None)
                    }
                };
                let passed = self.passed_for(rfid, &captured, me.as_ref(), &forms, heap);
                // (A class root rendered as a function: a plain function, see
                // `react_function_view`.)
                let view = self.react_function_view(rfid, addr, heap);
                let heap = view.as_ref().unwrap_or(heap);
                let o = heap[&addr].clone();
                let keep = self.caps_kept(rfid, passed.len());
                let all_passed = passed.clone();
                let captured: Vec<Abs> = passed.into_iter().zip(&keep).filter(|(_, k)| **k).map(|(c, _)| c).collect();
                // An ordinary function's own prototype is taken from it (see
                // below): reserved before its captures, which may reach it,
                // are materialized (unless an object they reach inherits from
                // it, whose shell would need it first).
                let reserved = if matches!(self.fn_kinds[fid], FnKind::Normal) && !self.is_async[fid] {
                    self.own_prototype(addr, heap, WRITABLE)
                        .filter(|p| !seen.contains_key(p) || self.pending_proto.get() == Some(*p))
                        .filter(|p| {
                            let mut reach = std::collections::HashSet::new();
                            for c in &captured {
                                if let Abs::Ref(a) = c {
                                    Js::reachable(heap, *a, &mut reach);
                                }
                            }
                            !reach.iter().any(|a| matches!(heap.get(a), Some(HeapObj::Object { proto: Abs::Ref(pp), .. }) if pp == p))
                        })
                } else {
                    None
                };
                if let Some(p) = reserved {
                    seen.insert(p, Js::escape_var(p));
                }
                // (What the captures' objects hold waits until this function
                // exists: see `mat_contents`.)
                self.mat_closure_depth.set(self.mat_closure_depth.get() + 1);
                self.mat_in_progress.borrow_mut().insert(addr);
                let mut caps: Vec<RExpr> = captured.iter().map(|c| self.mat_value(c, heap, shells, fills, seen)).collect();
                if self.residual_fns.borrow()[rfid].hoisted > 0 {
                    let mut pre = Vec::new();
                    let hs = {
                        let mut mat = |v: &Abs| self.mat_value(v, heap, shells, fills, seen);
                        self.hoisted_values(rfid, &all_passed, &keep, &caps, &mut mat, &mut pre)
                    };
                    shells.extend(pre);
                    caps.extend(hs);
                }
                self.mat_closure_depth.set(self.mat_closure_depth.get() - 1);
                // A capture of a function still being made (its own captures
                // reach this one without an object between): no order makes
                // both.
                for c in &captured {
                    if let Abs::Ref(a) = c {
                        if self.mat_in_progress.borrow().contains(a) {
                            panic!(
                                "materializing escaping closures: function {fid} captures, by value, a function still being made, whose captures reach this one through no object or array (a cycle of by-value captures has no construction order)"
                            );
                        }
                    }
                }
                self.residual_fns.borrow_mut()[rfid].used_as_value = true;
                self.materialized_fids.borrow_mut().insert(fid);
                if self.pushed_fns.binary_search(&fid).is_ok() && captured.is_empty() {
                    self.exposed_fns.borrow_mut().insert(fid);
                }
                // Created with the shells: its captured objects' shells exist
                // now (captures hold them by reference), and every fill may
                // then use the function (a cell holding its own closure).
                let value = self.closure_value(rfid, addr, &o, caps);
                shells.push(Op::Assign { var: dst, expr: value });
                self.mat_in_progress.borrow_mut().remove(&addr);
                // A base class with its own prototype not built yet: the
                // residual's class makes that prototype (`C.prototype`, with
                // its `constructor`); the rest of both is filled in.
                if captured.is_empty() && matches!(self.fn_kinds[fid], FnKind::ClassCtor { derived: false }) {
                    // (Not a fresh copy: that is a plain function's factory.)
                    let shared = !matches!(&shells.last(), Some(Op::Assign { expr: RExpr::NewFn { .. }, .. }));
                    let own = self.class_own_prototype(addr, heap).filter(|p| shared && (!seen.contains_key(p) || self.pending_proto.get() == Some(*p)));
                    {
                        let mut rfs = self.residual_fns.borrow_mut();
                        if own.is_some() { rfs[rfid].as_class = true } else { rfs[rfid].as_function = true }
                    }
                    if let Some(p) = own {
                        let pvar = Js::escape_var(p);
                        seen.insert(p, pvar);
                        if self.pending_proto.get() == Some(p) {
                            self.proto_taken.set(true);
                        }
                        shells.push(Op::Eval { dst: pvar, expr: RExpr::Get(Box::new(RExpr::Var(dst)), "prototype".into()) });
                        for (obj_addr, var, skip_key) in [(addr, dst, "prototype"), (p, pvar, "constructor")] {
                            let mut o2 = heap[&obj_addr].clone();
                            if let HeapObj::Object { props, .. } | HeapObj::Closure { props, .. } = &mut o2 {
                                props.retain(|pr| pr.key != skip_key);
                            }
                            let kids: Vec<RExpr> = Js::emitted_children(&o2).into_iter().map(|c| c.map_or(RExpr::Undef, |c| self.mat_value(c, heap, shells, fills, seen))).collect();
                            let mut ops = Vec::new();
                            self.emit_props(var, obj_addr, &o2, &kids, heap, &mut ops);
                            fills.extend(ops);
                        }
                        return;
                    }
                }
                // An ordinary function with the prototype it was made with:
                // the residual function has that object already (with its
                // `constructor`); the rest of both is filled in.
                if let Some(p) = reserved {
                    {
                        let pvar = Js::escape_var(p);
                        if self.pending_proto.get() == Some(p) {
                            self.proto_taken.set(true);
                        }
                        shells.push(Op::Eval { dst: pvar, expr: RExpr::OwnMember { obj: Box::new(RExpr::Var(dst)), key: "prototype".into(), kind: 0 } });
                        for (obj_addr, var, skip_key) in [(addr, dst, "prototype"), (p, pvar, "constructor")] {
                            let mut o2 = heap[&obj_addr].clone();
                            if let HeapObj::Object { props, .. } | HeapObj::Closure { props, .. } = &mut o2 {
                                props.retain(|pr| pr.key != skip_key);
                            }
                            let kids: Vec<RExpr> = Js::emitted_children(&o2).into_iter().map(|c| c.map_or(RExpr::Undef, |c| self.mat_value(c, heap, shells, fills, seen))).collect();
                            let mut ops = Vec::new();
                            self.emit_props(var, obj_addr, &o2, &kids, heap, &mut ops);
                            fills.extend(ops);
                        }
                        return;
                    }
                }
                let kids: Vec<RExpr> =
                    Js::emitted_children(&o).into_iter().map(|c| c.map_or(RExpr::Undef, |c| self.mat_value(c, heap, shells, fills, seen))).collect();
                let mut ops = Vec::new();
                self.emit_props(dst, addr, &o, &kids, heap, &mut ops);
                fills.extend(ops);
            }
            // A modeled built-in escaping into runtime code is reconstructed as
            // its runtime form (`new TextDecoder()`, a bound method, ...).
            // (Made with the shells: its parts' shells exist, and a value
            // made with it holds them by reference.)
            HeapObj::Builtin { kind, data } if is_model_value(kind) => {
                let (kind, data) = (kind.clone(), data.clone());
                let mut pre = Vec::new();
                let expr = {
                    let mut mat = |v: &Abs| self.mat_value(v, heap, shells, fills, seen);
                    self.react_value_expr(&kind, addr, &data, heap, &mut pre, &mut mat)
                };
                shells.extend(pre);
                shells.push(Op::Eval { dst, expr });
            }
            HeapObj::Builtin { kind, data } if is_iterator_kind(kind) => {
                let (kind, data) = (kind.clone(), data.clone());
                let data_r: Vec<RExpr> = data.iter().map(|d| self.mat_value(d, heap, shells, fills, seen)).collect();
                fills.extend(self.iterator_rebuild(dst, addr, &kind, &data.to_vec(), &data_r));
            }
            // An empty `new Map()` / `new Set()` shell, filled entry by entry.
            HeapObj::Builtin { kind, data } if is_collection(kind) => {
                let (kind, data) = (kind.clone(), data.clone());
                let stride = collection_stride(&kind);
                shells.push(Op::Eval { dst, expr: RExpr::New(Box::new(RExpr::Global(kind.clone())), vec![]) });
                for (j, c) in data.chunks(stride).iter().enumerate() {
                    if c[stride - 1] != Abs::Bool(true) {
                        continue;
                    }
                    let k = self.mat_value(&c[0], heap, shells, fills, seen);
                    let (m, args) = if stride == 3 {
                        ("set", vec![k, self.mat_value(&c[1], heap, shells, fills, seen)])
                    } else {
                        ("add", vec![k])
                    };
                    fills.push(Op::Eval {
                        dst: self.aux_var(19, addr, j),
                        expr: RExpr::Call(Box::new(RExpr::Get(Box::new(RExpr::Var(dst)), m.into())), args),
                    });
                }
            }
            HeapObj::Builtin { kind, data } if kind == "ArrayBuffer" => {
                let expr = typed_buffer_expr(&data.to_vec());
                shells.push(Op::Eval { dst, expr });
            }
            HeapObj::Builtin { kind, data } if kind == "StringObject" => {
                shells.push(Op::Eval { dst, expr: RExpr::New(Box::new(RExpr::Global("String".into())), vec![data[0].to_rexpr()]) });
            }
            HeapObj::Builtin { kind, data } if kind == "TypedArray" => {
                let data = data.clone();
                let Abs::Str(ctor) = &data[0] else { unreachable!() };
                let (Abs::Num(off), Abs::Num(len)) = (&data[2], &data[3]) else { unreachable!() };
                let (off, len) = (off.as_index().unwrap(), len.as_index().unwrap());
                match &data[1] {
                    // The whole of a buffer not built yet: the typed array of
                    // its elements, and the buffer is its `.buffer`.
                    Abs::Ref(buf) if !seen.contains_key(buf) && off == 0 && matches!(&heap[buf], HeapObj::Builtin { data: bd, .. } if bd.len() - 1 == len) => {
                        let HeapObj::Builtin { data: bd, .. } = &heap[buf] else { unreachable!() };
                        shells.push(Op::Eval { dst, expr: typed_array_literal(ctor, &bd.slice(1..bd.len())) });
                        let bvar = Js::escape_var(*buf);
                        seen.insert(*buf, bvar);
                        shells.push(Op::Eval { dst: bvar, expr: RExpr::Get(Box::new(RExpr::Var(dst)), "buffer".into()) });
                    }
                    b => {
                        let bexpr = self.mat_value(b, heap, shells, fills, seen);
                        let bpe = ta_bpe(ctor);
                        shells.push(Op::Eval {
                            dst,
                            expr: RExpr::New(
                                Box::new(RExpr::Global(ctor.clone())),
                                vec![bexpr, RExpr::Num(JsNum::int((off * bpe) as i64)), RExpr::Num(JsNum::int(len as i64))],
                            ),
                        });
                    }
                }
            }
            HeapObj::Builtin { kind, data } if kind == "RegExp" => {
                let data = data.clone();
                // A literal: a fresh intrinsic RegExp whatever `RegExp` names.
                let (Abs::Str(src), Abs::Str(flags)) = (&data[0], &data[1]) else {
                    unreachable!("a modeled RegExp has a static pattern and flags")
                };
                let mut ops = vec![Op::Eval { dst, expr: RExpr::RegexLit(src.clone(), flags.clone()) }];
                if data[2] != Abs::Num(JsNum::int(0)) {
                    let li = match &data[2] {
                        Abs::Ref(_) => RExpr::Num(JsNum::int(0)),
                        v => v.to_rexpr(),
                    };
                    ops.push(Op::SetProp { obj: RExpr::Var(dst), key: "lastIndex".into(), val: li });
                }
                fills.extend(ops);
            }
            HeapObj::Builtin { kind, data } => {
                let expr = if let Some(e) = intrinsic_method_expr(kind) {
                    e
                } else if let Some((base, method)) = kind.split_once('.') {
                    RExpr::Get(
                        Box::new(RExpr::New(Box::new(RExpr::Global(base.to_string())), vec![])),
                        method.to_string(),
                    )
                } else if data.is_empty() {
                    RExpr::New(Box::new(RExpr::Global(kind.clone())), vec![])
                } else {
                    panic!("cannot residualize built-in `{kind}` with captured state");
                };
                fills.push(Op::Assign { var: dst, expr });
            }
        }
    }

    fn escape_var(addr: usize) -> usize {
        // Disjoint from the input var (0) and the loop/if materialization band.
        100_000 + addr
    }

    /// If `v` is a live heap reference, escape it into the residual and return
    /// the resulting `Dyn` reference; otherwise return `v` unchanged. Used where
    /// an object reaches a context we don't model statically (a primitive
    /// operator operand, a mismatched index) and must become a runtime value.
    fn escape_if_ref(&self, s: &mut State, v: Abs, out: &mut Vec<Op>) -> Abs {
        if let Abs::Ref(addr) = v {
            let mut escaped = std::collections::HashSet::new();
            let r = self.escape(s, addr, &mut escaped, out);
            Abs::Dyn(r)
        } else {
            v
        }
    }

    /// Escape a heap object into the residual because it flows into unmodeled
    /// code (an opaque operator or call). Construction ops for the whole graph
    /// reachable from `addr` are emitted, and every reference to those objects
    /// throughout the state is replaced with the residual variable, so any later
    /// read or write of them residualizes (the unmodeled code may have mutated
    /// them). Returns the residual variable for `addr`. `escaped` tracks objects
    /// already escaped during this step so an aliased object passed twice is
    /// built only once. Closures cannot be residual values (hard error).
    fn escape(
        &self,
        s: &mut State,
        addr: usize,
        escaped: &mut std::collections::HashSet<usize>,
        out: &mut Vec<Op>,
    ) -> RExpr {
        self.forbid_residual_in_try(s, "an object escaping into unmodeled code");
        // (Weak entries whose keys nothing live reaches: a local no longer
        // live is no root.)
        if s.heap.iter().any(|(_, o)| matches!(o, HeapObj::Builtin { kind, .. } if kind == "WeakMap" || kind == "WeakSet")) {
            let mut probe = s.clone();
            self.clear_dead(&mut probe);
            probe.prune_weak_entries();
            for (a, o) in probe.heap.iter() {
                if matches!(o, HeapObj::Builtin { kind, .. } if kind == "WeakMap" || kind == "WeakSet") {
                    s.heap.insert(*a, o.clone());
                }
            }
        }
        if escaped.contains(&addr) || s.escaped.contains(&addr) {
            return RExpr::Var(Js::escape_var(addr));
        }
        if env_flag!("ESCAPE_DEBUG") {
            let pc = s.top().pc;
            let mut reach = std::collections::HashSet::new();
            Js::reachable(&s.heap, addr, &mut reach);
            let maxlen = reach
                .iter()
                .filter_map(|a| match &s.heap[a] {
                    HeapObj::Array(e) => Some(e.len()),
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            let _ = maxlen;
            let kind = match &s.heap[&addr] {
                HeapObj::Object { props, .. } => format!("Object{:?}", props.iter().map(|p| p.key.clone()).collect::<Vec<_>>()),
                HeapObj::Array(e) => format!("Array[{}]", e.len()),
                HeapObj::Closure { fid, .. } => format!("Closure(fid={fid})"),
                HeapObj::Generator { .. } => "Generator".to_string(),
                HeapObj::Builtin { kind, .. } => format!("Builtin({kind})"),
                HeapObj::Choice { .. } => "Choice".to_string(),
                HeapObj::Log { .. } => "Log".to_string(),
            };
            eprintln!(
                "[ESC] pc={pc} instr={:?} addr={addr} kind={kind} reach={}",
                self.code.get(pc),
                reach.len()
            );
        }
        let heap = s.heap.clone();
        let (root, made) = self.materialize_value_made(&Abs::Ref(addr), &heap, out);
        self.react_note_escape(&heap, &made);
        // (A host model's handle whose knowledge runtime code may change,
        // reached: its runtime value from now on, see
        // `react::handle_forgets_on_escape`.)
        if self.react.is_some() {
            let mut reach = std::collections::HashSet::new();
            Js::reachable(&heap, addr, &mut reach);
            reach.insert(addr);
            let forget: HashMap<usize, RExpr> = reach
                .iter()
                .filter_map(|a| match heap.get(a) {
                    Some(HeapObj::Builtin { kind, data }) if react::handle_forgets_on_escape(kind) => Some((*a, react::handle_value(data))),
                    _ => None,
                })
                .collect();
            if !forget.is_empty() {
                let swap = |v: &mut Abs| {
                    if let Abs::Ref(a) = v {
                        if let Some(e) = forget.get(a) {
                            *v = Abs::Dyn(e.clone());
                        }
                    }
                };
                for f in &mut s.frames {
                    f.values_mut().for_each(swap);
                }
                s.fns = s
                    .fns
                    .iter()
                    .map(|(fid, v)| {
                        let mut v = v.clone();
                        swap(&mut v);
                        (*fid, v)
                    })
                    .collect();
                s.globals = s
                    .globals
                    .iter()
                    .map(|(k, (v, d))| {
                        let mut v = v.clone();
                        swap(&mut v);
                        (k.clone(), (v, *d))
                    })
                    .collect();
                s.heap = s
                    .heap
                    .iter()
                    .map(|(a, h)| {
                        let mut h = h.clone();
                        h.children_mut().into_iter().for_each(swap);
                        (*a, h)
                    })
                    .collect();
            }
        }
        // What runtime code can reach now is what was made of it: the
        // objects materialized (a runtime function of known code and a module
        // handle are their runtime values already; a capture its function is
        // not passed, a final cell passed as its value and the parts a
        // model's value owns are made of nothing here). A final cell made
        // stays as it is: no code writes it (the residual's own code reads
        // its `value`, which was written for the last time), though what it
        // holds may be reached.
        let final_cell = |a: &usize| matches!(heap.get(a), Some(HeapObj::Object { class: ObjClass::FinalCell { .. }, .. }));
        let reach: std::collections::HashSet<usize> = made.keys().copied().filter(|a| !final_cell(a)).collect();
        for f in &mut s.frames {
            for v in f.values_mut() {
                invalidate_abs(v, &reach);
            }
        }
        s.fns = s
            .fns
            .iter()
            .map(|(fid, v)| {
                let mut v = v.clone();
                invalidate_abs(&mut v, &reach);
                (*fid, v)
            })
            .collect();
        s.globals = s
            .globals
            .iter()
            .map(|(k, (v, d))| {
                let mut v = v.clone();
                invalidate_abs(&mut v, &reach);
                (k.clone(), (v, *d))
            })
            .collect();
        // (The escaped objects' abstract copies stay until the next GC: a
        // reference still held by the current step may look them up.)
        s.heap = s
            .heap
            .iter()
            .map(|(addr, h)| {
                let mut h = h.clone();
                h.children_mut().into_iter().for_each(|v| invalidate_abs(v, &reach));
                (*addr, h)
            })
            .collect();
        // (A final cell's value is a fact of its runtime variable: no code
        // can change it.)
        if !self.facts_off {
            for a in made.keys() {
                let Some(HeapObj::Object { props, class: ObjClass::FinalCell { .. }, .. }) = heap.get(a) else { continue };
                let Some(PVal::Data(v)) = props.first().map(|p| &p.val) else { continue };
                let e = match v {
                    Abs::Ref(c) if reach.contains(c) || s.escaped.contains(c) => RExpr::Var(Js::escape_var(*c)),
                    Abs::Ref(_) => continue,
                    v => v.to_rexpr(),
                };
                let var = Js::escape_var(*a);
                let fixed = vec![("value".to_string(), e)];
                let info = Info { types: crate::facts::T_OBJ, truthy: Some(true), fixed: fixed.clone(), ..Info::top() };
                s.facts.insert(var, info);
                self.pending_fixed.borrow_mut().insert(var, fixed);
            }
        }
        // (A final cell made is that object from now on.)
        for (a, var) in &made {
            if let Some(HeapObj::Object { class: ObjClass::FinalCell { made }, .. }) = s.heap.get_mut(a) {
                *made = Some(*var);
            }
        }
        s.escaped.extend(made.keys().copied());
        escaped.extend(made.keys().copied());
        root
    }

    /// A runtime write (`op`) the code of the top activation makes, in the
    /// residual function being made: as is when they are equally strict,
    /// else run by a helper of the code's strictness (`runtime.js`'s
    /// `__pe_strictSet`, ...), as a write that fails throws in strict code
    /// only (and an undeclared global's assignment).
    fn in_mode(&self, s: &State, op: Op) -> Op {
        let strict = self.fn_strict[s.top().func];
        if strict == self.residual_strict.get() {
            return op;
        }
        let call = |name: &str, args: Vec<RExpr>| Op::Effect(RExpr::Call(Box::new(RExpr::Global(name.to_string())), args));
        let (set, delete, global) =
            if strict { ("__pe_strictSet", "__pe_strictDelete", "__pe_strictSetGlobal") } else { ("__pe_sloppySet", "__pe_sloppyDelete", "__pe_sloppySetGlobal") };
        match op {
            Op::SetProp { obj, key, val } => call(set, vec![obj, RExpr::Str(key), val]),
            Op::SetIndex { arr, index, val } => call(set, vec![arr, index, val]),
            Op::DeleteProp { obj, key } => call(delete, vec![obj, RExpr::Str(key)]),
            Op::DeleteIndex { arr, index } => call(delete, vec![arr, index]),
            Op::AssignGlobal { name, expr } => call(global, vec![RExpr::Str(name), expr]),
            op => unreachable!("in_mode of a runtime write: {op:?}"),
        }
    }

    /// The values of `o` its materialized form needs, as `emit_props` takes
    /// them (`children`'s order): a closure's captures, which its function
    /// is made with, are not (`None`).
    fn emitted_children(o: &HeapObj) -> Vec<Option<&Abs>> {
        let skip = match o {
            HeapObj::Closure { captured, .. } => captured.len(),
            _ => 0,
        };
        o.children().into_iter().enumerate().map(|(i, c)| (i >= skip).then_some(c)).collect()
    }

    /// The static elements residual function `rfid` is given (see
    /// `react::HoistElem`), made of the values its closure passes it
    /// (`passed`; those it takes, `keep`, already materialized as `caps`, the
    /// rest by `mat`): their expressions, the ops they need on `pre`.
    fn hoisted_values(&self, rfid: usize, passed: &[Abs], keep: &[bool], caps: &[RExpr], mat: &mut dyn FnMut(&Abs) -> RExpr, pre: &mut Vec<Op>) -> Vec<RExpr> {
        let hoists = self.react_hoists(rfid);
        let mut used = Vec::new();
        for h in &hoists {
            Js::hoist_given(h, &mut used);
        }
        let mut vals: HashMap<usize, RExpr> = HashMap::new();
        for i in used {
            if vals.contains_key(&i) {
                continue;
            }
            let v = if keep[i] { caps[keep[..i].iter().filter(|k| **k).count()].clone() } else { mat(&passed[i]) };
            vals.insert(i, v);
        }
        let mut n = 0;
        let mut out = Vec::with_capacity(hoists.len());
        for h in &hoists {
            let mut tmp = || {
                n += 1;
                self.aux_var(55, rfid, n)
            };
            let e = Js::hoist_expr(h, &|i| vals[&i].clone(), pre, &mut tmp);
            let dst = {
                n += 1;
                self.aux_var(55, rfid, n)
            };
            pre.push(Op::Eval { dst, expr: e });
            out.push(RExpr::Var(dst));
        }
        out
    }

    /// What is known of the result of `Object.assign(target, ...sources)`
    /// (the intrinsic) made with `args`: a property every one of them is
    /// known not to give it (a modeled ordinary object without it, a value
    /// whose facts say it reads `undefined`, a `null` or `undefined` source)
    /// reads `undefined` on it, when `Object.prototype` has no such member;
    /// one a modeled source after every runtime one gives is that value.
    fn object_assign_info(&self, s: &State, callee: &Abs, args: &[Abs]) -> Option<Info> {
        if self.facts_off || !self.pristine("Object") {
            return None;
        }
        let Abs::Dyn(RExpr::Get(o, m)) = callee else { return None };
        if m != "assign" || !matches!(&**o, RExpr::Global(g) if g == "Object") || args.is_empty() {
            return None;
        }
        let undef = |i: &Info| i.eq == Some(RExpr::Undef);
        // (Candidates: what the facts of a runtime argument rule out.)
        let mut keys: Vec<String> = Vec::new();
        for a in args {
            if let Abs::Dyn(RExpr::Var(v)) = a {
                if let Some(i) = s.facts.get(v) {
                    keys.extend(i.props.iter().filter(|(_, pi)| undef(pi)).map(|(k, _)| k.clone()));
                }
            }
        }
        keys.sort();
        keys.dedup();
        let object_proto_member = |k: &str| {
            matches!(
                k,
                "constructor" | "toString" | "toLocaleString" | "valueOf" | "hasOwnProperty" | "isPrototypeOf" | "propertyIsEnumerable" | "__proto__"
                    | "__defineGetter__" | "__defineSetter__" | "__lookupGetter__" | "__lookupSetter__"
            )
        };
        let lacks = |a: &Abs, k: &str, target: bool| match a {
            Abs::Null | Abs::Undef => !target,
            Abs::Dyn(RExpr::Var(v)) => s.facts.get(v).is_some_and(|i| i.props.iter().any(|(pk, pi)| pk == k && undef(pi))),
            Abs::Ref(r) => matches!(s.heap.get(r), Some(o @ HeapObj::Object { proto, class: ObjClass::Ordinary, .. }) if o.own(k).is_none() && *proto == INTRINSIC_PROTO),
            _ => false,
        };
        let mut props: Vec<(String, Info)> = keys
            .into_iter()
            .filter(|k| !object_proto_member(k) && args.iter().enumerate().all(|(i, a)| lacks(a, k, i == 0)))
            .map(|k| (k, Info::of_const(&RExpr::Undef).expect("undefined is a constant")))
            .collect();
        // A primitive a modeled source after every runtime one gives: it is
        // the result's (nothing after it changes it; a later modeled source
        // giving the key too is the one).
        let last_runtime = args.iter().rposition(|a| !matches!(a, Abs::Null | Abs::Undef) && !matches!(a, Abs::Ref(r) if matches!(s.heap.get(r), Some(HeapObj::Object { class: ObjClass::Ordinary, proto, .. }) if *proto == INTRINSIC_PROTO)));
        let from = last_runtime.map_or(0, |i| i + 1);
        for a in &args[from..] {
            let Abs::Ref(r) = a else { continue };
            let Some(HeapObj::Object { props: ps, .. }) = s.heap.get(r) else { continue };
            for p in ps.iter() {
                if p.attrs & ENUMERABLE == 0 || object_proto_member(&p.key) {
                    continue;
                }
                let info = match &p.val {
                    PVal::Data(v @ (Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Null | Abs::Undef)) => Info::of_const(&v.to_rexpr()),
                    _ => None,
                };
                props.retain(|(k, _)| *k != p.key);
                if let Some(info) = info {
                    props.push((p.key.clone(), info));
                }
            }
        }
        (!props.is_empty()).then(|| Info { types: crate::facts::T_OBJ, truthy: Some(true), props, ..Info::top() })
    }

    /// The kind and static parts of the host model's handle at `addr` (see
    /// `react::is_handle`): its data but its runtime value, the last.
    fn handle_parts(heap: &Heap, addr: usize) -> Option<(String, Vec<RExpr>)> {
        match heap.get(&addr)? {
            // (A value part stands for what is given: see `Shape::Handle`.)
            HeapObj::Builtin { kind, data } if react::is_handle(kind) => {
                let parts = react::handle_value_parts(kind);
                Some((kind.clone(), (0..data.len() - 1).map(|i| if parts.contains(&i) { RExpr::Undef } else { data[i].to_rexpr() }).collect()))
            }
            _ => None,
        }
    }

    /// The runtime value a handle at `addr` is (a runtime function of known
    /// code, a host model's handle), if it is one.
    fn handle_expr(heap: &Heap, addr: usize) -> Option<RExpr> {
        match heap.get(&addr)? {
            HeapObj::Closure { ident: Some(v), .. } => Some(RExpr::Var(*v)),
            HeapObj::Builtin { kind, data } if react::is_handle(kind) => Some(react::handle_value(data)),
            HeapObj::Object { class: ObjClass::FinalCell { made: Some(v) }, .. } => Some(RExpr::Var(*v)),
            _ => None,
        }
    }

    /// Heap addresses transitively reachable from `addr` (terminates on shared
    /// or cyclic graphs via the visited set).
    fn reachable(heap: &Heap, addr: usize, out: &mut std::collections::HashSet<usize>) {
        if !out.insert(addr) {
            return;
        }
        let kids: Vec<usize> = heap[&addr].child_refs();
        for c in kids {
            Js::reachable(heap, c, out);
        }
    }

    /// Convert an operand to a residual expression, escaping it first if it is a
    /// heap object (so it can flow into unmodeled code).
    fn operand_rexpr(
        &self,
        s: &mut State,
        a: &Abs,
        escaped: &mut std::collections::HashSet<usize>,
        out: &mut Vec<Op>,
    ) -> RExpr {
        match a {
            Abs::Ref(addr) => self.escape(s, *addr, escaped, out),
            _ => a.to_rexpr(),
        }
    }

    /// At an array/object literal, emit each may-throw element for effect in
    /// left-to-right order (single-evaluated into a stable temp, the element then
    /// reading back as that temp). JS evaluates literal elements eagerly at the
    /// literal, so the exception must be raised there — otherwise a literal that
    /// folds (`[x, a.b].length`) or is discarded (a dead `var a = {k: a.b}`) drops
    /// the throw the original raises. A static element (no `Dyn`) cannot throw and
    /// is left untouched, so fully-static literals still fold.
    ///
    /// Known gap: a may-throw element that precedes a *separately-effectful*
    /// element in the same literal (`[a.b, sideEffectCall()]`) is emitted after
    /// that effect rather than before it (the effectful element was emitted during
    /// its own evaluation, before this runs). Correct element-eval-order emission
    /// would require a definitely-evaluated-context flag in the lowering; no test
    /// hits this today.
    fn emit_maythrow_elems(&self, s: &mut State, pc: usize, vals: Vec<Abs>, out: &mut Vec<Op>) -> Vec<Abs> {
        vals.into_iter()
            .enumerate()
            .map(|(i, v)| self.emit_if_maythrow(s, pc, i, v, out))
            .collect()
    }

    /// If `v` is a may-throw residual value, emit it for effect (single-evaluated
    /// into a stable temp keyed by (pc, i)) and return the temp; otherwise return
    /// `v` unchanged. Used wherever a value is *stored into the abstract heap*
    /// (array/object element, scalar-replaced field/index write): the heap slot
    /// may never be materialized (a dead object), so the exception the read
    /// raises in the original must be committed here, at the write.
    fn emit_if_maythrow(&self, s: &mut State, pc: usize, i: usize, v: Abs, out: &mut Vec<Op>) -> Abs {
        if matches!(&v, Abs::Dyn(e) if self.throws_in(s, e)) {
            self.forbid_residual_in_try(s, "a may-throw heap write/element");
            let dst = Js::elem_var(pc, i);
            self.emit_temp(s, dst, v.to_rexpr(), pc, out);
            Abs::Dyn(RExpr::Var(dst))
        } else {
            v
        }
    }

    /// Stable residual variable for the result of an unmodeled call at this
    /// bytecode pc. Keyed by pc so a call in a loop reuses one temp (reassigned
    /// each iteration) and specialization converges. Disjoint from the other
    /// id bands.
    fn opaque_call_var(pc: usize) -> usize {
        500_000 + pc
    }

    /// Stable residual temp for a receiver coercibility guard (`Instr::ChkCoercible`).
    /// The result is discarded (only the throw-if-null/undefined matters); keyed by
    /// pc so a check in a loop reuses one temp. Well above every other id band.
    fn coerce_var(pc: usize) -> usize {
        3_000_000_000 + pc
    }

    /// Stable residual temp for a postfix-update snapshot (`Instr::Snapshot`).
    /// Keyed by pc so a snapshot in a loop reuses one temp and converges.
    fn snapshot_var(pc: usize) -> usize {
        600_000 + pc
    }

    /// Stable residual temp for a discarded-but-may-throw expression statement
    /// (`Instr::Pop`). Keyed by pc so a discard in a loop reuses one temp.
    fn discard_var(pc: usize) -> usize {
        700_000 + pc
    }

    /// Stable residual temp for a may-throw element of an array/object literal
    /// (`Instr::NewArray`/`NewObject`), single-evaluated at construction so its
    /// exception is preserved even when the literal is discarded or folds. Keyed
    /// by (pc, element index); placed well above the `freeze_var` band so it
    /// cannot collide (pc is far below 1e6 in practice, element index below 256).
    fn elem_var(pc: usize, i: usize) -> usize {
        1_000_000_000 + pc * 256 + i
    }

    /// Stable residual temp for freezing a stale reader at a mutation site.
    /// Keyed by (pc, idx) where idx identifies the local slot or operand-stack
    /// position, so it is deterministic and distinct per frozen value.
    /// Before residual code reassigns the variables `ids`, freeze every OTHER
    /// live value that reads one of them (in any frame's locals or operand
    /// stack, or in a heap field) into a temp holding the old value. Without
    /// this, `y = x; x = ...` leaves `y` reading the new `x`, and the same goes
    /// for another activation of the same function (inlined recursion, or a
    /// sibling call whose result was kept), since a slot's residual variable is
    /// named by (function, slot). `skip` lists the (frame, slot) locations being
    /// reassigned themselves.
    fn freeze_refs_to(
        &self,
        s: &mut State,
        ids: &[usize],
        skip: &[(usize, usize)],
        skip_heap: &[(usize, usize)],
        pc: usize,
        out: &mut Vec<Op>,
    ) {
        if ids.is_empty() {
            return;
        }
        let reads = |e: &RExpr| rexpr_contains(e, &|x| matches!(x, RExpr::Var(v) if ids.contains(v)));
        // Phase 1: find every live reader (location + its expression).
        #[derive(Clone)]
        enum Loc {
            Local(usize, usize),
            Stack(usize, usize),
            Heap(usize, usize),
            This(usize),
            Global(String),
        }
        let mut found: Vec<(Loc, RExpr)> = Vec::new();
        for (fi, f) in s.frames.iter().enumerate() {
            for (slot, v) in f.locals.iter().enumerate() {
                // A slot being reassigned, or a dead one (overwritten before it
                // is read again), needs no freeze.
                if skip.contains(&(fi, slot)) || !self.is_live(f.func, f.pc, slot) {
                    continue;
                }
                if let Abs::Dyn(e) = v {
                    if reads(e) {
                        found.push((Loc::Local(fi, slot), e.clone()));
                    }
                }
            }
            for (k, v) in f.ostack.iter().enumerate() {
                if let Abs::Dyn(e) = v {
                    if reads(e) {
                        found.push((Loc::Stack(fi, k), e.clone()));
                    }
                }
            }
            if let Abs::Dyn(e) = &f.this {
                if reads(e) {
                    found.push((Loc::This(fi), e.clone()));
                }
            }
        }
        for (name, (v, _)) in s.globals.iter() {
            if let Abs::Dyn(e) = v {
                if reads(e) {
                    found.push((Loc::Global(name.clone()), e.clone()));
                }
            }
        }
        // Only live objects: an unreachable one (an escaped object's stale
        // copy) is never read again, and freezing a read inside it would
        // emit a read of a variable that may not be assigned yet.
        let mut live = std::collections::HashSet::new();
        for v in s.frames.iter().flat_map(|f| f.values()).chain(s.fns.values()).chain(s.globals.values().map(|(v, _)| v)) {
            if let Abs::Ref(a) = v {
                Js::reachable(&s.heap, *a, &mut live);
            }
        }
        for (&addr, obj) in s.heap.iter() {
            if !live.contains(&addr) || obj.holds_no_dyn() {
                continue;
            }
            let cells: Vec<&Abs> = obj.children();
            for (i, v) in cells.into_iter().enumerate() {
                if skip_heap.contains(&(addr, i)) {
                    continue;
                }
                if let Abs::Dyn(e) = v {
                    if reads(e) {
                        found.push((Loc::Heap(addr, i), e.clone()));
                    }
                }
            }
        }
        // Phase 2: bind each to a temp holding the old value and repoint it. The
        // temp is interned per (pc, location) so a loop's iterations name it the
        // same way; if that name is itself still read by a live value (an earlier
        // freeze at the same place), a fresh name is used instead, so a freeze
        // never clobbers anything itself.
        for (loc, expr) in found {
            let key = match loc {
                Loc::Local(a, b) => (pc, 0u8, a, b),
                Loc::Stack(a, b) => (pc, 1u8, a, b),
                Loc::Heap(a, b) => (pc, 2u8, a, b),
                Loc::This(a) => (pc, 4u8, a, 0),
                Loc::Global(ref n) => (pc, 5u8, n.len(), n.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize))),
            };
            let interned = {
                let mut m = self.clobber_ids.borrow_mut();
                let n = m.len();
                *m.entry(key).or_insert(3_500_000_000 + 2 * n)
            };
            let dst = if state_reads_var(s, interned) {
                let mut m = self.clobber_ids.borrow_mut();
                let n = m.len();
                m.insert((usize::MAX - n, 3, 0, 0), 0);
                3_500_000_001 + 2 * n
            } else {
                interned
            };
            out.push(Op::Eval { dst, expr });
            let fresh = Abs::Dyn(RExpr::Var(dst));
            match loc {
                Loc::Local(fi, slot) => s.frames[fi].locals[slot] = fresh,
                Loc::Stack(fi, k) => s.frames[fi].ostack[k] = fresh,
                Loc::This(fi) => s.frames[fi].this = fresh,
                Loc::Global(name) => {
                    let d = s.globals.get(&name).map_or(false, |(_, d)| *d);
                    s.globals.insert(name, (fresh, d));
                }
                Loc::Heap(addr, i) => {
                    if let Some(o) = s.heap.get_mut(&addr) {
                        *o.children_mut()[i] = fresh;
                    }
                }
            }
        }
    }

    /// Emit `dst = expr` for a residual temp named by its pc (a call result, a
    /// snapshot). The same pc can run more than once on one path (a function
    /// inlined twice), so any value still reading the previous `dst` is frozen
    /// first.
    fn emit_temp(&self, s: &mut State, dst: usize, expr: RExpr, pc: usize, out: &mut Vec<Op>) {
        self.freeze_refs_to(s, &[dst], &[], &[], pc, out);
        if makes_object(&expr) {
            self.object_temps.borrow_mut().insert(dst);
        }
        out.push(Op::Eval { dst, expr });
    }

    /// Is `e` certainly an object: a materialized modeled object (its
    /// escape variable), or a temp holding a `new` or `Object.create` result?
    fn known_object(&self, e: &RExpr) -> bool {
        match e {
            RExpr::Var(v) => {
                ((Js::escape_var(0)..Js::escape_var(400_000)).contains(v) && !self.maybe_primitive_escapes.borrow().contains(v))
                    || self.object_temps.borrow().contains(v)
            }
            e => makes_object(e),
        }
    }

    fn freeze_var(pc: usize, idx: usize) -> usize {
        2_000_000 + pc * 8192 + idx
    }

    /// Before a residual write to some location, freeze every live value (in the
    /// frame's locals and operand stack) whose residual expression *reads* that
    /// location, binding it to a temp holding the pre-write value. Without this,
    /// such a value would re-read the mutated location at runtime and observe the
    /// new value (a single-evaluation/ordering bug), e.g. `t = a[i]; i--; use t`
    /// or `arr[i-2].push(arr[--i])`.
    /// Before an opaque call (which may mutate any heap location), snapshot every
    /// live frame value whose residual expression *reads* mutable state
    /// (`obj.k`, `arr[i]`, a global) into a temp holding the pre-call value. A
    /// `Dyn` value left as such an expression would otherwise be re-read after
    /// the call and see post-call state — the single-evaluation bug, e.g. a VM
    /// operand `stack[sp]` read once, then used after intervening calls moved
    /// `sp` or mutated `stack`.
    fn freeze_before_opaque_call(&self, s: &mut State, pc: usize, out: &mut Vec<Op>) {
        // (A standard built-in, or a member path of one such as `Math.max`,
        // cannot change: a program that may write it does not assume it.)
        fn builtin_path(js: &Js, e: &RExpr) -> bool {
            match e {
                RExpr::Global(g) => crate::pristine::BUILTIN_GLOBALS.contains(&g.as_str()) && js.pristine(g),
                RExpr::Get(b, _) => builtin_path(js, b),
                _ => false,
            }
        }
        // (Nor the global object, while the program does not rebind
        // `globalThis`: its properties may change. Nor `new.target`, the
        // activation's, which no code changes. Nor a class's `prototype`,
        // neither writable nor configurable: a variable known to hold a
        // class, `facts::KnownFn`.)
        let classes: std::collections::HashSet<usize> = if self.facts_off {
            Default::default()
        } else {
            s.facts.iter().filter(|(_, i)| i.callee.as_ref().is_some_and(|k| matches!(self.fn_kinds[k.fid], FnKind::ClassCtor { .. }))).map(|(v, _)| *v).collect()
        };
        self.freeze_readers(s, pc, out, &|e| {
            matches!(e, RExpr::Get(..) | RExpr::Index(..) | RExpr::Global(..))
                && !builtin_path(self, e)
                && !matches!(e, RExpr::Global(g) if (g == "globalThis" && self.pristine("globalThis")) || g == "new.target")
                && !matches!(e, RExpr::Get(c, k) if k == "prototype" && matches!(&**c, RExpr::Var(v) if classes.contains(v)))
        });
    }

    fn freeze_readers(&self, s: &mut State, pc: usize, out: &mut Vec<Op>, reads: &dyn Fn(&RExpr) -> bool) {
        // (What is known of a runtime object's property is a pending read
        // of it, as `v.k` or `v["k"]`: code that may change either drops it.)
        let affected = |v: usize, k: &str| {
            reads(&RExpr::Get(Box::new(RExpr::Var(v)), k.to_string()))
                || reads(&RExpr::Index(Box::new(RExpr::Var(v)), Box::new(RExpr::Str(k.to_string()))))
        };
        let stale: Vec<usize> = s.facts.iter().filter(|(v, i)| i.props.iter().any(|(k, _)| affected(**v, k))).map(|(v, _)| *v).collect();
        for v in stale {
            if let Some(mut i) = s.facts.get(&v).cloned() {
                i.props.retain(|(k, _)| !affected(v, k));
                s.facts.insert(v, i);
            }
        }
        let fi = s.frames.len() - 1;
        for slot in 0..s.frames[fi].locals.len() {
            if let Abs::Dyn(e) = &s.frames[fi].locals[slot] {
                if !rexpr_is_atom(e) && rexpr_contains(e, reads) {
                    let expr = e.clone();
                    let dst = Js::freeze_var(pc, slot);
                    out.push(Op::Eval { dst, expr });
                    s.frames[fi].locals[slot] = Abs::Dyn(RExpr::Var(dst));
                }
            }
        }
        for i in 0..s.frames[fi].ostack.len() {
            if let Abs::Dyn(e) = &s.frames[fi].ostack[i] {
                if !rexpr_is_atom(e) && rexpr_contains(e, reads) {
                    let expr = e.clone();
                    let dst = Js::freeze_var(pc, 4096 + i);
                    // If this operand is a pending method-access callee
                    // (`recv.m` / `recv[i]`) with an *atom* receiver, snapshot the
                    // method VALUE to the temp (a value use then sees the same
                    // pre-call snapshot a plain freeze would give) but keep the
                    // receiver in a `BoundMethod` so a later call preserves `this`.
                    // Freezing it to a bare `Var` would detach the receiver and the
                    // call would run with `this === undefined` (over-throw for
                    // `.call`/`.apply`, wrong `this` otherwise). The atom-receiver
                    // restriction keeps the receiver stable without a second temp
                    // (the `freeze_var` id space has no third band); a non-atom
                    // receiver falls back to the plain freeze.
                    let bound_recv = match &expr {
                        RExpr::Get(base, _) | RExpr::Index(base, _) if rexpr_is_atom(base) => {
                            Some((**base).clone())
                        }
                        _ => None,
                    };
                    out.push(Op::Eval { dst, expr });
                    s.frames[fi].ostack[i] = match bound_recv {
                        Some(recv) => Abs::Dyn(RExpr::BoundMethod {
                            func: Box::new(RExpr::Var(dst)),
                            recv: Box::new(recv),
                        }),
                        None => Abs::Dyn(RExpr::Var(dst)),
                    };
                }
            }
        }
        // Every other place a pending reader can live: the callers' frames,
        // the fields of modeled objects (an element pushed onto an array, a
        // suspended generator's activation), the tracked globals.
        // (Each gets a fresh variable: the same pc freezes a different value
        // on every unrolled iteration, and one may already be referenced.)
        let _ = pc;
        let freeze = |v: &mut Abs, out: &mut Vec<Op>, this: &Js| {
            if let Abs::Dyn(e) = v {
                if !rexpr_is_atom(e) && rexpr_contains(e, reads) {
                    let k = this.fresh_freezes.get();
                    this.fresh_freezes.set(k + 1);
                    let dst = this.aux_var(43, k, 0);
                    out.push(Op::Eval { dst, expr: e.clone() });
                    *v = Abs::Dyn(RExpr::Var(dst));
                }
            }
        };
        for f in s.frames[..fi].iter_mut() {
            for v in f.values_mut() {
                freeze(v, out, self);
            }
        }
        let addrs: Vec<usize> = s.heap.keys().copied().collect();
        for a in addrs {
            let needs = !s.heap[&a].holds_no_dyn() && s.heap[&a].children().into_iter().any(|v| matches!(v, Abs::Dyn(e) if !rexpr_is_atom(e) && rexpr_contains(e, reads)));
            if needs {
                let obj = s.heap.get_mut(&a).unwrap();
                for v in obj.children_mut() {
                    freeze(v, out, self);
                }
            }
        }
        let names: Vec<String> = s.globals.keys().cloned().collect();
        for g in names {
            if let Some((v, _)) = s.globals.get_mut(&g) {
                freeze(v, out, self);
            }
        }
    }

    /// The context a loop's history is kept in (`loop_cond_seen`,
    /// `loop_exit_dynamic`): its head, whether a residual function's body is
    /// being specialized, and the static arguments its activation was entered
    /// with. (A loop dynamic in a function specialized for unknown arguments
    /// is not therefore dynamic where the same function is inlined with
    /// known ones.)
    fn loop_ctx(&self, s: &State, head: usize) -> LoopCtx {
        (head, self.in_residual_body.get(), s.top().entry_skel.clone())
    }

    fn dynamically_controlled(&self, s: &State) -> bool {
        if !self.loop_head[s.top().pc] {
            return false;
        }
        // (A constant-test loop one of whose exits has been dynamic.)
        if self.loop_exit_dynamic.borrow().contains(&self.loop_ctx(s, s.top().pc)) {
            return true;
        }
        // Dry-run the loop condition under the current locals/heap.
        let mut probe = s.clone();
        for _ in 0..512 {
            let pc = probe.top().pc;
            match &self.code[pc] {
                Instr::PushNum(n) => probe.top_mut().ostack.push(Abs::Num(*n)),
                Instr::PushStr(st) => probe.top_mut().ostack.push(Abs::Str(st.clone())),
                Instr::PushBool(b) => probe.top_mut().ostack.push(Abs::Bool(*b)),
                Instr::PushUndef => probe.top_mut().ostack.push(Abs::Undef),
                Instr::PushNull => probe.top_mut().ostack.push(Abs::Null),
                Instr::Load(slot) => {
                    let v = probe.top().locals[*slot].clone();
                    probe.top_mut().ostack.push(v);
                }
                Instr::Bin(op) => {
                    let b = probe.top_mut().ostack.pop().unwrap();
                    let a = probe.top_mut().ostack.pop().unwrap();
                    // A heap ref as an operand would have to escape (which a
                    // read-only probe cannot do); treat the condition as
                    // dynamically controlled.
                    if matches!(a, Abs::Ref(_)) || matches!(b, Abs::Ref(_)) {
                        return true;
                    }
                    probe.top_mut().ostack.push(Js::eval_bin(*op, &a, &b));
                }
                Instr::GetProp(k) => {
                    let o = probe.top_mut().ostack.pop().unwrap();
                    match self.get_prop_opt(&probe, &o, k) {
                        Some(v) => probe.top_mut().ostack.push(v),
                        // A read the dry run cannot do (a method of a modeled
                        // built-in): decided by the loop's history, as for a
                        // call below.
                        None => return self.loop_cond_seen.borrow().get(&self.loop_ctx(s, s.top().pc)).copied().unwrap_or(false),
                    }
                }
                Instr::GetIndex => {
                    let i = probe.top_mut().ostack.pop().unwrap();
                    let a = probe.top_mut().ostack.pop().unwrap();
                    // A read the abstract heap can't serve statically would need
                    // to escape (impossible in a read-only probe): treat the
                    // loop as dynamically controlled.
                    if !self.index_is_static(&probe, &a, &i) {
                        return true;
                    }
                    let v = self.get_index(&probe, &a, &i);
                    probe.top_mut().ostack.push(v);
                }
                Instr::PushThis => {
                    let t = probe.top().this.clone();
                    let t = match t {
                        Abs::Undef | Abs::Null if !self.fn_strict[probe.top().func] => {
                            Abs::Dyn(RExpr::Global("globalThis".to_string()))
                        }
                        t => t,
                    };
                    probe.top_mut().ostack.push(t);
                }
                // (A tracked global reads its known value, as the real step does.)
                Instr::PushGlobal(g) => {
                    let v = match probe.globals.get(g) {
                        Some((v, _)) => v.clone(),
                        None => Abs::Dyn(RExpr::Global(g.clone())),
                    };
                    probe.top_mut().ostack.push(v);
                }
                // Pure pass-through operators fold on static operands (`!done`,
                // `a == null`); anything else needs the real step.
                Instr::OpaqueOp { op, arity } if op != "in" && op != "instanceof" => {
                    let base = probe.top().ostack.len() - arity;
                    let xs: Vec<Abs> = probe.top_mut().ostack.split_off(base);
                    if xs.iter().any(|x| matches!(x, Abs::Ref(_))) {
                        return true;
                    }
                    match fold_opaque(op, &xs) {
                        Some(v) => probe.top_mut().ostack.push(v),
                        None => return true,
                    }
                }
                Instr::Dup => {
                    let v = probe.top().ostack.last().cloned().unwrap_or(Abs::Undef);
                    probe.top_mut().ostack.push(v);
                }
                Instr::JmpIfFalsy(_) => {
                    let cond = probe.top().ostack.last().cloned();
                    let dyn_ = cond.as_ref().map(|v| v.is_dynamic()).unwrap_or(true);
                    if dyn_ && env_flag!("LOOP_DEBUG") {
                        eprintln!("[LOOP] head_pc={} cond={:?}", s.top().pc, cond);
                    }
                    return dyn_;
                }
                // An instruction the dry run cannot execute (a call): decide by
                // what this loop's condition has been when it actually ran:
                // dynamic if it ever was, static if it always was so far. A
                // loop not yet run is unrolled: if its condition turns out
                // dynamic, the dynamic branch puts it under dynamic control and
                // the whistle generalizes it at the next head.
                _ => {
                    let head = s.top().pc;
                    return self.loop_cond_seen.borrow().get(&self.loop_ctx(s, head)).copied().unwrap_or(false);
                }
            }
            probe.top_mut().pc += 1;
        }
        true
    }

    /// Merge the arms of a dynamic `if` when control reaches the join pc `target`:
    /// materialize every slot the arms assigned differently to one runtime
    /// variable (so both arms reach an identical state and reconverge). Called
    /// both when an arm JUMPS to the join (`jump_to`) and when the else-arm STARTS
    /// at the join (block entry) — without the latter, an `if` with no `else`
    /// inside a loop leaves a stale `pending_join` on the else path that never
    /// clears, so the loop's states never memo-tie and it unrolls forever.
    fn consume_pending_joins(&self, ns: &mut State, target: usize, out: &mut Vec<Op>) {
        while ns.pending_joins.last().map(|j| j.end) == Some(target) {
            let PendingJoin { mods: m, globals, .. } = ns.pending_joins.pop().unwrap();
            for name in &globals {
                if let Some((_, dirty)) = ns.globals.get(name).cloned() {
                    if dirty {
                        self.write_global(ns, name, out);
                    }
                    ns.globals.remove(name);
                }
            }
            // Keep a STATIC-valued dispatch slot (a program counter assigned a
            // static value in the branch arms) SPLIT rather than merging it to one
            // dynamic variable: merging it would make `a[slot]` unfoldable, so the
            // interpreter could never compile away. The arms then diverge and
            // reconverge through the memo (a `(pc, data-shape)` that repeats ties
            // the loop). All genuinely-dynamic slots still merge.
            let fi = ns.frames.len() - 1;
            let func = ns.frames[fi].func;
            let m: Vec<usize> = m
                .into_iter()
                .filter(|&slot| {
                    !(slot < self.drives_dispatch[func].len()
                        && self.drives_dispatch[func][slot]
                        && !ns.frames[fi].locals[slot].is_dynamic())
                })
                .collect();
            self.materialize(ns, &m, out);
        }
    }

    /// The jump (from `from`'s instruction, or falling through from the one
    /// before) to `target`.
    fn jump_to(&self, from: usize, target: usize, s: &mut State, out: &mut Vec<Op>) -> Step<Js> {
        // A forward jump, to no loop head and no join pending, in an
        // activation that has taken no dynamic branch (nor has a handler):
        // no other path reaches the target in this state (one that forked in
        // a caller rejoined at a block boundary there before this activation
        // began) and no loop runs through it, so a block there would tie
        // nothing. The path goes on in this block. (A residual block per
        // static `if` made a large root body, every step canonicalizing its
        // whole state, quadratic.)
        if target > from
            && !self.loop_head[target]
            && !s.top().branched
            && s.handlers.is_empty()
            && !s.pending_joins.iter().any(|j| j.end == target)
        {
            s.top_mut().pc = target;
            prune_joins(s);
            self.clear_dead_moved(s);
            self.passed_leader.set(Some(target));
            return Step::Continue;
        }
        let mut ns = s.clone();
        ns.top_mut().pc = target;
        prune_joins(&mut ns);
        self.clear_dead(&mut ns);
        if self.loop_head[target] && self.dynamically_controlled(&ns) {
            // Tracked globals become runtime ones across a residual loop.
            self.sync_globals(&mut ns, true, out);
            // Materialize loop-modified primitive slots AND any heap-reference
            // slot (an array/object live across a dynamic loop must become a
            // residual value, else the abstract heap grows without bound).
            let fi = ns.frames.len() - 1;
            let mut slots = self.loop_modified[target].clone();
            // A heap-ref slot live across a dynamic loop is materialized to a
            // runtime value (so its mutations residualize and the abstract heap
            // stays bounded) — EXCEPT a provably loop-invariant read-only object,
            // which stays STATIC so it keeps folding (a tree-walk interpreter's AST
            // node). `loop_invariant` is empty when the loop wasn't analyzable, so
            // we fall back to materializing every Ref.
            let invariant = &self.loop_invariant[target];
            // Heap ids mutated in the loop body (each base slot's current object).
            // A candidate-static slot whose transitive heap closure touches one of
            // these aliases mutated state (e.g. a closure that captured the array
            // being mutated), so it must NOT stay static — materialize it instead.
            let mut mutated_ids: std::collections::HashSet<usize> = Default::default();
            for &bslot in &self.loop_mut_bases[target] {
                if let Some(Abs::Ref(id)) = ns.frames[fi].locals.get(bslot) {
                    mutated_ids.insert(*id);
                }
            }
            let disable_inv = env_flag!("DISABLE_INV");
            // What the loop can reach at all: the objects reachable from the
            // slots it reads, the stack, `this`, the globals and the
            // function objects. An object held only in slots it never reads
            // is out of its reach (a script's entry function across the
            // script's loops): it stays static.
            let reads = &self.loop_reads[target];
            let mut reach: std::collections::HashSet<usize> = std::collections::HashSet::new();
            {
                let f = &ns.frames[fi];
                let roots = f
                    .locals
                    .iter()
                    .enumerate()
                    .filter(|(sl, _)| reads.get(*sl).copied().unwrap_or(true))
                    .map(|(_, v)| v)
                    .chain(f.ostack.iter())
                    .chain(std::iter::once(&f.this))
                    .chain(std::iter::once(&*f.new_target))
                    .chain(ns.globals.values().map(|(v, _)| v))
                    .chain(ns.fns.values());
                for v in roots {
                    if let Abs::Ref(a) = v {
                        Js::reachable(&ns.heap, *a, &mut reach);
                    }
                }
            }
            for slot in 0..ns.frames[fi].locals.len() {
                if matches!(ns.frames[fi].locals[slot], Abs::Ref(_)) && !slots.contains(&slot) {
                    if !disable_inv && invariant.get(slot).copied().unwrap_or(false) {
                        let id = match ns.frames[fi].locals[slot] {
                            Abs::Ref(id) => id,
                            _ => unreachable!(),
                        };
                        if !Self::heap_touches(&ns.heap, id, &mutated_ids) {
                            if env_flag!("INV_DEBUG") {
                                eprintln!(
                                    "[INV] keep slot {} (id {}) static @loop {} kind={}",
                                    slot,
                                    id,
                                    target,
                                    match ns.heap.get(&id) {
                                        Some(HeapObj::Object { .. }) => "obj",
                                        Some(HeapObj::Array(_)) => "arr",
                                        Some(HeapObj::Closure { .. }) => "clo",
                                        Some(HeapObj::Generator { .. }) => "gen",
                                        Some(HeapObj::Builtin { .. }) => "bui",
                                        Some(HeapObj::Choice { .. }) => "cho",
                                        Some(HeapObj::Log { .. }) => "log",
                                        None => "?",
                                    }
                                );
                            }
                            continue; // provably frozen — keep static
                        }
                    }
                    if let Abs::Ref(id) = ns.frames[fi].locals[slot] {
                        if !reads.get(slot).copied().unwrap_or(true) && !reach.contains(&id) {
                            continue;
                        }
                    }
                    slots.push(slot);
                }
            }
            slots.sort_unstable();
            if env_flag!("MAT_DEBUG") {
                let fi2 = ns.frames.len() - 1;
                eprintln!(
                    "[MAT] loophead pc={} heap={} materialize slots={:?} | refslots={:?}",
                    target,
                    ns.heap.len(),
                    slots,
                    (0..ns.frames[fi2].locals.len())
                        .filter(|&s| matches!(ns.frames[fi2].locals[s], Abs::Ref(_)))
                        .collect::<Vec<_>>(),
                );
            }
            self.materialize(&mut ns, &slots, out);
        }
        self.consume_pending_joins(&mut ns, target, out);
        // Block boundary: reclaim heap garbage so the abstract heap stays bounded
        // by the live set (otherwise long static unrolling accumulates dead
        // objects forever, which is what made `simple.js` blow up).
        ns.gc();
        Step::Jump(ns)
    }

    /// Would materializing `slots` emit any expression that can throw at runtime?
    /// Walks each slot's value and, for heap refs, the reachable graph, looking for
    /// a `Dyn` operand whose `RExpr` `may_throw` (an uncommitted member/index read
    /// or call carried in a slot/field). Heap-stored values are normally already
    /// committed to throw-free temps (`emit_if_maythrow`), so this is almost always
    /// false — but the walk keeps the check sound for any path that didn't commit.
    fn materialize_may_throw(&self, ns: &State, slots: &[usize]) -> bool {
        let fi = ns.frames.len() - 1;
        let mut seen = std::collections::HashSet::new();
        slots
            .iter()
            .any(|&slot| self.abs_may_throw(&ns.frames[fi].locals[slot], &ns.heap, &mut seen))
    }

    /// Is a residual call of `callee` with abstract `args` PROVABLY non-throwing —
    /// a known total host builtin that never raises (`Date.now()`, `Math.floor(x)`,
    /// …)? Conservative: false unless whitelisted. This lets an enclosing `try`
    /// FOLD instead of residualizing for a benign effect (the `Date.now` anti-debug
    /// timing read in simple.js), so the work it wraps stays static. Soundness rests
    /// only on the builtins in `is_total_builtin` genuinely never throwing.
    /// `Symbol(d)` of the standard `Symbol` with no description or a static
    /// primitive one: a fresh symbol, never throwing, touching no global.
    fn is_symbol_call(&self, callee: &RExpr, args: &[Abs]) -> bool {
        matches!(callee, RExpr::Global(g) if g == "Symbol")
            && self.pristine("Symbol")
            && args.len() <= 1
            && args.iter().all(|a| matches!(a, Abs::Num(_) | Abs::Str(_) | Abs::Bool(_) | Abs::Undef | Abs::Null))
    }

    fn call_nonthrowing(&self, s: &State, callee: &RExpr, args: &[Abs]) -> bool {
        if self.is_symbol_call(callee, args) {
            return true;
        }
        let RExpr::Get(base, m) = callee else { return false };
        match &**base {
            // Direct `Global.method(...)`.
            RExpr::Global(g) => Self::is_total_builtin(g, m) && self.pristine(g),
            // `Global.method.call(recv, ...)` / `.apply(recv, argsArray)`. `.call`
            // is always safe for a total fn; `.apply` throws a TypeError unless its
            // second argument is array-like, so require a static array (or
            // null/undefined, which `apply` treats as no args).
            RExpr::Get(b2, m2) => {
                let RExpr::Global(g) = &**b2 else { return false };
                if !Self::is_total_builtin(g, m2) || !self.pristine(g) {
                    return false;
                }
                match m.as_str() {
                    "call" => true,
                    "apply" => match args.get(1) {
                        None | Some(Abs::Null) | Some(Abs::Undef) => true,
                        Some(Abs::Ref(addr)) => array_like_elems(&s.heap, *addr).is_some(),
                        _ => false,
                    },
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Host builtins that are TOTAL — never throw for any argument. (They may
    /// return `NaN`/`undefined`, but never raise.) Used by `call_nonthrowing`.
    fn is_total_builtin(global: &str, method: &str) -> bool {
        matches!(
            (global, method),
            ("Date", "now")
                | ("Math", "floor")
                | ("Math", "ceil")
                | ("Math", "round")
                | ("Math", "trunc")
                | ("Math", "abs")
                | ("Math", "sign")
                | ("Math", "max")
                | ("Math", "min")
                | ("Math", "sqrt")
                | ("Math", "cbrt")
                | ("Math", "pow")
                | ("Math", "random")
        )
    }

    fn abs_may_throw(&self, v: &Abs, heap: &Heap, seen: &mut std::collections::HashSet<usize>) -> bool {
        match v {
            Abs::Dyn(e) => may_throw(e),
            Abs::Ref(addr) => {
                if !seen.insert(*addr) {
                    return false;
                }
                heap[addr].children().into_iter().any(|x| self.abs_may_throw(x, heap, seen))
            }
            _ => false,
        }
    }

    fn materialize(&self, ns: &mut State, slots: &[usize], out: &mut Vec<Op>) {
        self.materialize_with_fields(ns, slots, &[], out);
    }

    /// `materialize`, plus lifting the given primitive heap fields `(addr,
    /// field index)` to their stable per-field variables in the same
    /// simultaneous update.
    fn materialize_with_fields(
        &self,
        ns: &mut State,
        slots: &[usize],
        fields: &[(usize, usize)],
        out: &mut Vec<Op>,
    ) {
        // A loop/branch merge emits variable-assignments and literal constructions
        // over already-committed values — throw-free. It must therefore NOT force
        // an enclosing `try` to residualize merely for having dynamic control flow:
        // `try { body } catch { h } ≡ body` whenever every runtime op in `body` is
        // non-throwing, so a throw-free merge lets the try fold/erase around the
        // dynamic loop/branch. We taint only if a materialized value is itself a
        // may-throw expression (an un-committed `Dyn(a.b)` / `Dyn(f())` carried in
        // a slot), which CAN throw when emitted and so genuinely needs a runtime
        // `try`.
        // A dead slot is never read again: drop its value instead of
        // materializing it to a runtime variable.
        let fi = ns.frames.len() - 1;
        let (func, at) = (ns.frames[fi].func, ns.frames[fi].pc);
        let mut live_slots: Vec<usize> = Vec::with_capacity(slots.len());
        for &slot in slots {
            if self.is_live(func, at, slot) {
                live_slots.push(slot);
            } else {
                ns.frames[fi].locals[slot] = Abs::Undef;
            }
        }
        let slots: &[usize] = &live_slots;
        if !slots.is_empty() && self.materialize_may_throw(ns, slots) {
            self.forbid_residual_in_try(ns, "a may-throw value materializing");
        }
        // The slots' and fields' stable variables are about to be reassigned:
        // freeze every other live reader of their old values first.
        {
            let mut ids: Vec<usize> = slots.iter().map(|&sl| self.stable_id(func, sl)).collect();
            let creation = self.creation_pc.borrow().clone();
            for &(addr, idx) in fields {
                if let Some(&cpc) = creation.get(&addr) {
                    ids.push(self.heap_field_id(cpc, idx));
                }
            }
            let skip: Vec<(usize, usize)> = slots.iter().map(|&sl| (fi, sl)).collect();
            self.freeze_refs_to(ns, &ids, &skip, fields, at, out);
        }
        let heap = ns.heap.clone();
        // The slots are updated *simultaneously* (loop-carried / join merge), so a
        // primitive RHS that reads another slot's stable var must see its OLD
        // value. Emitting `vA = ...; vB = ...vA...` sequentially would let vB read
        // the already-updated vA, so primitive updates go through a temp first:
        // compute every new value (reading old stable vars), then copy to the
        // stable vars. Heap (Ref) slots are materialized directly; their dst ids
        // are disjoint and their constructions read the still-old stable vars.
        let mut copies: Vec<(usize, usize)> = Vec::new(); // (stable_id, temp_id)
        // Heap (Ref) slots share one `seen` map so an object reachable from two
        // slots (e.g. an array held directly AND captured by a closure) is
        // materialized once and the second slot aliases it — keeping them the SAME
        // runtime object. Non-closure objects are emitted before closures so a
        // closure's `.bind(null, arr)` (by-value capture) sees an already-assigned
        // `arr` var.
        let mut seen: HashMap<usize, usize> = HashMap::new();
        let is_closure = |addr: usize| matches!(&heap[&addr], HeapObj::Closure { .. });
        for pass_closures in [false, true] {
            for &slot in slots {
                let cur = ns.frames[fi].locals[slot].clone();
                let Abs::Ref(addr) = cur else { continue };
                if is_closure(addr) != pass_closures {
                    continue;
                }
                let id = self.stable_id(func, slot);
                if let Some(&existing) = seen.get(&addr) {
                    if existing != id {
                        out.push(Op::Assign { var: id, expr: RExpr::Var(existing) });
                    }
                } else {
                    self.materialize_into_seen(id, &cur, &heap, out, &mut seen);
                }
                ns.frames[fi].locals[slot] = Abs::Dyn(RExpr::Var(id));
            }
        }
        // Each materialized object is now that runtime value: every other
        // reference to it (a closure's capture, a field of a static object,
        // another frame) must name the same variable, or the abstract copy and
        // the runtime one would diverge.
        if !seen.is_empty() {
            let redirect = |v: &mut Abs| {
                if let Abs::Ref(a) = v {
                    if let Some(&var) = seen.get(a) {
                        *v = Abs::Dyn(RExpr::Var(var));
                    }
                }
            };
            for f in &mut ns.frames {
                f.values_mut().for_each(redirect);
            }
            ns.heap = ns
                .heap
                .iter()
                .filter(|(a, _)| !seen.contains_key(a))
                .map(|(a, o)| {
                    let mut o = o.clone();
                    o.children_mut().into_iter().for_each(redirect);
                    (*a, o)
                })
                .collect();
            ns.fns = ns
                .fns
                .iter()
                .map(|(f, v)| {
                    let mut v = v.clone();
                    redirect(&mut v);
                    (*f, v)
                })
                .collect();
            // (A tracked global holding one, too: the object is gone from the
            // heap.)
            ns.globals = ns
                .globals
                .iter()
                .map(|(k, (v, d))| {
                    let mut v = v.clone();
                    redirect(&mut v);
                    (k.clone(), (v, *d))
                })
                .collect();
        }
        // The new values are evaluated in slot order (unchanged). A value goes
        // through a temp only when a LATER value in this batch reads the slot's
        // stable var, which must still see the old value; otherwise it is
        // assigned to the stable var directly.
        let mut updates: Vec<(usize, usize, RExpr)> = Vec::new(); // (temp id, stable id, new value)
        for &slot in slots {
            let cur = ns.frames[fi].locals[slot].clone();
            if matches!(cur, Abs::Ref(_)) {
                continue; // handled above
            }
            let id = self.stable_id(func, slot);
            if cur != Abs::Dyn(RExpr::Var(id)) {
                updates.push((self.loop_tmp(func, slot), id, cur.to_rexpr()));
            }
            ns.frames[fi].locals[slot] = Abs::Dyn(RExpr::Var(id));
        }
        for &(addr, idx) in fields {
            let Some(&cpc) = self.creation_pc.borrow().get(&addr) else { continue };
            let id = self.heap_field_id(cpc, idx);
            let cell: Option<&mut Abs> = match ns.heap.get_mut(&addr) {
                Some(o @ (HeapObj::Array(_) | HeapObj::Object { .. })) => o.children_mut().into_iter().nth(idx),
                _ => None,
            };
            let Some(cell) = cell else { continue };
            if matches!(cell, Abs::Ref(_)) {
                continue;
            }
            if *cell != Abs::Dyn(RExpr::Var(id)) {
                updates.push((id + 1, id, cell.to_rexpr()));
            }
            *cell = Abs::Dyn(RExpr::Var(id));
        }
        for i in 0..updates.len() {
            let (tmp, id, expr) = updates[i].clone();
            let read_later = updates[i + 1..]
                .iter()
                .any(|(_, _, e)| rexpr_contains(e, &|x| matches!(x, RExpr::Var(v) if *v == id)));
            if read_later {
                out.push(Op::Assign { var: tmp, expr });
                copies.push((id, tmp));
            } else {
                out.push(Op::Assign { var: id, expr });
            }
        }
        for (id, tmp) in copies {
            out.push(Op::Assign { var: id, expr: RExpr::Var(tmp) });
        }
        // Duplication profiling: every address in `seen` had a fresh construction
        // emitted by THIS materialize call (the top-level Ref slots plus every
        // nested object reachable from them). Bumping a per-address counter across
        // all materialize calls tells us how many distinct runtime objects one
        // abstract object was realized as. >= 2 means a write to one copy is
        // invisible to a read of another — the identity bug; `specialize_program`
        // then escapes that object's creation site eagerly. (Aliased reuses go
        // through the `seen.get` branch and emit a plain `Assign`, not a
        // construction, so they are correctly not counted.)
        if !seen.is_empty() {
            let mut counts = self.dup_counts.borrow_mut();
            for addr in seen.keys() {
                *counts.entry(*addr).or_insert(0) += 1;
            }
        }
    }

    /// A residual operation inside an active `try` would, at runtime, be able to
    /// throw past our goto-based catch. The body must therefore residualize a
    /// real `try`/`catch`. During the foldability probe we only *record* that
    /// this happened (`try_taint`); the real run never reaches here on the fold
    /// path (the probe already steered it to `residualize_try`).
    fn forbid_residual_in_try(&self, s: &State, _what: &str) {
        if !s.handlers.is_empty() {
            if self.probing.get() {
                if env_flag!("TRY_DEBUG") && !self.try_taint.get() {
                    eprintln!("[TRY] taint pc={} what={_what}", s.top().pc);
                }
                self.try_taint.set(true);
                return;
            }
            panic!(
                "residual operation inside an active try/catch reached the inline \
                 path; this should have been residualized (probe bug)"
            );
        }
    }

    /// The residual variable an emitted `catch` binds its exception to.
    fn exc_var(catch_pc: usize) -> usize {
        800_000 + catch_pc
    }

    /// Carve a single-frame state out of the top frame at `pc`, for bounded
    /// sub-specialization of a try region (the region only touches this frame,
    /// its callees, the shared heap, and globals). A `return` empties the frame
    /// and ends the sub-program; `halt_at` ends it at the region boundary.
    /// Would running the self-hosted built-in `fid` here unfold to
    /// straight-line code? The call is specialized on a copy of the state up
    /// to its return: it unfolds when that makes straight-line code (no runtime
    /// branch or loop) and no residual function.
    /// Otherwise the runtime's own method is the better residual: a copy of
    /// the self-hosted algorithm would only be a longer spelling of it.
    fn prelude_unfolds(&self, s: &State, fid: usize, args: &[Abs], this: &Abs, pc: usize) -> bool {
        let mut probe = s.clone();
        let f = probe.alloc(HeapObj::closure(fid, vec![]));
        self.call_unfolds(probe, Abs::Ref(f), args, this, pc)
    }

    /// Would calling `callee` (a closure in `s`) here unfold to straight-line
    /// code (see `prelude_unfolds`)?
    fn call_unfolds(&self, s: State, callee: Abs, args: &[Abs], this: &Abs, pc: usize) -> bool {
        let fid = match &callee {
            Abs::Ref(a) => match &s.heap[a] {
                HeapObj::Closure { fid, .. } => *fid,
                o => unreachable!("a probed call is of a closure: {o:?}"),
            },
            v => unreachable!("a probed call is of a closure: {v:?}"),
        };
        let mut probe = s;
        let top = probe.frames.pop().expect("a calling frame");
        probe.frames = vec![top];
        probe.handlers.clear();
        probe.pending_joins.clear();
        probe.top_mut().ostack.push(callee);
        probe.top_mut().ostack.extend(args.iter().cloned());
        let fns_before = self.residual_fns.borrow().len();
        let mut sink = Vec::new();
        let saved_known = self.probing_known_call.replace(true);
        let _ = self.do_call(&mut probe, args.len(), pc, &mut sink, this.clone(), RetMode::Value, Abs::Undef);
        self.probing_known_call.set(saved_known);
        if probe.frames.len() != 2 {
            // It became a residual call.
            return false;
        }
        // Run until control is back in the caller (just after the call), as
        // a probe: nothing the caller holds is written out at the end, so only
        // what the call itself makes counts.
        let resume = probe.frames[0].pc;
        let saved_probing = self.probing.replace(true);
        let saved_taint = self.try_taint.replace(false);
        self.halt_at.borrow_mut().push(resume);
        // (It stops at the first conditional transfer: one decides it.)
        let saved_straight = (self.straight_probe.replace(true), self.straight_failed.replace(false));
        let prog = crate::engine::specialize(self, probe);
        let failed = self.straight_failed.get();
        self.straight_probe.set(saved_straight.0);
        self.straight_failed.set(saved_straight.1);
        self.halt_at.borrow_mut().pop();
        self.probing.set(saved_probing);
        self.try_taint.set(saved_taint);
        if failed {
            return false;
        }
        // (Unrolled loop heads are chained blocks: straight-line code is a
        // program without a conditional transfer.)
        let straight = prog.blocks.iter().all(|b| !matches!(b.term, Terminator::Cond { .. }));
        if env_flag!("PRELUDE_DEBUG") {
            eprintln!("[PRELUDE] {} blocks={} straight={straight} new_fns={}", self.names[fid], prog.blocks.len(), self.residual_fns.borrow().len() - fns_before);
        }
        straight && self.residual_fns.borrow().len() == fns_before
    }

    /// A specialization inside this one (a residual function's body, a
    /// probe of a `try`): a whole program of its own, which no enclosing
    /// straight-line probe stops (see `prelude_unfolds`).
    fn specialize_nested(&self, start: State) -> Program<Op, Cond> {
        let saved = (self.straight_probe.replace(false), self.straight_failed.replace(false));
        let prog = crate::engine::specialize(self, start);
        self.straight_probe.set(saved.0);
        self.straight_failed.set(saved.1);
        prog
    }

    fn sole_frame_state(&self, s: &State, pc: usize) -> State {
        let mut f = s.top().clone();
        f.pc = pc;
        f.ostack.clear();
        State {
            frames: vec![f],
            heap: s.heap.clone(),
            next_addr: s.next_addr,
            pending_joins: Vec::new(),
            handlers: Vec::new(),
            fns: s.fns.clone(),
            globals: s.globals.clone(),
            escaped: s.escaped.clone(),
            branched_since_head: s.branched_since_head,
            facts: s.facts.clone(),
        }
    }

    /// Foldability probe: re-specialize the try region (body with throws modeled
    /// to the catch) on a clone, bounded at `end`. If a may-throw residual op
    /// would be emitted, `try_taint` is set. Returns true when the region folds
    /// (no runtime `try` needed).
    fn try_folds(&self, s: &State, handler: &Handler, _body_end: usize, end: usize) -> bool {
        let body_pc = s.top().pc + 1;
        let mut probe = self.sole_frame_state(s, body_pc);
        probe.handlers.push(Handler {
            catch_pc: handler.catch_pc,
            exc_slot: handler.exc_slot,
            frame_depth: 1,
            ostack_depth: 0,
        });
        // Save/restore `probing` and `try_taint`: a probed body can itself contain
        // a `try`, whose `PushHandler` re-enters `try_folds`. Without save/restore
        // the inner probe would reset the OUTER probe's `probing` flag to false
        // (so a later residual op in the outer probe would panic instead of taint)
        // and clobber its accumulated taint. (Same hazard `residual_fn_for` guards.)
        let saved_probing = self.probing.replace(true);
        let saved_taint = self.try_taint.replace(false);
        self.halt_at.borrow_mut().push(end);
        let _ = self.specialize_nested(probe);
        self.halt_at.borrow_mut().pop();
        let folds = !self.try_taint.get();
        self.probing.set(saved_probing);
        self.try_taint.set(saved_taint);
        folds
    }

    /// Emit a residual `try`/`catch` for a body that can't fully fold. Everything
    /// the region can touch is first materialized to residual variables so the
    /// continuation sees the (now runtime) state; the body and catch are then
    /// specialized as nested programs over that fully-residual state.
    fn residualize_try(
        &self,
        s: &mut State,
        catch_pc: usize,
        exc_slot: Option<usize>,
        body_end: usize,
        end: usize,
        out: &mut Vec<Op>,
    ) -> Step<Js> {
        // A `continue`/`break` inside this residual `try` that targets an
        // enclosing loop makes the nested specialization below jump back to the
        // loop head and re-enter this same `try`, recursing without bound. Detect
        // that re-entry and fail with a clear, catchable error rather than
        // overflowing the stack. (The sound complete fix is to thread the
        // non-local exit out of the residual sub-program; not yet done.)
        if self.residual_try_stack.borrow().contains(&catch_pc) {
            panic!(
                "`continue`/`break` out of a residualized `try`/`catch` back into an \
                 enclosing loop is not yet supported (would not terminate)"
            );
        }
        self.residual_try_stack.borrow_mut().push(catch_pc);

        self.materialize_all(s, out);
        // The body writes globals in place (and may throw after some), and
        // the catch and the code after the `try` cannot know which: tracked
        // globals are written out and forgotten first.
        self.sync_globals(s, true, out);
        // Body/catch run with eager top-frame stores so their effects residualize
        // in source order (sound under may-throw ops).
        let prev_eager = self.eager_stores.replace(true);
        // Body: no handler (a runtime throw is caught by the emitted `catch`),
        // bounded at the `PopHandler` (normal completion).
        let body_pc = s.top().pc + 1;
        let body_state = self.sole_frame_state(s, body_pc);
        self.halt_at.borrow_mut().push(body_end);
        let body = self.specialize_nested(body_state);
        self.halt_at.borrow_mut().pop();
        // Catch: the exception is a runtime value bound to a residual variable.
        let ev = Js::exc_var(catch_pc);
        let mut catch_state = self.sole_frame_state(s, catch_pc);
        if let Some(slot) = exc_slot {
            catch_state.frames[0].locals[slot] = Abs::Dyn(RExpr::Var(ev));
        }
        self.halt_at.borrow_mut().push(end);
        let catch_body = self.specialize_nested(catch_state);
        self.halt_at.borrow_mut().pop();
        self.eager_stores.set(prev_eager);
        self.residual_try_stack.borrow_mut().pop();
        out.push(Op::Try { body, catch_slot: exc_slot.map(|_| ev), catch_body, finally_body: None });
        s.top_mut().pc = end;
        Step::Continue
    }

    /// A residual `try { body } finally { .. }` for a native `finally` region
    /// whose body starts after the current `TryFinally` instruction: like
    /// `residualize_try`, the frame goes to its stable variables, then the body
    /// (to `body_end`) and the finally (to `end`) are nested programs.
    fn residualize_try_finally(&self, s: &mut State, body_end: usize, end: usize, out: &mut Vec<Op>) -> Step<Js> {
        self.materialize_all(s, out);
        // (Tracked globals, as for `residualize_try`.)
        self.sync_globals(s, true, out);
        let prev_eager = self.eager_stores.replace(true);
        let body_pc = s.top().pc + 1;
        let body_state = self.sole_frame_state(s, body_pc);
        self.halt_at.borrow_mut().push(body_end);
        let body = self.specialize_nested(body_state);
        self.halt_at.borrow_mut().pop();
        let fin_state = self.sole_frame_state(s, body_end);
        self.halt_at.borrow_mut().push(end);
        let finally_body = self.specialize_nested(fin_state);
        self.halt_at.borrow_mut().pop();
        self.eager_stores.set(prev_eager);
        out.push(Op::Try {
            body,
            catch_slot: None,
            catch_body: Program { blocks: vec![crate::residual::Block { ops: vec![], term: Terminator::Halt }], entry: BlockId(0) },
            finally_body: Some(finally_body),
        });
        s.top_mut().pc = end;
        Step::Continue
    }

    /// Materialize the whole top frame to its *stable* residual variables: escape
    /// every heap object it can reach (so aliases collapse to one residual var),
    /// then lift EVERY slot (not just static ones) to its `stable_id`. Lifting
    /// every slot — including already-dynamic ones — is what makes a residual
    /// `try` sound: the body/catch sub-programs and the continuation then all name
    /// a given slot the same way, so a modification the body writes back at its
    /// boundary (see the `halt_at` materialize in `step`) is read by the
    /// continuation. After this the frame is entirely dynamic.
    fn materialize_all(&self, s: &mut State, out: &mut Vec<Op>) {
        let fi = s.frames.len() - 1;
        let mut escaped = std::collections::HashSet::new();
        for slot in 0..s.frames[fi].locals.len() {
            if let Abs::Ref(addr) = s.frames[fi].locals[slot] {
                let _ = self.escape(s, addr, &mut escaped, out);
            }
        }
        let slots: Vec<usize> = (0..s.frames[fi].locals.len()).collect();
        self.materialize(s, &slots, out);
    }

    /// Is `slot` of function `func` possibly read at or after `pc` (before being
    /// overwritten)? Conservatively true when liveness wasn't computed.
    fn is_live(&self, func: usize, pc: usize, slot: usize) -> bool {
        if slot >= self.nslots[func] {
            return true;
        }
        match self.live_in.get(pc).and_then(|l| l.as_ref()) {
            Some(bits) => bits[slot / 64] & (1u64 << (slot % 64)) != 0,
            None => true,
        }
    }

    /// Reset every dead local (in every frame, at that frame's resume pc) to
    /// `undefined`. Sound because a dead slot is overwritten before any read.
    fn clear_dead(&self, s: &mut State) {
        for f in s.frames.iter_mut() {
            self.clear_dead_frame(f);
        }
    }

    /// `clear_dead` of the activations that ran since they were cleared
    /// (`Frame::cleared_at`): the same state.
    fn clear_dead_moved(&self, s: &mut State) {
        for f in s.frames.iter_mut() {
            if f.cleared_at != f.pc {
                self.clear_dead_frame(f);
            }
        }
    }

    fn clear_dead_frame(&self, f: &mut Frame) {
        for slot in 0..f.locals.len() {
            if !self.is_live(f.func, f.pc, slot) {
                f.locals[slot] = Abs::Undef;
            }
        }
        f.cleared_at = f.pc;
    }

    fn stable_id(&self, func: usize, slot: usize) -> usize {
        // Reserve a deterministic band of ids for loop/if materialization,
        // disjoint from input vars (which are small).
        1_000 + func * 64 + slot
    }

    /// Scratch var for the parallel-update snapshot in `materialize`. Disjoint
    /// from the other id bands.
    fn loop_tmp(&self, func: usize, slot: usize) -> usize {
        700_000 + func * 256 + slot
    }
}

// ---------------------------------------------------------------------------
// Oracles
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum JsVal {
    Num(JsNum),
    Str(String),
    Bool(bool),
    Undef,
    Null,
    Ref(usize),
}

enum CHeap {
    Object(Vec<(String, JsVal)>),
    Array(Vec<JsVal>),
    Closure { fid: usize, captured: Vec<JsVal> },
}

impl Js {
    fn cbin(op: Bop, a: &JsVal, b: &JsVal) -> JsVal {
        match (a, b) {
            (JsVal::Num(x), JsVal::Num(y)) => match num_bin(op, *x, *y) {
                NumRes::Num(n) => JsVal::Num(n),
                NumRes::Bool(b) => JsVal::Bool(b),
            },
            (JsVal::Str(x), JsVal::Str(y)) => match op {
                Bop::Add => JsVal::Str(format!("{x}{y}")),
                Bop::Eq => JsVal::Bool(x == y),
                Bop::Ne => JsVal::Bool(x != y),
                _ => panic!("bad string op"),
            },
            (JsVal::Bool(x), JsVal::Bool(y)) => match op {
                Bop::Eq => JsVal::Bool(x == y),
                Bop::Ne => JsVal::Bool(x != y),
                _ => panic!("bad bool op"),
            },
            (_, _) if matches!(op, Bop::Eq | Bop::Ne) => {
                let eq = match (a, b) {
                    (JsVal::Null, JsVal::Null) | (JsVal::Undef, JsVal::Undef) => true,
                    (JsVal::Num(x), JsVal::Num(y)) => x.js_eq(*y),
                    (JsVal::Str(x), JsVal::Str(y)) => x == y,
                    (JsVal::Bool(x), JsVal::Bool(y)) => x == y,
                    (JsVal::Ref(x), JsVal::Ref(y)) => x == y,
                    _ => false,
                };
                JsVal::Bool(if op == Bop::Eq { eq } else { !eq })
            }
            _ => panic!("bad operand types in reference interpreter"),
        }
    }

    fn ctruthy(v: &JsVal) -> bool {
        match v {
            JsVal::Num(n) => n.truthy(),
            JsVal::Str(s) => !s.is_empty(),
            JsVal::Bool(b) => *b,
            JsVal::Undef => false,
            JsVal::Null => false,
            JsVal::Ref(_) => true,
        }
    }

    /// Reference interpreter (ground truth) over the bytecode.
    pub fn run_reference(&self, input: i64) -> DeepVal {
        let mut heap: Vec<CHeap> = Vec::new();
        let mut locals = vec![JsVal::Undef; self.nslots[self.main]];
        if self.nparams[self.main] >= 1 {
            locals[self.ncaptured[self.main]] = JsVal::Num(JsNum::int(input));
        }
        let v = self.run_ref_fn(self.main, locals, &mut heap, 0);
        deep(&v, &heap)
    }

    fn run_ref_fn(&self, fid: usize, locals: Vec<JsVal>, heap: &mut Vec<CHeap>, depth: usize) -> JsVal {
        if depth > 100_000 {
            panic!("reference recursion too deep");
        }
        let mut locals = locals;
        let mut ostack: Vec<JsVal> = Vec::new();
        let mut pc = self.entries[fid];
        loop {
            match &self.code[pc] {
                Instr::PushNum(n) => ostack.push(JsVal::Num(*n)),
                Instr::PushStr(s) => ostack.push(JsVal::Str(s.clone())),
                Instr::PushBigInt(_) => panic!(
                    "the Rust reference interpreter does not model BigInt; validate with the Node oracle"
                ),
                Instr::PushVerbatim(..) => panic!(
                    "the Rust reference interpreter cannot run a function kept as source; validate with the Node oracle"
                ),
                Instr::PushBool(b) => ostack.push(JsVal::Bool(*b)),
                Instr::AssumeType(..) | Instr::FinalCell(_) => {}
                Instr::PushUndef => ostack.push(JsVal::Undef),
                Instr::PushNull => ostack.push(JsVal::Null),
                Instr::PushThis => panic!(
                    "the Rust reference interpreter cannot evaluate `this`; validate \
                     with the Node oracle"
                ),
                Instr::Load(slot) => ostack.push(locals[*slot].clone()),
                Instr::Snapshot | Instr::MarkClass => {} // identity for concrete execution
                Instr::Store(slot) => locals[*slot] = ostack.pop().unwrap(),
                Instr::Pop => {
                    ostack.pop();
                }
                Instr::Dup => {
                    let v = ostack.last().cloned().unwrap();
                    ostack.push(v);
                }
                Instr::Bin(op) => {
                    let b = ostack.pop().unwrap();
                    let a = ostack.pop().unwrap();
                    ostack.push(Js::cbin(*op, &a, &b));
                }
                Instr::NewObject(keys) => {
                    let base = ostack.len() - keys.len();
                    let vals: Vec<JsVal> = ostack.split_off(base);
                    let fields = keys.iter().cloned().zip(vals).collect();
                    let addr = heap.len();
                    heap.push(CHeap::Object(fields));
                    ostack.push(JsVal::Ref(addr));
                }
                Instr::NewArray(n) => {
                    let base = ostack.len() - n;
                    let vals: Vec<JsVal> = ostack.split_off(base);
                    let addr = heap.len();
                    heap.push(CHeap::Array(vals));
                    ostack.push(JsVal::Ref(addr));
                }
                Instr::GetProp(k) => {
                    let o = ostack.pop().unwrap();
                    let v = match (&o, k.as_str()) {
                        (JsVal::Ref(a), _) => match &heap[*a] {
                            CHeap::Object(f) => f
                                .iter()
                                .find(|(fk, _)| fk == k)
                                .map(|(_, v)| v.clone())
                                .unwrap_or(JsVal::Undef),
                            CHeap::Array(e) if k == "length" => JsVal::Num(JsNum::int(e.len() as i64)),
                            _ => panic!("bad prop"),
                        },
                        _ => panic!("prop on non-ref"),
                    };
                    ostack.push(v);
                }
                Instr::SetPropOp(k) => {
                    let v = ostack.pop().unwrap();
                    let o = ostack.pop().unwrap();
                    if let JsVal::Ref(a) = o {
                        if let CHeap::Object(f) = &mut heap[a] {
                            if let Some(slot) = f.iter_mut().find(|(fk, _)| fk == k) {
                                slot.1 = v;
                            } else {
                                f.push((k.clone(), v));
                            }
                        }
                    }
                }
                Instr::SetIndexOp => {
                    let v = ostack.pop().unwrap();
                    let i = ostack.pop().unwrap();
                    let a = ostack.pop().unwrap();
                    match (a, i) {
                        (JsVal::Ref(ad), JsVal::Num(n)) => {
                            if let CHeap::Array(e) = &mut heap[ad] {
                                let n = n.as_index().expect("reference interpreter: non-index array subscript");
                                if n >= e.len() {
                                    e.resize(n + 1, JsVal::Undef);
                                }
                                e[n] = v;
                            } else {
                                panic!("indexed write on non-array");
                            }
                        }
                        _ => panic!("indexed write needs a ref array and numeric index"),
                    }
                }
                Instr::DeletePropOp(k) => {
                    let o = ostack.pop().unwrap();
                    if let JsVal::Ref(ad) = o {
                        if let CHeap::Object(f) = &mut heap[ad] {
                            f.retain(|(fk, _)| fk != k);
                        } else {
                            panic!("delete property on non-object");
                        }
                    } else {
                        panic!("delete property on non-ref");
                    }
                }
                Instr::SetGlobalOp(name) => panic!(
                    "the Rust reference interpreter cannot assign the global `{name}`; \
                     validate with the Node oracle"
                ),
                Instr::DeleteIndexOp => {
                    let i = ostack.pop().unwrap();
                    let a = ostack.pop().unwrap();
                    match (a, i) {
                        (JsVal::Ref(ad), JsVal::Num(n)) => match &mut heap[ad] {
                            CHeap::Array(e) => {
                                let n = n.as_index().expect("reference interpreter: non-index array subscript");
                                if n < e.len() {
                                    e[n] = JsVal::Undef;
                                }
                            }
                            _ => panic!("delete index on non-array"),
                        },
                        (JsVal::Ref(ad), JsVal::Str(k)) => {
                            if let CHeap::Object(f) = &mut heap[ad] {
                                f.retain(|(fk, _)| *fk != k);
                            }
                        }
                        _ => panic!("delete index needs a ref and num/str index"),
                    }
                }
                // A coercibility check is a pure no-op for a valid receiver; a
                // null/undefined receiver makes the following member op panic
                // (the reference interpreter models a throw as a panic, and Node
                // is the oracle for genuinely-throwing programs).
                Instr::ChkCoercible(_) => {}
                Instr::PushArr => {
                    let v = ostack.pop().unwrap();
                    let a = ostack.pop().unwrap();
                    if let JsVal::Ref(ad) = a {
                        if let CHeap::Array(e) = &mut heap[ad] {
                            e.push(v);
                        } else {
                            panic!("push on non-array");
                        }
                    } else {
                        panic!("push on non-ref");
                    }
                }
                Instr::GetIndex => {
                    let i = ostack.pop().unwrap();
                    let a = ostack.pop().unwrap();
                    let ad = match a {
                        JsVal::Ref(ad) => ad,
                        _ => panic!("index non-ref"),
                    };
                    let v = match (&heap[ad], &i) {
                        (CHeap::Array(e), JsVal::Num(ix)) => {
                            ix.as_index().and_then(|i| e.get(i)).cloned().unwrap_or(JsVal::Undef)
                        }
                        (CHeap::Object(f), JsVal::Str(k)) => f
                            .iter()
                            .find(|(fk, _)| fk == k)
                            .map(|(_, v)| v.clone())
                            .unwrap_or(JsVal::Undef),
                        _ => panic!("bad index/key"),
                    };
                    ostack.push(v);
                }
                Instr::PushFunc(fid) => {
                    let addr = heap.len();
                    heap.push(CHeap::Closure {
                        fid: *fid,
                        captured: Vec::new(),
                    });
                    ostack.push(JsVal::Ref(addr));
                }
                Instr::MakeClosure(fid, ncap) => {
                    let base = ostack.len() - ncap;
                    let captured: Vec<JsVal> = ostack.split_off(base);
                    let addr = heap.len();
                    heap.push(CHeap::Closure {
                        fid: *fid,
                        captured,
                    });
                    ostack.push(JsVal::Ref(addr));
                }
                Instr::OpaqueOp { op, arity } => {
                    let base = ostack.len() - arity;
                    let xs = ostack.split_off(base);
                    let v = opaque_on_prims(op, &xs).unwrap_or_else(|| {
                        panic!(
                            "the Rust reference interpreter cannot evaluate the unmodeled \
                             operator `{op}` here; validate pass-through programs with the Node oracle"
                        )
                    });
                    ostack.push(v);
                }
                Instr::PushGlobal(name) => panic!(
                    "the Rust reference interpreter cannot resolve the runtime global \
                     `{name}`; validate pass-through programs with the Node oracle"
                ),
                Instr::PushHandler { .. } | Instr::TryFinally { .. } | Instr::PopHandler | Instr::Throw => panic!(
                    "the Rust reference interpreter does not model exceptions; validate \
                     try/catch programs with the Node oracle"
                ),
                Instr::NewOp(_) => panic!(
                    "the Rust reference interpreter cannot evaluate `new`; validate \
                     pass-through programs with the Node oracle"
                ),
                Instr::DefineProp { .. }
                | Instr::DefineAccessor { .. }
                | Instr::CopyProps
                | Instr::SetProto
                | Instr::GetProto
                | Instr::SuperCall(_)
                | Instr::SuperCallSpread
                | Instr::PushNewTarget
                | Instr::GetIter
                | Instr::IterClose
                | Instr::Yield
                | Instr::Await
                | Instr::DeleteValue
                | Instr::NewRegExp { .. } => panic!(
                    "the Rust reference interpreter does not model property definitions or \
                     prototypes; validate such programs with the Node oracle"
                ),
                Instr::Call(nargs) | Instr::CallMethod(nargs) => {
                    let base = ostack.len() - nargs;
                    let args: Vec<JsVal> = ostack.split_off(base);
                    let callee = ostack.pop().unwrap();
                    // (This interpreter does not model `this`: `PushThis`
                    // panics, so the receiver is simply dropped.)
                    if matches!(&self.code[pc], Instr::CallMethod(_)) {
                        ostack.pop();
                    }
                    let (cfid, captured) = match callee {
                        JsVal::Ref(a) => match &heap[a] {
                            CHeap::Closure { fid, captured } => (*fid, captured.clone()),
                            _ => panic!("call non-fn"),
                        },
                        _ => panic!("call non-ref"),
                    };
                    let mut clocals = vec![JsVal::Undef; self.nslots[cfid]];
                    for (i, c) in captured.into_iter().enumerate() {
                        clocals[i] = c;
                    }
                    for (i, a) in args.into_iter().enumerate() {
                        let slot = self.ncaptured[cfid] + i;
                        if slot < clocals.len() {
                            clocals[slot] = a;
                        }
                    }
                    let r = self.run_ref_fn(cfid, clocals, heap, depth + 1);
                    ostack.push(r);
                }
                Instr::Jmp(t) => {
                    pc = *t;
                    continue;
                }
                Instr::JmpIfFalsy(t) => {
                    let c = ostack.pop().unwrap();
                    pc = if !Js::ctruthy(&c) { *t } else { pc + 1 };
                    continue;
                }
                Instr::Ret => return ostack.pop().unwrap_or(JsVal::Undef),
                Instr::RerunAtRuntime => panic!(
                    "the Rust reference interpreter cannot run a direct `eval`; validate with the Node oracle"
                ),
            }
            pc += 1;
        }
    }

    /// Execute the residual program.
    pub fn run_residual(&self, prog: &Program<Op, Cond>, input: i64) -> DeepVal {
        let mut store: HashMap<usize, JsVal> = HashMap::new();
        let mut heap: Vec<CHeap> = Vec::new();
        store.insert(self.input_var(), JsVal::Num(JsNum::int(input)));
        let mut ret = JsVal::Undef;
        let mut bid = prog.entry;
        let mut budget = 100_000_000u64;
        loop {
            let block = &prog.blocks[bid.0];
            for op in &block.ops {
                match op {
                    Op::Assign { var, expr } => {
                        let v = eval_rexpr(expr, &store, &mut heap);
                        store.insert(*var, v);
                    }
                    Op::Return(e) => ret = eval_rexpr(e, &store, &mut heap),
                    Op::Effect(e) => {
                        eval_rexpr(e, &store, &mut heap);
                    }
                    Op::NewObject { dst, fields } => {
                        let f = fields
                            .iter()
                            .map(|(k, e)| (k.clone(), eval_rexpr(e, &store, &mut heap)))
                            .collect();
                        let addr = heap.len();
                        heap.push(CHeap::Object(f));
                        store.insert(*dst, JsVal::Ref(addr));
                    }
                    Op::NewArray { dst, elems } => {
                        let e = elems.iter().map(|e| eval_rexpr(e, &store, &mut heap)).collect();
                        let addr = heap.len();
                        heap.push(CHeap::Array(e));
                        store.insert(*dst, JsVal::Ref(addr));
                    }
                    Op::PushOp { arr, val } => {
                        let v = eval_rexpr(val, &store, &mut heap);
                        match eval_rexpr(arr, &store, &mut heap) {
                            JsVal::Ref(addr) => match &mut heap[addr] {
                                CHeap::Array(e) => e.push(v),
                                _ => panic!("push on non-array"),
                            },
                            _ => panic!("push on a non-array value"),
                        }
                    }
                    Op::SetIndex { arr, index, val } => {
                        let i = eval_rexpr(index, &store, &mut heap);
                        let v = eval_rexpr(val, &store, &mut heap);
                        let n = match i {
                            JsVal::Num(n) => n.as_index().expect("reference interpreter: non-index array subscript"),
                            _ => panic!("indexed write needs a numeric index"),
                        };
                        match eval_rexpr(arr, &store, &mut heap) {
                            JsVal::Ref(addr) => match &mut heap[addr] {
                                CHeap::Array(e) => {
                                    if n >= e.len() {
                                        e.resize(n + 1, JsVal::Undef);
                                    }
                                    e[n] = v;
                                }
                                _ => panic!("indexed write on non-array"),
                            },
                            _ => panic!("indexed write on a non-array value"),
                        }
                    }
                    // `Op::Eval` binds a single-evaluated value to a temp (a
                    // snapshot of an update result, a frozen reader, ...). Evaluate
                    // it like an assignment; `eval_rexpr` still panics on a
                    // genuinely unmodeled call/opaque expr (the opaque-call form of
                    // `Op::Eval`), so pass-through programs are still Node-only.
                    Op::Eval { dst, expr } => {
                        let v = eval_rexpr(expr, &store, &mut heap);
                        store.insert(*dst, v);
                    }
                    Op::SetProp { obj, key, val } => {
                        let v = eval_rexpr(val, &store, &mut heap);
                        match eval_rexpr(obj, &store, &mut heap) {
                            JsVal::Ref(addr) => match &mut heap[addr] {
                                CHeap::Object(fields) => {
                                    if let Some(slot) = fields.iter_mut().find(|(k, _)| k == key) {
                                        slot.1 = v;
                                    } else {
                                        fields.push((key.clone(), v));
                                    }
                                }
                                _ => panic!("property write on non-object"),
                            },
                            _ => panic!("property write on a non-object value"),
                        }
                    }
                    Op::DeleteProp { obj, key } => match eval_rexpr(obj, &store, &mut heap) {
                        JsVal::Ref(addr) => {
                            if let CHeap::Object(fields) = &mut heap[addr] {
                                fields.retain(|(k, _)| k != key);
                            }
                        }
                        _ => panic!("property delete on a non-object value"),
                    },
                    Op::DeleteIndex { arr, index } => {
                        let i = eval_rexpr(index, &store, &mut heap);
                        match (eval_rexpr(arr, &store, &mut heap), i) {
                            (JsVal::Ref(addr), JsVal::Num(n)) => match &mut heap[addr] {
                                CHeap::Array(e) => {
                                    let n = n.as_index().expect("reference interpreter: non-index array subscript");
                                    if n < e.len() {
                                        e[n] = JsVal::Undef;
                                    }
                                }
                                _ => panic!("indexed delete on non-array"),
                            },
                            _ => panic!("indexed delete needs a ref array and numeric index"),
                        }
                    }
                    Op::Throw(e) => {
                        let v = eval_rexpr(e, &store, &mut heap);
                        panic!("uncaught residual throw: {v:?}");
                    }
                    Op::AssignGlobal { name, .. } => panic!(
                        "the Rust residual interpreter cannot assign the global `{name}`; \
                         validate with the Node oracle"
                    ),
                    Op::Try { .. } => panic!(
                        "the Rust residual interpreter does not execute `try`/`catch`; \
                         validate residual exceptions with the Node oracle"
                    ),
                }
            }
            match &block.term {
                Terminator::Halt => break,
                Terminator::Br(b) => bid = *b,
                Terminator::Cond {
                    cond: Cond::Falsy(e),
                    t,
                    f,
                } => {
                    bid = if !Js::ctruthy(&eval_rexpr(e, &store, &mut heap)) {
                        *t
                    } else {
                        *f
                    }
                }
                Terminator::Unset => panic!("unset terminator"),
            }
            budget -= 1;
            if budget == 0 {
                panic!("residual exceeded budget");
            }
        }
        deep(&ret, &heap)
    }

    pub fn dump(&self, prog: &Program<Op, Cond>) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        for (i, b) in prog.blocks.iter().enumerate() {
            let lead = if BlockId(i) == prog.entry { " (entry)" } else { "" };
            writeln!(s, "b{i}:{lead}").unwrap();
            for op in &b.ops {
                match op {
                    Op::Assign { var, expr } => {
                        writeln!(s, "    v{var} := {}", fmt_rexpr(expr)).unwrap()
                    }
                    Op::Return(e) => writeln!(s, "    return {}", fmt_rexpr(e)).unwrap(),
                    Op::NewObject { dst, fields } => {
                        let fs: Vec<String> = fields
                            .iter()
                            .map(|(k, e)| format!("{k}: {}", fmt_rexpr(e)))
                            .collect();
                        writeln!(s, "    v{dst} := {{{}}}", fs.join(", ")).unwrap()
                    }
                    Op::NewArray { dst, elems } => {
                        let es: Vec<String> = elems.iter().map(fmt_rexpr).collect();
                        writeln!(s, "    v{dst} := [{}]", es.join(", ")).unwrap()
                    }
                    Op::PushOp { arr, val } => {
                        writeln!(s, "    {}.push({})", fmt_rexpr(arr), fmt_rexpr(val)).unwrap()
                    }
                    Op::SetIndex { arr, index, val } => writeln!(
                        s,
                        "    {}[{}] := {}",
                        fmt_rexpr(arr),
                        fmt_rexpr(index),
                        fmt_rexpr(val)
                    )
                    .unwrap(),
                    Op::Eval { dst, expr } => {
                        writeln!(s, "    v{dst} := {}", fmt_rexpr(expr)).unwrap()
                    }
                    Op::SetProp { obj, key, val } => {
                        writeln!(s, "    {}.{key} := {}", fmt_rexpr(obj), fmt_rexpr(val)).unwrap()
                    }
                    Op::DeleteProp { obj, key } => {
                        writeln!(s, "    delete {}.{key}", fmt_rexpr(obj)).unwrap()
                    }
                    Op::DeleteIndex { arr, index } => {
                        writeln!(s, "    delete {}[{}]", fmt_rexpr(arr), fmt_rexpr(index)).unwrap()
                    }
                    Op::Throw(e) => writeln!(s, "    throw {}", fmt_rexpr(e)).unwrap(),
                    Op::Effect(e) => writeln!(s, "    {}", fmt_rexpr(e)).unwrap(),
                    Op::AssignGlobal { name, expr } => {
                        writeln!(s, "    {name} := {}", fmt_rexpr(expr)).unwrap()
                    }
                    Op::Try { body, catch_slot, catch_body, finally_body } => {
                        let cs = catch_slot.map(|v| format!("v{v}")).unwrap_or_default();
                        let fin = finally_body.as_ref().map_or(String::new(), |f| format!(" finally {{ {} blocks }}", f.blocks.len()));
                        writeln!(s, "    try {{ {} blocks }} catch ({cs}) {{ {} blocks }}{fin}",
                            body.blocks.len(), catch_body.blocks.len()).unwrap()
                    }
                }
            }
            match &b.term {
                Terminator::Unset => writeln!(s, "    <unset>").unwrap(),
                Terminator::Halt => writeln!(s, "    halt").unwrap(),
                Terminator::Br(t) => writeln!(s, "    br b{}", t.0).unwrap(),
                Terminator::Cond {
                    cond: Cond::Falsy(e),
                    t,
                    f,
                } => writeln!(s, "    if !{} -> b{} else b{}", fmt_rexpr(e), t.0, f.0).unwrap(),
            }
        }
        s
    }
}

/// Guard the soundness boundary of the v1 exception model: a `try` body is only
/// handled when it fully specializes (modeled `throw` becomes control flow). A
/// residual operation that could throw at runtime would escape the goto-based
/// catch, so emitting one while a handler is active is a hard error for now.
fn as_ref_addr(v: &Abs) -> Option<usize> {
    if let Abs::Ref(a) = v {
        Some(*a)
    } else {
        None
    }
}

/// A canonical form of a state for memoization: heap addresses are renumbered in
/// reachability order from the roots (frame locals/operand stacks, in order),
/// and unreachable objects are dropped. Two states whose reachable heaps are
/// isomorphic — same shape, different concrete addresses, or differing only by
/// dead objects — map to the SAME canonical state, hence the same memo key, and
/// share a residual block. Without this a loop that allocates fresh objects each
/// iteration never memo-ties (the addresses always differ). `next_addr`,
/// `pending_joins`, and `handlers` carry no heap addresses to renumber.
fn canonicalize_state(s: &State) -> State {
    use std::collections::HashMap;
    let mut mapping: HashMap<usize, usize> = HashMap::new();
    let mut order: Vec<usize> = Vec::new();
    let visit = |a: usize, m: &mut HashMap<usize, usize>, o: &mut Vec<usize>| {
        if !m.contains_key(&a) {
            m.insert(a, m.len());
            o.push(a);
        }
    };
    for v in s.fns.values().chain(s.globals.values().map(|(v, _)| v)).chain(s.frames.iter().flat_map(|f| f.values())) {
        if let Abs::Ref(a) = v {
            visit(*a, &mut mapping, &mut order);
        }
    }
    let mut i = 0;
    while i < order.len() {
        let addr = order[i];
        i += 1;
        if let Some(obj) = s.heap.get(&addr) {
            let kids: Vec<usize> = obj.child_refs();
            for c in kids {
                visit(c, &mut mapping, &mut order);
            }
        }
    }
    let remap = |v: &Abs| -> Abs {
        match v {
            Abs::Ref(a) => Abs::Ref(*mapping.get(a).unwrap_or(a)),
            other => other.clone(),
        }
    };
    let mut new_heap: Heap = Heap::new();
    for (old, &new) in mapping.iter() {
        if let Some(shared) = s.heap.get_shared(old) {
            // (One the renumbering leaves as it is is shared.)
            let unchanged = match &**shared {
                HeapObj::Builtin { data, .. } if !data.has_refs() => true,
                o => o.children().into_iter().all(|c| remap(c) == *c),
            };
            if unchanged {
                new_heap.insert_shared(new, shared.clone());
            } else {
                new_heap.insert(new, shared.map_children(&remap));
            }
        }
    }
    let new_frames = s
        .frames
        .iter()
        .map(|f| Frame {
            pc: f.pc,
            func: f.func,
            locals: f.locals.iter().map(&remap).collect(),
            ostack: f.ostack.iter().map(&remap).collect(),
            dyn_ctl: f.dyn_ctl,
            branched: f.branched,
            yields: f.yields,
            entry_skel: f.entry_skel.clone(),
            this: remap(&f.this),
            ret: f.ret,
            new_target: if remap(&f.new_target) == *f.new_target { f.new_target.clone() } else { std::rc::Rc::new(remap(&f.new_target)) },
            generator: if remap(&f.generator) == *f.generator { f.generator.clone() } else { std::rc::Rc::new(remap(&f.generator)) },
            cleared_at: f.cleared_at,
        })
        .collect();
    State {
        frames: new_frames,
        heap: new_heap,
        next_addr: mapping.len(),
        pending_joins: s.pending_joins.clone(),
        handlers: s.handlers.clone(),
        // (Shared when the renumbering changes nothing in them.)
        fns: if s.fns.values().all(|v| remap(v) == *v) { s.fns.clone() } else { s.fns.iter().map(|(f, v)| (*f, remap(v))).collect() },
        globals: if s.globals.values().all(|(v, _)| remap(v) == *v) {
            s.globals.clone()
        } else {
            s.globals.iter().map(|(k, (v, d))| (k.clone(), (remap(v), *d))).collect()
        },
        escaped: im::OrdSet::new(),
        branched_since_head: false,
        facts: s.facts.clone(),
    }
}

/// Two states equal but for their facts.
fn same_but_facts(a: &State, b: &State) -> bool {
    if a.facts == b.facts {
        return false;
    }
    let mut a2 = a.clone();
    a2.facts = b.facts.clone();
    a2 == *b || canonicalize_state(&a2) == canonicalize_state(b)
}

/// Call `f` on `e` and every expression inside it.
fn visit_rexpr(e: &RExpr, f: &mut dyn FnMut(&RExpr)) {
    f(e);
    match e {
        RExpr::Bin(_, a, b) | RExpr::Index(a, b) => {
            visit_rexpr(a, f);
            visit_rexpr(b, f);
        }
        RExpr::Get(o, _) | RExpr::Yield(o) | RExpr::Await(o) | RExpr::Delete(o) | RExpr::OwnMember { obj: o, .. } => visit_rexpr(o, f),
        RExpr::Opaque(_, xs) | RExpr::FnRef { caps: xs, .. } | RExpr::ArrayLit(xs) => xs.iter().for_each(|x| visit_rexpr(x, f)),
        RExpr::Call(c, xs) | RExpr::New(c, xs) => {
            visit_rexpr(c, f);
            xs.iter().for_each(|x| visit_rexpr(x, f));
        }
        RExpr::BoundMethod { func, recv } => {
            visit_rexpr(func, f);
            visit_rexpr(recv, f);
        }
        RExpr::ObjectLit(fs) => fs.iter().for_each(|(_, x)| visit_rexpr(x, f)),
        RExpr::ClassSrc { parent, caps, .. } => {
            if let Some(p) = parent {
                visit_rexpr(p, f);
            }
            caps.iter().for_each(|x| visit_rexpr(x, f));
        }
        _ => {}
    }
}

/// The residual functions `prog` makes or refers to, and those they do, of
/// `fns` (by index).
fn reachable_residual_fns(prog: &Program<Op, Cond>, fns: &[ResidualFn]) -> std::collections::HashSet<usize> {
    fn expr(e: &RExpr, out: &mut Vec<usize>) {
        visit_rexpr(e, &mut |x| {
            if let RExpr::FnRef { rfid, .. } | RExpr::NewFn { rfid } = x {
                out.push(*rfid);
            }
        })
    }
    fn refs(prog: &Program<Op, Cond>, out: &mut Vec<usize>) {
        for b in &prog.blocks {
            for op in &b.ops {
                if let Op::Try { body, catch_body, finally_body, .. } = op {
                    refs(body, out);
                    refs(catch_body, out);
                    if let Some(f) = finally_body {
                        refs(f, out);
                    }
                    continue;
                }
                for e in crate::inline::op_exprs(op) {
                    expr(e, out);
                }
            }
            if let Terminator::Cond { cond: Cond::Falsy(e), .. } = &b.term {
                expr(e, out);
            }
        }
    }
    let mut live = std::collections::HashSet::new();
    let mut work = Vec::new();
    refs(prog, &mut work);
    while let Some(r) = work.pop() {
        if live.insert(r) {
            refs(&fns[r].body, &mut work);
        }
    }
    live
}




/// The variables `op` assigns, including inside a residual `try`'s parts.
fn op_defs_deep(op: &Op, out: &mut Vec<usize>) {
    match op {
        Op::Assign { var, .. } | Op::Eval { dst: var, .. } | Op::NewObject { dst: var, .. } | Op::NewArray { dst: var, .. } => out.push(*var),
        Op::Try { body, catch_body, finally_body, .. } => {
            for p in [Some(body), Some(catch_body), finally_body.as_ref()].into_iter().flatten() {
                for b in &p.blocks {
                    for o in &b.ops {
                        op_defs_deep(o, out);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Replace a reference to an escaped object with its residual variable.
fn invalidate_abs(v: &mut Abs, escaped: &std::collections::HashSet<usize>) {
    if let Abs::Ref(a) = v {
        if escaped.contains(a) {
            *v = Abs::Dyn(RExpr::Var(Js::escape_var(*a)));
        }
    }
}

/// A pass-through operator on primitive values, for the Rust interpreters: the
/// same folding rules the specializer uses on static operands (`fold_opaque`).
fn opaque_on_prims(op: &str, xs: &[JsVal]) -> Option<JsVal> {
    let to_abs = |v: &JsVal| -> Option<Abs> {
        Some(match v {
            JsVal::Num(n) => Abs::Num(*n),
            JsVal::Str(s) => Abs::Str(s.clone()),
            JsVal::Bool(b) => Abs::Bool(*b),
            JsVal::Undef => Abs::Undef,
            JsVal::Null => Abs::Null,
            JsVal::Ref(_) => return None,
        })
    };
    let abs: Option<Vec<Abs>> = xs.iter().map(to_abs).collect();
    Some(match fold_opaque(op, &abs?)? {
        Abs::Num(n) => JsVal::Num(n),
        Abs::Str(s) => JsVal::Str(s),
        Abs::Bool(b) => JsVal::Bool(b),
        Abs::Undef => JsVal::Undef,
        Abs::Null => JsVal::Null,
        Abs::Dyn(_) | Abs::Ref(_) => return None,
    })
}

fn eval_rexpr(e: &RExpr, store: &HashMap<usize, JsVal>, heap: &mut Vec<CHeap>) -> JsVal {
    match e {
        RExpr::Num(n) => JsVal::Num(*n),
        RExpr::Str(s) => JsVal::Str(s.clone()),
        RExpr::Bool(b) => JsVal::Bool(*b),
        RExpr::Undef => JsVal::Undef,
        RExpr::Null => JsVal::Null,
        RExpr::This => panic!(
            "the Rust residual interpreter cannot evaluate `this`; validate with the Node oracle"
        ),
        RExpr::Var(v) => store.get(v).cloned().unwrap_or(JsVal::Undef),
        RExpr::Bin(op, a, b) => {
            Js::cbin(*op, &eval_rexpr(a, store, heap), &eval_rexpr(b, store, heap))
        }
        RExpr::Index(a, i) => {
            let arr = eval_rexpr(a, store, heap);
            let idx = eval_rexpr(i, store, heap);
            match (arr, idx) {
                (JsVal::Ref(addr), JsVal::Num(n)) => match &heap[addr] {
                    CHeap::Array(e) => n.as_index().and_then(|i| e.get(i)).cloned().unwrap_or(JsVal::Undef),
                    _ => panic!("indexed read on non-array"),
                },
                _ => panic!("indexed read needs a ref array and numeric index"),
            }
        }
        RExpr::Opaque(op, args) => {
            let xs: Vec<JsVal> = args.iter().map(|a| eval_rexpr(a, store, heap)).collect();
            opaque_on_prims(op, &xs).unwrap_or_else(|| {
                panic!(
                    "the Rust residual interpreter cannot evaluate the unmodeled operator \
                     `{op}` here; validate pass-through programs with the Node oracle"
                )
            })
        }
        RExpr::Global(name) => panic!(
            "the Rust residual interpreter cannot resolve the runtime global `{name}`; \
             validate pass-through programs with the Node oracle"
        ),
        RExpr::ArrayLit(xs) => {
            let vs: Vec<JsVal> = xs.iter().map(|x| eval_rexpr(x, store, heap)).collect();
            heap.push(CHeap::Array(vs));
            JsVal::Ref(heap.len() - 1)
        }
        RExpr::ObjectLit(fs) => {
            let vs: Vec<(String, JsVal)> = fs.iter().map(|(k, x)| (k.clone(), eval_rexpr(x, store, heap))).collect();
            heap.push(CHeap::Object(vs));
            JsVal::Ref(heap.len() - 1)
        }
        RExpr::Get(..) | RExpr::Call(..) | RExpr::New(..) | RExpr::FnRef { .. } | RExpr::BoundMethod { .. } | RExpr::Yield(_) | RExpr::Await(_) | RExpr::RegexLit(..) | RExpr::Delete(_) | RExpr::BigInt(_) | RExpr::NewFn { .. } | RExpr::Hole | RExpr::Verbatim(..) | RExpr::ClassSrc { .. } | RExpr::OwnMember { .. } => {
            panic!(
                "the Rust residual interpreter cannot evaluate an unmodeled property \
                 read / call / new / residual function / bound method; validate with the Node oracle"
            )
        }
    }
}

/// Render an opaque (pass-through) operator and its already-rendered operands as
/// a parenthesized JS expression. Shared by the IR dump and the JS code emitter.
pub fn render_opaque(op: &str, parts: &[String]) -> String {
    match parts {
        // A template literal's `ToString`.
        [a] if op == TEMPLATE_TO_STRING => format!("`${{{a}}}`"),
        [a] if op.chars().next().is_some_and(|c| c.is_alphabetic()) => format!("({op} {a})"),
        [a] => format!("({op}{a})"),
        [a, b] => format!("({a} {op} {b})"),
        [a, b, c] if op == "?:" => format!("({a} ? {b} : {c})"),
        _ => panic!("opaque operator `{op}` with unexpected arity {}", parts.len()),
    }
}

/// True for residual nodes usable as a member base / call callee without parens
/// (a reference-like chain such as `Math`, `v0`, `a.b`, `f()`).
pub fn rexpr_is_ref_like(e: &RExpr) -> bool {
    match e {
        RExpr::Global(_) | RExpr::Var(_) | RExpr::Get(..) | RExpr::Call(..) | RExpr::This => true,
        // Decays to its `func` (always a frozen `Var`), so it renders as a
        // ref-like primary — never needs wrapping as a member base.
        RExpr::BoundMethod { .. } => true,
        // `__rfN` is a name; `__mkN(...)` is a call.
        RExpr::FnRef { .. } => true,
        // `[a, b].join(",")` needs no parentheses (an object literal does).
        RExpr::ArrayLit(_) => true,
        _ => false,
    }
}

/// Render `base.key`, parenthesizing the base only when needed.
pub fn render_get(base: &RExpr, base_str: String, key: &str) -> String {
    let b = if rexpr_is_ref_like(base) { base_str } else { format!("({base_str})") };
    format!("{b}{}", member_suffix(key))
}

/// `.key` for a key that is an IdentifierName, else `["key"]`.
pub fn member_suffix(key: &str) -> String {
    let mut cs = key.chars();
    let ident = matches!(cs.next(), Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$')
        && cs.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
    if ident {
        format!(".{key}")
    } else if canonical_index(key) {
        // (An array index reads the same as its number.)
        format!("[{key}]")
    } else {
        let mut q = String::new();
        json_quote(key, &mut q);
        format!("[{q}]")
    }
}

/// A canonical array index string (`"0"`, `"991"`, not `"01"`): the same
/// property as the number it spells.
pub fn canonical_index(key: &str) -> bool {
    !key.is_empty() && key.len() <= 9 && key.bytes().all(|b| b.is_ascii_digit()) && (key == "0" || !key.starts_with('0'))
}

/// Render `callee(args)`, parenthesizing the callee only when needed.
pub fn render_call(callee: &RExpr, callee_str: String, args: &[String]) -> String {
    let c = if rexpr_is_ref_like(callee) { callee_str } else { format!("({callee_str})") };
    format!("{c}({})", args.join(", "))
}

/// Render `new callee(args)`, parenthesizing the callee only when needed.
pub fn render_new(callee: &RExpr, callee_str: String, args: &[String]) -> String {
    // A call callee must be parenthesized: `new f()(x)` is `(new f())(x)`.
    let call_like = matches!(callee, RExpr::Call(..)) || matches!(callee, RExpr::FnRef { caps, .. } if !caps.is_empty());
    let c = if rexpr_is_ref_like(callee) && !call_like {
        callee_str
    } else {
        format!("({callee_str})")
    };
    format!("new {c}({})", args.join(", "))
}

fn fmt_rexpr(e: &RExpr) -> String {
    match e {
        RExpr::Num(n) => n.to_js_string(),
        RExpr::Str(s) => format!("{s:?}"),
        RExpr::Bool(b) => b.to_string(),
        RExpr::Undef => "undefined".to_string(),
        RExpr::Null => "null".to_string(),
        RExpr::This => "this".to_string(),
        RExpr::Var(v) => format!("v{v}"),
        RExpr::Bin(op, a, b) => format!("({} {} {})", fmt_rexpr(a), op.sym(), fmt_rexpr(b)),
        RExpr::Index(a, i) => format!("{}[{}]", fmt_rexpr(a), fmt_rexpr(i)),
        RExpr::Opaque(op, args) => {
            let parts: Vec<String> = args.iter().map(fmt_rexpr).collect();
            render_opaque(op, &parts)
        }
        RExpr::Global(name) => name.clone(),
        RExpr::Get(o, k) => render_get(o, fmt_rexpr(o), k),
        RExpr::Call(callee, args) => {
            let a: Vec<String> = args.iter().map(fmt_rexpr).collect();
            render_call(callee, fmt_rexpr(callee), &a)
        }
        RExpr::New(callee, args) => {
            let a: Vec<String> = args.iter().map(fmt_rexpr).collect();
            render_new(callee, fmt_rexpr(callee), &a)
        }
        RExpr::FnRef { rfid, caps } => {
            let cs: Vec<String> = caps.iter().map(fmt_rexpr).collect();
            render_fnref(*rfid, &cs)
        }
        // A bound method decays to its (snapshotted) function value when not in
        // call position; only `do_call` reattaches the receiver.
        RExpr::BoundMethod { func, .. } => fmt_rexpr(func),
        RExpr::Yield(e) => format!("(yield {})", fmt_rexpr(e)),
        RExpr::RegexLit(p, f) => format!("/{}/{f}", regex_literal_source(p)),
        RExpr::BigInt(d) => format!("{d}n"),
        RExpr::Hole => String::new(),
        RExpr::Verbatim(t, _) => format!("({t})"),
        RExpr::ClassSrc { fid, parent, caps, .. } => {
            let caps = if caps.is_empty() { String::new() } else { format!("[{}]", caps.iter().map(fmt_rexpr).collect::<Vec<_>>().join(", ")) };
            match parent {
                Some(p) => format!("(class:{fid}{caps} extends {})", fmt_rexpr(p)),
                None => format!("(class:{fid}{caps})"),
            }
        }
        RExpr::OwnMember { obj, key, kind } => format!("{}.{key}#{kind}", fmt_rexpr(obj)),
        RExpr::NewFn { rfid } => format!("__mk{rfid}()"),
        RExpr::Await(e) => format!("(await {})", fmt_rexpr(e)),
        RExpr::Delete(e) => format!("(delete {})", fmt_rexpr(e)),
        RExpr::ArrayLit(xs) => format!("[{}]", xs.iter().map(fmt_rexpr).collect::<Vec<_>>().join(", ")),
        RExpr::ObjectLit(fs) => {
            format!("{{{}}}", fs.iter().map(|(k, x)| format!("{k:?}: {}", fmt_rexpr(x))).collect::<Vec<_>>().join(", "))
        }
    }
}

/// Render a residual function reference with its captures bound:
/// `__rf{rfid}` (no captures) or `__rf{rfid}.bind(null, caps...)`.
/// A residual function as a value: the function itself, or for a closure a
/// fresh function from its factory `__mkN(captures)` (see the codegen), which
/// keeps the runtime `this` and supports `new`, unlike `bind`.
pub fn render_fnref(rfid: usize, caps: &[String]) -> String {
    if caps.is_empty() {
        format!("__rf{rfid}")
    } else {
        format!("__mk{rfid}({})", caps.join(", "))
    }
}


/// The most values a residual function is given besides its parameters (its
/// captures, then what it knows of them: see `Js::cap_forms`), each a
/// parameter of its factory: far below what an engine allows a function
/// (65535 in V8), and more than a program's functions capture.
const MAX_TAKEN: usize = 4096;

/// Sentinel residual-variable id for a residualized function's `arguments`.
/// A residual function is emitted as a real JS function, so its body can read
/// the native `arguments` object: the codegen renders this id as `arguments`
/// rather than `v<id>`. (Correct for capture-free functions, where the emitted
/// params are exactly the original call args.)
pub const ARGUMENTS_VAR_ID: usize = usize::MAX;

/// A fully-expanded value, for structural comparison of objects/arrays returned
/// by the reference interpreter and the residual (whose heap addresses differ).
#[derive(Clone, Debug, PartialEq)]
pub enum DeepVal {
    Num(JsNum),
    Str(String),
    Bool(bool),
    Undef,
    Null,
    Object(Vec<(String, DeepVal)>),
    Array(Vec<DeepVal>),
    Closure(usize),
}

impl DeepVal {
    pub fn num(i: i64) -> Self {
        DeepVal::Num(JsNum::int(i))
    }
}

fn deep(v: &JsVal, heap: &[CHeap]) -> DeepVal {
    match v {
        JsVal::Num(n) => DeepVal::Num(*n),
        JsVal::Str(s) => DeepVal::Str(s.clone()),
        JsVal::Bool(b) => DeepVal::Bool(*b),
        JsVal::Null => DeepVal::Null,
        JsVal::Undef => DeepVal::Undef,
        JsVal::Ref(a) => match &heap[*a] {
            CHeap::Object(f) => {
                DeepVal::Object(f.iter().map(|(k, v)| (k.clone(), deep(v, heap))).collect())
            }
            CHeap::Array(e) => DeepVal::Array(e.iter().map(|v| deep(v, heap)).collect()),
            CHeap::Closure { fid, .. } => DeepVal::Closure(*fid),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine;

    fn node(op: &str, fields: Vec<(&str, Expr)>) -> Expr {
        let mut all = vec![("op", str_(op))];
        all.extend(fields);
        obj(all)
    }

    /// The Futamura projection on JS: specialize an interpreter against a static
    /// AST (objects) with a dynamic environment. The interpreter and the AST
    /// objects must vanish, leaving residual arithmetic that matches the oracle.
    #[test]
    fn interpreter_specializes_away() {
        // eval(node, env)
        let eval = FuncDef {
            name: "eval",
            nslots: 2,
            ncaptured: 0,
            nparams: 2,
            length: 2,
            slot_names: vec!["node", "env"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::If(
                bin(Bop::Eq, get(var(0), "op"), str_("lit")),
                vec![Stmt::Return(get(var(0), "val"))],
                vec![Stmt::If(
                    bin(Bop::Eq, get(var(0), "op"), str_("var")),
                    vec![Stmt::Return(index(var(1), get(var(0), "name")))],
                    vec![Stmt::If(
                        bin(Bop::Eq, get(var(0), "op"), str_("add")),
                        vec![Stmt::Return(bin(
                            Bop::Add,
                            call(func(0), vec![get(var(0), "l"), var(1)]),
                            call(func(0), vec![get(var(0), "r"), var(1)]),
                        ))],
                        vec![Stmt::Return(bin(
                            Bop::Mul,
                            call(func(0), vec![get(var(0), "l"), var(1)]),
                            call(func(0), vec![get(var(0), "r"), var(1)]),
                        ))],
                    )],
                )],
            )],
        };
        // ast = (x + 3) * (x + x), env = { x: input }
        let ast = node(
            "mul",
            vec![
                (
                    "l",
                    node(
                        "add",
                        vec![
                            ("l", node("var", vec![("name", str_("x"))])),
                            ("r", node("lit", vec![("val", num(3))])),
                        ],
                    ),
                ),
                (
                    "r",
                    node(
                        "add",
                        vec![
                            ("l", node("var", vec![("name", str_("x"))])),
                            ("r", node("var", vec![("name", str_("x"))])),
                        ],
                    ),
                ),
            ],
        );
        let main = FuncDef {
            name: "main",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["input"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(call(
                func(0),
                vec![ast, obj(vec![("x", var(0))])],
            ))],
        };
        let program = [eval, main];
        let vm = Js::new(&program);
        let mut prog = engine::specialize(&vm, vm.start());
        crate::residual::simplify(&mut prog);

        // The interpreter and AST are gone: pure straight-line residual.
        assert_eq!(prog.blocks.len(), 1, "interpreter did not fully specialize away");

        for x in [-3, 0, 1, 7, 42] {
            assert_eq!(
                vm.run_reference(x),
                vm.run_residual(&prog, x),
                "residual diverged from reference at x={x}"
            );
        }
    }

    /// The Futamura projection on JS, written with `switch`: the same expression
    /// interpreter as `interpreter_specializes_away`, but dispatching on
    /// `node.op` with a `switch` instead of a nested `if`-chain. Because the
    /// discriminant is static (it comes from the static AST), the entire switch
    /// dispatch folds away, leaving the same straight-line residual.
    #[test]
    fn switch_interpreter_specializes_away() {
        let eval = FuncDef {
            name: "eval",
            nslots: 2,
            ncaptured: 0,
            nparams: 2,
            length: 2,
            slot_names: vec!["node", "env"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Switch(
                get(var(0), "op"),
                vec![
                    Clause::Case(str_("lit"), vec![Stmt::Return(get(var(0), "val"))]),
                    Clause::Case(
                        str_("var"),
                        vec![Stmt::Return(index(var(1), get(var(0), "name")))],
                    ),
                    Clause::Case(
                        str_("add"),
                        vec![Stmt::Return(bin(
                            Bop::Add,
                            call(func(0), vec![get(var(0), "l"), var(1)]),
                            call(func(0), vec![get(var(0), "r"), var(1)]),
                        ))],
                    ),
                    Clause::Case(
                        str_("mul"),
                        vec![Stmt::Return(bin(
                            Bop::Mul,
                            call(func(0), vec![get(var(0), "l"), var(1)]),
                            call(func(0), vec![get(var(0), "r"), var(1)]),
                        ))],
                    ),
                    Clause::Default(vec![Stmt::Return(num(0))]),
                ],
            )],
        };
        // ast = (x + 3) * (x + x), env = { x: input }
        let ast = node(
            "mul",
            vec![
                (
                    "l",
                    node(
                        "add",
                        vec![
                            ("l", node("var", vec![("name", str_("x"))])),
                            ("r", node("lit", vec![("val", num(3))])),
                        ],
                    ),
                ),
                (
                    "r",
                    node(
                        "add",
                        vec![
                            ("l", node("var", vec![("name", str_("x"))])),
                            ("r", node("var", vec![("name", str_("x"))])),
                        ],
                    ),
                ),
            ],
        );
        let main = FuncDef {
            name: "main",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["input"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(call(func(0), vec![ast, obj(vec![("x", var(0))])]))],
        };
        let program = [eval, main];
        let vm = Js::new(&program);
        let mut prog = engine::specialize(&vm, vm.start());
        crate::residual::simplify(&mut prog);

        assert_eq!(
            prog.blocks.len(),
            1,
            "switch-based interpreter did not fully specialize away"
        );
        for x in [-3, 0, 1, 7, 42] {
            assert_eq!(
                vm.run_reference(x),
                vm.run_residual(&prog, x),
                "residual diverged from reference at x={x}"
            );
        }
    }

    /// Real JS switch semantics over a *dynamic* discriminant: fall-through
    /// (empty `case 1` falls into `case 2`), `break`, and `default` all behave
    /// like JS, verified against the reference interpreter across inputs.
    #[test]
    fn switch_fallthrough_break_default() {
        // main(x) {
        //   let r;
        //   switch (x) {
        //     case 0: r = 10; break;
        //     case 1:               // falls through
        //     case 2: r = 20; break;
        //     default: r = 99;
        //   }
        //   return r;
        // }
        let main = FuncDef {
            name: "main",
            nslots: 2, // slot 0 = x (input), slot 1 = r
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["x", "r"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![
                Stmt::Switch(
                    var(0),
                    vec![
                        Clause::Case(num(0), vec![Stmt::Set(1, num(10)), Stmt::Break]),
                        Clause::Case(num(1), vec![]), // fall-through into case 2
                        Clause::Case(num(2), vec![Stmt::Set(1, num(20)), Stmt::Break]),
                        Clause::Default(vec![Stmt::Set(1, num(99))]),
                    ],
                ),
                Stmt::Return(var(1)),
            ],
        };
        let vm = Js::new(&[main]);
        let prog = engine::specialize(&vm, vm.start());
        for x in [-1, 0, 1, 2, 3, 5, 100] {
            assert_eq!(
                vm.run_reference(x),
                vm.run_residual(&prog, x),
                "switch diverged from reference at x={x}"
            );
        }
        // Spot-check the actual JS semantics we expect.
        assert_eq!(vm.run_residual(&prog, 0), DeepVal::num(10));
        assert_eq!(vm.run_residual(&prog, 1), DeepVal::num(20)); // fell through
        assert_eq!(vm.run_residual(&prog, 2), DeepVal::num(20));
        assert_eq!(vm.run_residual(&prog, 7), DeepVal::num(99)); // default
    }

    /// Partial escape analysis: an object that becomes the program's result is
    /// materialized into residual construction code, and round-trips deeply.
    #[test]
    fn object_escape_materializes() {
        // main(a) = return { pair: [a, a*a], meta: { x: a, neg: 0 - a } };
        let main = FuncDef {
            name: "main",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["a"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(obj(vec![
                ("pair", arr(vec![var(0), bin(Bop::Mul, var(0), var(0))])),
                (
                    "meta",
                    obj(vec![("x", var(0)), ("neg", bin(Bop::Sub, num(0), var(0)))]),
                ),
            ]))],
        };
        let vm = Js::new(&[main]);
        let prog = engine::specialize(&vm, vm.start());

        // The residual constructs at least one object (the escape happened).
        let has_newobj = prog
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .any(|op| matches!(op, Op::NewObject { .. }));
        assert!(has_newobj, "escaped object was not materialized");

        for a in [-5, 0, 4, 13] {
            let got = vm.run_residual(&prog, a);
            assert_eq!(vm.run_reference(a), got, "escape diverged at a={a}");
            // And it really is a structured object.
            assert!(matches!(got, DeepVal::Object(_)));
        }
    }

    /// `map`, written in the subset, specializes away over a static-length array
    /// with a known callback: the loop unrolls and the result array escapes.
    #[test]
    fn map_specializes_away() {
        let double = FuncDef {
            name: "double",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["x"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(bin(Bop::Mul, var(0), num(2)))],
        };
        let map = FuncDef {
            name: "map",
            nslots: 4,
            ncaptured: 0,
            nparams: 2,
            length: 2,
            slot_names: vec!["xs", "f", "result", "i"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![
                Stmt::Let(2, arr(vec![])),
                Stmt::Let(3, num(0)),
                Stmt::While(
                    bin(Bop::Lt, var(3), get(var(0), "length")),
                    vec![
                        Stmt::Push(var(2), call(var(1), vec![index(var(0), var(3))])),
                        Stmt::Set(3, bin(Bop::Add, var(3), num(1))),
                    ],
                ),
                Stmt::Return(var(2)),
            ],
        };
        let main = FuncDef {
            name: "main",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["a"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(call(
                func(1),
                vec![
                    arr(vec![var(0), bin(Bop::Add, var(0), num(1)), num(7)]),
                    func(0),
                ],
            ))],
        };
        let vm = Js::new(&[double, map, main]);
        let prog = engine::specialize(&vm, vm.start());
        for a in [0, 3, 9] {
            let got = vm.run_residual(&prog, a);
            assert_eq!(vm.run_reference(a), got, "map diverged at a={a}");
            // [a*2, (a+1)*2, 14]
            assert_eq!(
                got,
                DeepVal::Array(vec![
                    DeepVal::num(a * 2),
                    DeepVal::num((a + 1) * 2),
                    DeepVal::num(14)
                ])
            );
        }
    }

    /// A dynamic-length array built in a dynamic loop: the array escapes to a
    /// residual variable, the pushes residualize, and the loop converges (the
    /// abstract heap does not grow). The result is a true runtime array whose
    /// length depends on the input.
    #[test]
    fn dynamic_length_array_in_loop() {
        // main(n) = { let r = []; let i = 0; while i < n { r.push(i*i); i=i+1 } return r }
        let main = FuncDef {
            name: "main",
            nslots: 3,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["n", "r", "i"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![
                Stmt::Let(1, arr(vec![])),
                Stmt::Let(2, num(0)),
                Stmt::While(
                    bin(Bop::Lt, var(2), var(0)),
                    vec![
                        Stmt::Push(var(1), bin(Bop::Mul, var(2), var(2))),
                        Stmt::Set(2, bin(Bop::Add, var(2), num(1))),
                    ],
                ),
                Stmt::Return(var(1)),
            ],
        };
        let vm = Js::new(&[main]);
        let mut prog = engine::specialize(&vm, vm.start());
        crate::residual::simplify(&mut prog);

        // The residual is a finite loop (it did NOT unroll per input).
        assert!(prog.blocks.len() <= 6, "dynamic loop should not have unrolled");
        let has_push = prog
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .any(|op| matches!(op, Op::PushOp { .. }));
        assert!(has_push, "expected a residual push");

        for n in [0, 1, 6, 20] {
            let got = vm.run_residual(&prog, n);
            assert_eq!(vm.run_reference(n), got, "diverged at n={n}");
            let expected: Vec<DeepVal> = (0..n).map(|i| DeepVal::num(i * i)).collect();
            assert_eq!(got, DeepVal::Array(expected));
        }
    }

    /// `filter` over dynamic elements: each push is conditional. The result
    /// array escapes before the branch, the pushes residualize, and the arms
    /// merge into a LINEAR residual (not 2^n paths).
    #[test]
    fn filter_dynamic_elements_is_linear() {
        let ispos = FuncDef {
            name: "ispos",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["x"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(bin(Bop::Gt, var(0), num(0)))],
        };
        let filter = FuncDef {
            name: "filter",
            nslots: 4,
            ncaptured: 0,
            nparams: 2,
            length: 2,
            slot_names: vec!["xs", "pred", "result", "i"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![
                Stmt::Let(2, arr(vec![])),
                Stmt::Let(3, num(0)),
                Stmt::While(
                    bin(Bop::Lt, var(3), get(var(0), "length")),
                    vec![
                        Stmt::If(
                            call(var(1), vec![index(var(0), var(3))]),
                            vec![Stmt::Push(var(2), index(var(0), var(3)))],
                            vec![],
                        ),
                        Stmt::Set(3, bin(Bop::Add, var(3), num(1))),
                    ],
                ),
                Stmt::Return(var(2)),
            ],
        };
        // main(a) = filter([a, a-1, a+2, a-3], ispos)
        let main = FuncDef {
            name: "main",
            nslots: 1,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["a"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![Stmt::Return(call(
                func(1),
                vec![
                    arr(vec![
                        var(0),
                        bin(Bop::Sub, var(0), num(1)),
                        bin(Bop::Add, var(0), num(2)),
                        bin(Bop::Sub, var(0), num(3)),
                    ]),
                    func(0),
                ],
            ))],
        };
        let vm = Js::new(&[ispos, filter, main]);
        let mut prog = engine::specialize(&vm, vm.start());
        crate::residual::simplify(&mut prog);

        // Linear, not exponential: one block per element decision, merged.
        assert!(
            prog.blocks.len() <= 12,
            "filter path-split instead of merging ({} blocks)",
            prog.blocks.len()
        );

        for a in [-5, 0, 2, 5, 100] {
            let got = vm.run_residual(&prog, a);
            assert_eq!(vm.run_reference(a), got, "filter diverged at a={a}");
            let expected: Vec<DeepVal> = [a, a - 1, a + 2, a - 3]
                .into_iter()
                .filter(|&v| v > 0)
                .map(DeepVal::num)
                .collect();
            assert_eq!(got, DeepVal::Array(expected));
        }
    }

    // -----------------------------------------------------------------------
    // A Brainfuck interpreter, written in the JS subset, specialized away.
    // -----------------------------------------------------------------------

    /// Parse Brainfuck source into a nested AST of JS-subset objects:
    ///   {op:"seq",  body:[...]}     a sequence of instructions
    ///   {op:"add",  n}              `+`/`-` runs, folded to a delta
    ///   {op:"move", n}              `>`/`<` runs, folded to a delta
    ///   {op:"out"}                  `.`
    ///   {op:"in"}                   `,`
    ///   {op:"loop", seq:{op:"seq"}} `[ ... ]`
    /// This is real BF source going in (not a hand-built AST), the way the
    /// expression-interpreter demo feeds a static AST.
    fn parse_bf(src: &str) -> Expr {
        let chars: Vec<char> = src.chars().collect();
        let mut pos = 0;
        let body = parse_bf_seq(&chars, &mut pos, false);
        seq_node(body)
    }

    fn seq_node(body: Vec<Expr>) -> Expr {
        obj(vec![("op", str_("seq")), ("body", arr(body))])
    }

    fn parse_bf_seq(chars: &[char], pos: &mut usize, nested: bool) -> Vec<Expr> {
        let mut out = Vec::new();
        while *pos < chars.len() {
            match chars[*pos] {
                '+' | '-' => {
                    let mut n = 0i64;
                    while *pos < chars.len() && (chars[*pos] == '+' || chars[*pos] == '-') {
                        n += if chars[*pos] == '+' { 1 } else { -1 };
                        *pos += 1;
                    }
                    out.push(node("add", vec![("n", num(n))]));
                }
                '>' | '<' => {
                    let mut n = 0i64;
                    while *pos < chars.len() && (chars[*pos] == '>' || chars[*pos] == '<') {
                        n += if chars[*pos] == '>' { 1 } else { -1 };
                        *pos += 1;
                    }
                    out.push(node("move", vec![("n", num(n))]));
                }
                '.' => {
                    out.push(node("out", vec![]));
                    *pos += 1;
                }
                ',' => {
                    out.push(node("in", vec![]));
                    *pos += 1;
                }
                '[' => {
                    *pos += 1; // consume '['
                    let inner = parse_bf_seq(chars, pos, true);
                    assert_eq!(chars.get(*pos), Some(&']'), "unmatched '[' in BF source");
                    *pos += 1; // consume ']'
                    out.push(node("loop", vec![("seq", seq_node(inner))]));
                }
                ']' => {
                    assert!(nested, "unmatched ']' in BF source");
                    break; // caller consumes ']'
                }
                _ => *pos += 1, // ignore comments / whitespace
            }
        }
        out
    }

    /// `exec(node, tape, ptr, out, input, inptr)` interprets one BF AST node,
    /// returning `[ptr, inptr]` (the mutated cursor + input position). `tape` and
    /// `out` are arrays mutated in place; `ptr`/`inptr` are threaded as values.
    fn bf_exec() -> FuncDef {
        // slots: 0 node, 1 tape, 2 ptr, 3 out, 4 input, 5 inptr, 6 i, 7 r
        let tape_at_ptr = || index(var(1), var(2));
        // r = exec(child, tape, ptr, out, input, inptr); ptr = r[0]; inptr = r[1];
        let call_child = |child: Expr| {
            vec![
                Stmt::Set(7, call(func(0), vec![child, var(1), var(2), var(3), var(4), var(5)])),
                Stmt::Set(2, index(var(7), num(0))),
                Stmt::Set(5, index(var(7), num(1))),
            ]
        };
        let mut seq_body = vec![Stmt::Set(6, num(0))];
        let mut seq_loop = vec![];
        seq_loop.extend(call_child(index(get(var(0), "body"), var(6))));
        seq_loop.push(Stmt::Set(6, bin(Bop::Add, var(6), num(1))));
        seq_body.push(Stmt::While(
            bin(Bop::Lt, var(6), get(get(var(0), "body"), "length")),
            seq_loop,
        ));

        FuncDef {
            name: "exec",
            nslots: 8,
            ncaptured: 0,
            nparams: 6,
            length: 6,
            slot_names: vec!["node", "tape", "ptr", "out", "input", "inptr", "i", "r"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![
                Stmt::Switch(
                    get(var(0), "op"),
                    vec![
                        // tape[ptr] += node.n
                        Clause::Case(
                            str_("add"),
                            vec![
                                Stmt::SetIndex(
                                    var(1),
                                    var(2),
                                    bin(Bop::Add, tape_at_ptr(), get(var(0), "n")),
                                ),
                                Stmt::Break,
                            ],
                        ),
                        // ptr += node.n
                        Clause::Case(
                            str_("move"),
                            vec![
                                Stmt::Set(2, bin(Bop::Add, var(2), get(var(0), "n"))),
                                Stmt::Break,
                            ],
                        ),
                        // out.push(tape[ptr])
                        Clause::Case(
                            str_("out"),
                            vec![Stmt::Push(var(3), tape_at_ptr()), Stmt::Break],
                        ),
                        // tape[ptr] = input[inptr]; inptr += 1
                        Clause::Case(
                            str_("in"),
                            vec![
                                Stmt::SetIndex(var(1), var(2), index(var(4), var(5))),
                                Stmt::Set(5, bin(Bop::Add, var(5), num(1))),
                                Stmt::Break,
                            ],
                        ),
                        // while (tape[ptr] !== 0) exec(node.seq, ...)
                        Clause::Case(
                            str_("loop"),
                            vec![
                                Stmt::While(
                                    bin(Bop::Ne, tape_at_ptr(), num(0)),
                                    call_child(get(var(0), "seq")),
                                ),
                                Stmt::Break,
                            ],
                        ),
                        // run each node in node.body
                        Clause::Case(str_("seq"), {
                            seq_body.push(Stmt::Break);
                            seq_body
                        }),
                    ],
                ),
                Stmt::Return(arr(vec![var(2), var(5)])),
            ],
        }
    }

    /// `main(input)`: set up an 8-cell tape, feed `input` to the BF `,`, run the
    /// program, return the output array.
    fn bf_main(program: Expr) -> FuncDef {
        // slots: 0 input, 1 tape, 2 out, 3 input_arr, 4 r
        FuncDef {
            name: "main",
            nslots: 5,
            ncaptured: 0,
            nparams: 1,
            length: 1,
            slot_names: vec!["input", "tape", "out", "input_arr", "r"],
            arguments_slot: None,
            mapped_arguments: false,
            script_globals: vec![],
            script_entry: None,
            class_source: None,
            this_forward: None,
            cell_captures: vec![],
            proto_methods: vec![],
            this_reads: None,
            kind: FnKind::Normal,
            is_async: false,
            strict: false,
            body: vec![
                Stmt::Let(1, arr(vec![num(0); 8])),
                Stmt::Let(2, arr(vec![])),
                Stmt::Let(3, arr(vec![var(0)])),
                Stmt::Let(
                    4,
                    call(func(0), vec![program, var(1), num(0), var(2), var(3), num(0)]),
                ),
                Stmt::Return(var(2)),
            ],
        }
    }

    /// The Futamura projection on a *Brainfuck* interpreter. The BF program reads
    /// the input into cell 0, adds 6, prints it; then computes 65 (= 13 * 5) with
    /// a static-count loop and prints that. Because every loop count is static
    /// (only the cell *value* is dynamic), the whole interpreter, the AST, the
    /// dispatch `switch`, the tape, and all loops specialize away, leaving a
    /// single residual block that builds `[input + 6, 65]`.
    #[test]
    fn brainfuck_interpreter_specializes_away() {
        let src = ",++++++.>+++++++++++++[->+++++<]>.";
        let program = parse_bf(src);
        let vm = Js::new(&[bf_exec(), bf_main(program)]);

        let mut prog = engine::specialize(&vm, vm.start());
        crate::residual::simplify(&mut prog);

        // The interpreter, AST, tape, switch dispatch and loops are all gone:
        // straight-line residual with no branches.
        assert_eq!(
            prog.blocks.len(),
            1,
            "BF interpreter did not fully specialize away:\n{}",
            vm.dump(&prog)
        );
        let has_newarray = prog
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .any(|op| matches!(op, Op::NewArray { .. }));
        assert!(has_newarray, "the output array should be materialized");

        // The residual matches the reference BF interpreter for every input, and
        // really does depend on the input (cell 0 = input + 6).
        for input in [0, 1, 5, 65, 200] {
            let got = vm.run_residual(&prog, input);
            assert_eq!(vm.run_reference(input), got, "BF residual diverged at input={input}");
            assert_eq!(got, DeepVal::Array(vec![DeepVal::num(input + 6), DeepVal::num(65)]));
        }
    }

    /// A second BF program with a static loop and pointer motion, to show the
    /// interpreter handles real BF control flow (not just a straight line).
    /// Computes 6 * 7 = 42 into a cell and prints it; no input, fully constant.
    #[test]
    fn brainfuck_constant_program() {
        // cell0 = 6; [ while cell0: cell1 += 7; cell0-- ]  => cell1 = 42; print cell1
        let src = "++++++[->+++++++<]>.";
        let program = parse_bf(src);
        let vm = Js::new(&[bf_exec(), bf_main(program)]);

        let mut prog = engine::specialize(&vm, vm.start());
        crate::residual::simplify(&mut prog);

        assert_eq!(prog.blocks.len(), 1, "constant BF program left control flow:\n{}", vm.dump(&prog));
        for input in [0, 9, 100] {
            let got = vm.run_residual(&prog, input);
            assert_eq!(vm.run_reference(input), got, "diverged at input={input}");
            assert_eq!(got, DeepVal::Array(vec![DeepVal::num(42)]));
        }
    }
}
