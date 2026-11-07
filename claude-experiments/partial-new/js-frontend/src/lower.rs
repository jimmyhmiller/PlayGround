//! Lower the supported subset of real JavaScript (an SWC AST) to the
//! `partial::js` AST (`FuncDef`/`Stmt`/`Expr` with integer-slot locals).
//!
//! Supported: numbers (integer i64), strings, booleans, `undefined`; objects
//! and arrays; member (`o.k`) and index (`a[i]`) read and write; `+ - *` and the
//! comparisons `< <= > >=` plus `=== !==`; unary `-`; `if`/`else`, `while`,
//! `for` (desugared), `switch`/`break`, `return`; named function declarations
//! and **non-capturing** arrow / function expressions (lifted to top level);
//! `arr.push(x)` as a statement.
//!
//! Everything else is a hard error (e.g. closures capturing outer variables,
//! `for..of`/`for..in`, `&&`/`||`, `/`, `%`, classes, `try`, regex, `null`,
//! non-integer numbers, destructuring). No silent fallbacks.

use std::collections::{HashMap, HashSet};

use partial::js::{
    Bop, Clause, Expr, FnKind, FuncDef, PropDef, PropKey, Stmt, ATTR_CONFIGURABLE, ATTR_ENUMERABLE, ATTR_WRITABLE,
};
use partial::jsnum::JsNum;

use crate::scope;
use swc_ecma_ast as ast;

type R<T> = Result<T, String>;

/// Compile JS source to a list of `FuncDef`s (fid = index). Requires a
/// `function main(input) { ... }` entry.
pub fn compile(src: &str) -> R<Vec<FuncDef>> {
    let module = crate::parse(src)?;
    let mut c = Compiler::default();
    let (module_body, explicit_main) = c.collect_fns(&module)?;
    if explicit_main && !module_body.is_empty() {
        // A whole script: its top-level code runs first, then `main(input)`.
        // The script is one function (top-level declarations are its locals
        // and nested functions), ending in `return main(input)`.
        let mut c = Compiler::default();
        let mut stmts: Vec<ast::Stmt> = Vec::new();
        for item in &module.body {
            match item {
                ast::ModuleItem::Stmt(st) => stmts.push(st.clone()),
                ast::ModuleItem::ModuleDecl(_) => return Err("ES module imports/exports are not supported".into()),
            }
        }
        let ident = |n: &str| ast::Ident::new_no_ctxt(n.into(), Default::default());
        let call = ast::Expr::Call(ast::CallExpr {
            span: Default::default(),
            ctxt: Default::default(),
            callee: ast::Callee::Expr(Box::new(ast::Expr::Ident(ident("main")))),
            args: vec![ast::ExprOrSpread { spread: None, expr: Box::new(ast::Expr::Ident(ident(SCRIPT_INPUT))) }],
            type_args: None,
        });
        stmts.push(ast::Stmt::Return(ast::ReturnStmt { span: Default::default(), arg: Some(Box::new(call)) }));
        c.name_to_fid.insert("main".to_string(), 0);
        c.decls.push(DeclFn { name: "main".to_string(), function: None, module_body: Some(stmts) });
        c.script_input = true;
        c.lower_declared()?;
        return Ok(c.finish());
    }
    if explicit_main {
    } else if !module_body.is_empty() {
        // Synthesize `main` from the program's top-level statements.
        let fid = c.decls.len();
        c.name_to_fid.insert("main".to_string(), fid);
        c.decls.push(DeclFn { name: "main".to_string(), function: None, module_body: Some(module_body) });
    } else {
        return Err("no `function main(input)` and no top-level code to specialize".into());
    }
    c.lower_declared()?;
    Ok(c.finish())
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// The entry's input parameter in whole-script mode (not a JS identifier, so
/// it cannot clash with a script binding).
const SCRIPT_INPUT: &str = "%input";

#[derive(Default)]
struct Compiler {
    /// Whole-script mode: the entry's parameter is `SCRIPT_INPUT`.
    script_input: bool,
    /// Declared top-level functions, cloned from the module, indexed by fid.
    decls: Vec<DeclFn>,
    name_to_fid: HashMap<String, usize>,
    /// Lowered declared functions (fid 0..decls.len()), then lifted functions.
    declared: Vec<FuncDef>,
    lifted: Vec<FuncDef>,
}

struct DeclFn {
    name: String,
    /// A real declared function, or `None` for the synthetic module `main`
    /// (whose body is the program's top-level statements).
    function: Option<ast::Function>,
    module_body: Option<Vec<ast::Stmt>>,
}

/// A bound name's residual slot plus whether it is BOXED (a `{value}` cell, for
/// capture-by-reference).
#[derive(Clone, Copy)]
struct Binding {
    slot: usize,
    boxed: bool,
}

/// Per-function lowering state: a lexical stack of name→binding scopes.
struct FnCtx {
    scopes: Vec<HashMap<String, Binding>>,
    next_slot: usize,
    max_slot: usize,
    /// nesting depth of enclosing `switch`/loop, to validate `break`.
    break_depth: usize,
    /// nesting depth of enclosing *loops*, to validate `continue` (which, unlike
    /// `break`, does not target a `switch`).
    loop_depth: usize,
    /// Names bound in enclosing functions (would-be captures). Referencing one
    /// from a lifted arrow is a clear "capturing closure" error; a name in
    /// neither the local scopes nor here is treated as a runtime global.
    outer_names: HashSet<String>,
    /// Names that must be boxed in THIS function (captured + mutated `var`s or
    /// parameters).
    boxed_set: HashSet<String>,
    /// Of `boxed_set`, the names that are PARAMETERS. Their `{value}` cell is
    /// initialized from the incoming argument (`p = {value: p}`), not from
    /// `undefined` like a hoisted local.
    boxed_params: HashSet<String>,
    /// Names of nested `function` declarations hoisted to the top of THIS
    /// function body (so `lower_stmt` skips them at their textual position; a
    /// `function` declaration anywhere else is rejected).
    hoisted_fns: HashSet<String>,
    /// Slot reserved (lazily, on first reference) for this function's
    /// `arguments` object. The engine fills it with the actual call args on the
    /// inline path.
    arguments_slot: Option<usize>,
    /// Set when lowering a class constructor.
    ctor: Option<CtorInfo>,
    /// The binding name an anonymous function or class being lowered right
    /// now is assigned to (`var f = function () {}` names it "f").
    name_hint: Option<String>,
}

/// What lowering a class constructor needs to know.
#[derive(Clone, Copy)]
struct CtorInfo {
    /// The class has an `extends` clause (`this` is bound by `super(...)`).
    derived: bool,
    /// The class has instance fields, initialized by the captured `%init`
    /// function: at entry in a base class, right after `super(...)` in a
    /// derived one.
    has_init: bool,
    /// The implicit constructor of a derived class: `super(...arguments)`.
    default_derived: bool,
}

/// How to lift a function.
struct LiftOpts {
    kind: FnKind,
    /// The function's JS `name`.
    name: String,
    strict: bool,
    ctor: Option<CtorInfo>,
    /// Bindings to capture although the body's names don't mention them
    /// (`%init`, `%super`, which constructor lowering references).
    extra_free: Vec<String>,
}

impl LiftOpts {
    fn new(kind: FnKind) -> Self {
        LiftOpts { kind, name: String::new(), strict: false, ctor: None, extra_free: vec![] }
    }
    fn named(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
    fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }
}

impl FnCtx {
    fn new(outer_names: HashSet<String>) -> Self {
        FnCtx {
            scopes: vec![HashMap::new()],
            next_slot: 0,
            max_slot: 0,
            break_depth: 0,
            loop_depth: 0,
            outer_names,
            boxed_set: HashSet::new(),
            boxed_params: HashSet::new(),
            hoisted_fns: HashSet::new(),
            arguments_slot: None,
            ctor: None,
            name_hint: None,
        }
    }
    /// The slot for this function's `arguments`, reserving one on first use.
    fn arguments_slot_or_reserve(&mut self) -> usize {
        if let Some(slot) = self.arguments_slot {
            return slot;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        self.max_slot = self.max_slot.max(self.next_slot);
        self.arguments_slot = Some(slot);
        slot
    }
    fn push(&mut self) {
        self.scopes.push(HashMap::new());
    }
    fn pop(&mut self) {
        self.scopes.pop();
    }
    fn declare(&mut self, name: &str) -> usize {
        self.declare_boxed(name, self.boxed_set.contains(name))
    }
    fn declare_boxed(&mut self, name: &str, boxed: bool) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        self.max_slot = self.max_slot.max(self.next_slot);
        self.scopes.last_mut().unwrap().insert(name.to_string(), Binding { slot, boxed });
        slot
    }
    /// Declare (or reuse) a `var` in the *function* scope. `var` is
    /// function-scoped and hoisted, so it survives inner blocks and a
    /// redeclaration refers to the same binding.
    fn declare_var(&mut self, name: &str) -> usize {
        if let Some(b) = self.scopes[0].get(name) {
            return b.slot;
        }
        let boxed = self.boxed_set.contains(name);
        let slot = self.next_slot;
        self.next_slot += 1;
        self.max_slot = self.max_slot.max(self.next_slot);
        self.scopes[0].insert(name.to_string(), Binding { slot, boxed });
        slot
    }
    fn resolve(&self, name: &str) -> Option<usize> {
        self.scopes.iter().rev().find_map(|s| s.get(name).map(|b| b.slot))
    }
    fn resolve_binding(&self, name: &str) -> Option<Binding> {
        self.scopes.iter().rev().find_map(|s| s.get(name).copied())
    }
    /// All names visible here (local scopes + already-inherited outer names),
    /// i.e. the would-be captures for an arrow lifted at this point.
    fn visible_names(&self) -> HashSet<String> {
        let mut names = self.outer_names.clone();
        for scope in &self.scopes {
            names.extend(scope.keys().cloned());
        }
        names
    }
}

impl Compiler {
    /// Register top-level function declarations and gather the remaining
    /// top-level statements (the module body: `var`s, IIFEs, expression
    /// statements) into `module_body` for a synthetic `main`.
    fn collect_fns(&mut self, module: &ast::Module) -> R<(Vec<ast::Stmt>, bool)> {
        let mut module_body: Vec<ast::Stmt> = Vec::new();
        let mut explicit_main = false;
        for item in &module.body {
            match item {
                ast::ModuleItem::Stmt(ast::Stmt::Decl(ast::Decl::Fn(f))) => {
                    let name = f.ident.sym.to_string();
                    if self.name_to_fid.contains_key(&name) {
                        return Err(format!("duplicate function `{name}`"));
                    }
                    if name == "main" {
                        explicit_main = true;
                    }
                    let fid = self.decls.len();
                    self.name_to_fid.insert(name.clone(), fid);
                    self.decls.push(DeclFn {
                        name,
                        function: Some((*f.function).clone()),
                        module_body: None,
                    });
                }
                ast::ModuleItem::Stmt(ast::Stmt::Empty(_)) => {}
                ast::ModuleItem::Stmt(s) => module_body.push(s.clone()),
                ast::ModuleItem::ModuleDecl(_) => {
                    return Err("ES module imports/exports are not supported".into());
                }
            }
        }
        Ok((module_body, explicit_main))
    }

    fn lower_declared(&mut self) -> R<()> {
        for i in 0..self.decls.len() {
            let name = self.decls[i].name.clone();
            let (nslots, nparams, arguments_slot, body) = match self.decls[i].function.clone() {
                Some(func) => self.lower_fn(&func)?,
                None => {
                    let stmts = self.decls[i].module_body.clone().unwrap();
                    self.lower_module_main(&stmts)?
                }
            };
            self.declared.push(FuncDef {
                name: leak(name),
                nslots,
                ncaptured: 0,
                nparams,
                slot_names: vec![],
                arguments_slot,
                kind: FnKind::Normal,
                strict: false,
                body,
            });
        }
        Ok(())
    }

    /// Lower the program's top-level statements as the body of a synthetic
    /// `main(input)` (the engine entry). `input` is the one dynamic value; the
    /// top-level `var`s and code run in order.
    fn lower_module_main(&mut self, stmts: &[ast::Stmt]) -> R<(usize, usize, Option<usize>, Vec<Stmt>)> {
        let mut ctx = FnCtx::new(HashSet::new());
        let pname = if self.script_input { SCRIPT_INPUT } else { "input" };
        let input = ast::Pat::Ident(ast::BindingIdent::from(ast::Ident::new_no_ctxt(pname.into(), Default::default())));
        let body = self.lower_function_body(&mut ctx, &[&input], stmts, false)?;
        Ok((ctx.max_slot.max(1), 1, ctx.arguments_slot, body))
    }

    /// Set up a function's scope and lower its body: parameters (after any
    /// captures the caller declared), hoisted `var`s and function
    /// declarations, the boxed cells of captured-and-mutated bindings, the
    /// `this` an arrow inside may capture, then the statements.
    fn lower_function_body(
        &mut self,
        ctx: &mut FnCtx,
        params: &[&ast::Pat],
        stmts: &[ast::Stmt],
        is_arrow: bool,
    ) -> R<Vec<Stmt>> {
        let info = scope::analyze(params, scope::Body::Stmts(stmts), is_arrow);
        let param_names: Vec<&str> = params.iter().map(|p| pat_ident(p)).collect::<R<Vec<_>>>()?;
        ctx.boxed_set = boxed_locals(&info, &param_names, &fn_decl_names(stmts));
        for name in &param_names {
            if ctx.boxed_set.contains(*name) {
                ctx.boxed_params.insert(name.to_string());
            }
            ctx.declare(name);
        }
        hoist_vars(stmts, ctx);
        // A boxed body-level `let`/`const`/`class` gets its cell at entry (a
        // hoisted function may capture it before its declaration runs).
        let mut lexical: Vec<&String> = info.top_lexical.iter().filter(|n| ctx.boxed_set.contains(*n)).collect();
        lexical.sort();
        for name in lexical {
            ctx.declare_var(name);
        }
        self.hoist_fn_decls(stmts, ctx);
        let mut body = Vec::new();
        // An arrow inside uses this function's `this`: bind it to a local the
        // arrow captures.
        if !is_arrow && info.nested_free.contains(scope::LEXICAL_THIS) {
            let slot = ctx.declare_var(scope::LEXICAL_THIS);
            body.push(Stmt::Let(slot, Expr::This));
        }
        body.extend(self.boxed_cell_stmts(ctx));
        body.extend(self.lower_fn_decls(stmts, ctx)?);
        if let Some(ci) = ctx.ctor {
            if ci.default_derived {
                // `constructor(...args) { super(...args); }`
                let args = ctx.arguments_slot_or_reserve();
                body.extend(self.lower_super_call(ctx, SuperArgs::Spread(Expr::Var(args)))?);
            } else if !ci.derived && ci.has_init {
                body.push(self.init_call(ctx)?);
            }
        }
        body.extend(self.lower_stmts(stmts, ctx)?);
        Ok(body)
    }

    /// Declare a block-scoped binding initialized to `value` (a boxed
    /// body-level binding writes its entry-created cell).
    fn bind_lexical(&mut self, name: &str, value: Expr, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        if ctx.boxed_set.contains(name) {
            match ctx.scopes[0].get(name).copied() {
                Some(b) if b.boxed && ctx.scopes.len() == 1 => {
                    out.push(Stmt::SetProp(Expr::Var(b.slot), "value".to_string(), value));
                    return Ok(());
                }
                _ => {
                    return Err(format!(
                        "block-scoped `{name}` is captured and mutated inside a nested block; \
                         not supported yet (use `var` or move it to the function body)"
                    ))
                }
            }
        }
        let slot = ctx.declare(name);
        out.push(Stmt::Let(slot, value));
        Ok(())
    }

    /// Lower `e`, the value bound to `name`: an anonymous function, arrow or
    /// class there takes `name` as its JS `name`.
    fn lower_named(&mut self, e: &ast::Expr, name: &str, ctx: &mut FnCtx) -> R<Expr> {
        let anonymous = match unparen(e) {
            ast::Expr::Fn(f) => f.ident.is_none(),
            ast::Expr::Class(c) => c.ident.is_none(),
            ast::Expr::Arrow(_) => true,
            _ => false,
        };
        if anonymous {
            ctx.name_hint = Some(name.to_string());
        }
        let r = self.lower_expr(e, ctx);
        ctx.name_hint = None;
        r
    }

    /// `this` in the current function (the captured lexical `this` if any).
    fn lower_this(&self, ctx: &FnCtx) -> Expr {
        match ctx.resolve(scope::LEXICAL_THIS) {
            Some(slot) => Expr::Var(slot),
            None => Expr::This,
        }
    }

    /// Run the class's instance field initializers on `this`.
    fn init_call(&self, ctx: &FnCtx) -> R<Stmt> {
        let init = ctx.resolve("%init").ok_or("internal: class field initializer not captured")?;
        Ok(Stmt::ExprStmt(Expr::Call(
            Box::new(Expr::Get(Box::new(Expr::Var(init)), "call".to_string())),
            vec![Expr::This],
        )))
    }

    /// `super(args)` in a derived constructor: construct with the parent,
    /// bind `this` (and the captured lexical `this`), then run the field
    /// initializers. The statements; the value of the call is `this`.
    fn lower_super_call(&mut self, ctx: &mut FnCtx, args: SuperArgs) -> R<Vec<Stmt>> {
        match ctx.ctor {
            Some(CtorInfo { derived: true, .. }) => {}
            _ => return Err("`super(...)` outside a derived class constructor".into()),
        }
        let parent = ctx.resolve("%super").ok_or("internal: superclass not captured")?;
        let call = match args {
            SuperArgs::List(a) => Expr::SuperCall(Box::new(Expr::Var(parent)), a),
            SuperArgs::Spread(arr) => Expr::SuperCallSpread(Box::new(Expr::Var(parent)), Box::new(arr)),
        };
        let mut out = vec![Stmt::ExprStmt(call)];
        if let Some(slot) = ctx.resolve(scope::LEXICAL_THIS) {
            out.push(Stmt::Set(slot, Expr::This));
        }
        if ctx.ctor.is_some_and(|c| c.has_init) {
            out.push(self.init_call(ctx)?);
        }
        Ok(out)
    }

    /// A property key: static (identifier, string, number) or computed.
    fn lower_prop_key(&mut self, k: &ast::PropName, ctx: &mut FnCtx) -> R<PropKey> {
        Ok(match k {
            ast::PropName::Computed(c) => PropKey::Computed(self.lower_expr(&c.expr, ctx)?),
            ast::PropName::Num(n) => PropKey::Static(JsNum(n.value).to_js_string()),
            other => PropKey::Static(prop_name(other)?),
        })
    }

    /// Lower a class to an expression whose value is its constructor:
    /// create the constructor (capturing the superclass and the field
    /// initializer), link prototypes for `extends`, define methods and
    /// accessors (non-enumerable) on the prototype or the constructor, then
    /// static fields. Inside the class, its name is a binding to the
    /// constructor; methods find `super` through their home object.
    fn lower_class(&mut self, class: &ast::Class, name: Option<&str>, ctx: &mut FnCtx) -> R<Expr> {
        let mut stmts = Vec::new();
        ctx.push();
        let derived = class.super_class.is_some();
        if let Some(sc) = &class.super_class {
            let e = self.lower_expr(sc, ctx)?;
            let slot = ctx.declare_boxed("%super", false);
            stmts.push(Stmt::Let(slot, e));
        }
        let mut instance_fields: Vec<(&ast::PropName, Option<&ast::Expr>)> = Vec::new();
        let mut ctor: Option<&ast::Constructor> = None;
        for m in &class.body {
            match m {
                ast::ClassMember::Constructor(c) => ctor = Some(c),
                ast::ClassMember::ClassProp(p) if !p.is_static => {
                    if matches!(p.key, ast::PropName::Computed(_)) {
                        return Err("computed class field names are not supported yet".into());
                    }
                    instance_fields.push((&p.key, p.value.as_deref()));
                }
                ast::ClassMember::ClassProp(_) | ast::ClassMember::Method(_) | ast::ClassMember::Empty(_) => {}
                ast::ClassMember::PrivateMethod(_) | ast::ClassMember::PrivateProp(_) => {
                    return Err("private class members are not supported yet".into())
                }
                ast::ClassMember::StaticBlock(_) => return Err("static blocks are not supported yet".into()),
                _ => return Err("unsupported class member".into()),
            }
        }
        let has_init = !instance_fields.is_empty();
        if has_init {
            let (fid, caps) = self.lift_arrow(&[], ArrowBody::Fields(instance_fields), ctx, LiftOpts::new(FnKind::Method).strict(true))?;
            let caps = self.capture_exprs(&caps, ctx)?;
            let slot = ctx.declare_boxed("%init", false);
            stmts.push(Stmt::Let(slot, Expr::Closure(fid, caps)));
        }
        // The constructor.
        let info = CtorInfo { derived, has_init, default_derived: derived && ctor.is_none() };
        let class_name = name.map(str::to_string).or_else(|| ctx.name_hint.take()).unwrap_or_default();
        let mut opts = LiftOpts::new(FnKind::ClassCtor { derived }).strict(true).named(class_name);
        opts.ctor = Some(info);
        if has_init {
            opts.extra_free.push("%init".into());
        }
        if derived {
            opts.extra_free.push("%super".into());
        }
        let class_slot = ctx.declare_boxed("%class", false);
        // The class name inside the class body refers to the constructor.
        if let Some(n) = name {
            ctx.scopes.last_mut().unwrap().insert(n.to_string(), Binding { slot: class_slot, boxed: false });
        }
        let (params, body): (Vec<ast::Pat>, Vec<ast::Stmt>) = match ctor {
            Some(c) => {
                let mut ps = Vec::new();
                for p in &c.params {
                    match p {
                        ast::ParamOrTsParamProp::Param(p) => ps.push(p.pat.clone()),
                        ast::ParamOrTsParamProp::TsParamProp(_) => return Err("TypeScript parameter properties".into()),
                    }
                }
                (ps, c.body.as_ref().map(|b| b.stmts.clone()).unwrap_or_default())
            }
            None => (vec![], vec![]),
        };
        // Bind the home object for `super.m` inside the constructor.
        let (fid, caps) = {
            // (`%home` is bound below; the constructor reads it lazily, so
            // capture the class and derive the prototype in the body.)
            self.lift_arrow(&params, ArrowBody::BlockOwned(body), ctx, opts)?
        };
        let caps = self.capture_exprs(&caps, ctx)?;
        stmts.push(Stmt::Let(class_slot, Expr::Closure(fid, caps)));
        if derived {
            let sup = ctx.resolve("%super").unwrap();
            // C.__proto__ = Super; C.prototype.__proto__ = Super.prototype
            stmts.push(Stmt::ExprStmt(Expr::DefineProps(
                Box::new(Expr::Var(class_slot)),
                vec![PropDef::Proto(Expr::Var(sup))],
            )));
            stmts.push(Stmt::ExprStmt(Expr::DefineProps(
                Box::new(Expr::Get(Box::new(Expr::Var(class_slot)), "prototype".into())),
                vec![PropDef::Proto(Expr::Get(Box::new(Expr::Var(sup)), "prototype".into()))],
            )));
        }
        let proto_slot = ctx.declare_boxed("%proto", false);
        stmts.push(Stmt::Let(proto_slot, Expr::Get(Box::new(Expr::Var(class_slot)), "prototype".into())));
        // Methods and accessors: non-enumerable.
        let mut static_fields = Vec::new();
        for m in &class.body {
            match m {
                ast::ClassMember::Method(m) => {
                    let home = if m.is_static { class_slot } else { proto_slot };
                    ctx.push();
                    ctx.scopes.last_mut().unwrap().insert("%home".into(), Binding { slot: home, boxed: false });
                    let key = self.lower_prop_key(&m.key, ctx)?;
                    let params: Vec<ast::Pat> = m.function.params.iter().map(|p| p.pat.clone()).collect();
                    let body = m.function.body.as_ref().map(|b| b.stmts.clone()).unwrap_or_default();
                    let fname = method_name(&key, match m.kind {
                        ast::MethodKind::Method => "",
                        ast::MethodKind::Getter => "get ",
                        ast::MethodKind::Setter => "set ",
                    });
                    let (fid, caps) =
                        self.lift_arrow(&params, ArrowBody::BlockOwned(body), ctx, LiftOpts::new(FnKind::Method).strict(true).named(fname))?;
                    let func = Expr::Closure(fid, self.capture_exprs(&caps, ctx)?);
                    ctx.pop();
                    let def = match m.kind {
                        ast::MethodKind::Method => PropDef::Data { key, value: func, attrs: WRITABLE_ATTRS | CONFIGURABLE_ATTR },
                        ast::MethodKind::Getter => PropDef::Accessor { key, getter: true, func, attrs: CONFIGURABLE_ATTR },
                        ast::MethodKind::Setter => PropDef::Accessor { key, getter: false, func, attrs: CONFIGURABLE_ATTR },
                    };
                    stmts.push(Stmt::ExprStmt(Expr::DefineProps(Box::new(Expr::Var(home)), vec![def])));
                }
                ast::ClassMember::ClassProp(p) if p.is_static => static_fields.push(p),
                _ => {}
            }
        }
        // Static fields, in order, with `this` the class.
        for p in static_fields {
            ctx.push();
            ctx.scopes.last_mut().unwrap().insert(scope::LEXICAL_THIS.into(), Binding { slot: class_slot, boxed: false });
            let key = self.lower_prop_key(&p.key, ctx)?;
            let value = match &p.value {
                Some(v) => self.lower_expr(v, ctx)?,
                None => Expr::Undefined,
            };
            ctx.pop();
            stmts.push(Stmt::ExprStmt(Expr::DefineProps(
                Box::new(Expr::Var(class_slot)),
                vec![PropDef::Data { key, value, attrs: DEFAULT_ATTRS }],
            )));
        }
        ctx.pop();
        Ok(Expr::Seq(stmts, Box::new(Expr::Var(class_slot))))
    }

    fn finish(mut self) -> Vec<FuncDef> {
        self.declared.append(&mut self.lifted);
        self.declared
    }

    /// Create the `{value: undefined}` cells for this function's own boxed vars,
    /// at the top of its body (so capture-by-reference cells exist before use).
    fn boxed_cell_stmts(&self, ctx: &FnCtx) -> Vec<Stmt> {
        let mut names: Vec<&String> = ctx.boxed_set.iter().collect();
        names.sort();
        names
            .into_iter()
            .filter_map(|name| ctx.resolve(name).map(|slot| (name, slot)))
            .map(|(name, slot)| {
                // A boxed parameter starts holding its incoming argument; wrap it
                // in place (`p = {value: p}`, the inner `Var(slot)` reading the raw
                // arg before the assignment rebinds the slot). A boxed local starts
                // `undefined` (it is hoisted).
                let init = if ctx.boxed_params.contains(name) {
                    Expr::Var(slot)
                } else {
                    Expr::Undefined
                };
                Stmt::Let(slot, Expr::Object(vec![("value".to_string(), init)]))
            })
            .collect()
    }

    /// Declare a slot (function-scoped, hoisted) for each direct-child
    /// `function` declaration of `stmts`, and record the names so `lower_stmt`
    /// skips them at their textual position. Must run after `hoist_vars` and
    /// after `ctx.boxed_set` is set (so the slot picks up the boxed flag).
    fn hoist_fn_decls(&self, stmts: &[ast::Stmt], ctx: &mut FnCtx) {
        for name in fn_decl_names(stmts) {
            ctx.declare_var(&name);
            ctx.hoisted_fns.insert(name);
        }
    }

    /// Lower the direct-child `function` declarations of `stmts` into assignment
    /// statements, emitted at the top of the body (JS function-declaration
    /// hoisting). Each becomes a closure assigned to its hoisted slot (or its
    /// `{value}` cell when boxed for capture-by-reference).
    fn lower_fn_decls(&mut self, stmts: &[ast::Stmt], ctx: &mut FnCtx) -> R<Vec<Stmt>> {
        let mut out = Vec::new();
        for s in stmts {
            let ast::Stmt::Decl(ast::Decl::Fn(f)) = s else {
                continue;
            };
            let name = f.ident.sym.to_string();
            let params: Vec<ast::Pat> =
                f.function.params.iter().map(|p| p.pat.clone()).collect();
            let body = match &f.function.body {
                Some(b) => b.stmts.clone(),
                None => return Err(format!("function `{name}` without a body")),
            };
            let (fid, captures) =
                self.lift_arrow(&params, ArrowBody::BlockOwned(body), ctx, LiftOpts::new(FnKind::Normal).named(name.clone()))?;
            let caps = self.capture_exprs(&captures, ctx)?;
            let closure = Expr::Closure(fid, caps);
            let b = ctx
                .resolve_binding(&name)
                .expect("fn-decl slot declared by hoist_fn_decls");
            if b.boxed {
                out.push(Stmt::SetProp(Expr::Var(b.slot), "value".to_string(), closure));
            } else {
                out.push(Stmt::Set(b.slot, closure));
            }
        }
        Ok(out)
    }

    /// Lower a function (declaration or lifted expression). Returns
    /// (nslots, nparams, arguments_slot, body).
    fn lower_fn(&mut self, function: &ast::Function) -> R<(usize, usize, Option<usize>, Vec<Stmt>)> {
        let block = match &function.body {
            Some(b) => b,
            None => return Err("function without a body".into()),
        };
        let mut ctx = FnCtx::new(HashSet::new());
        let params: Vec<&ast::Pat> = function.params.iter().map(|p| &p.pat).collect();
        let nparams = params.len();
        let body = self.lower_function_body(&mut ctx, &params, &block.stmts, false)?;
        Ok((ctx.max_slot.max(nparams), nparams, ctx.arguments_slot, body))
    }

    /// Lift an arrow / function expression to a top-level function via closure
    /// conversion: its free variables that are visible in the enclosing scope
    /// become leading *captured* parameters (slots `0..ncaptured`). Returns the
    /// new fid and the captured names (in capture-slot order) so the caller emits
    /// `Closure(fid, [capture values])`.
    ///
    /// Captures are by VALUE (snapshot at closure creation). This matches JS for
    /// immediately-invoked functions and for captures that aren't reassigned
    /// after creation; a long-lived closure observing a later mutation of a
    /// captured variable is NOT modeled (Node validation would surface it).
    fn lift_arrow(
        &mut self,
        params: &[ast::Pat],
        body: ArrowBody,
        enclosing: &FnCtx,
        opts: LiftOpts,
    ) -> R<(usize, Vec<(String, bool)>)> {
        let kind = opts.kind;
        // free variables visible outside become captures (deterministic order),
        // each tagged with whether it is a boxed cell in the enclosing scope.
        let is_arrow = kind == FnKind::Arrow;
        let param_refs: Vec<&ast::Pat> = params.iter().collect();
        let mut free: Vec<String> = match &body {
            ArrowBody::Block(s) => scope::analyze(&param_refs, scope::Body::Stmts(s), is_arrow).free,
            ArrowBody::BlockOwned(s) => scope::analyze(&param_refs, scope::Body::Stmts(s), is_arrow).free,
            ArrowBody::Expr(e) => scope::analyze(&param_refs, scope::Body::Expr(e), is_arrow).free,
            ArrowBody::Fields(fs) => {
                let stmts = field_value_stmts(fs);
                scope::analyze(&[], scope::Body::Stmts(&stmts), false).free
            }
        }
        .into_iter()
        .collect();
        for n in &opts.extra_free {
            if !free.contains(n) {
                free.push(n.clone());
            }
        }
        free.sort();
        let visible = enclosing.visible_names();
        let captures: Vec<(String, bool)> = free
            .into_iter()
            .filter(|n| visible.contains(n))
            .map(|n| {
                let boxed = enclosing.resolve_binding(&n).map_or(false, |b| b.boxed);
                (n, boxed)
            })
            .collect();

        let mut ctx = FnCtx::new(HashSet::new());
        ctx.ctor = opts.ctor;
        for (name, boxed) in &captures {
            ctx.declare_boxed(name, *boxed); // captured slots first; cell from enclosing
        }
        let ncaptured = captures.len();
        let nparams = params.len();
        let stmts = match body {
            ArrowBody::Block(stmts) => self.lower_function_body(&mut ctx, &param_refs, stmts, is_arrow)?,
            ArrowBody::BlockOwned(stmts) => self.lower_function_body(&mut ctx, &param_refs, &stmts, is_arrow)?,
            ArrowBody::Expr(e) => {
                let ret = ast::Stmt::Return(ast::ReturnStmt { span: Default::default(), arg: Some(Box::new(e.clone())) });
                self.lower_function_body(&mut ctx, &param_refs, std::slice::from_ref(&ret), is_arrow)?
            }
            ArrowBody::Fields(fs) => {
                // Instance field initializers: define each on `this`, in order.
                let analysis = field_value_stmts(&fs);
                let mut body = self.lower_function_body(&mut ctx, &[], &[], false)?;
                if scope::analyze(&[], scope::Body::Stmts(&analysis), false).nested_free.contains(scope::LEXICAL_THIS)
                    && ctx.resolve(scope::LEXICAL_THIS).is_none()
                {
                    let slot = ctx.declare_var(scope::LEXICAL_THIS);
                    body.insert(0, Stmt::Let(slot, Expr::This));
                }
                for (key, value) in fs {
                    let key = self.lower_prop_key(key, &mut ctx)?;
                    let value = match value {
                        Some(v) => self.lower_expr(v, &mut ctx)?,
                        None => Expr::Undefined,
                    };
                    let this = self.lower_this(&ctx);
                    body.push(Stmt::ExprStmt(Expr::DefineProps(
                        Box::new(this),
                        vec![PropDef::Data { key, value, attrs: DEFAULT_ATTRS }],
                    )));
                }
                body
            }
        };
        let fid = self.decls.len() + self.lifted.len();
        self.lifted.push(FuncDef {
            name: leak(opts.name.clone()),
            nslots: ctx.max_slot.max(ncaptured + nparams),
            ncaptured,
            nparams,
            slot_names: vec![],
            arguments_slot: ctx.arguments_slot,
            kind,
            strict: opts.strict,
            body: stmts,
        });
        Ok((fid, captures))
    }

    /// Lower the capture values for a lifted closure: the enclosing slot's
    /// content (the cell itself if boxed, else the value).
    fn capture_exprs(&self, captures: &[(String, bool)], ctx: &FnCtx) -> R<Vec<Expr>> {
        let mut caps = Vec::with_capacity(captures.len());
        for (name, _boxed) in captures {
            let slot = ctx
                .resolve(name)
                .ok_or_else(|| format!("capture of unbound `{name}`"))?;
            caps.push(Expr::Var(slot));
        }
        Ok(caps)
    }

    // ---- statements ----

    fn lower_stmts(&mut self, stmts: &[ast::Stmt], ctx: &mut FnCtx) -> R<Vec<Stmt>> {
        let mut out = Vec::new();
        for s in stmts {
            self.lower_stmt(s, ctx, &mut out)?;
        }
        Ok(out)
    }

    /// Lower a block or single statement into a fresh `Vec<Stmt>` (its own scope).
    fn lower_body(&mut self, s: &ast::Stmt, ctx: &mut FnCtx) -> R<Vec<Stmt>> {
        ctx.push();
        let mut out = Vec::new();
        match s {
            ast::Stmt::Block(b) => {
                for st in &b.stmts {
                    self.lower_stmt(st, ctx, &mut out)?;
                }
            }
            other => self.lower_stmt(other, ctx, &mut out)?,
        }
        ctx.pop();
        Ok(out)
    }

    fn lower_stmt(&mut self, s: &ast::Stmt, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        match s {
            ast::Stmt::Decl(ast::Decl::Var(v)) => self.lower_var_decl(v, ctx, out)?,
            ast::Stmt::Decl(ast::Decl::Fn(f)) => {
                // Direct-child function declarations were hoisted+assigned at the
                // top of the body (see lower_fn_decls); skip them here. A
                // function declaration nested inside a block is not hoisted by
                // this subset.
                let name = f.ident.sym.to_string();
                if !ctx.hoisted_fns.contains(&name) {
                    return Err(format!(
                        "`function {name}` declared inside a block is not supported; \
                         move it to the top level of the function body"
                    ));
                }
            }
            // `class C {...}` binds `C` like `let`.
            ast::Stmt::Decl(ast::Decl::Class(c)) => {
                let name = c.ident.sym.to_string();
                let value = self.lower_class(&c.class, Some(&name), ctx)?;
                self.bind_lexical(&name, value, ctx, out)?;
            }
            ast::Stmt::Decl(_) => return Err("unsupported declaration (using/etc.)".into()),
            ast::Stmt::Expr(e) => self.lower_expr_stmt(&e.expr, ctx, out)?,
            ast::Stmt::Return(r) => {
                let e = match &r.arg {
                    Some(e) => self.lower_expr(e, ctx)?,
                    None => Expr::Undefined,
                };
                out.push(Stmt::Return(e));
            }
            ast::Stmt::If(i) => {
                let cond = self.lower_expr(&i.test, ctx)?;
                let cons = self.lower_body(&i.cons, ctx)?;
                let alt = match &i.alt {
                    Some(a) => self.lower_body(a, ctx)?,
                    None => vec![],
                };
                out.push(Stmt::If(cond, cons, alt));
            }
            ast::Stmt::While(w) => {
                let cond = self.lower_expr(&w.test, ctx)?;
                ctx.break_depth += 1;
                ctx.loop_depth += 1;
                let body = self.lower_body(&w.body, ctx)?;
                ctx.loop_depth -= 1;
                ctx.break_depth -= 1;
                out.push(Stmt::While(cond, body));
            }
            ast::Stmt::For(f) => self.lower_for(f, ctx, out)?,
            ast::Stmt::Switch(sw) => self.lower_switch(sw, ctx, out)?,
            ast::Stmt::Break(b) => {
                if b.label.is_some() {
                    return Err("labeled `break` is not supported".into());
                }
                if ctx.break_depth == 0 {
                    return Err("`break` outside of a switch or loop".into());
                }
                out.push(Stmt::Break);
            }
            ast::Stmt::Continue(c) => {
                if c.label.is_some() {
                    return Err("labeled `continue` is not supported".into());
                }
                if ctx.loop_depth == 0 {
                    return Err("`continue` outside of a loop".into());
                }
                out.push(Stmt::Continue);
            }
            ast::Stmt::Block(b) => {
                ctx.push();
                for st in &b.stmts {
                    self.lower_stmt(st, ctx, out)?;
                }
                ctx.pop();
            }
            ast::Stmt::Empty(_) => {}
            ast::Stmt::DoWhile(_) => return Err("`do...while` is not supported".into()),
            ast::Stmt::ForIn(_) | ast::Stmt::ForOf(_) => {
                return Err("`for..in` / `for..of` are not supported (use an index `for`)".into());
            }
            ast::Stmt::Throw(t) => {
                let e = self.lower_expr(&t.arg, ctx)?;
                out.push(Stmt::Throw(e));
            }
            ast::Stmt::Try(t) => self.lower_try(t, ctx, out)?,
            other => return Err(format!("unsupported statement: {:?}", std::mem::discriminant(other))),
        }
        Ok(())
    }

    fn lower_for(&mut self, f: &ast::ForStmt, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        // `for (init; cond; update) body` becomes `init; For { cond, body, update }`.
        // Keeping `update` separate lets `continue` run it before re-testing.
        ctx.push();
        match &f.init {
            Some(ast::VarDeclOrExpr::VarDecl(v)) => self.lower_var_decl(v, ctx, out)?,
            Some(ast::VarDeclOrExpr::Expr(e)) => self.lower_expr_stmt(e, ctx, out)?,
            None => {}
        }
        // An absent test means `true`: `for (;;)` is an infinite loop, exited via
        // `break`/`return`.
        let cond = match &f.test {
            Some(e) => self.lower_expr(e, ctx)?,
            None => Expr::Bool(true),
        };
        ctx.break_depth += 1;
        ctx.loop_depth += 1;
        let body = self.lower_body(&f.body, ctx)?;
        let mut update = Vec::new();
        if let Some(u) = &f.update {
            self.lower_expr_stmt(u, ctx, &mut update)?;
        }
        ctx.loop_depth -= 1;
        ctx.break_depth -= 1;
        out.push(Stmt::For { cond, body, update });
        ctx.pop();
        Ok(())
    }

    fn lower_switch(&mut self, sw: &ast::SwitchStmt, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        let disc = self.lower_expr(&sw.discriminant, ctx)?;
        ctx.break_depth += 1;
        let mut clauses = Vec::new();
        for case in &sw.cases {
            let body = {
                ctx.push();
                let mut b = Vec::new();
                for st in &case.cons {
                    self.lower_stmt(st, ctx, &mut b)?;
                }
                ctx.pop();
                b
            };
            match &case.test {
                Some(t) => {
                    let test = self.lower_expr(t, ctx)?;
                    clauses.push(Clause::Case(test, body));
                }
                None => clauses.push(Clause::Default(body)),
            }
        }
        ctx.break_depth -= 1;
        out.push(Stmt::Switch(disc, clauses));
        Ok(())
    }

    /// Lower a `var`/`let`/`const` declaration (one or more declarators). `var`
    /// is function-scoped and hoisted; `let`/`const` are block-scoped.
    fn lower_var_decl(&mut self, v: &ast::VarDecl, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        let is_var = matches!(v.kind, ast::VarDeclKind::Var);
        for d in &v.decls {
            let name = pat_ident(&d.name)?;
            // `var x = c ? a : b` is an `if` (see `lower_cond_assign`).
            if let (true, Some(e)) = (is_var && !ctx.boxed_set.contains(name), &d.init) {
                if is_cond(e) {
                    let slot = ctx.declare_var(name);
                    self.lower_cond_assign(e, ctx, &|v| Stmt::Set(slot, v), out)?;
                    continue;
                }
            }
            let init = match &d.init {
                Some(e) => Some(self.lower_named(e, name, ctx)?),
                None => None,
            };
            if is_var {
                // Hoisted: the slot already holds `undefined` (or a `{value}` cell
                // if boxed), created at function entry; only an explicit
                // initializer assigns (a bare `var x;` after a write is a no-op).
                let slot = ctx.declare_var(name);
                let boxed = ctx.boxed_set.contains(name);
                if let Some(e) = init {
                    if boxed {
                        out.push(Stmt::SetProp(Expr::Var(slot), "value".to_string(), e));
                    } else {
                        out.push(Stmt::Set(slot, e));
                    }
                }
            } else {
                if ctx.boxed_set.contains(name) {
                    // A boxed body-level lexical binding: its cell was created
                    // at entry (see `lower_function_body`).
                    match ctx.scopes[0].get(name).copied() {
                        Some(b) if b.boxed && ctx.scopes.len() == 1 => {
                            out.push(Stmt::SetProp(Expr::Var(b.slot), "value".to_string(), init.unwrap_or(Expr::Undefined)));
                            continue;
                        }
                        _ => {
                            return Err(format!(
                                "block-scoped `{name}` is captured and mutated inside a nested block; \
                                 not supported yet (use `var` or move it to the function body)"
                            ))
                        }
                    }
                }
                let slot = ctx.declare(name);
                out.push(Stmt::Let(slot, init.unwrap_or(Expr::Undefined)));
            }
        }
        Ok(())
    }

    /// Lower `target = test ? cons : alt` (nested ternaries in the arms too) as
    /// `if (test) target = cons; else target = alt;`. A ternary assigned to a
    /// local is a two-way branch exactly like an `if`, so it gets the `if`
    /// treatment: control splits on a dynamic test and the arms rejoin with the
    /// usual join generalization, which keeps a static dispatch variable (an
    /// interpreter's `pc = c ? L1 : L2`) static on both paths instead of turning
    /// it into one dynamic value. `assign` builds the store for one arm's value.
    fn lower_cond_assign(
        &mut self,
        e: &ast::Expr,
        ctx: &mut FnCtx,
        assign: &dyn Fn(Expr) -> Stmt,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        match e {
            ast::Expr::Paren(p) => self.lower_cond_assign(&p.expr, ctx, assign, out),
            ast::Expr::Cond(c) => {
                let test = self.lower_expr(&c.test, ctx)?;
                let mut cons = vec![];
                self.lower_cond_assign(&c.cons, ctx, assign, &mut cons)?;
                let mut alt = vec![];
                self.lower_cond_assign(&c.alt, ctx, assign, &mut alt)?;
                out.push(Stmt::If(test, cons, alt));
                Ok(())
            }
            other => {
                let v = self.lower_expr(other, ctx)?;
                out.push(assign(v));
                Ok(())
            }
        }
    }

    fn lower_try(&mut self, t: &ast::TryStmt, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        if t.finalizer.is_some() {
            return Err("`finally` is not yet supported".into());
        }
        let handler = match &t.handler {
            Some(h) => h,
            None => return Err("a `try` without `catch` is not supported".into()),
        };
        // try body, in its own scope
        ctx.push();
        let mut body = Vec::new();
        for st in &t.block.stmts {
            self.lower_stmt(st, ctx, &mut body)?;
        }
        ctx.pop();
        // catch body, with the (optional) exception binding in its own scope
        ctx.push();
        let catch_slot = match &handler.param {
            Some(p) => Some(ctx.declare(pat_ident(p)?)),
            None => None,
        };
        let mut catch_body = Vec::new();
        for st in &handler.body.stmts {
            self.lower_stmt(st, ctx, &mut catch_body)?;
        }
        ctx.pop();
        out.push(Stmt::Try { body, catch_slot, catch_body });
        Ok(())
    }

    /// Lower an expression used in statement position (assignments, calls, the
    /// `arr.push(x)` form).
    fn lower_expr_stmt(&mut self, e: &ast::Expr, ctx: &mut FnCtx, out: &mut Vec<Stmt>) -> R<()> {
        match e {
            // `i++` / `--i` etc. in statement position (e.g. a `for` update): the
            // result value is discarded, so pre/post doesn't matter — it's just
            // `target = target ± 1`.
            ast::Expr::Update(u) => {
                let op = match u.op {
                    ast::UpdateOp::PlusPlus => Bop::Add,
                    ast::UpdateOp::MinusMinus => Bop::Sub,
                };
                let one = Box::new(Expr::Num(JsNum::int(1)));
                // `t++` is `t = ToNumber(t) + 1`, not `t = t + 1` (which would
                // *concatenate* for a string/object `t`: `"3"++` is 4, not "31";
                // `obj++` is NaN, not "[object Object]1"). `x - 0` is ToNumber(x)
                // and folds to nothing when `x` is already numeric. (The `--`/Sub
                // form already coerces, but applying it uniformly is harmless.)
                let to_num = |e: Expr| Expr::Bin(Bop::Sub, Box::new(e), Box::new(Expr::Num(JsNum::int(0))));
                match &*u.arg {
                    ast::Expr::Ident(id) => {
                        let name = id.sym.as_str();
                        let b = ctx
                            .resolve_binding(name)
                            .ok_or_else(|| format!("update of unbound variable `{name}`"))?;
                        if b.boxed {
                            let cur = Expr::Get(Box::new(Expr::Var(b.slot)), "value".to_string());
                            out.push(Stmt::SetProp(
                                Expr::Var(b.slot),
                                "value".to_string(),
                                Expr::Bin(op, Box::new(to_num(cur)), one),
                            ));
                        } else {
                            out.push(Stmt::Set(
                                b.slot,
                                Expr::Bin(op, Box::new(to_num(Expr::Var(b.slot))), one),
                            ));
                        }
                    }
                    ast::Expr::Member(m) => {
                        let obj = self.lower_expr(&m.obj, ctx)?;
                        match &m.prop {
                            ast::MemberProp::Ident(id) => {
                                let key = id.sym.to_string();
                                let cur = Expr::Get(Box::new(obj.clone()), key.clone());
                                out.push(Stmt::SetProp(obj, key, Expr::Bin(op, Box::new(to_num(cur)), one)));
                            }
                            ast::MemberProp::Computed(c) => {
                                let idx = self.lower_expr(&c.expr, ctx)?;
                                let cur =
                                    Expr::Index(Box::new(obj.clone()), Box::new(idx.clone()));
                                out.push(Stmt::SetIndex(obj, idx, Expr::Bin(op, Box::new(to_num(cur)), one)));
                            }
                            ast::MemberProp::PrivateName(_) => {
                                return Err("private fields are not supported".into())
                            }
                        }
                    }
                    _ => return Err("`++`/`--` on an unsupported target".into()),
                }
            }
            ast::Expr::Assign(a)
                if matches!(a.op, ast::AssignOp::Assign)
                    && is_cond(&a.right)
                    && matches!(&a.left, ast::AssignTarget::Simple(ast::SimpleAssignTarget::Ident(bi))
                        if matches!(ctx.resolve_binding(bi.id.sym.as_str()), Some(b) if !b.boxed)) =>
            {
                // `x = c ? a : b` on a local is an `if` (see `lower_cond_assign`).
                let ast::AssignTarget::Simple(ast::SimpleAssignTarget::Ident(bi)) = &a.left else {
                    unreachable!()
                };
                let slot = ctx.resolve_binding(bi.id.sym.as_str()).unwrap().slot;
                self.lower_cond_assign(&a.right, ctx, &|v| Stmt::Set(slot, v), out)?;
            }
            ast::Expr::Assign(a) => {
                let rhs = self.lower_expr(&a.right, ctx)?;
                // A compound assignment `t <op>= r` desugars to `t = t <op> r`.
                // Modeled arithmetic uses a folding `Bin`; everything else pure
                // (`/`, `%`, bitwise, shifts, `**`) passes through as `Opaque`.
                let op_combine: Option<Combine> = match a.op {
                    ast::AssignOp::Assign => None,
                    ast::AssignOp::AddAssign => Some(Combine::Bin(Bop::Add)),
                    ast::AssignOp::SubAssign => Some(Combine::Bin(Bop::Sub)),
                    ast::AssignOp::MulAssign => Some(Combine::Bin(Bop::Mul)),
                    ast::AssignOp::DivAssign => Some(Combine::Opaque("/")),
                    ast::AssignOp::ModAssign => Some(Combine::Opaque("%")),
                    ast::AssignOp::ExpAssign => Some(Combine::Opaque("**")),
                    // Bitwise / shift compound assignments fold like their binary
                    // forms (modeled `Bop`s), not opaque.
                    ast::AssignOp::BitAndAssign => Some(Combine::Bin(Bop::BitAnd)),
                    ast::AssignOp::BitOrAssign => Some(Combine::Bin(Bop::BitOr)),
                    ast::AssignOp::BitXorAssign => Some(Combine::Bin(Bop::BitXor)),
                    ast::AssignOp::LShiftAssign => Some(Combine::Bin(Bop::Shl)),
                    ast::AssignOp::RShiftAssign => Some(Combine::Bin(Bop::Shr)),
                    ast::AssignOp::ZeroFillRShiftAssign => Some(Combine::Bin(Bop::UShr)),
                    // `&&=` / `||=` / `??=` are short-circuiting (conditional
                    // assignment); their control flow is not modeled here.
                    other => return Err(format!("unsupported assignment operator {:?}", other)),
                };
                // resolve the target
                match &a.left {
                    ast::AssignTarget::Simple(ast::SimpleAssignTarget::Ident(bi)) => {
                        let name = bi.id.sym.as_str();
                        match ctx.resolve_binding(name) {
                            // boxed: write through the `{value}` cell
                            Some(b) if b.boxed => {
                                let value = combine_assign(&op_combine, rhs, || {
                                    Expr::Get(Box::new(Expr::Var(b.slot)), "value".to_string())
                                });
                                out.push(Stmt::SetProp(Expr::Var(b.slot), "value".to_string(), value));
                            }
                            Some(b) => {
                                let value =
                                    combine_assign(&op_combine, rhs, || Expr::Var(b.slot));
                                out.push(Stmt::Set(b.slot, value));
                            }
                            // Assignment to an undeclared name = an implicit global
                            // write; passes through to the residual.
                            None => {
                                let value = combine_assign(&op_combine, rhs, || {
                                    Expr::Global(name.to_string())
                                });
                                out.push(Stmt::SetGlobal(name.to_string(), value));
                            }
                        }
                    }
                    ast::AssignTarget::Simple(ast::SimpleAssignTarget::Member(m)) => {
                        let obj = self.lower_expr(&m.obj, ctx)?;
                        match &m.prop {
                            ast::MemberProp::Ident(id) => {
                                let key = id.sym.to_string();
                                let value = combine_assign(&op_combine, rhs, || {
                                    Expr::Get(Box::new(obj.clone()), key.clone())
                                });
                                out.push(Stmt::SetProp(obj, key, value));
                            }
                            ast::MemberProp::Computed(c) => {
                                let idx = self.lower_expr(&c.expr, ctx)?;
                                let value = combine_assign(&op_combine, rhs, || {
                                    Expr::Index(Box::new(obj.clone()), Box::new(idx.clone()))
                                });
                                out.push(Stmt::SetIndex(obj, idx, value));
                            }
                            ast::MemberProp::PrivateName(_) => {
                                return Err("private fields are not supported".into())
                            }
                        }
                    }
                    _ => return Err("unsupported assignment target (destructuring?)".into()),
                }
            }
            ast::Expr::Call(c) => {
                // `arr.push(x)` is the one statement-form method call we support.
                if let Some((arr, args)) = self.as_push_call(c, ctx)? {
                    if args.len() != 1 {
                        return Err("`push` takes exactly one argument in this subset".into());
                    }
                    out.push(Stmt::Push(arr, args.into_iter().next().unwrap()));
                } else {
                    let call = self.lower_call(c, ctx)?;
                    out.push(Stmt::ExprStmt(call));
                }
            }
            // `delete obj.k` / `delete obj[i]` as a statement (the common form).
            ast::Expr::Unary(u) if matches!(u.op, ast::UnaryOp::Delete) => {
                let member = match &*u.arg {
                    ast::Expr::Member(m) => m,
                    _ => return Err("`delete` of a non-member expression is not supported".into()),
                };
                let obj = self.lower_expr(&member.obj, ctx)?;
                match &member.prop {
                    ast::MemberProp::Ident(id) => {
                        out.push(Stmt::DeleteProp(obj, id.sym.to_string()));
                    }
                    ast::MemberProp::Computed(c) => {
                        let idx = self.lower_expr(&c.expr, ctx)?;
                        out.push(Stmt::DeleteIndex(obj, idx));
                    }
                    ast::MemberProp::PrivateName(_) => {
                        return Err("private fields are not supported".into())
                    }
                }
            }
            ast::Expr::Paren(p) => self.lower_expr_stmt(&p.expr, ctx, out)?,
            other => {
                // any other expression statement: lower as a (side-effect-free) expr
                let lowered = self.lower_expr(other, ctx)?;
                out.push(Stmt::ExprStmt(lowered));
            }
        }
        Ok(())
    }

    // ---- expressions ----

    fn lower_expr(&mut self, e: &ast::Expr, ctx: &mut FnCtx) -> R<Expr> {
        match e {
            ast::Expr::Lit(lit) => lower_lit(lit),
            ast::Expr::Ident(id) => self.lower_ident(id.sym.as_str(), ctx),
            ast::Expr::Paren(p) => self.lower_expr(&p.expr, ctx),
            ast::Expr::Bin(b) => {
                // Operators we model and constant-fold:
                let modeled = match b.op {
                    ast::BinaryOp::Add => Some(Bop::Add),
                    ast::BinaryOp::Sub => Some(Bop::Sub),
                    ast::BinaryOp::Mul => Some(Bop::Mul),
                    ast::BinaryOp::Lt => Some(Bop::Lt),
                    ast::BinaryOp::LtEq => Some(Bop::Le),
                    ast::BinaryOp::Gt => Some(Bop::Gt),
                    ast::BinaryOp::GtEq => Some(Bop::Ge),
                    ast::BinaryOp::EqEqEq => Some(Bop::Eq),
                    ast::BinaryOp::NotEqEq => Some(Bop::Ne),
                    // Bitwise / shift: modeled so they fold on static integers
                    // (JS 32-bit semantics) and residualize when dynamic.
                    ast::BinaryOp::BitAnd => Some(Bop::BitAnd),
                    ast::BinaryOp::BitOr => Some(Bop::BitOr),
                    ast::BinaryOp::BitXor => Some(Bop::BitXor),
                    ast::BinaryOp::LShift => Some(Bop::Shl),
                    ast::BinaryOp::RShift => Some(Bop::Shr),
                    ast::BinaryOp::ZeroFillRShift => Some(Bop::UShr),
                    _ => None,
                };
                let l = self.lower_expr(&b.left, ctx)?;
                let r = self.lower_expr(&b.right, ctx)?;
                if let Some(op) = modeled {
                    return Ok(Expr::Bin(op, Box::new(l), Box::new(r)));
                }
                // Operators we don't model but that are pure over primitives:
                // pass them through verbatim (the operands are still specialized).
                let token = match b.op {
                    ast::BinaryOp::Div => "/",
                    ast::BinaryOp::Mod => "%",
                    ast::BinaryOp::Exp => "**",
                    ast::BinaryOp::LogicalAnd => "&&",
                    ast::BinaryOp::LogicalOr => "||",
                    ast::BinaryOp::NullishCoalescing => "??",
                    ast::BinaryOp::EqEq => "==",
                    ast::BinaryOp::NotEq => "!=",
                    // `in` / `instanceof` are pure (no mutation); an object
                    // operand escapes, then the test passes through verbatim.
                    ast::BinaryOp::In => "in",
                    ast::BinaryOp::InstanceOf => "instanceof",
                    other => return Err(format!("unsupported binary operator {:?}", other)),
                };
                Ok(Expr::Opaque(token.to_string(), vec![l, r]))
            }
            ast::Expr::Unary(u) => match u.op {
                ast::UnaryOp::Minus => {
                    // Unary minus is its own (foldable) operator: `0 - x` would
                    // give `+0` for `x = 0`, where JS gives `-0`.
                    let arg = self.lower_expr(&u.arg, ctx)?;
                    Ok(Expr::Opaque("-".to_string(), vec![arg]))
                }
                // Unary `+x` is `ToNumber(x)`, exactly `x - 0` (unary `-` is
                // `0 - x`). Lowering it this way means the coercion is real (the
                // old identity lowering silently dropped it) and folds through the
                // same numeric-coercion path as subtraction.
                ast::UnaryOp::Plus => {
                    let arg = self.lower_expr(&u.arg, ctx)?;
                    Ok(Expr::Bin(Bop::Sub, Box::new(arg), Box::new(Expr::Num(JsNum::int(0)))))
                }
                // Pure unary operators pass through. (`void e` evaluates `e` and
                // yields undefined; emitting `(void e)` preserves both.)
                ast::UnaryOp::Bang
                | ast::UnaryOp::Tilde
                | ast::UnaryOp::TypeOf
                | ast::UnaryOp::Void => {
                    let token = match u.op {
                        ast::UnaryOp::Bang => "!",
                        ast::UnaryOp::Tilde => "~",
                        ast::UnaryOp::TypeOf => "typeof",
                        ast::UnaryOp::Void => "void",
                        _ => unreachable!(),
                    };
                    let arg = self.lower_expr(&u.arg, ctx)?;
                    Ok(Expr::Opaque(token.to_string(), vec![arg]))
                }
                ast::UnaryOp::Delete => {
                    Err("`delete` as a value is not supported (use it as a statement)".into())
                }
            },
            ast::Expr::Member(m) => {
                let obj = self.lower_expr(&m.obj, ctx)?;
                match &m.prop {
                    ast::MemberProp::Ident(id) => Ok(Expr::Get(Box::new(obj), id.sym.to_string())),
                    ast::MemberProp::Computed(c) => {
                        let idx = self.lower_expr(&c.expr, ctx)?;
                        Ok(Expr::Index(Box::new(obj), Box::new(idx)))
                    }
                    ast::MemberProp::PrivateName(_) => Err("private fields are not supported".into()),
                }
            }
            ast::Expr::Array(a) => {
                let mut elems = Vec::with_capacity(a.elems.len());
                for el in &a.elems {
                    match el {
                        Some(es) => {
                            if es.spread.is_some() {
                                return Err("array spread is not supported".into());
                            }
                            elems.push(self.lower_expr(&es.expr, ctx)?);
                        }
                        None => return Err("array holes are not supported".into()),
                    }
                }
                Ok(Expr::Array(elems))
            }
            ast::Expr::Object(o) => {
                // Leading plain `key: value` properties build the object;
                // anything else (methods, accessors, computed keys, spread,
                // `__proto__`), and everything after it, is defined in order.
                let mut fields = Vec::with_capacity(o.props.len());
                let mut defs: Vec<PropDef> = Vec::new();
                for p in &o.props {
                    match p {
                        ast::PropOrSpread::Prop(prop) => match &**prop {
                            ast::Prop::KeyValue(kv) => {
                                let is_proto = matches!(&kv.key, ast::PropName::Ident(i) if i.sym == *"__proto__")
                                    || matches!(&kv.key, ast::PropName::Str(st) if st.value == *"__proto__");
                                let value = self.lower_expr(&kv.value, ctx)?;
                                if is_proto {
                                    defs.push(PropDef::Proto(value));
                                    continue;
                                }
                                let key = self.lower_prop_key(&kv.key, ctx)?;
                                match key {
                                    PropKey::Static(k) if defs.is_empty() => fields.push((k, value)),
                                    key => defs.push(PropDef::Data { key, value, attrs: DEFAULT_ATTRS }),
                                }
                            }
                            ast::Prop::Shorthand(id) => {
                                let name = id.sym.to_string();
                                let value = self.lower_ident(&name, ctx)?;
                                if defs.is_empty() {
                                    fields.push((name, value));
                                } else {
                                    defs.push(PropDef::Data { key: PropKey::Static(name), value, attrs: DEFAULT_ATTRS });
                                }
                            }
                            ast::Prop::Method(m) => {
                                let key = self.lower_prop_key(&m.key, ctx)?;
                                let params: Vec<ast::Pat> = m.function.params.iter().map(|p| p.pat.clone()).collect();
                                let body = m.function.body.as_ref().map(|b| b.stmts.clone()).unwrap_or_default();
                                let (fid, caps) = self.lift_arrow(&params, ArrowBody::BlockOwned(body), ctx, LiftOpts::new(FnKind::Method).named(method_name(&key, "")))?;
                                let value = Expr::Closure(fid, self.capture_exprs(&caps, ctx)?);
                                defs.push(PropDef::Data { key, value, attrs: DEFAULT_ATTRS });
                            }
                            ast::Prop::Getter(g) => {
                                let key = self.lower_prop_key(&g.key, ctx)?;
                                let body = g.body.as_ref().map(|b| b.stmts.clone()).unwrap_or_default();
                                let (fid, caps) = self.lift_arrow(&[], ArrowBody::BlockOwned(body), ctx, LiftOpts::new(FnKind::Method).named(method_name(&key, "get ")))?;
                                let func = Expr::Closure(fid, self.capture_exprs(&caps, ctx)?);
                                defs.push(PropDef::Accessor { key, getter: true, func, attrs: ATTR_ENUMERABLE | ATTR_CONFIGURABLE });
                            }
                            ast::Prop::Setter(st) => {
                                let key = self.lower_prop_key(&st.key, ctx)?;
                                let body = st.body.as_ref().map(|b| b.stmts.clone()).unwrap_or_default();
                                let params = vec![(*st.param).clone()];
                                let (fid, caps) = self.lift_arrow(&params, ArrowBody::BlockOwned(body), ctx, LiftOpts::new(FnKind::Method).named(method_name(&key, "set ")))?;
                                let func = Expr::Closure(fid, self.capture_exprs(&caps, ctx)?);
                                defs.push(PropDef::Accessor { key, getter: false, func, attrs: ATTR_ENUMERABLE | ATTR_CONFIGURABLE });
                            }
                            ast::Prop::Assign(_) => return Err("invalid object literal property `a = b`".into()),
                        },
                        ast::PropOrSpread::Spread(sp) => {
                            let e = self.lower_expr(&sp.expr, ctx)?;
                            defs.push(PropDef::Spread(e));
                        }
                    }
                }
                if defs.is_empty() {
                    Ok(Expr::Object(fields))
                } else {
                    Ok(Expr::DefineProps(Box::new(Expr::Object(fields)), defs))
                }
            }
            ast::Expr::Call(c) => self.lower_call(c, ctx),
            ast::Expr::Arrow(a) => {
                let body = match &*a.body {
                    ast::BlockStmtOrExpr::BlockStmt(b) => ArrowBody::Block(&b.stmts),
                    ast::BlockStmtOrExpr::Expr(e) => ArrowBody::Expr(e),
                };
                let hint = ctx.name_hint.take().unwrap_or_default();
                let (fid, captures) = self.lift_arrow(&a.params, body, ctx, LiftOpts::new(FnKind::Arrow).named(hint))?;
                let caps = self.capture_exprs(&captures, ctx)?;
                Ok(Expr::Closure(fid, caps))
            }
            ast::Expr::Fn(f) => {
                let params: Vec<ast::Pat> =
                    f.function.params.iter().map(|p| p.pat.clone()).collect();
                let body_stmts = match &f.function.body {
                    Some(b) => b.stmts.clone(),
                    None => return Err("function expression without a body".into()),
                };
                // A named function expression's name is in scope only inside its
                // own body (for self-reference). If the body doesn't actually use
                // it as a free variable, the name is cosmetic and we lift it as
                // anonymous; if it does, that is self-recursion (out of scope).
                if let Some(id) = &f.ident {
                    let name = id.sym.to_string();
                    if free_vars(&params, &body_stmts).contains(&name) {
                        return Err(format!(
                            "self-referential named function expression `{name}` is not \
                             supported (recursion); use a top-level declaration"
                        ));
                    }
                }
                let (fid, captures) =
                    {
                        let hint = ctx.name_hint.take().unwrap_or_default();
                        let name = f.ident.as_ref().map(|i| i.sym.to_string()).unwrap_or(hint);
                        self.lift_arrow(&params, ArrowBody::BlockOwned(body_stmts), ctx, LiftOpts::new(FnKind::Normal).named(name))?
                    };
                let caps = self.capture_exprs(&captures, ctx)?;
                Ok(Expr::Closure(fid, caps))
            }
            ast::Expr::Cond(c) => {
                // `test ? cons : alt` passes through; operands are specialized.
                let test = self.lower_expr(&c.test, ctx)?;
                let cons = self.lower_expr(&c.cons, ctx)?;
                let alt = self.lower_expr(&c.alt, ctx)?;
                Ok(Expr::Opaque("?:".to_string(), vec![test, cons, alt]))
            }
            ast::Expr::Tpl(_) => Err("template literals are not supported".into()),
            ast::Expr::New(n) => {
                let callee = self.lower_expr(&n.callee, ctx)?;
                let mut args = Vec::new();
                if let Some(arg_list) = &n.args {
                    for a in arg_list {
                        if a.spread.is_some() {
                            return Err("`new` with spread arguments is not supported".into());
                        }
                        args.push(self.lower_expr(&a.expr, ctx)?);
                    }
                }
                Ok(Expr::New(Box::new(callee), args))
            }
            // Inside an arrow (or a function containing one), `this` is the
            // captured local of the enclosing non-arrow function.
            ast::Expr::This(_) => Ok(self.lower_this(ctx)),
            ast::Expr::Class(c) => {
                let name = c.ident.as_ref().map(|i| i.sym.to_string());
                self.lower_class(&c.class, name.as_deref(), ctx)
            }
            // `super.x` / `super[x]`: a read from the home object's prototype
            // (with `this` as the receiver for an accessor).
            ast::Expr::SuperProp(sp) => {
                let home = ctx.resolve("%home").ok_or("`super` property outside a method")?;
                let base = Expr::ProtoOf(Box::new(Expr::Var(home)));
                Ok(match &sp.prop {
                    ast::SuperProp::Ident(id) => Expr::Get(Box::new(base), id.sym.to_string()),
                    ast::SuperProp::Computed(c) => {
                        let k = self.lower_expr(&c.expr, ctx)?;
                        Expr::Index(Box::new(base), Box::new(k))
                    }
                })
            }
            ast::Expr::MetaProp(m) if matches!(m.kind, ast::MetaPropKind::NewTarget) => Ok(Expr::NewTarget),
            ast::Expr::Update(u) => {
                // `place++` / `++place` used for its value.
                let op = match u.op {
                    ast::UpdateOp::PlusPlus => Bop::Add,
                    ast::UpdateOp::MinusMinus => Bop::Sub,
                };
                let place = match &*u.arg {
                    ast::Expr::Ident(id) => {
                        let name = id.sym.as_str();
                        let b = ctx
                            .resolve_binding(name)
                            .ok_or_else(|| format!("update of unbound variable `{name}`"))?;
                        if b.boxed {
                            Expr::Get(Box::new(Expr::Var(b.slot)), "value".to_string())
                        } else {
                            Expr::Var(b.slot)
                        }
                    }
                    ast::Expr::Member(m) => {
                        let obj = self.lower_expr(&m.obj, ctx)?;
                        match &m.prop {
                            ast::MemberProp::Ident(id) => {
                                Expr::Get(Box::new(obj), id.sym.to_string())
                            }
                            ast::MemberProp::Computed(c) => {
                                let idx = self.lower_expr(&c.expr, ctx)?;
                                Expr::Index(Box::new(obj), Box::new(idx))
                            }
                            ast::MemberProp::PrivateName(_) => {
                                return Err("private fields are not supported".into())
                            }
                        }
                    }
                    _ => return Err("`++`/`--` on an unsupported target".into()),
                };
                Ok(Expr::Update { place: Box::new(place), op, prefix: u.prefix })
            }
            ast::Expr::Assign(_) => Err("assignment as an expression is not supported (use a statement)".into()),
            other => Err(format!("unsupported expression: {:?}", other)),
        }
    }

    fn lower_ident(&self, name: &str, ctx: &mut FnCtx) -> R<Expr> {
        if let Some(b) = ctx.resolve_binding(name) {
            // A boxed variable lives in a `{value}` cell; read through it.
            Ok(if b.boxed {
                Expr::Get(Box::new(Expr::Var(b.slot)), "value".to_string())
            } else {
                Expr::Var(b.slot)
            })
        } else if let Some(&fid) = self.name_to_fid.get(name) {
            Ok(Expr::Func(fid))
        } else if name == "undefined" {
            Ok(Expr::Undefined)
        } else if name == "arguments" {
            // `arguments` reads from a per-function slot the engine fills with
            // the actual call args (see `FuncDef::arguments_slot`). Reserved
            // lazily so only functions that use it pay for it.
            Ok(Expr::Var(ctx.arguments_slot_or_reserve()))
        } else if ctx.outer_names.contains(name) {
            Err(format!(
                "identifier `{name}` is captured from an enclosing scope; closures \
                 capturing outer variables are not supported in this subset"
            ))
        } else {
            // Not a local, a known function, or a capture: treat it as a runtime
            // global (e.g. `Math`, `parseInt`) and let it pass through.
            Ok(Expr::Global(name.to_string()))
        }
    }

    fn lower_call(&mut self, c: &ast::CallExpr, ctx: &mut FnCtx) -> R<Expr> {
        // The callee is lowered like any expression: a known function name
        // becomes `Func`/`Var` (a modeled, inlinable call); a member access
        // (`recv.method`) becomes a `Get`, and an unknown name a `Global`, both
        // of which evaluate to a dynamic callee and pass the call through.
        // (`arr.push(x)` in statement position is special-cased earlier.)
        let mut args = Vec::with_capacity(c.args.len());
        for a in &c.args {
            if a.spread.is_some() {
                return Err("call spread is not supported".into());
            }
            args.push(self.lower_expr(&a.expr, ctx)?);
        }
        let callee = match &c.callee {
            ast::Callee::Super(_) => {
                let stmts = self.lower_super_call(ctx, SuperArgs::List(args))?;
                return Ok(Expr::Seq(stmts, Box::new(self.lower_this(ctx))));
            }
            // `super.m(args)` calls the inherited method with this `this`.
            ast::Callee::Expr(e) if matches!(unparen(e), ast::Expr::SuperProp(_)) => {
                let method = self.lower_expr(e, ctx)?;
                let mut call_args = vec![self.lower_this(ctx)];
                call_args.extend(args);
                return Ok(Expr::Call(Box::new(Expr::Get(Box::new(method), "call".to_string())), call_args));
            }
            ast::Callee::Expr(e) => self.lower_expr(e, ctx)?,
            _ => return Err("`import(...)` is not supported".into()),
        };
        // Only a member-expression callee passes a receiver.
        let is_member = matches!(&c.callee, ast::Callee::Expr(e) if matches!(unparen(e), ast::Expr::Member(_)));
        if !is_member && matches!(callee, Expr::Get(..) | Expr::Index(..)) {
            return Ok(Expr::CallPlain(Box::new(callee), args));
        }
        Ok(Expr::Call(Box::new(callee), args))
    }

    /// Recognize `arr.push(x)`; returns `(arr_expr, args)` if it matches.
    fn as_push_call(&mut self, c: &ast::CallExpr, ctx: &mut FnCtx) -> R<Option<(Expr, Vec<Expr>)>> {
        if let ast::Callee::Expr(e) = &c.callee {
            if let ast::Expr::Member(m) = &**e {
                if let ast::MemberProp::Ident(id) = &m.prop {
                    if id.sym.as_str() == "push" {
                        let arr = self.lower_expr(&m.obj, ctx)?;
                        let mut args = Vec::new();
                        for a in &c.args {
                            if a.spread.is_some() {
                                return Err("call spread is not supported".into());
                            }
                            args.push(self.lower_expr(&a.expr, ctx)?);
                        }
                        return Ok(Some((arr, args)));
                    }
                }
            }
        }
        Ok(None)
    }
}

enum ArrowBody<'a> {
    Block(&'a [ast::Stmt]),
    BlockOwned(Vec<ast::Stmt>),
    Expr(&'a ast::Expr),
    /// A class's instance field initializers (key, value).
    Fields(Vec<(&'a ast::PropName, Option<&'a ast::Expr>)>),
}

/// Expression statements of field initializer values (for name analysis).
fn field_value_stmts(fs: &[(&ast::PropName, Option<&ast::Expr>)]) -> Vec<ast::Stmt> {
    let mut out = Vec::new();
    for (k, v) in fs {
        if let ast::PropName::Computed(c) = k {
            out.push(ast::Stmt::Expr(ast::ExprStmt { span: Default::default(), expr: c.expr.clone() }));
        }
        if let Some(v) = v {
            out.push(ast::Stmt::Expr(ast::ExprStmt { span: Default::default(), expr: Box::new((*v).clone()) }));
        }
    }
    out
}

/// The `name` of a method, getter (`prefix` "get ") or setter ("set ") with
/// this key (empty for a computed key: its name is decided at runtime).
fn method_name(key: &PropKey, prefix: &str) -> String {
    match key {
        PropKey::Static(k) => format!("{prefix}{k}"),
        PropKey::Computed(_) => String::new(),
    }
}

/// Arguments of a `super(...)` call.
enum SuperArgs {
    List(Vec<Expr>),
    Spread(Expr),
}

const DEFAULT_ATTRS: u8 = ATTR_ENUMERABLE | ATTR_WRITABLE | ATTR_CONFIGURABLE;
const WRITABLE_ATTRS: u8 = ATTR_WRITABLE;
const CONFIGURABLE_ATTR: u8 = ATTR_CONFIGURABLE;

/// Free variables of a function: identifiers it reads that are bound neither by
/// its parameters nor by any declaration inside it. (Used to compute closure
/// captures. Over-approximating `bound` only over-captures, which is harmless;
/// the result is later intersected with the names actually visible outside.)
/// How a compound assignment combines the current value with the rhs.
enum Combine {
    /// A modeled, constant-foldable binary op (`+`, `-`, `*`).
    Bin(Bop),
    /// An unmodeled-but-pure op passed through verbatim (`/`, `%`, bitwise, ...).
    Opaque(&'static str),
}

/// Build the value for `target <op>= rhs`. `cur` lazily constructs the read of
/// the target (only needed for a compound op, not a plain `=`).
/// `e` without enclosing parentheses.
fn unparen(e: &ast::Expr) -> &ast::Expr {
    match e {
        ast::Expr::Paren(p) => unparen(&p.expr),
        e => e,
    }
}

/// Is `e` (through parentheses) a `?:` expression?
fn is_cond(e: &ast::Expr) -> bool {
    match e {
        ast::Expr::Paren(p) => is_cond(&p.expr),
        ast::Expr::Cond(_) => true,
        _ => false,
    }
}

fn combine_assign(op: &Option<Combine>, rhs: Expr, cur: impl FnOnce() -> Expr) -> Expr {
    match op {
        None => rhs,
        Some(Combine::Bin(op)) => Expr::Bin(*op, Box::new(cur()), Box::new(rhs)),
        Some(Combine::Opaque(tok)) => Expr::Opaque(tok.to_string(), vec![cur(), rhs]),
    }
}

fn free_vars(params: &[ast::Pat], body: &[ast::Stmt]) -> Vec<String> {
    let mut used = HashSet::new();
    let mut bound = HashSet::new();
    for p in params {
        bound_in_pat(p, &mut bound);
    }
    for s in body {
        used_in_stmt(s, &mut used);
        bound_in_stmt(s, &mut bound);
    }
    let mut free: Vec<String> = used.into_iter().filter(|n| !bound.contains(n)).collect();
    free.sort();
    free
}

fn bound_in_pat(p: &ast::Pat, out: &mut HashSet<String>) {
    if let ast::Pat::Ident(bi) = p {
        out.insert(bi.id.sym.to_string());
    }
}

fn bound_in_stmt(s: &ast::Stmt, out: &mut HashSet<String>) {
    match s {
        ast::Stmt::Decl(ast::Decl::Var(v)) => {
            for d in &v.decls {
                bound_in_pat(&d.name, out);
            }
        }
        ast::Stmt::Decl(ast::Decl::Fn(f)) => {
            out.insert(f.ident.sym.to_string());
            if let Some(b) = &f.function.body {
                for p in &f.function.params {
                    bound_in_pat(&p.pat, out);
                }
                b.stmts.iter().for_each(|s| bound_in_stmt(s, out));
            }
        }
        ast::Stmt::Block(b) => b.stmts.iter().for_each(|s| bound_in_stmt(s, out)),
        ast::Stmt::If(i) => {
            bound_in_stmt(&i.cons, out);
            if let Some(a) = &i.alt {
                bound_in_stmt(a, out);
            }
        }
        ast::Stmt::For(f) => {
            if let Some(ast::VarDeclOrExpr::VarDecl(v)) = &f.init {
                for d in &v.decls {
                    bound_in_pat(&d.name, out);
                }
            }
            bound_in_stmt(&f.body, out);
        }
        ast::Stmt::ForIn(f) => bound_in_stmt(&f.body, out),
        ast::Stmt::ForOf(f) => bound_in_stmt(&f.body, out),
        ast::Stmt::While(w) => bound_in_stmt(&w.body, out),
        ast::Stmt::DoWhile(d) => bound_in_stmt(&d.body, out),
        ast::Stmt::Switch(sw) => {
            for c in &sw.cases {
                c.cons.iter().for_each(|s| bound_in_stmt(s, out));
            }
        }
        ast::Stmt::Try(t) => {
            t.block.stmts.iter().for_each(|s| bound_in_stmt(s, out));
            if let Some(h) = &t.handler {
                if let Some(p) = &h.param {
                    bound_in_pat(p, out);
                }
                h.body.stmts.iter().for_each(|s| bound_in_stmt(s, out));
            }
            if let Some(f) = &t.finalizer {
                f.stmts.iter().for_each(|s| bound_in_stmt(s, out));
            }
        }
        ast::Stmt::Labeled(l) => bound_in_stmt(&l.body, out),
        ast::Stmt::Expr(e) => bound_in_expr(&e.expr, out),
        ast::Stmt::Return(r) => {
            if let Some(e) = &r.arg {
                bound_in_expr(e, out);
            }
        }
        _ => {}
    }
}

/// Bindings introduced by function/arrow *expressions* (their params + inner
/// declarations) — these are bound from the perspective of the enclosing scope.
fn bound_in_expr(e: &ast::Expr, out: &mut HashSet<String>) {
    match e {
        ast::Expr::Fn(f) => {
            if let Some(b) = &f.function.body {
                for p in &f.function.params {
                    bound_in_pat(&p.pat, out);
                }
                b.stmts.iter().for_each(|s| bound_in_stmt(s, out));
            }
        }
        ast::Expr::Arrow(a) => {
            for p in &a.params {
                bound_in_pat(p, out);
            }
            match &*a.body {
                ast::BlockStmtOrExpr::BlockStmt(b) => {
                    b.stmts.iter().for_each(|s| bound_in_stmt(s, out))
                }
                ast::BlockStmtOrExpr::Expr(e) => bound_in_expr(e, out),
            }
        }
        ast::Expr::Paren(p) => bound_in_expr(&p.expr, out),
        ast::Expr::Call(c) => {
            if let ast::Callee::Expr(e) = &c.callee {
                bound_in_expr(e, out);
            }
            for a in &c.args {
                bound_in_expr(&a.expr, out);
            }
        }
        ast::Expr::Bin(b) => {
            bound_in_expr(&b.left, out);
            bound_in_expr(&b.right, out);
        }
        ast::Expr::Assign(a) => bound_in_expr(&a.right, out),
        _ => {}
    }
}

fn used_in_stmt(s: &ast::Stmt, out: &mut HashSet<String>) {
    match s {
        ast::Stmt::Expr(e) => used_in_expr(&e.expr, out),
        ast::Stmt::Decl(ast::Decl::Var(v)) => {
            for d in &v.decls {
                if let Some(e) = &d.init {
                    used_in_expr(e, out);
                }
            }
        }
        ast::Stmt::Decl(ast::Decl::Fn(f)) => {
            if let Some(b) = &f.function.body {
                b.stmts.iter().for_each(|s| used_in_stmt(s, out));
            }
        }
        ast::Stmt::Return(r) => {
            if let Some(e) = &r.arg {
                used_in_expr(e, out);
            }
        }
        ast::Stmt::Block(b) => b.stmts.iter().for_each(|s| used_in_stmt(s, out)),
        ast::Stmt::If(i) => {
            used_in_expr(&i.test, out);
            used_in_stmt(&i.cons, out);
            if let Some(a) = &i.alt {
                used_in_stmt(a, out);
            }
        }
        ast::Stmt::For(f) => {
            match &f.init {
                Some(ast::VarDeclOrExpr::VarDecl(v)) => {
                    for d in &v.decls {
                        if let Some(e) = &d.init {
                            used_in_expr(e, out);
                        }
                    }
                }
                Some(ast::VarDeclOrExpr::Expr(e)) => used_in_expr(e, out),
                None => {}
            }
            if let Some(t) = &f.test {
                used_in_expr(t, out);
            }
            if let Some(u) = &f.update {
                used_in_expr(u, out);
            }
            used_in_stmt(&f.body, out);
        }
        ast::Stmt::ForIn(f) => {
            used_in_expr(&f.right, out);
            used_in_stmt(&f.body, out);
        }
        ast::Stmt::ForOf(f) => {
            used_in_expr(&f.right, out);
            used_in_stmt(&f.body, out);
        }
        ast::Stmt::While(w) => {
            used_in_expr(&w.test, out);
            used_in_stmt(&w.body, out);
        }
        ast::Stmt::DoWhile(d) => {
            used_in_expr(&d.test, out);
            used_in_stmt(&d.body, out);
        }
        ast::Stmt::Switch(sw) => {
            used_in_expr(&sw.discriminant, out);
            for c in &sw.cases {
                if let Some(t) = &c.test {
                    used_in_expr(t, out);
                }
                c.cons.iter().for_each(|s| used_in_stmt(s, out));
            }
        }
        ast::Stmt::Throw(t) => used_in_expr(&t.arg, out),
        ast::Stmt::Try(t) => {
            t.block.stmts.iter().for_each(|s| used_in_stmt(s, out));
            if let Some(h) = &t.handler {
                h.body.stmts.iter().for_each(|s| used_in_stmt(s, out));
            }
            if let Some(f) = &t.finalizer {
                f.stmts.iter().for_each(|s| used_in_stmt(s, out));
            }
        }
        ast::Stmt::Labeled(l) => used_in_stmt(&l.body, out),
        _ => {}
    }
}

fn used_in_expr(e: &ast::Expr, out: &mut HashSet<String>) {
    match e {
        ast::Expr::Ident(i) => {
            out.insert(i.sym.to_string());
        }
        ast::Expr::Bin(b) => {
            used_in_expr(&b.left, out);
            used_in_expr(&b.right, out);
        }
        ast::Expr::Unary(u) => used_in_expr(&u.arg, out),
        ast::Expr::Update(u) => used_in_expr(&u.arg, out),
        ast::Expr::Cond(c) => {
            used_in_expr(&c.test, out);
            used_in_expr(&c.cons, out);
            used_in_expr(&c.alt, out);
        }
        ast::Expr::Member(m) => {
            used_in_expr(&m.obj, out);
            if let ast::MemberProp::Computed(c) = &m.prop {
                used_in_expr(&c.expr, out);
            }
        }
        ast::Expr::Call(c) => {
            if let ast::Callee::Expr(e) = &c.callee {
                used_in_expr(e, out);
            }
            for a in &c.args {
                used_in_expr(&a.expr, out);
            }
        }
        ast::Expr::New(n) => {
            used_in_expr(&n.callee, out);
            if let Some(args) = &n.args {
                for a in args {
                    used_in_expr(&a.expr, out);
                }
            }
        }
        ast::Expr::Array(a) => {
            for el in a.elems.iter().flatten() {
                used_in_expr(&el.expr, out);
            }
        }
        ast::Expr::Object(o) => {
            for p in &o.props {
                if let ast::PropOrSpread::Prop(prop) = p {
                    match &**prop {
                        ast::Prop::KeyValue(kv) => used_in_expr(&kv.value, out),
                        ast::Prop::Shorthand(id) => {
                            out.insert(id.sym.to_string());
                        }
                        _ => {}
                    }
                }
            }
        }
        ast::Expr::Paren(p) => used_in_expr(&p.expr, out),
        ast::Expr::Assign(a) => {
            // a simple-ident assignment target is also a use of that binding
            if let ast::AssignTarget::Simple(ast::SimpleAssignTarget::Ident(bi)) = &a.left {
                out.insert(bi.id.sym.to_string());
            }
            if let ast::AssignTarget::Simple(ast::SimpleAssignTarget::Member(m)) = &a.left {
                used_in_expr(&m.obj, out);
                if let ast::MemberProp::Computed(c) = &m.prop {
                    used_in_expr(&c.expr, out);
                }
            }
            used_in_expr(&a.right, out);
        }
        // A nested function/arrow's free uses are uses in the enclosing scope too.
        ast::Expr::Arrow(a) => match &*a.body {
            ast::BlockStmtOrExpr::BlockStmt(b) => {
                b.stmts.iter().for_each(|s| used_in_stmt(s, out))
            }
            ast::BlockStmtOrExpr::Expr(e) => used_in_expr(e, out),
        },
        ast::Expr::Fn(f) => {
            if let Some(b) = &f.function.body {
                b.stmts.iter().for_each(|s| used_in_stmt(s, out));
            }
        }
        _ => {}
    }
}

/// Variables of a function that must be BOXED for capture-by-reference: a `var`
/// that is both used inside a nested function (captured) AND assigned somewhere
/// (mutated). Boxing makes them shared `{value: ...}` cells so a closure's
/// mutation is visible to everyone. (Only `var`s are boxed; a captured+mutated
/// `let`/`const` is rejected at lowering.)
fn boxed_locals(info: &scope::FnInfo, params: &[&str], fn_decls: &[String]) -> HashSet<String> {
    let mut boxed = HashSet::new();
    let candidates = info.vars.iter().chain(info.top_lexical.iter()).map(String::as_str).chain(params.iter().copied());
    for n in candidates {
        if !info.captured(n) {
            continue;
        }
        // Captured and reassigned: a shared cell, so every closure sees the
        // writes. Captured by a hoisted function declaration (its closure is
        // created at entry) but initialized later: a cell, so it sees the
        // initialization. (Parameters are initialized at entry.)
        if info.assigned.contains(n) || (info.hoisted_free.contains(n) && !params.contains(&n)) {
            boxed.insert(n.to_string());
        }
    }
    // A nested function declaration referenced by another nested function
    // (e.g. mutual recursion) is assigned after the capturing closures are
    // created, so by-value capture would snapshot `undefined`.
    for name in fn_decls {
        if info.captured(name) {
            boxed.insert(name.clone());
        }
    }
    boxed
}

/// Names of `function` declarations that are direct children of `stmts` (the top
/// level of a function body). Block-nested function declarations are not hoisted
/// here and are rejected at lowering.
fn fn_decl_names(stmts: &[ast::Stmt]) -> Vec<String> {
    stmts
        .iter()
        .filter_map(|s| match s {
            ast::Stmt::Decl(ast::Decl::Fn(f)) => Some(f.ident.sym.to_string()),
            _ => None,
        })
        .collect()
}





/// Pre-declare every `var` in a function body so it is visible throughout
/// (JS `var` hoisting: usable, as `undefined`, before its declaration line).
/// Recurses into nested statement bodies but NOT into nested functions, which
/// have their own `var` scope.
fn hoist_vars(stmts: &[ast::Stmt], ctx: &mut FnCtx) {
    let mut names = Vec::new();
    for s in stmts {
        collect_vars(s, &mut names);
    }
    for name in names {
        ctx.declare_var(&name);
    }
}

fn collect_decl_idents(v: &ast::VarDecl, out: &mut Vec<String>) {
    if !matches!(v.kind, ast::VarDeclKind::Var) {
        return; // let/const are block-scoped, not hoisted
    }
    for d in &v.decls {
        if let ast::Pat::Ident(bi) = &d.name {
            out.push(bi.id.sym.to_string());
        }
    }
}

fn collect_vars(s: &ast::Stmt, out: &mut Vec<String>) {
    match s {
        ast::Stmt::Decl(ast::Decl::Var(v)) => collect_decl_idents(v, out),
        ast::Stmt::Block(b) => b.stmts.iter().for_each(|s| collect_vars(s, out)),
        ast::Stmt::If(i) => {
            collect_vars(&i.cons, out);
            if let Some(a) = &i.alt {
                collect_vars(a, out);
            }
        }
        ast::Stmt::For(f) => {
            if let Some(ast::VarDeclOrExpr::VarDecl(v)) = &f.init {
                collect_decl_idents(v, out);
            }
            collect_vars(&f.body, out);
        }
        ast::Stmt::ForIn(f) => collect_vars(&f.body, out),
        ast::Stmt::ForOf(f) => collect_vars(&f.body, out),
        ast::Stmt::While(w) => collect_vars(&w.body, out),
        ast::Stmt::DoWhile(d) => collect_vars(&d.body, out),
        ast::Stmt::Switch(sw) => {
            for c in &sw.cases {
                c.cons.iter().for_each(|s| collect_vars(s, out));
            }
        }
        ast::Stmt::Try(t) => {
            t.block.stmts.iter().for_each(|s| collect_vars(s, out));
            if let Some(h) = &t.handler {
                h.body.stmts.iter().for_each(|s| collect_vars(s, out));
            }
            if let Some(f) = &t.finalizer {
                f.stmts.iter().for_each(|s| collect_vars(s, out));
            }
        }
        ast::Stmt::Labeled(l) => collect_vars(&l.body, out),
        // expressions and nested functions don't contribute function-scoped vars
        _ => {}
    }
}

fn lower_lit(lit: &ast::Lit) -> R<Expr> {
    match lit {
        ast::Lit::Num(n) => {
            Ok(Expr::Num(JsNum(n.value)))
        }
        ast::Lit::Str(s) => Ok(Expr::Str(s.value.to_string_lossy().into_owned())),
        ast::Lit::Bool(b) => Ok(Expr::Bool(b.value)),
        ast::Lit::Null(_) => Ok(Expr::Null),
        ast::Lit::BigInt(_) => Err("BigInt literals are not supported".into()),
        ast::Lit::Regex(_) => Err("regex literals are not supported".into()),
        ast::Lit::JSXText(_) => Err("JSX is not supported".into()),
    }
}

fn prop_name(p: &ast::PropName) -> R<String> {
    match p {
        ast::PropName::Ident(id) => Ok(id.sym.to_string()),
        ast::PropName::Str(s) => Ok(s.value.to_string_lossy().into_owned()),
        ast::PropName::Num(n) => Ok((n.value as i64).to_string()),
        _ => Err("computed / BigInt object keys are not supported".into()),
    }
}

fn pat_ident(p: &ast::Pat) -> R<&str> {
    match p {
        ast::Pat::Ident(bi) => Ok(bi.id.sym.as_str()),
        _ => Err("only simple identifier bindings are supported (no destructuring)".into()),
    }
}
