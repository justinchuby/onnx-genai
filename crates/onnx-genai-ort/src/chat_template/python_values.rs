//! Python/Jinja value lookup and sized character iteration. The canonical AST
//! selects read expressions; raw text/comments and assignment targets are kept.
use minijinja::{
    Environment, Error, Value,
    machinery::{
        Span,
        ast::{self, Expr, Stmt},
    },
    value::ValueKind,
};
use std::borrow::Cow;

const ITEM: &str = "__nxrt_python_item";
const ATTR: &str = "__nxrt_python_attr";
const ITER: &str = "__nxrt_python_iter";

pub(super) fn install(env: &mut Environment<'_>) {
    // Filters are environment bindings, not context globals: same-named kwargs
    // or template variables cannot replace this compatibility boundary.
    env.add_filter(ITEM, get_item);
    env.add_filter(ATTR, get_attr);
    env.add_filter(ITER, iterable);
    env.add_test("callable", minijinja::tests::is_callable);
}
fn bound_method(value: &Value, method: &str) -> Option<Value> {
    // This is the primitive method surface implemented by our existing
    // python_method/contrib 3.1 dispatch, not attribute-name probing or a call
    // with invented arguments. Merely retrieving a method has no side effects.
    let supported = match value.kind() {
        ValueKind::Map => matches!(method, "get" | "items" | "keys" | "values"),
        ValueKind::Seq => method == "count",
        ValueKind::String => matches!(
            method,
            "upper"
                | "lower"
                | "islower"
                | "isupper"
                | "isspace"
                | "isdigit"
                | "isnumeric"
                | "isalnum"
                | "isalpha"
                | "isascii"
                | "strip"
                | "lstrip"
                | "rstrip"
                | "replace"
                | "title"
                | "split"
                | "splitlines"
                | "capitalize"
                | "count"
                | "find"
                | "format"
                | "rfind"
                | "startswith"
                | "endswith"
                | "join"
        ),
        _ => false,
    };
    if !supported {
        return None;
    }
    Some(Value::from_object(BoundPythonMethod {
        receiver: value.clone(),
        name: method.to_owned(),
    }))
}
#[derive(Debug)]
struct BoundPythonMethod {
    receiver: Value,
    name: String,
}
impl minijinja::value::Object for BoundPythonMethod {
    fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
        minijinja::value::ObjectRepr::Plain
    }
    fn is_callable(self: &std::sync::Arc<Self>) -> bool {
        true
    }
    fn call(
        self: &std::sync::Arc<Self>,
        state: &mut minijinja::State<'_, '_>,
        args: &[Value],
    ) -> Result<Value, Error> {
        super::python_method(state, &self.receiver, &self.name, args)
    }
}

fn get_item(state: &minijinja::State<'_, '_>, value: Value, key: Value) -> Result<Value, Error> {
    // Dynamic iterable indexing can walk a large prefix. Keep a single coarse
    // native-library fuel guard before the scan, rather than bypassing the VM's
    // original GetItem protection when this read is lowered to a filter.
    if let Some(object) = value
        .as_object()
        .filter(|object| object.repr() == minijinja::value::ObjectRepr::Iterable)
        && let Some(index) = key.as_i64()
    {
        let count = usize::try_from(index.unsigned_abs()).unwrap_or(usize::MAX);
        let count = object.enumerator_len().map_or(count, |len| count.min(len));
        state.consume_fuel(u64::try_from(count).unwrap_or(u64::MAX))?;
    }
    if value.kind() == ValueKind::Map
        && let Some(item) = value.as_object().and_then(|object| object.get_value(&key))
    {
        return Ok(item);
    }
    let item = value.get_item(&key)?;
    if !item.is_undefined() {
        return Ok(item);
    }
    Ok(key
        .as_str()
        .and_then(|name| bound_method(&value, name))
        .unwrap_or(item))
}
fn get_attr(value: Value, name: &str) -> Result<Value, Error> {
    if let Some(method) = bound_method(&value, name) {
        return Ok(method);
    }
    value.get_attr(name)
}
struct SizedCharacters<'a> {
    chars: std::str::Chars<'a>,
    remaining: usize,
}
impl Iterator for SizedCharacters<'_> {
    type Item = Value;
    fn next(&mut self) -> Option<Value> {
        let character = self.chars.next()?;
        self.remaining -= 1;
        Some(Value::from(character))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
fn iterable(value: Value) -> Value {
    if value.as_str().is_none() {
        return value;
    }
    // Keep the original immutable source alive and enumerate Unicode lazily.
    // Exact remaining size supplies loop metadata without a per-character Vec.
    Value::make_object_iterable(value, |source| {
        let text = source.as_str().expect("string selected above");
        Box::new(SizedCharacters {
            chars: text.chars(),
            remaining: text.chars().count(),
        })
    })
}

// Chained-postfix spans in MiniJinja may begin at the previous operator instead
// of at the receiver. Include real child ranges before replacing a read.
fn expression_span(expr: &Expr<'_>) -> Span {
    let mut span = expr.span();
    let mut include = |child: &Expr<'_>| {
        let child = expression_span(child);
        span.start_offset = span.start_offset.min(child.start_offset);
        span.end_offset = span.end_offset.max(child.end_offset);
    };
    match expr {
        Expr::Var(_) | Expr::Const(_) => {}
        Expr::Slice(value) => {
            include(&value.expr);
            for child in [&value.start, &value.stop, &value.step]
                .into_iter()
                .flatten()
            {
                include(child);
            }
        }
        Expr::UnaryOp(value) => include(&value.expr),
        Expr::BinOp(value) => {
            include(&value.left);
            include(&value.right);
        }
        Expr::Compare(value) => {
            include(&value.expr);
            for op in &value.ops {
                include(&op.expr);
            }
        }
        Expr::IfExpr(value) => {
            include(&value.test_expr);
            include(&value.true_expr);
            if let Some(child) = &value.false_expr {
                include(child);
            }
        }
        Expr::Filter(value) => {
            if let Some(child) = &value.expr {
                include(child);
            }
            for arg in &value.args {
                include(argument(arg));
            }
        }
        Expr::Test(value) => {
            include(&value.expr);
            for arg in &value.args {
                include(argument(arg));
            }
        }
        Expr::GetItem(value) => {
            include(&value.expr);
            include(&value.subscript_expr);
        }
        Expr::GetAttr(value) => include(&value.expr),
        Expr::Call(value) => {
            include(&value.expr);
            for arg in &value.args {
                include(argument(arg));
            }
        }
        Expr::List(value) => {
            for child in &value.items {
                include(child);
            }
        }
        Expr::Tuple(value) => {
            for child in &value.items {
                include(child);
            }
        }
        Expr::Map(value) => {
            for child in value.keys.iter().chain(&value.values) {
                include(child);
            }
        }
    }
    span
}
fn argument<'a, 'source>(arg: &'a ast::CallArg<'source>) -> &'a Expr<'source> {
    let (ast::CallArg::Pos(expr)
    | ast::CallArg::Kwarg(_, expr)
    | ast::CallArg::PosSplat(expr)
    | ast::CallArg::KwargSplat(expr)) = arg;
    expr
}

struct Edit {
    start: usize,
    end: usize,
    text: String,
}
struct Rewriter<'a> {
    source: &'a str,
    error: std::cell::RefCell<Option<Error>>,
}
impl Rewriter<'_> {
    fn slice(&self, span: Span) -> &str {
        self.source
            .get(span.start_offset as usize..span.end_offset as usize)
            .unwrap_or_else(|| {
                self.fail_span();
                ""
            })
    }
    fn fail_span(&self) {
        self.error.borrow_mut().get_or_insert_with(|| Error::new(minijinja::ErrorKind::InvalidOperation,
            "canonical chat-template AST has overlapping or invalid source ranges; simplify the expression or report the template and parser version"));
    }
    fn apply(&self, span: Span, mut edits: Vec<Edit>) -> String {
        edits.sort_by_key(|edit| edit.start);
        let mut output = String::new();
        let mut copied = span.start_offset as usize;
        for edit in edits {
            // Edits come from disjoint AST children, never raw-text searching.
            if edit.start < copied || edit.end > span.end_offset as usize {
                self.fail_span();
                return String::new();
            }
            let Some(prefix) = self.source.get(copied..edit.start) else {
                self.fail_span();
                return String::new();
            };
            output.push_str(prefix);
            output.push_str(&edit.text);
            copied = edit.end;
        }
        let Some(suffix) = self.source.get(copied..span.end_offset as usize) else {
            self.fail_span();
            return String::new();
        };
        output.push_str(suffix);
        output
    }
    fn edit(&self, expr: &Expr<'_>) -> Edit {
        let span = expression_span(expr);
        Edit {
            start: span.start_offset as usize,
            end: span.end_offset as usize,
            text: self.expression(expr),
        }
    }
    fn arguments(&self, args: &[ast::CallArg<'_>], edits: &mut Vec<Edit>) {
        for arg in args {
            let (ast::CallArg::Pos(expr)
            | ast::CallArg::Kwarg(_, expr)
            | ast::CallArg::PosSplat(expr)
            | ast::CallArg::KwargSplat(expr)) = arg;
            edits.push(self.edit(expr));
        }
    }
    fn call(&self, call: &ast::Call<'_>, edits: &mut Vec<Edit>) {
        if let Expr::GetAttr(attr) = &call.expr {
            // Keep native method-call lowering (including self.block(), loop()
            // and custom Object methods). Retrieving a method VALUE is separate.
            edits.push(self.edit(&attr.expr));
        } else {
            edits.push(self.edit(&call.expr));
        }
        self.arguments(&call.args, edits);
    }
    fn expression(&self, expr: &Expr<'_>) -> String {
        match expr {
            Expr::GetItem(item) => format!(
                "(({})|{ITEM}(({})))",
                self.expression(&item.expr),
                self.expression(&item.subscript_expr)
            ),
            Expr::GetAttr(attr) => format!(
                "(({})|{ATTR}({:?}))",
                self.expression(&attr.expr),
                attr.name
            ),
            _ => {
                let mut edits = Vec::new();
                match expr {
                    Expr::Var(_) | Expr::Const(_) => {}
                    Expr::Slice(value) => {
                        edits.push(self.edit(&value.expr));
                        for expr in [&value.start, &value.stop, &value.step]
                            .into_iter()
                            .flatten()
                        {
                            edits.push(self.edit(expr));
                        }
                    }
                    Expr::UnaryOp(value) => edits.push(self.edit(&value.expr)),
                    Expr::BinOp(value) => {
                        edits.push(self.edit(&value.left));
                        edits.push(self.edit(&value.right));
                    }
                    Expr::Compare(value) => {
                        edits.push(self.edit(&value.expr));
                        for op in &value.ops {
                            edits.push(self.edit(&op.expr));
                        }
                    }
                    Expr::IfExpr(value) => {
                        edits.push(self.edit(&value.test_expr));
                        edits.push(self.edit(&value.true_expr));
                        if let Some(expr) = &value.false_expr {
                            edits.push(self.edit(expr));
                        }
                    }
                    Expr::Filter(value) => {
                        if let Some(expr) = &value.expr {
                            edits.push(self.edit(expr));
                        }
                        self.arguments(&value.args, &mut edits);
                    }
                    Expr::Test(value) => {
                        edits.push(self.edit(&value.expr));
                        self.arguments(&value.args, &mut edits);
                    }
                    Expr::Call(value) => self.call(value, &mut edits),
                    Expr::List(value) => {
                        for expr in &value.items {
                            edits.push(self.edit(expr));
                        }
                    }
                    Expr::Tuple(value) => {
                        for expr in &value.items {
                            edits.push(self.edit(expr));
                        }
                    }
                    Expr::Map(value) => {
                        for expr in value.keys.iter().chain(&value.values) {
                            edits.push(self.edit(expr));
                        }
                    }
                    Expr::GetItem(_) | Expr::GetAttr(_) => unreachable!("handled above"),
                }
                if edits.is_empty() {
                    self.slice(expression_span(expr)).to_owned()
                } else {
                    self.apply(expression_span(expr), edits)
                }
            }
        }
    }
    fn statements(&self, statements: &[Stmt<'_>], edits: &mut Vec<Edit>) {
        for stmt in statements {
            self.statement(stmt, edits);
        }
    }
    fn statement(&self, stmt: &Stmt<'_>, edits: &mut Vec<Edit>) {
        match stmt {
            Stmt::Template(value) => self.statements(&value.children, edits),
            Stmt::EmitExpr(value) => edits.push(self.edit(&value.expr)),
            Stmt::EmitRaw(_) => {}
            Stmt::ForLoop(value) => {
                let mut edit = self.edit(&value.iter);
                edit.text = format!("(({})|{ITER})", edit.text);
                edits.push(edit);
                if let Some(expr) = &value.filter_expr {
                    edits.push(self.edit(expr));
                }
                self.statements(&value.body, edits);
                self.statements(&value.else_body, edits);
            }
            Stmt::IfCond(value) => {
                edits.push(self.edit(&value.expr));
                self.statements(&value.true_body, edits);
                self.statements(&value.false_body, edits);
            }
            Stmt::WithBlock(value) => {
                for (_, expr) in &value.assignments {
                    edits.push(self.edit(expr));
                }
                self.statements(&value.body, edits);
            }
            Stmt::Set(value) => edits.push(self.edit(&value.expr)),
            Stmt::SetBlock(value) => {
                if let Some(expr) = &value.filter {
                    edits.push(self.edit(expr));
                }
                self.statements(&value.body, edits);
            }
            Stmt::AutoEscape(value) => {
                edits.push(self.edit(&value.enabled));
                self.statements(&value.body, edits);
            }
            Stmt::FilterBlock(value) => {
                edits.push(self.edit(&value.filter));
                self.statements(&value.body, edits);
            }
            Stmt::Block(value) => self.statements(&value.body, edits),
            Stmt::Import(value) => edits.push(self.edit(&value.expr)),
            Stmt::FromImport(value) => edits.push(self.edit(&value.expr)),
            Stmt::Extends(value) => edits.push(self.edit(&value.name)),
            Stmt::Include(value) => edits.push(self.edit(&value.name)),
            Stmt::Macro(value) => {
                for expr in &value.defaults {
                    edits.push(self.edit(expr));
                }
                self.statements(&value.body, edits);
            }
            Stmt::CallBlock(value) => {
                self.call(&value.call, edits);
                for expr in &value.macro_decl.defaults {
                    edits.push(self.edit(expr));
                }
                self.statements(&value.macro_decl.body, edits);
            }
            Stmt::Do(value) => self.call(&value.call, edits),
        }
    }
}

pub(super) fn normalize(
    source: &str,
    syntax: minijinja::syntax::SyntaxConfig,
) -> Result<Cow<'_, str>, Error> {
    let parsed = minijinja::machinery::parse(source, "chat", syntax)?;
    let rewriter = Rewriter {
        source,
        error: std::cell::RefCell::new(None),
    };
    let mut edits = Vec::new();
    rewriter.statement(&parsed, &mut edits);
    edits.retain(|edit| source.get(edit.start..edit.end) != Some(edit.text.as_str()));
    if let Some(error) = rewriter.error.borrow_mut().take() {
        return Err(error);
    }
    if edits.is_empty() {
        return Ok(Cow::Borrowed(source));
    }
    // Template contains no statement-spanning edit: whitespace/trim markers and
    // unparsed raw/comment text are copied byte-for-byte from the original.
    let span = Span {
        start_offset: 0,
        end_offset: u32::try_from(source.len()).map_err(|_| Error::new(minijinja::ErrorKind::InvalidOperation, "chat-template source exceeds the canonical parser's offset range; reduce template size"))?,
        ..Default::default()
    };
    let output = rewriter.apply(span, edits);
    if let Some(error) = rewriter.error.borrow_mut().take() {
        return Err(error);
    }
    Ok(Cow::Owned(output))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_method_call_is_not_executed_during_lookup_or_called_twice() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        #[derive(Debug)]
        struct Probe(Arc<AtomicUsize>);
        impl minijinja::value::Object for Probe {
            fn call_method(
                self: &Arc<Self>,
                _state: &mut minijinja::State<'_, '_>,
                name: &str,
                args: &[Value],
            ) -> Result<Value, Error> {
                if name != "tick" {
                    return Err(Error::from(minijinja::ErrorKind::UnknownMethod));
                }
                minijinja::value::from_args::<()>(args)?;
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(Value::from(7))
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let mut env = Environment::new();
        install(&mut env);
        let original = "{{ object.tick() }}|{{ object.tick is defined }}";
        let source = normalize(original, env.syntax().clone()).unwrap();
        env.add_template("test", &source).unwrap();
        let rendered = env
            .get_template("test")
            .unwrap()
            .render(minijinja::context!(object => Value::from_object(Probe(calls.clone()))))
            .unwrap();
        assert_eq!(rendered, "7|False");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }
}
