# Native IR pattern recognition

`onnx_runtime_ir::pattern` is a reusable **match-only** engine. It compiles typed
definitions or parses text once into immutable plans, and matches an unchanged
`Graph` through a prepared `MatchSession`. There is no rewriting, partition
selection, constant folding, kernel dispatch, or C++/Python dependency.

## Authoring convention

**Use text for fixed declarative graph patterns; use the typed Rust builder for
generated or programmatically composed patterns.** Keep the graph topology
visible: one named SSA assignment per meaningful step, explicit domains, and
alternatives in the intended search order. Do not translate a fixed readable
graph into a long sequence of builder calls merely for type safety. Conversely,
do not interpolate untrusted names or generate increasingly complicated source
strings when typed handles express the composition directly.

Both frontends remain supported and feed the **same compiler and executor**.
Choose `parse_ort` for the portable subset below and `parse_native` when the
pattern needs native extensions. CPU/CUDA/shared built-ins use `LazyLock` to
parse and verify fixed text once, not once per graph, node or match attempt.
`RecognitionRule::parse` selects the native frontend and an explicit provider
traversal anchor; `from_pattern` also accepts a generated builder pattern.
Eligibility predicates and mutation stay separate from either notation.

This complete example compiles a fixed pattern once, prepares one graph, and
inspects the selected capture:

```rust
use std::sync::LazyLock;
use onnx_runtime_ir::{DataType, Graph, Node, NodeId};
use onnx_runtime_ir::pattern::{
    BoundaryPolicy, MatchBudget, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};

static SILU: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(r"
        (x) => {
            sigmoid = Sigmoid(x)
            out = Mul(x, sigmoid) | Mul(sigmoid, x)
            return out
        }
    ").expect("built-in SiLU pattern must compile; fix its textual definition")
});

let mut graph = Graph::new();
let x = graph.create_value(DataType::Float32, vec![]);
graph.set_inputs(vec![x]);
let s = graph.create_value(DataType::Float32, vec![]);
graph.insert_node(Node::new(NodeId(0), "Sigmoid", vec![Some(x)], vec![s]));
let y = graph.create_value(DataType::Float32, vec![]);
let root = graph.insert_node(Node::new(NodeId(0), "Mul", vec![Some(x), Some(s)], vec![y]));
graph.set_outputs(vec![y]);

let session = MatchSession::new(&graph)?;
let options = MatchOptions {
    boundary: BoundaryPolicy::OrtBoundary,
    budget_scope: MatchBudgetScope::Root,
    budget: MatchBudget { steps: 10_000, ..Default::default() },
};
let found = session.match_at(&SILU, root, options)?.expect("fixture should match");
assert_eq!(found.value("x")?.unwrap().id(), x);
assert_eq!(found.value("sigmoid")?.unwrap().id(), s);
// Drop matches/session before mutating graph; rebuild indexes after a rewrite.
# Ok::<(), Box<dyn std::error::Error>>(())
```

The core is match-only: this recognizes a decomposition, not a proof of
numerical or rewrite safety. Run the complete Rust snippets in this guide
with rustdoc from the repository root (the `rust,ignore` fragments below
require an existing caller graph/match and are intentionally excluded):

```sh
cargo build --locked -p onnx-runtime-ir --target-dir target
rustdoc --edition=2024 --test docs/architecture/IR_PATTERNS.md \
  --extern onnx_runtime_ir=target/debug/libonnx_runtime_ir.rlib \
  -L dependency=target/debug/deps
```

## Typed Rust builder

The builder is appropriate when Rust control flow determines the pattern. It
authors the same immutable plans without generating or reparsing text and
shares the text compiler's SSA, connectivity, arity,
annotation and graph-body validation, capture API and matcher:

```rust
use onnx_runtime_ir::pattern::{Pattern, PatternError};

fn activation_chain(operators: &[&str]) -> Result<Pattern, PatternError> {
    let mut p = Pattern::builder();
    let mut value = p.input("x");
    for operator in operators {
        value = p.op(operator, [value]);
    }
    p.capture("out", value);
    p.finish(value)
}

let pattern = activation_chain(&["Sigmoid", "Neg"])?;
let _out = pattern.value_capture("out")?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Defaults are the standard ONNX domain, one output and exact ordered inputs.
Input names are already captures: `pattern.value_capture("x")?` and
`matched.value("x")?` work normally. Intermediate names are internal; name only
those you need with `p.capture("out", value)` (before or after their uses).
This also names the operator instance for nested `instance("name.body")` access.
Each binding can be explicitly named once; duplicate names across value and
attribute kinds are errors, not overwrites. With multiple outputs, the first
output's name names the operator instance.

Uncommon constraints stay explicit:

```rust
use onnx_runtime_ir::pattern::{AttributeType, Pattern};
let mut p = Pattern::builder();
let x = p.input("x");
let axis = p.optional_attribute("axis", AttributeType::Int);
let [left, right] = p.node("Split", [x])
    .domain("vendor")
    .attr("axis", axis)
    .attr("sizes", vec![16_i64, 16])
    .outputs();
let y = p.op("Add", [left, right]);
let pattern = p.finish(y)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Attribute literals support `i64`, `f32`, `&str`, `Vec<i64>` and `Vec<f32>`;
`AttributeValue::String` accepts raw bytes. Typed attribute captures support
integer/float/string scalars and lists, and tensors. `attribute` requires
presence; `optional_attribute` also admits absence. Reusing the same handle
requires equal presence/content, just as reusing a text capture does.

`optional_input("zero")` declares `tensor[...] | None`;
`optional_value("mask")` instead declares `value | None`, without requiring tensor
dtype or shape metadata. To demand an absent
slot, use `None::<PatternValue>` in an `Option<PatternValue>` input array, for
example `p.op("Clip", [Some(x), None, None])`. Heterogeneous explicit slots use
`Input::{Value, Absent, Any}`; every `Any` occurrence is a fresh **present**
wildcard. Repeated value handles require exact scoped SSA identity, not merely
matching producers; output positions remain distinct. `finish_outputs([a, b])`
sets exact ordered returns. Arity is structural, not ONNX schema validation:
the declared operator signatures must match the graph exactly.

Operator and passthrough alternatives preserve declaration order and share the
compiler's rollback and 64-plan expansion budget:

```rust
use onnx_runtime_ir::pattern::{Input, Pattern};
let mut p = Pattern::builder();
let x = p.input("x");
let args = p.slot_sequence("args", 0, None);
let projection = p.node("MatMulNBits", [
    Input::Value(x), Input::Sequence(args),
]).domain("com.microsoft").output();
let activation = p.alias(projection).or_node("Neg", [projection]).output();
let y = p.node("Mul", [activation, x])
    .or_node("Mul", [x, activation])
    .output();
let pattern = p.finish(y)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`slot_sequence(name, min, max)` captures an ordered sequence including missing
slots, with inclusive bounds (`None` is unbounded). Reusing its typed handle
requires the same ordered scoped values and absences. Use it alone in an operand
array or as `Input::Sequence(args)` among heterogeneous inputs; at most one spread
is permitted per operator. `matched.sequence("args")?` reads the capture.
`alias(value)` starts with a passthrough branch; `or_value(value)` appends one.
`or_node` starts a new operator branch, so subsequent `domain` and `attr` calls
configure that branch only. These are structural alternatives, not an assertion
that the operators commute or are numerically equivalent.

Build control-flow bodies in independent builders. Finished bodies are immutable
and reusable; each attribute matches in its own scope:

```rust
use onnx_runtime_ir::pattern::Pattern;
let mut branch = Pattern::builder();
let x = branch.input("x");
let y = branch.op("Identity", [x]);
let branch = branch.finish_body([y])?;

let mut p = Pattern::builder();
let c = p.input("condition");
let y = p.node("If", [c])
    .attr("then_branch", branch.clone())
    .attr("else_branch", branch)
    .output();
p.capture("selected", y);
let pattern = p.finish(y)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`finish` requires a connected operator entry with distinct produced returns.
`finish_body` instead uses whole-graph semantics, allowing unused positional
formals, input passthrough and duplicate returns (for example a Loop body's
`[cond, state]`). All body work must still reach a return, and matching covers
the complete body. Outer handles cannot be used inside a body builder: declare
local structural leaves, then use `resolve_input` to inspect lexical provenance
as described below. Body handles cannot be used as tensors or attribute captures.

Construction methods collect errors so the common path needs only one `?`.
`finish`/`finish_body` report foreign handles, wrong scopes, invalid names,
duplicates, unfinished nodes and construction context together before compiling.
Compiler validation failures retain their category and remedy, prefixed with
`pattern builder`. Builder diagnostics use a zero byte span because there is no
source text. A node must be completed with `output()` or `outputs()`; dropping
one records an error rather than losing its constraints. No constructor panics
on invalid pattern definitions. Graph nesting is bounded at 32 levels.

Built-in CPU/CUDA/shared recognizers use fixed text; generated Rust rules use
the builder. The builder covers
structural operators, ordered expression alternatives, optional/variadic slots,
attributes, multiple outputs and GRAPH bodies, not every text feature.
Use text for named calls/definition alternatives, tensor annotations/literals,
present-only sequences
and GRAPHS lists, absent output slots, or a read-only predicate for semantic
eligibility. Zero-input operators need an explicitly typed empty input array,
for example `p.op::<Input>("RandomNormal", [])`. Neither
authoring path infers schema defaults or changes the matching backend.

## Text and interoperability

ONNX defines an [experimental textual model/function grammar][onnx-text].
That is the syntax foundation, **not** a standard pattern language. This module
implements a documented **subset** of the ORT pattern dialect at commit
`c992a5210bf5bf6a8f8ace36d8c6304ba70f1821`, exposed as
`pattern::ORT_REFERENCE_COMMIT`. It is not complete ORT-source compatibility,
nor an ONNX model parser. `parse_ort` and `parse_native` select the language
explicitly; unsupported forms are not guessed or silently ignored.

The reference contracts are the pinned [ORT documentation][ort-doc] and
[header][ort-header]. The [matcher source][ort-source] establishes injective
operator assignments (`BindOperator`) and deterministic frontier selection
(`MatchPattern`). The [upstream tests][ort-tests] pin optional-slot and global
annotation-alternative behavior. Fixtures under
`crates/onnx-runtime-ir/tests/fixtures/patterns/` preserve literal example text
with MIT attribution. Rust fixtures reproduce those published expectations;
they **do not** execute or build the upstream ORT implementation.

### Grammar quick reference

The following describes the recommended implemented spellings, not the full
upstream ORT grammar. In this **EBNF**, `[...]` or a suffix `?` means optional,
`{...}` means repetition, and parentheses group alternatives; quoted
punctuation is literal. Rules labelled
**native** require `parse_native` / `PatternLibrary::parse_native`.
Legacy port/interface forms are described after the coverage table.

```text
inline       = parameters "=>" (body | statements "return" returns ";"?)
body         = "{" statements "return" returns ";"? "}"
statements   = { ";" | targets "=" expression ";"? }
parameters   = "(" [parameter {"," parameter}] ")"
parameter    = identifier [":" constraint {"|" constraint}]
targets      = target {"," target}
target       = parameter | "_" | "None"
returns      = expression {"," expression}
expression   = atom {"|" atom}
atom         = scoped_name | "_" | "None" | literal | call | "(" expression ")"
call         = operator_or_pattern "(" [operands ["," attributes] | attributes] ")"
operator_or_pattern = scoped_name
attributes   = identifier "=" expression {"," identifier "=" expression}
operands     = expression {"," expression}
scoped_name  = identifier {("." | "::") identifier}
literal      = int64 | finite_float32 | quoted_string | numeric_list
numeric_list = "[" [int64 {"," int64} | finite_float32 {"," finite_float32}] "]"
constraint   = ["const"] tensor_type [shape] | attribute_type ["|" "None"]
             | "None"
tensor_type  = element_type | "tensor" ["<" identifier ">"]
shape        = "[" [dimension {"," dimension} ["," "..."] | "..."] "]"
dimension    = nonnegative_integer | identifier | "_"
attribute_type = "int" | "float" | "string" | "ints" | "floats" | "strings" | "tensor"

library      = { interface | definition | group | ";" }
interface    = "interface" identifier parameters "->" parameters
definition   = "pattern" identifier parameters ["->" parameters] body
             | "pattern" identifier "implements" identifier body
group        = "pattern" identifier "=" identifier {"|" identifier} ";"?

# Native additions:
atom         += "..." identifier | "[" identifier {"," identifier} "]"
operator_or_pattern += "*"
constraint   += ["const"] "value"
              | ("values" | "slots") "[" min ":" (max | "*") "]"
```

`identifier` is ASCII `[A-Za-z_][A-Za-z0-9_]*`; `_` and `None` cannot name
bindings. Names are case-sensitive. Whitespace/newlines and `#` line comments
separate tokens, but do not terminate statements; semicolons are optional.
Commas are required between slots, attributes and returns, with no trailing comma.
Attributes follow all positional operands, even in zero-input calls such as
`Constant(value=payload)`. Qualified operator names use the last component as
the op and the preceding components as the domain; `vendor.Op` and `vendor::Op`
are equivalent. A qualified **value** name instead selects a composed instance's
port. `*` is an operator wildcard, not an infix arithmetic operator.
`min` and `max` are inclusive nonnegative integer bounds. `element_type` uses
the implemented ONNX spellings, for example `float`, `double`, `float16`,
`bfloat16`, `int64`, `uint8` and `bool`. The separate `tensor<T>` production
binds a shared dtype variable. A `None`-only annotation is invalid: absence
must accompany a present-value/attribute alternative or use an explicit hole.

The grammar admits expressions recursively, but the **compiler rejects nested
calls in positional operands**. Write `a = Sigmoid(x); return Mul(a, x)`, not
`return Mul(Sigmoid(x), x)`. Expression alternatives are ordered, not automatic
commutative matching. `v = x` is an alias, not a new graph node.
Native graph lists are attribute constraints such as `bodies=[Body, Body]`,
not tensor lists; empty `[]` is an empty int64 list literal.

Syntax alone does not determine the annotation's role: the compiler classifies
a named parameter used as a keyword attribute capture separately from a tensor
value. For example `perm:ints | None` captures an optional INTS attribute;
`x:float[N]` constrains a float32 tensor. `int` is an attribute kind,
whereas `int64` is a tensor element type. Shape notation deliberately differs
from ordinary array notation:

| Annotation | Meaning |
|---|---|
| `x` | Present value, no implicit tensor metadata requirement |
| `x:float` | Known float32 scalar (rank zero) |
| `x:float[]` or `x:float[...]` | Known float32 tensor of any rank |
| `x:tensor<T>[N,_,...]` | Dense tensor; shared dtype variable `T`, rank at least two, first dimension bound as `N` |
| `x:const float[N]` | Tensor constraint plus immutable constant storage |
| `x:tensor[...] \| None` | Dense tensor of any dtype/rank, or absent slot |
| `x:value \| None` (native) | Present SSA value without metadata constraints, or absent slot |
| `xs:slots[1:*]` (native) | At least one ordered slot; missing elements retained |
| `xs:values[0:4]` (native) | Zero to four ordered present values |

An unannotated **input** `_` is a fresh present wildcard on each occurrence;
`None` requires a hole (including a truncated optional input tail). In
`a, _, None = custom.Op(x)`, the second output must exist but is unnamed, and the
third must be absent. Exact output arity/identity remains enforced; the engine
does not infer an operator schema or insert optional slots. Named repeated
bindings assert identity, not merely equal producers. Sequence length is
determined by actual arity after the fixed prefix and suffix, never a search
over arbitrary splits; at most one spread per operator is permitted.

Literal operands match immutable dense scalar/rank-one int64 or float32 values,
not arbitrary expressions; strings are attribute literals, not tensor operands.
Quoted strings accept UTF-8 with escaped quotes/backslashes, not JSON escape
sequences. Attribute literals support scalars and flat homogeneous numeric
lists. A named typed attribute capture can borrow a tensor/string-list payload;
sparse/type metadata has no new recursive literal syntax. No default
attributes, schema/opset resolution, broadcasting or constant folding is implied.
The detailed boundary and unsupported-feature rules below remain part of the
language contract.

### Supported envelope

| Construct | Behavior |
|---|---|
| Inline `(x) => { a=Identity(x); return Neg(a) }` | Present named inputs, SSA assignments, explicit ordered returns, optional separators, `#` comments |
| Domains | `Identity`, `ai.onnx.Identity`, `ai.onnx::Identity` normalize to the default domain; `vendor.Op` and `vendor::Op` retain their domain |
| Libraries | `pattern Name(inputs) -> (outputs) { ... }`, forward references, positional calls/results, named aliases/groups and expression alternatives |
| Interfaces | `interface Unary(x:float[N]) -> (y:float[N])`, `pattern Copy implements Unary { ... }`; non-callable tensor contracts, conjunctive annotations and present outputs |
| Legacy library forms | `(port=local)` returns, scoped `p.port`, one-name multi-result instances, discovered inputs after `implements I: (...) ->`, and `(First \| Second)(x)` |
| Capture identity | Repeated tensor names require identical **scoped SSA values**, including output position; different tensor names may alias; distinct pattern operators must map to distinct actual nodes |
| Wildcard | Each positional `_` is an independent **present** value, never a missing slot |
| Optional input | `None` requires absence, including a truncated tail; `v:tensor[...] \| None` admits present or absent; repeated optional bindings agree including absence |
| Arity | Output count exact; no extra actual inputs beyond the declared fixed signature; missing declared trailing inputs must be optional/`None` |
| Constants | int64/float32 scalar and flat rank-one numeric lists, exact rank/dtype/value, immutable inline initializers and dense `Constant` forms; no arbitrary evaluation |
| Attributes | Typed scalar/string/numeric-list equality, borrowed captures, optional `type \| None` captures, repeated capture presence/content equality; unlisted attributes unconstrained |
| Tensor annotations | ONNX tensor element names, `tensor<T>`, scalar vs any-rank vs fixed/prefix rank, static/named/anonymous dimensions, per-alternative `const` |
| Type alternatives | First globally consistent combination in declaration/call order; failed combinations roll back; a rejecting predicate advances graph assignments/plans, not type combinations |
| `GRAPH` | Named pattern references, ordered formal prefix and exact returns, independent instances, complete body operator coverage (except validated literal Constant producers) |
| Whole graph | `graph_pattern` plus `match_graph`, including unused positional formals, independent output components, duplicate returns and input passthrough |
| Native extensions | Explicit `parse_native`: `*` operator, `value` / `value \| None` without tensor metadata requirements, `...xs` ordered input sequences, `values[min:max]` / `slots[min:*]`, `[Body,Body]` GRAPH-list constraints |

Libraries require an operator-registry callback to disambiguate unresolved bare
calls from misspelled pattern names. This avoids an IR-to-schema dependency:

```rust
use onnx_runtime_ir::pattern::PatternLibrary;

let source = r"
    interface Unary(x) -> (y)
    pattern Copy implements Unary { return Identity(x) }
    pattern Negate(x) { copied = Copy(x); return Neg(copied) }
    pattern Branch(x) { return Identity(x) }
    pattern Choose(c) {
        out = If(c, then_branch=Branch, else_branch=Branch)
        return out
    }
";
let library = PatternLibrary::parse_ort(source, &|domain, op| {
    // A real consumer supplies its operator registry, not a catch-all `true`.
    domain.is_empty() && matches!(op, "Identity" | "Neg" | "If")
})?;
let _pattern = library.pattern("Negate")?;
let _control_flow = library.pattern("Choose")?;
let _whole_body = library.graph_pattern("Branch")?; // use session.match_graph(...)
# Ok::<(), Box<dyn std::error::Error>>(())
```

The callback runs during compilation only, not during graph matching. Qualified
operators do not need this lookup. Inline `Pattern` parsing, like the upstream
standalone parser, treats unresolved call names as operator names.

Named alternative definitions require the same interface (or none) and identical
ordered input/output labels and annotations; use expression alternatives for
different signatures. `[]` and `[...]` normalize to the same any-rank constraint.
Result contracts are reconciled without adding an annotation occurrence to
another alternative's actual plan.

Replacement syntax and model/function text are not supported. Nested **pattern
calls through assigned results** are supported; operator/call expressions inside
positional operands are rejected by both this frontend and the pinned ORT parser.
Factor them into SSA assignments. Unsupported syntax
returns a `PatternError` with a category, UTF-8 byte span, and remedy.

For example, these library forms share the same execution core:

```text
interface Pair(x) -> (left, right)
pattern split implements Pair {
  a, b = Split(x)
  return (right=b, left=a)
}
pattern join(x) {
  p = split(x)
  return Add(p.left, p.right)
}
```

Interface return mappings follow the declared port order, not the mapping's
textual order. As in pinned ORT, an ordinary explicit `->` output signature
consumes returned values positionally, even with legacy `(label=value)` syntax;
prefer ordinary positional returns there. A one-name call to a multi-result
pattern creates an **instance only**:
`p` cannot be used as a tensor, annotated or rebound; use its named ports or
`a,b=split(x)`. Calls to single-result patterns expose both the positional tensor
and scoped result aliases. Unnamed returned operator calls export `output`
inside named library bodies; anonymous inline patterns do not invent that alias.

An implementation may declare extra discovered captures:
`pattern scale implements Unary: (alpha:float[N]) -> { y=Mul(x,alpha);return y }`.
Call it with only `scale(x)`; `alpha` is discovered structurally and available
under the call's scope. Extra attribute captures are also supported. Separate
instances keep independent values, attributes, dimensions and type variables.
Anonymous return calls and discarded assignment targets receive distinct internal
scopes, never a shared synthetic capture name. Name a result to inspect its scope.
Interface inputs cannot become attributes, and interface/declared outputs
cannot become absent through an optional alias.

The portable call-argument profile is named values/scoped ports and tensor `_`;
the frontend also permits literal/`None` value actuals as a documented
superset, not a promise that upstream `PatternCall` accepts them. This is native
Rust match-language profile, not the C++ binding-view ABI: definition/member
selection-chain introspection, computed attribute mutation and provider/layer
metadata are not reproduced.

Native variadics allow **one** undetermined input segment per operator:

```text
(head, xs:slots[0:*], tail) => {
  a = custom.First(head, ...xs, tail)
  return custom.Second(a, ...xs, tail)
}
```

`slots` preserves missing slots; `values` requires every element present.
The actual signature determines the length after fixed prefix/suffix subtraction.
Repeated sequences require identical ordered values/presence. `Match::sequence`
materializes graph-qualified captures explicitly. Sequence formals in composed
calls and whole-graph interfaces, output variadics, node/graph wildcard captures,
negative-pattern syntax and general producer-path expressions are deferred.
An operator `*` still has the exact output arity declared by its assignment and
must explicitly constrain all owned bodies.

For example, select the native frontend explicitly; portable parsing reports an
unsupported feature rather than silently changing the meaning:

```rust
use onnx_runtime_ir::pattern::{Pattern, PatternErrorKind};

let source = r"
    (head, xs:slots[0:*], tail) => {
        a = custom.First(head, ...xs, tail)
        return custom.Second(a, ...xs, tail)
    }
";
let pattern = Pattern::parse_native(source)?;
assert_eq!(Pattern::parse_ort(source).unwrap_err().kind, PatternErrorKind::Unsupported);
// After matching, matched.sequence("xs")? preserves order and absent slots.
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Using the core

```rust,ignore
let pattern = Pattern::parse_ort(r"
    (x, packed, scale, zero:tensor[...] | None) => {
        weights = DequantizeLinear(packed, scale, zero)
        return MatMul(x, weights)
    }
")?;
let packed = pattern.value_capture("packed")?; // typed, plan-specific key
let session = MatchSession::new(&graph)?;
let accepted = session.match_at_where(&pattern, root, MatchOptions::default(), |m| {
    let weights = m.captured(&packed)?.expect("required capture");
    // EP-owned dtype/layout/numerical eligibility, not part of graph structure.
    Ok(weights.value().dtype == DataType::Uint8)
})?;
```

See the compiled doctest on `pattern` and the executable:

```sh
cargo run -p onnx-runtime-ir --example pattern_qdq
```

`match_at` returns the first match at the specified live root. `visit_at` visits
source-order concrete plans, then deterministic assignments, and accepts an
owning result borrowing the graph; visitor `true` continues, `false` stops.
`find_matches` uses prepared domain/operator buckets, with root IDs ascending,
and deliberately permits overlapping results. It searches only the root scope;
body matching is explicit through graph-attribute references.

For textual patterns, the last expanded operator is the anchor regardless of return order. Bound
outputs force precise producers first. For another connected sink, the matcher
uses the highest unmatched pattern operator's lowest eligible input, enumerating
the exact producer-output/consumer-input edge in ascending raw node ID order.
There is no operand permutation, longest-match search or algebraic equivalence.

Value/attribute keys obtained from one `Pattern` cannot be used with another;
clones share plan identity. `value`, `attribute`, `dimension`, `element_type`,
and `instance` diagnose unknown/wrong-kind names. Absent optional captures are
successful `None`, distinct internally from an unbound optional branch variable.
Returned matches own capture arrays and share immutable plans; no references
into reusable scratch can escape.

### Compiled connected chains and bounded paths

`Pattern::operator_chain(&[("", "MatMul"), ("", "Add")])` is a Rust-only
structural constructor for existing generic spine recognizers. It produces a
plan for the same executor, anchored at the **first** step. Each later step
consumes any present output of its predecessor at any input position; other
ports and attributes (including graph bodies) are unconstrained. Intermediate
nodes may have optional/multiple outputs; the terminal requires exactly one
present output. `step_0`, `step_1`, etc. capture the selected connecting/output
values. Multiple connecting values may yield distinct matches with the same
nodes. Callers selecting a single rewrite should order/deduplicate by node
identity. Numeric/schema eligibility remains caller-owned.

`MatchSession::match_upstream(pattern, value, input_slot, max_nodes, options)`
tries a compiled terminal pattern at successive producers, starting with
`value`'s producer and following one explicitly selected input position. It
stays in the current graph scope, honors multi-output value identity and shares
the match budget across traversal and attempts. Neither API adds an ORT textual
language form or a separate matching backend. Both can backtrack; existing
step/candidate/depth limits still apply rather than promising linear search.

## Scopes, facts and safety

Preparation checks live identities, producer/use symmetry, graph interfaces,
opset imports and explicit cycles before building `GraphViewCache`. It indexes
names and owned bodies and resolves free source values to visible ancestor
definitions. Child raw IDs never alias parent IDs. A body formal is a fresh
local value, not its parent's actual argument. Local formals/initializers/produced
values stop lexical lookup. Free references need names and must resolve.

For `If(...,then_branch=Branch,else_branch=Branch)`, the two `Branch` instances
have independent values/dimensions. Header bindings beyond actual body formals
are structural leaves, not declarations of capture provenance. Use:

```rust,ignore
let branch = matched.instance("selected.then_branch")?;
let outer = branch.resolve_input("x", matched.graph())?;
```

Resolution checks the actual ancestor chain, including intermediate proxies;
body formals, local initializers and produced values cannot be promoted. All
owned `GRAPH`/`GRAPHS` bodies need explicit pattern constraints. Loop/Scan body
formals and returns match positionally; the engine does not infer recurrence,
iteration count, state semantics, axes or equivalent branches. No model-local
function is automatically expanded: inspect `graph().model_functions` in a
predicate or prepare a separate session for an explicitly selected body.

Like pinned ORT `MatchGraphPattern`, a pattern header can have more values than
the graph has formal inputs. The formal prefix binds positionally; remaining
header values must bind through structure, for example to captures or local
initializers. They are not additional required graph formals. An unused,
unbound extra header value prevents a whole-graph match.

The existing IR can store both an inline `Attribute::Graph` and an indexed
`Graph::subgraphs` copy. Matching uses the indexed body when present, as an
explicit authoritative execution view; it does not traverse both. Native
`GRAPHS` uses declared attribute-list order and the matching indexed body when
present; indexed copies are not visited again as extra bodies. Eliminating
duplicate ownership is future IR work, not a second store added by this module.
Indexed locations use `GraphAttribute::single(name)` or
`GraphAttribute::element(name, index)`, never a formatted string: a literal
GRAPH named `bodies[0]` cannot collide with element zero of GRAPHS `bodies`.

Capture references contribute dependencies from ancestor producers to containing
owners, projected across nesting. Preparation rejects capture-induced cycles,
including an owner capturing its own output. Matching is not a schedule; root
enumeration uses documented raw-ID order, not an assertion that explicit-edge
topological ordering accounts for captures.

Attributes are read from the provided map. **No schema defaults are inserted.**
Constraining an unresolved function `ref_attr_name` returns `MissingMetadata`;
bind the function's explicit/default attributes first, or inspect the raw
reference metadata without claiming its runtime value.
To compare with ORT's resolved graph, the adapter must materialize the same
defaults/types in advance. `const` and literals exclude overridable initializer
inputs (IR >= 4, or unknown version); pre-IR-4 initializer inputs are immutable.
Literal reads validate recognized inline storage. External bytes are never
loaded implicitly: a literal requiring `WeightRef::External` returns
`MissingMetadata`; materialize through the loader first. Sparse constant
evaluation is unsupported. Numerical float literals treat signed zeros as equal;
repeated float attribute captures compare their stored bits, matching normalized
protobuf-content semantics for the represented fields.

Concrete tensor constraints require known dense-tensor metadata; an unannotated
value is not implicitly a tensor. Source values with missing or non-tensor type
descriptors have `DataType::Undefined`, not a fabricated float32 scalar.
Rank-specific constraints reject unknown rank. Repeated dimension
names require known equal static extents or equal nonempty symbolic names.
Unknown singleton dimensions remain unbound. These are constraints, not shape
inference.

### Structural recognition versus deletion boundaries

Default `BoundaryPolicy::Structural` permits intermediate external users.
`OrtBoundary` also requires non-returned operator outputs not to be graph returns,
locally consumed outside the match, or lexically captured by unmatched owners.
Every unproduced pattern handle, including anonymous wildcard call actuals, must
also bind outside the matched operator footprint under that policy.
Body operators remain separate from parent footprints. For parity comparisons
with upstream `MatchAt`, request this policy explicitly.

This is **not a rewrite authorization or complete ORT optimizer parity**.
It assumes the supplied IR contains all visibility information; an ORT adapter
must represent otherwise external outputs/uses. Provider/layer annotations and
replacement-cycle policy are not represented here. EPs retain alias/lifetime,
side-effect, opset, numerical, shape/layout and kernel-support guards.

### Built-in provider consumers

CPU and CUDA recognition uses shared `RecognitionRule` adapters in
`onnx-runtime-optimizer`; reusable textual rules are compiled once, and dynamic
operator chains compile when their `FusionPattern` is constructed. Single-op
dispatch and ordinary constant folding remain separate.

| Consumer | Migrated recognition |
|---|---|
| CPU | SiLU, quantized-matmul bias, gate/up and sibling projections, Conv/BatchNorm/optional Relu |
| CUDA | SiLU, reciprocal square root, L2 normalization, bias, SwiGLU/gate-up, residual/RMSNorm projection neighborhoods, activation/decay chains, normalization Cast, bounded QKV paths and existing constant/threshold If recognizers |
| Shared fusion | Connected chains, shared/split-Sub LayerNorm, exact GELU, masked/unmasked SDPA with optional K transpose, affine grouped-matmul nibble decode (`Unpack` or ordered bitwise expansion) |

These are recognizers, not numerical-equivalence proofs. Existing constant,
axis, dtype/layout, broadcast, alias, liveness and kernel eligibility guards
remain separate. Rules request `OrtBoundary`; intentionally retained additional
outputs, such as a residual sum, are explicit returns.

Affine grouped matmul can combine weight and zero-point decoders that share
intermediates. It matches each decoder structurally and uses
`MatchSession::first_escaping_use` (also used by `OrtBoundary`) on the exact
combined rewrite region, retaining the projection output. To investigate a
specific missed fusion, call `onnx_runtime_optimizer::quantized_grouped::explain_at`
on the original graph and `GroupedMatMul` node. It reports a topology near
miss, an eligibility rejection, or the first escaping value and its use,
without logging every candidate or printing initializer contents.

Standalone CPU can also combine two such affine projections with the closed
opset-29 routing, clipped interleaved SwiGLU, and weighted reduction region
emitted by Mobius QMoE. Admission requires static FLOAT activation and router
geometry, selected-logit Softmax after reverse-axis TopK, unbiased projections,
and the original inactive-route mask. Graph outputs and lexical captures of
intermediates prevent the full rewrite.

Standalone CUDA recognizes a different Mobius opset-29 grouped lowering: full
expert-axis FLOAT Softmax, largest sorted TopK with lower-ID ties, split
gate/up affine banks and FLOAT SiLU, followed by multiplication and an
unmasked ReduceSum. The native kernel consumes the already-rounded Softmax
output and reuses the affine packed dot product. Workspace scales with
selected routes, their intermediate width, and one staged FLOAT output, not
the size of the expert banks. The caller output is published only after both
banks' scales validate, after all reads from potentially aliased inputs.
The combine admits at most one warp of routes per token. Wider TopK,
selected-weight renormalization, route masks, and non-FLOAT activation paths
remain decomposed. Neither rewrite opts in to the shipped ORT plugin.

LayerNorm eligibility proves a square with immutable exponent 2, exact scalar
coefficient payloads, rank-preserving broadcasts, and matching kept-dimension
reductions over a complete normalized suffix. The affine tensors must represent
that suffix's coefficient array; harmless leading singleton dimensions are
accepted without allowing rank expansion. This does not turn an arbitrary
reduction or a dynamic exponent into LayerNorm.

Native `value` means any present SSA value, including unknown or non-tensor type
metadata. `value | None` additionally permits a missing slot; it does not mean an
ONNX `Optional<T>` container or manufacture tensor facts. This distinction keeps
optional attention masks recognizable before shape/type inference. Portable
`tensor[...] | None` retains its stronger known-dense-tensor constraint.

`FusionPattern::new` and `find_match` are fallible. Invalid graphs, unsupported
metadata and exhausted matcher budgets propagate as errors, not negative
eligibility. Generic chain steps expose their selected output identity;
repeated consumer input uses do not duplicate an identical chain match.

The shared pass preserves restart-equivalent candidate order. It retains owned
eligible plans only for proven-disjoint regions, invalidates overlapping plans
using their exact removed node footprints **before arena IDs can be reused**,
and refreshes recognition at affected compatible roots. No borrowed match or
graph index survives graph mutation. Whole-graph preparation is still required
for a refresh: with `R` refreshes and recognition cost `C`, the worst-case cost
remains `O(R * (V + E + C))`. This is not a generally incremental matcher or a
performance improvement claim.

### Source fidelity versus execution and pattern semantics

The IR shares the existing generated ONNX schema with the loader instead of
maintaining a second, incomplete recursive type language. `Value::declared_type`
retains the declared `TypeProto`: tensor, sparse tensor, sequence, map, optional,
opaque or explicitly unknown. Missing rank differs from scalar rank; dimensions
retain unknown/empty-symbol presence and denotations. `dtype`/`shape` are separate
dense-tensor inference facts, never replacements for a container descriptor.
TYPE_PROTO attributes use the same schema messages.

Use `onnx_runtime_loader::load_model_ir_bytes` (or its path/weight variants) for
structural analysis and round trips. These source-preserving entry points do not
run shape inference or expand local functions. Existing execution loaders
deliberately lower functions and infer shapes; they are not source-preserving
transforms. `Graph::ir_version` retains the source version, inherited by nested
bodies; other model-level metadata is still supplied separately to the encoder.
`onnx-std` model loading uses this source path too; it no longer silently
substitutes fake graph inputs for sparse initializers. Its raw function checker
can validate declarations before strict IR construction.

Local functions retain their exact `(domain, name, overload)` identity, own
imports, formal/default/reference attributes and canonical `FunctionProto`
declaration. That declaration is the serialization source; the derived body is
an execution/analysis view, not a function-rewrite API. Calls retain overload and
raw attribute binding metadata. Execution lowering binds explicit/default
attributes; unresolved references are not fabricated values. A typed attribute
reference also constrains the selected call-site/default value's ONNX kind.
Both protobuf and IR lowering reject a mismatch with function, call-node and
formal-attribute context before copying it into the body.

Resolved tensor metadata is published through `Value::set_tensor_facts`, which
updates dtype, shape and known-state flags together. Inference writeback and
immutable dense initializer attachment use this same operation. Attachment fills only
unknown fields, preserving conflicting known declarations for validation. An unresolved
rank remains unknown rather than becoming an empty scalar shape. Source `declared_type` is
retained separately, including container descriptors.

Dense and sparse initializer defaults retain their shared identity with graph
inputs. `Graph::is_initializer` covers either storage form;
`is_constant_initializer` excludes graph inputs unless the model's IR version
predates initializer overrides (IR < 4). Sparse declarations
retain their original `SparseTensorProto`, including external payload references;
they are not densified or implicitly fetched. String tensor elements are raw
byte vectors, including non-UTF-8 data. The serializer re-emits both storage forms
and the complete ordered graph input interface.

Execution preparation removes immutable pre-IR-4 initializer inputs from runtime
feeds. It trims absent trailing outputs and supplies anonymous scratch values
for interior holes on a private execution graph, preserving producer slot
positions and inferring scratch types/shapes. Source IR and serializer output
retain the original holes. Lowered legacy graphs are marked IR 4 so re-encoding
does not claim the old initializer-as-input requirement.

For IR >= 4 (and unknown IR versions), dense initializer-backed inputs are
optional runtime feeds. A supplied tensor validates against the declared input
shape/dtype, including symbolic or unknown rank; omission resolves the original
initializer's actual dimensions and restores its source bytes on every run.
The source WeightStore stays immutable, while writable parameter staging and
returned tensors retain their own governed allocation owners. Host/device
bindings cannot supply the same input twice. Mutable defaults are excluded from
constant preparation, source-only paging and invariant decode/workspace memo
reuse.

This execution contract requires an explicit provider capability. The Native CPU
leaf executor implements it; graph-compiler CPU providers, heterogeneous execution
and other providers refuse unless they implement the same semantics. Supported
standalone string inputs retain their original defaults after override; the
existing string-control-flow refusal remains explicit. Modern If/Loop/Scan body
formals cannot also be initializer defaults; this ONNX restriction does not turn
valid lexical captures into immutable constants. Sparse execution remains
unsupported. This foundation does not itself discover or apply LoRA targets.

Preserving source information does **not** implement sparse execution, arbitrary
container kernels, function expansion semantics inside the matcher, or all ORT
pattern productions. Unsupported runtime cases must fail explicitly before
tensor allocation/constant specialization. Schema defaults are still a separate
schema-layer responsibility; raw absence remains absence.

Generic captures and predicates can inspect full declared types and sparse
payloads, but recursive type-pattern syntax and sparse literal evaluation are
not implemented. Repeated GRAPH/GRAPHS, TYPE_PROTO and SPARSE_TENSORS equality is
explicitly unsupported; graph constraints or bounded consumer predicates are
required. No claim of all-ONNX execution or complete ORT-source compatibility is
made.

## Errors, budgets and costs

Ordinary nonmatches are `Ok(None)` or an empty visitor traversal. Syntax,
unsupported features, malformed patterns/IR, unavailable required payloads,
capture misuse, predicate failures and exhausted budgets are distinct errors.
Callbacks return `Result<bool, PatternError>`: false rejects a candidate with
fresh bindings for the next one; errors propagate. The library cannot bound
arbitrary callback work; callbacks must remain read-only and bounded.

`PatternError::kind` is one of `Syntax`, `Unsupported`, `InvalidPattern`,
`InvalidGraph`, `MissingMetadata`, `InvalidCapture`, `Predicate` or
`BudgetExceeded`. Parser/compiler errors include half-open UTF-8 byte spans
and an actionable message; graph/matcher and builder errors have no textual
source location. Do not turn errors into `None` with `.ok().flatten()`: fix an
invalid definition/graph, supply required metadata, or explicitly revise the
budget. A candidate rejected by an eligibility predicate is `Ok(false)`;
`PatternError::predicate(...)` reports failure to evaluate that predicate.

Compilation bounds source to 1 MiB / 65,536 tokens, 256 definitions, 64 concrete
plans/nodes/type combinations/dimensions, and 256 values/annotation occurrences/
expanded calls. Definition and graph nesting are limited to **32**, expression
nesting to 64 and combined assignment/body search depth to 96. These deliberately
stricter depth limits are not the upstream 64-definition ceiling.
`MatchBudget` bounds shared steps, completed candidates, and tensor/attribute/
sequence comparison bytes. `MatchBudgetScope::Search` (the default) shares these
limits across the complete public query. `Root` resets them only between roots
in `find_matches`; alternatives, nested bodies and predicates at each root still
share one budget. Trusted built-in full-graph scans select `Root`, so model size
alone cannot exhaust a small single-query candidate cap. Total work and retained
matches still scale with the graph; this does not make discovery allocation-free.
Defaults are 100,000 steps, 10,000 candidates and 1 MiB comparison bytes.
Tensor comparison accounting includes names, dimensions, string payloads and
per-string metadata, not just numeric data buffers.
There is no recursive user pattern or unbounded variadic splitting.

The parser/compiler is fuzzed with cargo-fuzz (`crates/onnx-runtime-ir/fuzz`):
every input must yield `Ok` or a `PatternError` whose span is a valid,
character-aligned byte range of the source — never a panic, stack overflow, hang
or RSS blowup. `.github/workflows/fuzz.yml` runs `fuzz/ci.sh` (replay committed
seeds, then a bounded coverage-guided smoke per target); run the same script
locally with nightly Rust and cargo-fuzz. Fuzzing is evidence, not proof.

Plans precompute producer slots. Sessions reuse the existing dense producer/use
cache and add root/name/body/capture indexes. Forced producer paths are bounded
by pattern size; multiple connected sinks can require combinatorial assignment
search and annotation choices can have product cost. Budget exhaustion is an
error, never evidence of a negative match.

This foundation uses per-candidate capture arrays and state cloning on consumer
branches for transactional rollback. Owning matches, nested captures, maps and
`find_matches` allocate. It **does not claim allocation-free matching** or an
advantage over handwritten EP matchers. Reusable undo-log scratch and a shared
multi-rule decision DAG are possible measured optimizations, not parallel
execution backends shipped here.

For a reproducible small measurement:

```sh
cargo build --release -p onnx-runtime-ir --example pattern_qdq
scripts/hostlock.sh run --owner ir-patterns --reason "IR matcher microbenchmark" -- \
  cargo run --quiet --release -p onnx-runtime-ir --example pattern_qdq -- --bench
```

The example asserts hit and same-root-op miss controls, then reports five batches
of 2,000 synchronous calls after 100 warmups: parse/verify, graph preparation,
warm owned-result match, same-op nonmatch and an empty indexed root bucket.
It includes return-value destruction, excludes graph construction, and does not
instrument allocations. Record compiler, hardware, host-lock provenance and
contention alongside results. These synthetic three-node costs do not measure
MLX partition/compile time, many-rule scaling, GPU speed or an EP speedup.

On the initial macOS implementation host, the example and release benchmark
build passed, but the guarded timing command was refused: `hostlock.sh` requires
Linux `/proc` and exits on Darwin without taking a lock. No timing measurements
or speedup claim are attached to this change.

[onnx-text]: https://onnx.ai/onnx/repo-docs/Syntax.html
[ort-doc]: https://github.com/microsoft/onnxruntime/blob/c992a5210bf5bf6a8f8ace36d8c6304ba70f1821/docs/Pattern_Rewriter.md
[ort-header]: https://github.com/microsoft/onnxruntime/blob/c992a5210bf5bf6a8f8ace36d8c6304ba70f1821/onnxruntime/core/optimizer/pattern_rewriter.h
[ort-source]: https://github.com/microsoft/onnxruntime/blob/c992a5210bf5bf6a8f8ace36d8c6304ba70f1821/onnxruntime/core/optimizer/pattern_rewriter.cc#L303-L650
[ort-tests]: https://github.com/microsoft/onnxruntime/blob/c992a5210bf5bf6a8f8ace36d8c6304ba70f1821/onnxruntime/test/optimizer/pattern_rewriter_test.cc#L2718-L3194
