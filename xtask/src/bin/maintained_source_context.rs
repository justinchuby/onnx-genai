//! Parse real Rust declaration ownership without rewriting compiler input.
use anyhow::{Context, Result};
use proc_macro2::Span;
use quote::ToTokens;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io::Read,
    path::{Path, PathBuf},
};
use syn::{
    spanned::Spanned,
    visit::{self, Visit},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    context_files: Vec<PathBuf>,
}
#[derive(Serialize)]
struct Scope {
    start_line: usize,
    start_column: usize,
    end_line: usize,
    end_column: usize,
    identity: Vec<String>,
}
#[derive(Default)]
struct Mapper {
    path: Vec<String>,
    scopes: Vec<Scope>,
}
impl Mapper {
    fn enter(
        &mut self,
        span: Span,
        attrs: &[syn::Attribute],
        label: String,
        f: impl FnOnce(&mut Self),
    ) {
        let start = attrs
            .first()
            .map_or_else(|| span.start(), |a| a.span().start());
        let end = span.end();
        let flags = attrs
            .iter()
            .filter(|a| !a.path().is_ident("doc"))
            .map(|a| a.to_token_stream().to_string())
            .collect::<Vec<_>>()
            .join(" ");
        self.path.push(format!("{label} {flags}"));
        self.scopes.push(Scope {
            start_line: start.line,
            start_column: start.column,
            end_line: end.line,
            end_column: end.column,
            identity: self.path.clone(),
        });
        f(self);
        self.path.pop();
    }
}
macro_rules! named {
    ($method:ident, $ty:ty, $label:expr) => {
        fn $method(&mut self, node: &'ast $ty) {
            self.enter(node.span(), &node.attrs, ($label)(node), |visitor| {
                visit::$method(visitor, node)
            });
        }
    };
}
impl<'ast> Visit<'ast> for Mapper {
    named!(visit_item_fn, syn::ItemFn, |n: &syn::ItemFn| format!(
        "fn {}",
        n.sig.to_token_stream()
    ));
    named!(
        visit_impl_item_fn,
        syn::ImplItemFn,
        |n: &syn::ImplItemFn| format!("method {}", n.sig.to_token_stream())
    );
    named!(
        visit_trait_item_fn,
        syn::TraitItemFn,
        |n: &syn::TraitItemFn| format!("trait method {}", n.sig.to_token_stream())
    );
    named!(visit_item_mod, syn::ItemMod, |n: &syn::ItemMod| format!(
        "mod {}",
        n.ident
    ));
    named!(
        visit_item_struct,
        syn::ItemStruct,
        |n: &syn::ItemStruct| format!("struct {} {}", n.ident, n.generics.to_token_stream())
    );
    named!(visit_item_enum, syn::ItemEnum, |n: &syn::ItemEnum| format!(
        "enum {} {}",
        n.ident,
        n.generics.to_token_stream()
    ));
    named!(
        visit_item_trait,
        syn::ItemTrait,
        |n: &syn::ItemTrait| format!(
            "trait {} {} {}",
            n.ident,
            n.generics.to_token_stream(),
            n.supertraits.to_token_stream()
        )
    );
    named!(
        visit_item_const,
        syn::ItemConst,
        |n: &syn::ItemConst| format!("const {} {}", n.ident, n.ty.to_token_stream())
    );
    named!(
        visit_item_static,
        syn::ItemStatic,
        |n: &syn::ItemStatic| format!("static {} {}", n.ident, n.ty.to_token_stream())
    );
    named!(visit_variant, syn::Variant, |n: &syn::Variant| format!(
        "variant {}",
        n.ident
    ));
    named!(visit_field, syn::Field, |n: &syn::Field| format!(
        "field {} {}",
        n.ident
            .as_ref()
            .map_or_else(|| "_".to_owned(), ToString::to_string),
        n.ty.to_token_stream()
    ));
    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        let trait_name = node
            .trait_
            .as_ref()
            .map(|(_, path, _)| path.to_token_stream().to_string())
            .unwrap_or_default();
        self.enter(
            node.span(),
            &node.attrs,
            format!(
                "impl {} {} {}",
                node.generics.to_token_stream(),
                trait_name,
                node.self_ty.to_token_stream()
            ),
            |visitor| visit::visit_item_impl(visitor, node),
        );
    }
}

fn parse(path: &Path) -> Result<syn::File> {
    let source = std::fs::read_to_string(path)
        .with_context(|| format!("read Rust lint-origin source {}", path.display()))?;
    syn::parse_file(&source).with_context(|| format!("parse complete Rust lint-origin source {}; update the parser rather than guessing declaration ownership", path.display()))
}
#[derive(Serialize)]
struct Output {
    contexts: BTreeMap<PathBuf, Vec<Scope>>,
}
fn execute(request: Request) -> Result<Output> {
    anyhow::ensure!(
        !request.context_files.is_empty(),
        "select context_files; empty source ownership is not a proof"
    );
    let mut contexts = BTreeMap::new();
    for path in request.context_files {
        let parsed = parse(&path)?;
        let mut mapper = Mapper::default();
        mapper.visit_file(&parsed);
        contexts.insert(path, mapper.scopes);
    }
    Ok(Output { contexts })
}
fn main() -> Result<()> {
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .context("read lint source ownership request")?;
    let request: Request = serde_json::from_str(&input).context(
        "provide context_files only; source equivalence/rewriting is deliberately unsupported",
    )?;
    serde_json::to_writer(std::io::stdout(), &execute(request)?)
        .context("write source ownership response")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formatter_equivalence_requests_are_rejected_including_outer_macro_inputs() {
        let request = r#"{"equivalent":[["ordinary-argument-trailing-comma.rs","formatted.rs"]]}"#;
        assert!(serde_json::from_str::<Request>(request).is_err());
        assert!(
            execute(Request {
                context_files: Vec::new()
            })
            .is_err()
        );
    }
    #[test]
    fn doc_and_method_ownership_uses_real_rust_items_not_preceding_text() {
        let source = "impl A { fn old() {}\n/// text\nfn target() { let s = r#\"fn fake() {}\"#; } }\nimpl B { fn target() {} }";
        let mut mapper = Mapper::default();
        mapper.visit_file(&syn::parse_file(source).unwrap());
        let methods = mapper
            .scopes
            .iter()
            .filter(|s| s.identity.last().unwrap().starts_with("method fn target"))
            .collect::<Vec<_>>();
        assert_eq!(methods.len(), 2);
        assert_eq!(
            methods[0].start_line, 2,
            "doc attribute belongs to the following actual method"
        );
        assert_ne!(
            methods[0].identity, methods[1].identity,
            "same method name in a new impl is a different origin"
        );
        assert!(
            !mapper
                .scopes
                .iter()
                .any(|s| s.identity.iter().any(|id| id.contains("fake")))
        );
    }
}
