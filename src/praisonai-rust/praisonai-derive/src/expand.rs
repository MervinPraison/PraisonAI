//! The `#[tool]` expansion, on `proc_macro2` tokens so it can be unit-tested.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::meta::ParseNestedMeta;
use syn::parse::Parser;
use syn::{
    Attribute, Error, Expr, ExprLit, FnArg, Ident, ItemFn, Lit, LitStr, Meta, Pat, Path, Result,
    Safety,
};

use crate::schema::{self, Lowered, Pass};

/// Longest function name OpenAI accepts. `praisonai::tools::validate_tool_name`
/// applies the same rule at run time; a macro crate cannot depend on it.
const MAX_NAME_LEN: usize = 64;

/// What the attribute itself says.
struct Options {
    name: Option<LitStr>,
    description: Option<LitStr>,
    /// Path of the `praisonai` crate.
    krate: Path,
}

impl Options {
    fn parse(attr: TokenStream) -> Result<Self> {
        let mut name = None;
        let mut description = None;
        let mut krate: Option<Path> = None;
        syn::meta::parser(|meta| {
            if meta.path.is_ident("description") {
                set(&mut description, &meta, meta.value()?.parse()?)
            } else if meta.path.is_ident("name") {
                set(&mut name, &meta, meta.value()?.parse()?)
            } else if meta.path.is_ident("crate") {
                let path: LitStr = meta.value()?.parse()?;
                set(&mut krate, &meta, path.parse_with(Path::parse_mod_style)?)
            } else {
                Err(meta.error("unknown key, expected `name`, `description` or `crate`"))
            }
        })
        .parse2(attr)?;
        Ok(Self {
            name,
            description,
            krate: krate.unwrap_or_else(|| syn::parse_quote!(praisonai)),
        })
    }
}

fn set<T>(slot: &mut Option<T>, meta: &ParseNestedMeta<'_>, value: T) -> Result<()> {
    if slot.replace(value).is_some() {
        return Err(meta.error("given twice"));
    }
    Ok(())
}

/// One function parameter.
struct Param {
    /// Name the model uses.
    key: String,
    doc: String,
    lowered: Lowered,
}

pub(crate) fn expand(attr: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let options = Options::parse(attr)?;
    let mut function: ItemFn = syn::parse2(item)?;
    check_signature(&function)?;

    let params = function
        .sig
        .inputs
        .iter_mut()
        .map(param)
        .collect::<Result<Vec<_>>>()?;

    let fn_name = &function.sig.ident;
    let (tool_name, name_span) = match &options.name {
        Some(name) => (name.value(), name.span()),
        None => (fn_name.unraw().to_string(), fn_name.span()),
    };
    check_name(&tool_name, name_span)?;

    let description = options
        .description
        .map(|d| d.value())
        .filter(|d| !d.is_empty())
        .or_else(|| Some(doc_text(&function.attrs)).filter(|d| !d.is_empty()))
        .unwrap_or_else(|| format!("Tool: {tool_name}"));

    let krate = &options.krate;
    let support = quote!(#krate::tools::macro_support);
    let vis = &function.vis;
    let await_ = function.sig.asyncness.map(|_| quote!(.await));
    let struct_name = format_ident!("{}Tool", type_name(&tool_name), span = fn_name.span());
    let struct_doc = format!("The `{tool_name}` tool, generated from the function `{fn_name}`.");
    // The function may be compiled out; everything that mentions it must be too.
    let cfgs: Vec<_> = function
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("cfg"))
        .collect();

    // Hygienic names: our own variables must not shadow the function we call,
    // whatever it is called. The prefix is for constants, which hygiene does not
    // keep apart from variables.
    let vars: Vec<_> = (0..params.len())
        .map(|i| format_ident!("__praisonai_arg_{}", i, span = Span::mixed_site()))
        .collect();
    let args = Ident::new("__praisonai_args", Span::mixed_site());
    let decode = params.iter().zip(&vars).map(|(param, var)| {
        let key = &param.key;
        let ty = &param.lowered.decode;
        let function = if param.lowered.optional {
            quote!(optional)
        } else {
            quote!(required)
        };
        quote!(let #var = #support::#function::<#ty>(&mut #args, #key)?;)
    });
    let pass = params
        .iter()
        .zip(&vars)
        .map(|(param, var)| match param.lowered.pass {
            Pass::Value => quote!(#var),
            Pass::Ref => quote!(&#var),
            Pass::AsDeref => quote!(#var.as_deref()),
            Pass::AsRef => quote!(#var.as_ref()),
        });

    let keys = params.iter().map(|p| &p.key);
    let schemas = params.iter().map(|p| {
        let mut fields = p.lowered.schema.clone();
        if !p.doc.is_empty() {
            let doc = &p.doc;
            fields.push(("description", quote!(#doc)));
        }
        schema::render(&fields)
    });
    let required = params
        .iter()
        .filter(|p| !p.lowered.optional)
        .map(|p| &p.key);

    Ok(quote! {
        #function

        #(#cfgs)*
        #[doc = #struct_doc]
        #[derive(Debug, Clone, Default)]
        #vis struct #struct_name;

        #(#cfgs)*
        impl #struct_name {
            /// Create a new instance of this tool
            pub fn new() -> Self {
                Self
            }
        }

        #(#cfgs)*
        #[#support::async_trait]
        impl #krate::tools::Tool for #struct_name {
            fn name(&self) -> &str {
                #tool_name
            }

            fn description(&self) -> &str {
                #description
            }

            fn parameters_schema(&self) -> #support::serde_json::Value {
                // One `json!` per parameter: a single one for all of them hits the
                // compiler's recursion limit at a few dozen.
                #support::object_schema(
                    [#((#keys, #support::serde_json::json!(#schemas))),*],
                    &[#(#required),*],
                )
            }

            async fn execute(
                &self,
                #args: #support::serde_json::Value,
            ) -> #krate::Result<#support::serde_json::Value> {
                #[allow(unused_imports)]
                use #support::{DisplayError as _, PlainValue as _, SerializedError as _, TypedError as _};
                #[allow(unused_mut, unused_variables)]
                let mut #args = #support::arguments(#args)?;
                #(#decode)*
                (&&&&#support::Output::new(#fn_name(#(#pass),*) #await_)).tool_result()
            }
        }
    })
}

fn check_signature(function: &ItemFn) -> Result<()> {
    let sig = &function.sig;
    if let Some(FnArg::Receiver(receiver)) = sig.inputs.first() {
        return Err(Error::new_spanned(
            receiver,
            "#[tool] needs a free function. For a tool with state, implement \
             `praisonai::Tool` or use `FunctionTool` with a closure",
        ));
    }
    if sig.generics.type_params().next().is_some() || sig.generics.const_params().next().is_some() {
        return Err(Error::new_spanned(
            &sig.generics,
            "a tool cannot be generic: the model sends JSON for one concrete type",
        ));
    }
    if let Safety::Unsafe(unsafety) = &sig.safety {
        return Err(Error::new_spanned(
            unsafety,
            "a tool cannot be `unsafe`: the model cannot uphold its safety contract",
        ));
    }
    Ok(())
}

fn param(input: &mut FnArg) -> Result<Param> {
    let FnArg::Typed(input) = input else {
        return Err(Error::new_spanned(input, "unexpected `self`"));
    };
    let Pat::Ident(pat) = &*input.pat else {
        return Err(Error::new_spanned(
            &input.pat,
            "a tool parameter needs a plain name, which is what the model sees. \
             Destructure it inside the function",
        ));
    };
    let key = pat.ident.unraw().to_string();
    let lowered = schema::lower(&input.ty)?;
    let doc = doc_text(&input.attrs);
    // rustc rejects doc comments on parameters, so they must not be re-emitted.
    input.attrs.retain(|a| !a.path().is_ident("doc"));
    Ok(Param { key, doc, lowered })
}

/// The text of the doc comments, one line per comment line.
fn doc_text(attrs: &[Attribute]) -> String {
    let lines: Vec<String> = attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .filter_map(|attr| match &attr.meta {
            Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(ExprLit {
                    lit: Lit::Str(text),
                    ..
                }) => Some(text.value().trim().to_string()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    lines.join("\n").trim().to_string()
}

fn check_name(name: &str, span: Span) -> Result<()> {
    let valid = (1..=MAX_NAME_LEN).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
    if valid {
        return Ok(());
    }
    Err(Error::new(
        span,
        format!(
            "providers reject the tool name `{name}`: use 1 to {MAX_NAME_LEN} ASCII letters, \
             digits, `_` or `-`, for example with #[tool(name = \"...\")]"
        ),
    ))
}

/// `web_search` or `web-search` to `WebSearch`. The name is already checked.
fn type_name(name: &str) -> String {
    let mut out: String = name
        .split(['_', '-'])
        .filter_map(|word| {
            let mut chars = word.chars();
            chars
                .next()
                .map(|first| first.to_ascii_uppercase().to_string() + chars.as_str())
        })
        .collect();
    if out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error(attr: TokenStream, item: TokenStream) -> Error {
        expand(attr, item).expect_err("expansion should fail")
    }

    /// The source text an error points at.
    fn underlined(attr: &str, item: &str) -> (String, String) {
        let error = error(attr.parse().unwrap(), item.parse().unwrap());
        (
            error.span().source_text().unwrap_or_default(),
            error.to_string(),
        )
    }

    #[test]
    fn unknown_attribute_key_is_an_error_at_the_key() {
        let (at, message) = underlined(r#"descripton = "x""#, "fn f() {}");
        assert_eq!(at, "descripton");
        assert!(message.contains("expected `name`, `description` or `crate`"));
    }

    #[test]
    fn bad_attribute_values_are_errors() {
        for attr in [
            r#""just text""#,
            "name",
            "name = 3",
            r#"name = "a", name = "b""#,
        ] {
            error(
                attr.parse().unwrap(),
                quote!(
                    fn f() {}
                ),
            );
        }
    }

    #[test]
    fn names_providers_reject_are_errors() {
        let long = format!("name = {:?}", "a".repeat(65));
        for attr in [
            r#"name = "web search""#,
            r#"name = """#,
            r#"name = "søk""#,
            &long,
        ] {
            let (at, message) = underlined(attr, "fn f() {}");
            assert!(message.contains("providers reject"), "{message}");
            assert_eq!(at, attr.trim_start_matches("name = "));
        }
        error(
            TokenStream::new(),
            quote!(
                fn søk() {}
            ),
        );
    }

    #[test]
    fn any_accepted_name_makes_a_valid_struct_name() {
        for (name, expected) in [
            ("web_search", "WebSearchTool"),
            ("web-search", "WebSearchTool"),
            ("getWeather", "GetWeatherTool"),
            ("3d_print", "_3dPrintTool"),
            ("_", "Tool"),
        ] {
            let tokens = expand(
                quote!(name = #name),
                quote!(
                    fn f() {}
                ),
            )
            .unwrap();
            assert!(tokens.to_string().contains(&format!("struct {expected} ;")));
        }
    }

    #[test]
    fn unsupported_signatures_are_errors_at_the_cause() {
        for (item, at) in [
            ("fn f(&self) {}", "&self"),
            ("fn f((a, b): (i32, i32)) {}", "(a, b)"),
            ("fn f(_: i32) {}", "_"),
            ("fn f<T: Tr>(a: T) {}", "<T: Tr>"),
            ("fn f(a: impl Into<String>) {}", "impl Into<String>"),
            ("fn f(a: &mut Vec<u8>) {}", "&mut Vec<u8>"),
            ("fn f(a: Vec<&str>) {}", "Vec<&str>"),
            ("fn f<'a>(a: Cow<'a, str>) {}", "Cow<'a, str>"),
            ("unsafe fn f() {}", "unsafe"),
        ] {
            assert_eq!(underlined("", item).0, at, "{item}");
        }
        error(
            TokenStream::new(),
            quote!(
                struct NotAFunction;
            ),
        );
    }

    #[test]
    fn a_renamed_crate_is_used_everywhere() {
        let tokens = expand(
            quote!(crate = "::my_ai::core"),
            quote!(
                async fn f(a: &str, b: Option<u8>) {}
            ),
        )
        .unwrap()
        .to_string();
        assert!(tokens.contains(":: my_ai :: core :: tools :: Tool"));
        assert!(!tokens.contains("praisonai ::"));
    }
}
