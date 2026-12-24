//! Rust types to JSON Schema and to the owned types arguments decode into.

use proc_macro2::{TokenStream, TokenTree};
use quote::quote;
use syn::spanned::Spanned;
use syn::{Error, GenericArgument, PathArguments, Result, Type};

/// The keywords of a schema object, with their values as `json!` tokens.
pub(crate) type Schema = Vec<(&'static str, TokenStream)>;

/// Render a schema as `json!` tokens.
pub(crate) fn render(schema: &Schema) -> TokenStream {
    let keys = schema.iter().map(|(key, _)| key);
    let values = schema.iter().map(|(_, value)| value);
    quote!({ #(#keys: #values),* })
}

/// JSON Schema for a Rust type.
///
/// A macro sees names, not definitions, so a user type gets the empty schema
/// (any value): it may be a struct, an enum or a newtype, and claiming
/// `object` would make models send the wrong thing for the last two.
pub(crate) fn schema(ty: &Type) -> Schema {
    let of = |name: &str| vec![("type", quote!(#name))];
    match ty {
        Type::Group(t) => schema(&t.elem),
        Type::Paren(t) => schema(&t.elem),
        Type::Slice(t) => array(&t.elem),
        Type::Array(t) => {
            let len = &t.len;
            let mut fields = array(&t.elem);
            fields.push(("minItems", quote!((#len))));
            fields.push(("maxItems", quote!((#len))));
            fields
        }
        Type::Tuple(t) if !t.elems.is_empty() => {
            let len = t.elems.len();
            vec![
                ("type", quote!("array")),
                ("items", quote!({})),
                ("minItems", quote!(#len)),
                ("maxItems", quote!(#len)),
            ]
        }
        Type::Path(_) => {
            let Some((name, args)) = last_segment(ty) else {
                return Vec::new();
            };
            match (name.as_str(), args.as_slice()) {
                ("String" | "str" | "char" | "PathBuf", _) => of("string"),
                ("bool", _) => of("boolean"),
                ("f32" | "f64", _) => of("number"),
                ("i8" | "i16" | "i32" | "i64" | "i128" | "isize", _) => of("integer"),
                ("u8" | "u16" | "u32" | "u64" | "u128" | "usize", _) => {
                    let mut fields = of("integer");
                    fields.push(("minimum", quote!(0)));
                    fields
                }
                ("Vec" | "VecDeque" | "HashSet" | "BTreeSet", [item, ..]) => array(item),
                ("HashMap" | "BTreeMap", [_, value, ..]) => {
                    let value = render(&schema(value));
                    vec![("type", quote!("object")), ("additionalProperties", value)]
                }
                // serde_json's object type.
                ("Map", _) => of("object"),
                ("Box", [inner]) => schema(inner),
                ("Option", [inner]) => {
                    let inner = render(&schema(inner));
                    vec![("anyOf", quote!([#inner, { "type": "null" }]))]
                }
                _ => Vec::new(),
            }
        }
        _ => Vec::new(),
    }
}

fn array(item: &Type) -> Schema {
    let items = render(&schema(item));
    vec![("type", quote!("array")), ("items", items)]
}

/// The final name of a path type and its type arguments: `a::b::Vec<T>` gives
/// `("Vec", [T])`.
fn last_segment(ty: &Type) -> Option<(String, Vec<&Type>)> {
    let Type::Path(path) = ty else { return None };
    let segment = path.path.segments.last()?;
    let args = match &segment.arguments {
        PathArguments::AngleBracketed(args) => args
            .args
            .iter()
            .filter_map(|arg| match arg {
                GenericArgument::Type(ty) => Some(ty),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    Some((segment.ident.to_string(), args))
}

/// How one argument is decoded and handed to the function.
#[derive(Debug)]
pub(crate) struct Lowered {
    /// Whether the caller may leave the argument out (`Option<T>`).
    pub optional: bool,
    /// Owned type to deserialize, without the `Option`.
    pub decode: TokenStream,
    /// Turns the decoded variable into what the function takes.
    pub pass: Pass,
    /// Schema of the argument, without the `Option`.
    pub schema: Schema,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Pass {
    /// `x`
    Value,
    /// `&x`
    Ref,
    /// `x.as_deref()`, for `Option<&str>` and `Option<&[T]>`
    AsDeref,
    /// `x.as_ref()`, for `Option<&T>`
    AsRef,
}

/// Work out how to decode an argument of this type.
pub(crate) fn lower(ty: &Type) -> Result<Lowered> {
    let ty = peel(ty);
    if let Some((name, args)) = last_segment(ty) {
        if let ("Option", [inner]) = (name.as_str(), args.as_slice()) {
            let (decode, schema, borrowed) = owned(peel(inner))?;
            return Ok(Lowered {
                optional: true,
                decode,
                schema,
                pass: match borrowed {
                    None => Pass::Value,
                    Some(Borrowed::Unsized) => Pass::AsDeref,
                    Some(Borrowed::Sized) => Pass::AsRef,
                },
            });
        }
    }
    let (decode, schema, borrowed) = owned(ty)?;
    Ok(Lowered {
        optional: false,
        decode,
        schema,
        pass: if borrowed.is_some() {
            Pass::Ref
        } else {
            Pass::Value
        },
    })
}

enum Borrowed {
    /// `&str`, `&[T]`: decoded as `String`, `Vec<T>`.
    Unsized,
    /// `&T`
    Sized,
}

/// The owned type behind `ty`, its schema, and whether it was behind a `&`.
fn owned(ty: &Type) -> Result<(TokenStream, Schema, Option<Borrowed>)> {
    let Type::Reference(reference) = ty else {
        reject_unsupported(ty)?;
        return Ok((quote!(#ty), schema(ty), None));
    };
    if reference.mutability.is_some() {
        return Err(Error::new_spanned(
            ty,
            "a tool cannot take `&mut`: the model never sees the change. \
             Take the value and return the result",
        ));
    }
    let target = peel(&reference.elem);
    reject_unsupported(target)?;
    let (decode, borrowed) = match target {
        Type::Slice(slice) => {
            let item = &slice.elem;
            (quote!(::std::vec::Vec<#item>), Borrowed::Unsized)
        }
        Type::Path(path) if path.path.is_ident("str") => {
            (quote!(::std::string::String), Borrowed::Unsized)
        }
        _ => (quote!(#target), Borrowed::Sized),
    };
    Ok((decode, schema(target), Some(borrowed)))
}

fn reject_unsupported(ty: &Type) -> Result<()> {
    if matches!(ty, Type::ImplTrait(_) | Type::TraitObject(_)) {
        return Err(Error::new(
            ty.span(),
            "a tool parameter needs a concrete type that implements `Deserialize`",
        ));
    }
    if borrows(quote!(#ty)) {
        return Err(Error::new_spanned(
            ty,
            "arguments are decoded into owned values: use `String` or `Vec<T>` here \
             (only `&str`, `&[T]`, `&T` and `Option` of those may be borrowed)",
        ));
    }
    Ok(())
}

/// Whether the type mentions a reference or a lifetime.
fn borrows(tokens: TokenStream) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Punct(p) => matches!(p.as_char(), '&' | '\''),
        TokenTree::Group(g) => borrows(g.stream()),
        _ => false,
    })
}

/// Strip parentheses and the invisible groups `macro_rules!` adds.
fn peel(ty: &Type) -> &Type {
    match ty {
        Type::Group(t) => peel(&t.elem),
        Type::Paren(t) => peel(&t.elem),
        _ => ty,
    }
}
