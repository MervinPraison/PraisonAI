//! Images in a conversation, and the JSON form of a [`Message`] that has some.

use std::borrow::Cow;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{printable_url, Message, Role, ToolCall};
use crate::error::{Error, Result};

/// An image for a model: a web address, or the image itself.
///
/// ```rust,no_run
/// use praisonai::{ImageInput, Message};
///
/// # async fn demo() -> praisonai::Result<()> {
/// let photo = ImageInput::load("photo.jpg").await?;
/// let logo = ImageInput::url("https://example.com/logo.png")?;
/// let question = Message::user("Do these two show the same thing?").with_images([photo, logo]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct ImageInput {
    /// `http(s)://...` or `data:image/...;base64,...`
    url: String,
}

impl ImageInput {
    /// An image on the web, or a `data:` URI with an image in base64.
    ///
    /// The provider fetches a web address itself, so it must be public. Gemini
    /// does not; give it the image with [`load`](Self::load) or
    /// [`bytes`](Self::bytes).
    ///
    /// # Errors
    ///
    /// When it is neither an `http(s)` address nor an image in base64.
    pub fn url(url: impl Into<String>) -> Result<Self> {
        let url = url.into();
        let image = Self {
            url: url.trim().to_string(),
        };
        if image.data().is_some() {
            return Ok(image);
        }
        match reqwest::Url::parse(&image.url) {
            Ok(url) if matches!(url.scheme(), "http" | "https") => Ok(image),
            Ok(url) if url.scheme() == "data" => Err(Error::config(
                "a data: URI must hold an image in base64, as in data:image/png;base64,...",
            )),
            _ => Err(Error::config(
                "an image needs an http(s) URL or a data: URI; use ImageInput::load for a file",
            )),
        }
    }

    /// Media type and base64 text, unless this is a web address.
    pub(super) fn data(&self) -> Option<(&str, &str)> {
        let (head, data) = self.url.split_once(',')?;
        let (scheme, kind) = head.split_once(':')?;
        if !scheme.eq_ignore_ascii_case("data") {
            return None;
        }
        let mut fields = kind.split(';');
        let mime = fields.next().filter(|mime| mime.starts_with("image/"))?;
        fields.next_back().filter(|last| *last == "base64")?;
        Some((mime, data))
    }

    /// As it goes into a request that takes both forms.
    pub(super) fn as_url(&self) -> &str {
        &self.url
    }
}

/// Without the data, which is long, and without the query of a URL, which can
/// hold a signature.
impl fmt::Debug for ImageInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = match self.data() {
            Some((mime, data)) => format!("{mime}, {} base64 characters", data.len()),
            None => printable_url(&self.url),
        };
        f.debug_tuple("ImageInput").field(&shown).finish()
    }
}

/// A message as Chat Completions has it, which is also its JSON form everywhere
/// else: `content` is a list of parts only when there are images.
#[derive(Serialize, Deserialize)]
struct Wire<'a> {
    role: Role,
    content: Content<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Cow<'a, [ToolCall]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<Cow<'a, str>>,
}

#[derive(Serialize, Deserialize)]
#[serde(
    untagged,
    expecting = "content must be a text, or a list of text and image_url parts"
)]
enum Content<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<Part<'a>>),
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part<'a> {
    Text { text: Cow<'a, str> },
    ImageUrl { image_url: Address<'a> },
}

#[derive(Serialize, Deserialize)]
struct Address<'a> {
    url: Cow<'a, str>,
}

impl Serialize for Message {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let content = if self.images.is_empty() {
            Content::Text(self.content.as_str().into())
        } else {
            let text = Some(self.content.as_str()).filter(|text| !text.trim().is_empty());
            let text = text.map(|text| Part::Text { text: text.into() });
            let images = self.images.iter().map(|image| Part::ImageUrl {
                image_url: Address {
                    url: image.as_url().into(),
                },
            });
            Content::Parts(text.into_iter().chain(images).collect())
        };
        Wire {
            role: self.role,
            content,
            tool_call_id: self.tool_call_id.as_deref().map(Cow::from),
            tool_calls: self.tool_calls.as_deref().map(Cow::from),
            reasoning_content: self.reasoning_content.as_deref().map(Cow::from),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Message {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let wire = Wire::deserialize(deserializer)?;
        let mut images = Vec::new();
        let content = match wire.content {
            Content::Text(text) => text.into_owned(),
            Content::Parts(parts) => {
                let mut texts = Vec::new();
                for part in parts {
                    match part {
                        Part::Text { text } => texts.push(text.into_owned()),
                        Part::ImageUrl { image_url } => images.push(
                            ImageInput::url(image_url.url).map_err(serde::de::Error::custom)?,
                        ),
                    }
                }
                texts.join("\n")
            }
        };
        Ok(Self {
            role: wire.role,
            content,
            tool_call_id: wire.tool_call_id.map(Cow::into_owned),
            tool_calls: wire.tool_calls.map(Cow::into_owned),
            reasoning_content: wire.reasoning_content.map(Cow::into_owned),
            images,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const DATA: &str = "data:image/png;base64,iVBORw0KGgo=";

    #[test]
    fn an_image_is_a_web_address_or_image_data() {
        for url in [
            "https://example.com/a",
            " http://localhost/a.png ",
            DATA,
            "DATA:image/jpeg;name=x;base64,AA==",
        ] {
            assert!(ImageInput::url(url).is_ok(), "{url}");
        }
        for url in [
            "",
            "photo.png",
            "file:///etc/passwd",
            "data:image/png,plain",
            "data:application/pdf;base64,AA==",
            "data:text/html;base64,AA==",
            "gs://bucket/a.png",
        ] {
            assert!(ImageInput::url(url).is_err(), "{url}");
        }
        let image = ImageInput::url(DATA).unwrap();
        assert_eq!(image.data(), Some(("image/png", "iVBORw0KGgo=")));
    }

    #[test]
    fn debug_output_shows_neither_data_nor_signatures() {
        let images = [
            ImageInput::url(DATA).unwrap(),
            ImageInput::url("https://example.com/a.png?signature=SECRET").unwrap(),
        ];
        let shown = format!("{:?}", Message::user("Look").with_images(images));
        assert!(
            !shown.contains("iVBOR") && !shown.contains("SECRET"),
            "{shown}"
        );
        assert!(shown.contains("image/png") && shown.contains("example.com/a.png"));
    }

    #[test]
    fn only_a_message_with_images_has_a_list_as_content() {
        let text = Message::user("Hi");
        assert_eq!(
            serde_json::to_string(&text).unwrap(),
            r#"{"role":"user","content":"Hi"}"#
        );
        let mut asked = Message::assistant("");
        asked.tool_calls = Some(vec![ToolCall::new("1", "add", "{}")]);
        asked.reasoning_content = Some("because".into());
        assert_eq!(
            serde_json::to_string(&asked).unwrap(),
            concat!(
                r#"{"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","#,
                r#""function":{"name":"add","arguments":"{}"}}],"reasoning_content":"because"}"#
            )
        );

        let image = ImageInput::url(DATA).unwrap();
        let seen = Message::user("What is this?").with_images([image.clone()]);
        let json = serde_json::to_value(&seen).unwrap();
        let picture = json!({"type": "image_url", "image_url": {"url": DATA}});
        assert_eq!(
            json,
            json!({"role": "user", "content": [
                {"type": "text", "text": "What is this?"}, picture]})
        );
        let read: Message = serde_json::from_value(json).unwrap();
        assert_eq!(read.content, "What is this?");
        assert_eq!(read.images, std::slice::from_ref(&image));
        // Billed by its size in pixels, not by the length of the data.
        let tokens = crate::context::estimate_message_tokens(&seen);
        assert!((1_000..1_100).contains(&tokens), "{tokens}");

        // Blank text is left out: some servers refuse it.
        let alone = Message::user(" ").with_images([image]);
        assert_eq!(
            serde_json::to_value(alone).unwrap()["content"],
            json!([picture])
        );
        for bad in [
            json!({"role": "user", "content": [{"type": "input_audio"}]}),
            json!({"role": "user", "content": null}),
            json!({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "file:///x"}}]}),
        ] {
            assert!(
                serde_json::from_value::<Message>(bad.clone()).is_err(),
                "{bad}"
            );
        }
    }
}
