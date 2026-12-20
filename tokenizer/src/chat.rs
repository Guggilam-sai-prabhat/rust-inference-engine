//! Chat template formatting via fuel-bounded MiniJinja with explicit rejection
//! of unsupported template behavior.

use crate::{Result, TokenizerError};
use minijinja::{Environment, Error as JinjaError, ErrorKind, Value};
use serde::Serialize;

const TEMPLATE_FUEL_LIMIT: u64 = 200_000;

/// A single conversational turn passed to a model's chat template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Origin of a chat template within a RIF 1.1 artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTemplateSource {
    /// RIF section `0x11` (`chat_template.jinja`).
    ChatSectionFile(String),
    /// Embedded `chat_template` field in `tokenizer_config.json` (section `0x10`).
    TokenizerConfig,
    /// Embedded `tokenizer.chat_template` key in `GGTK` (section `0x10`).
    GgtkMetadata,
}

/// Validated Jinja2 chat template bound to a model's special tokens.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    source: ChatTemplateSource,
    template: String,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

impl ChatTemplate {
    pub fn new(
        source: ChatTemplateSource,
        template: String,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Result<Self> {
        if template.trim().is_empty() {
            return Err(TokenizerError::ChatTemplate(
                "chat template must not be empty".into(),
            ));
        }
        // Validate template syntax eagerly at load time so malformed templates fail fast.
        let mut env = build_env();
        env.add_template("chat", &template).map_err(|err| {
            TokenizerError::ChatTemplate(format!("failed to compile chat template: {err}"))
        })?;
        Ok(Self {
            source,
            template,
            bos_token,
            eos_token,
        })
    }

    pub fn source(&self) -> &ChatTemplateSource {
        &self.source
    }

    pub fn raw_template(&self) -> &str {
        &self.template
    }

    /// Render `messages` into a prompt string using the compiled chat template.
    ///
    /// Preserves exact role and special-token strings; callers should encode the
    /// rendered prompt with `add_special_tokens = false` so template-emitted BOS
    /// tokens are not duplicated.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        if messages.is_empty() {
            return Err(TokenizerError::ChatTemplate(
                "chat formatting requires at least one message".into(),
            ));
        }
        for (idx, msg) in messages.iter().enumerate() {
            if msg.role.trim().is_empty() {
                return Err(TokenizerError::ChatTemplate(format!(
                    "chat message {idx} has an empty role"
                )));
            }
        }

        let mut env = build_env();
        env.add_template("chat", &self.template).map_err(|err| {
            TokenizerError::ChatTemplate(format!("failed to compile chat template: {err}"))
        })?;
        let tmpl = env.get_template("chat").map_err(|err| {
            TokenizerError::ChatTemplate(format!("failed to retrieve chat template: {err}"))
        })?;

        let msg_values: Vec<Value> = messages
            .iter()
            .map(|m| {
                Value::from_pairs([
                    ("role", Value::from(m.role.as_str())),
                    ("content", Value::from(m.content.as_str())),
                ])
            })
            .collect();
        let ctx = minijinja::context! {
            messages => Value::from(msg_values),
            add_generation_prompt => add_generation_prompt,
            bos_token => self.bos_token.as_deref().unwrap_or(""),
            eos_token => self.eos_token.as_deref().unwrap_or(""),
        };

        tmpl.render(ctx).map_err(|err| {
            TokenizerError::ChatTemplate(format!("chat template rendering failed: {err}"))
        })
    }
}

fn build_env() -> Environment<'static> {
    let mut env = Environment::new();
    env.set_fuel(Some(TEMPLATE_FUEL_LIMIT));
    env.add_function("raise_exception", raise_exception);
    env.set_unknown_method_callback(py_compat_method);
    env
}

fn raise_exception(message: String) -> std::result::Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, message))
}

fn py_compat_method(
    _state: &mut minijinja::State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, JinjaError> {
    match method {
        "get" => {
            let key = args.first().ok_or_else(|| {
                JinjaError::new(ErrorKind::MissingArgument, "get() requires a key argument")
            })?;
            let default = args.get(1).cloned().unwrap_or(Value::UNDEFINED);
            let found = value.get_item(key)?;
            if found.is_undefined() {
                Ok(if default.is_undefined() {
                    Value::from(())
                } else {
                    default
                })
            } else {
                Ok(found)
            }
        }
        "strip" => {
            let s = value.as_str().ok_or_else(|| {
                JinjaError::new(ErrorKind::InvalidOperation, "strip() requires a string")
            })?;
            let out = match args.first().and_then(Value::as_str) {
                Some(chars) => s.trim_matches(|c| chars.contains(c)),
                None => s.trim(),
            };
            Ok(Value::from(out))
        }
        "lstrip" => {
            let s = value.as_str().ok_or_else(|| {
                JinjaError::new(ErrorKind::InvalidOperation, "lstrip() requires a string")
            })?;
            let out = match args.first().and_then(Value::as_str) {
                Some(chars) => s.trim_start_matches(|c| chars.contains(c)),
                None => s.trim_start(),
            };
            Ok(Value::from(out))
        }
        "rstrip" => {
            let s = value.as_str().ok_or_else(|| {
                JinjaError::new(ErrorKind::InvalidOperation, "rstrip() requires a string")
            })?;
            let out = match args.first().and_then(Value::as_str) {
                Some(chars) => s.trim_end_matches(|c| chars.contains(c)),
                None => s.trim_end(),
            };
            Ok(Value::from(out))
        }
        "startswith" => {
            let s = value.as_str().ok_or_else(|| {
                JinjaError::new(
                    ErrorKind::InvalidOperation,
                    "startswith() requires a string",
                )
            })?;
            let prefix = args.first().and_then(Value::as_str).ok_or_else(|| {
                JinjaError::new(
                    ErrorKind::InvalidOperation,
                    "startswith() requires a string prefix",
                )
            })?;
            Ok(Value::from(s.starts_with(prefix)))
        }
        "endswith" => {
            let s = value.as_str().ok_or_else(|| {
                JinjaError::new(ErrorKind::InvalidOperation, "endswith() requires a string")
            })?;
            let suffix = args.first().and_then(Value::as_str).ok_or_else(|| {
                JinjaError::new(
                    ErrorKind::InvalidOperation,
                    "endswith() requires a string suffix",
                )
            })?;
            Ok(Value::from(s.ends_with(suffix)))
        }
        _ => Err(JinjaError::new(
            ErrorKind::UnknownMethod,
            format!("unsupported template method {method:?}"),
        )),
    }
}
