//! Native Rust tokenizer and chat-template runtime loading directly from RIF 1.1
//! auxiliary sections (`0x10`, `0x11`, `0x12`) with zero Python or llama.cpp dependency.
#![forbid(unsafe_code)]

mod bpe;
mod bundle;
mod byte_level;
mod chat;
mod ggtk;
mod hf;
pub mod nfc;

pub use bpe::AddedToken;
pub use bundle::{GgtkBundle, GgtkValue, HfasBundle, MAX_SECTION_BYTES};
pub use byte_level::Utf8StreamBuffer;
pub use chat::{ChatMessage, ChatTemplate, ChatTemplateSource};

use bpe::BpeEngine;
use engine_format::{
    Error as FormatError, RifReader, CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER,
};
use std::io::{Read, Seek};

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error("RIF artifact does not contain a tokenizer section (0x10)")]
    MissingTokenizerSection,
    #[error("malformed tokenizer asset: {0}")]
    MalformedAsset(String),
    #[error("unsupported tokenizer configuration: {0}")]
    Unsupported(String),
    #[error("tokenizer metadata validation failed: {0}")]
    Validation(String),
    #[error("tokenizer resource limit exceeded: {0}")]
    Limit(String),
    #[error("tokenization failed: {0}")]
    Encoding(String),
    #[error("token id {token_id} out of bounds for vocabulary size {vocab_size}")]
    TokenOutOfRange { token_id: u32, vocab_size: usize },
    #[error("chat template error: {0}")]
    ChatTemplate(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Qualified tokenizer execution profile resolved from RIF section `0x10`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerProfile {
    /// Hugging Face `HFAS` v1 bundle (`tokenizer.json` ByteLevel BPE).
    HuggingFaceBpe,
    /// GGUF `GGTK` v1 bundle (`tokenizer.ggml.model == "gpt2"` with qualified `pre`).
    GgtkGpt2Bpe { pre_type: String },
}

/// Validated special token IDs cross-checked against RIF model metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpecialTokens {
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
}

/// Native tokenizer loaded and validated directly from a RIF 1.1 artifact.
#[derive(Debug)]
pub struct Tokenizer {
    engine: BpeEngine,
    profile: TokenizerProfile,
    special_tokens: SpecialTokens,
    chat_template: Option<ChatTemplate>,
    add_bos_by_default: bool,
}

impl Tokenizer {
    /// Load and validate tokenizer, chat template, and generation-default sections
    /// directly from a validated [`RifReader`].
    pub fn from_rif<S: Read + Seek>(reader: &mut RifReader<S>) -> Result<Self> {
        let model_vocab_size = resolve_model_vocab_size(reader)?;

        let tok_bytes = read_optional_section(reader, TOKENIZER)?
            .ok_or(TokenizerError::MissingTokenizerSection)?;
        if tok_bytes.len() < 4 {
            return Err(TokenizerError::MalformedAsset(
                "tokenizer section (0x10) shorter than 4-byte magic".into(),
            ));
        }

        let chat_bytes = read_optional_section(reader, CHAT_TEMPLATES)?;
        let gen_bytes = read_optional_section(reader, GENERATION_DEFAULTS)?;

        match &tok_bytes[..4] {
            b"HFAS" => {
                let tok_bundle = HfasBundle::parse(&tok_bytes)?;
                let chat_bundle = chat_bytes.as_deref().map(HfasBundle::parse).transpose()?;
                let loaded = hf::load_hf(
                    &tok_bundle,
                    chat_bundle.as_ref(),
                    gen_bytes.as_deref(),
                    reader.index(),
                    model_vocab_size,
                )?;
                Ok(Self {
                    engine: loaded.engine,
                    profile: loaded.profile,
                    special_tokens: loaded.special_tokens,
                    chat_template: loaded.chat_template,
                    add_bos_by_default: loaded.add_bos_by_default,
                })
            }
            b"GGTK" => {
                let ggtk_bundle = GgtkBundle::parse(&tok_bytes)?;
                let loaded = ggtk::load_ggtk(&ggtk_bundle, model_vocab_size)?;
                Ok(Self {
                    engine: loaded.engine,
                    profile: loaded.profile,
                    special_tokens: loaded.special_tokens,
                    chat_template: loaded.chat_template,
                    add_bos_by_default: loaded.add_bos_by_default,
                })
            }
            magic => Err(TokenizerError::Unsupported(format!(
                "unrecognized tokenizer section magic {magic:?}; expected HFAS or GGTK"
            ))),
        }
    }

    pub fn profile(&self) -> &TokenizerProfile {
        &self.profile
    }

    pub fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }

    /// Number of active vocabulary IDs defined by the tokenizer (`<= vocab_size()`
    /// when the model pads its embedding matrix for hardware alignment).
    pub fn active_vocab_size(&self) -> usize {
        self.engine.active_vocab_size()
    }

    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.special_tokens
    }

    pub fn chat_template(&self) -> Option<&ChatTemplate> {
        self.chat_template.as_ref()
    }

    pub fn add_bos_by_default(&self) -> bool {
        self.add_bos_by_default
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.engine.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.engine.id_to_token(id)
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        self.engine.is_special(id)
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        self.engine.added_tokens()
    }

    /// Encode raw text into token IDs.
    ///
    /// When `add_special_tokens` is `true`, applies the tokenizer's configured
    /// post-processor (such as prepending `<bos>` when configured).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.engine.encode(text, add_special_tokens)
    }

    /// Encode a raw completion prompt with optional explicit BOS override:
    /// - `None`: follow tokenizer metadata (`add_special_tokens = true`, which
    ///   prepends BOS only when the model's post-processor / `add_bos_token` requests it).
    /// - `Some(true)`: encode without post-processor, then prepend `bos_token_id`
    ///   (errors if the tokenizer has no `bos_token_id`).
    /// - `Some(false)`: encode with `add_special_tokens = false` (no automatic BOS).
    pub fn encode_prompt(&self, prompt: &str, force_bos: Option<bool>) -> Result<Vec<u32>> {
        match force_bos {
            None => self.encode(prompt, true),
            Some(false) => self.encode(prompt, false),
            Some(true) => {
                let bos = self.special_tokens.bos_token_id.ok_or_else(|| {
                    TokenizerError::Validation(
                        "requested --add-bos, but model tokenizer defines no bos_token_id".into(),
                    )
                })?;
                let mut ids = self.encode(prompt, false)?;
                if ids.first().copied() != Some(bos) {
                    ids.insert(0, bos);
                }
                Ok(ids)
            }
        }
    }

    /// Render a chat prompt using the model's embedded chat template.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let tmpl = self.chat_template.as_ref().ok_or_else(|| {
            TokenizerError::ChatTemplate(
                "model RIF artifact does not define a chat template; use raw prompt mode".into(),
            )
        })?;
        tmpl.render(messages, add_generation_prompt)
    }

    /// Render a chat prompt and encode it with `add_special_tokens = false`
    /// (preserving template-emitted special tokens without duplicating BOS).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<(String, Vec<u32>)> {
        let rendered = self.apply_chat_template(messages, add_generation_prompt)?;
        let ids = self.encode(&rendered, false)?;
        Ok((rendered, ids))
    }

    /// Decode a full token ID sequence into UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.engine.decode(ids, skip_special_tokens)
    }

    /// Create an incremental UTF-8-safe streaming decoder.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        StreamDecoder {
            engine: &self.engine,
            skip_special_tokens,
            utf8: Utf8StreamBuffer::new(),
            scratch: Vec::with_capacity(16),
        }
    }
}

/// Stateful token-by-token decoder that holds incomplete multi-byte UTF-8
/// sequences across token boundaries so incremental output is always valid UTF-8.
pub struct StreamDecoder<'a> {
    engine: &'a BpeEngine,
    skip_special_tokens: bool,
    utf8: Utf8StreamBuffer,
    scratch: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    /// Push one generated token ID and return any newly completed valid UTF-8 text.
    pub fn push(&mut self, token_id: u32) -> Result<String> {
        self.scratch.clear();
        self.engine
            .decode_token_to_bytes(token_id, self.skip_special_tokens, &mut self.scratch)?;
        if self.scratch.is_empty() {
            return Ok(String::new());
        }
        Ok(self.utf8.push_bytes(&self.scratch))
    }

    /// Flush any incomplete trailing UTF-8 bytes at end-of-generation.
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }
}

fn resolve_model_vocab_size<S: Read + Seek>(reader: &RifReader<S>) -> Result<usize> {
    let index = reader.index();
    let cfg = &index.metadata().configuration;
    let vocab_u64 = cfg
        .get("vocab_size")
        .and_then(serde_json::Value::as_u64)
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            TokenizerError::Validation(
                "RIF model metadata missing positive integer configuration.vocab_size".into(),
            )
        })?;
    let vocab_size = usize::try_from(vocab_u64).map_err(|_| {
        TokenizerError::Validation(format!("model vocab_size {vocab_u64} exceeds usize"))
    })?;
    if let Some(emb) = index.tensor_by_name("token_embedding.weight") {
        if emb.shape.first().copied() != Some(vocab_u64) {
            return Err(TokenizerError::Validation(format!(
                "configuration.vocab_size ({vocab_u64}) disagrees with token_embedding.weight shape {:?}",
                emb.shape
            )));
        }
    }
    Ok(vocab_size)
}

fn read_optional_section<S: Read + Seek>(
    reader: &mut RifReader<S>,
    section_id: u32,
) -> Result<Option<Vec<u8>>> {
    let Some(section_len) = reader
        .index()
        .sections()
        .iter()
        .find(|s| s.id == section_id)
        .map(|s| s.len)
    else {
        return Ok(None);
    };
    let len = usize::try_from(section_len).map_err(|_| {
        TokenizerError::Limit(format!(
            "section {section_id:#x} length {section_len} exceeds usize",
        ))
    })?;
    if len > MAX_SECTION_BYTES {
        return Err(TokenizerError::Limit(format!(
            "section {section_id:#x} ({len} bytes) exceeds maximum auxiliary section budget ({MAX_SECTION_BYTES} bytes)"
        )));
    }
    let mut bytes = Vec::with_capacity(len);
    let copied = reader.copy_section(section_id, &mut bytes)?;
    if copied != section_len || bytes.len() != len {
        return Err(TokenizerError::MalformedAsset(format!(
            "short read for section {section_id:#x}: got {} of {section_len} bytes",
            bytes.len(),
        )));
    }
    Ok(Some(bytes))
}
