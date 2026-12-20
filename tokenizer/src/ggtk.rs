//! Loader and validator for GGUF `GGTK` v1 tokenizer sections.
//!
//! Only explicitly qualified GGUF tokenizer profiles are executable:
//! - `tokenizer.ggml.model == "gpt2"` (ByteLevel BPE) with `tokenizer.ggml.pre` in
//!   `{"smollm", "gpt-2", "gpt2", "default", "llama3", "llama-bpe"}` (or omitted,
//!   defaulting to standard GPT-2 ByteLevel regex).
//!
//! All other GGUF tokenizer families (such as `tokenizer.ggml.model == "llama"`
//! SentencePiece, `"t5"`, `"rwkv"`, `"bert"`) and unrecognized `pre` types are
//! rejected explicitly with a descriptive diagnostic.

use crate::bpe::{
    AddedToken, BpeEngine, PostProcessor, PreTokenizerStep, SplitBehavior, LLAMA3_REGEX,
};
use crate::bundle::{GgtkBundle, GgtkValue};
use crate::chat::{ChatTemplate, ChatTemplateSource};
use crate::{Result, SpecialTokens, TokenizerError, TokenizerProfile};
use fancy_regex::Regex;
use std::collections::HashMap;

const GGUF_TOKEN_TYPE_CONTROL: i32 = 3;
const GGUF_TOKEN_TYPE_USER_DEFINED: i32 = 4;

pub struct LoadedGgtk {
    pub engine: BpeEngine,
    pub profile: TokenizerProfile,
    pub special_tokens: SpecialTokens,
    pub chat_template: Option<ChatTemplate>,
    pub add_bos_by_default: bool,
}

pub fn load_ggtk(bundle: &GgtkBundle, model_vocab_size: usize) -> Result<LoadedGgtk> {
    let ggml_model = bundle.get_string("tokenizer.ggml.model")?.ok_or_else(|| {
        TokenizerError::MalformedAsset("GGTK bundle missing required tokenizer.ggml.model".into())
    })?;
    if ggml_model != "gpt2" {
        return Err(TokenizerError::Unsupported(format!(
            "unsupported GGUF tokenizer.ggml.model {ggml_model:?}; only qualified \"gpt2\" ByteLevel BPE profiles are executable in Runtime 2"
        )));
    }

    let pre_name = bundle
        .get_string("tokenizer.ggml.pre")?
        .unwrap_or("default");
    let add_prefix_space = bundle
        .get_bool("tokenizer.ggml.add_space_prefix")?
        .unwrap_or(false);

    let pre_tokenizer = match pre_name {
        "smollm" => vec![
            PreTokenizerStep::Digits {
                individual_digits: true,
            },
            PreTokenizerStep::ByteLevel {
                add_prefix_space,
                use_regex: true,
            },
        ],
        "gpt-2" | "gpt2" | "default" => vec![PreTokenizerStep::ByteLevel {
            add_prefix_space,
            use_regex: true,
        }],
        "llama3" | "llama-bpe" => {
            let regex = Regex::new(LLAMA3_REGEX).expect("valid static LLAMA3_REGEX");
            vec![
                PreTokenizerStep::SplitRegex {
                    regex,
                    behavior: SplitBehavior::Isolated,
                    invert: false,
                },
                PreTokenizerStep::ByteLevel {
                    add_prefix_space: false,
                    use_regex: false,
                },
            ]
        }
        other => {
            return Err(TokenizerError::Unsupported(format!(
                "unsupported GGUF tokenizer.ggml.pre {other:?}; qualified profiles are \"smollm\", \"gpt-2\"/\"default\", and \"llama3\"/\"llama-bpe\""
            )));
        }
    };

    let tokens = match bundle.entries.get("tokenizer.ggml.tokens") {
        Some(GgtkValue::StringArray(arr)) => arr.clone(),
        Some(_) => {
            return Err(TokenizerError::MalformedAsset(
                "GGTK tokenizer.ggml.tokens must be a string array".into(),
            ));
        }
        None => {
            return Err(TokenizerError::MalformedAsset(
                "GGTK bundle missing required tokenizer.ggml.tokens".into(),
            ));
        }
    };
    if tokens.len() != model_vocab_size {
        return Err(TokenizerError::Validation(format!(
            "GGTK tokenizer.ggml.tokens length ({}) does not match model vocab_size ({model_vocab_size})",
            tokens.len()
        )));
    }

    let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
    for (idx, tok) in tokens.iter().enumerate() {
        let id = u32::try_from(idx)
            .map_err(|_| TokenizerError::Validation("GGTK vocabulary index exceeds u32".into()))?;
        // Preserve the first ID if a GGUF table ever contains duplicate unused strings.
        token_to_id.entry(tok.clone()).or_insert(id);
    }

    let raw_merges = match bundle.entries.get("tokenizer.ggml.merges") {
        Some(GgtkValue::StringArray(arr)) => arr,
        Some(_) => {
            return Err(TokenizerError::MalformedAsset(
                "GGTK tokenizer.ggml.merges must be a string array".into(),
            ));
        }
        None => {
            return Err(TokenizerError::Unsupported(
                "GGTK gpt2 tokenizer missing required tokenizer.ggml.merges".into(),
            ));
        }
    };

    let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(raw_merges.len());
    for (rank, entry) in raw_merges.iter().enumerate() {
        let mut parts = entry.split(' ');
        let left = parts.next().ok_or_else(|| {
            TokenizerError::MalformedAsset(format!("malformed GGTK merge at rank {rank}"))
        })?;
        let right = parts.next().ok_or_else(|| {
            TokenizerError::MalformedAsset(format!(
                "GGTK merge {entry:?} at rank {rank} missing second token"
            ))
        })?;
        if parts.next().is_some() {
            return Err(TokenizerError::MalformedAsset(format!(
                "GGTK merge {entry:?} at rank {rank} contains extra spaces"
            )));
        }
        let &left_id = token_to_id.get(left).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "GGTK merge rank {rank} references unknown left token {left:?}"
            ))
        })?;
        let &right_id = token_to_id.get(right).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "GGTK merge rank {rank} references unknown right token {right:?}"
            ))
        })?;
        let mut combined = String::with_capacity(left.len() + right.len());
        combined.push_str(left);
        combined.push_str(right);
        let &merged_id = token_to_id.get(&combined).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "GGTK merge rank {rank} produces unknown token {combined:?}"
            ))
        })?;
        merges
            .entry((left_id, right_id))
            .or_insert((rank as u32, merged_id));
    }

    // Build added/special tokens from tokenizer.ggml.token_type.
    let mut added_tokens = Vec::new();
    if let Some(tt_val) = bundle.entries.get("tokenizer.ggml.token_type") {
        let types = match tt_val {
            GgtkValue::I32Array(arr) => arr,
            _ => {
                return Err(TokenizerError::MalformedAsset(
                    "GGTK tokenizer.ggml.token_type must be an i32 array".into(),
                ));
            }
        };
        if types.len() != model_vocab_size {
            return Err(TokenizerError::Validation(format!(
                "GGTK tokenizer.ggml.token_type length ({}) does not match vocab_size ({model_vocab_size})",
                types.len()
            )));
        }
        for (idx, &tt) in types.iter().enumerate() {
            if tt == GGUF_TOKEN_TYPE_CONTROL || tt == GGUF_TOKEN_TYPE_USER_DEFINED {
                added_tokens.push(AddedToken {
                    id: idx as u32,
                    content: tokens[idx].clone(),
                    single_word: false,
                    lstrip: false,
                    rstrip: false,
                    normalized: false,
                    special: tt == GGUF_TOKEN_TYPE_CONTROL,
                });
            }
        }
    }

    let check_id = |key: &str| -> Result<Option<u32>> {
        let Some(id) = bundle.get_u32(key)? else {
            return Ok(None);
        };
        if id as usize >= model_vocab_size {
            return Err(TokenizerError::Validation(format!(
                "GGTK {key} ({id}) is out of bounds for vocab_size {model_vocab_size}"
            )));
        }
        Ok(Some(id))
    };

    let bos_token_id = check_id("tokenizer.ggml.bos_token_id")?;
    let eos_primary = check_id("tokenizer.ggml.eos_token_id")?;
    let eot_token_id = check_id("tokenizer.ggml.eot_token_id")?;
    let unk_token_id = check_id("tokenizer.ggml.unknown_token_id")?;
    let pad_token_id = check_id("tokenizer.ggml.padding_token_id")?;

    let mut eos_token_ids = Vec::new();
    if let Some(id) = eos_primary {
        eos_token_ids.push(id);
    }
    if let Some(id) = eot_token_id {
        if !eos_token_ids.contains(&id) {
            eos_token_ids.push(id);
        }
    }

    // Ensure declared BOS/EOS tokens are recognized as special tokens even when
    // tokenizer.ggml.token_type is absent.
    for id in bos_token_id
        .into_iter()
        .chain(eos_token_ids.iter().copied())
    {
        if !added_tokens.iter().any(|t| t.id == id) {
            added_tokens.push(AddedToken {
                id,
                content: tokens[id as usize].clone(),
                single_word: false,
                lstrip: false,
                rstrip: false,
                normalized: false,
                special: true,
            });
        }
    }

    let add_bos = bundle
        .get_bool("tokenizer.ggml.add_bos_token")?
        .unwrap_or(false);
    let add_eos = bundle
        .get_bool("tokenizer.ggml.add_eos_token")?
        .unwrap_or(false);
    let mut prefix_ids = Vec::new();
    let mut suffix_ids = Vec::new();
    if add_bos {
        let bos = bos_token_id.ok_or_else(|| {
            TokenizerError::Validation(
                "GGTK sets tokenizer.ggml.add_bos_token=true, but bos_token_id is missing".into(),
            )
        })?;
        prefix_ids.push(bos);
    }
    if add_eos {
        let eos = eos_primary.ok_or_else(|| {
            TokenizerError::Validation(
                "GGTK sets tokenizer.ggml.add_eos_token=true, but eos_token_id is missing".into(),
            )
        })?;
        suffix_ids.push(eos);
    }
    let post_processor = if prefix_ids.is_empty() && suffix_ids.is_empty() {
        PostProcessor::None
    } else {
        PostProcessor::Template {
            prefix_ids,
            suffix_ids,
        }
    };

    let bos_str = bos_token_id.map(|id| tokens[id as usize].clone());
    let eos_str = eos_primary.map(|id| tokens[id as usize].clone());
    let chat_template = match bundle.get_string("tokenizer.chat_template")? {
        Some(tmpl) => Some(ChatTemplate::new(
            ChatTemplateSource::GgtkMetadata,
            tmpl.to_string(),
            bos_str,
            eos_str,
        )?),
        None => None,
    };

    let engine = BpeEngine::new(
        model_vocab_size,
        tokens,
        token_to_id,
        merges,
        unk_token_id,
        false,
        false,
        added_tokens,
        pre_tokenizer,
        post_processor,
        true,
    )?;

    Ok(LoadedGgtk {
        engine,
        profile: TokenizerProfile::GgtkGpt2Bpe {
            pre_type: pre_name.to_string(),
        },
        special_tokens: SpecialTokens {
            bos_token_id,
            eos_token_ids,
            pad_token_id,
            unk_token_id,
        },
        chat_template,
        add_bos_by_default: add_bos,
    })
}
