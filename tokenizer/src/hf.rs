//! Loader and validator for Hugging Face `HFAS` v1 tokenizer, chat, and generation bundles.

use crate::bpe::{
    AddedToken, BpeEngine, MissingSymbol, Normalizer, PostProcessor, PreTokenizerStep,
    SplitBehavior,
};
use crate::bundle::HfasBundle;
use crate::chat::{ChatTemplate, ChatTemplateSource};
use crate::{Result, SpecialTokens, TokenizerError, TokenizerProfile};
use engine_format::runtime::Profile;
use engine_format::Index;
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub struct LoadedHf {
    pub engine: BpeEngine,
    pub profile: TokenizerProfile,
    pub special_tokens: SpecialTokens,
    pub chat_template: Option<ChatTemplate>,
    pub add_bos_by_default: bool,
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    normalizer: Option<Value>,
    pre_tokenizer: Option<Value>,
    post_processor: Option<Value>,
    decoder: Option<Value>,
    model: Value,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
struct HfBpeModel {
    #[serde(rename = "type")]
    model_type: String,
    dropout: Option<f64>,
    unk_token: Option<String>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    #[serde(default)]
    fuse_unk: bool,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<Value>,
}

pub fn load_hf(
    tokenizer_bundle: &HfasBundle,
    chat_bundle: Option<&HfasBundle>,
    generation_json: Option<&[u8]>,
    index: &Index,
    model_vocab_size: usize,
) -> Result<LoadedHf> {
    let raw_tok_json = tokenizer_bundle.get("tokenizer.json").ok_or_else(|| {
        TokenizerError::Unsupported(
            "HFAS tokenizer bundle does not contain \"tokenizer.json\"; legacy vocab/SentencePiece-only bundles are unsupported".into(),
        )
    })?;

    let tok: HfTokenizerJson = serde_json::from_slice(raw_tok_json)
        .map_err(|err| TokenizerError::MalformedAsset(format!("invalid tokenizer.json: {err}")))?;

    // 1. Validate & parse normalizer.
    let normalizer = parse_normalizer(tok.normalizer.as_ref())?;

    // 2. Validate & parse BPE model.
    let model_type = tok
        .model
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("<missing>");
    if model_type != "BPE" {
        return Err(TokenizerError::Unsupported(format!(
            "unsupported HF tokenizer model type {model_type:?}; only \"BPE\" is supported"
        )));
    }
    let bpe: HfBpeModel = serde_json::from_value(tok.model).map_err(|err| {
        TokenizerError::MalformedAsset(format!("invalid BPE model in tokenizer.json: {err}"))
    })?;
    if bpe.dropout.is_some() {
        return Err(TokenizerError::Unsupported(
            "BPE dropout is not supported for deterministic inference".into(),
        ));
    }
    if bpe
        .continuing_subword_prefix
        .as_deref()
        .is_some_and(|s| !s.is_empty())
        || bpe
            .end_of_word_suffix
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    {
        return Err(TokenizerError::Unsupported(
            "BPE continuing_subword_prefix/end_of_word_suffix are not supported".into(),
        ));
    }
    if bpe.fuse_unk {
        return Err(TokenizerError::Unsupported(
            "BPE fuse_unk=true is not supported".into(),
        ));
    }

    // 3. Build dense vocabulary table and validate against model_vocab_size.
    let allows_padded_vocab = Profile::resolve(index)
        .map(|profile| profile.capabilities().allows_padded_vocab)
        .unwrap_or(false);
    let mut id_slots: Vec<Option<String>> = vec![None; model_vocab_size];
    let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(model_vocab_size);
    for (token, id) in bpe.vocab {
        let idx = id as usize;
        if idx >= model_vocab_size {
            return Err(TokenizerError::Validation(format!(
                "tokenizer.json vocab token {token:?} has id {id} >= model vocab_size {model_vocab_size}"
            )));
        }
        if let Some(prev) = &id_slots[idx] {
            return Err(TokenizerError::MalformedAsset(format!(
                "duplicate vocabulary id {id} for {prev:?} and {token:?}"
            )));
        }
        id_slots[idx] = Some(token.clone());
        token_to_id.insert(token, id);
    }

    let mut added_tokens = Vec::with_capacity(tok.added_tokens.len());
    for at in tok.added_tokens {
        let idx = at.id as usize;
        if idx >= model_vocab_size {
            return Err(TokenizerError::Validation(format!(
                "added token {:?} has id {} >= model vocab_size {model_vocab_size}",
                at.content, at.id
            )));
        }
        match &id_slots[idx] {
            Some(existing) if existing != &at.content => {
                return Err(TokenizerError::Validation(format!(
                    "added token id {} content {:?} disagrees with vocab entry {existing:?}",
                    at.id, at.content
                )));
            }
            None => {
                id_slots[idx] = Some(at.content.clone());
                token_to_id.insert(at.content.clone(), at.id);
            }
            Some(_) => {}
        }
        added_tokens.push(AddedToken {
            id: at.id,
            content: at.content,
            single_word: at.single_word,
            lstrip: at.lstrip,
            rstrip: at.rstrip,
            normalized: at.normalized,
            special: at.special,
        });
    }

    // Determine contiguous active vocabulary range `0..active_vocab_size`.
    // Internal holes are always rejected; trailing embedding padding slots are
    // admitted only when the resolved architecture profile explicitly permits them.
    let active_vocab_size = id_slots
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |last| last + 1);
    if active_vocab_size == 0 {
        return Err(TokenizerError::Validation(
            "tokenizer vocabulary is incomplete: empty vocabulary".into(),
        ));
    }
    if !allows_padded_vocab && active_vocab_size != model_vocab_size {
        return Err(TokenizerError::Validation(format!(
            "tokenizer vocabulary is incomplete: missing token for id {active_vocab_size} (model vocab_size={model_vocab_size})"
        )));
    }

    let mut id_to_token = Vec::with_capacity(model_vocab_size);
    for (idx, slot) in id_slots.into_iter().enumerate() {
        if idx < active_vocab_size {
            let Some(token) = slot else {
                return Err(TokenizerError::Validation(format!(
                    "tokenizer vocabulary is incomplete: missing token for id {idx} (active_vocab_size={active_vocab_size}, model vocab_size={model_vocab_size})"
                )));
            };
            id_to_token.push(token);
        } else {
            id_to_token.push(String::new());
        }
    }

    // 4. Parse BPE merges (supports both `"a b"` string and `["a", "b"]` pair formats).
    let mut merges: HashMap<(u32, u32), (u32, u32)> = HashMap::with_capacity(bpe.merges.len());
    for (rank, entry) in bpe.merges.iter().enumerate() {
        let (left, right) = match entry {
            Value::String(s) => {
                let mut parts = s.split(' ');
                let l = parts.next().ok_or_else(|| {
                    TokenizerError::MalformedAsset(format!("malformed BPE merge at rank {rank}"))
                })?;
                let r = parts.next().ok_or_else(|| {
                    TokenizerError::MalformedAsset(format!(
                        "BPE merge {s:?} at rank {rank} missing second token"
                    ))
                })?;
                if parts.next().is_some() {
                    return Err(TokenizerError::MalformedAsset(format!(
                        "BPE merge {s:?} at rank {rank} contains extra spaces"
                    )));
                }
                (l, r)
            }
            Value::Array(arr) if arr.len() == 2 => {
                let l = arr[0].as_str().ok_or_else(|| {
                    TokenizerError::MalformedAsset(format!(
                        "BPE merge pair left element at rank {rank} is not a string"
                    ))
                })?;
                let r = arr[1].as_str().ok_or_else(|| {
                    TokenizerError::MalformedAsset(format!(
                        "BPE merge pair right element at rank {rank} is not a string"
                    ))
                })?;
                (l, r)
            }
            _ => {
                return Err(TokenizerError::MalformedAsset(format!(
                    "invalid BPE merge entry at rank {rank}"
                )));
            }
        };
        let &left_id = token_to_id.get(left).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "BPE merge rank {rank} references unknown left token {left:?}"
            ))
        })?;
        let &right_id = token_to_id.get(right).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "BPE merge rank {rank} references unknown right token {right:?}"
            ))
        })?;
        let mut combined = String::with_capacity(left.len() + right.len());
        combined.push_str(left);
        combined.push_str(right);
        let &merged_id = token_to_id.get(&combined).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "BPE merge rank {rank} produces unknown token {combined:?}"
            ))
        })?;
        merges
            .entry((left_id, right_id))
            .or_insert((rank as u32, merged_id));
    }

    // 5. Parse & validate pre_tokenizer, post_processor, decoder.
    let pre_tokenizer = parse_pre_tokenizer(tok.pre_tokenizer.as_ref())?;
    let post_processor =
        parse_post_processor(tok.post_processor.as_ref(), model_vocab_size, &id_to_token)?;
    let byte_level_decoder = parse_decoder(tok.decoder.as_ref())?;

    let unk_token_id = match &bpe.unk_token {
        Some(u) => Some(*token_to_id.get(u).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "BPE unk_token {u:?} not present in tokenizer vocabulary"
            ))
        })?),
        None => None,
    };

    // 6. Cross-validate tokenizer_config.json, special_tokens_map.json,
    //    generation_config.json, and RIF hugging_face_config.
    let tok_cfg: Option<Value> = tokenizer_bundle
        .get("tokenizer_config.json")
        .map(|b| {
            serde_json::from_slice(b).map_err(|err| {
                TokenizerError::MalformedAsset(format!("invalid tokenizer_config.json: {err}"))
            })
        })
        .transpose()?;
    let special_map: Option<Value> = tokenizer_bundle
        .get("special_tokens_map.json")
        .map(|b| {
            serde_json::from_slice(b).map_err(|err| {
                TokenizerError::MalformedAsset(format!("invalid special_tokens_map.json: {err}"))
            })
        })
        .transpose()?;
    let gen_cfg: Option<Value> = generation_json
        .map(|b| {
            serde_json::from_slice(b).map_err(|err| {
                TokenizerError::MalformedAsset(format!("invalid generation_config.json: {err}"))
            })
        })
        .transpose()?;

    if let Some(cfg) = &tok_cfg {
        if let Some(declared_vocab) = cfg.get("vocab_size").and_then(Value::as_u64) {
            let matches_model = declared_vocab as usize == model_vocab_size;
            let matches_active =
                allows_padded_vocab && declared_vocab as usize == active_vocab_size;
            if !matches_model && !matches_active {
                return Err(TokenizerError::Validation(format!(
                    "tokenizer_config.json vocab_size ({declared_vocab}) does not match model vocab_size ({model_vocab_size})"
                )));
            }
        }
        validate_added_tokens_decoder(cfg, &id_to_token)?;
    }

    let hf_cfg = index.metadata().configuration.get("hugging_face_config");

    let special_tokens = resolve_and_validate_special_tokens(
        hf_cfg,
        gen_cfg.as_ref(),
        tok_cfg.as_ref(),
        special_map.as_ref(),
        unk_token_id,
        &token_to_id,
        &id_to_token,
        allows_padded_vocab,
    )?;

    // Determine default BOS insertion behavior for raw prompts.
    let post_proc_adds_bos = matches!(
        &post_processor,
        PostProcessor::Template { prefix_ids, .. } if !prefix_ids.is_empty()
    );
    let cfg_add_bos = tok_cfg
        .as_ref()
        .and_then(|v| v.get("add_bos_token"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let final_post_processor = if !post_proc_adds_bos && cfg_add_bos {
        if let Some(bos_id) = special_tokens.bos_token_id {
            PostProcessor::Template {
                prefix_ids: vec![bos_id],
                suffix_ids: Vec::new(),
            }
        } else {
            return Err(TokenizerError::Validation(
                "tokenizer_config.json sets add_bos_token=true, but no bos_token_id is defined"
                    .into(),
            ));
        }
    } else {
        post_processor
    };
    let add_bos_by_default = post_proc_adds_bos || cfg_add_bos;

    // 7. Load chat template if present (section 0x11 takes priority over tokenizer_config.json).
    let bos_str = special_tokens
        .bos_token_id
        .and_then(|id| id_to_token.get(id as usize).cloned());
    let eos_str = special_tokens
        .eos_token_ids
        .first()
        .and_then(|&id| id_to_token.get(id as usize).cloned());
    let chat_template = load_hf_chat_template(chat_bundle, tok_cfg.as_ref(), bos_str, eos_str)?;

    let mut engine = BpeEngine::new(
        model_vocab_size,
        id_to_token,
        token_to_id,
        merges,
        special_tokens.unk_token_id.or(unk_token_id),
        bpe.byte_fallback,
        bpe.ignore_merges,
        // HF BPE drops an unmapped symbol when neither fallback nor UNK supplies an ID.
        MissingSymbol::Skip,
        added_tokens,
        pre_tokenizer,
        final_post_processor,
        byte_level_decoder,
    )?;
    if normalizer != Normalizer::None {
        engine = engine.with_normalizer(normalizer)?;
    }
    if active_vocab_size < model_vocab_size {
        engine = engine.with_padded_vocab(active_vocab_size);
    }

    let _ = bpe.model_type;
    Ok(LoadedHf {
        engine,
        profile: TokenizerProfile::HuggingFaceBpe,
        special_tokens,
        chat_template,
        add_bos_by_default,
    })
}

fn parse_normalizer(normalizer: Option<&Value>) -> Result<Normalizer> {
    let Some(norm) = normalizer else {
        return Ok(Normalizer::None);
    };
    if norm.is_null() {
        return Ok(Normalizer::None);
    }
    let kind = norm
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>");
    match kind {
        "NFC" => Ok(Normalizer::Nfc),
        "Sequence" => {
            let items = norm
                .get("normalizers")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    TokenizerError::MalformedAsset(
                        "Sequence normalizer missing normalizers array".into(),
                    )
                })?;
            let mut resolved = Normalizer::None;
            for item in items {
                match parse_normalizer(Some(item))? {
                    Normalizer::None => {}
                    Normalizer::Nfc => resolved = Normalizer::Nfc,
                }
            }
            Ok(resolved)
        }
        other => Err(TokenizerError::Unsupported(format!(
            "unsupported HF tokenizer normalizer type {other:?}; only null and NFC normalizers are currently qualified"
        ))),
    }
}

fn parse_pre_tokenizer(pre: Option<&Value>) -> Result<Vec<PreTokenizerStep>> {
    let Some(val) = pre else {
        return Err(TokenizerError::Unsupported(
            "HF tokenizer has null pre_tokenizer; ByteLevel pre-tokenizer is required".into(),
        ));
    };
    if val.is_null() {
        return Err(TokenizerError::Unsupported(
            "HF tokenizer has null pre_tokenizer; ByteLevel pre-tokenizer is required".into(),
        ));
    }
    let mut steps = Vec::new();
    collect_pre_tokenizer(val, &mut steps)?;
    if !steps
        .iter()
        .any(|s| matches!(s, PreTokenizerStep::ByteLevel { .. }))
    {
        return Err(TokenizerError::Unsupported(
            "HF pre_tokenizer pipeline must include a ByteLevel stage".into(),
        ));
    }
    Ok(steps)
}

fn collect_pre_tokenizer(val: &Value, out: &mut Vec<PreTokenizerStep>) -> Result<()> {
    let kind = val
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>");
    match kind {
        "Sequence" => {
            let items = val
                .get("pretokenizers")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    TokenizerError::MalformedAsset(
                        "Sequence pre_tokenizer missing pretokenizers array".into(),
                    )
                })?;
            for item in items {
                collect_pre_tokenizer(item, out)?;
            }
        }
        "Digits" => {
            let individual_digits = val
                .get("individual_digits")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            out.push(PreTokenizerStep::Digits { individual_digits });
        }
        "ByteLevel" => {
            let add_prefix_space = val
                .get("add_prefix_space")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let use_regex = val
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            out.push(PreTokenizerStep::ByteLevel {
                add_prefix_space,
                use_regex,
            });
        }
        "Split" => {
            let behavior = match val
                .get("behavior")
                .and_then(Value::as_str)
                .unwrap_or("Isolated")
            {
                "Isolated" => SplitBehavior::Isolated,
                "Removed" => SplitBehavior::Removed,
                "MergedWithPrevious" => SplitBehavior::MergedWithPrevious,
                "MergedWithNext" => SplitBehavior::MergedWithNext,
                other => {
                    return Err(TokenizerError::Unsupported(format!(
                        "unsupported Split pre_tokenizer behavior {other:?}"
                    )));
                }
            };
            let invert = val.get("invert").and_then(Value::as_bool).unwrap_or(false);
            let pattern = val.get("pattern").ok_or_else(|| {
                TokenizerError::MalformedAsset("Split pre_tokenizer missing pattern".into())
            })?;
            if let Some(re_str) = pattern.get("Regex").and_then(Value::as_str) {
                let regex = Regex::new(re_str).map_err(|err| {
                    TokenizerError::MalformedAsset(format!(
                        "invalid regex {re_str:?} in Split pre_tokenizer: {err}"
                    ))
                })?;
                out.push(PreTokenizerStep::SplitRegex {
                    regex,
                    behavior,
                    invert,
                });
            } else if let Some(lit) = pattern.get("String").and_then(Value::as_str) {
                out.push(PreTokenizerStep::SplitString {
                    pattern: lit.to_string(),
                    behavior,
                    invert,
                });
            } else {
                return Err(TokenizerError::Unsupported(format!(
                    "unsupported Split pre_tokenizer pattern {pattern}"
                )));
            }
        }
        other => {
            return Err(TokenizerError::Unsupported(format!(
                "unsupported HF pre_tokenizer type {other:?}"
            )));
        }
    }
    Ok(())
}

fn parse_post_processor(
    post: Option<&Value>,
    vocab_size: usize,
    id_to_token: &[String],
) -> Result<PostProcessor> {
    let Some(val) = post else {
        return Ok(PostProcessor::None);
    };
    if val.is_null() {
        return Ok(PostProcessor::None);
    }
    let kind = val
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>");
    match kind {
        "ByteLevel" => Ok(PostProcessor::None),
        "Sequence" => {
            let processors = val
                .get("processors")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    TokenizerError::MalformedAsset(
                        "Sequence post_processor missing processors array".into(),
                    )
                })?;
            let mut prefix_ids = Vec::new();
            let mut suffix_ids = Vec::new();
            for p in processors {
                match parse_post_processor(Some(p), vocab_size, id_to_token)? {
                    PostProcessor::None => {}
                    PostProcessor::Template {
                        prefix_ids: pre,
                        suffix_ids: suf,
                    } => {
                        prefix_ids.extend(pre);
                        suffix_ids.extend(suf);
                    }
                }
            }
            if prefix_ids.is_empty() && suffix_ids.is_empty() {
                Ok(PostProcessor::None)
            } else {
                Ok(PostProcessor::Template {
                    prefix_ids,
                    suffix_ids,
                })
            }
        }
        "TemplateProcessing" => {
            let single = val.get("single").and_then(Value::as_array).ok_or_else(|| {
                TokenizerError::MalformedAsset(
                    "TemplateProcessing missing single template array".into(),
                )
            })?;
            let specials = val
                .get("special_tokens")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    TokenizerError::MalformedAsset(
                        "TemplateProcessing missing special_tokens map".into(),
                    )
                })?;
            let mut prefix_ids = Vec::new();
            let mut suffix_ids = Vec::new();
            let mut seen_seq = false;
            for item in single {
                if let Some(seq) = item.get("Sequence") {
                    let seq_id = seq.get("id").and_then(Value::as_str).unwrap_or("");
                    if seq_id != "A" || seen_seq {
                        return Err(TokenizerError::Unsupported(format!(
                            "unsupported TemplateProcessing Sequence entry {seq}"
                        )));
                    }
                    seen_seq = true;
                } else if let Some(sp) = item.get("SpecialToken") {
                    let sp_key = sp.get("id").and_then(Value::as_str).ok_or_else(|| {
                        TokenizerError::MalformedAsset(
                            "TemplateProcessing SpecialToken missing id".into(),
                        )
                    })?;
                    let sp_def = specials.get(sp_key).ok_or_else(|| {
                        TokenizerError::Validation(format!(
                            "TemplateProcessing references undefined special token {sp_key:?}"
                        ))
                    })?;
                    let ids = sp_def.get("ids").and_then(Value::as_array).ok_or_else(|| {
                        TokenizerError::MalformedAsset(format!(
                            "TemplateProcessing special token {sp_key:?} missing ids"
                        ))
                    })?;
                    let tokens = sp_def.get("tokens").and_then(Value::as_array);
                    for (pos, id_val) in ids.iter().enumerate() {
                        let id_u64 = id_val.as_u64().ok_or_else(|| {
                            TokenizerError::MalformedAsset(format!(
                                "non-integer special token id in TemplateProcessing for {sp_key:?}"
                            ))
                        })?;
                        let id = u32::try_from(id_u64).map_err(|_| {
                            TokenizerError::Validation(format!(
                                "TemplateProcessing token id {id_u64} exceeds u32"
                            ))
                        })?;
                        if id as usize >= vocab_size {
                            return Err(TokenizerError::Validation(format!(
                                "TemplateProcessing special token {sp_key:?} id {id} >= vocab_size {vocab_size}"
                            )));
                        }
                        if let Some(expected_tok) =
                            tokens.and_then(|arr| arr.get(pos)).and_then(Value::as_str)
                        {
                            if id_to_token[id as usize] != expected_tok {
                                return Err(TokenizerError::Validation(format!(
                                    "TemplateProcessing special token id {id} expects {expected_tok:?}, vocab has {:?}",
                                    id_to_token[id as usize]
                                )));
                            }
                        }
                        if seen_seq {
                            suffix_ids.push(id);
                        } else {
                            prefix_ids.push(id);
                        }
                    }
                } else {
                    return Err(TokenizerError::Unsupported(format!(
                        "unsupported TemplateProcessing item {item}"
                    )));
                }
            }
            if !seen_seq {
                return Err(TokenizerError::MalformedAsset(
                    "TemplateProcessing single template missing Sequence A".into(),
                ));
            }
            Ok(PostProcessor::Template {
                prefix_ids,
                suffix_ids,
            })
        }
        other => Err(TokenizerError::Unsupported(format!(
            "unsupported HF post_processor type {other:?}"
        ))),
    }
}

fn parse_decoder(decoder: Option<&Value>) -> Result<bool> {
    let Some(val) = decoder else {
        return Err(TokenizerError::Unsupported(
            "HF tokenizer has null decoder; ByteLevel decoder is required".into(),
        ));
    };
    if val.is_null() {
        return Err(TokenizerError::Unsupported(
            "HF tokenizer has null decoder; ByteLevel decoder is required".into(),
        ));
    }
    let kind = val
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("<unknown>");
    match kind {
        "ByteLevel" => Ok(true),
        "Sequence" => {
            let items = val
                .get("decoders")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    TokenizerError::MalformedAsset("Sequence decoder missing decoders array".into())
                })?;
            let mut has_byte_level = false;
            for item in items {
                if parse_decoder(Some(item))? {
                    has_byte_level = true;
                }
            }
            if !has_byte_level {
                return Err(TokenizerError::Unsupported(
                    "Sequence decoder does not contain a supported ByteLevel stage".into(),
                ));
            }
            Ok(true)
        }
        other => Err(TokenizerError::Unsupported(format!(
            "unsupported HF decoder type {other:?}; only ByteLevel is supported"
        ))),
    }
}

fn validate_added_tokens_decoder(tok_cfg: &Value, id_to_token: &[String]) -> Result<()> {
    let Some(map) = tok_cfg
        .get("added_tokens_decoder")
        .and_then(Value::as_object)
    else {
        return Ok(());
    };
    for (id_str, entry) in map {
        let id: usize = id_str.parse().map_err(|_| {
            TokenizerError::MalformedAsset(format!(
                "non-integer key {id_str:?} in tokenizer_config.json added_tokens_decoder"
            ))
        })?;
        let actual = id_to_token.get(id).ok_or_else(|| {
            TokenizerError::Validation(format!(
                "tokenizer_config.json added_tokens_decoder id {id} >= vocab_size {}",
                id_to_token.len()
            ))
        })?;
        if let Some(content) = entry.get("content").and_then(Value::as_str) {
            if actual != content {
                return Err(TokenizerError::Validation(format!(
                    "tokenizer_config.json added_tokens_decoder[{id}]={content:?} disagrees with tokenizer.json vocab {actual:?}"
                )));
            }
        }
    }
    Ok(())
}

fn extract_token_str(val: Option<&Value>) -> Option<&str> {
    let v = val?;
    if v.is_null() {
        return None;
    }
    if let Some(s) = v.as_str() {
        return Some(s);
    }
    v.get("content").and_then(Value::as_str)
}

fn parse_single_token_id(
    val: Option<&Value>,
    field: &str,
    vocab_size: usize,
) -> Result<Option<u32>> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let id_u64 = v.as_u64().ok_or_else(|| {
        TokenizerError::Validation(format!("{field} must be a non-negative integer, got {v}"))
    })?;
    let id = u32::try_from(id_u64)
        .map_err(|_| TokenizerError::Validation(format!("{field} ({id_u64}) exceeds u32")))?;
    if id as usize >= vocab_size {
        return Err(TokenizerError::Validation(format!(
            "{field} ({id}) is out of bounds for vocab_size {vocab_size}"
        )));
    }
    Ok(Some(id))
}

fn parse_token_id_list(val: Option<&Value>, field: &str, vocab_size: usize) -> Result<Vec<u32>> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    if v.is_null() {
        return Ok(Vec::new());
    }
    if let Some(single) = v.as_u64() {
        let id = u32::try_from(single)
            .map_err(|_| TokenizerError::Validation(format!("{field} ({single}) exceeds u32")))?;
        if id as usize >= vocab_size {
            return Err(TokenizerError::Validation(format!(
                "{field} ({id}) is out of bounds for vocab_size {vocab_size}"
            )));
        }
        return Ok(vec![id]);
    }
    if let Some(arr) = v.as_array() {
        let mut ids = Vec::with_capacity(arr.len());
        for item in arr {
            let id_u64 = item.as_u64().ok_or_else(|| {
                TokenizerError::Validation(format!("{field} array contains non-integer {item}"))
            })?;
            let id = u32::try_from(id_u64).map_err(|_| {
                TokenizerError::Validation(format!("{field} ({id_u64}) exceeds u32"))
            })?;
            if id as usize >= vocab_size {
                return Err(TokenizerError::Validation(format!(
                    "{field} ({id}) is out of bounds for vocab_size {vocab_size}"
                )));
            }
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        return Ok(ids);
    }
    Err(TokenizerError::Validation(format!(
        "{field} must be an integer or array of integers, got {v}"
    )))
}

fn resolve_named_token(
    name: Option<&str>,
    field: &str,
    token_to_id: &HashMap<String, u32>,
) -> Result<Option<u32>> {
    let Some(tok) = name else {
        return Ok(None);
    };
    let &id = token_to_id.get(tok).ok_or_else(|| {
        TokenizerError::Validation(format!(
            "{field} {tok:?} does not exist in tokenizer vocabulary"
        ))
    })?;
    Ok(Some(id))
}

#[allow(clippy::too_many_arguments)]
fn resolve_and_validate_special_tokens(
    hf_cfg: Option<&Value>,
    gen_cfg: Option<&Value>,
    tok_cfg: Option<&Value>,
    special_map: Option<&Value>,
    bpe_unk: Option<u32>,
    token_to_id: &HashMap<String, u32>,
    id_to_token: &[String],
    allow_sft_pad_override: bool,
) -> Result<SpecialTokens> {
    let vocab_size = id_to_token.len();

    // BOS
    let cfg_bos = parse_single_token_id(
        hf_cfg.and_then(|c| c.get("bos_token_id")),
        "hugging_face_config.bos_token_id",
        vocab_size,
    )?;
    let gen_bos = parse_single_token_id(
        gen_cfg.and_then(|c| c.get("bos_token_id")),
        "generation_config.bos_token_id",
        vocab_size,
    )?;
    let tok_bos = resolve_named_token(
        extract_token_str(tok_cfg.and_then(|c| c.get("bos_token"))),
        "tokenizer_config.bos_token",
        token_to_id,
    )?;
    let map_bos = resolve_named_token(
        extract_token_str(special_map.and_then(|c| c.get("bos_token"))),
        "special_tokens_map.bos_token",
        token_to_id,
    )?;
    let bos_token_id = merge_consistent_id("bos_token_id", [cfg_bos, gen_bos, tok_bos, map_bos])?;

    // EOS (supports single ID or list of IDs, e.g. Dhir [1, 12], or
    // generation_config.eos_token_id expanding config.eos_token_id as a superset
    // such as Qwen2.5 config=151645 vs generation_config=[151645, 151643]).
    let cfg_eos = parse_token_id_list(
        hf_cfg.and_then(|c| c.get("eos_token_id")),
        "hugging_face_config.eos_token_id",
        vocab_size,
    )?;
    let gen_eos = parse_token_id_list(
        gen_cfg.and_then(|c| c.get("eos_token_id")),
        "generation_config.eos_token_id",
        vocab_size,
    )?;
    let tok_eos = resolve_named_token(
        extract_token_str(tok_cfg.and_then(|c| c.get("eos_token"))),
        "tokenizer_config.eos_token",
        token_to_id,
    )?;
    let map_eos = resolve_named_token(
        extract_token_str(special_map.and_then(|c| c.get("eos_token"))),
        "special_tokens_map.eos_token",
        token_to_id,
    )?;
    if let (Some(a), Some(b)) = (tok_eos, map_eos) {
        if a != b {
            return Err(TokenizerError::Validation(format!(
                "tokenizer_config.eos_token ({a}) disagrees with special_tokens_map.eos_token ({b})"
            )));
        }
    }
    if !cfg_eos.is_empty() && !gen_eos.is_empty() && cfg_eos != gen_eos {
        let gen_extends_cfg = cfg_eos.iter().all(|id| gen_eos.contains(id));
        if !gen_extends_cfg {
            return Err(TokenizerError::Validation(format!(
                "hugging_face_config.eos_token_id ({cfg_eos:?}) disagrees with generation_config.eos_token_id ({gen_eos:?})"
            )));
        }
    }
    let mut eos_token_ids = if !gen_eos.is_empty() {
        gen_eos
    } else {
        cfg_eos
    };
    if let Some(te) = tok_eos.or(map_eos) {
        if !eos_token_ids.is_empty() && !eos_token_ids.contains(&te) {
            return Err(TokenizerError::Validation(format!(
                "tokenizer eos_token id ({te}) is not in model eos_token_id set {eos_token_ids:?}"
            )));
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.push(te);
        }
    }

    // PAD
    let cfg_pad = parse_single_token_id(
        hf_cfg.and_then(|c| c.get("pad_token_id")),
        "hugging_face_config.pad_token_id",
        vocab_size,
    )?;
    let gen_pad = parse_single_token_id(
        gen_cfg.and_then(|c| c.get("pad_token_id")),
        "generation_config.pad_token_id",
        vocab_size,
    )?;
    let tok_pad = resolve_named_token(
        extract_token_str(tok_cfg.and_then(|c| c.get("pad_token"))),
        "tokenizer_config.pad_token",
        token_to_id,
    )?;
    let map_pad = resolve_named_token(
        extract_token_str(special_map.and_then(|c| c.get("pad_token"))),
        "special_tokens_map.pad_token",
        token_to_id,
    )?;
    let pad_token_id = if allow_sft_pad_override {
        let model_pad = merge_consistent_id("pad_token_id", [cfg_pad, gen_pad])?;
        let tokenizer_pad = merge_consistent_id("pad_token_id", [tok_pad, map_pad])?;
        tokenizer_pad.or(model_pad)
    } else {
        merge_consistent_id("pad_token_id", [cfg_pad, gen_pad, tok_pad, map_pad])?
    };

    // UNK
    let tok_unk = resolve_named_token(
        extract_token_str(tok_cfg.and_then(|c| c.get("unk_token"))),
        "tokenizer_config.unk_token",
        token_to_id,
    )?;
    let map_unk = resolve_named_token(
        extract_token_str(special_map.and_then(|c| c.get("unk_token"))),
        "special_tokens_map.unk_token",
        token_to_id,
    )?;
    let unk_token_id = merge_consistent_id("unk_token_id", [bpe_unk, tok_unk, map_unk])?;

    Ok(SpecialTokens {
        bos_token_id,
        eos_token_ids,
        pad_token_id,
        unk_token_id,
    })
}

fn merge_consistent_id<const N: usize>(
    label: &str,
    candidates: [Option<u32>; N],
) -> Result<Option<u32>> {
    let mut resolved: Option<u32> = None;
    for candidate in candidates.into_iter().flatten() {
        if let Some(prev) = resolved {
            if prev != candidate {
                return Err(TokenizerError::Validation(format!(
                    "conflicting {label} across model and tokenizer metadata: {prev} vs {candidate}"
                )));
            }
        } else {
            resolved = Some(candidate);
        }
    }
    Ok(resolved)
}

fn load_hf_chat_template(
    chat_bundle: Option<&HfasBundle>,
    tok_cfg: Option<&Value>,
    bos_token: Option<String>,
    eos_token: Option<String>,
) -> Result<Option<ChatTemplate>> {
    if let Some(bundle) = chat_bundle {
        if let Some(bytes) = bundle.get("chat_template.jinja") {
            let text = std::str::from_utf8(bytes).map_err(|_| {
                TokenizerError::MalformedAsset("chat_template.jinja is not valid UTF-8".into())
            })?;
            return Ok(Some(ChatTemplate::new(
                ChatTemplateSource::ChatSectionFile("chat_template.jinja".into()),
                text.to_string(),
                bos_token,
                eos_token,
            )?));
        }
        if !bundle.files.is_empty() {
            let names: Vec<&String> = bundle.files.keys().collect();
            return Err(TokenizerError::Unsupported(format!(
                "chat template section contains named templates {names:?} without a default chat_template.jinja"
            )));
        }
    }

    if let Some(cfg) = tok_cfg {
        if let Some(tmpl_val) = cfg.get("chat_template") {
            if tmpl_val.is_null() {
                return Ok(None);
            }
            if let Some(s) = tmpl_val.as_str() {
                return Ok(Some(ChatTemplate::new(
                    ChatTemplateSource::TokenizerConfig,
                    s.to_string(),
                    bos_token,
                    eos_token,
                )?));
            }
            // Reject multi-template arrays/maps explicitly rather than guessing.
            let _ = BTreeMap::<String, String>::new();
            return Err(TokenizerError::Unsupported(
                "non-string chat_template (named/multi-template configuration) in tokenizer_config.json is not supported".into(),
            ));
        }
    }

    Ok(None)
}
