//! Runtime Milestone 2 conformance tests: native HFAS/GGTK tokenizers, chat
//! templates, sampling, autoregressive generation, stopping conditions, and
//! explicit rejections.

use engine_backend_cpu::{CpuReferenceBackend, CpuReferenceConfig};
use engine_format::{
    write, DType, Limits, ModelMetadata, Provenance, RifReader, SectionInput, TensorEncoding,
    TensorInput, TensorSource, CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER,
};
use engine_models::{generate, generate_streaming, DecoderModel, GenerationConfig, PromptInput};
use engine_sampler::{SamplingConfig, StopConfig, StopReason};
use engine_tokenizer::{ChatMessage, Tokenizer, TokenizerError, TokenizerProfile};
use serde_json::{json, Map, Value};

fn build_hfas(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut sorted: Vec<(&str, &[u8])> = entries.to_vec();
    sorted.sort_by_key(|(name, _)| *name);
    let mut out = b"HFAS\x01\0\0\0".to_vec();
    out[6..8].copy_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (name, payload) in sorted {
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(payload);
    }
    out
}

enum GgtkTestVal<'a> {
    Str(&'a str),
    U32(u32),
    Bool(bool),
    StrArr(&'a [&'a str]),
    I32Arr(&'a [i32]),
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_ggtk(entries: &[(&str, GgtkTestVal<'_>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGTK");
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (k, v) in entries {
        push_gguf_str(&mut out, k);
        match v {
            GgtkTestVal::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut out, s);
            }
            GgtkTestVal::U32(n) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
            GgtkTestVal::Bool(b) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*b));
            }
            GgtkTestVal::StrArr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in *arr {
                    push_gguf_str(&mut out, s);
                }
            }
            GgtkTestVal::I32Arr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for n in *arr {
                    out.extend_from_slice(&n.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Complete GPT-2 byte-level 256-byte alphabet + special tokens + a few merged words.
fn byte_level_char(b: u8) -> char {
    let direct =
        (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    if direct {
        char::from(b)
    } else {
        let mut idx = 0u32;
        for c in 0..b {
            let d = (b'!'..=b'~').contains(&c)
                || (0xA1..=0xAC).contains(&c)
                || (0xAE..=0xFF).contains(&c);
            if !d {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap()
    }
}

/// Build a full valid ByteLevel BPE vocabulary covering all 256 byte-level symbols
/// plus special tokens and a handful of merged words (total vocab_size = 272).
fn synthetic_bpe_vocab() -> (Vec<String>, Vec<(&'static str, &'static str)>) {
    // 0..8: special / added tokens
    let mut tokens = vec![
        "<pad>".to_string(),           // 0
        "<eos>".to_string(),           // 1
        "<bos>".to_string(),           // 2
        "<|user|>".to_string(),        // 3
        "<|assistant|>".to_string(),   // 4
        "<|end_of_turn|>".to_string(), // 5
        "<|system|>".to_string(),      // 6
        "sin".to_string(),             // 7 (single_word added token)
    ];
    // 8..264: all 256 GPT-2 byte-level characters
    for b in 0..=255u8 {
        tokens.push(byte_level_char(b).to_string());
    }
    // 264..272: 8 merged tokens
    let merges = vec![
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("Ġ", "w"),
        ("Ġw", "o"),
        ("Ġwo", "r"),
        ("Ġwor", "ld"),
    ];
    // Wait: "ld" isn't in vocab unless we merge "l"+"d" first; build valid chain!
    let _ = merges;
    let valid_merges = vec![
        ("h", "e"),    // 264: "he"
        ("he", "l"),   // 265: "hel"
        ("hel", "l"),  // 266: "hell"
        ("hell", "o"), // 267: "hello"
        ("Ġ", "w"),    // 268: "Ġw"
        ("Ġw", "o"),   // 269: "Ġwo"
        ("Ġwo", "r"),  // 270: "Ġwor"
        ("Ġwor", "l"), // 271: "Ġworl"
    ];
    for (a, b) in &valid_merges {
        tokens.push(format!("{a}{b}"));
    }
    assert_eq!(tokens.len(), 272);
    (tokens, valid_merges)
}

fn synthetic_hf_tokenizer_json(with_bos_post_processor: bool) -> Vec<u8> {
    let (tokens, merges) = synthetic_bpe_vocab();
    let mut vocab = Map::new();
    for (idx, tok) in tokens.iter().enumerate() {
        vocab.insert(tok.clone(), json!(idx));
    }
    let merge_pairs: Vec<Value> = merges.iter().map(|(a, b)| json!([a, b])).collect();
    let post_processor = if with_bos_post_processor {
        json!({
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
            }
        })
    } else {
        Value::Null
    };
    let doc = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<|user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 4, "content": "<|assistant|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 5, "content": "<|end_of_turn|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 6, "content": "<|system|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 7, "content": "sin", "single_word": true, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Digits", "individual_digits": true},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}
            ]
        },
        "post_processor": post_processor,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merge_pairs
        }
    });
    serde_json::to_vec(&doc).unwrap()
}

fn det_f32(seed: u64, idx: usize) -> f32 {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add((idx as u64).wrapping_mul(1442695040888963407))
        .wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
    (unit - 0.5) * 0.5
}

fn build_tiny_decoder_rif(
    architecture: &str,
    config_version: u32,
    dhir: bool,
    vocab: usize,
    max_pos: usize,
    hf_cfg: Option<Value>,
    extra_sections: Vec<(u32, Vec<u8>)>,
) -> Vec<u8> {
    let hidden = 8usize;
    let intermediate = 12usize;
    let q_heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 4usize;
    let q_width = q_heads * head_dim;
    let kv_width = kv_heads * head_dim;

    let mut role_defs: Vec<(String, Vec<u64>, DType, bool)> = vec![
        (
            "token_embedding.weight".into(),
            vec![vocab as u64, hidden as u64],
            DType::F32,
            false,
        ),
        (
            "output.weight".into(),
            vec![vocab as u64, hidden as u64],
            DType::F32,
            true, // tied
        ),
        (
            "output_norm.weight".into(),
            vec![hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.attention_norm.weight".into(),
            vec![hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.ffn_norm.weight".into(),
            vec![hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.attention.query.weight".into(),
            vec![q_width as u64, hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.attention.key.weight".into(),
            vec![kv_width as u64, hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.attention.value.weight".into(),
            vec![kv_width as u64, hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.attention.output.weight".into(),
            vec![hidden as u64, q_width as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.ffn.gate.weight".into(),
            vec![intermediate as u64, hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.ffn.up.weight".into(),
            vec![intermediate as u64, hidden as u64],
            DType::F32,
            false,
        ),
        (
            "layers.0.ffn.down.weight".into(),
            vec![hidden as u64, intermediate as u64],
            DType::F32,
            false,
        ),
    ];
    if dhir {
        role_defs.push((
            "layers.0.attention.query_norm.weight".into(),
            vec![head_dim as u64],
            DType::F32,
            false,
        ));
        role_defs.push((
            "layers.0.attention.key_norm.weight".into(),
            vec![head_dim as u64],
            DType::F32,
            false,
        ));
    }
    role_defs.sort_by(|a, b| a.0.cmp(&b.0));

    let emb_id = role_defs
        .iter()
        .position(|(name, _, _, _)| name == "token_embedding.weight")
        .unwrap() as u32
        + 1;

    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for (idx, (_, shape, _, is_alias)) in role_defs.iter().enumerate() {
        if *is_alias {
            payloads.push(Vec::new());
            continue;
        }
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        let mut bytes = Vec::with_capacity(numel * 4);
        for k in 0..numel {
            let v = det_f32(100 + idx as u64, k);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        payloads.push(bytes);
    }

    let mut payload_slices: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
    let mut tensors: Vec<TensorInput<'_>> = role_defs
        .iter()
        .enumerate()
        .zip(payload_slices.iter_mut())
        .map(
            |((idx, (name, shape, dtype, is_alias)), slice)| TensorInput {
                id: idx as u32 + 1,
                name: name.as_str(),
                dtype: *dtype,
                encoding: TensorEncoding::Raw,
                shape: shape.as_slice(),
                source: if *is_alias {
                    TensorSource::Shared(emb_id)
                } else {
                    TensorSource::Data(slice)
                },
            },
        )
        .collect();

    let mut cfg_obj = json!({
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "layer_count": 1,
        "max_position_embeddings": max_pos,
        "attention": {
            "causal": true,
            "query_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "bias": false,
            "dropout": 0.0,
            "qk_norm": if dhir { "per_head_rms_before_rope" } else { "none" }
        },
        "rope": {
            "theta": 10000.0,
            "layout": "split_half",
            "type": "default",
            "parameters": null
        },
        "normalization": {
            "kind": "rms",
            "epsilon": 1e-5,
            "placement": "pre_sublayer"
        },
        "mlp": {
            "kind": "gated",
            "activation": "silu",
            "bias": false
        },
        "tied_embeddings": true
    })
    .as_object()
    .unwrap()
    .clone();
    if let Some(hf) = hf_cfg {
        cfg_obj.insert("hugging_face_config".into(), hf);
    }

    let metadata = ModelMetadata {
        architecture: architecture.into(),
        configuration_version: config_version,
        configuration: cfg_obj,
        provenance: Provenance::default(),
    };

    let mut section_slices: Vec<(u32, &[u8])> = extra_sections
        .iter()
        .map(|(id, bytes)| (*id, bytes.as_slice()))
        .collect();
    let mut section_inputs: Vec<SectionInput<'_>> = section_slices
        .iter_mut()
        .map(|(id, slice)| SectionInput {
            id: *id,
            len: slice.len() as u64,
            source: slice,
        })
        .collect();

    let mut out = Vec::new();
    write(
        &mut out,
        &metadata,
        &mut tensors,
        &mut section_inputs,
        Limits::default(),
    )
    .unwrap();
    out
}

#[test]
fn hfas_bpe_skips_an_unmapped_symbol_without_unknown_or_fallback() {
    let mut asset: Value = serde_json::from_slice(&synthetic_hf_tokenizer_json(true)).unwrap();
    // The pinned Dhir tokenizer lacks the ByteLevel symbol U+010D for a lone CR.
    let vocab = asset["model"]["vocab"].as_object_mut().unwrap();
    let missing_id = vocab.remove("č").unwrap();
    vocab.insert("<unused-test-token>".into(), missing_id);
    let asset = serde_json::to_vec(&asset).unwrap();
    let rif = build_tiny_decoder_rif(
        "org.rif.dhir",
        1,
        true,
        272,
        64,
        None,
        vec![(TOKENIZER, build_hfas(&[("tokenizer.json", &asset)]))],
    );
    let mut reader = RifReader::from_bytes(&rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut reader).unwrap();
    assert_eq!(tokenizer.encode("\r", false).unwrap(), Vec::<u32>::new());
    assert_eq!(
        tokenizer.encode("a\rb", false).unwrap(),
        tokenizer.encode("ab", false).unwrap()
    );
}

#[test]
fn hfas_bpe_multilingual_streaming_single_word_and_chat_template() {
    let tok_json = synthetic_hf_tokenizer_json(true);
    let tok_cfg = serde_json::to_vec(&json!({
        "bos_token": "<bos>",
        "eos_token": "<|end_of_turn|>",
        "pad_token": "<pad>",
        "vocab_size": 272
    }))
    .unwrap();
    let chat_jinja = b"{% if messages[0]['role'] == 'system' %}{{ '<bos><|system|>' + messages[0]['content'] + '<|end_of_turn|>' }}{% set msgs = messages[1:] %}{% else %}{{ '<bos>' }}{% set msgs = messages %}{% endif %}{% for m in msgs %}{% if m['role'] == 'user' %}{{ '<|user|>' + m['content'] + '<|end_of_turn|>' }}{% elif m['role'] == 'assistant' %}{{ '<|assistant|>' + m['content'] + '<|end_of_turn|>' }}{% else %}{{ raise_exception('Unknown role: ' + m['role']) }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}";
    let gen_cfg = serde_json::to_vec(&json!({
        "bos_token_id": 2,
        "eos_token_id": [1, 5],
        "pad_token_id": 0
    }))
    .unwrap();

    let rif = build_tiny_decoder_rif(
        "org.rif.dhir",
        1,
        true,
        272,
        64,
        Some(json!({ "bos_token_id": 2, "eos_token_id": [1, 5], "pad_token_id": 0 })),
        vec![
            (
                TOKENIZER,
                build_hfas(&[
                    ("tokenizer.json", &tok_json),
                    ("tokenizer_config.json", &tok_cfg),
                ]),
            ),
            (
                CHAT_TEMPLATES,
                build_hfas(&[("chat_template.jinja", chat_jinja)]),
            ),
            (GENERATION_DEFAULTS, gen_cfg),
        ],
    );

    let mut reader = RifReader::from_bytes(&rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut reader).unwrap();
    assert_eq!(tokenizer.profile(), &TokenizerProfile::HuggingFaceBpe);
    assert_eq!(tokenizer.vocab_size(), 272);
    assert_eq!(tokenizer.special_tokens().bos_token_id, Some(2));
    assert_eq!(tokenizer.special_tokens().eos_token_ids, vec![1, 5]);
    assert_eq!(tokenizer.special_tokens().pad_token_id, Some(0));

    // Verify BPE merges, single_word added token ("sin" vs "single"), digits, and multilingual Unicode.
    let sample = "hello world! 123 sin(x) single नमस्ते 🌍 日本語";
    let ids = tokenizer.encode(sample, true).unwrap();
    assert_eq!(ids[0], 2, "TemplateProcessing must prepend <bos>");
    assert!(ids.contains(&267), "must use merged 'hello' token 267");
    assert!(
        ids.contains(&7),
        "'sin' in 'sin(x)' must match single_word added token 7"
    );
    // Ensure 'sin' only appeared once (not inside 'single').
    assert_eq!(ids.iter().filter(|&&id| id == 7).count(), 1);
    assert_eq!(tokenizer.decode(&ids, true).unwrap(), sample);

    // Streaming UTF-8 decode must never emit U+FFFD even though Devanagari/emoji/CJK are multi-byte.
    let mut streamer = tokenizer.stream_decoder(true);
    let mut streamed = String::new();
    for &id in &ids {
        let chunk = streamer.push(id).unwrap();
        assert!(!chunk.contains('\u{FFFD}'), "broken UTF-8 chunk {chunk:?}");
        streamed.push_str(&chunk);
    }
    streamed.push_str(&streamer.finish());
    assert_eq!(streamed, sample);

    // Chat template formatting preserves role & special tokens without duplicating <bos>.
    let (rendered, chat_ids) = tokenizer
        .encode_chat(
            &[
                ChatMessage::system("Be helpful."),
                ChatMessage::user("hello"),
            ],
            true,
        )
        .unwrap();
    assert_eq!(
        rendered,
        "<bos><|system|>Be helpful.<|end_of_turn|><|user|>hello<|end_of_turn|><|assistant|>"
    );
    assert_eq!(chat_ids[0], 2);
    assert_ne!(chat_ids[1], 2, "must not duplicate <bos>");
    assert_eq!(chat_ids[1], 6); // <|system|>
    assert_eq!(*chat_ids.last().unwrap(), 4); // <|assistant|>

    // Unknown role is explicitly rejected via raise_exception.
    let err = tokenizer
        .encode_chat(&[ChatMessage::new("moderator", "hi")], true)
        .unwrap_err();
    assert!(
        matches!(err, TokenizerError::ChatTemplate(ref m) if m.contains("Unknown role")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn ggtk_gpt2_smollm_loads_encodes_decodes_and_formats_chat() {
    let (tokens, merges) = synthetic_bpe_vocab();
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_strings: Vec<String> = merges.iter().map(|(a, b)| format!("{a} {b}")).collect();
    let merge_refs: Vec<&str> = merge_strings.iter().map(String::as_str).collect();
    let mut token_types = vec![1i32; tokens.len()];
    for tt in token_types.iter_mut().take(7) {
        *tt = 3; // CONTROL
    }
    let chat_tmpl = "{% for m in messages %}{{ '<|user|>' if m['role']=='user' else '<|assistant|>' }}{{ m['content'] + '<|end_of_turn|>' }}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}";
    let ggtk = build_ggtk(&[
        ("tokenizer.ggml.model", GgtkTestVal::Str("gpt2")),
        ("tokenizer.ggml.pre", GgtkTestVal::Str("smollm")),
        ("tokenizer.ggml.tokens", GgtkTestVal::StrArr(&token_refs)),
        ("tokenizer.ggml.merges", GgtkTestVal::StrArr(&merge_refs)),
        (
            "tokenizer.ggml.token_type",
            GgtkTestVal::I32Arr(&token_types),
        ),
        ("tokenizer.ggml.bos_token_id", GgtkTestVal::U32(2)),
        ("tokenizer.ggml.eos_token_id", GgtkTestVal::U32(5)),
        ("tokenizer.ggml.add_bos_token", GgtkTestVal::Bool(false)),
        ("tokenizer.chat_template", GgtkTestVal::Str(chat_tmpl)),
    ]);

    let rif = build_tiny_decoder_rif(
        "org.rif.llama",
        2,
        false,
        272,
        64,
        None,
        vec![(TOKENIZER, ggtk)],
    );
    let mut reader = RifReader::from_bytes(&rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut reader).unwrap();
    assert_eq!(
        tokenizer.profile(),
        &TokenizerProfile::GgtkGpt2Bpe {
            pre_type: "smollm".into()
        }
    );
    let ids = tokenizer.encode("hello 42 🌍", true).unwrap();
    assert!(ids.contains(&267));
    assert_eq!(tokenizer.decode(&ids, true).unwrap(), "hello 42 🌍");

    let (_, chat_ids) = tokenizer
        .encode_chat(&[ChatMessage::user("hello")], true)
        .unwrap();
    assert_eq!(chat_ids, vec![3, 267, 5, 4]);
}

#[test]
fn tokenizer_explicitly_rejects_unsupported_and_mismatched_configs() {
    // 1. Missing section 0x10
    let rif_no_tok = build_tiny_decoder_rif("org.rif.llama", 1, false, 272, 32, None, vec![]);
    let mut r = RifReader::from_bytes(&rif_no_tok, Limits::default()).unwrap();
    assert!(matches!(
        Tokenizer::from_rif(&mut r),
        Err(TokenizerError::MissingTokenizerSection)
    ));

    // 2. Unsupported GGTK SentencePiece (model = "llama")
    let ggtk_spm = build_ggtk(&[
        ("tokenizer.ggml.model", GgtkTestVal::Str("llama")),
        (
            "tokenizer.ggml.tokens",
            GgtkTestVal::StrArr(&["<unk>", "<s>"]),
        ),
    ]);
    let rif_spm = build_tiny_decoder_rif(
        "org.rif.llama",
        2,
        false,
        2,
        32,
        None,
        vec![(TOKENIZER, ggtk_spm)],
    );
    let mut r = RifReader::from_bytes(&rif_spm, Limits::default()).unwrap();
    assert!(matches!(
        Tokenizer::from_rif(&mut r),
        Err(TokenizerError::Unsupported(ref m)) if m.contains("llama")
    ));

    // 3. Unsupported GGTK pre-tokenizer
    let ggtk_bad_pre = build_ggtk(&[
        ("tokenizer.ggml.model", GgtkTestVal::Str("gpt2")),
        ("tokenizer.ggml.pre", GgtkTestVal::Str("unqualified-pre")),
    ]);
    let rif_bad_pre = build_tiny_decoder_rif(
        "org.rif.llama",
        2,
        false,
        2,
        32,
        None,
        vec![(TOKENIZER, ggtk_bad_pre)],
    );
    let mut r = RifReader::from_bytes(&rif_bad_pre, Limits::default()).unwrap();
    assert!(matches!(
        Tokenizer::from_rif(&mut r),
        Err(TokenizerError::Unsupported(ref m)) if m.contains("unqualified-pre")
    ));

    // 4. Vocab size mismatch vs model metadata (tokenizer has 272, model has 280)
    let tok_json = synthetic_hf_tokenizer_json(false);
    let rif_mismatch = build_tiny_decoder_rif(
        "org.rif.llama",
        1,
        false,
        280,
        32,
        None,
        vec![(TOKENIZER, build_hfas(&[("tokenizer.json", &tok_json)]))],
    );
    let mut r = RifReader::from_bytes(&rif_mismatch, Limits::default()).unwrap();
    assert!(matches!(
        Tokenizer::from_rif(&mut r),
        Err(TokenizerError::Validation(ref m)) if m.contains("incomplete")
    ));

    // 5. Conflicting BOS token ID between tokenizer_config.json and model metadata
    let bad_cfg = serde_json::to_vec(&json!({ "bos_token": "<bos>" })).unwrap(); // id 2
    let rif_bos_conflict = build_tiny_decoder_rif(
        "org.rif.llama",
        1,
        false,
        272,
        32,
        Some(json!({ "bos_token_id": 1 })), // conflicts with 2!
        vec![(
            TOKENIZER,
            build_hfas(&[
                ("tokenizer.json", &tok_json),
                ("tokenizer_config.json", &bad_cfg),
            ]),
        )],
    );
    let mut r = RifReader::from_bytes(&rif_bos_conflict, Limits::default()).unwrap();
    assert!(matches!(
        Tokenizer::from_rif(&mut r),
        Err(TokenizerError::Validation(ref m)) if m.contains("conflicting bos_token_id")
    ));

    // 6. Unsupported HF model type (WordLevel)
    let wordlevel = serde_json::to_vec(&json!({
        "model": {"type": "WordLevel", "vocab": {"a": 0}},
        "pre_tokenizer": null,
        "decoder": null
    }))
    .unwrap();
    let rif_wl = build_tiny_decoder_rif(
        "org.rif.llama",
        1,
        false,
        1,
        32,
        None,
        vec![(TOKENIZER, build_hfas(&[("tokenizer.json", &wordlevel)]))],
    );
    let mut r = RifReader::from_bytes(&rif_wl, Limits::default()).unwrap();
    assert!(matches!(
        Tokenizer::from_rif(&mut r),
        Err(TokenizerError::Unsupported(ref m)) if m.contains("WordLevel")
    ));
}

#[test]
fn end_to_end_generation_forward_last_logits_sampling_and_stopping() {
    let tok_json = synthetic_hf_tokenizer_json(true);
    let tok_cfg = serde_json::to_vec(&json!({
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "vocab_size": 272
    }))
    .unwrap();
    let rif = build_tiny_decoder_rif(
        "org.rif.dhir",
        1,
        true,
        272,
        12, // small max_position_embeddings to test context-length enforcement!
        Some(json!({ "bos_token_id": 2, "eos_token_id": 1 })),
        vec![(
            TOKENIZER,
            build_hfas(&[
                ("tokenizer.json", &tok_json),
                ("tokenizer_config.json", &tok_cfg),
            ]),
        )],
    );

    let mut reader = RifReader::from_bytes(&rif, Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_rif(&mut reader).unwrap();
    let model = DecoderModel::load_from_reader(
        reader,
        CpuReferenceBackend::with_config(CpuReferenceConfig::default()),
    )
    .unwrap();

    // Verify tied weights are shared without duplication.
    assert!(model.token_embedding().ptr_eq(model.output_weight()));

    // Verify forward_last_logits matches the last row of full forward_logits bit-for-bit.
    let probe = vec![2u32, 267, 268];
    let full = model.forward_logits(&probe).unwrap();
    let last = model.forward_last_logits(&probe).unwrap();
    let vocab = model.config().vocab_size;
    assert_eq!(last, &full[(probe.len() - 1) * vocab..probe.len() * vocab]);

    // 1. Deterministic greedy generation is reproducible across invocations.
    let prompt = PromptInput::Raw {
        prompt: "hello".into(),
        force_bos: None,
    };
    let greedy_cfg = GenerationConfig {
        sampling: SamplingConfig::greedy(),
        stop: StopConfig {
            max_new_tokens: 6,
            eos_token_ids: vec![1],
            stop_sequences: vec![],
            max_context_len: None,
        },
        skip_special_tokens: true,
        ..GenerationConfig::default()
    };
    let r1 = generate(&model, &tokenizer, &prompt, &greedy_cfg).unwrap();
    let r2 = generate(&model, &tokenizer, &prompt, &greedy_cfg).unwrap();
    assert_eq!(r1.prompt_tokens, vec![2, 267]);
    assert_eq!(r1.generated_tokens, r2.generated_tokens);
    assert_eq!(r1.generated_text, r2.generated_text);
    assert_eq!(r1.generated_tokens.len(), 6);
    assert_eq!(r1.stop_reason, StopReason::MaxNewTokens);

    // 2. Context-length enforcement stops generation cleanly at max_position_embeddings (12).
    let ctx_cfg = GenerationConfig {
        sampling: SamplingConfig::greedy(),
        stop: StopConfig {
            max_new_tokens: 50,
            eos_token_ids: vec![],
            stop_sequences: vec![],
            max_context_len: Some(6),
        },
        skip_special_tokens: true,
        ..GenerationConfig::default()
    };
    let r_ctx = generate(&model, &tokenizer, &prompt, &ctx_cfg).unwrap();
    assert_eq!(r_ctx.prompt_tokens.len() + r_ctx.generated_tokens.len(), 6);
    assert_eq!(r_ctx.stop_reason, StopReason::ContextLengthLimit);

    // 3. EOS stopping triggers immediately when an EOS token is predicted.
    let forced_eos = r1.generated_tokens[2];
    let first_pos = r1
        .generated_tokens
        .iter()
        .position(|&t| t == forced_eos)
        .unwrap();
    let eos_cfg = GenerationConfig {
        sampling: SamplingConfig::greedy(),
        stop: StopConfig {
            max_new_tokens: 6,
            eos_token_ids: vec![forced_eos],
            stop_sequences: vec![],
            max_context_len: None,
        },
        skip_special_tokens: true,
        ..GenerationConfig::default()
    };
    let r_eos = generate(&model, &tokenizer, &prompt, &eos_cfg).unwrap();
    assert_eq!(r_eos.stop_reason, StopReason::EosToken(forced_eos));
    assert_eq!(r_eos.generated_tokens, &r1.generated_tokens[..first_pos]);

    // 4. Seeded stochastic sampling is reproducible for the same seed and diverges on different seeds.
    let seeded_cfg = |seed| GenerationConfig {
        sampling: SamplingConfig {
            temperature: 1.2,
            top_k: Some(40),
            top_p: 0.95,
            repetition_penalty: 1.15,
            seed,
        },
        stop: StopConfig {
            max_new_tokens: 6,
            eos_token_ids: vec![],
            stop_sequences: vec![],
            max_context_len: None,
        },
        skip_special_tokens: true,
        ..GenerationConfig::default()
    };
    let s1 = generate(&model, &tokenizer, &prompt, &seeded_cfg(12345)).unwrap();
    let s2 = generate(&model, &tokenizer, &prompt, &seeded_cfg(12345)).unwrap();
    let s3 = generate(&model, &tokenizer, &prompt, &seeded_cfg(99999)).unwrap();
    assert_eq!(s1.generated_tokens, s2.generated_tokens);
    assert_ne!(s1.generated_tokens, s3.generated_tokens);

    // 5. Stop sequence streaming never leaks the matched stop string.
    if r1.generated_text.chars().count() >= 2 {
        let stop_sub: String = r1.generated_text.chars().skip(1).take(2).collect();
        let stop_cfg = GenerationConfig {
            sampling: SamplingConfig::greedy(),
            stop: StopConfig {
                max_new_tokens: 6,
                eos_token_ids: vec![],
                stop_sequences: vec![stop_sub.clone()],
                max_context_len: None,
            },
            skip_special_tokens: true,
            ..GenerationConfig::default()
        };
        let mut streamed = String::new();
        let r_stop = generate_streaming(&model, &tokenizer, &prompt, &stop_cfg, |chunk| {
            streamed.push_str(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            r_stop.stop_reason,
            StopReason::StopSequence(stop_sub.clone())
        );
        assert_eq!(streamed, r_stop.generated_text);
        assert!(!streamed.contains(&stop_sub));
    }
}
