//! Driver for comparing native `engine-tokenizer` RIF loading, encoding,
//! streaming decoding, and chat formatting against independent upstream references.
use engine_format::{Limits, RifReader};
use engine_tokenizer::{ChatMessage, Tokenizer};
use serde::{Deserialize, Serialize};
use std::env;
use std::io::{self, Read};
use std::path::PathBuf;

#[derive(Deserialize)]
struct InputBatch {
    prompts: Vec<String>,
    #[serde(default)]
    chats: Vec<ChatCase>,
    #[serde(default)]
    decode_sequences: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
struct ChatCase {
    messages: Vec<ChatMsgIn>,
    add_generation_prompt: bool,
}

#[derive(Deserialize)]
struct ChatMsgIn {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct OutputBatch {
    profile: String,
    vocab_size: usize,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
    pad_token_id: Option<u32>,
    unk_token_id: Option<u32>,
    has_chat_template: bool,
    prompts: Vec<PromptOut>,
    chats: Vec<ChatOut>,
    decoded: Vec<DecodeOut>,
}

#[derive(Serialize)]
struct DecodeOut {
    decoded_skip_special: String,
    decoded_with_special: String,
    streamed_skip_special: String,
}

#[derive(Serialize)]
struct PromptOut {
    text: String,
    ids_with_special: Vec<u32>,
    ids_without_special: Vec<u32>,
    #[serde(flatten)]
    decoded: DecodeOut,
}

#[derive(Serialize)]
struct ChatOut {
    rendered: String,
    ids: Vec<u32>,
    decoded_with_special: String,
}

fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> engine_tokenizer::Result<DecodeOut> {
    let mut streamer = tokenizer.stream_decoder(true);
    let mut streamed = String::new();
    for &id in ids {
        streamed.push_str(&streamer.push(id)?);
    }
    streamed.push_str(&streamer.finish());
    Ok(DecodeOut {
        decoded_skip_special: tokenizer.decode(ids, true)?,
        decoded_with_special: tokenizer.decode(ids, false)?,
        streamed_skip_special: streamed,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: tokenizer_conformance <model.rif> [--snapshot-dir DIR]");
        std::process::exit(2);
    }
    let model_path = PathBuf::from(&args[0]);
    let mut snapshot_dir: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--snapshot-dir" {
            i += 1;
            snapshot_dir = Some(PathBuf::from(
                args.get(i).ok_or("--snapshot-dir requires a value")?,
            ));
        } else {
            return Err(format!("unexpected arg {:?}", args[i]).into());
        }
        i += 1;
    }

    let mut stdin_buf = String::new();
    io::stdin().read_to_string(&mut stdin_buf)?;
    let batch: InputBatch = serde_json::from_str(&stdin_buf)?;

    let mut reader =
        RifReader::open_with_limits(&model_path, Limits::default(), snapshot_dir.as_deref())?;
    let tokenizer = Tokenizer::from_rif(&mut reader)?;

    let mut prompt_outs = Vec::with_capacity(batch.prompts.len());
    for text in batch.prompts {
        let ids_with_special = tokenizer.encode(&text, true)?;
        let ids_without_special = tokenizer.encode(&text, false)?;
        let decoded = decode(&tokenizer, &ids_with_special)?;
        prompt_outs.push(PromptOut {
            text,
            ids_with_special,
            ids_without_special,
            decoded,
        });
    }

    let mut chat_outs = Vec::with_capacity(batch.chats.len());
    for case in batch.chats {
        let msgs: Vec<ChatMessage> = case
            .messages
            .into_iter()
            .map(|m| ChatMessage::new(m.role, m.content))
            .collect();
        let (rendered, ids) = tokenizer.encode_chat(&msgs, case.add_generation_prompt)?;
        let decoded_with_special = tokenizer.decode(&ids, false)?;
        chat_outs.push(ChatOut {
            rendered,
            ids,
            decoded_with_special,
        });
    }

    let sp = tokenizer.special_tokens();
    let decoded = batch
        .decode_sequences
        .iter()
        .map(|ids| decode(&tokenizer, ids))
        .collect::<engine_tokenizer::Result<_>>()?;
    let output = OutputBatch {
        profile: format!("{:?}", tokenizer.profile()),
        vocab_size: tokenizer.vocab_size(),
        bos_token_id: sp.bos_token_id,
        eos_token_ids: sp.eos_token_ids.clone(),
        pad_token_id: sp.pad_token_id,
        unk_token_id: sp.unk_token_id,
        has_chat_template: tokenizer.chat_template().is_some(),
        prompts: prompt_outs,
        chats: chat_outs,
        decoded,
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
