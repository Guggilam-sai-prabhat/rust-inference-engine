use super::source::{json, read_optional};
use super::{invalid, Result};
use crate::{CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER};
use cap_std::fs::Dir;
use std::collections::BTreeMap;
use std::io;

const MAX_ASSET_BYTES: usize = 64 << 20;
const MAX_METADATA_FILE: usize = 4 << 20;
const MAX_TEMPLATES: usize = 64;

pub(super) struct Assets {
    pub sections: BTreeMap<u32, Vec<u8>>,
    pub source_bytes: u64,
}

impl Assets {
    pub fn load(dir: &Dir) -> Result<Self> {
        let mut assets = Self {
            sections: BTreeMap::new(),
            source_bytes: 0,
        };
        assets.bundle(
            dir,
            TOKENIZER,
            [
                "added_tokens.json",
                "merges.txt",
                "sentencepiece.bpe.model",
                "special_tokens_map.json",
                "spiece.model",
                "tokenizer.json",
                "tokenizer.model",
                "tokenizer_config.json",
                "vocab.json",
                "vocab.txt",
            ]
            .into_iter()
            .map(str::to_owned),
        )?;
        let mut templates = vec!["chat_template.jinja".to_owned()];
        match dir.read_dir("chat_templates") {
            Ok(entries) => {
                for entry in entries {
                    let name = entry?.file_name();
                    let Some(name) = name.to_str().filter(|name| name.ends_with(".jinja")) else {
                        continue;
                    };
                    if !name.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
                    }) {
                        return Err(invalid("invalid chat template filename"));
                    }
                    templates.push(format!("chat_templates/{name}"));
                    if templates.len() > MAX_TEMPLATES {
                        return Err(invalid("too many chat templates"));
                    }
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        templates.sort();
        assets.bundle(dir, CHAT_TEMPLATES, templates.into_iter())?;
        if let Some(bytes) = read_optional(dir, "generation_config.json", MAX_METADATA_FILE)? {
            require_object(&bytes, "generation_config.json")?;
            assets.add_size(bytes.len())?;
            assets.sections.insert(GENERATION_DEFAULTS, bytes);
        }
        Ok(assets)
    }

    fn bundle(&mut self, dir: &Dir, id: u32, names: impl Iterator<Item = String>) -> Result<()> {
        let mut bytes = b"HFAS\x01\0\0\0".to_vec();
        let mut count = 0u16;
        for name in names {
            let max_len = MAX_ASSET_BYTES - self.source_bytes as usize;
            let Some(file) = read_optional(dir, &name, max_len)? else {
                continue;
            };
            if matches!(
                name.as_str(),
                "tokenizer_config.json" | "special_tokens_map.json"
            ) {
                if file.len() > MAX_METADATA_FILE {
                    return Err(invalid(format!("{name:?} exceeds metadata limit")));
                }
                require_object(&file, &name)?;
            }
            if id == CHAT_TEMPLATES && std::str::from_utf8(&file).is_err() {
                return Err(invalid(format!("chat template {name:?} is not UTF-8")));
            }
            self.add_size(file.len())?;
            bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
            bytes.extend_from_slice(&(file.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&file);
            count += 1;
        }
        if count != 0 {
            bytes[6..8].copy_from_slice(&count.to_le_bytes());
            self.sections.insert(id, bytes);
        }
        Ok(())
    }

    fn add_size(&mut self, size: usize) -> Result<()> {
        self.source_bytes += size as u64;
        if self.source_bytes > MAX_ASSET_BYTES as u64 {
            return Err(invalid(
                "tokenizer, chat, and generation assets exceed their aggregate limit",
            ));
        }
        Ok(())
    }
}

fn require_object(bytes: &[u8], name: &str) -> Result<()> {
    if !json(bytes, name)?.is_object() {
        return Err(invalid(format!("{name:?} must contain a JSON object")));
    }
    Ok(())
}
