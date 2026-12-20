//! GPT-2 / Hugging Face bijective ByteLevel mapping and UTF-8-safe streaming decoder.

use std::collections::HashMap;
use std::sync::OnceLock;

/// Exact GPT-2 `bytes_to_unicode` table mapping each byte `0..=255` to a printable
/// Unicode scalar value.
pub fn bytes_to_unicode_table() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = ['\0'; 256];
        let mut direct = [false; 256];
        for b in b'!'..=b'~' {
            direct[b as usize] = true;
            table[b as usize] = char::from(b);
        }
        for b in 0xA1u8..=0xACu8 {
            direct[b as usize] = true;
            table[b as usize] = char::from(b);
        }
        for b in 0xAEu8..=0xFFu8 {
            direct[b as usize] = true;
            table[b as usize] = char::from(b);
        }
        let mut extra = 0u32;
        for b in 0..256usize {
            if !direct[b] {
                table[b] = char::from_u32(256 + extra).expect("valid BMP scalar");
                extra += 1;
            }
        }
        table
    })
}

/// Inverse of [`bytes_to_unicode_table`].
pub fn unicode_to_bytes_map() -> &'static HashMap<char, u8> {
    static MAP: OnceLock<HashMap<char, u8>> = OnceLock::new();
    MAP.get_or_init(|| {
        let table = bytes_to_unicode_table();
        let mut map = HashMap::with_capacity(256);
        for (byte, &ch) in table.iter().enumerate() {
            map.insert(ch, byte as u8);
        }
        map
    })
}

/// Encode raw UTF-8 bytes of `text` into the GPT-2 byte-level Unicode alphabet.
pub fn encode_bytes_to_unicode(text: &str) -> String {
    let table = bytes_to_unicode_table();
    let mut out = String::with_capacity(text.len() * 2);
    for &b in text.as_bytes() {
        out.push(table[b as usize]);
    }
    out
}

/// Decode a byte-level token string into raw bytes.
///
/// Any character present in the GPT-2 byte-level alphabet maps back to its
/// original byte; characters outside the alphabet (such as literal Unicode in
/// added tokens) are emitted as their UTF-8 bytes.
pub fn decode_unicode_to_bytes(piece: &str, out: &mut Vec<u8>) {
    let map = unicode_to_bytes_map();
    let mut utf8_buf = [0u8; 4];
    for ch in piece.chars() {
        if let Some(&b) = map.get(&ch) {
            out.push(b);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }
}

/// Incremental UTF-8 byte-stream decoder that never emits broken UTF-8 sequences.
///
/// Multi-byte Unicode characters (emojis, Devanagari, CJK, Cyrillic, accented
/// Latin) are often split across consecutive BPE tokens. `Utf8StreamBuffer`
/// retains incomplete trailing UTF-8 byte sequences (1–3 bytes) until subsequent
/// tokens complete them, flushing any genuinely invalid trailing bytes as U+FFFD
/// only on [`Self::finish`].
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append raw decoded bytes and return the longest valid UTF-8 prefix ready
    /// to emit immediately.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut emitted = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("validated UTF-8 prefix");
                        emitted.push_str(valid);
                    }
                    match err.error_len() {
                        None => {
                            // Incomplete UTF-8 sequence at the tail: keep remaining bytes.
                            self.pending.drain(..valid_up_to);
                            break;
                        }
                        Some(invalid_len) => {
                            // Definitively invalid byte sequence: emit replacement and advance.
                            emitted.push('\u{FFFD}');
                            self.pending.drain(..valid_up_to + invalid_len);
                        }
                    }
                }
            }
        }
        emitted
    }

    /// Flush any incomplete trailing bytes at end-of-stream using lossy UTF-8.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_roundtrip_all_256_bytes() {
        let table = bytes_to_unicode_table();
        let inv = unicode_to_bytes_map();
        assert_eq!(inv.len(), 256);
        for b in 0..=255u8 {
            assert_eq!(inv.get(&table[b as usize]), Some(&b));
        }
        assert_eq!(table[b' ' as usize], 'Ġ');
        assert_eq!(table[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn stream_buffer_handles_split_multibyte_utf8() {
        let sample = "नमस्ते 🌍 日本語!";
        let raw = sample.as_bytes();
        let mut buf = Utf8StreamBuffer::new();
        let mut rebuilt = String::new();
        // Feed one byte at a time so every multi-byte char is split.
        for &b in raw {
            let chunk = buf.push_bytes(&[b]);
            assert!(!chunk.contains('\u{FFFD}'));
            rebuilt.push_str(&chunk);
        }
        rebuilt.push_str(&buf.finish());
        assert_eq!(rebuilt, sample);
    }
}
