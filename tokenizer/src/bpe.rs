//! Native ByteLevel BPE tokenizer execution engine shared by HFAS and GGTK loaders.

use crate::byte_level::{decode_unicode_to_bytes, encode_bytes_to_unicode};
use crate::{Result, TokenizerError};
use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use fancy_regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Standard GPT-2 / Hugging Face `ByteLevel(use_regex=true)` splitting regex.
pub const GPT2_REGEX: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Standard Llama-3 BPE splitting regex.
pub const LLAMA3_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Standard Qwen2 / Qwen2.5 BPE splitting regex (single-digit `\p{N}` splitting).
pub const QWEN2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Supported text normalizers applied before pre-tokenization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Normalizer {
    #[default]
    None,
    /// Unicode Normalization Form C (NFC).
    Nfc,
}

/// Added token descriptor matching Hugging Face `AddedToken` semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub single_word: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
    pub special: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitBehavior {
    Isolated,
    Removed,
    MergedWithPrevious,
    MergedWithNext,
}

/// Qualified pre-tokenizer stages executed in sequence.
#[derive(Debug, Clone)]
pub enum PreTokenizerStep {
    /// Splits Unicode numeric digits (`char::is_numeric`) individually or as contiguous runs.
    Digits { individual_digits: bool },
    /// GPT-2 ByteLevel pre-tokenizer (optional prefix space, optional GPT-2 regex, byte->unicode).
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
    /// Regex-based splitting (`Split` in HF `tokenizer.json` or GGUF `pre` regexes).
    SplitRegex {
        regex: Regex,
        behavior: SplitBehavior,
        invert: bool,
    },
    /// Literal string splitting.
    SplitString {
        pattern: String,
        behavior: SplitBehavior,
        invert: bool,
    },
}

/// Qualified post-processor stage for `add_special_tokens == true`.
#[derive(Debug, Clone)]
pub enum PostProcessor {
    None,
    /// Ordered sequence of literal special token IDs and the encoded primary sequence (`None`).
    Template {
        prefix_ids: Vec<u32>,
        suffix_ids: Vec<u32>,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum MissingSymbol {
    Skip,
    Reject,
}

/// Core ByteLevel BPE model used by both HF `tokenizer.json` and GGUF `GGTK`.
#[derive(Debug)]
pub struct BpeEngine {
    vocab_size: usize,
    active_vocab_size: usize,
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// `(left_id, right_id) -> (merge_rank, merged_id)`
    merges: HashMap<(u32, u32), (u32, u32)>,
    unk_token_id: Option<u32>,
    byte_fallback: bool,
    ignore_merges: bool,
    missing_symbol: MissingSymbol,
    normalizer: Normalizer,
    added_tokens: Vec<AddedToken>,
    /// Unified added-token matcher used when `normalizer == Normalizer::None`.
    added_matcher: Option<AhoCorasick>,
    /// Matcher for `normalized == false` added tokens (matched before normalization).
    unnormalized_added_matcher: Option<(AhoCorasick, Vec<usize>)>,
    /// Matcher for `normalized == true` added tokens (matched after normalization).
    normalized_added_matcher: Option<(AhoCorasick, Vec<usize>)>,
    skip_rejected_added_match: bool,
    /// Index of special token IDs (`true` iff special).
    special_mask: Vec<bool>,
    /// Index of added token IDs (stored as literal text rather than byte-level encoded).
    added_literal_mask: Vec<bool>,
    pre_tokenizer: Vec<PreTokenizerStep>,
    post_processor: PostProcessor,
    byte_level_decoder: bool,
}

impl BpeEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: usize,
        id_to_token: Vec<String>,
        token_to_id: HashMap<String, u32>,
        merges: HashMap<(u32, u32), (u32, u32)>,
        unk_token_id: Option<u32>,
        byte_fallback: bool,
        ignore_merges: bool,
        missing_symbol: MissingSymbol,
        added_tokens: Vec<AddedToken>,
        pre_tokenizer: Vec<PreTokenizerStep>,
        post_processor: PostProcessor,
        byte_level_decoder: bool,
    ) -> Result<Self> {
        if id_to_token.len() != vocab_size {
            return Err(TokenizerError::Validation(format!(
                "vocabulary table length {} does not match vocab_size {vocab_size}",
                id_to_token.len()
            )));
        }
        let mut special_mask = vec![false; vocab_size];
        let mut added_literal_mask = vec![false; vocab_size];
        let mut filtered_added = Vec::with_capacity(added_tokens.len());
        for tok in added_tokens {
            let idx = tok.id as usize;
            if idx >= vocab_size {
                return Err(TokenizerError::Validation(format!(
                    "added token {:?} has out-of-range id {} (vocab_size={vocab_size})",
                    tok.content, tok.id
                )));
            }
            if tok.special {
                special_mask[idx] = true;
            }
            added_literal_mask[idx] = true;
            if !tok.content.is_empty() {
                filtered_added.push(tok);
            }
        }
        let added_matcher = if filtered_added.is_empty() {
            None
        } else {
            let patterns: Vec<&str> = filtered_added.iter().map(|t| t.content.as_str()).collect();
            let ac = AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&patterns)
                .map_err(|err| {
                    TokenizerError::MalformedAsset(format!(
                        "failed to compile added-token matcher: {err}"
                    ))
                })?;
            Some(ac)
        };
        Ok(Self {
            vocab_size,
            active_vocab_size: vocab_size,
            id_to_token,
            token_to_id,
            merges,
            unk_token_id,
            byte_fallback,
            ignore_merges,
            missing_symbol,
            normalizer: Normalizer::None,
            added_tokens: filtered_added,
            added_matcher,
            unnormalized_added_matcher: None,
            normalized_added_matcher: None,
            skip_rejected_added_match: false,
            special_mask,
            added_literal_mask,
            pre_tokenizer,
            post_processor,
            byte_level_decoder,
        })
    }

    /// Enable a text normalizer (`Normalizer::Nfc`), splitting added-token
    /// matching into pre-normalization (`normalized == false`) and
    /// post-normalization (`normalized == true`) phases matching HF `tokenizers`.
    pub(crate) fn with_normalizer(mut self, normalizer: Normalizer) -> Result<Self> {
        self.normalizer = normalizer;
        if normalizer == Normalizer::None {
            self.unnormalized_added_matcher = None;
            self.normalized_added_matcher = None;
            return Ok(self);
        }
        let mut unnorm_patterns = Vec::new();
        let mut unnorm_indices = Vec::new();
        let mut norm_patterns = Vec::new();
        let mut norm_indices = Vec::new();
        for (idx, tok) in self.added_tokens.iter().enumerate() {
            if tok.normalized {
                norm_patterns.push(crate::nfc::normalize_nfc(&tok.content).into_owned());
                norm_indices.push(idx);
            } else {
                unnorm_patterns.push(tok.content.clone());
                unnorm_indices.push(idx);
            }
        }
        self.unnormalized_added_matcher = if unnorm_patterns.is_empty() {
            None
        } else {
            let ac = AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&unnorm_patterns)
                .map_err(|err| {
                    TokenizerError::MalformedAsset(format!(
                        "failed to compile unnormalized added-token matcher: {err}"
                    ))
                })?;
            Some((ac, unnorm_indices))
        };
        self.normalized_added_matcher = if norm_patterns.is_empty() {
            None
        } else {
            let ac = AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&norm_patterns)
                .map_err(|err| {
                    TokenizerError::MalformedAsset(format!(
                        "failed to compile normalized added-token matcher: {err}"
                    ))
                })?;
            Some((ac, norm_indices))
        };
        Ok(self)
    }

    /// Mark trailing embedding padding slots `active_vocab_size..vocab_size` as
    /// non-emitting special/literal placeholders.
    pub(crate) fn with_padded_vocab(mut self, active_vocab_size: usize) -> Self {
        self.active_vocab_size = active_vocab_size.min(self.vocab_size);
        for idx in self.active_vocab_size..self.vocab_size {
            self.special_mask[idx] = true;
            self.added_literal_mask[idx] = true;
        }
        self
    }

    /// The Dhir GGUF reference resumes matching after a rejected whole-word
    /// token, leaving the entire substring for the normal BPE model.
    pub(crate) fn with_gguf_dhir_added_matching(mut self) -> Self {
        self.skip_rejected_added_match = true;
        self
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn active_vocab_size(&self) -> usize {
        self.active_vocab_size
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_mask.get(id as usize).copied().unwrap_or(false)
    }

    pub fn added_tokens(&self) -> &[AddedToken] {
        &self.added_tokens
    }

    /// Encode UTF-8 text into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        if add_special_tokens {
            if let PostProcessor::Template { prefix_ids, .. } = &self.post_processor {
                ids.extend_from_slice(prefix_ids);
            }
        }

        if !text.is_empty() {
            match self.normalizer {
                Normalizer::None => {
                    let segments = self.split_added_tokens(text);
                    for segment in segments {
                        match segment {
                            Segment::Added(id) => ids.push(id),
                            Segment::Text(slice) => {
                                if !slice.is_empty() {
                                    self.encode_normal_segment(slice, &mut ids)?;
                                }
                            }
                        }
                    }
                }
                Normalizer::Nfc => {
                    let pre_segments = self.split_with_matcher(
                        text,
                        self.unnormalized_added_matcher.as_ref(),
                        Some(false),
                    );
                    for pre_seg in pre_segments {
                        match pre_seg {
                            Segment::Added(id) => ids.push(id),
                            Segment::Text(raw_slice) => {
                                if raw_slice.is_empty() {
                                    continue;
                                }
                                let normalized = crate::nfc::normalize_nfc(raw_slice);
                                let post_segments = self.split_with_matcher(
                                    normalized.as_ref(),
                                    self.normalized_added_matcher.as_ref(),
                                    Some(true),
                                );
                                for post_seg in post_segments {
                                    match post_seg {
                                        Segment::Added(id) => ids.push(id),
                                        Segment::Text(norm_slice) => {
                                            if !norm_slice.is_empty() {
                                                self.encode_normal_segment(norm_slice, &mut ids)?;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if add_special_tokens {
            if let PostProcessor::Template { suffix_ids, .. } = &self.post_processor {
                ids.extend_from_slice(suffix_ids);
            }
        }
        Ok(ids)
    }

    /// Decode a single token ID into raw UTF-8 bytes suitable for feeding into
    /// [`crate::byte_level::Utf8StreamBuffer`].
    pub fn decode_token_to_bytes(
        &self,
        id: u32,
        skip_special_tokens: bool,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let idx = id as usize;
        let token = self
            .id_to_token
            .get(idx)
            .ok_or(TokenizerError::TokenOutOfRange {
                token_id: id,
                vocab_size: self.vocab_size,
            })?;
        if skip_special_tokens && self.special_mask[idx] {
            return Ok(());
        }
        if self.added_literal_mask[idx] || !self.byte_level_decoder {
            out.extend_from_slice(token.as_bytes());
        } else {
            decode_unicode_to_bytes(token, out);
        }
        Ok(())
    }

    /// Decode a full token sequence to a UTF-8 `String`.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.decode_token_to_bytes(id, skip_special_tokens, &mut bytes)?;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn split_with_matcher<'a>(
        &self,
        text: &'a str,
        matcher: Option<&(AhoCorasick, Vec<usize>)>,
        normalized_filter: Option<bool>,
    ) -> Vec<Segment<'a>> {
        let Some((ac, indices)) = matcher else {
            return vec![Segment::Text(text)];
        };
        let mut segments = Vec::new();
        let mut emitted_up_to = 0usize;
        let mut search_from = 0usize;

        while search_from < text.len() {
            let Some(m) = ac.find(&text[search_from..]) else {
                break;
            };
            let abs_start = search_from + m.start();
            let abs_end = search_from + m.end();
            let tok = &self.added_tokens[indices[m.pattern().as_usize()]];

            if tok.single_word && !is_single_word_match(text, abs_start, abs_end) {
                if self.skip_rejected_added_match {
                    search_from = abs_end;
                    continue;
                }
                if let Some((alt_id, alt_tok, alt_end)) = self.find_fallback_added_at_filtered(
                    text,
                    abs_start,
                    abs_end,
                    normalized_filter,
                ) {
                    let (eff_start, eff_end) =
                        apply_strip_bounds(text, emitted_up_to, abs_start, alt_end, alt_tok);
                    if eff_start > emitted_up_to {
                        segments.push(Segment::Text(&text[emitted_up_to..eff_start]));
                    }
                    segments.push(Segment::Added(alt_id));
                    emitted_up_to = eff_end;
                    search_from = eff_end;
                    continue;
                }
                let step = text[abs_start..].chars().next().map_or(1, char::len_utf8);
                search_from = abs_start + step;
                continue;
            }

            let (eff_start, eff_end) =
                apply_strip_bounds(text, emitted_up_to, abs_start, abs_end, tok);
            if eff_start > emitted_up_to {
                segments.push(Segment::Text(&text[emitted_up_to..eff_start]));
            }
            segments.push(Segment::Added(tok.id));
            emitted_up_to = eff_end;
            search_from = eff_end;
        }

        if emitted_up_to < text.len() {
            segments.push(Segment::Text(&text[emitted_up_to..]));
        }
        segments
    }

    fn find_fallback_added_at_filtered(
        &self,
        text: &str,
        abs_start: usize,
        rejected_end: usize,
        normalized_filter: Option<bool>,
    ) -> Option<(u32, &AddedToken, usize)> {
        let tail = &text[abs_start..];
        let rejected_len = rejected_end - abs_start;
        let mut best: Option<(u32, &AddedToken, usize)> = None;
        for tok in &self.added_tokens {
            if let Some(req) = normalized_filter {
                if tok.normalized != req {
                    continue;
                }
            }
            let len = tok.content.len();
            if len == 0 || len >= rejected_len || !tail.starts_with(&tok.content) {
                continue;
            }
            let end = abs_start + len;
            if tok.single_word && !is_single_word_match(text, abs_start, end) {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, _, best_end)) => end > best_end,
            };
            if replace {
                best = Some((tok.id, tok, end));
            }
        }
        best
    }

    fn split_added_tokens<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        let Some(ac) = &self.added_matcher else {
            return vec![Segment::Text(text)];
        };
        let mut segments = Vec::new();
        let mut emitted_up_to = 0usize;
        let mut search_from = 0usize;

        while search_from < text.len() {
            let Some(m) = ac.find(&text[search_from..]) else {
                break;
            };
            let abs_start = search_from + m.start();
            let abs_end = search_from + m.end();
            let tok = &self.added_tokens[m.pattern().as_usize()];

            if tok.single_word && !is_single_word_match(text, abs_start, abs_end) {
                if self.skip_rejected_added_match {
                    search_from = abs_end;
                    continue;
                }
                // Check if another added token starting at `abs_start` satisfies
                // single-word constraints (preferring longest valid match).
                if let Some((alt_id, alt_tok, alt_end)) =
                    self.find_fallback_added_at(text, abs_start, abs_end)
                {
                    let (eff_start, eff_end) =
                        apply_strip_bounds(text, emitted_up_to, abs_start, alt_end, alt_tok);
                    if eff_start > emitted_up_to {
                        segments.push(Segment::Text(&text[emitted_up_to..eff_start]));
                    }
                    segments.push(Segment::Added(alt_id));
                    emitted_up_to = eff_end;
                    search_from = eff_end;
                    continue;
                }
                // Advance past the first UTF-8 character of the rejected match.
                let step = text[abs_start..].chars().next().map_or(1, char::len_utf8);
                search_from = abs_start + step;
                continue;
            }

            let (eff_start, eff_end) =
                apply_strip_bounds(text, emitted_up_to, abs_start, abs_end, tok);
            if eff_start > emitted_up_to {
                segments.push(Segment::Text(&text[emitted_up_to..eff_start]));
            }
            segments.push(Segment::Added(tok.id));
            emitted_up_to = eff_end;
            search_from = eff_end;
        }

        if emitted_up_to < text.len() {
            segments.push(Segment::Text(&text[emitted_up_to..]));
        }
        segments
    }

    fn find_fallback_added_at(
        &self,
        text: &str,
        abs_start: usize,
        rejected_end: usize,
    ) -> Option<(u32, &AddedToken, usize)> {
        let tail = &text[abs_start..];
        let rejected_len = rejected_end - abs_start;
        let mut best: Option<(u32, &AddedToken, usize)> = None;
        for tok in &self.added_tokens {
            let len = tok.content.len();
            if len == 0 || len >= rejected_len || !tail.starts_with(&tok.content) {
                continue;
            }
            let end = abs_start + len;
            if tok.single_word && !is_single_word_match(text, abs_start, end) {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, _, best_end)) => end > best_end,
            };
            if replace {
                best = Some((tok.id, tok, end));
            }
        }
        best
    }

    fn encode_normal_segment(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut pieces: Vec<String> = vec![text.to_string()];
        for step in &self.pre_tokenizer {
            pieces = apply_pre_tokenizer_step(step, pieces)?;
        }
        for piece in pieces {
            if piece.is_empty() {
                continue;
            }
            self.bpe_encode_piece(&piece, out)?;
        }
        Ok(())
    }

    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        if self.ignore_merges {
            if let Some(&id) = self.token_to_id.get(piece) {
                out.push(id);
                return Ok(());
            }
        }
        // Fast path for single-character pieces.
        let mut chars = piece.chars();
        if let Some(first) = chars.next() {
            if chars.next().is_none() {
                let mut buf = [0u8; 4];
                let s = first.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    out.push(id);
                    return Ok(());
                }
            }
        }

        // Initialize doubly-linked symbol list matching HF `Word::merge_all`.
        #[derive(Clone, Copy)]
        struct Symbol {
            id: u32,
            prev: Option<usize>,
            next: Option<usize>,
            alive: bool,
        }

        let mut symbols: Vec<Symbol> = Vec::with_capacity(piece.chars().count());
        let mut char_buf = [0u8; 4];
        for ch in piece.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                let idx = symbols.len();
                symbols.push(Symbol {
                    id,
                    prev: idx.checked_sub(1),
                    next: None,
                    alive: true,
                });
                if idx > 0 {
                    symbols[idx - 1].next = Some(idx);
                }
            } else if self.byte_fallback {
                for &b in s.as_bytes() {
                    let tag = format!("<0x{b:02X}>");
                    let id = self
                        .token_to_id
                        .get(&tag)
                        .copied()
                        .or(self.unk_token_id)
                        .ok_or_else(|| {
                            TokenizerError::Encoding(format!(
                                "byte fallback token {tag:?} not found in vocabulary"
                            ))
                        })?;
                    let idx = symbols.len();
                    symbols.push(Symbol {
                        id,
                        prev: idx.checked_sub(1),
                        next: None,
                        alive: true,
                    });
                    if idx > 0 {
                        symbols[idx - 1].next = Some(idx);
                    }
                }
            } else if let Some(unk) = self.unk_token_id {
                let idx = symbols.len();
                symbols.push(Symbol {
                    id: unk,
                    prev: idx.checked_sub(1),
                    next: None,
                    alive: true,
                });
                if idx > 0 {
                    symbols[idx - 1].next = Some(idx);
                }
            } else if matches!(self.missing_symbol, MissingSymbol::Reject) {
                return Err(TokenizerError::Encoding(format!(
                    "character {ch:?} (U+{:04X}) is not in BPE vocabulary and no unk_token is configured",
                    ch as u32
                )));
            }
        }

        if symbols.len() <= 1 {
            if let Some(sym) = symbols.first() {
                out.push(sym.id);
            }
            return Ok(());
        }

        // Min-heap ordered by `(rank ASC, left_pos ASC)`.
        // Stores `(rank, left_pos, expected_left_id, expected_right_id, new_id)`.
        type MergeCandidate = (u32, usize, u32, u32, u32);
        let mut heap: BinaryHeap<Reverse<MergeCandidate>> =
            BinaryHeap::with_capacity(symbols.len());

        for i in 0..symbols.len() {
            if let Some(j) = symbols[i].next {
                let pair = (symbols[i].id, symbols[j].id);
                if let Some(&(rank, new_id)) = self.merges.get(&pair) {
                    heap.push(Reverse((rank, i, pair.0, pair.1, new_id)));
                }
            }
        }

        while let Some(Reverse((_, pos, expected_left, expected_right, new_id))) = heap.pop() {
            if !symbols[pos].alive || symbols[pos].id != expected_left {
                continue;
            }
            let Some(right_pos) = symbols[pos].next else {
                continue;
            };
            if !symbols[right_pos].alive || symbols[right_pos].id != expected_right {
                continue;
            }

            // Merge `pos` and `right_pos` into `pos`.
            symbols[pos].id = new_id;
            let next_after = symbols[right_pos].next;
            symbols[pos].next = next_after;
            symbols[right_pos].alive = false;
            if let Some(after) = next_after {
                symbols[after].prev = Some(pos);
                let pair = (symbols[pos].id, symbols[after].id);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    heap.push(Reverse((rank, pos, pair.0, pair.1, merged)));
                }
            }
            if let Some(before) = symbols[pos].prev {
                let pair = (symbols[before].id, symbols[pos].id);
                if let Some(&(rank, merged)) = self.merges.get(&pair) {
                    heap.push(Reverse((rank, before, pair.0, pair.1, merged)));
                }
            }
        }

        // Walk surviving linked list from head (index 0 is always alive).
        let mut cursor = Some(0usize);
        while let Some(idx) = cursor {
            if symbols[idx].alive {
                out.push(symbols[idx].id);
            }
            cursor = symbols[idx].next;
        }
        Ok(())
    }
}

enum Segment<'a> {
    Text(&'a str),
    Added(u32),
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_single_word_match(text: &str, start: usize, end: usize) -> bool {
    let matched = &text[start..end];
    let starts_word = matched.chars().next().is_some_and(is_word_char);
    let ends_word = matched.chars().next_back().is_some_and(is_word_char);
    if starts_word && text[..start].chars().next_back().is_some_and(is_word_char) {
        return false;
    }
    if ends_word && text[end..].chars().next().is_some_and(is_word_char) {
        return false;
    }
    true
}

fn apply_strip_bounds(
    text: &str,
    min_start: usize,
    mut start: usize,
    mut end: usize,
    tok: &AddedToken,
) -> (usize, usize) {
    if tok.lstrip {
        let prefix = &text[min_start..start];
        let trimmed = prefix.trim_end_matches(char::is_whitespace);
        start = min_start + trimmed.len();
    }
    if tok.rstrip {
        let suffix = &text[end..];
        let trimmed = suffix.trim_start_matches(char::is_whitespace);
        end = text.len() - trimmed.len();
    }
    (start, end)
}

fn apply_pre_tokenizer_step(step: &PreTokenizerStep, input: Vec<String>) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(input.len() * 2);
    match step {
        PreTokenizerStep::Digits { individual_digits } => {
            for piece in input {
                split_digits(&piece, *individual_digits, &mut out);
            }
        }
        PreTokenizerStep::ByteLevel {
            add_prefix_space,
            use_regex,
        } => {
            let regex = if *use_regex { Some(gpt2_regex()) } else { None };
            for piece in input {
                if piece.is_empty() {
                    continue;
                }
                let prepared = if *add_prefix_space && !piece.starts_with(' ') {
                    format!(" {piece}")
                } else {
                    piece
                };
                if let Some(re) = regex {
                    let mut pos = 0usize;
                    while pos < prepared.len() {
                        match re.find_from_pos(&prepared, pos) {
                            Ok(Some(m)) => {
                                if m.start() > pos {
                                    out.push(encode_bytes_to_unicode(&prepared[pos..m.start()]));
                                }
                                if m.end() > m.start() {
                                    out.push(encode_bytes_to_unicode(m.as_str()));
                                    pos = m.end();
                                } else {
                                    // Zero-width match safeguard.
                                    let step =
                                        prepared[pos..].chars().next().map_or(1, char::len_utf8);
                                    out.push(encode_bytes_to_unicode(&prepared[pos..pos + step]));
                                    pos += step;
                                }
                            }
                            Ok(None) => {
                                out.push(encode_bytes_to_unicode(&prepared[pos..]));
                                break;
                            }
                            Err(err) => {
                                return Err(TokenizerError::Encoding(format!(
                                    "ByteLevel regex execution failed: {err}"
                                )));
                            }
                        }
                    }
                } else {
                    out.push(encode_bytes_to_unicode(&prepared));
                }
            }
        }
        PreTokenizerStep::SplitRegex {
            regex,
            behavior,
            invert,
            ..
        } => {
            for piece in input {
                split_by_regex(&piece, regex, *behavior, *invert, &mut out)?;
            }
        }
        PreTokenizerStep::SplitString {
            pattern,
            behavior,
            invert,
        } => {
            for piece in input {
                split_by_string(&piece, pattern, *behavior, *invert, &mut out);
            }
        }
    }
    Ok(out)
}

fn gpt2_regex() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(GPT2_REGEX).expect("valid static GPT2_REGEX"))
}

fn split_digits(text: &str, individual_digits: bool, out: &mut Vec<String>) {
    if text.is_empty() {
        return;
    }
    let mut start = 0usize;
    let mut in_digits = false;
    for (idx, ch) in text.char_indices() {
        let is_digit = ch.is_numeric();
        if individual_digits {
            if is_digit {
                if idx > start {
                    out.push(text[start..idx].to_string());
                }
                let next = idx + ch.len_utf8();
                out.push(text[idx..next].to_string());
                start = next;
            }
        } else if idx == 0 {
            in_digits = is_digit;
        } else if is_digit != in_digits {
            out.push(text[start..idx].to_string());
            start = idx;
            in_digits = is_digit;
        }
    }
    if start < text.len() {
        out.push(text[start..].to_string());
    }
}

fn split_by_regex(
    text: &str,
    regex: &Regex,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    let mut matches: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos <= text.len() {
        match regex.find_from_pos(text, pos) {
            Ok(Some(m)) => {
                if m.start() == m.end() {
                    if pos == text.len() {
                        break;
                    }
                    let step = text[pos..].chars().next().map_or(1, char::len_utf8);
                    pos += step;
                    continue;
                }
                matches.push((m.start(), m.end()));
                pos = m.end();
            }
            Ok(None) => break,
            Err(err) => {
                return Err(TokenizerError::Encoding(format!(
                    "Split regex execution failed: {err}"
                )));
            }
        }
    }
    apply_split_ranges(text, &matches, behavior, invert, out);
    Ok(())
}

fn split_by_string(
    text: &str,
    pattern: &str,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) {
    if text.is_empty() || pattern.is_empty() {
        if !text.is_empty() {
            out.push(text.to_string());
        }
        return;
    }
    let matches: Vec<(usize, usize)> = text
        .match_indices(pattern)
        .map(|(s, m)| (s, s + m.len()))
        .collect();
    apply_split_ranges(text, &matches, behavior, invert, out);
}

fn apply_split_ranges(
    text: &str,
    matches: &[(usize, usize)],
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<String>,
) {
    // Build raw spans `(start, end, is_delimiter)`.
    let mut spans: Vec<(usize, usize, bool)> = Vec::with_capacity(matches.len() * 2 + 1);
    let mut cursor = 0usize;
    for &(s, e) in matches {
        if s > cursor {
            spans.push((cursor, s, invert));
        }
        spans.push((s, e, !invert));
        cursor = e;
    }
    if cursor < text.len() {
        spans.push((cursor, text.len(), invert));
    }

    match behavior {
        SplitBehavior::Isolated => {
            for (s, e, _) in spans {
                if e > s {
                    out.push(text[s..e].to_string());
                }
            }
        }
        SplitBehavior::Removed => {
            for (s, e, is_delim) in spans {
                if !is_delim && e > s {
                    out.push(text[s..e].to_string());
                }
            }
        }
        SplitBehavior::MergedWithPrevious => {
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (s, e, is_delim) in spans {
                if e <= s {
                    continue;
                }
                if is_delim {
                    if let Some(last) = merged.last_mut() {
                        last.1 = e;
                    } else {
                        merged.push((s, e));
                    }
                } else {
                    merged.push((s, e));
                }
            }
            for (s, e) in merged {
                out.push(text[s..e].to_string());
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut i = 0usize;
            while i < spans.len() {
                let (s, mut e, is_delim) = spans[i];
                if is_delim && i + 1 < spans.len() && !spans[i + 1].2 {
                    e = spans[i + 1].1;
                    i += 2;
                } else {
                    i += 1;
                }
                if e > s {
                    out.push(text[s..e].to_string());
                }
            }
        }
    }
}
