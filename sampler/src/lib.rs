//! Deterministic seeded token sampling, repetition penalty, and stopping controls.
//!
//! # Sampling Operation Order & Numerical Behavior
//!
//! Given raw vocabulary logits `l[0..V]` in `f32` and history `history_tokens`:
//!
//! 1. **Input validation**: `logits` must be non-empty, `V <= u32::MAX`, and contain
//!    at least one finite (or non-NaN) entry; any `NaN` logit is rejected explicitly.
//! 2. **Repetition penalty** (when `repetition_penalty != 1.0`):
//!    Following the Keskar et al. (CTRL) / Hugging Face `RepetitionPenaltyLogitsProcessor`
//!    convention, for each distinct token ID `t < V` appearing in `history_tokens`:
//!    - if `l[t] > 0.0`: `l[t] = l[t] / repetition_penalty`
//!    - else (`l[t] <= 0.0`): `l[t] = l[t] * repetition_penalty`
//!
//!    Applying repetition penalty before temperature/greedy ensures it affects both
//!    greedy and stochastic decoding identically.
//! 3. **Greedy decoding** (when `temperature == 0.0` or `top_k == Some(1)`):
//!    Selects `argmax_t l[t]` with deterministic lowest-token-ID tie-breaking.
//!    Does not advance the PRNG.
//! 4. **Temperature scaling** (when `temperature > 0.0`):
//!    Divides every logit by `temperature` in `f64` (`f64::from(l[t]) / f64::from(temperature)`).
//!    Using `f64` avoids intermediate overflow/underflow for extreme temperatures.
//! 5. **Top-k filtering** (when `top_k` is `Some(k)` with `k < V`):
//!    Sorts candidates by `(scaled_logit DESC, token_id ASC)` and keeps the first `k`.
//! 6. **Numerically stable softmax**:
//!    Computes `m = max_i scaled_logit[i]` over remaining candidates; if `!m.is_finite()`,
//!    rejects with `SamplingError::NonFiniteLogits`. Computes `w_i = exp(scaled_logit[i] - m)`
//!    in `f64`, sums `Z = sum_i w_i`, and forms normalized probabilities `p_i = w_i / Z`.
//! 7. **Top-p (nucleus) filtering** (when `top_p < 1.0`):
//!    Candidates are already sorted by `(prob DESC, token_id ASC)`. Retains the minimal
//!    prefix whose cumulative probability reaches or exceeds `f64::from(top_p)` (always
//!    retaining at least the single highest-probability token), then renormalizes
//!    retained probabilities to sum to `1.0`.
//! 8. **Categorical draw**:
//!    Draws a uniform `u in [0.0, 1.0)` from [`DeterministicRng`] (`Xoshiro256PlusPlus`
//!    seeded via `SplitMix64`) using the top 53 bits (`(next_u64() >> 11) * 2^-53`)
//!    and picks the first retained token whose cumulative probability exceeds `u`
//!    (falling back to the last retained token on floating-point rounding).
#![forbid(unsafe_code)]

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SamplingError {
    #[error("invalid sampling configuration: {0}")]
    InvalidConfig(String),
    #[error("logits slice must not be empty")]
    EmptyLogits,
    #[error("logits contain NaN at token id {token_id}")]
    NaNLogit { token_id: usize },
    #[error("no finite candidate logits available for sampling")]
    NonFiniteLogits,
    #[error("vocabulary size {0} exceeds u32::MAX")]
    VocabOverflow(usize),
}

pub type Result<T> = std::result::Result<T, SamplingError>;

/// Validated sampling parameters for autoregressive next-token selection.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    /// `0.0` enables deterministic greedy decoding; `> 0.0` enables stochastic sampling.
    pub temperature: f32,
    /// Optional top-k candidate truncation (`None` disables top-k; `Some(0)` is rejected).
    pub top_k: Option<usize>,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]`. `1.0` disables top-p.
    pub top_p: f32,
    /// Repetition penalty factor (`> 0.0`, finite). `1.0` disables repetition penalty.
    pub repetition_penalty: f32,
    /// Deterministic PRNG seed for reproducible stochastic sampling.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self::greedy()
    }
}

impl SamplingConfig {
    /// Deterministic greedy decoding (`temperature = 0.0`, no top-k/top-p/penalty).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplingError::InvalidConfig(format!(
                "temperature must be finite and >= 0.0, got {}",
                self.temperature
            )));
        }
        if let Some(k) = self.top_k {
            if k == 0 {
                return Err(SamplingError::InvalidConfig(
                    "top_k must be >= 1 when specified (use None to disable)".into(),
                ));
            }
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplingError::InvalidConfig(format!(
                "top_p must be finite and in (0.0, 1.0], got {}",
                self.top_p
            )));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SamplingError::InvalidConfig(format!(
                "repetition_penalty must be finite and > 0.0, got {}",
                self.repetition_penalty
            )));
        }
        Ok(())
    }

    /// Returns `true` when sampling is strictly deterministic greedy selection.
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 || self.top_k == Some(1)
    }
}

/// Platform-independent `Xoshiro256++` PRNG initialized via `SplitMix64`.
///
/// Produces identical bit sequences across all platforms and endiannesses for
/// the same 64-bit seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeterministicRng {
    state: [u64; 4],
}

impl DeterministicRng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let state = [next_sm(), next_sm(), next_sm(), next_sm()];
        Self { state }
    }

    /// Generate the next uniform `u64` via Xoshiro256++.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generate a uniform `f64` in `[0.0, 1.0)` using the top 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

/// Stateful token sampler implementing the documented sampling operation order.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplingConfig,
    rng: DeterministicRng,
    /// Reusable candidate scratch buffer to avoid per-token heap churn on large vocabularies.
    candidates: Vec<(u32, f64)>,
    /// Reusable sorted unique history token buffer (`O(|history|)` repetition penalty).
    unique_history: Vec<u32>,
}

impl Sampler {
    pub fn new(config: SamplingConfig) -> Result<Self> {
        config.validate()?;
        let rng = DeterministicRng::from_seed(config.seed);
        Ok(Self {
            config,
            rng,
            candidates: Vec::new(),
            unique_history: Vec::new(),
        })
    }

    pub fn config(&self) -> &SamplingConfig {
        &self.config
    }

    /// Select the next token ID from `logits` given the previously seen
    /// `history_tokens` (prompt + already-generated tokens).
    pub fn sample(&mut self, logits: &[f32], history_tokens: &[u32]) -> Result<u32> {
        if logits.is_empty() {
            return Err(SamplingError::EmptyLogits);
        }
        if logits.len() - 1 > u32::MAX as usize {
            return Err(SamplingError::VocabOverflow(logits.len()));
        }

        // Validate no NaN values up front (reporting earliest NaN token ID).
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_nan() {
                return Err(SamplingError::NaNLogit { token_id: idx });
            }
        }

        // Collect sorted unique in-range history tokens once in O(|history| log |history|)
        // instead of allocating a HashSet and probing it V times.
        let apply_penalty = (self.config.repetition_penalty - 1.0).abs() > f32::EPSILON;
        self.unique_history.clear();
        if apply_penalty && !history_tokens.is_empty() {
            let vocab_len = logits.len();
            self.unique_history.extend(
                history_tokens
                    .iter()
                    .copied()
                    .filter(|&tok| (tok as usize) < vocab_len),
            );
            self.unique_history.sort_unstable();
            self.unique_history.dedup();
        }
        let penalty = f64::from(self.config.repetition_penalty);

        // Step 3: Greedy fast path (deterministic argmax, lowest token ID breaks ties).
        if self.config.is_greedy() {
            let mut best_id: Option<u32> = None;
            let mut best_val = f64::NEG_INFINITY;
            if self.unique_history.is_empty() {
                for (idx, &raw) in logits.iter().enumerate() {
                    let v = f64::from(raw);
                    if best_id.is_none() || v > best_val {
                        best_val = v;
                        best_id = Some(idx as u32);
                    }
                }
            } else {
                let mut h_idx = 0usize;
                let h_len = self.unique_history.len();
                for (idx, &raw) in logits.iter().enumerate() {
                    let mut v = f64::from(raw);
                    if h_idx < h_len && self.unique_history[h_idx] as usize == idx {
                        h_idx += 1;
                        v = if v > 0.0 { v / penalty } else { v * penalty };
                    }
                    if best_id.is_none() || v > best_val {
                        best_val = v;
                        best_id = Some(idx as u32);
                    }
                }
            }
            if !best_val.is_finite() {
                return Err(SamplingError::NonFiniteLogits);
            }
            return Ok(best_id.expect("logits is non-empty"));
        }

        // Step 4: Temperature scaling into reusable candidate buffer.
        let temp = f64::from(self.config.temperature);
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (idx, &raw) in logits.iter().enumerate() {
            self.candidates.push((idx as u32, f64::from(raw) / temp));
        }
        for &tok in &self.unique_history {
            let idx = tok as usize;
            let raw = f64::from(logits[idx]);
            let adj = if raw > 0.0 {
                raw / penalty
            } else {
                raw * penalty
            };
            self.candidates[idx].1 = adj / temp;
        }

        // Step 5: Order candidates descending by scaled logit, ascending by token ID.
        // When `top_k < V`, `select_nth_unstable_by` isolates the exact top-k set in
        // O(V) time under the strict total order `(scaled_logit DESC, token_id ASC)`,
        // then sorts only those `k` elements — bit-for-bit identical to a full sort.
        let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if let Some(k) = self.config.top_k {
            if k < self.candidates.len() {
                self.candidates.select_nth_unstable_by(k - 1, cmp);
                self.candidates.truncate(k);
                self.candidates.sort_unstable_by(cmp);
            } else {
                self.candidates.sort_unstable_by(cmp);
            }
        } else {
            self.candidates.sort_unstable_by(cmp);
        }

        // Step 6: Numerically stable softmax in f64.
        let max_logit = self.candidates[0].1;
        if !max_logit.is_finite() {
            return Err(SamplingError::NonFiniteLogits);
        }
        let mut sum_exp = 0.0f64;
        for (_, score) in &mut self.candidates {
            let w = if score.is_finite() {
                (*score - max_logit).exp()
            } else {
                0.0
            };
            *score = w;
            sum_exp += w;
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            return Err(SamplingError::NonFiniteLogits);
        }
        for (_, prob) in &mut self.candidates {
            *prob /= sum_exp;
        }

        // Step 7: Top-p (nucleus) filtering.
        if self.config.top_p < 1.0 {
            let threshold = f64::from(self.config.top_p);
            let mut cumulative = 0.0f64;
            let mut keep = 0usize;
            for &(_, p) in &self.candidates {
                cumulative += p;
                keep += 1;
                if cumulative >= threshold {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
            let renorm: f64 = self.candidates.iter().map(|&(_, p)| p).sum();
            if renorm > 0.0 {
                for (_, p) in &mut self.candidates {
                    *p /= renorm;
                }
            }
        }

        // Step 8: Categorical draw.
        let u = self.rng.next_f64();
        let mut cumulative = 0.0f64;
        for &(token_id, prob) in &self.candidates {
            cumulative += prob;
            if u < cumulative {
                return Ok(token_id);
            }
        }
        Ok(self.candidates.last().expect("at least one candidate").0)
    }
}

/// Stopping controls for an autoregressive generation session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopConfig {
    /// Maximum number of newly generated tokens (`0` generates no tokens).
    pub max_new_tokens: usize,
    /// Token IDs that immediately terminate generation (not emitted as output text).
    pub eos_token_ids: Vec<u32>,
    /// Literal UTF-8 stop sequences checked against newly generated text.
    pub stop_sequences: Vec<String>,
    /// Optional user-specified context length cap (`prompt + generated`).
    pub max_context_len: Option<usize>,
}

impl Default for StopConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            eos_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
            max_context_len: None,
        }
    }
}

impl StopConfig {
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(ctx) = self.max_context_len {
            if ctx == 0 {
                return Err(SamplingError::InvalidConfig(
                    "max_context_len must be >= 1 when specified".into(),
                ));
            }
        }
        for seq in &self.stop_sequences {
            if seq.is_empty() {
                return Err(SamplingError::InvalidConfig(
                    "stop sequences must not be empty".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Reason why autoregressive generation terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Reached `max_new_tokens`.
    MaxNewTokens,
    /// Encountered an end-of-sequence token ID.
    EosToken(u32),
    /// Encountered one of the configured literal stop sequences.
    StopSequence(String),
    /// Reached the effective model or user context length limit.
    ContextLengthLimit,
}

/// Streaming stop-sequence detector with suffix holdback.
///
/// Buffers only the shortest trailing suffix that could still complete one of
/// the configured `stop_sequences`, emitting safe prefix chunks immediately and
/// never leaking a matched stop sequence to the caller.
#[derive(Debug, Clone)]
pub struct StopSequenceFilter {
    stop_sequences: Vec<String>,
    pending: String,
    matched: Option<String>,
}

impl StopSequenceFilter {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        Self {
            stop_sequences,
            pending: String::new(),
            matched: None,
        }
    }

    /// Push a newly decoded UTF-8 text chunk.
    ///
    /// Returns `(safe_chunk_to_emit, matched_stop_sequence)`. When
    /// `matched_stop_sequence` is `Some(_)`, `safe_chunk_to_emit` contains all
    /// text strictly before the earliest stop-sequence match and the filter
    /// enters the matched state.
    pub fn push(&mut self, chunk: &str) -> (String, Option<String>) {
        if self.matched.is_some() {
            return (String::new(), self.matched.clone());
        }
        if self.stop_sequences.is_empty() {
            return (chunk.to_string(), None);
        }
        self.pending.push_str(chunk);

        // Find the earliest stop sequence occurrence in `self.pending`.
        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stop_sequences {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                let replace = match earliest {
                    None => true,
                    Some((best_pos, best_stop)) => {
                        pos < best_pos || (pos == best_pos && stop.len() > best_stop.len())
                    }
                };
                if replace {
                    earliest = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, stop)) = earliest {
            let emit = self.pending[..pos].to_string();
            let stop_owned = stop.to_string();
            self.pending.clear();
            self.matched = Some(stop_owned.clone());
            return (emit, Some(stop_owned));
        }

        // Compute the longest suffix of `self.pending` that is a proper prefix
        // of any stop sequence (respecting UTF-8 char boundaries).
        let holdback = self.longest_partial_prefix_len();
        let emit_len = self.pending.len() - holdback;
        if emit_len == 0 {
            return (String::new(), None);
        }
        let emit = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        (emit, None)
    }

    /// Flush any held-back non-matching suffix when generation ends without
    /// hitting a stop sequence.
    pub fn finish(&mut self) -> String {
        if self.matched.is_some() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }

    fn longest_partial_prefix_len(&self) -> usize {
        let mut max_hold = 0usize;
        let max_stop = self
            .stop_sequences
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0);
        if max_stop <= 1 {
            return 0;
        }
        // Only suffixes shorter than the longest stop sequence can be a proper prefix.
        let search_start = self.pending.len().saturating_sub(max_stop - 1);
        for (idx, _) in self.pending.char_indices() {
            if idx < search_start {
                continue;
            }
            let suffix = &self.pending[idx..];
            if self
                .stop_sequences
                .iter()
                .any(|stop| stop.len() > suffix.len() && stop.starts_with(suffix))
            {
                max_hold = suffix.len();
                break;
            }
        }
        max_hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_selects_argmax_with_lowest_id_tie_break() {
        let mut sampler = Sampler::new(SamplingConfig::greedy()).unwrap();
        let logits = [1.0f32, 3.5, 3.5, 2.0];
        assert_eq!(sampler.sample(&logits, &[]).unwrap(), 1);
    }

    #[test]
    fn repetition_penalty_follows_signed_convention() {
        let cfg = SamplingConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingConfig::greedy()
        };
        let mut sampler = Sampler::new(cfg).unwrap();
        // Positive logit 3.0 -> 1.5 (loses to 2.0).
        let logits = [2.0f32, 3.0, -1.0];
        assert_eq!(sampler.sample(&logits, &[1]).unwrap(), 0);

        // Negative logit -1.0 -> -2.0 (loses to -1.5).
        let neg_logits = [-1.5f32, -1.0];
        assert_eq!(sampler.sample(&neg_logits, &[1]).unwrap(), 0);

        // Duplicate history tokens apply the penalty only once.
        let dup_logits = [1.4f32, 3.0];
        assert_eq!(sampler.sample(&dup_logits, &[1, 1, 1]).unwrap(), 1);
    }

    #[test]
    fn seeded_sampling_is_reproducible_and_distinct_across_seeds() {
        let logits = [0.2f32, 0.5, 0.8, 0.9, 1.1, 0.7, 0.4, 0.6];
        let mut s1 = Sampler::new(SamplingConfig {
            temperature: 0.9,
            top_k: Some(6),
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 42,
        })
        .unwrap();
        let mut s2 = Sampler::new(SamplingConfig {
            temperature: 0.9,
            top_k: Some(6),
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 42,
        })
        .unwrap();
        let mut s3 = Sampler::new(SamplingConfig {
            temperature: 0.9,
            top_k: Some(6),
            top_p: 0.95,
            repetition_penalty: 1.0,
            seed: 99,
        })
        .unwrap();

        let seq1: Vec<u32> = (0..32).map(|_| s1.sample(&logits, &[]).unwrap()).collect();
        let seq2: Vec<u32> = (0..32).map(|_| s2.sample(&logits, &[]).unwrap()).collect();
        let seq3: Vec<u32> = (0..32).map(|_| s3.sample(&logits, &[]).unwrap()).collect();

        assert_eq!(seq1, seq2);
        assert_ne!(seq1, seq3);
    }

    #[test]
    fn top_k_and_top_p_restrict_candidate_set() {
        let logits = [0.0f32, 10.0, 9.5, -5.0, -6.0];
        let mut sampler = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_k: Some(2),
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 7,
        })
        .unwrap();
        for _ in 0..64 {
            let tok = sampler.sample(&logits, &[]).unwrap();
            assert!(tok == 1 || tok == 2, "unexpected token {tok}");
        }

        // With top_p = 0.5 and token 1 having prob > 0.62, only token 1 survives.
        let mut nucleus = Sampler::new(SamplingConfig {
            temperature: 1.0,
            top_k: None,
            top_p: 0.5,
            repetition_penalty: 1.0,
            seed: 7,
        })
        .unwrap();
        for _ in 0..32 {
            assert_eq!(nucleus.sample(&logits, &[]).unwrap(), 1);
        }
    }

    #[test]
    fn rejects_invalid_configs_and_bad_logits() {
        for bad in [
            SamplingConfig {
                temperature: -0.1,
                ..SamplingConfig::greedy()
            },
            SamplingConfig {
                temperature: f32::NAN,
                ..SamplingConfig::greedy()
            },
            SamplingConfig {
                top_k: Some(0),
                ..SamplingConfig::greedy()
            },
            SamplingConfig {
                top_p: 0.0,
                ..SamplingConfig::greedy()
            },
            SamplingConfig {
                top_p: 1.1,
                ..SamplingConfig::greedy()
            },
            SamplingConfig {
                repetition_penalty: 0.0,
                ..SamplingConfig::greedy()
            },
        ] {
            assert!(Sampler::new(bad).is_err());
        }

        let mut sampler = Sampler::new(SamplingConfig::greedy()).unwrap();
        assert_eq!(sampler.sample(&[], &[]), Err(SamplingError::EmptyLogits));
        assert_eq!(
            sampler.sample(&[0.0, f32::NAN], &[]),
            Err(SamplingError::NaNLogit { token_id: 1 })
        );
        assert_eq!(
            sampler.sample(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[]),
            Err(SamplingError::NonFiniteLogits)
        );
    }

    #[test]
    fn stop_sequence_filter_holds_back_partial_matches_and_strips_stop() {
        let mut filter = StopSequenceFilter::new(vec!["\nUser:".into(), "END".into()]);
        let (a, m) = filter.push("Hello world\nUs");
        assert_eq!(a, "Hello world");
        assert!(m.is_none());

        let (b, m) = filter.push("er: next");
        assert_eq!(b, "");
        assert_eq!(m.as_deref(), Some("\nUser:"));
        assert_eq!(filter.finish(), "");

        // Non-matching partial prefix flushes on finish.
        let mut filter2 = StopSequenceFilter::new(vec!["END".into()]);
        let (c, m) = filter2.push("Done EN");
        assert_eq!(c, "Done ");
        assert!(m.is_none());
        assert_eq!(filter2.finish(), "EN");
    }

    #[test]
    fn fast_top_k_and_sorted_penalty_match_full_sort_reference_bit_for_bit() {
        use std::collections::HashSet;

        // Independent naive O(V log V) + HashSet oracle matching the documented contract.
        fn reference_sample(
            cfg: &SamplingConfig,
            rng: &mut DeterministicRng,
            logits: &[f32],
            history: &[u32],
        ) -> u32 {
            let seen: HashSet<u32> = history.iter().copied().collect();
            let penalty = f64::from(cfg.repetition_penalty);
            let temp = f64::from(cfg.temperature);
            let mut cands: Vec<(u32, f64)> = logits
                .iter()
                .enumerate()
                .map(|(i, &raw)| {
                    let mut v = f64::from(raw);
                    if (cfg.repetition_penalty - 1.0).abs() > f32::EPSILON
                        && seen.contains(&(i as u32))
                    {
                        v = if v > 0.0 { v / penalty } else { v * penalty };
                    }
                    (i as u32, v / temp)
                })
                .collect();
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if let Some(k) = cfg.top_k {
                cands.truncate(k);
            }
            let max_l = cands[0].1;
            let mut sum_e = 0.0f64;
            for (_, s) in &mut cands {
                let w = if s.is_finite() {
                    (*s - max_l).exp()
                } else {
                    0.0
                };
                *s = w;
                sum_e += w;
            }
            for (_, p) in &mut cands {
                *p /= sum_e;
            }
            if cfg.top_p < 1.0 {
                let mut cum = 0.0f64;
                let mut keep = 0usize;
                for &(_, p) in &cands {
                    cum += p;
                    keep += 1;
                    if cum >= f64::from(cfg.top_p) {
                        break;
                    }
                }
                cands.truncate(keep.max(1));
                let renorm: f64 = cands.iter().map(|&(_, p)| p).sum();
                for (_, p) in &mut cands {
                    *p /= renorm;
                }
            }
            let u = rng.next_f64();
            let mut cum = 0.0f64;
            for &(id, p) in &cands {
                cum += p;
                if u < cum {
                    return id;
                }
            }
            cands.last().unwrap().0
        }

        // Include deliberate exact ties, negative values, and out-of-range history IDs.
        let logits: Vec<f32> = (0..2048)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.1)
            .collect();
        let history = vec![5u32, 17, 5, 2047, 999_999, 0, 1024, 17];
        let cfg = SamplingConfig {
            temperature: 0.7,
            top_k: Some(40),
            top_p: 0.9,
            repetition_penalty: 1.15,
            seed: 12345,
        };
        let mut fast = Sampler::new(cfg.clone()).unwrap();
        let mut ref_rng = DeterministicRng::from_seed(cfg.seed);
        for _ in 0..40 {
            let a = fast.sample(&logits, &history).unwrap();
            let b = reference_sample(&cfg, &mut ref_rng, &logits, &history);
            assert_eq!(a, b);
        }
    }
}
