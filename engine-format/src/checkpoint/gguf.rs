//! Snapshot-backed GGUF v3 import for Llama, dense Dhir, sparse Dhir MoE,
//! dense Qwen2, and sparse OLMoE producer profiles.

mod dhir;
#[cfg(test)]
mod dhir_tests;
mod dhirmoe;
mod llama;
mod mapping;
mod olmoe;
mod parse;
mod qwen2;
#[cfg(test)]
mod tests;

use super::{invalid, Assets, Checkpoint, ConvertError, Options, Plan, Result, Source};
use crate::reader::{open_regular, private_snapshot};
use crate::wire::{require_eof, transfer};
use crate::{DType, Error, TensorEncoding, TOKENIZER};
use parse::Parsed;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

const GATHER_BYTES: usize = 64 * 1024;

pub(super) struct Tensor {
    shape: Vec<u64>,
    kind: u32,
    dtype: DType,
    encoding: TensorEncoding,
    offset: u64,
    len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Transform {
    Identity,
    Qk {
        head_dim: u64,
    },
    /// Contiguous slice for one expert along outermost axis 0 of a stacked
    /// rank-3 `[expert_count, rows, cols]` GGUF expert tensor.
    ExpertSlice {
        expert_index: u64,
        expert_count: u64,
        slice_bytes: u64,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Layout {
    Interleaved { head_dim: u64 },
    SplitHalf,
    SplitHalfMoe { expert_count: u64 },
}

impl Layout {
    /// Independently derive the expected payload transform from the canonical
    /// RIF role name, GGUF source tensor name, and validated source descriptor
    /// without trusting the writer's planned transform.
    fn expected_transform(self, plan: &Plan, tensor: &Tensor) -> Result<Transform> {
        match self {
            Self::Interleaved { head_dim }
                if plan.source.ends_with(".attn_q.weight")
                    || plan.source.ends_with(".attn_k.weight") =>
            {
                Ok(Transform::Qk { head_dim })
            }
            Self::SplitHalfMoe { expert_count } => {
                if let Some((layer, expert_index, proj)) = parse_canonical_expert_role(&plan.name) {
                    let expected_source = format!("blk.{layer}.ffn_{proj}_exps.weight");
                    if plan.source != expected_source {
                        return Err(invalid(format!(
                            "expert role {:?} expected stacked GGUF source {expected_source:?}, got {:?}",
                            plan.name, plan.source
                        )));
                    }
                    if expert_index >= expert_count {
                        return Err(invalid(format!(
                            "expert index {expert_index} out of range for expert_count {expert_count}"
                        )));
                    }
                    if tensor.shape.len() != 3
                        || tensor.shape[0] != expert_count
                        || tensor.shape[1..] != plan.shape[..]
                    {
                        return Err(invalid(format!(
                            "stacked expert source {:?} shape {:?} does not match expert_count={expert_count} and slice shape {:?}",
                            plan.source, tensor.shape, plan.shape
                        )));
                    }
                    let slice_bytes = tensor.encoding.payload_len(tensor.dtype, &plan.shape)?;
                    if slice_bytes.checked_mul(expert_count) != Some(tensor.len) {
                        return Err(invalid(format!(
                            "stacked expert source {:?} length {} does not equal {expert_count} * {slice_bytes}",
                            plan.source, tensor.len
                        )));
                    }
                    Ok(Transform::ExpertSlice {
                        expert_index,
                        expert_count,
                        slice_bytes,
                    })
                } else {
                    if plan.source.ends_with("_exps.weight") {
                        return Err(invalid(format!(
                            "non-expert role {:?} unexpectedly references stacked expert source {:?}",
                            plan.name, plan.source
                        )));
                    }
                    Ok(Transform::Identity)
                }
            }
            _ => Ok(Transform::Identity),
        }
    }
}

fn parse_canonical_expert_role(name: &str) -> Option<(u64, u64, &'static str)> {
    let rest = name.strip_prefix("layers.")?;
    let (layer_str, rest) = rest.split_once(".moe.experts.")?;
    let layer = layer_str.parse::<u64>().ok()?;
    let (expert_str, suffix) = rest.split_once('.')?;
    let expert = expert_str.parse::<u64>().ok()?;
    let proj = match suffix {
        "gate.weight" => "gate",
        "up.weight" => "up",
        "down.weight" => "down",
        _ => return None,
    };
    Some((layer, expert, proj))
}

pub(super) struct Weights {
    snapshot: RefCell<Snapshot>,
    pub tensors: BTreeMap<String, Tensor>,
    pub file_bytes: u64,
    pub payload_bytes: u64,
    pub planning_io: super::ReadStats,
    pub capture_time: Duration,
    pub planning_time: Duration,
    layout: Layout,
}

pub(super) fn load(path: &Path, options: &Options) -> Result<Checkpoint> {
    let started = Instant::now();
    if path
        .file_stem()
        .and_then(|name| name.to_str())
        .is_some_and(shard_name)
    {
        return Err(unsupported("sharded GGUF filename"));
    }
    let (file, len) = open_regular(path)?;
    if len > options.limits.max_file_bytes {
        return Err(Error::Limit("GGUF file length").into());
    }
    let mut file = BufReader::with_capacity(1 << 20, file);
    let mut snapshot = private_snapshot(options.snapshot_dir.as_deref())?;
    {
        let mut out = BufWriter::with_capacity(1 << 20, &mut snapshot);
        transfer(&mut file, len, |bytes| {
            out.write_all(bytes)?;
            Ok(())
        })?;
        out.flush()?;
    }
    require_eof(&mut file, "GGUF input grew during capture")?;
    snapshot.rewind()?;
    let capture_time = started.elapsed();
    let started = Instant::now();
    let mut snapshot = Snapshot {
        file: snapshot,
        position: 0,
        stats: Default::default(),
    };
    let parsed = Parsed::read(&mut snapshot, len, options.limits)?;
    let planning_io = std::mem::take(&mut snapshot.stats);
    let adapter = match parsed.architecture() {
        "llama" => llama::plan(&parsed, options)?,
        "dhir" => dhir::plan(&parsed, options)?,
        "dhirmoe" => dhirmoe::plan(&parsed, options)?,
        "qwen2" => qwen2::plan(&parsed, options)?,
        "olmoe" => olmoe::plan(&parsed, options)?,
        _ => unreachable!("parser admits only supported GGUF architectures"),
    };
    let metadata = mapping::provenance(&parsed, &adapter, options);
    let mapping::Adapter { plan, layout, .. } = adapter;
    let sections = if parsed.tokenizer.is_empty() {
        BTreeMap::new()
    } else {
        BTreeMap::from([(TOKENIZER, parsed.tokenizer)])
    };
    let payload_bytes = parsed.tensors.values().map(|tensor| tensor.len).sum();
    Ok(Checkpoint {
        metadata,
        config_bytes: 0,
        plan,
        source: Source::Gguf(Weights {
            snapshot: RefCell::new(snapshot),
            tensors: parsed.tensors,
            file_bytes: len,
            payload_bytes,
            planning_io,
            capture_time,
            planning_time: started.elapsed(),
            layout,
        }),
        assets: Assets {
            sections,
            source_bytes: 0,
        },
    })
}

fn shard_name(name: &str) -> bool {
    let Some((prefix, total)) = name.rsplit_once("-of-") else {
        return false;
    };
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    prefix
        .rsplit_once('-')
        .is_some_and(|(_, index)| digits(index) && digits(total))
}

fn unsupported(message: impl Into<String>) -> ConvertError {
    ConvertError::UnsupportedGguf(message.into())
}

struct Snapshot {
    file: File,
    position: u64,
    stats: super::ReadStats,
}

impl Read for Snapshot {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let read = self.file.read(out)?;
        self.position += read as u64;
        self.stats.bytes += read as u64;
        Ok(read)
    }
}

impl Seek for Snapshot {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let started = Instant::now();
        self.position = self.file.seek(to)?;
        self.stats.seek_time += started.elapsed();
        self.stats.seeks += 1;
        Ok(self.position)
    }
}

impl Weights {
    pub fn take_io(&self) -> super::ReadStats {
        std::mem::take(&mut self.snapshot.borrow_mut().stats)
    }

    pub fn reader(&self, plan: &Plan, verify: bool) -> Result<Payload<'_>> {
        let tensor = self
            .tensors
            .get(&plan.source)
            .ok_or_else(|| invalid(format!("missing GGUF source tensor {:?}", plan.source)))?;
        let transform = if verify {
            // Derive the expected operation independently from the canonical
            // role and source descriptor instead of accepting the writer's plan.
            self.layout.expected_transform(plan, tensor)?
        } else {
            plan.transform
        };
        let (base_offset, total_len, row_bytes) = match transform {
            Transform::Identity => (0, tensor.len, 0),
            Transform::Qk { .. } => {
                let row_bytes = tensor
                    .encoding
                    .payload_len(tensor.dtype, &tensor.shape[1..])?;
                (0, tensor.len, row_bytes)
            }
            Transform::ExpertSlice {
                expert_index,
                expert_count,
                slice_bytes,
            } => {
                if expert_index >= expert_count {
                    return Err(invalid("expert slice index out of bounds"));
                }
                let start = expert_index
                    .checked_mul(slice_bytes)
                    .ok_or(Error::Overflow)?;
                let end = start.checked_add(slice_bytes).ok_or(Error::Overflow)?;
                if end > tensor.len {
                    return Err(invalid("expert slice exceeds stacked GGUF tensor length"));
                }
                (start, slice_bytes, 0)
            }
        };
        Ok(Payload {
            snapshot: &self.snapshot,
            tensor,
            transform,
            base_offset,
            total_len,
            row_bytes,
            verify,
            emitted: 0,
            window: Vec::new(),
            window_start: 0,
        })
    }

    /// Independently verify that all stacked expert source tensors are covered
    /// completely, contiguously, and without overlap by the planned expert slices.
    pub fn verify_stacked_coverage(&self, plans: &[Plan]) -> Result<()> {
        let Layout::SplitHalfMoe { expert_count } = self.layout else {
            return Ok(());
        };
        let mut coverage: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
        for plan in plans {
            let tensor = self
                .tensors
                .get(&plan.source)
                .ok_or_else(|| invalid(format!("missing GGUF source tensor {:?}", plan.source)))?;
            if let Transform::ExpertSlice {
                expert_index,
                expert_count: expected_count,
                slice_bytes,
            } = self.layout.expected_transform(plan, tensor)?
            {
                if expected_count != expert_count {
                    return Err(invalid("expert slice count mismatch during verification"));
                }
                let start = expert_index
                    .checked_mul(slice_bytes)
                    .ok_or(Error::Overflow)?;
                let end = start.checked_add(slice_bytes).ok_or(Error::Overflow)?;
                coverage
                    .entry(plan.source.as_str())
                    .or_default()
                    .push((start, end));
            }
        }
        for (source_name, tensor) in &self.tensors {
            if !source_name.ends_with("_exps.weight") {
                continue;
            }
            let Some(ranges) = coverage.get_mut(source_name.as_str()) else {
                return Err(invalid(format!(
                    "stacked GGUF expert tensor {source_name:?} has no mapped RIF expert slices"
                )));
            };
            if ranges.len() as u64 != expert_count {
                return Err(invalid(format!(
                    "stacked GGUF expert tensor {source_name:?} mapped {} slices, expected {expert_count}",
                    ranges.len()
                )));
            }
            ranges.sort_unstable();
            let mut cursor = 0u64;
            for &(start, end) in ranges.iter() {
                if start != cursor || end <= start {
                    return Err(invalid(format!(
                        "stacked GGUF expert tensor {source_name:?} has overlapping or non-contiguous expert slice [{start}..{end}), expected start {cursor}"
                    )));
                }
                cursor = end;
            }
            if cursor != tensor.len {
                return Err(invalid(format!(
                    "stacked GGUF expert tensor {source_name:?} covered {cursor} of {} bytes",
                    tensor.len
                )));
            }
        }
        Ok(())
    }
}

pub(super) struct Payload<'a> {
    snapshot: &'a RefCell<Snapshot>,
    tensor: &'a Tensor,
    transform: Transform,
    base_offset: u64,
    total_len: u64,
    row_bytes: u64,
    verify: bool,
    emitted: u64,
    window: Vec<u8>,
    window_start: usize,
}

impl Payload<'_> {
    // Verify using the destination coordinate directly. The writer enumerates
    // each head's even rows followed by its odd rows.
    fn source_row(&self, dest: u64, width: u64) -> (u64, u64) {
        let half = width / 2;
        if self.verify {
            let within = dest % width;
            let pair = within % half;
            let component = within / half;
            (dest - within + 2 * pair + component, half - pair)
        } else {
            let run = dest / half;
            let index = dest - run * half;
            (
                (run / 2) * width + run % 2 + 2 * index,
                (run + 1) * half - dest,
            )
        }
    }
}

fn read_range(
    snapshot: &RefCell<Snapshot>,
    tensor: &Tensor,
    relative: u64,
    out: &mut [u8],
) -> io::Result<()> {
    if relative > tensor.len || out.len() as u64 > tensor.len - relative {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF read outside tensor range",
        ));
    }
    // The parser checked offset + len against the aligned file end.
    let position = tensor.offset + relative;
    let mut snapshot = snapshot.borrow_mut();
    if snapshot.position != position {
        snapshot.seek(SeekFrom::Start(position))?;
    }
    snapshot.read_exact(out)
}

impl Read for Payload<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let want = out
            .len()
            .min((self.total_len - self.emitted).min(usize::MAX as u64) as usize);
        if want == 0 {
            return Ok(0);
        }
        let Transform::Qk { head_dim } = self.transform else {
            let relative = self.base_offset.checked_add(self.emitted).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "GGUF slice offset overflow")
            })?;
            read_range(self.snapshot, self.tensor, relative, &mut out[..want])?;
            self.emitted += want as u64;
            return Ok(want);
        };
        let started = Instant::now();
        let stride = self.row_bytes;
        let (row, remaining) = self.source_row(self.emitted / stride, head_dim);
        let within = self.emitted % stride;
        // A validated shape and head width keep row < shape[0]; the
        // registry has already checked shape[0] * stride.
        let offset = row * stride;
        let n = if stride > (GATHER_BYTES / 2) as u64 {
            let n = (want as u64).min(stride - within) as usize;
            read_range(self.snapshot, self.tensor, offset + within, &mut out[..n])?;
            n
        } else {
            let row_bytes = stride as usize;
            let capacity = (GATHER_BYTES / row_bytes).div_ceil(2);
            let window_bytes = (remaining.min(capacity as u64) as usize) * row_bytes;
            if self.window.is_empty() {
                self.window.resize(2 * window_bytes - row_bytes, 0);
                read_range(self.snapshot, self.tensor, offset, &mut self.window)?;
                for dest in (row_bytes..window_bytes).step_by(row_bytes) {
                    self.window
                        .copy_within(2 * dest..2 * dest + row_bytes, dest);
                }
                self.window.truncate(window_bytes);
            }
            // The gather starts on a row boundary. Retain unused bytes for
            // the next caller, including when its buffer splits a row.
            let n = want.min(self.window.len() - self.window_start);
            out[..n].copy_from_slice(&self.window[self.window_start..self.window_start + n]);
            self.window_start += n;
            if self.window_start == self.window.len() {
                self.window.clear();
                self.window_start = 0;
            }
            n
        };
        self.emitted += n as u64;
        if self.emitted == self.tensor.len {
            self.window = Vec::new();
        }
        self.snapshot.borrow_mut().stats.row_time += started.elapsed();
        Ok(n)
    }
}
