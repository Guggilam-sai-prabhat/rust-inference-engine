use super::{invalid, Checkpoint, Compare, Plan, Result};
use crate::reader::{
    parse_metadata, parse_tensors, read_checked_blob, read_directory, SectionReader, TensorIndex,
};
use crate::wire::{add, buffer, read_padding, require_eof, transfer, MODEL, TENSORS, WEIGHTS};
use crate::{Error, Limits, SectionInfo};
use std::collections::BTreeMap;
use std::io::{Read, Write};

impl Checkpoint {
    /// Validate the converter's canonical output in physical order. The general
    /// RIF reader also accepts artifacts with a different core section order.
    pub(super) fn validate_output(
        &self,
        mut input: impl Read,
        len: u64,
        limits: Limits,
    ) -> Result<()> {
        let directory = read_directory(&mut input, Some(len), limits)?;
        let [model, table, weights, optional @ ..] = directory.sections.as_slice() else {
            return Err(invalid("missing RIF output sections"));
        };
        if [model.id, table.id, weights.id] != [MODEL, TENSORS, WEIGHTS]
            || optional.len() != self.assets.sections.len()
        {
            return Err(invalid("unexpected RIF output sections"));
        }

        let json = read_section(&mut input, directory.end, model)?;
        if parse_metadata(&json)? != self.metadata {
            return Err(invalid("RIF metadata does not match the checkpoint"));
        }
        let descriptors = read_section(&mut input, section_end(model)?, table)?;
        let tensors = parse_tensors(&descriptors, weights, limits)?;
        self.check_output_descriptors(&tensors)?;
        if let super::Source::Gguf(source_weights) = &self.source {
            source_weights.verify_stacked_coverage(&self.plan)?;
        }

        read_padding(&mut input, weights.offset - section_end(table)?)?;
        let mut section = SectionReader::new(&mut input, weights);
        let mut scratch = [0u8; 64 * 1024];
        self.compare_owned_tensors(&mut section, weights.offset, &tensors, &mut scratch)?;
        section.finish()?;

        let mut next = section_end(weights)?;
        for entry in optional {
            let expected = self.assets.sections.get(&entry.id).ok_or_else(|| {
                invalid(format!("unexpected RIF auxiliary section {:#x}", entry.id))
            })?;
            if entry.len != expected.len() as u64 {
                return Err(invalid(format!(
                    "RIF auxiliary section {:#x} length differs from source",
                    entry.id
                )));
            }
            read_padding(&mut input, entry.offset - next)?;
            let mut section = SectionReader::new(&mut input, entry);
            let mut compare = Compare {
                source: expected.as_slice(),
                scratch: &mut scratch,
            };
            transfer(&mut section, entry.len, |bytes| {
                compare.write_all(bytes)?;
                Ok(())
            })?;
            section.finish()?;
            next = section_end(entry)?;
        }
        require_eof(&mut input, "trailing file bytes")?;
        Ok(())
    }

    fn check_output_descriptors(&self, tensors: &TensorIndex) -> Result<()> {
        if tensors.entries.len() != self.plan.len() {
            return Err(invalid("RIF tensor count does not match the checkpoint"));
        }
        for (tensor, expected) in tensors.entries.iter().zip(&self.plan) {
            self.check_descriptor(tensor, expected)?;
        }
        Ok(())
    }

    fn compare_owned_tensors(
        &self,
        input: &mut impl Read,
        mut next: u64,
        tensors: &TensorIndex,
        scratch: &mut [u8],
    ) -> Result<()> {
        let mut explicit_aliases = BTreeMap::<u32, Vec<&Plan>>::new();
        for expected in &self.plan {
            if let Some(owner_id) = expected.shared_with {
                // Plan IDs are one-based indices. Descriptor validation above
                // already established that this reference names the same owner.
                let owner = &self.plan[owner_id as usize - 1];
                if expected.source != owner.source {
                    explicit_aliases.entry(owner_id).or_default().push(expected);
                }
            }
        }
        // When both source tensors live in the same shard, alternating between
        // them at 64 KiB boundaries would discard that shard's read-ahead each
        // time. Compare 1 MiB at a time for explicit aliases.
        let mut alias_buffer = if explicit_aliases.is_empty() {
            Vec::new()
        } else {
            buffer(1 << 20, "RIF explicit alias comparison buffer")?
        };
        for (tensor, expected) in tensors.entries.iter().zip(&self.plan) {
            if tensor.shared_with.is_some() {
                continue;
            }
            read_padding(input, tensor.payload.start - next)?;
            let aliases = explicit_aliases
                .get(&tensor.id)
                .into_iter()
                .flatten()
                .copied();
            let mut sources = std::iter::once(expected)
                .chain(aliases)
                .map(|plan| self.source.reader(plan, true))
                .collect::<Result<Vec<_>>>()?;
            let len = tensor.payload.end - tensor.payload.start;
            let has_aliases = sources.len() > 1;
            let encoding = tensor.storage_encoding()?;
            let compare = |bytes: &[u8]| {
                for source in &mut sources {
                    Compare { source, scratch }.write_all(bytes)?;
                }
                Ok(())
            };
            let result = if has_aliases {
                encoding.transfer_buffered(input, len, &mut alias_buffer, compare)
            } else {
                encoding.transfer(input, len, compare)
            };
            result.map_err(|error| match error {
                Error::Io(error) if error.kind() == std::io::ErrorKind::InvalidData => invalid(
                    format!("cannot verify RIF tensor {:?}: {error}", tensor.name),
                ),
                error => error.into(),
            })?;
            next = tensor.payload.end;
        }
        Ok(())
    }
}

fn read_section(input: &mut impl Read, next: u64, entry: &SectionInfo) -> Result<Vec<u8>> {
    read_padding(input, entry.offset - next)?;
    Ok(read_checked_blob(input, entry)?)
}

fn section_end(section: &SectionInfo) -> crate::Result<u64> {
    add(add(section.offset, section.len)?, 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::source::Shard;
    use crate::checkpoint::{gguf, Assets, ConvertError, Source, Weights};
    use crate::wire::Crc;
    use crate::{DType, ModelMetadata, Provenance, RifReader, TensorEncoding, GENERATION_DEFAULTS};
    use engine_weights::{LoadLimits, SnapshotSafetensors};
    use std::io::Cursor;

    fn fixture() -> (Checkpoint, Vec<u8>) {
        let header = br#"{"embed":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"other":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#;
        let mut input = tempfile::tempfile().unwrap();
        input
            .write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        input.write_all(header).unwrap();
        input.write_all(&[0x80, 0x3f, 0x00, 0x40]).unwrap();
        let snapshot =
            SnapshotSafetensors::from_file(input, LoadLimits::default(), None, 4096).unwrap();
        let weights = Weights {
            file_bytes: snapshot.file_len(),
            payload_bytes: 4,
            manifest_bytes: 0,
            shards: vec![Shard {
                path: "model.safetensors".into(),
                snapshot,
            }],
            tensors: BTreeMap::from([("embed".into(), 0), ("other".into(), 0)]),
        };
        let plan = [
            (1, "alias", "embed", Some(2)),
            (2, "embed", "embed", None),
            (3, "other", "other", None),
        ]
        .into_iter()
        .map(|(id, name, source, shared_with)| Plan {
            id,
            name: name.into(),
            source: source.into(),
            shared_with,
            dtype: DType::BF16,
            shape: vec![1],
            encoding: TensorEncoding::Raw,
            transform: gguf::Transform::Identity,
        })
        .collect();
        let checkpoint = Checkpoint {
            metadata: ModelMetadata {
                architecture: "org.rif.fixture".into(),
                configuration_version: 1,
                configuration: Default::default(),
                provenance: Provenance {
                    source: Some("verified".into()),
                    ..Provenance::default()
                },
            },
            config_bytes: 0,
            source: Source::Safetensors(weights),
            assets: Assets {
                sections: BTreeMap::from([(GENERATION_DEFAULTS, br#"{"max":1}"#.to_vec())]),
                source_bytes: 9,
            },
            plan,
        };
        let mut bytes = Vec::new();
        checkpoint.write(&mut bytes, Limits::default()).unwrap();
        checkpoint
            .validate_output(bytes.as_slice(), bytes.len() as u64, Limits::default())
            .unwrap();
        (checkpoint, bytes)
    }

    fn range(bytes: &[u8], id: u32) -> std::ops::Range<usize> {
        let directory = read_directory(
            &mut Cursor::new(bytes),
            Some(bytes.len() as u64),
            Limits::default(),
        )
        .unwrap();
        let section = directory
            .sections
            .iter()
            .find(|section| section.id == id)
            .unwrap();
        section.offset as usize..(section.offset + section.len) as usize
    }

    fn repair_checksum(bytes: &mut [u8], range: std::ops::Range<usize>) {
        let end = range.end;
        let mut crc = Crc::new();
        crc.update(&bytes[range]);
        bytes[end..end + 4].copy_from_slice(&crc.finish().to_le_bytes());
    }

    fn reject(checkpoint: &Checkpoint, bytes: &[u8]) -> ConvertError {
        checkpoint
            .validate_output(bytes, bytes.len() as u64, Limits::default())
            .unwrap_err()
    }

    #[test]
    fn matches_exact_payloads_with_one_forward_read() {
        struct ForwardOnly<'a> {
            remaining: &'a [u8],
            eof: bool,
        }
        impl Read for ForwardOnly<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                let len = buffer.len().min(7);
                let read = self.remaining.read(&mut buffer[..len])?;
                self.eof |= read == 0 && len != 0;
                Ok(read)
            }
        }

        let (checkpoint, bytes) = fixture();
        let mut input = ForwardOnly {
            remaining: &bytes,
            eof: false,
        };
        checkpoint
            .validate_output(&mut input, bytes.len() as u64, Limits::default())
            .unwrap();
        assert!(input.remaining.is_empty());
        assert!(input.eof);
    }

    #[test]
    fn rejects_incorrect_payload_with_valid_checksum() {
        let (checkpoint, mut bytes) = fixture();
        let weights = range(&bytes, WEIGHTS);
        bytes[weights.start] ^= 1;
        repair_checksum(&mut bytes, weights);
        RifReader::from_bytes(&bytes, Limits::default()).unwrap();
        assert!(reject(&checkpoint, &bytes)
            .to_string()
            .contains("payload bytes differ"));
    }

    #[test]
    fn rejects_incorrect_checksum_with_exact_payload() {
        let (checkpoint, mut bytes) = fixture();
        let checksum = range(&bytes, WEIGHTS).end;
        bytes[checksum] ^= 1;
        assert!(matches!(
            reject(&checkpoint, &bytes),
            ConvertError::Rif(Error::SectionChecksum(WEIGHTS))
        ));
    }

    #[test]
    fn rejects_nonzero_tensor_padding_with_valid_checksum() {
        let (checkpoint, mut bytes) = fixture();
        let weights = range(&bytes, WEIGHTS);
        bytes[weights.start + 2] = 1;
        repair_checksum(&mut bytes, weights);
        assert!(matches!(
            reject(&checkpoint, &bytes),
            ConvertError::Rif(Error::Invalid("nonzero alignment padding"))
        ));
    }

    #[test]
    fn rejects_corrupted_metadata_with_valid_checksum() {
        let (checkpoint, mut bytes) = fixture();
        let model = range(&bytes, MODEL);
        let source = bytes[model.clone()]
            .windows(8)
            .position(|bytes| bytes == b"verified")
            .unwrap();
        bytes[model.start + source] = b'f';
        repair_checksum(&mut bytes, model);
        RifReader::from_bytes(&bytes, Limits::default()).unwrap();
        assert!(reject(&checkpoint, &bytes)
            .to_string()
            .contains("metadata does not match"));
    }

    #[test]
    fn rejects_truncated_output() {
        let (checkpoint, mut bytes) = fixture();
        bytes.pop();
        assert!(matches!(
            reject(&checkpoint, &bytes),
            ConvertError::Rif(Error::Truncated)
        ));
    }

    #[test]
    fn rejects_wrong_tied_owner_with_valid_checksum() {
        let (checkpoint, mut bytes) = fixture();
        let table = range(&bytes, TENSORS);
        // Replace the first record's target with the other shape-compatible owner.
        let target = table.start + 4 + 16;
        bytes[target..target + 4].copy_from_slice(&3u32.to_le_bytes());
        repair_checksum(&mut bytes, table);
        RifReader::from_bytes(&bytes, Limits::default()).unwrap();
        assert!(reject(&checkpoint, &bytes)
            .to_string()
            .contains("descriptor does not match"));
    }

    #[test]
    fn rejects_wrong_auxiliary_bytes_with_valid_checksum() {
        let (checkpoint, mut bytes) = fixture();
        let optional = range(&bytes, GENERATION_DEFAULTS);
        bytes[optional.end - 2] = b'2';
        repair_checksum(&mut bytes, optional);
        assert!(reject(&checkpoint, &bytes)
            .to_string()
            .contains("payload bytes differ"));
    }
}
