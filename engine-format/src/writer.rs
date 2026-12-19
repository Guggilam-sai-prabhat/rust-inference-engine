use crate::reader::{SectionInfo, TensorIndex, TensorInfo};
use crate::wire::*;
use crate::{DType, Error, Limits, ModelMetadata, Result, TensorEncoding};
use std::collections::BTreeSet;
use std::io::{self, Read, Write};

pub enum TensorSource<'a> {
    /// A finite stream of exactly the canonical storage size, including EOF.
    Data(&'a mut dyn Read),
    /// ID of a directly owned tensor in the same artifact.
    Shared(u32),
}

pub struct TensorInput<'a> {
    pub id: u32,
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [u64],
    pub encoding: TensorEncoding,
    pub source: TensorSource<'a>,
}

/// Optional opaque section. The reader must produce exactly len bytes and EOF.
pub struct SectionInput<'a> {
    pub id: u32,
    pub len: u64,
    pub source: &'a mut dyn Read,
}

/// Emit a deterministic RIF 1.1 artifact to a sequential sink.
///
/// Tensor and optional section order follow the caller's inputs. Each tensor
/// supplies canonical bytes in its declared encoding. Input streams must end
/// at their declared length. Errors can leave a partial sink. Use staging for
/// publication.
pub fn write(
    output: &mut impl Write,
    metadata: &ModelMetadata,
    tensors: &mut [TensorInput<'_>],
    optional: &mut [SectionInput<'_>],
    limits: Limits,
) -> Result<()> {
    if tensors.len() > limits.max_tensors as usize {
        return Err(Error::Limit("tensor count"));
    }
    metadata.validate()?;
    let mut json = MetadataBuffer {
        bytes: Vec::new(),
        limit: limits.max_metadata_bytes,
        exceeded: false,
    };
    let serialized = serde_json::to_writer(&mut json, metadata);
    if json.exceeded {
        return Err(Error::Limit("model metadata"));
    }
    serialized?;
    let json = json.bytes;
    // Apply the same JSON parser limits to serialized configuration and provenance.
    serde_json::from_slice::<ModelMetadata>(&json)?;
    let (table, weights_len, planned) = plan_tensors(tensors, limits)?;
    let mut ids = BTreeSet::from([MODEL, TENSORS, WEIGHTS]);
    let count = optional.len().checked_add(3).ok_or(Error::Overflow)?;
    if count > limits.max_sections as usize {
        return Err(Error::Limit("section count"));
    }
    let lengths = [
        (MODEL, json.len() as u64),
        (TENSORS, table.len() as u64),
        (WEIGHTS, weights_len),
    ];
    let mut entries = Vec::new();
    let directory_len = (count as u64) * ENTRY_SIZE as u64;
    let mut end = HEADER_SIZE as u64 + directory_len;
    for (id, len) in lengths
        .into_iter()
        .chain(optional.iter().map(|entry| (entry.id, entry.len)))
    {
        let required = known_required(id) && entries.len() < 3;
        if !required && (id == 0 || !ids.insert(id)) {
            return Err(Error::Invalid("duplicate or zero optional section ID"));
        }
        let offset = align(end)?;
        end = add(add(offset, len)?, 4)?;
        entries.push(SectionInfo {
            id,
            required,
            offset,
            len,
        });
    }
    if end > limits.max_file_bytes {
        return Err(Error::Limit("file length"));
    }

    let mut prefix = Vec::new();
    prefix.extend_from_slice(MAGIC);
    let (major, minor) = VERSION;
    prefix.extend_from_slice(&major.to_le_bytes());
    prefix.extend_from_slice(&minor.to_le_bytes());
    prefix.extend_from_slice(&(count as u32).to_le_bytes());
    prefix.extend_from_slice(&end.to_le_bytes());
    prefix.extend_from_slice(&0u32.to_le_bytes());
    let mut directory = Vec::new();
    for entry in &entries {
        directory.extend_from_slice(&entry.id.to_le_bytes());
        directory.extend_from_slice(&u32::from(entry.required).to_le_bytes());
        directory.extend_from_slice(&entry.offset.to_le_bytes());
        directory.extend_from_slice(&entry.len.to_le_bytes());
    }
    let mut crc = Crc::new();
    crc.update(&prefix);
    crc.update(&directory);
    output.write_all(&prefix)?;
    output.write_all(&crc.finish().to_le_bytes())?;
    output.write_all(&directory)?;

    let mut previous_end = HEADER_SIZE as u64 + directory_len;
    for (index, entry) in entries.iter().enumerate() {
        write_padding(output, entry.offset - previous_end)?;
        let mut crc = Crc::new();
        let mut emit = |bytes: &[u8]| {
            output.write_all(bytes)?;
            crc.update(bytes);
            Ok(())
        };
        match index {
            0 => emit(&json)?,
            1 => emit(&table)?,
            2 => write_tensors(tensors, &planned, emit)?,
            _ => {
                let input = &mut optional[index - 3].source;
                transfer(*input, entry.len, emit)?;
                require_eof(*input, "optional section source is too long")?;
            }
        }
        output.write_all(&crc.finish().to_le_bytes())?;
        previous_end = add(add(entry.offset, entry.len)?, 4)?;
    }
    Ok(())
}

struct MetadataBuffer {
    bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl Write for MetadataBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            self.exceeded = true;
            return Err(io::Error::other("RIF metadata exceeds byte limit"));
        }
        self.bytes.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn plan_tensors(
    inputs: &[TensorInput<'_>],
    limits: Limits,
) -> Result<(Vec<u8>, u64, Vec<TensorInfo>)> {
    if limits.max_tensor_directory_bytes < 4 {
        return Err(Error::Limit("tensor directory bytes"));
    }
    let mut table = Vec::new();
    table.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    let mut planned = Vec::new();
    let mut end = 0;
    for input in inputs {
        let encoding = input.encoding;
        let code = dtype_code(input.dtype)?;
        let len = encoding.payload_len(input.dtype, input.shape)?;
        let name_len = u16::try_from(input.name.len()).map_err(|_| Error::Limit("tensor name"))?;
        if input.name.len() > limits.max_name_bytes {
            return Err(Error::Limit("tensor name"));
        }
        let record_len = RECORD_SIZE + 8 * input.shape.len() + input.name.len();
        if record_len > limits.max_tensor_directory_bytes - table.len() {
            return Err(Error::Limit("tensor directory bytes"));
        }

        let (kind, target, offset, len) = match input.source {
            TensorSource::Data(_) => {
                let offset = align(end)?;
                end = add(offset, len)?;
                (0u8, None, offset, len)
            }
            TensorSource::Shared(target) => (1u8, Some(target), 0, 0),
        };
        table.extend_from_slice(&input.id.to_le_bytes());
        table.extend_from_slice(&name_len.to_le_bytes());
        table.push(input.shape.len() as u8);
        table.push(kind);
        table.extend_from_slice(&code.to_le_bytes());
        table.extend_from_slice(&encoding.id().to_le_bytes());
        table.extend_from_slice(&encoding.layout().to_le_bytes());
        table.extend_from_slice(&0u16.to_le_bytes());
        table.extend_from_slice(&target.unwrap_or(0).to_le_bytes());
        table.extend_from_slice(&0u32.to_le_bytes());
        table.extend_from_slice(&offset.to_le_bytes());
        table.extend_from_slice(&len.to_le_bytes());
        for dim in input.shape {
            table.extend_from_slice(&dim.to_le_bytes());
        }
        table.extend_from_slice(input.name.as_bytes());
        planned.push(TensorInfo {
            id: input.id,
            name: input.name.to_owned(),
            dtype: input.dtype,
            shape: input.shape.to_vec(),
            encoding: encoding.id(),
            layout: encoding.layout(),
            shared_with: target,
            payload: offset..add(offset, len)?,
        });
    }
    let index = TensorIndex::new(planned, limits)?;
    Ok((table, end, index.entries))
}

fn write_tensors(
    inputs: &mut [TensorInput<'_>],
    planned: &[TensorInfo],
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut end = 0;
    let mut scratch = [0u8; 64 * 1024];
    for (input, tensor) in inputs.iter_mut().zip(planned) {
        if let TensorSource::Data(source) = &mut input.source {
            let offset = tensor.payload.start;
            let len = tensor.payload.end - offset;
            emit(&[0; ALIGN as usize][..(offset - end) as usize])?;
            input
                .encoding
                .transfer_buffered(*source, len, &mut scratch, &mut emit)?;
            require_eof(*source, "tensor source is too long")?;
            end = tensor.payload.end;
        }
    }
    Ok(())
}
