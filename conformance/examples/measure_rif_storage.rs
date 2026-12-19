//! Synthetic streaming storage profile for RIF on a caller-selected filesystem.
use engine_format::{
    write, BlockEncoding, DType, Limits, ModelMetadata, Provenance, RifReader, TensorEncoding,
    TensorInput, TensorSource,
};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [directory, mib, kind] = args.as_slice() else {
        return Err("usage: measure_rif_storage <temp-dir> <payload-MiB> <q4_k|raw>".into());
    };
    let directory = Path::new(directory);
    let requested = mib
        .parse::<u64>()?
        .checked_mul(1 << 20)
        .ok_or("payload overflow")?;
    let block = BlockEncoding::Q4_K.spec();
    let blocks = requested / block.bytes as u64;
    let payload_len = blocks * block.bytes as u64;
    if blocks == 0 {
        return Err("payload must include at least one block".into());
    }
    let limits = Limits::default();
    if payload_len > limits.max_file_bytes {
        return Err("payload exceeds default RIF file limit".into());
    }
    let (storage, elements) = match kind.as_str() {
        "q4_k" => (
            TensorEncoding::Block(BlockEncoding::Q4_K),
            blocks * block.elements as u64,
        ),
        "raw" => (TensorEncoding::Raw, payload_len / 4),
        _ => return Err("expected q4_k or raw".into()),
    };
    let metadata = ModelMetadata {
        architecture: "org.rif.fixture".into(),
        configuration_version: 1,
        configuration: Default::default(),
        provenance: Provenance::default(),
    };
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    let mut bytes = io::repeat(0).take(payload_len);
    let start = Instant::now();
    {
        let mut output = BufWriter::with_capacity(1 << 20, file.as_file_mut());
        write(
            &mut output,
            &metadata,
            &mut [TensorInput {
                id: 1,
                name: "weights",
                dtype: DType::F32,
                shape: &[elements],
                encoding: storage,
                source: TensorSource::Data(&mut bytes),
            }],
            &mut [],
            limits,
        )?;
        output.flush()?;
    }
    file.as_file().sync_all()?;
    let write_time = start.elapsed();
    let start = Instant::now();
    let reader = RifReader::open_with_limits(file.path(), limits, Some(directory))?;
    let read_time = start.elapsed();
    let tensor = reader.index().tensor(1).ok_or("missing benchmark tensor")?;
    assert_eq!(tensor.payload.end - tensor.payload.start, payload_len);
    println!(
        "{kind} payload {payload_len} bytes, file {} bytes",
        reader.index().file_len()
    );
    println!(
        "Write + sync {:.3} s, snapshot + validate {:.3} s",
        write_time.as_secs_f64(),
        read_time.as_secs_f64(),
    );
    Ok(())
}
