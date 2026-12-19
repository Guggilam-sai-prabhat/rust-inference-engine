//! Decode a stream of little-endian encoding IDs followed by one packed block each.
use engine_format::{reference::decode_block, BlockEncoding};
use std::io::{self, BufRead, BufWriter, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = io::stdin().lock();
    let mut output = BufWriter::new(io::stdout().lock());
    let mut block = Vec::new();
    let mut values = Vec::new();
    while !input.fill_buf()?.is_empty() {
        let mut id = [0; 2];
        input.read_exact(&mut id)?;
        let encoding = BlockEncoding::from_id(u16::from_le_bytes(id)).ok_or("unknown encoding")?;
        let spec = encoding.spec();
        block.resize(spec.bytes, 0);
        values.resize(spec.elements, 0.0);
        input.read_exact(&mut block)?;
        decode_block(encoding, &block, &mut values)?;
        for value in &values {
            output.write_all(&value.to_le_bytes())?;
        }
    }
    output.flush()?;
    Ok(())
}
