//! Generate a small reference-written file for manual CLI smoke testing.
#![forbid(unsafe_code)]
use safetensors::tensor::{serialize, Dtype, TensorView};
use std::collections::HashMap;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: make_fixture <new-file.safetensors>")?;
    let fp32 = [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat();
    let bias = [0x80, 0x3f];
    let bytes = serialize(
        [
            (
                "model.weight",
                TensorView::new(Dtype::F32, vec![1, 2], &fp32)?,
            ),
            ("model.bias", TensorView::new(Dtype::BF16, vec![1], &bias)?),
            ("empty", TensorView::new(Dtype::U8, vec![0], &[])?),
        ],
        Some(HashMap::from([("format".into(), "pt".into())])),
    )?;
    // Avoid overwriting existing weights.
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(&bytes)?;
    Ok(())
}
