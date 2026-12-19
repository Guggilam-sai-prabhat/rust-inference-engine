#[path = "../support/conversion_fixture.rs"]
mod conversion_fixture;

use conversion_fixture::Fixture;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: make_conversion_fixture <NEW_DIR>")?;
    std::fs::create_dir(&target)?;
    let fixture = Fixture::new(false);
    fixture.write(&target, false)?;
    for tensor in fixture.tensors {
        println!("{} -> {}", tensor.external, tensor.internal);
    }
    Ok(())
}
