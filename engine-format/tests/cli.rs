use std::process::Command;

use engine_format::{DType, Limits, RifReader, TOKENIZER};

const GOLDEN: &[u8] = include_bytes!("../../conformance/fixtures/rif/v11-dense.rif");
const QUANTIZED: &[u8] = include_bytes!("../../conformance/fixtures/rif/v11-mixed.rif");
const DENSE_GGUF: &[u8] = include_bytes!("../../conformance/fixtures/gguf/llama-dense.gguf");

#[test]
fn converts_dense_gguf_with_independent_output_by_cli() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("model.gguf");
    let output = dir.path().join("model.rif");
    std::fs::write(&input, DENSE_GGUF).unwrap();
    let command = Command::new(env!("CARGO_BIN_EXE_engine"))
        .args(["convert", "--model"])
        .arg(input)
        .arg("--output")
        .arg(&output)
        .arg("--snapshot-dir")
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(command.status.success(), "{:?}", command.stderr);
    assert!(String::from_utf8(command.stdout)
        .unwrap()
        .contains("exact payload comparison passed"));
    let bytes = std::fs::read(output).unwrap();
    let rif = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    let index = rif.index();
    assert_eq!(&bytes[8..12], &[1, 0, 1, 0]);
    assert_eq!(index.metadata().configuration["tied_embeddings"], false);
    assert_eq!(index.metadata().configuration["attention"]["head_dim"], 4);
    assert!(index
        .sections()
        .iter()
        .all(|section| section.id != TOKENIZER));
    let embedding = index.tensor_by_name("token_embedding.weight").unwrap();
    let output = index.tensor_by_name("output.weight").unwrap();
    assert_eq!(embedding.shared_with, None);
    assert_eq!(output.shared_with, None);
    assert_eq!(embedding.dtype, DType::F16);
    assert_eq!(output.dtype, DType::BF16);
    let q = index
        .tensor_by_name("layers.0.attention.query.weight")
        .unwrap();
    let first_each_row = rif
        .tensor_bytes(q.id)
        .unwrap()
        .chunks_exact(16)
        .map(|row| u16::from_le_bytes([row[0], row[1]]) - 0x3f80)
        .collect::<Vec<_>>();
    assert_eq!(first_each_row, [0, 16, 8, 24, 32, 48, 40, 56]);
}

#[test]
fn inspect_and_validate_use_the_native_reader() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.rif");
    std::fs::write(&path, GOLDEN).unwrap();
    let run = |subcommand| {
        Command::new(env!("CARGO_BIN_EXE_engine"))
            .args([subcommand, "--model"])
            .arg(&path)
            .arg("--snapshot-dir")
            .arg(dir.path())
            .output()
            .unwrap()
    };
    let inspect = run("inspect");
    assert!(inspect.status.success(), "{:?}", inspect.stderr);
    let stdout = String::from_utf8(inspect.stdout).unwrap();
    assert!(stdout.contains("org.rif.fixture"));
    assert!(stdout.contains("\"tied\"\tF32\t[2, 2]"));
    assert!(stdout.contains("0x80000001"));

    let validate = run("validate");
    assert!(validate.status.success(), "{:?}", validate.stderr);
    assert!(String::from_utf8(validate.stdout)
        .unwrap()
        .contains("Valid RIF 1.1, 7 tensors"));

    let mut corrupted = GOLDEN.to_vec();
    *corrupted.last_mut().unwrap() ^= 1;
    std::fs::write(&path, corrupted).unwrap();
    for subcommand in ["inspect", "validate"] {
        let invalid = run(subcommand);
        assert!(!invalid.status.success());
        assert!(String::from_utf8(invalid.stderr)
            .unwrap()
            .contains("checksum mismatch"));
    }
}

#[test]
fn inspect_and_validate_report_1_1_and_inspect_names_the_encodings() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed-1.1.rif");
    std::fs::write(&path, QUANTIZED).unwrap();
    let run = |subcommand| {
        let output = Command::new(env!("CARGO_BIN_EXE_engine"))
            .args([subcommand, "--model"])
            .arg(&path)
            .arg("--snapshot-dir")
            .arg(dir.path())
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output.stderr);
        String::from_utf8(output.stdout).unwrap()
    };
    let inspect = run("inspect");
    assert!(inspect.starts_with("RIF 1.1,"));
    assert!(inspect
        .lines()
        .any(|line| { line.contains("\"tied_q5_k\"") && line.ends_with("Some(9)\tQ5_K") }));
    assert!(inspect
        .lines()
        .any(|line| line.contains("\"dense\"") && line.ends_with("\traw")));
    assert!(run("validate").starts_with("Valid RIF 1.1, 12 tensors"));
}

#[test]
fn cli_rejects_legacy_artifact_with_reconversion_guidance() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("legacy.rif");
    std::fs::write(
        &path,
        include_bytes!("../../conformance/fixtures/rif/mixed.rif"),
    )
    .unwrap();
    for command in ["inspect", "validate"] {
        let output = Command::new(env!("CARGO_BIN_EXE_engine"))
            .args([command, "--model"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        let diagnostic = String::from_utf8(output.stderr).unwrap();
        assert!(
            diagnostic.contains("unsupported RIF version 1.0"),
            "{diagnostic}"
        );
        assert!(
            diagnostic.contains("reconvert the original model"),
            "{diagnostic}"
        );
    }
}
