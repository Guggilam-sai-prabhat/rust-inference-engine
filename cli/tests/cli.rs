use engine_format::{DType, Limits, RifReader, TOKENIZER};
use std::path::Path;
use std::process::{Command, Output};

const GOLDEN: &[u8] = include_bytes!("../../conformance/fixtures/rif/v11-dense.rif");
const QUANTIZED: &[u8] = include_bytes!("../../conformance/fixtures/rif/v11-mixed.rif");
const DENSE_GGUF: &[u8] = include_bytes!("../../conformance/fixtures/gguf/llama-dense.gguf");

fn mixed_gguf() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../conformance/fixtures/gguf/llama-mixed.gguf"
    ))
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_engine"))
        .args(args)
        .output()
        .unwrap()
}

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

#[test]
fn cli_reports_storage_and_verifies_against_source() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("model.rif");
    let model = artifact.to_str().unwrap();
    let source = mixed_gguf().to_str().unwrap();
    assert!(cli(&["convert", "--model", source, "--output", model])
        .status
        .success());
    let result = cli(&["inspect", "--model", model]);
    assert!(result.status.success());
    let output = String::from_utf8(result.stdout).unwrap();
    for field in [
        "RIF 1.1",
        "org.rif.llama",
        "configuration version 2",
        "Tokenizer section present",
        "SHARED_WITH",
        "Q4_K",
    ] {
        assert!(output.contains(field), "{field} missing");
    }
    let result = cli(&["validate", "--model", model, "--against", source]);
    assert!(result.status.success(), "{result:?}");
    assert!(String::from_utf8_lossy(&result.stdout).contains("exact checkpoint comparison passed"));

    let unsupported = dir.path().join("old.gguf");
    let mut bytes = std::fs::read(source).unwrap();
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&unsupported, bytes).unwrap();
    let result = cli(&[
        "validate",
        "--model",
        model,
        "--against",
        unsupported.to_str().unwrap(),
    ]);
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr)
        .contains("GGUF version 2 (expected little-endian v3)"));
}

#[test]
fn cli_distinguishes_usage_from_artifact_failures() {
    assert!(cli(&["inspect", "--help"]).status.success());
    assert!(cli(&["generate", "--help"]).status.success());
    for (args, message) in [
        (
            &["validate", "--model", "--against"][..],
            "--model requires a value",
        ),
        (
            &["convert", "--model", "x"][..],
            "missing required option --output",
        ),
        (
            &["inspect", "--model", "x", "--model", "y"][..],
            "duplicate option --model",
        ),
        (
            &["inspect", "--model", "x", "--max-file-bytes", "0"][..],
            "positive byte count",
        ),
        (&["inspect", "--against", "x"][..], "unexpected option"),
        (
            &["generate", "--model", "x"][..],
            "missing required option --prompt",
        ),
        (
            &[
                "generate", "--model", "x", "--prompt", "hi", "--system", "sys",
            ][..],
            "--system requires --chat",
        ),
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--temperature",
                "-1",
            ][..],
            "--temperature requires",
        ),
        (
            &["generate", "--model", "x", "--prompt", "hi", "--top-p", "0"][..],
            "--top-p requires",
        ),
        (
            &["generate", "--model", "x", "--prompt", "hi", "--top-k", "0"][..],
            "--top-k requires",
        ),
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--add-bos",
                "--no-bos",
            ][..],
            "mutually exclusive",
        ),
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--max-kv-cache-bytes",
                "0",
            ][..],
            "positive byte count",
        ),
    ] {
        let result = cli(args);
        assert_eq!(result.status.code(), Some(2), "args={args:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(message),
            "args={args:?}, stderr={}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let result = cli(&["validate", "--model", "missing.rif"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("missing.rif"));
}

#[test]
fn cli_generate_rejects_quantized_or_tokenizerless_rif_explicitly() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("mixed.rif");
    let model = artifact.to_str().unwrap();
    let source = mixed_gguf().to_str().unwrap();
    assert!(cli(&["convert", "--model", source, "--output", model])
        .status
        .success());
    let result = cli(&[
        "generate",
        "--model",
        model,
        "--prompt",
        "hello",
        "--max-new-tokens",
        "4",
        "--snapshot-dir",
        dir.path().to_str().unwrap(),
    ]);
    assert_eq!(result.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&result.stderr);
    // Synthetic mixed GGUF fixture lacks tokenizer.ggml.model (and uses packed weights).
    assert!(
        stderr.contains("missing required tokenizer.ggml.model")
            || stderr.contains("unsupported")
            || stderr.contains("packed block"),
        "unexpected stderr: {stderr}"
    );
}
