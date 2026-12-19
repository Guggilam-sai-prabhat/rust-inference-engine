use engine_format::runtime::{
    AdmissionError, AdmittedModel, BackendCapabilities, Profile, TensorUse,
};
use engine_format::{
    checkpoint, write, Index, Limits, ModelMetadata, Provenance, RifReader, TensorEncoding,
};
use std::path::Path;
use std::process::{Command, Output};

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
    ] {
        let result = cli(args);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains(message));
    }
    let result = cli(&["validate", "--model", "missing.rif"]);
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("missing.rif"));
}

struct Backend {
    reject_profile: bool,
    reject_packed_projection: bool,
}

impl BackendCapabilities for Backend {
    fn check_model(&self, profile: Profile, _: &Index) -> Result<(), String> {
        assert_eq!(profile, Profile::LlamaV2);
        if self.reject_profile {
            return Err("configuration revision unavailable".into());
        }
        Ok(())
    }

    fn check_tensor(&self, _: Profile, tensor: TensorUse<'_>) -> Result<(), String> {
        if tensor.role.name == "output.weight" {
            assert_eq!(tensor.owner.name, "token_embedding.weight");
            assert_eq!(tensor.role.shared_with, Some(tensor.owner.id));
            if self.reject_packed_projection && matches!(tensor.encoding, TensorEncoding::Block(_))
            {
                return Err("packed output projection unavailable".into());
            }
        }
        Ok(())
    }
}

#[test]
fn runtime_checks_profile_and_tied_output_use_before_admission() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = dir.path().join("model.rif");
    checkpoint::convert(mixed_gguf(), &artifact, &checkpoint::Options::default()).unwrap();
    let reader = || RifReader::open(&artifact).unwrap();
    let mut backend = Backend {
        reject_profile: true,
        reject_packed_projection: true,
    };
    assert!(matches!(
        AdmittedModel::admit(reader(), &backend),
        Err(AdmissionError::Model { .. })
    ));
    backend.reject_profile = false;
    assert!(matches!(
        AdmittedModel::admit(reader(), &backend),
        Err(AdmissionError::Tensor { role, .. }) if role == "output.weight"
    ));
    backend.reject_packed_projection = false;
    let mut model = AdmittedModel::admit(reader(), &backend).unwrap();
    let storage = model.storage();
    let output = storage.index().tensor_by_name("output.weight").unwrap();
    let (role, owner) = (output.id, output.shared_with.unwrap());
    assert_eq!(
        storage.read_tensor(role).unwrap(),
        storage.read_tensor(owner).unwrap()
    );
}

#[test]
fn runtime_rejects_unknown_revision_before_calling_backend() {
    let mut bytes = Vec::new();
    write(
        &mut bytes,
        &ModelMetadata {
            architecture: "org.rif.llama".into(),
            configuration_version: 99,
            configuration: Default::default(),
            provenance: Provenance::default(),
        },
        &mut [],
        &mut [],
        Limits::default(),
    )
    .unwrap();
    let reader = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    let backend = Backend {
        reject_profile: false,
        reject_packed_projection: false,
    };
    assert!(matches!(
        AdmittedModel::admit(reader, &backend),
        Err(AdmissionError::Profile { revision: 99, .. })
    ));
}
