#[path = "../support/conversion_fixture.rs"]
mod conversion_fixture;

use conversion_fixture::{write_shard, Fixture, Tensor, FIRST, INDEX, SECOND};
use engine_format::checkpoint::{convert, verify, ConvertError, Options};
use engine_format::{Limits, RifReader, CHAT_TEMPLATES, GENERATION_DEFAULTS, TOKENIZER};
use safetensors::Dtype;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

fn run(dir: &Path) -> Result<(), ConvertError> {
    convert(dir, &dir.join("result.rif"), &Options::default()).map(|_| ())
}

fn assert_rejected(dir: &Path, expected: &str) {
    let error = run(dir).unwrap_err();
    assert!(error.to_string().contains(expected), "{error}");
    assert!(!dir.join("result.rif").exists());
}

fn edit_index(dir: &Path, edit: impl FnOnce(&mut Value)) {
    let path = dir.join(INDEX);
    let mut index = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    edit(&mut index);
    fs::write(path, serde_json::to_vec(&index).unwrap()).unwrap();
}

#[test]
fn llama_single_file_and_dhir_two_shards_preserve_every_weight_and_assets() {
    for dhir in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::new(dhir);
        fixture.write(dir.path(), dhir).unwrap();
        fs::write(
            dir.path().join("modeling_dhir.py"),
            b"raise Exception('must not execute')",
        )
        .unwrap();
        let options = Options {
            source: Some("fixture/repo".into()),
            source_revision: Some("fixed".into()),
            snapshot_dir: Some(dir.path().into()),
            ..Options::default()
        };
        let path = dir.path().join("result.rif");
        let report = convert(dir.path(), &path, &options).unwrap();
        assert_eq!(report.shard_count, if dhir { 2 } else { 1 });
        assert_eq!(report.source_tensors, fixture.tensors.len());
        assert_eq!(report.rif_tensors, report.source_tensors + 1);
        let first = fs::read(&path).unwrap();
        assert_eq!(&first[8..12], &[1, 0, 1, 0]);
        let other = dir.path().join("repeat.rif");
        convert(dir.path(), &other, &options).unwrap();
        assert_eq!(first, fs::read(&other).unwrap());
        let mut rif = RifReader::from_bytes(&first, Limits::default()).unwrap();
        assert_eq!(
            rif.index().metadata().architecture,
            if dhir {
                "org.rif.dhir"
            } else {
                "org.rif.llama"
            }
        );
        assert_eq!(
            rif.index().metadata().configuration["attention"]["qk_norm"],
            if dhir {
                "per_head_rms_before_rope"
            } else {
                "none"
            }
        );
        assert_eq!(
            rif.index().metadata().provenance.source_revision.as_deref(),
            Some("fixed")
        );
        for source in &fixture.tensors {
            let target = rif.index().tensor_by_name(&source.internal).unwrap();
            assert_eq!(target.dtype.as_str(), format!("{:?}", source.dtype));
            assert_eq!(
                target.shape,
                source
                    .shape
                    .iter()
                    .map(|&dim| dim as u64)
                    .collect::<Vec<_>>()
            );
            assert_eq!(rif.tensor_bytes(target.id).unwrap(), source.bytes);
        }
        let head = rif.index().tensor_by_name("output.weight").unwrap();
        assert_eq!(
            head.shared_with,
            Some(
                rif.index()
                    .tensor_by_name("token_embedding.weight")
                    .unwrap()
                    .id
            )
        );
        for (section, prefix) in [
            (TOKENIZER, &b"HFAS\x01\0"[..]),
            (CHAT_TEMPLATES, b"HFAS\x01\0"),
            (GENERATION_DEFAULTS, b"{\"eos_token_id\":1}"),
        ] {
            let mut contents = Vec::new();
            rif.copy_section(section, &mut contents).unwrap();
            assert!(contents.starts_with(prefix));
        }
        verify(dir.path(), &path, &options).unwrap();
        assert!(matches!(
            convert(dir.path(), &path, &options),
            Err(ConvertError::OutputExists(_))
        ));
        assert_eq!(first, fs::read(path).unwrap());
    }
}

#[test]
fn manifest_rejects_missing_extra_duplicate_and_wrong_shard_tensors() {
    for case in [
        "missing",
        "extra",
        "wrong",
        "duplicate",
        "size",
        "duplicate-key",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::new(false);
        fixture.write(dir.path(), true).unwrap();
        let name = &fixture.tensors[0].external;
        let expected = match case {
            "missing" => {
                write_shard(
                    dir.path(),
                    FIRST,
                    &fixture.tensors[1..fixture.tensors.len() / 2],
                )
                .unwrap();
                "is missing"
            }
            "extra" => {
                edit_index(dir.path(), |index| {
                    index["weight_map"].as_object_mut().unwrap().remove(name);
                });
                "absent from the manifest"
            }
            "wrong" => {
                edit_index(dir.path(), |index| {
                    index["weight_map"][name] = json!(SECOND)
                });
                "declared in"
            }
            "duplicate" => {
                write_shard(dir.path(), SECOND, &fixture.tensors[..1]).unwrap();
                "duplicate tensor"
            }
            "size" => {
                edit_index(dir.path(), |index| {
                    index["metadata"]["total_size"] = json!(42)
                });
                "total_size"
            }
            _ => {
                fs::write(
                    dir.path().join(INDEX),
                    format!(r#"{{"weight_map":{{"{name}":"{FIRST}","{name}":"{SECOND}"}}}}"#),
                )
                .unwrap();
                "duplicate JSON key"
            }
        };
        assert_rejected(dir.path(), expected);
    }
}

#[test]
fn paths_are_confined_and_unindexed_shards_must_be_complete() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(false);
    for path in [
        "../escape.safetensors",
        "C:/escape.safetensors",
        "/escape.safetensors",
        "nested\\escape.safetensors",
        "nested/../escape.safetensors",
    ] {
        fixture.write(dir.path(), true).unwrap();
        edit_index(dir.path(), |index| {
            index["weight_map"][&fixture.tensors[0].external] = json!(path)
        });
        assert_rejected(dir.path(), "invalid manifest shard path");
    }
    fs::remove_file(dir.path().join(INDEX)).unwrap();
    let report = convert(
        dir.path(),
        &dir.path().join("complete.rif"),
        &Options::default(),
    )
    .unwrap();
    assert_eq!(report.shard_count, 2);
    fs::remove_file(dir.path().join(SECOND)).unwrap();
    assert_rejected(dir.path(), "incomplete");
}

#[cfg(unix)]
#[test]
fn indexed_symlinks_cannot_escape_root() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(false);
    fixture.write(dir.path(), true).unwrap();
    fs::rename(dir.path().join(FIRST), outside.path().join(FIRST)).unwrap();
    std::os::unix::fs::symlink(outside.path().join(FIRST), dir.path().join(FIRST)).unwrap();
    assert_rejected(dir.path(), FIRST);
}

#[test]
fn architecture_mismatch_invalid_shapes_and_unsupported_dtypes_are_explicit() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(false);
    fixture.config["architectures"] = json!(["OtherForCausalLM"]);
    fixture.write(dir.path(), false).unwrap();
    assert!(matches!(
        run(dir.path()),
        Err(ConvertError::UnsupportedArchitecture(_))
    ));
    fixture.config["architectures"] = json!(["LlamaForCausalLM"]);
    fixture.tensors[0].shape.swap(0, 1);
    fixture.write(dir.path(), false).unwrap();
    assert_rejected(dir.path(), "expected [8, 4]");
    fixture.tensors[0].shape.swap(0, 1);
    fixture.tensors[0].dtype = Dtype::I16;
    fixture.write(dir.path(), false).unwrap();
    assert!(matches!(
        run(dir.path()),
        Err(ConvertError::UnsupportedDType { .. })
    ));

    let mut dhir = Fixture::new(true);
    dhir.tensors.pop();
    dhir.write(dir.path(), false).unwrap();
    assert_rejected(dir.path(), "k_norm.weight");
}

#[test]
fn explicit_tied_head_bytes_must_match_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(false);
    let embedding = &fixture.tensors[0];
    fixture.tensors.push(Tensor {
        external: "lm_head.weight".into(),
        internal: "output.weight".into(),
        bytes: embedding.bytes.clone(),
        shape: embedding.shape.clone(),
        dtype: embedding.dtype,
    });
    fixture.write(dir.path(), false).unwrap();
    let report = convert(
        dir.path(),
        &dir.path().join("valid.rif"),
        &Options::default(),
    )
    .unwrap();
    assert_eq!(report.source_tensors, report.rif_tensors);
    fixture.tensors.last_mut().unwrap().bytes[0] ^= 1;
    fixture.write(dir.path(), false).unwrap();
    assert_rejected(dir.path(), "payload bytes differ");
    fixture.config["tie_word_embeddings"] = json!(false);
    fixture.write(dir.path(), false).unwrap();
    run(dir.path()).unwrap();
}

#[test]
fn explicit_tied_head_matches_across_shards_and_readback_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(false);
    let vocab_size = (1 << 17) + 1;
    fixture.config["vocab_size"] = json!(vocab_size);
    let embedding = &mut fixture.tensors[0];
    embedding.shape[0] = vocab_size;
    embedding.bytes = embedding.bytes[..8].repeat(vocab_size);
    let head = Tensor {
        external: "lm_head.weight".into(),
        internal: "output.weight".into(),
        bytes: embedding.bytes.clone(),
        shape: embedding.shape.clone(),
        dtype: embedding.dtype,
    };
    fixture.tensors.push(head);
    fixture.write(dir.path(), true).unwrap();
    let report = convert(
        dir.path(),
        &dir.path().join("valid.rif"),
        &Options::default(),
    )
    .unwrap();
    assert_eq!(report.shard_count, 2);
    assert_eq!(report.source_tensors, report.rif_tensors);

    // Put the mismatch beyond the first 1 MiB chunk of the tied owner's payload.
    *fixture
        .tensors
        .last_mut()
        .unwrap()
        .bytes
        .last_mut()
        .unwrap() ^= 1;
    fixture.write(dir.path(), true).unwrap();
    assert_rejected(dir.path(), "payload bytes differ");
}

#[test]
fn dhir_defaults_keep_published_head_and_rope_semantics() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(true);
    let config = fixture.config.as_object_mut().unwrap();
    config.remove("tie_word_embeddings");
    config.remove("rope_theta");
    fixture.write(dir.path(), false).unwrap();
    run(dir.path()).unwrap();
    let reader = RifReader::open(dir.path().join("result.rif")).unwrap();
    let config = &reader.index().metadata().configuration;
    assert_eq!(config["tied_embeddings"], true);
    assert_eq!(config["rope"]["theta"], 1_000_000.0);
}

#[test]
fn concurrent_publication_keeps_one_complete_artifact() {
    let dir = tempfile::tempdir().unwrap();
    Fixture::new(false).write(dir.path(), false).unwrap();
    let output = dir.path().join("shared.rif");
    let gate = std::sync::Barrier::new(2);
    let attempt = || {
        gate.wait();
        convert(dir.path(), &output, &Options::default())
    };
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(attempt);
        let second = scope.spawn(attempt);
        (first.join().unwrap(), second.join().unwrap())
    });
    assert!(matches!(
        (first, second),
        (Ok(_), Err(ConvertError::OutputExists(_))) | (Err(ConvertError::OutputExists(_)), Ok(_))
    ));
    verify(dir.path(), &output, &Options::default()).unwrap();
}
