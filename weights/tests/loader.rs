use engine_tensor::DType;
use engine_weights::{
    validate_bytes, Error, LoadLimits, MappedSafetensors, MAX_METADATA_ENTRIES, MAX_RANK,
    MAX_TENSORS,
};

fn file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

fn check(header: &str, data: &[u8]) -> Result<engine_weights::Index, Error> {
    validate_bytes(&file(header, data), LoadLimits::default())
}

#[test]
fn normal_and_out_of_order() {
    let index = check(r#"{"z":{"dtype":"F32","shape":[1],"data_offsets":[2,6]},"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"__metadata__":{"format":"pt"}}   "#, &[1,2,3,4,5,6]).unwrap();
    assert_eq!(index.tensors().len(), 2);
    assert_eq!(index.tensors()["z"].shape(), &[1]);
    assert_eq!(index.tensors()["z"].dtype(), DType::F32);
    assert_eq!(index.tensors()["a"].data_offsets(), 0..2);
    assert_eq!(index.data_len(), 6);
    assert_eq!(index.metadata()["format"], "pt");
    assert_eq!(
        index.tensors().keys().cloned().collect::<Vec<_>>(),
        ["a", "z"]
    );
}

#[test]
fn scalar_empty_and_empty_file_payload() {
    let index = check(r#"{"z":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"a":{"dtype":"F16","shape":[0,9],"data_offsets":[0,0]},"b":{"dtype":"U8","shape":[0],"data_offsets":[4,4]}}"#, &[0;4]).unwrap();
    assert_eq!(index.tensors()["z"].byte_len(), 4);
    assert_eq!(index.tensors()["a"].byte_len(), 0);
    assert!(check("{}", &[]).unwrap().tensors().is_empty());
}

#[test]
fn packed_types_and_unknown_dtype() {
    let index = check(r#"{"a":{"dtype":"F4","shape":[2],"data_offsets":[0,1]},"b":{"dtype":"F6_E2M3","shape":[4],"data_offsets":[1,4]}}"#, &[0;4]).unwrap();
    assert_eq!(index.tensors()["b"].byte_len(), 3);
    assert!(matches!(
        check(
            r#"{"a":{"dtype":"F4","shape":[1],"data_offsets":[0,1]}}"#,
            &[0]
        ),
        Err(Error::InvalidSize(_))
    ));
    assert!(matches!(
        check(
            r#"{"a":{"dtype":"Q4_0","shape":[1],"data_offsets":[0,1]}}"#,
            &[0]
        ),
        Err(Error::UnsupportedDType(_))
    ));
}

#[test]
fn prefix_and_header_bounds() {
    for n in 0..8 {
        assert!(matches!(
            validate_bytes(&vec![0; n], LoadLimits::default()),
            Err(Error::MissingPrefix)
        ));
    }
    assert!(matches!(
        validate_bytes(&u64::MAX.to_le_bytes(), LoadLimits::default()),
        Err(Error::HeaderTooLarge(_))
    ));
    assert!(matches!(
        validate_bytes(&100u64.to_le_bytes(), LoadLimits::default()),
        Err(Error::HeaderBounds)
    ));
    assert!(matches!(
        validate_bytes(&0u64.to_le_bytes(), LoadLimits::default()),
        Err(Error::HeaderBounds)
    ));
    assert!(matches!(
        validate_bytes(
            &file("{}", &[]),
            LoadLimits {
                max_file_bytes: 9,
                ..LoadLimits::default()
            }
        ),
        Err(Error::FileTooLarge(_))
    ));
    assert!(matches!(
        validate_bytes(
            &file("{}", &[]),
            LoadLimits {
                max_header_bytes: 1,
                ..LoadLimits::default()
            }
        ),
        Err(Error::HeaderTooLarge(_))
    ));
}

#[test]
fn invalid_json_and_header_padding() {
    for header in [
        " []",
        " {}",
        "[1]",
        "{",
        "{}x",
        "{}\n",
        "{}\t",
        "{}{}",
        "{\"bad\":true}",
    ] {
        assert!(check(header, &[]).is_err(), "accepted {header:?}");
    }
    let mut invalid_utf8 = file("{\"a\":\"x\"}", &[]);
    invalid_utf8[14] = 0xff;
    assert!(matches!(
        validate_bytes(&invalid_utf8, LoadLimits::default()),
        Err(Error::HeaderUtf8)
    ));
}

#[test]
fn duplicate_keys_and_invalid_metadata() {
    let invalid = [
        r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"\u0061":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#,
        r#"{"__metadata__":{},"__metadata__":{}}"#,
        r#"{"__metadata__":{"key":"a","key":"b"}}"#,
        r#"{"__metadata__":{"key":1}}"#,
        r#"{"__metadata__":null}"#,
        r#"{"__metadata__":[]}"#,
        r#"{"a":{"dtype":"U8","dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[0],"shape":[0],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":1}}"#,
        r#"{"a":["U8",[0],[0,0]]}"#,
        r#"{"a":{"dtype":"U8","shape":[0]}}"#,
    ];
    for header in invalid {
        assert!(check(header, &[]).is_err(), "accepted {header}");
    }
}

#[test]
fn shape_and_offset_arithmetic() {
    let invalid = [
        r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"F32","shape":[0,18446744073709551615],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[18446744073709551616],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[-1],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1.5],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,18446744073709551615]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#,
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[-1,0]}}"#,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,1]}}"#,
    ];
    for header in invalid {
        assert!(check(header, &[0]).is_err(), "accepted {header}");
    }
}

#[test]
fn overlap_gap_and_trailing_data() {
    let overlap = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#;
    let gap = r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
    let empty_inside = r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}}"#;
    for header in [overlap, gap, empty_inside] {
        assert!(matches!(
            check(header, &[0; 3]),
            Err(Error::NonContiguous(_))
        ));
    }
    assert!(matches!(check("{}", &[0]), Err(Error::UnindexedData)));
    assert!(matches!(
        check(
            r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
            &[0, 0]
        ),
        Err(Error::UnindexedData)
    ));
}

#[test]
fn rank_name_metadata_and_count_caps() {
    let shape = vec!["1"; MAX_RANK + 1].join(",");
    assert!(check(
        &format!(r#"{{"a":{{"dtype":"U8","shape":[{shape}],"data_offsets":[0,1]}}}}"#),
        &[0]
    )
    .is_err());
    let oversized_name = "a".repeat(4097);
    assert!(check(
        &format!(r#"{{"{oversized_name}":{{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}}}"#),
        &[]
    )
    .is_err());
    let oversized_value = "a".repeat(65_537);
    assert!(check(
        &format!(r#"{{"__metadata__":{{"a":"{oversized_value}"}}}}"#),
        &[]
    )
    .is_err());

    let mut header = String::from("{");
    for i in 0..=MAX_TENSORS {
        if i != 0 {
            header.push(',');
        }
        header.push_str(&format!(
            r#""t{i}":{{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}"#
        ));
    }
    header.push('}');
    assert!(check(&header, &[]).is_err());
    let mut header = String::from(r#"{"__metadata__":{"#);
    for i in 0..=MAX_METADATA_ENTRIES {
        if i != 0 {
            header.push(',');
        }
        header.push_str(&format!(r#""k{i}":"v""#));
    }
    header.push_str("}}");
    assert!(check(&header, &[]).is_err());
}

#[test]
fn mapped_data_survives_source_mutation_and_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("weights.safetensors");
    let bytes = file(
        r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#,
        &[4, 5, 6],
    );
    std::fs::write(&path, bytes).unwrap();
    let weights =
        MappedSafetensors::open_with_limits(&path, LoadLimits::default(), Some(dir.path()))
            .unwrap();
    std::fs::write(&path, b"").unwrap();
    std::fs::remove_file(&path).unwrap();
    let view = weights.tensor("a").unwrap();
    assert_eq!(view.bytes, &[4, 5, 6]);
    assert_eq!(view.info.byte_len(), 3);
    assert!(weights.tensor("not_present").is_none());
}

#[test]
fn mapped_loader_rejects_bad_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.safetensors");
    assert!(matches!(
        MappedSafetensors::open(dir.path()),
        Err(Error::NotRegularFile)
    ));
    std::fs::write(&path, [0; 7]).unwrap();
    assert!(matches!(
        MappedSafetensors::open(&path),
        Err(Error::MissingPrefix)
    ));
    std::fs::write(&path, file("{}", &[0])).unwrap();
    assert!(matches!(
        MappedSafetensors::open(&path),
        Err(Error::UnindexedData)
    ));
}

#[test]
fn truncation_and_mutation_smoke() {
    let bytes = file(
        r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}}"#,
        &[4, 5, 6],
    );
    for n in 0..bytes.len() {
        assert!(validate_bytes(&bytes[..n], LoadLimits::default()).is_err());
    }
    // Deterministic malformed-input smoke; any panic fails the test.
    for i in 0..bytes.len() {
        for mask in [1, 0x10, 0xff] {
            let mut mutated = bytes.clone();
            mutated[i] ^= mask;
            let _ = validate_bytes(&mutated, LoadLimits::default());
        }
    }
    let mut seed = 0x1234_5678u32;
    for len in 0..=256 {
        let bytes: Vec<u8> = (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        let _ = validate_bytes(&bytes, LoadLimits::default());
    }
}

#[test]
fn cli_lists_tensors_and_fails_without_panic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.safetensors");
    std::fs::write(
        &path,
        file(
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0; 4],
        ),
    )
    .unwrap();
    let bin = env!("CARGO_BIN_EXE_inspect-safetensors");
    let out = std::process::Command::new(bin).arg(&path).output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("\"x\"\tF32\t[1]\t0..4\t4"));
    std::fs::write(&path, b"invalid").unwrap();
    let out = std::process::Command::new(bin).arg(&path).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("inspection failed"));
}
