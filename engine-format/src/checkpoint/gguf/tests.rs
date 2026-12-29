use super::*;
use crate::checkpoint::{convert, verify};
use crate::{reference, BlockEncoding, Limits, RifReader};
use std::io::Cursor;

const MIXED: &[u8] = include_bytes!("../../../../conformance/fixtures/gguf/llama-mixed.gguf");
const VECTORS: &[u8] = include_bytes!("../../../../conformance/fixtures/rif/v11-decoded.f32le");

fn parsed() -> Parsed {
    Parsed::read(
        &mut Cursor::new(MIXED),
        MIXED.len() as u64,
        Limits::default(),
    )
    .unwrap()
}

#[test]
fn mixed_fixture_round_trips_all_encodings_and_preserves_tokenizer() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    let output = dir.path().join("model.rif");
    std::fs::write(&model, MIXED).unwrap();
    let options = Options {
        snapshot_dir: Some(dir.path().into()),
        ..Options::default()
    };
    let report = convert(&model, &output, &options).unwrap();
    assert_eq!((report.source_tensors, report.rif_tensors), (20, 21));
    assert_eq!(report.source_bytes, MIXED.len() as u64);
    let io = report.gguf_io.unwrap();
    assert_eq!(io.writing.bytes, io.verifying.bytes);
    assert_eq!(io.writing.seeks, io.verifying.seeks);
    assert!(io.writing.bytes > report.source_payload_bytes); // strided gathers
    verify(&model, &output, &options).unwrap();
    let bytes = std::fs::read(&output).unwrap();
    let mut rif = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    let index = rif.index();
    assert_eq!(&bytes[8..12], &[1, 0, 1, 0]);
    assert_eq!(index.metadata().architecture, "org.rif.llama");
    assert_eq!(index.metadata().configuration_version, 2);
    let config = &index.metadata().configuration;
    assert_eq!(config["tied_embeddings"], true);
    assert_eq!(config["attention"]["kv_heads"], 2);
    assert_eq!(config["attention"]["query_heads"], 4);
    assert_eq!(config["rope"]["layout"], "split_half");

    let embed = index.tensor_by_name("token_embedding.weight").unwrap();
    let head = index.tensor_by_name("output.weight").unwrap();
    assert_eq!(head.shared_with, Some(embed.id));
    assert!(head.id < embed.id);
    assert_eq!(
        head.storage_encoding().unwrap(),
        TensorEncoding::Block(BlockEncoding::Q4_K)
    );
    assert_eq!(
        rif.tensor_bytes(head.id).unwrap(),
        rif.tensor_bytes(embed.id).unwrap()
    );

    let parsed = parsed();
    let cases = [
        ("attn_norm", "attention_norm"),
        ("attn_q", "attention.query"),
        ("attn_k", "attention.key"),
        ("attn_v", "attention.value"),
        ("attn_output", "attention.output"),
        ("ffn_norm", "ffn_norm"),
        ("ffn_gate", "ffn.gate"),
        ("ffn_up", "ffn.up"),
        ("ffn_down", "ffn.down"),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for (source, dest) in (0..2)
        .flat_map(|layer| {
            cases.map(|(src, dest)| {
                (
                    format!("blk.{layer}.{src}.weight"),
                    format!("layers.{layer}.{dest}.weight"),
                )
            })
        })
        .chain([
            ("token_embd.weight".into(), "token_embedding.weight".into()),
            ("output_norm.weight".into(), "output_norm.weight".into()),
        ])
    {
        let source = &parsed.tensors[&source];
        let dest = index.tensor_by_name(&dest).unwrap();
        let encoding = dest.storage_encoding().unwrap();
        seen.insert((dest.dtype.to_string(), encoding.id()));
        assert_eq!(dest.shape, source.shape);
        assert_eq!(encoding, source.encoding);
        let source_bytes = &MIXED[source.offset as usize..(source.offset + source.len) as usize];
        let dest_bytes = rif.tensor_bytes(dest.id).unwrap();
        if dest.name.contains(".attention.query.") || dest.name.contains(".attention.key.") {
            let row_bytes = dest_bytes.len() / dest.shape[0] as usize;
            for (src, dst) in source_bytes
                .chunks_exact(8 * row_bytes)
                .zip(dest_bytes.chunks_exact(8 * row_bytes))
            {
                for (row, expected) in dst
                    .chunks_exact(row_bytes)
                    .zip([0, 2, 4, 6, 1, 3, 5, 7].map(|r| &src[r * row_bytes..(r + 1) * row_bytes]))
                {
                    assert_eq!(row, expected, "{}", dest.name);
                }
            }
        } else {
            assert_eq!(dest_bytes, source_bytes, "{}", dest.name);
        }
    }
    assert_eq!(seen.len(), 13);

    // Tokenizer entries were contiguous in the upstream writer's metadata.
    let start = find(MIXED, b"tokenizer.ggml.tokens") - 8;
    let end = find(MIXED, b"output_norm.weight") - 8;
    let mut expected = b"GGTK\x01\0\0\0".to_vec();
    expected.extend(6u64.to_le_bytes());
    expected.extend(&MIXED[start..end]);
    let mut tokenizer = Vec::new();
    rif.copy_section(TOKENIZER, &mut tokenizer).unwrap();
    assert_eq!(tokenizer, expected);

    let second = dir.path().join("deterministic.rif");
    convert(&model, &second, &options).unwrap();
    assert_eq!(std::fs::read(second).unwrap(), bytes);
}

#[test]
fn packed_qk_match_pinned_decodes_and_preserve_grouped_attention_scores() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    let output = dir.path().join("model.rif");
    std::fs::write(&model, MIXED).unwrap();
    convert(&model, &output, &Options::default()).unwrap();
    let bytes = std::fs::read(output).unwrap();
    let rif = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    // Pinned reference values in the RIF 1.1 vector fixture, indexed by
    // encoding order and block index. Q4_K and Q6_K are vectors 7 and 9.
    let projections = [("query", 7usize, 4), ("key", 9, 2)].map(|(role, kind, heads)| {
        let tensor = rif
            .index()
            .tensor_by_name(&format!("layers.0.attention.{role}.weight"))
            .unwrap();
        let TensorEncoding::Block(encoding) = tensor.storage_encoding().unwrap() else {
            panic!()
        };
        let basis = (5 * 32 + (kind - 5) * 256) * 16 * 4;
        let reference_block = |index: usize| {
            let start = basis + index * 256 * 4;
            VECTORS[start..start + 256 * 4]
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let project = |values: &[f32], column: usize| {
            values
                .iter()
                .enumerate()
                .map(|(j, &v)| f64::from(v) * (((j + column) % 13) as f64 - 6.0) / 4096.0)
                .sum::<f64>()
        };
        let source = (0..heads * 8)
            .map(|row| {
                (0..2)
                    .map(|b| project(&reference_block((5 * row + b) % 16), b * 256))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let mut canonical = Vec::new();
        for (row, packed) in rif
            .tensor_bytes(tensor.id)
            .unwrap()
            .chunks_exact(2 * encoding.spec().bytes)
            .enumerate()
        {
            let source_row = row / 8 * 8 + [0, 2, 4, 6, 1, 3, 5, 7][row % 8];
            let mut projection = 0.0;
            for (b, block) in packed.chunks_exact(encoding.spec().bytes).enumerate() {
                let mut values = [0.0; 256];
                reference::decode_block(encoding, block, &mut values).unwrap();
                let expected = reference_block((5 * source_row + b) % 16);
                assert!(values
                    .iter()
                    .zip(expected)
                    .all(|(&a, b)| a.to_bits() == b.to_bits()));
                projection += project(&values, b * 256);
            }
            canonical.push(projection);
        }
        (source, canonical)
    });
    let rotate = |x: &[f64], p: f64, split: bool| {
        let mut result = [0.0; 8];
        for j in 0..4 {
            let (a, b) = if split {
                (j, j + 4)
            } else {
                (2 * j, 2 * j + 1)
            };
            let (sin, cos) = (p / 10_000f64.powf(j as f64 / 4.0)).sin_cos();
            result[a] = x[a] * cos - x[b] * sin;
            result[b] = x[a] * sin + x[b] * cos;
        }
        result
    };
    let [(qs, qr), (ks, kr)] = projections;
    for (qp, kp) in [(0.0, 0.0), (3.0, 1.0), (127.0, 45.0)] {
        for head in 0..4 {
            let q = head * 8;
            let k = (head / 2) * 8;
            let dot =
                |q: [f64; 8], k: [f64; 8]| q.into_iter().zip(k).map(|(a, b)| a * b).sum::<f64>();
            let upstream = dot(
                rotate(&qs[q..q + 8], qp, false),
                rotate(&ks[k..k + 8], kp, false),
            );
            let canonical = dot(
                rotate(&qr[q..q + 8], qp, true),
                rotate(&kr[k..k + 8], kp, true),
            );
            assert!((upstream - canonical).abs() <= 1e-12 * upstream.abs().max(1.0));
        }
    }
}

#[test]
fn staged_verifier_detects_wrong_transform_with_valid_crc_and_uses_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("source.gguf");
    std::fs::write(&model, MIXED).unwrap();
    let mut checkpoint = load(&model, &Options::default()).unwrap();
    std::fs::write(&model, b"original replaced").unwrap();
    let mut correct = Vec::new();
    checkpoint.write(&mut correct, Limits::default()).unwrap();
    let mut forward = correct.as_slice();
    checkpoint
        .validate_output(&mut forward, correct.len() as u64, Limits::default())
        .unwrap();
    assert!(forward.is_empty());

    checkpoint
        .plan
        .iter_mut()
        .find(|p| p.source == "blk.0.attn_q.weight")
        .unwrap()
        .transform = Transform::Identity;
    let mut wrong = Vec::new();
    checkpoint.write(&mut wrong, Limits::default()).unwrap();
    RifReader::from_bytes(&wrong, Limits::default()).unwrap();
    let err = checkpoint
        .validate_output(wrong.as_slice(), wrong.len() as u64, Limits::default())
        .unwrap_err();
    assert!(err.to_string().contains("payload bytes differ"));
}

#[test]
fn rejects_malformed_and_unsupported_inputs_without_publication() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.gguf");
    let output = dir.path().join("model.rif");
    let options = Options {
        snapshot_dir: Some(dir.path().into()),
        ..Options::default()
    };
    let reject = |bytes: &[u8], diagnostic: &str, options: &Options| {
        std::fs::write(&source, bytes).unwrap();
        let error = convert(&source, &output, options).unwrap_err().to_string();
        assert!(
            error.contains(diagnostic),
            "{error:?} did not contain {diagnostic:?}"
        );
        assert!(!output.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    };
    let replace = |offset: usize, value: &[u8]| {
        let mut bytes = MIXED.to_vec();
        bytes[offset..offset + value.len()].copy_from_slice(value);
        bytes
    };
    reject(&replace(0, b"WXYZ"), "magic", &options);
    reject(&replace(4, &[0, 0, 0, 3]), "big-endian", &options);
    reject(&replace(4, &2u32.to_le_bytes()), "version 2", &options);
    reject(&replace(8, &u64::MAX.to_le_bytes()), "count", &options);
    reject(&replace(16, &u64::MAX.to_le_bytes()), "count", &options);
    reject(
        &replace(find(MIXED, b"llama"), b"mamba"),
        "architecture: mamba",
        &options,
    );
    let field = |key: &str| find(MIXED, key.as_bytes()) + key.len() + 4;
    reject(
        &replace(field("general.alignment"), &3u32.to_le_bytes()),
        "power-of-two",
        &options,
    );
    reject(
        &replace(field("general.alignment"), &(1u32 << 21).to_le_bytes()),
        "limit",
        &options,
    );
    reject(
        &replace(field("general.quantization_version"), &1u32.to_le_bytes()),
        "quantization_version",
        &options,
    );
    reject(
        &replace(field("llama.attention.head_count_kv"), &3u32.to_le_bytes()),
        "grouped heads",
        &options,
    );
    reject(
        &replace(field("llama.rope.dimension_count"), &4u32.to_le_bytes()),
        "partial Llama RoPE",
        &options,
    );
    reject(
        &replace(field("llama.vocab_size"), &2u32.to_le_bytes()),
        "vocabulary",
        &options,
    );
    reject(
        &replace(field("tokenizer.ggml.tokens") - 4, &99u32.to_le_bytes()),
        "metadata tag",
        &options,
    );
    reject(
        &replace(field("tokenizer.ggml.tokens") + 4, &u64::MAX.to_le_bytes()),
        "array element count",
        &options,
    );
    reject(
        &replace(field("tokenizer.ggml.tokens") + 20, &[0xff]),
        "UTF-8",
        &options,
    );
    reject(
        &replace(field("tokenizer.ggml.add_bos_token"), &[2]),
        "bool",
        &options,
    );
    let q = find(MIXED, b"blk.0.attn_q.weight") + "blk.0.attn_q.weight".len();
    reject(&replace(q, &5u32.to_le_bytes()), "rank", &options);
    reject(
        &replace(q + 4, &0u64.to_le_bytes()),
        "zero GGUF dimension",
        &options,
    );
    reject(
        &replace(q + 4, &288u64.to_le_bytes()),
        "multiple of the block size",
        &options,
    );
    reject(
        &replace(q + 12, &u64::MAX.to_le_bytes()),
        "overflow",
        &options,
    );
    reject(
        &replace(q + 20, &15u32.to_le_bytes()),
        "GGML tensor type 15",
        &options,
    );
    reject(&replace(q + 24, &0u64.to_le_bytes()), "offset 0", &options);
    reject(
        &replace(find(MIXED, b"blk.0.attn_q.weight"), b"blk.1.attn_q.weight"),
        "duplicate GGUF tensor",
        &options,
    );
    reject(
        &replace(MIXED.len() - 1, &[1]),
        "alignment padding",
        &options,
    );
    reject(&MIXED[..MIXED.len() - 1], "aligned end", &options);
    reject(&[MIXED, &[0]].concat(), "aligned end", &options);
    reject(
        &insert_metadata("llama.tensor_data_layout"),
        "tensor_data_layout",
        &options,
    );
    reject(
        &insert_metadata("llama.rope.scaling.factor"),
        "rope.scaling.factor",
        &options,
    );
    reject(&insert_metadata("split.count"), "sharded", &options);
    reject(
        &insert_metadata("general.name"),
        "duplicate GGUF metadata",
        &options,
    );
    let scale = parsed().tensors["blk.0.attn_q.weight"].offset as usize;
    reject(&replace(scale, &[0x00, 0x7c]), "nonfinite", &options);
    let mut limited = options.clone();
    limited.limits.max_file_bytes = MIXED.len() as u64 - 1;
    reject(MIXED, "GGUF file length", &limited);
    limited.limits = Limits {
        max_tensors: 20,
        ..Limits::default()
    };
    reject(MIXED, "Llama tensor count", &limited);
    limited.limits = Limits {
        max_tensor_directory_bytes: 20,
        ..Limits::default()
    };
    reject(MIXED, "descriptor bytes", &limited);
    limited.limits = Limits {
        max_metadata_bytes: 128,
        ..Limits::default()
    };
    reject(MIXED, "model metadata", &limited);
}

#[test]
fn publication_failures_preserve_the_winner_and_clean_staging() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.gguf");
    let output = dir.path().join("model.rif");
    let options = Options {
        snapshot_dir: Some(dir.path().into()),
        ..Options::default()
    };
    std::fs::write(&source, MIXED).unwrap();
    std::fs::write(&output, b"previous").unwrap();
    assert!(matches!(
        convert(&source, &output, &options),
        Err(ConvertError::OutputExists(_))
    ));
    assert_eq!(std::fs::read(&output).unwrap(), b"previous");
    std::fs::remove_file(&output).unwrap();
    let convert_one = || convert(&source, &output, &options);
    let (a, b) = std::thread::scope(|scope| {
        let other = scope.spawn(convert_one);
        (convert_one(), other.join().unwrap())
    });
    assert_ne!(a.is_ok(), b.is_ok());
    assert!(matches!(
        a.err().or(b.err()),
        Some(ConvertError::OutputExists(_))
    ));
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    let bytes = std::fs::read(output).unwrap();
    RifReader::from_bytes(&bytes, Limits::default()).unwrap();
}

#[test]
fn wide_projection_rows_stream_in_slices() {
    let row_bytes = GATHER_BYTES + 14;
    let mut file = tempfile::tempfile().unwrap();
    for row in 0..8 {
        file.write_all(&vec![row; row_bytes]).unwrap();
    }
    file.rewind().unwrap();
    let snapshot = RefCell::new(Snapshot {
        file,
        position: 0,
        stats: Default::default(),
    });
    let tensor = Tensor {
        shape: vec![8, row_bytes as u64 / 2],
        kind: 1,
        dtype: DType::F16,
        encoding: TensorEncoding::Raw,
        offset: 0,
        len: 8 * row_bytes as u64,
    };
    for verify in [false, true] {
        let mut stream = Payload {
            snapshot: &snapshot,
            tensor: &tensor,
            transform: Transform::Qk { head_dim: 8 },
            base_offset: tensor.offset,
            total_len: tensor.len,
            row_bytes: row_bytes as u64,
            verify,
            emitted: 0,
            window: Vec::new(),
            window_start: 0,
        };
        for tag in [0, 2, 4, 6, 1, 3, 5, 7] {
            let mut first = [0; 19];
            stream.read_exact(&mut first).unwrap();
            assert_eq!(first, [tag; 19]);
            let mut rest = vec![0; row_bytes - first.len()];
            stream.read_exact(&mut rest).unwrap();
            assert!(rest.iter().all(|&byte| byte == tag));
        }
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
        assert_eq!(stream.window.capacity(), 0);
    }
}

fn find(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .position(|part| part == needle)
        .unwrap()
}

fn insert_metadata(key: &str) -> Vec<u8> {
    let mut entry = Vec::new();
    entry.extend((key.len() as u64).to_le_bytes());
    entry.extend(key.as_bytes());
    entry.extend(8u32.to_le_bytes()); // string
    entry.extend((64 - 20 - key.len() as u64).to_le_bytes());
    entry.resize(64, b'x');
    let mut bytes = MIXED.to_vec();
    let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    bytes[16..24].copy_from_slice(&(count + 1).to_le_bytes());
    bytes.splice(24..24, entry);
    bytes
}
