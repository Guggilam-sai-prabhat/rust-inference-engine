use super::*;
use crate::checkpoint::{convert, verify};
use crate::{Limits, RifReader};

struct Fixture {
    metadata: Vec<(&'static str, u32, Vec<u8>)>,
    tensors: Vec<(&'static str, Vec<u64>, u32, Vec<u8>)>,
}

fn string(value: &str) -> Vec<u8> {
    let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
    bytes.extend(value.as_bytes());
    bytes
}

impl Fixture {
    fn new() -> Self {
        let mut metadata = vec![("general.architecture", 8, string("dhir"))];
        for (key, value) in [
            ("general.quantization_version", 2u32),
            ("dhir.block_count", 1),
            ("dhir.context_length", 64),
            ("dhir.embedding_length", 32),
            ("dhir.feed_forward_length", 64),
            ("dhir.attention.head_count", 4),
            ("dhir.attention.head_count_kv", 2),
            ("dhir.attention.key_length", 8),
            ("dhir.attention.value_length", 8),
        ] {
            metadata.push((key, 4, value.to_le_bytes().to_vec()));
        }
        for (key, value) in [
            ("dhir.rope.freq_base", 1_000_000f32),
            ("dhir.attention.layer_norm_rms_epsilon", 1e-6),
        ] {
            metadata.push((key, 6, value.to_le_bytes().to_vec()));
        }
        let mut tensors = Vec::new();
        for (name, shape, kind) in [
            ("token_embd.weight", &[32, 7][..], 8),
            ("output_norm.weight", &[32], 0),
            ("blk.0.attn_norm.weight", &[32], 0),
            ("blk.0.attn_q.weight", &[32, 32], 8),
            ("blk.0.attn_k.weight", &[32, 16], 0),
            ("blk.0.attn_v.weight", &[32, 16], 8),
            ("blk.0.attn_q_norm.weight", &[8], 0),
            ("blk.0.attn_k_norm.weight", &[8], 0),
            ("blk.0.attn_output.weight", &[32, 32], 8),
            ("blk.0.ffn_norm.weight", &[32], 0),
            ("blk.0.ffn_gate.weight", &[32, 64], 8),
            ("blk.0.ffn_up.weight", &[32, 64], 8),
            ("blk.0.ffn_down.weight", &[64, 32], 8),
        ] {
            let elements = shape.iter().product::<u64>() as usize;
            let data = if kind == 8 {
                (0..elements / 32)
                    .flat_map(|block| {
                        [0, 60]
                            .into_iter()
                            .chain((0..32).map(move |i| (block + i) as u8))
                    })
                    .collect()
            } else {
                (0..elements)
                    .flat_map(|i| (i as f32 * 0.0625 + 0.5).to_le_bytes())
                    .collect()
            };
            tensors.push((name, shape.to_vec(), kind, data));
        }
        Self { metadata, tensors }
    }

    fn bytes(&self) -> Vec<u8> {
        let align = |size: usize| size.next_multiple_of(32);
        let mut bytes = b"GGUF\x03\0\0\0".to_vec();
        bytes.extend((self.tensors.len() as u64).to_le_bytes());
        bytes.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, tag, value) in &self.metadata {
            bytes.extend(string(key));
            bytes.extend(tag.to_le_bytes());
            bytes.extend(value);
        }
        let mut weights = Vec::new();
        for (name, shape, kind, data) in &self.tensors {
            bytes.extend(string(name));
            bytes.extend((shape.len() as u32).to_le_bytes());
            for dim in shape {
                bytes.extend(dim.to_le_bytes());
            }
            bytes.extend(kind.to_le_bytes());
            bytes.extend((weights.len() as u64).to_le_bytes());
            weights.extend(data);
            weights.resize(align(weights.len()), 0);
        }
        bytes.resize(align(bytes.len()), 0);
        bytes.extend(weights);
        bytes
    }
}

#[test]
fn split_half_packed_and_dense_rows_keep_their_order_and_output_ownership() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("dhir.gguf");
    for explicit in [false, true] {
        let mut fixture = Fixture::new();
        if explicit {
            fixture
                .tensors
                .push(("output.weight", vec![32, 7], 0, vec![0; 32 * 7 * 4]));
        }
        std::fs::write(&source, fixture.bytes()).unwrap();
        let output = dir.path().join(format!("model-{explicit}.rif"));
        let options = Options::default();
        convert(&source, &output, &options).unwrap();
        verify(&source, &output, &options).unwrap();
        let bytes = std::fs::read(output).unwrap();
        let rif = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
        let index = rif.index();
        assert_eq!(index.metadata().architecture, "org.rif.dhir");
        assert_eq!(index.metadata().configuration_version, 1);
        assert_eq!(
            index.metadata().configuration["attention"]["qk_norm"],
            "per_head_rms_before_rope"
        );
        let embed = index.tensor_by_name("token_embedding.weight").unwrap();
        let out = index.tensor_by_name("output.weight").unwrap();
        assert_eq!(out.shared_with, (!explicit).then_some(embed.id));
        for (source, destination) in [
            ("attn_q", "attention.query"),
            ("attn_k", "attention.key"),
            ("attn_q_norm", "attention.query_norm"),
            ("attn_k_norm", "attention.key_norm"),
        ] {
            let name = format!("blk.0.{source}.weight");
            let (_, _, _, data) = fixture
                .tensors
                .iter()
                .find(|tensor| tensor.0 == name)
                .unwrap();
            let target = index
                .tensor_by_name(&format!("layers.0.{destination}.weight"))
                .unwrap();
            assert_eq!(rif.tensor_bytes(target.id).unwrap(), data);
        }
        assert!(convert(
            &source,
            dir.path().join(format!("model-{explicit}.rif")).as_path(),
            &options
        )
        .is_err());
    }
}

#[test]
fn rejects_unsupported_dhir_semantics_and_bad_roles_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("dhir.gguf");
    let output = dir.path().join("model.rif");
    let reject = |fixture: Fixture, expected: &str| {
        std::fs::write(&source, fixture.bytes()).unwrap();
        let message = convert(&source, &output, &Options::default())
            .unwrap_err()
            .to_string();
        assert!(
            message.contains(expected),
            "{message:?} does not contain {expected:?}"
        );
        assert!(!output.exists());
    };
    for (key, tag, value, expected) in [
        (
            "general.architecture",
            8,
            string("dhirmoe"),
            "requires expert tensors and routing",
        ),
        (
            "general.architecture",
            8,
            string("unknown"),
            "unsupported checkpoint architecture",
        ),
        (
            "dhir.block_count",
            4,
            0u32.to_le_bytes().to_vec(),
            "dhir.block_count",
        ),
        (
            "dhir.attention.key_length",
            5,
            8i32.to_le_bytes().to_vec(),
            "positive u32",
        ),
        (
            "dhir.attention.head_count_kv",
            4,
            3u32.to_le_bytes().to_vec(),
            "grouped heads",
        ),
        (
            "dhir.rope.scaling.type",
            8,
            string("linear"),
            "must be none",
        ),
        (
            "dhir.rope.dimension_count",
            4,
            4u32.to_le_bytes().to_vec(),
            "partial Dhir RoPE",
        ),
        (
            "dhir.attention.qk_norm",
            8,
            string("none"),
            "dhir.attention.qk_norm",
        ),
        ("dhir.attention.bias", 7, vec![1], "dhir.attention.bias"),
        (
            "dhir.feed_forward.activation",
            8,
            string("relu"),
            "dhir.feed_forward.activation",
        ),
    ] {
        let mut fixture = Fixture::new();
        fixture.metadata.retain(|entry| entry.0 != key);
        fixture.metadata.push((key, tag, value));
        reject(fixture, expected);
    }
    let mut fixture = Fixture::new();
    fixture
        .metadata
        .retain(|entry| entry.0 != "dhir.attention.layer_norm_rms_epsilon");
    reject(fixture, "layer_norm_rms_epsilon");
    let mut fixture = Fixture::new();
    fixture
        .tensors
        .retain(|entry| entry.0 != "blk.0.attn_q_norm.weight");
    reject(fixture, "blk.0.attn_q_norm.weight");
    let mut fixture = Fixture::new();
    fixture.tensors.push(fixture.tensors[0].clone());
    reject(fixture, "duplicate GGUF tensor name");
    let mut fixture = Fixture::new();
    fixture
        .tensors
        .push(("blk.1.attn_q_norm.weight", vec![8], 0, vec![0; 32]));
    reject(fixture, "blk.1.attn_q_norm.weight");
    let mut fixture = Fixture::new();
    fixture.tensors[0].1[0] = 31;
    reject(fixture, "invalid GGUF shape");
    let mut fixture = Fixture::new();
    let norm = fixture
        .tensors
        .iter_mut()
        .find(|entry| entry.0 == "blk.0.attn_norm.weight")
        .unwrap();
    norm.2 = 8;
    norm.3 = vec![0; 34];
    reject(fixture, "normalization tensor");
}

#[test]
fn staged_readback_independently_requires_identity_order_for_dhir() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("dhir.gguf");
    std::fs::write(&source, Fixture::new().bytes()).unwrap();
    let mut checkpoint = load(&source, &Options::default()).unwrap();
    checkpoint
        .plan
        .iter_mut()
        .find(|entry| entry.source == "blk.0.attn_q.weight")
        .unwrap()
        .transform = Transform::Qk { head_dim: 8 };
    let mut wrong = Vec::new();
    checkpoint.write(&mut wrong, Limits::default()).unwrap();
    RifReader::from_bytes(&wrong, Limits::default()).unwrap();
    let error = checkpoint
        .validate_output(wrong.as_slice(), wrong.len() as u64, Limits::default())
        .unwrap_err();
    assert!(error.to_string().contains("payload bytes differ"));
}
