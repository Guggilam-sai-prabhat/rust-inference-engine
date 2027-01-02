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
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--threads",
                "0",
            ][..],
            "--threads requires",
        ),
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--threads",
                "not-a-number",
            ][..],
            "--threads requires",
        ),
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--threads-prefill",
                "0",
            ][..],
            "--threads-prefill requires",
        ),
        (
            &[
                "generate",
                "--model",
                "x",
                "--prompt",
                "hi",
                "--threads-decode",
                "0",
            ][..],
            "--threads-decode requires",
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
    // Synthetic mixed GGUF fixture lacks tokenizer.ggml.model.
    assert!(
        stderr.contains("missing required tokenizer.ggml.model") || stderr.contains("unsupported"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn cli_generate_executes_quantized_rif_cached_and_uncached_identically() {
    use engine_format::{
        write, BlockEncoding, ModelMetadata, Provenance, SectionInput, TensorEncoding, TensorInput,
        TensorSource,
    };

    let dir = tempfile::tempdir().unwrap();
    let vocab = 32usize;
    let hidden = 32usize;
    let inter = 32usize;
    let q_heads = 2usize;
    let kv_heads = 1usize;
    let head_dim = 16usize;

    // Minimal HFAS v1 tokenizer covering vocab 0..32.
    let mut vocab_map = serde_json::Map::new();
    vocab_map.insert("<bos>".into(), serde_json::json!(0));
    vocab_map.insert("<eos>".into(), serde_json::json!(1));
    for id in 2..vocab {
        let ch = char::from(b'a' + ((id - 2) % 26) as u8);
        let tok = if id < 28 {
            ch.to_string()
        } else {
            format!("{ch}{}", id - 28)
        };
        vocab_map.insert(tok, serde_json::json!(id));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab_map,
            "merges": []
        }
    });
    let tok_cfg = serde_json::json!({"bos_token": "<bos>", "eos_token": "<eos>"});
    let tok_json_bytes = serde_json::to_vec(&tok_json).unwrap();
    let tok_cfg_bytes = serde_json::to_vec(&tok_cfg).unwrap();
    let mut hfas = Vec::new();
    hfas.extend_from_slice(b"HFAS");
    hfas.extend_from_slice(&1u16.to_le_bytes());
    hfas.extend_from_slice(&2u16.to_le_bytes());
    for (name, bytes) in [
        ("tokenizer.json", tok_json_bytes.as_slice()),
        ("tokenizer_config.json", tok_cfg_bytes.as_slice()),
    ] {
        hfas.extend_from_slice(&(name.len() as u16).to_le_bytes());
        hfas.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        hfas.extend_from_slice(name.as_bytes());
        hfas.extend_from_slice(bytes);
    }

    let make_q8_0 = |rows: usize, seed: u8| -> Vec<u8> {
        let mut buf = vec![0u8; rows * 34];
        for r in 0..rows {
            let blk = &mut buf[r * 34..(r + 1) * 34];
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes()); // d = 0.015625
            for (j, slot) in blk[2..34].iter_mut().enumerate() {
                *slot = ((r.wrapping_mul(7) + j.wrapping_mul(3) + usize::from(seed)) % 25) as u8;
            }
        }
        buf
    };
    let make_q4_0 = |rows: usize, seed: u8| -> Vec<u8> {
        let mut buf = vec![0u8; rows * 18];
        for r in 0..rows {
            let blk = &mut buf[r * 18..(r + 1) * 18];
            blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            for (j, slot) in blk[2..18].iter_mut().enumerate() {
                let lo = ((r + j + usize::from(seed)) % 15) as u8;
                let hi = ((r * 3 + j + usize::from(seed)) % 15) as u8;
                *slot = lo | (hi << 4);
            }
        }
        buf
    };
    let ones_f32: Vec<u8> = (0..hidden).flat_map(|_| 1.0f32.to_le_bytes()).collect();

    let emb_bytes = make_q8_0(vocab, 1);
    let q_bytes = make_q4_0(q_heads * head_dim, 2);
    let k_bytes = make_q4_0(kv_heads * head_dim, 3);
    let v_bytes = make_q8_0(kv_heads * head_dim, 4);
    let o_bytes = make_q4_0(hidden, 5);
    let gate_bytes = make_q4_0(inter, 6);
    let up_bytes = make_q8_0(inter, 7);
    let down_bytes = make_q4_0(hidden, 8);

    let shape_vh = [vocab as u64, hidden as u64];
    let shape_h = [hidden as u64];
    let shape_qh = [(q_heads * head_dim) as u64, hidden as u64];
    let shape_kh = [(kv_heads * head_dim) as u64, hidden as u64];
    let shape_hq = [hidden as u64, (q_heads * head_dim) as u64];
    let shape_ih = [inter as u64, hidden as u64];
    let shape_hi = [hidden as u64, inter as u64];

    let mut k_slice = k_bytes.as_slice();
    let mut o_slice = o_bytes.as_slice();
    let mut q_slice = q_bytes.as_slice();
    let mut v_slice = v_bytes.as_slice();
    let mut n1_slice = ones_f32.as_slice();
    let mut down_slice = down_bytes.as_slice();
    let mut gate_slice = gate_bytes.as_slice();
    let mut up_slice = up_bytes.as_slice();
    let mut n2_slice = ones_f32.as_slice();
    let mut n3_slice = ones_f32.as_slice();
    let mut emb_slice = emb_bytes.as_slice();

    let mut inputs = vec![
        TensorInput {
            id: 1,
            name: "layers.0.attention.key.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q4_0),
            shape: &shape_kh,
            source: TensorSource::Data(&mut k_slice),
        },
        TensorInput {
            id: 2,
            name: "layers.0.attention.output.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q4_0),
            shape: &shape_hq,
            source: TensorSource::Data(&mut o_slice),
        },
        TensorInput {
            id: 3,
            name: "layers.0.attention.query.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q4_0),
            shape: &shape_qh,
            source: TensorSource::Data(&mut q_slice),
        },
        TensorInput {
            id: 4,
            name: "layers.0.attention.value.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q8_0),
            shape: &shape_kh,
            source: TensorSource::Data(&mut v_slice),
        },
        TensorInput {
            id: 5,
            name: "layers.0.attention_norm.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Raw,
            shape: &shape_h,
            source: TensorSource::Data(&mut n1_slice),
        },
        TensorInput {
            id: 6,
            name: "layers.0.ffn.down.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q4_0),
            shape: &shape_hi,
            source: TensorSource::Data(&mut down_slice),
        },
        TensorInput {
            id: 7,
            name: "layers.0.ffn.gate.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q4_0),
            shape: &shape_ih,
            source: TensorSource::Data(&mut gate_slice),
        },
        TensorInput {
            id: 8,
            name: "layers.0.ffn.up.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q8_0),
            shape: &shape_ih,
            source: TensorSource::Data(&mut up_slice),
        },
        TensorInput {
            id: 9,
            name: "layers.0.ffn_norm.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Raw,
            shape: &shape_h,
            source: TensorSource::Data(&mut n2_slice),
        },
        TensorInput {
            id: 10,
            name: "output.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q8_0),
            shape: &shape_vh,
            source: TensorSource::Shared(12),
        },
        TensorInput {
            id: 11,
            name: "output_norm.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Raw,
            shape: &shape_h,
            source: TensorSource::Data(&mut n3_slice),
        },
        TensorInput {
            id: 12,
            name: "token_embedding.weight",
            dtype: DType::F32,
            encoding: TensorEncoding::Block(BlockEncoding::Q8_0),
            shape: &shape_vh,
            source: TensorSource::Data(&mut emb_slice),
        },
    ];
    let cfg_val = serde_json::json!({
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "layer_count": 1,
        "max_position_embeddings": 32,
        "attention": {"causal": true, "query_heads": q_heads, "kv_heads": kv_heads, "head_dim": head_dim, "bias": false, "dropout": 0.0, "qk_norm": "none"},
        "rope": {"theta": 10000.0, "layout": "split_half", "type": "default", "parameters": null},
        "normalization": {"kind": "rms", "epsilon": 1e-5, "placement": "pre_sublayer"},
        "mlp": {"kind": "gated", "activation": "silu", "bias": false},
        "tied_embeddings": true
    });
    let serde_json::Value::Object(cfg_map) = cfg_val else {
        unreachable!()
    };
    let mut hfas_slice = hfas.as_slice();
    let mut sections = vec![SectionInput {
        id: TOKENIZER,
        len: hfas.len() as u64,
        source: &mut hfas_slice,
    }];
    let mut rif_bytes = Vec::new();
    write(
        &mut rif_bytes,
        &ModelMetadata {
            architecture: "org.rif.llama".into(),
            configuration_version: 2,
            configuration: cfg_map,
            provenance: Provenance::default(),
        },
        &mut inputs,
        &mut sections,
        Limits::default(),
    )
    .unwrap();

    let model_path = dir.path().join("quant-gen.rif");
    std::fs::write(&model_path, &rif_bytes).unwrap();
    let model_str = model_path.to_str().unwrap();
    let snap_str = dir.path().to_str().unwrap();

    let cached = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(
        cached.status.success(),
        "cached failed: {}",
        String::from_utf8_lossy(&cached.stderr)
    );
    let uncached = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--uncached",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(
        uncached.status.success(),
        "uncached failed: {}",
        String::from_utf8_lossy(&uncached.stderr)
    );
    assert_eq!(cached.stdout, uncached.stdout);
    let stderr = String::from_utf8(cached.stderr).unwrap();
    assert!(stderr.contains("quantized_bytes="), "{stderr}");
    assert!(stderr.contains("Q4_0:5"), "{stderr}");
    assert!(stderr.contains("Q8_0:3"), "{stderr}");
    assert!(stderr.contains("F32:3"), "{stderr}");
    assert!(stderr.contains("tied=true"), "{stderr}");

    // Verify explicit thread selection (`--threads 4`, `--threads 1`, `--cpu-mode scalar`).
    let opt_4t = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--cpu-mode",
        "optimized",
        "--threads",
        "4",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(
        opt_4t.status.success(),
        "opt 4T failed: {}",
        String::from_utf8_lossy(&opt_4t.stderr)
    );
    let opt_1t = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--cpu-mode",
        "optimized",
        "--threads",
        "1",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(opt_1t.status.success());
    let scalar_ref = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--cpu-mode",
        "scalar",
        "--threads",
        "4",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(scalar_ref.status.success());

    assert_eq!(opt_4t.stdout, opt_1t.stdout);
    assert_eq!(opt_4t.stdout, scalar_ref.stdout);

    let err_4t = String::from_utf8(opt_4t.stderr).unwrap();
    assert!(err_4t.contains("mode=optimized"), "{err_4t}");
    assert!(err_4t.contains("workers=4 bg_threads=3"), "{err_4t}");
    assert!(err_4t.contains("physical_cores="), "{err_4t}");
    assert!(err_4t.contains("peak_worker_scratch_bytes="), "{err_4t}");

    let err_1t = String::from_utf8(opt_1t.stderr).unwrap();
    assert!(err_1t.contains("workers=1 bg_threads=0"), "{err_1t}");

    let err_sc = String::from_utf8(scalar_ref.stderr).unwrap();
    assert!(err_sc.contains("mode=scalar"), "{err_sc}");
    assert!(err_sc.contains("workers=1 bg_threads=0"), "{err_sc}");

    // Verify `--cpu-mode simd` alias and `--cpu-mode int-dot` opt-in execution + diagnostics.
    let simd_alias = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--cpu-mode",
        "simd",
        "--threads",
        "2",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(simd_alias.status.success());
    assert_eq!(simd_alias.stdout, opt_4t.stdout);
    let err_simd = String::from_utf8(simd_alias.stderr).unwrap();
    assert!(err_simd.contains("mode=optimized"), "{err_simd}");
    assert!(err_simd.contains("int_dot_active=false"), "{err_simd}");

    let int_dot_run = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--cpu-mode",
        "int-dot",
        "--threads",
        "2",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(
        int_dot_run.status.success(),
        "int-dot CLI failed: {}",
        String::from_utf8_lossy(&int_dot_run.stderr)
    );
    let int_stdout = String::from_utf8(int_dot_run.stdout).unwrap();
    assert!(
        !int_stdout.contains("[engine]"),
        "diagnostics must never pollute stdout: {int_stdout:?}"
    );
    let err_int = String::from_utf8(int_dot_run.stderr).unwrap();
    assert!(err_int.contains("mode=int-dot"), "{err_int}");
    assert!(err_int.contains("act_pack_calls="), "{err_int}");
    assert!(err_int.contains("peak_temp_act_quant_bytes="), "{err_int}");

    // Verify that `mapped` residency is isolated from default CLI execution unless explicitly opted in.
    let gated_mapped = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--max-new-tokens",
        "6",
        "--ignore-eos",
        "--weight-residency",
        "mapped",
        "--snapshot-dir",
        snap_str,
    ]);
    assert!(
        !gated_mapped.status.success(),
        "default mapped residency must fail closed without --allow-experimental-mapped"
    );
    let gated_err = String::from_utf8(gated_mapped.stderr).unwrap();
    assert!(
        gated_err.contains("--allow-experimental-mapped"),
        "expected opt-in guidance in stderr, got: {gated_err}"
    );

    // Verify weight residency policies via CLI: opt-in experimental mapped, streaming (sync & prefetch), hybrid.
    for (policy, extra) in [
        ("mapped", vec!["--allow-experimental-mapped"]),
        (
            "streaming",
            vec![
                "--weight-memory-budget",
                "16384",
                "--weight-prefetch-depth",
                "0",
            ],
        ),
        (
            "streaming",
            vec![
                "--weight-memory-budget",
                "32768",
                "--weight-prefetch-depth",
                "1",
            ],
        ),
        (
            "hybrid",
            vec![
                "--weight-memory-budget",
                "32768",
                "--hybrid-cache-policy",
                "pinned",
            ],
        ),
    ] {
        let mut args = vec![
            "generate",
            "--model",
            model_str,
            "--prompt",
            "abc",
            "--max-new-tokens",
            "6",
            "--ignore-eos",
            "--cpu-mode",
            "optimized",
            "--threads",
            "2",
            "--weight-residency",
            policy,
            "--snapshot-dir",
            snap_str,
        ];
        args.extend(extra);
        let out = cli(&args);
        assert!(
            out.status.success(),
            "policy {policy} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            out.stdout, opt_4t.stdout,
            "CLI output mismatch for residency policy {policy}"
        );
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(
            err.contains(&format!(
                "[engine] residency: requested={policy} selected={policy}"
            )),
            "{err}"
        );
    }

    // Impossible tiny budget must fail cleanly with exit code 1 (no panic).
    let tiny_budget = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--weight-residency",
        "streaming",
        "--weight-memory-budget",
        "1",
        "--snapshot-dir",
        snap_str,
    ]);
    assert_eq!(tiny_budget.status.code(), Some(1));
    let tiny_err = String::from_utf8(tiny_budget.stderr).unwrap();
    assert!(tiny_err.contains("below minimum feasible"), "{tiny_err}");

    // Invalid residency option fails argument validation with exit code 2.
    let bad_policy = cli(&[
        "generate",
        "--model",
        model_str,
        "--prompt",
        "abc",
        "--weight-residency",
        "invalid-mode",
    ]);
    assert_eq!(bad_policy.status.code(), Some(2));
}

#[test]
fn cli_devices_cpu_json_and_gpu_argument_validation_work_without_gpu() {
    let cpu_devs = cli(&["devices", "--backend", "cpu", "--json"]);
    assert!(
        cpu_devs.status.success(),
        "devices --backend cpu failed: {}",
        String::from_utf8_lossy(&cpu_devs.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&cpu_devs.stdout).unwrap();
    assert_eq!(parsed["cpu"]["full_llm_inference_available"], true);
    assert!(parsed["cpu"]["physical_cores"].as_u64().unwrap() >= 1);

    assert!(cli(&["gpu", "--help"]).status.success());
    assert!(cli(&["devices", "--help"]).status.success());

    // Invalid backend & subcommand fail with usage exit code 2.
    assert_eq!(
        cli(&["devices", "--backend", "cuda"]).status.code(),
        Some(2)
    );
    assert_eq!(cli(&["gpu", "unknown"]).status.code(), Some(2));
    assert_eq!(
        cli(&["gpu", "self-test", "--elements", "0"]).status.code(),
        Some(2)
    );
    assert_eq!(
        cli(&["gpu", "self-test", "--suite", "invalid-suite"])
            .status
            .code(),
        Some(2)
    );
    assert!(cli(&["gpu", "benchmark", "--help"]).status.success());
    assert_eq!(
        cli(&["gpu", "benchmark", "--operator", "not-an-op"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        cli(&["gpu", "benchmark", "--dtype", "q8_0"]).status.code(),
        Some(2)
    );
    assert_eq!(
        cli(&["gpu", "benchmark", "--iters", "0"]).status.code(),
        Some(2)
    );
    assert_eq!(
        cli(&[
            "generate",
            "--model",
            "x.rif",
            "--prompt",
            "hi",
            "--backend",
            "cuda"
        ])
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        cli(&[
            "generate",
            "--model",
            "x.rif",
            "--prompt",
            "hi",
            "--backend",
            "vulkan",
            "--gpu-memory-budget",
            "0"
        ])
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        cli(&[
            "generate",
            "--model",
            "x.rif",
            "--prompt",
            "hi",
            "--max-new-tokens",
            "4",
            "--max-tokens",
            "8"
        ])
        .status
        .code(),
        Some(2)
    );
}
