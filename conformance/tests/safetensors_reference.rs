use engine_weights::{validate_bytes, LoadLimits, MappedSafetensors};
use safetensors::tensor::{serialize, Dtype, TensorView};
use safetensors::SafeTensors;
use std::collections::HashMap;

#[test]
fn official_writer_and_reader_agree_with_native_importer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reference.safetensors");
    let fp32 = [1f32.to_le_bytes(), (-2f32).to_le_bytes()].concat();
    let scalar = 9i64.to_le_bytes();
    let bf16 = [0x80, 0x3f, 0x00, 0x40];
    let fp4 = [0x21];
    let fp6 = [0x12, 0x34, 0x56];
    let tensors = vec![
        (
            "model.embed.weight",
            TensorView::new(Dtype::F32, vec![1, 2], &fp32).unwrap(),
        ),
        (
            "scalar",
            TensorView::new(Dtype::I64, vec![], &scalar).unwrap(),
        ),
        (
            "empty",
            TensorView::new(Dtype::F16, vec![0, 2], &[]).unwrap(),
        ),
        (
            "bf16",
            TensorView::new(Dtype::BF16, vec![2], &bf16).unwrap(),
        ),
        (
            "packed4",
            TensorView::new(Dtype::F4, vec![2], &fp4).unwrap(),
        ),
        (
            "packed6",
            TensorView::new(Dtype::F6_E2M3, vec![4], &fp6).unwrap(),
        ),
    ];
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    let bytes = serialize(tensors, Some(metadata)).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let reference = SafeTensors::deserialize(&bytes).unwrap();
    let native = MappedSafetensors::open(&path).unwrap();
    let index = validate_bytes(&bytes, LoadLimits::default()).unwrap();
    assert_eq!(reference.names().len(), native.index().tensors().len());
    assert_eq!(index.tensors(), native.index().tensors());
    assert_eq!(native.index().metadata()["format"], "pt");
    for name in reference.names() {
        let r = reference.tensor(name).unwrap();
        let n = native.tensor(name).unwrap();
        assert_eq!(
            format!("{:?}", r.dtype()),
            n.info.dtype().as_str(),
            "{name}"
        );
        assert_eq!(r.shape(), n.info.shape(), "{name}");
        assert_eq!(r.data(), n.bytes, "{name}");
    }
}

#[test]
fn both_readers_reject_basic_layout_corruption() {
    let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut payload = (header.len() as u64).to_le_bytes().to_vec();
    payload.extend_from_slice(header.as_bytes());
    payload.extend_from_slice(&[0; 4]);
    for n in 0..payload.len() {
        let broken = &payload[..n];
        assert!(
            SafeTensors::deserialize(broken).is_err(),
            "reference accepted truncation {n}"
        );
        assert!(
            validate_bytes(broken, LoadLimits::default()).is_err(),
            "native accepted truncation {n}"
        );
    }
    payload.push(0);
    assert!(SafeTensors::deserialize(&payload).is_err());
    assert!(validate_bytes(&payload, LoadLimits::default()).is_err());
}

#[test]
fn all_reference_dtype_widths_match_native_metadata() {
    let types = [
        Dtype::BOOL,
        Dtype::U8,
        Dtype::I8,
        Dtype::U16,
        Dtype::I16,
        Dtype::U32,
        Dtype::I32,
        Dtype::U64,
        Dtype::I64,
        Dtype::F16,
        Dtype::BF16,
        Dtype::F32,
        Dtype::F64,
        Dtype::C64,
        Dtype::F4,
        Dtype::F6_E2M3,
        Dtype::F6_E3M2,
        Dtype::F8_E5M2,
        Dtype::F8_E4M3,
        Dtype::F8_E8M0,
        Dtype::F8_E4M3FNUZ,
        Dtype::F8_E5M2FNUZ,
    ];
    for dtype in types {
        // Eight elements make every supported bit width byte-aligned.
        let data = vec![0; dtype.bitsize()];
        let bytes = serialize(
            [("x", TensorView::new(dtype, vec![8], &data).unwrap())],
            None,
        )
        .unwrap();
        let native = validate_bytes(&bytes, LoadLimits::default()).unwrap();
        let info = &native.tensors()["x"];
        assert_eq!(info.dtype().bits(), dtype.bitsize(), "{dtype:?}");
        assert_eq!(info.byte_len(), data.len(), "{dtype:?}");
        assert_eq!(info.dtype().as_str(), format!("{dtype:?}"));
    }
}
