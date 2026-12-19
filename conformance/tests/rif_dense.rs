#![forbid(unsafe_code)]

use engine_format::{
    write, Conversion, DType, Error, Limits, ModelMetadata, Provenance, RifReader, SectionInput,
    TensorEncoding, TensorInput, TensorSource, BACKEND_PACKING,
};
use serde_json::json;
use std::io::{self, Cursor, Read};
use std::ops::Range;

const MIXED: &[u8] = include_bytes!("../fixtures/rif/v11-dense.rif");
const REORDERED: &[u8] = include_bytes!("../fixtures/rif/v11-dense-reordered.rif");
const LEGACY: &[u8] = include_bytes!("../fixtures/rif/mixed.rif");
const PRIVATE: u32 = 0x8000_0001;
const PACK: &[u8] = b"opaque\0pack";
const EXTRA: &[u8] = b"example.test\0extra";
const F32: &[u8] = &[0, 0, 128, 63, 0, 0, 0, 128, 66, 0, 192, 127, 0, 0, 0, 0];
const F16: &[u8] = &[0, 60, 0, 192, 0, 124];
const BF16: &[u8] = &[128, 63, 193, 127];
const SCALAR: &[u8] = &[0, 0, 64, 64];

fn metadata() -> ModelMetadata {
    ModelMetadata {
        architecture: "org.rif.fixture".to_owned(),
        configuration_version: 1,
        configuration: json!({"hidden_size":4,"nested":{"axes":[1,true,null]}})
            .as_object()
            .unwrap()
            .clone(),
        provenance: Provenance {
            source: Some("synthetic".to_owned()),
            conversion: Some(Conversion {
                tool: "fixture".to_owned(),
                version: "1".to_owned(),
                parameters: Default::default(),
            }),
            ..Provenance::default()
        },
    }
}

fn data<'a>(
    id: u32,
    name: &'a str,
    dtype: DType,
    shape: &'a [u64],
    source: &'a mut dyn Read,
) -> TensorInput<'a> {
    TensorInput {
        id,
        name,
        dtype,
        shape,
        encoding: TensorEncoding::Raw,
        source: TensorSource::Data(source),
    }
}

fn alias<'a>(
    id: u32,
    name: &'a str,
    dtype: DType,
    shape: &'a [u64],
    target: u32,
) -> TensorInput<'a> {
    TensorInput {
        id,
        name,
        dtype,
        shape,
        encoding: TensorEncoding::Raw,
        source: TensorSource::Shared(target),
    }
}

#[test]
fn independent_golden_and_native_writer_match_byte_for_byte() {
    let mut fp32 = F32;
    let mut fp16 = F16;
    let mut bf16 = BF16;
    let mut scalar = SCALAR;
    let mut empty = io::empty();
    let mut pack = PACK;
    let mut extra = EXTRA;
    let mut inputs = [
        alias(6, "tied", DType::F32, &[2, 2], 1),
        data(1, "fp32", DType::F32, &[2, 2], &mut fp32),
        data(2, "fp16", DType::F16, &[3], &mut fp16),
        data(3, "bf16", DType::BF16, &[2], &mut bf16),
        data(4, "scalar", DType::F32, &[], &mut scalar),
        data(5, "empty", DType::BF16, &[2, 0, 5], &mut empty),
        alias(7, "tied_empty", DType::BF16, &[2, 0, 5], 5),
    ];
    let mut optional = [
        SectionInput {
            id: BACKEND_PACKING,
            len: PACK.len() as u64,
            source: &mut pack,
        },
        SectionInput {
            id: PRIVATE,
            len: EXTRA.len() as u64,
            source: &mut extra,
        },
    ];
    let mut bytes = Vec::new();
    write(
        &mut bytes,
        &metadata(),
        &mut inputs,
        &mut optional,
        Limits::default(),
    )
    .unwrap();
    assert_eq!(bytes, MIXED);
    let mut reader = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    assert_eq!(reader.index().metadata(), &metadata());
    assert_eq!(reader.index().tensors().len(), 7);
    for (input, expected) in inputs.iter().zip([F32, F32, F16, BF16, SCALAR, &[], &[]]) {
        let entry = reader.index().tensor_by_name(input.name).unwrap();
        assert_eq!(entry.id, input.id);
        assert_eq!(entry.shape, input.shape);
        assert_eq!(entry.dtype, input.dtype);
        assert_eq!((entry.encoding, entry.layout), (1, 1));
        assert_eq!(reader.tensor_bytes(entry.id).unwrap(), expected);
        assert_eq!(reader.read_tensor(input.id).unwrap(), expected);
    }
    let tied = reader.index().tensor(6).unwrap();
    assert_eq!(tied.shared_with, Some(1));
    assert_eq!(tied.payload, reader.index().tensor(1).unwrap().payload);
    let mut output = Vec::new();
    assert_eq!(
        reader.copy_section(PRIVATE, &mut output).unwrap(),
        EXTRA.len() as u64
    );
    assert_eq!(output, EXTRA);
}

#[test]
fn reader_accepts_alternate_architecture_and_section_order() {
    let reader = RifReader::from_bytes(REORDERED, Limits::default()).unwrap();
    let index = reader.index();
    assert_eq!(index.metadata().architecture, "test.example.linear");
    assert_eq!(index.metadata().configuration_version, 3);
    assert_eq!(
        index
            .sections()
            .iter()
            .map(|section| section.id)
            .collect::<Vec<_>>(),
        [3, 16, 1, 2]
    );
    assert_eq!(index.tensor(9).unwrap().dtype, DType::I32);
    assert_eq!(
        reader.tensor_bytes(9).unwrap(),
        &[255, 255, 255, 255, 42, 0, 0, 0]
    );
}

struct LimitedReader<R>(R);

impl<R: Read> Read for LimitedReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        assert!(buffer.len() <= 64 * 1024);
        let chunk = buffer.len().min(733);
        self.0.read(&mut buffer[..chunk])
    }
}

#[test]
fn streaming_and_snapshot_are_independent_of_source_changes() {
    let mut input = LimitedReader(io::repeat(0x51).take(180_000));
    let mut output = Vec::new();
    let limits = Limits {
        max_payload_read_bytes: 128,
        ..Limits::default()
    };
    write(
        &mut output,
        &metadata(),
        &mut [data(4, "large", DType::U8, &[180_000], &mut input)],
        &mut [],
        limits,
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut stream = RifReader::from_stream(
        LimitedReader(Cursor::new(&output)),
        limits,
        Some(dir.path()),
    )
    .unwrap();
    assert!(matches!(stream.read_tensor(4), Err(Error::Limit(_))));
    let mut payload = Vec::new();
    assert_eq!(stream.copy_tensor(4, &mut payload).unwrap(), 180_000);
    assert_eq!(payload, vec![0x51; 180_000]);
    let source = dir.path().join("mutable.rif");
    std::fs::write(&source, MIXED).unwrap();
    let mut artifact = RifReader::open_with_limits(&source, limits, Some(dir.path())).unwrap();
    std::fs::write(&source, b"changed and truncated").unwrap();
    assert_eq!(artifact.read_tensor(6).unwrap(), F32);
}

fn checksum(bytes: impl Iterator<Item = u8>) -> u32 {
    let mut crc = !0u32;
    for byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn section(bytes: &[u8], index: usize) -> Range<usize> {
    let entry = 32 + 24 * index;
    let start = u64::from_le_bytes(bytes[entry + 8..entry + 16].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(bytes[entry + 16..entry + 24].try_into().unwrap()) as usize;
    start..start + len
}

fn edit_directory(edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut bytes = MIXED.to_vec();
    edit(&mut bytes[32..32 + 5 * 24]);
    let crc = checksum(bytes[..28].iter().chain(&bytes[32..32 + 5 * 24]).copied());
    bytes[28..32].copy_from_slice(&crc.to_le_bytes());
    bytes
}

fn edit_section(index: usize, edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut bytes = MIXED.to_vec();
    let range = section(&bytes, index);
    let end = range.end;
    edit(&mut bytes[range.clone()]);
    let crc = checksum(bytes[range].iter().copied());
    bytes[end..end + 4].copy_from_slice(&crc.to_le_bytes());
    bytes
}

fn record(bytes: &mut [u8], index: usize) -> &mut [u8] {
    let mut start = 4;
    for _ in 0..index {
        let name_len = u16::from_le_bytes(bytes[start + 4..start + 6].try_into().unwrap()) as usize;
        start += 40 + name_len + usize::from(bytes[start + 6]) * 8;
    }
    &mut bytes[start..]
}

fn reject(bytes: &[u8]) -> Error {
    RifReader::from_bytes(bytes, Limits::default()).unwrap_err()
}

#[test]
fn rejects_bad_magic_versions_truncation_and_trailing_data() {
    let mut bytes = MIXED.to_vec();
    bytes[0] ^= 1;
    assert!(matches!(reject(&bytes), Error::Magic));
    assert!(matches!(reject(LEGACY), Error::LegacyVersion));
    assert!(matches!(
        RifReader::from_stream(Cursor::new(&LEGACY[..12]), Limits::default(), None),
        Err(Error::LegacyVersion)
    ));
    for (offset, major, minor) in [(8, 2, 1), (10, 1, 2)] {
        let mut bytes = MIXED[..12].to_vec();
        bytes[offset] = 2;
        assert!(
            matches!(reject(&bytes), Error::UnsupportedVersion { major: a, minor: b }
            if (a, b) == (major, minor))
        );
    }
    for len in 0..MIXED.len() {
        assert!(matches!(reject(&MIXED[..len]), Error::Truncated));
    }
    let mut bytes = MIXED.to_vec();
    bytes.push(0);
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("trailing file bytes")
    ));
    assert!(matches!(
        RifReader::from_stream(Cursor::new(bytes), Limits::default(), None),
        Err(Error::Invalid("trailing file bytes"))
    ));
}

#[test]
fn rejects_bad_section_ranges_flags_and_types() {
    let first = section(MIXED, 0).start as u64;
    for (slot, offset) in [(0, first + 1), (1, first), (0, MIXED.len() as u64)] {
        let bytes = edit_directory(|entries| {
            entries[slot * 24 + 8..slot * 24 + 16].copy_from_slice(&offset.to_le_bytes());
        });
        assert!(matches!(
            reject(&bytes),
            Error::Invalid("section alignment, overlap, or bounds")
        ));
    }
    let bytes = edit_directory(|entries| entries[16..24].copy_from_slice(&u64::MAX.to_le_bytes()));
    assert!(matches!(reject(&bytes), Error::Overflow));
    let bytes = edit_directory(|entries| entries[76] = 1);
    assert!(matches!(
        reject(&bytes),
        Error::UnsupportedSection(BACKEND_PACKING)
    ));
    let bytes = edit_directory(|entries| entries[0] = 2);
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("section ID or flags")
    ));
    let mut bytes = MIXED.to_vec();
    bytes[32 + 5 * 24] = 1;
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("nonzero alignment padding")
    ));
}

#[test]
fn rejects_corruption_in_core_and_opaque_sections() {
    let mut bad_header = MIXED.to_vec();
    bad_header[28] ^= 1;
    assert!(matches!(reject(&bad_header), Error::DirectoryChecksum));
    for (index, id) in [1, 2, 3, BACKEND_PACKING, PRIVATE].into_iter().enumerate() {
        let mut bytes = MIXED.to_vec();
        let range = section(&bytes, index);
        bytes[range.start] ^= 1;
        assert!(matches!(reject(&bytes), Error::SectionChecksum(actual) if actual == id));
    }
    let bytes = edit_section(2, |weights| weights[16] = 1);
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("nonzero alignment padding")
    ));
}

#[test]
fn rejects_bad_tensor_identifiers_sizes_and_encodings() {
    let bytes = edit_section(1, |table| record(table, 2)[0] = 1);
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("duplicate tensor ID")
    ));
    let bytes = edit_section(1, |table| {
        // Make the BF16 tensor name match the four-byte FP16 name.
        record(table, 3)[48..52].copy_from_slice(b"fp16");
    });
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("duplicate tensor name")
    ));
    for (field, value) in [(24, 1), (32, 15), (40, 3)] {
        let bytes = edit_section(1, |table| record(table, 1)[field] = value);
        assert!(matches!(
            reject(&bytes),
            Error::Invalid("tensor size, alignment, overlap, or bounds")
        ));
    }
    let bytes = edit_section(1, |table| {
        record(table, 5)[56..64].copy_from_slice(&u64::MAX.to_le_bytes());
    });
    assert!(matches!(reject(&bytes), Error::Overflow));
    for (offset, field) in [(8, "dtype"), (10, "encoding"), (12, "layout")] {
        let bytes = edit_section(1, |table| record(table, 2)[offset] = 127);
        assert!(
            matches!(reject(&bytes), Error::UnsupportedTensor { field: actual, code: 127 }
            if actual == field)
        );
    }
}

#[test]
fn rejects_missing_self_chained_and_incompatible_shared_references() {
    let missing = edit_section(1, |table| record(table, 0)[16] = 255);
    assert!(matches!(
        reject(&missing),
        Error::Invalid("missing shared tensor target")
    ));
    for target in [6, 7, 2] {
        let bytes = edit_section(1, |table| record(table, 0)[16] = target);
        assert!(matches!(
            reject(&bytes),
            Error::Invalid("invalid shared tensor target")
        ));
    }
    let bytes = edit_section(1, |table| record(table, 0)[24] = 64);
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("tensor storage kind or reference fields")
    ));
}

#[test]
fn rejects_duplicate_metadata_keys_and_invalid_architecture() {
    let bytes = edit_section(0, |model| {
        let json = br#"{"architecture":"org.rif.fixture","configuration_version":1,"configuration":{"nested":[{"x":1,"\u0078":2}]},"provenance":{}}"#;
        model.fill(b' ');
        model[..json.len()].copy_from_slice(json);
    });
    assert!(
        matches!(reject(&bytes), Error::Metadata(error) if error.to_string().contains("duplicate"))
    );
    let bytes = edit_section(0, |model| {
        let start = model.windows(3).position(|part| part == b"org").unwrap();
        model[start] = b'O';
    });
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("architecture identifier")
    ));
}

#[test]
fn enforces_limits_before_size_driven_allocation() {
    let denied = [
        Limits {
            max_file_bytes: 128,
            ..Limits::default()
        },
        Limits {
            max_sections: 4,
            ..Limits::default()
        },
        Limits {
            max_metadata_bytes: 8,
            ..Limits::default()
        },
        Limits {
            max_tensor_directory_bytes: 8,
            ..Limits::default()
        },
        Limits {
            max_tensors: 6,
            ..Limits::default()
        },
        Limits {
            max_name_bytes: 2,
            ..Limits::default()
        },
    ];
    for limits in denied {
        assert!(matches!(
            RifReader::from_bytes(MIXED, limits),
            Err(Error::Limit(_))
        ));
    }
    let mut bytes = MIXED.to_vec();
    bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(reject(&bytes), Error::Limit(_)));
    let bytes = edit_section(1, |table| {
        table[..4].copy_from_slice(&u32::MAX.to_le_bytes())
    });
    assert!(matches!(reject(&bytes), Error::Limit("tensor count")));
    let bytes = edit_section(1, |table| {
        record(table, 0)[4..6].copy_from_slice(&u16::MAX.to_le_bytes())
    });
    assert!(matches!(reject(&bytes), Error::Limit("tensor name")));
}

#[test]
fn writer_checks_stream_length_and_writes_empty_artifacts() {
    for (source, short) in [(&[0u8][..], true), (&[0, 0, 0][..], false)] {
        let mut input = source;
        let error = write(
            &mut io::sink(),
            &metadata(),
            &mut [data(1, "size", DType::F16, &[], &mut input)],
            &mut [],
            Limits::default(),
        )
        .unwrap_err();
        if short {
            assert!(matches!(error, Error::Truncated));
        } else {
            assert!(matches!(error, Error::Invalid("tensor source is too long")));
        }
    }
    let mut bytes = Vec::new();
    write(&mut bytes, &metadata(), &mut [], &mut [], Limits::default()).unwrap();
    let reader = RifReader::from_bytes(&bytes, Limits::default()).unwrap();
    assert!(reader.index().tensors().is_empty());
    assert_eq!(reader.index().sections()[2].len, 0);
}
