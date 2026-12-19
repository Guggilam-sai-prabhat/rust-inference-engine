use engine_format::{
    reference::decode_block, write, BlockEncoding, BlockFieldType, DType, Error, Limits, RifReader,
    SectionInput, TensorEncoding, TensorInput, TensorSource,
};
use std::io::{self, Read};
use std::ops::Range;

const MIXED: &[u8] = include_bytes!("../fixtures/rif/v11-mixed.rif");
const EXAMPLE: &[u8] = include_bytes!("../fixtures/rif/v11-example.rif");
const REORDERED: &[u8] = include_bytes!("../fixtures/rif/v11-reordered.rif");
const DECODED: &[u8] = include_bytes!("../fixtures/rif/v11-decoded.f32le");

#[test]
fn independent_mixed_golden_round_trips_through_native_writer() {
    let reader = RifReader::from_bytes(MIXED, Limits::default()).unwrap();
    let index = reader.index();
    assert_eq!(index.tensors().len(), 12);
    let tied = index.tensor_by_name("tied_q5_k").unwrap();
    assert_eq!(tied.shared_with, Some(9));
    assert_eq!(tied.payload, index.tensor(9).unwrap().payload);
    assert_eq!(
        reader.tensor_bytes(20).unwrap(),
        reader.tensor_bytes(9).unwrap()
    );
    let dense = index.tensor_by_name("dense").unwrap();
    assert_eq!(dense.storage_encoding().unwrap(), TensorEncoding::Raw);
    assert_eq!(dense.dtype, DType::F16);
    assert_eq!(
        reader.tensor_bytes(21).unwrap(),
        [0, 0x3c, 0, 0x80, 0x42, 0x7e]
    );

    let mut payloads: Vec<_> = index
        .tensors()
        .iter()
        .map(|tensor| reader.tensor_bytes(tensor.id).unwrap())
        .collect();
    let mut inputs: Vec<_> = index
        .tensors()
        .iter()
        .zip(&mut payloads)
        .map(|(info, bytes)| {
            let source = match info.shared_with {
                Some(target) => TensorSource::Shared(target),
                None => TensorSource::Data(bytes),
            };
            TensorInput {
                id: info.id,
                name: &info.name,
                dtype: info.dtype,
                shape: &info.shape,
                encoding: info.storage_encoding().unwrap(),
                source,
            }
        })
        .collect();
    let mut artifact = Vec::new();
    write(
        &mut artifact,
        index.metadata(),
        &mut inputs,
        &mut [],
        Limits::default(),
    )
    .unwrap();
    assert_eq!(artifact, MIXED);
}

#[test]
fn all_reference_blocks_match_pinned_decoder_bit_for_bit() {
    let reader = RifReader::from_bytes(MIXED, Limits::default()).unwrap();
    let mut expected = DECODED.chunks_exact(4);
    for (index, block) in BlockEncoding::ALL.into_iter().enumerate() {
        let id = (index + 1) as u32;
        let tensor = reader.index().tensor(id).unwrap();
        let spec = block.spec();
        assert_eq!(tensor.encoding, block.id());
        assert_eq!(tensor.shape, [2, 8 * spec.elements as u64]);
        let mut values = vec![0.0; spec.elements];
        for (block_index, packed) in reader
            .tensor_bytes(id)
            .unwrap()
            .chunks_exact(spec.bytes)
            .enumerate()
        {
            decode_block(block, packed, &mut values).unwrap();
            for (j, value) in values.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    u32::from_le_bytes(expected.next().unwrap().try_into().unwrap()),
                    "{} block {block_index} lane {j}",
                    spec.name,
                );
            }
        }
    }
    assert!(expected.next().is_none() && expected.remainder().is_empty());
}

#[test]
fn specification_example_and_reordered_weights_are_valid() {
    assert_eq!(EXAMPLE.len(), 524);
    assert_eq!(&EXAMPLE[28..32], &0xd69c_fbaau32.to_le_bytes());
    for bytes in [EXAMPLE, REORDERED] {
        let reader = RifReader::from_bytes(bytes, Limits::default()).unwrap();
        assert_eq!(
            reader.tensor_bytes(1).unwrap(),
            reader.tensor_bytes(3).unwrap()
        );
        let mut values = [0.0; 32];
        let packed = &reader.tensor_bytes(3).unwrap()[..18];
        decode_block(BlockEncoding::Q4_0, packed, &mut values).unwrap();
        let mut expected = [0.0; 32];
        expected[0] = -8.0;
        expected[16] = 1.0;
        assert_eq!(values, expected);
        assert!(decode_block(BlockEncoding::Q4_0, &packed[1..], &mut values).is_err());
        assert!(decode_block(BlockEncoding::Q4_0, packed, &mut values[..31]).is_err());
    }
}

fn descriptor_fields(bytes: &[u8], mut edit: impl FnMut(&mut [u8])) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    let table = section(&bytes, 2);
    edit(&mut bytes[table.start + 4..table.end]);
    fix_section_crc(&mut bytes, table);
    bytes
}

fn section(bytes: &[u8], id: u32) -> Range<usize> {
    let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let entry = bytes[32..32 + 24 * count]
        .chunks_exact(24)
        .find(|entry| entry[..4] == id.to_le_bytes())
        .unwrap();
    let start = u64::from_le_bytes(entry[8..16].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(entry[16..24].try_into().unwrap()) as usize;
    start..start + len
}

fn crc(bytes: impl IntoIterator<Item = u8>) -> u32 {
    !bytes.into_iter().fold(u32::MAX, |mut crc, byte| {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 * (crc & 1));
        }
        crc
    })
}

fn fix_section_crc(bytes: &mut [u8], range: Range<usize>) {
    let end = range.end;
    let crc = crc(bytes[range].iter().copied());
    bytes[end..end + 4].copy_from_slice(&crc.to_le_bytes());
}

fn reject(bytes: &[u8]) -> Error {
    RifReader::from_bytes(bytes, Limits::default()).unwrap_err()
}

#[test]
fn rejects_malformed_descriptors_and_versions() {
    let mut changed = EXAMPLE.to_vec();
    changed[10] = 2;
    assert!(matches!(
        reject(&changed),
        Error::UnsupportedVersion { major: 1, minor: 2 }
    ));

    changed[10] = 0;
    let checksum = crc(changed[..28].iter().chain(&changed[32..104]).copied());
    changed[28..32].copy_from_slice(&checksum.to_le_bytes());
    assert!(matches!(reject(&changed), Error::LegacyVersion));

    for (offset, value, name) in [(10, 0x105u16, "encoding"), (12, 1, "layout")] {
        let changed = descriptor_fields(EXAMPLE, |record| {
            record[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        });
        assert!(
            matches!(reject(&changed), Error::UnsupportedTensor { field, code } if field == name && code == value)
        );
    }
    let changed = descriptor_fields(EXAMPLE, |record| record[8] = 2);
    assert!(matches!(
        reject(&changed),
        Error::Invalid("quantized tensors require logical F32 dtype")
    ));
    for width in [16u64, 0] {
        let changed = descriptor_fields(EXAMPLE, |record| {
            record[48..56].copy_from_slice(&width.to_le_bytes())
        });
        assert!(matches!(reject(&changed), Error::Invalid(_)));
    }
    let changed = descriptor_fields(EXAMPLE, |record| record[32] -= 1);
    assert!(matches!(
        reject(&changed),
        Error::Invalid("tensor size, alignment, overlap, or bounds")
    ));
    let changed = descriptor_fields(EXAMPLE, |record| {
        record[40..48].copy_from_slice(&u64::MAX.to_le_bytes())
    });
    assert!(matches!(reject(&changed), Error::Overflow));

    // The alias's new encoding is known and has valid geometry, but differs from its owner.
    let changed = descriptor_fields(EXAMPLE, |record| record[59 + 52 + 10] = 1);
    assert!(matches!(
        reject(&changed),
        Error::Invalid("invalid shared tensor target")
    ));
}

#[test]
fn rejects_corrupt_weights_padding_and_scales() {
    let weights = section(EXAMPLE, 3);
    let mut changed = EXAMPLE.to_vec();
    changed[weights.start + 2] ^= 1;
    assert!(matches!(reject(&changed), Error::SectionChecksum(3)));
    assert!(matches!(
        reject(&EXAMPLE[..weights.end - 1]),
        Error::Truncated
    ));
    let mut changed = EXAMPLE.to_vec();
    changed[weights.start + 36] = 1;
    fix_section_crc(&mut changed, weights);
    assert!(matches!(
        reject(&changed),
        Error::Invalid("nonzero alignment padding")
    ));

    let reader = RifReader::from_bytes(MIXED, Limits::default()).unwrap();
    for (i, block) in BlockEncoding::ALL.into_iter().enumerate() {
        let tensor = reader.index().tensor((i + 1) as u32).unwrap();
        for field in block
            .spec()
            .fields
            .iter()
            .filter(|f| f.field_type == BlockFieldType::F16)
        {
            for nonfinite in [0x7c00u16, 0xfc00, 0x7e42] {
                let mut changed = MIXED.to_vec();
                let start = tensor.payload.start as usize + field.offset;
                changed[start..start + 2].copy_from_slice(&nonfinite.to_le_bytes());
                fix_section_crc(&mut changed, section(MIXED, 3));
                assert!(matches!(
                    reject(&changed),
                    Error::Invalid("nonfinite quantization parameter")
                ));
            }
        }
    }
}

struct ShortReads<R>(R);

impl<R: Read> Read for ShortReads<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let cap = bytes.len().min(11);
        self.0.read(&mut bytes[..cap])
    }
}

fn write_block(shape: &[u64], source: &mut dyn Read, out: &mut Vec<u8>) -> Result<(), Error> {
    let metadata = RifReader::from_bytes(EXAMPLE, Limits::default()).unwrap();
    let tensor = TensorInput {
        id: 1,
        name: "q8",
        dtype: DType::F32,
        shape,
        encoding: TensorEncoding::Block(BlockEncoding::Q8_0),
        source: TensorSource::Data(source),
    };
    write(
        out,
        metadata.index().metadata(),
        &mut [tensor],
        &mut [],
        Limits::default(),
    )
}

#[test]
fn streams_short_reads_and_crosses_transfer_boundaries() {
    let block_count = 4096;
    let shape = [2, block_count * 32 / 2];
    let payload = [0x00, 0x3c]
        .into_iter()
        .chain(0..32)
        .collect::<Vec<_>>()
        .repeat(block_count as usize);
    let mut bytes = Vec::new();
    write_block(&shape, &mut ShortReads(payload.as_slice()), &mut bytes).unwrap();
    let snapshot_dir = tempfile::tempdir().unwrap();
    let limits = Limits {
        max_payload_read_bytes: 0,
        ..Limits::default()
    };
    let mut file = RifReader::from_stream(
        ShortReads(bytes.as_slice()),
        limits,
        Some(snapshot_dir.path()),
    )
    .unwrap();
    assert!(matches!(file.read_tensor(1), Err(Error::Limit(_))));
    let mut copied = Vec::new();
    assert_eq!(
        file.copy_tensor(1, &mut copied).unwrap(),
        payload.len() as u64
    );
    assert_eq!(copied, payload);

    // The source block covering byte 65,536 begins before that byte.
    let weights = section(&bytes, 3);
    let crossing = weights.start + (65536 / 34) * 34;
    bytes[crossing + 1] = 0x7c;
    fix_section_crc(&mut bytes, weights);
    assert!(matches!(
        reject(&bytes),
        Error::Invalid("nonfinite quantization parameter")
    ));
}

#[test]
fn writer_rejects_block_geometry_before_emitting_bytes() {
    for shape in [
        vec![],
        vec![2, 16],
        vec![0, 32],
        vec![u64::MAX, 32],
        vec![u64::MAX / 32, 32],
    ] {
        let mut bytes = Vec::new();
        let error = write_block(&shape, &mut io::empty(), &mut bytes).unwrap_err();
        assert!(matches!(error, Error::Invalid(_) | Error::Overflow));
        assert!(bytes.is_empty());
    }
}

#[test]
fn writer_requires_exact_stream_length_and_finite_scale() {
    for size in [33, 35] {
        let mut stream = ShortReads(&[0; 35][..size]);
        let error = write_block(&[32], &mut stream, &mut Vec::new()).unwrap_err();
        assert!(matches!(
            error,
            Error::Truncated | Error::Invalid("tensor source is too long")
        ));
    }
    let mut block = [0u8; 34];
    block[1] = 0x7c;
    let error = write_block(&[32], &mut block.as_slice(), &mut Vec::new()).unwrap_err();
    assert!(matches!(
        error,
        Error::Invalid("nonfinite quantization parameter")
    ));
}

#[test]
fn empty_artifact_can_use_opaque_sections() {
    let reader = RifReader::from_bytes(EXAMPLE, Limits::default()).unwrap();
    let mut artifact = Vec::new();
    write(
        &mut artifact,
        reader.index().metadata(),
        &mut [],
        &mut [SectionInput {
            id: 0x13,
            len: 4,
            source: &mut b"test".as_slice(),
        }],
        Limits::default(),
    )
    .unwrap();
    let parsed = RifReader::from_bytes(&artifact, Limits::default()).unwrap();
    assert!(parsed.index().tensors().is_empty());
}
