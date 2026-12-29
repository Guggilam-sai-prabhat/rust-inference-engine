//! Native import of local checkpoints into the RIF architecture profiles.

mod architecture;
mod assets;
mod gguf;
mod readback;
mod source;

use self::architecture::{Profile, EMBEDDING, LM_HEAD};
use self::assets::Assets;
use self::source::{json, read_optional, Weights};
use crate::{
    write, Conversion, DType, Limits, ModelMetadata, Provenance, RifReader, SectionInput,
    TensorEncoding, TensorInfo, TensorInput, TensorSource,
};
use cap_std::ambient_authority;
use cap_std::fs::Dir;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub limits: Limits,
    pub snapshot_dir: Option<PathBuf>,
    pub source: Option<String>,
    pub source_revision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub architecture: String,
    pub configuration_version: u32,
    pub shard_count: usize,
    pub source_tensors: usize,
    pub source_weight_file_bytes: u64,
    /// GGUF file bytes, or config, shards, manifest and imported assets for Safetensors.
    pub source_bytes: u64,
    pub source_payload_bytes: u64,
    pub rif_tensors: usize,
    pub rif_bytes: u64,
    pub elapsed: Duration,
    pub gguf_io: Option<GgufIo>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadStats {
    /// Bytes returned by snapshot reads, including read-ahead and gathered rows.
    pub bytes: u64,
    pub seeks: u64,
    pub seek_time: Duration,
    /// Packed-row gathering, including source reads and copying into the caller's buffer.
    pub row_time: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufIo {
    pub planning: ReadStats,
    pub writing: ReadStats,
    pub verifying: ReadStats,
    pub capture_time: Duration,
    pub planning_time: Duration,
    pub publication: Option<PublicationTimes>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublicationTimes {
    pub writing: Duration,
    pub syncing: Duration,
    pub verifying: Duration,
    pub publishing: Duration,
}

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("unsupported checkpoint architecture: {0}")]
    UnsupportedArchitecture(String),
    #[error("unsupported safetensors architecture feature: {0}")]
    UnsupportedHfFeature(String),
    #[error("unsupported GGUF feature: {0}")]
    UnsupportedGguf(String),
    #[error("unsupported safetensors dtype {dtype} for {tensor:?}; expected F32, F16, or BF16")]
    UnsupportedDType { tensor: String, dtype: DType },
    #[error("invalid checkpoint or converted artifact: {0}")]
    Invalid(String),
    #[error("input {path:?}: {source}")]
    Input { path: String, source: io::Error },
    #[error("JSON {path:?}: {source}")]
    Json {
        path: String,
        source: serde_json::Error,
    },
    #[error("safetensors shard {path:?}: {source}")]
    Shard {
        path: String,
        source: engine_weights::Error,
    },
    #[error("output already exists: {0:?}")]
    OutputExists(PathBuf),
    #[error(transparent)]
    Rif(#[from] crate::Error),
    #[error(transparent)]
    Io(#[from] io::Error),
}

type Result<T> = std::result::Result<T, ConvertError>;

fn invalid(message: impl Into<String>) -> ConvertError {
    ConvertError::Invalid(message.into())
}

/// Import, validate and atomically publish a new artifact. An existing output
/// or checkpoint input at that path is preserved.
pub fn convert(model: &Path, output: &Path, options: &Options) -> Result<Report> {
    let started = Instant::now();
    match output.symlink_metadata() {
        Ok(_) => return Err(ConvertError::OutputExists(output.into())),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let checkpoint = Checkpoint::load(model, options)?;
    let mut staging = tempfile::Builder::new();
    staging.prefix(".rif-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staging.permissions(std::fs::Permissions::from_mode(0o700));
    }
    let staging = staging.tempdir_in(parent)?;
    let mut output_file = tempfile::NamedTempFile::new_in(staging.path())?;
    let phase = Instant::now();
    {
        let mut buffered = BufWriter::with_capacity(1 << 20, output_file.as_file_mut());
        checkpoint.write(&mut buffered, options.limits)?;
        buffered.flush()?;
    }
    let write_time = phase.elapsed();
    let writing = checkpoint.take_gguf_io();
    let phase = Instant::now();
    output_file.as_file().sync_all()?;
    let sync_time = phase.elapsed();
    let phase = Instant::now();
    let file = output_file.as_file_mut();
    let bytes = file.metadata()?.len();
    file.rewind()?;
    // The same private file handle goes from writing to validation to publication.
    // The destination directory is trusted and the staging path stays private.
    checkpoint.validate_output(
        std::io::BufReader::with_capacity(1 << 20, file),
        bytes,
        options.limits,
    )?;
    let verify_time = phase.elapsed();
    let phase = Instant::now();
    output_file.persist_noclobber(output).map_err(|error| {
        if error.error.kind() == io::ErrorKind::AlreadyExists {
            ConvertError::OutputExists(output.into())
        } else {
            error.error.into()
        }
    })?;
    let publish_time = phase.elapsed();
    let mut report = checkpoint.report(bytes, started.elapsed(), writing);
    if let Some(io) = &mut report.gguf_io {
        io.publication = Some(PublicationTimes {
            writing: write_time,
            syncing: sync_time,
            verifying: verify_time,
            publishing: publish_time,
        });
    }
    Ok(report)
}

/// Reopen an existing RIF and compare its logical tensors and imported
/// auxiliary sections against this checkpoint's private snapshots.
pub fn verify(model: &Path, artifact: &Path, options: &Options) -> Result<Report> {
    let started = Instant::now();
    let checkpoint = Checkpoint::load(model, options)?;
    let mut rif =
        RifReader::open_with_limits(artifact, options.limits, options.snapshot_dir.as_deref())?
            .into_buffered();
    checkpoint.verify(&mut rif)?;
    Ok(checkpoint.report(rif.index().file_len(), started.elapsed(), None))
}

struct Plan {
    id: u32,
    name: String,
    source: String,
    shape: Vec<u64>,
    dtype: DType,
    shared_with: Option<u32>,
    encoding: TensorEncoding,
    transform: gguf::Transform,
}

struct Checkpoint {
    metadata: ModelMetadata,
    config_bytes: u64,
    source: Source,
    assets: Assets,
    plan: Vec<Plan>,
}

enum Source {
    Safetensors(Weights),
    Gguf(gguf::Weights),
}

impl Source {
    fn reader<'a>(&'a self, plan: &Plan, verify: bool) -> Result<impl Read + 'a> {
        Ok(match self {
            Self::Safetensors(weights) => Payload::Safetensors(weights.reader(&plan.source)?),
            Self::Gguf(weights) => Payload::Gguf(weights.reader(plan, verify)?),
        })
    }
}

enum Payload<'a> {
    Safetensors(engine_weights::TensorReader<'a>),
    Gguf(gguf::Payload<'a>),
}

impl Read for Payload<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Safetensors(reader) => reader.read(out),
            Self::Gguf(reader) => reader.read(out),
        }
    }
}

impl Checkpoint {
    fn load(model: &Path, options: &Options) -> Result<Self> {
        if !model.metadata()?.is_dir() {
            return gguf::load(model, options);
        }
        let directory = Dir::open_ambient_dir(model, ambient_authority())?;
        let config = read_optional(&directory, "config.json", 1 << 20)?
            .ok_or_else(|| invalid("checkpoint requires config.json"))?;
        let profile =
            Profile::from_config(json(&config, "config.json")?, options.limits.max_tensors)?;
        let weights = Weights::load(&directory, options)?;
        let plan = plan(&profile, &weights)?;
        let assets = Assets::load(&directory)?;
        let metadata = provenance(profile, &weights, &plan, options);
        Ok(Self {
            metadata,
            config_bytes: config.len() as u64,
            source: Source::Safetensors(weights),
            assets,
            plan,
        })
    }

    fn write(&self, output: &mut impl Write, limits: Limits) -> Result<()> {
        let mut sources = self
            .plan
            .iter()
            .map(|tensor| {
                tensor
                    .shared_with
                    .is_none()
                    .then(|| self.source.reader(tensor, false))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut tensors = self
            .plan
            .iter()
            .zip(&mut sources)
            .map(|(tensor, source)| {
                let source = match (tensor.shared_with, source) {
                    (Some(target), _) => TensorSource::Shared(target),
                    (None, Some(reader)) => TensorSource::Data(reader),
                    (None, None) => unreachable!("owned tensor has source"),
                };
                TensorInput {
                    id: tensor.id,
                    name: &tensor.name,
                    dtype: tensor.dtype,
                    shape: &tensor.shape,
                    encoding: tensor.encoding,
                    source,
                }
            })
            .collect::<Vec<_>>();
        let mut assets = self
            .assets
            .sections
            .iter()
            .map(|(&id, data)| (id, data.as_slice()))
            .collect::<Vec<_>>();
        let mut sections = assets
            .iter_mut()
            .map(|(id, bytes)| SectionInput {
                id: *id,
                len: bytes.len() as u64,
                source: bytes,
            })
            .collect::<Vec<_>>();
        write(output, &self.metadata, &mut tensors, &mut sections, limits)?;
        Ok(())
    }

    fn verify<S: Read + Seek>(&self, rif: &mut RifReader<S>) -> Result<()> {
        let index = rif.index();
        if index.tensors().len() != self.plan.len()
            || index.sections().len() != 3 + self.assets.sections.len()
            || index.metadata().architecture != self.metadata.architecture
            || index.metadata().configuration_version != self.metadata.configuration_version
            || index.metadata().configuration != self.metadata.configuration
        {
            return Err(invalid(
                "RIF metadata, tensor count, or section count does not match the checkpoint",
            ));
        }
        if let Source::Gguf(weights) = &self.source {
            weights.verify_stacked_coverage(&self.plan)?;
        }
        let mut scratch = [0u8; 64 * 1024];
        for expected in &self.plan {
            let tensor = rif
                .index()
                .tensor_by_name(&expected.name)
                .ok_or_else(|| invalid(format!("RIF is missing tensor {:?}", expected.name)))?;
            self.check_descriptor(tensor, expected)?;
            let id = tensor.id;
            let mut compare = Compare {
                source: self.source.reader(expected, true)?,
                scratch: &mut scratch,
            };
            rif.copy_tensor(id, &mut compare).map_err(|error| {
                invalid(format!(
                    "cannot verify source tensor {:?} against RIF tensor {:?}: {error}",
                    expected.source, expected.name
                ))
            })?;
        }
        for (&id, bytes) in &self.assets.sections {
            let mut compare = Compare {
                source: bytes.as_slice(),
                scratch: &mut scratch,
            };
            let actual = rif.copy_section(id, &mut compare)?;
            if actual != bytes.len() as u64 {
                return Err(invalid(format!(
                    "RIF auxiliary section {id:#x} length differs from source"
                )));
            }
        }
        Ok(())
    }

    fn check_descriptor(&self, tensor: &TensorInfo, expected: &Plan) -> Result<()> {
        if tensor.name != expected.name
            || tensor.shape != expected.shape
            || tensor.dtype != expected.dtype
            || tensor.storage_encoding()? != expected.encoding
            || tensor.shared_with != expected.shared_with
            || tensor.id != expected.id
            || tensor.payload.end - tensor.payload.start
                != expected
                    .encoding
                    .payload_len(expected.dtype, &expected.shape)?
        {
            return Err(invalid(format!(
                "RIF descriptor does not match source tensor {:?}",
                expected.source
            )));
        }
        Ok(())
    }

    fn take_gguf_io(&self) -> Option<ReadStats> {
        match &self.source {
            Source::Gguf(weights) => Some(weights.take_io()),
            Source::Safetensors(_) => None,
        }
    }

    fn report(&self, rif_bytes: u64, elapsed: Duration, writing: Option<ReadStats>) -> Report {
        let (shard_count, source_tensors, file_bytes, payload_bytes, manifest_bytes) =
            match &self.source {
                Source::Safetensors(weights) => (
                    weights.shards.len(),
                    weights.tensors.len(),
                    weights.file_bytes,
                    weights.payload_bytes,
                    weights.manifest_bytes,
                ),
                Source::Gguf(weights) => (
                    1,
                    weights.tensors.len(),
                    weights.file_bytes,
                    weights.payload_bytes,
                    0,
                ),
            };
        let gguf_io = match &self.source {
            Source::Gguf(weights) => Some(GgufIo {
                planning: weights.planning_io,
                writing: writing.unwrap_or_default(),
                verifying: weights.take_io(),
                capture_time: weights.capture_time,
                planning_time: weights.planning_time,
                publication: None,
            }),
            Source::Safetensors(_) => None,
        };
        Report {
            architecture: self.metadata.architecture.clone(),
            configuration_version: self.metadata.configuration_version,
            shard_count,
            source_tensors,
            source_weight_file_bytes: file_bytes,
            source_bytes: file_bytes
                + manifest_bytes
                + self.config_bytes
                + self.assets.source_bytes,
            source_payload_bytes: payload_bytes,
            rif_tensors: self.plan.len(),
            rif_bytes,
            elapsed,
            gguf_io,
        }
    }
}

struct Compare<'a, R> {
    source: R,
    scratch: &'a mut [u8],
}

impl<R: Read> Write for Compare<'_, R> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        for chunk in bytes.chunks(self.scratch.len()) {
            let expected = &mut self.scratch[..chunk.len()];
            self.source.read_exact(expected)?;
            if expected != chunk {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "payload bytes differ",
                ));
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn plan(profile: &Profile, weights: &Weights) -> Result<Vec<Plan>> {
    for external in weights.tensors.keys() {
        let info = weights
            .info(external)
            .ok_or_else(|| invalid("missing tensor descriptor"))?;
        if !matches!(info.dtype(), DType::F32 | DType::F16 | DType::BF16) {
            return Err(ConvertError::UnsupportedDType {
                tensor: external.clone(),
                dtype: info.dtype(),
            });
        }
        if !profile.specs.contains_key(external) {
            return Err(invalid(format!(
                "unexpected tensor {external:?} for {}",
                profile.id
            )));
        }
    }
    let mut entries = profile.specs.iter().collect::<Vec<_>>();
    entries.sort_by(|a, b| a.1.name.cmp(&b.1.name));
    let embedding = entries
        .iter()
        .position(|(external, _)| external.as_str() == EMBEDDING)
        .ok_or_else(|| invalid("profile lacks embeddings"))? as u32
        + 1;
    let mut plan = Vec::with_capacity(entries.len());
    for (index, (external, spec)) in entries.into_iter().enumerate() {
        let tied = profile.tied && external == LM_HEAD;
        let source = if tied && !weights.tensors.contains_key(external) {
            EMBEDDING
        } else {
            external
        };
        let info = weights
            .info(source)
            .ok_or_else(|| invalid(format!("required tensor {source:?} is missing")))?;
        if !spec
            .shape
            .iter()
            .copied()
            .eq(info.shape().iter().map(|&dim| dim as u64))
        {
            return Err(invalid(format!(
                "tensor {source:?} has shape {:?}, expected {:?}",
                info.shape(),
                spec.shape
            )));
        }
        if tied
            && weights
                .info(EMBEDDING)
                .is_none_or(|owner| owner.dtype() != info.dtype())
        {
            return Err(invalid(
                "tied output and token embeddings must use the same dtype",
            ));
        }
        plan.push(Plan {
            id: index as u32 + 1,
            name: spec.name.clone(),
            source: source.into(),
            shape: spec.shape.clone(),
            dtype: info.dtype(),
            shared_with: tied.then_some(embedding),
            encoding: TensorEncoding::Raw,
            transform: gguf::Transform::Identity,
        });
    }
    Ok(plan)
}

fn provenance(
    profile: Profile,
    weights: &Weights,
    plan: &[Plan],
    options: &Options,
) -> ModelMetadata {
    let source = options
        .source
        .clone()
        .or_else(|| {
            profile
                .configuration
                .get("hugging_face_config")?
                .get("_name_or_path")?
                .as_str()
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        })
        .or_else(|| Some("hugging-face-checkpoint".into()));
    let shards = weights.shards.iter().map(|shard| json!({
        "path": shard.path, "bytes": shard.snapshot.file_len(), "metadata": shard.snapshot.index().metadata(),
    })).collect::<Vec<_>>();
    let tensors = plan
        .iter()
        .map(|tensor| {
            (
                &tensor.name,
                (&tensor.source, weights.tensors[&tensor.source]),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let parameters = json!({
        "source_format": "hugging-face-safetensors",
        "precision": "preserved",
        "shards": shards,
        "tensors": tensors,
    });
    let Value::Object(parameters) = parameters else {
        unreachable!("literal object")
    };
    ModelMetadata {
        architecture: profile.id.into(),
        configuration_version: 1,
        configuration: profile.configuration,
        provenance: Provenance {
            source,
            source_revision: options.source_revision.clone(),
            source_sha256: None,
            conversion: Some(Conversion {
                tool: "engine convert".into(),
                version: env!("CARGO_PKG_VERSION").into(),
                parameters,
            }),
        },
    }
}
