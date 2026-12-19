use super::{invalid, ConvertError, Options, Result};
use crate::metadata::parse_json;
use cap_std::fs::{Dir, OpenOptions};
use engine_weights::{LoadLimits, SnapshotSafetensors, TensorInfo, TensorReader};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

const MANIFEST: &str = "model.safetensors.index.json";
const MAX_SHARDS: usize = 1024;
const MAX_MANIFEST: usize = 32 << 20;
const READ_BUFFER_BUDGET: usize = 8 << 20;

#[derive(Deserialize)]
struct Manifest {
    weight_map: BTreeMap<String, String>,
    #[serde(default)]
    metadata: ManifestMetadata,
}

#[derive(Default, Deserialize)]
struct ManifestMetadata {
    total_size: Option<u64>,
}

pub(super) struct Shard {
    pub path: String,
    pub snapshot: SnapshotSafetensors,
}

pub(super) struct Weights {
    pub shards: Vec<Shard>,
    pub tensors: BTreeMap<String, usize>,
    pub file_bytes: u64,
    pub payload_bytes: u64,
    pub manifest_bytes: u64,
}

impl Weights {
    pub fn load(dir: &Dir, options: &Options) -> Result<Self> {
        let raw = read_optional(dir, MANIFEST, MAX_MANIFEST)?;
        let manifest: Option<Manifest> = raw
            .as_deref()
            .map(|bytes| {
                serde_json::from_value(json(bytes, MANIFEST)?).map_err(|source| {
                    ConvertError::Json {
                        path: MANIFEST.into(),
                        source,
                    }
                })
            })
            .transpose()?;
        let paths = match &manifest {
            Some(manifest) => manifest_paths(manifest, options.limits.max_tensors)?,
            None => discover_shards(dir)?,
        };
        let read_buffer_bytes = (READ_BUFFER_BUDGET / paths.len()).min(1 << 20);
        let mut weights = Self {
            shards: Vec::new(),
            tensors: BTreeMap::new(),
            file_bytes: 0,
            payload_bytes: 0,
            manifest_bytes: raw.as_ref().map_or(0, |bytes| bytes.len() as u64),
        };
        for path in paths {
            let input = open_regular(dir, &path).map_err(|source| ConvertError::Input {
                path: path.clone(),
                source,
            })?;
            let limits = LoadLimits {
                max_file_bytes: options.limits.max_file_bytes - weights.file_bytes,
                ..LoadLimits::default()
            };
            let snapshot = SnapshotSafetensors::from_file(
                input,
                limits,
                options.snapshot_dir.as_deref(),
                read_buffer_bytes,
            )
            .map_err(|source| ConvertError::Shard {
                path: path.clone(),
                source,
            })?;
            weights.file_bytes += snapshot.file_len();
            weights.payload_bytes += snapshot.index().data_len() as u64;
            for name in snapshot.index().tensors().keys() {
                if let Some(previous) = weights.tensors.insert(name.clone(), weights.shards.len()) {
                    return Err(invalid(format!(
                        "duplicate tensor {name:?} in {:?} and {path:?}",
                        weights.shards[previous].path
                    )));
                }
                if weights.tensors.len() > options.limits.max_tensors as usize {
                    return Err(invalid("checkpoint exceeds the tensor count limit"));
                }
            }
            weights.shards.push(Shard { path, snapshot });
        }
        if let Some(manifest) = manifest {
            weights.check_manifest(manifest)?;
        }
        Ok(weights)
    }

    fn check_manifest(&self, manifest: Manifest) -> Result<()> {
        for (tensor, declared) in &manifest.weight_map {
            match self.tensors.get(tensor).map(|&id| &self.shards[id].path) {
                Some(actual) if actual == declared => {}
                Some(actual) => return Err(invalid(format!(
                    "manifest tensor {tensor:?} is declared in {declared:?} but stored in {actual:?}"
                ))),
                None => return Err(invalid(format!("manifest tensor {tensor:?} is missing"))),
            }
        }
        if let Some(extra) = self
            .tensors
            .keys()
            .find(|name| !manifest.weight_map.contains_key(*name))
        {
            return Err(invalid(format!(
                "tensor {extra:?} is absent from the manifest"
            )));
        }
        if let Some(declared) = manifest.metadata.total_size {
            if declared != self.payload_bytes {
                return Err(invalid(format!(
                    "manifest total_size {declared} differs from {} payload bytes",
                    self.payload_bytes
                )));
            }
        }
        Ok(())
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.shards[*self.tensors.get(name)?]
            .snapshot
            .index()
            .tensors()
            .get(name)
    }

    pub fn reader(&self, name: &str) -> Result<TensorReader<'_>> {
        self.tensors
            .get(name)
            .and_then(|&shard| self.shards[shard].snapshot.tensor_reader(name))
            .ok_or_else(|| invalid(format!("missing tensor {name:?}")))
    }
}

fn manifest_paths(manifest: &Manifest, max_tensors: u32) -> Result<BTreeSet<String>> {
    if manifest.weight_map.is_empty() || manifest.weight_map.len() > max_tensors as usize {
        return Err(invalid(
            "manifest tensor count is outside the configured limit",
        ));
    }
    let mut paths = BTreeSet::new();
    for (name, path) in &manifest.weight_map {
        if name.is_empty() || name.len() > 4096 || name.contains('\0') {
            return Err(invalid("invalid manifest tensor name"));
        }
        if !path.ends_with(".safetensors") || !safe_relative(path) {
            return Err(invalid(format!("invalid manifest shard path {path:?}")));
        }
        paths.insert(path.clone());
        if paths.len() > MAX_SHARDS {
            return Err(invalid("checkpoint exceeds the shard count limit"));
        }
    }
    Ok(paths)
}

fn safe_relative(path: &str) -> bool {
    path.len() <= 4096
        && path.split('/').all(|part| {
            !part.is_empty()
                && !part.ends_with('.')
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        })
}

fn discover_shards(dir: &Dir) -> Result<BTreeSet<String>> {
    let mut paths = BTreeSet::new();
    for entry in dir.entries()? {
        let name = entry?.file_name();
        if Path::new(&name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        {
            let name = name
                .into_string()
                .map_err(|_| invalid("non-UTF-8 shard name"))?;
            if !safe_relative(&name) {
                return Err(invalid(format!("invalid shard path {name:?}")));
            }
            paths.insert(name);
            if paths.len() > MAX_SHARDS {
                return Err(invalid("checkpoint exceeds the shard count limit"));
            }
        }
    }
    if paths.is_empty() {
        return Err(invalid("checkpoint contains no safetensors files"));
    }
    if paths.len() > 1
        || paths
            .iter()
            .any(|name| name.starts_with("model-") && name.contains("-of-"))
    {
        // Standard unindexed shard sets must be complete, numbered from one.
        for (index, path) in paths.iter().enumerate() {
            let expected = format!("model-{:05}-of-{:05}.safetensors", index + 1, paths.len());
            if path != &expected {
                return Err(invalid(
                    "ambiguous or incomplete safetensors shard set without an index",
                ));
            }
        }
    }
    Ok(paths)
}

fn open_regular(dir: &Dir, path: &str) -> io::Result<File> {
    if !dir.metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular file",
        ));
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use cap_std::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = dir.open_with(path, &options)?.into_std();
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a regular file",
        ));
    }
    Ok(file)
}

pub(super) fn read_optional(dir: &Dir, path: &str, max_bytes: usize) -> Result<Option<Vec<u8>>> {
    let file = match open_regular(dir, path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(ConvertError::Input {
                path: path.into(),
                source,
            })
        }
    };
    let mut bytes = Vec::new();
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|source| ConvertError::Input {
            path: path.into(),
            source,
        })?;
    if bytes.len() > max_bytes {
        return Err(invalid(format!("{path:?} exceeds its byte limit")));
    }
    Ok(Some(bytes))
}

pub(super) fn json(bytes: &[u8], path: &str) -> Result<Value> {
    parse_json(bytes).map_err(|source| ConvertError::Json {
        path: path.into(),
        source,
    })
}
