//! The only ASR training inputs are pinned original TinyASR masters.
//! Local audit digests are part of the reviewed source. No network or arbitrary path input.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Component, Path},
};

const INVENTORY: &str = "445af51f222b1c6097fc146219931234f8771c45caff74075b68e9b7f2302861";
const SHAPES: &str = "c6e1aed293fb9c5c9c4e0e2632803e5a5e84feb99b09aae62e71e6c1642a22d2";
const REVISION: &str = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239";
type Checked<T> = Result<T, &'static str>;

/// Finite values in original row-major order.
pub struct Tensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}
impl Tensor {
    /// Original SafeTensors dimensions, including scalar shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Borrow the unmodified FP32 payload.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}
/// A speech checkpoint can only be constructed by the pinned admission path.
pub struct Master {
    tensors: BTreeMap<String, Tensor>,
}
impl Master {
    /// Lookup preserves the original checkpoint names.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }
    /// Number of tensors and stored scalars.
    pub fn counts(&self) -> (usize, usize) {
        (
            self.tensors.len(),
            self.tensors.values().map(|t| t.values.len()).sum(),
        )
    }
}

fn read_verified(path: &str, limit: u64, digest: &str) -> Checked<Vec<u8>> {
    let mut full = Path::new(env!("CARGO_MANIFEST_DIR")).to_owned();
    for component in Path::new("resources")
        .components()
        .chain(Path::new(path).components())
    {
        let Component::Normal(name) = component else {
            return Err("invalid resource path");
        };
        full.push(name);
        let info = fs::symlink_metadata(&full).map_err(|_| "missing resource")?;
        if info.is_symlink() {
            return Err("resource link");
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if info.file_attributes() & 0x400 != 0 {
                return Err("resource reparse point");
            }
        }
    }
    let file = fs::File::open(full).map_err(|_| "open resource")?;
    let info = file.metadata().map_err(|_| "resource metadata")?;
    if !info.is_file() || info.len() > limit {
        return Err("resource limit");
    }
    let mut bytes = Vec::with_capacity(info.len() as usize);
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "resource read")?;
    if bytes.len() as u64 > limit || format!("{:x}", Sha256::digest(&bytes)) != digest {
        return Err("resource integrity");
    }
    Ok(bytes)
}
fn parse(bytes: &[u8]) -> Checked<Value> {
    serde_json::from_slice(bytes).map_err(|_| "resource schema")
}

/// Check policy before accessing the filesystem. Dutch remains blocked.
pub fn load(pack: &str) -> Checked<Master> {
    if !matches!(pack, "fa" | "en-fa") {
        return Err("original FP32 pack required");
    }
    let dir = format!("TinyASR/checkpoints/float32/{pack}/");
    let file = format!("{dir}model.safetensors");
    let index = parse(&read_verified("inventory.json", 1 << 20, INVENTORY)?)?;
    let shapes = parse(&read_verified("checkpoints.json", 4 << 20, SHAPES)?)?;
    let expected = &shapes["verified"][pack];
    let entries = index.as_object().ok_or("inventory")?;
    let resource = |path: &str| -> Checked<Vec<u8>> {
        let item = entries.get(path).ok_or("unlisted resource")?;
        let limit = item["bytes"]
            .as_u64()
            .filter(|n| *n <= 300_000_000)
            .ok_or("size limit")?;
        let data = read_verified(path, limit, item["sha256"].as_str().ok_or("missing hash")?)?;
        if data.len() as u64 != limit {
            return Err("length mismatch");
        }
        Ok(data)
    };
    let revision = parse(&resource("TinyASR/revision.json")?)?;
    let license = resource("TinyASR/LICENSE")?;
    if revision["sha"] != REVISION
        || revision["id"] != "TelegramMessenger/TinyASR"
        || license.is_empty()
        || index[&file]["license"] != "Apache-2.0"
    {
        return Err("invalid source");
    }
    let manifest = parse(&resource("TinyASR/checkpoints/manifest.json")?)?;
    let policy = parse(include_bytes!("../weights.json"))?;
    let relative = file.strip_prefix("TinyASR/").ok_or("path")?;
    let record = |v: &Value| -> Checked<Value> {
        v.as_array()
            .and_then(|a| a.iter().find(|r| r["checkpoint"] == relative))
            .cloned()
            .ok_or("missing provenance")
    };
    let upstream = record(&manifest)?;
    let rule = record(&policy)?;
    if rule["training_allowed_by_precision_policy"] != true || expected["file"] != file {
        return Err("policy");
    }
    for row in [rule, upstream] {
        if row["weight_origin"] != "original"
            || row["layout"] != "training"
            || row["architecture"] != expected["family"]
            || row["sha256"] != index[&file]["sha256"]
            || row["bytes"] != index[&file]["bytes"]
        {
            return Err("master mismatch");
        }
    }
    let config = parse(&resource(&format!("{dir}config.json"))?)?;
    let tokens = parse(&resource(&format!("{dir}tokens.json"))?)?;
    if config["architecture"] != expected["family"]
        || tokens.as_array().map(Vec::len)
            != expected["vocabulary_size"].as_u64().map(|x| x as usize)
    {
        return Err("pack mismatch");
    }
    let languages = expected["languages"].as_array().ok_or("languages")?;
    for (i, lang) in languages.iter().enumerate() {
        if config["text_config"][format!("lang.{i}")] != *lang {
            return Err("language order");
        }
        let code = lang.as_str().ok_or("language")?;
        for ext in ["model", "vocab"] {
            resource(&format!("{dir}tokenizer/{code}/tokenizer.{ext}"))?;
        }
    }
    resource(&format!("{dir}tokenizer/own.json"))?;
    decode(&resource(&file)?, expected)
}

fn decode(data: &[u8], expected: &Value) -> Checked<Master> {
    let length = u64::from_le_bytes(
        data.get(..8)
            .ok_or("header")?
            .try_into()
            .map_err(|_| "header")?,
    );
    if length > 4 << 20 {
        return Err("header limit");
    }
    let end = 8 + length as usize;
    let mut header = parse(data.get(8..end).ok_or("short header")?)?;
    let fields = header.as_object_mut().ok_or("fields")?;
    let meta = fields.remove("__metadata__").ok_or("missing origin")?;
    if meta["weight_origin"] != "original"
        || meta["precision"] != "float32"
        || Some(&*fields) != expected["tensors"].as_object()
    {
        return Err("untrusted header");
    }
    let mut tensors = BTreeMap::new();
    let mut spans = Vec::new();
    for (name, field) in fields {
        if field["dtype"] != "F32" {
            return Err("dtype");
        }
        let shape: Vec<usize> =
            serde_json::from_value(field["shape"].clone()).map_err(|_| "shape")?;
        let [lo, hi]: [usize; 2] =
            serde_json::from_value(field["data_offsets"].clone()).map_err(|_| "offsets")?;
        let n = shape
            .iter()
            .try_fold(4usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or("shape overflow")?;
        if hi.checked_sub(lo) != Some(n) {
            return Err("tensor length");
        }
        spans.push((lo, hi));
        let raw = data[end..].get(lo..hi).ok_or("tensor bounds")?;
        let mut values = Vec::with_capacity(n / 4);
        for &b in raw.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(b);
            if !v.is_finite() {
                return Err("nonfinite weight");
            }
            values.push(v);
        }
        tensors.insert(name.clone(), Tensor { shape, values });
    }
    spans.sort_unstable();
    let mut cursor = 0;
    for (lo, hi) in spans {
        if cursor != lo {
            return Err("noncontiguous layout");
        }
        cursor = hi;
    }
    if cursor != data.len() - end {
        return Err("trailing bytes");
    }
    Ok(Master { tensors })
}
