//! Read only bounded, verified files below the local resource root.
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Component, Path},
};
pub(crate) fn read_verified(path: &str, limit: u64, digest: &str) -> Result<Vec<u8>, &'static str> {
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
