use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};
pub type Run<T> = Result<T, Box<dyn std::error::Error>>;

pub fn local_path(name: &str) -> Run<std::path::PathBuf> {
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b))
        || name.starts_with('.')
    {
        return Err("output name".into());
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".local");
    let info = fs::symlink_metadata(&dir)?;
    if !info.is_dir() || info.is_symlink() {
        return Err("invalid output root".into());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if info.file_attributes() & 0x400 != 0 {
            return Err("output reparse point".into());
        }
    }
    Ok(dir.join(name))
}

pub fn create_local(name: &str, bytes: &[u8]) -> Run<()> {
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(local_path(name)?)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}
