//! Atomic filesystem output: JSON files and whole output directories appear complete or not at all.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::{Error, Result};

/// Write pretty-printed JSON atomically via a per-thread temp sibling.
pub fn write_atomic_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let writer = format!("{}-{:?}", std::process::id(), std::thread::current().id());
    let tmp = path.with_extension(format!("{}.tmp", writer.replace(['(', ')'], "")));
    fs::write(&tmp, serde_json::to_string_pretty(value)?)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Remove (or refuse to overwrite) `path` and return a fresh sibling temp directory.
pub(crate) fn prepare_output(path: &Path, overwrite: bool) -> Result<PathBuf> {
    if path.exists() {
        if !overwrite {
            return Err(Error::Exists(path.to_owned()));
        }
        fs::remove_dir_all(path)?;
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("out");
    let tmp = path.with_file_name(format!(".{name}.tmp"));
    if tmp.exists() {
        fs::remove_dir_all(&tmp)?;
    }
    fs::create_dir_all(&tmp)?;
    Ok(tmp)
}
