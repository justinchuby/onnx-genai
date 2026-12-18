//! Safe directory-durability boundary for model-cache transactions.
//!
//! The Windows handle query is isolated behind an owned `File` and bounded
//! output buffer. This module does not publish or mutate cache entries.
use anyhow::Context;
#[cfg(any(windows, test))]
use anyhow::ensure;
use std::path::Path;

fn open_directory_for_sync(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    #[cfg(not(windows))]
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // CreateFile requires BACKUP_SEMANTICS for directory handles;
        // FlushFileBuffers (File::sync_all) requires GENERIC_WRITE.
        // https://learn.microsoft.com/windows/win32/fileio/obtaining-a-handle-to-a-directory
        // https://learn.microsoft.com/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        options.write(true).custom_flags(FILE_FLAG_BACKUP_SEMANTICS);
    }
    options.open(path)
}

// MS-FSA section 2.1.5.7, product behavior note 80: only NTFS persists
// directory metadata; other Windows filesystems acknowledge without action.
// https://learn.microsoft.com/openspecs/windows_protocols/ms-fsa/4e3695bd-7574-4f24-a223-b4679c065b63
#[cfg(any(windows, test))]
fn require_durable_windows_filesystem(path: &Path, filesystem: &str) -> anyhow::Result<()> {
    ensure!(
        filesystem.eq_ignore_ascii_case("NTFS"),
        "model cache directory '{}' is on filesystem {filesystem:?}; durable cache transactions on Windows require NTFS because other Windows filesystems acknowledge directory flushes without persisting metadata; configure the model cache on an NTFS volume",
        path.display()
    );
    Ok(())
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn validate_windows_directory_sync(path: &Path, directory: &std::fs::File) -> anyhow::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::GetVolumeInformationByHandleW;

    let mut filesystem = [0u16; 16];
    // SAFETY: `directory` owns a live Windows handle, every optional output is null, and
    // `filesystem` is writable for the length passed to Windows.
    let result = unsafe {
        GetVolumeInformationByHandleW(
            directory.as_raw_handle(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            filesystem.as_mut_ptr(),
            filesystem.len() as u32,
        )
    };
    if result == 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| {
            format!(
                "identify the filesystem containing model cache directory '{}'; ensure the cache path is on a mounted local NTFS volume",
                path.display()
            )
        });
    }
    let end = filesystem
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(filesystem.len());
    let filesystem = String::from_utf16(&filesystem[..end])
        .context("decode the model cache filesystem name reported by Windows")?;
    require_durable_windows_filesystem(path, &filesystem)
}

/// Open a directory whose metadata flush is supported on this platform.
///
/// Windows requires an NTFS volume and a writable directory handle. The
/// caller authorizes the path and orders the transaction, including calling
/// [`std::fs::File::sync_all`] at commit.
pub fn open_directory_for_durability(path: &Path) -> anyhow::Result<std::fs::File> {
    let directory = open_directory_for_sync(path).with_context(|| {
        format!(
            "open cache directory '{}' for transaction durability; ensure the cache directory permits metadata updates",
            path.display()
        )
    })?;
    #[cfg(windows)]
    validate_windows_directory_sync(path, &directory)?;
    Ok(directory)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directory_sync_opens_and_flushes_a_cache_directory() {
        let root = tempfile::tempdir().unwrap();
        #[cfg(not(windows))]
        let directory = open_directory_for_durability(root.path()).unwrap();
        #[cfg(windows)]
        let directory = open_directory_for_sync(root.path()).unwrap();
        directory.sync_all().unwrap();
    }

    #[test]
    fn windows_directory_sync_rejects_filesystems_without_durable_flush() {
        let path = Path::new("D:\\models");
        require_durable_windows_filesystem(path, "ntfs").unwrap();
        let error = require_durable_windows_filesystem(path, "ReFS")
            .unwrap_err()
            .to_string();
        assert!(error.contains("ReFS"), "{error}");
        assert!(error.contains("NTFS volume"), "{error}");
    }
}
