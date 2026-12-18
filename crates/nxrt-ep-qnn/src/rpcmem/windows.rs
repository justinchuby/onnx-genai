//! Discover FastRPC alongside the active Windows MCDM driver, not on PATH.
use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::{Component, Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::Arc;

use libloading::os::windows::{LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32};
use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    CM_GET_DEVICE_INTERFACE_LIST_PRESENT, CM_Get_DevNode_PropertyW,
    CM_Get_Device_Interface_List_SizeW, CM_Get_Device_Interface_ListW,
    CM_Get_Device_Interface_PropertyW, CM_LOCATE_DEVNODE_NORMAL, CM_Locate_DevNodeW, CR_SUCCESS,
};
use windows_sys::Win32::Devices::Properties::{
    DEVPKEY_Device_InstanceId, DEVPKEY_Device_Service, DEVPROP_TYPE_STRING,
};
use windows_sys::Win32::Foundation::ERROR_SUCCESS;
use windows_sys::Win32::System::Registry::{
    HKEY_LOCAL_MACHINE, RRF_NOEXPAND, RRF_RT_REG_EXPAND_SZ, RRF_RT_REG_SZ, RegGetValueW,
};
use windows_sys::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
use windows_sys::core::{GUID, w};

use super::RpcMemLoader;

const MCDM: GUID = GUID::from_u128(0x171b1d2d_1466_4c42_a65d_623455547fa1);

fn mcdm_interfaces() -> Option<Vec<u16>> {
    let mut count = 0;
    // SAFETY: CfgMgr writes one count; null selects all present interfaces.
    let status = unsafe {
        CM_Get_Device_Interface_List_SizeW(
            &mut count,
            &MCDM,
            null(),
            CM_GET_DEVICE_INTERFACE_LIST_PRESENT,
        )
    };
    if status != CR_SUCCESS || !(2..=65_536).contains(&count) {
        return None;
    }
    let mut interfaces = vec![0; count as usize];
    // SAFETY: `interfaces` has the advertised writable UTF-16 capacity.
    let status = unsafe {
        CM_Get_Device_Interface_ListW(
            &MCDM,
            null(),
            interfaces.as_mut_ptr(),
            count,
            CM_GET_DEVICE_INTERFACE_LIST_PRESENT,
        )
    };
    (status == CR_SUCCESS).then_some(interfaces)
}

fn service_name(interface: &[u16]) -> Option<String> {
    if interface.last() != Some(&0) || interface.len() <= 1 {
        return None;
    }
    let mut instance = [0u16; 512];
    let mut kind = 0;
    let mut bytes = size_of_val(&instance) as u32;
    // SAFETY: `interface` is NUL terminated; `instance` has `bytes` writable bytes.
    let status = unsafe {
        CM_Get_Device_Interface_PropertyW(
            interface.as_ptr(),
            &DEVPKEY_Device_InstanceId,
            &mut kind,
            instance.as_mut_ptr().cast(),
            &mut bytes,
            0,
        )
    };
    if status != CR_SUCCESS || kind != DEVPROP_TYPE_STRING || !instance.contains(&0) {
        return None;
    }
    let mut device = 0;
    // SAFETY: `instance` contains a NUL and `device` is a writable DEVINST.
    let status =
        unsafe { CM_Locate_DevNodeW(&mut device, instance.as_ptr(), CM_LOCATE_DEVNODE_NORMAL) };
    if status != CR_SUCCESS {
        return None;
    }
    let mut service = [0u16; 256];
    let mut bytes = size_of_val(&service) as u32;
    // SAFETY: `device` was located above; `service` has `bytes` writable bytes.
    let status = unsafe {
        CM_Get_DevNode_PropertyW(
            device,
            &DEVPKEY_Device_Service,
            &mut kind,
            service.as_mut_ptr().cast(),
            &mut bytes,
            0,
        )
    };
    if status != CR_SUCCESS || kind != DEVPROP_TYPE_STRING {
        return None;
    }
    read_wide_string(&service).filter(|name| !name.is_empty() && !name.contains(['\\', '/']))
}

fn read_wide_string(value: &[u16]) -> Option<String> {
    let end = value.iter().position(|&unit| unit == 0)?;
    String::from_utf16(&value[..end]).ok()
}

fn system_windows_directory() -> Option<PathBuf> {
    let mut buffer = [0u16; 260];
    // SAFETY: the output buffer has the given UTF-16 capacity.
    let count =
        unsafe { GetSystemWindowsDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
    (0 < count && count < buffer.len())
        .then(|| PathBuf::from(OsString::from_wide(&buffer[..count])))
}

fn service_image(service: &str) -> Option<String> {
    let key: Vec<_> = format!(r"SYSTEM\CurrentControlSet\Services\{service}")
        .encode_utf16()
        .chain([0])
        .collect();
    let mut buffer = [0u16; 1024];
    let mut bytes = size_of_val(&buffer) as u32;
    // SAFETY: both key and value names are NUL terminated; the writable
    // buffer has `bytes` bytes. HKLM is used read-only.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            w!("ImagePath"),
            RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ | RRF_NOEXPAND,
            null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    (status == ERROR_SUCCESS).then(|| read_wide_string(&buffer))?
}

fn driver_rpcmem_path(windows: &Path, image: &str) -> Option<PathBuf> {
    let prefix = [r"\SystemRoot\", r"%SystemRoot%\"]
        .into_iter()
        .find(|prefix| {
            image
                .get(..prefix.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(prefix))
        })?;
    let image = Path::new(&image[prefix.len()..]);
    if !image
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
    {
        return None;
    }
    let parent = image
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())?;
    Some(windows.join(parent).join("libcdsprpc.dll"))
}

pub(super) fn load_driver_rpcmem() -> Option<Arc<RpcMemLoader>> {
    let windows = system_windows_directory()?;
    let driver_store = windows
        .join(r"System32\DriverStore\FileRepository")
        .canonicalize()
        .ok()?;
    let interfaces = mcdm_interfaces().unwrap_or_default();
    // The conventional service is also used by older drivers whose MCDM
    // interface cannot be discovered through CfgMgr.
    let services = interfaces
        .split_inclusive(|&unit| unit == 0)
        .filter_map(service_name)
        .chain(std::iter::once("qcnspmcdm".to_owned()));
    for service in services {
        let Some(path) = service_image(&service)
            .and_then(|image| driver_rpcmem_path(&windows, &image))
            .and_then(|path| path.canonicalize().ok())
            .filter(|path| path.starts_with(&driver_store) && path.is_file())
        else {
            continue;
        };
        // SAFETY: the absolute path names the installed system driver package.
        // Dependencies are resolved only inside that package and system32.
        let library = unsafe {
            libloading::os::windows::Library::load_with_flags(
                &path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        match library.and_then(|lib| RpcMemLoader::from_library(lib.into())) {
            Ok(loader) => return Some(loader),
            Err(error) => {
                tracing::debug!(path = %path.display(), %error, "Cannot use MCDM FastRPC")
            }
        }
    }
    tracing::debug!("No usable FastRPC allocator in an active Windows MCDM driver package");
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_path_resolves_only_relative_system_root_images() {
        let windows = Path::new(r"D:\Windows");
        let expected = windows.join(r"System32\DriverStore\FileRepository\mcdm\libcdsprpc.dll");
        for prefix in [r"\SYSTEMROOT\", r"%SystemRoot%\"] {
            let image = format!(r"{prefix}System32\DriverStore\FileRepository\mcdm\mcdm.sys");
            assert_eq!(driver_rpcmem_path(windows, &image), Some(expected.clone()));
        }
        for image in [
            r"\SystemRoot\..\Users\mcdm.sys",
            r"\SystemRoot\D:\temp\mcdm.sys",
            r"\\server\share\mcdm.sys",
            r"%USERPROFILE%\mcdm.sys",
        ] {
            assert_eq!(driver_rpcmem_path(windows, image), None, "{image}");
        }
    }

    #[test]
    #[ignore = "requires the installed Windows Qualcomm MCDM driver"]
    fn allocates_from_the_installed_mcdm_driver_without_path() {
        let rpcmem = load_driver_rpcmem().expect("resolve FastRPC from the active driver package");
        let buffer = rpcmem
            .allocate(4096)
            .expect("allocate registered Host memory");
        assert!(buffer.fd() >= 0);
    }
}
