//! Byte-preserving compiler proxy. Unit attribution comes from this actual process,
//! never from the ordering of Cargo's interleaved/cached diagnostic messages.
use anyhow::{Context, Result};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

const CONTEXT_KEYS: [&str; 8] = [
    "CARGO_PKG_NAME",
    "CARGO_PKG_VERSION",
    "CARGO_MANIFEST_DIR",
    "CARGO_PRIMARY_PACKAGE",
    "CLIPPY_ARGS",
    "CLIPPY_CONF_DIR",
    "RUSTFLAGS",
    "CARGO_ENCODED_RUSTFLAGS",
];

fn context_environment(mut lookup: impl FnMut(&str) -> Option<String>) -> BTreeMap<String, String> {
    CONTEXT_KEYS
        .iter()
        .filter_map(|name| lookup(name).map(|value| ((*name).to_owned(), value)))
        .collect()
}

fn tee(input: &mut impl Read, record: &mut impl Write, forward: &mut impl Write) -> Result<()> {
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = input.read(&mut buffer).context("read compiler stderr")?;
        if count == 0 {
            break;
        }
        record
            .write_all(&buffer[..count])
            .context("record exact compiler stderr")?;
        forward
            .write_all(&buffer[..count])
            .context("forward unchanged compiler stderr to Cargo")?;
    }
    record.flush().context("flush recorded compiler stderr")?;
    forward.flush().context("flush forwarded compiler stderr")?;
    Ok(())
}

#[derive(Serialize)]
struct Unit {
    schema: u8,
    argv: Vec<String>,
    cwd: PathBuf,
    environment: BTreeMap<String, String>,
    stderr: PathBuf,
    success: bool,
    exit_code: Option<i32>,
}

fn execute(arguments: Vec<String>, directory: &Path) -> Result<i32> {
    let (program, rest) = arguments.split_first().context(
        "compiler wrapper needs Cargo's actual compiler argv; do not invoke it without a compiler",
    )?;
    anyhow::ensure!(
        directory.is_dir(),
        "compiler trace directory {} is absent; use the maintained lint entry",
        directory.display()
    );
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("read compiler trace clock")?
        .as_nanos();
    let identity = format!("unit-{}-{stamp}", std::process::id());
    let stderr_path = directory.join(format!("{identity}.stderr"));
    let mut captured = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&stderr_path)
        .with_context(|| format!("create unique compiler trace {}", stderr_path.display()))?;
    let mut child = Command::new(program)
        .args(rest)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("run actual compiler {program}"))?;
    let mut stderr = child
        .stderr
        .take()
        .context("compiler stderr pipe is absent")?;
    if let Err(error) = tee(&mut stderr, &mut captured, &mut std::io::stderr().lock()) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(
            error.context("compiler provenance recording failed; no lint pass may be inferred")
        );
    }
    let status = child.wait().context("wait for actual compiler")?;
    let unit = Unit {
        schema: 1,
        argv: arguments,
        cwd: std::env::current_dir().context("read compiler working directory")?,
        environment: context_environment(|name| std::env::var(name).ok()),
        stderr: stderr_path,
        success: status.success(),
        exit_code: status.code(),
    };
    let path = directory.join(format!("{identity}.json"));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| format!("create completed compiler unit {}", path.display()))?;
    serde_json::to_writer(file, &unit).context("write exact compiler unit provenance")?;
    Ok(status.code().unwrap_or(1))
}

fn main() {
    let result = (|| -> Result<i32> {
        let directory = std::env::var_os("NXRT_MAINTAINED_LINT_TRACE_DIR").context(
            "NXRT_MAINTAINED_LINT_TRACE_DIR is missing; invoke the maintained-source lint entry",
        )?;
        let arguments = std::env::args_os().skip(1).map(|arg| arg.into_string().map_err(|_| anyhow::anyhow!(
            "compiler argv contains non-UTF-8 data; use a UTF-8 checkout or extend lossless encoded-argv support before claiming provenance"
        ))).collect::<Result<Vec<_>>>()?;
        execute(arguments, Path::new(&directory))
    })();
    match result {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("maintained compiler provenance failed: {error:#}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiler_stderr_is_byte_exact_including_split_utf8_and_non_utf8() {
        let data = [
            b"{\"message\":\"".as_slice(),
            "文".as_bytes(),
            &[0xff],
            b"\"}\n",
        ]
        .concat();
        let mut recorded = Vec::new();
        let mut forwarded = Vec::new();
        tee(
            &mut std::io::Cursor::new(&data),
            &mut recorded,
            &mut forwarded,
        )
        .unwrap();
        assert_eq!(recorded, data);
        assert_eq!(forwarded, data);
    }
    #[test]
    fn only_package_attribution_environment_is_recorded_not_credentials() {
        let values = BTreeMap::from([
            ("CARGO_PKG_NAME", "fixture"),
            ("CARGO_PKG_VERSION", "1.0"),
            ("CARGO_MANIFEST_DIR", "/source"),
            ("AWS_SECRET_ACCESS_KEY", "must-not-record"),
        ]);
        let context = context_environment(|key| values.get(key).map(|v| (*v).to_owned()));
        assert_eq!(context.len(), 3);
        assert_eq!(context["CARGO_PKG_NAME"], "fixture");
        assert!(!context.contains_key("AWS_SECRET_ACCESS_KEY"));
    }
}
