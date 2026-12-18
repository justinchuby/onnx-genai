use std::{env, path::Path};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("emscripten") {
        return;
    }

    let exports = "native/emscripten/plugin.exports.json";
    println!("cargo:rerun-if-changed={exports}");
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR");
    let path = Path::new(&manifest_dir).join(exports);
    // Keep host Session symbols out of dynamic provider lookup. Resolving a
    // host Rust call against the side module inserts a JavaScript trampoline,
    // which cannot be crossed when JSPI suspends for a WebGPU readback.
    println!("cargo:rustc-cdylib-link-arg=-sSIDE_MODULE=2");
    println!(
        "cargo:rustc-cdylib-link-arg=-sEXPORTED_FUNCTIONS=@{}",
        path.display()
    );
}
