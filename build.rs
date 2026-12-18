//! Record reproducible source provenance without depending on a Git checkout.
use std::{
    fs,
    path::{Path, PathBuf},
};
fn sources(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read source directory") {
        let path = entry.expect("read source entry").path();
        if path.is_dir() {
            sources(&path, files);
        } else if path.extension().is_some_and(|e| e == "rs" || e == "json") {
            files.push(path);
        }
    }
}
fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let mut files = vec![
        root.join("Cargo.toml"),
        root.join("Cargo.lock"),
        root.join("build.rs"),
    ];
    sources(&root.join("src"), &mut files);
    sources(&root.join("config"), &mut files);
    files.sort();
    let mut hash = 0xcbf29ce484222325_u64;
    for file in files {
        let relative = file.strip_prefix(&root).unwrap();
        println!("cargo:rerun-if-changed={}", relative.display());
        for byte in relative
            .to_string_lossy()
            .bytes()
            .chain([0])
            .chain(fs::read(&file).expect("read source bytes"))
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=config");
    println!("cargo:rustc-env=BOOPATHA_SOURCE_FINGERPRINT=fnv1a64:{hash:016x}");
}
