// Embeds the vendored Humming headers (third_party/humming, Apache-2.0) for NVRTC's named headers.
use std::{env, fs, path::{Path, PathBuf}};

fn walk(dir: &Path, base: &Path, out: &mut Vec<(String, PathBuf)>) {
    let mut ents: Vec<_> = fs::read_dir(dir).unwrap().flatten().collect();
    ents.sort_by_key(|e| e.path());
    for e in ents {
        let p = e.path();
        // skip dot files (macOS ._ AppleDouble copies, .DS_Store)
        if e.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if p.is_dir() {
            walk(&p, base, out);
        } else {
            let name = p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/");
            out.push((name, p.canonicalize().unwrap()));
        }
    }
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("third_party/humming");
    println!("cargo:rerun-if-changed=third_party/humming");
    let mut hs = Vec::new();
    walk(&root.join("include"), &root.join("include"), &mut hs);
    walk(&root.join("shims"), &root.join("shims"), &mut hs);
    let mut gen = Vec::new();
    walk(&root.join("gen"), &root.join("gen"), &mut gen);
    let mut s = String::from("/// (include name, text) of every vendored Humming header and stub.\npub static HEADERS: &[(&str, &str)] = &[\n");
    for (n, p) in &hs {
        s += &format!("    ({n:?}, include_str!({:?})),\n", p.to_string_lossy());
    }
    s += "];\n/// The generated kernel sources, name expressions and flags (third_party/humming/gen).\npub static GEN: &[(&str, &str)] = &[\n";
    for (n, p) in &gen {
        s += &format!("    ({n:?}, include_str!({:?})),\n", p.to_string_lossy());
    }
    s += "];\n";
    fs::write(PathBuf::from(env::var("OUT_DIR").unwrap()).join("humming_headers.rs"), s).unwrap();
}
