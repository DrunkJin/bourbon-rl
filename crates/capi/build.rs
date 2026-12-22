fn main() {
    // Let programs find the library next to them instead of at this machine's build path.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libbourbon_core.dylib");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
