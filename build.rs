use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/app_icon.ico");
    println!("cargo:rerun-if-changed=assets/app_icon.rc");

    if cfg!(target_os = "windows") {
        let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let rc_file = manifest_dir.join("assets").join("app_icon.rc");
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let res_file = out_dir.join("app_icon.res");

        // Locate rc.exe in PATH or Windows 10/11 SDK bin folder
        let rc_exe = find_rc_exe();
        if let Some(rc) = rc_exe {
            let status = Command::new(&rc)
                .args(["/nologo", "/fo"])
                .arg(&res_file)
                .arg(&rc_file)
                .status();
            if let Ok(s) = status {
                if s.success() && res_file.exists() {
                    println!("cargo:rustc-link-arg-bins={}", res_file.display());
                    return;
                }
            }
            println!("cargo:warning=rc.exe failed to compile app_icon.rc");
        } else {
            println!("cargo:warning=rc.exe not found; executable icon skipped");
        }
    }
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path) {
            let p = dir.join("rc.exe");
            if p.exists() {
                return Some(p);
            }
        }
    }
    let kits_bin = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(&kits_bin) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("x64").join("rc.exe").exists())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return Some(latest.join("x64").join("rc.exe"));
        }
    }
    None
}
