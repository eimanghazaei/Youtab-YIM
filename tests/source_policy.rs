use std::path::Path;
fn inspect(path: &Path) {
    for item in std::fs::read_dir(path).unwrap() {
        let item = item.unwrap();
        let kind = item.file_type().unwrap();
        let p = item.path();
        if path == Path::new(".")
            && matches!(
                item.file_name().to_str(),
                Some("resources" | "target" | ".git" | ".local")
            )
        {
            continue;
        }
        assert!(!kind.is_symlink(), "symlink {}", p.display());
        // The independent wiki importer has its own ignored Cargo output.
        // Keep inspecting its authored sources and every checked-in generator.
        if kind.is_dir() && p == Path::new("./tools/wiki/target") {
            continue;
        }
        if kind.is_dir() {
            inspect(&p);
            continue;
        }
        match p.extension().and_then(|x| x.to_str()) {
            Some("rs") => {
                let text = std::fs::read_to_string(&p).unwrap();
                assert!(
                    text.lines().count() <= 800,
                    "over 800 lines {}",
                    p.display()
                );
            }
            Some(
                "py" | "js" | "ts" | "cpp" | "c" | "sh" | "ps1" | "bat" | "go" | "java" | "cs",
            ) => panic!("non-Rust source {}", p.display()),
            _ => {}
        }
    }
}
#[test]
fn rust_only_and_at_most_800_physical_lines() {
    inspect(Path::new("."))
}
