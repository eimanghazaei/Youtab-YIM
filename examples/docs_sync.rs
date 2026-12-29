//! Pair authored Markdown documents, synchronize checkboxes and verify reviewed digests.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::Path,
};

const LOCK: &str = "docs/translations.json";
type Index = BTreeMap<String, Pair>;

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    english: String,
    persian: String,
    english_prose: String,
    persian_prose: String,
}

fn digest(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn tasks(text: &str) -> Vec<bool> {
    text.lines()
        .filter_map(|s| {
            if s.starts_with("- [x] ") {
                Some(true)
            } else if s.starts_with("- [ ] ") {
                Some(false)
            } else {
                None
            }
        })
        .collect()
}

fn set_tasks(text: &str, states: &[bool]) -> String {
    let mut iter = states.iter();
    let mut result = String::new();
    for line in text.split_inclusive('\n') {
        if line.starts_with("- [x] ") || line.starts_with("- [ ] ") {
            result.push_str(if iter.next() == Some(&true) {
                "- [x] "
            } else {
                "- [ ] "
            });
            result.push_str(&line[6..]);
        } else {
            result.push_str(line)
        }
    }
    result
}

fn prose(text: &str) -> String {
    digest(&set_tasks(text, &[]))
}

impl Pair {
    fn new(en: &str, fa: &str) -> Self {
        Self {
            english: digest(en),
            persian: digest(fa),
            english_prose: prose(en),
            persian_prose: prose(fa),
        }
    }
    fn reconcile(&self, en: &mut String, fa: &mut String) -> Result<(), &'static str> {
        let current = Self::new(en, fa);
        let a = tasks(en);
        let b = tasks(fa);
        if a.len() != b.len() {
            return Err("different task counts");
        }
        if (self.english_prose != current.english_prose)
            != (self.persian_prose != current.persian_prose)
        {
            return Err("translate the changed prose in the other language first");
        }
        if a != b {
            if current.english == self.english && current.persian_prose == self.persian_prose {
                *en = set_tasks(en, &b);
            } else if current.persian == self.persian && current.english_prose == self.english_prose
            {
                *fa = set_tasks(fa, &a);
            } else {
                return Err("conflicting task changes");
            }
        }
        Ok(())
    }
}

fn check_path(path: &Path) -> io::Result<()> {
    let info = fs::symlink_metadata(path)?;
    if info.is_symlink() {
        return Err(io::Error::other("linked file"));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if info.file_attributes() & 0x400 != 0 {
            return Err(io::Error::other("reparse point"));
        }
    }
    Ok(())
}
fn discover(dir: &Path, names: &mut BTreeSet<String>) -> io::Result<()> {
    for item in fs::read_dir(dir)? {
        let item = item?;
        let path = item.path();
        if dir == Path::new(".")
            && matches!(
                item.file_name().to_str(),
                Some(".git" | ".local" | "target" | "resources")
            )
        {
            continue;
        }
        check_path(&path)?;
        if path.is_dir() {
            discover(&path, names)?
        } else if path.extension().is_some_and(|s| s == "md") || path == Path::new("./LICENSE") {
            let name = path
                .strip_prefix(".")
                .map_err(io::Error::other)?
                .to_str()
                .ok_or(io::Error::other("non-UTF8 path"))?
                .replace('\\', "/");
            if name.ends_with(".fa.md") || name.ends_with(".en.md") || name.ends_with("-EN.md") {
                return Err(io::Error::other("use NAME.md and NAME-FA.md"));
            }
            names.insert(name);
        }
    }
    Ok(())
}

fn read(name: &str) -> io::Result<String> {
    check_path(Path::new(name))?;
    if fs::metadata(name)?.len() > 2_000_000 {
        return Err(io::Error::other("document too large"));
    }
    Ok(fs::read_to_string(name)?.replace("\r\n", "\n"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::current_dir()?.canonicalize()?
        != Path::new(env!("CARGO_MANIFEST_DIR")).canonicalize()?
    {
        return Err("run from project root".into());
    }
    let mode = std::env::args().nth(1).unwrap_or_else(|| "check".into());
    if !matches!(mode.as_str(), "check" | "sync" | "record") {
        return Err("expected check, sync or record".into());
    }
    let mut names = BTreeSet::new();
    discover(Path::new("."), &mut names)?;
    let old: Index = if Path::new(LOCK).try_exists()? {
        serde_json::from_str(&read(LOCK)?)?
    } else {
        Index::new()
    };
    let mut new = Index::new();
    let mut changes = Vec::new();
    let mut errors = false;
    for name in &names {
        if let Some(base) = name.strip_suffix("-FA.md") {
            let en = if base == "LICENSE" {
                "LICENSE".to_string()
            } else {
                format!("{base}.md")
            };
            if !names.contains(&en) {
                return Err(format!("missing {en}").into());
            }
            continue;
        }
        let peer = format!("{}-FA.md", name.strip_suffix(".md").unwrap_or(name));
        if !names.contains(&peer) {
            return Err(format!("missing {peer}").into());
        }
        let mut en = read(name)?;
        let mut fa = read(&peer)?;
        if en.trim().is_empty() || !fa.chars().any(|c| ('\u{0600}'..='\u{06ff}').contains(&c)) {
            return Err(format!("empty or missing translation for {name}").into());
        }
        let before = Pair::new(&en, &fa);
        if let Some(saved) = old.get(name) {
            if let Err(reason) = saved.reconcile(&mut en, &mut fa) {
                eprintln!("{name} / {peer} — {reason}");
                errors = true;
                continue;
            }
            if mode == "sync"
                && (before.english_prose != saved.english_prose
                    || before.persian_prose != saved.persian_prose)
            {
                return Err("review both translations before record".into());
            }
            if mode == "check" && &before != saved {
                eprintln!("stale pair {name}");
                errors = true;
            }
        } else if mode != "record" {
            return Err(format!("unregistered pair {name}").into());
        }
        if tasks(&en) != tasks(&fa) {
            return Err(format!("task mismatch for {name}").into());
        }
        let pair = Pair::new(&en, &fa);
        if before.english != pair.english {
            changes.push((name.clone(), en))
        }
        if before.persian != pair.persian {
            changes.push((peer, fa))
        }
        new.insert(name.clone(), pair);
    }
    if errors {
        return Err("unreviewed bilingual changes".into());
    }
    if mode != "record" && old.keys().ne(new.keys()) {
        return Err("pair list changed".into());
    }
    if mode != "check" {
        for (path, body) in changes {
            fs::write(path, body)?
        }
        if old != new {
            fs::write(LOCK, serde_json::to_string_pretty(&new)? + "\n")?
        }
    }
    println!("{} English and Persian document pairs verified", new.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_directions_and_conflicts() {
        let mut a = String::from("Title\n- [ ] Read\n- [ ] Test\n");
        let mut b = String::from("عنوان\n- [ ] خواندن\n- [ ] آزمون\n");
        let original = Pair::new(&a, &b);
        a = a.replace("[ ] Read", "[x] Read");
        original.reconcile(&mut a, &mut b).unwrap();
        assert!(b.contains("[x] خواندن"));
        let saved = Pair::new(&a, &b);
        b = b.replace("[ ] آزمون", "[x] آزمون");
        saved.reconcile(&mut a, &mut b).unwrap();
        assert!(a.contains("[x] Test"));
        a = a.replace("[x] Test", "[ ] Test");
        b = b.replace("[x] خواندن", "[ ] خواندن");
        assert!(original.reconcile(&mut a, &mut b).is_err());
    }
    #[test]
    fn prose_requires_both_translations() {
        let mut en = "Start".to_string();
        let mut fa = "شروع".to_string();
        let original = Pair::new(&en, &fa);
        en.push_str(" here");
        assert!(original.reconcile(&mut en, &mut fa).is_err());
        fa.push_str(" از اینجا");
        assert!(original.reconcile(&mut en, &mut fa).is_ok());
    }
}
