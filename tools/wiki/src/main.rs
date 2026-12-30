//! Pinned Wikipedia import for the offline mixture. Run from the YIM root.
use parquet::{
    file::reader::{FileReader, SerializedFileReader},
    record::RowAccessor,
};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Seek, Write},
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SOURCES: [(&str, &str); 3] = [
    (
        "fa",
        "05f900d1af751cfea23d039d1c0d94261a531430b279e8d64fd8698eda76b73e",
    ),
    (
        "nl",
        "83d8a4c39a03e025071aeb64cf5b395870b74abcb4bb14c1c5d7ce44fd05c5d7",
    ),
    (
        "en",
        "382e7f6f09e488b24793a7f7cfc659879d5a22da2cf2efec6491665f0c019677",
    ),
];
fn checked(path: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.is_symlink() {
        return Err("link".into());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err("reparse".into());
        }
    }
    Ok(())
}

fn eligible(s: &str, lang: &str) -> bool {
    if !(22..=640).contains(&s.len())
        || !s.ends_with(['.', '!', '?', '؟'])
        || s.contains(['@', '/', '<', '>', '|', '=', '[', ']', '{', '}', ':'])
        || s.contains("www.")
        || s.chars().any(char::is_control)
    {
        return false;
    }
    let mut n = 0;
    let mut letters = 0;
    let mut local = 0;
    for w in s.split_whitespace() {
        if w.len() > 72 || w.chars().filter(|c| c.is_numeric()).count() > 4 {
            return false;
        }
        n += 1;
        for c in w.chars().filter(|c| c.is_alphabetic()) {
            letters += 1;
            local += usize::from(if lang == "fa" {
                matches!(c, '\u{0600}'..='\u{06ff}')
            } else {
                matches!(c,'a'..='z'|'A'..='Z'|'\u{00c0}'..='\u{024f}')
            });
        }
    }
    (5..=48).contains(&n) && letters >= 16 && local * 10 >= letters * 9
}
fn import(lang: &str, sha: &str) -> Result<()> {
    let name = format!("resources/Wikipedia/{lang}-0.parquet");
    checked(Path::new(&name))?;
    let mut file = File::open(name)?;
    if file.metadata()?.len() > 700_000_000 {
        return Err("input size".into());
    }
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    if format!("{:x}", hasher.finalize()) != sha {
        return Err("source checksum".into());
    }
    file.rewind()?;
    let reader = SerializedFileReader::new(file)?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut articles = 0;
    let mut words = 0;
    for row in reader.get_row_iter(None)? {
        let row = row?;
        let id = row.get_string(0)?.parse::<u64>()?;
        let body = row.get_string(3)?;
        let start = seen.len();
        for s in body
            .lines()
            .flat_map(|l| l.split_inclusive(['.', '!', '?', '؟']))
            .map(str::trim)
        {
            if !eligible(s, lang) {
                continue;
            }
            let key: String = s
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphabetic())
                .collect();
            if !seen.insert(Sha256::digest(key.as_bytes())) {
                continue;
            }
            words += s.split_whitespace().count();
            writeln!(out, "{id}\t{s}")?;
            if seen.len() >= 1_100_000 {
                break;
            }
        }
        articles += usize::from(start != seen.len());
        if seen.len() >= 1_100_000 {
            break;
        }
    }
    println!(
        "{lang} rows={} articles={articles} words={words} sha={:x}",
        seen.len(),
        Sha256::digest(&out)
    );
    if seen.len() < 1_000_000 {
        return Err("insufficient coverage".into());
    }
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(format!(".local/wiki-{lang}.tsv"))?,
    );
    writer.write_all(&out)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}
fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("root")?;
    if std::env::current_dir()?.canonicalize()? != root.canonicalize()? {
        return Err("wrong root".into());
    }
    for d in ["resources", "resources/Wikipedia", ".local"] {
        checked(Path::new(d))?;
    }
    let arg = std::env::args().nth(1).ok_or("choose fa, nl or en")?;
    let (lang, sha) = SOURCES
        .iter()
        .find(|(lang, _)| *lang == arg)
        .ok_or("unknown language")?;
    import(lang, sha)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_contact_data_and_malformed_text() {
        assert!(eligible("در این شهر چند دانشگاه وجود دارد.", "fa"));
        assert!(!eligible("در این شهر چند دانشگاه وجود دارد.", "en"));
        assert!(!eligible(
            "Contact the office via a@example.com today.",
            "en"
        ));
        assert!(!eligible("This is an incomplete sentence", "en"));
        assert!(!eligible("You can call 12345678 now.", "en"));
    }
}
