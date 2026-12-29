//! Opt-in local import. Accept only visible message records on standard input.
mod support;
use serde_json::Value;
use std::collections::BTreeSet;
use std::io::{self, BufRead, Read};
use support::{create_local, Run};
use yim::text::normalized;

fn collect(text: &str, rows: &mut Vec<String>) {
    for sentence in text.split(['.', '!', '؟', '?', '\n', '؛']) {
        let cleaned = normalized(sentence);
        let mut words = Vec::new();
        for word in cleaned.split(|c:char| !(c=='\u{200c}' || (c.is_alphabetic() && matches!(c,'\u{0621}'..='\u{063a}'|'\u{0641}'..='\u{064a}'|'پ'|'چ'|'ژ'|'ک'|'گ'|'ی'|'ۀ')))) {
            let word=word.trim_matches('\u{200c}');
            if word.chars().any(|c|c.is_alphabetic()) {words.push(word);}
        }
        for group in words.chunks(14) {
            rows.push(group.join(" "));
        }
    }
}

fn accept(record: &Value, rows: &mut Vec<String>) {
    let msg = &record["payload"];
    if record["type"] != "response_item" || msg["type"] != "message" {
        return;
    }
    let kind = match msg["role"].as_str() {
        Some("user") => "input_text",
        Some("assistant")
            if matches!(msg["phase"].as_str(), Some("commentary" | "final_answer")) =>
        {
            "output_text"
        }
        _ => return,
    };
    if let Some(items) = msg["content"].as_array() {
        for item in items {
            if item["type"] == kind {
                if let Some(text) = item["text"].as_str() {
                    if !text.starts_with("# AGENTS.md instructions")
                        && !text.starts_with("<environment_context>")
                    {
                        collect(text, rows);
                    }
                }
            }
        }
    }
}

fn main() -> Run<()> {
    let mut rows = Vec::new();
    let mut total = 0;
    let mut input = io::stdin().lock();
    loop {
        let mut line = Vec::new();
        let size = input
            .by_ref()
            .take(2_000_001)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            break;
        }
        total += size;
        if size > 2_000_000 || total > 64_000_000 {
            return Err("input limit".into());
        }
        let record: Value = serde_json::from_slice(&line).map_err(|_| "invalid message")?;
        accept(&record, &mut rows);
    }
    let text = rows.join("\n");
    let words: Vec<_> = text.split_whitespace().collect();
    if words.is_empty() || text.len() > 4_000_000 {
        return Err("word count".into());
    }
    let unique: BTreeSet<_> = words.iter().copied().collect();
    create_local("session-fa.txt", text.as_bytes())?;
    println!(
        "rows={} words={} unique={}",
        rows.len(),
        words.len(),
        unique.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restrict_import() {
        let mut rows = vec![];
        for (role, phase, kind) in [
            ("developer", "", "input_text"),
            ("assistant", "analysis", "output_text"),
            ("tool", "", "input_text"),
            ("user", "", "output_text"),
            ("user", "", "input_text"),
            ("assistant", "final_answer", "output_text"),
        ] {
            accept(
                &serde_json::json!({"type":"response_item","payload":{"type":"message","role":role,"phase":phase,"content":[{"type":kind,"text":"سلام مي‌كنم ۱۲۳ test!"}]}}),
                &mut rows,
            );
        }
        assert_eq!(rows, ["سلام می‌کنم", "سلام می‌کنم"]);
    }
}
