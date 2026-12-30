//! Text-only diagnostic frames. They carry neither permission nor executable IDs.
mod frozen;
mod reference;
pub use reference::Reference;
mod rank;
pub use frozen::Analyzer;
mod finance;
mod slots;
use crate::{contract::Language, text::normalized};
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Evidence {
    pub start: usize,
    pub end: usize,
    pub kind: String,
    pub raw: String,
}
#[derive(Debug, Serialize)]
pub struct Hypothesis {
    pub intent: String,
    pub confidence: f32,
}
#[derive(Debug, Serialize)]
pub struct Frame {
    pub clause: Evidence,
    pub ranking: Vec<Hypothesis>,
    pub details: Vec<Evidence>,
    pub prohibitions: Vec<Evidence>,
    pub clarify: bool,
}
impl Frame {
    /// No answer for an unresolved clause, even if a candidate ranked first.
    pub fn intent(&self) -> Option<&str> {
        self.ranking
            .first()
            .filter(|_| !self.clarify)
            .map(|p| p.intent.as_str())
    }
}
#[derive(Debug)]
struct Word {
    start: usize,
    end: usize,
    key: String,
}
fn words(text: &str) -> Result<Vec<Word>, &'static str> {
    if text.len() > 4096
        || text
            .chars()
            .any(|c| c.is_control() || matches!(c,'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'))
    {
        return Err("invalid command text");
    }
    let mut out = vec![];
    let mut it = text.char_indices().peekable();
    while let Some((start, c)) = it.next() {
        if !c.is_alphanumeric() && !matches!(c, '€' | '$' | '£') {
            continue;
        }
        let mut end = start + c.len_utf8();
        while let Some(&(offset, d)) = it.peek() {
            let decimal = c.is_numeric()
                && matches!(d, ',' | '.' | '٫' | ':')
                && text[offset + d.len_utf8()..].starts_with(char::is_numeric);
            if !c.is_alphanumeric()
                || !(d.is_alphanumeric()
                    || matches!(d, '\u{200c}' | '’' | '\'' | '\u{064b}'..='\u{065f}')
                    || decimal)
            {
                break;
            }
            it.next();
            end = offset + d.len_utf8();
        }
        let key = normalized(&text[start..end])
            .replace('’', "'")
            .replace(['\u{200c}', '\u{0654}'], "");
        if out.len() >= 128 || key.len() > 160 {
            return Err("token bounds");
        }
        out.push(Word { start, end, key });
    }
    if out.is_empty() {
        return Err("empty command");
    }
    Ok(out)
}
fn evidence(text: &str, w: &[Word], kind: &str) -> Evidence {
    let start = w[0].start;
    let end = w[w.len() - 1].end;
    Evidence {
        start,
        end,
        kind: kind.into(),
        raw: text[start..end].into(),
    }
}
fn has(w: &[Word], terms: &str) -> bool {
    terms
        .split_whitespace()
        .any(|t| w.iter().any(|v| v.key == t))
}
fn negator(s: &str) -> bool {
    matches!(
        s,
        "not"
            | "never"
            | "no"
            | "without"
            | "niet"
            | "geen"
            | "nooit"
            | "zonder"
            | "نه"
            | "هرگز"
            | "بدون"
            | "ممنوع"
            | "نکن"
            | "نکنید"
            | "نشه"
            | "نخواه"
            | "نکنین"
            | "نگیر"
            | "نگیرید"
            | "نگذار"
            | "نذار"
            | "نفرست"
            | "نفرستید"
            | "نده"
            | "ندهید"
            | "نزن"
            | "نزنید"
            | "ندارم"
            | "نباشد"
            | "نپرداز"
            | "نپردازید"
            | "نمیخوام"
            | "نمیخواهم"
    ) || s.ends_with("n't")
}
fn split(text: &str, w: &[Word], i: usize) -> bool {
    let key = w[i].key.as_str();
    if matches!(
        key,
        "but" | "then" | "maar" | "daarna" | "اما" | "ولی" | "سپس" | "بعدش"
    ) {
        return true;
    }
    if !matches!(key, "and" | "en" | "و") {
        return false;
    }
    let right = &w[i + 1..];
    has(right,"turn play send pay cancel set stop switch check book remove do don't zet doe betaal stuur speel bel controleer verwijder چراغ خاموش روشن کن نکن بفرست بده بگیر رزرو پرداخت")
 || right.iter().any(|s|negator(&s.key))||text[w[i-1].end..w[i].start].contains([';', '؛'])
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Independent lexical cues without combinations.
    Lexical,
    /// Score combinations, with field extraction disabled for ablation.
    NoDetails,
    /// Resolve operation and fields together.
    Context,
}
/// Parse a bounded text request without any model or tool side effects.
pub fn understand(text: &str, lang: Language, mode: Mode) -> Result<Vec<Frame>, &'static str> {
    let tokens = words(text)?;
    let mut result = vec![];
    let mut start = 0;
    for i in 1..=tokens.len() {
        let last = i == tokens.len();
        let boundary = !last
            && text[tokens[i - 1].end..tokens[i].start].contains([';', '؛', '!', '؟', '?', '.']);
        let connector = !last && i > start && split(text, &tokens, i);
        if !last && !boundary && !connector {
            continue;
        }
        if i <= start || result.len() >= 8 {
            return Err("clause bounds");
        }
        let w = &tokens[start..i];
        let prohibitions: Vec<_> = w
            .iter()
            .enumerate()
            .filter(|(index, t)| {
                let hour = t.key == "نه"
                    && (*index > 0 && w[*index - 1].key == "ساعت"
                        || w.get(index + 1)
                            .is_some_and(|p| matches!(p.key.as_str(), "صبح" | "شب" | "عصر")));
                !hour && negator(&t.key)
            })
            .map(|(_, t)| evidence(text, std::slice::from_ref(t), "negation"))
            .collect();
        let (ranking, ambiguous) = rank::rank(w, lang, mode != Mode::Lexical);
        let intent = ranking.first().map_or("", |p| p.intent.as_str());
        let mut clarify = ambiguous || intent.is_empty() || prohibitions.len() > 1;
        let details = if mode == Mode::NoDetails {
            vec![]
        } else if intent.starts_with("payment.") {
            finance::amounts(text, w, intent, &mut clarify)
        } else {
            slots::extract(text, w, intent, mode == Mode::Context)
        };
        result.push(Frame {
            clause: evidence(text, w, "clause"),
            ranking,
            prohibitions,
            details,
            clarify,
        });
        start = i + usize::from(connector);
    }
    Ok(result)
}
