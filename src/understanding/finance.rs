//! Exact decimal extraction, with no executable payment path.
use super::{evidence, Evidence, Word};
use crate::money::Money;
fn decimal(s: &str) -> Option<String> {
    let raw: String = s
        .chars()
        .map(|c| match c {
            '۰'..='۹' => char::from(b'0' + (c as u32 - '۰' as u32) as u8),
            '٠'..='٩' => char::from(b'0' + (c as u32 - '٠' as u32) as u8),
            '٫' | ',' => '.',
            _ => c,
        })
        .collect();
    let (whole, part) = raw.split_once('.').unwrap_or((&raw, ""));
    if whole.is_empty()
        || part.len() > 2
        || raw.ends_with('.')
        || !whole
            .bytes()
            .chain(part.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some(format!("{whole}.{part:0<2}"))
}
pub(super) fn amounts(text: &str, w: &[Word], intent: &str, clarify: &mut bool) -> Vec<Evidence> {
    let mut out = vec![];
    let mut amounts = vec![];
    let mut currency = None;
    for (i, t) in w.iter().enumerate() {
        let code = match t.key.as_str() {
            "€" | "eur" | "euro" | "euros" | "یورو" => "EUR",
            "usd" | "دلار" | "dollars" | "dollar" => "USD",
            "gbp" | "£" | "pound" | "pounds" | "پوند" => "GBP",
            _ => "",
        };
        if !code.is_empty() {
            if currency.is_some_and(|c| c != code) {
                *clarify = true;
            }
            currency = Some(code);
            out.push(evidence(text, &w[i..=i], "currency"));
        }
        if t.key.chars().any(char::is_numeric) {
            if text[..t.start].trim_end().ends_with(['-', '−']) {
                *clarify = true;
            }
            if let Some(value) = decimal(&t.key) {
                amounts.push(value);
            } else {
                *clarify = true;
            }
            out.push(evidence(text, &w[i..=i], "amount"));
        }
    }
    if intent != "payment.check" && (amounts.len() != 1 || currency.is_none()) {
        *clarify = true;
    }
    if amounts.len() > 1
        || amounts
            .iter()
            .any(|a| Money::parse(a, currency.unwrap_or("EUR")).is_err())
    {
        *clarify = true;
    }
    out
}
