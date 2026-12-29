//! Lossless multilingual token boundaries for the lexical baseline.
use std::ops::Range;

/// Half-open byte offsets into the original UTF-8. Includes whitespace.
pub fn spans(text: &str) -> Result<Vec<Range<usize>>, &'static str> {
    if text.is_empty() || text.len() > 65536 {
        return Err("text length");
    }
    let mut result = Vec::new();
    let mut start = 0;
    let mut previous = None;
    for (offset, c) in text.char_indices() {
        let group = if c.is_whitespace() {
            0
        } else if c.is_numeric() {
            1
        } else if c.is_alphabetic() || c == '\u{200c}' || ('\u{064b}'..='\u{065f}').contains(&c) {
            2
        } else {
            3
        };
        if offset > 0 && (group == 3 || previous != Some(group)) {
            result.push(start..offset);
            start = offset;
        }
        previous = Some(group);
    }
    result.push(start..text.len());
    Ok(result)
}

/// Persian character variants are folded only for matching. Keep original spans.
pub fn normalized(text: &str) -> String {
    text.to_lowercase().replace('ي', "ی").replace('ك', "ک")
}

/// Word counts in 512 fixed bins with optional character trigrams.
/// A stable non-cryptographic feature mapping for a comparison baseline.
pub fn features(text: &str, trigrams: bool) -> Result<Vec<f32>, &'static str> {
    let mut data = vec![0.0_f32; 512];
    let mut add = |token: &str, weight: f32| {
        let bin = token.bytes().fold(2166136261_u32, |h, x| {
            (h ^ u32::from(x)).wrapping_mul(16777619)
        }) % 512;
        data[bin as usize] += weight;
    };
    for range in spans(text)? {
        let token = &text[range];
        if token.trim().is_empty() {
            continue;
        }
        let word = normalized(token);
        add(&word, 1.);
        if trigrams {
            let chars: Vec<_> = word
                .char_indices()
                .map(|(pos, _)| pos)
                .chain([word.len()])
                .collect();
            for w in chars.windows(4) {
                add(&word[w[0]..w[3]], 0.5)
            }
        }
    }
    let norm = data.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm == 0. {
        return Err("empty tokens");
    }
    for v in &mut data {
        *v /= norm
    }
    Ok(data)
}
