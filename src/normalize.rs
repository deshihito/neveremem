//! Ported from Babelea (deshihito/Babelea, MIT, same author) commit
//! 7887fc0 (MemoryIndex v10), search engine only. Algorithm, config and
//! weights are unchanged; see engine/README.md for provenance and the
//! measured scores with their budget-accounting caveat.
//! Ingest-boundary text normalization.
//!
//! Applied to statement text before tokenization, so that the same fact
//! always produces the same token block:
//!
//! 1. Full-width alphanumerics (and the full-width space) become ASCII.
//! 2. Every detected date expression is rewritten to the single
//!    canonical form `YYYY, Mon DD` (e.g. `2026, Dec 9`) — the format
//!    the design research found most readable for the model, and one
//!    that tokenizes without fragmenting the digits.
//! 3. Long digit runs are comma-grouped in threes (e.g. `12345` ->
//!    `12,345`), forcing the right-to-left 3-digit chunking that
//!    tokenizers handle best.
//!
//! Draft rules (undecided, recorded here rather than silently fixed):
//! - Digit runs shorter than 5 are left alone, so years (`2026`) and
//!   small counts are untouched.
//! - A digit run adjacent to `.` (decimal point) or to an ASCII letter
//!   (identifier-like token) is not grouped.
//! - Separator-less digit runs (e.g. `20261209`) are not recognized as
//!   dates; with 5+ digits they are comma-grouped like any number.

use crate::fact::Day;
use crate::resolve::{civil_from_days, find_dates, month_abbr};

/// Full-width -> half-width for ASCII letters, digits, and space.
fn to_halfwidth(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '０'..='９' => (b'0' + (c as u32 - '０' as u32) as u8) as char,
            'Ａ'..='Ｚ' => (b'A' + (c as u32 - 'Ａ' as u32) as u8) as char,
            'ａ'..='ｚ' => (b'a' + (c as u32 - 'ａ' as u32) as u8) as char,
            '　' => ' ',
            _ => c,
        })
        .collect()
}

/// Canonical date string for a resolved day: `YYYY, Mon DD`.
pub fn canonical_date(day: Day) -> String {
    let (y, m, d) = civil_from_days(day);
    format!("{y}, {} {d}", month_abbr(m))
}

/// Comma-group a run of ASCII digits in threes from the right.
fn group_digits(run: &str) -> String {
    let n = run.len();
    let mut out = String::with_capacity(n + n / 3);
    for (i, c) in run.chars().enumerate() {
        if i > 0 && (n - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Apply comma grouping to eligible digit runs in `text`.
/// See the module docs for the draft eligibility rules.
fn group_numbers(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let run = &text[start..i];
            let prev = if start > 0 {
                text[..start].chars().last()
            } else {
                None
            };
            let next = text[i..].chars().next();
            let eligible = run.len() >= 5
                && prev != Some('.')
                && next != Some('.')
                && !prev.map(|c| c.is_ascii_alphabetic()).unwrap_or(false)
                && !next.map(|c| c.is_ascii_alphabetic()).unwrap_or(false);
            if eligible {
                out.push_str(&group_digits(run));
            } else {
                out.push_str(run);
            }
        } else {
            // Copy one full char (text may be multi-byte).
            let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            out.push_str(&text[i..i + ch_len]);
            i += ch_len;
        }
    }
    out
}

/// Normalize statement text for tokenization. `base` is the day
/// relative date expressions resolve against (normally the ingest day).
pub fn normalize_text(text: &str, base: Day) -> String {
    let half = to_halfwidth(text);
    // Rewrite every date expression to the canonical form, back to
    // front so earlier spans stay valid.
    let mut out = half.clone();
    for m in find_dates(&half, base).iter().rev() {
        out.replace_range(m.start..m.end, &canonical_date(m.day));
    }
    group_numbers(&out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve::days_from_civil;

    #[test]
    fn fullwidth_becomes_halfwidth() {
        assert_eq!(normalize_text("ＡＢＣ１２３　ｘ", 0), "ABC123 x");
        assert_eq!(normalize_text("テスト１２３", 0), "テスト123");
    }

    #[test]
    fn long_numbers_are_grouped() {
        assert_eq!(normalize_text("price 12345 yen", 0), "price 12,345 yen");
        assert_eq!(normalize_text("total 1234567", 0), "total 1,234,567");
        // Full-width digits are converted first, then grouped.
        assert_eq!(normalize_text("１２３４５", 0), "12,345");
    }

    #[test]
    fn short_and_special_numbers_untouched() {
        // Years and short counts stay as they are.
        assert_eq!(normalize_text("in 2026 there were 999", 0), "in 2026 there were 999");
        // Decimal fractions are not grouped.
        assert_eq!(normalize_text("pi is 3.14159", 0), "pi is 3.14159");
        // Identifier-like runs are not grouped.
        assert_eq!(normalize_text("id abc12345 end", 0), "id abc12345 end");
    }

    #[test]
    fn dates_unify_to_canonical_form() {
        let want = "date 2026, Dec 9 end";
        for s in [
            "date 2026-12-09 end",
            "date 2026/12/9 end",
            "date 2026年12月9日 end",
            "date Dec 9, 2026 end",
            "date December 9, 2026 end",
            "date 9 Dec 2026 end",
        ] {
            assert_eq!(normalize_text(s, 0), want, "input {s}");
        }
    }

    #[test]
    fn relative_dates_resolve_against_base() {
        let base = days_from_civil(2026, 12, 9);
        assert_eq!(
            normalize_text("期限は明日です", base),
            "期限は2026, Dec 10です"
        );
        assert_eq!(
            normalize_text("met yesterday", base),
            "met 2026, Dec 8"
        );
    }
}
