use neveremem::frontmatter::{dump_entry, fm_get_str, parse_entry, parse_unicode_int, parse_unicode_uint, FmValue, Frontmatter};
use neveremem::text_search::{
    dialogue_role_target, estimate_tokens, extract_temporal_signals, normalize,
    speaker_alignment_score, temporal_match_boost, tokenize,
};
use neveremem::util::{sha256_hex, SimpleDate};

#[test]
fn frontmatter_roundtrip_and_field_order() {
    let raw = "---\nsalience: 4\nid: e-1\ntype: fact\nsubject: self\nupdated: 2026-04-01\nstatus: active\nrelated: [e-2, e-3]\n---\nHello memory.\n";
    let (fm, body) = parse_entry(raw);
    assert_eq!(fm_get_str(&fm, "id"), "e-1");
    assert_eq!(body, "Hello memory.");
    let dumped = dump_entry(&fm, &body);
    let lines: Vec<&str> = dumped.lines().collect();
    assert_eq!(lines[0], "---");
    assert_eq!(lines[1], "id: e-1");
    assert_eq!(lines[2], "type: fact");
    assert_eq!(lines[3], "subject: self");
    assert!(dumped.ends_with("---\n\nHello memory.\n"));
}

#[test]
fn multilingual_tokenize_and_role_target() {
    let toks = tokenize("鎌倉のコーヒーと Apollo telemetry 2026");
    assert!(toks.contains(&"鎌倉".to_string()));
    assert!(toks.contains(&"apollo".to_string()));
    assert!(toks.contains(&"2026".to_string()));

    assert_eq!(dialogue_role_target("What did I say about coffee?"), Some("user"));
    assert_eq!(dialogue_role_target("Can you recommend a cafe for me?"), Some("user"));
    assert_eq!(dialogue_role_target("What cafe did you recommend earlier?"), Some("assistant"));
    assert_eq!(dialogue_role_target("私が好きなコーヒーは何？"), Some("user"));
    assert_eq!(dialogue_role_target("さっき教えてくれた店は？"), Some("assistant"));
}

#[test]
fn date_arithmetic_and_sha256() {
    let d1 = SimpleDate::from_iso("2026-01-01").unwrap();
    let d2 = SimpleDate::from_iso("2026-04-17").unwrap();
    assert_eq!(d2.diff_days(d1), 106);
    assert_eq!(d1.to_iso(), "2026-01-01");
    assert_eq!(
        sha256_hex(b"hello"),
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    );
    assert!(estimate_tokens("hello world") >= 2);
}

#[test]
fn unicode_casefold_fullwidth_int_and_safe_temporal_slicing() {
    assert_eq!(normalize("Straße"), normalize("STRASSE"));
    assert_eq!(parse_unicode_int("７"), Some(7));
    assert_eq!(parse_unicode_int(" 14 "), Some(14));
    assert_eq!(parse_unicode_int("＋7"), None);
    assert_eq!(parse_unicode_uint("+7"), None);
    assert_eq!(parse_unicode_uint("７"), Some(7));
    // Must not panic on non-ASCII event_date bytes
    let mut fm = Frontmatter::new();
    fm.insert("event_date".to_string(), FmValue::Str("2026-０４".to_string()));
    let sigs = extract_temporal_signals("April 2026");
    let _ = temporal_match_boost(&fm, "April 2026", &sigs);
}

#[test]
fn frontmatter_strict_delimiter_and_japanese_role_and_speaker_alignment() {
    let text = "---\nid: test-id\nnote: ---not-end\n---\n\nbody text\n";
    let (fm, body) = parse_entry(text);
    assert_eq!(fm_get_str(&fm, "id"), "test-id");
    assert_eq!(fm_get_str(&fm, "note"), "---not-end");
    assert_eq!(body, "body text");

    assert_eq!(dialogue_role_target("Can you recommend a movie for me to watch tonight?"), Some("user"));
    assert_eq!(dialogue_role_target("Could you suggest accessories for my photography setup?"), Some("user"));
    assert_eq!(dialogue_role_target("Can you remind me of the restaurant you recommended last time?"), Some("assistant"));
    assert_eq!(dialogue_role_target("What was the 7th job in the list you provided?"), Some("assistant"));
    assert_eq!(dialogue_role_target("Where do I take yoga classes?"), Some("user"));

    assert_eq!(dialogue_role_target("今夜観る映画をおすすめして"), Some("user"));
    assert_eq!(dialogue_role_target("前回おすすめしてくれたレストランの名前は？"), Some("assistant"));
    assert_eq!(dialogue_role_target("私の好きなラーメン屋はどこだっけ？"), Some("user"));
    assert_eq!(dialogue_role_target("あなたが前に挙げた候補を教えて"), Some("assistant"));

    let q_speakers: std::collections::HashSet<String> = ["花子".to_string()].into_iter().collect();
    let q_toks: std::collections::HashSet<String> = tokenize("写真撮影").into_iter().collect();
    let sc = speaker_alignment_score("花子：私の趣味は写真撮影です。\n太郎：カメラの話題だね。", &q_speakers, &q_toks);
    assert!(sc >= 1.0);
}
