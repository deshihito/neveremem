//! Ported from Babelea (deshihito/Babelea, MIT, same author) commit
//! 7887fc0 (MemoryIndex v10), search engine only. Algorithm, config and
//! weights are unchanged; see engine/README.md for provenance and the
//! measured scores with their budget-accounting caveat.
//! Core types used by the search engine (trimmed from Babelea's fact.rs:
//! only TokenId/Day/TokenBlock/fnv1a are used by the engine chain;
//! Fact/Entity/Relation types were not ported).

/// Token identifier in the paired tokenizer's vocabulary.
/// The pack delimiter is declared per tokenizer binding
/// (`tokenizer::Tokenizer::delimiter`), not fixed here.
pub type TokenId = u32;

/// Days since the Unix epoch. All dates are stored resolved to absolute
/// days at write time; relative dates never enter the store.
pub type Day = i64;

/// A block of tokens tokenized on its own, so its token sequence is
/// invariant: it never changes with position or neighbouring text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBlock {
    pub tokens: Vec<TokenId>,
}

impl TokenBlock {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// FNV-1a hash, used for content-derived ids and the naive test tokenizer.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

