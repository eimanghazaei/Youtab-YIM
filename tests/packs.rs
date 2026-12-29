use yim::{
    contract::Language,
    packs::{Pack, Slot, Versions},
    retrieval::{Embedding, Index},
};

fn build(language: Language, encoder: &str, token: &str) -> Pack {
    let versions = Versions {
        encoder,
        tokenizer: "v1",
        schema: "1.0",
    };
    let mut index = Index::new(&versions.key().unwrap()).unwrap();
    index
        .insert("payment", token, Embedding::new(&[1.; 512]).unwrap())
        .unwrap();
    Pack::new(language, versions, index).unwrap()
}

#[test]
fn old_reader_survives_change_and_rollback() {
    for (lang, word) in [
        (Language::Fa, "پرداخت"),
        (Language::Nl, "betaal"),
        (Language::En, "pay"),
    ] {
        let slot = Slot::new(build(lang, "old", word));
        let snapshot = slot.snapshot().unwrap();
        assert!(slot.rollback().is_err());
        slot.install(build(lang, "new", word)).unwrap();
        assert_eq!(snapshot.index().1, "old/v1/1.0");
        assert_eq!(slot.snapshot().unwrap().index().1, "new/v1/1.0");
        slot.rollback().unwrap();
        assert!(std::sync::Arc::ptr_eq(&snapshot, &slot.snapshot().unwrap()));
        assert!(slot.rollback().is_err());
    }
}

#[test]
fn wrong_language_stale_index_and_schema_fail() {
    let slot = Slot::new(build(Language::Fa, "old", "پرداخت"));
    assert!(slot.install(build(Language::Nl, "new", "betaal")).is_err());
    let mut index = Index::new("other/v1/1.0").unwrap();
    index
        .insert("payment", "betaal", Embedding::new(&[1.; 512]).unwrap())
        .unwrap();
    let v = Versions {
        encoder: "current",
        tokenizer: "v1",
        schema: "1.0",
    };
    assert!(Pack::new(Language::Nl, v, index).is_err());
    assert!(Versions { schema: "2", ..v }.key().is_err());
    assert!(Versions {
        encoder: "x/y",
        ..v
    }
    .key()
    .is_err());
}
