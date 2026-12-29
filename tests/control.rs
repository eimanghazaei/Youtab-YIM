use serde_json::{json, Value};
use yim::{
    compiler::{compile, Dsl},
    contract::SemanticIr,
    money::Money,
    receipt::Harness,
    retrieval::{Embedding, Index},
};

fn invoice() -> Value {
    let mut p: Value = serde_json::from_str(include_str!("../examples/invoice.json")).unwrap();
    let text="فاکتورهای پرداخت‌نشده ماه قبل را پیدا کن، مجموعشان را محاسبه کن، گزارش PDF بساز و تا وقتی تأیید نکردم برای مدیر ارسال نکن.";
    p["request"] = json!({"version":"1.0","language":"fa","source":{"kind":"text","text":text}});
    for op in p["operations"].as_array_mut().unwrap() {
        op["evidence"] = json!({"unit":"bytes","start":0,"end":text.len()});
    }
    p
}
fn checked(p: Value) -> Dsl {
    compile(serde_json::from_value::<SemanticIr>(p).unwrap()).unwrap()
}
fn resolved(name: &str) -> Value {
    let mut p = invoice();
    p["status"] = "understood".into();
    p["unresolved"] = json!([]);
    p["operations"][3]["parameters"]["recipient_identity"] = name.into();
    p
}
const ALLOW: &[&str] = &[
    "invoice.search",
    "finance.sum",
    "report.generate",
    "message.send",
];
#[test]
fn graph_requires_resolved_fields_and_checked_receipts() {
    let mut harness = Harness::new("tester", ALLOW).unwrap();
    assert!(harness.approve(&checked(invoice()), "op_4", 100).is_err());
    let mut data = resolved("recipient-A");
    data["operations"].as_array_mut().unwrap().reverse();
    let dsl = checked(data);
    assert_eq!(dsl.plan().operations[0].id, "op_1");
    let send = harness.approve(&dsl, "op_4", 100).unwrap();
    assert!(harness.record(&dsl, &send, 1).is_err());
    assert!(harness.lookup("op_4").is_none());
    for id in ["op_1", "op_2", "op_3"] {
        let approval = harness.approve(&dsl, id, 100).unwrap();
        harness.record(&dsl, &approval, 1).unwrap();
    }
    assert!(harness
        .record(&checked(resolved("recipient-B")), &send, 1)
        .is_err());
    assert!(harness.record(&dsl, &send, 100).is_err());
    let first = harness.record(&dsl, &send, 2).unwrap();
    assert_eq!(first.sequence, 4);
    assert_eq!(harness.lookup("op_4"), Some(first));
    assert_eq!(harness.record(&dsl, &send, 3).unwrap(), first);
}
#[test]
fn denied_cancelled_cross_user_and_forbidden_plans_are_inert() {
    let plan = checked(resolved("A"));
    let mut h = Harness::new("tester", ALLOW).unwrap();
    let mut other = Harness::new("other", ALLOW).unwrap();
    let a = h.approve(&plan, "op_1", 10).unwrap();
    assert!(other.record(&plan, &a, 1).is_err());
    assert!(Harness::new("tester", &[])
        .unwrap()
        .record(&plan, &a, 1)
        .is_err());
    h.cancel("op_1").unwrap();
    assert!(h.record(&plan, &a, 1).is_err());
    let p = include_str!("../examples/payment-en.json");
    let negated =
        compile(yim::compiler::annotate(serde_json::from_str(p).unwrap()).unwrap()).unwrap();
    assert!(Harness::new("tester", &["payment"])
        .unwrap()
        .approve(&negated, "op_1", 99)
        .is_err());
    let mut cycle = invoice();
    cycle["operations"][0]["depends_on"] = json!(["op_4"]);
    assert!(compile(serde_json::from_value(cycle).unwrap()).is_err());
}
#[test]
fn exact_amounts_mixed_currency_and_overflow() {
    let eur = |v: &str| Money::parse(v, "EUR").unwrap();
    assert_eq!(eur("0.10").checked_add(&eur("0.20")).unwrap().minor(), 30);
    assert!(eur("1.00")
        .checked_add(&Money::parse("1.00", "USD").unwrap())
        .is_err());
    let mut n = eur("9999999999999999.99");
    for _ in 0..4 {
        n = n.checked_add(&n).unwrap()
    }
    assert!(n.checked_add(&n).is_err());
    assert!(Money::parse("0.001", "EUR").is_err());
}
fn one_hot(i: usize) -> Embedding {
    let mut v = [0.; 512];
    v[i] = 1.;
    Embedding::new(&v).unwrap()
}
#[test]
fn multilingual_rank_fusion_and_unknown_query() {
    let mut index = Index::new("e1/t1/v1").unwrap();
    let documents = [
        "pay invoice betaal پرداخت",
        "check invoice controleer بررسی",
        "generate report rapport گزارش",
        "send report stuur ارسال",
        "create reminder herinner یادآوری",
        "sum total totaal جمع",
    ];
    for (i, d) in documents.iter().enumerate() {
        index.insert(&format!("cap.{i}"), d, one_hot(i)).unwrap()
    }
    for text in ["check", "controleer", "بررسی"] {
        let results = index.search("e1/t1/v1", text, &one_hot(1)).unwrap();
        assert_eq!(results[0].id, "cap.1");
        assert!(results[0].lexical > 0.);
    }
    assert!(index
        .search("e1/t1/v1", "unknown", &one_hot(9))
        .unwrap()
        .is_empty());
    assert!(index.search("e2/t1/v1", "send", &one_hot(3)).is_err());
    assert!(index.insert("cap.1", "other", one_hot(2)).is_err());
    assert!(Embedding::new(&[0.; 512]).is_err());
    assert!(Embedding::new(&[f32::NAN; 512]).is_err());
    let fused = one_hot(0).fuse(&one_hot(1)).unwrap();
    assert!((fused.cosine(&one_hot(1)) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
}
