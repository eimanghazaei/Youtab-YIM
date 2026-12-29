use yim::{contract::SemanticIr, validate::validate};
#[test]
fn invoice() {
    let mut p: SemanticIr = serde_json::from_str(include_str!("../examples/invoice.json")).unwrap();
    assert!(validate(&p).is_ok());
    assert!(p.operations[3].constraints.approval_required);
    p.operations[0].depends_on.push("op_4".into());
    assert!(validate(&p).is_err());
}
#[test]
fn preserve_prohibition_and_money() {
    for (lang, text) in [
        ("fa", "پرداخت نکن"),
        ("nl", "Betaal niet"),
        ("en", "Do not pay"),
    ] {
        let doc = serde_json::json!({"dsl_version":"1.0","language":lang,"status":"understood","operations":[{"id":"a","intent":"payment","parameters":{"amount":"500.00","currency":"EUR","source":text},"constraints":{"prohibited":true}}]});
        let p: SemanticIr = serde_json::from_value(doc).unwrap();
        validate(&p).unwrap();
        let v = serde_json::to_value(p).unwrap();
        assert_eq!(v["operations"][0]["constraints"]["prohibited"], true);
        assert_eq!(v["operations"][0]["parameters"]["amount"], "500.00");
    }
}
#[test]
fn reject_forged_grant_or_missing_data() {
    let mut v: serde_json::Value =
        serde_json::from_str(include_str!("../examples/invoice.json")).unwrap();
    v["status"] = "understood".into();
    assert!(validate(&serde_json::from_value(v.clone()).unwrap()).is_err());
    v["authorized"] = true.into();
    assert!(serde_json::from_value::<SemanticIr>(v).is_err());
}
