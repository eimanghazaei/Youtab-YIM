use serde_json::{json, Value};
use yim::{cli::run, contract::SemanticIr, validate::validate};
fn check(v: Value) -> bool {
    serde_json::from_value::<SemanticIr>(v).is_ok_and(|ir| validate(&ir).is_ok())
}
fn invoice() -> Value {
    serde_json::from_str(include_str!("../examples/invoice.json")).unwrap()
}

#[test]
fn graph_and_catalog_are_closed() {
    for (path, value) in [
        ("/operations/0/intent", json!("shell.exec")),
        ("/operations/1/inputs/invoices/ref", json!("op_1.secret")),
        (
            "/operations/1/inputs/invoices/ref",
            json!("missing.results"),
        ),
        ("/operations/1/id", json!("op_1")),
        ("/operations/2/depends_on", json!(["op_1", "op_1"])),
        ("/operations/3/constraints/approval_required", json!(false)),
        ("/unresolved/0/operation", json!("absent")),
        ("/unresolved/0/field", json!("injected")),
        ("/dsl_version", json!("2.0")),
    ] {
        let mut v = invoice();
        *v.pointer_mut(path).unwrap() = value;
        assert!(!check(v), "{path}");
    }
}

#[test]
fn bound_inputs_reject_privileges_and_bad_money() {
    for value in [
        json!(500.00),
        json!("5e2"),
        json!("500.000"),
        json!("-1.00"),
        json!("NaN"),
    ] {
        let mut v: Value =
            serde_json::from_str(include_str!("../examples/payment-fa.json")).unwrap();
        v["entities"]["amount"] = value;
        assert!(run(v.to_string().as_bytes(), Vec::new()).is_err());
    }
    assert!(run(vec![32; 1048577].as_slice(), Vec::new()).is_err());
    let mut v = invoice();
    v["operations"][3]["constraints"]["authorized"] = true.into();
    assert!(!check(v));
}

#[test]
fn enforce_utf8_boundaries_and_audio_duration() {
    let mut bytes = Vec::new();
    run(
        include_bytes!("../examples/reminder.json").as_slice(),
        &mut bytes,
    )
    .unwrap();
    let mut v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["unresolved"][0]["field"], "am_or_pm");
    assert_eq!(v["operations"][0]["parameters"]["hour"], 5);
    v["operations"][0]["evidence"]["end"] = json!(1);
    assert!(!check(v.clone()));
    v["request"]["source"] = json!({"kind":"audio","sample_rate":16000,"samples":vec![0;160]});
    v["operations"][0]["evidence"] = json!({"unit":"milliseconds","start":0,"end":10});
    assert!(check(v.clone()));
    v["operations"][0]["evidence"]["end"] = 11.into();
    assert!(!check(v));
}
