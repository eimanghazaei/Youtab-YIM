use serde_json::Value;
use std::{
    io::Write,
    process::{Command, Stdio},
};

fn invoke(input: &[u8]) -> std::process::Output {
    let mut process = Command::new(env!("CARGO_BIN_EXE_yim"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    process.stdin.take().unwrap().write_all(input).unwrap();
    process.wait_with_output().unwrap()
}

#[test]
fn cli_accepts_complete_and_ambiguous_documents() {
    for data in [
        include_str!("../examples/invoice.json"),
        include_str!("../examples/reminder.json"),
    ] {
        let out = invoke(data.as_bytes());
        assert!(out.status.success());
        let plan: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(plan["status"], "needs_clarification");
        assert_eq!(plan["unresolved"].as_array().unwrap().len(), 1);
        assert!(plan.get("authorized").is_none());
        assert_eq!(invoke(&out.stdout).stdout, out.stdout);
    }
}

#[test]
fn cli_rejects_missing_input_and_forgery_without_echo() {
    for input in ["{}", r#"{"private_marker":true,"authorized":true}"#, "{"] {
        let out = invoke(input.as_bytes());
        assert!(!out.status.success() && out.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&out.stderr).contains("private_marker"));
    }
}

#[test]
fn three_languages_round_trip() {
    for (lang, raw) in [
        ("fa", include_str!("../examples/payment-fa.json")),
        ("nl", include_str!("../examples/payment-nl.json")),
        ("en", include_str!("../examples/payment-en.json")),
    ] {
        let out = invoke(raw.as_bytes());
        let v: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["language"], lang);
        let op = &v["operations"][0];
        assert_eq!(op["parameters"]["amount"], "500.00");
        assert_eq!(op["constraints"]["prohibited"], true);
        assert_eq!(
            op["evidence"]["end"],
            v["request"]["source"]["text"].as_str().unwrap().len()
        );
        assert_eq!(invoke(&out.stdout).stdout, out.stdout);
    }
}
