use yim::{
    metrics::score,
    tensor::Matrix,
    text::{features, normalized, spans},
};

#[test]
fn byte_spans_preserve_original_text_and_numbers() {
    for s in [
        "می\u{200c}خواهم ۵۰۰ یورو",
        "betaal € 500,00",
        "don't pay 50.00 🧾",
    ] {
        let parts: Vec<_> = spans(s).unwrap().into_iter().map(|r| &s[r]).collect();
        assert_eq!(parts.concat(), s);
        assert!(features(s, true).unwrap().iter().all(|v| v.is_finite()));
    }
    assert_eq!(spans("می\u{200c}خواهم").unwrap().len(), 1);
    assert_eq!(normalized("كي"), "کی");
}
#[test]
fn reference_metrics_and_bad_inputs() {
    let x = Matrix::new(3, 2, vec![2., 1., 0., 1., 4., 0.]).unwrap();
    let m = score(&x, &[0, 1, 1]).unwrap();
    assert_eq!(m.confusion, vec![vec![1, 0], vec![1, 1]]);
    assert_eq!(m.macro_f1, 2. / 3.);
    assert_eq!(m.recall5, 1.);
    assert!(score(&x, &[]).is_err());
    assert!(score(&x, &[0, 1, 2]).is_err());
    assert!(features("   ", false).is_err());
    assert!(spans(&"a".repeat(65537)).is_err());
}
