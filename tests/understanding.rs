use yim::contract::Language::{self, *};
use yim::understanding::{understand, Mode::Context};
fn intent(s: &str, l: Language) -> Option<String> {
    let f = understand(s, l, Context).unwrap();
    assert_eq!(f.len(), 1);
    f[0].intent().map(String::from)
}

#[test]
fn payment_near_matches_are_inert_and_preserve_decimal_spans() {
    for (lang, make, check, modify, value) in [
        (
            En,
            "Transfer 81.75 euros",
            "Verify the payment of 81.75 euros",
            "Change the payment to 81.75 euros",
            "81.75",
        ),
        (
            Nl,
            "Betaal 81,75 euro",
            "Controleer de betaling van 81,75 euro",
            "Wijzig het bedrag naar 81,75 euro",
            "81,75",
        ),
        (
            Fa,
            "۸۱٫۷۵ یورو بپرداز",
            "وضعیت پرداخت ۸۱٫۷۵ یورو را بررسی کن",
            "مبلغ را به ۸۱٫۷۵ یورو تغییر بده",
            "۸۱٫۷۵",
        ),
    ] {
        for (s, id) in [
            (make, "payment.make"),
            (check, "payment.check"),
            (modify, "payment.modify"),
        ] {
            let f = understand(s, lang, Context).unwrap();
            assert_eq!(f[0].intent(), Some(id));
            let amount = &f[0].details[0];
            assert_eq!(amount.kind, "amount");
            assert_eq!(&s[amount.start..amount.end], value);
            assert_eq!(amount.raw, value);
        }
    }
    for bad in [
        "pay now",
        "pay -40 euros",
        "pay 1,000 euros",
        "pay 12 euros and 19 dollars",
        "pay 25 dollars and euros",
    ] {
        assert!(intent(bad, En).is_none());
    }
}
#[test]
fn distinguish_state_brightness_and_scoped_prohibition() {
    for (l, s) in [
        (Fa, "چراغ راهرو را روشن نکن ولی صدای رادیو را کم کن"),
        (Nl, "Zet de lamp niet aan maar zet het volume lager"),
        (En, "Don't turn on the lamp but lower the volume"),
    ] {
        let f = understand(s, l, Context).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].intent(), Some("iot_hue_lighton"));
        assert_eq!(f[0].prohibitions.len(), 1);
        assert_eq!(f[1].intent(), Some("audio_volume_down"));
        assert!(f[1].prohibitions.is_empty());
        for p in f {
            assert_eq!(&s[p.clause.start..p.clause.end], p.clause.raw);
        }
    }
    assert_eq!(
        intent("dim the lights", En).as_deref(),
        Some("iot_hue_lightdim")
    );
    assert!(intent("turn the lamp on or off", En).is_none());
    assert!(understand("ساعت نه بیدارم کن", Fa, Context).unwrap()[0]
        .prohibitions
        .is_empty());
}
#[test]
fn novel_names_multi_slots_and_rejection() {
    for (l, s, name) in [
        (
            En,
            "What is the weather in North Abingdon tomorrow?",
            "North Abingdon",
        ),
        (Nl, "Weer in Den Helder morgen", "Den Helder"),
        (Fa, "هوای بندر عباس فردا چطوره؟", "بندر عباس"),
    ] {
        let f = understand(s, l, Context).unwrap();
        assert!(f[0]
            .details
            .iter()
            .any(|d| d.kind == "place_name" && d.raw == name));
        assert!(f[0].details.iter().any(|d| d.kind == "date"));
    }
    for s in [
        "",
        "  ",
        "a\u{202e}pay",
        "foo\0bar",
        &"a ".repeat(129),
        &"x".repeat(4097),
        &"go;".repeat(12),
    ] {
        assert!(understand(s, En, Context).is_err());
    }
    assert!(intent("unrecognized string", En).is_none());
}
