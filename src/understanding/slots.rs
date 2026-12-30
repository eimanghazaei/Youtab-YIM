//! Predict non-overlapping values, retaining byte coordinates in the unmodified request.
use super::{evidence, Evidence, Word};

const TERMS:&[(&str,&str)]=&[
 ("date","today tomorrow yesterday tonight monday tuesday wednesday thursday friday saturday sunday weekend vandaag morgen overmorgen gisteren maandag dinsdag woensdag donderdag vrijdag zaterdag zondag امروز فردا دیروز پسفردا شنبه یکشنبه دوشنبه سهشنبه چهارشنبه پنجشنبه جمعه"),
 ("timeofday","morning afternoon evening night ochtend middag avond nacht صبح ظهر عصر شب"),
 ("house_place","kitchen bedroom bathroom garage hallway office garden lounge keuken slaapkamer badkamer woonkamer garage tuin kantoor gang آشپزخانه آشپزخونه پذیرایی حمام حیاط اتاق سالن پارکینگ"),
 ("color_type","blue green red orange yellow white pink purple black rood blauw groen geel wit roze paars قرمز سبز آبی زرد سفید صورتی بنفش"),
 ("transport_type","bus train taxi flight plane cab tram metro trein vlucht vliegtuig تاکسی اتوبوس قطار هواپیما مترو"),
 ("weather_descriptor","raining rain cloudy sunny cold hot snow snowy windy regen regenen zonnig koud warm bewolkt باران بارانی بارون برف برفی آفتابی ابری سرد گرم"),
 ("general_frequency","daily weekly monthly everyday dagelijks wekelijks روزانه هفتگی"),
 ("music_genre","pop rap jazz classical rock klassiek جاز رپ کلاسیک پاپ"),
 ("device_type","lights light lamp lamps bulb lampen licht چراغ چراغها لامپ"),
 ("media_type","music songs muziek آهنگ موسیقی موزیک"),
 ("event_name","appointment meeting conference dinner lunch vergadering afspraak جلسه ملاقات شام"),
 ("relation","mom mother dad father brother sister wife husband moeder vader vrouw broer zus مادر پدر خواهر برادر همسر"),
 ("coffee_type","espresso cappuccino latte اسپرسو لاته"),
];
fn category(k: &str) -> Option<&'static str> {
    TERMS
        .iter()
        .find(|(_, s)| s.split_whitespace().any(|v| v == k))
        .map(|p| p.0)
}
fn number(s: &str) -> bool {
    s.chars().all(|c| c.is_numeric() || c == ':')
        || matches!(
            s,
            "one"
                | "two"
                | "three"
                | "four"
                | "five"
                | "six"
                | "seven"
                | "eight"
                | "nine"
                | "ten"
                | "eleven"
                | "twelve"
                | "een"
                | "twee"
                | "drie"
                | "vier"
                | "vijf"
                | "zes"
                | "zeven"
                | "acht"
                | "negen"
                | "tien"
                | "elf"
                | "twaalf"
                | "یک"
                | "دو"
                | "سه"
                | "چهار"
                | "پنج"
                | "شش"
                | "هفت"
                | "هشت"
                | "نه"
                | "ده"
                | "یازده"
                | "دوازده"
        )
}
fn allowed(kind: &str, intent: &str) -> bool {
    match kind {
        "device_type" | "house_place" | "color_type" => intent.starts_with("iot_"),
        "transport_type" => intent.starts_with("transport_"),
        "weather_descriptor" => intent.starts_with("weather_"),
        "event_name" => intent.starts_with("calendar_"),
        "music_genre" | "media_type" => intent.starts_with("music_") || intent.starts_with("play_"),
        "coffee_type" => intent == "iot_coffee",
        _ => true,
    }
}
fn stop(s: &str) -> bool {
    category(s).is_some()
        || number(s)
        || matches!(
            s,
            "please"
                | "now"
                | "for"
                | "to"
                | "from"
                | "in"
                | "at"
                | "on"
                | "by"
                | "tomorrow"
                | "today"
                | "next"
                | "is"
                | "like"
                | "with"
                | "this"
                | "the"
                | "will"
                | "and"
                | "going"
                | "right"
                | "naar"
                | "van"
                | "op"
                | "om"
                | "te"
                | "nu"
                | "voor"
                | "de"
                | "het"
                | "alsjeblieft"
                | "alstublieft"
                | "worden"
                | "met"
                | "را"
                | "رو"
                | "به"
                | "از"
                | "تا"
                | "برای"
                | "ساعت"
                | "چطور"
                | "چطوره"
                | "چه"
                | "چگونه"
                | "چجوری"
                | "چند"
                | "هست"
                | "است"
                | "توی"
                | "در"
                | "لطفا"
                | "بگیر"
                | "بگو"
                | "میشه"
                | "خواهد"
                | "یه"
                | "یک"
                | "تاکسی"
                | "چیه"
        )
}
fn tail(w: &[Word], start: usize) -> usize {
    let mut end = start;
    while end < w.len() && end - start < 4 && !stop(&w[end].key) {
        end += 1;
    }
    end
}
pub(super) fn extract(text: &str, w: &[Word], intent: &str, context: bool) -> Vec<Evidence> {
    let mut out = vec![];
    let mut i = 0;
    while i < w.len() {
        let k = w[i].key.as_str();
        let next = w.get(i + 1).map_or("", |t| t.key.as_str());
        let prev = i.checked_sub(1).map_or("", |p| w[p].key.as_str());
        let mut end = i + 1;
        let mut kind = category(k);
        if context {
            if matches!(
                (k, next),
                ("اتاق", "خواب" | "نشیمن" | "پذیرایی")
                    | ("living" | "dining", "room")
                    | ("woon", "kamer")
            ) {
                kind = Some("house_place");
                end += 1;
            } else if matches!(
                k,
                "next" | "this" | "last" | "volgende" | "deze" | "هر" | "این"
            ) && (category(next) == Some("date")
                || matches!(next, "week" | "month" | "هفته" | "ماه"))
            {
                kind = Some("date");
                end += 1;
            } else if number(k)
                && (matches!(prev, "at" | "om" | "ساعت" | "for")
                    || k.contains(':')
                    || matches!(next, "am" | "pm" | "uur" | "صبح" | "شب" | "عصر"))
            {
                kind = Some("time");
                if matches!(next, "am" | "pm" | "uur" | "صبح" | "شب" | "عصر") {
                    end += 1;
                }
            } else if matches!(
                k,
                "airport" | "luchthaven" | "فرودگاه" | "station" | "ایستگاه"
            ) {
                kind = Some("place_name");
            } else if (intent.starts_with("weather_")
                || intent.starts_with("transport_")
                || intent.starts_with("datetime_"))
                && matches!(
                    prev,
                    "in" | "near"
                        | "at"
                        | "to"
                        | "from"
                        | "naar"
                        | "van"
                        | "te"
                        | "در"
                        | "توی"
                        | "هوای"
                        | "به"
                        | "از"
                        | "تا"
                )
                && !stop(k)
            {
                kind = Some("place_name");
                end = tail(w, i);
            } else if matches!(
                (k, next),
                ("new", "york") | ("san", "francisco") | ("لس", "آنجلس")
            ) {
                kind = Some("place_name");
                end += 1;
            } else if (intent.starts_with("play_") || intent.starts_with("email_"))
                && matches!(prev, "by" | "van" | "از" | "به" | "to")
                && !stop(k)
            {
                kind = Some(if intent.starts_with("email_") {
                    "person"
                } else {
                    "artist_name"
                });
                end = tail(w, i);
            }
        }
        if let Some(kind) = kind {
            if !context || allowed(kind, intent) {
                out.push(evidence(text, &w[i..end], kind));
            }
        }
        i = end;
    }
    out
}
