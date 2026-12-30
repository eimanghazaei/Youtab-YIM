//! The strings below are semantic labels, never capability names.
use super::{has, Hypothesis, Language, Word};

pub(super) fn rank(w: &[Word], lang: Language, context: bool) -> (Vec<Hypothesis>, bool) {
    let any = |s| has(w, s);
    let light=any("light lights bulb bulbs lamp lamps verlichting licht lichten lampen lichtjes چراغ چراغها لامپ لامپها نور روشنایی");
    let off = any("off out uit uitschakelen خاموش ببند");
    let on = any("on aan inschakelen روشن");
    let low=any("decrease down reduce lower dim dimmer softer quieter zachter lager minder dimmen dim کم کمتر کاهش پایین آروم");
    let high=any("up raise increase higher brighter louder harder hoger helderder meer بلند زیاد بیشتر بالا افزایش");
    let clear=any("remove delete cancel erase clear disable dismiss forget wis wissen schrap verwijder afzeggen annuleren annuleer لغو حذف پاک کنسل بردار");
    let set=any("set add make schedule create put arrange wake book start plan zet maak plannen stel wekken voeg plaats بگذار بذار بزار بیدار تنظیم اضافه بساز قرار ثبت بزن یادآوری");
    let ask=any("when what when's what's is are have do show list which check tell hoe wanneer wat welke toon heb staan bekijk چیست چیه کی چند چه آیا چک بررسی دارم نشون نشان");
    let query=any("when which when's what's what show check hoe wanneer wat welke toon bekijk چیست چیه کی چند چه آیا چک بررسی دارم نشون نشان");
    let weather=any("weather rain raining rainy umbrella forecast temperature snow snowy sunny cloudy wind warm cold hot weer weerbericht weersverwachting regent regen regenen temperatuur paraplu zonnig koud weerbericht هوا هوای آبوهوا باران بارون بارانی بارونی برف دما چتر آفتابی بارندگی");
    let alarm =
        any("alarm alarms wake wakeup wekker wekkers wekken زنگ ساعتزنگدار هشدار بیدار آلارم");
    let calendar=any("calendar schedule scheduled appointment appointments meeting meetings event events agenda afspraak afspraken vergadering evenement kalender جلسه جلسات ملاقات رویداد برنامه تقویم قرار کنفرانس");
    let music = any(
        "music song songs track tunes album muziek lied liedje nummer آهنگ اهنگ موسیقی موزیک ترانه",
    );
    let volume=any("audio volume noise sound mute unmute quieter louder silent geluid zachter harder stil dempen صدا صدای صداشو ساکت سکوت ولوم");
    let taxi = any("taxi cab uber ride تاکسی اسنپ");
    let ticket =
        any("ticket tickets flight flights vliegkaartje kaartje kaartjes vlucht بلیط بلیت پرواز");
    let traffic = any("traffic jam congestion verkeer file ترافیک ترافیکه");
    let transit=any("train trains station bus buses airport directions arrive departure get route trein treinen bushalte luchthaven vertrekken اتوبوس قطار فرودگاه ایستگاه مسیر");
    let clock = any("time date day clock timezone tijd datum dag laat ساعت تاریخ روز چندمه چنده");
    let money=any("pay payment payments paid transfer usd gbp euro euros eur دلار مبلغ واریز پرداخت بپرداز بپردازید نپرداز نپردازید پول یورو betaal betaling overmaken overboeking betaald € $ £");
    let modify = any(
        "change modify update adjust replace wijzig verander pas aanpassen تغییر اصلاح عوض ویرایش",
    );
    let status=any("check status verify show confirm paid received controleer bekijk betaald وضعیت بررسی چک رسید شده شد");
    let mut candidates = Vec::new();
    let mut score = |id: &str, trigger: bool, base: f32, bonus: f32| {
        if trigger {
            candidates.push((id.to_string(), base + if context { bonus } else { 0. }));
        }
    };
    // A modifier without a compatible object must not select a device.
    score(
        "iot_hue_lightoff",
        light || off,
        1.,
        if light && off { 7. } else { 0. },
    );
    score(
        "iot_hue_lighton",
        light || on,
        1.,
        if light && on { 7. } else { 0. },
    );
    score("iot_hue_lightup", light, 1., if high { 7. } else { 0. });
    score(
        "iot_hue_lightdim",
        light || any("dim dimmen"),
        1.,
        if low || any("dim dimmen") { 7. } else { 0. },
    );
    score(
        "iot_hue_lightchange",
        light || any("color colour kleur رنگ"),
        1.,
        if any("color colour kleur رنگ red green blue قرمز سبز آبی rood groen blauw") {
            7.
        } else {
            0.
        },
    );
    score(
        "iot_coffee",
        any("coffee espresso cappuccino koffie قهوه اسپرسو"),
        5.,
        0.,
    );
    score(
        "iot_cleaning",
        any("clean vacuum hoover robot stofzuigen stofzuiger schoonmaken جارو نظافت تمیز"),
        5.,
        0.,
    );
    score(
        "iot_wemo_on",
        any("plug socket stekker stopcontact پریز"),
        2.,
        if on { 5. } else { 0. },
    );
    score(
        "iot_wemo_off",
        any("plug socket stekker stopcontact پریز"),
        2.,
        if off { 5. } else { 0. },
    );
    score(
        "audio_volume_up",
        volume || high,
        1.,
        if volume && high { 6. } else { 0. },
    );
    score(
        "audio_volume_down",
        volume || low,
        1.,
        if volume && low { 6. } else { 0. },
    );
    score(
        "audio_volume_mute",
        volume,
        2.,
        if off || any("mute silent silence quiet stop demp dempen stil ساکت سکوت قطع") {
            5.
        } else {
            0.
        },
    );
    score(
        "audio_volume_other",
        volume,
        1.,
        if any("unmute resume بازگردان") {
            6.
        } else {
            0.
        },
    );
    for (prefix, object) in [("alarm", alarm), ("calendar", calendar)] {
        let add = set || any("remind reminder یادم herinner");
        score(
            &format!("{prefix}_set"),
            object,
            2.,
            if add && !query { 4. } else { 0. },
        );
        score(
            &format!("{prefix}_remove"),
            object,
            1.,
            if clear { 8. } else { 0. },
        );
        score(
            &format!("{prefix}_query"),
            object,
            2.,
            if ask && (!add || query) { 4. } else { 0. },
        );
    }
    score("weather_query", weather, 6., 1.);
    score("transport_taxi", taxi, 6., 2.);
    score("transport_ticket", ticket, 5., if set { 2. } else { 0. });
    score("transport_traffic", traffic, 6., 1.);
    score("transport_query", transit, 3., 0.);
    score(
        "datetime_convert",
        clock && any("zone utc gmt tijdzone convert تبدیل منطقه"),
        4.,
        2.,
    );
    score("datetime_query", clock, 2., if ask { 1. } else { 0. });
    score(
        "play_music",
        music,
        3.,
        if any("play listen hear speel luisteren af پخش گوش بذار بگذار") {
            4.
        } else {
            0.
        },
    );
    score("music_query", music && query, 4., 1.);
    score(
        "music_dislikeness",
        music && any("hate dislike بد متنفر hekel"),
        5.,
        0.,
    );
    score(
        "music_likeness",
        music && any("love like دوست leuk"),
        4.,
        0.,
    );
    score(
        "music_settings",
        music && any("shuffle repeat herhaal تکرار"),
        6.,
        0.,
    );
    for (id, s) in [
        ("general_greet", "hello hi morning hey hoi hallo سلام درود"),
        (
            "general_joke",
            "joke jokes funny laugh grap grapje mop mopje لطیفه جوک شوخی بخندون بامزه",
        ),
        ("play_radio", "radio رادیو"),
        ("play_game", "game games spel spelletje بازی"),
        ("play_audiobook", "audiobook audiobooks luisterboek صوتی"),
        ("play_podcasts", "podcast podcasts پادکست"),
        ("news_query", "news nieuws اخبار خبر"),
        ("lists_remove", "list lijst لیست فهرست"),
        ("email_query", "mail email emails inbox ایمیل نامه"),
    ] {
        score(
            id,
            any(s),
            if id == "lists_remove" { 1. } else { 4. },
            if id == "lists_remove" && clear {
                6.
            } else {
                0.
            },
        );
    }
    let list = any("list lijst لیست فهرست");
    score("lists_query", list, 2., if ask { 3. } else { 0. });
    score("lists_createoradd", list, 1., if set { 6. } else { 0. });
    score(
        "email_sendemail",
        any("mail email ایمیل نامه") && any("send stuur ارسال بفرست"),
        5.,
        2.,
    );
    score("payment.check", money && status, 6., 1.);
    score("payment.modify", money && modify, 6., 2.);
    score("payment.make",money&&any("pay send transfer remit betaal overmaken maak پرداخت بپرداز نپرداز بپردازید نپردازید واریز بفرست"),5.,0.);
    // Dutch 'weer' also means 'again'.
    if lang == Language::Nl && candidates.len() > 1 && any("weer") && any("speel zet doe") {
        candidates.retain(|p| p.0 != "weather_query");
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let top = candidates.first().map_or(0., |p| p.1);
    let conflict = top < 2.
        || candidates.get(1).is_some_and(|p| p.1 == top)
        || (light && off && on)
        || (volume && high && low)
        || (money && modify && status);
    let total = 1. + candidates.iter().map(|p| p.1).sum::<f32>();
    let rank = candidates
        .into_iter()
        .take(5)
        .map(|(intent, s)| Hypothesis {
            intent,
            confidence: s / total,
        })
        .collect();
    (rank, conflict)
}
