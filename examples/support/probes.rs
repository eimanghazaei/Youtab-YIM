//! Human-authored translations. Braces mark a hidden word for the separate MLM probe.
pub const CASES: [(&str, bool, [&str; 3], [&str; 3]); 10] = [
    (
        "alarm_set",
        false,
        ["فردا", "morgen", "tomorrow"],
        [
            "برای فردا ساعت هفت صبح {زنگ} بگذار",
            "Zet morgen om zeven uur een {wekker} voor me",
            "Set an {alarm} for seven tomorrow morning please",
        ],
    ),
    (
        "iot_hue_lightoff",
        false,
        ["آشپزخانه", "keuken", "kitchen"],
        [
            "چراغ آشپزخانه رو لطفاً {خاموش} کن",
            "Doe het licht in de keuken even {uit}",
            "Please switch the kitchen lights {off} for me",
        ],
    ),
    (
        "iot_hue_lighton",
        true,
        ["اتاق خواب", "slaapkamer", "bedroom"],
        [
            "چراغ اتاق خواب رو {روشن} نکن",
            "Doe het licht in de slaapkamer niet {aan}",
            "Do not switch the bedroom light {on}",
        ],
    ),
    (
        "audio_volume_down",
        false,
        ["", "", ""],
        [
            "صدا رو یه کم {کم} کن لطفاً",
            "Zet het geluid een beetje {zachter} graag",
            "Turn the volume {down} just a little please",
        ],
    ),
    (
        "play_music",
        true,
        ["", "", ""],
        [
            "الان {موسیقی} پخش نکن لطفاً",
            "Speel nu alsjeblieft geen {muziek} af",
            "Please do not play {music} right now",
        ],
    ),
    (
        "weather_query",
        false,
        ["تهران", "teheran", "tehran"],
        [
            "فردا هوای تهران {چطور} میشه",
            "Wat wordt het {weer} morgen in Teheran",
            "What will the {weather} be like tomorrow in Tehran",
        ],
    ),
    (
        "transport_taxi",
        false,
        ["فرودگاه", "luchthaven", "airport"],
        [
            "واسه رفتن به فرودگاه یه {تاکسی} بگیر",
            "Bestel even een {taxi} naar de luchthaven",
            "Could you book a {taxi} to the airport for me",
        ],
    ),
    (
        "calendar_remove",
        true,
        ["جمعه", "vrijdag", "friday"],
        [
            "جلسه روز جمعه رو {حذف} نکن",
            "Verwijder mijn {afspraak} van vrijdag niet",
            "Do not {delete} my meeting on Friday",
        ],
    ),
    (
        "iot_coffee",
        false,
        ["", "", ""],
        [
            "لطفاً یه فنجون {قهوه} برام درست کن",
            "Zet even een kopje {koffie} voor me",
            "Please make me a cup of {coffee} now",
        ],
    ),
    (
        "general_joke",
        false,
        ["", "", ""],
        [
            "یه {لطیفه} کوتاه برام تعریف کن",
            "Vertel me eens een korte {grap}",
            "Tell me a short funny {joke} please",
        ],
    ),
];
