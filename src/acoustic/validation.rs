//! Local FLEURS validation only. Never log utterances or use these for training.
use super::*;
use crate::{resources::read_verified, text::normalized};
use std::time::Instant;

const RECORDS: &str =
    "dev/3356833202229712046.wav 1f6f0eb5d616299ca145aaf6ca8bfa108ba5a6126a5883004091462a1ca0ffe6
dev/496357181534900012.wav 6c971f496cf6f26cabe8198bfc826bbfbfec55ae2dfedb4cb861bc88808a818d
dev/3895683266956799797.wav cd8e848ded049e6aaf94221865bfcc088f15aa6c97be8c7a61c17dc969e2a39d
dev/4463772782493290021.wav 104c2b7cdc1a09d866cb23720392ed68b123f9eb10d4ce789f43fdb7111e1535
dev/17090408619125597012.wav 2964569f96c44b9fa91abfa51898ff205834c755af8db84ed678a8d4696ad445
dev/5826659563243892598.wav b8cceebae7f3ce45e9caa2ad80e3064035c434b867844287d8a806077f50ea8a
dev/3426654844396527979.wav 8d0ce24edd6ed62425e048c14e4fdaf6d24aff4984e20224d8838ae04fe3588f
dev/18386448776494844761.wav f2057ac99aaed21799fc1e8734057f02d375555ac69c5e8b8693c0dca09ff6b3
dev/2218957654354806190.wav 92ba3e5c0601af454911345a834b04753d094e36c22b73f4551129298e8574af
dev/10686253278685371444.wav 1d510b75dc2ad229a6d666eebd32e5debd8ec7d1a08007b274104ce83c724749
dev/13672915038623330885.wav f979c548e38fd2596476974fa337f776d4ffbb09c257b03bbd172dec64e0c14a
dev/5642184601461536465.wav 4cf7c71d2f7f9d3412ceecdb71e012871486880aa2818ae4feda06877a2fd90b
dev/15158676295442294624.wav d9e7df4e15666b1f5ff61b0221c714a97e815392fbf3cbc7a79c737564f801bd
dev/16131823300806444840.wav 5edc6f643502d49f46438a222841e621071eb2f50a6016a1c21e3d1dcc5b0fb6
dev/4175831345558885921.wav 64b151ecf958fa661015de5d75d8a7e61586ef455a9f598954879c25aba1e977
dev/665062717314476757.wav 98b61e1160e1be968781fc647ab93c247337916495574d74a78a01f8ec0c6695
dev/3165540733904730243.wav 347228b0381efa21d8cb445be239ec3c7073b71af53ea4fb35d9112be2ddb430
dev/9882585482935912523.wav 00f6a306b630c1c73aa713ddf8155c51667877e6657cdb5bcdb0d21f50cef6e7
dev/771164859457517955.wav fbcc684385715671f36b8103812db1bd89aa1e980d098e34b576e86d98fd2f74
dev/4240392157002027036.wav 4d7888f738d81782ecda1740993a808fa36b599063f54394cba8e3e8264fd952
dev/14159953987327027140.wav 73e8490f8f7115d133b97d61c02aa3f3a06f7e67d7d584bb98008bd3ddbe4944
dev/12252827175552105583.wav 7ae89799ca5b8bd1699846018eacffe14c1bfcf4812ec352b9cbf4a8cf564c04
dev/8259791173436815888.wav e85aef051308d5afd533ce01d5c94baea3d9b785b0d0c57e64e3c183e1556b30
dev/16799907084202296752.wav c10600ab356dabd48f2eafb6c31993d17fb76b3393137de73b523afe6bfc4013";

fn words(text: &str) -> Vec<String> {
    normalized(text)
        .split(|c: char| !c.is_alphanumeric() && c != '\u{200c}')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn distance(reference: &[String], hyp: &[String]) -> usize {
    let mut row: Vec<_> = (0..=hyp.len()).collect();
    for (i, a) in reference.iter().enumerate() {
        let mut previous = i;
        row[0] = i + 1;
        for (j, b) in hyp.iter().enumerate() {
            let diagonal = previous + usize::from(a != b);
            previous = row[j + 1];
            row[j + 1] = diagonal.min(1 + previous.min(row[j]));
        }
    }
    row[hyp.len()]
}

fn pcm(bytes: &[u8]) -> Result<Vec<i16>> {
    if bytes.len() < 58
        || &bytes[..4] != b"RIFF"
        || &bytes[8..16] != b"WAVEfmt "
        || bytes[20..28] != [3, 0, 1, 0, 128, 62, 0, 0]
        || bytes[34] != 32
        || &bytes[50..54] != b"data"
        || bytes[54..58] != ((bytes.len() - 58) as u32).to_le_bytes()
        || !(bytes.len() - 58).is_multiple_of(4)
    {
        return Err("unsupported validation WAV");
    }
    bytes[58..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let v = f32::from_le_bytes(*b);
            if !v.is_finite() {
                return Err("invalid sample");
            }
            Ok((v * 32768.).round() as i16)
        })
        .collect()
}

#[test]
fn metric_and_wav_boundaries() {
    assert!(pcm(&[0; 57]).is_err());
    assert!(pcm(&[0; 58]).is_err());
    assert_eq!(distance(&words("كات، می‌روم"), &words("کات می‌روم!")), 0);
    assert_eq!(distance(&words("one two three"), &words("one four")), 2);
    assert_eq!(distance(&[], &words("a")), 1);
}

#[test]
#[ignore = "requires local original FP32 masters and FLEURS dev recordings"]
fn fleurs() -> Result<()> {
    let mut failed = false;
    for (idx, (locale, pack, hash)) in [
        (
            "fa_ir",
            "en-fa",
            "cac693cd94e40fa00dcffff99a684920d1ff15589f091f977f17a2b702938b12",
        ),
        (
            "en_us",
            "en-fa",
            "9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let recognizer = Recognizer::load()?;
        let mut short = recognizer.stream(Language::Persian);
        assert!(short.push(44100, &[0; 100]).is_err());
        assert!(short.preview()?.is_none());
        assert!(short.finish().is_err());
        assert!(recognizer
            .file(Language::English, 16000, &[0; 400])
            .is_err());
        let language = if idx == 0 {
            Language::Persian
        } else {
            Language::English
        };
        let dir = format!("evaluation/FLEURS/{locale}");
        let labels = read_verified(&format!("{dir}/dev.tsv"), 400000, hash)?;
        let tsv = std::str::from_utf8(&labels).map_err(|_| "tsv")?;
        for mode in [Context::File, Context::Chunked] {
            let mut errors = 0;
            let mut count = 0;
            let mut times = Vec::new();
            let mut seconds = 0.;
            for (i, row) in RECORDS.lines().skip(idx * 12).take(12).enumerate() {
                let (name, digest) = row.split_once(' ').ok_or("manifest")?;
                let data = read_verified(&format!("{dir}/{name}"), 2_000_000, digest)?;
                let audio = pcm(&data)?;
                let label = tsv
                    .lines()
                    .find(|line| line.split('\t').nth(1) == name.strip_prefix("dev/"))
                    .ok_or("label")?;
                let reference = words(label.split('\t').nth(3).ok_or("reference")?);
                let start = Instant::now();
                let transcript = if mode == Context::File {
                    recognizer.file(language, 16000, &audio)?
                } else {
                    let mut stream = recognizer.stream(language);
                    let mut prefix = Vec::new();
                    for (n, piece) in audio.chunks(733).enumerate() {
                        stream.push(16000, piece)?;
                        if n == 22 || n == 88 {
                            let partial = stream.preview()?.ok_or("missing preview")?;
                            assert!(partial.alignment.starts_with(&prefix));
                            prefix = partial.alignment;
                            assert!(stream.preview()?.is_none());
                        }
                    }
                    let out = stream.finish()?;
                    assert!(out.alignment.starts_with(&prefix));
                    out
                };
                times.push(start.elapsed().as_secs_f64());
                seconds += audio.len() as f64 / 16000.;
                let hyp = words(&transcript.text);
                let edits = distance(&reference, &hyp);
                errors += edits;
                count += reference.len();
                println!(
                    "{locale} {pack} {mode:?} n={} errors={edits}/{} hyp={} s={:.3}",
                    i + 1,
                    reference.len(),
                    hyp.len(),
                    times[i]
                );
            }
            times.sort_by(f64::total_cmp);
            assert_eq!(times.len(), 12);
            println!("TOTAL {locale} {pack} {mode:?} wer={errors}/{count} audio={seconds:.3} p95={:.3} elapsed={:.3}",times[11],times.iter().sum::<f64>());
            failed |= errors * 4 >= count;
        }
    }
    assert!(!failed, "development WER must remain below 25 percent");
    Ok(())
}

// Eight evenly spaced states from the independent FP32 reference. These
// are numerical regression checks, separate from the word error experiment.
#[test]
#[ignore = "requires local original FP32 masters and FLEURS dev recordings"]
fn reference_vectors() -> Result<()> {
    use crate::{audio::Frontend, checkpoint::load};
    for (pack, locale, language, index, oracle, count) in [
        (
            "fa",
            "fa_ir",
            Language::Persian,
            0,
            [
                -0.0037462036,
                -0.107500196,
                -0.0005774521,
                -0.053278945,
                -0.022610782,
                -0.028402578,
                0.017695446,
                0.0021760382,
            ],
            6,
        ),
        (
            "en-fa",
            "fa_ir",
            Language::Persian,
            0,
            [
                0.06001027,
                0.11898014,
                0.016524058,
                -0.2258436,
                0.010118474,
                0.025248239,
                -0.102062546,
                -0.031637188,
            ],
            49,
        ),
        (
            "en-fa",
            "en_us",
            Language::English,
            12,
            [
                0.0978355,
                0.028777093,
                0.07944932,
                -0.28078842,
                0.010209453,
                0.13691743,
                -0.10725813,
                -0.03411369,
            ],
            44,
        ),
    ] {
        let master = load(pack)?;
        let (file, digest) = RECORDS
            .lines()
            .nth(index)
            .and_then(|row| row.split_once(' '))
            .ok_or("manifest")?;
        let audio = pcm(&read_verified(
            &format!("evaluation/FLEURS/{locale}/{file}"),
            2_000_000,
            digest,
        )?)?;
        let mut f = Frontend::default();
        let mut frames = f.push(16000, &audio)?;
        frames.extend(f.finish()?);
        assert!(encode(&master, &frames[..15], language, Context::File).is_err());
        assert!(decode(&master, &[[f32::NAN; 512]], language).is_err());
        if pack == "fa" {
            assert!(encode(&master, &frames, Language::English, Context::File).is_err());
        }
        let states = encode(&master, &frames, language, Context::File)?;
        let values = states.as_flattened();
        for (i, expected) in oracle.into_iter().enumerate() {
            assert!((values[i * (values.len() - 1) / 7] - expected).abs() < 0.0005);
        }
        let out = decode(&master, &states, language)?;
        assert_eq!(out.alignment.len(), count);
        println!("{pack} {locale} values={} tokens={count}", values.len());
    }
    Ok(())
}
