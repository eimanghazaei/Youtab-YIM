//! Shared local-only FLEURS manifest, WAV decoder and edit distance.
use super::normalized;
type Result<T> = std::result::Result<T, &'static str>;
pub(super) const RECORDS: &str =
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

pub(super) fn words(text: &str) -> Vec<String> {
    normalized(text)
        .split(|c: char| !c.is_alphanumeric() && c != '\u{200c}')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

pub(super) fn distance(reference: &[String], hyp: &[String]) -> usize {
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

pub(super) fn pcm(bytes: &[u8]) -> Result<Vec<i16>> {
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
