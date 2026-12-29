//! Checkpoint recovery smoke for the first full Section 4 run. No updates
//! are written and recovery cannot race the running optimizer's files.
use std::{
    fs::{symlink_metadata, File},
    io::{BufReader, Read},
    path::Path,
};
use yim::{
    mlm::{Encoder, Shape},
    unigram::Unigram,
};

fn digest(hex: &str) -> [u8; 32] {
    assert_eq!(hex.len(), 64);
    std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
}

fn artifact(suffix: &str, limit: u64) -> BufReader<File> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".local");
    let file = dir.join(format!("full-99a6690a79a80547{suffix}"));
    for path in [&dir, &file] {
        let md = symlink_metadata(path).unwrap();
        assert!(!md.is_symlink());
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            assert_eq!(md.file_attributes() & 0x400, 0);
        }
    }
    let input = File::open(file).unwrap();
    let md = input.metadata().unwrap();
    assert!(md.is_file() && md.len() <= limit);
    BufReader::new(input)
}

#[test]
#[ignore = "local run 99a6690a79a80547, optimizer step 32"]
fn full_run_restores_all_parameters_and_trilingual_states() {
    let id = digest("99a6690a79a8054733f833b68ad5ca9c0a7fdca35633f9a720d5b0a72d9b40ae");
    let checksum = digest("a2d9ddefacabf13d6709f8ecb5dafc8520a5e8b0d7142e90e8b158e5fb2ca8e1");
    let vocab_hash = digest("8dc07c77f535cc30d2712c8acb98912e67659ba42024762234c9ef605e1cc2ac");
    let mut raw = Vec::new();
    artifact(".vocab.json", 4 << 20)
        .take((4 << 20) + 1)
        .read_to_end(&mut raw)
        .unwrap();
    let vocab = Unigram::restore(&raw, vocab_hash).unwrap();
    assert_eq!(vocab.size(), 32768);
    let model = Encoder::resume(
        Shape::Section4,
        artifact("-000032.ckpt", 663896117),
        id,
        checksum,
    )
    .unwrap();
    assert_eq!(model.step(), 32);
    for text in [
        "گزارش فروش را تهیه کن",
        "Maak een verkooprapport",
        "Generate a sales report",
    ] {
        let ids: Vec<_> = vocab.encode(text).unwrap().iter().map(|t| t.id).collect();
        let states = model.encode(&ids).unwrap();
        assert_eq!(states.dim(), (ids.len(), 512));
        assert!(states.iter().all(|v| v.is_finite()));
    }
    assert_eq!(model.save(std::io::sink(), id).unwrap(), checksum);
}
