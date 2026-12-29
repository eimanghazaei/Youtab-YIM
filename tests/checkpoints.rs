use yim::checkpoint::load;
#[test]
fn no_fallback_or_user_paths() {
    for name in [
        "nl",
        "nl-sv-no-da-is-af",
        "fa/../en-fa",
        "model.dequantized.safetensors",
        "tinylid",
        "C:/tmp",
        "",
    ] {
        assert_eq!(load(name).err(), Some("original FP32 pack required"));
    }
}
#[test]
#[ignore = "requires local original FP32 masters and verified sidecars"]
fn local_original_masters() {
    for (name, count, rows) in [
        ("fa", (574, 64430689), 1056),
        ("en-fa", (790, 61729014), 2080),
    ] {
        let master = load(name).unwrap();
        assert_eq!(master.counts(), count);
        let table = master.tensor("decoder.embedding.weight").unwrap();
        assert_eq!(table.shape(), [rows, 512]);
        assert_eq!(table.values().len(), rows * 512);
        println!("{name} {count:?}");
    }
}
