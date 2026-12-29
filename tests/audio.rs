use yim::audio::Frontend;
#[test]
fn file_and_ragged_streams_match() {
    let pcm: Vec<_> = (0..16000)
        .map(|i| (12000. * (std::f32::consts::TAU * 1000. * i as f32 / 16000.).sin()) as i16)
        .collect();
    let mut file = Frontend::default();
    let mut frames = file.push(16000, &pcm).unwrap();
    frames.extend(file.finish().unwrap());
    assert_eq!(frames.len(), 100);
    let mut live = Frontend::default();
    let mut stream = Vec::new();
    for piece in pcm.chunks(73) {
        stream.extend(live.push(16000, piece).unwrap())
    }
    stream.extend(live.finish().unwrap());
    assert_eq!(frames, stream);
    let frame = frames[42];
    let peak = frame
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert!((27..=30).contains(&peak));
}
#[test]
fn short_audio_and_boundary_security() {
    let mut front = Frontend::default();
    assert!(front.push(44100, &[0; 280]).is_err());
    assert!(front.push(16000, &vec![0; 480001]).is_err());
    assert!(front.push(16000, &[0; 79]).unwrap().is_empty());
    assert!(front.finish().is_err());
    let mut front = Frontend::default();
    assert!(front.push(16000, &[0; 279]).unwrap().is_empty());
    assert_eq!(
        front.push(16000, &[0]).unwrap(),
        vec![[f32::EPSILON.ln(); 80]]
    );
    assert_eq!(front.finish().unwrap().len(), 1);
}
#[test]
#[ignore = "uses the two local FP32 masters"]
fn real_decoder_and_joiner_smoke() {
    use yim::{
        checkpoint::load,
        speech::{join, predict},
    };
    for (name, width, size) in [("fa", 6, 1056), ("en-fa", 2, 2080)] {
        let master = load(name).unwrap();
        let mut context = vec![None; width];
        assert!(predict(&master, &context[..1]).is_err());
        context[width - 1] = Some(size);
        assert!(predict(&master, &context).is_err());
        context[width - 1] = Some(0);
        let first = predict(&master, &context).unwrap();
        assert_eq!(first.len(), 512);
        assert!(join(&master, &[f32::NAN; 512], &first).is_err());
        let logits = join(&master, &[0.; 512], &first).unwrap();
        assert_eq!(logits.tokens.len(), size);
        assert_eq!(
            logits.durations.map(|d| d.len()),
            if name == "fa" { Some(5) } else { None }
        );
        context[width - 1] = Some(42);
        let next = predict(&master, &context).unwrap();
        assert_ne!(first, next);
        assert_ne!(
            logits.tokens,
            join(&master, &[0.; 512], &next).unwrap().tokens
        );
        println!("{name} predictor {}, token scores {size}", first.len());
    }
}
