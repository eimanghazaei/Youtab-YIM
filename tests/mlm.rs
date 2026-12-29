use yim::mlm::{Encoder, Sample, Shape};

#[test]
fn rejects_bad_batches_and_replays_the_next_update() {
    let mut model = Encoder::new(Shape::Pilot, 42);
    assert!(model.encode(&[]).is_err());
    assert!(model.encode(&[4096]).is_err());
    assert!(model.encode(&[256]).is_err());
    assert!(model.encode(&[1; 2049]).is_err());
    let seq = vec![320, 42, 1100, 12, 510];
    for positions in [vec![], vec![5], vec![2, 2], vec![3, 1]] {
        assert!(model
            .batch(
                &[Sample {
                    ids: seq.clone(),
                    positions
                }],
                true
            )
            .is_err());
    }
    assert_eq!(model.step(), 0);
    let sample = [Sample {
        ids: seq.clone(),
        positions: vec![2],
    }];
    let begin = model.encode(&seq).unwrap();
    let mut changed = seq.clone();
    changed[4] += 1;
    assert_ne!(begin.row(0), model.encode(&changed).unwrap().row(0));
    let before = model.batch(&sample, false).unwrap().loss;
    let stats = model.batch(&sample, true).unwrap();
    assert!(stats.gradient.unwrap() > 0.);
    assert!(model.batch(&sample, false).unwrap().loss < before);
    assert_eq!(model.step(), 1);
    let mut bytes = Vec::new();
    let digest = model.save(&mut bytes, [7; 32]).unwrap();
    assert!(Encoder::resume(Shape::Pilot, &bytes[..], [0; 32], digest).is_err());
    assert!(Encoder::resume(Shape::Section4, &bytes[..], [7; 32], digest).is_err());
    assert!(Encoder::resume(Shape::Pilot, &bytes[..60], [7; 32], digest).is_err());
    let mut resumed = Encoder::resume(Shape::Pilot, &bytes[..], [7; 32], digest).unwrap();
    bytes[53] ^= 1;
    assert!(Encoder::resume(Shape::Pilot, &bytes[..], [7; 32], digest).is_err());
    model.batch(&sample, true).unwrap();
    resumed.batch(&sample, true).unwrap();
    assert_eq!(model.encode(&seq).unwrap(), resumed.encode(&seq).unwrap());
    assert_eq!(
        model.save(std::io::sink(), [7; 32]),
        resumed.save(std::io::sink(), [7; 32])
    );
}

#[test]
#[ignore = "full section 4.1 CPU memory smoke"]
fn target_dimensions() {
    let model = Encoder::new(Shape::Section4, 42);
    let states = model.encode(&[32767, 321, 58, 22]).unwrap();
    assert_eq!(states.dim(), (4, 512));
    assert_ne!(states.row(0), states.row(3));
}
