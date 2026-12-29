use yim::{tensor::Matrix, training::Head};

fn close(a: f32, b: f64) {
    assert!((f64::from(a) - b).abs() < 2e-5, "{a} versus {b}")
}
#[test]
fn forward_and_both_gradients_match_independent_f64_reference() {
    let a = Matrix::new(2, 2, vec![1., 2., -3., 4.]).unwrap();
    let b = Matrix::new(2, 2, vec![2., 0., 1., -1.]).unwrap();
    let z = a.matmul(&b).unwrap();
    assert_eq!(z.data(), &[4., -2., -2., -4.]);
    let (loss, g) = z.cross_entropy(&[0, 1]).unwrap();
    let (da, db) = a.backward(&b, &g).unwrap();
    let mut x = [1., 2., -3., 4., 2., 0., 1., -1.];
    let objective = |x: [f64; 8]| {
        let logit = |i: usize, j: usize| x[i] * x[4 + j] + x[i + 1] * x[6 + j];
        ((logit(0, 1) - logit(0, 0)).exp().ln_1p() + (logit(2, 0) - logit(2, 1)).exp().ln_1p()) / 2.
    };
    close(loss, objective(x));
    for (i, &gradient) in da.data().iter().chain(db.data()).enumerate() {
        let base = x[i];
        let h = 1e-5;
        x[i] = base + h;
        let high = objective(x);
        x[i] = base - h;
        let low = objective(x);
        x[i] = base;
        close(gradient, (high - low) / (2. * h));
    }
}
#[test]
fn checkpoint_resume_matches_uninterrupted_optimizer() {
    let x = Matrix::new(2, 2, vec![1., 0., 0., 1.]).unwrap();
    let mut model = Head::new(2, 2, 42, "synthetic-v1", 0.1, 0.9).unwrap();
    let initial = model.train(&x, &[0, 1]).unwrap();
    let mut buffer = Vec::new();
    let hash = model.save(&mut buffer).unwrap();
    let mut copy = Head::resume(buffer.as_slice(), hash, "synthetic-v1").unwrap();
    assert!(Head::resume(buffer.as_slice(), hash, "different").is_err());
    buffer[0] ^= 1;
    assert!(Head::resume(buffer.as_slice(), hash, "synthetic-v1").is_err());
    let mut last = initial;
    for _ in 0..15 {
        last = model.train(&x, &[0, 1]).unwrap();
        copy.train(&x, &[0, 1]).unwrap();
    }
    println!("seed 42 loss {initial} -> {last}");
    assert!(last < initial);
    assert_eq!(model.position(), (16, 32));
    assert_eq!(model, copy);
    assert!(copy.train(&x, &[0, 2]).is_err());
    assert_eq!(model, copy);
}
#[test]
fn numerical_security_rejects_malformed_and_nonfinite_data() {
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(Matrix::new(1, 1, vec![x]).is_err())
    }
    assert!(Matrix::new(usize::MAX, 2, vec![]).is_err());
    assert!(serde_json::from_str::<Matrix>(r#"{"rows":1,"cols":3,"data":[1]}"#).is_err());
    let huge = Matrix::new(1, 1, vec![f32::MAX]).unwrap();
    assert!(huge.matmul(&huge).is_err());
    assert!(Head::new(1, 2, 1, "d", f32::NAN, 0.).is_err());
    assert!(Head::resume(&b""[..], [0; 32], "d").is_err());
    let (_, g) = Matrix::new(1, 2, vec![10000., 10000.])
        .unwrap()
        .cross_entropy(&[0])
        .unwrap();
    assert_eq!(g.data(), &[-0.5, 0.5]);
}
