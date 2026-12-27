//! Needs the real weights: `cargo test --release -- --ignored`

use cherrin::{container::Container, model::Model};

/// Splitting tokens between calls differently must not change the logits at all.
#[test]
#[ignore = "needs the model file"]
fn batches_match_single_tokens() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let tokens: Vec<u32> = (0..24).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let run = |size: usize| {
        let mut session = model.session();
        let mut logits = None;
        for batch in tokens.chunks(size) {
            logits = model.forward(&mut session, batch, true).unwrap();
        }
        logits.unwrap()
    };
    let single = run(1);
    assert!(single.iter().all(|x| x.is_finite()));
    assert!(single == run(7), "batches of 7 differ");
    assert!(single == run(24), "one batch differs");
}

/// The same, where the sliding window starts dropping tokens.
#[test]
#[ignore = "needs the model file"]
fn batches_match_across_the_window_edge() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let tokens: Vec<u32> = (0..1048).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let (before, across) = tokens.split_at(1008);
    let mut session = model.session();
    for batch in before.chunks(64) {
        model.forward(&mut session, batch, false).unwrap();
    }
    let batched = model.forward_all(&mut session.clone(), across).unwrap();
    let single = across
        .iter()
        .map(|&t| model.forward(&mut session, &[t], true).unwrap().unwrap());
    assert!(batched == single.collect::<Vec<_>>());
}

/// Reading guesses along and undoing the wrong ones leaves no trace.
#[test]
#[ignore = "needs the model file"]
fn undone_tokens_leave_no_trace() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let tokens: Vec<u32> = (0..12).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let mut plain = model.session();
    let want = model.forward_all(&mut plain, &tokens).unwrap();

    let mut session = model.session();
    let mut got = model.forward_all(&mut session, &tokens[..4]).unwrap();
    // Token 4 with three wrong guesses, all undone. Then token 5 with wrong guesses after two right ones.
    for (first, right, wrong) in [(4, 0, 3), (5, 2, 5), (8, 3, 1)] {
        let guesses = (0..wrong).map(|i| 1000 + i as u32);
        let batch: Vec<u32> = tokens[first..=first + right].iter().copied().chain(guesses).collect();
        let logits = model.forward_all(&mut session, &batch).unwrap();
        model.undo(&mut session, wrong);
        got.extend(logits.into_iter().take(right + 1));
        assert_eq!(session.position(), first + right + 1);
    }
    assert!(got == want);
}

/// Replies must be the same with the draft model: Neutrino-2 checks every guess.
#[test]
#[ignore = "needs the model file and the draft model"]
fn drafts_change_nothing() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let path = cherrin::models::find_draft();
    if !path.exists() {
        println!("skipped: {} is missing", path.display());
        return;
    }
    let d = Container::open(&path).unwrap();
    let (plain, drafted) = (Model::load(&c).unwrap(), Model::with_draft(&c, Some(&d)).unwrap());
    let tokenizer = tokenizers::Tokenizer::from_file(cherrin::models::find_tokenizer()).unwrap();
    let text = "The first ten square numbers are 1, 4, 9,";
    let prompt = tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let best = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    // Every token's logits, so that nothing hides behind the same choice.
    let mut session = plain.session();
    let mut want = vec![plain.forward(&mut session, &prompt, true).unwrap().unwrap()];
    for _ in 0..40 {
        let token = best(want.last().unwrap());
        want.push(plain.forward(&mut session, &[token], true).unwrap().unwrap());
    }
    assert!(
        plain.draft(&mut session, 5, 6, 0.0).unwrap().is_none(),
        "guessed without a draft model"
    );

    let mut session = drafted.session();
    let (mut got, mut steps) = (vec![drafted.forward(&mut session, &prompt, true).unwrap().unwrap()], 0);
    while got.len() < want.len() {
        let token = best(got.last().unwrap());
        // Unlikely guesses too, so that some are wrong.
        let guesses = drafted.draft(&mut session, token, 6, 0.0).unwrap().unwrap();
        let logits = drafted
            .forward_all(&mut session, &[&[token], &guesses[..]].concat())
            .unwrap();
        let right = cherrin::guess::check(&guesses, &logits, best).len();
        drafted.undo(&mut session, logits.len() - right);
        got.extend(logits.into_iter().take(right));
        steps += 1;
    }
    assert!(got[..want.len()] == want, "guessing changed the reply");
    println!("40 tokens in {steps} steps");
    assert!(steps < 25, "guesses are hardly ever right");
}
