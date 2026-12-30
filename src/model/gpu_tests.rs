//! Tests for either GPU version.

use super::{pieces::PIECE, *};

/// Reusing cache entries must give exactly the same results as keeping every token.
#[test]
#[ignore = "needs the model file and a GPU"]
fn cache_reuse_changes_nothing() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let mut gpu = GpuModel::new(&c, &model).unwrap();
    for format in KvFormat::ALL {
        gpu.kv_format = format;
        println!("{format:?}");
        let tokens: Vec<u32> = (0..40).map(|i| (i * i * 7919 + 13) % 200_000).collect();
        let run = |window: usize, ring: usize| {
            let mut session = gpu.session_with(tokens.len(), window, ring, gpu.kv_format).unwrap();
            gpu.forward_in(&mut session, &tokens, 5, true).unwrap().unwrap()
        };
        let reused = run(12, 16);
        assert!(reused == run(12, 40), "reusing entries changed the result");
        assert!(reused != run(40, 40), "the window had no effect");
    }
}

/// Full layers stretch queries after 8,192 tokens. Lowering that shows it on a short text.
#[test]
#[ignore = "needs the model file and a GPU"]
fn log_scaling_matches_cpu() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let mut model = Model::load(&c).unwrap();
    let tokens: Vec<u32> = (0..24).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let logits = |model: &Model, batch: usize| {
        let gpu = GpuModel::new(&c, model).unwrap();
        let mut session = gpu.session(tokens.len()).unwrap();
        gpu.forward_in(&mut session, &tokens, batch, true).unwrap().unwrap()
    };
    let unscaled = logits(&model, 64);
    for layer in model.layers.iter_mut().filter(|l| l.full) {
        layer.log_scale_floor = 2.0;
    }
    let scaled = logits(&model, 64);
    assert!(scaled != unscaled, "scaling had no effect");
    assert!(scaled == logits(&model, 1), "each token of a batch needs its own scale");
    let gpu = GpuModel::new(&c, &model).unwrap();
    for (t, token) in gpu.compare_with_cpu(&tokens).unwrap().iter().enumerate() {
        for (run, d) in token.layers.iter().chain([&token.logits]).enumerate() {
            // Written so that NaN fails too.
            assert!(*d < 0.03, "token {t}, layer run {run}: {d}");
        }
    }
}

/// The same, when full layers read several chunks of earlier tokens.
#[test]
#[ignore = "needs the model file and a GPU"]
fn batches_match_across_chunks() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let mut gpu = GpuModel::new(&c, &model).unwrap();
    for format in KvFormat::ALL {
        gpu.kv_format = format;
        println!("{format:?}");
        let tokens: Vec<u32> = (0..2 * CHUNK_KEYS as u32 + 14)
            .map(|i| (i * i * 7919 + 13) % 200_000)
            .collect();
        let run = |batch: usize, singles: usize| {
            let mut session = gpu.session(tokens.len()).unwrap();
            let (start, end) = tokens.split_at(tokens.len() - singles);
            gpu.forward_in(&mut session, start, batch, false).unwrap();
            gpu.forward_in(&mut session, end, 1, true).unwrap().unwrap()
        };
        let want = run(64, 1);
        assert!(run(45, 1) == want, "batches of 45");
        assert!(run(MAX_BATCH, 1) == want, "largest batches");
        assert!(run(64, 20) == want, "single tokens at the end");
    }
}

/// Undoing tokens must be the same as never having read them.
#[test]
#[ignore = "needs the model file and a GPU"]
fn undoing_changes_nothing() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let mut gpu = GpuModel::new(&c, &model).unwrap();
    for format in KvFormat::ALL {
        gpu.kv_format = format;
        println!("{format:?}");
        let tokens: Vec<u32> = (0..60).map(|i| (i * i * 7919 + 13) % 200_000).collect();
        // The smallest ring that batches of 16 can use.
        let start = || gpu.session_with(76, 12, 12 + MAX_UNDO, format).unwrap();
        let want = gpu.forward_all(&mut start(), &tokens[..16]).unwrap();
        let mut session = start();
        let mut all = Vec::new();
        for token in &tokens {
            all.extend(gpu.forward_in(&mut session, &[*token], 1, true).unwrap());
        }
        assert!(all[..16] == want);
        let mut session = start();
        let mut at = 0;
        // Tokens read each time, and how many of them were wrong.
        for (count, wrong) in [
            (16, 15),
            (4, 3),
            (2, 1),
            (1, 0),
            (16, 1),
            (16, 14),
            (3, 1),
            (16, 0),
            (5, 4),
            (2, 1),
        ] {
            let right = count - wrong;
            let mut batch = tokens[at..at + right].to_vec();
            batch.extend((0..wrong as u32).map(|i| 1000 + i));
            let logits = gpu.forward_all(&mut session, &batch).unwrap();
            assert!(logits[..right] == all[at..at + right], "{count} tokens at {at}");
            // In two steps, which must add up.
            gpu.undo(&mut session, wrong / 2);
            gpu.undo(&mut session, wrong - wrong / 2);
            at += right;
            assert_eq!(session.position(), at);
        }
        // Checkpoints and restarts also have to find the right history.
        let mut batch = tokens[at..at + 3].to_vec();
        batch.extend([7; 9]);
        gpu.forward_all(&mut session, &batch).unwrap();
        gpu.undo(&mut session, 9);
        at += 3;
        let checkpoint = gpu.checkpoint(&session);
        for _ in 0..2 {
            let logits = gpu.forward_all(&mut session, &tokens[at..at + 6]).unwrap();
            assert!(logits == all[at..at + 6], "after a checkpoint");
            gpu.undo(&mut session, 4);
            gpu.rewind(&mut session, &checkpoint);
        }
        gpu.forward_all(&mut session, &batch).unwrap();
        gpu.undo(&mut session, 5);
        gpu.restart(&mut session);
        assert!(
            gpu.forward_all(&mut session, &tokens[..16]).unwrap() == want,
            "after a restart"
        );
    }
}

/// The scores that could matter are the same as when all are returned.
#[test]
#[ignore = "needs the model file and a GPU"]
fn near_scores_match_all_scores() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let gpu = GpuModel::new(&c, &model).unwrap();
    let tokens: Vec<u32> = (0..MAX_BATCH as u32).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let mut session = gpu.session(tokens.len()).unwrap();
    let all = gpu.forward_all(&mut session, &tokens).unwrap();
    for (margin, batch) in [(0.0, 16), (12.6, 1), (12.6, MAX_BATCH), (21.0, 16), (1000.0, 16)] {
        gpu.restart(&mut session);
        let mut got = Vec::new();
        for tokens in tokens.chunks(batch) {
            got.extend(gpu.forward_near(&mut session, tokens, margin).unwrap());
        }
        let want: Vec<_> = all.iter().map(|scores| crate::pick::near(scores, margin)).collect();
        assert!(got == want, "margin {margin}, batches of {batch}");
    }
}

/// A picture made of the vectors that tokens have must be read exactly like those tokens.
#[test]
#[ignore = "needs the model file and a GPU"]
fn pictures_are_read_like_tokens() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let gpu = GpuModel::new(&c, &model).unwrap();
    let mut tokens: Vec<u32> = (0..60).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let mut session = gpu.session(tokens.len()).unwrap();
    let want = gpu.forward_all(&mut session, &tokens).unwrap();
    let ids: Vec<u32> = (0..30).map(|i| crate::vision::FIRST_PICTURE_TOKEN + i).collect();
    let vectors = Pictures::default().embed(&model, 0, &tokens[10..40]).unwrap();
    tokens[10..40].copy_from_slice(&ids);
    for batch in [1, 7, 60] {
        gpu.restart(&mut session);
        // The same ids in another place don't matter.
        session.show(12, ids.clone(), vec![0.0; vectors.len()]).unwrap();
        session.show(10, ids.clone(), vectors.clone()).unwrap();
        let mut got = Vec::new();
        for tokens in tokens.chunks(batch) {
            got.extend(gpu.forward_all(&mut session, tokens).unwrap());
        }
        assert!(got == want, "batches of {batch}");
    }
    // Pictures that weren't shown are an error.
    gpu.restart(&mut session);
    assert!(gpu.forward(&mut session, &ids[1..3], false).is_err());
}

/// Splitting tokens into batches differently must not change the results.
#[test]
#[ignore = "needs the model file and a GPU"]
fn batches_match_single_tokens() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let mut gpu = GpuModel::new(&c, &model).unwrap();
    for format in KvFormat::ALL {
        gpu.kv_format = format;
        println!("{format:?}");
        let tokens: Vec<u32> = (0..70).map(|i| (i * i * 7919 + 13) % 200_000).collect();
        let run = |batch: usize| {
            let mut session = gpu.session(tokens.len()).unwrap();
            gpu.forward_in(&mut session, &tokens, batch, true).unwrap().unwrap()
        };
        let single = run(1);
        for batch in [2, 7, 64] {
            let batched = run(batch);
            let worst = single
                .iter()
                .zip(&batched)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(single == batched, "batches of {batch} differ by up to {worst}");
        }
        let mut session = gpu.session(tokens.len()).unwrap();
        assert!(gpu.forward_all(&mut session, &tokens).unwrap().pop().unwrap() == single);
    }
}

/// Replies must be the same with the draft model, also after going back.
#[test]
#[ignore = "needs the model file, the draft model and a GPU"]
fn drafts_change_nothing() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let path = crate::models::find_draft();
    if !path.exists() {
        println!("skipped: {} is missing", path.display());
        return;
    }
    let d = Container::open(&path).unwrap();
    let model = Model::load(&c).unwrap();
    let gpu = GpuModel::with_draft(&c, &model, Some(&d)).unwrap();
    let plain = GpuModel::new(&c, &model).unwrap();
    let tokenizer = tokenizers::Tokenizer::from_file(crate::models::find_tokenizer()).unwrap();
    let text = "The first ten square numbers are 1, 4, 9,";
    let prompt = tokenizer.encode(text, false).unwrap().get_ids().to_vec();
    let best = |l: &[f32]| (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
    // Every token's logits, so that nothing hides behind the same choice.
    let mut session = plain.session(100).unwrap();
    let mut want = vec![plain.forward(&mut session, &prompt, true).unwrap().unwrap()];
    for _ in 0..40 {
        let token = best(want.last().unwrap());
        want.push(plain.forward(&mut session, &[token], true).unwrap().unwrap());
    }
    let mut session = gpu.session(100).unwrap();
    let reply = |session: &mut GpuSession, first: Vec<f32>| {
        let (mut got, mut steps) = (vec![first], 0);
        while got.len() < want.len() {
            let token = best(got.last().unwrap());
            // Unlikely guesses too, so that some are wrong.
            let guesses = gpu.draft(session, token, 6, 0.0).unwrap().unwrap_or_default();
            let logits = gpu.forward_all(session, &[&[token], &guesses[..]].concat()).unwrap();
            let right = crate::guess::check(&guesses, &logits, best).len();
            gpu.undo(session, logits.len() - right);
            got.extend(logits.into_iter().take(right));
            steps += 1;
        }
        assert!(got[..want.len()] == want, "guessing changed the reply");
        steps
    };
    let first = gpu.forward(&mut session, &prompt, true).unwrap().unwrap();
    let checkpoint = gpu.checkpoint(&session);
    let steps = reply(&mut session, first.clone());
    println!("40 tokens in {steps} steps");
    assert!(steps < 25, "guesses are hardly ever right");
    gpu.rewind(&mut session, &checkpoint);
    assert!(
        gpu.draft(&mut session, 5, 6, 0.0).unwrap().is_none(),
        "guessed without a state"
    );
    reply(&mut session, first.clone());
    gpu.restart(&mut session);
    assert!(gpu.forward(&mut session, &prompt, true).unwrap().unwrap() == first);
    assert_eq!(reply(&mut session, first), steps, "the old text still has an effect");
}

/// With a limit, full layers drop pieces of the text. What they drop may only depend on the text: not on how it was
/// split into batches, on guesses that were undone, or on where a kept piece is stored.
#[test]
#[ignore = "needs the model file and a GPU"]
fn forgetting_only_depends_on_the_text() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let mut gpu = GpuModel::new(&c, &model).unwrap();
    let tokens: Vec<u32> = (0..3000u64).map(|i| ((i * i * 7919 + 13) % 200_000) as u32).collect();
    // The first piece goes when the eighteenth starts. A cache of 20 pieces then uses slots again from the 21st on,
    // and one of 32 never does.
    let (limit, small, large) = (17 * PIECE, 20 * PIECE, 32 * PIECE);
    let read = |gpu: &GpuModel, context: usize, batches: &[usize], undo: bool| {
        let mut session = gpu.session(context).unwrap();
        assert!(session.pin(200));
        let (mut at, mut sizes, mut undo) = (0, batches.iter().cycle(), undo);
        let mut logits = None;
        while at < tokens.len() {
            let mut count = (*sizes.next().unwrap()).min(tokens.len() - at);
            if undo && at < limit && at + count >= limit {
                // Guesses that reach into the piece whose start drops another one, and are then taken back.
                count = limit - at - 6;
                gpu.forward(&mut session, &tokens[at..at + count], false).unwrap();
                at += count;
                gpu.forward(&mut session, &tokens[at..at + 10], false).unwrap();
                gpu.undo(&mut session, 8);
                at += 2;
                undo = false;
                continue;
            }
            let last = at + count == tokens.len();
            logits = gpu.forward(&mut session, &tokens[at..at + count], last).unwrap();
            at += count;
        }
        (logits.unwrap(), !session.can_save_at(session.position()))
    };
    let everything = read(&gpu, large, &[MAX_BATCH], false);
    assert!(!everything.1);
    gpu.forget = Some(limit);
    let want = read(&gpu, small, &[MAX_BATCH], false);
    assert!(want.1 && want.0 != everything.0, "nothing was forgotten");
    assert!(
        read(&gpu, small, &[50, 7, 1], false) == want,
        "it depends on the batches"
    );
    assert!(
        read(&gpu, small, &[MAX_BATCH], true) == want,
        "undone guesses left a trace"
    );
    assert!(
        read(&gpu, large, &[MAX_BATCH], false) == want,
        "it depends on where pieces are stored"
    );
    // Going back to before a piece was dropped, and to the pinned start when others are long overwritten.
    let mut session = gpu.session(small).unwrap();
    assert!(session.pin(200));
    let detour: Vec<u32> = tokens.iter().map(|t| t + 1).collect();
    gpu.forward(&mut session, &tokens[..200], false).unwrap();
    let pinned = gpu.checkpoint(&session);
    gpu.forward(&mut session, &tokens[200..limit - 6], false).unwrap();
    let before = gpu.checkpoint(&session);
    gpu.forward(&mut session, &detour[..300], false).unwrap();
    assert!(session.can_go_back_to(before.position()) && session.can_save_at(before.position()));
    gpu.rewind(&mut session, &before);
    let rest = gpu.forward(&mut session, &tokens[limit - 6..], true).unwrap();
    assert!(rest.unwrap() == want.0, "going back left a trace");
    assert!(!session.can_go_back_to(before.position()) && !session.can_save_at(session.position()));
    gpu.rewind(&mut session, &pinned);
    let rest = gpu.forward(&mut session, &tokens[200..], true).unwrap();
    assert!(rest.unwrap() == want.0, "going back to the start left a trace");
}

/// Majorana-1 GPU must be bit-identical across batch sizes, undo cleanly, and match the CPU.
#[test]
#[ignore = "needs Majorana-1 GGUF (CHERRIN_MAJORANA_MODEL) and a GPU"]
fn majorana_batches_and_undo_match() {
    let path = std::env::var("CHERRIN_MAJORANA_MODEL").expect("set CHERRIN_MAJORANA_MODEL to a Majorana-1 GGUF");
    let g = crate::gguf::Gguf::open(path.as_ref()).unwrap();
    let model = crate::model::majorana::MajoranaModel::load(&g).unwrap();
    let mut gpu = GpuModel::new_majorana(&g, &model).unwrap();
    let tokens: Vec<u32> = (0..24).map(|i| (i * i * 7919 + 13) % 200_000).collect();

    for format in KvFormat::ALL {
        gpu.kv_format = format;
        let run = |batch: usize| {
            let mut session = gpu.session(tokens.len() + MAX_UNDO).unwrap();
            gpu.forward_in(&mut session, &tokens, batch, true).unwrap().unwrap()
        };
        let single = run(1);
        for batch in [2, 3, 5, 7, 24] {
            let batched = run(batch);
            let worst = single
                .iter()
                .zip(&batched)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                single == batched,
                "{format:?} batches of {batch} differ by up to {worst}"
            );
        }
        // Undo and shortlist.
        let mut session = gpu.session(tokens.len() + MAX_UNDO).unwrap();
        let all = gpu.forward_all(&mut session, &tokens).unwrap();
        assert!(all.last().unwrap() == &single);
        gpu.restart(&mut session);
        let near_got = gpu.forward_near(&mut session, &tokens[..8], 12.6).unwrap();
        let near_want: Vec<_> = all[..8].iter().map(|s| crate::pick::near(s, 12.6)).collect();
        assert!(near_got == near_want, "{format:?} forward_near mismatch");
        let mut with_wrong = tokens[8..12].to_vec();
        with_wrong.extend([1000, 1001, 1002]);
        let _ = gpu.forward_all(&mut session, &with_wrong).unwrap();
        gpu.undo(&mut session, 3);
        let rest = gpu.forward_all(&mut session, &tokens[12..]).unwrap();
        assert!(rest == all[12..], "{format:?} undo changed results");
    }

    // Check against CPU reference on the first 4 tokens.
    gpu.kv_format = KvFormat::Bits16;
    for (t, token) in gpu.compare_with_cpu(&tokens[..4]).unwrap().iter().enumerate() {
        for (run, d) in token.layers.iter().chain([&token.logits]).enumerate() {
            assert!(*d < 0.03, "Majorana token {t}, layer run {run}: {d}");
        }
    }
}

/// Speculative drafting with Neutrino-2's draft model must not change Majorana-1's replies.
#[test]
#[ignore = "needs Majorana-1 GGUF (CHERRIN_MAJORANA_MODEL), the draft model, and a GPU"]
fn majorana_draft_changes_nothing() {
    let path = std::env::var("CHERRIN_MAJORANA_MODEL").expect("set CHERRIN_MAJORANA_MODEL to a Majorana-1 GGUF");
    let g = crate::gguf::Gguf::open(path.as_ref()).unwrap();
    let d = Container::open(&crate::models::find_draft()).unwrap();
    let model = crate::model::majorana::MajoranaModel::load(&g).unwrap();
    let prompt = [791u32, 6864, 315, 9822, 374];
    let want = {
        let plain = GpuModel::new_majorana(&g, &model).unwrap();
        let mut s_plain = plain.session(64).unwrap();
        let first = crate::pick::best(&crate::pick::near(
            &plain.forward(&mut s_plain, &prompt, true).unwrap().unwrap(),
            0.0,
        ))
        .0;
        let mut want = vec![first];
        for _ in 0..16 {
            let next = *want.last().unwrap();
            let logits = plain.forward(&mut s_plain, &[next], true).unwrap().unwrap();
            want.push(crate::pick::best(&crate::pick::near(&logits, 0.0)).0);
        }
        want
    };

    let with_draft = GpuModel::with_majorana_draft(&g, &model, Some(&d)).unwrap();
    let mut s_draft = with_draft.session(64).unwrap();
    let first_d = crate::pick::best(&crate::pick::near(
        &with_draft.forward(&mut s_draft, &prompt, true).unwrap().unwrap(),
        0.0,
    ))
    .0;
    assert_eq!(want[0], first_d);

    let mut got = vec![first_d];
    let mut guessed = 0usize;
    while got.len() < want.len() {
        let next = *got.last().unwrap();
        let left = want.len() - got.len();
        let guesses = with_draft.draft(&mut s_draft, next, left.min(8), 0.5).unwrap().unwrap();
        guessed += guesses.len();
        let batch: Vec<u32> = std::iter::once(next).chain(guesses.iter().copied()).collect();
        let near = with_draft.forward_near(&mut s_draft, &batch, 0.0).unwrap();
        let right = crate::guess::check(&guesses, &near, |n| crate::pick::best(n).0);
        with_draft.undo(&mut s_draft, guesses.len() + 1 - right.len());
        got.extend(right);
    }
    got.truncate(want.len());
    assert!(guessed > 0, "draft model proposed no guesses");
    assert_eq!(got, want, "draft model changed Majorana-1 output");
}

fn vision_pattern(width: usize, height: usize) -> crate::vision::Picture {
    let value = |i: usize| {
        let (x, y, c) = (i / 3 % width, i / 3 / width, i % 3);
        ((x * (c + 1) * 3 + y * (3 - c) * 2) % 256) as u8
    };
    crate::vision::Picture::new(width, height, (0..width * height * 3).map(value).collect()).unwrap()
}

fn with_any_gpu(run: impl FnOnce(&GpuModel)) {
    if let Some(maj_path) = crate::models::find_majorana() {
        let gguf = crate::gguf::Gguf::open(&maj_path).unwrap();
        let model = crate::model::majorana::MajoranaModel::load(&gguf).unwrap();
        let gpu = GpuModel::new_majorana(&gguf, &model).unwrap();
        run(&gpu);
    } else {
        let c = Container::open(&crate::models::find_neutrino()).unwrap();
        let model = Model::load(&c).unwrap();
        let gpu = GpuModel::new(&c, &model).unwrap();
        run(&gpu);
    }
}

/// GPU vision encoder must match the CPU reference within 1e-4 relative error.
#[test]
#[ignore = "needs model weights, vision weights, and a GPU"]
fn vision_matches_cpu() {
    let vision = crate::vision::Vision::open(&crate::models::find_vision()).unwrap();
    with_any_gpu(|gpu| {
        let pic = vision_pattern(100, 70);
        let got = gpu.encode_picture(&vision, &pic).unwrap();
        let bytes = include_bytes!("../../tests/reference/vision.f32");
        let right: Vec<f32> = bytes.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(got.len(), right.len());
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let sq = |x: f32| f64::from(x).powi(2);
            let wrong: f64 = a.iter().zip(b).map(|(x, y)| sq(x - y)).sum();
            (wrong / b.iter().map(|&x| sq(x)).sum::<f64>()).sqrt()
        };
        let err_ref = rel(&got, &right);
        let cpu = vision.encode(&pic).unwrap();
        let err_cpu = rel(&got, &cpu);
        println!("100x70: rel err vs reference = {err_ref:.2e}, vs CPU = {err_cpu:.2e}");
        assert!(err_ref < 1e-4, "relative error vs reference: {err_ref}");
        assert!(err_cpu < 1e-4, "relative error vs CPU: {err_cpu}");

        // Non-power-of-two patch count to exercise partial tiles in GEMM and FlashAttention.
        let pic2 = vision_pattern(320, 210);
        let got2 = gpu.encode_picture(&vision, &pic2).unwrap();
        let cpu2 = vision.encode(&pic2).unwrap();
        let err2 = rel(&got2, &cpu2);
        println!("320x210 ({} tokens): rel err vs CPU = {err2:.2e}", pic2.tokens());
        assert!(err2 < 1e-4, "320x210 relative error vs CPU: {err2}");
    });
}

/// Time CPU vs GPU vision encoding at standard picture sizes.
#[test]
#[ignore = "needs model weights, vision weights, and a GPU; prints times"]
fn vision_speed() {
    let vision = crate::vision::Vision::open(&crate::models::find_vision()).unwrap();
    with_any_gpu(|gpu| {
        // Warm up once (uploads weights on CUDA, primes Metal pipelines).
        let _ = gpu.encode_picture(&vision, &vision_pattern(100, 70)).unwrap();
        for (width, height) in [(640, 480), (1280, 960), (1920, 1080)] {
            let pic = vision_pattern(width, height);
            let t0 = std::time::Instant::now();
            let _ = gpu.encode_picture(&vision, &pic).unwrap();
            let gpu_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let _ = vision.encode(&pic).unwrap();
            let cpu_ms = t1.elapsed().as_secs_f64() * 1e3;

            println!(
                "{width}x{height} ({:4} tokens): GPU {gpu_ms:7.1} ms  vs  CPU {cpu_ms:8.1} ms  ({:.1}x)",
                pic.tokens(),
                cpu_ms / gpu_ms
            );
        }
    });
}

/// Composable `CHRLORA1` LoRA cartridges: stacking adapters onto both non-EoRA layers (L00) and
/// looped EoRA layers (L06, combined rank 32 + 12 + 8 = 52) changes logits and fingerprint, stays
/// batch-size bit-identical, and agrees with the CPU reference.
#[test]
#[ignore = "needs the model file and a GPU"]
fn lora_cartridge_matches_cpu_and_batches() {
    use half::f16;

    fn write_lora(path: &std::path::Path, rank: usize, alpha: f32, seed: u64) {
        let mut state = seed;
        let mut next = || -> f16 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            f16::from_f32(u * 0.02)
        };
        let specs = [
            ("L00.attn.q.lora_A", [Q_DIM, rank]),
            ("L00.attn.q.lora_B", [rank, HIDDEN]),
            ("L00.attn.o.lora_A", [HIDDEN, rank]),
            ("L00.attn.o.lora_B", [rank, Q_DIM]),
            ("L06.attn.q.lora_A", [Q_DIM, rank]),
            ("L06.attn.q.lora_B", [rank, HIDDEN]),
            ("L06.attn.o.lora_A", [HIDDEN, rank]),
            ("L06.attn.o.lora_B", [rank, Q_DIM]),
        ];
        let payloads: Vec<Vec<u8>> = specs
            .iter()
            .map(|(_, [r, c])| (0..r * c).flat_map(|_| next().to_le_bytes()).collect())
            .collect();
        let mut header = serde_json::json!({
            "format": crate::container::LORA_FORMAT,
            "config": { "rank": rank, "alpha": alpha },
            "entries": specs.iter().zip(&payloads).map(|((name, shape), bytes)| serde_json::json!({
                "name": name,
                "offset": 0usize,
                "nbytes": bytes.len(),
                "dtype": "<f2",
                "shape": shape,
            })).collect::<Vec<_>>()
        });
        let mut raw_header = serde_json::to_vec(&header).unwrap();
        let mut base = (16 + raw_header.len()).next_multiple_of(16);
        loop {
            let mut off = base;
            for (idx, bytes) in payloads.iter().enumerate() {
                header["entries"][idx]["offset"] = serde_json::json!(off);
                off = (off + bytes.len()).next_multiple_of(16);
            }
            raw_header = serde_json::to_vec(&header).unwrap();
            let next_base = (16 + raw_header.len()).next_multiple_of(16);
            if next_base == base {
                break;
            }
            base = next_base;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"CHRLORA1");
        out.extend_from_slice(&(raw_header.len() as u64).to_le_bytes());
        out.extend_from_slice(&raw_header);
        out.resize(base, 0);
        for bytes in payloads {
            out.extend_from_slice(&bytes);
            let pad = out.len().next_multiple_of(16);
            out.resize(pad, 0);
        }
        std::fs::write(path, out).unwrap();
    }

    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let base_model = Model::load(&c).unwrap();
    let base_gpu = GpuModel::new(&c, &base_model).unwrap();
    let tokens = [200_002, 513, 1291, 902, 42, 777];
    let mut base_session = base_gpu.session(32).unwrap();
    let base_logits = base_gpu.forward(&mut base_session, &tokens, true).unwrap().unwrap();

    let p1 = std::env::temp_dir().join(format!("cherrin-lora-gpu-1-{}.weights", std::process::id()));
    let p2 = std::env::temp_dir().join(format!("cherrin-lora-gpu-2-{}.weights", std::process::id()));
    // Odd rank 10 (padded to 12) + rank 8 -> L06 becomes 32 + 12 + 8 = 52!
    write_lora(&p1, 10, 20.0, 11);
    write_lora(&p2, 8, 8.0, 29);
    let c1 = Container::open(&p1).unwrap();
    let c2 = Container::open(&p2).unwrap();

    let mut adapted = Model::load(&c).unwrap();
    adapted.apply_adapter(&c1, 0.75).unwrap();
    adapted.apply_adapter(&c2, -0.5).unwrap();
    assert_eq!(adapted.max_low_ranks(), (52, 52));
    let gpu = GpuModel::new(&c, &adapted).unwrap();
    assert_ne!(
        gpu.fingerprint(),
        base_gpu.fingerprint(),
        "adapter must change fingerprint"
    );

    let mut s_one = gpu.session(32).unwrap();
    let logits_one = gpu.forward_in(&mut s_one, &tokens, 1, true).unwrap().unwrap();
    let mut s_all = gpu.session(32).unwrap();
    let logits_all = gpu
        .forward_in(&mut s_all, &tokens, tokens.len(), true)
        .unwrap()
        .unwrap();
    assert!(logits_one == logits_all, "batched and single-token LoRA logits differ");
    let diff_vs_base = logits_all
        .iter()
        .zip(&base_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_vs_base > 1e-2, "adapters had no effect (max diff {diff_vs_base})");

    let compared = gpu.compare_with_cpu(&tokens[..3]).unwrap();
    for (t, tok) in compared.iter().enumerate() {
        let worst = tok.layers.iter().copied().fold(0.0, f32::max);
        println!("LoRA token {t}: worst layer err {worst:.2e}, logits {:.2e}", tok.logits);
        // Written so that NaN fails too (matches log_scaling_matches_cpu's 0.03 tolerance).
        for (run, d) in tok.layers.iter().enumerate() {
            assert!(*d < 0.03, "token {t}, layer run {run}: {d}");
        }
        assert!(tok.logits < 0.01, "token {t} GPU vs CPU logit mismatch: {}", tok.logits);
    }

    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);
}

/// Closed-form context-to-LoRA distillation using `forward_and_capture_residuals`, `capture_o_probe`,
/// and in-place `update_low_rank` must sharply reduce KL and match a fresh reload from disk.
#[test]
#[ignore = "needs the model file and a GPU"]
fn closed_form_distill_updates_low_rank_in_place() {
    use crate::adapter::{
        Cartridge, DistillTarget, Target, TeacherDist, deconvolve_attn_conv, kl_divergence, last_run_of_layer,
        solve_closed_form_lora,
    };

    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let mut model = Model::load(&c).unwrap();
    let layer = 23usize;
    let at_run = last_run_of_layer(layer).unwrap();
    let mut cart = Cartridge::zeros(4, &[layer], &[Target::O]).unwrap();
    let base_snap = model.low_rank_base_a(layer, Target::O);
    model.apply_cartridge(&cart, 1.0).unwrap();
    let gpu = GpuModel::new(&c, &model).unwrap();

    let ctx: Vec<u32> = vec![200_002, 513, 1291, 902, 42, 777, 1024, 333, 888, 120];
    let stu: Vec<u32> = vec![456, 789, 1011, 2022, 3033, 4044];

    // Teacher pass with shared-context prefix checkpoint.
    let mut t_sess = gpu.session(ctx.len() + stu.len() + 16).unwrap();
    gpu.forward(&mut t_sess, &ctx, false).unwrap();
    let cp = gpu.checkpoint(&t_sess);
    gpu.rewind(&mut t_sess, &cp);
    let (t_logits, t_res) = gpu.forward_and_capture_residuals(&mut t_sess, &stu, &[at_run]).unwrap();
    let dists: Vec<_> = t_logits
        .iter()
        .map(|row| TeacherDist::from_logits(row, 64, 1.0, None).unwrap())
        .collect();
    let target = DistillTarget {
        student_tokens: stu.clone(),
        start_pos: 0,
        dists,
    };
    drop(cp);
    drop(t_sess);

    // Base bare KL.
    let mut s_sess = gpu.session(stu.len() + 16).unwrap();
    let base_logits = gpu.forward_all(&mut s_sess, &stu).unwrap();
    let kl0 = kl_divergence(&base_logits, &target, 1.0);

    // Closed-form solve + in-place update.
    let (xs, ys) = gpu.capture_o_probe(&stu, at_run).unwrap();
    let dy_post: Vec<Vec<f32>> = t_res[0]
        .iter()
        .zip(&ys)
        .map(|(t, s)| t.iter().zip(s).map(|(&a, &b)| a - b).collect())
        .collect();
    let dx = deconvolve_attn_conv(&dy_post, model.attn_conv(layer)).unwrap();
    let (pair, retained) = solve_closed_form_lora(&xs, &dx, &[], 0.0, 1e-2, 4, Target::O).unwrap();
    assert!(retained > 0.5, "low retained energy: {retained}");
    let (base_a, base_rank) = match &base_snap {
        Some((a, r)) => (Some(a.as_slice()), *r),
        None => (None, 0),
    };
    gpu.update_low_rank(layer, Target::O, base_a, base_rank, &pair, 1.0)
        .unwrap();
    cart.targets.insert((layer, Target::O), pair);

    gpu.restart(&mut s_sess);
    let adapted_logits = gpu.forward_all(&mut s_sess, &stu).unwrap();
    let kl1 = kl_divergence(&adapted_logits, &target, 1.0);
    println!("Closed-form GPU distill KL: {kl0:.4} -> {kl1:.4}");
    assert!(
        kl1 < kl0 * 0.5,
        "closed-form distill did not cut KL: {kl0:.4} -> {kl1:.4}"
    );

    // Reload saved CHRLORA1 from disk on a fresh GpuModel and confirm exact KL parity.
    let out_path = std::env::temp_dir().join(format!("cherrin-cf-gpu-{}.weights", std::process::id()));
    cart.write(&out_path).unwrap();
    let saved_c = Container::open(&out_path).unwrap();
    let mut reloaded = Model::load(&c).unwrap();
    reloaded.apply_adapter(&saved_c, 1.0).unwrap();
    let reloaded_gpu = GpuModel::new(&c, &reloaded).unwrap();
    let mut s2 = reloaded_gpu.session(stu.len() + 16).unwrap();
    let logits2 = reloaded_gpu.forward_all(&mut s2, &stu).unwrap();
    let kl_reloaded = kl_divergence(&logits2, &target, 1.0);
    let _ = std::fs::remove_file(&out_path);
    assert!(
        (kl_reloaded - kl1).abs() < 1e-4,
        "reloaded KL {kl_reloaded} != in-place KL {kl1}"
    );
}

/// CPU-`mmap` `CHRENGR1` Engram cartridges must:
/// - leave non-matching sequences bit-identical to the base model,
/// - shift logits on matching N-grams and change `fingerprint()`,
/// - remain bit-identical across batch sizes, `undo`, `checkpoint`/`rewind`, and `save`/`load`,
/// - agree closely with the CPU reference (`compare_with_cpu`).
#[test]
#[ignore = "needs the model file and a GPU"]
fn engram_matches_cpu_batches_and_saves() {
    use crate::engram::{EngramBuilder, EngramConfig};

    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let base_model = Model::load(&c).unwrap();
    let base_gpu = GpuModel::new(&c, &base_model).unwrap();

    let match_tokens = [200_002u32, 513, 1291, 902, 42, 777];
    let other_tokens = [200_002u32, 111, 222, 333, 444, 555];

    // Capture real hidden state at run 42 so the context gate opens cleanly on `match_tokens`.
    let h_match = base_gpu.capture_hidden(&match_tokens, 42).unwrap();
    let mut builder = EngramBuilder::new(EngramConfig {
        inject_run: 42,
        ngram_min: 2,
        ngram_max: 3,
        buckets: 64,
        gate_temp: 12.0,
        gate_bias: -6.0,
    })
    .unwrap();
    let delta: Vec<f32> = (0..HIDDEN).map(|i| if i % 2 == 0 { 0.35 } else { -0.35 }).collect();
    builder.insert(&[1291, 902], &h_match[3], &delta).unwrap();
    builder.insert(&[902, 42, 777], &h_match[5], &delta).unwrap();

    let eng_path = std::env::temp_dir().join(format!("cherrin-engram-gpu-{}.weights", std::process::id()));
    let ses_path = std::env::temp_dir().join(format!("cherrin-engram-gpu-{}.session", std::process::id()));
    builder.write(&eng_path).unwrap();
    let eng_c = Container::open(&eng_path).unwrap();

    let mut adapted = Model::load(&c).unwrap();
    adapted.attach_engram(&eng_c, 1.0).unwrap();
    let gpu = GpuModel::new(&c, &adapted).unwrap();
    assert_ne!(
        gpu.fingerprint(),
        base_gpu.fingerprint(),
        "engram must change fingerprint"
    );

    // 1. Unmatched sequence must be BIT-IDENTICAL to base model (zero pollution).
    let mut s_base_other = base_gpu.session(32).unwrap();
    let base_other = base_gpu
        .forward(&mut s_base_other, &other_tokens, true)
        .unwrap()
        .unwrap();
    let mut s_eng_other = gpu.session(32).unwrap();
    let eng_other = gpu.forward(&mut s_eng_other, &other_tokens, true).unwrap().unwrap();
    assert!(eng_other == base_other, "unmatched tokens were perturbed by engram");

    // 2. Matched sequence shifts logits and is BIT-IDENTICAL across batch=1 vs batch=6.
    let mut s_base = base_gpu.session(32).unwrap();
    let base_logits = base_gpu.forward(&mut s_base, &match_tokens, true).unwrap().unwrap();
    let mut s_one = gpu.session(32).unwrap();
    let logits_one = gpu.forward_in(&mut s_one, &match_tokens, 1, true).unwrap().unwrap();
    let mut s_all = gpu.session(32).unwrap();
    let logits_all = gpu
        .forward_in(&mut s_all, &match_tokens, match_tokens.len(), true)
        .unwrap()
        .unwrap();
    assert!(
        logits_one == logits_all,
        "batched and single-token engram logits differ"
    );
    let diff = logits_all
        .iter()
        .zip(&base_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff > 0.1, "engram had no effect on matched tokens (max diff {diff})");

    // 3. Undo + checkpoint/rewind + save/load across N-gram boundary [902, 42 | 777]!
    let mut s_save = gpu.session(32).unwrap();
    gpu.forward(&mut s_save, &match_tokens[..5], false).unwrap();
    let cp = gpu.checkpoint(&s_save);
    gpu.save(&s_save, &ses_path).unwrap();
    gpu.forward(&mut s_save, &[999, 888], false).unwrap();
    gpu.undo(&mut s_save, 1);
    gpu.rewind(&mut s_save, &cp);
    let after_rewind = gpu.forward(&mut s_save, &match_tokens[5..], true).unwrap().unwrap();
    assert!(after_rewind == logits_all, "engram rewind broke N-gram boundary");

    let mut s_loaded = gpu.load(&ses_path, 16).unwrap();
    let after_load = gpu.forward(&mut s_loaded, &match_tokens[5..], true).unwrap().unwrap();
    assert!(after_load == logits_all, "engram save/load broke N-gram boundary");

    // 4. GPU vs CPU agreement with engram active.
    let compared = gpu.compare_with_cpu(&match_tokens[..4]).unwrap();
    for (t, tok) in compared.iter().enumerate() {
        let worst = tok.layers.iter().copied().fold(0.0, f32::max);
        println!(
            "Engram token {t}: worst layer err {worst:.2e}, logits {:.2e}",
            tok.logits
        );
        for (run, d) in tok.layers.iter().enumerate() {
            assert!(*d < 0.03, "token {t}, layer run {run}: {d}");
        }
        assert!(tok.logits < 0.02, "token {t} GPU vs CPU logit mismatch: {}", tok.logits);
    }

    let _ = std::fs::remove_file(&eng_path);
    let _ = std::fs::remove_file(&ses_path);
}

/// `CHRKVC1` cross-layer int4 KV codec must be bit-identical across batch splits, `undo`, and
/// `checkpoint`/`rewind` across the sink (`16`), recent (`128`), compressed (`>= 144`), and
/// hot-ring wrap (`>= 256`) boundaries.
#[test]
#[ignore = "needs the model file and a GPU"]
fn kv_codec_batches_and_rewind_are_bit_exact() {
    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let codec = if let Ok(p) = std::env::var("CHERRIN_KV_CODEC") {
        if p == "hadamard" {
            crate::kv_codec::KvCodec::hadamard_universal()
        } else {
            crate::kv_codec::KvCodec::load(std::path::Path::new(&p)).unwrap()
        }
    } else {
        // Self-contained deterministic codec so this test runs anywhere without extra files.
        let group_defs = [
            ("L05", vec![5usize]),
            ("L11", vec![11, 23, 35]),
            ("L17", vec![17, 29, 41]),
            ("L23", vec![47]),
        ];
        let ranks = [64usize, 128, 128, 64];
        let mut seed = 0x51a7_2026_1228_0001u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.05
        };
        let mut groups = Vec::new();
        let mut run_decs: [Option<crate::kv_codec::RunDecoder>; crate::kv_codec::FULL_RUNS_COUNT] =
            std::array::from_fn(|_| None);
        for (g, ((name, runs), rank)) in group_defs.into_iter().zip(ranks).enumerate() {
            let in_dim = runs.len() * 2 * KV_DIM;
            let enc_f16: Vec<u16> = (0..rank * in_dim)
                .map(|_| half::f16::from_f32(next_f32()).to_bits())
                .collect();
            let enc_bias: Vec<f32> = (0..rank).map(|_| 7.5 + next_f32()).collect();
            let full_indices: Vec<usize> = runs
                .iter()
                .map(|&r| crate::kv_codec::full_run_index(r).unwrap())
                .collect();
            for &r in &runs {
                let fi = crate::kv_codec::full_run_index(r).unwrap();
                run_decs[fi] = Some(crate::kv_codec::RunDecoder {
                    group: g,
                    run: r,
                    rank,
                    rank_k: 0,
                    rank_v: 0,
                    wk_f16: (0..KV_DIM * rank)
                        .map(|_| half::f16::from_f32(next_f32()).to_bits())
                        .collect(),
                    wv_f16: (0..KV_DIM * rank)
                        .map(|_| half::f16::from_f32(next_f32()).to_bits())
                        .collect(),
                    mu_k: (0..KV_DIM).map(|_| next_f32()).collect(),
                    mu_v: (0..KV_DIM).map(|_| next_f32()).collect(),
                });
            }
            groups.push(crate::kv_codec::GroupCodec {
                name: name.to_string(),
                full_indices,
                runs,
                rank,
                rank_k: 0,
                rank_v: 0,
                enc_f16,
                enc_bias,
                enc_v_f16: Vec::new(),
                enc_v_bias: Vec::new(),
            });
        }
        let path = std::env::temp_dir().join(format!("cherrin_kvc_gpu_test_{}.codec", std::process::id()));
        let built = crate::kv_codec::KvCodec::from_parts(
            16,
            128,
            groups,
            run_decs.map(|o| o.unwrap()),
            serde_json::json!({"synthetic": true}),
        );
        built.save(&path).unwrap();
        let loaded = crate::kv_codec::KvCodec::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        loaded
    };

    let codec = if let Ok(r) = std::env::var("CHERRIN_KV_RECENT") {
        codec.with_recent(r.parse().unwrap()).unwrap()
    } else {
        codec.with_recent(512).unwrap()
    };

    let mut gpu = GpuModel::new(&c, &model).unwrap();
    gpu.set_kv_codec(&codec).unwrap();

    // 720 tokens crosses sinks (16), recent+sinks (up to 528), and HOT_RING wrap (640)!
    let tokens: Vec<u32> = (0..720u64).map(|i| ((i * i * 3571 + 41) % 200_000) as u32).collect();

    // 1. Reference: MAX_BATCH chunks (5 * 128 + 80)
    let mut s_ref = gpu.session(800).unwrap();
    let want = gpu.forward(&mut s_ref, &tokens, true).unwrap().unwrap();
    assert!(want.iter().all(|v| v.is_finite()), "non-finite logits from CHRKVC1");

    // 2. Irregular batch sizes crossing every boundary (sinks=16, compressed=528, HOT_RING=640)
    let mut s_irr = gpu.session(800).unwrap();
    let mut at = 0;
    let sizes = [5usize, 13, 1, 29, 64, 3, 41, 17, 1, 73, 19, 11, 47];
    let mut got_irr = None;
    for &sz in sizes.iter().cycle() {
        if at >= tokens.len() {
            break;
        }
        let n = sz.min(tokens.len() - at);
        let last = at + n == tokens.len();
        got_irr = gpu.forward(&mut s_irr, &tokens[at..at + n], last).unwrap();
        at += n;
    }
    let got_irr = got_irr.unwrap();
    let max_diff_irr = want
        .iter()
        .zip(&got_irr)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        got_irr == want,
        "CHRKVC1 irregular batches differed from MAX_BATCH (max_diff={max_diff_irr:.3e})"
    );

    // 3. Single-token tail across HOT_RING wrap (620..720) + undo + checkpoint/rewind!
    let mut s_rw = gpu.session(800).unwrap();
    gpu.forward(&mut s_rw, &tokens[..620], false).unwrap();
    let cp = gpu.checkpoint(&s_rw);
    // Detour past HOT_RING wrap (640) to overwrite hot ring slots, then rewind!
    let detour: Vec<u32> = (0..80).map(|i| (i * 97 + 1234) % 200_000).collect();
    gpu.forward(&mut s_rw, &detour, false).unwrap();
    gpu.undo(&mut s_rw, 5);
    gpu.rewind(&mut s_rw, &cp);
    // Now read 620..710 in small batches with an undo, then 710..720 one token at a time!
    gpu.forward(&mut s_rw, &tokens[620..690], false).unwrap();
    gpu.forward(&mut s_rw, &[tokens[690], tokens[691], 42, 43, 44], false)
        .unwrap();
    gpu.undo(&mut s_rw, 3);
    gpu.forward(&mut s_rw, &tokens[692..710], false).unwrap();
    let mut got_rw = None;
    for (idx, &tok) in tokens[710..].iter().enumerate() {
        got_rw = gpu.forward(&mut s_rw, &[tok], idx + 1 == 10).unwrap();
    }
    let got_rw = got_rw.unwrap();
    let max_diff_rw = want
        .iter()
        .zip(&got_rw)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        got_rw == want,
        "CHRKVC1 checkpoint/rewind/undo/single-token differed (max_diff={max_diff_rw:.3e})"
    );

    // 4. Restart the session and verify bit-exact reuse from position 0 (used by server slots).
    gpu.restart(&mut s_rw);
    let got_restart = gpu.forward(&mut s_rw, &tokens, true).unwrap().unwrap();
    assert!(got_restart == want, "CHRKVC1 restart differed from fresh session");
}
