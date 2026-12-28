//! Saving GPU sessions, so a long text only has to be read once.
//!
//! A file has a [`Header`], then for each layer run the last convolution inputs (f32), and the keys
//! and values that later tokens can still see, oldest first. That order doesn't depend on
//! the session's capacity, so a session can be reopened with more room. The first bytes say which
//! [`KvFormat`] full layers use.
use std::{
    borrow::Cow,
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    ops::Range,
    path::Path,
};

use anyhow::{Context, Result, ensure};

use super::*;

fn magic(format: KvFormat) -> [u8; 8] {
    match format {
        KvFormat::Bits16 => *b"CHERSES1",
        KvFormat::Bits8 => *b"CHERSES8",
        KvFormat::Bits8All => *b"CHERSES9",
    }
}
const HEADER_LEN: usize = 32;

struct Header {
    kv_format: KvFormat,
    /// Identifies the weights. Another model's session would load, but produce nonsense.
    model: u64,
    position: usize,
    window: usize,
}

impl Header {
    fn write(&self, to: &mut impl Write) -> Result<()> {
        to.write_all(&magic(self.kv_format))?;
        for n in [self.model, self.position as u64, self.window as u64] {
            to.write_all(&n.to_le_bytes())?;
        }
        Ok(())
    }

    fn read(from: &mut impl Read) -> Result<Self> {
        let mut bytes = [0; HEADER_LEN];
        from.read_exact(&mut bytes).context("not a session file")?;
        let kv_format = KvFormat::ALL.into_iter().find(|&f| bytes[..8] == magic(f));
        let kv_format = kv_format.context("not a session file, or from another version")?;
        let number = |i: usize| u64::from_le_bytes(bytes[i * 8..][..8].try_into().expect("eight bytes"));
        Ok(Self {
            kv_format,
            model: number(1),
            position: number(2).try_into()?,
            window: number(3).try_into()?,
        })
    }

    /// Tokens whose keys and values are kept for a layer.
    fn kept(&self, layer: usize) -> usize {
        if is_full(layer) {
            self.position
        } else {
            self.position.min(self.window)
        }
    }

    fn file_len(&self) -> Option<usize> {
        let history = RUNS * PAST * HISTORY.iter().sum::<usize>() * 4;
        run_order().into_iter().try_fold(HEADER_LEN + history, |sum, i| {
            let entries = self.kept(i).checked_mul(self.kv_format.of_layer(i).entry_len())?;
            sum.checked_add(entries)
        })
    }
}

/// Where consecutive tokens are in a ring of `capacity` entries, as at most two ranges.
fn spans(tokens: Range<usize>, capacity: usize) -> [Range<usize>; 2] {
    let (start, len) = (tokens.start % capacity, tokens.len());
    let first = len.min(capacity - start);
    [start..start + first, 0..len - first]
}

/// Split a range, so that copies of long sessions stay small.
fn parts(range: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    const LEN: usize = 16 << 20;
    let end = range.end;
    range.step_by(LEN).map(move |start| start..end.min(start + LEN))
}

/// FNV-1a over the start of the weight file, which describes everything in it, and its length.
pub(super) fn fingerprint(c: &Container) -> u64 {
    fingerprint_bytes(c.bytes())
}

pub(super) fn fingerprint_bytes(all: &[u8]) -> u64 {
    let start = &all[..all.len().min(1 << 20)];
    let bytes = start.iter().copied().chain((all.len() as u64).to_le_bytes());
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, b| {
        (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// What later tokens overwrite in a session, copied so that it can go back. The backend decides where to.
pub struct Checkpoint {
    position: usize,
    data: Kept,
    recent_tokens: crate::engram::TokenTape,
}

impl Checkpoint {
    pub fn position(&self) -> usize {
        self.position
    }
}

/// Copies of parts of buffers in the CPU's memory, one after another.
pub(super) struct InMemory(Vec<u8>);

impl InMemory {
    pub(super) fn copy(parts: &[(&Buffer, Range<usize>)]) -> Self {
        let mut data = Vec::new();
        for (buffer, range) in parts {
            data.extend_from_slice(&read_bytes(buffer, range.clone()));
        }
        Self(data)
    }

    /// Put the copies back. The parts must be as long as the copied ones.
    pub(super) fn restore(&self, parts: &[(&Buffer, Range<usize>)]) {
        let mut data = &self.0[..];
        for (buffer, range) in parts {
            let from = data.split_off(..range.len()).expect("a checkpoint of this session");
            write_bytes(buffer, range.start, from);
        }
        assert!(data.is_empty());
    }

    pub(super) fn bytes(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.0)
    }
}

/// Where a part of a session's memory is.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    /// Last inputs of the convolutions.
    History,
    /// Keys and values of a sliding layer in the given cache bank.
    Sliding(usize),
    /// Keys and values of a full layer in the given cache bank. Never overwritten while the text continues.
    Full(usize),
}

impl Source {
    fn buffer(self, session: &GpuSession) -> &Buffer {
        match self {
            Self::History => &session.activations,
            Self::Sliding(bank) | Self::Full(bank) => session.cache_buffer(bank),
        }
    }
}

/// Which keys and values to include.
#[derive(Clone, Copy, PartialEq)]
enum Layers {
    All,
    Sliding,
}

impl GpuModel<'_> {
    /// Copy what's needed to return to this point. Takes about 160 MB: full layers only ever add
    /// entries, so theirs can stay where they are.
    pub fn checkpoint(&self, session: &GpuSession) -> Checkpoint {
        Checkpoint {
            position: session.position,
            data: Kept::copy(&self.overwritten(session)),
            recent_tokens: session.recent_tokens.clone(),
        }
    }

    /// What later tokens overwrite.
    fn overwritten<'a>(&self, session: &'a GpuSession) -> Vec<(&'a Buffer, Range<usize>)> {
        let ranges = self.saved_ranges(session, &self.header(session), Layers::Sliding);
        ranges
            .into_iter()
            .map(|(source, range)| (source.buffer(session), range))
            .collect()
    }

    /// Return to a checkpoint of the same session. The session must not have been taken back to
    /// before the checkpoint and continued differently since.
    pub fn rewind(&self, session: &mut GpuSession, checkpoint: &Checkpoint) {
        assert!(checkpoint.position <= session.position, "can't go forward");
        session.position = checkpoint.position;
        session.jumped(true);
        session.recent_tokens = checkpoint.recent_tokens.clone();
        checkpoint.data.restore(&self.overwritten(session));
    }

    /// Forget everything, keeping the memory for another text.
    pub fn restart(&self, session: &mut GpuSession) {
        session.position = 0;
        session.jumped(false);
        session.recent_tokens.clear();
        for (source, range) in self.saved_ranges(session, &self.header(session), Layers::Sliding) {
            assert!(source == Source::History || range.is_empty());
            if source == Source::History {
                write_bytes(&session.activations, range.start, &vec![0; range.len()]);
            }
        }
    }

    fn header(&self, session: &GpuSession) -> Header {
        Header {
            kv_format: session.kv_format,
            model: self.fingerprint,
            position: session.position,
            window: session.window,
        }
    }

    /// The parts of a session's memory to keep, in order, as byte ranges of their buffers.
    fn saved_ranges(&self, session: &GpuSession, header: &Header, layers: Layers) -> Vec<(Source, Range<usize>)> {
        let mut out = Vec::new();
        let bank = session.batches % 2;
        for (run, i) in run_order().into_iter().enumerate() {
            for (copies, len) in self.layout.history[run].iter().zip(HISTORY) {
                let start = (copies[bank] as usize + session.undone * len) * 4;
                out.push((Source::History, start..start + PAST * len * 4));
            }
            if layers == Layers::Sliding && is_full(i) && !session.has_kv_codec() {
                continue;
            }
            let (bank, start, capacity) = session.cache_run(run);
            let source = if is_full(i) {
                Source::Full(bank)
            } else {
                Source::Sliding(bank)
            };
            if is_full(i) && session.has_kv_codec() {
                // Full-run hot buffers are tiny fixed FP16 rings (~1.09 MB/run) that get overwritten
                // after HOT_RING tokens, so checkpoints save the whole hot buffer to make rewind exact.
                if header.position > 0 {
                    let total_bytes = capacity * KvFormat::Bits16.entry_len();
                    out.push((source, start * 2..start * 2 + total_bytes));
                }
                continue;
            }
            let tokens = header.position - header.kept(i)..header.position;
            let mut at = start * 2;
            for len in session.kv_format.of_layer(i).parts() {
                for span in spans(tokens.clone(), capacity) {
                    out.push((source, at + span.start * len..at + span.end * len));
                }
                at += capacity * len;
            }
        }
        out
    }

    /// Save everything needed to continue. An existing file is only replaced once that worked.
    pub fn save(&self, session: &GpuSession, path: &Path) -> Result<()> {
        self.save_at(session, &self.checkpoint(session), path)
    }

    /// Save the session as it was at a checkpoint that it could still [`rewind`](Self::rewind) to.
    pub fn save_at(&self, session: &GpuSession, checkpoint: &Checkpoint, path: &Path) -> Result<()> {
        ensure!(
            !session.has_kv_codec(),
            "saving sessions to disk with --kv-codec is not supported yet; use --kv-bits 8 or 16 for saved sessions"
        );
        assert!(checkpoint.position <= session.position, "can't go forward");
        // Files have no gaps.
        ensure!(
            session.can_save_at(checkpoint.position),
            "part of the text was forgotten"
        );
        let header = Header {
            position: checkpoint.position,
            ..self.header(session)
        };
        let mut partial = path.as_os_str().to_owned();
        partial.push(".partial");
        let write = || -> Result<()> {
            let mut file = BufWriter::new(File::create(&partial)?);
            header.write(&mut file)?;
            let copied = checkpoint.data.bytes();
            let mut copied = &copied[..];
            for (source, range) in self.saved_ranges(session, &header, Layers::All) {
                if let Source::Full(bank) = source {
                    for part in parts(range) {
                        file.write_all(&read_bytes(session.cache_buffer(bank), part))?;
                    }
                } else {
                    file.write_all(copied.split_off(..range.len()).expect("a checkpoint of this session"))?;
                }
            }
            assert!(copied.is_empty());
            if self.has_engrams() {
                file.write_all(&checkpoint.recent_tokens.to_footer())?;
            }
            file.into_inner()?.sync_all()?;
            std::fs::rename(&partial, path)?;
            Ok(())
        };
        write()
            .inspect_err(|_| drop(std::fs::remove_file(&partial)))
            .with_context(|| format!("saving {}", path.display()))
    }

    /// Reopen a saved session, with room for `extra` more tokens. It keeps its format.
    pub fn load(&self, path: &Path, extra: usize) -> Result<GpuSession> {
        self.load_with(path, extra, SLIDING_RING)
            .with_context(|| format!("loading {}", path.display()))
    }

    pub(super) fn load_with(&self, path: &Path, extra: usize, ring: usize) -> Result<GpuSession> {
        let (header, file) = self.open(path)?;
        let context = header.position.checked_add(extra).context("too many tokens")?;
        let mut session = self.session_with(context, header.window, ring, header.kv_format)?;
        self.fill(&mut session, &header, file)?;
        Ok(session)
    }

    /// Fails if a saved session can't replace this one. Changes nothing.
    pub fn check(&self, session: &GpuSession, path: &Path) -> Result<()> {
        self.open_for(session, path).map(drop)
    }

    /// Replace everything in a session with a saved one. After an error, it must be restarted.
    pub fn load_into(&self, session: &mut GpuSession, path: &Path) -> Result<()> {
        let (header, file) = self.open_for(session, path)?;
        self.fill(session, &header, file)
            .with_context(|| format!("loading {}", path.display()))
    }

    fn open_for(&self, session: &GpuSession, path: &Path) -> Result<(Header, BufReader<File>)> {
        let open = || {
            let (header, file) = self.open(path)?;
            ensure!(header.window == session.window, "saved with another window");
            ensure!(
                header.kv_format == session.kv_format,
                "saved with {} KV, not {}",
                header.kv_format.label(),
                session.kv_format.label()
            );
            ensure!(header.position <= session.context, "longer than the context");
            Ok((header, file))
        };
        open().with_context(|| format!("loading {}", path.display()))
    }

    fn open(&self, path: &Path) -> Result<(Header, BufReader<File>)> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut file = BufReader::new(file);
        let header = Header::read(&mut file)?;
        ensure!(
            header.model == self.fingerprint,
            "this session is from different weights"
        );
        let footer = if self.has_engrams() { 16usize } else { 0usize };
        ensure!(
            header
                .file_len()
                .and_then(|n| n.checked_add(footer))
                .is_some_and(|expected| expected as u64 == len),
            "the file is damaged or incomplete"
        );
        Ok((header, file))
    }

    fn fill(&self, session: &mut GpuSession, header: &Header, mut file: BufReader<File>) -> Result<()> {
        session.position = header.position;
        session.jumped(false);
        for (source, range) in self.saved_ranges(session, header, Layers::All) {
            for part in parts(range) {
                let mut data = vec![0; part.len()];
                file.read_exact(&mut data)?;
                write_bytes(source.buffer(session), part.start, &data);
            }
        }
        if self.has_engrams() {
            let mut footer = [0u8; 16];
            file.read_exact(&mut footer)?;
            session.recent_tokens = crate::engram::TokenTape::from_footer(&footer)?;
        } else {
            session.recent_tokens.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_follow_the_ring() {
        assert_eq!(spans(0..3, 8), [0..3, 0..0]);
        assert_eq!(spans(6..11, 8), [6..8, 0..3]);
        assert_eq!(spans(8..16, 8), [0..8, 0..0]);
        // Covers each token's slot once, in order.
        for start in 0..20 {
            let slots: Vec<usize> = spans(start..start + 7, 8).into_iter().flatten().collect();
            assert_eq!(slots, (start..start + 7).map(|t| t % 8).collect::<Vec<_>>());
        }
    }

    #[test]
    fn headers_round_trip_and_reject_other_files() {
        let header = Header {
            kv_format: KvFormat::Bits8,
            model: 7,
            position: 5000,
            window: 1024,
        };
        let mut bytes = Vec::new();
        header.write(&mut bytes).unwrap();
        assert_eq!(bytes.len(), HEADER_LEN);
        let read = Header::read(&mut &bytes[..]).unwrap();
        assert_eq!(read.kv_format, KvFormat::Bits8);
        assert_eq!((read.model, read.position, read.window), (7, 5000, 1024));
        assert_eq!((read.kept(0), read.kept(5)), (1024, 5000));
        assert!(Header::read(&mut &bytes[..20]).is_err());
        bytes[0] = b'X';
        assert!(Header::read(&mut &bytes[..]).is_err());
        let huge = Header {
            kv_format: KvFormat::Bits8,
            model: 7,
            position: usize::MAX / 2,
            window: 1024,
        };
        assert_eq!(huge.file_len(), None);
    }

    /// Going back and taking another path must be the same as never having left it.
    #[test]
    #[ignore = "needs the model file and a GPU"]
    fn rewinding_changes_nothing() {
        let c = Container::open(&crate::models::find_neutrino()).unwrap();
        let model = Model::load(&c).unwrap();
        let mut gpu = GpuModel::new(&c, &model).unwrap();
        for format in KvFormat::ALL {
            gpu.kv_format = format;
            println!("{format:?}");
            let tokens: Vec<u32> = (0..60).map(|i| (i * i * 7919 + 13) % 200_000).collect();
            let (shared, rest) = tokens.split_at(30);
            let detour: Vec<u32> = rest.iter().map(|t| t + 1).collect();
            let mut session = gpu.session_with(60, 12, 16, gpu.kv_format).unwrap();
            gpu.forward_in(&mut session, shared, 5, false).unwrap();
            let checkpoint = gpu.checkpoint(&session);
            let want = gpu.forward_in(&mut session, rest, 5, true).unwrap();
            // An odd number of batches, so the other copy of the history is current.
            gpu.rewind(&mut session, &checkpoint);
            assert!(gpu.forward_in(&mut session, &detour[..21], 5, true).unwrap() != want);
            gpu.rewind(&mut session, &checkpoint);
            assert!(
                gpu.forward_in(&mut session, rest, 5, true).unwrap() == want,
                "after rewinding"
            );
            // Saved at the checkpoint although the session went on, and loaded over something else.
            let path = std::env::temp_dir().join(format!("cherrin-test-at-{}.session", std::process::id()));
            gpu.save_at(&session, &checkpoint, &path).unwrap();
            let mut other = gpu.session_with(70, 12, 40, gpu.kv_format).unwrap();
            gpu.forward_in(&mut other, &detour, 7, false).unwrap();
            gpu.load_into(&mut other, &path).unwrap();
            assert!(
                gpu.forward_in(&mut other, rest, 5, true).unwrap() == want,
                "after loading"
            );
            let mut small = gpu.session_with(29, 12, 16, gpu.kv_format).unwrap();
            assert!(gpu.load_into(&mut small, &path).is_err(), "loaded more than fits");
            for other in KvFormat::ALL.into_iter().filter(|&f| f != gpu.kv_format) {
                let mut other = gpu.session_with(70, 12, 40, other).unwrap();
                assert!(gpu.load_into(&mut other, &path).is_err(), "loaded another format");
            }
            std::fs::remove_file(&path).unwrap();
            gpu.restart(&mut session);
            gpu.forward_in(&mut session, shared, 5, false).unwrap();
            assert!(
                gpu.forward_in(&mut session, rest, 5, true).unwrap() == want,
                "after restarting"
            );
        }
    }

    /// Saving, reopening with more room and continuing must change nothing.
    #[test]
    #[ignore = "needs the model file and a GPU"]
    fn saved_sessions_continue_exactly() {
        let c = Container::open(&crate::models::find_neutrino()).unwrap();
        let model = Model::load(&c).unwrap();
        let mut gpu = GpuModel::new(&c, &model).unwrap();
        for format in KvFormat::ALL {
            gpu.kv_format = format;
            println!("{format:?}");
            let tokens: Vec<u32> = (0..60).map(|i| (i * i * 7919 + 13) % 200_000).collect();
            let path = std::env::temp_dir().join(format!("cherrin-test-{}.session", std::process::id()));
            // 3 tokens leave empty slots; after 41 the small ring has wrapped.
            for split in [3, 41] {
                let mut session = gpu.session_with(split, 12, 16, gpu.kv_format).unwrap();
                gpu.forward_in(&mut session, &tokens[..split], 5, false).unwrap();
                gpu.save(&session, &path).unwrap();
                let mut whole = gpu.session_with(60, 12, 16, gpu.kv_format).unwrap();
                gpu.forward_in(&mut whole, &tokens[..split], 5, false).unwrap();
                let want = gpu.forward_in(&mut whole, &tokens[split..], 5, true).unwrap();
                let mut reopened = gpu.load_with(&path, 60 - split, 40).unwrap();
                assert_eq!(reopened.position(), split);
                assert!(gpu.forward_in(&mut reopened, &tokens[split..], 5, true).unwrap() == want);
            }
            let bytes = std::fs::read(&path).unwrap();
            std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
            assert!(gpu.load(&path, 1).is_err(), "accepted a cut-off file");
            std::fs::remove_file(&path).unwrap();
        }
    }
}
