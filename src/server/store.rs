//! Sessions on disk, found by the tokens they've read.
//!
//! Each is a `.session` file, and a `.tokens` file that is written last, so that a session without
//! one is known to be incomplete.
use std::{
    collections::HashSet,
    fs::{self, File},
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{Context, Result, ensure};

/// What an entry is for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Tools and system messages, which many conversations start with.
    Shared,
    /// Replaced when more of the same conversation is saved.
    Conversation,
}

struct Entry {
    name: String,
    kind: Kind,
    tokens: Vec<u32>,
    bytes: u64,
    used: SystemTime,
}

pub struct Store {
    dir: PathBuf,
    /// Most bytes to keep.
    budget: u64,
    entries: Vec<Entry>,
}

impl Store {
    pub fn open(dir: &Path, budget: u64) -> Result<Self> {
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        // Sessions reveal what was said.
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
            .create(dir)
            .with_context(|| format!("creating {}", dir.display()))?;
        let mut store = Self {
            dir: dir.to_owned(),
            budget,
            entries: Vec::new(),
        };
        for file in fs::read_dir(dir)? {
            let path = file?.path();
            if path.extension().is_some_and(|e| e == "tokens")
                && let Some(entry) = store.read_entry(&path)
            {
                store.entries.push(entry);
            }
        }
        // Clean up temp files and orphan `.session` files left behind by interrupted saves.
        let valid: HashSet<&str> = store.entries.iter().map(|e| e.name.as_str()).collect();
        for file in fs::read_dir(dir)? {
            let path = file?.path();
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let is_tmp = file_name.ends_with(".tokens.tmp");
            let is_orphan_session = path.extension().is_some_and(|e| e == "session")
                && path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_none_or(|s| !valid.contains(s));
            if is_tmp || is_orphan_session {
                let _ = fs::remove_file(&path);
            }
        }
        store.trim(0);
        Ok(store)
    }

    fn read_entry(&self, path: &Path) -> Option<Entry> {
        let name = path.file_stem()?.to_str()?.to_owned();
        let session = fs::metadata(self.path(&name, "session")).ok()?;
        let bytes = fs::read(path).ok()?;
        let (words, rest) = bytes.as_chunks::<4>();
        let (kind, tokens) = words.split_first()?;
        let kind = match u32::from_le_bytes(*kind) {
            0 => Kind::Shared,
            1 => Kind::Conversation,
            _ => return None,
        };
        let tokens: Vec<u32> = tokens.iter().map(|w| u32::from_le_bytes(*w)).collect();
        (rest.is_empty() && name == name_of(&tokens)).then_some(Entry {
            name,
            kind,
            tokens,
            bytes: session.len(),
            used: session.modified().ok()?,
        })
    }

    fn path(&self, name: &str, extension: &str) -> PathBuf {
        self.dir.join(format!("{name}.{extension}"))
    }

    pub fn has(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    /// The session that has read the most of these tokens, and nothing else.
    pub fn find(&self, tokens: &[u32]) -> Option<(PathBuf, Vec<u32>)> {
        let matching = self.entries.iter().filter(|e| tokens.starts_with(&e.tokens));
        let best = matching.max_by_key(|e| e.tokens.len())?;
        Some((self.path(&best.name, "session"), best.tokens.clone()))
    }

    /// Remember that a session was useful.
    pub fn touch(&mut self, tokens: &[u32]) {
        let now = SystemTime::now();
        if let Some(entry) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            entry.used = now;
            let path = self.dir.join(format!("{}.session", entry.name));
            // Only matters for what to delete first after a restart.
            let _ = File::options()
                .append(true)
                .open(path)
                .and_then(|f| f.set_modified(now));
        }
    }

    /// Stop using a session that couldn't be loaded. Its files stay.
    pub fn forget(&mut self, tokens: &[u32]) {
        self.entries.retain(|e| e.tokens != tokens);
    }

    /// Add a session that `save` writes to the path it's given.
    pub fn add(&mut self, kind: Kind, tokens: &[u32], save: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        let name = name_of(tokens);
        let (session, list) = (self.path(&name, "session"), self.path(&name, "tokens"));
        self.remove(|e| e.name == name);
        save(&session)?;
        let bytes = fs::metadata(&session)?.len();
        if bytes > self.budget {
            fs::remove_file(&session)?;
            ensure!(bytes <= self.budget, "a session of {bytes} bytes is over the limit");
        }
        let words = [kind as u32].into_iter().chain(tokens.iter().copied());
        let tmp = self.path(&name, "tokens.tmp");
        let write_tokens = fs::write(&tmp, words.flat_map(u32::to_le_bytes).collect::<Vec<u8>>())
            .and_then(|()| fs::rename(&tmp, &list));
        if let Err(error) = write_tokens {
            let _ = fs::remove_file(&tmp);
            let _ = fs::remove_file(&session);
            return Err(error.into());
        }
        if kind == Kind::Conversation {
            self.remove(|e| e.kind == Kind::Conversation && tokens.starts_with(&e.tokens));
        }
        self.trim(bytes);
        self.entries.push(Entry {
            name,
            kind,
            tokens: tokens.to_vec(),
            bytes,
            used: SystemTime::now(),
        });
        Ok(())
    }

    /// Make room for `extra` bytes, starting with what wasn't used for longest.
    fn trim(&mut self, extra: u64) {
        while self.entries.iter().map(|e| e.bytes).sum::<u64>() + extra > self.budget {
            let Some(oldest) = self.entries.iter().min_by_key(|e| e.used).map(|e| e.name.clone()) else {
                return;
            };
            self.remove(|e| e.name == oldest);
        }
    }

    /// Delete the files of matching entries.
    fn remove(&mut self, matches: impl Fn(&Entry) -> bool) {
        let gone: Vec<Entry> = self.entries.extract_if(.., |e| matches(e)).collect();
        for entry in gone {
            for extension in ["tokens", "session"] {
                let path = self.path(&entry.name, extension);
                if let Err(error) = fs::remove_file(&path) {
                    super::status::line(&format!("[deleting {}: {error}]", path.display()));
                }
            }
        }
    }
}

/// FNV-1a. Entries with the same name replace each other, and tokens are always compared.
fn name_of(tokens: &[u32]) -> String {
    let bytes = tokens.iter().flat_map(|t| t.to_le_bytes());
    let hash = bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    format!("{hash:016x}")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A new folder that is deleted afterwards.
    pub(crate) struct Folder(pub PathBuf);

    impl Folder {
        pub(crate) fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("cherrin-{name}-{}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn finds_replaces_and_trims() {
        let folder = Folder::new("store");
        let mut store = Store::open(&folder.0, 100).unwrap();
        let write = |bytes: usize| move |path: &Path| Ok(fs::write(path, vec![0; bytes])?);
        store.add(Kind::Shared, &[1, 2], write(10)).unwrap();
        store.add(Kind::Conversation, &[1, 2, 3], write(20)).unwrap();
        let found = |store: &Store, tokens: &[u32]| store.find(tokens).map(|f| f.1);
        assert_eq!(found(&store, &[1, 2, 3, 4]), Some(vec![1, 2, 3]));
        assert_eq!(found(&store, &[1, 2, 4]), Some(vec![1, 2]));
        assert_eq!(found(&store, &[1]), None);
        // The longer conversation replaces the shorter one, but not what's shared.
        store.add(Kind::Conversation, &[1, 2, 3, 4], write(30)).unwrap();
        assert!(!store.has(&[1, 2, 3]) && store.has(&[1, 2]));
        // Failed saves leave nothing behind, and neither do ones that are too big.
        assert!(store.add(Kind::Shared, &[8], |_| anyhow::bail!("disk full")).is_err());
        assert!(store.add(Kind::Shared, &[8], write(101)).is_err());
        assert_eq!(fs::read_dir(&folder.0).unwrap().count(), 4);

        // Everything is still there after a restart, while incomplete files and temp files are removed.
        let orphan = folder.0.join("0123.session");
        let temp = folder.0.join("9999.tokens.tmp");
        fs::write(&orphan, [0; 50]).unwrap();
        fs::write(&temp, [0; 12]).unwrap();
        let mut store = Store::open(&folder.0, 100).unwrap();
        assert!(store.has(&[1, 2]) && store.has(&[1, 2, 3, 4]) && store.entries.len() == 2);
        assert!(!orphan.exists() && !temp.exists());
        // Makes room by deleting what wasn't used for longest.
        store.touch(&[1, 2]);
        store.add(Kind::Conversation, &[9], write(70)).unwrap();
        assert!(store.has(&[1, 2]) && store.has(&[9]) && !store.has(&[1, 2, 3, 4]));
    }
}
