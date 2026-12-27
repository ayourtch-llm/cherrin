//! Model catalog, `./models/` layout, and component auto-discovery.
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
};

use anyhow::{Result, bail};

pub const DEFAULT_MODELS_DIR: &str = "models";
pub const LEGACY_MODELS_DIR: &str = "model";

pub const TOKENIZER_REL: &str = "tokenizer.json";
pub const TOKENIZER_URL: &str = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/tokenizer.json";
pub const TOKENIZER_SHA256: &str = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6";

pub const DRAFT_REL: &str = "draft/neutrino-2-draft-mac-v4.weights";
pub const DRAFT_URL: &str =
    "https://huggingface.co/FermionResearch/Neutrino-2-Draft/resolve/main/neutrino-2-draft-mac-v4.weights";
pub const DRAFT_SHA256: &str = "3e9c7f4fd60bd39d76e811ddfdb32371c8b693ee0a0947aad8f2c3b00f40ac69";

pub const VISION_REL: &str = "vision/inkling-2-mini-vision.safetensors";
pub const VISION_SOURCE_URL: &str =
    "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors";
pub const VISION_SHA256: &str = "2d43e37dcc86ed0a3bcde1ec79d6d8bfd54ca3aab54defb50aafc1b80eee41c7";

/// A file bundled alongside a model's main weights (e.g. license or notice).
#[derive(Clone, Copy, Debug)]
pub struct ExtraFile {
    pub rel: &'static str,
    pub url: &'static str,
}

/// Built-in models that `cherrin download` knows how to fetch and `--model <NAME>` resolves automatically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownModel {
    Neutrino2,
    Majorana1,
    Majorana1_15Bpw,
    CherrinBig,
    CherrinA2P1,
    CherrinA1,
}

impl KnownModel {
    pub const ALL: [Self; 6] = [
        Self::CherrinBig,
        Self::CherrinA2P1,
        Self::CherrinA1,
        Self::Majorana1,
        Self::Majorana1_15Bpw,
        Self::Neutrino2,
    ];

    /// Parse a canonical model name or short alias.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cherrin-big" => Some(Self::CherrinBig),
            "cherrin-a2-p1" | "cherrin-a2" => Some(Self::CherrinA2P1),
            "cherrin-a1" | "cherrin" => Some(Self::CherrinA1),
            "neutrino-2" | "neutrino" => Some(Self::Neutrino2),
            "majorana-1" | "majorana" => Some(Self::Majorana1),
            "majorana-1-1.5bpw" | "majorana-1.5bpw" | "majorana-1.5" => Some(Self::Majorana1_15Bpw),
            _ => None,
        }
    }

    pub const fn id(self) -> &'static str {
        match self {
            Self::CherrinBig => "cherrin-big",
            Self::CherrinA2P1 => "cherrin-a2-p1",
            Self::CherrinA1 => "cherrin-a1",
            Self::Neutrino2 => "neutrino-2",
            Self::Majorana1 => "majorana-1",
            Self::Majorana1_15Bpw => "majorana-1-1.5bpw",
        }
    }

    /// Relative path inside `./models/`.
    pub const fn weight_rel(self) -> &'static str {
        match self {
            Self::CherrinBig => "cherrin-big/cherrin-big.weights",
            Self::CherrinA2P1 => "cherrin-a2-p1/cherrin-a2-p1.weights",
            Self::CherrinA1 => "cherrin-a1/cherrin-a1.weights",
            Self::Neutrino2 => "neutrino-2/neutrino-2-mac.weights",
            Self::Majorana1 => "majorana-1/Majorana-1.gguf",
            Self::Majorana1_15Bpw => "majorana-1-1.5bpw/Majorana-1-1.5bpw.gguf",
        }
    }

    /// Flat filename used in legacy `./model/` checkouts.
    pub const fn legacy_rel(self) -> &'static str {
        match self {
            Self::CherrinBig => "cherrin-big.weights",
            Self::CherrinA2P1 => "cherrin-a2-p1.weights",
            Self::CherrinA1 => "cherrin-a1.weights",
            Self::Neutrino2 => "neutrino-2-mac.weights",
            Self::Majorana1 => "Majorana-1.gguf",
            Self::Majorana1_15Bpw => "Majorana-1-1.5bpw.gguf",
        }
    }

    pub const fn url(self) -> &'static str {
        match self {
            Self::CherrinBig => "https://huggingface.co/ayourtch/cherrin/resolve/main/cherrin-big.weights",
            Self::CherrinA2P1 => "https://huggingface.co/ayourtch/cherrin/resolve/main/cherrin-a2-p1.weights",
            Self::CherrinA1 => "https://huggingface.co/ayourtch/cherrin/resolve/main/cherrin-a1.weights",
            Self::Neutrino2 => "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights",
            Self::Majorana1 => "https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/resolve/main/Majorana-1.gguf",
            Self::Majorana1_15Bpw => {
                "https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/resolve/9333f1b0f6e2fbab06a50ba67f634b5e240a1aa3/Majorana-1-1.5bpw.gguf"
            }
        }
    }

    pub const fn sha256(self) -> &'static str {
        match self {
            Self::CherrinBig => "ab9e76b831bc001dc0d386f3bc73ab490c8d0344b6ac70d67662933f09b800f3",
            Self::CherrinA2P1 => "134c852bed285e9f3d13c7da9637cff3e8dda840a3dbad5a631dfb54e3d4543f",
            Self::CherrinA1 => "4d746e49236c5052b4a8dc9a37501d2e432ce19ce2a868ef34b2a6c5dbd9832e",
            Self::Neutrino2 => "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2",
            Self::Majorana1 => "8dd84ba41d4c79b6f022b61d35b27aed83d567324eeb1d096718cc6a3fac878e",
            Self::Majorana1_15Bpw => "96c19cc3b9dfc9c260f405e17746612ca93fc5f4b4e10cf2a373a9496f4d9078",
        }
    }

    pub const fn extras(self) -> &'static [ExtraFile] {
        match self {
            Self::CherrinBig => &[ExtraFile {
                rel: "cherrin-big/LICENSE",
                url: "https://huggingface.co/ayourtch/cherrin/resolve/main/LICENSE",
            }],
            Self::CherrinA2P1 => &[ExtraFile {
                rel: "cherrin-a2-p1/LICENSE",
                url: "https://huggingface.co/ayourtch/cherrin/resolve/main/LICENSE",
            }],
            Self::CherrinA1 => &[ExtraFile {
                rel: "cherrin-a1/LICENSE",
                url: "https://huggingface.co/ayourtch/cherrin/resolve/main/LICENSE",
            }],
            Self::Neutrino2 => &[
                ExtraFile {
                    rel: "neutrino-2/LICENSE.md",
                    url: "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/LICENSE.md",
                },
                ExtraFile {
                    rel: "neutrino-2/NOTICE",
                    url: "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/NOTICE",
                },
            ],
            Self::Majorana1 => &[ExtraFile {
                rel: "majorana-1/LICENSE",
                url: "https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/resolve/main/LICENSE",
            }],
            Self::Majorana1_15Bpw => &[ExtraFile {
                rel: "majorana-1-1.5bpw/LICENSE",
                url: "https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/resolve/main/LICENSE",
            }],
        }
    }

    /// Look up this model's weight file under `models_dir`, falling back to legacy `model/`.
    pub fn find_in(self, models_dir: &Path) -> Option<PathBuf> {
        let candidates = [models_dir.join(self.weight_rel()), models_dir.join(self.legacy_rel())];
        if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
            return Some(found);
        }
        if models_dir == Path::new(DEFAULT_MODELS_DIR) {
            let legacy = Path::new(LEGACY_MODELS_DIR).join(self.legacy_rel());
            if legacy.is_file() {
                return Some(legacy);
            }
        }
        None
    }
}

/// Resolve `--model <NAME|FILE>` (or auto-select the first installed model when `spec` is `None`).
pub fn resolve_model(spec: Option<&str>, models_dir: &Path, auto_discover: bool) -> Result<PathBuf> {
    if let Some(spec) = spec {
        let literal = Path::new(spec);
        if literal.is_file() {
            return Ok(literal.to_path_buf());
        }
        if let Some(known) = KnownModel::from_name(spec) {
            if let Some(found) = known.find_in(models_dir) {
                return Ok(found);
            }
            bail!(
                "model `{}` is not downloaded in `{}`; run `cherrin download {}`",
                known.id(),
                models_dir.display(),
                known.id()
            );
        }
        return Ok(literal.to_path_buf());
    }
    if !auto_discover {
        bail!("--no-auto requires an explicit --model <NAME|FILE> (or CHERRIN_MODEL)");
    }
    for known in KnownModel::ALL {
        if let Some(found) = known.find_in(models_dir) {
            return Ok(found);
        }
    }
    bail!(
        "no model weights found in `{}`; run `cherrin download cherrin-big`, `cherrin download cherrin-a1`, or `cherrin download majorana-1`",
        models_dir.display()
    )
}

/// Candidate directories to search for shared components (`tokenizer.json`, `draft/`, `vision/`).
fn search_roots(model_path: &Path, models_dir: &Path) -> Vec<PathBuf> {
    let mut roots = vec![models_dir.to_path_buf()];
    if let Some(dir) = model_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        roots.push(dir.to_path_buf());
        if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            roots.push(parent.to_path_buf());
        }
    }
    if models_dir == Path::new(DEFAULT_MODELS_DIR) {
        roots.push(PathBuf::from(LEGACY_MODELS_DIR));
    }
    roots
}

/// Resolve the tokenizer path: explicit path, `models/tokenizer.json`, sibling/parent of `--model`, or legacy `model/`.
pub fn resolve_tokenizer(explicit: Option<&Path>, model_path: &Path, models_dir: &Path) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    for root in search_roots(model_path, models_dir) {
        let candidate = root.join(TOKENIZER_REL);
        if candidate.is_file() {
            return candidate;
        }
    }
    models_dir.join(TOKENIZER_REL)
}

/// Resolve an optional shared component (`draft` / MTP or `vision`).
/// With `auto_discover = false` (`--no-auto`), only an explicit path loads it.
pub fn resolve_optional(
    explicit: Option<&OsStr>,
    rel: &str,
    model_path: &Path,
    models_dir: &Path,
    auto_discover: bool,
) -> Option<PathBuf> {
    match explicit {
        Some(choice) if choice == "off" => None,
        Some(path) => Some(PathBuf::from(path)),
        None if !auto_discover => None,
        None => search_roots(model_path, models_dir)
            .into_iter()
            .map(|root| root.join(rel))
            .find(|p| p.is_file()),
    }
}

/// Convenience lookups for unit/integration tests that accept either `./models/` or legacy `./model/`.
pub fn find_neutrino() -> PathBuf {
    KnownModel::Neutrino2
        .find_in(Path::new(DEFAULT_MODELS_DIR))
        .unwrap_or_else(|| Path::new(DEFAULT_MODELS_DIR).join(KnownModel::Neutrino2.weight_rel()))
}

pub fn find_majorana() -> Option<PathBuf> {
    KnownModel::Majorana1.find_in(Path::new(DEFAULT_MODELS_DIR))
}

pub fn find_tokenizer() -> PathBuf {
    resolve_tokenizer(None, Path::new(""), Path::new(DEFAULT_MODELS_DIR))
}

pub fn find_draft() -> PathBuf {
    resolve_optional(None, DRAFT_REL, Path::new(""), Path::new(DEFAULT_MODELS_DIR), true)
        .unwrap_or_else(|| Path::new(DEFAULT_MODELS_DIR).join(DRAFT_REL))
}

pub fn find_vision() -> PathBuf {
    resolve_optional(None, VISION_REL, Path::new(""), Path::new(DEFAULT_MODELS_DIR), true)
        .unwrap_or_else(|| Path::new(DEFAULT_MODELS_DIR).join(VISION_REL))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cherrin-models-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolves_known_models_and_goodies_with_and_without_auto() {
        let root = temp_dir("resolve");
        let maj = root.join(KnownModel::Majorana1.weight_rel());
        let neu = root.join(KnownModel::Neutrino2.weight_rel());
        let tok = root.join(TOKENIZER_REL);
        let draft = root.join(DRAFT_REL);
        let vision = root.join(VISION_REL);
        for p in [&maj, &neu, &tok, &draft, &vision] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"ok").unwrap();
        }

        // Auto mode prefers Majorana-1 when only Majorana-1 and Neutrino-2 are installed.
        assert_eq!(resolve_model(None, &root, true).unwrap(), maj);
        assert_eq!(resolve_model(Some("majorana-1"), &root, true).unwrap(), maj);
        assert_eq!(resolve_model(Some("majorana"), &root, true).unwrap(), maj);
        assert_eq!(resolve_model(Some("neutrino-2"), &root, true).unwrap(), neu);
        assert_eq!(KnownModel::from_name("cherrin-big"), Some(KnownModel::CherrinBig));
        assert_eq!(KnownModel::from_name("cherrin-a2-p1"), Some(KnownModel::CherrinA2P1));
        assert_eq!(KnownModel::from_name("cherrin-a2"), Some(KnownModel::CherrinA2P1));
        assert_eq!(KnownModel::from_name("cherrin-a1"), Some(KnownModel::CherrinA1));
        assert_eq!(KnownModel::from_name("cherrin"), Some(KnownModel::CherrinA1));
        assert_eq!(resolve_tokenizer(None, &maj, &root), tok);
        assert_eq!(
            resolve_optional(None, DRAFT_REL, &maj, &root, true),
            Some(draft.clone())
        );
        assert_eq!(
            resolve_optional(None, VISION_REL, &maj, &root, true),
            Some(vision.clone())
        );

        // Explicit-only mode (--no-auto) refuses implicit model and skips draft/vision unless named.
        assert!(resolve_model(None, &root, false).is_err());
        assert_eq!(resolve_model(Some("majorana-1"), &root, false).unwrap(), maj);
        assert_eq!(resolve_optional(None, DRAFT_REL, &maj, &root, false), None);
        assert_eq!(resolve_optional(None, VISION_REL, &maj, &root, false), None);
        assert_eq!(
            resolve_optional(Some(draft.as_os_str()), DRAFT_REL, &maj, &root, false),
            Some(draft)
        );
        assert_eq!(
            resolve_optional(Some(OsStr::new("off")), VISION_REL, &maj, &root, true),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
