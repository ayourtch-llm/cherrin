//! Pure-Rust resumable model and component downloader (`cherrin download`).
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    thread,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use ureq::Agent;

use crate::models::{
    DRAFT_REL, DRAFT_SHA256, DRAFT_URL, KnownModel, TOKENIZER_REL, TOKENIZER_SHA256, TOKENIZER_URL, VISION_REL,
    VISION_SHA256, VISION_SOURCE_URL,
};

const RETRIES: u32 = 5;
const IO_BUF: usize = 256 << 10;
/// Chunk size for byte-range extraction of the Inkling-2-Mini vision encoder.
const VISION_PART: u64 = 32 << 20;

#[derive(Clone, Debug)]
pub struct DownloadOptions {
    pub models_dir: PathBuf,
    pub with_draft: bool,
    pub with_vision: bool,
}

/// Download a known model and all its required/optional components into `opts.models_dir`.
pub fn download_model(model: KnownModel, opts: &DownloadOptions) -> Result<()> {
    let agent = build_agent()?;
    let dir = &opts.models_dir;

    println!("Downloading {} into {}/", model.id(), dir.display());

    // 1. Shared tokenizer.
    download_file(&agent, TOKENIZER_URL, &dir.join(TOKENIZER_REL), Some(TOKENIZER_SHA256))?;

    // 2. Main model weights and license/notice files.
    download_file(&agent, model.url(), &dir.join(model.weight_rel()), Some(model.sha256()))?;
    for extra in model.extras() {
        download_file(&agent, extra.url, &dir.join(extra.rel), None)?;
    }

    // 3. Optional speculative draft / MTP head (speeds up both Neutrino-2 and Majorana-1).
    if opts.with_draft {
        download_file(&agent, DRAFT_URL, &dir.join(DRAFT_REL), Some(DRAFT_SHA256))?;
    }

    // 4. Optional Inkling-2-Mini vision encoder (streamed via HTTP Range).
    if opts.with_vision {
        download_vision(&agent, &dir.join(VISION_REL))?;
    }

    println!(
        "Done. Try: cherrin chat --model {} \"Why is the sky blue?\"",
        model.id()
    );
    Ok(())
}

fn build_agent() -> Result<Agent> {
    let config = Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .max_redirects(10)
        .http_status_as_error(false);
    let config = encrypted(config)?;
    Ok(config.build().into())
}

#[cfg(all(feature = "https", any(target_arch = "x86_64", target_arch = "aarch64")))]
fn encrypted(
    config: ureq::config::ConfigBuilder<ureq::typestate::AgentScope>,
) -> Result<ureq::config::ConfigBuilder<ureq::typestate::AgentScope>> {
    #[cfg(target_arch = "x86_64")]
    let able = is_x86_feature_detected!("aes")
        && is_x86_feature_detected!("pclmulqdq")
        && is_x86_feature_detected!("ssse3")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("adx");
    #[cfg(target_arch = "aarch64")]
    let able = std::arch::is_aarch64_feature_detected!("aes")
        && std::arch::is_aarch64_feature_detected!("pmull")
        && std::arch::is_aarch64_feature_detected!("sha2");
    ensure!(
        able,
        "https downloads need AES/ADX CPU instructions; download the files externally into ./models/"
    );
    let provider = std::sync::Arc::new(rustls_graviola::default_provider());
    let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(provider);
    Ok(config.tls_config(tls.build()))
}

#[cfg(not(all(feature = "https", any(target_arch = "x86_64", target_arch = "aarch64"))))]
fn encrypted(
    _: ureq::config::ConfigBuilder<ureq::typestate::AgentScope>,
) -> Result<ureq::config::ConfigBuilder<ureq::typestate::AgentScope>> {
    bail!("this build of cherrin has no https support; rebuild with default features to use `cherrin download`")
}

/// Download a file to `dest` with resume via `<dest>.partial` and optional SHA-256 verification.
pub fn download_file(agent: &Agent, url: &str, dest: &Path, expected_sha256: Option<&str>) -> Result<()> {
    if dest.is_file() {
        if let Some(want) = expected_sha256 {
            let got = sha256_file(dest)?;
            if got == want {
                println!("  [ok] {} (verified)", dest.display());
                return Ok(());
            }
            eprintln!("  [warn] {} has wrong checksum ({got}), re-downloading", dest.display());
        } else {
            println!("  [ok] {}", dest.display());
            return Ok(());
        }
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let partial = partial_path(dest);
    if let (true, Some(want)) = (partial.is_file(), expected_sha256)
        && sha256_file(&partial)? == want
    {
        fs::rename(&partial, dest)?;
        println!("  [ok] {} (finished from partial)", dest.display());
        return Ok(());
    }

    println!("  [get] {}", dest.display());
    for attempt in 0..=RETRIES {
        let existing = partial.metadata().map(|m| m.len()).unwrap_or(0);
        let mut req = agent.get(url);
        if existing > 0 {
            req = req.header("Range", format!("bytes={existing}-"));
        }
        let resp = match req.call() {
            Ok(resp) => resp,
            Err(err) if attempt < RETRIES => {
                let wait = (1u64 << attempt).min(30);
                eprintln!("\n  [retry in {wait}s: {err}]");
                thread::sleep(Duration::from_secs(wait));
                continue;
            }
            Err(err) => return Err(err).with_context(|| format!("downloading {url}")),
        };
        let status = resp.status().as_u16();
        if matches!(status, 429 | 500 | 502 | 503 | 504) && attempt < RETRIES {
            let wait = (1u64 << attempt).min(30);
            eprintln!("\n  [HTTP {status}, retry in {wait}s]");
            thread::sleep(Duration::from_secs(wait));
            continue;
        }
        if status == 416 && existing > 0 {
            // Partial is already at or past EOF; verify below (or restart if corrupt).
            break;
        }
        ensure!(
            status == 200 || status == 206,
            "downloading {url}: server returned HTTP {status}"
        );

        let resume = status == 206 && existing > 0;
        let content_len = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok()?.parse::<u64>().ok());
        let total = content_len.map(|len| if resume { existing + len } else { len });

        let mut file = if resume {
            let mut f = OpenOptions::new().write(true).open(&partial)?;
            f.seek(SeekFrom::End(0))?;
            f
        } else {
            File::create(&partial)?
        };
        let mut written = if resume { existing } else { 0 };
        let mut reader = resp.into_body().into_reader();
        let mut buf = vec![0u8; IO_BUF];
        let mut last_mb = written >> 20;
        let mut read_err = None;
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    file.write_all(&buf[..n])?;
                    written += n as u64;
                    let mb = written >> 20;
                    if mb != last_mb {
                        last_mb = mb;
                        print_progress(written, total);
                    }
                }
                Err(e) => {
                    read_err = Some(e);
                    break;
                }
            }
        }
        file.flush()?;
        if let Some(e) = read_err {
            if attempt < RETRIES {
                let wait = (1u64 << attempt).min(30);
                eprintln!("\n  [interrupted: {e}; retrying in {wait}s]");
                thread::sleep(Duration::from_secs(wait));
                continue;
            }
            return Err(e).with_context(|| format!("reading {url}"));
        }
        if total.is_some_and(|t| t >= (1 << 20)) || written >= (1 << 20) {
            print_progress(written, total);
            eprintln!();
        }
        break;
    }

    if let Some(want) = expected_sha256 {
        let got = sha256_file(&partial)?;
        if got != want {
            let _ = fs::remove_file(&partial);
            bail!(
                "{} failed SHA-256 check (got {got}, expected {want}); removed partial file",
                dest.display()
            );
        }
    }
    fs::rename(&partial, dest)?;
    Ok(())
}

/// Extract only the `model.visual.*` tensors from Inkling-2-Mini via HTTP Range requests (637 MB).
pub fn download_vision(agent: &Agent, dest: &Path) -> Result<()> {
    if dest.is_file() {
        let got = sha256_file(dest)?;
        if got == VISION_SHA256 {
            println!("  [ok] {} (verified)", dest.display());
            return Ok(());
        }
        eprintln!("  [warn] {} has wrong checksum ({got}), re-downloading", dest.display());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    println!("  [get] {} (vision tensors from Inkling-2-Mini)", dest.display());

    let len_bytes = fetch_range(agent, VISION_SOURCE_URL, 0, 8)?;
    let header_len = u64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
    let raw_header = fetch_range(agent, VISION_SOURCE_URL, 8, header_len)?;
    let tensors: BTreeMap<String, Value> =
        serde_json::from_slice(&raw_header).context("parsing Inkling-2-Mini safetensors header")?;

    let mut chosen: Vec<(String, Value, u64, u64)> = Vec::new();
    for (name, tensor) in tensors {
        if !name.starts_with("model.visual.") {
            continue;
        }
        let offsets = tensor["data_offsets"]
            .as_array()
            .filter(|a| a.len() == 2)
            .context("invalid data_offsets in safetensors header")?;
        let start = offsets[0].as_u64().context("invalid start offset")?;
        let end = offsets[1].as_u64().context("invalid end offset")?;
        chosen.push((name, tensor, start, end));
    }
    ensure!(
        !chosen.is_empty(),
        "no model.visual.* tensors found in remote safetensors"
    );
    chosen.sort_by_key(|(_, _, start, end)| (*start, *end));

    // Build the compact header and coalesce contiguous byte ranges in the source file.
    let mut new_header = serde_json::Map::new();
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut at: u64 = 0;
    for (name, mut tensor, start, end) in chosen {
        let len = end - start;
        tensor["data_offsets"] = serde_json::json!([at, at + len]);
        new_header.insert(name, tensor);
        at += len;
        let (src_start, src_end) = (start + 8 + header_len, end + 8 + header_len);
        if let Some(last) = ranges.last_mut()
            && last.1 == src_start
        {
            last.1 = src_end;
        } else {
            ranges.push((src_start, src_end));
        }
    }
    let mut header_json = serde_json::to_vec(&Value::Object(new_header))?;
    while !header_json.len().is_multiple_of(8) {
        header_json.push(b' ');
    }
    let mut out_header = Vec::with_capacity(8 + header_json.len());
    out_header.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out_header.extend_from_slice(&header_json);

    let total = out_header.len() as u64 + ranges.iter().map(|(s, e)| e - s).sum::<u64>();
    let partial = partial_path(dest);
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .read(true)
        .open(&partial)?;
    let mut done = file.metadata()?.len();
    let mut pos = out_header.len() as u64;
    if done < pos {
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&out_header)?;
        done = pos;
    }
    for (start, end) in ranges {
        let mut cursor = start;
        while cursor < end {
            let size = VISION_PART.min(end - cursor);
            if done < pos + size {
                file.set_len(pos)?;
                file.seek(SeekFrom::Start(pos))?;
                let chunk = fetch_range(agent, VISION_SOURCE_URL, cursor, size)?;
                file.write_all(&chunk)?;
                file.flush()?;
                done = pos + size;
                print_progress(done, Some(total));
            }
            pos += size;
            cursor += size;
        }
    }
    eprintln!();

    let got = sha256_file(&partial)?;
    if got != VISION_SHA256 {
        let _ = fs::remove_file(&partial);
        bail!(
            "{} failed SHA-256 check (got {got}, expected {VISION_SHA256}); removed partial file",
            dest.display()
        );
    }
    fs::rename(&partial, dest)?;
    Ok(())
}

fn fetch_range(agent: &Agent, url: &str, start: u64, length: u64) -> Result<Vec<u8>> {
    let end = start + length - 1;
    let range = format!("bytes={start}-{end}");
    for attempt in 0..=RETRIES {
        let resp = match agent.get(url).header("Range", &range).call() {
            Ok(resp) => resp,
            Err(err) if attempt < RETRIES => {
                let wait = (1u64 << attempt).min(30);
                eprintln!("\n  [retry range in {wait}s: {err}]");
                thread::sleep(Duration::from_secs(wait));
                continue;
            }
            Err(err) => return Err(err).with_context(|| format!("fetching {range} from {url}")),
        };
        let status = resp.status().as_u16();
        if matches!(status, 429 | 500 | 502 | 503 | 504) && attempt < RETRIES {
            let wait = (1u64 << attempt).min(30);
            eprintln!("\n  [HTTP {status}, retry range in {wait}s]");
            thread::sleep(Duration::from_secs(wait));
            continue;
        }
        ensure!(
            status == 206,
            "fetching {range} from {url}: expected HTTP 206, got {status}"
        );
        let mut out = Vec::with_capacity(length as usize);
        match resp.into_body().into_reader().read_to_end(&mut out) {
            Ok(_) if out.len() as u64 == length => return Ok(out),
            Ok(got) if attempt < RETRIES => {
                let wait = (1u64 << attempt).min(30);
                eprintln!("\n  [short range read ({got} of {length}), retry in {wait}s]");
                thread::sleep(Duration::from_secs(wait));
            }
            Ok(got) => bail!("short range read from {url}: got {got} of {length} bytes"),
            Err(err) if attempt < RETRIES => {
                let wait = (1u64 << attempt).min(30);
                eprintln!("\n  [range read error: {err}; retry in {wait}s]");
                thread::sleep(Duration::from_secs(wait));
            }
            Err(err) => return Err(err).with_context(|| format!("reading {range} from {url}")),
        }
    }
    unreachable!("retry loop always returns or bails")
}

fn partial_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".partial");
    PathBuf::from(s)
}

fn print_progress(done: u64, total: Option<u64>) {
    match total {
        Some(total) if total > 0 => {
            let pct = 100.0 * done as f64 / total as f64;
            eprint!("\r    {:5} / {:5} MB ({pct:5.1}%)", done >> 20, total >> 20);
        }
        _ => eprint!("\r    {:5} MB", done >> 20),
    }
    let _ = io::stderr().flush();
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("hashing {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_BUF];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finish_hex())
}

/// Minimal FIPS-180-4 SHA-256, avoiding an extra crate dependency.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    #[rustfmt::skip]
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finish_hex(mut self) -> String {
        let bits = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.buf_len]);
        }
        let pad = [0u8; 56];
        self.update(&pad[..56 - self.buf_len]);
        self.update(&bits.to_be_bytes());
        let mut hex = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        let hash = |s: &[u8]| {
            let mut h = Sha256::new();
            h.update(s);
            h.finish_hex()
        };
        assert_eq!(
            hash(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hash(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hash(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Chunked update matches single-shot update.
        let mut h = Sha256::new();
        for b in b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".chunks(7) {
            h.update(b);
        }
        assert_eq!(
            h.finish_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn download_file_resumes_and_verifies_sha256() {
        use std::net::TcpListener;

        let payload = b"hello cherrin resumable downloader!".to_vec();
        let mut h = Sha256::new();
        h.update(&payload);
        let digest = h.finish_hex();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let served = payload.clone();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req = [0u8; 1024];
            let n = stream.read(&mut req).unwrap();
            let req_str = String::from_utf8_lossy(&req[..n]);
            // Expect Range: bytes=6-
            assert!(req_str.to_lowercase().contains("range: bytes=6-"), "{req_str}");
            let tail = &served[6..];
            let resp = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                tail.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.write_all(tail).unwrap();
        });

        let dir = std::env::temp_dir().join(format!("cherrin-dl-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("test.bin");
        fs::write(partial_path(&dest), &payload[..6]).unwrap();

        let agent = Agent::new_with_defaults();
        let url = format!("http://{addr}/test.bin");
        download_file(&agent, &url, &dest, Some(&digest)).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), payload);
        assert!(!partial_path(&dest).exists());

        // Second call is a no-op (skips download completely — server has already exited).
        download_file(&agent, &url, &dest, Some(&digest)).unwrap();
        server.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
