use flate2::read::GzDecoder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Read;
use std::path::Path;
use std::time::Duration;

const VAD_REVISION: &str = "890dcd172bbcb04db72b5539b44c519a920670a4";
const LID_REVISION: &str = "fe093cb214523821999dc66caca0a5ba0d87c07e";

/// Non-recognizer assets, always staged in the models directory.
struct BaseAsset {
    name: &'static str,
    revision: &'static str,
    gz_bytes: u64,
    gz_sha256: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const BASE_ASSETS: [BaseAsset; 2] = [
    BaseAsset {
        name: "silero_vad.onnx",
        revision: VAD_REVISION,
        gz_bytes: 1_936_861,
        gz_sha256: "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        bytes: 2_204_103,
        sha256: "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    },
    BaseAsset {
        name: "tinylid.bin",
        revision: LID_REVISION,
        gz_bytes: 3_878_012,
        gz_sha256: "3c5a84e8ef21c8245f07a9fe1f3ea2c0bf1366b2a2db7ecc26668d491ecf8e79",
        bytes: 4_443_098,
        sha256: "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc",
    },
];

/// Recognizer pack catalog (37 packs, 94 language/script codes), copied from the pinned
/// TinyASR revision. Each pack's `.tzf.gz` is downloaded from the revision below on first use.
#[derive(Deserialize, Clone, Debug)]
pub struct Catalog {
    pub revision: String,
    pub models: Vec<PackInfo>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct PackInfo {
    pub name: String,
    pub languages: Vec<String>,
    pub size: u64,
    pub sha256: String,
    #[serde(rename = "gzipSize")]
    pub gzip_size: u64,
    #[serde(rename = "gzipSha256")]
    pub gzip_sha256: String,
}

pub fn catalog() -> Catalog {
    serde_json::from_str(include_str!("../vendor/TinyASRGPU/checkpoint.json"))
        .expect("embedded TinyASR checkpoint.json must be valid")
}

/// Lower-case and unify separators so `zh_CN`, `zh-cn` and `ZH-CN` compare equal.
pub fn normalize_code(raw: &str) -> String {
    raw.trim().to_lowercase().replace('_', "-")
}

/// The base language subtag: `zh-Hans` -> `zh`, `sr_latn` -> `sr`, `ja` -> `ja`.
pub fn base_language(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

impl Catalog {
    /// Maps a requested language tag (ISO 639-1, BCP 47 tag or pack-specific variant) to the
    /// canonical language code and pack that contains it.
    ///
    /// Resolution order: exact (normalized) match -> Chinese script defaults (`zh`/`zh-CN` ->
    /// `zh-Hans`, `zh-TW`/`zh-HK`/`zh-Hant` -> `zh-Hant`) -> exact base match -> first language
    /// of a pack sharing the base subtag.
    pub fn find_language(&self, requested: &str) -> Option<(String, &PackInfo)> {
        let wanted = normalize_code(requested);
        if wanted.is_empty() {
            return None;
        }
        for pack in &self.models {
            for language in &pack.languages {
                if normalize_code(language) == wanted {
                    return Some((language.clone(), pack));
                }
            }
        }
        let base = wanted.split('-').next().unwrap_or("");
        if base == "zh" {
            let traditional = ["tw", "hk", "mo", "hant"]
                .iter()
                .any(|suffix| wanted.split('-').any(|part| part == *suffix));
            let target = if traditional { "zh-hant" } else { "zh-hans" };
            for pack in &self.models {
                for language in &pack.languages {
                    if normalize_code(language) == target {
                        return Some((language.clone(), pack));
                    }
                }
            }
        }
        let mut fallback: Option<(String, &PackInfo)> = None;
        for pack in &self.models {
            for language in &pack.languages {
                let normalized = normalize_code(language);
                if normalized.split('-').next().unwrap_or("") != base {
                    continue;
                }
                if normalized == base {
                    return Some((language.clone(), pack));
                }
                if fallback.is_none() {
                    fallback = Some((language.clone(), pack));
                }
            }
        }
        fallback
    }

    /// Every canonical language code with the pack that serves it.
    pub fn languages(&self) -> Vec<(&str, &str)> {
        self.models
            .iter()
            .flat_map(|pack| {
                pack.languages
                    .iter()
                    .map(move |language| (language.as_str(), pack.name.as_str()))
            })
            .collect()
    }

    /// Unique base subtags of every catalog language, for TinyLID restriction.
    pub fn language_bases(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        let mut bases = Vec::new();
        for pack in &self.models {
            for language in &pack.languages {
                let base = base_language(language);
                if seen.insert(base.to_string()) {
                    bases.push(base);
                }
            }
        }
        bases
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn verified(data: &[u8], bytes: u64, sha: &str) -> bool {
    data.len() as u64 == bytes && sha256_hex(data) == sha && data.len() <= 64 * 1024 * 1024
}

async fn download_gz(
    client: &reqwest::Client, revision: &str, name: &str, gz_bytes: u64, gz_sha: &str,
) -> Result<Vec<u8>, String> {
    let url = format!(
        "https://raw.githubusercontent.com/dkaraush/tinyasr/{revision}/models/{name}.gz"
    );
    crate::log::log_info!("downloading model asset {name}");
    let gz = client
        .get(&url)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("download {url}: {}", e.without_url()))?
        .bytes()
        .await
        .map_err(|e| format!("download {url}: {}", e.without_url()))?;
    if gz.len() as u64 != gz_bytes || sha256_hex(&gz) != gz_sha {
        return Err(format!("downloaded {name} failed the integrity check"));
    }
    Ok(gz.to_vec())
}

fn unpack(gz: &[u8], name: &str, bytes: u64, sha: &str) -> Result<Vec<u8>, String> {
    let mut data = Vec::with_capacity(bytes as usize);
    GzDecoder::new(gz)
        .read_to_end(&mut data)
        .map_err(|e| format!("unzip {name}: {e}"))?;
    if !verified(&data, bytes, sha) {
        return Err(format!("unpacked {name} failed the integrity check"));
    }
    Ok(data)
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("download");
    std::fs::write(&tmp, data).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
}

/// Ensures `silero_vad.onnx` and `tinylid.bin` exist in `dir`, downloading and verifying them on
/// first use. Returns `(silero_vad.onnx bytes, tinylid.bin bytes)`.
pub async fn ensure_base(dir: &Path) -> Result<(Vec<u8>, Vec<u8>), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create models directory {}: {e}", dir.display()))?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| format!("http client: {e}"))?;
    let mut loaded = Vec::with_capacity(BASE_ASSETS.len());
    for asset in &BASE_ASSETS {
        let path = dir.join(asset.name);
        if let Ok(data) = std::fs::read(&path) {
            if verified(&data, asset.bytes, asset.sha256) {
                loaded.push(data);
                continue;
            }
        }
        let gz = download_gz(
            &client,
            asset.revision,
            asset.name,
            asset.gz_bytes,
            asset.gz_sha256,
        )
        .await?;
        let data = unpack(&gz, asset.name, asset.bytes, asset.sha256)?;
        write_atomic(&path, &data)?;
        loaded.push(data);
    }
    let lid = loaded.pop().ok_or("missing language detector")?;
    let vad = loaded.pop().ok_or("missing VAD model")?;
    Ok((vad, lid))
}

/// Returns the recognizer bytes of one pack, downloading and verifying it on first use.
pub async fn ensure_pack(
    dir: &Path, revision: &str, pack: &PackInfo, client: &reqwest::Client,
) -> Result<Vec<u8>, String> {
    let path = dir.join(&pack.name);
    if let Ok(data) = std::fs::read(&path) {
        if verified(&data, pack.size, &pack.sha256) {
            return Ok(data);
        }
    }
    let gz = download_gz(
        client,
        revision,
        &pack.name,
        pack.gzip_size,
        &pack.gzip_sha256,
    )
    .await?;
    let data = unpack(&gz, &pack.name, pack.size, &pack.sha256)?;
    write_atomic(&path, &data)?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_all_packs_and_languages() {
        let catalog = catalog();
        assert_eq!(catalog.models.len(), 37);
        assert_eq!(catalog.languages().len(), 94);
        assert!(catalog.languages().iter().any(|(code, pack)| *code == "zh-Hans" && *pack == "zh.tzf"));
    }

    #[test]
    fn resolves_exact_and_bcp47_tags() {
        let catalog = catalog();
        let cases = [
            ("en", "en", "en-ru-uk.tzf"),
            ("en-US", "en", "en-ru-uk.tzf"),
            ("ru", "ru", "en-ru-uk.tzf"),
            ("uk", "uk", "en-ru-uk.tzf"),
            ("ja", "ja", "ja.tzf"),
            ("ja-JP", "ja", "ja.tzf"),
            ("ko", "ko", "ko.tzf"),
            ("fr-FR", "fr", "fr-de.tzf"),
            ("de", "de", "fr-de.tzf"),
            ("es-MX", "es", "en-es-it-pt.tzf"),
            ("pt-BR", "pt", "en-es-it-pt.tzf"),
            ("ar", "ar", "ar.tzf"),
            ("ar-EG", "ar-EG", "ar.tzf"),
            ("yue", "yue", "yue.tzf"),
            ("vi", "vi", "vi.tzf"),
            ("sr-Latn", "sr_latn", "bg-sr-hr-bs-sl-mk.tzf"),
        ];
        for (input, code, pack) in cases {
            let (found, info) = catalog.find_language(input).unwrap_or_else(|| panic!("{input}"));
            assert_eq!(found, code, "{input}");
            assert_eq!(info.name, pack, "{input}");
        }
    }

    #[test]
    fn resolves_chinese_script_variants() {
        let catalog = catalog();
        for input in ["zh", "zh-CN", "zh_CN", "zh-SG", "zh-Hans"] {
            let (code, pack) = catalog.find_language(input).unwrap();
            assert_eq!((code.as_str(), pack.name.as_str()), ("zh-Hans", "zh.tzf"), "{input}");
        }
        for input in ["zh-TW", "zh-HK", "zh-Hant", "zh-Hant-TW"] {
            let (code, pack) = catalog.find_language(input).unwrap();
            assert_eq!((code.as_str(), pack.name.as_str()), ("zh-Hant", "zh.tzf"), "{input}");
        }
    }

    #[test]
    fn rejects_unknown_languages() {
        let catalog = catalog();
        assert!(catalog.find_language("klingon").is_none());
        assert!(catalog.find_language("").is_none());
        assert!(catalog.find_language("xx-YY").is_none());
    }

    #[test]
    fn base_languages_are_unique_and_cover_all() {
        let catalog = catalog();
        let bases = catalog.language_bases();
        assert!(bases.contains(&"en"));
        assert!(bases.contains(&"zh"));
        assert!(bases.contains(&"ja"));
        let unique: HashSet<&&str> = bases.iter().collect();
        assert_eq!(unique.len(), bases.len());
    }
}
