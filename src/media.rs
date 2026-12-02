//! Images in chat messages: fetching (base64 `data:` URLs, http(s) URLs) and decoding (PNG, JPEG, GIF,
//! WebP, BMP) to 8-bit pixels. What a model does with the pixels (patches, resizing) is the model's own
//! (`models/<name>/`).

use base64::Engine as _;

/// Decoded pixels: `h` rows of `w` RGBA pixels (alpha 255 when the image has none).
#[derive(Clone)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
    /// whether the image has transparency (an alpha channel, or a palette / color key with it)
    pub alpha: bool,
}

impl Picture {
    /// A hash of the pixels, telling images apart in cached conversations.
    pub fn key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.w, self.h, self.alpha).hash(&mut h);
        self.rgba.hash(&mut h);
        h.finish()
    }
}

/// Largest encoded image accepted.
const MAX_BYTES: usize = 64 << 20;

/// The bytes of an image URL: `data:[type];base64,...` or http(s).
pub async fn fetch(url: &str) -> crate::Result<Vec<u8>> {
    let url = url.trim();
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or("data URL without ','")?;
        if !meta.ends_with(";base64") {
            return Err("data URLs of images must be base64".into());
        }
        let data: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let b = base64::engine::general_purpose::STANDARD
            .decode(data.as_bytes())
            .map_err(|e| format!("image data URL: {e}"))?;
        return Ok(b);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .user_agent("lokal")
            .build()?;
        let mut r = client.get(url).send().await?.error_for_status()?;
        let mut out = Vec::new();
        while let Some(c) = r.chunk().await? {
            out.extend_from_slice(&c);
            if out.len() > MAX_BYTES {
                return Err(format!("image at {url} is larger than {} MB", MAX_BYTES >> 20).into());
            }
        }
        return Ok(out);
    }
    Err("image URLs must be data: (base64) or http(s) URLs".into())
}

/// Decodes PNG / JPEG / GIF (first frame) / WebP / BMP bytes.
pub fn decode(bytes: &[u8]) -> crate::Result<Picture> {
    if bytes.len() > MAX_BYTES {
        return Err(format!("image is larger than {} MB", MAX_BYTES >> 20).into());
    }
    // a JPEG cut short of its end marker (as PIL is given it by the reference processor)
    let fixed;
    let mut b = bytes;
    if b.starts_with(&[0xff, 0xd8]) && !b.ends_with(&[0xff, 0xd9]) {
        fixed = [b, &[0xff, 0xd9][..]].concat();
        b = &fixed;
    }
    let img = image::load_from_memory(b).map_err(|e| format!("image: {e}"))?;
    let alpha = img.color().has_alpha();
    let rgba = img.to_rgba8();
    let (w, h) = (rgba.width() as usize, rgba.height() as usize);
    if w == 0 || h == 0 {
        return Err("image has no pixels".into());
    }
    Ok(Picture { w, h, rgba: rgba.into_raw(), alpha })
}

/// Reads an image file (terminal use: `lokal run --image`).
pub fn open(path: &str) -> crate::Result<Picture> {
    decode(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
}
