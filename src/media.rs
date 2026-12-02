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
/// Largest image accepted, per side, and the most memory its decoding may take (a small file can claim a
/// huge image: it is refused from its header, before decoding).
const MAX_SIDE: u32 = 4096;
const MAX_ALLOC: u64 = 256 << 20;

/// Whether http(s) image URLs are fetched (`lokal serve --allow-image-urls`). Off by default: a server that
/// fetches any URL a client names can be made to reach hosts only it can reach.
static REMOTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn allow_remote(on: bool) { REMOTE.store(on, std::sync::atomic::Ordering::Relaxed); }

/// Addresses an image URL may not point at: loopback, private, link-local (cloud metadata), unspecified,
/// multicast, shared and unique-local ranges.
fn internal(ip: std::net::IpAddr) -> bool {
    use std::net::IpAddr;
    match ip {
        IpAddr::V4(a) => {
            let o = a.octets();
            a.is_loopback() || a.is_private() || a.is_link_local() || a.is_unspecified() || a.is_broadcast()
                || a.is_multicast() || o[0] == 0 || (o[0] == 100 && (64..128).contains(&o[1]))
        }
        IpAddr::V6(a) => {
            let s = a.segments();
            let o = a.octets();
            let v4 = |b: &[u8]| internal(IpAddr::V4(std::net::Ipv4Addr::new(b[0], b[1], b[2], b[3])));
            // an IPv4 address carried inside: mapped, compatible (::a.b.c.d), NAT64 64:ff9b::/96, 6to4 2002::/16
            if let Some(m) = a.to_ipv4_mapped() {
                return internal(IpAddr::V4(m));
            }
            if s[..6] == [0; 6] || (s[0] == 0x64 && s[1] == 0xff9b && s[2..6] == [0; 4]) {
                return v4(&o[12..16]);
            }
            if s[0] == 0x2002 {
                return v4(&o[2..6]);
            }
            // only global unicast (2000::/3) is allowed, minus Teredo 2001::/32, NAT64 local-use 64:ff9b:1::/48
            // (outside 2000::/3 anyway) and documentation 2001:db8::/32
            (s[0] & 0xe000) != 0x2000 || (s[0] == 0x2001 && (s[1] == 0 || s[1] == 0x0db8))
        }
    }
}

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
        if !REMOTE.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("image URLs are off on this server (lokal serve --allow-image-urls); send the image as a base64 data: URL".into());
        }
        // the host is resolved here, every address checked, and the connection pinned to them; no redirects
        let u = reqwest::Url::parse(url).map_err(|_| "bad image URL")?;
        let host = u.host_str().ok_or("bad image URL")?.to_string();
        let port = u.port_or_known_default().ok_or("bad image URL")?;
        let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
            .await
            .map_err(|_| "image URL: host not found")?
            .collect();
        if addrs.is_empty() || addrs.iter().any(|a| internal(a.ip())) {
            return Err("image URL: host not allowed".into());
        }
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .resolve_to_addrs(&host, &addrs)
            .user_agent("lokal")
            .build()?;
        let mut r = client.get(u).send().await.map_err(|_| "image URL: fetch failed")?;
        if !r.status().is_success() {
            return Err(format!("image URL: status {}", r.status().as_u16()).into());
        }
        let mut out = Vec::new();
        while let Some(c) = r.chunk().await.map_err(|_| "image URL: fetch failed")? {
            out.extend_from_slice(&c);
            if out.len() > MAX_BYTES {
                return Err(format!("image is larger than {} MB", MAX_BYTES >> 20).into());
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
    let mut r = image::ImageReader::new(std::io::Cursor::new(b)).with_guessed_format().map_err(|e| format!("image: {e}"))?;
    let mut lim = image::Limits::default();
    lim.max_image_width = Some(MAX_SIDE);
    lim.max_image_height = Some(MAX_SIDE);
    lim.max_alloc = Some(MAX_ALLOC);
    r.limits(lim);
    let img = r.decode().map_err(|e| format!("image (at most {MAX_SIDE}x{MAX_SIDE} pixels): {e}"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_addresses() {
        for a in ["127.0.0.1", "10.1.2.3", "192.168.0.1", "172.16.5.5", "169.254.169.254", "0.0.0.0", "100.64.0.1", "::1", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "64:ff9b::a9fe:a9fe", "2002:7f00:1::1", "::7f00:1", "2001::1", "fec0::1", "64:ff9b:1::1"] {
            assert!(internal(a.parse().unwrap()), "{a}");
        }
        for a in ["8.8.8.8", "151.101.1.69", "2606:4700::1111"] {
            assert!(!internal(a.parse().unwrap()), "{a}");
        }
    }

    #[test]
    fn huge_image_refused_from_header() {
        // a valid PNG header claiming 20000 x 20000 pixels
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png);
        let img = image::RgbaImage::new(1, 1);
        img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        // IHDR width/height live at bytes 16..24; patch them and fix the chunk CRC
        png[16..20].copy_from_slice(&20000u32.to_be_bytes());
        png[20..24].copy_from_slice(&20000u32.to_be_bytes());
        let crc = crc32(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
        assert!(decode(&png).is_err());
        assert!(decode(&{
            let mut b = Vec::new();
            image::RgbaImage::new(64, 48).write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png).unwrap();
            b
        })
        .is_ok());
    }

    #[test]
    fn remote_urls_off_by_default() {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        assert!(rt.block_on(fetch("http://example.com/a.png")).is_err());
    }

    fn crc32(b: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &x in b {
            c ^= x as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
}
