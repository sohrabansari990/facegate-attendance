use hmac_sha256::HMAC;
use uuid::Uuid;

const STRETCH_ROUNDS: u32 = 50_000;

/// Generates a random 16-byte salt (hex-encoded).
pub fn generate_salt_hex() -> String {
    let bytes = Uuid::new_v4().into_bytes();
    bytes_to_hex(&bytes)
}

/// Computes a salted, key-stretched HMAC-SHA256 digest (hex-encoded).
/// Works 100% offline using the cached `hmac-sha256` crate.
pub fn hash_password(password: &str, salt_hex: &str) -> String {
    let salt = hex_to_bytes(salt_hex);
    let mut mac = HMAC::mac(password.as_bytes(), &salt);
    for round in 1..STRETCH_ROUNDS {
        let mut input = Vec::with_capacity(32 + 4 + password.len());
        input.extend_from_slice(&mac);
        input.extend_from_slice(&round.to_le_bytes());
        input.extend_from_slice(password.as_bytes());
        mac = HMAC::mac(&input, &salt);
    }
    bytes_to_hex(&mac)
}

/// Constant-time password verification against stored salt + hash.
pub fn verify_password(password: &str, salt_hex: &str, expected_hash_hex: &str) -> bool {
    let candidate = hash_password(password, salt_hex);
    let a = candidate.as_bytes();
    let b = expected_hash_hex.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    let clean = hex.trim();
    let mut out = Vec::with_capacity(clean.len() / 2);
    let bytes = clean.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = from_hex_nibble(bytes[i]).unwrap_or(0);
        let lo = from_hex_nibble(bytes[i + 1]).unwrap_or(0);
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn from_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
