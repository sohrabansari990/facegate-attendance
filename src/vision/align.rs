use image::{Rgb, RgbImage};

/// Standard ArcFace / EdgeFace / SFace 5-point canonical template for 112x112 aligned crops.
/// Order: [viewer-left eye, viewer-right eye, nose tip, viewer-left mouth, viewer-right mouth]
pub const TEMPLATE_112: [(f32, f32); 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

/// Exact 2D similarity transform (Umeyama 4-DOF: scale + rotation + translation)
/// mapping destination (112x112) -> source image coordinates for fast bilinear sampling.
#[derive(Debug, Clone, Copy)]
pub struct Similarity2D {
    pub a: f32, // s * cos(theta)
    pub b: f32, // s * sin(theta)
    pub tx: f32,
    pub ty: f32,
}

impl Similarity2D {
    /// Fits transform mapping `src` -> `dst`, then returns its inverse (`dst` -> `src`).
    pub fn fit_inverse(src: &[(f32, f32); 5], dst: &[(f32, f32); 5]) -> Option<Self> {
        // Compute inverse directly by fitting dst -> src (cleanest for warp sampling).
        let n = 5.0f32;
        let (mut mx, mut my, mut ux, mut uy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..5 {
            mx += dst[i].0;
            my += dst[i].1;
            ux += src[i].0;
            uy += src[i].1;
        }
        mx /= n;
        my /= n;
        ux /= n;
        uy /= n;

        // Solve complex least-squares: (a + i*b) * (dx + i*dy) ≈ (sx + i*sy)
        let mut denom = 0.0f32;
        let mut num_re = 0.0f32;
        let mut num_im = 0.0f32;
        for i in 0..5 {
            let dx = dst[i].0 - mx;
            let dy = dst[i].1 - my;
            let sx = src[i].0 - ux;
            let sy = src[i].1 - uy;
            denom += dx * dx + dy * dy;
            num_re += dx * sx + dy * sy;
            num_im += dx * sy - dy * sx;
        }
        if denom < 1e-6 {
            return None;
        }
        let a = num_re / denom;
        let b = num_im / denom;
        let tx = ux - (a * mx - b * my);
        let ty = uy - (b * mx + a * my);
        Some(Self { a, b, tx, ty })
    }

    #[inline]
    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }
}

/// Aligns a face to a crisp 112x112 RGB image using YuNet's 5 landmarks.
pub fn align_face_112(src_img: &RgbImage, landmarks: &[(f32, f32); 5]) -> Option<RgbImage> {
    let tf = Similarity2D::fit_inverse(landmarks, &TEMPLATE_112)?;
    let (sw, sh) = src_img.dimensions();
    let max_x = (sw.saturating_sub(1)) as f32;
    let max_y = (sh.saturating_sub(1)) as f32;

    let mut out = RgbImage::new(112, 112);
    for dy in 0..112u32 {
        for dx in 0..112u32 {
            let (sx, sy) = tf.apply(dx as f32, dy as f32);
            if sx < 0.0 || sy < 0.0 || sx >= max_x || sy >= max_y {
                out.put_pixel(dx, dy, Rgb([0, 0, 0]));
                continue;
            }
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = src_img.get_pixel(x0, y0).0;
            let p10 = src_img.get_pixel(x1, y0).0;
            let p01 = src_img.get_pixel(x0, y1).0;
            let p11 = src_img.get_pixel(x1, y1).0;

            let mut px = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                px[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(dx, dy, Rgb(px));
        }
    }
    Some(out)
}

/// Computes Laplacian variance as a fast sharpness/blur score (higher = sharper).
pub fn laplacian_sharpness(img: &RgbImage) -> f32 {
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let mut gray = vec![0.0f32; (w * h) as usize];
    for (i, p) in img.pixels().enumerate() {
        gray[i] = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
    }
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n = 0.0f64;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = (y * w + x) as usize;
            let lap = -4.0 * gray[idx]
                + gray[idx - 1]
                + gray[idx + 1]
                + gray[idx - w as usize]
                + gray[idx + w as usize];
            sum += lap as f64;
            sum_sq += (lap * lap) as f64;
            n += 1.0;
        }
    }
    let mean = sum / n;
    ((sum_sq / n) - mean * mean).max(0.0) as f32
}

/// Rough head-yaw proxy from eye-midpoint vs nose-tip horizontal offset.
/// Returns ~0.0 when facing straight ahead, negative = turned left, positive = turned right.
pub fn estimate_yaw_proxy(landmarks: &[(f32, f32); 5]) -> f32 {
    let eye_left_x = landmarks[0].0;
    let eye_right_x = landmarks[1].0;
    let nose_x = landmarks[2].0;
    let eye_dist = (eye_right_x - eye_left_x).abs().max(1.0);
    let mid_x = 0.5 * (eye_left_x + eye_right_x);
    (nose_x - mid_x) / eye_dist
}

/// Lightweight passive texture / contrast check (heuristic anti-spoof aid, NOT IR liveness).
/// Returns a score in [0.0, 1.0]; very flat, washed-out, or overly uniform prints/screens score low.
pub fn passive_texture_score(img: &RgbImage) -> f32 {
    let sharpness = laplacian_sharpness(img);
    let mut r_sum = 0.0f64;
    let mut r_sq = 0.0f64;
    let mut g_sum = 0.0f64;
    let mut b_sum = 0.0f64;
    let n = (img.width() * img.height()) as f64;
    for p in img.pixels() {
        let r = p[0] as f64;
        let g = p[1] as f64;
        let b = p[2] as f64;
        r_sum += r;
        r_sq += r * r;
        g_sum += g;
        b_sum += b;
    }
    let mean_r = r_sum / n;
    let std_r = ((r_sq / n) - mean_r * mean_r).max(0.0).sqrt() as f32;
    let mean_g = g_sum / n;
    let mean_b = b_sum / n;
    let chroma_spread = ((mean_r - mean_g).abs() + (mean_r - mean_b).abs() + (mean_g - mean_b).abs()) as f32 / 3.0;

    let s_norm = (sharpness / 140.0).clamp(0.0, 1.0);
    let c_norm = (std_r / 38.0).clamp(0.0, 1.0);
    let color_norm = (chroma_spread / 10.0).clamp(0.0, 1.0);
    (0.45 * s_norm + 0.35 * c_norm + 0.20 * color_norm).clamp(0.0, 1.0)
}

/// Crops a padded square portrait thumbnail (nice for side panel & DB avatar).
pub fn crop_portrait(src_img: &RgbImage, bbox: [f32; 4], out_size: u32) -> RgbImage {
    let (sw, sh) = src_img.dimensions();
    let [x, y, w, h] = bbox;
    let cx = x + w * 0.5;
    let cy = y + h * 0.48;
    let side = w.max(h) * 1.45;
    let x0 = (cx - side * 0.5).max(0.0) as u32;
    let y0 = (cy - side * 0.5).max(0.0) as u32;
    let x1 = (cx + side * 0.5).min(sw as f32) as u32;
    let y1 = (cy + side * 0.5).min(sh as f32) as u32;
    let cw = x1.saturating_sub(x0).max(1);
    let ch = y1.saturating_sub(y0).max(1);

    let sub = image::imageops::crop_imm(src_img, x0, y0, cw, ch).to_image();
    image::imageops::resize(&sub, out_size, out_size, image::imageops::FilterType::Triangle)
}
