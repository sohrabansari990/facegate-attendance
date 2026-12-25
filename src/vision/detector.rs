use anyhow::{Context, Result};
use image::RgbImage;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

const INPUT_SIZE: usize = 640;
const STRIDES: [usize; 3] = [8, 16, 32];

#[derive(Debug, Clone)]
pub struct DetectedFace {
    /// [x, y, width, height] in original image pixel coordinates.
    pub bbox: [f32; 4],
    pub score: f32,
    /// 5 landmarks: [left eye, right eye, nose tip, left mouth, right mouth]
    pub landmarks: [(f32, f32); 5],
}

pub struct YuNetDetector {
    session: Session,
}

impl YuNetDetector {
    pub fn load(env: &Environment, model_path: &Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create YuNet session builder: {}", e))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("Failed to set YuNet threads: {}", e))?
            .commit_from_file(model_path)
            .with_context(|| format!("Failed to load YuNet model: {}", model_path.display()))?;
        Ok(Self { session })
    }

    pub fn detect(
        &mut self,
        img: &RgbImage,
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Vec<DetectedFace>> {
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Ok(Vec::new());
        }

        // Aspect-ratio-preserving letterbox resize into 640x640 (pad bottom/right with 0).
        let scale = (INPUT_SIZE as f32 / orig_w as f32).min(INPUT_SIZE as f32 / orig_h as f32);
        let new_w = ((orig_w as f32 * scale).round() as u32).clamp(1, INPUT_SIZE as u32);
        let new_h = ((orig_h as f32 * scale).round() as u32).clamp(1, INPUT_SIZE as u32);

        let resized = image::imageops::resize(
            img,
            new_w,
            new_h,
            image::imageops::FilterType::Triangle,
        );

        // NCHW BGR float32 in [0, 255] (YuNet expects raw BGR with no mean/std normalization)
        let plane = INPUT_SIZE * INPUT_SIZE;
        let mut input = vec![0.0f32; 3 * plane];
        for y in 0..new_h as usize {
            for x in 0..new_w as usize {
                let p = resized.get_pixel(x as u32, y as u32).0;
                let idx = y * INPUT_SIZE + x;
                input[idx] = p[2] as f32;             // B
                input[plane + idx] = p[1] as f32;     // G
                input[2 * plane + idx] = p[0] as f32; // R
            }
        }

        let input_tensor = Tensor::from_array(([1usize, 3, INPUT_SIZE, INPUT_SIZE], input.into_boxed_slice()))?;
        let outputs = self.session.run(ort::inputs!["input" => input_tensor])?;

        let mut candidates = Vec::new();
        for &stride in &STRIDES {
            let cls_name = format!("cls_{}", stride);
            let obj_name = format!("obj_{}", stride);
            let bbox_name = format!("bbox_{}", stride);
            let kps_name = format!("kps_{}", stride);

            let (_cls_shape, cls_data) = outputs[cls_name.as_str()].try_extract_tensor::<f32>()?;
            let (_obj_shape, obj_data) = outputs[obj_name.as_str()].try_extract_tensor::<f32>()?;
            let (_bbox_shape, bbox_data) = outputs[bbox_name.as_str()].try_extract_tensor::<f32>()?;
            let (_kps_shape, kps_data) = outputs[kps_name.as_str()].try_extract_tensor::<f32>()?;

            let cols = INPUT_SIZE / stride;
            let rows = INPUT_SIZE / stride;
            let s = stride as f32;

            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let cls_s = cls_data[idx].clamp(0.0, 1.0);
                    let obj_s = obj_data[idx].clamp(0.0, 1.0);
                    let score = (cls_s * obj_s).sqrt();
                    if score < score_threshold {
                        continue;
                    }

                    let bi = idx * 4;
                    let cx = (c as f32 + bbox_data[bi]) * s;
                    let cy = (r as f32 + bbox_data[bi + 1]) * s;
                    let bw = bbox_data[bi + 2].exp() * s;
                    let bh = bbox_data[bi + 3].exp() * s;

                    let x1 = ((cx - bw * 0.5) / scale).clamp(0.0, orig_w as f32);
                    let y1 = ((cy - bh * 0.5) / scale).clamp(0.0, orig_h as f32);
                    let x2 = ((cx + bw * 0.5) / scale).clamp(0.0, orig_w as f32);
                    let y2 = ((cy + bh * 0.5) / scale).clamp(0.0, orig_h as f32);
                    if x2 <= x1 + 4.0 || y2 <= y1 + 4.0 {
                        continue;
                    }

                    let ki = idx * 10;
                    let mut landmarks = [(0.0f32, 0.0f32); 5];
                    for k in 0..5 {
                        landmarks[k] = (
                            ((c as f32 + kps_data[ki + k * 2]) * s) / scale,
                            ((r as f32 + kps_data[ki + k * 2 + 1]) * s) / scale,
                        );
                    }

                    candidates.push(DetectedFace {
                        bbox: [x1, y1, x2 - x1, y2 - y1],
                        score,
                        landmarks,
                    });
                }
            }
        }

        Ok(nms(candidates, nms_threshold))
    }
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ax2 = a[0] + a[2];
    let ay2 = a[1] + a[3];
    let bx2 = b[0] + b[2];
    let by2 = b[1] + b[3];

    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);

    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 1e-6 {
        0.0
    } else {
        inter / union
    }
}

fn nms(mut boxes: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    boxes.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = Vec::new();
    let mut suppressed = vec![false; boxes.len()];
    for i in 0..boxes.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(boxes[i].clone());
        for j in (i + 1)..boxes.len() {
            if !suppressed[j] && iou(boxes[i].bbox, boxes[j].bbox) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    keep
}
