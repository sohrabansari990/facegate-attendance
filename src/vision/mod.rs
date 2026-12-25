pub mod align;
pub mod detector;
pub mod recognizer;

use crate::config::RecognizerModel;
use crate::db::PersonEmbeddings;
use align::{align_face_112, estimate_yaw_proxy, laplacian_sharpness, passive_texture_score};
use anyhow::{Context, Result};
use detector::{DetectedFace, YuNetDetector};
use image::RgbImage;
use ort::environment::Environment;
use recognizer::{match_embedding, FaceRecognizer, MatchResult};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct FaceOverlay {
    pub bbox: [f32; 4],
    pub landmarks: [(f32, f32); 5],
    pub det_score: f32,
    pub match_result: Option<MatchResult>,
    pub raw_best_score: f32,
    pub sharpness: f32,
    pub yaw_proxy: f32,
    pub liveness_score: f32,
    pub aligned_112: Option<RgbImage>,
    pub query_embedding: Option<Vec<f32>>,
}

pub struct VisionEngine {
    pub env: Environment,
    pub detector: YuNetDetector,
    pub recognizer: FaceRecognizer,
    pub model_kind: RecognizerModel,
}

pub fn init_ort_runtime(base_dir: &Path) -> Result<Environment> {
    let candidates = [
        base_dir.join("onnxruntime.dll"),
        base_dir.join("lib").join("onnxruntime.dll"),
    ];
    let dll_path = candidates
        .into_iter()
        .find(|p| p.exists())
        .with_context(|| {
            format!(
                "onnxruntime.dll not found next to executable or in '{}'",
                base_dir.display()
            )
        })?;

    let env = ort::init_from(&dll_path)
        .map_err(|e| {
            anyhow::anyhow!(
                "Failed to load ONNX Runtime from {}: {}",
                dll_path.display(),
                e
            )
        })?
        .with_name("FaceGate")
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to build ONNX Runtime environment: {}", e))?;
    Ok(env)
}

impl VisionEngine {
    pub fn load(env: &Environment, base_dir: &Path, model_kind: RecognizerModel) -> Result<Self> {
        let models_dir = base_dir.join("models");
        let yunet_path = models_dir.join("face_detection_yunet_2023mar.onnx");
        let detector = YuNetDetector::load(env, &yunet_path)?;
        let recognizer = FaceRecognizer::load(env, model_kind, &models_dir)?;
        Ok(Self {
            env: env.clone(),
            detector,
            recognizer,
            model_kind,
        })
    }

    pub fn switch_recognizer(&mut self, base_dir: &Path, model_kind: RecognizerModel) -> Result<()> {
        if self.model_kind == model_kind {
            return Ok(());
        }
        let models_dir = base_dir.join("models");
        let recognizer = FaceRecognizer::load(&self.env, model_kind, &models_dir)?;
        self.recognizer = recognizer;
        self.model_kind = model_kind;
        Ok(())
    }

    /// Runs full YuNet detection -> 5-pt alignment -> sharpness/liveness -> embedding -> matching.
    pub fn process_frame(
        &mut self,
        frame: &RgbImage,
        gallery: &[PersonEmbeddings],
        det_threshold: f32,
        match_threshold: f32,
        min_face_size: f32,
        compute_tta: bool,
    ) -> Result<Vec<FaceOverlay>> {
        let faces: Vec<DetectedFace> = self.detector.detect(frame, det_threshold, 0.32)?;
        let mut results = Vec::with_capacity(faces.len());

        for f in faces {
            if f.bbox[2].min(f.bbox[3]) < min_face_size {
                continue;
            }
            let yaw_proxy = estimate_yaw_proxy(&f.landmarks);
            let aligned = align_face_112(frame, &f.landmarks);
            let mut sharpness = 0.0f32;
            let mut liveness_score = 0.0f32;
            let mut match_result = None;
            let mut raw_best_score = 0.0f32;
            let mut query_embedding = None;

            if let Some(ref crop) = aligned {
                sharpness = laplacian_sharpness(crop);
                liveness_score = passive_texture_score(crop);
                let emb = if compute_tta {
                    self.recognizer.embed_with_tta(crop)?
                } else {
                    self.recognizer.embed(crop)?
                };
                let (m, raw) = match_embedding(&emb, gallery, match_threshold);
                match_result = m;
                raw_best_score = raw;
                query_embedding = Some(emb);
            }

            results.push(FaceOverlay {
                bbox: f.bbox,
                landmarks: f.landmarks,
                det_score: f.score,
                match_result,
                raw_best_score,
                sharpness,
                yaw_proxy,
                liveness_score,
                aligned_112: aligned,
                query_embedding,
            });
        }
        Ok(results)
    }

    /// Extracts best face embedding from a still photo (with flip TTA for maximum accuracy).
    pub fn embed_photo(&mut self, img: &RgbImage, det_threshold: f32) -> Result<(Vec<f32>, RgbImage, f32, [f32; 4])> {
        let mut faces = self.detector.detect(img, det_threshold.min(0.55), 0.32)?;
        if faces.is_empty() {
            return Err(anyhow::anyhow!("No face detected in photo"));
        }
        // Pick largest face in the image
        faces.sort_by(|a, b| {
            let area_a = a.bbox[2] * a.bbox[3];
            let area_b = b.bbox[2] * b.bbox[3];
            area_b.partial_cmp(&area_a).unwrap_or(std::cmp::Ordering::Equal)
        });
        let f = &faces[0];
        let aligned = align_face_112(img, &f.landmarks)
            .ok_or_else(|| anyhow::anyhow!("Face alignment failed"))?;
        let sharpness = laplacian_sharpness(&aligned);
        let emb = self.recognizer.embed_with_tta(&aligned)?;
        Ok((emb, aligned, sharpness, f.bbox))
    }
}
