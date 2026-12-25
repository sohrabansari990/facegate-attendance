use crate::config::RecognizerModel;
use crate::db::{l2_normalize, PersonEmbeddings};
use anyhow::{Context, Result};
use image::RgbImage;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct MatchResult {
    pub person_id: i64,
    pub person_code: String,
    pub full_name: String,
    pub department: String,
    pub custom_in_time: Option<String>,
    pub custom_out_time: Option<String>,
    pub score: f32,
}

pub struct FaceRecognizer {
    pub kind: RecognizerModel,
    session: Session,
    input_name: String,
    output_name: String,
}

impl FaceRecognizer {
    pub fn load(env: &Environment, kind: RecognizerModel, models_dir: &Path) -> Result<Self> {
        let path = models_dir.join(kind.model_filename());
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create recognizer session builder: {}", e))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("Failed to set recognizer threads: {}", e))?
            .commit_from_file(&path)
            .with_context(|| format!("Failed to load recognizer model: {}", path.display()))?;

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| match kind {
                RecognizerModel::EdgeFaceS => "input".to_string(),
                RecognizerModel::SFace => "data".to_string(),
            });
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "fc1".to_string());

        Ok(Self {
            kind,
            session,
            input_name,
            output_name,
        })
    }

    /// Extracts an L2-normalized embedding from a 112x112 aligned RGB face crop.
    pub fn embed(&mut self, aligned_112: &RgbImage) -> Result<Vec<f32>> {
        let img = if aligned_112.width() == 112 && aligned_112.height() == 112 {
            aligned_112
        } else {
            return Err(anyhow::anyhow!("Expected 112x112 aligned face crop"));
        };

        let plane = 112 * 112;
        let mut input = vec![0.0f32; 3 * plane];

        match self.kind {
            RecognizerModel::EdgeFaceS => {
                // RGB normalized to [-1.0, 1.0]: (x / 255.0 - 0.5) / 0.5
                for y in 0..112usize {
                    for x in 0..112usize {
                        let p = img.get_pixel(x as u32, y as u32).0;
                        let idx = y * 112 + x;
                        input[idx] = p[0] as f32 / 127.5 - 1.0;
                        input[plane + idx] = p[1] as f32 / 127.5 - 1.0;
                        input[2 * plane + idx] = p[2] as f32 / 127.5 - 1.0;
                    }
                }
            }
            RecognizerModel::SFace => {
                // OpenCV SFace expects raw BGR [0, 255] float32
                for y in 0..112usize {
                    for x in 0..112usize {
                        let p = img.get_pixel(x as u32, y as u32).0;
                        let idx = y * 112 + x;
                        input[idx] = p[2] as f32;             // B
                        input[plane + idx] = p[1] as f32;     // G
                        input[2 * plane + idx] = p[0] as f32; // R
                    }
                }
            }
        }

        let tensor = Tensor::from_array(([1usize, 3, 112, 112], input.into_boxed_slice()))?;
        let inputs = ort::inputs![self.input_name.as_str() => tensor];
        let outputs = self.session.run(inputs)?;
        let (_shape, raw) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
        let mut emb = raw.to_vec();
        l2_normalize(&mut emb);
        Ok(emb)
    }

    /// Also extracts embedding averaged with a horizontal flip (Test-Time Augmentation)
    /// — significantly boosts accuracy when an entity only has 1-2 enrollment photos!
    pub fn embed_with_tta(&mut self, aligned_112: &RgbImage) -> Result<Vec<f32>> {
        let mut e1 = self.embed(aligned_112)?;
        let flipped = image::imageops::flip_horizontal(aligned_112);
        let e2 = self.embed(&flipped)?;
        for (a, b) in e1.iter_mut().zip(e2.iter()) {
            *a = 0.5 * (*a + *b);
        }
        l2_normalize(&mut e1);
        Ok(e1)
    }
}

#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Hybrid centroid + best-sample matcher designed for high accuracy with 1-5 images per person.
/// Returns best candidate above `threshold` along with the runner-up margin.
pub fn match_embedding(
    query: &[f32],
    gallery: &[PersonEmbeddings],
    threshold: f32,
) -> (Option<MatchResult>, f32) {
    let mut best_score = -1.0f32;
    let mut second_score = -1.0f32;
    let mut best_idx: Option<usize> = None;

    for (i, entry) in gallery.iter().enumerate() {
        let centroid_sim = cosine_similarity(query, &entry.centroid);
        let mut max_single = centroid_sim;
        for emb in &entry.embeddings {
            let s = cosine_similarity(query, emb);
            if s > max_single {
                max_single = s;
            }
        }
        let hybrid = if entry.embeddings.len() >= 2 {
            0.55 * centroid_sim + 0.45 * max_single
        } else {
            max_single
        };

        if hybrid > best_score {
            second_score = best_score;
            best_score = hybrid;
            best_idx = Some(i);
        } else if hybrid > second_score {
            second_score = hybrid;
        }
    }

    let margin = if second_score > 0.0 {
        best_score - second_score
    } else {
        best_score.max(0.0)
    };

    if let Some(idx) = best_idx {
        if best_score >= threshold {
            let p = &gallery[idx].person;
            return (
                Some(MatchResult {
                    person_id: p.id,
                    person_code: p.person_code.clone(),
                    full_name: p.full_name.clone(),
                    department: p.department.clone(),
                    custom_in_time: p.custom_in_time.clone(),
                    custom_out_time: p.custom_out_time.clone(),
                    score: best_score,
                }),
                best_score,
            );
        }
    }
    (None, best_score.max(0.0))
}
