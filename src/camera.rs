use image::RgbImage;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use nokhwa::{query, Camera, native_api_backend};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct CameraDeviceInfo {
    pub index: u32,
    pub name: String,
}

pub fn list_cameras() -> Vec<CameraDeviceInfo> {
    let backend = match native_api_backend() {
        Some(b) => b,
        None => return Vec::new(),
    };
    match query(backend) {
        Ok(list) => list
            .into_iter()
            .enumerate()
            .map(|(i, info)| CameraDeviceInfo {
                index: i as u32,
                name: info.human_name().to_string(),
            })
            .collect(),
        Err(_) => Vec::new(),
    }
}

pub struct LatestFrame {
    pub image: RgbImage,
    pub seq: u64,
    pub fps: f32,
}

pub struct CameraHandle {
    stop: Arc<AtomicBool>,
    pub latest: Arc<Mutex<Option<LatestFrame>>>,
    pub status: Arc<Mutex<String>>,
    pub is_live: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl CameraHandle {
    pub fn start(camera_index: u32, mirror: Arc<AtomicBool>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let latest = Arc::new(Mutex::new(None));
        let status = Arc::new(Mutex::new(format!("Opening camera #{}...", camera_index)));
        let is_live = Arc::new(AtomicBool::new(false));

        let stop_t = Arc::clone(&stop);
        let latest_t = Arc::clone(&latest);
        let status_t = Arc::clone(&status);
        let is_live_t = Arc::clone(&is_live);

        let worker = std::thread::spawn(move || {
            let index = CameraIndex::Index(camera_index);
            let req = RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);

            let mut camera = match Camera::new(index, req) {
                Ok(c) => c,
                Err(e) => {
                    *status_t.lock().unwrap() = format!("Camera error: {}", e);
                    return;
                }
            };

            if let Err(e) = camera.open_stream() {
                *status_t.lock().unwrap() = format!("Stream open error: {}", e);
                return;
            }

            is_live_t.store(true, Ordering::Relaxed);
            *status_t.lock().unwrap() = "Live".to_string();

            let mut seq = 0u64;
            let mut fps_timer = Instant::now();
            let mut fps_frames = 0u32;
            let mut measured_fps = 0.0f32;

            while !stop_t.load(Ordering::Relaxed) {
                match camera.frame() {
                    Ok(buf) => match buf.decode_image::<RgbFormat>() {
                        Ok(mut img) => {
                            if mirror.load(Ordering::Relaxed) {
                                img = image::imageops::flip_horizontal(&img);
                            }
                            seq += 1;
                            fps_frames += 1;
                            let dt = fps_timer.elapsed().as_secs_f32();
                            if dt >= 0.5 {
                                measured_fps = fps_frames as f32 / dt;
                                fps_frames = 0;
                                fps_timer = Instant::now();
                            }
                            let mut guard = latest_t.lock().unwrap();
                            *guard = Some(LatestFrame {
                                image: img,
                                seq,
                                fps: measured_fps,
                            });
                        }
                        Err(e) => {
                            *status_t.lock().unwrap() = format!("Decode error: {}", e);
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    },
                    Err(e) => {
                        *status_t.lock().unwrap() = format!("Frame error: {}", e);
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }

            let _ = camera.stop_stream();
            is_live_t.store(false, Ordering::Relaxed);
            *status_t.lock().unwrap() = "Stopped".to_string();
        });

        Self {
            stop,
            latest,
            status,
            is_live,
            worker: Some(worker),
        }
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CameraHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}
