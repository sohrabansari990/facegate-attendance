use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecognizerModel {
    /// EdgeFace-S (gamma=0.5): 512-D hybrid CNN-Transformer, ~99.78% LFW, best accuracy with 1-3 photos.
    /// Weight license: CC BY-NC-SA 4.0 (educational / non-commercial).
    EdgeFaceS,
    /// OpenCV SFace (2021dec): 128-D ResNet-style embedding, ~99.60% LFW, Apache 2.0 (commercial-safe).
    SFace,
}

impl RecognizerModel {
    pub fn display_name(&self) -> &'static str {
        match self {
            RecognizerModel::EdgeFaceS => "EdgeFace-S (512-D, High Accuracy)",
            RecognizerModel::SFace => "SFace (128-D, Apache 2.0)",
        }
    }

    pub fn license_label(&self) -> &'static str {
        match self {
            RecognizerModel::EdgeFaceS => "CC BY-NC-SA 4.0 (Non-Commercial / Educational)",
            RecognizerModel::SFace => "Apache 2.0 (Commercial-Safe)",
        }
    }

    pub fn model_filename(&self) -> &'static str {
        match self {
            RecognizerModel::EdgeFaceS => "edgeface_s_gamma_05.onnx",
            RecognizerModel::SFace => "face_recognition_sface_2021dec.onnx",
        }
    }

    pub fn db_key(&self) -> &'static str {
        match self {
            RecognizerModel::EdgeFaceS => "edgeface_s",
            RecognizerModel::SFace => "sface",
        }
    }

    pub fn default_threshold(&self) -> f32 {
        match self {
            RecognizerModel::EdgeFaceS => 0.45,
            RecognizerModel::SFace => 0.40,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttendanceMode {
    /// Logs first appearance of day as Early-In / Check-In / Late.
    SingleCheckIn,
    /// Alternates Entry (Early-In/Check-In/Late) and Exit (Early-Out/Check-Out/Overtime).
    CheckInAndOut,
}

impl AttendanceMode {
    pub fn label(&self) -> &'static str {
        match self {
            AttendanceMode::SingleCheckIn => "Single Check-In per Day",
            AttendanceMode::CheckInAndOut => "Check-In & Check-Out",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub institute_name: String,
    pub recognizer: RecognizerModel,
    pub match_threshold: f32,
    pub detector_score_threshold: f32,
    pub confirm_frames: u32,
    pub cooldown_seconds: i64,
    pub mode: AttendanceMode,

    // --- Entry (IN) Timing Schedule ---
    /// Expected IN time hour (0..=23)
    #[serde(alias = "late_after_hour")]
    pub in_time_hour: u32,
    /// Expected IN time minute (0..=59)
    #[serde(alias = "late_after_minute")]
    pub in_time_minute: u32,
    /// Arriving more than this many minutes BEFORE expected IN time is tagged EARLY-IN.
    pub early_in_window_minutes: u32,
    /// Minutes after expected IN time still counted as ON-TIME CHECK-IN; beyond is LATE.
    #[serde(alias = "grace_minutes")]
    pub late_grace_minutes: u32,

    // --- Exit (OUT) Timing Schedule ---
    /// Expected OUT time hour (0..=23)
    pub out_time_hour: u32,
    /// Expected OUT time minute (0..=59)
    pub out_time_minute: u32,
    /// Leaving more than this many minutes BEFORE expected OUT time is tagged EARLY-OUT.
    pub early_out_grace_minutes: u32,
    /// Leaving more than this many minutes AFTER expected OUT time is tagged OVERTIME.
    pub overtime_after_minutes: u32,
    /// Minimum minutes after check-in before a second scan can register as check-out.
    pub min_stay_before_out_minutes: u32,

    // --- Admin Security ---
    /// Auto-lock admin session after N idle minutes (0 = never auto-lock).
    pub admin_auto_lock_minutes: u32,

    // --- Camera / UX / Storage ---
    pub sound_enabled: bool,
    pub save_unknown_snapshots: bool,
    pub unknown_cooldown_seconds: i64,
    pub show_landmarks: bool,
    pub mirror_camera: bool,
    pub anti_spoof_check: bool,
    pub min_face_size_px: f32,
    pub min_sharpness: f32,
    pub camera_index: u32,
    pub auto_sync_excel: bool,
    pub excel_path: String,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            institute_name: "My Institute".to_string(),
            recognizer: RecognizerModel::EdgeFaceS,
            match_threshold: RecognizerModel::EdgeFaceS.default_threshold(),
            detector_score_threshold: 0.65,
            confirm_frames: 2,
            cooldown_seconds: 120,
            mode: AttendanceMode::CheckInAndOut,

            in_time_hour: 9,
            in_time_minute: 0,
            early_in_window_minutes: 15,
            late_grace_minutes: 15,

            out_time_hour: 17,
            out_time_minute: 0,
            early_out_grace_minutes: 10,
            overtime_after_minutes: 30,
            min_stay_before_out_minutes: 5,

            admin_auto_lock_minutes: 5,

            sound_enabled: true,
            save_unknown_snapshots: true,
            unknown_cooldown_seconds: 20,
            show_landmarks: true,
            mirror_camera: true,
            anti_spoof_check: true,
            min_face_size_px: 52.0,
            min_sharpness: 35.0,
            camera_index: 0,
            auto_sync_excel: true,
            excel_path: "data/attendance_log.xlsx".to_string(),
        }
    }
}

impl AppSettings {
    pub fn load(path: &Path) -> Self {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(settings) = serde_json::from_str::<AppSettings>(&text) {
                return settings;
            }
        }
        let s = Self::default();
        let _ = s.save(path);
        s
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    pub fn excel_file_path(&self, base_dir: &Path) -> PathBuf {
        let p = Path::new(&self.excel_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            base_dir.join(p)
        }
    }

    pub fn in_time_formatted(&self) -> String {
        format!("{:02}:{:02}", self.in_time_hour.min(23), self.in_time_minute.min(59))
    }

    pub fn out_time_formatted(&self) -> String {
        format!("{:02}:{:02}", self.out_time_hour.min(23), self.out_time_minute.min(59))
    }
}

/// Parses `"HH:MM"` into total minutes from midnight (0..=1439).
pub fn parse_hhmm_minutes(s: &str) -> Option<u32> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split(':');
    let h: u32 = parts.next()?.trim().parse().ok()?;
    let m: u32 = parts.next()?.trim().parse().ok()?;
    if h > 23 || m > 59 || parts.next().is_some() {
        return None;
    }
    Some(h * 60 + m)
}

/// Resolves the portable app base directory (folder containing executable or cwd in dev).
pub fn resolve_base_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            if dir.join("models").exists() {
                return dir.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}
