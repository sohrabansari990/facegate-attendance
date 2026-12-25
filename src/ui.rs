use crate::camera::{list_cameras, CameraDeviceInfo, CameraHandle};
use crate::config::{parse_hhmm_minutes, AppSettings, AttendanceMode, RecognizerModel};
use crate::db::{
    AttendanceEvent, AuditEntry, Database, EventStatus, Person, PersonEmbeddings, PersonSummary,
    TodayStats,
};
use crate::excel::export_workbook;
use crate::sound::{play_checkin_chime, play_checkout_chime, play_unknown_alert};
use crate::tracker::{AttendanceTracker, LogDecision};
use crate::vision::align::crop_portrait;
use crate::vision::{init_ort_runtime, FaceOverlay, VisionEngine};
use chrono::Local;
use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, CornerRadius, FontId, Layout, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};
use image::RgbImage;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

// Modern slate-dark palette
const BG_APP: Color32 = Color32::from_rgb(11, 15, 25);
const BG_PANEL: Color32 = Color32::from_rgb(17, 24, 39);
const BG_CARD: Color32 = Color32::from_rgb(24, 33, 52);
const BG_CARD_HOVER: Color32 = Color32::from_rgb(31, 42, 66);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(45, 58, 84);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);

const ACCENT_CYAN: Color32 = Color32::from_rgb(6, 182, 212);      // EARLY-IN
const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);  // CHECK-IN (ON TIME)
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);    // LATE
const ACCENT_ORANGE: Color32 = Color32::from_rgb(249, 115, 22);   // EARLY-OUT
const ACCENT_BLUE: Color32 = Color32::from_rgb(59, 130, 246);     // CHECK-OUT
const ACCENT_VIOLET: Color32 = Color32::from_rgb(139, 92, 246);   // OVERTIME
const ACCENT_INDIGO: Color32 = Color32::from_rgb(99, 102, 241);   // UI PRIMARY
const ACCENT_ROSE: Color32 = Color32::from_rgb(244, 63, 94);      // UNKNOWN / DANGER

fn status_color(status: &EventStatus) -> Color32 {
    match status {
        EventStatus::EarlyIn => ACCENT_CYAN,
        EventStatus::CheckIn => ACCENT_EMERALD,
        EventStatus::Late => ACCENT_AMBER,
        EventStatus::EarlyOut => ACCENT_ORANGE,
        EventStatus::CheckOut => ACCENT_BLUE,
        EventStatus::Overtime => ACCENT_VIOLET,
        EventStatus::Unknown => ACCENT_ROSE,
    }
}

fn status_short_badge(status: &EventStatus) -> &'static str {
    match status {
        EventStatus::EarlyIn => "EARLY IN",
        EventStatus::CheckIn => "ON TIME",
        EventStatus::Late => "LATE",
        EventStatus::EarlyOut => "EARLY OUT",
        EventStatus::CheckOut => "OUT",
        EventStatus::Overtime => "OVERTIME",
        EventStatus::Unknown => "UNKNOWN",
    }
}

fn fmt_mins_hhmm(mins: i32) -> String {
    let m = mins.rem_euclid(1440);
    format!("{:02}:{:02}", m / 60, m % 60)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Monitor,
    People,
    TimingAndAudit,
    History,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeedFilter {
    All,
    EarlyIn,
    CheckIn,
    Late,
    EarlyOut,
    CheckOut,
    Overtime,
    Unknown,
}

#[derive(Debug, Clone)]
struct OverlayBadge {
    bbox: [f32; 4],
    landmarks: [(f32, f32); 5],
    label: String,
    sublabel: String,
    color: Color32,
}

#[derive(Debug, Clone)]
enum GuidedPose {
    Front,
    Left,
    Right,
}

impl GuidedPose {
    fn prompt(&self) -> &'static str {
        match self {
            GuidedPose::Front => "Step 1/3: Look STRAIGHT at the camera",
            GuidedPose::Left => "Step 2/3: Turn head slightly LEFT",
            GuidedPose::Right => "Step 3/3: Turn head slightly RIGHT",
        }
    }
    fn label(&self) -> &'static str {
        match self {
            GuidedPose::Front => "front",
            GuidedPose::Left => "left",
            GuidedPose::Right => "right",
        }
    }
    fn matches_yaw(&self, yaw: f32) -> bool {
        match self {
            GuidedPose::Front => yaw.abs() < 0.14,
            GuidedPose::Left => yaw < -0.10,
            GuidedPose::Right => yaw > 0.10,
        }
    }
}

struct GuidedEnrollState {
    active: bool,
    existing_person_id: Option<i64>,
    person_code: String,
    full_name: String,
    department: String,
    role: String,
    phone: String,
    custom_in: String,
    custom_out: String,
    stage: usize,
    captured: Vec<(Vec<f32>, RgbImage, f32, String)>,
    last_capture: Option<Instant>,
}

impl GuidedEnrollState {
    fn current_pose(&self) -> Option<GuidedPose> {
        match self.stage {
            0 => Some(GuidedPose::Front),
            1 => Some(GuidedPose::Left),
            2 => Some(GuidedPose::Right),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct EditPersonState {
    person_id: i64,
    person_code: String,
    full_name: String,
    department: String,
    role: String,
    phone: String,
    custom_in: String,
    custom_out: String,
}

#[derive(Debug, Clone)]
enum PendingAdminAction {
    SwitchTab(ActiveTab),
    TogglePause,
    ExportExcel,
    OpenExcel,
    OpenFolder,
}

// Worker thread communication
enum WorkerMsg {
    InferenceDone {
        overlays: Vec<FaceOverlay>,
        infer_ms: f32,
    },
    Error(String),
    ModelSwitched(RecognizerModel),
}

struct WorkerCmd {
    frame: RgbImage,
    gallery: Vec<PersonEmbeddings>,
    det_threshold: f32,
    match_threshold: f32,
    min_face_size: f32,
    tta: bool,
}

enum WorkerControl {
    Frame(WorkerCmd),
    SwitchModel(RecognizerModel),
    Stop,
}

pub struct FaceGateApp {
    base_dir: PathBuf,
    settings_path: PathBuf,
    settings: AppSettings,
    db: Database,
    tracker: AttendanceTracker,

    // Navigation & Filters
    active_tab: ActiveTab,
    feed_filter: FeedFilter,
    feed_search: String,
    history_search: String,
    people_search: String,
    audit_search: String,
    paused: bool,

    // Offline Admin Auth state
    admin_user: Option<String>,
    last_admin_activity: Instant,
    show_auth_modal: bool,
    pending_admin_action: Option<PendingAdminAction>,
    auth_username: String,
    auth_password: String,
    auth_confirm: String,
    auth_error: String,
    failed_attempts: u32,
    lockout_until: Option<Instant>,
    // Change password fields (Settings tab)
    pw_current: String,
    pw_new: String,
    pw_confirm: String,

    // Camera + Mirror flag
    mirror_flag: Arc<AtomicBool>,
    camera: Option<CameraHandle>,
    cameras: Vec<CameraDeviceInfo>,
    last_frame_seq: u64,
    last_frame_image: Option<RgbImage>,
    camera_tex: Option<TextureHandle>,
    camera_fps: f32,

    // Background AI Worker
    worker_tx: Option<mpsc::SyncSender<WorkerControl>>,
    worker_rx: Option<mpsc::Receiver<WorkerMsg>>,
    worker_busy: Arc<AtomicBool>,
    last_overlays: Vec<FaceOverlay>,
    display_badges: Vec<OverlayBadge>,
    infer_ms: f32,
    model_status: String,
    vision_direct_error: Option<String>,
    enroll_vision: Option<VisionEngine>,

    // In-memory cached DB data
    gallery: Vec<PersonEmbeddings>,
    people: Vec<Person>,
    today_events: Vec<AttendanceEvent>,
    all_events: Vec<AttendanceEvent>,
    audit_entries: Vec<AuditEntry>,
    summaries: Vec<PersonSummary>,
    stats: TodayStats,
    thumb_cache: HashMap<String, TextureHandle>,
    logo_tex: Option<TextureHandle>,

    // Excel status
    excel_dirty: bool,
    last_excel_sync: Instant,
    excel_status: String,
    excel_locked_warning: bool,

    // Enrollment / Edit form state
    enroll_code: String,
    enroll_name: String,
    enroll_dept: String,
    enroll_role: String,
    enroll_phone: String,
    enroll_custom_in: String,
    enroll_custom_out: String,
    edit_person: Option<EditPersonState>,
    guided: Option<GuidedEnrollState>,
    toast: Option<(String, Color32, Instant)>,

    // Last scan banner
    last_verified_banner: Option<(String, String, EventStatus, String, f32, Instant)>,
}

impl FaceGateApp {
    pub fn new(base_dir: PathBuf) -> Self {
        let data_dir = base_dir.join("data");
        let _ = std::fs::create_dir_all(data_dir.join("thumbnails"));
        let _ = std::fs::create_dir_all(data_dir.join("unknown"));

        let settings_path = data_dir.join("settings.json");
        let settings = AppSettings::load(&settings_path);
        let db = Database::open(&data_dir.join("attendance.db"))
            .expect("Failed to open SQLite database");

        let mut vision_direct_error = None;
        let ort_env = match init_ort_runtime(&base_dir) {
            Ok(env) => Some(env),
            Err(e) => {
                vision_direct_error = Some(e.to_string());
                None
            }
        };
        let model_status = if ort_env.is_some() {
            format!("ONNX Ready • {}", settings.recognizer.display_name())
        } else {
            "ONNX Runtime Error".to_string()
        };

        let enroll_vision = if let Some(ref env) = ort_env {
            match VisionEngine::load(env, &base_dir, settings.recognizer) {
                Ok(v) => Some(v),
                Err(e) => {
                    vision_direct_error = Some(e.to_string());
                    None
                }
            }
        } else {
            None
        };

        let worker_busy = Arc::new(AtomicBool::new(false));
        let (worker_tx, worker_rx) = if let Some(ref env) = ort_env {
            if vision_direct_error.is_none() {
                let (tx_cmd, rx_cmd) = mpsc::sync_channel::<WorkerControl>(1);
                let (tx_msg, rx_msg) = mpsc::channel::<WorkerMsg>();
                let base_clone = base_dir.clone();
                let init_model = settings.recognizer;
                let busy_clone = Arc::clone(&worker_busy);
                let env_clone = env.clone();
                std::thread::spawn(move || {
                    let mut engine = match VisionEngine::load(&env_clone, &base_clone, init_model) {
                        Ok(e) => e,
                        Err(err) => {
                            let _ = tx_msg.send(WorkerMsg::Error(err.to_string()));
                            return;
                        }
                    };
                    while let Ok(ctrl) = rx_cmd.recv() {
                        match ctrl {
                            WorkerControl::Stop => break,
                            WorkerControl::SwitchModel(m) => {
                                match engine.switch_recognizer(&base_clone, m) {
                                    Ok(()) => {
                                        let _ = tx_msg.send(WorkerMsg::ModelSwitched(m));
                                    }
                                    Err(err) => {
                                        let _ = tx_msg.send(WorkerMsg::Error(err.to_string()));
                                    }
                                }
                            }
                            WorkerControl::Frame(cmd) => {
                                busy_clone.store(true, Ordering::Relaxed);
                                let t0 = Instant::now();
                                match engine.process_frame(
                                    &cmd.frame,
                                    &cmd.gallery,
                                    cmd.det_threshold,
                                    cmd.match_threshold,
                                    cmd.min_face_size,
                                    cmd.tta,
                                ) {
                                    Ok(overlays) => {
                                        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
                                        let _ = tx_msg.send(WorkerMsg::InferenceDone {
                                            overlays,
                                            infer_ms,
                                        });
                                    }
                                    Err(err) => {
                                        let _ = tx_msg.send(WorkerMsg::Error(err.to_string()));
                                    }
                                }
                                busy_clone.store(false, Ordering::Relaxed);
                            }
                        }
                    }
                });
                (Some(tx_cmd), Some(rx_msg))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let mirror_flag = Arc::new(AtomicBool::new(settings.mirror_camera));
        let cameras = list_cameras();
        let camera = Some(CameraHandle::start(
            settings.camera_index,
            Arc::clone(&mirror_flag),
        ));

        let mut app = Self {
            base_dir,
            settings_path,
            settings,
            db,
            tracker: AttendanceTracker::new(),
            active_tab: ActiveTab::Monitor,
            feed_filter: FeedFilter::All,
            feed_search: String::new(),
            history_search: String::new(),
            people_search: String::new(),
            audit_search: String::new(),
            paused: false,
            admin_user: None,
            last_admin_activity: Instant::now(),
            show_auth_modal: false,
            pending_admin_action: None,
            auth_username: "admin".to_string(),
            auth_password: String::new(),
            auth_confirm: String::new(),
            auth_error: String::new(),
            failed_attempts: 0,
            lockout_until: None,
            pw_current: String::new(),
            pw_new: String::new(),
            pw_confirm: String::new(),
            mirror_flag,
            camera,
            cameras,
            last_frame_seq: 0,
            last_frame_image: None,
            camera_tex: None,
            camera_fps: 0.0,
            worker_tx,
            worker_rx,
            worker_busy,
            last_overlays: Vec::new(),
            display_badges: Vec::new(),
            infer_ms: 0.0,
            model_status,
            vision_direct_error,
            enroll_vision,
            gallery: Vec::new(),
            people: Vec::new(),
            today_events: Vec::new(),
            all_events: Vec::new(),
            audit_entries: Vec::new(),
            summaries: Vec::new(),
            stats: TodayStats::default(),
            thumb_cache: HashMap::new(),
            logo_tex: None,
            excel_dirty: false,
            last_excel_sync: Instant::now(),
            excel_status: "Excel ready".to_string(),
            excel_locked_warning: false,
            enroll_code: String::new(),
            enroll_name: String::new(),
            enroll_dept: "CS / General".to_string(),
            enroll_role: "Student".to_string(),
            enroll_phone: String::new(),
            enroll_custom_in: String::new(),
            enroll_custom_out: String::new(),
            edit_person: None,
            guided: None,
            toast: None,
            last_verified_banner: None,
        };
        app.refresh_data();
        app
    }

    fn is_admin(&self) -> bool {
        self.admin_user.is_some()
    }

    fn touch_admin(&mut self) {
        if self.admin_user.is_some() {
            self.last_admin_activity = Instant::now();
        }
    }

    fn request_admin_action(&mut self, action: PendingAdminAction) {
        if self.is_admin() {
            self.touch_admin();
            self.execute_admin_action(action);
        } else {
            self.pending_admin_action = Some(action);
            self.auth_error.clear();
            self.auth_password.clear();
            self.auth_confirm.clear();
            self.show_auth_modal = true;
        }
    }

    fn execute_admin_action(&mut self, action: PendingAdminAction) {
        match action {
            PendingAdminAction::SwitchTab(tab) => {
                self.active_tab = tab;
                self.refresh_data();
            }
            PendingAdminAction::TogglePause => {
                self.paused = !self.paused;
                let state = if self.paused { "paused" } else { "resumed" };
                self.audit("CAMERA_TOGGLE", "Monitor", state);
            }
            PendingAdminAction::ExportExcel => {
                self.audit("MANUAL_EXCEL_EXPORT", &self.settings.excel_path.clone(), "Exported 4-sheet workbook");
                self.sync_excel_now(true);
            }
            PendingAdminAction::OpenExcel => {
                let p = self.settings.excel_file_path(&self.base_dir);
                if !p.exists() {
                    self.sync_excel_now(false);
                }
                let _ = open::that(p);
            }
            PendingAdminAction::OpenFolder => {
                let _ = open::that(self.base_dir.join("data"));
            }
        }
    }

    fn lock_admin(&mut self, reason: &str) {
        if let Some(u) = self.admin_user.take() {
            let act = if reason == "auto" {
                "ADMIN_AUTO_LOCK"
            } else {
                "ADMIN_LOGOUT"
            };
            let _ = self.db.record_audit(&u, act, &u, "Admin panel locked");
            self.refresh_data();
            self.active_tab = ActiveTab::Monitor;
            self.edit_person = None;
            self.show_toast(
                if reason == "auto" {
                    "Admin auto-locked (idle timeout)"
                } else {
                    "Admin session locked"
                },
                ACCENT_AMBER,
            );
        }
    }

    fn check_auto_lock(&mut self) {
        if self.admin_user.is_some() && self.settings.admin_auto_lock_minutes > 0 {
            let limit = Duration::from_secs((self.settings.admin_auto_lock_minutes as u64) * 60);
            if self.last_admin_activity.elapsed() >= limit {
                self.lock_admin("auto");
            }
        }
    }

    fn audit(&self, action: &str, target: &str, details: &str) {
        let actor = self.admin_user.as_deref().unwrap_or("system");
        let _ = self.db.record_audit(actor, action, target, details);
    }

    fn show_toast(&mut self, msg: impl Into<String>, color: Color32) {
        self.toast = Some((msg.into(), color, Instant::now()));
    }

    fn refresh_data(&mut self) {
        let model_key = self.settings.recognizer.db_key();
        let today = Local::now().format("%Y-%m-%d").to_string();
        let def_in = self.settings.in_time_formatted();
        let def_out = self.settings.out_time_formatted();
        self.gallery = self.db.load_gallery(model_key).unwrap_or_default();
        self.people = self.db.list_people(model_key).unwrap_or_default();
        self.today_events = self.db.list_events_by_date(&today, 300).unwrap_or_default();
        self.all_events = self.db.list_all_events(1000).unwrap_or_default();
        self.audit_entries = self.db.list_audit_log(500).unwrap_or_default();
        self.summaries = self.db.compute_summaries(&def_in, &def_out).unwrap_or_default();
        self.stats = self.db.today_stats(&today).unwrap_or_default();
    }

    fn sync_excel_now(&mut self, force_toast: bool) {
        let path = self.settings.excel_file_path(&self.base_dir);
        let def_in = self.settings.in_time_formatted();
        let def_out = self.settings.out_time_formatted();
        match export_workbook(
            &self.db,
            &path,
            &self.settings.institute_name,
            &def_in,
            &def_out,
        ) {
            Ok(saved) => {
                self.excel_dirty = false;
                self.excel_locked_warning = false;
                self.last_excel_sync = Instant::now();
                self.excel_status = format!("Synced {}", Local::now().format("%H:%M:%S"));
                if force_toast {
                    self.show_toast(
                        format!(
                            "Excel saved: {}",
                            saved.file_name().unwrap_or_default().to_string_lossy()
                        ),
                        ACCENT_EMERALD,
                    );
                }
            }
            Err(e) => {
                self.excel_locked_warning = true;
                self.excel_status = "Excel locked (saved in DB)".to_string();
                if force_toast {
                    self.show_toast(format!("{}", e), ACCENT_AMBER);
                }
            }
        }
    }

    fn save_thumbnail(base_dir: &Path, folder: &str, name_prefix: &str, img: &RgbImage) -> Option<String> {
        let dir = base_dir.join("data").join(folder);
        let _ = std::fs::create_dir_all(&dir);
        let fname = format!("{}_{}.jpg", name_prefix, uuid::Uuid::new_v4().simple());
        let full = dir.join(&fname);
        if img.save(&full).is_ok() {
            Some(full.to_string_lossy().to_string())
        } else {
            None
        }
    }

    fn get_thumb_texture(&mut self, ctx: &egui::Context, path: &str) -> Option<TextureHandle> {
        if let Some(h) = self.thumb_cache.get(path) {
            return Some(h.clone());
        }
        let img = image::open(path).ok()?.to_rgb8();
        let size = [img.width() as usize, img.height() as usize];
        let cimg = ColorImage::from_rgb(size, img.as_raw());
        let handle = ctx.load_texture(format!("thumb_{}", path), cimg, TextureOptions::LINEAR);
        self.thumb_cache.insert(path.to_string(), handle.clone());
        Some(handle)
    }

    fn restart_camera(&mut self) {
        if let Some(mut c) = self.camera.take() {
            c.shutdown();
        }
        self.last_frame_seq = 0;
        self.camera = Some(CameraHandle::start(
            self.settings.camera_index,
            Arc::clone(&self.mirror_flag),
        ));
    }

    fn poll_camera_and_ai(&mut self, ctx: &egui::Context) {
        if let Some(ref cam) = self.camera {
            if let Ok(guard) = cam.latest.lock() {
                if let Some(ref lf) = *guard {
                    if lf.seq != self.last_frame_seq {
                        self.last_frame_seq = lf.seq;
                        self.camera_fps = lf.fps;
                        let img = lf.image.clone();
                        let cimg = ColorImage::from_rgb(
                            [img.width() as usize, img.height() as usize],
                            img.as_raw(),
                        );
                        if let Some(ref mut tex) = self.camera_tex {
                            tex.set(cimg, TextureOptions::LINEAR);
                        } else {
                            self.camera_tex = Some(ctx.load_texture(
                                "live_camera",
                                cimg,
                                TextureOptions::LINEAR,
                            ));
                        }
                        self.last_frame_image = Some(img);
                    }
                }
            }
        }

        if !self.paused && !self.worker_busy.load(Ordering::Relaxed) {
            if let (Some(ref tx), Some(ref frame)) = (&self.worker_tx, &self.last_frame_image) {
                let cmd = WorkerCmd {
                    frame: frame.clone(),
                    gallery: self.gallery.clone(),
                    det_threshold: self.settings.detector_score_threshold,
                    match_threshold: self.settings.match_threshold,
                    min_face_size: self.settings.min_face_size_px,
                    tta: false,
                };
                let _ = tx.try_send(WorkerControl::Frame(cmd));
            }
        }

        let mut msgs = Vec::new();
        if let Some(ref rx) = self.worker_rx {
            while let Ok(m) = rx.try_recv() {
                msgs.push(m);
            }
        }
        for msg in msgs {
            match msg {
                WorkerMsg::InferenceDone { overlays, infer_ms } => {
                    self.infer_ms = infer_ms;
                    self.handle_inference_results(overlays);
                }
                WorkerMsg::Error(e) => {
                    self.show_toast(format!("AI error: {}", e), ACCENT_ROSE);
                }
                WorkerMsg::ModelSwitched(m) => {
                    self.model_status = format!("ONNX Ready • {}", m.display_name());
                    self.refresh_data();
                    self.show_toast(format!("Switched to {}", m.display_name()), ACCENT_BLUE);
                }
            }
        }

        if self.excel_dirty
            && self.settings.auto_sync_excel
            && self.last_excel_sync.elapsed() >= Duration::from_secs(4)
        {
            self.sync_excel_now(false);
        }
    }

    fn handle_inference_results(&mut self, overlays: Vec<FaceOverlay>) {
        if self.guided.as_ref().map(|g| g.active).unwrap_or(false) {
            self.process_guided_enrollment(&overlays);
        }

        let mut badges = Vec::new();
        let mut data_changed = false;
        let frame_opt = self.last_frame_image.clone();

        for ov in &overlays {
            if self.guided.as_ref().map(|g| g.active).unwrap_or(false) {
                let pose_ok = self
                    .guided
                    .as_ref()
                    .and_then(|g| g.current_pose())
                    .map(|p| p.matches_yaw(ov.yaw_proxy))
                    .unwrap_or(false);
                let sharp_ok = ov.sharpness >= self.settings.min_sharpness;
                badges.push(OverlayBadge {
                    bbox: ov.bbox,
                    landmarks: ov.landmarks,
                    label: if pose_ok && sharp_ok {
                        "HOLD STILL ✓".to_string()
                    } else if !sharp_ok {
                        "TOO BLURRY".to_string()
                    } else {
                        "ADJUST HEAD".to_string()
                    },
                    sublabel: format!("Sharp {:.0} • Yaw {:+.2}", ov.sharpness, ov.yaw_proxy),
                    color: if pose_ok && sharp_ok {
                        ACCENT_EMERALD
                    } else {
                        ACCENT_AMBER
                    },
                });
                continue;
            }

            let spoof_suspect = self.settings.anti_spoof_check && ov.liveness_score < 0.24;

            if let Some(ref m) = ov.match_result {
                if spoof_suspect {
                    badges.push(OverlayBadge {
                        bbox: ov.bbox,
                        landmarks: ov.landmarks,
                        label: format!("{} (CHECK LIVE)", m.full_name),
                        sublabel: "Low texture / glare".to_string(),
                        color: ACCENT_AMBER,
                    });
                    continue;
                }

                let decision = self.tracker.evaluate_match(
                    m.person_id,
                    m.custom_in_time.as_deref(),
                    m.custom_out_time.as_deref(),
                    &self.settings,
                    &self.db,
                );

                match decision {
                    LogDecision::LogEntry { status, note } => {
                        let snap = frame_opt.as_ref().and_then(|fr| {
                            let crop = crop_portrait(fr, ov.bbox, 160);
                            Self::save_thumbnail(&self.base_dir, "thumbnails", &m.person_code, &crop)
                        });
                        if self
                            .db
                            .record_event(
                                Some(m.person_id),
                                &m.person_code,
                                &m.full_name,
                                &m.department,
                                status.clone(),
                                m.score,
                                snap.as_deref(),
                                self.settings.recognizer.db_key(),
                                &note,
                            )
                            .is_ok()
                        {
                            play_checkin_chime(
                                self.settings.sound_enabled,
                                status == EventStatus::Late,
                            );
                            self.last_verified_banner = Some((
                                m.full_name.clone(),
                                m.person_code.clone(),
                                status.clone(),
                                note.clone(),
                                m.score,
                                Instant::now(),
                            ));
                            self.excel_dirty = true;
                            data_changed = true;
                        }
                        badges.push(OverlayBadge {
                            bbox: ov.bbox,
                            landmarks: ov.landmarks,
                            label: format!("{} • {}", m.full_name, status_short_badge(&status)),
                            sublabel: format!("{} • {:.0}%", note, (m.score * 100.0).clamp(0.0, 99.9)),
                            color: status_color(&status),
                        });
                    }
                    LogDecision::LogExit { status, note } => {
                        let snap = frame_opt.as_ref().and_then(|fr| {
                            let crop = crop_portrait(fr, ov.bbox, 160);
                            Self::save_thumbnail(&self.base_dir, "thumbnails", &m.person_code, &crop)
                        });
                        if self
                            .db
                            .record_event(
                                Some(m.person_id),
                                &m.person_code,
                                &m.full_name,
                                &m.department,
                                status.clone(),
                                m.score,
                                snap.as_deref(),
                                self.settings.recognizer.db_key(),
                                &note,
                            )
                            .is_ok()
                        {
                            play_checkout_chime(self.settings.sound_enabled);
                            self.last_verified_banner = Some((
                                m.full_name.clone(),
                                m.person_code.clone(),
                                status.clone(),
                                note.clone(),
                                m.score,
                                Instant::now(),
                            ));
                            self.excel_dirty = true;
                            data_changed = true;
                        }
                        badges.push(OverlayBadge {
                            bbox: ov.bbox,
                            landmarks: ov.landmarks,
                            label: format!("{} • {}", m.full_name, status_short_badge(&status)),
                            sublabel: format!("{} • {:.0}%", note, (m.score * 100.0).clamp(0.0, 99.9)),
                            color: status_color(&status),
                        });
                    }
                    LogDecision::PendingConfirm { count, needed } => {
                        badges.push(OverlayBadge {
                            bbox: ov.bbox,
                            landmarks: ov.landmarks,
                            label: format!("{} ({}/{})", m.full_name, count, needed),
                            sublabel: format!("Confirming • {:.0}%", m.score * 100.0),
                            color: ACCENT_INDIGO,
                        });
                    }
                    LogDecision::OnCooldown { remaining_secs } => {
                        badges.push(OverlayBadge {
                            bbox: ov.bbox,
                            landmarks: ov.landmarks,
                            label: m.full_name.clone(),
                            sublabel: format!(
                                "Marked • wait {}s • {:.0}%",
                                remaining_secs,
                                m.score * 100.0
                            ),
                            color: ACCENT_EMERALD,
                        });
                    }
                    LogDecision::AlreadyCheckedInToday => {
                        badges.push(OverlayBadge {
                            bbox: ov.bbox,
                            landmarks: ov.landmarks,
                            label: format!("{} ✓", m.full_name),
                            sublabel: format!("Already Checked In • {:.0}%", m.score * 100.0),
                            color: ACCENT_EMERALD,
                        });
                    }
                    LogDecision::Skip | LogDecision::LogUnknown => {}
                }
            } else {
                let dec = self.tracker.evaluate_unknown(&self.settings);
                if matches!(dec, LogDecision::LogUnknown) {
                    let snap = frame_opt.as_ref().and_then(|fr| {
                        let crop = crop_portrait(fr, ov.bbox, 160);
                        Self::save_thumbnail(&self.base_dir, "unknown", "unk", &crop)
                    });
                    if self
                        .db
                        .record_event(
                            None,
                            "UNKNOWN",
                            "Unrecognized Visitor",
                            "-",
                            EventStatus::Unknown,
                            ov.raw_best_score,
                            snap.as_deref(),
                            self.settings.recognizer.db_key(),
                            "Snapshot captured for review",
                        )
                        .is_ok()
                    {
                        play_unknown_alert(self.settings.sound_enabled);
                        self.excel_dirty = true;
                        data_changed = true;
                    }
                }
                badges.push(OverlayBadge {
                    bbox: ov.bbox,
                    landmarks: ov.landmarks,
                    label: "UNKNOWN".to_string(),
                    sublabel: format!(
                        "Best match {:.0}% (< {:.0}%)",
                        ov.raw_best_score * 100.0,
                        self.settings.match_threshold * 100.0
                    ),
                    color: ACCENT_ROSE,
                });
            }
        }

        self.last_overlays = overlays;
        self.display_badges = badges;
        if data_changed {
            self.refresh_data();
        }
    }

    fn process_guided_enrollment(&mut self, overlays: &[FaceOverlay]) {
        if overlays.len() != 1 {
            return;
        }
        let ov = &overlays[0];
        let emb = match ov.query_embedding {
            Some(ref e) => e.clone(),
            None => return,
        };
        if ov.sharpness < self.settings.min_sharpness {
            return;
        }

        let mut finished = None;
        if let Some(ref mut g) = self.guided {
            if let Some(last) = g.last_capture {
                if last.elapsed() < Duration::from_millis(900) {
                    return;
                }
            }
            if let Some(pose) = g.current_pose() {
                if pose.matches_yaw(ov.yaw_proxy) {
                    let thumb = self
                        .last_frame_image
                        .as_ref()
                        .map(|fr| crop_portrait(fr, ov.bbox, 160))
                        .or_else(|| ov.aligned_112.clone());
                    if let Some(img) = thumb {
                        g.captured
                            .push((emb, img, ov.sharpness, pose.label().to_string()));
                        g.stage += 1;
                        g.last_capture = Some(Instant::now());
                        if g.stage >= 3 {
                            g.active = false;
                            finished = Some((
                                g.existing_person_id,
                                g.person_code.clone(),
                                g.full_name.clone(),
                                g.department.clone(),
                                g.role.clone(),
                                g.phone.clone(),
                                g.custom_in.clone(),
                                g.custom_out.clone(),
                                g.captured.clone(),
                            ));
                        }
                    }
                }
            }
        }

        if let Some((existing_id, code, name, dept, role, phone, cin, cout, samples)) = finished {
            self.guided = None;
            let pid_res = if let Some(pid) = existing_id {
                Ok(pid)
            } else {
                let first_thumb = samples.first().and_then(|(_, img, _, _)| {
                    Self::save_thumbnail(&self.base_dir, "thumbnails", &code, img)
                });
                let cin_opt = if cin.trim().is_empty() { None } else { Some(cin.trim()) };
                let cout_opt = if cout.trim().is_empty() { None } else { Some(cout.trim()) };
                self.db.upsert_person(
                    &code,
                    &name,
                    &dept,
                    &role,
                    &phone,
                    cin_opt,
                    cout_opt,
                    first_thumb.as_deref(),
                )
            };

            match pid_res {
                Ok(pid) => {
                    for (emb, img, sharp, pose) in samples {
                        let p = Self::save_thumbnail(&self.base_dir, "thumbnails", &code, &img);
                        let _ = self.db.add_embedding(
                            pid,
                            self.settings.recognizer.db_key(),
                            &emb,
                            sharp,
                            &pose,
                            p.as_deref(),
                        );
                    }
                    let act = if existing_id.is_some() { "PHOTOS_ADDED" } else { "PERSON_ADDED" };
                    self.audit(act, &code, &format!("{} (3 live poses)", name));
                    self.refresh_data();
                    self.excel_dirty = true;
                    play_checkin_chime(self.settings.sound_enabled, false);
                    self.show_toast(
                        format!("Saved 3 sharp poses for '{}'!", name),
                        ACCENT_EMERALD,
                    );
                }
                Err(e) => {
                    self.show_toast(format!("Enroll DB error: {}", e), ACCENT_ROSE);
                }
            }
        }
    }

    fn enroll_from_photos_for(
        &mut self,
        existing_person_id: Option<i64>,
        code: String,
        name: String,
        dept: String,
        role: String,
        phone: String,
        custom_in: String,
        custom_out: String,
        paths: Vec<PathBuf>,
    ) {
        if code.trim().is_empty() || name.trim().is_empty() {
            self.show_toast("Please enter ID / Code and Full Name first.", ACCENT_AMBER);
            return;
        }
        let cin = custom_in.trim();
        let cout = custom_out.trim();
        if !cin.is_empty() && parse_hhmm_minutes(cin).is_none() {
            self.show_toast("Custom IN time must be HH:MM (e.g. 08:30).", ACCENT_AMBER);
            return;
        }
        if !cout.is_empty() && parse_hhmm_minutes(cout).is_none() {
            self.show_toast("Custom OUT time must be HH:MM (e.g. 16:30).", ACCENT_AMBER);
            return;
        }

        let det_thr = self.settings.detector_score_threshold;
        let model_key = self.settings.recognizer.db_key().to_string();

        let mut extracted = Vec::new();
        let mut errors = Vec::new();
        if let Some(ref mut engine) = self.enroll_vision {
            for p in &paths {
                match image::open(p) {
                    Ok(dyn_img) => {
                        let rgb = dyn_img.to_rgb8();
                        match engine.embed_photo(&rgb, det_thr) {
                            Ok((emb, _aligned, sharp, bbox)) => {
                                let thumb = crop_portrait(&rgb, bbox, 160);
                                extracted.push((emb, thumb, sharp));
                            }
                            Err(e) => errors.push(format!(
                                "{}: {}",
                                p.file_name().unwrap_or_default().to_string_lossy(),
                                e
                            )),
                        }
                    }
                    Err(e) => errors.push(format!(
                        "{}: {}",
                        p.file_name().unwrap_or_default().to_string_lossy(),
                        e
                    )),
                }
            }
        } else {
            self.show_toast("Vision engine not loaded.", ACCENT_ROSE);
            return;
        }

        if extracted.is_empty() {
            self.show_toast(
                format!("No usable faces found. {}", errors.join(" | ")),
                ACCENT_ROSE,
            );
            return;
        }

        let pid_res = if let Some(pid) = existing_person_id {
            Ok(pid)
        } else {
            let first_thumb =
                Self::save_thumbnail(&self.base_dir, "thumbnails", &code, &extracted[0].1);
            self.db.upsert_person(
                &code,
                &name,
                &dept,
                &role,
                &phone,
                if cin.is_empty() { None } else { Some(cin) },
                if cout.is_empty() { None } else { Some(cout) },
                first_thumb.as_deref(),
            )
        };

        match pid_res {
            Ok(pid) => {
                let n = extracted.len();
                for (i, (emb, thumb, sharp)) in extracted.into_iter().enumerate() {
                    let saved = Self::save_thumbnail(&self.base_dir, "thumbnails", &code, &thumb);
                    let _ = self.db.add_embedding(
                        pid,
                        &model_key,
                        &emb,
                        sharp,
                        &format!("photo_{}", i + 1),
                        saved.as_deref(),
                    );
                }
                let act = if existing_person_id.is_some() { "PHOTOS_ADDED" } else { "PERSON_ADDED" };
                self.audit(act, &code, &format!("{} ({} photo(s))", name, n));
                self.refresh_data();
                self.excel_dirty = true;
                let suffix = if errors.is_empty() {
                    String::new()
                } else {
                    format!(" ({} skipped)", errors.len())
                };
                self.show_toast(
                    format!("Saved {} photo(s) for '{}'{}!", n, name, suffix),
                    ACCENT_EMERALD,
                );
            }
            Err(e) => {
                self.show_toast(format!("DB error: {}", e), ACCENT_ROSE);
            }
        }
    }

    fn get_logo_texture(&mut self, ctx: &egui::Context) -> Option<TextureHandle> {
        if let Some(ref h) = self.logo_tex {
            return Some(h.clone());
        }
        let img = image::load_from_memory(include_bytes!("../assets/app_logo.png"))
            .ok()?
            .to_rgba8();
        let size = [img.width() as usize, img.height() as usize];
        let cimg = ColorImage::from_rgba_unmultiplied(size, img.as_raw());
        let handle = ctx.load_texture("facegate_logo", cimg, TextureOptions::LINEAR);
        self.logo_tex = Some(handle.clone());
        Some(handle)
    }

    fn apply_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = BG_PANEL;
        visuals.panel_fill = BG_APP;
        visuals.extreme_bg_color = BG_APP;
        visuals.faint_bg_color = BG_CARD;
        visuals.widgets.noninteractive.bg_fill = BG_CARD;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
        visuals.widgets.inactive.bg_fill = BG_CARD;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
        visuals.widgets.hovered.bg_fill = BG_CARD_HOVER;
        visuals.widgets.active.bg_fill = ACCENT_INDIGO;
        visuals.selection.bg_fill = ACCENT_INDIGO.gamma_multiply(0.45);
        visuals.window_corner_radius = CornerRadius::same(10);
        ctx.set_visuals(visuals);
    }

    fn draw_top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(16, 10)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    // Clean brand logo + name
                    if let Some(logo) = self.get_logo_texture(ctx) {
                        ui.add(
                            egui::Image::new((logo.id(), Vec2::splat(30.0)))
                                .corner_radius(CornerRadius::same(6)),
                        );
                        ui.add_space(4.0);
                    }
                    ui.label(
                        RichText::new("FaceGate")
                            .size(20.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(18.0);

                    let tabs = [
                        (ActiveTab::Monitor, "Live Monitor", false),
                        (ActiveTab::People, "People & Enroll", true),
                        (ActiveTab::TimingAndAudit, "Timing & Audit", true),
                        (ActiveTab::History, "History & Analytics", true),
                        (ActiveTab::Settings, "Settings", true),
                    ];
                    let authed = self.is_admin();
                    for (tab, label, protected) in tabs {
                        let active = self.active_tab == tab;
                        let display = if protected && !authed {
                            format!("🔒 {}", label)
                        } else {
                            label.to_string()
                        };
                        let btn = egui::Button::new(
                            RichText::new(display)
                                .size(13.0)
                                .strong()
                                .color(if active { Color32::WHITE } else { TEXT_MUTED }),
                        )
                        .fill(if active {
                            ACCENT_INDIGO
                        } else {
                            Color32::TRANSPARENT
                        })
                        .stroke(Stroke::new(
                            1.0_f32,
                            if active {
                                ACCENT_INDIGO
                            } else {
                                Color32::TRANSPARENT
                            },
                        ))
                        .corner_radius(CornerRadius::same(7));
                        if ui.add(btn).clicked() {
                            if protected && !authed {
                                self.request_admin_action(PendingAdminAction::SwitchTab(tab));
                            } else {
                                self.active_tab = tab;
                                self.touch_admin();
                                self.refresh_data();
                            }
                        }
                    }

                    // Right side: Admin lock button + live pill + metrics
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if let Some(user) = self.admin_user.clone() {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(format!("🔓 {} • Lock", user))
                                            .size(11.5)
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(ACCENT_AMBER.gamma_multiply(0.85))
                                    .corner_radius(CornerRadius::same(12)),
                                )
                                .clicked()
                            {
                                self.lock_admin("manual");
                            }
                        } else if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("🔒 Admin Login")
                                        .size(11.5)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                )
                                .fill(BG_CARD_HOVER)
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .corner_radius(CornerRadius::same(12)),
                            )
                            .clicked()
                        {
                            self.pending_admin_action = None;
                            self.auth_error.clear();
                            self.auth_password.clear();
                            self.auth_confirm.clear();
                            self.show_auth_modal = true;
                        }

                        ui.add_space(6.0);
                        let live_color = if self.paused {
                            ACCENT_AMBER
                        } else {
                            ACCENT_EMERALD
                        };
                        let live_text = if self.paused { "● PAUSED" } else { "● LIVE" };
                        egui::Frame::new()
                            .fill(live_color.gamma_multiply(0.16))
                            .stroke(Stroke::new(1.0_f32, live_color.gamma_multiply(0.5)))
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(egui::Margin::symmetric(10, 4))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(live_text)
                                        .size(11.5)
                                        .strong()
                                        .color(live_color),
                                );
                            });

                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!(
                                "{:.0} FPS • {:.0} ms • Shift {}–{}",
                                self.camera_fps,
                                self.infer_ms,
                                self.settings.in_time_formatted(),
                                self.settings.out_time_formatted(),
                            ))
                            .size(11.5)
                            .color(TEXT_MUTED),
                        );

                        if let Some((ref msg, color, at)) = self.toast {
                            if at.elapsed() < Duration::from_secs(4) {
                                ui.add_space(8.0);
                                ui.label(RichText::new(msg).size(12.0).strong().color(color));
                            }
                        }
                    });
                });
            });
    }

    fn draw_auth_modal(&mut self, ctx: &egui::Context) {
        if !self.show_auth_modal {
            return;
        }
        let has_admin = self.db.has_admin_account().unwrap_or(false);
        let title = if has_admin {
            "Admin Authentication Required"
        } else {
            "Create Offline Admin Account"
        };

        let mut close_modal = false;
        let mut submit = false;

        egui::Window::new(title)
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(360.0, 220.0))
            .show(ctx, |ui| {
                ui.add_space(4.0);
                if has_admin {
                    ui.label(
                        RichText::new("Protected admin controls require offline login.")
                            .size(12.0)
                            .color(TEXT_MUTED),
                    );
                } else {
                    ui.label(
                        RichText::new(
                            "First-time setup: create an admin username & password to lock edits, timing rules, and audit logs offline.",
                        )
                        .size(12.0)
                        .color(TEXT_MUTED),
                    );
                }
                ui.add_space(10.0);

                egui::Grid::new("auth_grid")
                    .num_columns(2)
                    .spacing([10.0, 8.0])
                    .show(ui, |ui| {
                        ui.label("Username:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.auth_username)
                                .desired_width(210.0),
                        );
                        ui.end_row();

                        ui.label("Password:");
                        let pw_resp = ui.add(
                            egui::TextEdit::singleline(&mut self.auth_password)
                                .password(true)
                                .desired_width(210.0),
                        );
                        if pw_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && has_admin {
                            submit = true;
                        }
                        ui.end_row();

                        if !has_admin {
                            ui.label("Confirm Password:");
                            let c_resp = ui.add(
                                egui::TextEdit::singleline(&mut self.auth_confirm)
                                    .password(true)
                                    .desired_width(210.0),
                            );
                            if c_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                submit = true;
                            }
                            ui.end_row();
                        }
                    });

                if !self.auth_error.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(&self.auth_error)
                            .size(11.5)
                            .strong()
                            .color(ACCENT_ROSE),
                    );
                }

                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    let btn_lbl = if has_admin { "Unlock Admin" } else { "Create & Unlock" };
                    if ui
                        .add(
                            egui::Button::new(RichText::new(btn_lbl).strong().color(Color32::WHITE))
                                .fill(ACCENT_INDIGO)
                                .min_size(Vec2::new(130.0, 30.0)),
                        )
                        .clicked()
                    {
                        submit = true;
                    }
                    if ui.button("Cancel").clicked() {
                        close_modal = true;
                    }
                });
            });

        if submit {
            if let Some(until) = self.lockout_until {
                if Instant::now() < until {
                    let left = (until - Instant::now()).as_secs();
                    self.auth_error = format!("Too many attempts. Wait {}s.", left);
                    return;
                } else {
                    self.lockout_until = None;
                    self.failed_attempts = 0;
                }
            }

            if has_admin {
                match self
                    .db
                    .verify_admin_login(&self.auth_username, &self.auth_password)
                {
                    Ok(true) => {
                        let user = self.auth_username.trim().to_lowercase();
                        self.admin_user = Some(user);
                        self.last_admin_activity = Instant::now();
                        self.failed_attempts = 0;
                        self.auth_password.clear();
                        self.auth_error.clear();
                        self.show_auth_modal = false;
                        self.refresh_data();
                        if let Some(act) = self.pending_admin_action.take() {
                            self.execute_admin_action(act);
                        }
                        self.show_toast("Admin unlocked", ACCENT_EMERALD);
                    }
                    Ok(false) => {
                        self.failed_attempts += 1;
                        if self.failed_attempts >= 5 {
                            self.lockout_until = Some(Instant::now() + Duration::from_secs(30));
                            self.auth_error =
                                "5 failed attempts — locked for 30 seconds.".to_string();
                        } else {
                            self.auth_error = format!(
                                "Invalid credentials ({}/5 attempts).",
                                self.failed_attempts
                            );
                        }
                        self.refresh_data();
                    }
                    Err(e) => {
                        self.auth_error = format!("Auth error: {}", e);
                    }
                }
            } else if self.auth_password != self.auth_confirm {
                self.auth_error = "Passwords do not match.".to_string();
            } else {
                match self
                    .db
                    .create_admin_account(&self.auth_username, &self.auth_password)
                {
                    Ok(()) => {
                        let user = self.auth_username.trim().to_lowercase();
                        self.admin_user = Some(user);
                        self.last_admin_activity = Instant::now();
                        self.auth_password.clear();
                        self.auth_confirm.clear();
                        self.auth_error.clear();
                        self.show_auth_modal = false;
                        self.refresh_data();
                        if let Some(act) = self.pending_admin_action.take() {
                            self.execute_admin_action(act);
                        }
                        self.show_toast("Admin account created & unlocked!", ACCENT_EMERALD);
                    }
                    Err(e) => {
                        self.auth_error = format!("{}", e);
                    }
                }
            }
        } else if close_modal {
            self.show_auth_modal = false;
            self.pending_admin_action = None;
            self.auth_password.clear();
            self.auth_confirm.clear();
            self.auth_error.clear();
        }
    }

    fn draw_edit_person_modal(&mut self, ctx: &egui::Context) {
        let Some(mut state) = self.edit_person.clone() else {
            return;
        };
        let mut save_clicked = false;
        let mut cancel_clicked = false;
        let mut add_photos_clicked = false;
        let mut live_recap_clicked = false;

        egui::Window::new("Edit Enrolled Person")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .fixed_size(Vec2::new(430.0, 340.0))
            .show(ctx, |ui| {
                egui::Grid::new("edit_person_grid")
                    .num_columns(2)
                    .spacing([12.0, 9.0])
                    .show(ui, |ui| {
                        ui.label("ID / Roll Code:");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.person_code)
                                .desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("Full Name:");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.full_name)
                                .desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("Department / Class:");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.department)
                                .desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("Role:");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.role).desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("Phone:");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.phone).desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("Custom IN (HH:MM):");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.custom_in)
                                .hint_text("Blank = Institute default")
                                .desired_width(240.0),
                        );
                        ui.end_row();

                        ui.label("Custom OUT (HH:MM):");
                        ui.add(
                            egui::TextEdit::singleline(&mut state.custom_out)
                                .hint_text("Blank = Institute default")
                                .desired_width(240.0),
                        );
                        ui.end_row();
                    });

                ui.add_space(10.0);
                ui.separator();
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Add More Photos...").clicked() {
                        add_photos_clicked = true;
                    }
                    if ui.button("Re-Capture 3-Pose Live").clicked() {
                        live_recap_clicked = true;
                    }
                });

                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Save Changes").strong().color(Color32::WHITE),
                            )
                            .fill(ACCENT_EMERALD)
                            .min_size(Vec2::new(130.0, 32.0)),
                        )
                        .clicked()
                    {
                        save_clicked = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel_clicked = true;
                    }
                });
            });

        self.edit_person = Some(state.clone());

        if save_clicked {
            let cin = state.custom_in.trim();
            let cout = state.custom_out.trim();
            if !cin.is_empty() && parse_hhmm_minutes(cin).is_none() {
                self.show_toast("Custom IN time must be HH:MM (e.g. 08:30).", ACCENT_AMBER);
                return;
            }
            if !cout.is_empty() && parse_hhmm_minutes(cout).is_none() {
                self.show_toast("Custom OUT time must be HH:MM (e.g. 16:30).", ACCENT_AMBER);
                return;
            }
            match self.db.update_person_details(
                state.person_id,
                &state.person_code,
                &state.full_name,
                &state.department,
                &state.role,
                &state.phone,
                if cin.is_empty() { None } else { Some(cin) },
                if cout.is_empty() { None } else { Some(cout) },
            ) {
                Ok(()) => {
                    self.touch_admin();
                    self.audit(
                        "PERSON_EDITED",
                        &state.person_code,
                        &format!(
                            "Updated {} ({}, IN={}, OUT={})",
                            state.full_name,
                            state.department,
                            if cin.is_empty() { "default" } else { cin },
                            if cout.is_empty() { "default" } else { cout },
                        ),
                    );
                    self.edit_person = None;
                    self.refresh_data();
                    self.excel_dirty = true;
                    self.show_toast(format!("Updated '{}'!", state.full_name), ACCENT_EMERALD);
                }
                Err(e) => self.show_toast(format!("{}", e), ACCENT_ROSE),
            }
        } else if add_photos_clicked {
            if let Some(files) = rfd::FileDialog::new()
                .add_filter("Images", &["jpg", "jpeg", "png", "bmp", "webp"])
                .pick_files()
            {
                self.enroll_from_photos_for(
                    Some(state.person_id),
                    state.person_code,
                    state.full_name,
                    state.department,
                    state.role,
                    state.phone,
                    state.custom_in,
                    state.custom_out,
                    files,
                );
            }
        } else if live_recap_clicked {
            self.guided = Some(GuidedEnrollState {
                active: true,
                existing_person_id: Some(state.person_id),
                person_code: state.person_code,
                full_name: state.full_name,
                department: state.department,
                role: state.role,
                phone: state.phone,
                custom_in: state.custom_in,
                custom_out: state.custom_out,
                stage: 0,
                captured: Vec::new(),
                last_capture: None,
            });
            self.edit_person = None;
            self.paused = false;
            self.active_tab = ActiveTab::Monitor;
        } else if cancel_clicked {
            self.edit_person = None;
        }
    }

    fn draw_monitor_tab(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("live_feed_panel")
            .resizable(true)
            .default_width(385.0)
            .min_width(320.0)
            .max_width(540.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(12, 12)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Live Attendance Feed")
                            .size(15.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{} today", self.today_events.len()))
                                .size(11.5)
                                .color(TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(8.0);

                // KPI 5-stat strip (with Early In / Late / Early Out!)
                ui.columns(5, |cols| {
                    draw_kpi_card(&mut cols[0], "Early", self.stats.early_in_today, ACCENT_CYAN);
                    draw_kpi_card(&mut cols[1], "Present", self.stats.present_today, ACCENT_EMERALD);
                    draw_kpi_card(&mut cols[2], "Late", self.stats.late_today, ACCENT_AMBER);
                    draw_kpi_card(&mut cols[3], "EarlyOut", self.stats.early_out_today, ACCENT_ORANGE);
                    draw_kpi_card(&mut cols[4], "Unknown", self.stats.unknown_today, ACCENT_ROSE);
                });

                ui.add_space(8.0);

                ui.add(
                    egui::TextEdit::singleline(&mut self.feed_search)
                        .hint_text("Search name, ID, or department...")
                        .desired_width(f32::INFINITY),
                );
                ui.add_space(5.0);

                ui.horizontal_wrapped(|ui| {
                    let filters = [
                        (FeedFilter::All, "All"),
                        (FeedFilter::EarlyIn, "Early In"),
                        (FeedFilter::CheckIn, "On Time"),
                        (FeedFilter::Late, "Late"),
                        (FeedFilter::EarlyOut, "Early Out"),
                        (FeedFilter::CheckOut, "Out"),
                        (FeedFilter::Overtime, "OT"),
                        (FeedFilter::Unknown, "Unknown"),
                    ];
                    for (f, lbl) in filters {
                        let sel = self.feed_filter == f;
                        if ui
                            .selectable_label(sel, RichText::new(lbl).size(11.0))
                            .clicked()
                        {
                            self.feed_filter = f;
                        }
                    }
                });

                ui.add_space(5.0);
                ui.separator();

                let footer_height = 76.0;
                let scroll_h = (ui.available_height() - footer_height).max(120.0);
                let q = self.feed_search.trim().to_lowercase();

                let mut enroll_unknown_trigger = false;
                let filtered: Vec<AttendanceEvent> = self
                    .today_events
                    .iter()
                    .filter(|ev| match self.feed_filter {
                        FeedFilter::All => true,
                        FeedFilter::EarlyIn => ev.status == EventStatus::EarlyIn,
                        FeedFilter::CheckIn => ev.status == EventStatus::CheckIn,
                        FeedFilter::Late => ev.status == EventStatus::Late,
                        FeedFilter::EarlyOut => ev.status == EventStatus::EarlyOut,
                        FeedFilter::CheckOut => ev.status == EventStatus::CheckOut,
                        FeedFilter::Overtime => ev.status == EventStatus::Overtime,
                        FeedFilter::Unknown => ev.status == EventStatus::Unknown,
                    })
                    .filter(|ev| {
                        if q.is_empty() {
                            true
                        } else {
                            ev.full_name.to_lowercase().contains(&q)
                                || ev.person_code.to_lowercase().contains(&q)
                                || ev.department.to_lowercase().contains(&q)
                                || ev.notes.to_lowercase().contains(&q)
                        }
                    })
                    .cloned()
                    .collect();

                ScrollArea::vertical()
                    .id_salt("live_feed_scroll")
                    .max_height(scroll_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if filtered.is_empty() {
                            ui.add_space(36.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("No attendance events yet today")
                                        .size(13.0)
                                        .color(TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new("Stand in front of the camera to check in")
                                        .size(11.5)
                                        .color(TEXT_MUTED.gamma_multiply(0.7)),
                                );
                            });
                        } else {
                            for ev in &filtered {
                                let thumb = ev
                                    .snapshot_path
                                    .as_deref()
                                    .and_then(|p| self.get_thumb_texture(ctx, p));
                                let badge_color = status_color(&ev.status);
                                let badge_text = status_short_badge(&ev.status);

                                egui::Frame::new()
                                    .fill(BG_CARD)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if matches!(
                                            ev.status,
                                            EventStatus::Late
                                                | EventStatus::EarlyOut
                                                | EventStatus::Unknown
                                        ) {
                                            badge_color.gamma_multiply(0.5)
                                        } else {
                                            BORDER_SUBTLE
                                        },
                                    ))
                                    .corner_radius(CornerRadius::same(8))
                                    .inner_margin(egui::Margin::symmetric(8, 7))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            if let Some(tex) = thumb {
                                                ui.add(
                                                    egui::Image::new((tex.id(), Vec2::splat(46.0)))
                                                        .corner_radius(CornerRadius::same(6)),
                                                );
                                            } else {
                                                let (rect, _) = ui.allocate_exact_size(
                                                    Vec2::splat(46.0),
                                                    Sense::hover(),
                                                );
                                                ui.painter().rect_filled(
                                                    rect,
                                                    CornerRadius::same(6),
                                                    BG_CARD_HOVER,
                                                );
                                                ui.painter().text(
                                                    rect.center(),
                                                    Align2::CENTER_CENTER,
                                                    "?",
                                                    FontId::proportional(20.0),
                                                    TEXT_MUTED,
                                                );
                                            }

                                            ui.add_space(4.0);
                                            ui.vertical(|ui| {
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(&ev.full_name)
                                                            .size(13.0)
                                                            .strong()
                                                            .color(TEXT_PRIMARY),
                                                    );
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            egui::Frame::new()
                                                                .fill(badge_color.gamma_multiply(0.18))
                                                                .corner_radius(CornerRadius::same(4))
                                                                .inner_margin(
                                                                    egui::Margin::symmetric(6, 2),
                                                                )
                                                                .show(ui, |ui| {
                                                                    ui.label(
                                                                        RichText::new(badge_text)
                                                                            .size(9.5)
                                                                            .strong()
                                                                            .color(badge_color),
                                                                    );
                                                                });
                                                        },
                                                    );
                                                });

                                                ui.label(
                                                    RichText::new(format!(
                                                        "{} • {} • {}",
                                                        ev.person_code, ev.department, ev.time_str
                                                    ))
                                                    .size(11.0)
                                                    .color(TEXT_MUTED),
                                                );

                                                if !ev.notes.is_empty() {
                                                    ui.label(
                                                        RichText::new(&ev.notes)
                                                            .size(10.5)
                                                            .color(badge_color.gamma_multiply(0.95)),
                                                    );
                                                }

                                                ui.horizontal(|ui| {
                                                    let pct = (ev.confidence * 100.0).clamp(0.0, 99.9);
                                                    let bar = egui::ProgressBar::new(
                                                        ev.confidence.clamp(0.0, 1.0),
                                                    )
                                                    .desired_width(115.0)
                                                    .desired_height(4.0)
                                                    .fill(badge_color);
                                                    ui.add(bar);
                                                    ui.label(
                                                        RichText::new(format!("{:.0}%", pct))
                                                            .size(10.0)
                                                            .color(TEXT_MUTED),
                                                    );
                                                    if ev.status == EventStatus::Unknown {
                                                        ui.with_layout(
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                if ui
                                                                    .small_button("Enroll")
                                                                    .clicked()
                                                                {
                                                                    enroll_unknown_trigger = true;
                                                                }
                                                            },
                                                        );
                                                    }
                                                });
                                            });
                                        });
                                    });
                                ui.add_space(5.0);
                            }
                        }
                    });

                if enroll_unknown_trigger {
                    self.request_admin_action(PendingAdminAction::SwitchTab(ActiveTab::People));
                }

                ui.separator();
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    let dot_color = if self.excel_locked_warning {
                        ACCENT_AMBER
                    } else {
                        ACCENT_EMERALD
                    };
                    ui.label(RichText::new("●").size(10.0).color(dot_color));
                    ui.label(
                        RichText::new(&self.excel_status)
                            .size(11.0)
                            .color(TEXT_MUTED),
                    );
                });

                ui.add_space(4.0);
                // Protected quick action footer
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Export Excel").size(12.0).color(Color32::WHITE),
                            )
                            .fill(ACCENT_EMERALD),
                        )
                        .clicked()
                    {
                        self.request_admin_action(PendingAdminAction::ExportExcel);
                    }
                    if ui.button("Open Excel").clicked() {
                        self.request_admin_action(PendingAdminAction::OpenExcel);
                    }
                    if ui.button("Folder").clicked() {
                        self.request_admin_action(PendingAdminAction::OpenFolder);
                    }
                    if ui
                        .button(if self.paused { "Resume" } else { "Pause" })
                        .clicked()
                    {
                        self.request_admin_action(PendingAdminAction::TogglePause);
                    }
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_APP).inner_margin(egui::Margin::same(14)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&self.settings.institute_name)
                            .size(16.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(format!(
                            "  •  {} enrolled  •  {}",
                            self.stats.total_enrolled,
                            Local::now().format("%a, %d %b %Y  %H:%M:%S")
                        ))
                        .size(12.0)
                        .color(TEXT_MUTED),
                    );
                });
                ui.add_space(8.0);

                let avail = ui.available_size();
                let banner_h = 54.0;
                let cam_area_h = (avail.y - banner_h - 10.0).max(200.0);
                let (viewport_rect, _) =
                    ui.allocate_exact_size(Vec2::new(avail.x, cam_area_h), Sense::hover());

                let painter = ui.painter_at(viewport_rect);
                painter.rect_filled(
                    viewport_rect,
                    CornerRadius::same(12),
                    Color32::from_rgb(7, 10, 17),
                );
                painter.rect_stroke(
                    viewport_rect,
                    CornerRadius::same(12),
                    Stroke::new(1.5_f32, BORDER_SUBTLE),
                    egui::StrokeKind::Inside,
                );

                if let Some(ref err) = self.vision_direct_error {
                    painter.text(
                        viewport_rect.center(),
                        Align2::CENTER_CENTER,
                        format!(
                            "AI Engine Error:\n{}\n\nEnsure onnxruntime.dll and models/ exist.",
                            err
                        ),
                        FontId::proportional(14.0),
                        ACCENT_ROSE,
                    );
                } else if let Some(ref tex) = self.camera_tex {
                    let img_size = tex.size_vec2();
                    let scale = (viewport_rect.width() / img_size.x)
                        .min(viewport_rect.height() / img_size.y);
                    let draw_size = img_size * scale;
                    let draw_rect = Rect::from_center_size(viewport_rect.center(), draw_size);

                    painter.image(
                        tex.id(),
                        draw_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );

                    for badge in &self.display_badges {
                        let [bx, by, bw, bh] = badge.bbox;
                        let p1 = Pos2::new(
                            draw_rect.min.x + bx * scale,
                            draw_rect.min.y + by * scale,
                        );
                        let p2 = Pos2::new(
                            draw_rect.min.x + (bx + bw) * scale,
                            draw_rect.min.y + (by + bh) * scale,
                        );
                        let brect = Rect::from_min_max(p1, p2);

                        painter.rect_stroke(
                            brect,
                            CornerRadius::same(6),
                            Stroke::new(2.2_f32, badge.color),
                            egui::StrokeKind::Outside,
                        );
                        draw_corner_brackets(&painter, brect, badge.color, 16.0);

                        if self.settings.show_landmarks {
                            for &(lx, ly) in &badge.landmarks {
                                let pt = Pos2::new(
                                    draw_rect.min.x + lx * scale,
                                    draw_rect.min.y + ly * scale,
                                );
                                painter.circle_filled(pt, 2.5, badge.color.gamma_multiply(0.9));
                            }
                        }

                        let tag_pos = Pos2::new(p1.x, (p1.y - 44.0).max(draw_rect.min.y + 4.0));
                        let tag_w = (badge.label.len().max(badge.sublabel.len()) as f32 * 7.2
                            + 24.0)
                            .max(150.0);
                        let tag_rect = Rect::from_min_size(tag_pos, Vec2::new(tag_w, 38.0));
                        painter.rect_filled(
                            tag_rect,
                            CornerRadius::same(6),
                            Color32::from_rgba_unmultiplied(11, 15, 25, 228),
                        );
                        painter.rect_stroke(
                            tag_rect,
                            CornerRadius::same(6),
                            Stroke::new(1.2_f32, badge.color),
                            egui::StrokeKind::Inside,
                        );
                        painter.text(
                            Pos2::new(tag_rect.min.x + 8.0, tag_rect.min.y + 11.0),
                            Align2::LEFT_CENTER,
                            &badge.label,
                            FontId::proportional(13.0),
                            badge.color,
                        );
                        painter.text(
                            Pos2::new(tag_rect.min.x + 8.0, tag_rect.min.y + 27.0),
                            Align2::LEFT_CENTER,
                            &badge.sublabel,
                            FontId::proportional(10.5),
                            TEXT_PRIMARY,
                        );
                    }

                    if let Some(ref g) = self.guided {
                        if let Some(pose) = g.current_pose() {
                            let hud = Rect::from_center_size(
                                Pos2::new(viewport_rect.center().x, draw_rect.min.y + 38.0),
                                Vec2::new(430.0_f32.min(draw_rect.width() - 20.0), 48.0),
                            );
                            painter.rect_filled(
                                hud,
                                CornerRadius::same(10),
                                Color32::from_rgba_unmultiplied(30, 41, 59, 235),
                            );
                            painter.rect_stroke(
                                hud,
                                CornerRadius::same(10),
                                Stroke::new(1.5_f32, ACCENT_INDIGO),
                                egui::StrokeKind::Inside,
                            );
                            painter.text(
                                hud.center(),
                                Align2::CENTER_CENTER,
                                format!("ENROLLING {}: {}", g.full_name, pose.prompt()),
                                FontId::proportional(14.0),
                                Color32::WHITE,
                            );
                        }
                    }

                    let hud_text = format!(
                        "Faces: {}  •  {}  •  Shift {}–{}",
                        self.display_badges.len(),
                        self.settings.mode.label(),
                        self.settings.in_time_formatted(),
                        self.settings.out_time_formatted()
                    );
                    let hud_rect = Rect::from_min_size(
                        Pos2::new(draw_rect.min.x + 10.0, draw_rect.max.y - 30.0),
                        Vec2::new(360.0, 22.0),
                    );
                    painter.rect_filled(
                        hud_rect,
                        CornerRadius::same(6),
                        Color32::from_rgba_unmultiplied(11, 15, 25, 200),
                    );
                    painter.text(
                        Pos2::new(hud_rect.min.x + 8.0, hud_rect.center().y),
                        Align2::LEFT_CENTER,
                        hud_text,
                        FontId::proportional(11.0),
                        TEXT_MUTED,
                    );
                } else {
                    let cam_msg = self
                        .camera
                        .as_ref()
                        .map(|c| c.status.lock().unwrap().clone())
                        .unwrap_or_else(|| "No camera active".to_string());
                    painter.text(
                        viewport_rect.center(),
                        Align2::CENTER_CENTER,
                        format!("Camera Initializing...\n{}", cam_msg),
                        FontId::proportional(15.0),
                        TEXT_MUTED,
                    );
                }

                ui.add_space(10.0);

                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if let Some((ref name, ref code, ref status, ref note, score, at)) =
                                self.last_verified_banner
                            {
                                if at.elapsed() < Duration::from_secs(9) {
                                    let c = status_color(status);
                                    ui.label(
                                        RichText::new(format!("✓ {} ({})", name, code))
                                            .size(14.0)
                                            .strong()
                                            .color(c),
                                    );
                                    ui.label(
                                        RichText::new(format!(
                                            "{} • {} • {:.0}%",
                                            status_short_badge(status),
                                            note,
                                            score * 100.0
                                        ))
                                        .size(12.0)
                                        .color(TEXT_PRIMARY),
                                    );
                                } else {
                                    ui.label(
                                        RichText::new(
                                            "Ready — stand facing the camera for automatic attendance.",
                                        )
                                        .size(12.5)
                                        .color(TEXT_MUTED),
                                    );
                                }
                            } else {
                                ui.label(
                                    RichText::new(
                                        "Ready — stand facing the camera for automatic attendance.",
                                    )
                                    .size(12.5)
                                    .color(TEXT_MUTED),
                                );
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if self.guided.is_some() {
                                    if ui
                                        .add(
                                            egui::Button::new("Cancel Enrollment")
                                                .fill(ACCENT_ROSE),
                                        )
                                        .clicked()
                                    {
                                        self.guided = None;
                                    }
                                } else {
                                    ui.label(
                                        RichText::new(format!(
                                            "Excel: {}",
                                            self.settings.excel_path
                                        ))
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                    );
                                }
                            });
                        });
                    });
            });
    }

    fn draw_people_tab(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_APP).inner_margin(egui::Margin::same(18)))
            .show(ctx, |ui| {
                ui.columns(2, |cols| {
                    // Left: Enrollment Form
                    egui::Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::same(16))
                        .show(&mut cols[0], |ui| {
                            ui.label(
                                RichText::new("Enroll New Person")
                                    .size(17.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            ui.label(
                                RichText::new(
                                    "Works with 1 clear photo; 3 poses recommended for best accuracy. Leave custom IN/OUT blank to use the institute schedule.",
                                )
                                .size(11.5)
                                .color(TEXT_MUTED),
                            );
                            ui.add_space(12.0);

                            egui::Grid::new("enroll_grid")
                                .num_columns(2)
                                .spacing([12.0, 9.0])
                                .show(ui, |ui| {
                                    ui.label("ID / Roll Code:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_code)
                                            .hint_text("e.g. STU-101")
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();

                                    ui.label("Full Name:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_name)
                                            .hint_text("e.g. Ali Hassan")
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();

                                    ui.label("Department / Class:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_dept)
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();

                                    ui.label("Role:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_role)
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();

                                    ui.label("Phone (optional):");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_phone)
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();

                                    ui.label("Custom IN (HH:MM):");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_custom_in)
                                            .hint_text(format!(
                                                "Optional (default {})",
                                                self.settings.in_time_formatted()
                                            ))
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();

                                    ui.label("Custom OUT (HH:MM):");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.enroll_custom_out)
                                            .hint_text(format!(
                                                "Optional (default {})",
                                                self.settings.out_time_formatted()
                                            ))
                                            .desired_width(240.0),
                                    );
                                    ui.end_row();
                                });

                            ui.add_space(16.0);

                            ui.horizontal(|ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Guided 3-Pose Live Enroll")
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT_INDIGO)
                                        .min_size(Vec2::new(190.0, 34.0)),
                                    )
                                    .clicked()
                                {
                                    self.touch_admin();
                                    let cin = self.enroll_custom_in.trim().to_string();
                                    let cout = self.enroll_custom_out.trim().to_string();
                                    if self.enroll_code.trim().is_empty()
                                        || self.enroll_name.trim().is_empty()
                                    {
                                        self.show_toast(
                                            "Enter ID / Code and Full Name first.",
                                            ACCENT_AMBER,
                                        );
                                    } else if !cin.is_empty() && parse_hhmm_minutes(&cin).is_none() {
                                        self.show_toast(
                                            "Custom IN must be HH:MM (e.g. 08:30).",
                                            ACCENT_AMBER,
                                        );
                                    } else if !cout.is_empty()
                                        && parse_hhmm_minutes(&cout).is_none()
                                    {
                                        self.show_toast(
                                            "Custom OUT must be HH:MM (e.g. 16:30).",
                                            ACCENT_AMBER,
                                        );
                                    } else {
                                        self.guided = Some(GuidedEnrollState {
                                            active: true,
                                            existing_person_id: None,
                                            person_code: self.enroll_code.trim().to_string(),
                                            full_name: self.enroll_name.trim().to_string(),
                                            department: self.enroll_dept.trim().to_string(),
                                            role: self.enroll_role.trim().to_string(),
                                            phone: self.enroll_phone.trim().to_string(),
                                            custom_in: cin,
                                            custom_out: cout,
                                            stage: 0,
                                            captured: Vec::new(),
                                            last_capture: None,
                                        });
                                        self.paused = false;
                                        self.active_tab = ActiveTab::Monitor;
                                    }
                                }

                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Import 1-5 Photos...")
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT_EMERALD)
                                        .min_size(Vec2::new(150.0, 34.0)),
                                    )
                                    .clicked()
                                {
                                    self.touch_admin();
                                    if let Some(files) = rfd::FileDialog::new()
                                        .add_filter("Images", &["jpg", "jpeg", "png", "bmp", "webp"])
                                        .pick_files()
                                    {
                                        let code = self.enroll_code.clone();
                                        let name = self.enroll_name.clone();
                                        let dept = self.enroll_dept.clone();
                                        let role = self.enroll_role.clone();
                                        let phone = self.enroll_phone.clone();
                                        let cin = self.enroll_custom_in.clone();
                                        let cout = self.enroll_custom_out.clone();
                                        self.enroll_from_photos_for(
                                            None, code, name, dept, role, phone, cin, cout, files,
                                        );
                                    }
                                }
                            });
                        });

                    // Right: Enrolled Directory with Edit + Delete
                    egui::Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::same(16))
                        .show(&mut cols[1], |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("Enrolled People ({})", self.people.len()))
                                        .size(17.0)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "Model: {}",
                                            self.settings.recognizer.db_key()
                                        ))
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                    );
                                });
                            });
                            ui.add_space(8.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut self.people_search)
                                    .hint_text("Search enrolled directory...")
                                    .desired_width(f32::INFINITY),
                            );
                            ui.add_space(8.0);

                            let q = self.people_search.trim().to_lowercase();
                            let people_clone = self.people.clone();
                            let mut to_delete: Option<(i64, String, String)> = None;
                            let mut to_edit: Option<Person> = None;

                            ScrollArea::vertical()
                                .id_salt("people_list_scroll")
                                .max_height(ui.available_height())
                                .show(ui, |ui| {
                                    for p in &people_clone {
                                        if !q.is_empty()
                                            && !p.full_name.to_lowercase().contains(&q)
                                            && !p.person_code.to_lowercase().contains(&q)
                                            && !p.department.to_lowercase().contains(&q)
                                        {
                                            continue;
                                        }
                                        let thumb = p
                                            .thumbnail_path
                                            .as_deref()
                                            .and_then(|tp| self.get_thumb_texture(ctx, tp));

                                        let shift_txt = format!(
                                            "{}–{}",
                                            p.custom_in_time
                                                .as_deref()
                                                .unwrap_or(&self.settings.in_time_formatted()),
                                            p.custom_out_time
                                                .as_deref()
                                                .unwrap_or(&self.settings.out_time_formatted()),
                                        );

                                        egui::Frame::new()
                                            .fill(BG_CARD)
                                            .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                            .corner_radius(CornerRadius::same(8))
                                            .inner_margin(egui::Margin::same(8))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    if let Some(tex) = thumb {
                                                        ui.add(
                                                            egui::Image::new((
                                                                tex.id(),
                                                                Vec2::splat(44.0),
                                                            ))
                                                            .corner_radius(CornerRadius::same(6)),
                                                        );
                                                    }
                                                    ui.vertical(|ui| {
                                                        ui.label(
                                                            RichText::new(&p.full_name)
                                                                .strong()
                                                                .color(TEXT_PRIMARY),
                                                        );
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "{} • {} • {} ({} samples)",
                                                                p.person_code,
                                                                p.department,
                                                                p.role,
                                                                p.sample_count
                                                            ))
                                                            .size(11.0)
                                                            .color(TEXT_MUTED),
                                                        );
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "Shift: {}{}",
                                                                shift_txt,
                                                                if p.custom_in_time.is_some()
                                                                    || p.custom_out_time.is_some()
                                                                {
                                                                    " (custom)"
                                                                } else {
                                                                    " (default)"
                                                                }
                                                            ))
                                                            .size(10.5)
                                                            .color(ACCENT_CYAN),
                                                        );
                                                    });
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            if ui
                                                                .add(
                                                                    egui::Button::new(
                                                                        RichText::new("Delete")
                                                                            .size(11.0)
                                                                            .color(ACCENT_ROSE),
                                                                    )
                                                                    .fill(
                                                                        ACCENT_ROSE
                                                                            .gamma_multiply(0.12),
                                                                    ),
                                                                )
                                                                .clicked()
                                                            {
                                                                to_delete = Some((
                                                                    p.id,
                                                                    p.person_code.clone(),
                                                                    p.full_name.clone(),
                                                                ));
                                                            }
                                                            if ui
                                                                .add(
                                                                    egui::Button::new(
                                                                        RichText::new("Edit")
                                                                            .size(11.0)
                                                                            .color(ACCENT_BLUE),
                                                                    )
                                                                    .fill(
                                                                        ACCENT_BLUE
                                                                            .gamma_multiply(0.14),
                                                                    ),
                                                                )
                                                                .clicked()
                                                            {
                                                                to_edit = Some(p.clone());
                                                            }
                                                        },
                                                    );
                                                });
                                            });
                                        ui.add_space(5.0);
                                    }
                                });

                            if let Some(p) = to_edit {
                                self.touch_admin();
                                self.edit_person = Some(EditPersonState {
                                    person_id: p.id,
                                    person_code: p.person_code,
                                    full_name: p.full_name,
                                    department: p.department,
                                    role: p.role,
                                    phone: p.phone,
                                    custom_in: p.custom_in_time.unwrap_or_default(),
                                    custom_out: p.custom_out_time.unwrap_or_default(),
                                });
                            }

                            if let Some((pid, code, name)) = to_delete {
                                self.touch_admin();
                                let _ = self.db.delete_person(pid);
                                self.audit("PERSON_DELETED", &code, &format!("Removed {}", name));
                                self.refresh_data();
                                self.excel_dirty = true;
                                self.show_toast(format!("Removed '{}'.", name), ACCENT_AMBER);
                            }
                        });
                });
            });
    }

    fn draw_timing_and_audit_tab(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_APP).inner_margin(egui::Margin::same(18)))
            .show(ctx, |ui| {
                // Top: IN / OUT Timing Schedule Card
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(16))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("Institute IN / OUT Timing Schedule")
                                .size(17.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(
                                "Sets the global entry and exit rules used to tag every scan as Early In, On Time, Late, Early Out, On Time Out, or Overtime. Individual people can override this inside People & Enroll → Edit.",
                            )
                            .size(11.5)
                            .color(TEXT_MUTED),
                        );
                        ui.add_space(12.0);

                        ui.columns(2, |cols| {
                            // Entry Rules
                            egui::Frame::new()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(1.0_f32, ACCENT_EMERALD.gamma_multiply(0.4)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::same(12))
                                .show(&mut cols[0], |ui| {
                                    ui.label(
                                        RichText::new("ENTRY (IN) TIMING")
                                            .size(12.5)
                                            .strong()
                                            .color(ACCENT_EMERALD),
                                    );
                                    ui.add_space(6.0);
                                    egui::Grid::new("in_grid")
                                        .num_columns(2)
                                        .spacing([14.0, 8.0])
                                        .show(ui, |ui| {
                                            ui.label("Expected IN Time:");
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::DragValue::new(
                                                        &mut self.settings.in_time_hour,
                                                    )
                                                    .range(0..=23)
                                                    .suffix(" h"),
                                                );
                                                ui.label(":");
                                                ui.add(
                                                    egui::DragValue::new(
                                                        &mut self.settings.in_time_minute,
                                                    )
                                                    .range(0..=59)
                                                    .suffix(" m"),
                                                );
                                            });
                                            ui.end_row();

                                            ui.label("Early-IN Window (before):");
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.settings.early_in_window_minutes,
                                                )
                                                .range(0..=180)
                                                .suffix(" min"),
                                            );
                                            ui.end_row();

                                            ui.label("Late Grace Period (after):");
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.settings.late_grace_minutes,
                                                )
                                                .range(0..=180)
                                                .suffix(" min"),
                                            );
                                            ui.end_row();
                                        });

                                    let in_m = (self.settings.in_time_hour * 60
                                        + self.settings.in_time_minute)
                                        as i32;
                                    let early_cut =
                                        in_m - self.settings.early_in_window_minutes as i32;
                                    let late_cut = in_m + self.settings.late_grace_minutes as i32;
                                    ui.add_space(8.0);
                                    ui.horizontal_wrapped(|ui| {
                                        draw_pill(
                                            ui,
                                            &format!("Before {} → EARLY IN", fmt_mins_hhmm(early_cut)),
                                            ACCENT_CYAN,
                                        );
                                        draw_pill(
                                            ui,
                                            &format!(
                                                "{}–{} → ON TIME",
                                                fmt_mins_hhmm(early_cut),
                                                fmt_mins_hhmm(late_cut)
                                            ),
                                            ACCENT_EMERALD,
                                        );
                                        draw_pill(
                                            ui,
                                            &format!("After {} → LATE", fmt_mins_hhmm(late_cut)),
                                            ACCENT_AMBER,
                                        );
                                    });
                                });

                            // Exit Rules
                            egui::Frame::new()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(1.0_f32, ACCENT_BLUE.gamma_multiply(0.4)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::same(12))
                                .show(&mut cols[1], |ui| {
                                    ui.label(
                                        RichText::new("EXIT (OUT) TIMING")
                                            .size(12.5)
                                            .strong()
                                            .color(ACCENT_BLUE),
                                    );
                                    ui.add_space(6.0);
                                    egui::Grid::new("out_grid")
                                        .num_columns(2)
                                        .spacing([14.0, 8.0])
                                        .show(ui, |ui| {
                                            ui.label("Expected OUT Time:");
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::DragValue::new(
                                                        &mut self.settings.out_time_hour,
                                                    )
                                                    .range(0..=23)
                                                    .suffix(" h"),
                                                );
                                                ui.label(":");
                                                ui.add(
                                                    egui::DragValue::new(
                                                        &mut self.settings.out_time_minute,
                                                    )
                                                    .range(0..=59)
                                                    .suffix(" m"),
                                                );
                                            });
                                            ui.end_row();

                                            ui.label("Early-OUT Grace (before):");
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.settings.early_out_grace_minutes,
                                                )
                                                .range(0..=180)
                                                .suffix(" min"),
                                            );
                                            ui.end_row();

                                            ui.label("Overtime Threshold (after):");
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.settings.overtime_after_minutes,
                                                )
                                                .range(0..=240)
                                                .suffix(" min"),
                                            );
                                            ui.end_row();

                                            ui.label("Min Stay Before OUT:");
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.settings.min_stay_before_out_minutes,
                                                )
                                                .range(0..=600)
                                                .suffix(" min"),
                                            );
                                            ui.end_row();
                                        });

                                    let out_m = (self.settings.out_time_hour * 60
                                        + self.settings.out_time_minute)
                                        as i32;
                                    let early_out_cut =
                                        out_m - self.settings.early_out_grace_minutes as i32;
                                    let ot_cut = out_m + self.settings.overtime_after_minutes as i32;
                                    ui.add_space(6.0);
                                    ui.horizontal_wrapped(|ui| {
                                        draw_pill(
                                            ui,
                                            &format!(
                                                "Before {} → EARLY OUT",
                                                fmt_mins_hhmm(early_out_cut)
                                            ),
                                            ACCENT_ORANGE,
                                        );
                                        draw_pill(
                                            ui,
                                            &format!(
                                                "{}–{} → OUT",
                                                fmt_mins_hhmm(early_out_cut),
                                                fmt_mins_hhmm(ot_cut)
                                            ),
                                            ACCENT_BLUE,
                                        );
                                        draw_pill(
                                            ui,
                                            &format!("After {} → OVERTIME", fmt_mins_hhmm(ot_cut)),
                                            ACCENT_VIOLET,
                                        );
                                    });
                                });
                        });

                        ui.add_space(12.0);
                        ui.horizontal(|ui| {
                            ui.label("Attendance Mode:");
                            ui.radio_value(
                                &mut self.settings.mode,
                                AttendanceMode::CheckInAndOut,
                                AttendanceMode::CheckInAndOut.label(),
                            );
                            ui.radio_value(
                                &mut self.settings.mode,
                                AttendanceMode::SingleCheckIn,
                                AttendanceMode::SingleCheckIn.label(),
                            );

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Save Timing Schedule")
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT_EMERALD)
                                        .min_size(Vec2::new(170.0, 32.0)),
                                    )
                                    .clicked()
                                {
                                    self.touch_admin();
                                    let _ = self.settings.save(&self.settings_path);
                                    self.audit(
                                        "SCHEDULE_UPDATED",
                                        "Global Shift",
                                        &format!(
                                            "IN={} (early -{}m, late +{}m) | OUT={} (early -{}m, OT +{}m) | min stay {}m",
                                            self.settings.in_time_formatted(),
                                            self.settings.early_in_window_minutes,
                                            self.settings.late_grace_minutes,
                                            self.settings.out_time_formatted(),
                                            self.settings.early_out_grace_minutes,
                                            self.settings.overtime_after_minutes,
                                            self.settings.min_stay_before_out_minutes,
                                        ),
                                    );
                                    self.refresh_data();
                                    self.excel_dirty = true;
                                    self.show_toast("Timing schedule saved!", ACCENT_EMERALD);
                                }
                            });
                        });
                    });

                ui.add_space(12.0);

                // Bottom: Offline Admin Audit Log
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(14))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Admin Audit Log ({} entries)",
                                    self.audit_entries.len()
                                ))
                                .size(15.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.audit_search)
                                    .hint_text("Filter by admin, action, target...")
                                    .desired_width(250.0),
                            );
                        });
                        ui.add_space(6.0);
                        let q = self.audit_search.trim().to_lowercase();
                        ScrollArea::vertical()
                            .id_salt("audit_scroll")
                            .max_height(ui.available_height())
                            .show(ui, |ui| {
                                egui::Grid::new("audit_grid")
                                    .striped(true)
                                    .min_col_width(80.0)
                                    .spacing([14.0, 5.0])
                                    .show(ui, |ui| {
                                        for h in [
                                            "Timestamp",
                                            "Admin",
                                            "Action",
                                            "Target",
                                            "Details",
                                        ] {
                                            ui.label(
                                                RichText::new(h)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            );
                                        }
                                        ui.end_row();

                                        for a in self.audit_entries.iter().filter(|e| {
                                            q.is_empty()
                                                || e.actor.to_lowercase().contains(&q)
                                                || e.action.to_lowercase().contains(&q)
                                                || e.target.to_lowercase().contains(&q)
                                                || e.details.to_lowercase().contains(&q)
                                        }) {
                                            let ac = if a.action.contains("FAIL")
                                                || a.action.contains("DELETE")
                                            {
                                                ACCENT_ROSE
                                            } else if a.action.contains("SCHEDULE")
                                                || a.action.contains("PASSWORD")
                                            {
                                                ACCENT_AMBER
                                            } else {
                                                ACCENT_CYAN
                                            };
                                            ui.label(RichText::new(&a.timestamp).size(11.5));
                                            ui.label(RichText::new(&a.actor).size(11.5).strong());
                                            ui.label(
                                                RichText::new(&a.action)
                                                    .size(11.0)
                                                    .strong()
                                                    .color(ac),
                                            );
                                            ui.label(RichText::new(&a.target).size(11.5));
                                            ui.label(
                                                RichText::new(&a.details)
                                                    .size(11.0)
                                                    .color(TEXT_MUTED),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            });
                    });
            });
    }

    fn draw_history_tab(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_APP).inner_margin(egui::Margin::same(18)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Attendance History & Analytics")
                            .size(18.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Export Styled Excel (.xlsx)")
                                        .color(Color32::WHITE),
                                )
                                .fill(ACCENT_EMERALD),
                            )
                            .clicked()
                        {
                            self.touch_admin();
                            self.audit("MANUAL_EXCEL_EXPORT", &self.settings.excel_path.clone(), "Exported from History");
                            self.sync_excel_now(true);
                        }
                        if ui.button("Export As...").clicked() {
                            self.touch_admin();
                            if let Some(dest) = rfd::FileDialog::new()
                                .add_filter("Excel Workbook", &["xlsx"])
                                .set_file_name("attendance_report.xlsx")
                                .save_file()
                            {
                                let def_in = self.settings.in_time_formatted();
                                let def_out = self.settings.out_time_formatted();
                                match export_workbook(
                                    &self.db,
                                    &dest,
                                    &self.settings.institute_name,
                                    &def_in,
                                    &def_out,
                                ) {
                                    Ok(_) => {
                                        self.audit("MANUAL_EXCEL_EXPORT", &dest.to_string_lossy(), "Custom Export As");
                                        self.show_toast("Custom Excel exported!", ACCENT_EMERALD);
                                    }
                                    Err(e) => self.show_toast(format!("{}", e), ACCENT_ROSE),
                                }
                            }
                        }
                    });
                });
                ui.add_space(10.0);

                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("Per-Person Summary")
                                .size(14.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.add_space(6.0);
                        ScrollArea::vertical()
                            .id_salt("summary_scroll")
                            .max_height(190.0)
                            .show(ui, |ui| {
                                egui::Grid::new("summary_grid")
                                    .striped(true)
                                    .min_col_width(82.0)
                                    .spacing([12.0, 6.0])
                                    .show(ui, |ui| {
                                        for h in [
                                            "ID",
                                            "Name",
                                            "Department",
                                            "Shift",
                                            "Days",
                                            "Early IN",
                                            "Late",
                                            "Early OUT",
                                            "Hours",
                                            "Last Seen",
                                        ] {
                                            ui.label(
                                                RichText::new(h)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            );
                                        }
                                        ui.end_row();

                                        for s in &self.summaries {
                                            ui.label(&s.person_code);
                                            ui.label(RichText::new(&s.full_name).strong());
                                            ui.label(&s.department);
                                            ui.label(RichText::new(&s.shift_label).size(11.0).color(ACCENT_CYAN));
                                            ui.label(
                                                RichText::new(format!("{}", s.days_present))
                                                    .color(ACCENT_EMERALD),
                                            );
                                            ui.label(
                                                RichText::new(format!("{}", s.early_in_days))
                                                    .color(if s.early_in_days > 0 { ACCENT_CYAN } else { TEXT_MUTED }),
                                            );
                                            ui.label(
                                                RichText::new(format!("{}", s.late_days))
                                                    .color(if s.late_days > 0 { ACCENT_AMBER } else { TEXT_MUTED }),
                                            );
                                            ui.label(
                                                RichText::new(format!("{}", s.early_out_days))
                                                    .color(if s.early_out_days > 0 { ACCENT_ORANGE } else { TEXT_MUTED }),
                                            );
                                            ui.label(format!("{:.2} h", s.total_hours));
                                            ui.label(RichText::new(&s.last_seen).size(11.0));
                                            ui.end_row();
                                        }
                                    });
                            });
                    });

                ui.add_space(12.0);

                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Recent Event Log ({} entries)",
                                    self.all_events.len()
                                ))
                                .size(14.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                            );
                            ui.add(
                                egui::TextEdit::singleline(&mut self.history_search)
                                    .hint_text("Filter by date, name, ID, status...")
                                    .desired_width(260.0),
                            );
                        });
                        ui.add_space(6.0);
                        let q = self.history_search.trim().to_lowercase();
                        ScrollArea::vertical()
                            .id_salt("history_scroll")
                            .max_height(ui.available_height())
                            .show(ui, |ui| {
                                egui::Grid::new("history_grid")
                                    .striped(true)
                                    .min_col_width(80.0)
                                    .spacing([12.0, 5.0])
                                    .show(ui, |ui| {
                                        for h in [
                                            "Timestamp",
                                            "ID",
                                            "Name",
                                            "Department",
                                            "Status",
                                            "Match %",
                                            "Timing / Notes",
                                        ] {
                                            ui.label(
                                                RichText::new(h)
                                                    .strong()
                                                    .size(11.5)
                                                    .color(TEXT_MUTED),
                                            );
                                        }
                                        ui.end_row();

                                        for ev in self.all_events.iter().filter(|e| {
                                            q.is_empty()
                                                || e.full_name.to_lowercase().contains(&q)
                                                || e.person_code.to_lowercase().contains(&q)
                                                || e.date_str.contains(&q)
                                                || e.status.as_str().to_lowercase().contains(&q)
                                                || e.notes.to_lowercase().contains(&q)
                                        }) {
                                            let c = status_color(&ev.status);
                                            ui.label(RichText::new(&ev.timestamp).size(11.5));
                                            ui.label(&ev.person_code);
                                            ui.label(&ev.full_name);
                                            ui.label(&ev.department);
                                            ui.label(
                                                RichText::new(ev.status.as_str())
                                                    .strong()
                                                    .color(c),
                                            );
                                            ui.label(format!("{:.1}%", ev.confidence * 100.0));
                                            ui.label(
                                                RichText::new(&ev.notes)
                                                    .size(11.0)
                                                    .color(TEXT_MUTED),
                                            );
                                            ui.end_row();
                                        }
                                    });
                            });
                    });
            });
    }

    fn draw_settings_tab(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BG_APP).inner_margin(egui::Margin::same(18)))
            .show(ctx, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    ui.label(
                        RichText::new("Settings, Model Engine & Security")
                            .size(18.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    ui.add_space(12.0);

                    let mut model_changed = false;
                    let mut cam_changed = false;

                    egui::Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::same(16))
                        .show(ui, |ui| {
                            egui::Grid::new("settings_grid")
                                .num_columns(2)
                                .spacing([20.0, 12.0])
                                .show(ui, |ui| {
                                    ui.label("Institute Name:");
                                    ui.add(
                                        egui::TextEdit::singleline(
                                            &mut self.settings.institute_name,
                                        )
                                        .desired_width(280.0),
                                    );
                                    ui.end_row();

                                    ui.label("Recognition Model:");
                                    ui.vertical(|ui| {
                                        for m in [
                                            RecognizerModel::EdgeFaceS,
                                            RecognizerModel::SFace,
                                        ] {
                                            if ui
                                                .radio_value(
                                                    &mut self.settings.recognizer,
                                                    m,
                                                    format!(
                                                        "{}  [{}]",
                                                        m.display_name(),
                                                        m.license_label()
                                                    ),
                                                )
                                                .clicked()
                                            {
                                                self.settings.match_threshold =
                                                    m.default_threshold();
                                                model_changed = true;
                                            }
                                        }
                                    });
                                    ui.end_row();

                                    ui.label("Match Strictness (Cosine):");
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.settings.match_threshold,
                                            0.25..=0.75,
                                        )
                                        .text("Higher = stricter"),
                                    );
                                    ui.end_row();

                                    ui.label("Detector Confidence:");
                                    ui.add(egui::Slider::new(
                                        &mut self.settings.detector_score_threshold,
                                        0.35..=0.95,
                                    ));
                                    ui.end_row();

                                    ui.label("Confirm Frames (Anti-FP):");
                                    ui.add(egui::Slider::new(
                                        &mut self.settings.confirm_frames,
                                        1..=6,
                                    ));
                                    ui.end_row();

                                    ui.label("Duplicate Cooldown (sec):");
                                    ui.add(egui::Slider::new(
                                        &mut self.settings.cooldown_seconds,
                                        15..=900,
                                    ));
                                    ui.end_row();

                                    ui.label("Admin Auto-Lock (idle min):");
                                    ui.add(
                                        egui::DragValue::new(
                                            &mut self.settings.admin_auto_lock_minutes,
                                        )
                                        .range(0..=120)
                                        .suffix(" min (0 = off)"),
                                    );
                                    ui.end_row();

                                    ui.label("Camera Device:");
                                    ui.horizontal(|ui| {
                                        if self.cameras.is_empty() {
                                            ui.add(
                                                egui::DragValue::new(
                                                    &mut self.settings.camera_index,
                                                )
                                                .range(0..=5),
                                            );
                                        } else {
                                            for cam in &self.cameras {
                                                if ui
                                                    .radio_value(
                                                        &mut self.settings.camera_index,
                                                        cam.index,
                                                        format!("#{}: {}", cam.index, cam.name),
                                                    )
                                                    .clicked()
                                                {
                                                    cam_changed = true;
                                                }
                                            }
                                        }
                                        if ui.small_button("Rescan").clicked() {
                                            self.cameras = list_cameras();
                                        }
                                    });
                                    ui.end_row();

                                    ui.label("Excel Output Path:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.settings.excel_path)
                                            .desired_width(320.0),
                                    );
                                    ui.end_row();

                                    ui.label("Options:");
                                    ui.vertical(|ui| {
                                        if ui
                                            .checkbox(
                                                &mut self.settings.mirror_camera,
                                                "Mirror camera preview",
                                            )
                                            .changed()
                                        {
                                            self.mirror_flag.store(
                                                self.settings.mirror_camera,
                                                Ordering::Relaxed,
                                            );
                                        }
                                        ui.checkbox(
                                            &mut self.settings.show_landmarks,
                                            "Draw 5-point facial landmarks",
                                        );
                                        ui.checkbox(
                                            &mut self.settings.sound_enabled,
                                            "Play audio chime on scan",
                                        );
                                        ui.checkbox(
                                            &mut self.settings.save_unknown_snapshots,
                                            "Save unknown visitor snapshots",
                                        );
                                        ui.checkbox(
                                            &mut self.settings.anti_spoof_check,
                                            "Passive texture anti-spoof warning (heuristic, non-IR)",
                                        );
                                        ui.checkbox(
                                            &mut self.settings.auto_sync_excel,
                                            "Auto-sync Excel workbook after new scans",
                                        );
                                    });
                                    ui.end_row();
                                });

                            ui.add_space(14.0);
                            ui.horizontal(|ui| {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Save Settings")
                                                .strong()
                                                .color(Color32::WHITE),
                                        )
                                        .fill(ACCENT_INDIGO),
                                    )
                                    .clicked()
                                {
                                    self.touch_admin();
                                    let _ = self.settings.save(&self.settings_path);
                                    self.audit(
                                        "SETTINGS_UPDATED",
                                        "System",
                                        &format!(
                                            "model={} thr={:.2} cooldown={}s autolock={}m",
                                            self.settings.recognizer.db_key(),
                                            self.settings.match_threshold,
                                            self.settings.cooldown_seconds,
                                            self.settings.admin_auto_lock_minutes
                                        ),
                                    );
                                    self.refresh_data();
                                    self.show_toast("Settings saved!", ACCENT_EMERALD);
                                }
                                ui.label(
                                    RichText::new(&self.model_status)
                                        .size(11.5)
                                        .color(TEXT_MUTED),
                                );
                            });
                        });

                    ui.add_space(14.0);

                    // Change Admin Password Card
                    egui::Frame::new()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, ACCENT_AMBER.gamma_multiply(0.35)))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::same(16))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("Change Admin Password (Offline)")
                                    .size(15.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            ui.add_space(8.0);
                            egui::Grid::new("pw_grid")
                                .num_columns(2)
                                .spacing([14.0, 8.0])
                                .show(ui, |ui| {
                                    ui.label("Current Password:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.pw_current)
                                            .password(true)
                                            .desired_width(220.0),
                                    );
                                    ui.end_row();
                                    ui.label("New Password:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.pw_new)
                                            .password(true)
                                            .desired_width(220.0),
                                    );
                                    ui.end_row();
                                    ui.label("Confirm New:");
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.pw_confirm)
                                            .password(true)
                                            .desired_width(220.0),
                                    );
                                    ui.end_row();
                                });
                            ui.add_space(10.0);
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Update Password")
                                            .strong()
                                            .color(Color32::WHITE),
                                    )
                                    .fill(ACCENT_AMBER),
                                )
                                .clicked()
                            {
                                self.touch_admin();
                                if self.pw_new != self.pw_confirm {
                                    self.show_toast("New passwords do not match.", ACCENT_ROSE);
                                } else if let Some(user) = self.admin_user.clone() {
                                    match self.db.change_admin_password(
                                        &user,
                                        &self.pw_current,
                                        &self.pw_new,
                                    ) {
                                        Ok(()) => {
                                            self.pw_current.clear();
                                            self.pw_new.clear();
                                            self.pw_confirm.clear();
                                            self.refresh_data();
                                            self.show_toast(
                                                "Admin password updated!",
                                                ACCENT_EMERALD,
                                            );
                                        }
                                        Err(e) => self.show_toast(format!("{}", e), ACCENT_ROSE),
                                    }
                                }
                            }
                        });

                    if model_changed {
                        let m = self.settings.recognizer;
                        let _ = self.settings.save(&self.settings_path);
                        self.audit("MODEL_SWITCHED", m.db_key(), m.display_name());
                        if let Some(ref tx) = self.worker_tx {
                            let _ = tx.try_send(WorkerControl::SwitchModel(m));
                        }
                        if let Some(ref mut ev) = self.enroll_vision {
                            let _ = ev.switch_recognizer(&self.base_dir, m);
                        }
                    }
                    if cam_changed {
                        let _ = self.settings.save(&self.settings_path);
                        self.audit("CAMERA_CHANGED", &format!("#{}", self.settings.camera_index), "Switched camera");
                        self.restart_camera();
                    }
                });
            });
    }
}

impl eframe::App for FaceGateApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        Self::apply_theme(ctx);
        self.check_auto_lock();
        self.poll_camera_and_ai(ctx);
        self.draw_top_bar(ctx);

        // Enforce admin lock on protected tabs
        if self.active_tab != ActiveTab::Monitor && !self.is_admin() {
            self.active_tab = ActiveTab::Monitor;
        }

        match self.active_tab {
            ActiveTab::Monitor => self.draw_monitor_tab(ctx),
            ActiveTab::People => self.draw_people_tab(ctx),
            ActiveTab::TimingAndAudit => self.draw_timing_and_audit_tab(ctx),
            ActiveTab::History => self.draw_history_tab(ctx),
            ActiveTab::Settings => self.draw_settings_tab(ctx),
        }

        self.draw_edit_person_modal(ctx);
        self.draw_auth_modal(ctx);

        ctx.request_repaint_after(Duration::from_millis(24));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(ref tx) = self.worker_tx {
            let _ = tx.try_send(WorkerControl::Stop);
        }
        if let Some(mut c) = self.camera.take() {
            c.shutdown();
        }
        if self.excel_dirty {
            self.sync_excel_now(false);
        }
        let _ = self.settings.save(&self.settings_path);
    }
}

fn draw_kpi_card(ui: &mut egui::Ui, label: &str, value: usize, color: Color32) {
    egui::Frame::new()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, color.gamma_multiply(0.35)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(4, 7))
        .show(ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.label(
                    RichText::new(format!("{}", value))
                        .size(18.0)
                        .strong()
                        .color(color),
                );
                ui.label(RichText::new(label).size(9.5).color(TEXT_MUTED));
            });
        });
}

fn draw_pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.16))
        .stroke(Stroke::new(1.0_f32, color.gamma_multiply(0.5)))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(10.5).strong().color(color));
        });
}

fn draw_corner_brackets(painter: &egui::Painter, rect: Rect, color: Color32, len: f32) {
    let l = len.min(rect.width() * 0.3).min(rect.height() * 0.3);
    let s = Stroke::new(3.5_f32, color);
    let tl = rect.min;
    let tr = Pos2::new(rect.max.x, rect.min.y);
    let bl = Pos2::new(rect.min.x, rect.max.y);
    let br = rect.max;
    painter.line_segment([tl, Pos2::new(tl.x + l, tl.y)], s);
    painter.line_segment([tl, Pos2::new(tl.x, tl.y + l)], s);
    painter.line_segment([tr, Pos2::new(tr.x - l, tr.y)], s);
    painter.line_segment([tr, Pos2::new(tr.x, tr.y + l)], s);
    painter.line_segment([bl, Pos2::new(bl.x + l, bl.y)], s);
    painter.line_segment([bl, Pos2::new(bl.x, bl.y - l)], s);
    painter.line_segment([br, Pos2::new(br.x - l, br.y)], s);
    painter.line_segment([br, Pos2::new(br.x, br.y - l)], s);
}
