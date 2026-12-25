#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod auth;
mod camera;
mod config;
mod db;
mod excel;
mod sound;
mod tracker;
mod ui;
mod vision;

use config::resolve_base_dir;
use eframe::egui;
use ui::FaceGateApp;

fn main() -> eframe::Result<()> {
    let base_dir = resolve_base_dir();

    if std::env::args().any(|a| a == "--selftest") {
        let report_path = base_dir.join("selftest_report.txt");
        let res = run_selftest(&base_dir);
        let text = match &res {
            Ok(s) => format!("SELFTEST PASSED\n{}\n", s),
            Err(e) => format!("SELFTEST FAILED\n{:#}\n", e),
        };
        let _ = std::fs::write(&report_path, &text);
        print!("{}", text);
        if res.is_err() {
            std::process::exit(1);
        }
        return Ok(());
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("FaceGate — Offline Face Attendance System")
        .with_inner_size([1360.0, 820.0])
        .with_min_inner_size([1020.0, 640.0]);

    if let Ok(img) = image::load_from_memory(include_bytes!("../assets/app_logo_64.png")) {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        viewport = viewport.with_icon(egui::IconData {
            rgba: rgba.into_raw(),
            width: w,
            height: h,
        });
    }

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "FaceGate Attendance",
        native_options,
        Box::new(move |_cc| Ok(Box::new(FaceGateApp::new(base_dir)))),
    )
}

fn run_selftest(base_dir: &std::path::Path) -> anyhow::Result<String> {
    use config::{AppSettings, RecognizerModel};
    use db::{Database, EventStatus};
    use excel::export_workbook;
    use image::RgbImage;
    use std::time::Instant;
    use tracker::{classify_entry_now, classify_exit_now};
    use vision::{init_ort_runtime, VisionEngine};

    let mut log = Vec::new();
    let t0 = Instant::now();
    let env = init_ort_runtime(base_dir)?;
    log.push(format!("1. ONNX Runtime loaded in {} ms", t0.elapsed().as_millis()));

    let dummy_frame = RgbImage::new(640, 480);
    let dummy_crop = RgbImage::new(112, 112);

    let mut eng_edge = VisionEngine::load(&env, base_dir, RecognizerModel::EdgeFaceS)?;
    let t_det = Instant::now();
    let dets = eng_edge.detector.detect(&dummy_frame, 0.65, 0.32)?;
    log.push(format!(
        "2. YuNet detect OK ({} faces on blank) in {} ms",
        dets.len(),
        t_det.elapsed().as_millis()
    ));

    let t_e = Instant::now();
    let emb_edge = eng_edge.recognizer.embed(&dummy_crop)?;
    let norm_edge: f32 = emb_edge.iter().map(|x| x * x).sum::<f32>().sqrt();
    log.push(format!(
        "3. EdgeFace-S embed OK (dim={}, norm={:.4}) in {} ms",
        emb_edge.len(),
        norm_edge,
        t_e.elapsed().as_millis()
    ));

    eng_edge.switch_recognizer(base_dir, RecognizerModel::SFace)?;
    let t_s = Instant::now();
    let emb_sf = eng_edge.recognizer.embed(&dummy_crop)?;
    let norm_sf: f32 = emb_sf.iter().map(|x| x * x).sum::<f32>().sqrt();
    log.push(format!(
        "4. SFace embed OK (dim={}, norm={:.4}) in {} ms",
        emb_sf.len(),
        norm_sf,
        t_s.elapsed().as_millis()
    ));

    let tmp_dir = std::env::temp_dir().join("facegate_selftest_v2");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)?;
    let db = Database::open(&tmp_dir.join("test.db"))?;

    // Test Offline Admin Auth (salted stretched HMAC-SHA256)
    db.create_admin_account("admin", "Secret123!")?;
    let ok_login = db.verify_admin_login("admin", "Secret123!")?;
    let bad_login = db.verify_admin_login("admin", "WrongPass")?;
    anyhow::ensure!(ok_login && !bad_login, "Admin auth verification failed");
    db.change_admin_password("admin", "Secret123!", "NewPass456!")?;
    anyhow::ensure!(
        db.verify_admin_login("admin", "NewPass456!")?,
        "Admin password change failed"
    );
    log.push("5. Offline Admin Auth + Audit Log OK".to_string());

    // Test Person upsert + edit + custom shifts
    let pid = db.upsert_person(
        "STU-001",
        "Test Student",
        "CS",
        "Student",
        "555-0100",
        Some("08:30"),
        Some("16:00"),
        None,
    )?;
    db.update_person_details(
        pid,
        "STU-001",
        "Test Student Edited",
        "AI",
        "Senior",
        "555-0199",
        Some("09:00"),
        Some("17:00"),
    )?;
    db.add_embedding(pid, "edgeface_s", &emb_edge, 100.0, "front", None)?;

    let s = AppSettings::default();
    let (in_st, in_note) = classify_entry_now(&s, Some("09:00"));
    let (out_st, out_note) = classify_exit_now(&s, Some("17:00"));
    db.record_event(
        Some(pid),
        "STU-001",
        "Test Student Edited",
        "AI",
        in_st.clone(),
        0.94,
        None,
        "edgeface_s",
        &in_note,
    )?;
    db.record_event(
        Some(pid),
        "STU-001",
        "Test Student Edited",
        "AI",
        out_st.clone(),
        0.91,
        None,
        "edgeface_s",
        &out_note,
    )?;
    db.record_event(
        Some(pid),
        "STU-001",
        "Test Student Edited",
        "AI",
        EventStatus::EarlyOut,
        0.90,
        None,
        "edgeface_s",
        "Early exit test",
    )?;
    let xlsx = tmp_dir.join("test.xlsx");
    export_workbook(&db, &xlsx, "Selftest Institute", "09:00", "17:00")?;
    let xlsx_size = std::fs::metadata(&xlsx)?.len();
    log.push(format!(
        "6. Person Edit + Timing ({} / {}) + 4-sheet Excel OK ({} bytes)",
        in_st.as_str(),
        out_st.as_str(),
        xlsx_size
    ));

    let cams = camera::list_cameras();
    log.push(format!("7. Cameras detected: {}", cams.len()));
    for c in cams {
        log.push(format!("   - #{}: {}", c.index, c.name));
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
    Ok(log.join("\n"))
}
