<div align="center">
  <img src="assets/app_logo.png" alt="FaceGate Logo" width="128" />
  <h1>FaceGate</h1>
  <p><strong>Fast, Accurate, 100% Offline Face Recognition Attendance System — Built with Pure Rust</strong></p>
  <p>
    <img alt="Language" src="https://img.shields.io/badge/built%20with-Rust-orange?logo=rust" />
    <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%2010%2F11-0078D4?logo=windows" />
    <img alt="Runtime" src="https://img.shields.io/badge/mode-100%25%20Offline-10B981" />
    <img alt="License" src="https://img.shields.io/badge/license-MIT-blue" />
  </p>
</div>

---

**FaceGate** is a lightweight, native Windows desktop face recognition attendance system written in **pure Rust** (`eframe`/`egui` + `ort` ONNX Runtime + `nokhwa` + `rusqlite` + `rust_xlsxwriter`).

Unlike Electron or heavy Python/cloud stacks, FaceGate compiles into a **~10 MB native executable** (total portable bundle **~78 MB** including DLLs and 3 ONNX models), starts instantly, and runs smoothly on **modest laptops (e.g. Core i3 CPUs)** with zero internet connection, zero subscriptions, and zero telemetry.

---

## Why Built with Rust?

| Metric | FaceGate (Pure Rust) | Typical Electron + Python App |
| :--- | :--- | :--- |
| Executable size | **~10.3 MB** | 150–400+ MB |
| Portable offline bundle (with 3 ONNX models) | **~78 MB** | 500 MB–1.5 GB |
| ONNX Runtime cold load (i3-1115G4 CPU) | **~80 ms** | 1.5–4 s |
| YuNet face detection (640×640, 5 landmarks) | **~20 ms** | 40–90 ms |
| EdgeFace-S 512-D embedding (per face) | **~16–42 ms** | 60–200 ms |
| Target PC requirements | **Just the folder (no Rust / Python / Node needed)** | Runtime / dependencies |

*(Measured directly using `facegate-attendance.exe --selftest` on an 11th Gen Intel Core i3-1115G4, CPU-only.)*

---

## Features

### Real-Time Monitor & Scrollable Attendance Feed
- Native GPU-accelerated live webcam view with rounded corner-bracket tracking boxes, name/ID/status pills, and optional 5-point facial landmarks.
- **Scrollable right side panel** displaying real-time KPI counters (`Early`, `Present`, `Late`, `EarlyOut`, `Unknown`), search bar, status filter pills, **cropped face thumbnails**, exact timestamps, minute deltas, and confidence bars.
- Built-in subtle Windows audio chimes (`Beep`) on verified check-in, late arrival, check-out, and unknown visitor alerts (no external audio files needed).

### High Accuracy with Minimum Photos (1–5 per person)
- **YuNet** face detector (`face_detection_yunet_2023mar.onnx`, MIT) + exact **2D Umeyama 5-point similarity alignment** into `112×112` canonical crops.
- **Switchable recognition models** inside **Settings**:
  - **EdgeFace-S** (`edgeface_s_gamma_05.onnx`, **512-D**, hybrid CNN-Transformer, ~99.78% LFW — *CC BY-NC-SA 4.0, educational/non-commercial*)
  - **SFace** (`face_recognition_sface_2021dec.onnx`, **128-D**, ~99.60% LFW — ***Apache 2.0**, commercial-safe*)
- **Hybrid centroid + best-sample cosine matching** with **horizontal-flip Test-Time Augmentation (TTA)** during enrollment — works reliably with even **1 clear photo**, and **3 poses** are recommended for best accuracy across angles and glasses.
- **Guided 3-Pose Live Auto-Enrollment** (`Front` → `Left` → `Right`) gated by Laplacian sharpness/blur checks.
- **Temporal confirmation buffer** (`N` consecutive agreeing frames) to eliminate blurry walk-by false positives, plus an optional **passive texture anti-spoof warning** *(lightweight heuristic, not 3D IR depth hardware)*.

### IN / OUT Timing Schedule & Custom Shifts
- Global institute timing rules in **Timing & Audit** with live visual time-band previews:
  - `EARLY-IN` (cyan) — arrived before the early window
  - `ON TIME` / `CHECK-IN` (emerald) — arrived within grace period
  - `LATE` (amber) — arrived after grace period *(logs exact minutes late)*
  - `EARLY-OUT` (orange) — left before expected exit minus grace *(logs exact minutes early)*
  - `CHECK-OUT` (blue) — departed on time
  - `OVERTIME` (violet) — departed after overtime threshold *(logs exact overtime minutes)*
  - `UNKNOWN` (rose) — unrecognized visitor snapshot captured for review
- **Minimum Stay Before OUT** prevents accidental instant check-out right after check-in.
- **Per-person custom IN / OUT shift overrides** (ideal for mixed student, staff, or faculty schedules).

### Full Person Management (Edit & Re-Enroll)
- Enroll via **Guided 3-Pose Live Capture** or **Import 1–5 Photos...** (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`).
- **Edit any enrolled person** (`ID / Roll Code`, `Full Name`, `Department`, `Role`, `Phone`, custom `IN`/`OUT` times) with uniqueness validation.
- Add extra photos or re-capture 3 live poses directly for any existing person without deleting history.

### Crash-Safe SQLite + Styled 4-Sheet Excel Export (`data/attendance_log.xlsx`)
- **SQLite (`WAL` mode)** is the source of truth — power loss or having Excel open **never loses a scan** (shows `"Excel locked (saved in DB)"` and auto-syncs once closed).
- Automatically syncs a professionally formatted 4-sheet `.xlsx` workbook:
  1. **Daily Log** — Frozen headers, auto-filter, color-coded status badges, confidence %, exact timing notes.
  2. **Summary Dashboard** — Shift, days present, early IN count, late days, early OUT count, total hours logged, first/last seen.
  3. **Monthly Matrix** — Classic institute `E` / `P` / `L` / `A` grid for the current month.
  4. **Audit Log** — Complete offline admin action log.

### Offline Admin Authentication & Audit Trail
- **Public Kiosk Mode (`Live Monitor`)**: anyone can stand in front of the camera to mark attendance and view the live feed.
- **Protected Admin Controls**: **People & Enroll**, **Timing & Audit**, **History & Analytics**, **Settings**, **Pause/Resume**, **Export Excel**, **Open Excel**, and **Data Folder** require offline admin login (`🔒`).
- **Zero hardcoded backdoor passwords**: first launch prompts you to create your own admin username & password.
- Passwords are stored as **salted, key-stretched HMAC-SHA256 digests** (`50,000` rounds + random 16-byte salt) in SQLite, with constant-time verification, **5-attempt / 30s brute-force lockout**, **password rotation**, **manual Lock button**, and **configurable idle auto-lock**.
- Logs every sensitive action (`ADMIN_CREATED`, `ADMIN_LOGIN`, `LOGIN_FAILED`, `ADMIN_LOGOUT`, `ADMIN_AUTO_LOCK`, `PASSWORD_CHANGED`, `PERSON_ADDED`, `PERSON_EDITED`, `PERSON_DELETED`, `PHOTOS_ADDED`, `SCHEDULE_UPDATED`, `SETTINGS_UPDATED`, `MANUAL_EXCEL_EXPORT`, `MODEL_SWITCHED`).

---

## Quick Start

### Option A — Ready-to-Run Download (No Build Required)
1. Download **`FaceGate-v1.0.0-win64-portable.zip`** (~58 MB) from the [Latest Release](https://github.com/sohrabansari990/facegate-attendance/releases/latest).
2. Extract it to any folder on a Windows 10/11 (64-bit) PC or laptop.
3. Double-click **`facegate-attendance.exe`** — no Rust, Python, or Build Tools needed!

### Option B — Clone & Build from Source

#### Prerequisites (build machine only)
- **Windows 10 / 11 (x64)**
- **Rust** (`rustup` stable MSVC): https://rustup.rs/
- **Visual Studio 2022 Build Tools** with **Desktop development with C++** + Windows 10/11 SDK: https://visualstudio.microsoft.com/visual-cpp-build-tools/

*(Target PCs that only **run** the compiled portable folder do **not** need Rust, Build Tools, Python, or internet.)*

### 1. Clone the repository
```powershell
git clone https://github.com/sohrabansari990/facegate-attendance.git
cd facegate-attendance
```

### 2. Download offline ONNX models & ONNX Runtime DLL
```powershell
.\download_assets.ps1
```
This downloads `onnxruntime.dll` (v1.31.0 win-x64), `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`, and `edgeface_s_gamma_05.onnx` into your local folder (only needed once — never committed to git).

### 3. Build optimized release executable
```powershell
cargo build --release
Copy-Item "target\release\facegate-attendance.exe" "facegate-attendance.exe" -Force
```

### 4. Verify & Run
```powershell
# Optional end-to-end self-test (ONNX models, auth, timing, 4-sheet Excel, camera)
.\facegate-attendance.exe --selftest

# Launch the desktop app
.\facegate-attendance.exe
```

### 5. Portable Deployment to Another PC / Laptop
Copy just these items to any Windows 10/11 PC (e.g., via USB):
```text
FaceGate/
├── facegate-attendance.exe
├── onnxruntime.dll
├── onnxruntime_providers_shared.dll
└── models/
    ├── face_detection_yunet_2023mar.onnx
    ├── face_recognition_sface_2021dec.onnx
    └── edgeface_s_gamma_05.onnx
```
On first run, FaceGate creates `data/` (`attendance.db`, `attendance_log.xlsx`, `thumbnails/`, `unknown/`, `settings.json`) automatically.

---

## Project Structure

```text
├── build.rs                 # Embeds multi-size Windows .ico into the executable via rc.exe
├── Cargo.toml
├── download_assets.ps1      # One-step downloader for ONNX models & ONNX Runtime DLL
├── assets/
│   ├── app_icon.ico         # Multi-size transparent Windows icon (16–256 px)
│   ├── app_icon.rc          # Windows resource script
│   ├── app_logo.png         # 256×256 transparent UI logo
│   └── app_logo_64.png      # 64×64 taskbar/window icon
└── src/
    ├── main.rs              # App launch, window icon, and --selftest runner
    ├── auth.rs              # Salted key-stretched HMAC-SHA256 offline authentication
    ├── camera.rs            # Background Windows Media Foundation capture thread (nokhwa)
    ├── config.rs            # Persistent settings, model specs, and IN/OUT shift rules
    ├── db.rs                # SQLite schema, safe migrations, embeddings, audit log
    ├── excel.rs             # Atomic 4-sheet styled .xlsx generator (rust_xlsxwriter)
    ├── sound.rs             # Zero-asset Windows Beep audio chimes
    ├── tracker.rs           # Frame confirmation, cooldown, IN/OUT timing classifier
    ├── ui.rs                # Native egui UI (Monitor, People/Edit, Timing/Audit, History, Settings)
    └── vision/
        ├── mod.rs           # ONNX Runtime init & VisionEngine orchestrator
        ├── align.rs         # 5-point Umeyama similarity transform, sharpness, passive texture check
        ├── detector.rs      # YuNet ONNX loader, stride 8/16/32 decode & NMS
        └── recognizer.rs    # EdgeFace-S (512-D) & SFace (128-D) loader + hybrid matcher
```

---

## Licenses

- **Source Code:** [MIT License](LICENSE) — free to use, modify, and distribute.
- **Pretrained ONNX Models (downloaded separately by `download_assets.ps1`):**

| Model File | Purpose | License |
| :--- | :--- | :--- |
| `face_detection_yunet_2023mar.onnx` | Face detection + 5 landmarks | **MIT** |
| `face_recognition_sface_2021dec.onnx` | 128-D face recognition | **Apache 2.0** (commercial-safe) |
| `edgeface_s_gamma_05.onnx` | 512-D high-accuracy recognition | **CC BY-NC-SA 4.0** (non-commercial / educational) |
| `onnxruntime.dll` (Microsoft) | CPU ONNX inference runtime | **MIT** |

> **Important for commercial deployments:** Switch the active recognition model in **Settings** to **SFace (Apache 2.0)** before commercial production use.
>
> **Privacy & security note:** This app processes biometric face embeddings locally with zero cloud transmission. Make sure you have consent from enrolled individuals and comply with local privacy/biometric regulations. The optional anti-spoof check is a lightweight passive texture heuristic — for high-security access control, pair with dedicated IR/3D depth liveness hardware.

---

## Contributing

Issues and pull requests are welcome! Before submitting a PR, please run `cargo check` and `.\facegate-attendance.exe --selftest` on Windows.
