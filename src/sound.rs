#[cfg(target_os = "windows")]
extern "system" {
    fn Beep(dw_freq: u32, dw_duration: u32) -> i32;
}

/// Non-blocking subtle audio feedback on a detached thread (zero external audio assets).
pub fn play_checkin_chime(enabled: bool, is_late: bool) {
    if !enabled {
        return;
    }
    std::thread::spawn(move || {
        #[cfg(target_os = "windows")]
        unsafe {
            if is_late {
                Beep(660, 85);
                Beep(587, 110);
            } else {
                Beep(784, 70);
                Beep(1046, 95);
            }
        }
        #[cfg(not(target_os = "windows"))]
        let _ = is_late;
    });
}

pub fn play_checkout_chime(enabled: bool) {
    if !enabled {
        return;
    }
    std::thread::spawn(|| {
        #[cfg(target_os = "windows")]
        unsafe {
            Beep(988, 65);
            Beep(740, 95);
        }
    });
}

pub fn play_unknown_alert(enabled: bool) {
    if !enabled {
        return;
    }
    std::thread::spawn(|| {
        #[cfg(target_os = "windows")]
        unsafe {
            Beep(330, 140);
        }
    });
}
