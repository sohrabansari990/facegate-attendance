use crate::config::{parse_hhmm_minutes, AppSettings, AttendanceMode};
use crate::db::{Database, EventStatus};
use chrono::{Local, NaiveDateTime, Timelike};
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum LogDecision {
    LogEntry { status: EventStatus, note: String },
    LogExit { status: EventStatus, note: String },
    LogUnknown,
    PendingConfirm { count: u32, needed: u32 },
    OnCooldown { remaining_secs: i64 },
    AlreadyCheckedInToday,
    Skip,
}

/// Stateful tracker that gates attendance writes with:
/// - Temporal confirmation (N consecutive agreeing frames)
/// - Cooldown & minimum stay window
/// - Full IN/OUT timing classification: EARLY-IN, CHECK-IN, LATE, EARLY-OUT, CHECK-OUT, OVERTIME
pub struct AttendanceTracker {
    confirm_counts: HashMap<i64, (u32, Instant)>,
    unknown_confirm: (u32, Instant),
    last_unknown_log: Option<Instant>,
    last_log_time: HashMap<i64, Instant>,
}

impl AttendanceTracker {
    pub fn new() -> Self {
        Self {
            confirm_counts: HashMap::new(),
            unknown_confirm: (0, Instant::now()),
            last_unknown_log: None,
            last_log_time: HashMap::new(),
        }
    }

    pub fn evaluate_match(
        &mut self,
        person_id: i64,
        custom_in: Option<&str>,
        custom_out: Option<&str>,
        settings: &AppSettings,
        db: &Database,
    ) -> LogDecision {
        let now = Instant::now();
        let needed = settings.confirm_frames.max(1);

        self.confirm_counts
            .retain(|_, (_, ts)| now.duration_since(*ts) < Duration::from_millis(2500));

        let entry = self.confirm_counts.entry(person_id).or_insert((0, now));
        entry.0 += 1;
        entry.1 = now;
        let current = entry.0;

        if current < needed {
            return LogDecision::PendingConfirm {
                count: current,
                needed,
            };
        }

        if let Some(last) = self.last_log_time.get(&person_id) {
            let elapsed = now.duration_since(*last).as_secs() as i64;
            if elapsed < settings.cooldown_seconds {
                return LogDecision::OnCooldown {
                    remaining_secs: settings.cooldown_seconds - elapsed,
                };
            }
        }

        let today = Local::now().format("%Y-%m-%d").to_string();
        match settings.mode {
            AttendanceMode::SingleCheckIn => {
                if db.has_checked_in_today(person_id, &today).unwrap_or(false) {
                    return LogDecision::AlreadyCheckedInToday;
                }
                let (status, note) = classify_entry_now(settings, custom_in);
                self.last_log_time.insert(person_id, now);
                self.confirm_counts.remove(&person_id);
                LogDecision::LogEntry { status, note }
            }
            AttendanceMode::CheckInAndOut => {
                if let Ok(Some((last_status, last_ts))) =
                    db.last_event_for_person_today(person_id, &today)
                {
                    let min_gap_secs = if last_status.is_entry() {
                        settings
                            .cooldown_seconds
                            .max((settings.min_stay_before_out_minutes as i64) * 60)
                    } else {
                        settings.cooldown_seconds
                    };

                    if let Ok(last_dt) =
                        NaiveDateTime::parse_from_str(&last_ts, "%Y-%m-%d %H:%M:%S")
                    {
                        let elapsed = (Local::now().naive_local() - last_dt).num_seconds();
                        if elapsed < min_gap_secs {
                            return LogDecision::OnCooldown {
                                remaining_secs: min_gap_secs - elapsed,
                            };
                        }
                    }

                    self.last_log_time.insert(person_id, now);
                    self.confirm_counts.remove(&person_id);
                    if last_status.is_entry() {
                        let (status, note) = classify_exit_now(settings, custom_out);
                        LogDecision::LogExit { status, note }
                    } else {
                        let (status, note) = classify_entry_now(settings, custom_in);
                        LogDecision::LogEntry { status, note }
                    }
                } else {
                    self.last_log_time.insert(person_id, now);
                    self.confirm_counts.remove(&person_id);
                    let (status, note) = classify_entry_now(settings, custom_in);
                    LogDecision::LogEntry { status, note }
                }
            }
        }
    }

    pub fn evaluate_unknown(&mut self, settings: &AppSettings) -> LogDecision {
        if !settings.save_unknown_snapshots {
            return LogDecision::Skip;
        }
        let now = Instant::now();
        if now.duration_since(self.unknown_confirm.1) > Duration::from_millis(2500) {
            self.unknown_confirm.0 = 0;
        }
        self.unknown_confirm.0 += 1;
        self.unknown_confirm.1 = now;

        if self.unknown_confirm.0 < settings.confirm_frames.max(2) + 2 {
            return LogDecision::Skip;
        }
        if let Some(last) = self.last_unknown_log {
            if (now.duration_since(last).as_secs() as i64) < settings.unknown_cooldown_seconds {
                return LogDecision::Skip;
            }
        }
        self.last_unknown_log = Some(now);
        self.unknown_confirm.0 = 0;
        LogDecision::LogUnknown
    }
}

/// Classifies an arrival as EARLY-IN, CHECK-IN (on time), or LATE with exact minute delta.
pub fn classify_entry_now(settings: &AppSettings, custom_in: Option<&str>) -> (EventStatus, String) {
    let now = Local::now();
    let now_mins = (now.hour() * 60 + now.minute()) as i32;
    let target_mins = custom_in
        .and_then(parse_hhmm_minutes)
        .unwrap_or(settings.in_time_hour.min(23) * 60 + settings.in_time_minute.min(59)) as i32;
    let diff = now_mins - target_mins; // negative = early, positive = late
    let shift_str = format!("{:02}:{:02}", target_mins / 60, target_mins % 60);

    if diff < -(settings.early_in_window_minutes as i32) {
        (
            EventStatus::EarlyIn,
            format!("Early arrival by {} min (shift {})", -diff, shift_str),
        )
    } else if diff > settings.late_grace_minutes as i32 {
        (
            EventStatus::Late,
            format!("Late by {} min (shift {})", diff, shift_str),
        )
    } else if diff > 0 {
        (
            EventStatus::CheckIn,
            format!("On time (+{}m within grace, shift {})", diff, shift_str),
        )
    } else {
        (
            EventStatus::CheckIn,
            format!("On time (shift {})", shift_str),
        )
    }
}

/// Classifies a departure as EARLY-OUT, CHECK-OUT (on time), or OVERTIME with exact minute delta.
pub fn classify_exit_now(settings: &AppSettings, custom_out: Option<&str>) -> (EventStatus, String) {
    let now = Local::now();
    let now_mins = (now.hour() * 60 + now.minute()) as i32;
    let target_mins = custom_out
        .and_then(parse_hhmm_minutes)
        .unwrap_or(settings.out_time_hour.min(23) * 60 + settings.out_time_minute.min(59)) as i32;
    let diff = now_mins - target_mins; // negative = early exit, positive = overtime
    let shift_str = format!("{:02}:{:02}", target_mins / 60, target_mins % 60);

    if diff < -(settings.early_out_grace_minutes as i32) {
        (
            EventStatus::EarlyOut,
            format!("Early exit by {} min (end {})", -diff, shift_str),
        )
    } else if diff > settings.overtime_after_minutes as i32 {
        (
            EventStatus::Overtime,
            format!("Overtime +{} min (end {})", diff, shift_str),
        )
    } else {
        (
            EventStatus::CheckOut,
            format!("Checked out on time (end {})", shift_str),
        )
    }
}
