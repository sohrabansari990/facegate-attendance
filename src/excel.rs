use crate::db::{Database, EventStatus};
use anyhow::{Context, Result};
use chrono::{Datelike, Local, NaiveDate};
use rust_xlsxwriter::{Color, Format, FormatAlign, FormatBorder, Workbook};
use std::path::{Path, PathBuf};

/// Builds a richly formatted 4-sheet Excel workbook:
/// 1. Daily Log (EARLY-IN / CHECK-IN / LATE / EARLY-OUT / CHECK-OUT / OVERTIME / UNKNOWN)
/// 2. Summary Dashboard (shift, days present, early IN, late days, early OUT, hours logged)
/// 3. Monthly Matrix (E / P / L / A color-coded grid)
/// 4. Audit Log (every offline admin action)
pub fn export_workbook(
    db: &Database,
    output_path: &Path,
    institute_name: &str,
    default_in: &str,
    default_out: &str,
) -> Result<PathBuf> {
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let events = db.list_all_events(100_000)?;
    let summaries = db.compute_summaries(default_in, default_out)?;
    let audits = db.list_audit_log(10_000)?;
    let now = Local::now();
    let year = now.year();
    let month = now.month();
    let matrix = db.monthly_matrix(year, month)?;
    let days_in_month = days_in_month(year, month);

    let mut workbook = Workbook::new();

    // Shared styles
    let title_fmt = Format::new()
        .set_bold()
        .set_font_size(14)
        .set_font_color(Color::White)
        .set_background_color(Color::RGB(0x1E293B))
        .set_align(FormatAlign::Left)
        .set_align(FormatAlign::VerticalCenter);

    let subtitle_fmt = Format::new()
        .set_italic()
        .set_font_size(9)
        .set_font_color(Color::RGB(0xCBD5E1))
        .set_background_color(Color::RGB(0x1E293B))
        .set_align(FormatAlign::Right)
        .set_align(FormatAlign::VerticalCenter);

    let header_fmt = Format::new()
        .set_bold()
        .set_font_size(10)
        .set_font_color(Color::White)
        .set_background_color(Color::RGB(0x334155))
        .set_align(FormatAlign::Center)
        .set_align(FormatAlign::VerticalCenter)
        .set_border(FormatBorder::Thin)
        .set_border_color(Color::RGB(0x475569));

    let text_fmt = Format::new()
        .set_font_size(10)
        .set_border(FormatBorder::Thin)
        .set_border_color(Color::RGB(0xE2E8F0))
        .set_align(FormatAlign::VerticalCenter);

    let text_alt_fmt = text_fmt.clone().set_background_color(Color::RGB(0xF8FAFC));
    let center_fmt = text_fmt.clone().set_align(FormatAlign::Center);
    let center_alt_fmt = text_alt_fmt.clone().set_align(FormatAlign::Center);
    let pct_fmt = center_fmt.clone().set_num_format("0.0%");
    let pct_alt_fmt = center_alt_fmt.clone().set_num_format("0.0%");
    let num_fmt = center_fmt.clone().set_num_format("0.00");
    let num_alt_fmt = center_alt_fmt.clone().set_num_format("0.00");

    let mk_badge = |fg: u32, bg: u32, border: u32| {
        Format::new()
            .set_bold()
            .set_font_size(9)
            .set_font_color(Color::RGB(fg))
            .set_background_color(Color::RGB(bg))
            .set_align(FormatAlign::Center)
            .set_align(FormatAlign::VerticalCenter)
            .set_border(FormatBorder::Thin)
            .set_border_color(Color::RGB(border))
    };

    let badge_early_in = mk_badge(0x0E7490, 0xCFFAFE, 0x67E8F9);
    let badge_in = mk_badge(0x065F46, 0xD1FAE5, 0xA7F3D0);
    let badge_late = mk_badge(0x92400E, 0xFEF3C7, 0xFDE68A);
    let badge_early_out = mk_badge(0x9A3412, 0xFFEDD5, 0xFDBA74);
    let badge_out = mk_badge(0x1E40AF, 0xDBEAFE, 0xBFDBFE);
    let badge_overtime = mk_badge(0x5B21B6, 0xEDE9FE, 0xC4B5FD);
    let badge_unknown = mk_badge(0x991B1B, 0xFEE2E2, 0xFECACA);

    let absent_fmt = Format::new()
        .set_font_size(9)
        .set_font_color(Color::RGB(0x94A3B8))
        .set_background_color(Color::RGB(0xF8FAFC))
        .set_align(FormatAlign::Center)
        .set_align(FormatAlign::VerticalCenter)
        .set_border(FormatBorder::Thin)
        .set_border_color(Color::RGB(0xE2E8F0));

    // =========================================================================
    // SHEET 1: Daily Log
    // =========================================================================
    {
        let ws = workbook.add_worksheet();
        ws.set_name("Daily Log")?;
        ws.set_tab_color(Color::RGB(0x10B981));

        let banner_title = format!(
            "  {} — Attendance Log (Shift: {} - {})",
            institute_name, default_in, default_out
        );
        let updated_str = format!("Updated: {}  ", now.format("%Y-%m-%d %H:%M:%S"));
        ws.set_row_height(0, 28)?;
        ws.merge_range(0, 0, 0, 5, &banner_title, &title_fmt)?;
        ws.merge_range(0, 6, 0, 8, &updated_str, &subtitle_fmt)?;

        let headers = [
            "Log #",
            "Date",
            "Time",
            "ID / Code",
            "Full Name",
            "Department",
            "Status",
            "Confidence",
            "Timing / Notes",
        ];
        ws.set_row_height(1, 22)?;
        for (c, h) in headers.iter().enumerate() {
            ws.write_string_with_format(1, c as u16, *h, &header_fmt)?;
        }

        let widths = [9.0, 13.0, 11.0, 15.0, 26.0, 18.0, 14.0, 13.0, 36.0];
        for (c, w) in widths.iter().enumerate() {
            ws.set_column_width(c as u16, *w)?;
        }

        for (i, ev) in events.iter().enumerate() {
            let row = (i + 2) as u32;
            let alt = i % 2 == 1;
            let tf = if alt { &text_alt_fmt } else { &text_fmt };
            let cf = if alt { &center_alt_fmt } else { &center_fmt };
            let pf = if alt { &pct_alt_fmt } else { &pct_fmt };

            ws.set_row_height(row, 19)?;
            ws.write_number_with_format(row, 0, ev.id as f64, cf)?;
            ws.write_string_with_format(row, 1, &ev.date_str, cf)?;
            ws.write_string_with_format(row, 2, &ev.time_str, cf)?;
            ws.write_string_with_format(row, 3, &ev.person_code, cf)?;
            ws.write_string_with_format(row, 4, &ev.full_name, tf)?;
            ws.write_string_with_format(row, 5, &ev.department, tf)?;

            let badge = match ev.status {
                EventStatus::EarlyIn => &badge_early_in,
                EventStatus::CheckIn => &badge_in,
                EventStatus::Late => &badge_late,
                EventStatus::EarlyOut => &badge_early_out,
                EventStatus::CheckOut => &badge_out,
                EventStatus::Overtime => &badge_overtime,
                EventStatus::Unknown => &badge_unknown,
            };
            ws.write_string_with_format(row, 6, ev.status.as_str(), badge)?;
            ws.write_number_with_format(row, 7, ev.confidence.clamp(0.0, 1.0) as f64, pf)?;
            ws.write_string_with_format(row, 8, &ev.notes, tf)?;
        }

        let last_row = if events.is_empty() { 2 } else { (events.len() + 1) as u32 };
        ws.autofilter(1, 0, last_row, 8)?;
        ws.set_freeze_panes(2, 0)?;
    }

    // =========================================================================
    // SHEET 2: Summary Dashboard
    // =========================================================================
    {
        let ws = workbook.add_worksheet();
        ws.set_name("Summary Dashboard")?;
        ws.set_tab_color(Color::RGB(0x3B82F6));

        let banner_title = format!("  {} — Attendance Summary", institute_name);
        let total_enrolled_note = format!("Enrolled: {} people  ", summaries.len());
        ws.set_row_height(0, 28)?;
        ws.merge_range(0, 0, 0, 7, &banner_title, &title_fmt)?;
        ws.merge_range(0, 8, 0, 12, &total_enrolled_note, &subtitle_fmt)?;

        let headers = [
            "ID / Code",
            "Full Name",
            "Department",
            "Role",
            "Shift (IN - OUT)",
            "Days Present",
            "Early IN",
            "Late Days",
            "Early OUT",
            "Total Scans",
            "Hours Logged",
            "First Seen",
            "Last Seen",
        ];
        ws.set_row_height(1, 22)?;
        for (c, h) in headers.iter().enumerate() {
            ws.write_string_with_format(1, c as u16, *h, &header_fmt)?;
        }

        let widths = [14.0, 24.0, 18.0, 12.0, 16.0, 13.0, 10.0, 11.0, 11.0, 12.0, 13.0, 20.0, 20.0];
        for (c, w) in widths.iter().enumerate() {
            ws.set_column_width(c as u16, *w)?;
        }

        for (i, s) in summaries.iter().enumerate() {
            let row = (i + 2) as u32;
            let alt = i % 2 == 1;
            let tf = if alt { &text_alt_fmt } else { &text_fmt };
            let cf = if alt { &center_alt_fmt } else { &center_fmt };
            let nf = if alt { &num_alt_fmt } else { &num_fmt };

            ws.set_row_height(row, 19)?;
            ws.write_string_with_format(row, 0, &s.person_code, cf)?;
            ws.write_string_with_format(row, 1, &s.full_name, tf)?;
            ws.write_string_with_format(row, 2, &s.department, tf)?;
            ws.write_string_with_format(row, 3, &s.role, cf)?;
            ws.write_string_with_format(row, 4, &s.shift_label, cf)?;
            ws.write_number_with_format(row, 5, s.days_present as f64, cf)?;
            ws.write_number_with_format(row, 6, s.early_in_days as f64, cf)?;
            ws.write_number_with_format(row, 7, s.late_days as f64, cf)?;
            ws.write_number_with_format(row, 8, s.early_out_days as f64, cf)?;
            ws.write_number_with_format(row, 9, s.total_events as f64, cf)?;
            ws.write_number_with_format(row, 10, s.total_hours, nf)?;
            ws.write_string_with_format(row, 11, &s.first_seen, cf)?;
            ws.write_string_with_format(row, 12, &s.last_seen, cf)?;
        }

        let last_row = if summaries.is_empty() { 2 } else { (summaries.len() + 1) as u32 };
        ws.autofilter(1, 0, last_row, 12)?;
        ws.set_freeze_panes(2, 0)?;
    }

    // =========================================================================
    // SHEET 3: Monthly Matrix (E / P / L / A)
    // =========================================================================
    {
        let ws = workbook.add_worksheet();
        let sheet_name = format!("Matrix {:04}-{:02}", year, month);
        ws.set_name(&sheet_name)?;
        ws.set_tab_color(Color::RGB(0x8B5CF6));

        let last_col = (2 + days_in_month + 3) as u16;
        let banner_title = format!(
            "  {} — Monthly Attendance Matrix ({})  [E=Early In, P=On Time, L=Late, A=Absent]",
            institute_name,
            now.format("%B %Y")
        );
        ws.set_row_height(0, 28)?;
        ws.merge_range(0, 0, 0, last_col, &banner_title, &title_fmt)?;

        ws.set_row_height(1, 22)?;
        ws.write_string_with_format(1, 0, "ID / Code", &header_fmt)?;
        ws.write_string_with_format(1, 1, "Full Name", &header_fmt)?;
        ws.write_string_with_format(1, 2, "Department", &header_fmt)?;
        ws.set_column_width(0, 14.0)?;
        ws.set_column_width(1, 24.0)?;
        ws.set_column_width(2, 16.0)?;

        for d in 1..=days_in_month {
            let col = 2 + d as u16;
            ws.write_string_with_format(1, col, &format!("{:02}", d), &header_fmt)?;
            ws.set_column_width(col, 4.2)?;
        }
        let e_col = 2 + days_in_month as u16 + 1;
        let p_col = e_col + 1;
        let l_col = e_col + 2;
        ws.write_string_with_format(1, e_col, "E", &header_fmt)?;
        ws.write_string_with_format(1, p_col, "P", &header_fmt)?;
        ws.write_string_with_format(1, l_col, "L", &header_fmt)?;
        ws.set_column_width(e_col, 5.5)?;
        ws.set_column_width(p_col, 5.5)?;
        ws.set_column_width(l_col, 5.5)?;

        let today_day = now.day();

        for (i, s) in summaries.iter().enumerate() {
            let row = (i + 2) as u32;
            let alt = i % 2 == 1;
            let tf = if alt { &text_alt_fmt } else { &text_fmt };
            let cf = if alt { &center_alt_fmt } else { &center_fmt };

            ws.set_row_height(row, 19)?;
            ws.write_string_with_format(row, 0, &s.person_code, cf)?;
            ws.write_string_with_format(row, 1, &s.full_name, tf)?;
            ws.write_string_with_format(row, 2, &s.department, tf)?;

            let mut e_count = 0u32;
            let mut p_count = 0u32;
            let mut l_count = 0u32;
            for d in 1..=days_in_month {
                let col = 2 + d as u16;
                match matrix.get(&(s.person_code.clone(), d)).copied() {
                    Some("E") => {
                        ws.write_string_with_format(row, col, "E", &badge_early_in)?;
                        e_count += 1;
                        p_count += 1;
                    }
                    Some("L") => {
                        ws.write_string_with_format(row, col, "L", &badge_late)?;
                        p_count += 1;
                        l_count += 1;
                    }
                    Some("P") => {
                        ws.write_string_with_format(row, col, "P", &badge_in)?;
                        p_count += 1;
                    }
                    _ => {
                        let mark = if d <= today_day { "A" } else { "" };
                        ws.write_string_with_format(row, col, mark, &absent_fmt)?;
                    }
                }
            }
            ws.write_number_with_format(row, e_col, e_count as f64, cf)?;
            ws.write_number_with_format(row, p_col, p_count as f64, cf)?;
            ws.write_number_with_format(row, l_col, l_count as f64, cf)?;
        }

        ws.set_freeze_panes(2, 3)?;
    }

    // =========================================================================
    // SHEET 4: Admin Audit Log
    // =========================================================================
    {
        let ws = workbook.add_worksheet();
        ws.set_name("Audit Log")?;
        ws.set_tab_color(Color::RGB(0xF59E0B));

        let banner_title = format!("  {} — Offline Admin Audit Log", institute_name);
        ws.set_row_height(0, 28)?;
        ws.merge_range(0, 0, 0, 5, &banner_title, &title_fmt)?;

        let headers = ["#", "Timestamp", "Admin User", "Action", "Target", "Details"];
        ws.set_row_height(1, 22)?;
        for (c, h) in headers.iter().enumerate() {
            ws.write_string_with_format(1, c as u16, *h, &header_fmt)?;
        }
        let widths = [8.0, 20.0, 16.0, 22.0, 18.0, 44.0];
        for (c, w) in widths.iter().enumerate() {
            ws.set_column_width(c as u16, *w)?;
        }

        for (i, a) in audits.iter().enumerate() {
            let row = (i + 2) as u32;
            let alt = i % 2 == 1;
            let tf = if alt { &text_alt_fmt } else { &text_fmt };
            let cf = if alt { &center_alt_fmt } else { &center_fmt };
            ws.set_row_height(row, 19)?;
            ws.write_number_with_format(row, 0, a.id as f64, cf)?;
            ws.write_string_with_format(row, 1, &a.timestamp, cf)?;
            ws.write_string_with_format(row, 2, &a.actor, cf)?;
            ws.write_string_with_format(row, 3, &a.action, cf)?;
            ws.write_string_with_format(row, 4, &a.target, cf)?;
            ws.write_string_with_format(row, 5, &a.details, tf)?;
        }
        let last_row = if audits.is_empty() { 2 } else { (audits.len() + 1) as u32 };
        ws.autofilter(1, 0, last_row, 5)?;
        ws.set_freeze_panes(2, 0)?;
    }

    let tmp_path = output_path.with_extension("xlsx.tmp");
    workbook
        .save(&tmp_path)
        .context("Failed to write temporary Excel file")?;

    match std::fs::rename(&tmp_path, output_path) {
        Ok(()) => Ok(output_path.to_path_buf()),
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(anyhow::anyhow!(
                "Could not update '{}' (is it open in Excel?): {}",
                output_path.display(),
                err
            ))
        }
    }
}

fn days_in_month(year: i32, month: u32) -> u32 {
    let next_month = if month == 12 {
        NaiveDate::from_ymd_opt(year + 1, 1, 1)
    } else {
        NaiveDate::from_ymd_opt(year, month + 1, 1)
    };
    let first = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
    let next = next_month.unwrap();
    (next - first).num_days() as u32
}
