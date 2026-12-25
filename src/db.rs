use crate::auth::{generate_salt_hex, hash_password, verify_password};
use anyhow::{anyhow, Result};
use chrono::{DateTime, Local, NaiveDate};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Person {
    pub id: i64,
    pub person_code: String,
    pub full_name: String,
    pub department: String,
    pub role: String,
    pub phone: String,
    pub custom_in_time: Option<String>,
    pub custom_out_time: Option<String>,
    pub thumbnail_path: Option<String>,
    pub created_at: String,
    pub sample_count: usize,
}

#[derive(Debug, Clone)]
pub struct PersonEmbeddings {
    pub person: Person,
    pub embeddings: Vec<Vec<f32>>,
    pub centroid: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EventStatus {
    EarlyIn,
    CheckIn,
    Late,
    EarlyOut,
    CheckOut,
    Overtime,
    Unknown,
}

impl EventStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            EventStatus::EarlyIn => "EARLY-IN",
            EventStatus::CheckIn => "CHECK-IN",
            EventStatus::Late => "LATE",
            EventStatus::EarlyOut => "EARLY-OUT",
            EventStatus::CheckOut => "CHECK-OUT",
            EventStatus::Overtime => "OVERTIME",
            EventStatus::Unknown => "UNKNOWN",
        }
    }

    pub fn from_db(s: &str) -> Self {
        match s {
            "EARLY-IN" => EventStatus::EarlyIn,
            "CHECK-IN" => EventStatus::CheckIn,
            "LATE" => EventStatus::Late,
            "EARLY-OUT" => EventStatus::EarlyOut,
            "CHECK-OUT" => EventStatus::CheckOut,
            "OVERTIME" => EventStatus::Overtime,
            _ => EventStatus::Unknown,
        }
    }

    pub fn is_entry(&self) -> bool {
        matches!(self, EventStatus::EarlyIn | EventStatus::CheckIn | EventStatus::Late)
    }

    pub fn is_exit(&self) -> bool {
        matches!(self, EventStatus::EarlyOut | EventStatus::CheckOut | EventStatus::Overtime)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttendanceEvent {
    pub id: i64,
    pub person_id: Option<i64>,
    pub person_code: String,
    pub full_name: String,
    pub department: String,
    pub status: EventStatus,
    pub confidence: f32,
    pub timestamp: String,
    pub date_str: String,
    pub time_str: String,
    pub snapshot_path: Option<String>,
    pub model_key: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub id: i64,
    pub timestamp: String,
    pub actor: String,
    pub action: String,
    pub target: String,
    pub details: String,
}

#[derive(Debug, Clone, Default)]
pub struct TodayStats {
    pub total_enrolled: usize,
    pub early_in_today: usize,
    pub present_today: usize,
    pub late_today: usize,
    pub early_out_today: usize,
    pub checked_out_today: usize,
    pub unknown_today: usize,
}

#[derive(Debug, Clone)]
pub struct PersonSummary {
    pub person_code: String,
    pub full_name: String,
    pub department: String,
    pub role: String,
    pub shift_label: String,
    pub days_present: usize,
    pub early_in_days: usize,
    pub late_days: usize,
    pub early_out_days: usize,
    pub total_events: usize,
    pub first_seen: String,
    pub last_seen: String,
    pub total_hours: f64,
}

pub struct Database {
    conn: Connection,
}

impl Database {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;",
        )?;
        let db = Self { conn };
        db.init_schema()?;
        db.migrate_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_code TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT NOT NULL DEFAULT 'General',
                role TEXT NOT NULL DEFAULT 'Student',
                phone TEXT NOT NULL DEFAULT '',
                custom_in_time TEXT,
                custom_out_time TEXT,
                thumbnail_path TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                model_key TEXT NOT NULL,
                embedding BLOB NOT NULL,
                sharpness REAL NOT NULL DEFAULT 0.0,
                pose_label TEXT NOT NULL DEFAULT 'front',
                image_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_emb_person_model
                ON face_embeddings(person_id, model_key);

            CREATE TABLE IF NOT EXISTS attendance_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER,
                person_code TEXT NOT NULL,
                full_name TEXT NOT NULL,
                department TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                timestamp TEXT NOT NULL,
                date_str TEXT NOT NULL,
                time_str TEXT NOT NULL,
                snapshot_path TEXT,
                model_key TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_events_date
                ON attendance_events(date_str, id DESC);
            CREATE INDEX IF NOT EXISTS idx_events_person_date
                ON attendance_events(person_id, date_str);

            CREATE TABLE IF NOT EXISTS admin_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                salt_hex TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_audit_id
                ON audit_log(id DESC);
            ",
        )?;
        Ok(())
    }

    /// Safely migrates existing databases created before custom shift columns were added.
    fn migrate_schema(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(people)")?;
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(1))?
            .filter_map(|r| r.ok())
            .collect();
        if !cols.iter().any(|c| c == "custom_in_time") {
            self.conn
                .execute("ALTER TABLE people ADD COLUMN custom_in_time TEXT", [])?;
        }
        if !cols.iter().any(|c| c == "custom_out_time") {
            self.conn
                .execute("ALTER TABLE people ADD COLUMN custom_out_time TEXT", [])?;
        }
        Ok(())
    }

    // =========================================================================
    // Offline Admin Authentication & Audit Log
    // =========================================================================

    pub fn has_admin_account(&self) -> Result<bool> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM admin_users", [], |r| r.get(0))?;
        Ok(count > 0)
    }

    pub fn create_admin_account(&self, username: &str, password: &str) -> Result<()> {
        let user = username.trim().to_lowercase();
        if user.len() < 3 {
            return Err(anyhow!("Username must be at least 3 characters."));
        }
        if password.len() < 6 {
            return Err(anyhow!("Password must be at least 6 characters."));
        }
        let salt = generate_salt_hex();
        let hash = hash_password(password, &salt);
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        self.conn.execute(
            "INSERT INTO admin_users (username, salt_hex, password_hash, role, created_at, updated_at)
             VALUES (?1, ?2, ?3, 'admin', ?4, ?4)",
            params![user, salt, hash, now],
        )?;
        self.record_audit(&user, "ADMIN_CREATED", &user, "Initial offline admin account created")?;
        Ok(())
    }

    pub fn verify_admin_login(&self, username: &str, password: &str) -> Result<bool> {
        let user = username.trim().to_lowercase();
        let row: Option<(String, String)> = self
            .conn
            .query_row(
                "SELECT salt_hex, password_hash FROM admin_users WHERE username = ?1",
                params![user],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .ok();

        if let Some((salt, hash)) = row {
            if verify_password(password, &salt, &hash) {
                self.record_audit(&user, "ADMIN_LOGIN", &user, "Authenticated offline")?;
                return Ok(true);
            }
        }
        self.record_audit(
            &user,
            "LOGIN_FAILED",
            &user,
            "Invalid admin username or password",
        )?;
        Ok(false)
    }

    pub fn change_admin_password(
        &self,
        username: &str,
        current_password: &str,
        new_password: &str,
    ) -> Result<()> {
        if new_password.len() < 6 {
            return Err(anyhow!("New password must be at least 6 characters."));
        }
        let user = username.trim().to_lowercase();
        let (salt, hash): (String, String) = self.conn.query_row(
            "SELECT salt_hex, password_hash FROM admin_users WHERE username = ?1",
            params![user],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        if !verify_password(current_password, &salt, &hash) {
            return Err(anyhow!("Current password is incorrect."));
        }
        let new_salt = generate_salt_hex();
        let new_hash = hash_password(new_password, &new_salt);
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        self.conn.execute(
            "UPDATE admin_users SET salt_hex = ?1, password_hash = ?2, updated_at = ?3 WHERE username = ?4",
            params![new_salt, new_hash, now, user],
        )?;
        self.record_audit(&user, "PASSWORD_CHANGED", &user, "Admin password rotated")?;
        Ok(())
    }

    pub fn record_audit(
        &self,
        actor: &str,
        action: &str,
        target: &str,
        details: &str,
    ) -> Result<()> {
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        self.conn.execute(
            "INSERT INTO audit_log (timestamp, actor, action, target, details)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![now, actor, action, target, details],
        )?;
        Ok(())
    }

    pub fn list_audit_log(&self, limit: usize) -> Result<Vec<AuditEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, timestamp, actor, action, target, details
             FROM audit_log
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok(AuditEntry {
                id: r.get(0)?,
                timestamp: r.get(1)?,
                actor: r.get(2)?,
                action: r.get(3)?,
                target: r.get(4)?,
                details: r.get(5)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // =========================================================================
    // People & Embeddings
    // =========================================================================

    pub fn upsert_person(
        &self,
        person_code: &str,
        full_name: &str,
        department: &str,
        role: &str,
        phone: &str,
        custom_in_time: Option<&str>,
        custom_out_time: Option<&str>,
        thumbnail_path: Option<&str>,
    ) -> Result<i64> {
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let code = person_code.trim();
        let cin = custom_in_time.map(|s| s.trim()).filter(|s| !s.is_empty());
        let cout = custom_out_time.map(|s| s.trim()).filter(|s| !s.is_empty());

        let existing: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM people WHERE person_code = ?1",
                params![code],
                |r| r.get(0),
            )
            .ok();

        if let Some(id) = existing {
            self.conn.execute(
                "UPDATE people
                 SET full_name = ?1, department = ?2, role = ?3, phone = ?4,
                     custom_in_time = COALESCE(?5, custom_in_time),
                     custom_out_time = COALESCE(?6, custom_out_time),
                     thumbnail_path = COALESCE(?7, thumbnail_path)
                 WHERE id = ?8",
                params![
                    full_name.trim(),
                    department.trim(),
                    role.trim(),
                    phone.trim(),
                    cin,
                    cout,
                    thumbnail_path,
                    id
                ],
            )?;
            Ok(id)
        } else {
            self.conn.execute(
                "INSERT INTO people (person_code, full_name, department, role, phone, custom_in_time, custom_out_time, thumbnail_path, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    code,
                    full_name.trim(),
                    department.trim(),
                    role.trim(),
                    phone.trim(),
                    cin,
                    cout,
                    thumbnail_path,
                    now
                ],
            )?;
            Ok(self.conn.last_insert_rowid())
        }
    }

    pub fn update_person_details(
        &self,
        person_id: i64,
        person_code: &str,
        full_name: &str,
        department: &str,
        role: &str,
        phone: &str,
        custom_in_time: Option<&str>,
        custom_out_time: Option<&str>,
    ) -> Result<()> {
        let code = person_code.trim();
        let name = full_name.trim();
        if code.is_empty() || name.is_empty() {
            return Err(anyhow!("ID / Code and Full Name cannot be empty."));
        }
        let cin = custom_in_time.map(|s| s.trim()).filter(|s| !s.is_empty());
        let cout = custom_out_time.map(|s| s.trim()).filter(|s| !s.is_empty());

        let conflict: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM people WHERE person_code = ?1 AND id != ?2",
                params![code, person_id],
                |r| r.get(0),
            )
            .ok();
        if conflict.is_some() {
            return Err(anyhow!("Another person already uses ID '{}'.", code));
        }

        self.conn.execute(
            "UPDATE people
             SET person_code = ?1, full_name = ?2, department = ?3, role = ?4, phone = ?5,
                 custom_in_time = ?6, custom_out_time = ?7
             WHERE id = ?8",
            params![
                code,
                name,
                department.trim(),
                role.trim(),
                phone.trim(),
                cin,
                cout,
                person_id
            ],
        )?;
        Ok(())
    }

    pub fn delete_person(&self, person_id: i64) -> Result<()> {
        self.conn
            .execute("DELETE FROM people WHERE id = ?1", params![person_id])?;
        Ok(())
    }

    pub fn add_embedding(
        &self,
        person_id: i64,
        model_key: &str,
        embedding: &[f32],
        sharpness: f32,
        pose_label: &str,
        image_path: Option<&str>,
    ) -> Result<()> {
        let bytes = floats_to_bytes(embedding);
        let now = Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        self.conn.execute(
            "INSERT INTO face_embeddings (person_id, model_key, embedding, sharpness, pose_label, image_path, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![person_id, model_key, bytes, sharpness, pose_label, image_path, now],
        )?;
        Ok(())
    }

    pub fn get_person_by_id(&self, person_id: i64, model_key: &str) -> Result<Option<Person>> {
        let res = self.conn.query_row(
            "SELECT p.id, p.person_code, p.full_name, p.department, p.role, p.phone,
                    p.custom_in_time, p.custom_out_time, p.thumbnail_path, p.created_at,
                    COUNT(e.id) AS sample_count
             FROM people p
             LEFT JOIN face_embeddings e
                ON e.person_id = p.id AND e.model_key = ?1
             WHERE p.id = ?2
             GROUP BY p.id",
            params![model_key, person_id],
            |r| {
                Ok(Person {
                    id: r.get(0)?,
                    person_code: r.get(1)?,
                    full_name: r.get(2)?,
                    department: r.get(3)?,
                    role: r.get(4)?,
                    phone: r.get(5)?,
                    custom_in_time: r.get(6)?,
                    custom_out_time: r.get(7)?,
                    thumbnail_path: r.get(8)?,
                    created_at: r.get(9)?,
                    sample_count: r.get::<_, i64>(10)? as usize,
                })
            },
        );
        match res {
            Ok(p) => Ok(Some(p)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn list_people(&self, model_key: &str) -> Result<Vec<Person>> {
        let mut stmt = self.conn.prepare(
            "SELECT p.id, p.person_code, p.full_name, p.department, p.role, p.phone,
                    p.custom_in_time, p.custom_out_time, p.thumbnail_path, p.created_at,
                    COUNT(e.id) AS sample_count
             FROM people p
             LEFT JOIN face_embeddings e
                ON e.person_id = p.id AND e.model_key = ?1
             GROUP BY p.id
             ORDER BY p.full_name ASC",
        )?;
        let rows = stmt.query_map(params![model_key], |r| {
            Ok(Person {
                id: r.get(0)?,
                person_code: r.get(1)?,
                full_name: r.get(2)?,
                department: r.get(3)?,
                role: r.get(4)?,
                phone: r.get(5)?,
                custom_in_time: r.get(6)?,
                custom_out_time: r.get(7)?,
                thumbnail_path: r.get(8)?,
                created_at: r.get(9)?,
                sample_count: r.get::<_, i64>(10)? as usize,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_gallery(&self, model_key: &str) -> Result<Vec<PersonEmbeddings>> {
        let people = self.list_people(model_key)?;
        let mut stmt = self.conn.prepare(
            "SELECT person_id, embedding FROM face_embeddings WHERE model_key = ?1",
        )?;
        let mut map: HashMap<i64, Vec<Vec<f32>>> = HashMap::new();
        let rows = stmt.query_map(params![model_key], |r| {
            let pid: i64 = r.get(0)?;
            let blob: Vec<u8> = r.get(1)?;
            Ok((pid, bytes_to_floats(&blob)))
        })?;
        for row in rows {
            let (pid, emb) = row?;
            if !emb.is_empty() {
                map.entry(pid).or_default().push(emb);
            }
        }

        let mut gallery = Vec::new();
        for person in people {
            if let Some(embeddings) = map.remove(&person.id) {
                let centroid = compute_centroid(&embeddings);
                gallery.push(PersonEmbeddings {
                    person,
                    embeddings,
                    centroid,
                });
            }
        }
        Ok(gallery)
    }

    // =========================================================================
    // Attendance Events & Queries
    // =========================================================================

    pub fn record_event(
        &self,
        person_id: Option<i64>,
        person_code: &str,
        full_name: &str,
        department: &str,
        status: EventStatus,
        confidence: f32,
        snapshot_path: Option<&str>,
        model_key: &str,
        notes: &str,
    ) -> Result<AttendanceEvent> {
        let now: DateTime<Local> = Local::now();
        let timestamp = now.format("%Y-%m-%d %H:%M:%S").to_string();
        let date_str = now.format("%Y-%m-%d").to_string();
        let time_str = now.format("%H:%M:%S").to_string();

        self.conn.execute(
            "INSERT INTO attendance_events
             (person_id, person_code, full_name, department, status, confidence, timestamp, date_str, time_str, snapshot_path, model_key, notes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                person_id,
                person_code,
                full_name,
                department,
                status.as_str(),
                confidence,
                timestamp,
                date_str,
                time_str,
                snapshot_path,
                model_key,
                notes
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        Ok(AttendanceEvent {
            id,
            person_id,
            person_code: person_code.to_string(),
            full_name: full_name.to_string(),
            department: department.to_string(),
            status,
            confidence,
            timestamp,
            date_str,
            time_str,
            snapshot_path: snapshot_path.map(|s| s.to_string()),
            model_key: model_key.to_string(),
            notes: notes.to_string(),
        })
    }

    pub fn last_event_for_person_today(
        &self,
        person_id: i64,
        date_str: &str,
    ) -> Result<Option<(EventStatus, String)>> {
        let res = self.conn.query_row(
            "SELECT status, timestamp FROM attendance_events
             WHERE person_id = ?1 AND date_str = ?2
             ORDER BY id DESC LIMIT 1",
            params![person_id, date_str],
            |r| {
                let s: String = r.get(0)?;
                let ts: String = r.get(1)?;
                Ok((EventStatus::from_db(&s), ts))
            },
        );
        match res {
            Ok(v) => Ok(Some(v)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn has_checked_in_today(&self, person_id: i64, date_str: &str) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM attendance_events
             WHERE person_id = ?1 AND date_str = ?2 AND status IN ('EARLY-IN', 'CHECK-IN', 'LATE')",
            params![person_id, date_str],
            |r| r.get(0),
        )?;
        Ok(count > 0)
    }

    pub fn list_events_by_date(&self, date_str: &str, limit: usize) -> Result<Vec<AttendanceEvent>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, person_id, person_code, full_name, department, status, confidence,
                    timestamp, date_str, time_str, snapshot_path, model_key, notes
             FROM attendance_events
             WHERE date_str = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        self.map_events(&mut stmt, params![date_str, limit as i64])
    }

    pub fn list_all_events(&self, limit: usize) -> Result<Vec<AttendanceEvent>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, person_id, person_code, full_name, department, status, confidence,
                    timestamp, date_str, time_str, snapshot_path, model_key, notes
             FROM attendance_events
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        self.map_events(&mut stmt, params![limit as i64])
    }

    fn map_events(
        &self,
        stmt: &mut rusqlite::Statement<'_>,
        p: impl rusqlite::Params,
    ) -> Result<Vec<AttendanceEvent>> {
        let rows = stmt.query_map(p, |r| {
            let status_s: String = r.get(5)?;
            Ok(AttendanceEvent {
                id: r.get(0)?,
                person_id: r.get(1)?,
                person_code: r.get(2)?,
                full_name: r.get(3)?,
                department: r.get(4)?,
                status: EventStatus::from_db(&status_s),
                confidence: r.get(6)?,
                timestamp: r.get(7)?,
                date_str: r.get(8)?,
                time_str: r.get(9)?,
                snapshot_path: r.get(10)?,
                model_key: r.get(11)?,
                notes: r.get(12)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn today_stats(&self, date_str: &str) -> Result<TodayStats> {
        let total_enrolled: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM people", [], |r| r.get(0))?;
        let early_in_today: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT person_id) FROM attendance_events
             WHERE date_str = ?1 AND person_id IS NOT NULL AND status = 'EARLY-IN'",
            params![date_str],
            |r| r.get(0),
        )?;
        let present_today: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT person_id) FROM attendance_events
             WHERE date_str = ?1 AND person_id IS NOT NULL AND status IN ('EARLY-IN', 'CHECK-IN', 'LATE')",
            params![date_str],
            |r| r.get(0),
        )?;
        let late_today: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT person_id) FROM attendance_events
             WHERE date_str = ?1 AND person_id IS NOT NULL AND status = 'LATE'",
            params![date_str],
            |r| r.get(0),
        )?;
        let early_out_today: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT person_id) FROM attendance_events
             WHERE date_str = ?1 AND person_id IS NOT NULL AND status = 'EARLY-OUT'",
            params![date_str],
            |r| r.get(0),
        )?;
        let checked_out_today: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT person_id) FROM attendance_events
             WHERE date_str = ?1 AND person_id IS NOT NULL AND status IN ('EARLY-OUT', 'CHECK-OUT', 'OVERTIME')",
            params![date_str],
            |r| r.get(0),
        )?;
        let unknown_today: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM attendance_events
             WHERE date_str = ?1 AND status = 'UNKNOWN'",
            params![date_str],
            |r| r.get(0),
        )?;

        Ok(TodayStats {
            total_enrolled: total_enrolled as usize,
            early_in_today: early_in_today as usize,
            present_today: present_today as usize,
            late_today: late_today as usize,
            early_out_today: early_out_today as usize,
            checked_out_today: checked_out_today as usize,
            unknown_today: unknown_today as usize,
        })
    }

    pub fn compute_summaries(&self, default_in: &str, default_out: &str) -> Result<Vec<PersonSummary>> {
        let people = self.list_people("")?;
        let events = self.list_all_events(100_000)?;
        let mut by_code: HashMap<String, Vec<&AttendanceEvent>> = HashMap::new();
        for ev in &events {
            if ev.status != EventStatus::Unknown {
                by_code.entry(ev.person_code.clone()).or_default().push(ev);
            }
        }

        let mut summaries = Vec::new();
        for p in people {
            let list = by_code.get(&p.person_code).cloned().unwrap_or_default();
            let mut days: HashMap<&str, Vec<&AttendanceEvent>> = HashMap::new();
            for ev in &list {
                days.entry(ev.date_str.as_str()).or_default().push(ev);
            }

            let mut early_in_days = 0usize;
            let mut late_days = 0usize;
            let mut early_out_days = 0usize;
            let mut total_secs = 0i64;
            for (_day, mut day_evs) in days.clone() {
                day_evs.sort_by_key(|e| e.id);
                if day_evs.iter().any(|e| e.status == EventStatus::EarlyIn) {
                    early_in_days += 1;
                }
                if day_evs.iter().any(|e| e.status == EventStatus::Late) {
                    late_days += 1;
                }
                if day_evs.iter().any(|e| e.status == EventStatus::EarlyOut) {
                    early_out_days += 1;
                }
                let mut open_in: Option<chrono::NaiveDateTime> = None;
                for ev in day_evs {
                    if let Ok(dt) =
                        chrono::NaiveDateTime::parse_from_str(&ev.timestamp, "%Y-%m-%d %H:%M:%S")
                    {
                        if ev.status.is_entry() {
                            if open_in.is_none() {
                                open_in = Some(dt);
                            }
                        } else if ev.status.is_exit() {
                            if let Some(start) = open_in.take() {
                                let diff = (dt - start).num_seconds();
                                if diff > 0 {
                                    total_secs += diff;
                                }
                            }
                        }
                    }
                }
            }

            let first_seen = list
                .iter()
                .map(|e| e.timestamp.as_str())
                .min()
                .unwrap_or("-")
                .to_string();
            let last_seen = list
                .iter()
                .map(|e| e.timestamp.as_str())
                .max()
                .unwrap_or("-")
                .to_string();

            let shift_in = p.custom_in_time.as_deref().unwrap_or(default_in);
            let shift_out = p.custom_out_time.as_deref().unwrap_or(default_out);
            let shift_label = format!("{} - {}", shift_in, shift_out);

            summaries.push(PersonSummary {
                person_code: p.person_code,
                full_name: p.full_name,
                department: p.department,
                role: p.role,
                shift_label,
                days_present: days.len(),
                early_in_days,
                late_days,
                early_out_days,
                total_events: list.len(),
                first_seen,
                last_seen,
                total_hours: (total_secs as f64) / 3600.0,
            });
        }

        summaries.sort_by(|a, b| a.full_name.cmp(&b.full_name));
        Ok(summaries)
    }

    /// Returns monthly matrix mapping (person_code, day_of_month 1..=31) -> "E" / "P" / "L"
    pub fn monthly_matrix(&self, year: i32, month: u32) -> Result<HashMap<(String, u32), &'static str>> {
        let prefix = format!("{:04}-{:02}-", year, month);
        let mut stmt = self.conn.prepare(
            "SELECT person_code, date_str, status FROM attendance_events
             WHERE date_str LIKE ?1 AND status IN ('EARLY-IN', 'CHECK-IN', 'LATE') AND person_id IS NOT NULL",
        )?;
        let like_pat = format!("{}%", prefix);
        let rows = stmt.query_map(params![like_pat], |r| {
            let code: String = r.get(0)?;
            let date_s: String = r.get(1)?;
            let status_s: String = r.get(2)?;
            Ok((code, date_s, status_s))
        })?;
        let mut out: HashMap<(String, u32), &'static str> = HashMap::new();
        for row in rows {
            let (code, date_s, status_s) = row?;
            if let Ok(d) = NaiveDate::parse_from_str(&date_s, "%Y-%m-%d") {
                let day = d.format("%d").to_string().parse::<u32>().unwrap_or(0);
                if day >= 1 {
                    let entry = out.entry((code, day)).or_insert("P");
                    if status_s == "LATE" {
                        *entry = "L";
                    } else if status_s == "EARLY-IN" && *entry != "L" {
                        *entry = "E";
                    }
                }
            }
        }
        Ok(out)
    }
}

pub fn floats_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for f in v {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

pub fn bytes_to_floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn compute_centroid(embeddings: &[Vec<f32>]) -> Vec<f32> {
    if embeddings.is_empty() {
        return Vec::new();
    }
    let dim = embeddings[0].len();
    let mut centroid = vec![0.0f32; dim];
    let mut count = 0usize;
    for emb in embeddings {
        if emb.len() == dim {
            for (c, x) in centroid.iter_mut().zip(emb.iter()) {
                *c += *x;
            }
            count += 1;
        }
    }
    if count > 0 {
        for c in &mut centroid {
            *c /= count as f32;
        }
        l2_normalize(&mut centroid);
    }
    centroid
}
