// Clack3D — OSS Update-Contract v1 Helper (100% pure Clack, zero unsafe).
// Native CLI checks GitHub releases anonymously (<= 1/24h, 4s timeout, User-Agent: clack3d-update-check),
// caches state at ~/.config/clack3d/update.json (atomic write, 0600), and respects
// CLACK3D_NO_UPDATE_CHECK=1 and CI=1. Clean no-op stubs on wasm32 targets.

use serde::{Deserialize, Serialize};

pub const RELEASES_LATEST_URL: &str =
    "https://api.github.com/repos/michael-berardi/clack3d/releases/latest";
pub const USER_AGENT: &str = "clack3d-update-check";
pub const UPDATE_TIMEOUT_MS: u64 = 4000;
pub const UPDATE_CACHE_TTL_SECS: u64 = 86_400;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl SemVer {
    pub fn to_string_normalized(self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Parse a strict stable `x.y.z` semantic version (optional leading `v`/`V`).
/// Prereleases (`-alpha`, `-rc.1`), build metadata (`+...`), and malformed versions return `None`.
pub fn parse_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stripped = if let Some(rest) = trimmed.strip_prefix('v') {
        rest
    } else if let Some(rest) = trimmed.strip_prefix('V') {
        rest
    } else {
        trimmed
    };
    if stripped.contains('-') || stripped.contains('+') {
        return None;
    }
    let parts: Vec<&str> = stripped.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    let major = parse_strict_u64(parts[0])?;
    let minor = parse_strict_u64(parts[1])?;
    let patch = parse_strict_u64(parts[2])?;
    Some(SemVer { major, minor, patch })
}

fn parse_strict_u64(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    for ch in s.chars() {
        if !ch.is_ascii_digit() {
            return None;
        }
    }
    s.parse::<u64>().ok()
}

/// Return `true` iff both `current` and `candidate` parse as stable `x.y.z` releases
/// and `candidate` is strictly newer than `current`.
pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_semver(current), parse_semver(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => false,
    }
}

fn is_env_truthy(val: &str) -> bool {
    let v = val.trim().to_ascii_lowercase();
    !v.is_empty() && v != "0" && v != "false" && v != "no" && v != "off"
}

/// Pure env opt-out predicate for `CLACK3D_NO_UPDATE_CHECK` and `CI`.
pub fn is_check_disabled_by_env_values(no_update_env: Option<&str>, ci_env: Option<&str>) -> bool {
    if let Some(v) = no_update_env {
        if is_env_truthy(v) {
            return true;
        }
    }
    if let Some(v) = ci_env {
        if is_env_truthy(v) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UpdateStatus {
    UpToDate,
    UpdateAvailable,
    Skipped,
    Disabled,
    Failed,
}

#[derive(Clone, Debug)]
pub struct UpdateCheckResult {
    pub status: UpdateStatus,
    pub current_version: String,
    pub latest_version: Option<String>,
    pub release_url: Option<String>,
    pub release_notes: Option<String>,
    pub message: String,
    pub from_cache: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateCache {
    #[serde(default)]
    pub last_checked_unix: u64,
    #[serde(default)]
    pub latest_version: String,
    #[serde(default)]
    pub release_url: String,
    #[serde(default)]
    pub release_notes: String,
    #[serde(default)]
    pub last_error: String,
    #[serde(default)]
    pub skipped_version: String,
    #[serde(default)]
    pub last_notified_version: String,
    #[serde(default)]
    pub last_notified_unix: u64,
    #[serde(default)]
    pub auto_update: bool,
    #[serde(default = "default_check_enabled")]
    pub check_enabled: bool,
}

fn default_check_enabled() -> bool {
    true
}

impl UpdateCache {
    pub fn empty() -> UpdateCache {
        UpdateCache {
            last_checked_unix: 0,
            latest_version: String::new(),
            release_url: String::new(),
            release_notes: String::new(),
            last_error: String::new(),
            skipped_version: String::new(),
            last_notified_version: String::new(),
            last_notified_unix: 0,
            auto_update: false,
            check_enabled: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct GithubReleasePayload {
    #[serde(default)]
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
}

fn summarize_release_notes(body: &str, max_lines: usize, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count: usize = 0;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if count >= max_lines {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        if out.len() + line.len() > max_chars {
            let take = max_chars.saturating_sub(out.len());
            for ch in line.chars().take(take) {
                out.push(ch);
            }
            break;
        }
        out.push_str(line);
        count += 1;
    }
    out
}

/// Parse a GitHub `/releases/latest` JSON payload into `(normalized_version, html_url, notes_summary)`.
/// Rejects drafts, prereleases, and non-stable semver tags.
pub fn parse_github_release_json(body: &str) -> Result<(String, String, String), String> {
    let payload: GithubReleasePayload =
        serde_json::from_str(body).map_err(|e| format!("invalid release json: {}", e))?;
    if payload.draft {
        return Err("latest release is a draft".to_string());
    }
    if payload.prerelease {
        return Err("latest release is a prerelease".to_string());
    }
    let ver = match parse_semver(&payload.tag_name) {
        Some(v) => v.to_string_normalized(),
        None => {
            return Err(format!(
                "latest release tag '{}' is not a stable x.y.z version",
                payload.tag_name
            ))
        }
    };
    let notes = summarize_release_notes(&payload.body, 8, 600);
    Ok((ver, payload.html_url, notes))
}

pub fn should_use_cached_result(cache: &UpdateCache, now_unix: u64, force: bool) -> bool {
    if force || cache.last_checked_unix == 0 {
        return false;
    }
    now_unix.saturating_sub(cache.last_checked_unix) < UPDATE_CACHE_TTL_SECS
}

pub fn evaluate_cache_against_version(
    cache: &UpdateCache,
    current_version: &str,
    force: bool,
    from_cache: bool,
) -> UpdateCheckResult {
    if !cache.last_error.is_empty() && cache.latest_version.is_empty() {
        return UpdateCheckResult {
            status: UpdateStatus::Failed,
            current_version: current_version.to_string(),
            latest_version: None,
            release_url: None,
            release_notes: None,
            message: cache.last_error.clone(),
            from_cache,
        };
    }

    if !cache.latest_version.is_empty() && is_newer_version(current_version, &cache.latest_version) {
        let skipped = !force
            && !cache.skipped_version.is_empty()
            && cache.skipped_version == cache.latest_version;
        let url = if cache.release_url.is_empty() {
            None
        } else {
            Some(cache.release_url.clone())
        };
        let notes = if cache.release_notes.is_empty() {
            None
        } else {
            Some(cache.release_notes.clone())
        };
        if skipped {
            return UpdateCheckResult {
                status: UpdateStatus::Skipped,
                current_version: current_version.to_string(),
                latest_version: Some(cache.latest_version.clone()),
                release_url: url,
                release_notes: notes,
                message: format!("version {} skipped by user", cache.latest_version),
                from_cache,
            };
        }
        return UpdateCheckResult {
            status: UpdateStatus::UpdateAvailable,
            current_version: current_version.to_string(),
            latest_version: Some(cache.latest_version.clone()),
            release_url: url,
            release_notes: notes,
            message: format!(
                "clack3d {} available (you have {})",
                cache.latest_version, current_version
            ),
            from_cache,
        };
    }

    UpdateCheckResult {
        status: UpdateStatus::UpToDate,
        current_version: current_version.to_string(),
        latest_version: if cache.latest_version.is_empty() {
            None
        } else {
            Some(cache.latest_version.clone())
        },
        release_url: if cache.release_url.is_empty() {
            None
        } else {
            Some(cache.release_url.clone())
        },
        release_notes: None,
        message: format!("clack3d {} is up to date", current_version),
        from_cache,
    }
}

// =============================================================================
// Native Implementation (Network / Filesystem / Environment / CLI)
// =============================================================================

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;
    use std::env;
    use std::fs;
    use std::http;
    use std::io::IsTerminal;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    pub fn now_unix_secs() -> u64 {
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_secs(),
            Err(_) => 0,
        }
    }

    pub fn is_update_check_disabled() -> bool {
        let no_update = env::var("CLACK3D_NO_UPDATE_CHECK").ok();
        let ci = env::var("CI").ok();
        is_check_disabled_by_env_values(no_update.as_deref(), ci.as_deref())
    }

    pub fn update_cache_path() -> Option<PathBuf> {
        let home = env::var("HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| env::var("USERPROFILE").ok().filter(|s| !s.trim().is_empty()))?;
        let mut path = PathBuf::from(home);
        path.push(".config");
        path.push("clack3d");
        path.push("update.json");
        Some(path)
    }

    pub fn load_update_cache_from_path(path: &Path) -> UpdateCache {
        let content = match fs::read_to_string(path) {
            Ok(s) => s,
            Err(_) => return UpdateCache::empty(),
        };
        serde_json::from_str::<UpdateCache>(&content).unwrap_or_else(|_| UpdateCache::empty())
    }

    pub fn save_update_cache_to_path(path: &Path, cache: &UpdateCache) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create config dir: {}", e))?;
        }
        let encoded = serde_json::to_string_pretty(cache)
            .map_err(|e| format!("failed to serialize update cache: {}", e))?;
        let tmp_name = format!(".update.json.tmp.{}", now_unix_secs());
        let tmp_path = match path.parent() {
            Some(p) => p.join(tmp_name),
            None => PathBuf::from(tmp_name),
        };
        fs::write(&tmp_path, encoded)
            .map_err(|e| format!("failed to write update cache temp file: {}", e))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
        }

        fs::rename(&tmp_path, path)
            .map_err(|e| format!("failed to replace update cache atomically: {}", e))?;
        Ok(())
    }

    pub fn load_update_cache() -> UpdateCache {
        match update_cache_path() {
            Some(p) => load_update_cache_from_path(&p),
            None => UpdateCache::empty(),
        }
    }

    pub fn save_update_cache(cache: &UpdateCache) -> Result<(), String> {
        let path =
            update_cache_path().ok_or_else(|| "unable to resolve home directory".to_string())?;
        save_update_cache_to_path(&path, cache)
    }

    fn fetch_latest_release() -> Result<(String, String, String), String> {
        let headers = "{\"Accept\":\"application/vnd.github+json\"}";
        let options = format!(
            "{{\"user_agent\":\"{}\",\"timeout_ms\":{},\"connect_timeout_ms\":{},\"https_only\":true,\"redirects\":3,\"max_bytes\":1048576}}",
            USER_AGENT, UPDATE_TIMEOUT_MS, UPDATE_TIMEOUT_MS
        );
        let resp = http::send("GET", RELEASES_LATEST_URL.to_string(), headers, "", options);
        if !resp.ok {
            let reason = if !resp.error.is_empty() {
                resp.error
            } else if !resp.error_kind.is_empty() {
                resp.error_kind
            } else {
                "network request failed".to_string()
            };
            return Err(format!("update check network error: {}", reason));
        }
        if resp.status != 200 {
            return Err(format!("update check HTTP status {}", resp.status));
        }
        parse_github_release_json(&resp.body)
    }

    pub fn check_for_update_at_path(
        cache_path: Option<&Path>,
        current_version: &str,
        force: bool,
    ) -> UpdateCheckResult {
        if !force && is_update_check_disabled() {
            return UpdateCheckResult {
                status: UpdateStatus::Disabled,
                current_version: current_version.to_string(),
                latest_version: None,
                release_url: None,
                release_notes: None,
                message: "update checks disabled by environment".to_string(),
                from_cache: false,
            };
        }

        let mut cache = match cache_path {
            Some(p) => load_update_cache_from_path(p),
            None => load_update_cache(),
        };
        if !force && !cache.check_enabled {
            return UpdateCheckResult {
                status: UpdateStatus::Disabled,
                current_version: current_version.to_string(),
                latest_version: None,
                release_url: None,
                release_notes: None,
                message: "update checks disabled in config".to_string(),
                from_cache: true,
            };
        }

        let now = now_unix_secs();
        if should_use_cached_result(&cache, now, force) {
            return evaluate_cache_against_version(&cache, current_version, force, true);
        }

        cache.last_checked_unix = now;
        match fetch_latest_release() {
            Ok((latest_ver, html_url, notes)) => {
                cache.latest_version = latest_ver;
                cache.release_url = html_url;
                cache.release_notes = notes;
                cache.last_error.clear();
                match cache_path {
                    Some(p) => {
                        let _ = save_update_cache_to_path(p, &cache);
                    }
                    None => {
                        let _ = save_update_cache(&cache);
                    }
                }
                evaluate_cache_against_version(&cache, current_version, force, false)
            }
            Err(err) => {
                cache.last_error = err.clone();
                match cache_path {
                    Some(p) => {
                        let _ = save_update_cache_to_path(p, &cache);
                    }
                    None => {
                        let _ = save_update_cache(&cache);
                    }
                }
                UpdateCheckResult {
                    status: UpdateStatus::Failed,
                    current_version: current_version.to_string(),
                    latest_version: None,
                    release_url: None,
                    release_notes: None,
                    message: err,
                    from_cache: false,
                }
            }
        }
    }

    pub fn check_for_update(current_version: &str, force: bool) -> UpdateCheckResult {
        check_for_update_at_path(None, current_version, force)
    }

    pub fn maybe_print_update_notice(current_version: &str) {
        if is_update_check_disabled() || !std::io::stderr().is_terminal() {
            return;
        }
        let res = check_for_update(current_version, false);
        if res.status != UpdateStatus::UpdateAvailable {
            return;
        }
        let latest = match res.latest_version {
            Some(v) => v,
            None => return,
        };
        let mut cache = load_update_cache();
        let now = now_unix_secs();
        if cache.last_notified_version == latest
            && now.saturating_sub(cache.last_notified_unix) < UPDATE_CACHE_TTL_SECS
        {
            return;
        }
        cache.last_notified_version = latest.clone();
        cache.last_notified_unix = now;
        let _ = save_update_cache(&cache);

        eprintln!(
            "clack3d {} available (you have {}) · run: clack3d update",
            latest, current_version
        );
        eprintln!(
            "turn on automatic updates: clack3d update --auto on · skip: clack3d update --skip"
        );
    }

    fn print_usage() {
        println!("Usage: clack3d update [OPTIONS]");
        println!("  --check              Check for updates and exit (0 current, 10 available, 1 failed)");
        println!("  --skip [VERSION]     Skip notifications for the latest (or given) version");
        println!("  --auto on|off|status Configure or inspect opt-in automatic updates");
        println!("  --help               Show this help message");
    }

    pub fn handle_update_args_at_path(
        cache_path: Option<&Path>,
        args: &[String],
        current_version: &str,
    ) -> i32 {
        let effective_args = if !args.is_empty() && args[0] == "update" {
            &args[1..]
        } else {
            args
        };

        if effective_args.is_empty() {
            let res = check_for_update_at_path(cache_path, current_version, true);
            match res.status {
                UpdateStatus::UpdateAvailable => {
                    let latest = res.latest_version.unwrap_or_default();
                    println!("clack3d {} -> {} available", current_version, latest);
                    if let Some(notes) = res.release_notes {
                        if !notes.is_empty() {
                            println!("\n{}\n", notes);
                        }
                    }
                    if let Some(url) = res.release_url {
                        println!("Release: {}", url);
                    }
                    println!("Run your package manager or download the verified release archive to upgrade.");
                    return 0;
                }
                UpdateStatus::UpToDate => {
                    println!("clack3d {} is up to date.", current_version);
                    return 0;
                }
                UpdateStatus::Skipped => {
                    println!("{}", res.message);
                    return 0;
                }
                UpdateStatus::Disabled => {
                    println!("{}", res.message);
                    return 0;
                }
                UpdateStatus::Failed => {
                    eprintln!("update check failed: {}", res.message);
                    return 1;
                }
            }
        }

        let load_cache = || match cache_path {
            Some(p) => load_update_cache_from_path(p),
            None => load_update_cache(),
        };
        let save_cache = |c: &UpdateCache| match cache_path {
            Some(p) => save_update_cache_to_path(p, c),
            None => save_update_cache(c),
        };

        match effective_args[0].as_str() {
            "--help" | "-h" => {
                print_usage();
                0
            }
            "--check" => {
                let res = check_for_update_at_path(cache_path, current_version, true);
                match res.status {
                    UpdateStatus::UpToDate => {
                        println!("clack3d {} is up to date.", current_version);
                        0
                    }
                    UpdateStatus::UpdateAvailable => {
                        let latest = res.latest_version.unwrap_or_default();
                        println!("clack3d {} available (you have {}).", latest, current_version);
                        if let Some(url) = res.release_url {
                            println!("Release: {}", url);
                        }
                        10
                    }
                    UpdateStatus::Skipped => {
                        println!("{}", res.message);
                        0
                    }
                    UpdateStatus::Disabled => {
                        println!("{}", res.message);
                        0
                    }
                    UpdateStatus::Failed => {
                        eprintln!("update check failed: {}", res.message);
                        1
                    }
                }
            }
            "--skip" => {
                let mut cache = load_cache();
                let target = if effective_args.len() >= 2 {
                    match parse_semver(&effective_args[1]) {
                        Some(v) => v.to_string_normalized(),
                        None => {
                            eprintln!("invalid version for --skip: '{}'", effective_args[1]);
                            return 2;
                        }
                    }
                } else if !cache.latest_version.is_empty() {
                    cache.latest_version.clone()
                } else {
                    let res = check_for_update_at_path(cache_path, current_version, true);
                    match res.latest_version {
                        Some(v) => v,
                        None => {
                            eprintln!("no newer version known to skip ({})", res.message);
                            return 1;
                        }
                    }
                };
                cache.skipped_version = target.clone();
                if let Err(e) = save_cache(&cache) {
                    eprintln!("failed to save skip preference: {}", e);
                    return 1;
                }
                println!("Skipped clack3d {} update notices.", target);
                0
            }
            "--auto" => {
                let mode = if effective_args.len() >= 2 {
                    effective_args[1].as_str()
                } else {
                    "status"
                };
                let mut cache = load_cache();
                match mode {
                    "on" => {
                        cache.auto_update = true;
                        if let Err(e) = save_cache(&cache) {
                            eprintln!("failed to save auto-update preference: {}", e);
                            return 1;
                        }
                        println!("auto-update: on");
                        0
                    }
                    "off" => {
                        cache.auto_update = false;
                        if let Err(e) = save_cache(&cache) {
                            eprintln!("failed to save auto-update preference: {}", e);
                            return 1;
                        }
                        println!("auto-update: off");
                        0
                    }
                    "status" => {
                        println!("auto-update: {}", if cache.auto_update { "on" } else { "off" });
                        0
                    }
                    other => {
                        eprintln!("invalid --auto argument '{}' (expected on|off|status)", other);
                        2
                    }
                }
            }
            other => {
                eprintln!("unknown update option '{}'", other);
                print_usage();
                2
            }
        }
    }

    pub fn handle_update_args(args: &[String], current_version: &str) -> i32 {
        handle_update_args_at_path(None, args, current_version)
    }
}

// =============================================================================
// Public API Forwarding (Native vs WASM32)
// =============================================================================

#[cfg(not(target_arch = "wasm32"))]
pub fn is_update_check_disabled() -> bool {
    native::is_update_check_disabled()
}

#[cfg(target_arch = "wasm32")]
pub fn is_update_check_disabled() -> bool {
    true
}

#[cfg(not(target_arch = "wasm32"))]
pub fn check_for_update(current_version: &str, force: bool) -> UpdateCheckResult {
    native::check_for_update(current_version, force)
}

#[cfg(target_arch = "wasm32")]
pub fn check_for_update(current_version: &str, _force: bool) -> UpdateCheckResult {
    UpdateCheckResult {
        status: UpdateStatus::Disabled,
        current_version: current_version.to_string(),
        latest_version: None,
        release_url: None,
        release_notes: None,
        message: "update checks are unavailable on wasm32".to_string(),
        from_cache: false,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub fn maybe_print_update_notice(current_version: &str) {
    native::maybe_print_update_notice(current_version);
}

#[cfg(target_arch = "wasm32")]
pub fn maybe_print_update_notice(_current_version: &str) {}

#[cfg(not(target_arch = "wasm32"))]
pub fn handle_update_args(args: &[String], current_version: &str) -> i32 {
    native::handle_update_args(args, current_version)
}

#[cfg(target_arch = "wasm32")]
pub fn handle_update_args(_args: &[String], _current_version: &str) -> i32 {
    0
}

// =============================================================================
// Unit Tests (zero live network calls)
// =============================================================================

#[test]
fn test_semver_parse_and_compare() {
    assert_eq!(
        parse_semver("0.1.0"),
        Some(SemVer { major: 0, minor: 1, patch: 0 })
    );
    assert_eq!(
        parse_semver("v1.12.3"),
        Some(SemVer { major: 1, minor: 12, patch: 3 })
    );
    assert_eq!(
        parse_semver("  V2.0.5  "),
        Some(SemVer { major: 2, minor: 0, patch: 5 })
    );

    // Prereleases, build metadata, and malformed strings are rejected
    assert_eq!(parse_semver("1.0.0-alpha.1"), None);
    assert_eq!(parse_semver("1.0.0+build.9"), None);
    assert_eq!(parse_semver("1.0"), None);
    assert_eq!(parse_semver("1.0.0.0"), None);
    assert_eq!(parse_semver("v1.x.0"), None);
    assert_eq!(parse_semver(""), None);

    // Ordering
    assert!(is_newer_version("0.1.0", "0.2.0"));
    assert!(is_newer_version("0.1.9", "0.2.0"));
    assert!(is_newer_version("0.9.9", "1.0.0"));
    assert!(is_newer_version("0.1.0", "v0.2.0"));
    assert!(!is_newer_version("0.2.0", "0.2.0"));
    assert!(!is_newer_version("0.2.0", "0.1.9"));
    assert!(!is_newer_version("0.1.0", "0.2.0-rc.1"));
    assert!(!is_newer_version("0.1.0", "invalid"));
    assert!(!is_newer_version("invalid", "0.2.0"));
}

#[test]
fn test_opt_out_env_logic() {
    // Default (neither set) -> enabled
    assert!(!is_check_disabled_by_env_values(None, None));
    assert!(!is_check_disabled_by_env_values(Some(""), Some("")));
    assert!(!is_check_disabled_by_env_values(Some("0"), Some("0")));
    assert!(!is_check_disabled_by_env_values(Some("false"), Some("FALSE")));
    assert!(!is_check_disabled_by_env_values(Some("off"), Some("no")));

    // CLACK3D_NO_UPDATE_CHECK=1 disables
    assert!(is_check_disabled_by_env_values(Some("1"), None));
    assert!(is_check_disabled_by_env_values(Some("true"), None));
    assert!(is_check_disabled_by_env_values(Some("yes"), None));

    // CI=1 / CI=true disables
    assert!(is_check_disabled_by_env_values(None, Some("1")));
    assert!(is_check_disabled_by_env_values(None, Some("true")));
    assert!(is_check_disabled_by_env_values(Some("0"), Some("1")));
    assert!(is_check_disabled_by_env_values(Some("1"), Some("1")));
}

#[test]
fn test_github_release_json_and_cache_eval() {
    let ok_json = r#"{
        "tag_name": "v0.3.0",
        "html_url": "https://github.com/michael-berardi/clack3d/releases/tag/v0.3.0",
        "body": "Faster island solver\nAdded C/WASM ABI\n",
        "draft": false,
        "prerelease": false
    }"#;
    let parsed = parse_github_release_json(ok_json).unwrap();
    assert_eq!(parsed.0, "0.3.0");
    assert_eq!(
        parsed.1,
        "https://github.com/michael-berardi/clack3d/releases/tag/v0.3.0"
    );
    assert!(parsed.2.contains("Faster island solver"));

    let draft_json = r#"{"tag_name":"v0.4.0","draft":true,"prerelease":false}"#;
    assert!(parse_github_release_json(draft_json).is_err());

    let pre_json = r#"{"tag_name":"v0.4.0","draft":false,"prerelease":true}"#;
    assert!(parse_github_release_json(pre_json).is_err());

    let bad_tag_json = r#"{"tag_name":"v0.4.0-rc.1","draft":false,"prerelease":false}"#;
    assert!(parse_github_release_json(bad_tag_json).is_err());

    // Cache TTL and skip evaluation
    let mut cache = UpdateCache::empty();
    assert!(!should_use_cached_result(&cache, 100_000, false));
    cache.last_checked_unix = 100_000;
    assert!(should_use_cached_result(&cache, 100_000 + 3600, false));
    assert!(!should_use_cached_result(&cache, 100_000 + UPDATE_CACHE_TTL_SECS, false));
    assert!(!should_use_cached_result(&cache, 100_000 + 60, true));

    cache.latest_version = "0.3.0".to_string();
    cache.release_url = "https://github.com/michael-berardi/clack3d/releases/tag/v0.3.0".to_string();
    let avail = evaluate_cache_against_version(&cache, "0.1.0", false, true);
    assert_eq!(avail.status, UpdateStatus::UpdateAvailable);
    assert_eq!(avail.latest_version, Some("0.3.0".to_string()));

    cache.skipped_version = "0.3.0".to_string();
    let skipped = evaluate_cache_against_version(&cache, "0.1.0", false, true);
    assert_eq!(skipped.status, UpdateStatus::Skipped);

    // A newer release overrides an older skipped version
    cache.latest_version = "0.4.0".to_string();
    let newer_again = evaluate_cache_against_version(&cache, "0.1.0", false, true);
    assert_eq!(newer_again.status, UpdateStatus::UpdateAvailable);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_cli_update_args_and_cache_persistence() {
    let dir = std::env::temp_dir().join(format!(
        "clack3d-update-test-{}",
        native::now_unix_secs()
    ));
    let cache_file = dir.join("update.json");

    // --help and unknown flags
    assert_eq!(
        native::handle_update_args_at_path(Some(&cache_file), &["--help".to_string()], "0.1.0"),
        0
    );
    assert_eq!(
        native::handle_update_args_at_path(Some(&cache_file), &["--bogus".to_string()], "0.1.0"),
        2
    );

    // --auto on / status / off + invalid arg
    assert_eq!(
        native::handle_update_args_at_path(
            Some(&cache_file),
            &["--auto".to_string(), "on".to_string()],
            "0.1.0"
        ),
        0
    );
    assert!(native::load_update_cache_from_path(&cache_file).auto_update);

    assert_eq!(
        native::handle_update_args_at_path(
            Some(&cache_file),
            &["--auto".to_string(), "status".to_string()],
            "0.1.0"
        ),
        0
    );

    assert_eq!(
        native::handle_update_args_at_path(
            Some(&cache_file),
            &["--auto".to_string(), "off".to_string()],
            "0.1.0"
        ),
        0
    );
    assert!(!native::load_update_cache_from_path(&cache_file).auto_update);

    assert_eq!(
        native::handle_update_args_at_path(
            Some(&cache_file),
            &["--auto".to_string(), "invalid".to_string()],
            "0.1.0"
        ),
        2
    );

    // --skip <version> persists normalized semver without network
    assert_eq!(
        native::handle_update_args_at_path(
            Some(&cache_file),
            &["--skip".to_string(), "v0.5.0".to_string()],
            "0.1.0"
        ),
        0
    );
    assert_eq!(
        native::load_update_cache_from_path(&cache_file).skipped_version,
        "0.5.0"
    );

    // Invalid --skip version returns 2
    assert_eq!(
        native::handle_update_args_at_path(
            Some(&cache_file),
            &["--skip".to_string(), "not-a-semver".to_string()],
            "0.1.0"
        ),
        2
    );

    // Cleanup temp test directory
    let _ = std::fs::remove_dir_all(&dir);
}
