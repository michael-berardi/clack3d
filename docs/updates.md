<!-- update-contract: v1 -->
# Updating Clack3D

Native Clack3D checks GitHub Releases anonymously for newer stable versions and notifies interactive terminal users when an update is available. WebAssembly (`wasm32`) builds compile update checks out completely as zero-network, zero-I/O no-ops.

## How update checks work

- **Endpoint:** `https://api.github.com/repos/michael-berardi/clack3d/releases/latest`
- **Request:** Anonymous HTTPS `GET` with `Accept: application/vnd.github+json` and fixed `User-Agent: clack3d-update-check` (4 s connect and request timeout, up to 3 redirects, 1 MiB response limit). No version, machine ID, or usage data is sent.
- **Frequency:** At most once per 24 hours (`86400` s cache TTL). Notices on `stderr` are also rate-limited to once per 24 hours per version.
- **Version matching:** Only stable `x.y.z` tags strictly newer than the running version trigger an update notice. Drafts, prereleases (`-...`), build metadata (`+...`), and unparseable tags are ignored.
- **Failure handling:** Network, HTTP, or parse failures are stored in `last_error` in the cache file and never printed during normal runs. Run `clack3d update --check` to inspect failures directly.
- **Notice placement:** Automatic notices are written only to `stderr` when `stderr` is a TTY, never to `stdout`.

## CLI commands

| Command | Behavior | Exit codes |
| --- | --- | --- |
| `clack3d update` | Forces a check against GitHub Releases and prints current → latest version, up to 8 lines (600 chars) of release notes, release URL, and upgrade instructions. | `0` up to date / update available / skipped / disabled; `1` check failed |
| `clack3d update --check` | Forces a check and reports whether an update is available. | `0` up to date / skipped / disabled; `10` update available; `1` check failed |
| `clack3d update --skip [VERSION]` | Suppresses notices for `VERSION` (stable `x.y.z`, optional leading `v`/`V`) or, when omitted, the latest known version. A newer release notifies again automatically. | `0` saved; `1` no known version or write failed; `2` invalid version |
| `clack3d update --auto on\|off\|status` | Enables, disables, or prints the opt-in automatic update preference (`off` by default; omitting the value defaults to `status`). | `0` ok; `1` write failed; `2` invalid argument |
| `clack3d update --help` (`-h`) | Prints update command usage. | `0` ok (`2` for unknown options) |

## Opting out

Update checks and notices are disabled automatically when any of the following is true:

- `stderr` is not a TTY (pipes, redirects, headless/scripted runs)
- `CLACK3D_NO_UPDATE_CHECK` is set to a truthy value (any non-empty value other than `0`, `false`, `no`, or `off`, case-insensitive; e.g. `CLACK3D_NO_UPDATE_CHECK=1`)
- `CI` is set to a truthy value (same truthy rules; e.g. `CI=1` or `CI=true`)
- `"check_enabled": false` is set in `~/.config/clack3d/update.json`
- Target architecture is `wasm32`

## Cache and state file

- **Path:** `~/.config/clack3d/update.json` (`%USERPROFILE%\.config\clack3d\update.json` on Windows), resolved from `HOME` (falling back to `USERPROFILE`).
- **Write safety:** Written to a temporary `.update.json.tmp.<unix_secs>` file in the same directory, set to mode `0600` on Unix, and renamed atomically over `update.json`.
- **Stored fields:** `last_checked_unix`, `latest_version`, `release_url`, `release_notes`, `last_error`, `skipped_version`, `last_notified_version`, `last_notified_unix`, `auto_update` (default `false`), and `check_enabled` (default `true`).
- **Cleanup:** Run `clack3d update --auto off` to turn off auto-update, or delete `~/.config/clack3d/update.json` to remove all cached state.

## Verifying and installing releases

Every GitHub Release ships `SHA256SUMS` covering the platform archives (such as `macos-arm64`, `linux-x86_64`, and `linux-arm64`):

```sh
shasum -a 256 -c SHA256SUMS --ignore-missing
```

Keep the previous binary alongside the install target (for example `<binary>.previous`) or rebuild from the prior Git tag if you need to roll back.
