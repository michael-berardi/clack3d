# Privacy

Clack3D runs locally. It collects no telemetry, requires no account, generates no machine or user identifier, and never uploads scene data, simulation state, or crash reports.

## Network requests

- **Library and WebAssembly (`wasm32`) builds:** Zero network requests and zero filesystem I/O. Update checks are compiled out as no-ops on `wasm32`.
- **Native CLI (`clack3d`):** At most one anonymous HTTPS `GET` request per 24 hours to `https://api.github.com/repos/michael-berardi/clack3d/releases/latest` (4-second timeout, `Accept: application/vnd.github+json`, fixed `User-Agent: clack3d-update-check`) to check whether a newer stable `x.y.z` release is published.

The request sends no installed version, OS or hardware fingerprint, usage data, identifier, or authentication header. GitHub receives standard transport metadata (your IP address and the fixed `User-Agent` string).

Automatic update checks are off when:
- `stderr` is not a TTY
- `CI` is set to a truthy value (for example `CI=1` or `CI=true`)
- `CLACK3D_NO_UPDATE_CHECK` is set to a truthy value (for example `CLACK3D_NO_UPDATE_CHECK=1`)
- `check_enabled` is set to `false` in `~/.config/clack3d/update.json`

## Local state

The native update checker stores one JSON file at `~/.config/clack3d/update.json` (`%USERPROFILE%\.config\clack3d\update.json` on Windows), written atomically with mode `0600` on Unix. It holds only the last check timestamp, cached latest release metadata, last error string, skipped version, last notification timestamp, and your `auto_update` / `check_enabled` preferences.

Delete `~/.config/clack3d/update.json` to clear all local state. See [`docs/updates.md`](docs/updates.md) for full details.
