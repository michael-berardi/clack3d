# Security Policy

## Supported versions

Security fixes are released on the latest `0.1.x` release line (`v0.1.0`).

## Reporting a vulnerability

Report security issues privately by opening a GitHub Security Advisory:

<https://github.com/michael-berardi/clack3d/security/advisories/new>

Include:
- Affected Clack3D version and target platform (for example `macos-arm64`, `linux-x86_64`, `linux-arm64`, or `wasm32`)
- Minimal reproduction steps or input payload
- Expected vs. observed behavior and impact

Do not open public issues for undisclosed vulnerabilities.

## Scope

The core library and binary enforce `#![forbid(unsafe_code)]`. Relevant security reports include:

- Memory-safety, handle-table, or bounds issues across the flat C ABI / WebAssembly bindings (`src/c_api.cl`)
- Unhandled panics, infinite loops, or unbounded resource consumption when loading untrusted geometry (convex hulls, triangle meshes, heightfields, fracture inputs)
- Non-deterministic state divergence affecting lockstep or verification workloads
- Update-check transport validation or release archive integrity issues

## Release verification

Every official release publishes a `SHA256SUMS` file covering its release archives. Verify the archive checksum against `SHA256SUMS` before installing or replacing an existing binary.
