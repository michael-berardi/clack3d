# Changelog

All notable changes to Clack3D are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2027-01-01

### Fixed

- **Zero-tunneling trimesh narrowphase (`src/narrowphase.cl`):** Fixed box-vs-triangle-mesh contact generation and speculative penetration handling so 0 of 10,000 spinning boxes tunnel through the `±0.5 m` wave terrain (`mesh_drop_int`: `min_y = -0.4398`, `below_terrain = 0 [PASS]`).
- **1:1 Box3D benchmark parity (`src/bench_scenes.cl`):** Matched `buoyancy` (sleep OFF, `hw = 30`, sloshing water plane `density = 2.0`, `drag = 4.0 / 4.0`, 5 shape classes: sphere, capsule, box, cylinder, 4 convex rocks), `convex_pile` (32-point hull, `amp = 2.0`), and `sleep` (`sleep threshold = 1.0`) 1:1 against stock Box3D and refreshed all back-to-back M5 Max measurements in `README.md` and `docs/BENCHMARKS.md`.
- **Mixed-shape parallel narrowphase determinism (`src/narrowphase.cl`, `src/world.cl`):** Fixed canonical ordering in mixed-shape parallel narrowphase dispatch so all 7/7 benchmark scenes produce bit-exact `1T == 6T == 12T` state hashes.
- **Release checksum asset name (`README.md`, release packaging):** Standardized release checksum verification documentation on `SHA256SUMS` (matching the published release asset name).
- **WebAssembly target config (`clack.toml`):** Fixed `wasm32-unknown-unknown` build configuration in `clack.toml`.

## [0.1.0] - 2027-01-01

Initial release of Clack3D, a pure Clack (`#![forbid(unsafe_code)]`) 3D physics engine targeting native platforms (`macos-arm64`, `linux-x86_64`, `linux-arm64`) and WebAssembly (`wasm32`).

### Added

- **Core world and math (`src/world.cl`, `src/handle.cl`, `src/math.cl`):** Generational `BodyId`/`ShapeId`/`JointId` handles with collision filter masks, multi-shape compound bodies with exact mass and inertia tensor computation, 3D linear algebra, Morton encoding, deterministic PRNG, and persistent zero-spawn worker pool.
- **Collision shapes and broadphase (`src/shapes.cl`, `src/broadphase.cl`):** Sphere, Box, Capsule, 3D Quickhull ConvexHull, internal-edge-welded BVH TriangleMesh, O(1) HeightField, and baked compounds; hybrid static SAH BVH + dynamic O(N) 3D spatial hash grid broadphase with filter-bitmask pruning.
- **Narrowphase and CCD (`src/narrowphase.cl`):** Zero-heap-allocation analytical, SAT/clip, and GJK narrowphase across all shape types, speculative contacts, and linear+angular TOI continuous collision detection.
- **Deterministic TGS-Soft solver (`src/solver.cl`):** 4-wide auto-vectorized SIMD solver with split push/friction streams, zero-mass lane padding for bit-exact single-thread and multi-thread determinism, O(1) bitmask greedy graph coloring, precomputed 3×3 block spherical joint effective mass, island-first parallel execution, deterministic spatial-slab giant-island decomposition, and compact 52-byte warm-start cache.
- **Joint suite (`src/joints.cl`):** 14 constraint joint types with soft springs, limits, motors, impulse readback, and automatic breakable force/torque thresholds.
- **Gameplay physics modules (`src/character.cl`, `src/vehicle.cl`, `src/ragdoll.cl`, `src/fracture.cl`, `src/soft.cl`):**
  - Swept capsule character controller with iterative plane projection, slope limits, stair step-up, ground snapping, moving-platform velocity inheritance, and dynamic push impulses.
  - N-wheel raycast vehicle controller with Ackermann steering, anti-roll bars, simplified Pacejka tire forces, implicit wheel spin integration, and automatic/manual transmission.
  - Articulated humanoid ragdoll builder with self-collision filtering, optional PD pose controller, and breakable limbs.
  - 3D Voronoi convex fracture via exact polyhedron half-space clipping (Concrete, Masonry, Timber, Glass, Steel profiles) and structural support graph.
  - Two-way coupled XPBD soft bodies (`SoftRope` and `SoftCloth`) with aerodynamic wind and rigid-body impulse feedback.
- **C ABI / WebAssembly bindings and benchmark CLI (`src/c_api.cl`, `src/bench_scenes.cl`, `src/main.cl`):** Safe handle-table C ABI / `wasm32` bindings and 7-scene 60 Hz / 4-substep benchmark runner (`large_pyramid`, `many_pyramids`, `joint_grid`, `sleep`, `mesh_drop`, `buoyancy`, `convex_pile`).
- **Update helper and documentation (`src/update.cl`, `docs/updates.md`, `PRIVACY.md`, `SECURITY.md`, `LICENSE`):** Update-contract v1 helper with anonymous 24-hour GitHub Releases checks, `CLACK3D_NO_UPDATE_CHECK`/`CI` opt-out, atomic `0600` cache persistence at `~/.config/clack3d/update.json`, and `wasm32` no-op stubs.
