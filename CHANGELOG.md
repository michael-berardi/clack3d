# Changelog

All notable changes to Clack3D are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.2] - 2027-01-02

- Rebuilt and verified on Clack 0.12.1 (native binary, C ABI static/shared libraries, and WebAssembly + JS bundle); no physics engine or CLI behavior changes.

## [0.2.1] - 2027-01-02

- Rebuilt and verified on Clack 0.11.0 (native binary, C ABI static/shared libraries, and WebAssembly + JS bundle); no physics engine or CLI behavior changes.

## [0.2.0] - 2027-01-01

Major performance and architecture overhaul — **1.6x–3.8x faster** than v0.1.1 across all 7 benchmark scenes while keeping `#![forbid(unsafe_code)]`, zero external runtime dependencies, and verified 7/7 bit-exact `1T == 6T == 12T` determinism.

### Performance & Engine Architecture

- **Zero-allocation POD hot paths (`src/math.cl`, `src/shapes.cl`, `src/narrowphase.cl`, `src/solver.cl`, `src/world.cl`):** Eliminated all fixed-size `[T; N]` arrays and `Vec`-owning struct clones across hot structs and functions; promoted `F4` 4-wide NEON vector ops to `src/math.cl`; added flat POD face arrays and Morton-sorted single-`Vec` 4-wide SoA blocks (`v4`/`f4`) on `ConvexHull`.
- **4-wide NEON Dynamic BVH4 & `FastPairSet` broadphase (`src/broadphase.cl`, `src/world.cl`):** Replaced spatial-hash broadphase with flat 4-wide `DynBvh4` (`DynLeaf4` 4-wide NEON leaf overlap testing, O(N) bottom-up refit, throttled midpoint rebuild), deterministic work-stealing `DynBvhSteal` queries with parallel read-only `FastPairSet` duplicate culling (cutting dense-pile candidate traffic by >600x), dense `live_contacts` with O(1) swap-remove, and parallel fused `ValRange` contact validation + tight-AABB filtering.
- **2D local-frame clipping, cached-axis-first hull SAT, and O(1) trimesh grid (`src/shapes.cl`, `src/narrowphase.cl`, `src/world.cl`):**
  - Exact 2D local-frame `(u, v, w)` polygon clipping in both `collide_box_box` and `collide_hull_hull_clip_ref`.
  - Bounding-sphere + cached-separating-axis-first early rejects on `ConvexHull` (`7.7 ns` separated) and NEON `compute_aabb_w4`.
  - General 2D uniform spatial acceleration grid on `TriangleMesh` with 4-wide BVH4 fallback, analytical `Cylinder` colliders, zero-clone `hull_geos` parallel dispatch for `mesh`-vs-`hull` and `prim`-vs-`hull`, and deduplicated `Manifold::push_point_dedup` preserving 4-corner coplanar stability on flat triangulated terrain.
  - Deterministic flat-buffer work-stealing narrowphase (`NarrowSteal`).
- **TGS-Soft NEON solver & zero-alloc `SlabRunFull` (`src/solver.cl`, `src/world.cl`):**
  - Compact 64-byte power-of-2 `BodyState`, split branchless 1-point (`Push1W4`, 352 B) vs 4-point (`PushW4`, 1,072 B) NEON `.4s` kernels (93.8%–100% `.4s` vectorization), 100% 4-lane multi-island SIMD packing across disjoint islands, 4-wide Duff ONB tangent basis, direct 4-wide NEON spherical joint packing, rolling-cone sticking fast path, and exact-order 16-FID warm-start fast path.
  - Single-dispatch `SlabRunFull` with reusable zero-allocation seam exchange buffers and adaptive `std::hint::spin_loop()` `PersistentPool`, plus static pure-joint island/slab caching (`joint_isl_valid` / `jslab_cache_valid`) with proper invalidation on joint break/topology change.
- **Verified interleaved 1:1 benchmarks vs. stock C17 Box3D (Apple M5 Max, 60 Hz, 4 substeps, min of 3 repeats):**
  - **1T (5/7 wins, 1.22x geomean faster):** `joint_grid` **191.87 ms** (2.40x), `mesh_drop` **644.53 ms** (1.32x), `sleep` **277.62 ms** (1.25x), `many_pyramids` **645.55 ms** (1.18x), `buoyancy` **811.41 ms** (1.13x), `large_pyramid` 798.18 ms (0.90x), `convex_pile` 3,277.84 ms (0.89x).
  - **6T (4/7 wins, 1.06x geomean faster):** `joint_grid` **76.03 ms** (1.62x), `sleep` **145.85 ms** (1.19x), `buoyancy` **407.74 ms** (1.17x), `mesh_drop` **222.19 ms** (1.05x).
  - **12T (3/7 wins, 1.01x geomean):** `buoyancy` **365.55 ms** (1.37x), `sleep` **128.85 ms** (1.32x), `joint_grid` **74.28 ms** (1.29x), `convex_pile` 742.84 ms vs 730.79 ms (0.98x).
  - **Tests & integration:** `27/27` Clack3D unit tests pass, `clack3d verify` 7/7 bit-exact `1T == 6T == 12T` with `0` tunneling, Castles of Sand (`293/293` tests pass).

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
