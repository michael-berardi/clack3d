# Clack3D 0.1.1 Benchmarks

Back-to-back, 1:1-matched head-to-head benchmark report comparing Clack3D 0.1.1 against stock C17 Box3D (`erincatto/box3d`) on identical 3D physics scenes, plus physical accuracy validation and apples-to-apples WebAssembly + JS bundle footprint against Rapier 0.21.

## Test Environment

| Property | Value |
|---|---|
| Machine | Apple M5 Max (18 cores: 6 Super + 12 Performance) |
| Memory | 36 GB unified memory |
| Operating system | macOS 27.0.1, Apple Silicon (`macos-arm64`) |
| Compiler / Toolchain | AppleClang 21.0.0 (`-O3`), Clack Release build (`-O3 -fno-math-errno`) |
| Simulation settings | Fixed 60 Hz (`dt = 1/60 s`), 4 substeps per step, gravity `(0, -10, 0)` |
| Timing metric | Minimum total wall-clock time (ms) across 2 repeats |

### Stock Baseline Disclosure

- **Stock Box3D**: Upstream `erincatto/box3d` built in `Release` mode with default NEON SIMD (`width = 4`), unchanged solver parameters, and upstream benchmark scene definitions. No forks, patches, or scene simplifications were applied.
- **Clack3D 0.1.1**: Pure Clack (`#![forbid(unsafe_code)]`), 4-wide `F4` NEON SIMD math and solver batches, matched 1:1 to Box3D's scene geometry, body counts, sleep thresholds, sloshing buoyancy fluid model, convex hull vertex counts/amplitudes, step counts, and 4-substep configuration (`src/bench_scenes.cl`).
- **Rapier 0.21 (WASM + JS bundle comparison)**: Stock published Rapier 0.21 WebAssembly + JS glue bundle size (`3.52 MB`) compared apples-to-apples against Clack3D 0.1.1 `make wasm` output (`357,290 B` `clack3d.wasm` + `14,338 B` `clack3d.js` = `371,628 B` / `372 KB` total, `138 KB` gzipped tar.gz). Note on API surface scope: Clack3D's C ABI / WebAssembly surface currently exposes 30 functions covering box, sphere, and capsule shapes and 3 joint types (spherical, revolute, distance), whereas the full native Clack library adds all 14 joint types, character controller, vehicle controller, ragdoll builder, 3D Voronoi fracture + support graph, XPBD soft ropes/cloth, live HeightField craters, and deterministic snapshots.

## Benchmark Scenes

1. **`large_pyramid`**: 100-base 2D-plane pyramid of 5,050 dynamic boxes on a static ground box (5,051 bodies), 200 steps, sleep disabled.
2. **`many_pyramids`**: 14x14 grid of 10-base pyramids (10,780 dynamic boxes + ground = 10,781 bodies), 100 steps, sleep disabled.
3. **`joint_grid`**: 100x100 lattice of spheres (10,000 bodies, 19,800 spherical joints, self-collision disabled), 100 steps, sleep disabled.
4. **`sleep`**: 10 pyramids of base 20 (2,100 dynamic boxes + ground = 2,101 bodies), 300 steps, sleep enabled (`sleep threshold = 1.0`).
5. **`mesh_drop`**: 120x120 wave triangle terrain mesh (`±0.5 m` amplitude) with 10,000 spinning falling dynamic boxes (10,001 bodies), 170 steps, zero tunneling verified.
6. **`buoyancy`**: 5-wall tank (`hw = 30`) with sloshing water plane (`density = 2.0`, `drag = 4.0 / 4.0`), sleep OFF, and 4,000 dynamic bodies across 5 shape classes (sphere, capsule, box, cylinder, and 4 convex rocks; 4,001 total bodies), 600 steps.
7. **`convex_pile`**: 8x8x80 column of 5,120 dynamic 32-point convex hulls (`amp = 2.0`) collapsing onto a static floor (5,121 bodies), 500 steps.

## Head-to-Head Results

### Single-Threaded (1T)

| Scene | Bodies | Steps | Clack3D 1T (ms) | Box3D 1T (ms) | Clack3D vs Box3D |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 5,051 | 200 | 1,337.44 | 739.50 | 0.55x (Box3D 1.81x faster) |
| `many_pyramids` | 10,781 | 100 | 1,084.60 | 791.86 | 0.73x (Box3D 1.37x faster) |
| `joint_grid` | 10,000 | 100 | **311.33** | 476.42 | **1.53x faster** |
| `sleep` | 2,101 | 300 | 512.26 | 359.09 | 0.70x (Box3D 1.43x faster) |
| `mesh_drop` | 10,001 | 170 | 1,184.43 | 883.08 | 0.75x (Box3D 1.34x faster) |
| `buoyancy` | 4,001 | 600 | 2,029.90 | 937.48 | 0.46x (Box3D 2.17x faster) |
| `convex_pile` | 5,121 | 500 | 5,428.02 | 2,792.79 | 0.51x (Box3D 1.94x faster) |

### Six Threads (6T — 6 Super Cores)

| Scene | Bodies | Steps | Clack3D 6T (ms) | Box3D 6T (ms) | Clack3D vs Box3D |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 5,051 | 200 | 665.74 | 153.05 | 0.23x (Box3D 4.35x faster) |
| `many_pyramids` | 10,781 | 100 | 423.31 | 135.17 | 0.32x (Box3D 3.13x faster) |
| `joint_grid` | 10,000 | 100 | 174.17 | 97.75 | 0.56x (Box3D 1.78x faster) |
| `sleep` | 2,101 | 300 | 210.70 | 102.81 | 0.49x (Box3D 2.05x faster) |
| `mesh_drop` | 10,001 | 170 | 395.80 | 181.71 | 0.46x (Box3D 2.18x faster) |
| `buoyancy` | 4,001 | 600 | 1,180.57 | 432.71 | 0.37x (Box3D 2.73x faster) |
| `convex_pile` | 5,121 | 500 | 2,967.77 | 684.73 | 0.23x (Box3D 4.33x faster) |

### Twelve Threads (12T — Super + Performance Cores)

| Scene | Bodies | Steps | Clack3D 12T (ms) | Box3D 12T (ms) | Clack3D vs Box3D |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 5,051 | 200 | 637.68 | 173.41 | 0.27x (Box3D 3.68x faster) |
| `many_pyramids` | 10,781 | 100 | 358.26 | 122.60 | 0.34x (Box3D 2.92x faster) |
| `joint_grid` | 10,000 | 100 | 169.81 | 91.66 | 0.54x (Box3D 1.85x faster) |
| `sleep` | 2,101 | 300 | **194.72** | 217.37 | **1.12x faster** |
| `mesh_drop` | 10,001 | 170 | 355.76 | 176.98 | 0.50x (Box3D 2.01x faster) |
| `buoyancy` | 4,001 | 600 | 1,121.22 | 481.68 | 0.43x (Box3D 2.33x faster) |
| `convex_pile` | 5,121 | 500 | 2,807.39 | 647.55 | 0.23x (Box3D 4.34x faster) |

### Final-Step Contact / Joint Counts and Per-Step Averages

| Scene | Clack3D Contacts / Joints | Box3D Contacts / Joints | Clack3D 1T ms/step | Clack3D 6T ms/step | Clack3D 12T ms/step |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 14,881 contacts | 14,950 contacts | 6.687 | 3.329 | 3.188 |
| `many_pyramids` | 28,420 contacts | 28,420 contacts | 10.846 | 4.233 | 3.583 |
| `joint_grid` | 19,800 joints | 19,800 joints | 3.113 | 1.742 | 1.698 |
| `sleep` | 5,900 contacts | 5,890 contacts | 1.708 | 0.702 | 0.649 |
| `mesh_drop` | 5,079 contacts | 10,000 contacts | 6.967 | 2.328 | 2.093 |
| `buoyancy` | 3,863 contacts | 5,988 contacts | 3.383 | 1.968 | 1.869 |
| `convex_pile` | 3,842 contacts | 51,063 contacts | 10.856 | 5.936 | 5.615 |

*Note on reported contact counts*: Clack3D reports active contact manifolds at the final step (`world.contact_count()`), while Box3D reports total contact pairs/points including resting manifold slots across mesh triangles and convex facets. Both engines simulate the identical body counts, scene geometry, and step horizons.

## Cross-Thread Determinism Verification

Every Clack3D benchmark scene hashes all body positions, orientations, linear velocities, and angular velocities at the end of the run (`PhysicsWorld::state_hash()`). Across 1T, 6T, and 12T worker configurations, all 7/7 scenes are 100% bit-exact:

| Scene | 1T == 6T == 12T State Hash | Status |
|---|---|---|
| `large_pyramid` | `0x2065ba08fe724bf9` | BIT-EXACT |
| `many_pyramids` | `0x8950e1094be5a8da` | BIT-EXACT |
| `joint_grid` | `0x9a7a08d7d79f0325` | BIT-EXACT |
| `sleep` | `0xa4e88da7a56ccb1b` | BIT-EXACT |
| `mesh_drop` | `0xa80811bdef9b05df` | BIT-EXACT |
| `buoyancy` | `0xe44615b6ddc1fd36` | BIT-EXACT |
| `convex_pile` | `0x13c4bb8e51e5147d` | BIT-EXACT |

## Physical Validation and WebAssembly Footprint

- **10-box vertical stack (`stack_10`)**: `top_y = 9.4832` (expected geometric top center `~9.50`, giving 1.68 mm/box compression across 10 stacked unit boxes) and `slept = true [PASS]`.
- **Wave-terrain drop integrity (`mesh_drop_int`)**: `min_y = -0.4398`, `below_terrain = 0 [PASS]` — 0 of 10,000 spinning boxes tunnel through the `±0.5 m` wave triangle terrain.
- **WebAssembly + JS bundle size (apples-to-apples)**: Clack3D 0.1.1 emits `357,290 B` (`357 KB`) `build/wasm/clack3d.wasm` + `14,338 B` (`14 KB`) `build/wasm/clack3d.js` = **`371,628 B` (`372 KB` total, `138 KB` gzipped tar.gz)**, which is **9.5x smaller** than Rapier 0.21's `3.52 MB` WASM+JS bundle.
  - **Surface scope**: Clack3D's C ABI / WebAssembly surface currently exposes 30 functions covering box, sphere, and capsule shapes and 3 joint types (spherical, revolute, distance). The full native Clack library adds all 14 joint types, character controller, vehicle controller, ragdoll builder, 3D Voronoi fracture + support graph, XPBD soft ropes/cloth, live HeightField craters, and deterministic snapshots.

## Honest Analysis: Where Each Engine Leads

### Where Clack3D Leads

- **Single-thread constraint throughput**: Clack3D is **1.53x faster** than stock C17 Box3D on `joint_grid` at 1T (311.33 ms vs 476.42 ms).
- **12-thread sleeping stacks**: Clack3D is **1.12x faster** than stock C17 Box3D on `sleep` at 12T (194.72 ms vs 217.37 ms).
- **Memory safety**: 100% safe Clack (`#![forbid(unsafe_code)]`) with bounds-checked handle tables and zero raw pointer arithmetic.
- **Verified 7/7 cross-thread determinism + rollback**: Both Box3D (via `DeterminismTest`) and Clack3D support multithreaded determinism; Clack3D verifies 7/7 bit-exact `1T == 6T == 12T` state hashes under `#![forbid(unsafe_code)]` with built-in deterministic world snapshot/restore.
- **WebAssembly + JS footprint**: 372 KB total (`357 KB` `.wasm` + `14 KB` `.js`, `138 KB` gzipped) vs 3.52 MB for Rapier 0.21 (**9.5x smaller**).
- **Complete native game systems**: Ships 14 joint types (breakable joints, ConeTwist, motors), character controller, vehicle controller, ragdoll builder, 3D Voronoi fracture with support graph, XPBD soft ropes and cloth, live HeightField craters, and snapshot/restore in one zero-dependency native Clack codebase.

### Where Stock C17 Box3D Currently Leads

- **Raw multi-core contact, mesh-drop, buoyancy, and pile throughput**: On `large_pyramid`, `many_pyramids`, `mesh_drop`, `buoyancy`, and `convex_pile`, stock C17 Box3D achieves 1.34x–2.17x faster 1T wall time and 2.01x–4.35x faster 6T/12T wall time, and leads `joint_grid` at 6T/12T (1.78x–1.85x) and `sleep` at 1T/6T (1.43x–2.05x).
- **Why**: Box3D uses raw-pointer graph-colored constraint batches with unchecked memory indexing, lock-free thread-pool task stealing, and specialized C17 SIMD inner loops without bounds checks.
- **Optimization headroom**: Clack3D 0.1.1 prioritizes strict memory safety, zero-tunneling trimesh narrowphase accuracy, and bit-exact `1T == 6T == 12T` reproducibility first. Ongoing optimization headroom includes finer-grained safe graph-coloring dispatch inside large single islands (`large_pyramid`, `convex_pile`), tighter narrowphase GJK/EPA caching for 32-point convex hulls and mixed-shape buoyancy bodies, and reduced per-step synchronization overhead across 6T and 12T.

## Reproduce

```sh
make build
./build/clack3d verify
./build/clack3d bench --bench all --workers 1 --repeats 2
./build/clack3d bench --bench all --workers 6 --repeats 2
./build/clack3d bench --bench all --workers 12 --repeats 2
make wasm && ls -lh build/wasm/clack3d.wasm build/wasm/clack3d.js
```
