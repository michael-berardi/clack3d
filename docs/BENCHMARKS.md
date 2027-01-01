# Clack3D 0.1.0 Benchmarks

Fair, unjuiced head-to-head benchmark report comparing Clack3D 0.1.0 against stock C17 Box3D (`erincatto/box3d`) on identical 3D physics scenes, plus physical accuracy validation and WebAssembly bundle footprint against Rapier 0.21.

## Test Environment

| Property | Value |
|---|---|
| Machine | Apple M5 Max (18 cores: 6 performance + 12 efficiency) |
| Memory | 36 GB unified memory |
| Operating system | macOS 27.0.1, Apple Silicon (`macos-arm64`) |
| Compiler / Toolchain | AppleClang 21.0.0 (`-O3`), Clack Release build (`-O3 -fno-math-errno`) |
| Simulation settings | Fixed 60 Hz (`dt = 1/60 s`), 4 substeps per step, gravity `(0, -10, 0)` |
| Timing metric | Minimum total wall-clock time (ms) across 2 repeats |

### Stock Baseline Disclosure

- **Stock Box3D**: Upstream `erincatto/box3d` built in `Release` mode with default NEON SIMD (`width = 4`), unchanged solver parameters, and upstream benchmark scene definitions. No forks, patches, or scene simplifications were applied.
- **Clack3D 0.1.0**: Pure Clack (`#![forbid(unsafe_code)]`), 4-wide `F4` NEON SIMD math and solver batches, matching body counts, geometry dimensions, densities, step counts, and 4-substep configuration (`src/bench_scenes.cl`).
- **Rapier 0.21 (WASM bundle comparison)**: Stock published Rapier 0.21 WebAssembly + JS glue bundle size compared against Clack3D 0.1.0 `make wasm` output (`wasm32-wasi`, Release).

## Benchmark Scenes

1. **`large_pyramid`**: 100-base 2D-plane pyramid of 5,050 dynamic boxes on a static ground box (5,051 bodies), 200 steps, sleep disabled.
2. **`many_pyramids`**: 14x14 grid of 10-base pyramids (10,780 dynamic boxes + ground = 10,781 bodies), 100 steps, sleep disabled.
3. **`joint_grid`**: 100x100 lattice of spheres (10,000 bodies, 19,800 spherical joints, self-collision disabled), 100 steps, sleep disabled.
4. **`sleep`**: 10 pyramids of base 20 (2,100 dynamic boxes + ground = 2,101 bodies), 300 steps, sleep enabled with periodic wake stress.
5. **`mesh_drop`**: 120x120 wave triangle terrain mesh with 10,000 falling dynamic boxes (10,001 bodies), 170 steps.
6. **`buoyancy`**: 5-wall tank containing 4,000 mixed-density spheres, boxes, and cylinders settling into fluid (4,001 bodies), 600 steps.
7. **`convex_pile`**: 8x8x80 column of 5,120 dynamic convex hulls collapsing onto a static floor (5,121 bodies), 500 steps.

## Head-to-Head Results

### Single-Threaded (1T)

| Scene | Bodies | Steps | Clack3D 1T (ms) | Box3D 1T (ms) | Clack3D vs Box3D |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 5,051 | 200 | 1,180.36 | 664.20 | 0.56x (Box3D 1.78x faster) |
| `many_pyramids` | 10,781 | 100 | 974.54 | 686.50 | 0.70x (Box3D 1.42x faster) |
| `joint_grid` | 10,000 | 100 | **273.48** | 460.00 | **1.68x faster** |
| `sleep` | 2,101 | 300 | 506.49 | 340.60 | 0.67x (Box3D 1.49x faster) |
| `mesh_drop` | 10,001 | 170 | **834.17** | 841.10 | **1.01x faster** |
| `buoyancy` | 4,001 | 600 | 1,214.22 | 921.30 | 0.76x (Box3D 1.32x faster) |
| `convex_pile` | 5,121 | 500 | 3,339.64 | 2,869.90 | 0.86x (Box3D 1.16x faster) |

### Six Threads (6T — All Performance Cores)

| Scene | Bodies | Steps | Clack3D 6T (ms) | Box3D 6T (ms) | Clack3D vs Box3D |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 5,051 | 200 | 581.14 | 162.70 | 0.28x (Box3D 3.57x faster) |
| `many_pyramids` | 10,781 | 100 | 376.29 | 145.90 | 0.39x (Box3D 2.58x faster) |
| `joint_grid` | 10,000 | 100 | 132.91 | 131.70 | 0.99x (parity) |
| `sleep` | 2,101 | 300 | 209.39 | 156.40 | 0.75x (Box3D 1.34x faster) |
| `mesh_drop` | 10,001 | 170 | 300.31 | 220.50 | 0.73x (Box3D 1.36x faster) |
| `buoyancy` | 4,001 | 600 | 584.05 | 507.80 | 0.87x (Box3D 1.15x faster) |
| `convex_pile` | 5,121 | 500 | 2,239.02 | 801.00 | 0.36x (Box3D 2.80x faster) |

### Twelve Threads (12T — P-Cores + E-Cores)

| Scene | Bodies | Steps | Clack3D 12T (ms) | Box3D 12T (ms) | Clack3D vs Box3D |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 5,051 | 200 | 643.68 | 170.64 | 0.27x (Box3D 3.77x faster) |
| `many_pyramids` | 10,781 | 100 | 335.81 | 130.31 | 0.39x (Box3D 2.58x faster) |
| `joint_grid` | 10,000 | 100 | 140.91 | 87.80 | 0.62x (Box3D 1.60x faster) |
| `sleep` | 2,101 | 300 | 200.69 | 155.98 | 0.78x (Box3D 1.29x faster) |
| `mesh_drop` | 10,001 | 170 | 279.43 | 176.16 | 0.63x (Box3D 1.59x faster) |
| `buoyancy` | 4,001 | 600 | 596.33 | 478.48 | 0.80x (Box3D 1.25x faster) |
| `convex_pile` | 5,121 | 500 | 2,116.03 | 670.07 | 0.32x (Box3D 3.16x faster) |

### Final-Step Contact / Joint Counts and Per-Step Averages

| Scene | Clack3D Contacts / Joints | Box3D Contacts / Joints | Clack3D 1T ms/step | Clack3D 6T ms/step | Clack3D 12T ms/step |
|---|---:|---:|---:|---:|---:|
| `large_pyramid` | 14,881 contacts | 14,950 contacts | 5.902 | 2.906 | 3.218 |
| `many_pyramids` | 28,420 contacts | 28,420 contacts | 9.745 | 3.763 | 3.358 |
| `joint_grid` | 19,800 joints | 19,800 joints | 2.735 | 1.329 | 1.409 |
| `sleep` | 5,370 contacts | 5,890 contacts | 1.688 | 0.698 | 0.669 |
| `mesh_drop` | 2,292 contacts | 10,000 contacts | 4.907 | 1.767 | 1.644 |
| `buoyancy` | 1,605 contacts | 5,988 contacts | 2.024 | 0.973 | 0.994 |
| `convex_pile` | 5,643 contacts | 51,063 contacts | 6.679 | 4.478 | 4.232 |

*Note on reported contact counts*: Clack3D reports active contact manifolds at the final step (`world.contact_count()`), while Box3D reports total contact pairs/points including resting manifold slots across mesh triangles and convex facets. Both engines simulate the identical body counts and step horizons.

## Cross-Thread Determinism Verification

Every Clack3D benchmark scene hashes all body positions, orientations, linear velocities, and angular velocities at the end of the run (`PhysicsWorld::state_hash()`). Across 1T, 6T, and 12T worker configurations, all 7 scenes are 100% bit-exact:

| Scene | 1T == 6T == 12T State Hash | Status |
|---|---|---|
| `large_pyramid` | `0x2065ba08fe724bf9` | BIT-EXACT |
| `many_pyramids` | `0x8950e1094be5a8da` | BIT-EXACT |
| `joint_grid` | `0x9a7a08d7d79f0325` | BIT-EXACT |
| `sleep` | `0x9e053a36fcc12fb1` | BIT-EXACT |
| `mesh_drop` | `0x0302d681b62e41a8` | BIT-EXACT |
| `buoyancy` | `0x9240a11ad7074b48` | BIT-EXACT |
| `convex_pile` | `0xa0676df78005614f` | BIT-EXACT |

## Physical Accuracy and WebAssembly Footprint

- **10-box vertical stack (`stack_10`)**: `top_y = 9.4832` (expected geometric top center `9.5000`, giving 1.68 mm/box compression across 10 stacked unit boxes) and `slept = true` after settling.
- **WebAssembly bundle size**: Clack3D 0.1.0 compiles to **347 KB** (`build/wasm/clack3d.wasm`, 355,265 bytes), which is **10.1x smaller** than Rapier 0.21's 3.52 MB WASM+JS bundle.

## Honest Analysis: Where Each Engine Leads

### Where Clack3D Leads

- **Single-thread constraint throughput**: Clack3D is **1.68x faster** than stock C17 Box3D on `joint_grid` at 1T (273.48 ms vs 460.00 ms) and matches Box3D at 6T (132.91 ms vs 131.70 ms).
- **Single-thread mesh collision drop**: Clack3D edges out Box3D at 1T on `mesh_drop` (834.17 ms vs 841.10 ms).
- **Memory safety**: 100% safe Clack (`#![forbid(unsafe_code)]`) with bounds-checked handle tables and zero raw pointer arithmetic.
- **Bit-exact cross-thread determinism**: 1T, 6T, and 12T produce identical 64-bit state hashes on every scene, enabling lockstep netcode and deterministic rollback.
- **WebAssembly footprint**: 347 KB vs 3.52 MB for Rapier 0.21 (10.1x smaller).
- **Complete game systems**: Ships 14 joint types (breakable joints, ConeTwist, motors), character controller, vehicle controller, ragdoll builder, 3D Voronoi fracture with support graph, XPBD soft ropes and cloth, live HeightField craters, and snapshot/restore in one zero-dependency codebase.

### Where Stock C17 Box3D Currently Leads

- **Raw multi-core contact-stack and pile throughput**: On contact-dense single-island stacks (`large_pyramid`, `convex_pile`) and multi-island stacks (`many_pyramids`), stock C17 Box3D achieves 2.58x–3.77x faster 6T/12T wall time and 1.16x–1.78x faster 1T wall time.
- **Why**: Box3D uses raw-pointer graph-colored constraint batches with unchecked memory indexing, lock-free thread-pool task stealing, and specialized C17 SIMD inner loops without bounds checks or cross-thread bit-exact reduction barriers.
- **Optimization headroom**: Clack3D 0.1.0 prioritizes strict memory safety and bit-exact 1T == 6T == 12T reproducibility first. Ongoing optimization headroom includes finer-grained safe graph-coloring dispatch inside large single islands (`large_pyramid`, `convex_pile`), tighter narrowphase GJK/EPA caching for convex hulls, and reduced per-step synchronization overhead when scaling from 6T to 12T.

## Reproduce

```sh
make build
./build/clack3d verify
./build/clack3d bench --bench all --workers 1 --repeats 2
./build/clack3d bench --bench all --workers 6 --repeats 2
./build/clack3d bench --bench all --workers 12 --repeats 2
make wasm && ls -lh build/wasm/clack3d.wasm
```
