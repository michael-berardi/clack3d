# Clack3D Benchmarks

Unjuiced, 1:1-matched interleaved benchmarks comparing **Clack3D 0.2.0** (pure Clack, `#![forbid(unsafe_code)]`, zero external dependencies) against stock upstream C17 **Box3D** (`erincatto/box3d`, Release build, 4-wide NEON SIMD) and **Rapier 0.21** (WebAssembly footprint).

## Test Machine & Methodology

- **Machine**: Apple M5 Max (18 cores: 6 Super + 12 Performance), 36 GB unified memory, macOS 27.0.1 (Apple Silicon).
- **Clack3D build**: `clack build src/main.cl --release -o build/clack3d` (stock `-O3 -fno-math-errno`, default `-ffp-contract=off`, `#![forbid(unsafe_code)]`).
- **Stock Box3D build**: CMake `Release` (`AppleClang 21.0.0`, `-O3 -DNDEBUG -ffp-contract=off`, NEON SIMD width 4).
- **Simulation parity**: 60 Hz (`dt = 1/60 s`), 4 substeps, identical body counts, shapes, materials, sleep settings (`sleep` threshold `1.0`; `buoyancy` sleep OFF, `hw = 30`, sloshing 5-shape tank, density `2.0`, drag `4.0`; `convex_pile` 32-point convex hull), interleaved back-to-back per scene, minimum total wall time across 3 repeats.

## 1:1 Benchmarks vs. Stock C17 Box3D

### Single-Thread (1T) — Clack3D Wins 5 of 7 Scenes (1.22x Geomean Faster)

| Scene | Config | Clack3D 0.2.0 | Stock Box3D | Ratio | `1T == 6T == 12T` |
|---|---|---:|---:|---:|---|
| `joint_grid` | 10,000 bodies, 19,800 joints, 100 steps | **191.87 ms** | 460.75 ms | **2.40x faster** | Bit-exact |
| `mesh_drop` | 10,001 bodies, 170 steps (0 tunneling) | **644.53 ms** | 853.42 ms | **1.32x faster** | Bit-exact |
| `sleep` | 2,101 bodies, 5,900 contacts, 300 steps | **277.62 ms** | 346.99 ms | **1.25x faster** | Bit-exact |
| `many_pyramids` | 10,781 bodies, 28,420 contacts, 100 steps | **645.55 ms** | 761.68 ms | **1.18x faster** | Bit-exact |
| `buoyancy` | 4,001 bodies, sloshing tank, 600 steps | **811.41 ms** | 918.35 ms | **1.13x faster** | Bit-exact |
| `large_pyramid` | 5,051 bodies, 15,288 contacts, 200 steps | 798.18 ms | **720.70 ms** | 0.90x | Bit-exact |
| `convex_pile` | 5,121 bodies, 32-pt hulls, 500 steps | 3,277.84 ms | **2,916.23 ms** | 0.89x | Bit-exact |

### 6 Threads (6T) — Clack3D Wins 4 of 7 Scenes (1.06x Geomean Faster)

| Scene | Clack3D 0.2.0 | Stock Box3D | Ratio |
|---|---:|---:|---:|
| `joint_grid` | **76.03 ms** | 123.29 ms | **1.62x faster** |
| `sleep` | **145.85 ms** | 173.48 ms | **1.19x faster** |
| `buoyancy` | **407.74 ms** | 475.78 ms | **1.17x faster** |
| `mesh_drop` | **222.19 ms** | 233.25 ms | **1.05x faster** |
| `convex_pile` | 824.65 ms | **790.29 ms** | 0.96x |
| `many_pyramids` | 222.50 ms | **185.92 ms** | 0.84x |
| `large_pyramid` | 330.79 ms | **241.25 ms** | 0.73x |

### 12 Threads (12T) — Clack3D Wins 3 of 7 Scenes (1.01x Geomean)

| Scene | Clack3D 0.2.0 | Stock Box3D | Ratio | Verified 64-bit State Hash |
|---|---:|---:|---:|---|
| `buoyancy` | **365.55 ms** | 501.38 ms | **1.37x faster** | `0xbe7456b02346a787` |
| `sleep` | **128.85 ms** | 170.27 ms | **1.32x faster** | `0x5b4fd5c57d0b27fc` |
| `joint_grid` | **74.28 ms** | 95.63 ms | **1.29x faster** | `0xf2af6e3e14ab21c5` |
| `convex_pile` | 742.84 ms | **730.79 ms** | 0.98x | `0xb68cb5e52603ade9` |
| `mesh_drop` | 184.62 ms | **170.29 ms** | 0.92x | `0xef876a65e0c1e85d` |
| `many_pyramids` | 164.79 ms | **133.65 ms** | 0.81x | `0xdb402a4273cfed9f` |
| `large_pyramid` | 319.51 ms | **213.23 ms** | 0.67x | `0xb1f3f0dcb83df743` |

## Progress From v0.1.1 to v0.2.0

| Scene | v0.1.1 1T | v0.2.0 1T | 1T Gain | v0.1.1 12T | v0.2.0 12T | 12T Gain |
|---|---:|---:|---:|---:|---:|---:|
| `convex_pile` | 5,428.02 ms | **3,277.84 ms** | **1.66x** | 2,807.39 ms | **742.84 ms** | **3.78x** |
| `buoyancy` | 2,029.90 ms | **811.41 ms** | **2.50x** | 1,121.22 ms | **365.55 ms** | **3.07x** |
| `large_pyramid` | 1,337.44 ms | **798.18 ms** | **1.68x** | 637.68 ms | **319.51 ms** | **2.00x** |
| `many_pyramids` | 1,084.60 ms | **645.55 ms** | **1.68x** | 358.26 ms | **164.79 ms** | **2.17x** |
| `mesh_drop` | 1,184.43 ms | **644.53 ms** | **1.84x** | 355.76 ms | **184.62 ms** | **1.93x** |
| `joint_grid` | 311.33 ms | **191.87 ms** | **1.62x** | 169.81 ms | **74.28 ms** | **2.29x** |
| `sleep` | 512.26 ms | **277.62 ms** | **1.85x** | 194.72 ms | **128.85 ms** | **1.51x** |

## Physical Accuracy, Determinism & Binary Footprint

- **10-box stack (`stack_10`)**: `top_y = 9.4832` (expected ~9.50, 1.68 mm/box compression), `slept = true [PASS]`.
- **Wave-terrain drop integrity (`mesh_drop_int`)**: `min_y = -0.4416`, `below_terrain = 0 [PASS]` (0 of 10,000 spinning bodies tunnel through wave triangle terrain).
- **Cross-thread determinism (`clack3d verify`)**: All 7/7 benchmark scenes produce bit-exact identical 64-bit state hashes across `1T`, `6T`, and `12T`.
- **WebAssembly + JS bundle size**: Clack3D 0.2.0 emits `513,557 B` (`502 KB`) `build/wasm/clack3d.wasm` + `14,338 B` (`14 KB`) `build/wasm/clack3d.js` = **`527,895 B` (`516 KB` total, `190 KB` gzipped tar.gz)** — **6.8x smaller** than Rapier 0.21's `3.52 MB` WASM+JS bundle.
  - **Surface scope**: Clack3D's C ABI / WebAssembly surface exposes 30 core functions (box, sphere, capsule shapes; spherical, revolute, distance joints). The full native Clack library adds all 14 joint types, character/vehicle/ragdoll controllers, 3D Voronoi fracture + support graph, XPBD soft bodies, live HeightField craters, and deterministic snapshots.
- **Native artifacts**: `build/clack3d` CLI (`851,200 B` / `831 KB`), `build/libclack3d.dylib` (`1,010,640 B` / `987 KB`), `build/libclack3d.a` (`2,907,416 B` / `2.77 MB`).

## Reproducing

```sh
cd clack3d
make build
./build/clack3d verify
./build/clack3d --bench all --workers 1 --repeats 3
./build/clack3d --bench all --workers 6 --repeats 3
./build/clack3d --bench all --workers 12 --repeats 3
```
