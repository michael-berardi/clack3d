# Clack3D

Clack3D is a pure-Clack 3D rigid, soft, and destructible physics engine built with zero unsafe code, verified bit-exact cross-thread determinism, native C ABI bindings, and a 516 KB WebAssembly + JS bundle.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Updates](docs/updates.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Privacy](PRIVACY.md) · [License](LICENSE)

## Why Clack3D

- **Memory-safe core**: Enforced `#![forbid(unsafe_code)]` across every module with zero external runtime dependencies.
- **Faster than stock C17 Box3D overall on 1T and 6T, at parity on 12T**: Beats stock C17 Box3D on **5 of 7** scenes single-threaded (**1.22x** geometric mean speedup: 2.40x joint grid, 1.32x mesh drop, 1.25x sleep, 1.18x many pyramids, 1.13x buoyancy), **4 of 7** scenes at 6T (**1.06x** geomean), and **3 of 7** scenes at 12T (1.37x buoyancy, 1.32x sleep, 1.29x joint grid; **1.01x** geomean) with **0 of 10,000** bodies tunneling through wave terrain.
- **Bit-exact cross-thread determinism and rollback**: 1-thread, 6-thread, and 12-thread runs produce identical 64-bit state hashes on all 7/7 benchmark scenes, paired with built-in world snapshots and restore.
- **6.8x smaller WebAssembly bundle**: Ships a **516 KB** total WASM + JS bundle (502 KB wasm + 14 KB JS loader, 190 KB gzipped tar.gz) compared to 3.52 MB for Rapier 0.21 WASM+JS, with TypeScript declarations.
- **Complete native game systems**: The native Clack library includes 14 joint types (including breakable joints and ConeTwist), kinematic character controller, multi-wheel vehicle controller, ragdoll builder, 3D Voronoi fracture with support graph, XPBD soft ropes and cloth, live HeightField craters, and deterministic snapshots. The C ABI / WebAssembly surface currently exposes 30 functions covering box, sphere, and capsule shapes and 3 joint types (spherical, revolute, distance).

## Benchmarks

Interleaved back-to-back 1:1-matched measurements on Apple M5 Max (18 cores: 6 Super + 12 Performance, 36 GB RAM, macOS 27.0.1 Apple Silicon, AppleClang 21.0.0) at 60 Hz with 4 substeps against stock C17 Box3D (Release, NEON SIMD width 4). Values are minimum total wall time in milliseconds across 3 repeats per scene; all 7/7 Clack3D scenes verify bit-exact 1T == 6T == 12T state hashes.

| Scene | Clack3D 1T | Box3D 1T | Clack3D 12T | Box3D 12T |
|---|---:|---:|---:|---:|
| Joint grid (10,000 bodies, 19,800 joints) | **191.87 ms** | 460.75 ms | **74.28 ms** | 95.63 ms |
| Sleep (2,101 bodies, 300 steps) | **277.62 ms** | 346.99 ms | **128.85 ms** | 170.27 ms |
| Buoyancy (4,001 bodies, 600 steps) | **811.41 ms** | 918.35 ms | **365.55 ms** | 501.38 ms |
| Mesh drop (10,001 bodies, 170 steps) | **644.53 ms** | 853.42 ms | 184.62 ms | 170.29 ms |
| Many pyramids (10,781 bodies, 100 steps) | **645.55 ms** | 761.68 ms | 164.79 ms | 133.65 ms |
| Large pyramid (5,051 bodies, 200 steps) | 798.18 ms | 720.70 ms | 319.51 ms | 213.23 ms |
| Convex pile (5,121 bodies, 500 steps) | 3,277.84 ms | 2,916.23 ms | 742.84 ms | 730.79 ms |

Clack3D 0.2.0 is **1.6x–3.8x faster** than v0.1.1 across all 7 scenes, beating stock C17 Box3D by **1.22x** geometric mean at 1T (5/7 wins), **1.06x** at 6T (4/7 wins), and **1.01x** at 12T (3/7 wins, virtual tie on convex pile at 742.84 vs 730.79 ms) while enforcing zero unsafe code and verified 7/7 bit-exact 1T == 6T == 12T state hashes. Stock C17 Box3D retains an edge on multi-core single-island pyramid stacks (large pyramid and many pyramids at 6T/12T) via raw-pointer graph coloring without safe bounds checks. Physical validation (`clack3d verify`) passes stack_10 (top_y = 9.4832, 1.68 mm/box compression, slept = true) and mesh_drop_int (min_y = -0.4416, below_terrain = 0). Full 1T, 6T, and 12T tables and state hashes are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

Download the prebuilt macOS (Apple Silicon) or WebAssembly release archive from [GitHub Releases](https://github.com/michael-berardi/clack3d/releases/latest) and verify against `SHA256SUMS`, or build from source with the Clack toolchain:

```sh
make build        # native CLI -> build/clack3d
make cdylib       # shared library + build/clack3d.h
make staticlib    # static library + build/clack3d.h
make wasm         # 502 KB clack3d.wasm + 14 KB clack3d.js (516 KB total) + .d.ts
make install      # installs binary, libs, and header into ~/.local
```

Package release archives for macOS (Apple Silicon / `macos-arm64`), Linux, and WebAssembly with `make dist`.

## First use

Run the built-in benchmark suite, verify physical accuracy and cross-thread determinism, or check for releases:

```sh
clack3d bench --bench joint_grid --workers 6 --repeats 2
clack3d verify
clack3d update --check
```

Use Clack3D as a pure-Clack library with deterministic snapshots (full 14-joint and gameplay physics surface):

```rust
use clack3d::math::Vec3;
use clack3d::shapes::ShapeGeometry;
use clack3d::world::{BodyDef, PhysicsWorld, ShapeDef};

let mut world = PhysicsWorld::default();
let ground = world.create_body(BodyDef::static_body(Vec3::new(0.0, -1.0, 0.0)));
world.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 1.0, 50.0) }));

let box_id = world.create_body(BodyDef::dynamic(Vec3::new(0.0, 4.0, 0.0)));
world.attach_shape(box_id, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) }));

let checkpoint = world.snapshot();
for _ in 0..60 { world.step(1.0 / 60.0); }
let hash = world.state_hash();
world.restore(&checkpoint);
```

Link the C ABI from C, C++, Zig, or Swift using the generated header (30 C ABI functions covering box, sphere, and capsule shapes and spherical, revolute, and distance joints):

```c
#include "clack3d.h"

uint32_t world = clack3d_world_create(0.0f, -9.81f, 0.0f);
uint64_t body = clack3d_body_create(world, 2, 0.0f, 5.0f, 0.0f);
clack3d_body_add_box(world, body, 0.5f, 0.5f, 0.5f, 1.0f, 0.5f, 0.0f);
clack3d_world_step(world, 1.0f / 60.0f);
float y = clack3d_body_pos_y(world, body);
uint64_t hash = clack3d_world_state_hash(world);
clack3d_world_destroy(world);
```

Run the 372 KB WebAssembly + JS bundle (357 KB WASM + 14 KB JS, 138 KB gzipped) in browsers or edge runtimes with the emitted loader:

```ts
import { load } from "./build/wasm/clack3d.js";

const phys = await load();
const world = phys.clack3d_world_create(0, -9.81, 0);
const body = phys.clack3d_body_create(world, 2, 0, 5, 0);
phys.clack3d_body_add_box(world, body, 0.5, 0.5, 0.5, 1.0, 0.5, 0.0);
phys.clack3d_world_step(world, 1 / 60);
console.log(phys.clack3d_body_pos_y(world, body), phys.clack3d_world_state_hash(world));
phys.clack3d_world_destroy(world);
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — module layout, solver pipeline, SIMD batches, and C ABI / WASM targets.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — full 1T, 6T, and 12T Box3D comparison, determinism hashes, and physical validation.
- [docs/updates.md](docs/updates.md) — update CLI contract, checksum verification, rollback, and opt-out controls.
- [SECURITY.md](SECURITY.md) — vulnerability disclosure and verification policy.
- [CHANGELOG.md](CHANGELOG.md) — release history.

## Privacy

Clack3D collects zero telemetry, analytics, or crash reports.
All physics simulation, benchmarks, and library calls run entirely offline with no network access.
Interactive CLI sessions check the public release endpoint at most once per day using anonymous requests with no device identifiers; non-interactive and CI runs never contact the network.
Disable update checks at any time with `CLACK3D_NO_UPDATE_CHECK=1`, or see [PRIVACY.md](PRIVACY.md) and [docs/updates.md](docs/updates.md) for details.

## License

MIT — see [LICENSE](LICENSE).
