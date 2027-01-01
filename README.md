# Clack3D

Clack3D is a pure-Clack 3D rigid, soft, and destructible physics engine built with zero unsafe code, verified bit-exact cross-thread determinism, native C ABI bindings, and a 372 KB WebAssembly + JS bundle.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Updates](docs/updates.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Privacy](PRIVACY.md) · [License](LICENSE)

## Why Clack3D

- **Memory-safe core**: Enforced `#![forbid(unsafe_code)]` across every module with zero external runtime dependencies.
- **Bit-exact cross-thread determinism and rollback**: 1-thread, 6-thread, and 12-thread runs produce identical 64-bit state hashes on all 7/7 benchmark scenes, paired with built-in world snapshots and restore.
- **Faster single-thread joints and 12-thread sleeping stacks**: Outperforms stock C17 Box3D by **1.53x** on the 19,800-joint grid at 1T (311.33 ms vs 476.42 ms) and by **1.12x** on sleeping stacks at 12T (194.72 ms vs 217.37 ms) using 4-wide NEON SIMD, with **0 of 10,000** boxes tunneling through wave terrain on mesh drop.
- **9.5x smaller WebAssembly bundle**: Ships a **372 KB** total WASM + JS bundle (357 KB `clack3d.wasm` + 14 KB `clack3d.js`, 138 KB gzipped tar.gz) compared to 3.52 MB for Rapier 0.21 WASM+JS, with TypeScript declarations.
- **Complete native game systems**: The native Clack library includes 14 joint types (including breakable joints and ConeTwist), kinematic character controller, multi-wheel vehicle controller, ragdoll builder, 3D Voronoi fracture with support graph, XPBD soft ropes and cloth, live HeightField craters, and deterministic snapshots. The C ABI / WebAssembly surface currently exposes 30 functions covering box, sphere, and capsule shapes and 3 joint types (spherical, revolute, distance).

## Benchmarks

Back-to-back 1:1-matched measurements on Apple M5 Max (18 cores: 6 Super + 12 Performance, 36 GB RAM, macOS 27.0.1 Apple Silicon, AppleClang 21.0.0) at 60 Hz with 4 substeps against stock C17 Box3D (Release, NEON SIMD width 4). Values are minimum total wall time in milliseconds across 2 repeats; all 7/7 Clack3D scenes verify bit-exact 1T == 6T == 12T state hashes.

| Scene | Clack3D 1T | Box3D 1T | Clack3D 12T | Box3D 12T |
|---|---:|---:|---:|---:|
| Large pyramid (5,051 bodies, 200 steps) | 1,337.44 ms | 739.50 ms | 637.68 ms | 173.41 ms |
| Many pyramids (10,781 bodies, 100 steps) | 1,084.60 ms | 791.86 ms | 358.26 ms | 122.60 ms |
| Joint grid (10,000 bodies, 19,800 joints) | **311.33 ms** | 476.42 ms | 169.81 ms | 91.66 ms |
| Sleep (2,101 bodies, 300 steps) | 512.26 ms | 359.09 ms | **194.72 ms** | 217.37 ms |
| Mesh drop (10,001 bodies, 170 steps) | 1,184.43 ms | 883.08 ms | 355.76 ms | 176.98 ms |
| Buoyancy (4,001 bodies, 600 steps) | 2,029.90 ms | 937.48 ms | 1,121.22 ms | 481.68 ms |
| Convex pile (5,121 bodies, 500 steps) | 5,428.02 ms | 2,792.79 ms | 2,807.39 ms | 647.55 ms |

Stock C17 Box3D leads on raw multi-core stack, pile, mesh-drop, and buoyancy throughput via raw-pointer C17 inner loops without bounds checks (and supports multithreaded determinism via DeterminismTest). Clack3D leads on single-thread joint solving (1.53x), 12-thread sleeping stacks (1.12x), `#![forbid(unsafe_code)]` memory safety, verified 7/7 bit-exact 1T == 6T == 12T hashes with built-in rollback snapshots, 9.5x smaller WASM+JS bundle size (372 KB vs 3.52 MB), and integrated native game systems. Physical validation (`clack3d verify`) passes stack_10 (top_y = 9.4832, 1.68 mm/box compression, slept = true) and mesh_drop_int (min_y = -0.4398, below_terrain = 0). Full 1T, 6T, and 12T comparisons and state hashes are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

Download the prebuilt macOS (Apple Silicon) or WebAssembly release archive from [GitHub Releases](https://github.com/michael-berardi/clack3d/releases/latest) and verify against `SHA256SUMS`, or build from source with the Clack toolchain:

```sh
make build        # native CLI -> build/clack3d
make cdylib       # shared library + build/clack3d.h
make staticlib    # static library + build/clack3d.h
make wasm         # 357 KB clack3d.wasm + 14 KB clack3d.js (372 KB total) + .d.ts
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
