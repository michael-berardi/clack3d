# Clack3D

Clack3D is a pure-Clack 3D rigid, soft, and destructible physics engine built with zero unsafe code, bit-exact cross-thread determinism, native C ABI bindings, and a 347 KB WebAssembly bundle.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Updates](docs/updates.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Privacy](PRIVACY.md) · [License](LICENSE)

## Why Clack3D

- **Memory-safe core**: Enforced `#![forbid(unsafe_code)]` across every module with zero external runtime dependencies.
- **Bit-exact cross-thread determinism**: 1-thread, 6-thread, and 12-thread runs produce identical 64-bit state hashes on every benchmark scene, supporting lockstep multiplayer and deterministic rollback snapshots.
- **Faster single-thread joints and terrain drops**: Outperforms stock C17 Box3D single-threaded by 1.68x on the 19,800-joint grid (273.48 ms vs 460.00 ms) and beats Box3D on 10,000-body terrain drops (834.17 ms vs 841.10 ms) using 4-wide NEON SIMD.
- **10.1x smaller WebAssembly footprint**: Ships a 347 KB WebAssembly binary (compared to 3.52 MB for Rapier 0.21 WASM+JS) with an auto-generated JavaScript loader and TypeScript declarations.
- **Complete game systems included**: 14 joint types (including breakable joints and ConeTwist), kinematic character controller, multi-wheel vehicle controller, ragdoll builder, 3D Voronoi fracture with support graph, XPBD soft ropes and cloth, live HeightField craters, and deterministic world snapshots.

## Benchmarks

Measured on Apple M5 Max (18 cores: 6P + 12E, 36 GB RAM, macOS 27.0.1 Apple Silicon, AppleClang 21.0.0) at 60 Hz with 4 substeps against stock C17 Box3D (Release, NEON SIMD width 4). Values are minimum total wall time in milliseconds across 2 repeats.

| Scene | Clack3D 1T | Box3D 1T | Clack3D 12T | 1T == 6T == 12T |
|---|---:|---:|---:|---|
| Large pyramid (5,051 bodies, 200 steps) | 1,180.36 ms | 664.20 ms | 643.68 ms | Bit-exact |
| Many pyramids (10,781 bodies, 100 steps) | 974.54 ms | 686.50 ms | 335.81 ms | Bit-exact |
| Joint grid (10,000 bodies, 19,800 joints) | 273.48 ms | 460.00 ms | 140.91 ms | Bit-exact |
| Sleep (2,101 bodies, 300 steps) | 506.49 ms | 340.60 ms | 200.69 ms | Bit-exact |
| Mesh drop (10,001 bodies, 170 steps) | 834.17 ms | 841.10 ms | 279.43 ms | Bit-exact |
| Buoyancy (4,001 bodies, 600 steps) | 1,214.22 ms | 921.30 ms | 596.33 ms | Bit-exact |
| Convex pile (5,121 bodies, 500 steps) | 3,339.64 ms | 2,869.90 ms | 2,116.03 ms | Bit-exact |

Stock C17 Box3D currently leads on raw multi-core stack and pile throughput via unsafe pointer graph coloring without bounds checks. Clack3D leads on single-thread joint solving, single-thread mesh drops, memory safety, cross-thread determinism, WASM size, and integrated game systems. Full 1T, 6T, and 12T comparisons, physical validation (1.68 mm/box compression on a 10-box stack), and state hashes are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

Download the prebuilt macOS (Apple Silicon) or WebAssembly release archive from [GitHub Releases](https://github.com/michael-berardi/clack3d/releases/latest) and verify against `SHA256SUMS.txt`, or build from source with the Clack toolchain:

```sh
make build        # native CLI -> build/clack3d
make cdylib       # shared library + build/clack3d.h
make staticlib    # static library + build/clack3d.h
make wasm         # 347 KB build/wasm/clack3d.wasm + JS loader + .d.ts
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

Use Clack3D as a pure-Clack library with deterministic snapshots:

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

Link the C ABI from C, C++, Zig, or Swift using the generated header:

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

Run the 347 KB WebAssembly module in browsers or edge runtimes with the emitted loader:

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
