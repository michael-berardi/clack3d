# Clack3D Architecture

Clack3D is a deterministic 3D rigid-body and multi-physics engine written in pure Clack with `#![forbid(unsafe_code)]` enforced at both crate roots (`src/lib.cl` and `src/main.cl`). It has zero external runtime dependencies (`clack.toml` links only `libm` and compiles with `-O3 -fno-math-errno`).

## Module Layout

The library root (`src/lib.cl`) exports 16 modules organized from core primitives up through simulation pipelines and foreign-function interfaces:

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Foundation | `math`, `handle`, `shapes` | `Vec3`, `Quat`, `Mat3`, `Transform`, `Aabb`, `Ray`; generational IDs, `Filter`, `Material`; primitive, convex hull, triangle mesh, and heightfield geometry |
| Collision | `broadphase`, `narrowphase` | Static SAH BVH + Fat-AABB 3D spatial hash; analytical, SAT/clip, GJK/EPA, welded TriMesh, HeightField, and TOI CCD |
| Dynamics | `joints`, `solver`, `world` | 14 joint types; Soft-Step (TGS-Soft) SIMD solver with K-slab parallelism; world stepping, island management, sleeping, snapshots, deterministic state hashing |
| Higher-Level | `character`, `vehicle`, `ragdoll`, `fracture`, `soft` | Kinematic character controller, raycast/wheel vehicle dynamics, articulated ragdolls, rigid-body fracture, soft-body/cloth simulation |
| Integration | `c_api`, `bench_scenes`, `update` | Flat C ABI and WebAssembly exports; deterministic benchmark suite (`src/main.cl`); update metadata/checking |

## Memory Safety and Generational Handles

Every entity allocated inside `PhysicsWorld` (bodies, shapes, joints) is addressed through a generational handle (`BodyId`, `ShapeId`, `JointId`) composed of a 32-bit slot `index` and a 32-bit `generation` counter:

- Slot lookup is O(1) indexed access into dense arrays with generation comparison to prevent ABA stale-handle aliasing without raw pointers or `unsafe` blocks.
- Across the C ABI and WebAssembly boundary, handles are packed losslessly into a `u64` (`(generation << 32) | index`, with `0` reserved for invalid/null handles).
- Collision filtering uses a `Filter` descriptor with category bitmasks, collision masks, and group indices, paired with per-shape `Material` properties (`friction`, `restitution`, `rolling_resistance`, `density`).

## Hybrid Broadphase

`src/broadphase.cl` separates static environment geometry from moving bodies to avoid per-step tree rebuilds and 1D sweep-and-prune projection bottlenecks in dense 3D piles:

1. **Static SAH BVH (`StaticBvh`)**: Static proxies are partitioned into a flat `Vec<BvhNode>` using a Surface Area Heuristic split. When static geometry is unchanged (`dirty == false`), rebuild cost per step is zero. Dynamic queries traverse the static BVH directly.
2. **Fat-AABB Lazy-Delete 3D Spatial Hash (`BroadPhase`)**: Dynamic proxies (`IncProxy`) are inserted with expanded fat AABBs into a fixed `65536`-bucket (`GRID_BUCKETS`) 3D spatial hash grid using XOR-prime integer cell hashing (`73856093`, `19349663`, `83492791`).
   - Bodies that remain inside their fat AABB skip reinsertion.
   - Moved or removed proxies use generational lazy deletion (`inc_gen`, `inc_entry_gen`); compaction runs only when stale entry overhead exceeds `16 * N`.
   - Cell resets (`cell_stamp` / `cur_stamp`) and duplicate pair suppression (`seen_stamp` / `seen_cur`) run in O(1) using monotonic stamp counters, avoiding hash-set allocations and full-array clears.
   - Oversized dynamic proxies route to a small `inc_oversized` list to avoid flooding grid buckets.
3. **Filter-Mask Union Pruning**: Aggregate category/mask unions (`inc_cat_union`, `inc_mask_union`) allow O(1) early-out of dynamic-vs-dynamic pair generation when active collision layers are mutually disjoint.

All broadphase scratch buffers (`cell_head`, `cell_stamp`, `entry_proxy`, `entry_next`, `seen_stamp`, `oversized`, `hits_scratch`) persist across steps for zero per-step heap allocation.

## Zero-Allocation Narrowphase and CCD

`src/narrowphase.cl` produces up to 4 contact points per `Manifold` with speculative contact margins and zero heap allocations across every narrowphase hot path:

- **Analytical Pairs**: Direct closed-form solvers for Sphere-Sphere, Sphere-Box, Sphere-Capsule, Capsule-Capsule, and Capsule-Box.
- **OBB-vs-OBB SAT + Stack Clipping (`collide_box_box`)**: 15-axis Separating Axis Test with lazy edge-edge cross-product evaluation (skipping `sqrt()` unless a candidate axis improves on the best face separation) and stack-allocated Sutherland-Hodgman polygon clipping reduced to at most 4 contact points.
- **Separating-Axis Cached Convex Hulls (`collide_hull_hull_cached`)**: Evaluates face SAT in relative local transforms and caches the winning separating axis (`i8`) across frames, rejecting >95% of non-touching hull pairs on the first axis test.
- **GJK/EPA Fallback (`collide_gjk_epa`)**: Support-mapping Minkowski difference fallback for general convex and cylinder pairs.
- **Internal-Edge Welded TriangleMesh (`collide_trimesh_convex`)**: Traverses the mesh BVH against the query shape and resolves triangle contacts with internal-edge welding to eliminate ghost collisions on shared mesh edges.
- **O(1) Direct HeightField (`collide_heightfield_convex`)**: Computes the overlapping grid cell range directly from local AABB bounds without tree traversal.
- **Continuous Collision Detection (`compute_toi`)**: Conservative advancement Time-of-Impact solver accounting for both linear and angular motion.

## Soft-Step (TGS-Soft) SIMD Solver

`src/solver.cl` implements a substepped Temporal Gauss-Seidel Soft-Step solver (default `SolverConfig`: 4 substeps, `contact_hertz = 30.0`, `contact_damping_ratio = 10.0`, `contact_speed = 3.0`, warm-starting enabled):

### Per-Substep Pipeline

Each substep executes five stages on a compact 36-byte `BodyState` (`vx, vy, vz, wx, wy, wz, dpx, dpy, dpz`):

1. **Integrate velocities**: Apply gravity, damping, and external impulses.
2. **Warm-start & Push (`step_slab_push`)**: Apply cached normal/friction impulses from the previous step, solve soft normal contact constraints (`PushW4`) with speculative bias, and solve joints (`SphericalW4` and general `Joint` constraints).
3. **Integrate positions**: Advance `dp` and orientations by substep `h = dt / substeps`.
4. **Relax (`step_slab_relax`)**: Solve zero-bias normal contacts paired with Coulomb tangent friction and twist friction (`FricW4`), plus spherical joint relaxation.
5. **Finalize (`finish_slab_to_result` / `finish_prepared_slab`)**: Unpack SIMD impulses back to warm-start caches, apply Poisson restitution strictly on contacts with `restitution > 0` (`rest_contacts`), and commit body positions and velocities.

### 4-Wide Safe SIMD (`F4`, `PushW4`, `FricW4`, `SphericalW4`)

Constraint data is structured into 4-wide Structure-of-Arrays lanes built on `F4 { a, b, c, d }` in 100% safe Clack:

- Because every leaf kernel operates branchlessly with zero bounds checks on fixed `F4` structs, Clang auto-vectorizes the kernels to ARM64 NEON `.4s`, x86_64 AVX2, and WebAssembly `v128` instructions without platform intrinsics or `unsafe`.
- **Split Memory Streams**: Normal constraint data lives in `PushW4` (4 `PtW4` points + inverse masses + soft bias/mass/impulse scales), while tangent1/tangent2/twist Jacobians and impulses live in a separate `FricW4` stream touched only during the relax pass—halving memory bandwidth during warm-start and push iterations.
- **Fused 4-Point Kernels**: 4-point push and 4-point relax+friction+twist leaf kernels keep all four contact lanes resident in vector registers.
- **Graph Coloring & Zero-Alloc Reuse**: An O(1) bitmask greedy graph colorer groups non-conflicting contacts into unbounded `color_bins` before packing into 4-wide batches. `PreparedSlab` retains its vectors across frames (`reuse_slab_shared`) so steady-state stepping performs zero `Vec` allocations.
- **Spherical Joint SIMD**: `SphericalW4` batches four ball-and-socket joints per vector pass with `3x3` effective inverse-mass solves.

## Deterministic K-Slab Giant-Island Parallelism

Independent simulation islands run concurrently as lock-free `IslandBatch` / `PreparedSlab` workloads. When a scene collapses into a single giant connected island (for example, a large rigid-body pyramid or dense pile), Clack3D preserves multi-core scaling and bit-exact determinism through Spatial-Slab Substep Decomposition:

1. Bodies and contacts in the giant island are partitioned spatially into `K` disjoint interior slabs plus a boundary **seam slab** containing contacts and joints that cross slab boundaries.
2. Each interior slab builds or refills its `PreparedSlab` in parallel from shared read-only `ContactSlot` records and compact 16-byte `SlabContactRef` indices (`build_prepared_slab_shared` / `reuse_slab_shared`).
3. Inside every substep:
   - Workers execute `step_slab_push` on all `K` interior slabs in parallel.
   - Boundary body states sync into the seam slab, which executes `step_seam_push` deterministically without duplicating velocity integration.
   - Workers execute `step_slab_relax` in parallel across the `K` slabs, followed by deterministic `step_seam_relax`.
4. After all substeps complete, `finish_slab_to_result` and `finish_seam_restitution` unpack warm-start impulses and commit final velocities and displacements in canonical index order.

Because slab partitioning, constraint ordering, and seam synchronization are deterministic, `clack3d_world_state_hash` (64-bit FNV-1a over live dynamic body states) produces identical hashes across repeated runs.

## Joint System (14 Joint Types)

`src/joints.cl` and `src/solver.cl` support 14 `JointKind` constraints with configurable limits, motors, soft spring-damper parameters (`hertz`, `damping_ratio`), and break thresholds (`break_force`):

| Category | Joint Kinds | Behavior |
| --- | --- | --- |
| Positional / Ball | `Distance`, `Spherical`, `ConeTwist` | Scalar distance limits/springs; 3-DOF ball-and-socket (SIMD `SphericalW4` fast path); swing-cone + twist angular limits |
| Articulated / Rigid | `Revolute`, `Weld`, `Prismatic`, `Pogo` | 1-DOF hinge with limits/motor; 6-DOF rigid lock; 1-DOF linear slider; compliant spring-damper strut |
| Mobility / Vehicles | `Wheel`, `Tire`, `Motor`, `Mover` | Suspension + steering/spin wheel constraints; tire traction coupling; velocity/torque motors; kinematic target mover |
| Utility / Locking | `Parallel`, `MotionLock`, `Filter` | Axis-alignment constraint; selective per-axis DOF lock; zero-cost collision-pair suppression (`Filter`) |

## Higher-Level Simulation Modules

Built directly on `PhysicsWorld`, shapes, queries, and joints:

- **`character` (`src/character.cl`)**: Kinematic character controller with sweep-and-slide movement, step-up climbing, slope limits, and ground/moving-platform attachment.
- **`vehicle` (`src/vehicle.cl`)**: Multi-wheel vehicle model with suspension compression, steering geometry, engine/brake torque, and lateral/longitudinal tire forces.
- **`ragdoll` (`src/ragdoll.cl`)**: Articulated multi-body skeleton builder assembling limbs with `Spherical`, `ConeTwist`, and `Revolute` limits and joint motors.
- **`fracture` (`src/fracture.cl`)**: Impact-driven rigid-body fracturing that splits destructible bodies into convex debris fragments while preserving momentum.
- **`soft` (`src/soft.cl`)**: Soft-body and cloth particle/constraint simulation integrated with rigid-body collision responses.

## C ABI and WebAssembly Builds

`src/c_api.cl` exposes 29 flat `#[no_mangle] pub extern "C"` entry points in 100% safe Clack, managing worlds through a static `Mutex<Vec<Option<PhysicsWorld>>>` handle table with 1-based `u32` world IDs (`0` on error) and packed `u64` generational handles for bodies, shapes, and joints:

- **World lifecycle & queries**: `clack3d_world_create`, `clack3d_world_destroy`, `clack3d_world_step`, `clack3d_world_body_count`, `clack3d_world_contact_count`, `clack3d_world_state_hash`, `clack3d_world_explode`, `clack3d_raycast_hit_t`.
- **Bodies & shapes**: `clack3d_body_create`, `clack3d_body_destroy`, `clack3d_body_add_box`, `clack3d_body_add_sphere`, `clack3d_body_add_capsule`, position/rotation/velocity getters (`pos_{x,y,z}`, `rot_{x,y,z,w}`, `vel_{x,y,z}`), `clack3d_body_set_vel`, `clack3d_body_apply_impulse`, `clack3d_body_is_awake`.
- **Joints**: `clack3d_joint_create_revolute`, `clack3d_joint_create_weld`, `clack3d_joint_create_distance`, `clack3d_joint_destroy`.

### Build Artifacts

`Makefile` drives all native and WebAssembly outputs via `clack`:

- **Native CLI (`make build`)**: Compiles `src/main.cl --release` into `build/clack3d` for running the 7 built-in benchmark scenes (`large_pyramid`, `many_pyramids`, `joint_grid`, `sleep`, `mesh_drop`, `buoyancy`, `convex_pile`).
- **Native Libraries (`make cdylib`, `make staticlib`)**: Compiles `src/lib.cl --release` into `build/libclack3d.dylib` (macOS) or `build/libclack3d.so` (Linux), `build/libclack3d.a`, and an auto-generated C header `build/clack3d.h` via `--emit-header`.
- **WebAssembly (`make wasm`)**: Compiles `src/lib.cl --release --target wasm32-wasi --crate-type cdylib` (configurable via `WASM_TARGET`) into `build/wasm/clack3d.wasm` alongside an auto-generated JS loader (`build/wasm/clack3d.js`) and TypeScript declarations (`build/wasm/clack3d.d.ts`) via `--emit-loader`.
- **Release Archives (`make dist`)**: Packages platform archives as `clack3d-<version>-macos-arm64.tar.gz` (or `macos-x86_64`, `linux-arm64`, `linux-x86_64`), `clack3d-<version>-wasm32.tar.gz`, and `SHA256SUMS.txt`.
