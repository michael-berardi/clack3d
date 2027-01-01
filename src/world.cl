// Clack3D — High-Performance PhysicsWorld v2:
//   - Generational Bodies/Shapes/Joints, Multi-Shape Compound Mass
//   - O(N) 3D Spatial Hash Broadphase + Static SAH BVH
//   - Persistent Zero-Spawn Worker Pool (mpsc::channel O(1) pointer moves)
//   - Parallel Narrowphase (Primitives + Hulls + TriMeshes) with strict deterministic pair_idx order
//   - Parallel Per-Batch Contact & Spherical-Joint Preparation
//   - Island-First Lock-Free Parallel Solver + Deterministic Spatial-Slab Giant-Island Parallelism
//   - Compact 52-byte Warm-Start Cache (zero scatter sort/binary_search!)
//   - Sleep/Wake, CCD, Spatial Queries, Events, Explosions, Buoyancy, Snapshots, Deterministic Hash

use crate::broadphase::*;
use crate::handle::*;
use crate::joints::*;
use crate::math::*;
use crate::narrowphase::*;
use crate::shapes::*;
use crate::solver::*;

#[derive(Clone, Copy, Debug)]
pub struct BodyDef {
    pub body_type: BodyType,
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub fixed_rotation: bool,
    pub is_bullet: bool,
    pub allow_sleep: bool,
    pub start_awake: bool,
    pub user_tag: i64,
}

impl BodyDef {
    pub fn dynamic(pos: Vec3) -> BodyDef {
        BodyDef {
            body_type: BodyType::Dynamic,
            pos,
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_scale: 1.0,
            fixed_rotation: false,
            is_bullet: false,
            allow_sleep: true,
            start_awake: true,
            user_tag: 0,
        }
    }

    pub fn static_body(pos: Vec3) -> BodyDef {
        let mut d = BodyDef::dynamic(pos);
        d.body_type = BodyType::Static;
        d.start_awake = false;
        d
    }

    pub fn kinematic(pos: Vec3) -> BodyDef {
        let mut d = BodyDef::dynamic(pos);
        d.body_type = BodyType::Kinematic;
        d
    }
}

#[derive(Clone, Debug)]
pub struct ShapeDef {
    pub geometry: ShapeGeometry,
    pub local_transform: Transform,
    pub material: Material,
    pub filter: Filter,
    pub is_sensor: bool,
    pub user_tag: i64,
}

impl ShapeDef {
    pub fn new(geometry: ShapeGeometry) -> ShapeDef {
        ShapeDef {
            geometry,
            local_transform: Transform::IDENTITY,
            material: Material::DEFAULT,
            filter: Filter::ALL,
            is_sensor: false,
            user_tag: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BodyRecord {
    pub id: BodyId,
    pub alive: bool,
    pub body_type: BodyType,
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub force: Vec3,
    pub torque: Vec3,
    pub mass: f32,
    pub inv_mass: f32,
    pub inertia_local: Vec3,
    pub inv_inertia_local: Vec3,
    pub local_com: Vec3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub fixed_rotation: bool,
    pub is_bullet: bool,
    pub allow_sleep: bool,
    pub awake: bool,
    pub sleep_time: f32,
    pub user_tag: i64,
    pub shapes: Vec<usize>,
}

#[derive(Clone, Debug)]
#[derive(Clone, Debug)]
pub struct ShapeRecord {
    pub id: ShapeId,
    pub alive: bool,
    pub enabled: bool,
    pub body_idx: usize,
    pub geometry: ShapeGeometry,
    pub local_transform: Transform,
    pub material: Material,
    pub filter: Filter,
    pub is_sensor: bool,
    pub user_tag: i64,
    pub world_aabb: Aabb,
    pub fat_aabb: Aabb,
}

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub body: BodyId,
    pub shape: ShapeId,
    pub user_tag: i64,
    pub body_tag: i64,
    pub t: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct ShapeCastHit {
    pub body: BodyId,
    pub shape: ShapeId,
    pub fraction: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct ContactEvent {
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub shape_a: ShapeId,
    pub shape_b: ShapeId,
    pub tag_a: i64,
    pub tag_b: i64,
    pub point: Vec3,
    pub normal: Vec3,
    pub separation: f32,
    pub normal_impulse: f32,
    pub approach_speed: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SensorEvent {
    pub sensor_shape: ShapeId,
    pub sensor_body: BodyId,
    pub visitor_shape: ShapeId,
    pub visitor_body: BodyId,
}

#[derive(Clone, Copy, Debug)]
pub struct BodySnapshot {
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub awake: bool,
    pub sleep_time: f32,
}

#[derive(Clone, Debug)]
pub struct WorldSnapshot {
    pub step_count: u64,
    pub bodies: Vec<BodySnapshot>,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldStats {
    pub body_count: usize,
    pub awake_bodies: usize,
    pub shape_count: usize,
    pub contact_count: usize,
    pub joint_count: usize,
    pub island_count: usize,
    pub step_count: u64,
}

fn uf_find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut Vec<usize>, a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb { parent[rb] = ra; } else { parent[ra] = rb; }
    }
}

#[derive(Clone, Copy, Debug)]
enum PrimGeo {
    Sphere(f32),
    Box(Vec3),
    Capsule(f32, f32),
}

#[derive(Clone, Copy, Debug)]
#[derive(Clone, Copy, Debug)]
#[derive(Clone, Copy, Debug)]
struct ContactPairMeta {
    alive: bool,
    is_sensor: bool,
    shape_a: u32,
    shape_b: u32,
    body_a: u32,
    body_b: u32,
}

#[derive(Clone, Copy, Debug)]
struct FastAabbPrim {
    body_idx: u32,
    kind: u8, // 0=Box, 1=Sphere, 2=ObbHull, 3=Other
    active_dyn: bool,
    is_identity_local: bool,
    hx: f32, hy: f32, hz: f32,
    cx: f32, cy: f32, cz: f32,
}

impl FastAabbPrim {
    const EMPTY: FastAabbPrim = FastAabbPrim { body_idx: 0, kind: 3, active_dyn: false, is_identity_local: true, hx: 0.0, hy: 0.0, hz: 0.0, cx: 0.0, cy: 0.0, cz: 0.0 };
}

#[derive(Clone, Copy, Debug)]
struct FastShapeMeta {
    prim: Option<PrimGeo>,
    local_xf: Transform,
    is_identity_local: bool,
}

fn collide_prim(a: PrimGeo, xf_a: Transform, b: PrimGeo, xf_b: Transform, spec: f32) -> Manifold {
    match (a, b) {
        (PrimGeo::Box(ha), PrimGeo::Box(hb)) => collide_box_box(xf_a, ha, xf_b, hb, spec),
        (PrimGeo::Sphere(ra), PrimGeo::Sphere(rb)) => collide_sphere_sphere(xf_a, ra, xf_b, rb, spec),
        (PrimGeo::Sphere(ra), PrimGeo::Box(hb)) => collide_sphere_box(xf_a, ra, xf_b, hb, spec),
        (PrimGeo::Box(ha), PrimGeo::Sphere(rb)) => collide_sphere_box(xf_b, rb, xf_a, ha, spec).flip(),
        (PrimGeo::Sphere(ra), PrimGeo::Capsule(hb, rb)) => collide_sphere_capsule(xf_a, ra, xf_b, hb, rb, spec),
        (PrimGeo::Capsule(ha, ra), PrimGeo::Sphere(rb)) => collide_sphere_capsule(xf_b, rb, xf_a, ha, ra, spec).flip(),
        (PrimGeo::Capsule(ha, ra), PrimGeo::Capsule(hb, rb)) => collide_capsule_capsule(xf_a, ha, ra, xf_b, hb, rb, spec),
        (PrimGeo::Capsule(ha, ra), PrimGeo::Box(hb)) => collide_capsule_box(xf_a, ha, ra, xf_b, hb, spec),
        (PrimGeo::Box(ha), PrimGeo::Capsule(hb, rb)) => collide_capsule_box(xf_b, hb, rb, xf_a, ha, spec).flip(),
    }
}

fn shape_to_prim(geo: &ShapeGeometry) -> Option<PrimGeo> {
    match geo {
        ShapeGeometry::Box { half } => Some(PrimGeo::Box(*half)),
        ShapeGeometry::Sphere { radius } => Some(PrimGeo::Sphere(*radius)),
        ShapeGeometry::Capsule { half_height, radius } => Some(PrimGeo::Capsule(*half_height, *radius)),
        _ => None,
    }
}

/// Fast open-addressed pair table mapping `(shape_a << 32) | shape_b` -> `contact_idx + 1`.
#[derive(Clone, Debug)]
struct PairMap {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    live: usize,
    tombs: usize,
}

const PAIR_TOMB: u32 = 4294967295;

impl PairMap {
    fn new(cap: usize) -> PairMap {
        let mut c: usize = 64;
        while c < cap { c = c * 2; }
        PairMap { keys: vec![0; c], vals: vec![0; c], mask: c - 1, live: 0, tombs: 0 }
    }

    fn clear(&mut self) {
        for i in 0..self.vals.len() { self.vals[i] = 0; }
        self.live = 0;
        self.tombs = 0;
    }

    fn hash(k: u64) -> usize {
        let mut x = k ^ (k >> 33);
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x = x ^ (x >> 33);
        x as usize
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut c: usize = 64;
        while c < new_cap { c = c * 2; }
        let mask = c - 1;
        let mut nk: Vec<u64> = vec![0; c];
        let mut nv: Vec<u32> = vec![0; c];
        for i in 0..self.vals.len() {
            let v = self.vals[i];
            if v != 0 && v != PAIR_TOMB {
                let k = self.keys[i];
                let mut slot = PairMap::hash(k) & mask;
                while nv[slot] != 0 { slot = (slot + 1) & mask; }
                nk[slot] = k;
                nv[slot] = v;
            }
        }
        self.keys = nk;
        self.vals = nv;
        self.mask = mask;
        self.tombs = 0;
    }

    fn contains(&self, key: u64) -> bool {
        let mut slot = PairMap::hash(key) & self.mask;
        loop {
            let v = self.vals[slot];
            if v == 0 { return false; }
            if v != PAIR_TOMB && self.keys[slot] == key { return true; }
            slot = (slot + 1) & self.mask;
        }
    }

    fn insert(&mut self, key: u64, contact_idx: u32) {
        if (self.live + self.tombs + 1) * 10 >= self.vals.len() * 6 {
            let target = if self.live * 2 >= self.vals.len() { self.vals.len() * 2 } else { self.vals.len() };
            self.rehash(target);
        }
        let mut slot = PairMap::hash(key) & self.mask;
        let mut first_tomb: i32 = -1;
        loop {
            let v = self.vals[slot];
            if v == 0 {
                let dst = if first_tomb >= 0 { self.tombs -= 1; first_tomb as usize } else { slot };
                self.keys[dst] = key;
                self.vals[dst] = contact_idx + 1;
                self.live += 1;
                return;
            }
            if v == PAIR_TOMB {
                if first_tomb < 0 { first_tomb = slot as i32; }
            } else if self.keys[slot] == key {
                self.vals[slot] = contact_idx + 1;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn remove(&mut self, key: u64) {
        let mut slot = PairMap::hash(key) & self.mask;
        loop {
            let v = self.vals[slot];
            if v == 0 { return; }
            if v != PAIR_TOMB && self.keys[slot] == key {
                self.vals[slot] = PAIR_TOMB;
                self.live -= 1;
                self.tombs += 1;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Shared zero-copy narrowphase snapshot (updated in-place via `Arc::make_mut` when workers are idle!).
#[derive(Clone, Debug)]
struct SharedNarrowBuf {
    poses: Vec<Transform>,
    body_spec: Vec<f32>,
    aabbs: Vec<Aabb>,
    metas: Vec<FastShapeMeta>,
    active: Vec<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
enum WorkerMsg {
    SolveBatchShared(usize, Vec<SolverBody>, Vec<SlabContactRef>, std::sync::Arc<Vec<ContactSlot>>, Vec<SlabJointRef>, std::sync::Arc<Vec<SphericalSlot>>, Vec<Joint>, f32, SolverConfig, u64),
    // Zero-copy shared narrowphase over range [lo..hi) of `buf.active`!
    NarrowRange(
        std::sync::Arc<SharedNarrowBuf>,
        std::sync::Arc<Vec<ContactSlot>>,
        Option<std::sync::Arc<TriangleMesh>>,
        i32,
        Transform,
        Option<std::sync::Arc<ConvexHull>>,
        usize, usize, f32,
    ),
    // Persistent Spatial-Slab worker messages (builds slab IN PARALLEL from shared contacts!)
    SlabInitShared(usize, Vec<SolverBody>, Vec<SlabContactRef>, std::sync::Arc<Vec<ContactSlot>>, Vec<SlabJointRef>, std::sync::Arc<Vec<SphericalSlot>>, Vec<u32>, f32, SolverConfig, u64),
    SlabPush(Vec<BodyState>, f32, f32, SolverConfig),
    SlabRelax(Vec<BodyState>, f32, f32, SolverConfig),
    SlabFinish(Vec<BodyState>, SolverConfig),
    Shutdown,
}

#[cfg(not(target_arch = "wasm32"))]
enum WorkerReply {
    BatchDone(usize, SlabResult),
    NarrowRangeDone(Vec<(u32, Manifold)>, Vec<u32>, Vec<(u32, i8)>),
    SlabReady(usize),
    SlabSeamOut(Vec<BodyState>),
}

#[cfg(not(target_arch = "wasm32"))]
fn run_narrow_range(
    buf: &SharedNarrowBuf,
    contacts: &Vec<ContactSlot>,
    opt_mesh: &Option<std::sync::Arc<TriangleMesh>>,
    mesh_shape: i32,
    mesh_xf: Transform,
    opt_hull: &Option<std::sync::Arc<ConvexHull>>,
    lo: usize, hi: usize, spec: f32,
) -> (Vec<(u32, Manifold)>, Vec<u32>, Vec<(u32, i8)>) {
    let mut hits: Vec<(u32, Manifold)> = Vec::with_capacity((hi - lo) / 2 + 1);
    let mut fallback: Vec<u32> = Vec::new();
    let mut axis_upd: Vec<(u32, i8)> = Vec::new();
    for ai in lo..hi {
        let ci = buf.active[ai] as usize;
        let slot = &contacts[ci];
        let sa = slot.shape_a as usize;
        let sb = slot.shape_b as usize;
        if !buf.aabbs[sa].overlaps(buf.aabbs[sb]) { continue; }
        let ba = slot.body_a as usize;
        let bb = slot.body_b as usize;
        let ma = buf.metas[sa];
        let mb = buf.metas[sb];
        let xf_a = if ma.is_identity_local { buf.poses[ba] } else { buf.poses[ba].mul(ma.local_xf) };
        let xf_b = if mb.is_identity_local { buf.poses[bb] } else { buf.poses[bb].mul(mb.local_xf) };
        if let (Some(ga), Some(gb)) = (ma.prim, mb.prim) {
            let m = collide_prim(ga, xf_a, gb, xf_b, spec);
            if m.count > 0 { hits.push((ci as u32, m)); }
            continue;
        }
        if mesh_shape >= 0 {
            if let Some(ref msh) = opt_mesh {
                if (sa as i32) == mesh_shape {
                    if let Some(gb) = mb.prim {
                        let g = match gb {
                            PrimGeo::Box(h) => ShapeGeometry::Box { half: h },
                            PrimGeo::Sphere(r) => ShapeGeometry::Sphere { radius: r },
                            PrimGeo::Capsule(hh, r) => ShapeGeometry::Capsule { half_height: hh, radius: r },
                        };
                        let m = collide_trimesh_convex(msh, mesh_xf, &g, xf_b, buf.body_spec[bb]);
                        if m.count > 0 { hits.push((ci as u32, m)); }
                        continue;
                    }
                } else if (sb as i32) == mesh_shape {
                    if let Some(ga) = ma.prim {
                        let g = match ga {
                            PrimGeo::Box(h) => ShapeGeometry::Box { half: h },
                            PrimGeo::Sphere(r) => ShapeGeometry::Sphere { radius: r },
                            PrimGeo::Capsule(hh, r) => ShapeGeometry::Capsule { half_height: hh, radius: r },
                        };
                        let m = collide_trimesh_convex(msh, mesh_xf, &g, xf_a, buf.body_spec[ba]);
                        if m.count > 0 { hits.push((ci as u32, m.flip())); }
                        continue;
                    }
                }
            }
        }
        if ma.prim.is_none() && mb.prim.is_none() {
            if let Some(ref h) = opt_hull {
                let old_ax = slot.cached_axis;
                let (m, new_ax) = collide_hull_hull_cached(h, xf_a, h, xf_b, spec, old_ax);
                if new_ax != old_ax { axis_upd.push((ci as u32, new_ax)); }
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        fallback.push(ci as u32);
    }
    (hits, fallback, axis_upd)
}

#[cfg(not(target_arch = "wasm32"))]
struct PersistentPool {
    txs: Vec<std::sync::mpsc::Sender<WorkerMsg>>,
    rxs: Vec<std::sync::mpsc::Receiver<WorkerReply>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PersistentPool {
    fn new(worker_threads: usize) -> PersistentPool {
        let mut txs = Vec::with_capacity(worker_threads);
        let mut rxs = Vec::with_capacity(worker_threads);
        for _ in 0..worker_threads {
            let (tx_in, rx_in) = std::sync::mpsc::channel::<WorkerMsg>();
            let (tx_out, rx_out) = std::sync::mpsc::channel::<WorkerReply>();
            std::thread::spawn(move || {
                let mut active_slab = PreparedSlab::empty();
                let mut active_slab_idx: usize = 0;
                let mut active_seam_locals: Vec<u32> = Vec::new();
                while let Ok(msg) = rx_in.recv() {
                    match msg {
                        WorkerMsg::SolveBatchShared(idx, bodies, crefs, shared_c, srefs, shared_s, joints, dt, cfg, prev_step) => {
                            let done = solve_batch_reusable(&mut active_slab, bodies, &crefs, &shared_c, &srefs, &shared_s, joints, dt, cfg, prev_step);
                            drop(shared_c);
                            drop(shared_s);
                            let _ = tx_out.send(WorkerReply::BatchDone(idx, done));
                        }
                        WorkerMsg::NarrowRange(buf, contacts, opt_mesh, mesh_shape, mesh_xf, opt_hull, lo, hi, spec) => {
                            let (hits, fb, axu) = run_narrow_range(&buf, &contacts, &opt_mesh, mesh_shape, mesh_xf, &opt_hull, lo, hi, spec);
                            drop(buf);
                            drop(contacts);
                            drop(opt_mesh);
                            drop(opt_hull);
                            let _ = tx_out.send(WorkerReply::NarrowRangeDone(hits, fb, axu));
                        }
                        WorkerMsg::SlabInitShared(s_idx, bodies, crefs, shared_c, srefs, shared_s, seam_locals, dt, cfg, prev_step) => {
                            active_slab_idx = s_idx;
                            active_seam_locals = seam_locals;
                            reuse_slab_shared(&mut active_slab, bodies, &crefs, &shared_c, &srefs, &shared_s, Vec::new(), dt, cfg, prev_step);
                            drop(shared_c);
                            drop(shared_s);
                            let _ = tx_out.send(WorkerReply::SlabReady(s_idx));
                        }
                        WorkerMsg::SlabPush(in_st, h, inv_h, cfg) => {
                            for k in 0..in_st.len() {
                                active_slab.st[active_seam_locals[k] as usize] = in_st[k];
                            }
                            step_slab_push(&mut active_slab, h, inv_h, cfg);
                            let mut out: Vec<BodyState> = Vec::with_capacity(active_seam_locals.len());
                            for k in 0..active_seam_locals.len() {
                                out.push(active_slab.st[active_seam_locals[k] as usize]);
                            }
                            let _ = tx_out.send(WorkerReply::SlabSeamOut(out));
                        }
                        WorkerMsg::SlabRelax(in_st, h, inv_h, cfg) => {
                            for k in 0..in_st.len() {
                                active_slab.st[active_seam_locals[k] as usize] = in_st[k];
                            }
                            step_slab_relax(&mut active_slab, h, inv_h, cfg);
                            let mut out: Vec<BodyState> = Vec::with_capacity(active_seam_locals.len());
                            for k in 0..active_seam_locals.len() {
                                out.push(active_slab.st[active_seam_locals[k] as usize]);
                            }
                            let _ = tx_out.send(WorkerReply::SlabSeamOut(out));
                        }
                        WorkerMsg::SlabFinish(in_st, cfg) => {
                            for k in 0..in_st.len() {
                                active_slab.st[active_seam_locals[k] as usize] = in_st[k];
                            }
                            let done = finish_slab_to_result(&mut active_slab, cfg, true);
                            let _ = tx_out.send(WorkerReply::BatchDone(active_slab_idx, done));
                        }
                        WorkerMsg::Shutdown => break,
                    }
                }
            });
            txs.push(tx_in);
            rxs.push(rx_out);
        }
        PersistentPool { txs, rxs }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PersistentPool {
    fn drop(&mut self) {
        for i in 0..self.txs.len() {
            let _ = self.txs[i].send(WorkerMsg::Shutdown);
        }
    }
}

pub struct PhysicsWorld {
    pub config: SolverConfig,
    pub bodies: Vec<BodyRecord>,
    body_free: Vec<usize>,
    pub shapes: Vec<ShapeRecord>,
    shape_free: Vec<usize>,
    pub joints: Vec<Joint>,
    joint_free: Vec<usize>,
    pub broadphase: BroadPhase,
    // Shared zero-copy Persistent Contact Table (`Arc` for O(1) zero-copy parallel prep & narrowphase!)
    contacts: std::sync::Arc<Vec<ContactSlot>>,
    contact_meta: Vec<ContactPairMeta>,
    body_awake_u8: Vec<u8>,
    body_deg_buf: Vec<u32>,
    contact_free: Vec<u32>,
    pair_map: PairMap,
    // Hot SoA arrays (fit in L2 cache!)
    shape_world_aabb: Vec<Aabb>,
    shape_fat_aabb: Vec<Aabb>,
    shape_moved_stamp: Vec<u64>,
    shape_aabb_prim: Vec<FastAabbPrim>,
    sph_slots: std::sync::Arc<Vec<SphericalSlot>>,
    topology_dirty: bool,
    shared_narrow: std::sync::Arc<SharedNarrowBuf>,
    pub step_count: u64,
    pub last_contact_count: usize,
    pub last_island_count: usize,
    pub prof_broad_ns: u64,
    pub prof_narrow_ns: u64,
    pub prof_island_ns: u64,
    pub prof_solve_ns: u64,
    pub prof_scatter_ns: u64,
    pub prof_build_ns: u64,
    pub prof_push_ns: u64,
    pub prof_seam_ns: u64,
    pub prof_finish_ns: u64,
    pub prof_seam_cnt: u64,
    pub prof_arc_clones: u64,
    pub contact_events: Vec<ContactEvent>,
    pub sensor_events: Vec<SensorEvent>,
    pub joint_break_events: Vec<JointBreakEvent>,
    pub sleep_events: Vec<(BodyId, bool)>,
    // Reusable scratch buffers
    pair_buf: Vec<BroadPair>,
    moved_buf: Vec<BroadProxy>,
    active_contacts: Vec<u32>,
    uf_parent: Vec<usize>,
    root_awake: Vec<bool>,
    root_to_island: Vec<i32>,
    body_local_buf: Vec<i32>,
    body_slab_buf: Vec<u8>,
    body_seam_buf: Vec<i32>,
    local_slabs: Vec<PreparedSlab>,
    seam_slab: PreparedSlab,
    can_any_collide_cached: bool,
    new_pairs_buf: Vec<BroadPair>,

    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<PersistentPool>,
    #[cfg(not(target_arch = "wasm32"))]
    pool_workers: usize,
    #[cfg(not(target_arch = "wasm32"))]
    cached_mesh_shape: i32,
    #[cfg(not(target_arch = "wasm32"))]
    cached_mesh_arc: Option<std::sync::Arc<TriangleMesh>>,
    #[cfg(not(target_arch = "wasm32"))]
    cached_hull_sig: u64,
    #[cfg(not(target_arch = "wasm32"))]
    cached_hull_arc: Option<std::sync::Arc<ConvexHull>>,
}

impl PhysicsWorld {
    pub fn new(config: SolverConfig) -> PhysicsWorld {
        PhysicsWorld {
            config,
            bodies: Vec::new(),
            body_free: Vec::new(),
            shapes: Vec::new(),
            shape_free: Vec::new(),
            joints: Vec::new(),
            joint_free: Vec::new(),
            broadphase: BroadPhase::new(),
            contacts: std::sync::Arc::new(Vec::new()),
            contact_meta: Vec::new(),
            body_awake_u8: Vec::new(),
            body_deg_buf: Vec::new(),
            contact_free: Vec::new(),
            pair_map: PairMap::new(1024),
            shape_world_aabb: Vec::new(),
            shape_fat_aabb: Vec::new(),
            shape_moved_stamp: Vec::new(),
            shape_aabb_prim: Vec::new(),
            sph_slots: std::sync::Arc::new(Vec::new()),
            topology_dirty: true,
            shared_narrow: std::sync::Arc::new(SharedNarrowBuf {
                poses: Vec::new(), body_spec: Vec::new(), aabbs: Vec::new(), metas: Vec::new(), active: Vec::new(),
            }),
            step_count: 0,
            last_contact_count: 0,
            last_island_count: 0,
            prof_broad_ns: 0,
            prof_narrow_ns: 0,
            prof_island_ns: 0,
            prof_solve_ns: 0,
            prof_scatter_ns: 0,
            prof_build_ns: 0,
            prof_push_ns: 0,
            prof_seam_ns: 0,
            prof_finish_ns: 0,
            prof_seam_cnt: 0,
            prof_arc_clones: 0,
            contact_events: Vec::new(),
            sensor_events: Vec::new(),
            joint_break_events: Vec::new(),
            sleep_events: Vec::new(),
            pair_buf: Vec::new(),
            moved_buf: Vec::new(),
            active_contacts: Vec::new(),
            uf_parent: Vec::new(),
            root_awake: Vec::new(),
            root_to_island: Vec::new(),
            body_local_buf: Vec::new(),
            body_slab_buf: Vec::new(),
            body_seam_buf: Vec::new(),
            local_slabs: { let mut v = Vec::with_capacity(6); for _ in 0..6 { v.push(PreparedSlab::empty()); } v },
            seam_slab: PreparedSlab::empty(),
            can_any_collide_cached: true,
            new_pairs_buf: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            pool: None,
            #[cfg(not(target_arch = "wasm32"))]
            pool_workers: 0,
            #[cfg(not(target_arch = "wasm32"))]
            cached_mesh_shape: -1,
            #[cfg(not(target_arch = "wasm32"))]
            cached_mesh_arc: None,
            #[cfg(not(target_arch = "wasm32"))]
            cached_hull_sig: 0,
            #[cfg(not(target_arch = "wasm32"))]
            cached_hull_arc: None,
        }
    }

    pub fn default() -> PhysicsWorld {
        PhysicsWorld::new(SolverConfig::default())
    }

    pub fn set_worker_count(&mut self, workers: usize) {
        self.config.worker_count = if workers < 1 { 1 } else { workers };
    }

    fn sync_shape_soa(&mut self, s_idx: usize, world_aabb: Aabb) {
        while self.shape_world_aabb.len() <= s_idx {
            self.shape_world_aabb.push(Aabb::EMPTY);
            self.shape_fat_aabb.push(Aabb::EMPTY);
            self.shape_moved_stamp.push(0);
            self.shape_aabb_prim.push(FastAabbPrim::EMPTY);
        }
        self.shape_world_aabb[s_idx] = world_aabb;
        self.shape_fat_aabb[s_idx] = Aabb::EMPTY;
        self.shape_moved_stamp[s_idx] = 0;
        let b_idx = self.shapes[s_idx].body_idx;
        let is_dyn_s = self.bodies[b_idx].body_type != BodyType::Static;
        let lxf0 = self.shapes[s_idx].local_transform;
        let is_id0 = lxf0.pos.length_sq() < 1.0e-12 && (lxf0.rot.x * lxf0.rot.x + lxf0.rot.y * lxf0.rot.y + lxf0.rot.z * lxf0.rot.z) < 1.0e-12;
        let fap = match &self.shapes[s_idx].geometry {
            ShapeGeometry::Box { half } => FastAabbPrim { body_idx: b_idx as u32, kind: 0, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: half.x, hy: half.y, hz: half.z, cx: 0.0, cy: 0.0, cz: 0.0 },
            ShapeGeometry::Sphere { radius } => FastAabbPrim { body_idx: b_idx as u32, kind: 1, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: *radius, hy: *radius, hz: *radius, cx: 0.0, cy: 0.0, cz: 0.0 },
            ShapeGeometry::ConvexHull(hull) => {
                let lc = hull.local_aabb.center();
                let lh = hull.local_aabb.max.sub(hull.local_aabb.min).mul(0.5);
                FastAabbPrim { body_idx: b_idx as u32, kind: 2, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: lh.x, hy: lh.y, hz: lh.z, cx: lc.x, cy: lc.y, cz: lc.z }
            }
            _ => FastAabbPrim { body_idx: b_idx as u32, kind: 3, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: 0.0, hy: 0.0, hz: 0.0, cx: 0.0, cy: 0.0, cz: 0.0 },
        };
        self.shape_aabb_prim[s_idx] = fap;

        let sn = std::sync::Arc::make_mut(&mut self.shared_narrow);
        let prim = shape_to_prim(&self.shapes[s_idx].geometry);
        let lxf = self.shapes[s_idx].local_transform;
        let is_id = lxf.pos.length_sq() < 1.0e-12 && (lxf.rot.x * lxf.rot.x + lxf.rot.y * lxf.rot.y + lxf.rot.z * lxf.rot.z) < 1.0e-12;
        while sn.metas.len() <= s_idx {
            sn.metas.push(FastShapeMeta { prim: None, local_xf: Transform::IDENTITY, is_identity_local: true });
        }
        sn.metas[s_idx] = FastShapeMeta { prim, local_xf: lxf, is_identity_local: is_id };
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_pool(&mut self, workers: usize) {
        let needed = if workers > 1 { workers - 1 } else { 0 };
        if needed == 0 { return; }
        if self.pool.is_none() || self.pool_workers != needed {
            self.pool = Some(PersistentPool::new(needed));
            self.pool_workers = needed;
        }
    }

    // -------------------------------------------------------------------------
    // Body Lifecycle & Manipulation
    // -------------------------------------------------------------------------

    pub fn create_body(&mut self, def: BodyDef) -> BodyId {
        let idx = if let Some(free_i) = self.body_free.pop() {
            let gen = self.bodies[free_i].id.generation.wrapping_add(1).max(1);
            let id = BodyId { index: free_i as u32, generation: gen };
            self.bodies[free_i] = BodyRecord {
                id, alive: true, body_type: def.body_type,
                pos: def.pos, rot: def.rot.normalize(), vel: def.vel, ang_vel: def.ang_vel,
                force: Vec3::ZERO, torque: Vec3::ZERO,
                mass: 0.0, inv_mass: 0.0, inertia_local: Vec3::ZERO, inv_inertia_local: Vec3::ZERO, local_com: Vec3::ZERO,
                linear_damping: def.linear_damping, angular_damping: def.angular_damping, gravity_scale: def.gravity_scale,
                fixed_rotation: def.fixed_rotation, is_bullet: def.is_bullet, allow_sleep: def.allow_sleep,
                awake: if def.body_type == BodyType::Dynamic { def.start_awake } else { false },
                sleep_time: 0.0, user_tag: def.user_tag, shapes: Vec::new(),
            };
            free_i
        } else {
            let idx = self.bodies.len();
            let id = BodyId { index: idx as u32, generation: 1 };
            self.bodies.push(BodyRecord {
                id, alive: true, body_type: def.body_type,
                pos: def.pos, rot: def.rot.normalize(), vel: def.vel, ang_vel: def.ang_vel,
                force: Vec3::ZERO, torque: Vec3::ZERO,
                mass: 0.0, inv_mass: 0.0, inertia_local: Vec3::ZERO, inv_inertia_local: Vec3::ZERO, local_com: Vec3::ZERO,
                linear_damping: def.linear_damping, angular_damping: def.angular_damping, gravity_scale: def.gravity_scale,
                fixed_rotation: def.fixed_rotation, is_bullet: def.is_bullet, allow_sleep: def.allow_sleep,
                awake: if def.body_type == BodyType::Dynamic { def.start_awake } else { false },
                sleep_time: 0.0, user_tag: def.user_tag, shapes: Vec::new(),
            });
            idx
        };
        if def.body_type == BodyType::Static { self.broadphase.static_bvh.dirty = true; }
        self.bodies[idx].id
    }

    pub fn is_body_valid(&self, id: BodyId) -> bool {
        let i = id.index as usize;
        i < self.bodies.len() && self.bodies[i].alive && self.bodies[i].id.generation == id.generation
    }

    pub fn destroy_body(&mut self, id: BodyId) {
        if !self.is_body_valid(id) { return; }
        let idx = id.index as usize;
        let is_static = self.bodies[idx].body_type == BodyType::Static;
        let shape_list = self.bodies[idx].shapes.clone();
        for si in 0..shape_list.len() {
            let s_idx = shape_list[si];
            if s_idx < self.shapes.len() && self.shapes[s_idx].alive {
                self.shapes[s_idx].alive = false;
                if s_idx < self.shape_aabb_prim.len() { self.shape_aabb_prim[s_idx].active_dyn = false; }
                self.broadphase.invalidate_shape(s_idx);
                self.topology_dirty = true;
                self.shape_free.push(s_idx);
            }
        }
        for ji in 0..self.joints.len() {
            if self.joints[ji].alive && (self.joints[ji].body_a == idx || self.joints[ji].body_b == idx) {
                self.joints[ji].alive = false;
                self.joint_free.push(ji);
            }
        }
        self.bodies[idx].shapes.clear();
        self.bodies[idx].alive = false;
        self.body_free.push(idx);
        if is_static { self.broadphase.static_bvh.dirty = true; }
    }

    pub fn attach_shape(&mut self, body_id: BodyId, def: ShapeDef) -> ShapeId {
        if !self.is_body_valid(body_id) { return ShapeId::INVALID; }
        let b_idx = body_id.index as usize;
        let body_xf = Transform::new(self.bodies[b_idx].pos, self.bodies[b_idx].rot);
        let world_xf = body_xf.mul(def.local_transform);
        let aabb = def.geometry.compute_aabb(world_xf);

        let s_idx = if let Some(free_i) = self.shape_free.pop() {
            let gen = self.shapes[free_i].id.generation.wrapping_add(1).max(1);
            let id = ShapeId { index: free_i as u32, generation: gen };
            self.shapes[free_i] = ShapeRecord {
                id, alive: true, enabled: true, body_idx: b_idx,
                geometry: def.geometry, local_transform: def.local_transform,
                material: def.material, filter: def.filter,
                is_sensor: def.is_sensor, user_tag: def.user_tag, world_aabb: aabb, fat_aabb: Aabb::EMPTY,
            };
            free_i
        } else {
            let idx = self.shapes.len();
            let id = ShapeId { index: idx as u32, generation: 1 };
            self.shapes.push(ShapeRecord {
                id, alive: true, enabled: true, body_idx: b_idx,
                geometry: def.geometry, local_transform: def.local_transform,
                material: def.material, filter: def.filter,
                is_sensor: def.is_sensor, user_tag: def.user_tag, world_aabb: aabb, fat_aabb: Aabb::EMPTY,
            });
            idx
        };

        self.sync_shape_soa(s_idx, aabb);
        self.topology_dirty = true;
        self.bodies[b_idx].shapes.push(s_idx);
        self.recompute_body_mass(b_idx);
        if self.bodies[b_idx].body_type == BodyType::Static {
            self.broadphase.static_bvh.dirty = true;
            #[cfg(not(target_arch = "wasm32"))]
            { self.cached_mesh_shape = -1; self.cached_mesh_arc = None; }
        }
        self.shapes[s_idx].id
    }

    pub fn set_shape_enabled(&mut self, shape_id: ShapeId, enabled: bool) {
        let i = shape_id.index as usize;
        if i < self.shapes.len() && self.shapes[i].alive && self.shapes[i].id.generation == shape_id.generation {
            self.shapes[i].enabled = enabled;
            self.topology_dirty = true;
            if i < self.shape_aabb_prim.len() { self.shape_aabb_prim[i].active_dyn = enabled && self.bodies[self.shapes[i].body_idx].body_type != BodyType::Static; }
            if enabled { self.shapes[i].fat_aabb = Aabb::EMPTY; if i < self.shape_fat_aabb.len() { self.shape_fat_aabb[i] = Aabb::EMPTY; } } else { self.broadphase.invalidate_shape(i); }
            if self.bodies[self.shapes[i].body_idx].body_type == BodyType::Static {
                self.broadphase.static_bvh.dirty = true;
            }
        }
    }

    pub fn destroy_shape(&mut self, shape_id: ShapeId) {
        let i = shape_id.index as usize;
        if i < self.shapes.len() && self.shapes[i].alive && self.shapes[i].id.generation == shape_id.generation {
            let b_idx = self.shapes[i].body_idx;
            self.shapes[i].alive = false;
            if i < self.shape_aabb_prim.len() { self.shape_aabb_prim[i].active_dyn = false; }
            self.broadphase.invalidate_shape(i);
            self.topology_dirty = true;
            self.shape_free.push(i);
            let mut k: usize = 0;
            while k < self.bodies[b_idx].shapes.len() {
                if self.bodies[b_idx].shapes[k] == i {
                    self.bodies[b_idx].shapes.swap_remove(k);
                } else {
                    k += 1;
                }
            }
            self.recompute_body_mass(b_idx);
            if self.bodies[b_idx].body_type == BodyType::Static {
                self.broadphase.static_bvh.dirty = true;
            }
        }
    }

    pub fn recompute_body_mass(&mut self, b_idx: usize) {
        if self.bodies[b_idx].body_type != BodyType::Dynamic {
            self.bodies[b_idx].mass = 0.0;
            self.bodies[b_idx].inv_mass = 0.0;
            self.bodies[b_idx].inertia_local = Vec3::ZERO;
            self.bodies[b_idx].inv_inertia_local = Vec3::ZERO;
            self.bodies[b_idx].local_com = Vec3::ZERO;
            return;
        }
        let mut total_m: f32 = 0.0;
        let mut com_num = Vec3::ZERO;
        let n = self.bodies[b_idx].shapes.len();
        for k in 0..n {
            let s_idx = self.bodies[b_idx].shapes[k];
            if !self.shapes[s_idx].alive || self.shapes[s_idx].is_sensor { continue; }
            let md = self.shapes[s_idx].geometry.compute_mass(self.shapes[s_idx].material.density);
            if md.mass > 0.0 {
                let c_local = self.shapes[s_idx].local_transform.transform_point(md.center);
                total_m += md.mass;
                com_num = com_num.add(c_local.mul(md.mass));
            }
        }
        if total_m <= 1.0e-8 {
            self.bodies[b_idx].mass = 0.0;
            self.bodies[b_idx].inv_mass = 0.0;
            self.bodies[b_idx].inertia_local = Vec3::ZERO;
            self.bodies[b_idx].inv_inertia_local = Vec3::ZERO;
            self.bodies[b_idx].local_com = Vec3::ZERO;
            return;
        }
        let com = com_num.mul(1.0 / total_m);
        let mut ix: f32 = 0.0;
        let mut iy: f32 = 0.0;
        let mut iz: f32 = 0.0;
        for k in 0..n {
            let s_idx = self.bodies[b_idx].shapes[k];
            if !self.shapes[s_idx].alive || self.shapes[s_idx].is_sensor { continue; }
            let md = self.shapes[s_idx].geometry.compute_mass(self.shapes[s_idx].material.density);
            if md.mass > 0.0 {
                let r = self.shapes[s_idx].local_transform.transform_point(md.center).sub(com);
                let rm = self.shapes[s_idx].local_transform.rot.to_mat3();
                let ri_x = rm.c0.x * rm.c0.x * md.inertia.x + rm.c1.x * rm.c1.x * md.inertia.y + rm.c2.x * rm.c2.x * md.inertia.z;
                let ri_y = rm.c0.y * rm.c0.y * md.inertia.x + rm.c1.y * rm.c1.y * md.inertia.y + rm.c2.y * rm.c2.y * md.inertia.z;
                let ri_z = rm.c0.z * rm.c0.z * md.inertia.x + rm.c1.z * rm.c1.z * md.inertia.y + rm.c2.z * rm.c2.z * md.inertia.z;
                ix += ri_x + md.mass * (r.y * r.y + r.z * r.z);
                iy += ri_y + md.mass * (r.x * r.x + r.z * r.z);
                iz += ri_z + md.mass * (r.x * r.x + r.y * r.y);
            }
        }
        let min_i = total_m * 1.0e-4;
        let inertia = Vec3::new(ix.max(min_i), iy.max(min_i), iz.max(min_i));
        self.bodies[b_idx].mass = total_m;
        self.bodies[b_idx].inv_mass = 1.0 / total_m;
        self.bodies[b_idx].inertia_local = inertia;
        self.bodies[b_idx].inv_inertia_local = if self.bodies[b_idx].fixed_rotation {
            Vec3::ZERO
        } else {
            Vec3::new(1.0 / inertia.x, 1.0 / inertia.y, 1.0 / inertia.z)
        };
        self.bodies[b_idx].local_com = com;
    }

    pub fn get_body_transform(&self, id: BodyId) -> Transform {
        if !self.is_body_valid(id) { return Transform::IDENTITY; }
        let b = &self.bodies[id.index as usize];
        Transform::new(b.pos, b.rot)
    }

    pub fn get_body_pos(&self, id: BodyId) -> Vec3 {
        if !self.is_body_valid(id) { return Vec3::ZERO; }
        self.bodies[id.index as usize].pos
    }

    pub fn get_body_rot(&self, id: BodyId) -> Quat {
        if !self.is_body_valid(id) { return Quat::IDENTITY; }
        self.bodies[id.index as usize].rot
    }

    pub fn get_body_vel(&self, id: BodyId) -> Vec3 {
        if !self.is_body_valid(id) { return Vec3::ZERO; }
        self.bodies[id.index as usize].vel
    }

    pub fn get_body_ang_vel(&self, id: BodyId) -> Vec3 {
        if !self.is_body_valid(id) { return Vec3::ZERO; }
        self.bodies[id.index as usize].ang_vel
    }

    pub fn is_body_awake(&self, id: BodyId) -> bool {
        if !self.is_body_valid(id) { return false; }
        self.bodies[id.index as usize].awake
    }

    pub fn get_body_mass_props(&self, id: BodyId) -> (Vec3, f32) {
        if !self.is_body_valid(id) { return (Vec3::ZERO, 0.0); }
        let b = &self.bodies[id.index as usize];
        (b.pos.add(b.rot.rotate(b.local_com)), b.mass)
    }

    pub fn set_body_transform(&mut self, id: BodyId, pos: Vec3, rot: Quat) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        self.bodies[i].pos = pos;
        self.bodies[i].rot = rot.normalize();
        if self.bodies[i].body_type == BodyType::Static {
            self.broadphase.static_bvh.dirty = true;
        } else {
            self.bodies[i].awake = true;
            self.bodies[i].sleep_time = 0.0;
            for k in 0..self.bodies[i].shapes.len() {
                let si = self.bodies[i].shapes[k];
                self.shapes[si].fat_aabb = Aabb::EMPTY;
                if si < self.shape_fat_aabb.len() { self.shape_fat_aabb[si] = Aabb::EMPTY; }
            }
        }
    }

    pub fn set_body_velocity(&mut self, id: BodyId, vel: Vec3, ang_vel: Vec3) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        self.bodies[i].vel = vel;
        self.bodies[i].ang_vel = ang_vel;
        if self.bodies[i].body_type == BodyType::Dynamic && (vel.length_sq() > 0.0 || ang_vel.length_sq() > 0.0) {
            self.bodies[i].awake = true;
            self.bodies[i].sleep_time = 0.0;
        }
    }

    pub fn set_body_bullet(&mut self, id: BodyId, bullet: bool) {
        if !self.is_body_valid(id) { return; }
        self.bodies[id.index as usize].is_bullet = bullet;
    }

    pub fn set_body_friction(&mut self, id: BodyId, friction: f32) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        for k in 0..self.bodies[i].shapes.len() {
            let s_idx = self.bodies[i].shapes[k];
            if self.shapes[s_idx].alive { self.shapes[s_idx].material.friction = friction; }
        }
    }

    pub fn wake_body(&mut self, id: BodyId) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        if self.bodies[i].body_type == BodyType::Dynamic {
            self.bodies[i].awake = true;
            self.bodies[i].sleep_time = 0.0;
        }
    }

    pub fn wake_aabb(&mut self, region: Aabb) {
        for i in 0..self.bodies.len() {
            if !self.bodies[i].alive || self.bodies[i].body_type != BodyType::Dynamic || self.bodies[i].awake { continue; }
            let xf = Transform::new(self.bodies[i].pos, self.bodies[i].rot);
            for k in 0..self.bodies[i].shapes.len() {
                let s_idx = self.bodies[i].shapes[k];
                if !self.shapes[s_idx].alive { continue; }
                let bb = self.shapes[s_idx].geometry.compute_aabb(xf.mul(self.shapes[s_idx].local_transform));
                if bb.overlaps(region) {
                    self.bodies[i].awake = true;
                    self.bodies[i].sleep_time = 0.0;
                    break;
                }
            }
        }
    }

    pub fn apply_force(&mut self, id: BodyId, force: Vec3) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        if self.bodies[i].body_type != BodyType::Dynamic { return; }
        self.bodies[i].force = self.bodies[i].force.add(force);
        self.bodies[i].awake = true;
        self.bodies[i].sleep_time = 0.0;
    }

    pub fn apply_torque(&mut self, id: BodyId, torque: Vec3) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        if self.bodies[i].body_type != BodyType::Dynamic { return; }
        self.bodies[i].torque = self.bodies[i].torque.add(torque);
        self.bodies[i].awake = true;
        self.bodies[i].sleep_time = 0.0;
    }

    pub fn set_body_type(&mut self, id: BodyId, body_type: BodyType) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        if self.bodies[i].body_type == body_type { return; }
        let was_static = self.bodies[i].body_type == BodyType::Static;
        self.bodies[i].body_type = body_type;
        self.recompute_body_mass(i);
        self.bodies[i].awake = body_type != BodyType::Static;
        self.bodies[i].sleep_time = 0.0;
        let is_dyn_s = body_type != BodyType::Static;
        for k in 0..self.bodies[i].shapes.len() {
            let si = self.bodies[i].shapes[k];
            self.shapes[si].fat_aabb = Aabb::EMPTY;
            if si < self.shape_fat_aabb.len() { self.shape_fat_aabb[si] = Aabb::EMPTY; }
            if si < self.shape_aabb_prim.len() { self.shape_aabb_prim[si].active_dyn = is_dyn_s && self.shapes[si].enabled; }
            if !is_dyn_s { self.broadphase.invalidate_shape(si); }
        }
        if was_static || body_type == BodyType::Static {
            self.broadphase.static_bvh.dirty = true;
        }
        self.topology_dirty = true;
    }

    pub fn apply_torque_impulse(&mut self, id: BodyId, torque_impulse: Vec3) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        if self.bodies[i].body_type != BodyType::Dynamic || self.bodies[i].fixed_rotation { return; }
        let inv_i = Mat3::world_inv_inertia(self.bodies[i].rot, self.bodies[i].inv_inertia_local);
        let dw = inv_i.mul_vec(torque_impulse);
        self.bodies[i].ang_vel = self.bodies[i].ang_vel.add(dw);
        self.bodies[i].awake = true;
        self.bodies[i].sleep_time = 0.0;
    }

    pub fn apply_impulse(&mut self, id: BodyId, impulse: Vec3, world_point: Vec3) {
        if !self.is_body_valid(id) { return; }
        let i = id.index as usize;
        if self.bodies[i].body_type != BodyType::Dynamic { return; }
        let inv_m = self.bodies[i].inv_mass;
        self.bodies[i].vel = self.bodies[i].vel.add(impulse.mul(inv_m));
        if !self.bodies[i].fixed_rotation {
            let r = world_point.sub(self.bodies[i].pos);
            let inv_i = Mat3::world_inv_inertia(self.bodies[i].rot, self.bodies[i].inv_inertia_local);
            self.bodies[i].ang_vel = self.bodies[i].ang_vel.add(inv_i.mul_vec(r.cross(impulse)));
        }
        self.bodies[i].awake = true;
        self.bodies[i].sleep_time = 0.0;
    }

    // -------------------------------------------------------------------------
    // Joint Lifecycle
    // -------------------------------------------------------------------------

    pub fn create_joint(&mut self, def: JointDef) -> JointId {
        if !self.is_body_valid(def.body_a) || !self.is_body_valid(def.body_b) {
            return JointId::INVALID;
        }
        let ba = def.body_a.index as usize;
        let bb = def.body_b.index as usize;
        let mut d = def;
        if d.kind == JointKind::Weld && d.reference_rot == Quat::IDENTITY {
            d.reference_rot = self.bodies[ba].rot.conjugate().mul(self.bodies[bb].rot).normalize();
        }
        if self.bodies[ba].body_type == BodyType::Dynamic { self.bodies[ba].awake = true; self.bodies[ba].sleep_time = 0.0; }
        if self.bodies[bb].body_type == BodyType::Dynamic { self.bodies[bb].awake = true; self.bodies[bb].sleep_time = 0.0; }
        let idx = if let Some(free_i) = self.joint_free.pop() {
            let gen = self.joints[free_i].id.generation.wrapping_add(1).max(1);
            let id = JointId { index: free_i as u32, generation: gen };
            self.joints[free_i] = Joint {
                id, alive: true, body_a: ba, body_b: bb, def: d,
                linear_impulse: Vec3::ZERO, angular_impulse: Vec3::ZERO, motor_impulse: 0.0, last_force: 0.0,
            };
            free_i
        } else {
            let idx = self.joints.len();
            let id = JointId { index: idx as u32, generation: 1 };
            self.joints.push(Joint {
                id, alive: true, body_a: ba, body_b: bb, def: d,
                linear_impulse: Vec3::ZERO, angular_impulse: Vec3::ZERO, motor_impulse: 0.0, last_force: 0.0,
            });
            idx
        };
        let s_vec = std::sync::Arc::make_mut(&mut self.sph_slots);
        while s_vec.len() <= idx { s_vec.push(SphericalSlot::EMPTY); }
        let jj = &self.joints[idx];
        s_vec[idx] = SphericalSlot {
            joint_idx: idx as u32, anchor_a: jj.def.local_anchor_a, anchor_b: jj.def.local_anchor_b,
            impulse: jj.linear_impulse, hertz: jj.def.hertz, damping_ratio: jj.def.damping_ratio, break_force: jj.def.break_force,
        };
        self.joints[idx].id
    }

    pub fn set_joint_motor(&mut self, id: JointId, speed: f32, max_torque: f32) {
        let i = id.index as usize;
        if i < self.joints.len() && self.joints[i].alive && self.joints[i].id.generation == id.generation {
            self.joints[i].def.enable_motor = max_torque > 0.0;
            self.joints[i].def.motor_speed = speed;
            self.joints[i].def.max_motor_torque = max_torque;
            let ba = self.joints[i].body_a;
            let bb = self.joints[i].body_b;
            if self.bodies[ba].body_type == BodyType::Dynamic { self.bodies[ba].awake = true; self.bodies[ba].sleep_time = 0.0; }
            if self.bodies[bb].body_type == BodyType::Dynamic { self.bodies[bb].awake = true; self.bodies[bb].sleep_time = 0.0; }
        }
    }

    pub fn destroy_joint(&mut self, id: JointId) {
        let i = id.index as usize;
        if i < self.joints.len() && self.joints[i].alive && self.joints[i].id.generation == id.generation {
            let ba = self.joints[i].body_a;
            let bb = self.joints[i].body_b;
            self.joints[i].alive = false;
            self.joint_free.push(i);
            if self.bodies[ba].body_type == BodyType::Dynamic { self.bodies[ba].awake = true; self.bodies[ba].sleep_time = 0.0; }
            if self.bodies[bb].body_type == BodyType::Dynamic { self.bodies[bb].awake = true; self.bodies[bb].sleep_time = 0.0; }
        }
    }

    // -------------------------------------------------------------------------
    // Explosions & Fluid Buoyancy
    // -------------------------------------------------------------------------

    pub fn explode(&mut self, origin: Vec3, radius: f32, peak_impulse: f32) {
        if radius <= 0.0 { return; }
        let r2 = radius * radius;
        for i in 0..self.bodies.len() {
            if !self.bodies[i].alive || self.bodies[i].body_type != BodyType::Dynamic { continue; }
            let d = self.bodies[i].pos.sub(origin);
            let dist_sq = d.length_sq();
            if dist_sq > r2 { continue; }
            let dist = dist_sq.sqrt();
            let falloff = (1.0 - dist / radius).max(0.0);
            let dir = if dist > 1.0e-4 { d.mul(1.0 / dist) } else { Vec3::Y };
            let imp = dir.mul(peak_impulse * falloff);
            let inv_m = self.bodies[i].inv_mass;
            self.bodies[i].vel = self.bodies[i].vel.add(imp.mul(inv_m));
            self.bodies[i].awake = true;
            self.bodies[i].sleep_time = 0.0;
        }
    }

    pub fn apply_buoyancy_tilted_plane(&mut self, plane_normal: Vec3, surface_y: f32, fluid_density: f32, linear_drag: f32, angular_drag: f32) {
        let g = -self.config.gravity.y;
        let n = plane_normal.normalize();
        let plane_d = n.y * surface_y;
        for i in 0..self.bodies.len() {
            if !self.bodies[i].alive || self.bodies[i].body_type != BodyType::Dynamic || !self.bodies[i].awake { continue; }
            let xf = Transform::new(self.bodies[i].pos, self.bodies[i].rot);
            let mut total_force = Vec3::ZERO;
            let mut total_torque = Vec3::ZERO;
            for k in 0..self.bodies[i].shapes.len() {
                let s_idx = self.bodies[i].shapes[k];
                if !self.shapes[s_idx].alive || self.shapes[s_idx].is_sensor { continue; }
                let sxf = xf.mul(self.shapes[s_idx].local_transform);
                let aabb = self.shapes[s_idx].geometry.compute_aabb(sxf);
                let center = aabb.min.add(aabb.max).mul(0.5);
                let half = aabb.max.sub(aabb.min).mul(0.5);
                let r_n = half.x * n.x.abs() + half.y * n.y.abs() + half.z * n.z.abs();
                let dist = center.dot(n) - plane_d;
                if dist >= r_n { continue; }
                let h = (2.0 * r_n).max(1.0e-4);
                let sub_frac = ((r_n - dist) / h).clamp(0.0, 1.0);
                let vol = self.shapes[s_idx].geometry.compute_mass(1.0).mass;
                let displaced_mass = fluid_density * vol * sub_frac;
                let buoy_f = n.mul(displaced_mass * g);
                let v = self.bodies[i].vel;
                let drag_f = v.mul(-linear_drag * displaced_mass);
                let net_f = buoy_f.add(drag_f);
                total_force = total_force.add(net_f);
                let r = sxf.pos.sub(self.bodies[i].pos);
                total_torque = total_torque.add(r.cross(net_f));
                let ang_drag = self.bodies[i].ang_vel.mul(-angular_drag * displaced_mass * 0.25);
                total_torque = total_torque.add(ang_drag);
            }
            self.bodies[i].force = self.bodies[i].force.add(total_force);
            self.bodies[i].torque = self.bodies[i].torque.add(total_torque);
        }
    }

    pub fn apply_buoyancy_plane(&mut self, surface_y: f32, fluid_density: f32, linear_drag: f32, angular_drag: f32) {
        let g = -self.config.gravity.y;
        for i in 0..self.bodies.len() {
            if !self.bodies[i].alive || self.bodies[i].body_type != BodyType::Dynamic || !self.bodies[i].awake { continue; }
            let xf = Transform::new(self.bodies[i].pos, self.bodies[i].rot);
            let mut total_force = Vec3::ZERO;
            let mut total_torque = Vec3::ZERO;
            for k in 0..self.bodies[i].shapes.len() {
                let s_idx = self.bodies[i].shapes[k];
                if !self.shapes[s_idx].alive || self.shapes[s_idx].is_sensor { continue; }
                let sxf = xf.mul(self.shapes[s_idx].local_transform);
                let aabb = self.shapes[s_idx].geometry.compute_aabb(sxf);
                if aabb.min.y >= surface_y { continue; }
                let h = (aabb.max.y - aabb.min.y).max(1.0e-4);
                let sub_frac = ((surface_y - aabb.min.y) / h).clamp(0.0, 1.0);
                let vol = self.shapes[s_idx].geometry.compute_mass(1.0).mass;
                let displaced_mass = fluid_density * vol * sub_frac;
                let buoy = Vec3::new(0.0, displaced_mass * g, 0.0);
                let drag = self.bodies[i].vel.mul(-linear_drag * displaced_mass * sub_frac);
                let f = buoy.add(drag);
                total_force = total_force.add(f);
                let cob = Vec3::new(sxf.pos.x, aabb.min.y + 0.5 * (surface_y.min(aabb.max.y) - aabb.min.y), sxf.pos.z);
                total_torque = total_torque.add(cob.sub(self.bodies[i].pos).cross(f));
                total_torque = total_torque.sub(self.bodies[i].ang_vel.mul(angular_drag * displaced_mass * sub_frac));
            }
            self.bodies[i].force = self.bodies[i].force.add(total_force);
            self.bodies[i].torque = self.bodies[i].torque.add(total_torque);
        }
    }

    // -------------------------------------------------------------------------
    // Main Simulation Step
    // -------------------------------------------------------------------------

    fn scatter_slab_result(&mut self, res: &SlabResult, cur_step: u64) {
        for k in 0..res.bodies.len() {
            let sb = res.bodies[k];
            let wi = sb.world_idx as usize;
            self.bodies[wi].pos = sb.pos;
            self.bodies[wi].rot = sb.rot;
            self.bodies[wi].vel = sb.vel;
            self.bodies[wi].ang_vel = sb.ang_vel;
            self.bodies[wi].force = Vec3::ZERO;
            self.bodies[wi].torque = Vec3::ZERO;
        }
        if !res.warms.is_empty() {
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            let clen = c_vec.len();
            for k in 0..res.warms.len() {
                let u = res.warms[k];
                let pidx = u.persist_idx as usize;
                if pidx < clen && c_vec[pidx].alive {
                    let pc = &mut c_vec[pidx];
                    pc.warm_count = u.point_count;
                    pc.warm_n = [u.n0, u.n1, u.n2, u.n3];
                    pc.warm_fids = [u.fid0, u.fid1, u.fid2, u.fid3];
                    pc.warm_t1 = u.t1;
                    pc.warm_t2 = u.t2;
                    pc.warm_tw = u.tw;
                    pc.warm_step = cur_step;
                }
            }
        }
        for k in 0..res.events.len() {
            let e = res.events[k];
            let sa = e.shape_a as usize;
            let sb_i = e.shape_b as usize;
            let ba_w = self.shapes[sa].body_idx;
            let bb_w = self.shapes[sb_i].body_idx;
            self.contact_events.push(ContactEvent {
                body_a: self.bodies[ba_w].id, body_b: self.bodies[bb_w].id,
                shape_a: self.shapes[sa].id, shape_b: self.shapes[sb_i].id,
                tag_a: self.shapes[sa].user_tag, tag_b: self.shapes[sb_i].user_tag,
                point: e.point, normal: e.normal,
                separation: e.sep0, normal_impulse: e.normal_impulse, approach_speed: e.approach_speed,
            });
        }
        for k in 0..res.sphericals.len() {
            let pj = res.sphericals[k];
            let j_idx = pj.joint_idx as usize;
            if j_idx < self.joints.len() && self.joints[j_idx].alive {
                self.joints[j_idx].linear_impulse = pj.impulse;
                self.joints[j_idx].last_force = pj.last_force;
                let s_vec = std::sync::Arc::make_mut(&mut self.sph_slots);
                if j_idx < s_vec.len() { s_vec[j_idx].impulse = pj.impulse; }
                if pj.break_force > 0.0 && pj.last_force > pj.break_force {
                    let ba_id = self.bodies[self.joints[j_idx].body_a].id;
                    let bb_id = self.bodies[self.joints[j_idx].body_b].id;
                    self.joint_break_events.push(JointBreakEvent {
                        joint: self.joints[j_idx].id, body_a: ba_id, body_b: bb_id,
                        force: pj.last_force, user_tag: self.joints[j_idx].def.user_tag,
                    });
                    self.joints[j_idx].alive = false;
                    self.joint_free.push(j_idx);
                }
            }
        }
        if !res.joints.is_empty() {
            self.scatter_solved_joints(&res.joints);
        }
    }

    fn scatter_solved_contacts(&mut self, contacts: &Vec<ContactConstraint>, record_all: bool, hit_thresh: f32) {
        let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
        let clen = c_vec.len();
        for ci in 0..contacts.len() {
            let c = &contacts[ci];
            let pidx = c.persist_idx as usize;
            if pidx < clen && c_vec[pidx].alive {
                let pc = &mut c_vec[pidx];
                pc.warm_count = c.point_count as u8;
                for k in 0..c.point_count {
                    pc.warm_n[k] = c.points[k].normal_impulse;
                    pc.warm_fids[k] = c.points[k].feature_id;
                }
                pc.warm_t1 = c.t1_impulse;
                pc.warm_t2 = c.t2_impulse;
                pc.warm_tw = c.twist_impulse;
            }
            if record_all || c.max_approach >= hit_thresh {
                let sa = c.shape_a as usize;
                let sb_i = c.shape_b as usize;
                let ba_w = self.shapes[sa].body_idx;
                let bb_w = self.shapes[sb_i].body_idx;
                let sep0 = if c.point_count > 0 { c.points[0].separation } else { 0.0 };
                self.contact_events.push(ContactEvent {
                    body_a: self.bodies[ba_w].id, body_b: self.bodies[bb_w].id,
                    shape_a: self.shapes[sa].id, shape_b: self.shapes[sb_i].id,
                    tag_a: self.shapes[sa].user_tag, tag_b: self.shapes[sb_i].user_tag,
                    point: c.point0_world, normal: Vec3::new(c.nx, c.ny, c.nz),
                    separation: sep0, normal_impulse: c.total_normal_impulse, approach_speed: c.max_approach,
                });
            }
        }
    }

    fn scatter_solved_sphericals(&mut self, sphericals: &Vec<PreparedSphericalJoint>) {
        for k in 0..sphericals.len() {
            let pj = &sphericals[k];
            let j_idx = pj.joint_idx as usize;
            if j_idx < self.joints.len() && self.joints[j_idx].alive {
                self.joints[j_idx].linear_impulse = pj.impulse;
                self.joints[j_idx].last_force = pj.last_force;
                if pj.break_force > 0.0 && pj.last_force > pj.break_force {
                    let ba_id = self.bodies[self.joints[j_idx].body_a].id;
                    let bb_id = self.bodies[self.joints[j_idx].body_b].id;
                    self.joint_break_events.push(JointBreakEvent {
                        joint: self.joints[j_idx].id, body_a: ba_id, body_b: bb_id,
                        force: pj.last_force, user_tag: self.joints[j_idx].def.user_tag,
                    });
                    self.joints[j_idx].alive = false;
                    self.joint_free.push(j_idx);
                }
            }
        }
    }

    fn scatter_solved_joints(&mut self, joints: &Vec<Joint>) {
        for k in 0..joints.len() {
            let sj = &joints[k];
            let j_idx = sj.id.index as usize;
            if j_idx < self.joints.len() && self.joints[j_idx].alive {
                self.joints[j_idx].linear_impulse = sj.linear_impulse;
                self.joints[j_idx].angular_impulse = sj.angular_impulse;
                self.joints[j_idx].motor_impulse = sj.motor_impulse;
                self.joints[j_idx].last_force = sj.last_force;
                if sj.def.break_force > 0.0 && sj.last_force > sj.def.break_force {
                    let ba_id = self.bodies[self.joints[j_idx].body_a].id;
                    let bb_id = self.bodies[self.joints[j_idx].body_b].id;
                    self.joint_break_events.push(JointBreakEvent {
                        joint: sj.id, body_a: ba_id, body_b: bb_id,
                        force: sj.last_force, user_tag: sj.def.user_tag,
                    });
                    self.joints[j_idx].alive = false;
                    self.joint_free.push(j_idx);
                }
            }
        }
    }

    pub fn step(&mut self, dt: f32) {
        if dt <= 0.0 { return; }
        self.contact_events.clear();
        self.sensor_events.clear();
        self.joint_break_events.clear();
        self.sleep_events.clear();
        self.step_count += 1;
        let cur_step = self.step_count;

        let spec = if self.config.enable_continuous { SPECULATIVE_DISTANCE } else { 0.0 };
        let nb = self.bodies.len();
        let ns = self.shapes.len();
        let desired_workers = self.config.worker_count.max(1);

        #[cfg(not(target_arch = "wasm32"))]
        self.ensure_pool(desired_workers);

        // 1. Rebuild Static BVH only if static geometry changed (O(0) steady state).
        if self.broadphase.static_bvh.dirty {
            let mut statics: Vec<BroadProxy> = Vec::new();
            for si in 0..ns {
                if !self.shapes[si].alive || !self.shapes[si].enabled { continue; }
                let bi = self.shapes[si].body_idx;
                if !self.bodies[bi].alive || self.bodies[bi].body_type != BodyType::Static { continue; }
                let xf = Transform::new(self.bodies[bi].pos, self.bodies[bi].rot).mul(self.shapes[si].local_transform);
                let bb = self.shapes[si].geometry.compute_aabb(xf);
                self.shapes[si].world_aabb = bb;
                self.shapes[si].fat_aabb = bb;
                self.shape_world_aabb[si] = bb;
                self.shape_fat_aabb[si] = bb;
                statics.push(BroadProxy {
                    shape_idx: si as u32, body_idx: bi as u32,
                    min_x: bb.min.x, max_x: bb.max.x, min_y: bb.min.y, max_y: bb.max.y, min_z: bb.min.z, max_z: bb.max.z,
                    filter: self.shapes[si].filter, is_awake: false, is_sensor: self.shapes[si].is_sensor,
                });
            }
            self.broadphase.static_bvh.rebuild(statics);
            for si in 0..ns {
                if self.shapes[si].alive && self.bodies[self.shapes[si].body_idx].body_type != BodyType::Static {
                    self.shapes[si].fat_aabb = Aabb::EMPTY;
                    self.shape_fat_aabb[si] = Aabb::EMPTY;
                }
            }
            self.topology_dirty = true;
        }

        let mut awake_dynamic_count: usize = 0;
        for bi in 0..nb {
            if self.bodies[bi].alive && self.bodies[bi].body_type == BodyType::Dynamic && self.bodies[bi].awake {
                awake_dynamic_count += 1;
            }
        }
        if awake_dynamic_count == 0 {
            self.last_contact_count = 0;
            self.last_island_count = 0;
            return;
        }

        // 2. Fat-AABB Escape Detection (hot L2-resident SoA!) + Incremental Spatial Hash!
        let t_p0 = monotonic_ns_now();
        if self.topology_dirty {
            let mut cat_u: u32 = 0;
            let mut msk_u: u32 = 0;
            let mut pos_g = false;
            for si in 0..ns {
                if !self.shapes[si].alive || !self.shapes[si].enabled { continue; }
                let f = self.shapes[si].filter;
                cat_u = cat_u | f.category;
                msk_u = msk_u | f.mask;
                if f.group > 0 { pos_g = true; }
            }
            self.can_any_collide_cached = pos_g || ((cat_u & msk_u) != 0);
        }
        if !self.can_any_collide_cached {
            self.active_contacts.clear();
            self.topology_dirty = false;
        } else {

        self.moved_buf.clear();
        let expand = spec + 0.005;
        let base_fat_margin: f32 = 0.05 + spec;
        for si in 0..ns {
            let fap = self.shape_aabb_prim[si];
            if !fap.active_dyn { continue; }
            let bi = fap.body_idx as usize;
            let b = &self.bodies[bi];
            if !b.alive { continue; }
            let fat = self.shape_fat_aabb[si];
            let has_fat = fat.min.x <= fat.max.x;
            if !b.awake && b.body_type != BodyType::Kinematic && has_fat {
                continue;
            }
            let mut tight = if fap.is_identity_local && fap.kind < 3 {
                if fap.kind == 1 {
                    Aabb::from_center_half(b.pos, Vec3::splat(fap.hx))
                } else {
                    let q = b.rot;
                    if (q.x * q.x + q.y * q.y + q.z * q.z) < 1.0e-7 {
                        let wc = if fap.kind == 2 { Vec3::new(b.pos.x + fap.cx, b.pos.y + fap.cy, b.pos.z + fap.cz) } else { b.pos };
                        Aabb::from_center_half(wc, Vec3::new(fap.hx, fap.hy, fap.hz))
                    } else {
                        let m = q.to_mat3();
                        let wc = if fap.kind == 2 { b.pos.add(m.mul_vec(Vec3::new(fap.cx, fap.cy, fap.cz))) } else { b.pos };
                        let ex = m.c0.x.abs() * fap.hx + m.c1.x.abs() * fap.hy + m.c2.x.abs() * fap.hz;
                        let ey = m.c0.y.abs() * fap.hx + m.c1.y.abs() * fap.hy + m.c2.y.abs() * fap.hz;
                        let ez = m.c0.z.abs() * fap.hx + m.c1.z.abs() * fap.hy + m.c2.z.abs() * fap.hz;
                        Aabb::from_center_half(wc, Vec3::new(ex, ey, ez))
                    }
                }
            } else {
                let xf = Transform::new(b.pos, b.rot).mul(self.shapes[si].local_transform);
                self.shapes[si].geometry.compute_aabb(xf)
            };
            let dx = b.vel.x * dt;
            let dy = b.vel.y * dt;
            let dz = b.vel.z * dt;
            if b.awake {
                if dx < 0.0 { tight.min.x += dx; } else { tight.max.x += dx; }
                if dy < 0.0 { tight.min.y += dy; } else { tight.max.y += dy; }
                if dz < 0.0 { tight.min.z += dz; } else { tight.max.z += dz; }
                tight.min.x -= expand; tight.min.y -= expand; tight.min.z -= expand;
                tight.max.x += expand; tight.max.y += expand; tight.max.z += expand;
            }
            self.shape_world_aabb[si] = tight;

            let inside_fat = has_fat
                && tight.min.x >= fat.min.x && tight.max.x <= fat.max.x
                && tight.min.y >= fat.min.y && tight.max.y <= fat.max.y
                && tight.min.z >= fat.min.z && tight.max.z <= fat.max.z;
            if !inside_fat {
                let ex = tight.max.x - tight.min.x;
                let ey = tight.max.y - tight.min.y;
                let ez = tight.max.z - tight.min.z;
                let max_e = if ex > ey { if ex > ez { ex } else { ez } } else if ey > ez { ey } else { ez };
                let fm = base_fat_margin;
                let mut nf = Aabb::new(
                    Vec3::new(tight.min.x - fm, tight.min.y - fm, tight.min.z - fm),
                    Vec3::new(tight.max.x + fm, tight.max.y + fm, tight.max.z + fm),
                );
                let px = dx * 2.0; let py = dy * 2.0; let pz = dz * 2.0;
                if px < 0.0 { nf.min.x += px; } else { nf.max.x += px; }
                if py < 0.0 { nf.min.y += py; } else { nf.max.y += py; }
                if pz < 0.0 { nf.min.z += pz; } else { nf.max.z += pz; }
                self.shape_fat_aabb[si] = nf;
                self.shapes[si].fat_aabb = nf;
                self.shape_moved_stamp[si] = cur_step;
                self.moved_buf.push(BroadProxy {
                    shape_idx: si as u32, body_idx: bi as u32,
                    min_x: nf.min.x, max_x: nf.max.x, min_y: nf.min.y, max_y: nf.max.y, min_z: nf.min.z, max_z: nf.max.z,
                    filter: self.shapes[si].filter,
                    is_awake: b.awake || b.body_type == BodyType::Kinematic,
                    is_sensor: self.shapes[si].is_sensor,
                });
            }
        }

        if !self.moved_buf.is_empty() {
            self.broadphase.update_incremental(&self.moved_buf, ns, &mut self.pair_buf);
            self.new_pairs_buf.clear();
            for pi in 0..self.pair_buf.len() {
                let pr = self.pair_buf[pi];
                let key = ((pr.shape_a as u64) << 32) | (pr.shape_b as u64);
                if !self.pair_map.contains(key) {
                    self.new_pairs_buf.push(pr);
                }
            }
            if self.new_pairs_buf.len() > 1 {
                self.new_pairs_buf.sort_by(|a, b| {
                    if a.shape_a != b.shape_a { a.shape_a.cmp(&b.shape_a) } else { a.shape_b.cmp(&b.shape_b) }
                });
            }
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            for pi in 0..self.new_pairs_buf.len() {
                let pr = self.new_pairs_buf[pi];
                let key = ((pr.shape_a as u64) << 32) | (pr.shape_b as u64);
                if self.pair_map.contains(key) { continue; }
                let sa = pr.shape_a as usize;
                let sb = pr.shape_b as usize;
                let ba = self.shapes[sa].body_idx;
                let bb = self.shapes[sb].body_idx;
                if ba == bb { continue; }
                let sa_rec = &self.shapes[sa];
                let sb_rec = &self.shapes[sb];
                let fric = Material::combine_friction(sa_rec.material.friction, sb_rec.material.friction);
                let rest = Material::combine_restitution(sa_rec.material.restitution, sb_rec.material.restitution);
                let roll = Material::combine_rolling(sa_rec.material.rolling_resistance, sb_rec.material.rolling_resistance);
                let is_sens = sa_rec.is_sensor || sb_rec.is_sensor;
                let pc = ContactSlot::new(pr.shape_a, pr.shape_b, ba as u32, bb as u32, fric, rest, roll, is_sens);
                let pm = ContactPairMeta { alive: true, is_sensor: is_sens, shape_a: pr.shape_a, shape_b: pr.shape_b, body_a: ba as u32, body_b: bb as u32 };
                let cidx = if let Some(free_c) = self.contact_free.pop() {
                    c_vec[free_c as usize] = pc;
                    self.contact_meta[free_c as usize] = pm;
                    free_c
                } else {
                    let idx = c_vec.len() as u32;
                    c_vec.push(pc);
                    self.contact_meta.push(pm);
                    idx
                };
                self.pair_map.insert(key, cidx);
            }
        }

        let mut suppressed_pairs: Vec<u64> = Vec::new();
        for ji in 0..self.joints.len() {
            let j = &self.joints[ji];
            if j.alive && (!j.def.collide_connected || j.def.kind == JointKind::Filter) {
                let lo = if j.body_a < j.body_b { j.body_a } else { j.body_b };
                let hi = if j.body_a < j.body_b { j.body_b } else { j.body_a };
                suppressed_pairs.push(((lo as u64) << 32) | (hi as u64));
            }
        }
        if suppressed_pairs.len() > 1 { suppressed_pairs.sort(); }

        // 3. Hot L1/L2 Contact Validation: scans 20-byte ContactPairMeta + 1-byte body_awake_u8 (9x less RAM bandwidth!)
        self.body_awake_u8.clear();
        for bi in 0..nb {
            let b = &self.bodies[bi];
            let a: u8 = if b.alive && (b.awake || b.body_type == BodyType::Kinematic) { 1 } else { 0 };
            self.body_awake_u8.push(a);
        }
        self.active_contacts.clear();
        let topo_dirty = self.topology_dirty;
        let has_suppressed = !suppressed_pairs.is_empty();
        {
            let clen = self.contact_meta.len();
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            for ci in 0..clen {
                let pm = self.contact_meta[ci];
                if !pm.alive { continue; }
                let sa = pm.shape_a as usize;
                let sb = pm.shape_b as usize;
                let ba = pm.body_a as usize;
                let bb = pm.body_b as usize;

                if topo_dirty {
                    let alive_ok = sa < ns && sb < ns
                        && self.shapes[sa].alive && self.shapes[sa].enabled
                        && self.shapes[sb].alive && self.shapes[sb].enabled
                        && self.bodies[ba].alive && self.bodies[bb].alive
                        && self.shapes[sa].filter.should_collide(self.shapes[sb].filter);
                    if !alive_ok {
                        let key = ((pm.shape_a as u64) << 32) | (pm.shape_b as u64);
                        self.pair_map.remove(key);
                        self.contact_meta[ci].alive = false;
                        c_vec[ci].alive = false;
                        self.contact_free.push(ci as u32);
                        continue;
                    }
                    c_vec[ci].friction = Material::combine_friction(self.shapes[sa].material.friction, self.shapes[sb].material.friction);
                }
                if topo_dirty || self.shape_moved_stamp[sa] == cur_step || self.shape_moved_stamp[sb] == cur_step {
                    if !self.shape_fat_aabb[sa].overlaps(self.shape_fat_aabb[sb]) {
                        let key = ((pm.shape_a as u64) << 32) | (pm.shape_b as u64);
                        self.pair_map.remove(key);
                        self.contact_meta[ci].alive = false;
                        c_vec[ci].alive = false;
                        self.contact_free.push(ci as u32);
                        continue;
                    }
                }
                if (self.body_awake_u8[ba] | self.body_awake_u8[bb]) == 0 { continue; }
                if has_suppressed {
                    let lo = if ba < bb { ba } else { bb };
                    let hi = if ba < bb { bb } else { ba };
                    let pk = ((lo as u64) << 32) | (hi as u64);
                    if suppressed_pairs.binary_search(&pk).is_ok() { continue; }
                }
                self.active_contacts.push(ci as u32);
            }
        }
        self.topology_dirty = false;
        }

        let t_p1 = monotonic_ns_now();
        self.prof_broad_ns += t_p1 - t_p0;

        // 4. ZERO-COPY Shared Parallel Narrowphase + Single-Pass Direct touching_solids Merge!
        let ac_n = self.active_contacts.len();
        let use_parallel_narrow = cfg!(not(target_arch = "wasm32")) && desired_workers > 1 && ac_n >= 256;
        let mut touching_solids: Vec<u32> = Vec::with_capacity(ac_n);

        if !use_parallel_narrow {
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            for ai in 0..ac_n {
                let ci = self.active_contacts[ai] as usize;
                let pm = self.contact_meta[ci];
                let sa = pm.shape_a as usize;
                let sb = pm.shape_b as usize;
                if !self.shape_world_aabb[sa].overlaps(self.shape_world_aabb[sb]) { continue; }
                let ba = pm.body_a as usize;
                let bb = pm.body_b as usize;
                let ma = self.shared_narrow.metas[sa];
                let mb = self.shared_narrow.metas[sb];
                let pa = Transform::new(self.bodies[ba].pos, self.bodies[ba].rot);
                let pb = Transform::new(self.bodies[bb].pos, self.bodies[bb].rot);
                let xf_a = if ma.is_identity_local { pa } else { pa.mul(ma.local_xf) };
                let xf_b = if mb.is_identity_local { pb } else { pb.mul(mb.local_xf) };
                let m = if let (Some(ga), Some(gb)) = (ma.prim, mb.prim) {
                    collide_prim(ga, xf_a, gb, xf_b, spec)
                } else if let (ShapeGeometry::ConvexHull(ref ha), ShapeGeometry::ConvexHull(ref hb)) = (&self.shapes[sa].geometry, &self.shapes[sb].geometry) {
                    let (hm, nax) = collide_hull_hull_cached(ha, xf_a, hb, xf_b, spec, c_vec[ci].cached_axis);
                    c_vec[ci].cached_axis = nax;
                    hm
                } else if let ShapeGeometry::TriangleMesh(ref msh) = &self.shapes[sa].geometry {
                    let tspec = spec.max(((self.bodies[bb].vel.length() + 0.25 * self.bodies[bb].ang_vel.length()) * dt).min(0.45));
                    collide_trimesh_convex(msh, xf_a, &self.shapes[sb].geometry, xf_b, tspec)
                } else if let ShapeGeometry::TriangleMesh(ref msh) = &self.shapes[sb].geometry {
                    let tspec = spec.max(((self.bodies[ba].vel.length() + 0.25 * self.bodies[ba].ang_vel.length()) * dt).min(0.45));
                    collide_trimesh_convex(msh, xf_b, &self.shapes[sa].geometry, xf_a, tspec).flip()
                } else {
                    collide_shapes(&self.shapes[sa].geometry, xf_a, &self.shapes[sb].geometry, xf_b, spec)
                };
                if m.count > 0 {
                    c_vec[ci].manifold = m;
                    if pm.is_sensor {
                        let (s_sh, s_b, v_sh, v_b) = if self.shapes[sa].is_sensor {
                            (self.shapes[sa].id, self.bodies[ba].id, self.shapes[sb].id, self.bodies[bb].id)
                        } else {
                            (self.shapes[sb].id, self.bodies[bb].id, self.shapes[sa].id, self.bodies[ba].id)
                        };
                        self.sensor_events.push(SensorEvent { sensor_shape: s_sh, sensor_body: s_b, visitor_shape: v_sh, visitor_body: v_b });
                    } else {
                        if self.bodies[ba].body_type == BodyType::Dynamic && !self.bodies[ba].awake && self.bodies[bb].awake {
                            self.bodies[ba].awake = true; self.bodies[ba].sleep_time = 0.0;
                        }
                        if self.bodies[bb].body_type == BodyType::Dynamic && !self.bodies[bb].awake && self.bodies[ba].awake {
                            self.bodies[bb].awake = true; self.bodies[bb].sleep_time = 0.0;
                        }
                        touching_solids.push(ci as u32);
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        if use_parallel_narrow {
            let mut mesh_shape_idx: i32 = -1;
            let mut mesh_xf = Transform::IDENTITY;
            let mut has_shared_hull = false;

            if self.cached_mesh_shape >= 0 && (self.cached_mesh_shape as usize) < ns && self.shapes[self.cached_mesh_shape as usize].alive {
                mesh_shape_idx = self.cached_mesh_shape;
                let mb = self.shapes[mesh_shape_idx as usize].body_idx;
                mesh_xf = Transform::new(self.bodies[mb].pos, self.bodies[mb].rot).mul(self.shapes[mesh_shape_idx as usize].local_transform);
            } else {
                for si in 0..ns {
                    if self.shapes[si].alive {
                        if let ShapeGeometry::TriangleMesh(ref mref) = self.shapes[si].geometry {
                            self.cached_mesh_arc = Some(std::sync::Arc::new(mref.clone()));
                            self.cached_mesh_shape = si as i32;
                            mesh_shape_idx = si as i32;
                            let mb = self.shapes[si].body_idx;
                            mesh_xf = Transform::new(self.bodies[mb].pos, self.bodies[mb].rot).mul(self.shapes[si].local_transform);
                            break;
                        }
                    }
                }
            }
            {
                let mut found_sig: u64 = 0;
                let mut first_hull_si: i32 = -1;
                let mut uniform = true;
                for si in 0..ns {
                    if !self.shapes[si].alive || (si as i32) == mesh_shape_idx { continue; }
                    if self.shared_narrow.metas[si].prim.is_some() { continue; }
                    if let ShapeGeometry::ConvexHull(ref href) = self.shapes[si].geometry {
                        let sig = ((href.vertices.len() as u64) << 32) ^ (href.faces.len() as u64) ^ (href.vertices[0].x.to_bits() as u64) ^ ((href.vertices[0].y.to_bits() as u64) << 1);
                        if first_hull_si < 0 {
                            first_hull_si = si as i32;
                            found_sig = sig;
                        } else if sig != found_sig {
                            uniform = false;
                            break;
                        }
                    } else {
                        uniform = false;
                        break;
                    }
                }
                if uniform && first_hull_si >= 0 {
                    has_shared_hull = true;
                    if self.cached_hull_sig != found_sig || self.cached_hull_arc.is_none() {
                        if let ShapeGeometry::ConvexHull(ref href) = self.shapes[first_hull_si as usize].geometry {
                            self.cached_hull_arc = Some(std::sync::Arc::new(href.clone()));
                            self.cached_hull_sig = found_sig;
                        }
                    }
                }
            }

            {
                let sn = std::sync::Arc::make_mut(&mut self.shared_narrow);
                sn.poses.clear();
                sn.body_spec.clear();
                for bi in 0..nb {
                    sn.poses.push(Transform::new(self.bodies[bi].pos, self.bodies[bi].rot));
                    sn.body_spec.push(spec.max(((self.bodies[bi].vel.length() + 0.25 * self.bodies[bi].ang_vel.length()) * dt).min(0.45)));
                }
                sn.aabbs.clear();
                for si in 0..ns { sn.aabbs.push(self.shape_world_aabb[si]); }
                sn.active.clear();
                for ai in 0..ac_n { sn.active.push(self.active_contacts[ai]); }
            }

            let opt_mesh = if mesh_shape_idx >= 0 { self.cached_mesh_arc.clone() } else { None };
            let opt_hull = if has_shared_hull { self.cached_hull_arc.clone() } else { None };

            let w_tot = desired_workers.min(ac_n);
            let chunk = (ac_n + w_tot - 1) / w_tot;
            let mut disp: usize = 0;
            let mut all_hits: Vec<Vec<(u32, Manifold)>> = Vec::with_capacity(w_tot);
            let mut all_fb: Vec<Vec<u32>> = Vec::with_capacity(w_tot);
            let mut all_axu: Vec<Vec<(u32, i8)>> = Vec::with_capacity(w_tot);

            if let Some(ref pool) = self.pool {
                for wi in 0..(w_tot - 1) {
                    let lo = (wi + 1) * chunk;
                    if lo >= ac_n { break; }
                    let hi = (lo + chunk).min(ac_n);
                    let _ = pool.txs[wi].send(WorkerMsg::NarrowRange(
                        std::sync::Arc::clone(&self.shared_narrow),
                        std::sync::Arc::clone(&self.contacts),
                        opt_mesh.clone(),
                        mesh_shape_idx,
                        mesh_xf,
                        opt_hull.clone(),
                        lo, hi, spec,
                    ));
                    disp += 1;
                }
                let hi0 = chunk.min(ac_n);
                let (h0, fb0, ax0) = run_narrow_range(&self.shared_narrow, &self.contacts, &opt_mesh, mesh_shape_idx, mesh_xf, &opt_hull, 0, hi0, spec);
                all_hits.push(h0);
                all_fb.push(fb0);
                all_axu.push(ax0);
                for wi in 0..disp {
                    if let Ok(WorkerReply::NarrowRangeDone(hits, fb, axu)) = pool.rxs[wi].recv() {
                        all_hits.push(hits);
                        all_fb.push(fb);
                        all_axu.push(axu);
                    }
                }
            }

            // ZERO extra touching=false scan! Directly merge all_hits (already in strict ascending ci order!) into contacts & touching_solids!
            if std::sync::Arc::strong_count(&self.contacts) != 1 { self.prof_arc_clones += 1; }
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            for k in 0..all_axu.len() {
                let av = &all_axu[k];
                for j in 0..av.len() { c_vec[av[j].0 as usize].cached_axis = av[j].1; }
            }
            for k in 0..all_hits.len() {
                let hv = &all_hits[k];
                for j in 0..hv.len() {
                    let ci = hv[j].0 as usize;
                    c_vec[ci].manifold = hv[j].1;
                    let pm = self.contact_meta[ci];
                    let ba = pm.body_a as usize;
                    let bb = pm.body_b as usize;
                    if pm.is_sensor {
                        let sa = pm.shape_a as usize; let sb = pm.shape_b as usize;
                        let (s_sh, s_b, v_sh, v_b) = if self.shapes[sa].is_sensor {
                            (self.shapes[sa].id, self.bodies[ba].id, self.shapes[sb].id, self.bodies[bb].id)
                        } else {
                            (self.shapes[sb].id, self.bodies[bb].id, self.shapes[sa].id, self.bodies[ba].id)
                        };
                        self.sensor_events.push(SensorEvent { sensor_shape: s_sh, sensor_body: s_b, visitor_shape: v_sh, visitor_body: v_b });
                    } else {
                        if self.bodies[ba].body_type == BodyType::Dynamic && !self.bodies[ba].awake && self.bodies[bb].awake {
                            self.bodies[ba].awake = true; self.bodies[ba].sleep_time = 0.0;
                        }
                        if self.bodies[bb].body_type == BodyType::Dynamic && !self.bodies[bb].awake && self.bodies[ba].awake {
                            self.bodies[bb].awake = true; self.bodies[bb].sleep_time = 0.0;
                        }
                        touching_solids.push(ci as u32);
                    }
                }
            }
            let mut any_fb = false;
            for k in 0..all_fb.len() {
                let fb = &all_fb[k];
                for j in 0..fb.len() {
                    let ci = fb[j] as usize;
                    let pm = self.contact_meta[ci];
                    let sa = pm.shape_a as usize; let sb = pm.shape_b as usize;
                    let ba = pm.body_a as usize; let bb = pm.body_b as usize;
                    let ma = self.shared_narrow.metas[sa]; let mb = self.shared_narrow.metas[sb];
                    let pa = Transform::new(self.bodies[ba].pos, self.bodies[ba].rot);
                    let pb = Transform::new(self.bodies[bb].pos, self.bodies[bb].rot);
                    let xf_a = if ma.is_identity_local { pa } else { pa.mul(ma.local_xf) };
                    let xf_b = if mb.is_identity_local { pb } else { pb.mul(mb.local_xf) };
                    let m = if let (ShapeGeometry::ConvexHull(ref ha), ShapeGeometry::ConvexHull(ref hb)) = (&self.shapes[sa].geometry, &self.shapes[sb].geometry) {
                        let (hm, nax) = collide_hull_hull_cached(ha, xf_a, hb, xf_b, spec, c_vec[ci].cached_axis);
                        c_vec[ci].cached_axis = nax;
                        hm
                    } else if let ShapeGeometry::TriangleMesh(ref msh) = &self.shapes[sa].geometry {
                        let tspec = spec.max(((self.bodies[bb].vel.length() + 0.25 * self.bodies[bb].ang_vel.length()) * dt).min(0.45));
                        collide_trimesh_convex(msh, xf_a, &self.shapes[sb].geometry, xf_b, tspec)
                    } else if let ShapeGeometry::TriangleMesh(ref msh) = &self.shapes[sb].geometry {
                        let tspec = spec.max(((self.bodies[ba].vel.length() + 0.25 * self.bodies[ba].ang_vel.length()) * dt).min(0.45));
                        collide_trimesh_convex(msh, xf_b, &self.shapes[sa].geometry, xf_a, tspec).flip()
                    } else {
                        collide_shapes(&self.shapes[sa].geometry, xf_a, &self.shapes[sb].geometry, xf_b, spec)
                    };
                    if m.count > 0 {
                        c_vec[ci].manifold = m;
                        if pm.is_sensor {
                            let (s_sh, s_b, v_sh, v_b) = if self.shapes[sa].is_sensor {
                                (self.shapes[sa].id, self.bodies[ba].id, self.shapes[sb].id, self.bodies[bb].id)
                            } else {
                                (self.shapes[sb].id, self.bodies[bb].id, self.shapes[sa].id, self.bodies[ba].id)
                            };
                            self.sensor_events.push(SensorEvent { sensor_shape: s_sh, sensor_body: s_b, visitor_shape: v_sh, visitor_body: v_b });
                        } else {
                            if self.bodies[ba].body_type == BodyType::Dynamic && !self.bodies[ba].awake && self.bodies[bb].awake {
                                self.bodies[ba].awake = true; self.bodies[ba].sleep_time = 0.0;
                            }
                            if self.bodies[bb].body_type == BodyType::Dynamic && !self.bodies[bb].awake && self.bodies[ba].awake {
                                self.bodies[bb].awake = true; self.bodies[bb].sleep_time = 0.0;
                            }
                            touching_solids.push(ci as u32);
                            any_fb = true;
                        }
                    }
                }
            }
            if any_fb && touching_solids.len() > 1 {
                touching_solids.sort();
            }
        }

        let t_p2 = monotonic_ns_now();
        self.prof_narrow_ns += t_p2 - t_p1;

        // 5. Build Connected-Component Islands.
        self.uf_parent.clear();
        self.root_awake.clear();
        self.root_to_island.clear();
        for i in 0..nb {
            self.uf_parent.push(i);
            self.root_awake.push(false);
            self.root_to_island.push(-1);
        }

        for ti in 0..touching_solids.len() {
            let ci = touching_solids[ti] as usize;
            let ba = self.contacts[ci].body_a as usize;
            let bb = self.contacts[ci].body_b as usize;
            if self.bodies[ba].body_type == BodyType::Dynamic && self.bodies[bb].body_type == BodyType::Dynamic {
                uf_union(&mut self.uf_parent, ba, bb);
            }
        }
        let mut general_joint_count: usize = 0;
        for ji in 0..self.joints.len() {
            let j = &self.joints[ji];
            if !j.alive || j.def.kind == JointKind::Filter { continue; }
            if j.def.kind != JointKind::Spherical { general_joint_count += 1; }
            if self.bodies[j.body_a].body_type == BodyType::Dynamic && self.bodies[j.body_b].body_type == BodyType::Dynamic {
                uf_union(&mut self.uf_parent, j.body_a, j.body_b);
            }
        }

        for i in 0..nb {
            if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                let r = uf_find(&mut self.uf_parent, i);
                self.root_awake[r] = true;
            }
        }
        let mut island_count: usize = 0;
        let mut total_awake_dyn: usize = 0;
        for i in 0..nb {
            if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic {
                let r = uf_find(&mut self.uf_parent, i);
                if self.root_awake[r] {
                    if !self.bodies[i].awake {
                        self.bodies[i].awake = true;
                        self.bodies[i].sleep_time = 0.0;
                    }
                    if self.root_to_island[r] < 0 {
                        self.root_to_island[r] = island_count as i32;
                        island_count += 1;
                    }
                    total_awake_dyn += 1;
                }
            }
        }
        self.last_island_count = island_count;
        self.last_contact_count = touching_solids.len();
        if island_count == 0 { return; }

        let mut island_body_counts: Vec<usize> = vec![0; island_count];
        for i in 0..nb {
            if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                let isl = self.root_to_island[uf_find(&mut self.uf_parent, i)] as usize;
                island_body_counts[isl] += 1;
            }
        }
        let mut largest_island_bodies: usize = 0;
        for isl in 0..island_count {
            if island_body_counts[isl] > largest_island_bodies {
                largest_island_bodies = island_body_counts[isl];
            }
        }

        let record_all = self.config.record_all_contacts;
        let hit_thresh = self.config.hit_event_threshold;
        let cfg = self.config;
        let prev_step = cur_step - 1;
        let use_giant_slabs = largest_island_bodies >= 384 && largest_island_bodies * 2 >= total_awake_dyn && general_joint_count == 0;

        if use_giant_slabs {
            // =========================================================================
            // PATH A: Deterministic Giant-Island Spatial-Slab Parallelism (K = 6 slabs)
            // Zero-copy ContactSlot sharing -> parallel slab build + 6-core NEON solve!
            // =========================================================================
            const K: usize = 6;
            let mut min_p = Vec3::splat(1.0e30);
            let mut max_p = Vec3::splat(-1.0e30);
            for i in 0..nb {
                if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                    min_p = min_p.min(self.bodies[i].pos);
                    max_p = max_p.max(self.bodies[i].pos);
                }
            }
            let ext = max_p.sub(min_p);
            let axis: usize = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
            let min_c = if axis == 0 { min_p.x } else if axis == 1 { min_p.y } else { min_p.z };
            let span = (if axis == 0 { ext.x } else if axis == 1 { ext.y } else { ext.z }).max(1.0e-4);
            let inv_span = 63.999 / span;

            self.body_deg_buf.clear();
            self.body_deg_buf.resize(nb, 1);
            for ti in 0..touching_solids.len() {
                let pm = self.contact_meta[touching_solids[ti] as usize];
                self.body_deg_buf[pm.body_a as usize] += 2;
                self.body_deg_buf[pm.body_b as usize] += 2;
            }
            let mut hist = [0usize; 64];
            let mut total_w: usize = 0;
            for i in 0..nb {
                if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                    let c = if axis == 0 { self.bodies[i].pos.x } else if axis == 1 { self.bodies[i].pos.y } else { self.bodies[i].pos.z };
                    let b = (((c - min_c) * inv_span) as usize).min(63);
                    let wgt = self.body_deg_buf[i] as usize;
                    hist[b] += wgt;
                    total_w += wgt;
                }
            }
            let mut bin_to_slab = [0u8; 64];
            let mut cum: usize = 0;
            let target = (total_w + K - 1) / K;
            for b in 0..64 {
                let s = (cum / target.max(1)).min(K - 1);
                bin_to_slab[b] = s as u8;
                cum += hist[b];
            }

            self.body_slab_buf.clear();
            self.body_local_buf.clear();
            self.body_seam_buf.clear();
            for _ in 0..nb {
                self.body_slab_buf.push(0);
                self.body_local_buf.push(-1);
                self.body_seam_buf.push(-1);
            }

            let mut slab_bodies: Vec<Vec<SolverBody>> = Vec::with_capacity(K);
            let mut slab_crefs: Vec<Vec<SlabContactRef>> = Vec::with_capacity(K);
            let mut slab_sph: Vec<Vec<SlabJointRef>> = Vec::with_capacity(K);
            for _ in 0..K {
                slab_bodies.push(Vec::new());
                slab_crefs.push(Vec::new());
                slab_sph.push(Vec::new());
            }
            for i in 0..nb {
                if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                    let c = if axis == 0 { self.bodies[i].pos.x } else if axis == 1 { self.bodies[i].pos.y } else { self.bodies[i].pos.z };
                    let b = (((c - min_c) * inv_span) as usize).min(63);
                    let s = bin_to_slab[b] as usize;
                    self.body_slab_buf[i] = s as u8;
                    let loc = slab_bodies[s].len();
                    self.body_local_buf[i] = loc as i32;
                    let rec = &self.bodies[i];
                    slab_bodies[s].push(SolverBody {
                        world_idx: i as u32,
                        pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                        force: rec.force, torque: rec.torque,
                        inv_mass: rec.inv_mass, inv_inertia_local: rec.inv_inertia_local,
                        inv_inertia_world: Mat3::ZERO,
                        linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                        gravity_scale: rec.gravity_scale, is_dynamic: true,
                        fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                    });
                }
            }

            let mut seam_bodies: Vec<SolverBody> = Vec::new();
            let mut seam_crefs: Vec<SlabContactRef> = Vec::new();
            let mut seam_sph: Vec<SlabJointRef> = Vec::new();
            let mut slab_seam_locals: Vec<Vec<u32>> = Vec::with_capacity(K);
            let mut slab_seam_globals: Vec<Vec<u32>> = Vec::with_capacity(K);
            let mut static_local: Vec<Vec<(usize, usize)>> = Vec::with_capacity(K);
            for _ in 0..K {
                slab_seam_locals.push(Vec::new());
                slab_seam_globals.push(Vec::new());
                static_local.push(Vec::new());
            }

            // Route ONLY 16-byte SlabContactRefs (12x less data than RawContactInput!)
            for ti in 0..touching_solids.len() {
                let ci = touching_solids[ti] as usize;
                let ba = self.contacts[ci].body_a as usize;
                let bb = self.contacts[ci].body_b as usize;
                let dyn_a = self.bodies[ba].body_type == BodyType::Dynamic;
                let dyn_b = self.bodies[bb].body_type == BodyType::Dynamic;
                if dyn_a && dyn_b {
                    let sa_slab = self.body_slab_buf[ba] as usize;
                    let sb_slab = self.body_slab_buf[bb] as usize;
                    if sa_slab == sb_slab {
                        slab_crefs[sa_slab].push(SlabContactRef {
                            cidx: ci as u32, la: self.body_local_buf[ba] as u32, lb: self.body_local_buf[bb] as u32, island: 0,
                        });
                    } else {
                        let sma = if self.body_seam_buf[ba] >= 0 {
                            self.body_seam_buf[ba] as u32
                        } else {
                            let idx = seam_bodies.len() as u32;
                            self.body_seam_buf[ba] = idx as i32;
                            let rec = &self.bodies[ba];
                            seam_bodies.push(SolverBody {
                                world_idx: ba as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: rec.inv_mass,
                                inv_inertia_local: rec.inv_inertia_local, inv_inertia_world: Mat3::ZERO,
                                linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                                gravity_scale: rec.gravity_scale, is_dynamic: true,
                                fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                            });
                            slab_seam_locals[sa_slab].push(self.body_local_buf[ba] as u32);
                            slab_seam_globals[sa_slab].push(idx);
                            idx
                        };
                        let smb = if self.body_seam_buf[bb] >= 0 {
                            self.body_seam_buf[bb] as u32
                        } else {
                            let idx = seam_bodies.len() as u32;
                            self.body_seam_buf[bb] = idx as i32;
                            let rec = &self.bodies[bb];
                            seam_bodies.push(SolverBody {
                                world_idx: bb as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: rec.inv_mass,
                                inv_inertia_local: rec.inv_inertia_local, inv_inertia_world: Mat3::ZERO,
                                linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                                gravity_scale: rec.gravity_scale, is_dynamic: true,
                                fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                            });
                            slab_seam_locals[sb_slab].push(self.body_local_buf[bb] as u32);
                            slab_seam_globals[sb_slab].push(idx);
                            idx
                        };
                        seam_crefs.push(SlabContactRef { cidx: ci as u32, la: sma, lb: smb, island: 0 });
                    }
                } else {
                    let s = if dyn_a { self.body_slab_buf[ba] as usize } else { self.body_slab_buf[bb] as usize };
                    let la = if dyn_a {
                        self.body_local_buf[ba] as u32
                    } else {
                        let mut found: i32 = -1;
                        for k in 0..static_local[s].len() { if static_local[s][k].0 == ba { found = static_local[s][k].1 as i32; break; } }
                        if found >= 0 { found as u32 } else {
                            let loc = slab_bodies[s].len();
                            static_local[s].push((ba, loc));
                            let rec = &self.bodies[ba];
                            slab_bodies[s].push(SolverBody {
                                world_idx: ba as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                                inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                                is_dynamic: false, fixed_rotation: true, is_bullet: false,
                            });
                            loc as u32
                        }
                    };
                    let lb = if dyn_b {
                        self.body_local_buf[bb] as u32
                    } else {
                        let mut found: i32 = -1;
                        for k in 0..static_local[s].len() { if static_local[s][k].0 == bb { found = static_local[s][k].1 as i32; break; } }
                        if found >= 0 { found as u32 } else {
                            let loc = slab_bodies[s].len();
                            static_local[s].push((bb, loc));
                            let rec = &self.bodies[bb];
                            slab_bodies[s].push(SolverBody {
                                world_idx: bb as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                                inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                                is_dynamic: false, fixed_rotation: true, is_bullet: false,
                            });
                            loc as u32
                        }
                    };
                    slab_crefs[s].push(SlabContactRef { cidx: ci as u32, la, lb, island: 0 });
                }
            }

            // Route spherical joints to interior slab or seam!
            for ji in 0..self.joints.len() {
                if !self.joints[ji].alive || self.joints[ji].def.kind != JointKind::Spherical { continue; }
                let ba = self.joints[ji].body_a;
                let bb = self.joints[ji].body_b;
                let dyn_a = self.bodies[ba].body_type == BodyType::Dynamic;
                let dyn_b = self.bodies[bb].body_type == BodyType::Dynamic;
                if (dyn_a && !self.bodies[ba].awake) || (dyn_b && !self.bodies[bb].awake) { continue; }
                if dyn_a && dyn_b {
                    let sa_slab = self.body_slab_buf[ba] as usize;
                    let sb_slab = self.body_slab_buf[bb] as usize;
                    if sa_slab == sb_slab {
                        slab_sph[sa_slab].push(SlabJointRef { jidx: ji as u32, la: self.body_local_buf[ba] as u32, lb: self.body_local_buf[bb] as u32 });
                    } else {
                        let sma = if self.body_seam_buf[ba] >= 0 {
                            self.body_seam_buf[ba] as usize
                        } else {
                            let idx = seam_bodies.len();
                            self.body_seam_buf[ba] = idx as i32;
                            let rec = &self.bodies[ba];
                            seam_bodies.push(SolverBody {
                                world_idx: ba as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: rec.inv_mass,
                                inv_inertia_local: rec.inv_inertia_local, inv_inertia_world: Mat3::ZERO,
                                linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                                gravity_scale: rec.gravity_scale, is_dynamic: true,
                                fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                            });
                            slab_seam_locals[sa_slab].push(self.body_local_buf[ba] as u32);
                            slab_seam_globals[sa_slab].push(idx as u32);
                            idx
                        };
                        let smb = if self.body_seam_buf[bb] >= 0 {
                            self.body_seam_buf[bb] as usize
                        } else {
                            let idx = seam_bodies.len();
                            self.body_seam_buf[bb] = idx as i32;
                            let rec = &self.bodies[bb];
                            seam_bodies.push(SolverBody {
                                world_idx: bb as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: rec.inv_mass,
                                inv_inertia_local: rec.inv_inertia_local, inv_inertia_world: Mat3::ZERO,
                                linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                                gravity_scale: rec.gravity_scale, is_dynamic: true,
                                fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                            });
                            slab_seam_locals[sb_slab].push(self.body_local_buf[bb] as u32);
                            slab_seam_globals[sb_slab].push(idx as u32);
                            idx
                        };
                        seam_sph.push(SlabJointRef { jidx: ji as u32, la: sma as u32, lb: smb as u32 });
                    }
                } else if dyn_a || dyn_b {
                    let s = if dyn_a { self.body_slab_buf[ba] as usize } else { self.body_slab_buf[bb] as usize };
                    let la = if dyn_a {
                        self.body_local_buf[ba] as usize
                    } else {
                        let mut found: i32 = -1;
                        for k in 0..static_local[s].len() { if static_local[s][k].0 == ba { found = static_local[s][k].1 as i32; break; } }
                        if found >= 0 { found as usize } else {
                            let loc = slab_bodies[s].len();
                            static_local[s].push((ba, loc));
                            let rec = &self.bodies[ba];
                            slab_bodies[s].push(SolverBody {
                                world_idx: ba as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                                inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                                is_dynamic: false, fixed_rotation: true, is_bullet: false,
                            });
                            loc
                        }
                    };
                    let lb = if dyn_b {
                        self.body_local_buf[bb] as usize
                    } else {
                        let mut found: i32 = -1;
                        for k in 0..static_local[s].len() { if static_local[s][k].0 == bb { found = static_local[s][k].1 as i32; break; } }
                        if found >= 0 { found as usize } else {
                            let loc = slab_bodies[s].len();
                            static_local[s].push((bb, loc));
                            let rec = &self.bodies[bb];
                            slab_bodies[s].push(SolverBody {
                                world_idx: bb as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                                force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                                inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                                is_dynamic: false, fixed_rotation: true, is_bullet: false,
                            });
                            loc
                        }
                    };
                    slab_sph[s].push(SlabJointRef { jidx: ji as u32, la: la as u32, lb: lb as u32 });
                }
            }

            let t_p3 = monotonic_ns_now();
            self.prof_island_ns += t_p3 - t_p2;

            let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
            let h = dt / (substeps as f32);
            let inv_h = 1.0 / h;
            let mut finished_results: Vec<SlabResult> = Vec::with_capacity(K);
            self.prof_seam_cnt += seam_crefs.len() as u64;
            let ts_b0 = monotonic_ns_now();
            reuse_slab_shared(&mut self.seam_slab, seam_bodies, &seam_crefs, &self.contacts, &seam_sph, &self.sph_slots, Vec::new(), dt, cfg, prev_step);

            let run_par = cfg!(not(target_arch = "wasm32")) && desired_workers > 1;
            if !run_par {
                for s in 0..K {
                    let b = slab_bodies.remove(0);
                    let cr = slab_crefs.remove(0);
                    let sp = slab_sph.remove(0);
                    reuse_slab_shared(&mut self.local_slabs[s], b, &cr, &self.contacts, &sp, &self.sph_slots, Vec::new(), dt, cfg, prev_step);
                }
                let ts_b1 = monotonic_ns_now();
                self.prof_build_ns += ts_b1 - ts_b0;
                for _sub in 0..substeps {
                    for s in 0..K { step_slab_push(&mut self.local_slabs[s], h, inv_h, cfg); }
                    for s in 0..K {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                    }
                    let ts_s0 = monotonic_ns_now();
                    step_seam_push(&mut self.seam_slab, h, inv_h, cfg);
                    self.prof_seam_ns += monotonic_ns_now() - ts_s0;
                    for s in 0..K {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                    }
                    for s in 0..K { step_slab_relax(&mut self.local_slabs[s], h, inv_h, cfg); }
                    for s in 0..K {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                    }
                    let ts_s1 = monotonic_ns_now();
                    step_seam_relax(&mut self.seam_slab, h, inv_h);
                    self.prof_seam_ns += monotonic_ns_now() - ts_s1;
                    for s in 0..K {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                    }
                }
                let ts_f0 = monotonic_ns_now();
                self.prof_push_ns += ts_f0 - ts_b1;
                let seam_res = finish_slab_to_result(&mut self.seam_slab, cfg, false);
                for s in 0..K {
                    let locs = &slab_seam_locals[s];
                    let glbs = &slab_seam_globals[s];
                    for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                }
                for s in 0..K {
                    finished_results.push(finish_slab_to_result(&mut self.local_slabs[s], cfg, true));
                }
                finished_results.push(seam_res);
                self.prof_finish_ns += monotonic_ns_now() - ts_f0;
            }

            #[cfg(not(target_arch = "wasm32"))]
            if run_par {
                if let Some(ref pool) = self.pool {
                    let w_used = pool.txs.len().min(K - 1);
                    let local_count = K - w_used;

                    let mut wb_list: Vec<Vec<SolverBody>> = Vec::with_capacity(w_used);
                    let mut wc_list: Vec<Vec<SlabContactRef>> = Vec::with_capacity(w_used);
                    let mut ws_list: Vec<Vec<SlabJointRef>> = Vec::with_capacity(w_used);
                    for _ in 0..w_used {
                        wb_list.push(slab_bodies.pop().unwrap());
                        wc_list.push(slab_crefs.pop().unwrap());
                        ws_list.push(slab_sph.pop().unwrap());
                    }
                    for wi in 0..w_used {
                        let s_idx = local_count + wi;
                        let wb = wb_list.pop().unwrap();
                        let wc = wc_list.pop().unwrap();
                        let ws = ws_list.pop().unwrap();
                        let _ = pool.txs[wi].send(WorkerMsg::SlabInitShared(
                            s_idx, wb, wc, std::sync::Arc::clone(&self.contacts), ws, std::sync::Arc::clone(&self.sph_slots), slab_seam_locals[s_idx].clone(), dt, cfg, prev_step,
                        ));
                    }
                    for s in 0..local_count {
                        let lb = slab_bodies.remove(0);
                        let lc = slab_crefs.remove(0);
                        let ls = slab_sph.remove(0);
                        reuse_slab_shared(&mut self.local_slabs[s], lb, &lc, &self.contacts, &ls, &self.sph_slots, Vec::new(), dt, cfg, prev_step);
                    }
                    for wi in 0..w_used { let _ = pool.rxs[wi].recv(); }
                    let ts_b1 = monotonic_ns_now();
                    self.prof_build_ns += ts_b1 - ts_b0;

                    let mut next_in: Vec<Vec<BodyState>> = Vec::with_capacity(w_used);
                    for _ in 0..w_used { next_in.push(Vec::new()); }

                    for _sub in 0..substeps {
                        for wi in 0..w_used {
                            let mut payload = Vec::new();
                            std::mem::swap(&mut payload, &mut next_in[wi]);
                            let _ = pool.txs[wi].send(WorkerMsg::SlabPush(payload, h, inv_h, cfg));
                        }
                        for s in 0..local_count {
                            step_slab_push(&mut self.local_slabs[s], h, inv_h, cfg);
                            let locs = &slab_seam_locals[s];
                            let glbs = &slab_seam_globals[s];
                            for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                        }
                        for wi in 0..w_used {
                            let s_idx = local_count + wi;
                            if let Ok(WorkerReply::SlabSeamOut(out)) = pool.rxs[wi].recv() {
                                let glbs = &slab_seam_globals[s_idx];
                                for k in 0..out.len() { self.seam_slab.st[glbs[k] as usize] = out[k]; }
                            }
                        }
                        let ts_s0 = monotonic_ns_now();
                        step_seam_push(&mut self.seam_slab, h, inv_h, cfg);
                        self.prof_seam_ns += monotonic_ns_now() - ts_s0;
                        for s in 0..local_count {
                            let locs = &slab_seam_locals[s];
                            let glbs = &slab_seam_globals[s];
                            for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                        }
                        for wi in 0..w_used {
                            let s_idx = local_count + wi;
                            let glbs = &slab_seam_globals[s_idx];
                            let mut payload = Vec::with_capacity(glbs.len());
                            for k in 0..glbs.len() { payload.push(self.seam_slab.st[glbs[k] as usize]); }
                            let _ = pool.txs[wi].send(WorkerMsg::SlabRelax(payload, h, inv_h, cfg));
                        }
                        for s in 0..local_count {
                            step_slab_relax(&mut self.local_slabs[s], h, inv_h, cfg);
                            let locs = &slab_seam_locals[s];
                            let glbs = &slab_seam_globals[s];
                            for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                        }
                        for wi in 0..w_used {
                            let s_idx = local_count + wi;
                            if let Ok(WorkerReply::SlabSeamOut(out)) = pool.rxs[wi].recv() {
                                let glbs = &slab_seam_globals[s_idx];
                                for k in 0..out.len() { self.seam_slab.st[glbs[k] as usize] = out[k]; }
                            }
                        }
                        let ts_s1 = monotonic_ns_now();
                        step_seam_relax(&mut self.seam_slab, h, inv_h);
                        self.prof_seam_ns += monotonic_ns_now() - ts_s1;
                        for s in 0..local_count {
                            let locs = &slab_seam_locals[s];
                            let glbs = &slab_seam_globals[s];
                            for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                        }
                        for wi in 0..w_used {
                            let s_idx = local_count + wi;
                            let glbs = &slab_seam_globals[s_idx];
                            let mut payload = Vec::with_capacity(glbs.len());
                            for k in 0..glbs.len() { payload.push(self.seam_slab.st[glbs[k] as usize]); }
                            next_in[wi] = payload;
                        }
                    }

                    let ts_f0 = monotonic_ns_now();
                    self.prof_push_ns += ts_f0 - ts_b1;
                    let seam_res = finish_slab_to_result(&mut self.seam_slab, cfg, false);
                    for s in 0..local_count {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                    }
                    for wi in 0..w_used {
                        let s_idx = local_count + wi;
                        let glbs = &slab_seam_globals[s_idx];
                        let mut payload = Vec::with_capacity(glbs.len());
                        for k in 0..glbs.len() { payload.push(self.seam_slab.st[glbs[k] as usize]); }
                        let _ = pool.txs[wi].send(WorkerMsg::SlabFinish(payload, cfg));
                    }
                    for s in 0..local_count {
                        finished_results.push(finish_slab_to_result(&mut self.local_slabs[s], cfg, true));
                    }
                    for wi in 0..w_used {
                        if let Ok(WorkerReply::BatchDone(_, done)) = pool.rxs[wi].recv() {
                            finished_results.push(done);
                        }
                    }
                    finished_results.push(seam_res);
                    self.prof_finish_ns += monotonic_ns_now() - ts_f0;
                }
            }

            let t_p4 = monotonic_ns_now();
            self.prof_solve_ns += t_p4 - t_p3;

            for ri in 0..finished_results.len() {
                self.scatter_slab_result(&finished_results[ri], cur_step);
            }

            let t_p5 = monotonic_ns_now();
            self.prof_scatter_ns += t_p5 - t_p4;
        } else {
            // =========================================================================
            // PATH B: Multi-Island Cache-Private Batches (Zero-Copy ContactSlot Sharing!)
            // Per-island W4 packing guarantees 100% BIT-EXACT 1T == NT determinism!
            // =========================================================================
            let num_batches = if desired_workers > 1 && island_count >= 2 {
                desired_workers.min(island_count)
            } else {
                1
            };

            let mut island_to_batch: Vec<usize> = vec![0; island_count];
            if num_batches > 1 {
                let mut island_weight: Vec<usize> = vec![1; island_count];
                for ti in 0..touching_solids.len() {
                    let ci = touching_solids[ti] as usize;
                    let ba = self.contacts[ci].body_a as usize;
                    let bb = self.contacts[ci].body_b as usize;
                    let isl = if self.bodies[ba].body_type == BodyType::Dynamic {
                        self.root_to_island[uf_find(&mut self.uf_parent, ba)]
                    } else {
                        self.root_to_island[uf_find(&mut self.uf_parent, bb)]
                    };
                    if isl >= 0 { island_weight[isl as usize] += 4; }
                }
                for ji in 0..self.joints.len() {
                    let j = &self.joints[ji];
                    if !j.alive || j.def.kind == JointKind::Filter { continue; }
                    let isl = if self.bodies[j.body_a].body_type == BodyType::Dynamic {
                        self.root_to_island[uf_find(&mut self.uf_parent, j.body_a)]
                    } else {
                        self.root_to_island[uf_find(&mut self.uf_parent, j.body_b)]
                    };
                    if isl >= 0 { island_weight[isl as usize] += 3; }
                }
                let mut batch_load: Vec<usize> = vec![0; num_batches];
                for isl in 0..island_count {
                    let mut best_b: usize = 0;
                    for b in 1..num_batches {
                        if batch_load[b] < batch_load[best_b] { best_b = b; }
                    }
                    island_to_batch[isl] = best_b;
                    batch_load[best_b] += island_weight[isl];
                }
            }

            let mut b_bodies: Vec<Vec<SolverBody>> = Vec::with_capacity(num_batches);
            let mut b_crefs: Vec<Vec<SlabContactRef>> = Vec::with_capacity(num_batches);
            let mut b_sph: Vec<Vec<SlabJointRef>> = Vec::with_capacity(num_batches);
            let mut b_joints: Vec<Vec<Joint>> = Vec::with_capacity(num_batches);
            for _ in 0..num_batches {
                b_bodies.push(Vec::new());
                b_crefs.push(Vec::new());
                b_sph.push(Vec::new());
                b_joints.push(Vec::new());
            }

            self.body_local_buf.clear();
            for _ in 0..nb { self.body_local_buf.push(-1); }

            for i in 0..nb {
                if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                    let isl = self.root_to_island[uf_find(&mut self.uf_parent, i)] as usize;
                    let bi = island_to_batch[isl];
                    let local_i = b_bodies[bi].len();
                    self.body_local_buf[i] = local_i as i32;
                    let rec = &self.bodies[i];
                    b_bodies[bi].push(SolverBody {
                        world_idx: i as u32,
                        pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                        force: rec.force, torque: rec.torque,
                        inv_mass: rec.inv_mass, inv_inertia_local: rec.inv_inertia_local,
                        inv_inertia_world: Mat3::ZERO,
                        linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                        gravity_scale: rec.gravity_scale, is_dynamic: true,
                        fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                    });
                }
            }

            let mut static_local: Vec<Vec<(usize, usize)>> = Vec::with_capacity(num_batches);
            for _ in 0..num_batches { static_local.push(Vec::new()); }

            for ti in 0..touching_solids.len() {
                let ci = touching_solids[ti] as usize;
                let ba = self.contacts[ci].body_a as usize;
                let bb = self.contacts[ci].body_b as usize;
                let dyn_a = self.bodies[ba].body_type == BodyType::Dynamic;
                let dyn_b = self.bodies[bb].body_type == BodyType::Dynamic;
                let isl = if dyn_a {
                    self.root_to_island[uf_find(&mut self.uf_parent, ba)]
                } else if dyn_b {
                    self.root_to_island[uf_find(&mut self.uf_parent, bb)]
                } else {
                    -1
                };
                if isl < 0 { continue; }
                let bi = island_to_batch[isl as usize];

                let la = if dyn_a {
                    self.body_local_buf[ba] as u32
                } else {
                    let mut found: i32 = -1;
                    for si in 0..static_local[bi].len() { if static_local[bi][si].0 == ba { found = static_local[bi][si].1 as i32; break; } }
                    if found >= 0 { found as u32 } else {
                        let loc = b_bodies[bi].len();
                        static_local[bi].push((ba, loc));
                        let rec = &self.bodies[ba];
                        b_bodies[bi].push(SolverBody {
                            world_idx: ba as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                            force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                            inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                            is_dynamic: false, fixed_rotation: true, is_bullet: false,
                        });
                        loc as u32
                    }
                };
                let lb = if dyn_b {
                    self.body_local_buf[bb] as u32
                } else {
                    let mut found: i32 = -1;
                    for si in 0..static_local[bi].len() { if static_local[bi][si].0 == bb { found = static_local[bi][si].1 as i32; break; } }
                    if found >= 0 { found as u32 } else {
                        let loc = b_bodies[bi].len();
                        static_local[bi].push((bb, loc));
                        let rec = &self.bodies[bb];
                        b_bodies[bi].push(SolverBody {
                            world_idx: bb as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                            force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                            inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                            is_dynamic: false, fixed_rotation: true, is_bullet: false,
                        });
                        loc as u32
                    }
                };
                b_crefs[bi].push(SlabContactRef { cidx: ci as u32, la, lb, island: isl as u32 });
            }

            for ji in 0..self.joints.len() {
                if !self.joints[ji].alive || self.joints[ji].def.kind == JointKind::Filter { continue; }
                let ba = self.joints[ji].body_a;
                let bb = self.joints[ji].body_b;
                let dyn_a = self.bodies[ba].body_type == BodyType::Dynamic;
                let dyn_b = self.bodies[bb].body_type == BodyType::Dynamic;
                let isl = if dyn_a && self.bodies[ba].awake {
                    self.root_to_island[uf_find(&mut self.uf_parent, ba)]
                } else if dyn_b && self.bodies[bb].awake {
                    self.root_to_island[uf_find(&mut self.uf_parent, bb)]
                } else {
                    -1
                };
                if isl < 0 { continue; }
                let bi = island_to_batch[isl as usize];

                let la = if dyn_a {
                    self.body_local_buf[ba] as usize
                } else {
                    let mut found: i32 = -1;
                    for si in 0..static_local[bi].len() { if static_local[bi][si].0 == ba { found = static_local[bi][si].1 as i32; break; } }
                    if found >= 0 { found as usize } else {
                        let loc = b_bodies[bi].len();
                        static_local[bi].push((ba, loc));
                        let rec = &self.bodies[ba];
                        b_bodies[bi].push(SolverBody {
                            world_idx: ba as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                            force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                            inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                            is_dynamic: false, fixed_rotation: true, is_bullet: false,
                        });
                        loc
                    }
                };
                let lb = if dyn_b {
                    self.body_local_buf[bb] as usize
                } else {
                    let mut found: i32 = -1;
                    for si in 0..static_local[bi].len() { if static_local[bi][si].0 == bb { found = static_local[bi][si].1 as i32; break; } }
                    if found >= 0 { found as usize } else {
                        let loc = b_bodies[bi].len();
                        static_local[bi].push((bb, loc));
                        let rec = &self.bodies[bb];
                        b_bodies[bi].push(SolverBody {
                            world_idx: bb as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                            force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: 0.0, inv_inertia_local: Vec3::ZERO,
                            inv_inertia_world: Mat3::ZERO, linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 0.0,
                            is_dynamic: false, fixed_rotation: true, is_bullet: false,
                        });
                        loc
                    }
                };

                if self.joints[ji].def.kind == JointKind::Spherical {
                    b_sph[bi].push(SlabJointRef { jidx: ji as u32, la: la as u32, lb: lb as u32 });
                } else {
                    let mut j_copy = self.joints[ji].clone();
                    j_copy.body_a = la;
                    j_copy.body_b = lb;
                    b_joints[bi].push(j_copy);
                }
            }

            let t_p3 = monotonic_ns_now();
            self.prof_island_ns += t_p3 - t_p2;

            let mut done_results: Vec<SlabResult> = Vec::with_capacity(num_batches);
            #[cfg(not(target_arch = "wasm32"))]
            {
                if num_batches > 1 {
                    if let Some(ref pool) = self.pool {
                        let mut dispatched: usize = 0;
                        while b_bodies.len() > 1 {
                            let b_idx = b_bodies.len() - 1;
                            let bb = b_bodies.pop().unwrap();
                            let bc = b_crefs.pop().unwrap();
                            let bs = b_sph.pop().unwrap();
                            let bj = b_joints.pop().unwrap();
                            let _ = pool.txs[dispatched].send(WorkerMsg::SolveBatchShared(
                                b_idx, bb, bc, std::sync::Arc::clone(&self.contacts), bs, std::sync::Arc::clone(&self.sph_slots), bj, dt, cfg, prev_step,
                            ));
                            dispatched += 1;
                        }
                        let bb0 = b_bodies.pop().unwrap();
                        let bc0 = b_crefs.pop().unwrap();
                        let bs0 = b_sph.pop().unwrap();
                        let bj0 = b_joints.pop().unwrap();
                        done_results.push(solve_batch_reusable(&mut self.local_slabs[0], bb0, &bc0, &self.contacts, &bs0, &self.sph_slots, bj0, dt, cfg, prev_step));
                        for wi in 0..dispatched {
                            if let Ok(WorkerReply::BatchDone(_, b)) = pool.rxs[wi].recv() {
                                done_results.push(b);
                            }
                        }
                    } else {
                        while !b_bodies.is_empty() {
                            let bb = b_bodies.pop().unwrap();
                            let bc = b_crefs.pop().unwrap();
                            let bs = b_sph.pop().unwrap();
                            let bj = b_joints.pop().unwrap();
                            done_results.push(solve_batch_reusable(&mut self.local_slabs[0], bb, &bc, &self.contacts, &bs, &self.sph_slots, bj, dt, cfg, prev_step));
                        }
                    }
                } else {
                    let bb = b_bodies.pop().unwrap();
                    let bc = b_crefs.pop().unwrap();
                    let bs = b_sph.pop().unwrap();
                    let bj = b_joints.pop().unwrap();
                    done_results.push(solve_batch_reusable(&mut self.local_slabs[0], bb, &bc, &self.contacts, &bs, &self.sph_slots, bj, dt, cfg, prev_step));
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                while !b_bodies.is_empty() {
                    let bb = b_bodies.pop().unwrap();
                    let bc = b_crefs.pop().unwrap();
                    let bs = b_sph.pop().unwrap();
                    let bj = b_joints.pop().unwrap();
                    done_results.push(solve_batch_reusable(&mut self.local_slabs[0], bb, &bc, &self.contacts, &bs, &self.sph_slots, bj, dt, cfg, prev_step));
                }
            }

            let t_p4 = monotonic_ns_now();
            self.prof_solve_ns += t_p4 - t_p3;

            for ri in 0..done_results.len() {
                self.scatter_slab_result(&done_results[ri], cur_step);
            }

            let t_p5 = monotonic_ns_now();
            self.prof_scatter_ns += t_p5 - t_p4;
        }

        // 9. Island-Based Sleep Update.
        if self.config.enable_sleep {
            let lin_tol2 = self.config.sleep_linear_tolerance * self.config.sleep_linear_tolerance;
            let ang_tol2 = self.config.sleep_angular_tolerance * self.config.sleep_angular_tolerance;
            let mut island_min_sleep: Vec<f32> = vec![1.0e30; island_count];

            for i in 0..nb {
                if !self.bodies[i].alive || self.bodies[i].body_type != BodyType::Dynamic || !self.bodies[i].awake { continue; }
                let isl = self.root_to_island[uf_find(&mut self.uf_parent, i)] as usize;
                if !self.bodies[i].allow_sleep
                    || self.bodies[i].vel.length_sq() > lin_tol2
                    || self.bodies[i].ang_vel.length_sq() > ang_tol2
                {
                    self.bodies[i].sleep_time = 0.0;
                    island_min_sleep[isl] = 0.0;
                } else {
                    self.bodies[i].sleep_time += dt;
                    if self.bodies[i].sleep_time < island_min_sleep[isl] {
                        island_min_sleep[isl] = self.bodies[i].sleep_time;
                    }
                }
            }

            for i in 0..nb {
                if !self.bodies[i].alive || self.bodies[i].body_type != BodyType::Dynamic || !self.bodies[i].awake { continue; }
                let isl = self.root_to_island[uf_find(&mut self.uf_parent, i)] as usize;
                if island_min_sleep[isl] >= self.config.sleep_time_threshold {
                    self.bodies[i].awake = false;
                    self.bodies[i].vel = Vec3::ZERO;
                    self.bodies[i].ang_vel = Vec3::ZERO;
                    self.bodies[i].force = Vec3::ZERO;
                    self.bodies[i].torque = Vec3::ZERO;
                    self.sleep_events.push((self.bodies[i].id, true));
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Spatial Queries
    // -------------------------------------------------------------------------

    pub fn cast_ray_closest(&self, ray: Ray, max_t: f32, filter: Filter) -> Option<RayHit> {
        let mut best_t = max_t;
        let mut best: Option<RayHit> = None;
        let inv_dir = ray.inv_dir();

        for si in 0..self.shapes.len() {
            let s = &self.shapes[si];
            if !s.alive || !s.enabled || s.is_sensor { continue; }
            if !filter.should_collide(s.filter) { continue; }
            let bi = s.body_idx;
            if !self.bodies[bi].alive { continue; }
            let xf = Transform::new(self.bodies[bi].pos, self.bodies[bi].rot).mul(s.local_transform);
            let aabb = s.geometry.compute_aabb(xf);
            if aabb.ray_intersect(ray.origin, inv_dir, best_t).is_none() { continue; }
            if let Some((t, normal)) = s.geometry.cast_ray(xf, ray, best_t) {
                if t < best_t {
                    best_t = t;
                    best = Some(RayHit {
                        body: self.bodies[bi].id, shape: s.id,
                        user_tag: s.user_tag, body_tag: self.bodies[bi].user_tag,
                        t, point: ray.point_at(t), normal,
                    });
                }
            }
        }
        best
    }

    pub fn overlap_aabb(&self, aabb: Aabb, filter: Filter) -> Vec<ShapeId> {
        let mut out: Vec<ShapeId> = Vec::new();
        for si in 0..self.shapes.len() {
            let s = &self.shapes[si];
            if !s.alive || !s.enabled { continue; }
            if !filter.should_collide(s.filter) { continue; }
            let bi = s.body_idx;
            if !self.bodies[bi].alive { continue; }
            let xf = Transform::new(self.bodies[bi].pos, self.bodies[bi].rot).mul(s.local_transform);
            if s.geometry.compute_aabb(xf).overlaps(aabb) { out.push(s.id); }
        }
        out
    }

    pub fn cast_shape(&self, geo: &ShapeGeometry, xf0: Transform, delta: Vec3, filter: Filter) -> Option<ShapeCastHit> {
        let mut best_f: f32 = 1.0001;
        let mut best: Option<ShapeCastHit> = None;
        let sweep_aabb = geo.compute_aabb(xf0).union(geo.compute_aabb(Transform::new(xf0.pos.add(delta), xf0.rot))).expand(0.05);

        for si in 0..self.shapes.len() {
            let s = &self.shapes[si];
            if !s.alive || !s.enabled || s.is_sensor { continue; }
            if !filter.should_collide(s.filter) { continue; }
            let bi = s.body_idx;
            if !self.bodies[bi].alive { continue; }
            let xf_b = Transform::new(self.bodies[bi].pos, self.bodies[bi].rot).mul(s.local_transform);
            if !s.geometry.compute_aabb(xf_b).overlaps(sweep_aabb) { continue; }
            if let Some(f) = compute_toi(geo, xf0, delta, Vec3::ZERO, &s.geometry, xf_b, Vec3::ZERO, Vec3::ZERO, 1.0) {
                if f < best_f {
                    let hit_xf = Transform::new(xf0.pos.add(delta.mul(f)), xf0.rot);
                    let m = collide_shapes(geo, hit_xf, &s.geometry, xf_b, 0.05);
                    let (pt, norm) = if m.count > 0 {
                        (m.points[0].point, m.normal.neg())
                    } else {
                        (hit_xf.pos, delta.neg().normalize_or(Vec3::Y))
                    };
                    best_f = f;
                    best = Some(ShapeCastHit { body: self.bodies[bi].id, shape: s.id, fraction: f, point: pt, normal: norm });
                }
            }
        }
        best
    }

    // -------------------------------------------------------------------------
    // Snapshots, Rollback, Diagnostics & Deterministic Hash
    // -------------------------------------------------------------------------

    pub fn snapshot(&self) -> WorldSnapshot {
        let mut snaps = Vec::with_capacity(self.bodies.len());
        for i in 0..self.bodies.len() {
            let b = &self.bodies[i];
            snaps.push(BodySnapshot { pos: b.pos, rot: b.rot, vel: b.vel, ang_vel: b.ang_vel, awake: b.awake, sleep_time: b.sleep_time });
        }
        WorldSnapshot { step_count: self.step_count, bodies: snaps }
    }

    pub fn restore(&mut self, snap: &WorldSnapshot) {
        self.step_count = snap.step_count;
        let n = self.bodies.len().min(snap.bodies.len());
        for i in 0..n {
            let s = snap.bodies[i];
            self.bodies[i].pos = s.pos;
            self.bodies[i].rot = s.rot;
            self.bodies[i].vel = s.vel;
            self.bodies[i].ang_vel = s.ang_vel;
            self.bodies[i].awake = s.awake;
            self.bodies[i].sleep_time = s.sleep_time;
            self.bodies[i].force = Vec3::ZERO;
            self.bodies[i].torque = Vec3::ZERO;
        }
        std::sync::Arc::make_mut(&mut self.contacts).clear();
        self.contact_meta.clear();
        self.contact_free.clear();
        self.pair_map.clear();
        self.broadphase.reset_incremental();
        self.topology_dirty = true;
        for si in 0..self.shapes.len() { self.shapes[si].fat_aabb = Aabb::EMPTY; }
        for si in 0..self.shape_fat_aabb.len() { self.shape_fat_aabb[si] = Aabb::EMPTY; }
    }

    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for i in 0..self.bodies.len() {
            let b = &self.bodies[i];
            if !b.alive || b.body_type != BodyType::Dynamic { continue; }
            h = fnv_mix_u64(h, i as u64);
            h = fnv_mix_f32(h, b.pos.x); h = fnv_mix_f32(h, b.pos.y); h = fnv_mix_f32(h, b.pos.z);
            h = fnv_mix_f32(h, b.rot.x); h = fnv_mix_f32(h, b.rot.y); h = fnv_mix_f32(h, b.rot.z); h = fnv_mix_f32(h, b.rot.w);
            h = fnv_mix_f32(h, b.vel.x); h = fnv_mix_f32(h, b.vel.y); h = fnv_mix_f32(h, b.vel.z);
            h = fnv_mix_f32(h, b.ang_vel.x); h = fnv_mix_f32(h, b.ang_vel.y); h = fnv_mix_f32(h, b.ang_vel.z);
        }
        h
    }

    pub fn stats(&self) -> WorldStats {
        let mut bodies: usize = 0;
        let mut awake: usize = 0;
        for i in 0..self.bodies.len() {
            if self.bodies[i].alive {
                bodies += 1;
                if self.bodies[i].awake { awake += 1; }
            }
        }
        let mut shapes: usize = 0;
        for i in 0..self.shapes.len() { if self.shapes[i].alive { shapes += 1; } }
        let mut joints: usize = 0;
        for i in 0..self.joints.len() { if self.joints[i].alive { joints += 1; } }
        WorldStats {
            body_count: bodies, awake_bodies: awake, shape_count: shapes,
            contact_count: self.last_contact_count, joint_count: joints,
            island_count: self.last_island_count, step_count: self.step_count,
        }
    }
}

#[test]
fn test_world_stack_sleep_determinism_and_breakable_joint() {
    let mut w = PhysicsWorld::default();
    let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
    w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));

    let mut stack = Vec::new();
    for i in 0..10 {
        let b = w.create_body(BodyDef::dynamic(Vec3::new(0.0, 0.5 + (i as f32) * 1.0, 0.0)));
        w.attach_shape(b, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) }));
        stack.push(b);
    }
    for _ in 0..180 { w.step(1.0 / 60.0); }
    let top_p = w.get_body_pos(stack[9]);
    assert!((top_p.y - 9.5).abs() < 0.08);
    assert!((top_p.x).abs() < 0.05);
    assert!(!w.is_body_awake(stack[9]));

    let build_scene = |workers: usize| -> u64 {
        let mut world = PhysicsWorld::default();
        world.set_worker_count(workers);
        let g = world.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        world.attach_shape(g, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(100.0, 0.5, 100.0) }));
        for p in 0..4 {
            let ox = (p as f32) * 15.0;
            for row in 0..5 {
                for col in 0..(5 - row) {
                    let x = ox + (col as f32) * 1.05 + (row as f32) * 0.525;
                    let y = 0.5 + (row as f32) * 1.0;
                    let b = world.create_body(BodyDef::dynamic(Vec3::new(x, y, 0.0)));
                    world.attach_shape(b, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) }));
                }
            }
        }
        for _ in 0..60 { world.step(1.0 / 60.0); }
        world.state_hash()
    };
    let h1 = build_scene(1);
    let h4 = build_scene(4);
    assert_eq!(h1, h4);

    let mut bw = PhysicsWorld::default();
    let anchor = bw.create_body(BodyDef::static_body(Vec3::new(0.0, 5.0, 0.0)));
    let hang = bw.create_body(BodyDef::dynamic(Vec3::new(0.0, 4.0, 0.0)));
    bw.attach_shape(hang, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) }));
    let mut jdef = JointDef::weld(anchor, hang, Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.0, 0.5, 0.0));
    jdef.break_force = 50.0;
    bw.create_joint(jdef);
    bw.explode(Vec3::new(0.0, 3.0, 0.0), 5.0, 500.0);
    bw.step(1.0 / 60.0);
    assert_eq!(bw.joint_break_events.len(), 1);
}

#[inline(always)]
fn monotonic_ns_now() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    { std::time::monotonic_ns() }
    #[cfg(target_arch = "wasm32")]
    { 0 }
}
