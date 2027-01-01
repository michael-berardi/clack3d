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
    pub unit_volume: f32,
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
    Cylinder(f32, f32),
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
    hull_idx: i32,
    mesh_idx: i32,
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
        (PrimGeo::Sphere(ra), PrimGeo::Cylinder(hb, rb)) => collide_sphere_cylinder(xf_a, ra, xf_b, hb, rb, spec),
        (PrimGeo::Cylinder(ha, ra), PrimGeo::Sphere(rb)) => collide_sphere_cylinder(xf_b, rb, xf_a, ha, ra, spec).flip(),
        (PrimGeo::Cylinder(ha, ra), PrimGeo::Box(hb)) => collide_cylinder_box(xf_a, ha, ra, xf_b, hb, spec),
        (PrimGeo::Box(ha), PrimGeo::Cylinder(hb, rb)) => collide_cylinder_box(xf_b, hb, rb, xf_a, ha, spec).flip(),
        (PrimGeo::Capsule(ha, ra), PrimGeo::Cylinder(hb, rb)) => collide_capsule_cylinder(xf_a, ha, ra, xf_b, hb, rb, spec),
        (PrimGeo::Cylinder(ha, ra), PrimGeo::Capsule(hb, rb)) => collide_capsule_cylinder(xf_b, hb, rb, xf_a, ha, ra, spec).flip(),
        (PrimGeo::Cylinder(ha, ra), PrimGeo::Cylinder(hb, rb)) => collide_cylinder_cylinder(xf_a, ha, ra, xf_b, hb, rb, spec),
    }
}

fn shape_to_prim(geo: &ShapeGeometry) -> Option<PrimGeo> {
    match geo {
        ShapeGeometry::Box { half } => Some(PrimGeo::Box(*half)),
        ShapeGeometry::Sphere { radius } => Some(PrimGeo::Sphere(*radius)),
        ShapeGeometry::Capsule { half_height, radius } => Some(PrimGeo::Capsule(*half_height, *radius)),
        ShapeGeometry::Cylinder { half_height, radius } => Some(PrimGeo::Cylinder(*half_height, *radius)),
        _ => None,
    }
}

fn prim_to_geo(p: PrimGeo) -> ShapeGeometry {
    match p {
        PrimGeo::Box(h) => ShapeGeometry::Box { half: h },
        PrimGeo::Sphere(r) => ShapeGeometry::Sphere { radius: r },
        PrimGeo::Capsule(hh, r) => ShapeGeometry::Capsule { half_height: hh, radius: r },
        PrimGeo::Cylinder(hh, r) => ShapeGeometry::Cylinder { half_height: hh, radius: r },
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
#[derive(Clone, Copy, Debug)]
struct ActivePair {
    cidx: u32,
    sa: u32,
    sb: u32,
}

#[derive(Clone, Debug)]
struct SharedNarrowBuf {
    poses: Vec<Transform>,
    body_spec: Vec<f32>,
    aabbs: Vec<Aabb>,
    metas: Vec<FastShapeMeta>,
    active: Vec<ActivePair>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
struct BodyKin {
    pos: Vec3,
    rot: Quat,
    vel: Vec3,
    alive: bool,
    awake: bool,
    is_kin: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Debug)]
struct ShapeMetaBrief {
    filter: Filter,
    is_sensor: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct SlabInitItem {
    s_idx: usize,
    bodies: Vec<SolverBody>,
    crefs: Vec<SlabContactRef>,
    srefs: Vec<SlabJointRef>,
    seam_locals: Vec<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
enum WorkerMsg {
    SolveBatchShared(usize, Vec<SolverBody>, Vec<SlabContactRef>, std::sync::Arc<Vec<ContactSlot>>, Vec<SlabJointRef>, std::sync::Arc<Vec<SphericalSlot>>, Vec<Joint>, f32, SolverConfig, u64),
    SapSweepRange(std::sync::Arc<Vec<SapItem>>, usize, usize),
    DynBvhRange(
        std::sync::Arc<DynBvh4>,
        std::sync::Arc<Vec<BroadProxy>>,
        std::sync::Arc<Vec<BroadProxy>>,
        std::sync::Arc<Vec<u32>>,
        std::sync::Arc<FastPairSet>,
        u32, bool, usize, usize,
    ),
    DynBvhSteal(
        std::sync::Arc<DynBvh4>,
        std::sync::Arc<Vec<BroadProxy>>,
        std::sync::Arc<Vec<BroadProxy>>,
        std::sync::Arc<Vec<u32>>,
        std::sync::Arc<FastPairSet>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        u32, bool, usize, usize,
    ),
    NarrowRange(
        std::sync::Arc<SharedNarrowBuf>,
        std::sync::Arc<Vec<ContactSlot>>,
        std::sync::Arc<Vec<TriangleMesh>>,
        std::sync::Arc<Vec<ConvexHull>>,
        std::sync::Arc<Vec<ShapeGeometry>>,
        usize, usize, f32,
    ),
    ValRange(
        std::sync::Arc<Vec<u32>>,
        std::sync::Arc<Vec<ContactPairMeta>>,
        std::sync::Arc<Vec<Aabb>>,
        std::sync::Arc<Vec<Aabb>>,
        std::sync::Arc<Vec<u64>>,
        std::sync::Arc<Vec<u8>>,
        u64, usize, usize,
    ),
    NarrowSteal(
        std::sync::Arc<SharedNarrowBuf>,
        std::sync::Arc<Vec<ContactSlot>>,
        std::sync::Arc<Vec<TriangleMesh>>,
        std::sync::Arc<Vec<ConvexHull>>,
        std::sync::Arc<Vec<ShapeGeometry>>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
        usize, usize, f32,
    ),
    AabbRange(
        std::sync::Arc<Vec<BodyKin>>,
        std::sync::Arc<Vec<FastAabbPrim>>,
        std::sync::Arc<Vec<Aabb>>,
        std::sync::Arc<Vec<ShapeMetaBrief>>,
        f32, f32, f32, usize, usize,
    ),
    SlabRunFull(Vec<SlabInitItem>, std::sync::Arc<Vec<ContactSlot>>, std::sync::Arc<Vec<SphericalSlot>>, f32, SolverConfig, u64, usize),
    SlabInitGroup(Vec<SlabInitItem>, std::sync::Arc<Vec<ContactSlot>>, std::sync::Arc<Vec<SphericalSlot>>, f32, SolverConfig, u64),
    SlabPushGroup(Vec<Vec<BodyState>>, f32, f32, SolverConfig),
    SlabRelaxGroup(Vec<Vec<BodyState>>, f32, f32, SolverConfig),
    SlabFinishGroup(Vec<Vec<BodyState>>, SolverConfig),
    Shutdown,
}

#[cfg(not(target_arch = "wasm32"))]
enum WorkerReply {
    BatchDone(usize, SlabResult),
    SapSweepDone(Vec<BroadPair>),
    DynBvhDone(Vec<BroadPair>),
    NarrowRangeDone(Vec<(u32, Manifold)>, Vec<u32>, Vec<(u32, i8, f32)>),
    AabbRangeDone(usize, Vec<(u32, Aabb)>, Vec<(u32, Aabb, BroadProxy)>, Vec<u32>),
    ValRangeDone(Vec<usize>, Vec<ActivePair>),
    NarrowStealDone(Vec<(u32, Manifold)>, Vec<u32>, Vec<(u32, i8, f32)>, Vec<(usize, usize, usize, usize, usize, usize, usize)>),
    SlabReady,
    SlabSeamGroupOut(Vec<Vec<BodyState>>),
    SlabFinishGroupDone(Vec<SlabResult>),
}

#[cfg(not(target_arch = "wasm32"))]
fn collide_prim_vs_hull_geo(p: PrimGeo, xf_p: Transform, h: &ConvexHull, h_geo: &ShapeGeometry, xf_h: Transform, spec: f32) -> Manifold {
    match p {
        PrimGeo::Box(half) => collide_box_hull(xf_p, half, h, xf_h, spec),
        PrimGeo::Sphere(radius) => {
            let g = ShapeGeometry::Sphere { radius };
            collide_gjk_epa(&g, xf_p, h_geo, xf_h, spec)
        }
        PrimGeo::Capsule(half_height, radius) => {
            let g = ShapeGeometry::Capsule { half_height, radius };
            collide_gjk_epa(&g, xf_p, h_geo, xf_h, spec)
        }
        PrimGeo::Cylinder(half_height, radius) => {
            let g = ShapeGeometry::Cylinder { half_height, radius };
            collide_gjk_epa(&g, xf_p, h_geo, xf_h, spec)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_narrow_range(
    buf: &SharedNarrowBuf,
    contacts: &Vec<ContactSlot>,
    meshes: &Vec<TriangleMesh>,
    hulls: &Vec<ConvexHull>,
    hull_geos: &Vec<ShapeGeometry>,
    lo: usize, hi: usize, spec: f32,
) -> (Vec<(u32, Manifold)>, Vec<u32>, Vec<(u32, i8, f32)>) {
    let mut hits: Vec<(u32, Manifold)> = Vec::with_capacity((hi - lo) / 2 + 1);
    let mut fallback: Vec<u32> = Vec::new();
    let mut axis_upd: Vec<(u32, i8, f32)> = Vec::new();
    for ai in lo..hi {
        let ap = buf.active[ai];
        let sa = ap.sa as usize;
        let sb = ap.sb as usize;
        if !buf.aabbs[sa].overlaps(buf.aabbs[sb]) { continue; }
        let ci = ap.cidx as usize;
        let slot = &contacts[ci];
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
        if ma.hull_idx >= 0 && mb.hull_idx >= 0 {
            let ha = &hulls[ma.hull_idx as usize];
            let hb = &hulls[mb.hull_idx as usize];
            let old_ax = slot.cached_axis;
            let old_sep = slot.cached_sep;
            let (m, new_ax, new_sep) = collide_hull_hull_cached_sep(ha, xf_a, hb, xf_b, spec, old_ax, old_sep);
            if new_ax != old_ax || (new_sep - old_sep).abs() > 1.0e-5 {
                axis_upd.push((ci as u32, new_ax, new_sep));
            }
            if m.count > 0 { hits.push((ci as u32, m)); }
            continue;
        }
        if ma.hull_idx >= 0 {
            if let Some(PrimGeo::Box(hb_half)) = mb.prim {
                let m = collide_box_hull(xf_b, hb_half, &hulls[ma.hull_idx as usize], xf_a, spec).flip();
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        if mb.hull_idx >= 0 {
            if let Some(PrimGeo::Box(ha_half)) = ma.prim {
                let m = collide_box_hull(xf_a, ha_half, &hulls[mb.hull_idx as usize], xf_b, spec);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        if ma.mesh_idx >= 0 {
            if let Some(gb) = mb.prim {
                let g = prim_to_geo(gb);
                let m = collide_trimesh_convex(&meshes[ma.mesh_idx as usize], xf_a, &g, xf_b, buf.body_spec[bb]);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            } else if mb.hull_idx >= 0 {
                let m = collide_trimesh_convex(&meshes[ma.mesh_idx as usize], xf_a, &hull_geos[mb.hull_idx as usize], xf_b, buf.body_spec[bb]);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        } else if mb.mesh_idx >= 0 {
            if let Some(ga) = ma.prim {
                let g = prim_to_geo(ga);
                let m = collide_trimesh_convex(&meshes[mb.mesh_idx as usize], xf_b, &g, xf_a, buf.body_spec[ba]);
                if m.count > 0 { hits.push((ci as u32, m.flip())); }
                continue;
            } else if ma.hull_idx >= 0 {
                let m = collide_trimesh_convex(&meshes[mb.mesh_idx as usize], xf_b, &hull_geos[ma.hull_idx as usize], xf_a, buf.body_spec[ba]);
                if m.count > 0 { hits.push((ci as u32, m.flip())); }
                continue;
            }
        }
        // Prim vs Hull for sphere/capsule/cylinder (zero clone, 100% parallel!)
        if ma.hull_idx >= 0 {
            if let Some(gb) = mb.prim {
                let hi_u = ma.hull_idx as usize;
                let m = collide_prim_vs_hull_geo(gb, xf_b, &hulls[hi_u], &hull_geos[hi_u], xf_a, spec).flip();
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        } else if mb.hull_idx >= 0 {
            if let Some(ga) = ma.prim {
                let hi_u = mb.hull_idx as usize;
                let m = collide_prim_vs_hull_geo(ga, xf_a, &hulls[hi_u], &hull_geos[hi_u], xf_b, spec);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        fallback.push(ci as u32);
    }
    (hits, fallback, axis_upd)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_aabb_range(
    kins: &Vec<BodyKin>,
    prims: &Vec<FastAabbPrim>,
    fats: &Vec<Aabb>,
    sbriefs: &Vec<ShapeMetaBrief>,
    dt: f32,
    expand: f32,
    base_fat_margin: f32,
    lo: usize,
    hi: usize,
) -> (Vec<(u32, Aabb)>, Vec<(u32, Aabb, BroadProxy)>, Vec<u32>) {
    let mut tights: Vec<(u32, Aabb)> = Vec::with_capacity(hi - lo);
    let mut moved: Vec<(u32, Aabb, BroadProxy)> = Vec::new();
    let mut fb: Vec<u32> = Vec::new();
    for si in lo..hi {
        let fap = prims[si];
        if !fap.active_dyn { continue; }
        let bi = fap.body_idx as usize;
        let b = kins[bi];
        if !b.alive { continue; }
        let fat = fats[si];
        let has_fat = fat.min.x <= fat.max.x;
        if !b.awake && !b.is_kin && has_fat { continue; }
        if !(fap.is_identity_local && fap.kind < 3) {
            fb.push(si as u32);
            continue;
        }
        let mut tight = if fap.kind == 1 {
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
        tights.push((si as u32, tight));
        let inside_fat = has_fat
            && tight.min.x >= fat.min.x && tight.max.x <= fat.max.x
            && tight.min.y >= fat.min.y && tight.max.y <= fat.max.y
            && tight.min.z >= fat.min.z && tight.max.z <= fat.max.z;
        if !inside_fat {
            let fm = base_fat_margin;
            let mut nf = Aabb::new(
                Vec3::new(tight.min.x - fm, tight.min.y - fm, tight.min.z - fm),
                Vec3::new(tight.max.x + fm, tight.max.y + fm, tight.max.z + fm),
            );
            let px = dx * 2.0; let py = dy * 2.0; let pz = dz * 2.0;
            if px < 0.0 { nf.min.x += px; } else { nf.max.x += px; }
            if py < 0.0 { nf.min.y += py; } else { nf.max.y += py; }
            if pz < 0.0 { nf.min.z += pz; } else { nf.max.z += pz; }
            let sb = sbriefs[si];
            moved.push((si as u32, nf, BroadProxy {
                shape_idx: si as u32, body_idx: fap.body_idx,
                min_x: nf.min.x, max_x: nf.max.x, min_y: nf.min.y, max_y: nf.max.y, min_z: nf.min.z, max_z: nf.max.z,
                filter: sb.filter, is_awake: b.awake || b.is_kin, is_sensor: sb.is_sensor,
            }));
        }
    }
    (tights, moved, fb)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_val_range(
    live: &Vec<u32>,
    meta: &Vec<ContactPairMeta>,
    fat: &Vec<Aabb>,
    tight: &Vec<Aabb>,
    stamp: &Vec<u64>,
    awake: &Vec<u8>,
    cur_step: u64,
    lo: usize,
    hi: usize,
) -> (Vec<usize>, Vec<ActivePair>) {
    let mut dead: Vec<usize> = Vec::new();
    let mut act: Vec<ActivePair> = Vec::with_capacity((hi - lo) / 2 + 16);
    for li in lo..hi {
        let ci_u32 = live[li];
        let pm = meta[ci_u32 as usize];
        let sa = pm.shape_a as usize;
        let sb = pm.shape_b as usize;
        if stamp[sa] == cur_step || stamp[sb] == cur_step {
            if !fat[sa].overlaps(fat[sb]) {
                dead.push(li);
                continue;
            }
        }
        if (awake[pm.body_a as usize] | awake[pm.body_b as usize]) != 0 {
            if tight[sa].overlaps(tight[sb]) {
                act.push(ActivePair { cidx: ci_u32, sa: pm.shape_a, sb: pm.shape_b });
            }
        }
    }
    (dead, act)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_narrow_range_into(
    buf: &SharedNarrowBuf,
    contacts: &Vec<ContactSlot>,
    meshes: &Vec<TriangleMesh>,
    hulls: &Vec<ConvexHull>,
    hull_geos: &Vec<ShapeGeometry>,
    lo: usize, hi: usize, spec: f32,
    hits: &mut Vec<(u32, Manifold)>,
    fallback: &mut Vec<u32>,
    axis_upd: &mut Vec<(u32, i8, f32)>,
) {
    for ai in lo..hi {
        let ap = buf.active[ai];
        let sa = ap.sa as usize;
        let sb = ap.sb as usize;
        let ci = ap.cidx as usize;
        let slot = &contacts[ci];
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
        if ma.hull_idx >= 0 && mb.hull_idx >= 0 {
            let ha = &hulls[ma.hull_idx as usize];
            let hb = &hulls[mb.hull_idx as usize];
            let old_ax = slot.cached_axis;
            let old_sep = slot.cached_sep;
            let (m, new_ax, new_sep) = collide_hull_hull_cached_sep(ha, xf_a, hb, xf_b, spec, old_ax, old_sep);
            if new_ax != old_ax || (new_sep - old_sep).abs() > 1.0e-5 {
                axis_upd.push((ci as u32, new_ax, new_sep));
            }
            if m.count > 0 { hits.push((ci as u32, m)); }
            continue;
        }
        if ma.hull_idx >= 0 {
            if let Some(PrimGeo::Box(hb_half)) = mb.prim {
                let m = collide_box_hull(xf_b, hb_half, &hulls[ma.hull_idx as usize], xf_a, spec).flip();
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        if mb.hull_idx >= 0 {
            if let Some(PrimGeo::Box(ha_half)) = ma.prim {
                let m = collide_box_hull(xf_a, ha_half, &hulls[mb.hull_idx as usize], xf_b, spec);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        if ma.mesh_idx >= 0 {
            if let Some(gb) = mb.prim {
                let g = prim_to_geo(gb);
                let m = collide_trimesh_convex(&meshes[ma.mesh_idx as usize], xf_a, &g, xf_b, buf.body_spec[bb]);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            } else if mb.hull_idx >= 0 {
                let m = collide_trimesh_convex(&meshes[ma.mesh_idx as usize], xf_a, &hull_geos[mb.hull_idx as usize], xf_b, buf.body_spec[bb]);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        } else if mb.mesh_idx >= 0 {
            if let Some(ga) = ma.prim {
                let g = prim_to_geo(ga);
                let m = collide_trimesh_convex(&meshes[mb.mesh_idx as usize], xf_b, &g, xf_a, buf.body_spec[ba]);
                if m.count > 0 { hits.push((ci as u32, m.flip())); }
                continue;
            } else if ma.hull_idx >= 0 {
                let m = collide_trimesh_convex(&meshes[mb.mesh_idx as usize], xf_b, &hull_geos[ma.hull_idx as usize], xf_a, buf.body_spec[ba]);
                if m.count > 0 { hits.push((ci as u32, m.flip())); }
                continue;
            }
        }
        if ma.hull_idx >= 0 {
            if let Some(gb) = mb.prim {
                let hi_u = ma.hull_idx as usize;
                let m = collide_prim_vs_hull_geo(gb, xf_b, &hulls[hi_u], &hull_geos[hi_u], xf_a, spec).flip();
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        } else if mb.hull_idx >= 0 {
            if let Some(ga) = ma.prim {
                let hi_u = mb.hull_idx as usize;
                let m = collide_prim_vs_hull_geo(ga, xf_a, &hulls[hi_u], &hull_geos[hi_u], xf_b, spec);
                if m.count > 0 { hits.push((ci as u32, m)); }
                continue;
            }
        }
        fallback.push(ci as u32);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_narrow_steal_flat(
    buf: &SharedNarrowBuf,
    contacts: &Vec<ContactSlot>,
    meshes: &Vec<TriangleMesh>,
    hulls: &Vec<ConvexHull>,
    hull_geos: &Vec<ShapeGeometry>,
    next_chunk: &std::sync::atomic::AtomicUsize,
    num_chunks: usize,
    chunk_sz: usize,
    spec: f32,
) -> (Vec<(u32, Manifold)>, Vec<u32>, Vec<(u32, i8, f32)>, Vec<(usize, usize, usize, usize, usize, usize, usize)>) {
    let ac_n = buf.active.len();
    let est = (ac_n / 8).max(64);
    let mut hits: Vec<(u32, Manifold)> = Vec::with_capacity(est);
    let mut fb: Vec<u32> = Vec::new();
    let mut ax: Vec<(u32, i8, f32)> = Vec::new();
    let mut ranges: Vec<(usize, usize, usize, usize, usize, usize, usize)> = Vec::with_capacity(16);
    loop {
        let cid = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if cid >= num_chunks { break; }
        let lo = cid * chunk_sz;
        let hi = (lo + chunk_sz).min(ac_n);
        let h0 = hits.len();
        let f0 = fb.len();
        let a0 = ax.len();
        run_narrow_range_into(buf, contacts, meshes, hulls, hull_geos, lo, hi, spec, &mut hits, &mut fb, &mut ax);
        let h1 = hits.len();
        let f1 = fb.len();
        let a1 = ax.len();
        if h1 > h0 || f1 > f0 || a1 > a0 {
            ranges.push((cid, h0, h1, f0, f1, a0, a1));
        }
    }
    (hits, fb, ax, ranges)
}

#[cfg(not(target_arch = "wasm32"))]
struct WorkerSlot {
    cmd_epoch: std::sync::atomic::AtomicUsize,
    done_epoch: std::sync::atomic::AtomicUsize,
    parked: std::sync::atomic::AtomicBool,
    hot_spin: std::sync::atomic::AtomicBool,
    in_msg: std::sync::Mutex<Option<WorkerMsg>>,
    out_msg: std::sync::Mutex<Option<WorkerReply>>,
    park_mu: std::sync::Mutex<usize>,
    park_cv: std::sync::Condvar,
    slab_phase_done: std::sync::atomic::AtomicUsize,
    slab_phase_go: std::sync::atomic::AtomicUsize,
    seam_from_worker: std::sync::Mutex<Vec<BodyState>>,
    seam_to_worker: std::sync::Mutex<Vec<BodyState>>,
}

#[cfg(not(target_arch = "wasm32"))]
struct PersistentPool {
    slots: Vec<std::sync::Arc<WorkerSlot>>,
    epochs: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl PersistentPool {
    fn new(worker_threads: usize) -> PersistentPool {
        let mut slots = Vec::with_capacity(worker_threads);
        let mut epochs = Vec::with_capacity(worker_threads);
        for _ in 0..worker_threads {
            let slot = std::sync::Arc::new(WorkerSlot {
                cmd_epoch: std::sync::atomic::AtomicUsize::new(0),
                done_epoch: std::sync::atomic::AtomicUsize::new(0),
                parked: std::sync::atomic::AtomicBool::new(false),
                hot_spin: std::sync::atomic::AtomicBool::new(false),
                in_msg: std::sync::Mutex::new(None),
                out_msg: std::sync::Mutex::new(None),
                park_mu: std::sync::Mutex::new(0),
                park_cv: std::sync::Condvar::new(),
                slab_phase_done: std::sync::atomic::AtomicUsize::new(0),
                slab_phase_go: std::sync::atomic::AtomicUsize::new(0),
                seam_from_worker: std::sync::Mutex::new(Vec::new()),
                seam_to_worker: std::sync::Mutex::new(Vec::new()),
            });
            let wslot = std::sync::Arc::clone(&slot);
            std::thread::spawn(move || {
                let mut active_slabs: Vec<PreparedSlab> = Vec::new();
                let mut active_seam_locals: Vec<Vec<u32>> = Vec::new();
                let mut active_count: usize = 0;
                let mut next_e: usize = 1;
                loop {
                    // Low-bus-traffic spin-park (~25us spin with register backoff, then clean Condvar park)
                    let spin_lim: usize = if wslot.hot_spin.load(std::sync::atomic::Ordering::Acquire) { 800 } else { 150 };
                    let mut spins: usize = 0;
                    while wslot.cmd_epoch.load(std::sync::atomic::Ordering::Acquire) < next_e {
                        std::hint::spin_loop(); std::hint::spin_loop();
                        spins += 1;
                        if spins >= spin_lim {
                            let mut g = wslot.park_mu.lock().unwrap();
                            wslot.parked.store(true, std::sync::atomic::Ordering::SeqCst);
                            while wslot.cmd_epoch.load(std::sync::atomic::Ordering::SeqCst) < next_e {
                                g = wslot.park_cv.wait(g).unwrap();
                            }
                            wslot.parked.store(false, std::sync::atomic::Ordering::SeqCst);
                            break;
                        }
                    }
                    let msg = {
                        let mut g = wslot.in_msg.lock().unwrap();
                        g.take()
                    };
                    let Some(m) = msg else { break; };
                    let reply_opt: Option<WorkerReply> = match m {
                        WorkerMsg::SolveBatchShared(idx, bodies, crefs, shared_c, srefs, shared_s, joints, dt, cfg, prev_step) => {
                            if active_slabs.is_empty() { active_slabs.push(PreparedSlab::empty()); }
                            let done = solve_batch_reusable(&mut active_slabs[0], bodies, &crefs, &shared_c, &srefs, &shared_s, joints, dt, cfg, prev_step);
                            drop(shared_c);
                            drop(shared_s);
                            Some(WorkerReply::BatchDone(idx, done))
                        }
                        WorkerMsg::SapSweepRange(items, lo, hi) => {
                            let mut out: Vec<BroadPair> = Vec::with_capacity((hi - lo) * 2 + 16);
                            BroadPhase::sweep_sap_range(&items, lo, hi, &mut out);
                            drop(items);
                            Some(WorkerReply::SapSweepDone(out))
                        }
                        WorkerMsg::DynBvhRange(bvh, statics, moved, stamp, existing, cur_s, run_dyn, lo, hi) => {
                            let mut out: Vec<BroadPair> = Vec::with_capacity(64);
                            if run_dyn {
                                BroadPhase::query_dyn_bvh_range_filtered(&bvh, &moved, &stamp, cur_s, &existing, lo, hi, &mut out);
                            }
                            if !statics.is_empty() {
                                BroadPhase::query_static_range_filtered(&statics, &moved, &existing, lo, hi, &mut out);
                            }
                            drop(bvh);
                            drop(statics);
                            drop(moved);
                            drop(stamp);
                            drop(existing);
                            Some(WorkerReply::DynBvhDone(out))
                        }
                        WorkerMsg::DynBvhSteal(bvh, statics, moved, stamp, existing, next_c, cur_s, run_dyn, num_c, csz) => {
                            let nm = moved.len();
                            let mut out: Vec<BroadPair> = Vec::with_capacity(128);
                            loop {
                                let cid = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if cid >= num_c { break; }
                                let lo = cid * csz;
                                let hi = (lo + csz).min(nm);
                                if run_dyn {
                                    BroadPhase::query_dyn_bvh_range_filtered(&bvh, &moved, &stamp, cur_s, &existing, lo, hi, &mut out);
                                }
                                if !statics.is_empty() {
                                    BroadPhase::query_static_range_filtered(&statics, &moved, &existing, lo, hi, &mut out);
                                }
                            }
                            drop(bvh);
                            drop(statics);
                            drop(moved);
                            drop(stamp);
                            drop(existing);
                            drop(next_c);
                            Some(WorkerReply::DynBvhDone(out))
                        }
                        WorkerMsg::NarrowRange(buf, contacts, meshes, hulls, hgeos, lo, hi, spec) => {
                            let (hits, fb, axu) = run_narrow_range(&buf, &contacts, &meshes, &hulls, &hgeos, lo, hi, spec);
                            drop(buf);
                            drop(contacts);
                            drop(meshes);
                            drop(hulls);
                            drop(hgeos);
                            Some(WorkerReply::NarrowRangeDone(hits, fb, axu))
                        }
                        WorkerMsg::ValRange(live, meta, fat, tight, stamp, awake, cur_s, lo, hi) => {
                            let (dead, act) = run_val_range(&live, &meta, &fat, &tight, &stamp, &awake, cur_s, lo, hi);
                            drop(live); drop(meta); drop(fat); drop(tight); drop(stamp); drop(awake);
                            Some(WorkerReply::ValRangeDone(dead, act))
                        }
                        WorkerMsg::NarrowSteal(buf, contacts, meshes, hulls, hgeos, next_c, num_c, csz, spec) => {
                            let (h, fb, ax, rng) = run_narrow_steal_flat(&buf, &contacts, &meshes, &hulls, &hgeos, &next_c, num_c, csz, spec);
                            drop(buf);
                            drop(contacts);
                            drop(meshes);
                            drop(hulls);
                            drop(hgeos);
                            drop(next_c);
                            Some(WorkerReply::NarrowStealDone(h, fb, ax, rng))
                        }
                        WorkerMsg::AabbRange(kins, prims, fats, sbriefs, dt, expand, base_fm, lo, hi) => {
                            let (tights, moved, fb) = run_aabb_range(&kins, &prims, &fats, &sbriefs, dt, expand, base_fm, lo, hi);
                            drop(kins); drop(prims); drop(fats); drop(sbriefs);
                            Some(WorkerReply::AabbRangeDone(lo, tights, moved, fb))
                        }
                        WorkerMsg::SlabRunFull(items, shared_c, shared_s, dt, cfg, prev_step, substeps) => {
                            let ac = items.len();
                            while active_slabs.len() < ac { active_slabs.push(PreparedSlab::empty()); }
                            active_seam_locals.clear();
                            for (idx, item) in items.into_iter().enumerate() {
                                active_seam_locals.push(item.seam_locals);
                                reuse_slab_shared(&mut active_slabs[idx], item.bodies, &item.crefs, &shared_c, &item.srefs, &shared_s, Vec::new(), dt, cfg, prev_step);
                            }
                            drop(shared_c);
                            drop(shared_s);
                            let h = dt / (substeps as f32);
                            let inv_h = 1.0 / h;
                            for sub in 0..substeps {
                                if sub > 0 {
                                    let g = wslot.seam_to_worker.lock().unwrap();
                                    let mut off: usize = 0;
                                    for idx in 0..ac {
                                        let locs = &active_seam_locals[idx];
                                        for k in 0..locs.len() {
                                            active_slabs[idx].st[locs[k] as usize] = g[off + k];
                                        }
                                        off += locs.len();
                                    }
                                }
                                for idx in 0..ac {
                                    step_slab_push(&mut active_slabs[idx], h, inv_h, cfg);
                                }
                                {
                                    let mut g = wslot.seam_from_worker.lock().unwrap();
                                    g.clear();
                                    for idx in 0..ac {
                                        let locs = &active_seam_locals[idx];
                                        for k in 0..locs.len() {
                                            g.push(active_slabs[idx].st[locs[k] as usize]);
                                        }
                                    }
                                }
                                let p_push = sub * 2 + 1;
                                wslot.slab_phase_done.store(p_push, std::sync::atomic::Ordering::Release);
                                let mut sp: usize = 0;
                                while wslot.slab_phase_go.load(std::sync::atomic::Ordering::Acquire) < p_push {
                                    std::hint::spin_loop(); std::hint::spin_loop();
                                    sp += 1;
                                    if sp >= 1200 { std::thread::yield_now(); sp = 0; }
                                }
                                {
                                    let g = wslot.seam_to_worker.lock().unwrap();
                                    let mut off: usize = 0;
                                    for idx in 0..ac {
                                        let locs = &active_seam_locals[idx];
                                        for k in 0..locs.len() {
                                            active_slabs[idx].st[locs[k] as usize] = g[off + k];
                                        }
                                        off += locs.len();
                                    }
                                }
                                for idx in 0..ac {
                                    step_slab_relax(&mut active_slabs[idx], h, inv_h, cfg);
                                }
                                {
                                    let mut g = wslot.seam_from_worker.lock().unwrap();
                                    g.clear();
                                    for idx in 0..ac {
                                        let locs = &active_seam_locals[idx];
                                        for k in 0..locs.len() {
                                            g.push(active_slabs[idx].st[locs[k] as usize]);
                                        }
                                    }
                                }
                                let p_rel = sub * 2 + 2;
                                wslot.slab_phase_done.store(p_rel, std::sync::atomic::Ordering::Release);
                                let mut sp2: usize = 0;
                                while wslot.slab_phase_go.load(std::sync::atomic::Ordering::Acquire) < p_rel {
                                    std::hint::spin_loop(); std::hint::spin_loop();
                                    sp2 += 1;
                                    if sp2 >= 1200 { std::thread::yield_now(); sp2 = 0; }
                                }
                            }
                            {
                                let g = wslot.seam_to_worker.lock().unwrap();
                                let mut off: usize = 0;
                                for idx in 0..ac {
                                    let locs = &active_seam_locals[idx];
                                    for k in 0..locs.len() {
                                        active_slabs[idx].st[locs[k] as usize] = g[off + k];
                                    }
                                    off += locs.len();
                                }
                            }
                            let mut res: Vec<SlabResult> = Vec::with_capacity(ac);
                            for idx in 0..ac {
                                res.push(finish_slab_to_result(&mut active_slabs[idx], cfg, true));
                            }
                            Some(WorkerReply::SlabFinishGroupDone(res))
                        }
                        WorkerMsg::SlabInitGroup(items, shared_c, shared_s, dt, cfg, prev_step) => {
                            wslot.hot_spin.store(true, std::sync::atomic::Ordering::Release);
                            active_count = items.len();
                            while active_slabs.len() < active_count { active_slabs.push(PreparedSlab::empty()); }
                            active_seam_locals.clear();
                            for item in items {
                                let idx = active_seam_locals.len();
                                active_seam_locals.push(item.seam_locals);
                                reuse_slab_shared(&mut active_slabs[idx], item.bodies, &item.crefs, &shared_c, &item.srefs, &shared_s, Vec::new(), dt, cfg, prev_step);
                            }
                            drop(shared_c);
                            drop(shared_s);
                            Some(WorkerReply::SlabReady)
                        }
                        WorkerMsg::SlabPushGroup(in_sts, h, inv_h, cfg) => {
                            let mut outs: Vec<Vec<BodyState>> = Vec::with_capacity(active_count);
                            for idx in 0..active_count {
                                let in_st = &in_sts[idx];
                                let locs = &active_seam_locals[idx];
                                for k in 0..in_st.len() { active_slabs[idx].st[locs[k] as usize] = in_st[k]; }
                                step_slab_push(&mut active_slabs[idx], h, inv_h, cfg);
                                let mut out: Vec<BodyState> = Vec::with_capacity(locs.len());
                                for k in 0..locs.len() { out.push(active_slabs[idx].st[locs[k] as usize]); }
                                outs.push(out);
                            }
                            Some(WorkerReply::SlabSeamGroupOut(outs))
                        }
                        WorkerMsg::SlabRelaxGroup(in_sts, h, inv_h, cfg) => {
                            let mut outs: Vec<Vec<BodyState>> = Vec::with_capacity(active_count);
                            for idx in 0..active_count {
                                let in_st = &in_sts[idx];
                                let locs = &active_seam_locals[idx];
                                for k in 0..in_st.len() { active_slabs[idx].st[locs[k] as usize] = in_st[k]; }
                                step_slab_relax(&mut active_slabs[idx], h, inv_h, cfg);
                                let mut out: Vec<BodyState> = Vec::with_capacity(locs.len());
                                for k in 0..locs.len() { out.push(active_slabs[idx].st[locs[k] as usize]); }
                                outs.push(out);
                            }
                            Some(WorkerReply::SlabSeamGroupOut(outs))
                        }
                        WorkerMsg::SlabFinishGroup(in_sts, cfg) => {
                            wslot.hot_spin.store(false, std::sync::atomic::Ordering::Release);
                            let mut res: Vec<SlabResult> = Vec::with_capacity(active_count);
                            for idx in 0..active_count {
                                let in_st = &in_sts[idx];
                                let locs = &active_seam_locals[idx];
                                for k in 0..in_st.len() { active_slabs[idx].st[locs[k] as usize] = in_st[k]; }
                                res.push(finish_slab_to_result(&mut active_slabs[idx], cfg, true));
                            }
                            Some(WorkerReply::SlabFinishGroupDone(res))
                        }
                        WorkerMsg::Shutdown => None,
                    };
                    let Some(reply) = reply_opt else { break; };
                    {
                        let mut g = wslot.out_msg.lock().unwrap();
                        *g = Some(reply);
                    }
                    wslot.done_epoch.store(next_e, std::sync::atomic::Ordering::Release);
                    next_e += 1;
                }
            });
            slots.push(slot);
            epochs.push(0);
        }
        PersistentPool { slots, epochs }
    }

    fn len(&self) -> usize { self.slots.len() }

    fn send(&mut self, wi: usize, msg: WorkerMsg) {
        let e = self.epochs[wi] + 1;
        self.epochs[wi] = e;
        let slot = &self.slots[wi];
        {
            let mut g = slot.in_msg.lock().unwrap();
            *g = Some(msg);
        }
        slot.cmd_epoch.store(e, std::sync::atomic::Ordering::SeqCst);
        if slot.parked.load(std::sync::atomic::Ordering::SeqCst) {
            let _g = slot.park_mu.lock().unwrap();
            slot.park_cv.notify_one();
        }
    }

    fn recv(&self, wi: usize) -> WorkerReply {
        let e = self.epochs[wi];
        let slot = &self.slots[wi];
        let mut spins: usize = 0;
        while slot.done_epoch.load(std::sync::atomic::Ordering::Acquire) < e {
            std::hint::spin_loop(); std::hint::spin_loop();
            spins += 1;
            if spins >= 1500 {
                std::thread::yield_now();
                spins = 0;
            }
        }
        let mut g = slot.out_msg.lock().unwrap();
        g.take().unwrap()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for PersistentPool {
    fn drop(&mut self) {
        for i in 0..self.slots.len() {
            self.send(i, WorkerMsg::Shutdown);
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
    live_contacts: Vec<u32>,
    contact_live_pos: Vec<u32>,
    body_awake_u8: Vec<u8>,
    body_deg_buf: Vec<u32>,
    contact_free: Vec<u32>,
    pair_set: std::sync::Arc<FastPairSet>,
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
    body_island_buf: Vec<i32>,
    body_dyn_u8: Vec<u8>,
    joint_isl_valid: bool,
    joint_isl_count: usize,
    joint_isl_largest: usize,
    joint_isl_general: usize,
    body_slab_buf: Vec<u8>,
    body_seam_buf: Vec<i32>,
    local_slabs: Vec<PreparedSlab>,
    seam_slab: PreparedSlab,
    can_any_collide_cached: bool,
    new_pairs_buf: Vec<BroadPair>,
    hist_buf: Vec<usize>,
    bin_to_slab_buf: Vec<u8>,
    hull_bank: std::sync::Arc<Vec<ConvexHull>>,
    hull_geos: std::sync::Arc<Vec<ShapeGeometry>>,
    hull_sigs: Vec<u64>,
    mesh_bank: std::sync::Arc<Vec<TriangleMesh>>,
    jslab_cache_valid: bool,
    jslab_body_widx: Vec<Vec<u32>>,
    jslab_seam_widx: Vec<u32>,
    jslab_sph: Vec<Vec<SlabJointRef>>,
    jslab_seam_sph: Vec<SlabJointRef>,
    jslab_seam_locals: Vec<Vec<u32>>,
    jslab_seam_globals: Vec<Vec<u32>>,

    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<PersistentPool>,
    #[cfg(not(target_arch = "wasm32"))]
    pool_workers: usize,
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
            live_contacts: Vec::new(),
            contact_live_pos: Vec::new(),
            body_awake_u8: Vec::new(),
            body_deg_buf: Vec::new(),
            contact_free: Vec::new(),
            pair_set: std::sync::Arc::new(FastPairSet::new(1024)),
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
            body_island_buf: Vec::new(),
            body_dyn_u8: Vec::new(),
            joint_isl_valid: false,
            joint_isl_count: 0,
            joint_isl_largest: 0,
            joint_isl_general: 0,
            body_slab_buf: Vec::new(),
            body_seam_buf: Vec::new(),
            local_slabs: { let mut v = Vec::with_capacity(12); for _ in 0..12 { v.push(PreparedSlab::empty()); } v },
            seam_slab: PreparedSlab::empty(),
            can_any_collide_cached: true,
            new_pairs_buf: Vec::new(),
            hist_buf: vec![0; 256],
            bin_to_slab_buf: vec![0; 256],
            hull_bank: std::sync::Arc::new(Vec::new()),
            hull_geos: std::sync::Arc::new(Vec::new()),
            hull_sigs: Vec::new(),
            mesh_bank: std::sync::Arc::new(Vec::new()),
            jslab_cache_valid: false,
            jslab_body_widx: Vec::new(),
            jslab_seam_widx: Vec::new(),
            jslab_sph: Vec::new(),
            jslab_seam_sph: Vec::new(),
            jslab_seam_locals: Vec::new(),
            jslab_seam_globals: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            pool: None,
            #[cfg(not(target_arch = "wasm32"))]
            pool_workers: 0,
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
            ShapeGeometry::Capsule { half_height, radius } => FastAabbPrim { body_idx: b_idx as u32, kind: 0, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: *radius, hy: *half_height + *radius, hz: *radius, cx: 0.0, cy: 0.0, cz: 0.0 },
            ShapeGeometry::Cylinder { half_height, radius } => FastAabbPrim { body_idx: b_idx as u32, kind: 0, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: *radius, hy: *half_height, hz: *radius, cx: 0.0, cy: 0.0, cz: 0.0 },
            ShapeGeometry::ConvexHull(hull) => {
                let lc = hull.local_aabb.center();
                let lh = hull.local_aabb.max.sub(hull.local_aabb.min).mul(0.5);
                FastAabbPrim { body_idx: b_idx as u32, kind: 2, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: lh.x, hy: lh.y, hz: lh.z, cx: lc.x, cy: lc.y, cz: lc.z }
            }
            _ => FastAabbPrim { body_idx: b_idx as u32, kind: 3, active_dyn: is_dyn_s, is_identity_local: is_id0, hx: 0.0, hy: 0.0, hz: 0.0, cx: 0.0, cy: 0.0, cz: 0.0 },
        };
        self.shape_aabb_prim[s_idx] = fap;

        let mut hull_idx: i32 = -1;
        let mut mesh_idx: i32 = -1;
        match &self.shapes[s_idx].geometry {
            ShapeGeometry::ConvexHull(href) => {
                let v0 = if href.vertices.is_empty() { Vec3::ZERO } else { href.vertices[0] };
                let v1 = if href.vertices.len() > 1 { href.vertices[1] } else { Vec3::ZERO };
                let sig = ((href.vertices.len() as u64) << 40)
                    ^ ((href.faces.len() as u64) << 24)
                    ^ (v0.x.to_bits() as u64)
                    ^ ((v0.y.to_bits() as u64) << 3)
                    ^ ((v1.z.to_bits() as u64) << 7)
                    ^ (href.bounding_radius.to_bits() as u64);
                let mut found: i32 = -1;
                for k in 0..self.hull_sigs.len() {
                    if self.hull_sigs[k] == sig
                        && self.hull_bank[k].vertices.len() == href.vertices.len()
                        && self.hull_bank[k].faces.len() == href.faces.len()
                        && self.hull_bank[k].face_v_idx.len() == href.face_v_idx.len()
                    {
                        let cand = &self.hull_bank[k];
                        let mut eq = true;
                        for vi in 0..href.vertices.len() {
                            let a = cand.vertices[vi];
                            let b = href.vertices[vi];
                            if a.x.to_bits() != b.x.to_bits() || a.y.to_bits() != b.y.to_bits() || a.z.to_bits() != b.z.to_bits() {
                                eq = false;
                                break;
                            }
                        }
                        if eq {
                            for fi in 0..href.face_v_idx.len() {
                                if cand.face_v_idx[fi] != href.face_v_idx[fi] {
                                    eq = false;
                                    break;
                                }
                            }
                        }
                        if eq {
                            found = k as i32;
                            break;
                        }
                    }
                }
                if found >= 0 {
                    hull_idx = found;
                } else {
                    let hb = std::sync::Arc::make_mut(&mut self.hull_bank);
                    let hg = std::sync::Arc::make_mut(&mut self.hull_geos);
                    hull_idx = hb.len() as i32;
                    hb.push(href.clone());
                    hg.push(ShapeGeometry::ConvexHull(href.clone()));
                    self.hull_sigs.push(sig);
                }
            }
            ShapeGeometry::TriangleMesh(mref) => {
                let mb = std::sync::Arc::make_mut(&mut self.mesh_bank);
                mesh_idx = mb.len() as i32;
                mb.push(mref.clone());
            }
            _ => {}
        }

        let sn = std::sync::Arc::make_mut(&mut self.shared_narrow);
        let prim = shape_to_prim(&self.shapes[s_idx].geometry);
        let lxf = self.shapes[s_idx].local_transform;
        let is_id = lxf.pos.length_sq() < 1.0e-12 && (lxf.rot.x * lxf.rot.x + lxf.rot.y * lxf.rot.y + lxf.rot.z * lxf.rot.z) < 1.0e-12;
        while sn.metas.len() <= s_idx {
            sn.metas.push(FastShapeMeta { prim: None, hull_idx: -1, mesh_idx: -1, local_xf: Transform::IDENTITY, is_identity_local: true });
        }
        sn.metas[s_idx] = FastShapeMeta { prim, hull_idx, mesh_idx, local_xf: lxf, is_identity_local: is_id };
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
                self.joint_isl_valid = false;
                self.jslab_cache_valid = false;
            }
        }
        self.joint_isl_valid = false;
        self.jslab_cache_valid = false;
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
        let unit_volume = def.geometry.compute_mass(1.0).mass;

        let s_idx = if let Some(free_i) = self.shape_free.pop() {
            let gen = self.shapes[free_i].id.generation.wrapping_add(1).max(1);
            let id = ShapeId { index: free_i as u32, generation: gen };
            self.shapes[free_i] = ShapeRecord {
                id, alive: true, enabled: true, body_idx: b_idx,
                geometry: def.geometry, local_transform: def.local_transform,
                material: def.material, filter: def.filter,
                is_sensor: def.is_sensor, user_tag: def.user_tag, world_aabb: aabb, fat_aabb: Aabb::EMPTY,
                unit_volume,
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
                unit_volume,
            });
            idx
        };

        self.sync_shape_soa(s_idx, aabb);
        self.topology_dirty = true;
        self.bodies[b_idx].shapes.push(s_idx);
        self.recompute_body_mass(b_idx);
        if self.bodies[b_idx].body_type == BodyType::Static {
            self.broadphase.static_bvh.dirty = true;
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
        self.joint_isl_valid = false;
        self.jslab_cache_valid = false;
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
            self.joint_isl_valid = false;
            self.jslab_cache_valid = false;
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
        let an_x = n.x.abs(); let an_y = n.y.abs(); let an_z = n.z.abs();
        let plane_d = n.y * surface_y;
        let ns = self.shapes.len();
        for s_idx in 0..ns {
            let fap = self.shape_aabb_prim[s_idx];
            if !fap.active_dyn { continue; }
            let bi = fap.body_idx as usize;
            let b = &self.bodies[bi];
            if !b.alive || !b.awake || b.body_type != BodyType::Dynamic { continue; }
            let sh = &self.shapes[s_idx];
            if !sh.alive || sh.is_sensor { continue; }
            let (center, half, sxf_pos) = if fap.is_identity_local && fap.kind < 3 {
                if fap.kind == 1 {
                    (b.pos, Vec3::splat(fap.hx), b.pos)
                } else {
                    let m = b.rot.to_mat3();
                    let wc = if fap.kind == 2 { b.pos.add(m.mul_vec(Vec3::new(fap.cx, fap.cy, fap.cz))) } else { b.pos };
                    let ex = m.c0.x.abs() * fap.hx + m.c1.x.abs() * fap.hy + m.c2.x.abs() * fap.hz;
                    let ey = m.c0.y.abs() * fap.hx + m.c1.y.abs() * fap.hy + m.c2.y.abs() * fap.hz;
                    let ez = m.c0.z.abs() * fap.hx + m.c1.z.abs() * fap.hy + m.c2.z.abs() * fap.hz;
                    (wc, Vec3::new(ex, ey, ez), b.pos)
                }
            } else {
                let sxf = Transform::new(b.pos, b.rot).mul(sh.local_transform);
                let aabb = sh.geometry.compute_aabb(sxf);
                (aabb.min.add(aabb.max).mul(0.5), aabb.max.sub(aabb.min).mul(0.5), sxf.pos)
            };
            let r_n = half.x * an_x + half.y * an_y + half.z * an_z;
            let dist = center.x * n.x + center.y * n.y + center.z * n.z - plane_d;
            if dist >= r_n { continue; }
            let h = (2.0 * r_n).max(1.0e-4);
            let sub_frac = ((r_n - dist) / h).clamp(0.0, 1.0);
            let displaced_mass = fluid_density * sh.unit_volume * sub_frac;
            let v = b.vel;
            let k_drag = -linear_drag * displaced_mass;
            let k_buoy = displaced_mass * g;
            let net_f = Vec3::new(n.x * k_buoy + v.x * k_drag, n.y * k_buoy + v.y * k_drag, n.z * k_buoy + v.z * k_drag);
            let r = sxf_pos.sub(b.pos);
            let ang_drag = b.ang_vel.mul(-angular_drag * displaced_mass * 0.25);
            let net_t = r.cross(net_f).add(ang_drag);
            self.bodies[bi].force = self.bodies[bi].force.add(net_f);
            self.bodies[bi].torque = self.bodies[bi].torque.add(net_t);
        }
    }

    pub fn apply_buoyancy_plane(&mut self, surface_y: f32, fluid_density: f32, linear_drag: f32, angular_drag: f32) {
        let g = -self.config.gravity.y;
        let ns = self.shapes.len();
        for s_idx in 0..ns {
            let fap = self.shape_aabb_prim[s_idx];
            if !fap.active_dyn { continue; }
            let bi = fap.body_idx as usize;
            let b = &self.bodies[bi];
            if !b.alive || !b.awake || b.body_type != BodyType::Dynamic { continue; }
            let sh = &self.shapes[s_idx];
            if !sh.alive || sh.is_sensor { continue; }
            let (min_y, max_y, sxf_pos) = if fap.is_identity_local && fap.kind < 3 {
                if fap.kind == 1 {
                    (b.pos.y - fap.hx, b.pos.y + fap.hx, b.pos)
                } else {
                    let m = b.rot.to_mat3();
                    let cy = if fap.kind == 2 { b.pos.y + m.c0.y * fap.cx + m.c1.y * fap.cy + m.c2.y * fap.cz } else { b.pos.y };
                    let ey = m.c0.y.abs() * fap.hx + m.c1.y.abs() * fap.hy + m.c2.y.abs() * fap.hz;
                    (cy - ey, cy + ey, b.pos)
                }
            } else {
                let sxf = Transform::new(b.pos, b.rot).mul(sh.local_transform);
                let aabb = sh.geometry.compute_aabb(sxf);
                (aabb.min.y, aabb.max.y, sxf.pos)
            };
            if min_y >= surface_y { continue; }
            let h = (max_y - min_y).max(1.0e-4);
            let sub_frac = ((surface_y - min_y) / h).clamp(0.0, 1.0);
            let displaced_mass = fluid_density * sh.unit_volume * sub_frac;
            let buoy = Vec3::new(0.0, displaced_mass * g, 0.0);
            let drag = b.vel.mul(-linear_drag * displaced_mass * sub_frac);
            let f = buoy.add(drag);
            let cob = Vec3::new(sxf_pos.x, min_y + 0.5 * (surface_y.min(max_y) - min_y), sxf_pos.z);
            let tq = cob.sub(b.pos).cross(f).sub(b.ang_vel.mul(angular_drag * displaced_mass * sub_frac));
            self.bodies[bi].force = self.bodies[bi].force.add(f);
            self.bodies[bi].torque = self.bodies[bi].torque.add(tq);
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
            let wn = res.warms.len();
            let mut k: usize = 0;
            while k < wn {
                let u = res.warms[k];
                let pc = &mut c_vec[u.persist_idx as usize];
                pc.warm_count = u.point_count;
                pc.warm_n0 = u.n0; pc.warm_n1 = u.n1; pc.warm_n2 = u.n2; pc.warm_n3 = u.n3;
                pc.warm_fid0 = u.fid0; pc.warm_fid1 = u.fid1; pc.warm_fid2 = u.fid2; pc.warm_fid3 = u.fid3;
                pc.warm_t1 = u.t1;
                pc.warm_t2 = u.t2;
                pc.warm_tw = u.tw;
                pc.warm_step = cur_step;
                k += 1;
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
        if !res.sphericals.is_empty() {
            let s_vec = std::sync::Arc::make_mut(&mut self.sph_slots);
            let slen = s_vec.len();
            let jlen = self.joints.len();
            for k in 0..res.sphericals.len() {
                let pj = res.sphericals[k];
                let j_idx = pj.joint_idx as usize;
                if j_idx < slen {
                    s_vec[j_idx].impulse = pj.impulse;
                }
                if j_idx < jlen && self.joints[j_idx].alive {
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
                        self.joint_isl_valid = false;
                        self.jslab_cache_valid = false;
                    }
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
                pc.warm_n0 = c.p0.normal_impulse; pc.warm_n1 = c.p1.normal_impulse;
                pc.warm_n2 = c.p2.normal_impulse; pc.warm_n3 = c.p3.normal_impulse;
                pc.warm_fid0 = c.p0.feature_id; pc.warm_fid1 = c.p1.feature_id;
                pc.warm_fid2 = c.p2.feature_id; pc.warm_fid3 = c.p3.feature_id;
                pc.warm_t1 = c.t1_impulse;
                pc.warm_t2 = c.t2_impulse;
                pc.warm_tw = c.twist_impulse;
            }
            if record_all || c.max_approach >= hit_thresh {
                let sa = c.shape_a as usize;
                let sb_i = c.shape_b as usize;
                let ba_w = self.shapes[sa].body_idx;
                let bb_w = self.shapes[sb_i].body_idx;
                let sep0 = if c.point_count > 0 { c.p0.separation } else { 0.0 };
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
                    self.joint_isl_valid = false;
                    self.jslab_cache_valid = false;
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
                    self.joint_isl_valid = false;
                    self.jslab_cache_valid = false;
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
        let mut par_val_filled_sn = false;
        if self.topology_dirty {
            self.joint_isl_valid = false;
            self.jslab_cache_valid = false;
        }
        if !self.can_any_collide_cached {
            self.active_contacts.clear();
            self.topology_dirty = false;
        } else {

        self.moved_buf.clear();
        let expand = spec + 0.005;
        let base_fat_margin: f32 = 0.05 + spec;
        let mut ran_par_aabb = false;
        #[cfg(not(target_arch = "wasm32"))]
        if false && desired_workers > 1 && ns >= 2048 {
            if let Some(ref mut pool) = self.pool {
                let w_used = pool.len().min(desired_workers - 1);
                let total_t = w_used + 1;
                let chunk = (ns + total_t - 1) / total_t;
                let mut kins: Vec<BodyKin> = Vec::with_capacity(nb);
                for bi in 0..nb {
                    let b = &self.bodies[bi];
                    kins.push(BodyKin { pos: b.pos, rot: b.rot, vel: b.vel, alive: b.alive, awake: b.awake, is_kin: b.body_type == BodyType::Kinematic });
                }
                let mut sbriefs: Vec<ShapeMetaBrief> = Vec::with_capacity(ns);
                for si in 0..ns {
                    let sh = &self.shapes[si];
                    sbriefs.push(ShapeMetaBrief { filter: sh.filter, is_sensor: sh.is_sensor });
                }
                let kins_arc = std::sync::Arc::new(kins);
                let prims_arc = std::sync::Arc::new(std::mem::take(&mut self.shape_aabb_prim));
                let fats_arc = std::sync::Arc::new(std::mem::take(&mut self.shape_fat_aabb));
                let briefs_arc = std::sync::Arc::new(sbriefs);
                let mut disp: usize = 0;
                for wi in 0..w_used {
                    let lo = (wi + 1) * chunk;
                    if lo >= ns { break; }
                    let hi = (lo + chunk).min(ns);
                    pool.send(wi, WorkerMsg::AabbRange(
                        std::sync::Arc::clone(&kins_arc),
                        std::sync::Arc::clone(&prims_arc),
                        std::sync::Arc::clone(&fats_arc),
                        std::sync::Arc::clone(&briefs_arc),
                        dt, expand, base_fat_margin, lo, hi,
                    ));
                    disp += 1;
                }
                let (t0, m0, fb0) = run_aabb_range(&kins_arc, &prims_arc, &fats_arc, &briefs_arc, dt, expand, base_fat_margin, 0, chunk.min(ns));
                let mut all_t: Vec<Vec<(u32, Aabb)>> = Vec::with_capacity(disp + 1);
                let mut all_m: Vec<Vec<(u32, Aabb, BroadProxy)>> = Vec::with_capacity(disp + 1);
                let mut all_fb: Vec<Vec<u32>> = Vec::with_capacity(disp + 1);
                all_t.push(t0); all_m.push(m0); all_fb.push(fb0);
                for wi in 0..disp {
                    if let WorkerReply::AabbRangeDone(_, tv, mv, fbv) = pool.recv(wi) {
                        all_t.push(tv); all_m.push(mv); all_fb.push(fbv);
                    }
                }
                self.shape_aabb_prim = match std::sync::Arc::try_unwrap(prims_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                self.shape_fat_aabb = match std::sync::Arc::try_unwrap(fats_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                for k in 0..all_t.len() {
                    let tv = &all_t[k];
                    for j in 0..tv.len() { self.shape_world_aabb[tv[j].0 as usize] = tv[j].1; }
                }
                for k in 0..all_m.len() {
                    let mv = &all_m[k];
                    for j in 0..mv.len() {
                        let si = mv[j].0 as usize;
                        self.shape_fat_aabb[si] = mv[j].1;
                        self.shapes[si].fat_aabb = mv[j].1;
                        self.shape_moved_stamp[si] = cur_step;
                        self.moved_buf.push(mv[j].2);
                    }
                }
                for k in 0..all_fb.len() {
                    let fbv = &all_fb[k];
                    for j in 0..fbv.len() {
                        let si = fbv[j] as usize;
                        let bi = self.shape_aabb_prim[si].body_idx as usize;
                        let b = &self.bodies[bi];
                        let fat = self.shape_fat_aabb[si];
                        let has_fat = fat.min.x <= fat.max.x;
                        let xf = Transform::new(b.pos, b.rot).mul(self.shapes[si].local_transform);
                        let mut tight = self.shapes[si].geometry.compute_aabb(xf);
                        let dx = b.vel.x * dt; let dy = b.vel.y * dt; let dz = b.vel.z * dt;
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
                                filter: self.shapes[si].filter, is_awake: b.awake || b.body_type == BodyType::Kinematic, is_sensor: self.shapes[si].is_sensor,
                            });
                        }
                    }
                }
                ran_par_aabb = true;
            }
        }
        if !ran_par_aabb {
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
        }

        if !self.moved_buf.is_empty() {
            let par_bvh = self.broadphase.prepare_dyn_bvh(&self.moved_buf, ns);
            let has_statics = !self.broadphase.static_proxies().is_empty();
            let nm = self.moved_buf.len();
            let mut ran_par_bvh = false;
            #[cfg(not(target_arch = "wasm32"))]
            if (par_bvh || (has_statics && nm >= 256)) && desired_workers > 1 {
                if let Some(ref mut pool) = self.pool {
                    let w_used = pool.len().min(desired_workers - 1);
                    let total_t = w_used + 1;
                    if total_t > 1 && nm >= 128 {
                        let bvh_arc = std::sync::Arc::new(self.broadphase.take_dyn_bvh());
                        let statics_arc = std::sync::Arc::new(self.broadphase.take_static_proxies());
                        let stamp_arc = std::sync::Arc::new(self.broadphase.take_moved_stamp());
                        let moved_vec = std::mem::replace(&mut self.moved_buf, Vec::new());
                        let moved_arc = std::sync::Arc::new(moved_vec);
                        let cur_s = self.broadphase.cur_moved_stamp();
                        let csz: usize = 64;
                        let num_c = (nm + csz - 1) / csz;
                        let next_c = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                        let disp = w_used.min(if num_c > 1 { num_c - 1 } else { 0 });
                        for wi in 0..disp {
                            pool.send(wi, WorkerMsg::DynBvhSteal(
                                std::sync::Arc::clone(&bvh_arc),
                                std::sync::Arc::clone(&statics_arc),
                                std::sync::Arc::clone(&moved_arc),
                                std::sync::Arc::clone(&stamp_arc),
                                std::sync::Arc::clone(&self.pair_set),
                                std::sync::Arc::clone(&next_c),
                                cur_s, par_bvh, num_c, csz,
                            ));
                        }
                        self.pair_buf.clear();
                        loop {
                            let cid = next_c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if cid >= num_c { break; }
                            let lo = cid * csz;
                            let hi = (lo + csz).min(nm);
                            if par_bvh {
                                BroadPhase::query_dyn_bvh_range_filtered(&bvh_arc, &moved_arc, &stamp_arc, cur_s, &self.pair_set, lo, hi, &mut self.pair_buf);
                            }
                            if !statics_arc.is_empty() {
                                BroadPhase::query_static_range_filtered(&statics_arc, &moved_arc, &self.pair_set, lo, hi, &mut self.pair_buf);
                            }
                        }
                        for wi in 0..disp {
                            if let WorkerReply::DynBvhDone(part) = pool.recv(wi) {
                                self.pair_buf.extend_from_slice(&part);
                            }
                        }
                        let bvh_back = match std::sync::Arc::try_unwrap(bvh_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                        let statics_back = match std::sync::Arc::try_unwrap(statics_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                        let stamp_back = match std::sync::Arc::try_unwrap(stamp_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                        let moved_back = match std::sync::Arc::try_unwrap(moved_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                        self.broadphase.restore_dyn_bvh(bvh_back);
                        self.broadphase.restore_static_proxies(statics_back);
                        self.broadphase.restore_moved_stamp(stamp_back);
                        self.moved_buf = moved_back;
                        ran_par_bvh = true;
                    }
                }
            }
            if !ran_par_bvh {
                self.broadphase.query_dyn_bvh_serial_filtered(&self.moved_buf, &self.pair_set, &mut self.pair_buf);
            }
            if !self.pair_buf.is_empty() {
                if self.pair_buf.len() > 1 {
                    self.pair_buf.sort_by(|a, b| {
                        if a.shape_a != b.shape_a { a.shape_a.cmp(&b.shape_a) } else { a.shape_b.cmp(&b.shape_b) }
                    });
                }
                let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
                let ps_mut = std::sync::Arc::make_mut(&mut self.pair_set);
                let mut prev_key: u64 = 0xFFFF_FFFF_FFFF_FFFF;
                for pi in 0..self.pair_buf.len() {
                    let pr = self.pair_buf[pi];
                    let key = ((pr.shape_a as u64) << 32) | (pr.shape_b as u64);
                    if key == prev_key { continue; }
                    prev_key = key;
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
                    if let Some(free_c) = self.contact_free.pop() {
                        c_vec[free_c as usize] = pc;
                        self.contact_meta[free_c as usize] = pm;
                        let lpos = self.live_contacts.len() as u32;
                        self.live_contacts.push(free_c);
                        self.contact_live_pos[free_c as usize] = lpos;
                    } else {
                        let idx = c_vec.len() as u32;
                        c_vec.push(pc);
                        self.contact_meta.push(pm);
                        let lpos = self.live_contacts.len() as u32;
                        self.live_contacts.push(idx);
                        self.contact_live_pos.push(lpos);
                    }
                    ps_mut.insert(key);
                }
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
        if self.body_awake_u8.len() < nb { self.body_awake_u8.resize(nb, 0); }
        for bi in 0..nb {
            let b = &self.bodies[bi];
            self.body_awake_u8[bi] = if b.alive && (b.awake || b.body_type == BodyType::Kinematic) { 1 } else { 0 };
        }
        self.active_contacts.clear();
        let topo_dirty = self.topology_dirty;
        if topo_dirty { self.joint_isl_valid = false; self.jslab_cache_valid = false; }
        let has_suppressed = !suppressed_pairs.is_empty();
        let live_n = self.live_contacts.len();
        #[cfg(not(target_arch = "wasm32"))]
        if !topo_dirty && !has_suppressed && desired_workers > 1 && live_n >= 2048 {
            if let Some(ref mut pool) = self.pool {
                let w_used = pool.len().min(desired_workers - 1);
                let total_t = w_used + 1;
                let chunk = (live_n + total_t - 1) / total_t;
                let live_arc = std::sync::Arc::new(std::mem::take(&mut self.live_contacts));
                let meta_arc = std::sync::Arc::new(std::mem::take(&mut self.contact_meta));
                let fat_arc = std::sync::Arc::new(std::mem::take(&mut self.shape_fat_aabb));
                let tight_arc = std::sync::Arc::new(std::mem::take(&mut self.shape_world_aabb));
                let stamp_arc = std::sync::Arc::new(std::mem::take(&mut self.shape_moved_stamp));
                let awake_arc = std::sync::Arc::new(std::mem::take(&mut self.body_awake_u8));
                let mut disp: usize = 0;
                for wi in 0..w_used {
                    let lo = (wi + 1) * chunk;
                    if lo >= live_n { break; }
                    let hi = (lo + chunk).min(live_n);
                    pool.send(wi, WorkerMsg::ValRange(
                        std::sync::Arc::clone(&live_arc),
                        std::sync::Arc::clone(&meta_arc),
                        std::sync::Arc::clone(&fat_arc),
                        std::sync::Arc::clone(&tight_arc),
                        std::sync::Arc::clone(&stamp_arc),
                        std::sync::Arc::clone(&awake_arc),
                        cur_step, lo, hi,
                    ));
                    disp += 1;
                }
                let (dead0, act0) = run_val_range(&live_arc, &meta_arc, &fat_arc, &tight_arc, &stamp_arc, &awake_arc, cur_step, 0, chunk.min(live_n));
                let mut all_dead: Vec<usize> = dead0;
                let mut all_act: Vec<Vec<ActivePair>> = Vec::with_capacity(disp + 1);
                let mut total_act: usize = act0.len();
                all_act.push(act0);
                for wi in 0..disp {
                    if let WorkerReply::ValRangeDone(d, a) = pool.recv(wi) {
                        all_dead.extend_from_slice(&d);
                        total_act += a.len();
                        all_act.push(a);
                    }
                }
                self.live_contacts = match std::sync::Arc::try_unwrap(live_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                self.contact_meta = match std::sync::Arc::try_unwrap(meta_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                self.shape_fat_aabb = match std::sync::Arc::try_unwrap(fat_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                self.shape_world_aabb = match std::sync::Arc::try_unwrap(tight_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                self.shape_moved_stamp = match std::sync::Arc::try_unwrap(stamp_arc) { Ok(v) => v, Err(a) => (*a).clone() };
                self.body_awake_u8 = match std::sync::Arc::try_unwrap(awake_arc) { Ok(v) => v, Err(a) => (*a).clone() };

                if !all_dead.is_empty() {
                    let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
                    let ps_mut = std::sync::Arc::make_mut(&mut self.pair_set);
                    let mut dk = all_dead.len();
                    while dk > 0 {
                        dk -= 1;
                        let li = all_dead[dk];
                        let ci_u32 = self.live_contacts[li];
                        let ci = ci_u32 as usize;
                        let pm = self.contact_meta[ci];
                        let key = ((pm.shape_a as u64) << 32) | (pm.shape_b as u64);
                        ps_mut.remove(key);
                        self.contact_meta[ci].alive = false;
                        c_vec[ci].alive = false;
                        self.contact_free.push(ci_u32);
                        let last = self.live_contacts.pop().unwrap();
                        if li < self.live_contacts.len() {
                            self.live_contacts[li] = last;
                            self.contact_live_pos[last as usize] = li as u32;
                        }
                    }
                }
                let sn = std::sync::Arc::make_mut(&mut self.shared_narrow);
                sn.active.clear();
                sn.active.reserve(total_act);
                for k in 0..all_act.len() {
                    sn.active.extend_from_slice(&all_act[k]);
                }
                par_val_filled_sn = true;
            }
        }
        if !par_val_filled_sn && !self.live_contacts.is_empty() {
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            let ps_mut = std::sync::Arc::make_mut(&mut self.pair_set);
            let mut dead_li: Vec<usize> = Vec::new();
            let ln = self.live_contacts.len();
            for li in 0..ln {
                let ci_u32 = self.live_contacts[li];
                let ci = ci_u32 as usize;
                let pm = self.contact_meta[ci];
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
                        dead_li.push(li);
                        continue;
                    }
                    c_vec[ci].friction = Material::combine_friction(self.shapes[sa].material.friction, self.shapes[sb].material.friction);
                }
                if topo_dirty || self.shape_moved_stamp[sa] == cur_step || self.shape_moved_stamp[sb] == cur_step {
                    if !self.shape_fat_aabb[sa].overlaps(self.shape_fat_aabb[sb]) {
                        dead_li.push(li);
                        continue;
                    }
                }
                if (self.body_awake_u8[ba] | self.body_awake_u8[bb]) != 0 {
                    if self.shape_world_aabb[sa].overlaps(self.shape_world_aabb[sb]) {
                        let mut supp = false;
                        if has_suppressed {
                            let lo = if ba < bb { ba } else { bb };
                            let hi = if ba < bb { bb } else { ba };
                            let pk = ((lo as u64) << 32) | (hi as u64);
                            if suppressed_pairs.binary_search(&pk).is_ok() { supp = true; }
                        }
                        if !supp {
                            self.active_contacts.push(ci_u32);
                        }
                    }
                }
            }
            let mut dk = dead_li.len();
            while dk > 0 {
                dk -= 1;
                let li = dead_li[dk];
                let ci_u32 = self.live_contacts[li];
                let ci = ci_u32 as usize;
                let pm = self.contact_meta[ci];
                let key = ((pm.shape_a as u64) << 32) | (pm.shape_b as u64);
                ps_mut.remove(key);
                self.contact_meta[ci].alive = false;
                c_vec[ci].alive = false;
                self.contact_free.push(ci_u32);
                let last = self.live_contacts.pop().unwrap();
                if li < self.live_contacts.len() {
                    self.live_contacts[li] = last;
                    self.contact_live_pos[last as usize] = li as u32;
                }
            }
        }
        self.topology_dirty = false;
        }

        let t_p1 = monotonic_ns_now();
        self.prof_broad_ns += t_p1 - t_p0;

        // 4. ZERO-COPY Shared Parallel Narrowphase + Single-Pass Direct touching_solids Merge!
        let ac_n = if par_val_filled_sn { self.shared_narrow.active.len() } else { self.active_contacts.len() };
        let use_parallel_narrow = cfg!(not(target_arch = "wasm32")) && desired_workers > 1 && ac_n >= 256;
        let mut touching_solids: Vec<u32> = Vec::with_capacity(ac_n);

        if !use_parallel_narrow {
            let mut serial_any_fb = false;
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            for ai in 0..ac_n {
                let ci = if par_val_filled_sn { self.shared_narrow.active[ai].cidx as usize } else { self.active_contacts[ai] as usize };
                let pm = self.contact_meta[ci];
                let sa = pm.shape_a as usize;
                let sb = pm.shape_b as usize;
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
                    let (hm, nax, nsep) = collide_hull_hull_cached_sep(ha, xf_a, hb, xf_b, spec, c_vec[ci].cached_axis, c_vec[ci].cached_sep);
                    c_vec[ci].cached_axis = nax;
                    c_vec[ci].cached_sep = nsep;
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
                        let is_fb = (ma.prim.is_none() && ma.hull_idx < 0 && ma.mesh_idx < 0)
                            || (mb.prim.is_none() && mb.hull_idx < 0 && mb.mesh_idx < 0)
                            || (ma.mesh_idx >= 0 && mb.mesh_idx >= 0);
                        if is_fb { serial_any_fb = true; }
                    }
                }
            }
            if serial_any_fb && touching_solids.len() > 1 {
                touching_solids.sort();
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        if use_parallel_narrow {
            let has_meshes = !self.mesh_bank.is_empty();
            {
                let sn = std::sync::Arc::make_mut(&mut self.shared_narrow);
                sn.poses.clear();
                sn.body_spec.clear();
                if has_meshes {
                    for bi in 0..nb {
                        let b = &self.bodies[bi];
                        sn.poses.push(Transform::new(b.pos, b.rot));
                        let sp_b = spec.max(((b.vel.length() + 0.25 * b.ang_vel.length()) * dt).min(0.45));
                        sn.body_spec.push(sp_b);
                    }
                } else {
                    for bi in 0..nb {
                        let b = &self.bodies[bi];
                        sn.poses.push(Transform::new(b.pos, b.rot));
                    }
                }
                if !par_val_filled_sn {
                    sn.active.clear();
                    sn.active.reserve(ac_n);
                    for ai in 0..ac_n {
                        let ci = self.active_contacts[ai];
                        let pm = self.contact_meta[ci as usize];
                        sn.active.push(ActivePair { cidx: ci, sa: pm.shape_a, sb: pm.shape_b });
                    }
                }
            }

            let mut w_hits: Vec<Vec<(u32, Manifold)>> = Vec::new();
            let mut w_fb: Vec<Vec<u32>> = Vec::new();
            let mut w_ax: Vec<Vec<(u32, i8, f32)>> = Vec::new();
            let mut chunk_order: Vec<(usize, usize, usize, usize, usize, usize, usize, usize)> = Vec::new();
            let mut all_fb: Vec<Vec<u32>> = Vec::new();
            if let Some(ref mut pool) = self.pool {
                let w_used = pool.len().min(desired_workers - 1);
                let chunk_sz: usize = 256;
                let num_chunks = (ac_n + chunk_sz - 1) / chunk_sz;
                let next_chunk = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let disp = w_used.min(if num_chunks > 1 { num_chunks - 1 } else { 0 });
                for wi in 0..disp {
                    pool.send(wi, WorkerMsg::NarrowSteal(
                        std::sync::Arc::clone(&self.shared_narrow),
                        std::sync::Arc::clone(&self.contacts),
                        std::sync::Arc::clone(&self.mesh_bank),
                        std::sync::Arc::clone(&self.hull_bank),
                        std::sync::Arc::clone(&self.hull_geos),
                        std::sync::Arc::clone(&next_chunk),
                        num_chunks, chunk_sz, spec,
                    ));
                }
                let (h0, fb0, ax0, r0) = run_narrow_steal_flat(&self.shared_narrow, &self.contacts, &self.mesh_bank, &self.hull_bank, &self.hull_geos, &next_chunk, num_chunks, chunk_sz, spec);
                w_hits.push(h0);
                w_fb.push(fb0);
                w_ax.push(ax0);
                for k in 0..r0.len() {
                    let t = r0[k];
                    chunk_order.push((t.0, 0, t.1, t.2, t.3, t.4, t.5, t.6));
                }
                for wi in 0..disp {
                    if let WorkerReply::NarrowStealDone(h, fb, ax, rng) = pool.recv(wi) {
                        let widx = w_hits.len();
                        w_hits.push(h);
                        w_fb.push(fb);
                        w_ax.push(ax);
                        for k in 0..rng.len() {
                            let t = rng[k];
                            chunk_order.push((t.0, widx, t.1, t.2, t.3, t.4, t.5, t.6));
                        }
                    }
                }
                if chunk_order.len() > 1 {
                    chunk_order.sort_by(|a, b| a.0.cmp(&b.0));
                }
            }

            if std::sync::Arc::strong_count(&self.contacts) != 1 { self.prof_arc_clones += 1; }
            let c_vec = std::sync::Arc::make_mut(&mut self.contacts);
            for k in 0..chunk_order.len() {
                let (_, widx, h0, h1, f0, f1, a0, a1) = chunk_order[k];
                let av = &w_ax[widx];
                for j in a0..a1 {
                    let ci = av[j].0 as usize;
                    c_vec[ci].cached_axis = av[j].1;
                    c_vec[ci].cached_sep = av[j].2;
                }
                let hv = &w_hits[widx];
                for j in h0..h1 {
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
                if f1 > f0 {
                    let fv = &w_fb[widx];
                    let mut sub_fb: Vec<u32> = Vec::with_capacity(f1 - f0);
                    for j in f0..f1 { sub_fb.push(fv[j]); }
                    all_fb.push(sub_fb);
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
                    let m = collide_shapes(&self.shapes[sa].geometry, xf_a, &self.shapes[sb].geometry, xf_b, spec);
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

        // 5. Build Connected-Component Islands (20B contact_meta + 1B body_dyn_u8 + zero-UF fast path!).
        if self.body_dyn_u8.len() < nb { self.body_dyn_u8.resize(nb, 0); }
        let mut total_awake_dyn: usize = 0;
        let mut any_asleep_dyn = false;
        for i in 0..nb {
            let b = &self.bodies[i];
            let d: u8 = if b.alive && b.body_type == BodyType::Dynamic {
                if b.awake { total_awake_dyn += 1; 2 } else { any_asleep_dyn = true; 1 }
            } else { 0 };
            self.body_dyn_u8[i] = d;
        }
        if any_asleep_dyn || self.topology_dirty || self.body_island_buf.len() != nb {
            self.joint_isl_valid = false;
            self.jslab_cache_valid = false;
        }
        let reuse_j_isl = touching_solids.is_empty() && !self.joints.is_empty() && self.joint_isl_valid;
        if !reuse_j_isl {
            self.joint_isl_valid = false;
            self.jslab_cache_valid = false;
            self.body_island_buf.clear();
            self.body_island_buf.resize(nb, -1);
        }

        let mut general_joint_count: usize = 0;
        let mut has_dyn_dyn = false;
        let ts_len = touching_solids.len();
        for ti in 0..ts_len {
            let pm = self.contact_meta[touching_solids[ti] as usize];
            if self.body_dyn_u8[pm.body_a as usize] > 0 && self.body_dyn_u8[pm.body_b as usize] > 0 {
                has_dyn_dyn = true;
                break;
            }
        }
        let has_joints = !self.joints.is_empty();

        let mut island_count: usize = 0;
        let mut largest_island_bodies: usize = 0;

        if !has_dyn_dyn && !has_joints {
            for i in 0..nb {
                if self.body_dyn_u8[i] == 2 {
                    self.body_island_buf[i] = island_count as i32;
                    island_count += 1;
                }
            }
            largest_island_bodies = if island_count > 0 { 1 } else { 0 };
        } else if ts_len == 0 && self.joint_isl_valid && self.body_island_buf.len() == nb {
            // STATIC PURE-JOINT TOPOLOGY CACHE (e.g. joint_grid): 0 contacts, joints unchanged -> skip UF completely!
            island_count = self.joint_isl_count;
            largest_island_bodies = self.joint_isl_largest;
            general_joint_count = self.joint_isl_general;
        } else {
            if self.uf_parent.len() < nb {
                self.uf_parent.resize(nb, 0);
                self.root_awake.resize(nb, false);
                self.root_to_island.resize(nb, -1);
            }
            for i in 0..nb {
                self.uf_parent[i] = i;
                self.root_awake[i] = false;
                self.root_to_island[i] = -1;
            }
            if has_dyn_dyn {
                for ti in 0..ts_len {
                    let pm = self.contact_meta[touching_solids[ti] as usize];
                    let ba = pm.body_a as usize;
                    let bb = pm.body_b as usize;
                    if self.body_dyn_u8[ba] > 0 && self.body_dyn_u8[bb] > 0 {
                        let mut ra = ba;
                        while self.uf_parent[ra] != ra {
                            let gp = self.uf_parent[self.uf_parent[ra]];
                            self.uf_parent[ra] = gp;
                            ra = gp;
                        }
                        let mut rb = bb;
                        while self.uf_parent[rb] != rb {
                            let gp = self.uf_parent[self.uf_parent[rb]];
                            self.uf_parent[rb] = gp;
                            rb = gp;
                        }
                        if ra != rb {
                            if ra < rb { self.uf_parent[rb] = ra; } else { self.uf_parent[ra] = rb; }
                        }
                    }
                }
            }
            for ji in 0..self.joints.len() {
                let j = &self.joints[ji];
                if !j.alive || j.def.kind == JointKind::Filter { continue; }
                if j.def.kind != JointKind::Spherical { general_joint_count += 1; }
                if self.body_dyn_u8[j.body_a] > 0 && self.body_dyn_u8[j.body_b] > 0 {
                    uf_union(&mut self.uf_parent, j.body_a, j.body_b);
                }
            }
            for i in 0..nb {
                if self.body_dyn_u8[i] == 2 {
                    let r = uf_find(&mut self.uf_parent, i);
                    self.root_awake[r] = true;
                }
            }
            let mut island_body_counts: Vec<usize> = Vec::new();
            for i in 0..nb {
                if self.body_dyn_u8[i] > 0 {
                    let r = uf_find(&mut self.uf_parent, i);
                    if self.root_awake[r] {
                        if self.root_to_island[r] < 0 {
                            self.root_to_island[r] = island_count as i32;
                            island_body_counts.push(0);
                            island_count += 1;
                        }
                        let isl = self.root_to_island[r] as usize;
                        self.body_island_buf[i] = isl as i32;
                        island_body_counts[isl] += 1;
                        if !self.bodies[i].awake {
                            self.bodies[i].awake = true;
                            self.bodies[i].sleep_time = 0.0;
                            self.body_dyn_u8[i] = 2;
                            total_awake_dyn += 1;
                        }
                    }
                }
            }
            for isl in 0..island_count {
                if island_body_counts[isl] > largest_island_bodies {
                    largest_island_bodies = island_body_counts[isl];
                }
            }
            if ts_len == 0 && has_joints && !any_asleep_dyn {
                self.joint_isl_valid = true;
                self.joint_isl_count = island_count;
                self.joint_isl_largest = largest_island_bodies;
                self.joint_isl_general = general_joint_count;
            }
        }
        self.last_island_count = island_count;
        self.last_contact_count = touching_solids.len();
        if island_count == 0 {
            return;
        }

        let record_all = self.config.record_all_contacts;
        let hit_thresh = self.config.hit_event_threshold;
        let cfg = self.config;
        let prev_step = cur_step - 1;
        let use_giant_slabs = largest_island_bodies >= 384 && largest_island_bodies * 2 >= total_awake_dyn && general_joint_count == 0;

        if use_giant_slabs {
            // =========================================================================
            // PATH A: Deterministic Giant-Island Spatial-Slab Parallelism (K = 6 slabs)
            // Zero-copy ContactSlot sharing -> single-dispatch SlabRunFull on 6 Super Cores!
            // =========================================================================
            let slab_k: usize = 6;
            let mut slab_bodies: Vec<Vec<SolverBody>> = Vec::with_capacity(slab_k);
            let mut slab_crefs: Vec<Vec<SlabContactRef>> = Vec::with_capacity(slab_k);
            let mut slab_sph: Vec<Vec<SlabJointRef>> = Vec::with_capacity(slab_k);
            let mut seam_bodies: Vec<SolverBody> = Vec::new();
            let mut seam_crefs: Vec<SlabContactRef> = Vec::new();
            let mut seam_sph: Vec<SlabJointRef> = Vec::new();
            let mut slab_seam_locals: Vec<Vec<u32>> = Vec::with_capacity(slab_k);
            let mut slab_seam_globals: Vec<Vec<u32>> = Vec::with_capacity(slab_k);

            if reuse_j_isl && ts_len == 0 && self.jslab_cache_valid && self.jslab_body_widx.len() == slab_k {
                for s in 0..slab_k {
                    let widxs = &self.jslab_body_widx[s];
                    let mut bv: Vec<SolverBody> = Vec::with_capacity(widxs.len());
                    for k in 0..widxs.len() {
                        let wi = widxs[k] as usize;
                        let rec = &self.bodies[wi];
                        let is_d = rec.body_type == BodyType::Dynamic;
                        bv.push(SolverBody {
                            world_idx: wi as u32,
                            pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                            force: if is_d { rec.force } else { Vec3::ZERO },
                            torque: if is_d { rec.torque } else { Vec3::ZERO },
                            inv_mass: if is_d { rec.inv_mass } else { 0.0 },
                            inv_inertia_local: if is_d { rec.inv_inertia_local } else { Vec3::ZERO },
                            inv_inertia_world: Mat3::ZERO,
                            linear_damping: if is_d { rec.linear_damping } else { 0.0 },
                            angular_damping: if is_d { rec.angular_damping } else { 0.0 },
                            gravity_scale: if is_d { rec.gravity_scale } else { 0.0 },
                            is_dynamic: is_d,
                            fixed_rotation: if is_d { rec.fixed_rotation } else { true },
                            is_bullet: if is_d { rec.is_bullet } else { false },
                        });
                    }
                    slab_bodies.push(bv);
                    slab_crefs.push(Vec::new());
                    slab_sph.push(self.jslab_sph[s].clone());
                    slab_seam_locals.push(self.jslab_seam_locals[s].clone());
                    slab_seam_globals.push(self.jslab_seam_globals[s].clone());
                }
                seam_bodies.reserve(self.jslab_seam_widx.len());
                for k in 0..self.jslab_seam_widx.len() {
                    let wi = self.jslab_seam_widx[k] as usize;
                    let rec = &self.bodies[wi];
                    seam_bodies.push(SolverBody {
                        world_idx: wi as u32, pos: rec.pos, rot: rec.rot, vel: rec.vel, ang_vel: rec.ang_vel,
                        force: Vec3::ZERO, torque: Vec3::ZERO, inv_mass: rec.inv_mass,
                        inv_inertia_local: rec.inv_inertia_local, inv_inertia_world: Mat3::ZERO,
                        linear_damping: rec.linear_damping, angular_damping: rec.angular_damping,
                        gravity_scale: rec.gravity_scale, is_dynamic: true,
                        fixed_rotation: rec.fixed_rotation, is_bullet: rec.is_bullet,
                    });
                }
                seam_sph = self.jslab_seam_sph.clone();
            } else {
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
            let inv_span = 255.999 / span;

            self.body_deg_buf.clear();
            self.body_deg_buf.resize(nb, 1);
            for ti in 0..touching_solids.len() {
                let pm = self.contact_meta[touching_solids[ti] as usize];
                self.body_deg_buf[pm.body_a as usize] += 2;
                self.body_deg_buf[pm.body_b as usize] += 2;
            }
            for b in 0..256 { self.hist_buf[b] = 0; }
            let mut total_w: usize = 0;
            for i in 0..nb {
                if self.body_dyn_u8[i] == 2 {
                    let c = if axis == 0 { self.bodies[i].pos.x } else if axis == 1 { self.bodies[i].pos.y } else { self.bodies[i].pos.z };
                    let b = (((c - min_c) * inv_span) as usize).min(255);
                    let wgt = self.body_deg_buf[i] as usize;
                    self.hist_buf[b] += wgt;
                    total_w += wgt;
                }
            }
            let mut cum: usize = 0;
            let target = (total_w + slab_k - 1) / slab_k;
            for b in 0..256 {
                let s = (cum / target.max(1)).min(slab_k - 1);
                self.bin_to_slab_buf[b] = s as u8;
                cum += self.hist_buf[b];
            }

            if self.body_slab_buf.len() < nb {
                self.body_slab_buf.resize(nb, 0);
                self.body_local_buf.resize(nb, -1);
                self.body_seam_buf.resize(nb, -1);
            }
            for i in 0..nb { self.body_seam_buf[i] = -1; }

            let est_sb = total_awake_dyn / slab_k + 32;
            let est_sc = ts_len / slab_k + 64;
            for _ in 0..slab_k {
                slab_bodies.push(Vec::with_capacity(est_sb));
                slab_crefs.push(Vec::with_capacity(est_sc));
                slab_sph.push(Vec::new());
            }
            for i in 0..nb {
                if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                    let c = if axis == 0 { self.bodies[i].pos.x } else if axis == 1 { self.bodies[i].pos.y } else { self.bodies[i].pos.z };
                    let b = (((c - min_c) * inv_span) as usize).min(255);
                    let s = self.bin_to_slab_buf[b] as usize;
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

            let mut static_local: Vec<Vec<(usize, usize)>> = Vec::with_capacity(slab_k);
            for _ in 0..slab_k {
                slab_seam_locals.push(Vec::new());
                slab_seam_globals.push(Vec::new());
                static_local.push(Vec::new());
            }

            // Route ONLY 16-byte SlabContactRefs (12x less data than RawContactInput!)
            for ti in 0..touching_solids.len() {
                let ci = touching_solids[ti] as usize;
                let pm = self.contact_meta[ci];
                let ba = pm.body_a as usize;
                let bb = pm.body_b as usize;
                let dyn_a = self.body_dyn_u8[ba] > 0;
                let dyn_b = self.body_dyn_u8[bb] > 0;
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
                        let sl = &static_local[s];
                        if !sl.is_empty() && sl[0].0 == ba { found = sl[0].1 as i32; } else { for k in 1..sl.len() { if sl[k].0 == ba { found = sl[k].1 as i32; break; } } }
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
                        let sl = &static_local[s];
                        if !sl.is_empty() && sl[0].0 == bb { found = sl[0].1 as i32; } else { for k in 1..sl.len() { if sl[k].0 == bb { found = sl[k].1 as i32; break; } } }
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
                        let sl = &static_local[s];
                        if !sl.is_empty() && sl[0].0 == ba { found = sl[0].1 as i32; } else { for k in 1..sl.len() { if sl[k].0 == ba { found = sl[k].1 as i32; break; } } }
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
                        let sl = &static_local[s];
                        if !sl.is_empty() && sl[0].0 == bb { found = sl[0].1 as i32; } else { for k in 1..sl.len() { if sl[k].0 == bb { found = sl[k].1 as i32; break; } } }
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
            if ts_len == 0 && self.joint_isl_valid && !self.joints.is_empty() {
                self.jslab_body_widx.clear();
                self.jslab_sph.clear();
                self.jslab_seam_locals.clear();
                self.jslab_seam_globals.clear();
                for s in 0..slab_k {
                    let mut wv: Vec<u32> = Vec::with_capacity(slab_bodies[s].len());
                    for k in 0..slab_bodies[s].len() { wv.push(slab_bodies[s][k].world_idx); }
                    self.jslab_body_widx.push(wv);
                    self.jslab_sph.push(slab_sph[s].clone());
                    self.jslab_seam_locals.push(slab_seam_locals[s].clone());
                    self.jslab_seam_globals.push(slab_seam_globals[s].clone());
                }
                self.jslab_seam_widx.clear();
                for k in 0..seam_bodies.len() { self.jslab_seam_widx.push(seam_bodies[k].world_idx); }
                self.jslab_seam_sph = seam_sph.clone();
                self.jslab_cache_valid = true;
            }
            }

            let t_p3 = monotonic_ns_now();
            self.prof_island_ns += t_p3 - t_p2;

            let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
            let h = dt / (substeps as f32);
            let inv_h = 1.0 / h;
            let mut finished_results: Vec<SlabResult> = Vec::with_capacity(slab_k);
            self.prof_seam_cnt += seam_crefs.len() as u64;
            let ts_b0 = monotonic_ns_now();
            let mut seam_bodies_opt = Some(seam_bodies);
            let run_par = cfg!(not(target_arch = "wasm32")) && desired_workers > 1;
            if !run_par {
                reuse_slab_shared(&mut self.seam_slab, seam_bodies_opt.take().unwrap(), &seam_crefs, &self.contacts, &seam_sph, &self.sph_slots, Vec::new(), dt, cfg, prev_step);
                for s in 0..slab_k {
                    let b = slab_bodies.remove(0);
                    let cr = slab_crefs.remove(0);
                    let sp = slab_sph.remove(0);
                    reuse_slab_shared(&mut self.local_slabs[s], b, &cr, &self.contacts, &sp, &self.sph_slots, Vec::new(), dt, cfg, prev_step);
                }
                let ts_b1 = monotonic_ns_now();
                self.prof_build_ns += ts_b1 - ts_b0;
                for _sub in 0..substeps {
                    for s in 0..slab_k { step_slab_push(&mut self.local_slabs[s], h, inv_h, cfg); }
                    for s in 0..slab_k {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                    }
                    let ts_s0 = monotonic_ns_now();
                    step_seam_push(&mut self.seam_slab, h, inv_h, cfg);
                    self.prof_seam_ns += monotonic_ns_now() - ts_s0;
                    for s in 0..slab_k {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                    }
                    for s in 0..slab_k { step_slab_relax(&mut self.local_slabs[s], h, inv_h, cfg); }
                    for s in 0..slab_k {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                    }
                    let ts_s1 = monotonic_ns_now();
                    step_seam_relax(&mut self.seam_slab, h, inv_h);
                    self.prof_seam_ns += monotonic_ns_now() - ts_s1;
                    for s in 0..slab_k {
                        let locs = &slab_seam_locals[s];
                        let glbs = &slab_seam_globals[s];
                        for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                    }
                }
                let ts_f0 = monotonic_ns_now();
                self.prof_push_ns += ts_f0 - ts_b1;
                let seam_res = finish_slab_to_result(&mut self.seam_slab, cfg, false);
                for s in 0..slab_k {
                    let locs = &slab_seam_locals[s];
                    let glbs = &slab_seam_globals[s];
                    for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                }
                for s in 0..slab_k {
                    finished_results.push(finish_slab_to_result(&mut self.local_slabs[s], cfg, true));
                }
                finished_results.push(seam_res);
                self.prof_finish_ns += monotonic_ns_now() - ts_f0;
            }

            #[cfg(not(target_arch = "wasm32"))]
            if run_par {
                if let Some(ref mut pool) = self.pool {
                    let w_used = pool.len().min(slab_k - 1);
                    let total_t = w_used + 1;
                    // Partition slab_k slabs evenly across total_t threads!
                    // Main thread owns [0..main_end); worker wi owns [w_starts[wi]..w_ends[wi]).
                    let base = slab_k / total_t;
                    let rem = slab_k % total_t;
                    let main_count = base + if rem > 0 { 1 } else { 0 };
                    let mut w_starts: Vec<usize> = Vec::with_capacity(w_used);
                    let mut w_ends: Vec<usize> = Vec::with_capacity(w_used);
                    let mut cur_s = main_count;
                    for wi in 0..w_used {
                        let cnt = base + if (wi + 1) < rem { 1 } else { 0 };
                        w_starts.push(cur_s);
                        w_ends.push(cur_s + cnt);
                        cur_s += cnt;
                    }

                    // Move slab inputs out in reverse so we do O(1) pops!
                    let mut all_b: Vec<Option<Vec<SolverBody>>> = Vec::with_capacity(slab_k);
                    let mut all_c: Vec<Option<Vec<SlabContactRef>>> = Vec::with_capacity(slab_k);
                    let mut all_s: Vec<Option<Vec<SlabJointRef>>> = Vec::with_capacity(slab_k);
                    for b in slab_bodies { all_b.push(Some(b)); }
                    for c in slab_crefs { all_c.push(Some(c)); }
                    for sp in slab_sph { all_s.push(Some(sp)); }

                    for wi in 0..w_used {
                        let lo = w_starts[wi];
                        let hi = w_ends[wi];
                        let mut group: Vec<SlabInitItem> = Vec::with_capacity(hi - lo);
                        for s_idx in lo..hi {
                            group.push(SlabInitItem {
                                s_idx,
                                bodies: all_b[s_idx].take().unwrap(),
                                crefs: all_c[s_idx].take().unwrap(),
                                srefs: all_s[s_idx].take().unwrap(),
                                seam_locals: slab_seam_locals[s_idx].clone(),
                            });
                        }
                        pool.slots[wi].slab_phase_done.store(0, std::sync::atomic::Ordering::Release);
                        pool.slots[wi].slab_phase_go.store(0, std::sync::atomic::Ordering::Release);
                        pool.send(wi, WorkerMsg::SlabRunFull(
                            group,
                            std::sync::Arc::clone(&self.contacts),
                            std::sync::Arc::clone(&self.sph_slots),
                            dt, cfg, prev_step, substeps,
                        ));
                    }
                    for s in 0..main_count {
                        let b = all_b[s].take().unwrap();
                        let cr = all_c[s].take().unwrap();
                        let sp = all_s[s].take().unwrap();
                        reuse_slab_shared(&mut self.local_slabs[s], b, &cr, &self.contacts, &sp, &self.sph_slots, Vec::new(), dt, cfg, prev_step);
                    }
                    reuse_slab_shared(&mut self.seam_slab, seam_bodies_opt.take().unwrap(), &seam_crefs, &self.contacts, &seam_sph, &self.sph_slots, Vec::new(), dt, cfg, prev_step);
                    let ts_b1 = monotonic_ns_now();
                    self.prof_build_ns += ts_b1 - ts_b0;

                    for sub in 0..substeps {
                        for s in 0..main_count {
                            step_slab_push(&mut self.local_slabs[s], h, inv_h, cfg);
                            let locs = &slab_seam_locals[s];
                            let glbs = &slab_seam_globals[s];
                            for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                        }
                        let p_push = sub * 2 + 1;
                        for wi in 0..w_used {
                            let slot = &pool.slots[wi];
                            let mut sp: usize = 0;
                            while slot.slab_phase_done.load(std::sync::atomic::Ordering::Acquire) < p_push {
                                std::hint::spin_loop(); std::hint::spin_loop();
                                sp += 1;
                                if sp >= 1200 { std::thread::yield_now(); sp = 0; }
                            }
                            let g = slot.seam_from_worker.lock().unwrap();
                            let lo = w_starts[wi]; let hi = w_ends[wi];
                            let mut off: usize = 0;
                            for s_idx in lo..hi {
                                let glbs = &slab_seam_globals[s_idx];
                                for k in 0..glbs.len() { self.seam_slab.st[glbs[k] as usize] = g[off + k]; }
                                off += glbs.len();
                            }
                        }
                        let ts_s0 = monotonic_ns_now();
                        step_seam_push(&mut self.seam_slab, h, inv_h, cfg);
                        self.prof_seam_ns += monotonic_ns_now() - ts_s0;

                        for wi in 0..w_used {
                            let slot = &pool.slots[wi];
                            {
                                let mut g = slot.seam_to_worker.lock().unwrap();
                                g.clear();
                                let lo = w_starts[wi]; let hi = w_ends[wi];
                                for s_idx in lo..hi {
                                    let glbs = &slab_seam_globals[s_idx];
                                    for k in 0..glbs.len() { g.push(self.seam_slab.st[glbs[k] as usize]); }
                                }
                            }
                            slot.slab_phase_go.store(p_push, std::sync::atomic::Ordering::Release);
                        }
                        for s in 0..main_count {
                            let locs = &slab_seam_locals[s];
                            let glbs = &slab_seam_globals[s];
                            for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                            step_slab_relax(&mut self.local_slabs[s], h, inv_h, cfg);
                            for k in 0..locs.len() { self.seam_slab.st[glbs[k] as usize] = self.local_slabs[s].st[locs[k] as usize]; }
                        }
                        let p_rel = sub * 2 + 2;
                        for wi in 0..w_used {
                            let slot = &pool.slots[wi];
                            let mut sp: usize = 0;
                            while slot.slab_phase_done.load(std::sync::atomic::Ordering::Acquire) < p_rel {
                                std::hint::spin_loop(); std::hint::spin_loop();
                                sp += 1;
                                if sp >= 1200 { std::thread::yield_now(); sp = 0; }
                            }
                            let g = slot.seam_from_worker.lock().unwrap();
                            let lo = w_starts[wi]; let hi = w_ends[wi];
                            let mut off: usize = 0;
                            for s_idx in lo..hi {
                                let glbs = &slab_seam_globals[s_idx];
                                for k in 0..glbs.len() { self.seam_slab.st[glbs[k] as usize] = g[off + k]; }
                                off += glbs.len();
                            }
                        }
                        let ts_s1 = monotonic_ns_now();
                        step_seam_relax(&mut self.seam_slab, h, inv_h);
                        self.prof_seam_ns += monotonic_ns_now() - ts_s1;

                        // On the final substep, finish seam_slab (including seam restitution!) BEFORE
                        // publishing seam state back to workers so 1T == 6T == 12T even with restitution > 0.
                        if sub + 1 == substeps {
                            let ts_f0 = monotonic_ns_now();
                            self.prof_push_ns += ts_f0 - ts_b1;
                            let seam_res = finish_slab_to_result(&mut self.seam_slab, cfg, false);
                            for wi in 0..w_used {
                                let slot = &pool.slots[wi];
                                {
                                    let mut g = slot.seam_to_worker.lock().unwrap();
                                    g.clear();
                                    let lo = w_starts[wi]; let hi = w_ends[wi];
                                    for s_idx in lo..hi {
                                        let glbs = &slab_seam_globals[s_idx];
                                        for k in 0..glbs.len() { g.push(self.seam_slab.st[glbs[k] as usize]); }
                                    }
                                }
                                slot.slab_phase_go.store(p_rel, std::sync::atomic::Ordering::Release);
                            }
                            for s in 0..main_count {
                                let locs = &slab_seam_locals[s];
                                let glbs = &slab_seam_globals[s];
                                for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                                finished_results.push(finish_slab_to_result(&mut self.local_slabs[s], cfg, true));
                            }
                            for wi in 0..w_used {
                                if let WorkerReply::SlabFinishGroupDone(mut rs) = pool.recv(wi) {
                                    finished_results.append(&mut rs);
                                }
                            }
                            finished_results.push(seam_res);
                            self.prof_finish_ns += monotonic_ns_now() - ts_f0;
                        } else {
                            for wi in 0..w_used {
                                let slot = &pool.slots[wi];
                                {
                                    let mut g = slot.seam_to_worker.lock().unwrap();
                                    g.clear();
                                    let lo = w_starts[wi]; let hi = w_ends[wi];
                                    for s_idx in lo..hi {
                                        let glbs = &slab_seam_globals[s_idx];
                                        for k in 0..glbs.len() { g.push(self.seam_slab.st[glbs[k] as usize]); }
                                    }
                                }
                                slot.slab_phase_go.store(p_rel, std::sync::atomic::Ordering::Release);
                            }
                            for s in 0..main_count {
                                let locs = &slab_seam_locals[s];
                                let glbs = &slab_seam_globals[s];
                                for k in 0..locs.len() { self.local_slabs[s].st[locs[k] as usize] = self.seam_slab.st[glbs[k] as usize]; }
                            }
                        }
                    }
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
            if num_batches > 1 && !has_dyn_dyn && !has_joints {
                for isl in 0..island_count { island_to_batch[isl] = isl % num_batches; }
            } else if num_batches > 1 {
                let mut island_weight: Vec<usize> = vec![1; island_count];
                for ti in 0..touching_solids.len() {
                    let pm = self.contact_meta[touching_solids[ti] as usize];
                    let ba = pm.body_a as usize;
                    let bb = pm.body_b as usize;
                    let isl = if self.body_dyn_u8[ba] > 0 { self.body_island_buf[ba] } else { self.body_island_buf[bb] };
                    if isl >= 0 { island_weight[isl as usize] += 4; }
                }
                for ji in 0..self.joints.len() {
                    let j = &self.joints[ji];
                    if !j.alive || j.def.kind == JointKind::Filter { continue; }
                    let isl = if self.body_dyn_u8[j.body_a] > 0 { self.body_island_buf[j.body_a] } else { self.body_island_buf[j.body_b] };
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
            let est_b = total_awake_dyn / num_batches + 16;
            let est_c = ts_len / num_batches + 16;
            for _ in 0..num_batches {
                b_bodies.push(Vec::with_capacity(est_b));
                b_crefs.push(Vec::with_capacity(est_c));
                b_sph.push(Vec::new());
                b_joints.push(Vec::new());
            }

            if self.body_local_buf.len() < nb { self.body_local_buf.resize(nb, -1); }

            for i in 0..nb {
                if self.bodies[i].alive && self.bodies[i].body_type == BodyType::Dynamic && self.bodies[i].awake {
                    let isl = self.body_island_buf[i] as usize;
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
                let pm = self.contact_meta[ci];
                let ba = pm.body_a as usize;
                let bb = pm.body_b as usize;
                let dyn_a = self.body_dyn_u8[ba] > 0;
                let dyn_b = self.body_dyn_u8[bb] > 0;
                let isl = if dyn_a {
                    self.body_island_buf[ba]
                } else if dyn_b {
                    self.body_island_buf[bb]
                } else {
                    -1
                };
                if isl < 0 { continue; }
                let bi = island_to_batch[isl as usize];

                let la = if dyn_a {
                    self.body_local_buf[ba] as u32
                } else {
                    let mut found: i32 = -1;
                    let sl = &static_local[bi];
                    if !sl.is_empty() && sl[0].0 == ba { found = sl[0].1 as i32; } else { for si in 1..sl.len() { if sl[si].0 == ba { found = sl[si].1 as i32; break; } } }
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
                    let sl = &static_local[bi];
                    if !sl.is_empty() && sl[0].0 == bb { found = sl[0].1 as i32; } else { for si in 1..sl.len() { if sl[si].0 == bb { found = sl[si].1 as i32; break; } } }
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
                let isl = if dyn_a && self.body_dyn_u8[ba] == 2 { self.body_island_buf[ba] } else if dyn_b && self.body_dyn_u8[bb] == 2 { self.body_island_buf[bb] } else { -1 };
                if isl < 0 { continue; }
                let bi = island_to_batch[isl as usize];

                let la = if dyn_a {
                    self.body_local_buf[ba] as usize
                } else {
                    let mut found: i32 = -1;
                    let sl = &static_local[bi];
                    if !sl.is_empty() && sl[0].0 == ba { found = sl[0].1 as i32; } else { for si in 1..sl.len() { if sl[si].0 == ba { found = sl[si].1 as i32; break; } } }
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
                    let sl = &static_local[bi];
                    if !sl.is_empty() && sl[0].0 == bb { found = sl[0].1 as i32; } else { for si in 1..sl.len() { if sl[si].0 == bb { found = sl[si].1 as i32; break; } } }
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
                    if let Some(ref mut pool) = self.pool {
                        let mut dispatched: usize = 0;
                        while b_bodies.len() > 1 {
                            let b_idx = b_bodies.len() - 1;
                            let bb = b_bodies.pop().unwrap();
                            let bc = b_crefs.pop().unwrap();
                            let bs = b_sph.pop().unwrap();
                            let bj = b_joints.pop().unwrap();
                            pool.send(dispatched, WorkerMsg::SolveBatchShared(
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
                            if let WorkerReply::BatchDone(_, b) = pool.recv(wi) {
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
                let isl = self.body_island_buf[i] as usize;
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
                let isl = self.body_island_buf[i] as usize;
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
                        (m.p0.point, m.normal.neg())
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
        self.live_contacts.clear();
        self.contact_live_pos.clear();
        self.contact_free.clear();
        std::sync::Arc::make_mut(&mut self.pair_set).clear();
        self.joint_isl_valid = false;
        self.jslab_cache_valid = false;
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

#[test]
fn test_v020_review_regression_suite() {
    // 1. Dynamic create_joint / destroy_joint / destroy_body invalidates joint_isl_valid & jslab_cache_valid!
    {
        let mut w = PhysicsWorld::new(SolverConfig::default());
        let mut cfg = SolverConfig::default();
        cfg.worker_count = 2;
        cfg.enable_sleep = false;
        w = PhysicsWorld::new(cfg);
        let mut ids: Vec<BodyId> = Vec::new();
        let mut jids: Vec<JointId> = Vec::new();
        for i in 0..420 {
            let b = if i == 0 {
                w.create_body(BodyDef::static_body(Vec3::new(0.0, 20.0, 0.0)))
            } else {
                w.create_body(BodyDef::dynamic(Vec3::new((i as f32) * 0.1, 20.0, 0.0)))
            };
            w.attach_shape(b, ShapeDef::new(ShapeGeometry::Sphere { radius: 0.01 }));
            ids.push(b);
            if i > 0 {
                let mut jd = JointDef::spherical(ids[i - 1], ids[i], Vec3::new(0.05, 0.0, 0.0), Vec3::new(-0.05, 0.0, 0.0));
                jd.collide_connected = false;
                jids.push(w.create_joint(jd));
            }
        }
        w.step(1.0 / 60.0);
        // Destroy all joints -> bodies must now fall under gravity!
        for jid in &jids { w.destroy_joint(*jid); }
        let y_before = w.get_body_pos(ids[200]).y;
        for _ in 0..30 { w.step(1.0 / 60.0); }
        let y_after = w.get_body_pos(ids[200]).y;
        assert!(y_before - y_after > 0.8, "destroyed joints must not hold bodies up: dy={}", y_before - y_after);

        // Recreate a joint on an extra dynamic body -> must hold it!
        let extra = w.create_body(BodyDef::dynamic(Vec3::new(0.0, 19.0, 0.0)));
        w.attach_shape(extra, ShapeDef::new(ShapeGeometry::Sphere { radius: 0.01 }));
        w.create_joint(JointDef::spherical(ids[0], extra, Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.0, 0.5, 0.0)));
        for _ in 0..30 { w.step(1.0 / 60.0); }
        assert!(w.get_body_pos(extra).y > 18.0, "newly created joint must constrain body");
    }

    // 2. Restitution > 0 across giant-island slab seams: 1T == 6T bit-exact!
    let run_bounce = |workers: usize| -> u64 {
        let mut cfg = SolverConfig::default();
        cfg.worker_count = workers;
        cfg.enable_sleep = false;
        let mut w = PhysicsWorld::new(cfg);
        let g = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        let mut gs = ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(80.0, 0.5, 80.0) });
        gs.material.restitution = 0.6;
        w.attach_shape(g, gs);
        for row in 0..16 {
            for col in 0..32 {
                let b = w.create_body(BodyDef::dynamic(Vec3::new((col as f32) * 1.05 - 16.0, 0.6 + (row as f32) * 1.05, 0.0)));
                let mut sd = ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) });
                sd.material.restitution = 0.6;
                w.attach_shape(b, sd);
            }
        }
        for _ in 0..45 { w.step(1.0 / 60.0); }
        w.state_hash()
    };
    assert_eq!(run_bounce(1), run_bounce(6), "seam restitution must match 1T == 6T");

    // 3. HeightField narrowphase fallback ordering: 1T == 6T bit-exact!
    let run_hf = |workers: usize| -> u64 {
        let mut cfg = SolverConfig::default();
        cfg.worker_count = workers;
        cfg.enable_sleep = false;
        let mut w = PhysicsWorld::new(cfg);
        let hf = HeightField::new(16, 16, 2.0, 2.0, vec![0.0; 256]);
        let gb = w.create_body(BodyDef::static_body(Vec3::new(-15.0, 0.0, -15.0)));
        w.attach_shape(gb, ShapeDef::new(ShapeGeometry::HeightField(hf)));
        for r in 0..18 {
            for c in 0..18 {
                let b = w.create_body(BodyDef::dynamic(Vec3::new(-9.0 + (c as f32) * 1.05, 0.7, -9.0 + (r as f32) * 1.05)));
                w.attach_shape(b, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.4) }));
            }
        }
        for _ in 0..40 { w.step(1.0 / 60.0); }
        w.state_hash()
    };
    assert_eq!(run_hf(1), run_hf(6), "heightfield fallback must match 1T == 6T");

    // 4. Distinct ConvexHulls with identical counts & v0/v1 must NOT collide in hull_bank dedup!
    let run_hulls = |workers: usize| -> (f32, u64) {
        let mut cfg = SolverConfig::default();
        cfg.worker_count = workers;
        cfg.enable_sleep = false;
        let mut w = PhysicsWorld::new(cfg);
        let g = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w.attach_shape(g, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(40.0, 0.5, 40.0) }));
        // Same base corners (v0, v1, v2, v3) and same bounding radius (base corner distance = sqrt(2)), different apex height!
        let p_short = ConvexHull::from_points(&vec![
            Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.3, 0.0),
        ]);
        let p_tall = ConvexHull::from_points(&vec![
            Vec3::new(-1.0, 0.0, -1.0), Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0), Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.8, 0.0),
        ]);
        // Spawn enough shapes to trigger parallel narrowphase (>= 256 active)
        for i in 0..140 {
            let b = w.create_body(BodyDef::static_body(Vec3::new((i as f32) * 3.0, 0.0, 5.0)));
            w.attach_shape(b, ShapeDef::new(ShapeGeometry::ConvexHull(p_short.clone())));
            let d = w.create_body(BodyDef::dynamic(Vec3::new((i as f32) * 3.0, 0.5, 5.0)));
            w.attach_shape(d, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.1) }));
        }
        let tall_base = w.create_body(BodyDef::static_body(Vec3::new(-10.0, 0.0, 0.0)));
        w.attach_shape(tall_base, ShapeDef::new(ShapeGeometry::ConvexHull(p_tall)));
        let plate = w.create_body(BodyDef::dynamic(Vec3::new(-10.0, 1.05, 0.0)));
        w.attach_shape(plate, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(0.4, 0.1, 0.4) }));
        for _ in 0..45 { w.step(1.0 / 60.0); }
        (w.get_body_pos(plate).y, w.state_hash())
    };
    let (y1, h1) = run_hulls(1);
    let (y6, h6) = run_hulls(6);
    assert!(y1 > 0.75, "plate must rest on tall pyramid apex (~0.90), got {}", y1);
    assert!((y1 - y6).abs() < 1.0e-6 && h1 == h6, "distinct hulls must match 1T == 6T: y1={} y6={}", y1, y6);
}

#[inline(always)]
fn monotonic_ns_now() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    { std::time::monotonic_ns() }
    #[cfg(target_arch = "wasm32")]
    { 0 }
}
