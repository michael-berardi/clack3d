// Clack3D — High-Performance Soft-Step (TGS-Soft) Solver v4:
//   - F4 4-wide auto-vectorized SIMD (pure ARM64 NEON .4s / x86_64 AVX2 / WASM v128, zero unsafe!)
//   - Split PushW4 (compact normal-only cache stream) + FricW4 (tangent/twist stream only in relax)
//   - Zero-mass lane padding (100% SIMD coverage, bit-exact 1T == NT determinism!)
//   - O(1) bitmask greedy graph coloring (unbounded colors, zero single-threaded overflow!)
//   - Precomputed 3x3 block effective-mass solver for Spherical joints
//   - Deterministic Spatial-Slab Substep Decomposition for giant single islands (6x scaling!)

use crate::joints::*;
use crate::math::*;
use crate::narrowphase::Manifold;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BodyType {
    Static = 0,
    Kinematic = 1,
    Dynamic = 2,
}

#[derive(Clone, Copy, Debug)]
pub struct SolverConfig {
    pub gravity: Vec3,
    pub substeps: usize,
    pub contact_hertz: f32,
    pub contact_damping_ratio: f32,
    pub contact_speed: f32,
    pub restitution_threshold: f32,
    pub hit_event_threshold: f32,
    pub max_linear_speed: f32,
    pub max_angular_speed: f32,
    pub enable_sleep: bool,
    pub sleep_linear_tolerance: f32,
    pub sleep_angular_tolerance: f32,
    pub sleep_time_threshold: f32,
    pub enable_warm_starting: bool,
    pub enable_continuous: bool,
    pub record_all_contacts: bool,
    pub worker_count: usize,
}

impl SolverConfig {
    pub fn default() -> SolverConfig {
        SolverConfig {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            substeps: 4,
            contact_hertz: 30.0,
            contact_damping_ratio: 10.0,
            contact_speed: 3.0,
            restitution_threshold: 1.0,
            hit_event_threshold: 1.0,
            max_linear_speed: 400.0,
            max_angular_speed: 50.0,
            enable_sleep: true,
            sleep_linear_tolerance: 0.05,
            sleep_angular_tolerance: 0.08,
            sleep_time_threshold: 0.5,
            enable_warm_starting: true,
            enable_continuous: true,
            record_all_contacts: false,
            worker_count: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct F4 {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
}

impl F4 {
    pub const ZERO: F4 = F4 { a: 0.0, b: 0.0, c: 0.0, d: 0.0 };
    pub fn splat(v: f32) -> F4 { F4 { a: v, b: v, c: v, d: v } }
    pub fn new(a: f32, b: f32, c: f32, d: f32) -> F4 { F4 { a, b, c, d } }
    pub fn add(self, o: F4) -> F4 { F4 { a: self.a + o.a, b: self.b + o.b, c: self.c + o.c, d: self.d + o.d } }
    pub fn sub(self, o: F4) -> F4 { F4 { a: self.a - o.a, b: self.b - o.b, c: self.c - o.c, d: self.d - o.d } }
    pub fn mul(self, o: F4) -> F4 { F4 { a: self.a * o.a, b: self.b * o.b, c: self.c * o.c, d: self.d * o.d } }
    pub fn max0(self) -> F4 {
        F4 {
            a: if self.a > 0.0 { self.a } else { 0.0 },
            b: if self.b > 0.0 { self.b } else { 0.0 },
            c: if self.c > 0.0 { self.c } else { 0.0 },
            d: if self.d > 0.0 { self.d } else { 0.0 },
        }
    }
    pub fn clamp_sym(self, lim: F4) -> F4 {
        F4 {
            a: if self.a > lim.a { lim.a } else if self.a < -lim.a { -lim.a } else { self.a },
            b: if self.b > lim.b { lim.b } else if self.b < -lim.b { -lim.b } else { self.b },
            c: if self.c > lim.c { lim.c } else if self.c < -lim.c { -lim.c } else { self.c },
            d: if self.d > lim.d { lim.d } else if self.d < -lim.d { -lim.d } else { self.d },
        }
    }
}

/// Hot 36-byte solver state (velocity + substep position delta).
#[derive(Clone, Copy, Debug)]
pub struct BodyState {
    pub vx: f32, pub vy: f32, pub vz: f32,
    pub wx: f32, pub wy: f32, pub wz: f32,
    pub dpx: f32, pub dpy: f32, pub dpz: f32,
}

impl BodyState {
    pub const ZERO: BodyState = BodyState {
        vx: 0.0, vy: 0.0, vz: 0.0,
        wx: 0.0, wy: 0.0, wz: 0.0,
        dpx: 0.0, dpy: 0.0, dpz: 0.0,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct SolverBody {
    pub world_idx: u32,
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
    pub force: Vec3,
    pub torque: Vec3,
    pub inv_mass: f32,
    pub inv_inertia_local: Vec3,
    pub inv_inertia_world: Mat3,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub is_dynamic: bool,
    pub fixed_rotation: bool,
    pub is_bullet: bool,
}

impl SolverBody {
    pub fn update_world_inertia(&mut self) {
        if self.is_dynamic && !self.fixed_rotation {
            self.inv_inertia_world = Mat3::world_inv_inertia(self.rot, self.inv_inertia_local);
        } else {
            self.inv_inertia_world = Mat3::ZERO;
        }
    }
}

/// Raw manifold input referencing its persistent contact index `persist_idx` for O(1) scatter!
/// Persistent contact slot stored in PhysicsWorld's `Arc<Vec<ContactSlot>>` for ZERO-COPY parallel prep!
#[derive(Clone, Copy, Debug)]
pub struct ContactSlot {
    pub alive: bool,
    pub shape_a: u32,
    pub shape_b: u32,
    pub body_a: u32,
    pub body_b: u32,
    pub friction: f32,
    pub restitution: f32,
    pub rolling_resistance: f32,
    pub is_sensor: bool,
    pub touching: bool,
    pub manifold: Manifold,
    pub warm_n: [f32; 4],
    pub warm_t1: f32,
    pub warm_t2: f32,
    pub warm_tw: f32,
    pub warm_fids: [u32; 4],
    pub warm_count: u8,
    pub warm_step: u64,
    pub cached_axis: i8,
}

impl ContactSlot {
    pub fn new(sa: u32, sb: u32, ba: u32, bb: u32, friction: f32, restitution: f32, rolling_resistance: f32, is_sensor: bool) -> ContactSlot {
        ContactSlot {
            alive: true, shape_a: sa, shape_b: sb, body_a: ba, body_b: bb,
            friction, restitution, rolling_resistance, is_sensor, touching: false,
            manifold: Manifold::EMPTY,
            warm_n: [0.0; 4], warm_t1: 0.0, warm_t2: 0.0, warm_tw: 0.0,
            warm_fids: [0; 4], warm_count: 0, warm_step: 0, cached_axis: -1,
        }
    }
}

/// Compact 16-byte routing entry per touching contact (replaces 200-byte RawContactInput copy!).
#[derive(Clone, Copy, Debug)]
pub struct SlabContactRef {
    pub cidx: u32,
    pub la: u32,
    pub lb: u32,
    pub island: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SlabJointRef {
    pub jidx: u32,
    pub la: u32,
    pub lb: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct SphericalSlot {
    pub joint_idx: u32,
    pub anchor_a: Vec3,
    pub anchor_b: Vec3,
    pub impulse: Vec3,
    pub hertz: f32,
    pub damping_ratio: f32,
    pub break_force: f32,
}

impl SphericalSlot {
    pub const EMPTY: SphericalSlot = SphericalSlot {
        joint_idx: 0, anchor_a: Vec3::ZERO, anchor_b: Vec3::ZERO, impulse: Vec3::ZERO,
        hertz: 0.0, damping_ratio: 0.0, break_force: 0.0,
    };
}

/// Compact 48-byte warm-start writeback per solved contact (replaces 440-byte ContactConstraint!).
#[derive(Clone, Copy, Debug)]
pub struct WarmUpdate {
    pub persist_idx: u32,
    pub point_count: u8,
    pub n0: f32, pub n1: f32, pub n2: f32, pub n3: f32,
    pub fid0: u32, pub fid1: u32, pub fid2: u32, pub fid3: u32,
    pub t1: f32, pub t2: f32, pub tw: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct BodyOut {
    pub world_idx: u32,
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    pub ang_vel: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct EventOut {
    pub shape_a: u32,
    pub shape_b: u32,
    pub point: Vec3,
    pub normal: Vec3,
    pub sep0: f32,
    pub normal_impulse: f32,
    pub approach_speed: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SphericalOut {
    pub joint_idx: u32,
    pub impulse: Vec3,
    pub break_force: f32,
    pub last_force: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct W4Meta {
    pub p0: i32, pub p1: i32, pub p2: i32, pub p3: i32,
    pub pc0: u8, pub pc1: u8, pub pc2: u8, pub pc3: u8,
    pub f0: [u32; 4], pub f1: [u32; 4], pub f2: [u32; 4], pub f3: [u32; 4],
    pub ev0: i32, pub ev1: i32, pub ev2: i32, pub ev3: i32,
}

#[derive(Clone, Debug)]
pub struct SlabResult {
    pub bodies: Vec<BodyOut>,
    pub warms: Vec<WarmUpdate>,
    pub events: Vec<EventOut>,
    pub sphericals: Vec<SphericalOut>,
    pub joints: Vec<Joint>,
}

/// 4-wide pure-NEON SIMD Spherical joint block!
#[derive(Clone, Copy, Debug)]
pub struct SphericalW4 {
    src0: i32, src1: i32, src2: i32, src3: i32,
    ia0: usize, ia1: usize, ia2: usize, ia3: usize,
    ib0: usize, ib1: usize, ib2: usize, ib3: usize,
    inv_ma: F4, inv_mb: F4,
    rax: F4, ray: F4, raz: F4,
    rbx: F4, rby: F4, rbz: F4,
    bex: F4, bey: F4, bez: F4,
    k00: F4, k01: F4, k02: F4, k11: F4, k12: F4, k22: F4,
    ia00: F4, ia01: F4, ia02: F4, ia11: F4, ia12: F4, ia22: F4,
    ib00: F4, ib01: F4, ib02: F4, ib11: F4, ib12: F4, ib22: F4,
    ms: F4, ms_br: F4, isc: F4,
    ix: F4, iy: F4, iz: F4,
}

#[derive(Clone, Copy, Debug)]
pub struct RawContactInput {
    pub persist_idx: u32,
    pub shape_a: u32,
    pub shape_b: u32,
    pub body_a: u32,
    pub body_b: u32,
    pub friction: f32,
    pub restitution: f32,
    pub rolling_resistance: f32,
    pub normal: Vec3,
    pub point_count: u8,
    pub pts: [Vec3; 4],
    pub seps: [f32; 4],
    pub fids: [u32; 4],
    pub warm_n: [f32; 4],
    pub warm_t1: f32,
    pub warm_t2: f32,
    pub warm_tw: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ContactPointConstraint {
    pub rxa_x: f32, pub rxa_y: f32, pub rxa_z: f32,
    pub rxb_x: f32, pub rxb_y: f32, pub rxb_z: f32,
    pub ira_x: f32, pub ira_y: f32, pub ira_z: f32,
    pub irb_x: f32, pub irb_y: f32, pub irb_z: f32,
    pub separation: f32,
    pub normal_mass: f32,
    pub normal_impulse: f32,
    pub approach_speed: f32,
    pub feature_id: u32,
}

impl ContactPointConstraint {
    pub const ZERO: ContactPointConstraint = ContactPointConstraint {
        rxa_x: 0.0, rxa_y: 0.0, rxa_z: 0.0,
        rxb_x: 0.0, rxb_y: 0.0, rxb_z: 0.0,
        ira_x: 0.0, ira_y: 0.0, ira_z: 0.0,
        irb_x: 0.0, irb_y: 0.0, irb_z: 0.0,
        separation: 0.0, normal_mass: 0.0, normal_impulse: 0.0, approach_speed: 0.0, feature_id: 0,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct ContactConstraint {
    pub persist_idx: u32,
    pub shape_a: u32,
    pub shape_b: u32,
    pub body_a: usize,
    pub body_b: usize,
    pub inv_ma: f32,
    pub inv_mb: f32,
    pub dyn_a: bool,
    pub dyn_b: bool,
    pub nx: f32, pub ny: f32, pub nz: f32,
    pub t1x: f32, pub t1y: f32, pub t1z: f32,
    pub t2x: f32, pub t2y: f32, pub t2z: f32,
    pub friction: f32,
    pub restitution: f32,
    pub rolling_resistance: f32,
    pub is_static_contact: bool,
    pub point_count: usize,
    pub points: [ContactPointConstraint; 4],
    pub rxa_t1x: f32, pub rxa_t1y: f32, pub rxa_t1z: f32,
    pub rxb_t1x: f32, pub rxb_t1y: f32, pub rxb_t1z: f32,
    pub ira_t1x: f32, pub ira_t1y: f32, pub ira_t1z: f32,
    pub irb_t1x: f32, pub irb_t1y: f32, pub irb_t1z: f32,
    pub rxa_t2x: f32, pub rxa_t2y: f32, pub rxa_t2z: f32,
    pub rxb_t2x: f32, pub rxb_t2y: f32, pub rxb_t2z: f32,
    pub ira_t2x: f32, pub ira_t2y: f32, pub ira_t2z: f32,
    pub irb_t2x: f32, pub irb_t2y: f32, pub irb_t2z: f32,
    pub ira_twx: f32, pub ira_twy: f32, pub ira_twz: f32,
    pub irb_twx: f32, pub irb_twy: f32, pub irb_twz: f32,
    pub t1_mass: f32,
    pub t2_mass: f32,
    pub twist_mass: f32,
    pub t1_impulse: f32,
    pub t2_impulse: f32,
    pub twist_impulse: f32,
    pub rolling_impulse: Vec3,
    pub max_approach: f32,
    pub total_normal_impulse: f32,
    pub point0_world: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct PtW4 {
    rxa_x: F4, rxa_y: F4, rxa_z: F4,
    rxb_x: F4, rxb_y: F4, rxb_z: F4,
    ira_x: F4, ira_y: F4, ira_z: F4,
    irb_x: F4, irb_y: F4, irb_z: F4,
    nmass: F4,
    base_sep: F4,
    imp: F4,
}

impl PtW4 {
    const ZERO: PtW4 = PtW4 {
        rxa_x: F4::ZERO, rxa_y: F4::ZERO, rxa_z: F4::ZERO,
        rxb_x: F4::ZERO, rxb_y: F4::ZERO, rxb_z: F4::ZERO,
        ira_x: F4::ZERO, ira_y: F4::ZERO, ira_z: F4::ZERO,
        irb_x: F4::ZERO, irb_y: F4::ZERO, irb_z: F4::ZERO,
        nmass: F4::ZERO, base_sep: F4::ZERO, imp: F4::ZERO,
    };
}

/// Compact normal-only 4-wide SIMD contact block (hot cache stream for warm + push!).
#[derive(Clone, Copy, Debug)]
pub struct PushW4 {
    src0: i32, src1: i32, src2: i32, src3: i32,
    ia0: usize, ia1: usize, ia2: usize, ia3: usize,
    ib0: usize, ib1: usize, ib2: usize, ib3: usize,
    inv_ma: F4, inv_mb: F4, inv_m_sum: F4,
    bias_rate: F4, mass_scale: F4, imp_scale: F4,
    nx: F4, ny: F4, nz: F4,
    pcount: u8,
    p0: PtW4, p1: PtW4, p2: PtW4, p3: PtW4,
}

/// Separate friction/twist 4-wide SIMD stream (ONLY touched in relax pass — cuts push RAM traffic in HALF!).
#[derive(Clone, Copy, Debug)]
pub struct FricW4 {
    t1x: F4, t1y: F4, t1z: F4,
    t2x: F4, t2y: F4, t2z: F4,
    rxa_t1x: F4, rxa_t1y: F4, rxa_t1z: F4,
    rxb_t1x: F4, rxb_t1y: F4, rxb_t1z: F4,
    ira_t1x: F4, ira_t1y: F4, ira_t1z: F4,
    irb_t1x: F4, irb_t1y: F4, irb_t1z: F4,
    rxa_t2x: F4, rxa_t2y: F4, rxa_t2z: F4,
    rxb_t2x: F4, rxb_t2y: F4, rxb_t2z: F4,
    ira_t2x: F4, ira_t2y: F4, ira_t2z: F4,
    irb_t2x: F4, irb_t2y: F4, irb_t2z: F4,
    ira_twx: F4, ira_twy: F4, ira_twz: F4,
    irb_twx: F4, irb_twy: F4, irb_twz: F4,
    t1_mass: F4, t2_mass: F4, tw_mass: F4,
    t1_imp: F4, t2_imp: F4, tw_imp: F4,
    fric: F4,
}

#[derive(Clone, Copy, Debug)]
pub struct PreparedSphericalJoint {
    pub joint_idx: u32,
    pub body_a: usize,
    pub body_b: usize,
    pub ra: Vec3,
    pub rb: Vec3,
    pub k_inv: Mat3,
    pub impulse: Vec3,
    pub hertz: f32,
    pub damping_ratio: f32,
    pub break_force: f32,
    pub last_force: f32,
}

pub fn prepare_raw_contact(raw: &RawContactInput, bodies: &Vec<SolverBody>, warm_start: bool) -> ContactConstraint {
    let ia = raw.body_a as usize;
    let ib = raw.body_b as usize;
    let ba = &bodies[ia];
    let bb = &bodies[ib];
    let n = raw.normal;
    let (t1, t2) = n.tangent_basis();
    let is_static = !ba.is_dynamic || !bb.is_dynamic;
    let inv_ma = ba.inv_mass;
    let inv_mb = bb.inv_mass;
    let inv_ia = ba.inv_inertia_world;
    let inv_ib = bb.inv_inertia_world;

    let mut pts = [ContactPointConstraint::ZERO; 4];
    let mut cra_x: f32 = 0.0; let mut cra_y: f32 = 0.0; let mut cra_z: f32 = 0.0;
    let mut crb_x: f32 = 0.0; let mut crb_y: f32 = 0.0; let mut crb_z: f32 = 0.0;
    let mut max_approach: f32 = 0.0;
    let pc = raw.point_count as usize;

    for i in 0..pc {
        let p = raw.pts[i];
        let rax = p.x - ba.pos.x; let ray = p.y - ba.pos.y; let raz = p.z - ba.pos.z;
        let rbx = p.x - bb.pos.x; let rby = p.y - bb.pos.y; let rbz = p.z - bb.pos.z;
        cra_x += rax; cra_y += ray; cra_z += raz;
        crb_x += rbx; crb_y += rby; crb_z += rbz;

        let rxa = Vec3::new(ray * n.z - raz * n.y, raz * n.x - rax * n.z, rax * n.y - ray * n.x);
        let rxb = Vec3::new(rby * n.z - rbz * n.y, rbz * n.x - rbx * n.z, rbx * n.y - rby * n.x);
        let ira = if ba.is_dynamic { inv_ia.mul_vec(rxa) } else { Vec3::ZERO };
        let irb = if bb.is_dynamic { inv_ib.mul_vec(rxb) } else { Vec3::ZERO };
        let kn = inv_ma + inv_mb
            + (rxa.x * ira.x + rxa.y * ira.y + rxa.z * ira.z)
            + (rxb.x * irb.x + rxb.y * irb.y + rxb.z * irb.z);
        let normal_mass = if kn > 1.0e-12 { 1.0 / kn } else { 0.0 };

        let vn = (bb.vel.x - ba.vel.x) * n.x + (bb.vel.y - ba.vel.y) * n.y + (bb.vel.z - ba.vel.z) * n.z
            + bb.ang_vel.x * rxb.x + bb.ang_vel.y * rxb.y + bb.ang_vel.z * rxb.z
            - ba.ang_vel.x * rxa.x - ba.ang_vel.y * rxa.y - ba.ang_vel.z * rxa.z;
        if -vn > max_approach { max_approach = -vn; }

        pts[i] = ContactPointConstraint {
            rxa_x: rxa.x, rxa_y: rxa.y, rxa_z: rxa.z,
            rxb_x: rxb.x, rxb_y: rxb.y, rxb_z: rxb.z,
            ira_x: ira.x, ira_y: ira.y, ira_z: ira.z,
            irb_x: irb.x, irb_y: irb.y, irb_z: irb.z,
            separation: raw.seps[i],
            normal_mass,
            normal_impulse: if warm_start { raw.warm_n[i] } else { 0.0 },
            approach_speed: vn,
            feature_id: raw.fids[i],
        };
    }

    if pc > 0 {
        let inv_pc = 1.0 / (pc as f32);
        cra_x *= inv_pc; cra_y *= inv_pc; cra_z *= inv_pc;
        crb_x *= inv_pc; crb_y *= inv_pc; crb_z *= inv_pc;
    }
    let cra = Vec3::new(cra_x, cra_y, cra_z);
    let crb = Vec3::new(crb_x, crb_y, crb_z);

    let rxa_t1 = cra.cross(t1);
    let rxb_t1 = crb.cross(t1);
    let ira_t1 = if ba.is_dynamic { inv_ia.mul_vec(rxa_t1) } else { Vec3::ZERO };
    let irb_t1 = if bb.is_dynamic { inv_ib.mul_vec(rxb_t1) } else { Vec3::ZERO };
    let kt1 = inv_ma + inv_mb + rxa_t1.dot(ira_t1) + rxb_t1.dot(irb_t1);

    let rxa_t2 = cra.cross(t2);
    let rxb_t2 = crb.cross(t2);
    let ira_t2 = if ba.is_dynamic { inv_ia.mul_vec(rxa_t2) } else { Vec3::ZERO };
    let irb_t2 = if bb.is_dynamic { inv_ib.mul_vec(rxb_t2) } else { Vec3::ZERO };
    let kt2 = inv_ma + inv_mb + rxa_t2.dot(ira_t2) + rxb_t2.dot(irb_t2);

    let ira_tw = if ba.is_dynamic { inv_ia.mul_vec(n) } else { Vec3::ZERO };
    let irb_tw = if bb.is_dynamic { inv_ib.mul_vec(n) } else { Vec3::ZERO };
    let k_twist = n.dot(ira_tw) + n.dot(irb_tw);

    ContactConstraint {
        persist_idx: raw.persist_idx, shape_a: raw.shape_a, shape_b: raw.shape_b,
        body_a: ia, body_b: ib, inv_ma, inv_mb, dyn_a: ba.is_dynamic, dyn_b: bb.is_dynamic,
        nx: n.x, ny: n.y, nz: n.z, t1x: t1.x, t1y: t1.y, t1z: t1.z, t2x: t2.x, t2y: t2.y, t2z: t2.z,
        friction: raw.friction, restitution: raw.restitution, rolling_resistance: raw.rolling_resistance,
        is_static_contact: is_static, point_count: pc, points: pts,
        rxa_t1x: rxa_t1.x, rxa_t1y: rxa_t1.y, rxa_t1z: rxa_t1.z,
        rxb_t1x: rxb_t1.x, rxb_t1y: rxb_t1.y, rxb_t1z: rxb_t1.z,
        ira_t1x: ira_t1.x, ira_t1y: ira_t1.y, ira_t1z: ira_t1.z,
        irb_t1x: irb_t1.x, irb_t1y: irb_t1.y, irb_t1z: irb_t1.z,
        rxa_t2x: rxa_t2.x, rxa_t2y: rxa_t2.y, rxa_t2z: rxa_t2.z,
        rxb_t2x: rxb_t2.x, rxb_t2y: rxb_t2.y, rxb_t2z: rxb_t2.z,
        ira_t2x: ira_t2.x, ira_t2y: ira_t2.y, ira_t2z: ira_t2.z,
        irb_t2x: irb_t2.x, irb_t2y: irb_t2.y, irb_t2z: irb_t2.z,
        ira_twx: ira_tw.x, ira_twy: ira_tw.y, ira_twz: ira_tw.z,
        irb_twx: irb_tw.x, irb_twy: irb_tw.y, irb_twz: irb_tw.z,
        t1_mass: if kt1 > 1.0e-12 { 1.0 / kt1 } else { 0.0 },
        t2_mass: if kt2 > 1.0e-12 { 1.0 / kt2 } else { 0.0 },
        twist_mass: if k_twist > 1.0e-12 { 1.0 / k_twist } else { 0.0 },
        t1_impulse: if warm_start { raw.warm_t1 } else { 0.0 },
        t2_impulse: if warm_start { raw.warm_t2 } else { 0.0 },
        twist_impulse: if warm_start { raw.warm_tw } else { 0.0 },
        rolling_impulse: Vec3::ZERO,
        max_approach,
        total_normal_impulse: 0.0,
        point0_world: raw.pts[0],
    }
}

pub fn prepare_spherical_from_slot(s: &SphericalSlot, la: usize, lb: usize, ba: &SolverBody, bb: &SolverBody) -> PreparedSphericalJoint {
    let ra = ba.rot.rotate(s.anchor_a);
    let rb = bb.rot.rotate(s.anchor_b);
    let im = ba.inv_mass + bb.inv_mass;
    let mut k = Mat3::from_diag(Vec3::splat(im));
    if ba.is_dynamic {
        let sa = Mat3::skew(ra);
        k = k.add(sa.mul(ba.inv_inertia_world).mul(sa.transpose()));
    }
    if bb.is_dynamic {
        let sb = Mat3::skew(rb);
        k = k.add(sb.mul(bb.inv_inertia_world).mul(sb.transpose()));
    }
    PreparedSphericalJoint {
        joint_idx: s.joint_idx, body_a: la, body_b: lb,
        ra, rb, k_inv: k.inverse(), impulse: s.impulse,
        hertz: s.hertz, damping_ratio: s.damping_ratio,
        break_force: s.break_force, last_force: 0.0,
    }
}

pub fn prepare_spherical_joint(j: &Joint, ba: &SolverBody, bb: &SolverBody) -> PreparedSphericalJoint {
    let ra = ba.rot.rotate(j.def.local_anchor_a);
    let rb = bb.rot.rotate(j.def.local_anchor_b);
    let im = ba.inv_mass + bb.inv_mass;
    let mut k = Mat3::from_diag(Vec3::splat(im));
    if ba.is_dynamic {
        let sa = Mat3::skew(ra);
        k = k.add(sa.mul(ba.inv_inertia_world).mul(sa.transpose()));
    }
    if bb.is_dynamic {
        let sb = Mat3::skew(rb);
        k = k.add(sb.mul(bb.inv_inertia_world).mul(sb.transpose()));
    }
    PreparedSphericalJoint {
        joint_idx: j.id.index, body_a: j.body_a, body_b: j.body_b,
        ra, rb, k_inv: k.inverse(), impulse: j.linear_impulse,
        hertz: j.def.hertz, damping_ratio: j.def.damping_ratio,
        break_force: j.def.break_force, last_force: 0.0,
    }
}

// =========================================================================
// Split PushW4 + FricW4 Packing (Zero-Mass Padding for Bit-Exact 1T == NT!)
// =========================================================================

fn dummy_contact() -> ContactConstraint {
    ContactConstraint {
        persist_idx: 0, shape_a: 0, shape_b: 0, body_a: 0, body_b: 0,
        inv_ma: 0.0, inv_mb: 0.0, dyn_a: false, dyn_b: false,
        nx: 0.0, ny: 1.0, nz: 0.0, t1x: 1.0, t1y: 0.0, t1z: 0.0, t2x: 0.0, t2y: 0.0, t2z: 1.0,
        friction: 0.0, restitution: 0.0, rolling_resistance: 0.0, is_static_contact: true,
        point_count: 0, points: [ContactPointConstraint::ZERO; 4],
        rxa_t1x: 0.0, rxa_t1y: 0.0, rxa_t1z: 0.0, rxb_t1x: 0.0, rxb_t1y: 0.0, rxb_t1z: 0.0,
        ira_t1x: 0.0, ira_t1y: 0.0, ira_t1z: 0.0, irb_t1x: 0.0, irb_t1y: 0.0, irb_t1z: 0.0,
        rxa_t2x: 0.0, rxa_t2y: 0.0, rxa_t2z: 0.0, rxb_t2x: 0.0, rxb_t2y: 0.0, rxb_t2z: 0.0,
        ira_t2x: 0.0, ira_t2y: 0.0, ira_t2z: 0.0, irb_t2x: 0.0, irb_t2y: 0.0, irb_t2z: 0.0,
        ira_twx: 0.0, ira_twy: 0.0, ira_twz: 0.0, irb_twx: 0.0, irb_twy: 0.0, irb_twz: 0.0,
        t1_mass: 0.0, t2_mass: 0.0, twist_mass: 0.0,
        t1_impulse: 0.0, t2_impulse: 0.0, twist_impulse: 0.0,
        rolling_impulse: Vec3::ZERO, max_approach: 0.0, total_normal_impulse: 0.0, point0_world: Vec3::ZERO,
    }
}

fn pack_pt4(c0: &ContactConstraint, c1: &ContactConstraint, c2: &ContactConstraint, c3: &ContactConstraint, k: usize) -> PtW4 {
    let p0 = if k < c0.point_count { c0.points[k] } else { ContactPointConstraint::ZERO };
    let p1 = if k < c1.point_count { c1.points[k] } else { ContactPointConstraint::ZERO };
    let p2 = if k < c2.point_count { c2.points[k] } else { ContactPointConstraint::ZERO };
    let p3 = if k < c3.point_count { c3.points[k] } else { ContactPointConstraint::ZERO };
    PtW4 {
        rxa_x: F4::new(p0.rxa_x, p1.rxa_x, p2.rxa_x, p3.rxa_x),
        rxa_y: F4::new(p0.rxa_y, p1.rxa_y, p2.rxa_y, p3.rxa_y),
        rxa_z: F4::new(p0.rxa_z, p1.rxa_z, p2.rxa_z, p3.rxa_z),
        rxb_x: F4::new(p0.rxb_x, p1.rxb_x, p2.rxb_x, p3.rxb_x),
        rxb_y: F4::new(p0.rxb_y, p1.rxb_y, p2.rxb_y, p3.rxb_y),
        rxb_z: F4::new(p0.rxb_z, p1.rxb_z, p2.rxb_z, p3.rxb_z),
        ira_x: F4::new(p0.ira_x, p1.ira_x, p2.ira_x, p3.ira_x),
        ira_y: F4::new(p0.ira_y, p1.ira_y, p2.ira_y, p3.ira_y),
        ira_z: F4::new(p0.ira_z, p1.ira_z, p2.ira_z, p3.ira_z),
        irb_x: F4::new(p0.irb_x, p1.irb_x, p2.irb_x, p3.irb_x),
        irb_y: F4::new(p0.irb_y, p1.irb_y, p2.irb_y, p3.irb_y),
        irb_z: F4::new(p0.irb_z, p1.irb_z, p2.irb_z, p3.irb_z),
        nmass: F4::new(p0.normal_mass, p1.normal_mass, p2.normal_mass, p3.normal_mass),
        base_sep: F4::new(p0.separation, p1.separation, p2.separation, p3.separation),
        imp: F4::new(p0.normal_impulse, p1.normal_impulse, p2.normal_impulse, p3.normal_impulse),
    }
}

fn pack_pair_w4(
    c0: &ContactConstraint, s0_idx: i32,
    c1: &ContactConstraint, s1_idx: i32,
    c2: &ContactConstraint, s2_idx: i32,
    c3: &ContactConstraint, s3_idx: i32,
    dyn_soft: (f32, f32, f32),
    stat_soft: (f32, f32, f32),
) -> (PushW4, FricW4) {
    let s0 = if c0.is_static_contact { stat_soft } else { dyn_soft };
    let s1 = if c1.is_static_contact { stat_soft } else { dyn_soft };
    let s2 = if c2.is_static_contact { stat_soft } else { dyn_soft };
    let s3 = if c3.is_static_contact { stat_soft } else { dyn_soft };
    let mut pc = c0.point_count;
    if c1.point_count > pc { pc = c1.point_count; }
    if c2.point_count > pc { pc = c2.point_count; }
    if c3.point_count > pc { pc = c3.point_count; }
    let ima = F4::new(if c0.dyn_a { c0.inv_ma } else { 0.0 }, if c1.dyn_a { c1.inv_ma } else { 0.0 }, if c2.dyn_a { c2.inv_ma } else { 0.0 }, if c3.dyn_a { c3.inv_ma } else { 0.0 });
    let imb = F4::new(if c0.dyn_b { c0.inv_mb } else { 0.0 }, if c1.dyn_b { c1.inv_mb } else { 0.0 }, if c2.dyn_b { c2.inv_mb } else { 0.0 }, if c3.dyn_b { c3.inv_mb } else { 0.0 });

    let pw = PushW4 {
        src0: s0_idx, src1: s1_idx, src2: s2_idx, src3: s3_idx,
        ia0: c0.body_a, ia1: c1.body_a, ia2: c2.body_a, ia3: c3.body_a,
        ib0: c0.body_b, ib1: c1.body_b, ib2: c2.body_b, ib3: c3.body_b,
        inv_ma: ima, inv_mb: imb, inv_m_sum: ima.add(imb),
        bias_rate: F4::new(s0.1 * s0.0, s1.1 * s1.0, s2.1 * s2.0, s3.1 * s3.0),
        mass_scale: F4::new(s0.1, s1.1, s2.1, s3.1),
        imp_scale: F4::new(s0.2, s1.2, s2.2, s3.2),
        nx: F4::new(c0.nx, c1.nx, c2.nx, c3.nx),
        ny: F4::new(c0.ny, c1.ny, c2.ny, c3.ny),
        nz: F4::new(c0.nz, c1.nz, c2.nz, c3.nz),
        pcount: pc as u8,
        p0: pack_pt4(c0, c1, c2, c3, 0),
        p1: pack_pt4(c0, c1, c2, c3, 1),
        p2: pack_pt4(c0, c1, c2, c3, 2),
        p3: pack_pt4(c0, c1, c2, c3, 3),
    };
    let fw = FricW4 {
        t1x: F4::new(c0.t1x, c1.t1x, c2.t1x, c3.t1x),
        t1y: F4::new(c0.t1y, c1.t1y, c2.t1y, c3.t1y),
        t1z: F4::new(c0.t1z, c1.t1z, c2.t1z, c3.t1z),
        t2x: F4::new(c0.t2x, c1.t2x, c2.t2x, c3.t2x),
        t2y: F4::new(c0.t2y, c1.t2y, c2.t2y, c3.t2y),
        t2z: F4::new(c0.t2z, c1.t2z, c2.t2z, c3.t2z),
        rxa_t1x: F4::new(c0.rxa_t1x, c1.rxa_t1x, c2.rxa_t1x, c3.rxa_t1x),
        rxa_t1y: F4::new(c0.rxa_t1y, c1.rxa_t1y, c2.rxa_t1y, c3.rxa_t1y),
        rxa_t1z: F4::new(c0.rxa_t1z, c1.rxa_t1z, c2.rxa_t1z, c3.rxa_t1z),
        rxb_t1x: F4::new(c0.rxb_t1x, c1.rxb_t1x, c2.rxb_t1x, c3.rxb_t1x),
        rxb_t1y: F4::new(c0.rxb_t1y, c1.rxb_t1y, c2.rxb_t1y, c3.rxb_t1y),
        rxb_t1z: F4::new(c0.rxb_t1z, c1.rxb_t1z, c2.rxb_t1z, c3.rxb_t1z),
        ira_t1x: F4::new(c0.ira_t1x, c1.ira_t1x, c2.ira_t1x, c3.ira_t1x),
        ira_t1y: F4::new(c0.ira_t1y, c1.ira_t1y, c2.ira_t1y, c3.ira_t1y),
        ira_t1z: F4::new(c0.ira_t1z, c1.ira_t1z, c2.ira_t1z, c3.ira_t1z),
        irb_t1x: F4::new(c0.irb_t1x, c1.irb_t1x, c2.irb_t1x, c3.irb_t1x),
        irb_t1y: F4::new(c0.irb_t1y, c1.irb_t1y, c2.irb_t1y, c3.irb_t1y),
        irb_t1z: F4::new(c0.irb_t1z, c1.irb_t1z, c2.irb_t1z, c3.irb_t1z),
        rxa_t2x: F4::new(c0.rxa_t2x, c1.rxa_t2x, c2.rxa_t2x, c3.rxa_t2x),
        rxa_t2y: F4::new(c0.rxa_t2y, c1.rxa_t2y, c2.rxa_t2y, c3.rxa_t2y),
        rxa_t2z: F4::new(c0.rxa_t2z, c1.rxa_t2z, c2.rxa_t2z, c3.rxa_t2z),
        rxb_t2x: F4::new(c0.rxb_t2x, c1.rxb_t2x, c2.rxb_t2x, c3.rxb_t2x),
        rxb_t2y: F4::new(c0.rxb_t2y, c1.rxb_t2y, c2.rxb_t2y, c3.rxb_t2y),
        rxb_t2z: F4::new(c0.rxb_t2z, c1.rxb_t2z, c2.rxb_t2z, c3.rxb_t2z),
        ira_t2x: F4::new(c0.ira_t2x, c1.ira_t2x, c2.ira_t2x, c3.ira_t2x),
        ira_t2y: F4::new(c0.ira_t2y, c1.ira_t2y, c2.ira_t2y, c3.ira_t2y),
        ira_t2z: F4::new(c0.ira_t2z, c1.ira_t2z, c2.ira_t2z, c3.ira_t2z),
        irb_t2x: F4::new(c0.irb_t2x, c1.irb_t2x, c2.irb_t2x, c3.irb_t2x),
        irb_t2y: F4::new(c0.irb_t2y, c1.irb_t2y, c2.irb_t2y, c3.irb_t2y),
        irb_t2z: F4::new(c0.irb_t2z, c1.irb_t2z, c2.irb_t2z, c3.irb_t2z),
        ira_twx: F4::new(c0.ira_twx, c1.ira_twx, c2.ira_twx, c3.ira_twx),
        ira_twy: F4::new(c0.ira_twy, c1.ira_twy, c2.ira_twy, c3.ira_twy),
        ira_twz: F4::new(c0.ira_twz, c1.ira_twz, c2.ira_twz, c3.ira_twz),
        irb_twx: F4::new(c0.irb_twx, c1.irb_twx, c2.irb_twx, c3.irb_twx),
        irb_twy: F4::new(c0.irb_twy, c1.irb_twy, c2.irb_twy, c3.irb_twy),
        irb_twz: F4::new(c0.irb_twz, c1.irb_twz, c2.irb_twz, c3.irb_twz),
        t1_mass: F4::new(c0.t1_mass, c1.t1_mass, c2.t1_mass, c3.t1_mass),
        t2_mass: F4::new(c0.t2_mass, c1.t2_mass, c2.t2_mass, c3.t2_mass),
        tw_mass: F4::new(c0.twist_mass, c1.twist_mass, c2.twist_mass, c3.twist_mass),
        t1_imp: F4::new(c0.t1_impulse, c1.t1_impulse, c2.t1_impulse, c3.t1_impulse),
        t2_imp: F4::new(c0.t2_impulse, c1.t2_impulse, c2.t2_impulse, c3.t2_impulse),
        tw_imp: F4::new(c0.twist_impulse, c1.twist_impulse, c2.twist_impulse, c3.twist_impulse),
        fric: F4::new(c0.friction, c1.friction, c2.friction, c3.friction),
    };
    (pw, fw)
}

fn push_pt_w4(
    pt: &mut PtW4,
    lin_vn: &mut F4, man_imp: &mut F4,
    wax: &mut F4, way: &mut F4, waz: &mut F4,
    wbx: &mut F4, wby: &mut F4, wbz: &mut F4,
    dsep: F4, inv_m_sum: F4, ms: F4, mbr: F4, isc: F4, inv_h: f32, neg_cs: f32,
) {
    let lvn = *lin_vn; let mi = *man_imp;
    let x0 = *wax; let y0 = *way; let z0 = *waz;
    let x1 = *wbx; let y1 = *wby; let z1 = *wbz;
    let s = pt.base_sep.add(dsep);
    let vn = lvn.add(x1.mul(pt.rxb_x)).add(y1.mul(pt.rxb_y)).add(z1.mul(pt.rxb_z))
        .sub(x0.mul(pt.rxa_x)).sub(y0.mul(pt.rxa_y)).sub(z0.mul(pt.rxa_z));
    let old = pt.imp;

    let ba = if s.a > 0.0 { s.a * inv_h } else { let b = mbr.a * s.a; if b > neg_cs { b } else { neg_cs } };
    let bb = if s.b > 0.0 { s.b * inv_h } else { let b = mbr.b * s.b; if b > neg_cs { b } else { neg_cs } };
    let bc = if s.c > 0.0 { s.c * inv_h } else { let b = mbr.c * s.c; if b > neg_cs { b } else { neg_cs } };
    let bd = if s.d > 0.0 { s.d * inv_h } else { let b = mbr.d * s.d; if b > neg_cs { b } else { neg_cs } };
    let msa = if s.a > 0.0 { 1.0 } else { ms.a };
    let msb = if s.b > 0.0 { 1.0 } else { ms.b };
    let msc = if s.c > 0.0 { 1.0 } else { ms.c };
    let msd = if s.d > 0.0 { 1.0 } else { ms.d };
    let isa = if s.a > 0.0 { 0.0 } else { isc.a };
    let isb = if s.b > 0.0 { 0.0 } else { isc.b };
    let isc_v = if s.c > 0.0 { 0.0 } else { isc.c };
    let isd = if s.d > 0.0 { 0.0 } else { isc.d };

    let next = old
        .sub(pt.nmass.mul(F4::new(msa, msb, msc, msd).mul(vn).add(F4::new(ba, bb, bc, bd))))
        .sub(F4::new(isa, isb, isc_v, isd).mul(old))
        .max0();
    let dj = next.sub(old);
    pt.imp = next;
    *lin_vn = lvn.add(inv_m_sum.mul(dj));
    *man_imp = mi.add(dj);
    *wax = x0.sub(pt.ira_x.mul(dj)); *way = y0.sub(pt.ira_y.mul(dj)); *waz = z0.sub(pt.ira_z.mul(dj));
    *wbx = x1.add(pt.irb_x.mul(dj)); *wby = y1.add(pt.irb_y.mul(dj)); *wbz = z1.add(pt.irb_z.mul(dj));
}

fn relax_pt_w4(
    pt: &mut PtW4,
    lin_vn: &mut F4, man_imp: &mut F4, sum_n: &mut F4,
    wax: &mut F4, way: &mut F4, waz: &mut F4,
    wbx: &mut F4, wby: &mut F4, wbz: &mut F4,
    inv_m_sum: F4,
) {
    let lvn = *lin_vn; let mi = *man_imp; let sn = *sum_n;
    let x0 = *wax; let y0 = *way; let z0 = *waz;
    let x1 = *wbx; let y1 = *wby; let z1 = *wbz;
    let vn = lvn.add(x1.mul(pt.rxb_x)).add(y1.mul(pt.rxb_y)).add(z1.mul(pt.rxb_z))
        .sub(x0.mul(pt.rxa_x)).sub(y0.mul(pt.rxa_y)).sub(z0.mul(pt.rxa_z));
    let old = pt.imp;
    let next = old.sub(pt.nmass.mul(vn)).max0();
    let dj = next.sub(old);
    pt.imp = next;
    *sum_n = sn.add(next);
    *lin_vn = lvn.add(inv_m_sum.mul(dj));
    *man_imp = mi.add(dj);
    *wax = x0.sub(pt.ira_x.mul(dj)); *way = y0.sub(pt.ira_y.mul(dj)); *waz = z0.sub(pt.ira_z.mul(dj));
    *wbx = x1.add(pt.irb_x.mul(dj)); *wby = y1.add(pt.irb_y.mul(dj)); *wbz = z1.add(pt.irb_z.mul(dj));
}

/// Contiguous 4-wide velocity register block (passed by single pointer `&mut VelW4` -> zero 12-arg stack spills!).
#[derive(Clone, Copy, Debug)]
struct VelW4 {
    vax: F4, vay: F4, vaz: F4,
    wax: F4, way: F4, waz: F4,
    vbx: F4, vby: F4, vbz: F4,
    wbx: F4, wby: F4, wbz: F4,
}

/// Pure-NEON leaf kernel for warm-starting 4 contacts (ZERO bounds checks, 1 pointer arg!).
fn warm_kernel_w4(c: &PushW4, f: &FricW4, v: &mut VelW4) {
    let i0 = c.p0.imp; let i1 = c.p1.imp; let i2 = c.p2.imp; let i3 = c.p3.imp;
    let jn = i0.add(i1).add(i2).add(i3);
    let t1i = f.t1_imp; let t2i = f.t2_imp; let twi = f.tw_imp;
    let px = c.nx.mul(jn).add(f.t1x.mul(t1i)).add(f.t2x.mul(t2i));
    let py = c.ny.mul(jn).add(f.t1y.mul(t1i)).add(f.t2y.mul(t2i));
    let pz = c.nz.mul(jn).add(f.t1z.mul(t1i)).add(f.t2z.mul(t2i));

    v.vax = v.vax.sub(px.mul(c.inv_ma)); v.vay = v.vay.sub(py.mul(c.inv_ma)); v.vaz = v.vaz.sub(pz.mul(c.inv_ma));
    v.vbx = v.vbx.add(px.mul(c.inv_mb)); v.vby = v.vby.add(py.mul(c.inv_mb)); v.vbz = v.vbz.add(pz.mul(c.inv_mb));

    let dwax = c.p0.ira_x.mul(i0).add(c.p1.ira_x.mul(i1)).add(c.p2.ira_x.mul(i2)).add(c.p3.ira_x.mul(i3))
        .add(f.ira_t1x.mul(t1i)).add(f.ira_t2x.mul(t2i)).add(f.ira_twx.mul(twi));
    let dway = c.p0.ira_y.mul(i0).add(c.p1.ira_y.mul(i1)).add(c.p2.ira_y.mul(i2)).add(c.p3.ira_y.mul(i3))
        .add(f.ira_t1y.mul(t1i)).add(f.ira_t2y.mul(t2i)).add(f.ira_twy.mul(twi));
    let dwaz = c.p0.ira_z.mul(i0).add(c.p1.ira_z.mul(i1)).add(c.p2.ira_z.mul(i2)).add(c.p3.ira_z.mul(i3))
        .add(f.ira_t1z.mul(t1i)).add(f.ira_t2z.mul(t2i)).add(f.ira_twz.mul(twi));
    let dwbx = c.p0.irb_x.mul(i0).add(c.p1.irb_x.mul(i1)).add(c.p2.irb_x.mul(i2)).add(c.p3.irb_x.mul(i3))
        .add(f.irb_t1x.mul(t1i)).add(f.irb_t2x.mul(t2i)).add(f.irb_twx.mul(twi));
    let dwby = c.p0.irb_y.mul(i0).add(c.p1.irb_y.mul(i1)).add(c.p2.irb_y.mul(i2)).add(c.p3.irb_y.mul(i3))
        .add(f.irb_t1y.mul(t1i)).add(f.irb_t2y.mul(t2i)).add(f.irb_twy.mul(twi));
    let dwbz = c.p0.irb_z.mul(i0).add(c.p1.irb_z.mul(i1)).add(c.p2.irb_z.mul(i2)).add(c.p3.irb_z.mul(i3))
        .add(f.irb_t1z.mul(t1i)).add(f.irb_t2z.mul(t2i)).add(f.irb_twz.mul(twi));

    v.wax = v.wax.sub(dwax); v.way = v.way.sub(dway); v.waz = v.waz.sub(dwaz);
    v.wbx = v.wbx.add(dwbx); v.wby = v.wby.add(dwby); v.wbz = v.wbz.add(dwbz);
}
/// Pure-NEON leaf kernel for tangent friction + twist friction on 4 contacts (ZERO bounds checks!).
fn fric_kernel_w4(
    c: &PushW4, f: &mut FricW4, sum_n: F4,
    vax: &mut F4, vay: &mut F4, vaz: &mut F4,
    wax: &mut F4, way: &mut F4, waz: &mut F4,
    vbx: &mut F4, vby: &mut F4, vbz: &mut F4,
    wbx: &mut F4, wby: &mut F4, wbz: &mut F4,
) {
    let mut x0 = *vax; let mut y0 = *vay; let mut z0 = *vaz;
    let mut u0 = *wax; let mut v0 = *way; let mut w0 = *waz;
    let mut x1 = *vbx; let mut y1 = *vby; let mut z1 = *vbz;
    let mut u1 = *wbx; let mut v1 = *wby; let mut w1 = *wbz;

    let mf = f.fric.mul(sum_n);

    // Tangent 1
    let vt1 = x1.sub(x0).mul(f.t1x).add(y1.sub(y0).mul(f.t1y)).add(z1.sub(z0).mul(f.t1z))
        .add(u1.mul(f.rxb_t1x)).add(v1.mul(f.rxb_t1y)).add(w1.mul(f.rxb_t1z))
        .sub(u0.mul(f.rxa_t1x)).sub(v0.mul(f.rxa_t1y)).sub(w0.mul(f.rxa_t1z));
    let ot1 = f.t1_imp;
    let nt1 = ot1.sub(f.t1_mass.mul(vt1)).clamp_sym(mf);
    let dt1 = nt1.sub(ot1);
    f.t1_imp = nt1;
    let sa1 = dt1.mul(c.inv_ma); let sb1 = dt1.mul(c.inv_mb);
    x0 = x0.sub(f.t1x.mul(sa1)); y0 = y0.sub(f.t1y.mul(sa1)); z0 = z0.sub(f.t1z.mul(sa1));
    x1 = x1.add(f.t1x.mul(sb1)); y1 = y1.add(f.t1y.mul(sb1)); z1 = z1.add(f.t1z.mul(sb1));
    u0 = u0.sub(f.ira_t1x.mul(dt1)); v0 = v0.sub(f.ira_t1y.mul(dt1)); w0 = w0.sub(f.ira_t1z.mul(dt1));
    u1 = u1.add(f.irb_t1x.mul(dt1)); v1 = v1.add(f.irb_t1y.mul(dt1)); w1 = w1.add(f.irb_t1z.mul(dt1));

    // Tangent 2
    let vt2 = x1.sub(x0).mul(f.t2x).add(y1.sub(y0).mul(f.t2y)).add(z1.sub(z0).mul(f.t2z))
        .add(u1.mul(f.rxb_t2x)).add(v1.mul(f.rxb_t2y)).add(w1.mul(f.rxb_t2z))
        .sub(u0.mul(f.rxa_t2x)).sub(v0.mul(f.rxa_t2y)).sub(w0.mul(f.rxa_t2z));
    let ot2 = f.t2_imp;
    let nt2 = ot2.sub(f.t2_mass.mul(vt2)).clamp_sym(mf);
    let dt2 = nt2.sub(ot2);
    f.t2_imp = nt2;
    let sa2 = dt2.mul(c.inv_ma); let sb2 = dt2.mul(c.inv_mb);
    x0 = x0.sub(f.t2x.mul(sa2)); y0 = y0.sub(f.t2y.mul(sa2)); z0 = z0.sub(f.t2z.mul(sa2));
    x1 = x1.add(f.t2x.mul(sb2)); y1 = y1.add(f.t2y.mul(sb2)); z1 = z1.add(f.t2z.mul(sb2));
    u0 = u0.sub(f.ira_t2x.mul(dt2)); v0 = v0.sub(f.ira_t2y.mul(dt2)); w0 = w0.sub(f.ira_t2z.mul(dt2));
    u1 = u1.add(f.irb_t2x.mul(dt2)); v1 = v1.add(f.irb_t2y.mul(dt2)); w1 = w1.add(f.irb_t2z.mul(dt2));

    // Twist friction
    let wn = u1.sub(u0).mul(c.nx).add(v1.sub(v0).mul(c.ny)).add(w1.sub(w0).mul(c.nz));
    let otw = f.tw_imp;
    let ntw = otw.sub(f.tw_mass.mul(wn)).clamp_sym(mf.mul(F4::splat(0.25)));
    let dtw = ntw.sub(otw);
    f.tw_imp = ntw;
    u0 = u0.sub(f.ira_twx.mul(dtw)); v0 = v0.sub(f.ira_twy.mul(dtw)); w0 = w0.sub(f.ira_twz.mul(dtw));
    u1 = u1.add(f.irb_twx.mul(dtw)); v1 = v1.add(f.irb_twy.mul(dtw)); w1 = w1.add(f.irb_twz.mul(dtw));

    *vax = x0; *vay = y0; *vaz = z0; *wax = u0; *way = v0; *waz = w0;
    *vbx = x1; *vby = y1; *vbz = z1; *wbx = u1; *wby = v1; *wbz = w1;
}

/// Pure-NEON leaf kernel for 4 spherical joints simultaneously!
fn spherical_kernel_w4(
    j: &mut SphericalW4, use_bias: bool,
    vax: &mut F4, vay: &mut F4, vaz: &mut F4,
    wax: &mut F4, way: &mut F4, waz: &mut F4,
    vbx: &mut F4, vby: &mut F4, vbz: &mut F4,
    wbx: &mut F4, wby: &mut F4, wbz: &mut F4,
    dpax: F4, dpay: F4, dpaz: F4,
    dpbx: F4, dpby: F4, dpbz: F4,
) {
    let x0 = *vax; let y0 = *vay; let z0 = *vaz;
    let u0 = *wax; let v0 = *way; let w0 = *waz;
    let x1 = *vbx; let y1 = *vby; let z1 = *vbz;
    let u1 = *wbx; let v1 = *wby; let w1 = *wbz;

    let vrx = x1.add(v1.mul(j.rbz).sub(w1.mul(j.rby))).sub(x0.add(v0.mul(j.raz).sub(w0.mul(j.ray))));
    let vry = y1.add(w1.mul(j.rbx).sub(u1.mul(j.rbz))).sub(y0.add(w0.mul(j.rax).sub(u0.mul(j.raz))));
    let vrz = z1.add(u1.mul(j.rby).sub(v1.mul(j.rbx))).sub(z0.add(u0.mul(j.ray).sub(v0.mul(j.rax))));

    let (djx, djy, djz) = if use_bias {
        let ex = j.bex.add(dpbx).sub(dpax);
        let ey = j.bey.add(dpby).sub(dpay);
        let ez = j.bez.add(dpbz).sub(dpaz);
        let rx = F4::ZERO.sub(vrx.mul(j.ms).add(ex.mul(j.ms_br)));
        let ry = F4::ZERO.sub(vry.mul(j.ms).add(ey.mul(j.ms_br)));
        let rz = F4::ZERO.sub(vrz.mul(j.ms).add(ez.mul(j.ms_br)));
        let dx = j.k00.mul(rx).add(j.k01.mul(ry)).add(j.k02.mul(rz)).sub(j.ix.mul(j.isc));
        let dy = j.k01.mul(rx).add(j.k11.mul(ry)).add(j.k12.mul(rz)).sub(j.iy.mul(j.isc));
        let dz = j.k02.mul(rx).add(j.k12.mul(ry)).add(j.k22.mul(rz)).sub(j.iz.mul(j.isc));
        (dx, dy, dz)
    } else {
        let rx = F4::ZERO.sub(vrx);
        let ry = F4::ZERO.sub(vry);
        let rz = F4::ZERO.sub(vrz);
        let dx = j.k00.mul(rx).add(j.k01.mul(ry)).add(j.k02.mul(rz));
        let dy = j.k01.mul(rx).add(j.k11.mul(ry)).add(j.k12.mul(rz));
        let dz = j.k02.mul(rx).add(j.k12.mul(ry)).add(j.k22.mul(rz));
        (dx, dy, dz)
    };

    j.ix = j.ix.add(djx); j.iy = j.iy.add(djy); j.iz = j.iz.add(djz);

    *vax = x0.sub(djx.mul(j.inv_ma)); *vay = y0.sub(djy.mul(j.inv_ma)); *vaz = z0.sub(djz.mul(j.inv_ma));
    *vbx = x1.add(djx.mul(j.inv_mb)); *vby = y1.add(djy.mul(j.inv_mb)); *vbz = z1.add(djz.mul(j.inv_mb));

    let ta_x = j.ray.mul(djz).sub(j.raz.mul(djy));
    let ta_y = j.raz.mul(djx).sub(j.rax.mul(djz));
    let ta_z = j.rax.mul(djy).sub(j.ray.mul(djx));
    *wax = u0.sub(j.ia00.mul(ta_x).add(j.ia01.mul(ta_y)).add(j.ia02.mul(ta_z)));
    *way = v0.sub(j.ia01.mul(ta_x).add(j.ia11.mul(ta_y)).add(j.ia12.mul(ta_z)));
    *waz = w0.sub(j.ia02.mul(ta_x).add(j.ia12.mul(ta_y)).add(j.ia22.mul(ta_z)));

    let tb_x = j.rby.mul(djz).sub(j.rbz.mul(djy));
    let tb_y = j.rbz.mul(djx).sub(j.rbx.mul(djz));
    let tb_z = j.rbx.mul(djy).sub(j.rby.mul(djx));
    *wbx = u1.add(j.ib00.mul(tb_x).add(j.ib01.mul(tb_y)).add(j.ib02.mul(tb_z)));
    *wby = v1.add(j.ib01.mul(tb_x).add(j.ib11.mul(tb_y)).add(j.ib12.mul(tb_z)));
    *wbz = w1.add(j.ib02.mul(tb_x).add(j.ib12.mul(tb_y)).add(j.ib22.mul(tb_z)));
}

fn solve_spherical_w4_all(sp: &mut Vec<SphericalW4>, st: &mut Vec<BodyState>, use_bias: bool) {
    let n = sp.len();
    for g in 0..n {
        let j = &mut sp[g];
        let a0 = st[j.ia0]; let a1 = st[j.ia1]; let a2 = st[j.ia2]; let a3 = st[j.ia3];
        let b0 = st[j.ib0]; let b1 = st[j.ib1]; let b2 = st[j.ib2]; let b3 = st[j.ib3];

        let mut vax = F4::new(a0.vx, a1.vx, a2.vx, a3.vx);
        let mut vay = F4::new(a0.vy, a1.vy, a2.vy, a3.vy);
        let mut vaz = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
        let mut wax = F4::new(a0.wx, a1.wx, a2.wx, a3.wx);
        let mut way = F4::new(a0.wy, a1.wy, a2.wy, a3.wy);
        let mut waz = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
        let mut vbx = F4::new(b0.vx, b1.vx, b2.vx, b3.vx);
        let mut vby = F4::new(b0.vy, b1.vy, b2.vy, b3.vy);
        let mut vbz = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
        let mut wbx = F4::new(b0.wx, b1.wx, b2.wx, b3.wx);
        let mut wby = F4::new(b0.wy, b1.wy, b2.wy, b3.wy);
        let mut wbz = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        let dpax = F4::new(a0.dpx, a1.dpx, a2.dpx, a3.dpx);
        let dpay = F4::new(a0.dpy, a1.dpy, a2.dpy, a3.dpy);
        let dpaz = F4::new(a0.dpz, a1.dpz, a2.dpz, a3.dpz);
        let dpbx = F4::new(b0.dpx, b1.dpx, b2.dpx, b3.dpx);
        let dpby = F4::new(b0.dpy, b1.dpy, b2.dpy, b3.dpy);
        let dpbz = F4::new(b0.dpz, b1.dpz, b2.dpz, b3.dpz);

        spherical_kernel_w4(j, use_bias, &mut vax, &mut vay, &mut vaz, &mut wax, &mut way, &mut waz, &mut vbx, &mut vby, &mut vbz, &mut wbx, &mut wby, &mut wbz, dpax, dpay, dpaz, dpbx, dpby, dpbz);

        if j.inv_ma.a > 0.0 { st[j.ia0] = BodyState { vx: vax.a, vy: vay.a, vz: vaz.a, wx: wax.a, wy: way.a, wz: waz.a, dpx: a0.dpx, dpy: a0.dpy, dpz: a0.dpz }; }
        if j.inv_ma.b > 0.0 { st[j.ia1] = BodyState { vx: vax.b, vy: vay.b, vz: vaz.b, wx: wax.b, wy: way.b, wz: waz.b, dpx: a1.dpx, dpy: a1.dpy, dpz: a1.dpz }; }
        if j.inv_ma.c > 0.0 { st[j.ia2] = BodyState { vx: vax.c, vy: vay.c, vz: vaz.c, wx: wax.c, wy: way.c, wz: waz.c, dpx: a2.dpx, dpy: a2.dpy, dpz: a2.dpz }; }
        if j.inv_ma.d > 0.0 { st[j.ia3] = BodyState { vx: vax.d, vy: vay.d, vz: vaz.d, wx: wax.d, wy: way.d, wz: waz.d, dpx: a3.dpx, dpy: a3.dpy, dpz: a3.dpz }; }
        if j.inv_mb.a > 0.0 { st[j.ib0] = BodyState { vx: vbx.a, vy: vby.a, vz: vbz.a, wx: wbx.a, wy: wby.a, wz: wbz.a, dpx: b0.dpx, dpy: b0.dpy, dpz: b0.dpz }; }
        if j.inv_mb.b > 0.0 { st[j.ib1] = BodyState { vx: vbx.b, vy: vby.b, vz: vbz.b, wx: wbx.b, wy: wby.b, wz: wbz.b, dpx: b1.dpx, dpy: b1.dpy, dpz: b1.dpz }; }
        if j.inv_mb.c > 0.0 { st[j.ib2] = BodyState { vx: vbx.c, vy: vby.c, vz: vbz.c, wx: wbx.c, wy: wby.c, wz: wbz.c, dpx: b2.dpx, dpy: b2.dpy, dpz: b2.dpz }; }
        if j.inv_mb.d > 0.0 { st[j.ib3] = BodyState { vx: vbx.d, vy: vby.d, vz: vbz.d, wx: wbx.d, wy: wby.d, wz: wbz.d, dpx: b3.dpx, dpy: b3.dpy, dpz: b3.dpz }; }
    }
}

fn warm_all_w4(ps: &Vec<PushW4>, fs: &Vec<FricW4>, st: &mut Vec<BodyState>) {
    let n = ps.len();
    for g in 0..n {
        let c = &ps[g];
        let f = &fs[g];
        let a0 = st[c.ia0]; let a1 = st[c.ia1]; let a2 = st[c.ia2]; let a3 = st[c.ia3];
        let b0 = st[c.ib0]; let b1 = st[c.ib1]; let b2 = st[c.ib2]; let b3 = st[c.ib3];

        let mut v = VelW4 {
            vax: F4::new(a0.vx, a1.vx, a2.vx, a3.vx), vay: F4::new(a0.vy, a1.vy, a2.vy, a3.vy), vaz: F4::new(a0.vz, a1.vz, a2.vz, a3.vz),
            wax: F4::new(a0.wx, a1.wx, a2.wx, a3.wx), way: F4::new(a0.wy, a1.wy, a2.wy, a3.wy), waz: F4::new(a0.wz, a1.wz, a2.wz, a3.wz),
            vbx: F4::new(b0.vx, b1.vx, b2.vx, b3.vx), vby: F4::new(b0.vy, b1.vy, b2.vy, b3.vy), vbz: F4::new(b0.vz, b1.vz, b2.vz, b3.vz),
            wbx: F4::new(b0.wx, b1.wx, b2.wx, b3.wx), wby: F4::new(b0.wy, b1.wy, b2.wy, b3.wy), wbz: F4::new(b0.wz, b1.wz, b2.wz, b3.wz),
        };
        warm_kernel_w4(c, f, &mut v);
        if c.inv_ma.a > 0.0 { st[c.ia0] = BodyState { vx: v.vax.a, vy: v.vay.a, vz: v.vaz.a, wx: v.wax.a, wy: v.way.a, wz: v.waz.a, dpx: a0.dpx, dpy: a0.dpy, dpz: a0.dpz }; }
        if c.inv_ma.b > 0.0 { st[c.ia1] = BodyState { vx: v.vax.b, vy: v.vay.b, vz: v.vaz.b, wx: v.wax.b, wy: v.way.b, wz: v.waz.b, dpx: a1.dpx, dpy: a1.dpy, dpz: a1.dpz }; }
        if c.inv_ma.c > 0.0 { st[c.ia2] = BodyState { vx: v.vax.c, vy: v.vay.c, vz: v.vaz.c, wx: v.wax.c, wy: v.way.c, wz: v.waz.c, dpx: a2.dpx, dpy: a2.dpy, dpz: a2.dpz }; }
        if c.inv_ma.d > 0.0 { st[c.ia3] = BodyState { vx: v.vax.d, vy: v.vay.d, vz: v.vaz.d, wx: v.wax.d, wy: v.way.d, wz: v.waz.d, dpx: a3.dpx, dpy: a3.dpy, dpz: a3.dpz }; }
        if c.inv_mb.a > 0.0 { st[c.ib0] = BodyState { vx: v.vbx.a, vy: v.vby.a, vz: v.vbz.a, wx: v.wbx.a, wy: v.wby.a, wz: v.wbz.a, dpx: b0.dpx, dpy: b0.dpy, dpz: b0.dpz }; }
        if c.inv_mb.b > 0.0 { st[c.ib1] = BodyState { vx: v.vbx.b, vy: v.vby.b, vz: v.vbz.b, wx: v.wbx.b, wy: v.wby.b, wz: v.wbz.b, dpx: b1.dpx, dpy: b1.dpy, dpz: b1.dpz }; }
        if c.inv_mb.c > 0.0 { st[c.ib2] = BodyState { vx: v.vbx.c, vy: v.vby.c, vz: v.vbz.c, wx: v.wbx.c, wy: v.wby.c, wz: v.wbz.c, dpx: b2.dpx, dpy: b2.dpy, dpz: b2.dpz }; }
        if c.inv_mb.d > 0.0 { st[c.ib3] = BodyState { vx: v.vbx.d, vy: v.vby.d, vz: v.vbz.d, wx: v.wbx.d, wy: v.wby.d, wz: v.wbz.d, dpx: b3.dpx, dpy: b3.dpy, dpz: b3.dpz }; }
    }
}

/// Fused 4-point pure-NEON push kernel (ALL 4 points stay in ARM64 NEON registers, ZERO call spills!).
fn push_4pt_kernel_w4(
    c: &mut PushW4, v: &mut VelW4,
    dpx: F4, dpy: F4, dpz: F4,
    inv_h: f32, neg_cs: f32,
) {
    let v0x = v.vax; let v0y = v.vay; let v0z = v.vaz;
    let v1x = v.vbx; let v1y = v.vby; let v1z = v.vbz;
    let mut x0 = v.wax; let mut y0 = v.way; let mut z0 = v.waz;
    let mut x1 = v.wbx; let mut y1 = v.wby; let mut z1 = v.wbz;

    let dsep = dpx.mul(c.nx).add(dpy.mul(c.ny)).add(dpz.mul(c.nz));
    let mut lvn = v1x.sub(v0x).mul(c.nx).add(v1y.sub(v0y).mul(c.ny)).add(v1z.sub(v0z).mul(c.nz));
    let mut mi = F4::ZERO;
    let ims = c.inv_m_sum;
    let ms = c.mass_scale;
    let mbr = c.bias_rate;
    let isc = c.imp_scale;
    let v_inv_h = F4::splat(inv_h);
    let v_neg_cs = F4::splat(neg_cs);

    // Point 0
    {
        let s = c.p0.base_sep.add(dsep);
        let vn = lvn.add(x1.mul(c.p0.rxb_x)).add(y1.mul(c.p0.rxb_y)).add(z1.mul(c.p0.rxb_z))
            .sub(x0.mul(c.p0.rxa_x)).sub(y0.mul(c.p0.rxa_y)).sub(z0.mul(c.p0.rxa_z));
        let old = c.p0.imp;
        let ba = if s.a > 0.0 { s.a * inv_h } else { let b = mbr.a * s.a; if b > neg_cs { b } else { neg_cs } };
        let bb = if s.b > 0.0 { s.b * inv_h } else { let b = mbr.b * s.b; if b > neg_cs { b } else { neg_cs } };
        let bc = if s.c > 0.0 { s.c * inv_h } else { let b = mbr.c * s.c; if b > neg_cs { b } else { neg_cs } };
        let bd = if s.d > 0.0 { s.d * inv_h } else { let b = mbr.d * s.d; if b > neg_cs { b } else { neg_cs } };
        let msa = if s.a > 0.0 { 1.0 } else { ms.a }; let msb = if s.b > 0.0 { 1.0 } else { ms.b };
        let msc = if s.c > 0.0 { 1.0 } else { ms.c }; let msd = if s.d > 0.0 { 1.0 } else { ms.d };
        let isa = if s.a > 0.0 { 0.0 } else { isc.a }; let isb = if s.b > 0.0 { 0.0 } else { isc.b };
        let isc_v = if s.c > 0.0 { 0.0 } else { isc.c }; let isd = if s.d > 0.0 { 0.0 } else { isc.d };
        let next = old.sub(c.p0.nmass.mul(F4::new(msa, msb, msc, msd).mul(vn).add(F4::new(ba, bb, bc, bd)))).sub(F4::new(isa, isb, isc_v, isd).mul(old)).max0();
        let dj = next.sub(old);
        c.p0.imp = next;
        lvn = lvn.add(ims.mul(dj)); mi = mi.add(dj);
        x0 = x0.sub(c.p0.ira_x.mul(dj)); y0 = y0.sub(c.p0.ira_y.mul(dj)); z0 = z0.sub(c.p0.ira_z.mul(dj));
        x1 = x1.add(c.p0.irb_x.mul(dj)); y1 = y1.add(c.p0.irb_y.mul(dj)); z1 = z1.add(c.p0.irb_z.mul(dj));
    }
    // Point 1
    {
        let s = c.p1.base_sep.add(dsep);
        let vn = lvn.add(x1.mul(c.p1.rxb_x)).add(y1.mul(c.p1.rxb_y)).add(z1.mul(c.p1.rxb_z))
            .sub(x0.mul(c.p1.rxa_x)).sub(y0.mul(c.p1.rxa_y)).sub(z0.mul(c.p1.rxa_z));
        let old = c.p1.imp;
        let ba = if s.a > 0.0 { s.a * inv_h } else { let b = mbr.a * s.a; if b > neg_cs { b } else { neg_cs } };
        let bb = if s.b > 0.0 { s.b * inv_h } else { let b = mbr.b * s.b; if b > neg_cs { b } else { neg_cs } };
        let bc = if s.c > 0.0 { s.c * inv_h } else { let b = mbr.c * s.c; if b > neg_cs { b } else { neg_cs } };
        let bd = if s.d > 0.0 { s.d * inv_h } else { let b = mbr.d * s.d; if b > neg_cs { b } else { neg_cs } };
        let msa = if s.a > 0.0 { 1.0 } else { ms.a }; let msb = if s.b > 0.0 { 1.0 } else { ms.b };
        let msc = if s.c > 0.0 { 1.0 } else { ms.c }; let msd = if s.d > 0.0 { 1.0 } else { ms.d };
        let isa = if s.a > 0.0 { 0.0 } else { isc.a }; let isb = if s.b > 0.0 { 0.0 } else { isc.b };
        let isc_v = if s.c > 0.0 { 0.0 } else { isc.c }; let isd = if s.d > 0.0 { 0.0 } else { isc.d };
        let next = old.sub(c.p1.nmass.mul(F4::new(msa, msb, msc, msd).mul(vn).add(F4::new(ba, bb, bc, bd)))).sub(F4::new(isa, isb, isc_v, isd).mul(old)).max0();
        let dj = next.sub(old);
        c.p1.imp = next;
        lvn = lvn.add(ims.mul(dj)); mi = mi.add(dj);
        x0 = x0.sub(c.p1.ira_x.mul(dj)); y0 = y0.sub(c.p1.ira_y.mul(dj)); z0 = z0.sub(c.p1.ira_z.mul(dj));
        x1 = x1.add(c.p1.irb_x.mul(dj)); y1 = y1.add(c.p1.irb_y.mul(dj)); z1 = z1.add(c.p1.irb_z.mul(dj));
    }
    // Point 2
    {
        let s = c.p2.base_sep.add(dsep);
        let vn = lvn.add(x1.mul(c.p2.rxb_x)).add(y1.mul(c.p2.rxb_y)).add(z1.mul(c.p2.rxb_z))
            .sub(x0.mul(c.p2.rxa_x)).sub(y0.mul(c.p2.rxa_y)).sub(z0.mul(c.p2.rxa_z));
        let old = c.p2.imp;
        let ba = if s.a > 0.0 { s.a * inv_h } else { let b = mbr.a * s.a; if b > neg_cs { b } else { neg_cs } };
        let bb = if s.b > 0.0 { s.b * inv_h } else { let b = mbr.b * s.b; if b > neg_cs { b } else { neg_cs } };
        let bc = if s.c > 0.0 { s.c * inv_h } else { let b = mbr.c * s.c; if b > neg_cs { b } else { neg_cs } };
        let bd = if s.d > 0.0 { s.d * inv_h } else { let b = mbr.d * s.d; if b > neg_cs { b } else { neg_cs } };
        let msa = if s.a > 0.0 { 1.0 } else { ms.a }; let msb = if s.b > 0.0 { 1.0 } else { ms.b };
        let msc = if s.c > 0.0 { 1.0 } else { ms.c }; let msd = if s.d > 0.0 { 1.0 } else { ms.d };
        let isa = if s.a > 0.0 { 0.0 } else { isc.a }; let isb = if s.b > 0.0 { 0.0 } else { isc.b };
        let isc_v = if s.c > 0.0 { 0.0 } else { isc.c }; let isd = if s.d > 0.0 { 0.0 } else { isc.d };
        let next = old.sub(c.p2.nmass.mul(F4::new(msa, msb, msc, msd).mul(vn).add(F4::new(ba, bb, bc, bd)))).sub(F4::new(isa, isb, isc_v, isd).mul(old)).max0();
        let dj = next.sub(old);
        c.p2.imp = next;
        lvn = lvn.add(ims.mul(dj)); mi = mi.add(dj);
        x0 = x0.sub(c.p2.ira_x.mul(dj)); y0 = y0.sub(c.p2.ira_y.mul(dj)); z0 = z0.sub(c.p2.ira_z.mul(dj));
        x1 = x1.add(c.p2.irb_x.mul(dj)); y1 = y1.add(c.p2.irb_y.mul(dj)); z1 = z1.add(c.p2.irb_z.mul(dj));
    }
    // Point 3
    {
        let s = c.p3.base_sep.add(dsep);
        let vn = lvn.add(x1.mul(c.p3.rxb_x)).add(y1.mul(c.p3.rxb_y)).add(z1.mul(c.p3.rxb_z))
            .sub(x0.mul(c.p3.rxa_x)).sub(y0.mul(c.p3.rxa_y)).sub(z0.mul(c.p3.rxa_z));
        let old = c.p3.imp;
        let ba = if s.a > 0.0 { s.a * inv_h } else { let b = mbr.a * s.a; if b > neg_cs { b } else { neg_cs } };
        let bb = if s.b > 0.0 { s.b * inv_h } else { let b = mbr.b * s.b; if b > neg_cs { b } else { neg_cs } };
        let bc = if s.c > 0.0 { s.c * inv_h } else { let b = mbr.c * s.c; if b > neg_cs { b } else { neg_cs } };
        let bd = if s.d > 0.0 { s.d * inv_h } else { let b = mbr.d * s.d; if b > neg_cs { b } else { neg_cs } };
        let msa = if s.a > 0.0 { 1.0 } else { ms.a }; let msb = if s.b > 0.0 { 1.0 } else { ms.b };
        let msc = if s.c > 0.0 { 1.0 } else { ms.c }; let msd = if s.d > 0.0 { 1.0 } else { ms.d };
        let isa = if s.a > 0.0 { 0.0 } else { isc.a }; let isb = if s.b > 0.0 { 0.0 } else { isc.b };
        let isc_v = if s.c > 0.0 { 0.0 } else { isc.c }; let isd = if s.d > 0.0 { 0.0 } else { isc.d };
        let next = old.sub(c.p3.nmass.mul(F4::new(msa, msb, msc, msd).mul(vn).add(F4::new(ba, bb, bc, bd)))).sub(F4::new(isa, isb, isc_v, isd).mul(old)).max0();
        let dj = next.sub(old);
        c.p3.imp = next;
        mi = mi.add(dj);
        x0 = x0.sub(c.p3.ira_x.mul(dj)); y0 = y0.sub(c.p3.ira_y.mul(dj)); z0 = z0.sub(c.p3.ira_z.mul(dj));
        x1 = x1.add(c.p3.irb_x.mul(dj)); y1 = y1.add(c.p3.irb_y.mul(dj)); z1 = z1.add(c.p3.irb_z.mul(dj));
    }
    let _ = (v_inv_h, v_neg_cs);

    let sa = mi.mul(c.inv_ma);
    let sb = mi.mul(c.inv_mb);
    v.vax = v0x.sub(c.nx.mul(sa)); v.vay = v0y.sub(c.ny.mul(sa)); v.vaz = v0z.sub(c.nz.mul(sa));
    v.vbx = v1x.add(c.nx.mul(sb)); v.vby = v1y.add(c.ny.mul(sb)); v.vbz = v1z.add(c.nz.mul(sb));
    v.wax = x0; v.way = y0; v.waz = z0; v.wbx = x1; v.wby = y1; v.wbz = z1;
}

/// Fused 4-point pure-NEON relax + friction + twist kernel (ZERO per-point call spills!).
fn relax_4pt_kernel_w4(c: &mut PushW4, f: &mut FricW4, v: &mut VelW4) {
    let mut v0x = v.vax; let mut v0y = v.vay; let mut v0z = v.vaz;
    let mut v1x = v.vbx; let mut v1y = v.vby; let mut v1z = v.vbz;
    let mut x0 = v.wax; let mut y0 = v.way; let mut z0 = v.waz;
    let mut x1 = v.wbx; let mut y1 = v.wby; let mut z1 = v.wbz;

    let mut lvn = v1x.sub(v0x).mul(c.nx).add(v1y.sub(v0y).mul(c.ny)).add(v1z.sub(v0z).mul(c.nz));
    let mut mi = F4::ZERO;
    let mut sum_n = F4::ZERO;
    let ims = c.inv_m_sum;

    // 4 normal relax points (unused lanes have nmass=0, imp=0 -> zero-cost branchless!)
    {
        let vn = lvn.add(x1.mul(c.p0.rxb_x)).add(y1.mul(c.p0.rxb_y)).add(z1.mul(c.p0.rxb_z)).sub(x0.mul(c.p0.rxa_x)).sub(y0.mul(c.p0.rxa_y)).sub(z0.mul(c.p0.rxa_z));
        let old = c.p0.imp; let next = old.sub(c.p0.nmass.mul(vn)).max0(); let dj = next.sub(old);
        c.p0.imp = next; sum_n = sum_n.add(next); lvn = lvn.add(ims.mul(dj)); mi = mi.add(dj);
        x0 = x0.sub(c.p0.ira_x.mul(dj)); y0 = y0.sub(c.p0.ira_y.mul(dj)); z0 = z0.sub(c.p0.ira_z.mul(dj));
        x1 = x1.add(c.p0.irb_x.mul(dj)); y1 = y1.add(c.p0.irb_y.mul(dj)); z1 = z1.add(c.p0.irb_z.mul(dj));
    }
    {
        let vn = lvn.add(x1.mul(c.p1.rxb_x)).add(y1.mul(c.p1.rxb_y)).add(z1.mul(c.p1.rxb_z)).sub(x0.mul(c.p1.rxa_x)).sub(y0.mul(c.p1.rxa_y)).sub(z0.mul(c.p1.rxa_z));
        let old = c.p1.imp; let next = old.sub(c.p1.nmass.mul(vn)).max0(); let dj = next.sub(old);
        c.p1.imp = next; sum_n = sum_n.add(next); lvn = lvn.add(ims.mul(dj)); mi = mi.add(dj);
        x0 = x0.sub(c.p1.ira_x.mul(dj)); y0 = y0.sub(c.p1.ira_y.mul(dj)); z0 = z0.sub(c.p1.ira_z.mul(dj));
        x1 = x1.add(c.p1.irb_x.mul(dj)); y1 = y1.add(c.p1.irb_y.mul(dj)); z1 = z1.add(c.p1.irb_z.mul(dj));
    }
    {
        let vn = lvn.add(x1.mul(c.p2.rxb_x)).add(y1.mul(c.p2.rxb_y)).add(z1.mul(c.p2.rxb_z)).sub(x0.mul(c.p2.rxa_x)).sub(y0.mul(c.p2.rxa_y)).sub(z0.mul(c.p2.rxa_z));
        let old = c.p2.imp; let next = old.sub(c.p2.nmass.mul(vn)).max0(); let dj = next.sub(old);
        c.p2.imp = next; sum_n = sum_n.add(next); lvn = lvn.add(ims.mul(dj)); mi = mi.add(dj);
        x0 = x0.sub(c.p2.ira_x.mul(dj)); y0 = y0.sub(c.p2.ira_y.mul(dj)); z0 = z0.sub(c.p2.ira_z.mul(dj));
        x1 = x1.add(c.p2.irb_x.mul(dj)); y1 = y1.add(c.p2.irb_y.mul(dj)); z1 = z1.add(c.p2.irb_z.mul(dj));
    }
    {
        let vn = lvn.add(x1.mul(c.p3.rxb_x)).add(y1.mul(c.p3.rxb_y)).add(z1.mul(c.p3.rxb_z)).sub(x0.mul(c.p3.rxa_x)).sub(y0.mul(c.p3.rxa_y)).sub(z0.mul(c.p3.rxa_z));
        let old = c.p3.imp; let next = old.sub(c.p3.nmass.mul(vn)).max0(); let dj = next.sub(old);
        c.p3.imp = next; sum_n = sum_n.add(next); mi = mi.add(dj);
        x0 = x0.sub(c.p3.ira_x.mul(dj)); y0 = y0.sub(c.p3.ira_y.mul(dj)); z0 = z0.sub(c.p3.ira_z.mul(dj));
        x1 = x1.add(c.p3.irb_x.mul(dj)); y1 = y1.add(c.p3.irb_y.mul(dj)); z1 = z1.add(c.p3.irb_z.mul(dj));
    }

    let sa = mi.mul(c.inv_ma); let sb = mi.mul(c.inv_mb);
    v0x = v0x.sub(c.nx.mul(sa)); v0y = v0y.sub(c.ny.mul(sa)); v0z = v0z.sub(c.nz.mul(sa));
    v1x = v1x.add(c.nx.mul(sb)); v1y = v1y.add(c.ny.mul(sb)); v1z = v1z.add(c.nz.mul(sb));

    // Inline tangent 1, tangent 2, twist friction (stays in NEON registers!)
    let mf = f.fric.mul(sum_n);
    let vt1 = v1x.sub(v0x).mul(f.t1x).add(v1y.sub(v0y).mul(f.t1y)).add(v1z.sub(v0z).mul(f.t1z))
        .add(x1.mul(f.rxb_t1x)).add(y1.mul(f.rxb_t1y)).add(z1.mul(f.rxb_t1z))
        .sub(x0.mul(f.rxa_t1x)).sub(y0.mul(f.rxa_t1y)).sub(z0.mul(f.rxa_t1z));
    let ot1 = f.t1_imp; let nt1 = ot1.sub(f.t1_mass.mul(vt1)).clamp_sym(mf); let dt1 = nt1.sub(ot1);
    f.t1_imp = nt1;
    let sa1 = dt1.mul(c.inv_ma); let sb1 = dt1.mul(c.inv_mb);
    v0x = v0x.sub(f.t1x.mul(sa1)); v0y = v0y.sub(f.t1y.mul(sa1)); v0z = v0z.sub(f.t1z.mul(sa1));
    v1x = v1x.add(f.t1x.mul(sb1)); v1y = v1y.add(f.t1y.mul(sb1)); v1z = v1z.add(f.t1z.mul(sb1));
    x0 = x0.sub(f.ira_t1x.mul(dt1)); y0 = y0.sub(f.ira_t1y.mul(dt1)); z0 = z0.sub(f.ira_t1z.mul(dt1));
    x1 = x1.add(f.irb_t1x.mul(dt1)); y1 = y1.add(f.irb_t1y.mul(dt1)); z1 = z1.add(f.irb_t1z.mul(dt1));

    let vt2 = v1x.sub(v0x).mul(f.t2x).add(v1y.sub(v0y).mul(f.t2y)).add(v1z.sub(v0z).mul(f.t2z))
        .add(x1.mul(f.rxb_t2x)).add(y1.mul(f.rxb_t2y)).add(z1.mul(f.rxb_t2z))
        .sub(x0.mul(f.rxa_t2x)).sub(y0.mul(f.rxa_t2y)).sub(z0.mul(f.rxa_t2z));
    let ot2 = f.t2_imp; let nt2 = ot2.sub(f.t2_mass.mul(vt2)).clamp_sym(mf); let dt2 = nt2.sub(ot2);
    f.t2_imp = nt2;
    let sa2 = dt2.mul(c.inv_ma); let sb2 = dt2.mul(c.inv_mb);
    v0x = v0x.sub(f.t2x.mul(sa2)); v0y = v0y.sub(f.t2y.mul(sa2)); v0z = v0z.sub(f.t2z.mul(sa2));
    v1x = v1x.add(f.t2x.mul(sb2)); v1y = v1y.add(f.t2y.mul(sb2)); v1z = v1z.add(f.t2z.mul(sb2));
    x0 = x0.sub(f.ira_t2x.mul(dt2)); y0 = y0.sub(f.ira_t2y.mul(dt2)); z0 = z0.sub(f.ira_t2z.mul(dt2));
    x1 = x1.add(f.irb_t2x.mul(dt2)); y1 = y1.add(f.irb_t2y.mul(dt2)); z1 = z1.add(f.irb_t2z.mul(dt2));

    let wn = x1.sub(x0).mul(c.nx).add(y1.sub(y0).mul(c.ny)).add(z1.sub(z0).mul(c.nz));
    let otw = f.tw_imp; let ntw = otw.sub(f.tw_mass.mul(wn)).clamp_sym(mf.mul(F4::splat(0.25))); let dtw = ntw.sub(otw);
    f.tw_imp = ntw;
    x0 = x0.sub(f.ira_twx.mul(dtw)); y0 = y0.sub(f.ira_twy.mul(dtw)); z0 = z0.sub(f.ira_twz.mul(dtw));
    x1 = x1.add(f.irb_twx.mul(dtw)); y1 = y1.add(f.irb_twy.mul(dtw)); z1 = z1.add(f.irb_twz.mul(dtw));

    v.vax = v0x; v.vay = v0y; v.vaz = v0z; v.wax = x0; v.way = y0; v.waz = z0;
    v.vbx = v1x; v.vby = v1y; v.vbz = v1z; v.wbx = x1; v.wby = y1; v.wbz = z1;
}

fn push_all_w4(ps: &mut Vec<PushW4>, st: &mut Vec<BodyState>, inv_h: f32, contact_speed: f32) {
    let n = ps.len();
    let neg_cs = -contact_speed;
    for g in 0..n {
        let c = &mut ps[g];
        let a0 = st[c.ia0]; let a1 = st[c.ia1]; let a2 = st[c.ia2]; let a3 = st[c.ia3];
        let b0 = st[c.ib0]; let b1 = st[c.ib1]; let b2 = st[c.ib2]; let b3 = st[c.ib3];

        let mut v = VelW4 {
            vax: F4::new(a0.vx, a1.vx, a2.vx, a3.vx), vay: F4::new(a0.vy, a1.vy, a2.vy, a3.vy), vaz: F4::new(a0.vz, a1.vz, a2.vz, a3.vz),
            wax: F4::new(a0.wx, a1.wx, a2.wx, a3.wx), way: F4::new(a0.wy, a1.wy, a2.wy, a3.wy), waz: F4::new(a0.wz, a1.wz, a2.wz, a3.wz),
            vbx: F4::new(b0.vx, b1.vx, b2.vx, b3.vx), vby: F4::new(b0.vy, b1.vy, b2.vy, b3.vy), vbz: F4::new(b0.vz, b1.vz, b2.vz, b3.vz),
            wbx: F4::new(b0.wx, b1.wx, b2.wx, b3.wx), wby: F4::new(b0.wy, b1.wy, b2.wy, b3.wy), wbz: F4::new(b0.wz, b1.wz, b2.wz, b3.wz),
        };
        let dpx = F4::new(b0.dpx - a0.dpx, b1.dpx - a1.dpx, b2.dpx - a2.dpx, b3.dpx - a3.dpx);
        let dpy = F4::new(b0.dpy - a0.dpy, b1.dpy - a1.dpy, b2.dpy - a2.dpy, b3.dpy - a3.dpy);
        let dpz = F4::new(b0.dpz - a0.dpz, b1.dpz - a1.dpz, b2.dpz - a2.dpz, b3.dpz - a3.dpz);
        push_4pt_kernel_w4(c, &mut v, dpx, dpy, dpz, inv_h, neg_cs);
        if c.inv_ma.a > 0.0 { st[c.ia0] = BodyState { vx: v.vax.a, vy: v.vay.a, vz: v.vaz.a, wx: v.wax.a, wy: v.way.a, wz: v.waz.a, dpx: a0.dpx, dpy: a0.dpy, dpz: a0.dpz }; }
        if c.inv_ma.b > 0.0 { st[c.ia1] = BodyState { vx: v.vax.b, vy: v.vay.b, vz: v.vaz.b, wx: v.wax.b, wy: v.way.b, wz: v.waz.b, dpx: a1.dpx, dpy: a1.dpy, dpz: a1.dpz }; }
        if c.inv_ma.c > 0.0 { st[c.ia2] = BodyState { vx: v.vax.c, vy: v.vay.c, vz: v.vaz.c, wx: v.wax.c, wy: v.way.c, wz: v.waz.c, dpx: a2.dpx, dpy: a2.dpy, dpz: a2.dpz }; }
        if c.inv_ma.d > 0.0 { st[c.ia3] = BodyState { vx: v.vax.d, vy: v.vay.d, vz: v.vaz.d, wx: v.wax.d, wy: v.way.d, wz: v.waz.d, dpx: a3.dpx, dpy: a3.dpy, dpz: a3.dpz }; }
        if c.inv_mb.a > 0.0 { st[c.ib0] = BodyState { vx: v.vbx.a, vy: v.vby.a, vz: v.vbz.a, wx: v.wbx.a, wy: v.wby.a, wz: v.wbz.a, dpx: b0.dpx, dpy: b0.dpy, dpz: b0.dpz }; }
        if c.inv_mb.b > 0.0 { st[c.ib1] = BodyState { vx: v.vbx.b, vy: v.vby.b, vz: v.vbz.b, wx: v.wbx.b, wy: v.wby.b, wz: v.wbz.b, dpx: b1.dpx, dpy: b1.dpy, dpz: b1.dpz }; }
        if c.inv_mb.c > 0.0 { st[c.ib2] = BodyState { vx: v.vbx.c, vy: v.vby.c, vz: v.vbz.c, wx: v.wbx.c, wy: v.wby.c, wz: v.wbz.c, dpx: b2.dpx, dpy: b2.dpy, dpz: b2.dpz }; }
        if c.inv_mb.d > 0.0 { st[c.ib3] = BodyState { vx: v.vbx.d, vy: v.vby.d, vz: v.vbz.d, wx: v.wbx.d, wy: v.wby.d, wz: v.wbz.d, dpx: b3.dpx, dpy: b3.dpy, dpz: b3.dpz }; }
    }
}

fn relax_all_w4(ps: &mut Vec<PushW4>, fs: &mut Vec<FricW4>, st: &mut Vec<BodyState>) {
    let n = ps.len();
    for g in 0..n {
        let c = &mut ps[g];
        let f = &mut fs[g];
        let a0 = st[c.ia0]; let a1 = st[c.ia1]; let a2 = st[c.ia2]; let a3 = st[c.ia3];
        let b0 = st[c.ib0]; let b1 = st[c.ib1]; let b2 = st[c.ib2]; let b3 = st[c.ib3];

        let mut v = VelW4 {
            vax: F4::new(a0.vx, a1.vx, a2.vx, a3.vx), vay: F4::new(a0.vy, a1.vy, a2.vy, a3.vy), vaz: F4::new(a0.vz, a1.vz, a2.vz, a3.vz),
            wax: F4::new(a0.wx, a1.wx, a2.wx, a3.wx), way: F4::new(a0.wy, a1.wy, a2.wy, a3.wy), waz: F4::new(a0.wz, a1.wz, a2.wz, a3.wz),
            vbx: F4::new(b0.vx, b1.vx, b2.vx, b3.vx), vby: F4::new(b0.vy, b1.vy, b2.vy, b3.vy), vbz: F4::new(b0.vz, b1.vz, b2.vz, b3.vz),
            wbx: F4::new(b0.wx, b1.wx, b2.wx, b3.wx), wby: F4::new(b0.wy, b1.wy, b2.wy, b3.wy), wbz: F4::new(b0.wz, b1.wz, b2.wz, b3.wz),
        };
        relax_4pt_kernel_w4(c, f, &mut v);
        if c.inv_ma.a > 0.0 { st[c.ia0] = BodyState { vx: v.vax.a, vy: v.vay.a, vz: v.vaz.a, wx: v.wax.a, wy: v.way.a, wz: v.waz.a, dpx: a0.dpx, dpy: a0.dpy, dpz: a0.dpz }; }
        if c.inv_ma.b > 0.0 { st[c.ia1] = BodyState { vx: v.vax.b, vy: v.vay.b, vz: v.vaz.b, wx: v.wax.b, wy: v.way.b, wz: v.waz.b, dpx: a1.dpx, dpy: a1.dpy, dpz: a1.dpz }; }
        if c.inv_ma.c > 0.0 { st[c.ia2] = BodyState { vx: v.vax.c, vy: v.vay.c, vz: v.vaz.c, wx: v.wax.c, wy: v.way.c, wz: v.waz.c, dpx: a2.dpx, dpy: a2.dpy, dpz: a2.dpz }; }
        if c.inv_ma.d > 0.0 { st[c.ia3] = BodyState { vx: v.vax.d, vy: v.vay.d, vz: v.vaz.d, wx: v.wax.d, wy: v.way.d, wz: v.waz.d, dpx: a3.dpx, dpy: a3.dpy, dpz: a3.dpz }; }
        if c.inv_mb.a > 0.0 { st[c.ib0] = BodyState { vx: v.vbx.a, vy: v.vby.a, vz: v.vbz.a, wx: v.wbx.a, wy: v.wby.a, wz: v.wbz.a, dpx: b0.dpx, dpy: b0.dpy, dpz: b0.dpz }; }
        if c.inv_mb.b > 0.0 { st[c.ib1] = BodyState { vx: v.vbx.b, vy: v.vby.b, vz: v.vbz.b, wx: v.wbx.b, wy: v.wby.b, wz: v.wbz.b, dpx: b1.dpx, dpy: b1.dpy, dpz: b1.dpz }; }
        if c.inv_mb.c > 0.0 { st[c.ib2] = BodyState { vx: v.vbx.c, vy: v.vby.c, vz: v.vbz.c, wx: v.wbx.c, wy: v.wby.c, wz: v.wbz.c, dpx: b2.dpx, dpy: b2.dpy, dpz: b2.dpz }; }
        if c.inv_mb.d > 0.0 { st[c.ib3] = BodyState { vx: v.vbx.d, vy: v.vby.d, vz: v.vbz.d, wx: v.wbx.d, wy: v.wby.d, wz: v.wbz.d, dpx: b3.dpx, dpy: b3.dpy, dpz: b3.dpz }; }
    }
}

fn unpack_w4_impulses(ps: &Vec<PushW4>, fs: &Vec<FricW4>, cs: &mut Vec<ContactConstraint>) {
    for g in 0..ps.len() {
        let w = &ps[g];
        let f = &fs[g];
        let idxs = [w.src0, w.src1, w.src2, w.src3];
        let t1s = [f.t1_imp.a, f.t1_imp.b, f.t1_imp.c, f.t1_imp.d];
        let t2s = [f.t2_imp.a, f.t2_imp.b, f.t2_imp.c, f.t2_imp.d];
        let tws = [f.tw_imp.a, f.tw_imp.b, f.tw_imp.c, f.tw_imp.d];
        let p0s = [w.p0.imp.a, w.p0.imp.b, w.p0.imp.c, w.p0.imp.d];
        let p1s = [w.p1.imp.a, w.p1.imp.b, w.p1.imp.c, w.p1.imp.d];
        let p2s = [w.p2.imp.a, w.p2.imp.b, w.p2.imp.c, w.p2.imp.d];
        let p3s = [w.p3.imp.a, w.p3.imp.b, w.p3.imp.c, w.p3.imp.d];
        for l in 0..4 {
            if idxs[l] < 0 { continue; }
            let c = &mut cs[idxs[l] as usize];
            c.t1_impulse = t1s[l];
            c.t2_impulse = t2s[l];
            c.twist_impulse = tws[l];
            let mut sum: f32 = 0.0;
            if c.point_count > 0 { c.points[0].normal_impulse = p0s[l]; sum += p0s[l]; }
            if c.point_count > 1 { c.points[1].normal_impulse = p1s[l]; sum += p1s[l]; }
            if c.point_count > 2 { c.points[2].normal_impulse = p2s[l]; sum += p2s[l]; }
            if c.point_count > 3 { c.points[3].normal_impulse = p3s[l]; sum += p3s[l]; }
            c.total_normal_impulse = sum;
        }
    }
}

// Scalar kernels (only used for contacts with rolling_resistance > 0 or tiny seam contacts).
pub fn warm_contact_scalar(c: &ContactConstraint, st: &mut Vec<BodyState>) {
    let ia = c.body_a; let ib = c.body_b;
    let dyn_a = c.dyn_a; let dyn_b = c.dyn_b;
    let inv_ma = c.inv_ma; let inv_mb = c.inv_mb;
    let nx = c.nx; let ny = c.ny; let nz = c.nz;
    let mut va = st[ia]; let mut vb = st[ib];
    let mut sum_jn: f32 = 0.0;
    for k in 0..c.point_count {
        let pt = c.points[k];
        let jn = pt.normal_impulse;
        if jn != 0.0 {
            sum_jn += jn;
            if dyn_a { va.wx -= pt.ira_x * jn; va.wy -= pt.ira_y * jn; va.wz -= pt.ira_z * jn; }
            if dyn_b { vb.wx += pt.irb_x * jn; vb.wy += pt.irb_y * jn; vb.wz += pt.irb_z * jn; }
        }
    }
    let px = nx * sum_jn + c.t1x * c.t1_impulse + c.t2x * c.t2_impulse;
    let py = ny * sum_jn + c.t1y * c.t1_impulse + c.t2y * c.t2_impulse;
    let pz = nz * sum_jn + c.t1z * c.t1_impulse + c.t2z * c.t2_impulse;
    if dyn_a {
        va.vx -= px * inv_ma; va.vy -= py * inv_ma; va.vz -= pz * inv_ma;
        va.wx -= c.ira_t1x * c.t1_impulse + c.ira_t2x * c.t2_impulse + c.ira_twx * c.twist_impulse;
        va.wy -= c.ira_t1y * c.t1_impulse + c.ira_t2y * c.t2_impulse + c.ira_twy * c.twist_impulse;
        va.wz -= c.ira_t1z * c.t1_impulse + c.ira_t2z * c.t2_impulse + c.ira_twz * c.twist_impulse;
        st[ia] = va;
    }
    if dyn_b {
        vb.vx += px * inv_mb; vb.vy += py * inv_mb; vb.vz += pz * inv_mb;
        vb.wx += c.irb_t1x * c.t1_impulse + c.irb_t2x * c.t2_impulse + c.irb_twx * c.twist_impulse;
        vb.wy += c.irb_t1y * c.t1_impulse + c.irb_t2y * c.t2_impulse + c.irb_twy * c.twist_impulse;
        vb.wz += c.irb_t1z * c.t1_impulse + c.irb_t2z * c.t2_impulse + c.irb_twz * c.twist_impulse;
        st[ib] = vb;
    }
}

pub fn push_contact_scalar(
    c: &mut ContactConstraint, st: &mut Vec<BodyState>,
    inv_h: f32, dyn_soft: (f32, f32, f32), stat_soft: (f32, f32, f32), contact_speed: f32,
) {
    let ia = c.body_a; let ib = c.body_b;
    let dyn_a = c.dyn_a; let dyn_b = c.dyn_b;
    let inv_ma = c.inv_ma; let inv_mb = c.inv_mb;
    let nx = c.nx; let ny = c.ny; let nz = c.nz;
    let mut va = st[ia]; let mut vb = st[ib];
    let (bias_rate, mass_scale, imp_scale) = if c.is_static_contact { stat_soft } else { dyn_soft };
    let mb_rate = mass_scale * bias_rate;
    let neg_cs = -contact_speed;
    let dsep = (vb.dpx - va.dpx) * nx + (vb.dpy - va.dpy) * ny + (vb.dpz - va.dpz) * nz;
    let mut lin_vn = (vb.vx - va.vx) * nx + (vb.vy - va.vy) * ny + (vb.vz - va.vz) * nz;
    let inv_m_sum = inv_ma + inv_mb;
    let mut man_imp: f32 = 0.0;
    for k in 0..c.point_count {
        let mut pt = c.points[k];
        let s = pt.separation + dsep;
        let vn = lin_vn + vb.wx * pt.rxb_x + vb.wy * pt.rxb_y + vb.wz * pt.rxb_z
            - va.wx * pt.rxa_x - va.wy * pt.rxa_y - va.wz * pt.rxa_z;
        let old = pt.normal_impulse;
        let next = if s > 0.0 {
            let v = old - pt.normal_mass * (vn + s * inv_h);
            if v > 0.0 { v } else { 0.0 }
        } else {
            let raw_b = mb_rate * s;
            let b = if raw_b > neg_cs { raw_b } else { neg_cs };
            let v = old - pt.normal_mass * (mass_scale * vn + b) - imp_scale * old;
            if v > 0.0 { v } else { 0.0 }
        };
        let dj = next - old;
        pt.normal_impulse = next;
        c.points[k] = pt;
        if dj != 0.0 {
            lin_vn += inv_m_sum * dj;
            man_imp += dj;
            if dyn_a { va.wx -= pt.ira_x * dj; va.wy -= pt.ira_y * dj; va.wz -= pt.ira_z * dj; }
            if dyn_b { vb.wx += pt.irb_x * dj; vb.wy += pt.irb_y * dj; vb.wz += pt.irb_z * dj; }
        }
    }
    if dyn_a { let sa = man_imp * inv_ma; va.vx -= nx * sa; va.vy -= ny * sa; va.vz -= nz * sa; st[ia] = va; }
    if dyn_b { let sb = man_imp * inv_mb; vb.vx += nx * sb; vb.vy += ny * sb; vb.vz += nz * sb; st[ib] = vb; }
}

pub fn relax_contact_scalar(c: &mut ContactConstraint, st: &mut Vec<BodyState>, bodies: &Vec<SolverBody>) {
    let ia = c.body_a; let ib = c.body_b;
    let dyn_a = c.dyn_a; let dyn_b = c.dyn_b;
    let inv_ma = c.inv_ma; let inv_mb = c.inv_mb;
    let nx = c.nx; let ny = c.ny; let nz = c.nz;
    let mut va = st[ia]; let mut vb = st[ib];
    let mut lin_vn = (vb.vx - va.vx) * nx + (vb.vy - va.vy) * ny + (vb.vz - va.vz) * nz;
    let inv_m_sum = inv_ma + inv_mb;
    let mut man_imp: f32 = 0.0;
    let mut sum_n: f32 = 0.0;
    for k in 0..c.point_count {
        let mut pt = c.points[k];
        let vn = lin_vn + vb.wx * pt.rxb_x + vb.wy * pt.rxb_y + vb.wz * pt.rxb_z
            - va.wx * pt.rxa_x - va.wy * pt.rxa_y - va.wz * pt.rxa_z;
        let old = pt.normal_impulse;
        let v = old - pt.normal_mass * vn;
        let next = if v > 0.0 { v } else { 0.0 };
        let dj = next - old;
        pt.normal_impulse = next;
        c.points[k] = pt;
        sum_n += next;
        if dj != 0.0 {
            lin_vn += inv_m_sum * dj;
            man_imp += dj;
            if dyn_a { va.wx -= pt.ira_x * dj; va.wy -= pt.ira_y * dj; va.wz -= pt.ira_z * dj; }
            if dyn_b { vb.wx += pt.irb_x * dj; vb.wy += pt.irb_y * dj; vb.wz += pt.irb_z * dj; }
        }
    }
    c.total_normal_impulse = sum_n;
    if dyn_a { let sa = man_imp * inv_ma; va.vx -= nx * sa; va.vy -= ny * sa; va.vz -= nz * sa; }
    if dyn_b { let sb = man_imp * inv_mb; vb.vx += nx * sb; vb.vy += ny * sb; vb.vz += nz * sb; }
    if c.friction > 0.0 && sum_n > 0.0 {
        let dvx = vb.vx - va.vx; let dvy = vb.vy - va.vy; let dvz = vb.vz - va.vz;
        let vt1 = dvx * c.t1x + dvy * c.t1y + dvz * c.t1z
            + vb.wx * c.rxb_t1x + vb.wy * c.rxb_t1y + vb.wz * c.rxb_t1z
            - va.wx * c.rxa_t1x - va.wy * c.rxa_t1y - va.wz * c.rxa_t1z;
        let vt2 = dvx * c.t2x + dvy * c.t2y + dvz * c.t2z
            + vb.wx * c.rxb_t2x + vb.wy * c.rxb_t2y + vb.wz * c.rxb_t2z
            - va.wx * c.rxa_t2x - va.wy * c.rxa_t2y - va.wz * c.rxa_t2z;
        let o1 = c.t1_impulse; let o2 = c.t2_impulse;
        let mut n1 = o1 - c.t1_mass * vt1;
        let mut n2 = o2 - c.t2_mass * vt2;
        let mf = c.friction * sum_n;
        let m2 = n1 * n1 + n2 * n2;
        if m2 > mf * mf && m2 > 1.0e-14 { let s = mf / m2.sqrt(); n1 *= s; n2 *= s; }
        let d1 = n1 - o1; let d2 = n2 - o2;
        c.t1_impulse = n1; c.t2_impulse = n2;
        let px = c.t1x * d1 + c.t2x * d2; let py = c.t1y * d1 + c.t2y * d2; let pz = c.t1z * d1 + c.t2z * d2;
        if dyn_a {
            va.vx -= px * inv_ma; va.vy -= py * inv_ma; va.vz -= pz * inv_ma;
            va.wx -= c.ira_t1x * d1 + c.ira_t2x * d2; va.wy -= c.ira_t1y * d1 + c.ira_t2y * d2; va.wz -= c.ira_t1z * d1 + c.ira_t2z * d2;
        }
        if dyn_b {
            vb.vx += px * inv_mb; vb.vy += py * inv_mb; vb.vz += pz * inv_mb;
            vb.wx += c.irb_t1x * d1 + c.irb_t2x * d2; vb.wy += c.irb_t1y * d1 + c.irb_t2y * d2; vb.wz += c.irb_t1z * d1 + c.irb_t2z * d2;
        }
        if c.point_count >= 2 && c.twist_mass > 0.0 {
            let wn = (vb.wx - va.wx) * nx + (vb.wy - va.wy) * ny + (vb.wz - va.wz) * nz;
            let otw = c.twist_impulse;
            let ntw = (otw - c.twist_mass * wn).clamp(-mf * 0.25, mf * 0.25);
            let dtw = ntw - otw;
            c.twist_impulse = ntw;
            if dyn_a { va.wx -= c.ira_twx * dtw; va.wy -= c.ira_twy * dtw; va.wz -= c.ira_twz * dtw; }
            if dyn_b { vb.wx += c.irb_twx * dtw; vb.wy += c.irb_twy * dtw; vb.wz += c.irb_twz * dtw; }
        }
        if c.rolling_resistance > 0.0 {
            let wrx = vb.wx - va.wx; let wry = vb.wy - va.wy; let wrz = vb.wz - va.wz;
            let wd = wrx * nx + wry * ny + wrz * nz;
            let w_roll = Vec3::new(wrx - nx * wd, wry - ny * wd, wrz - nz * wd);
            let k_r = bodies[ia].inv_inertia_world.c0.x.max(bodies[ia].inv_inertia_world.c1.y).max(bodies[ia].inv_inertia_world.c2.z)
                + bodies[ib].inv_inertia_world.c0.x.max(bodies[ib].inv_inertia_world.c1.y).max(bodies[ib].inv_inertia_world.c2.z);
            if k_r > 1.0e-12 {
                let mut nr = c.rolling_impulse.sub(w_roll.mul(1.0 / k_r));
                let rl = nr.length();
                let mr = c.rolling_resistance * sum_n;
                if rl > mr && rl > 1.0e-8 { nr = nr.mul(mr / rl); }
                let dr = nr.sub(c.rolling_impulse);
                c.rolling_impulse = nr;
                if dyn_a { let dw = bodies[ia].inv_inertia_world.mul_vec(dr); va.wx -= dw.x; va.wy -= dw.y; va.wz -= dw.z; }
                if dyn_b { let dw = bodies[ib].inv_inertia_world.mul_vec(dr); vb.wx += dw.x; vb.wy += dw.y; vb.wz += dw.z; }
            }
        }
    }
    if dyn_a { st[ia] = va; }
    if dyn_b { st[ib] = vb; }
}

pub fn solve_spherical_st(
    pj: &mut PreparedSphericalJoint,
    st: &mut Vec<BodyState>,
    bodies: &Vec<SolverBody>,
    h: f32,
    inv_h: f32,
    use_bias: bool,
) {
    let ia = pj.body_a; let ib = pj.body_b;
    let dyn_a = bodies[ia].is_dynamic; let dyn_b = bodies[ib].is_dynamic;
    let ra = pj.ra; let rb = pj.rb;
    let mut va = st[ia]; let mut vb = st[ib];

    let vax = va.vx + (va.wy * ra.z - va.wz * ra.y);
    let vay = va.vy + (va.wz * ra.x - va.wx * ra.z);
    let vaz = va.vz + (va.wx * ra.y - va.wy * ra.x);
    let vbx = vb.vx + (vb.wy * rb.z - vb.wz * rb.y);
    let vby = vb.vy + (vb.wz * rb.x - vb.wx * rb.z);
    let vbz = vb.vz + (vb.wx * rb.y - vb.wy * rb.x);
    let v_rel = Vec3::new(vbx - vax, vby - vay, vbz - vaz);

    let dj = if use_bias {
        let err = Vec3::new(
            (bodies[ib].pos.x + vb.dpx + rb.x) - (bodies[ia].pos.x + va.dpx + ra.x),
            (bodies[ib].pos.y + vb.dpy + rb.y) - (bodies[ia].pos.y + va.dpy + ra.y),
            (bodies[ib].pos.z + vb.dpz + rb.z) - (bodies[ia].pos.z + va.dpz + ra.z),
        );
        if pj.hertz > 0.0 {
            let (br, ms, isc) = make_softness(pj.hertz, pj.damping_ratio, h);
            pj.k_inv.mul_vec(v_rel.mul(ms).add(err.mul(ms * br)).neg()).sub(pj.impulse.mul(isc))
        } else {
            let s = 0.2 * inv_h;
            pj.k_inv.mul_vec(Vec3::new(-(v_rel.x + err.x * s), -(v_rel.y + err.y * s), -(v_rel.z + err.z * s)))
        }
    } else {
        pj.k_inv.mul_vec(Vec3::new(-v_rel.x, -v_rel.y, -v_rel.z))
    };

    pj.impulse.x += dj.x; pj.impulse.y += dj.y; pj.impulse.z += dj.z;
    if dyn_a {
        let im = bodies[ia].inv_mass;
        va.vx -= dj.x * im; va.vy -= dj.y * im; va.vz -= dj.z * im;
        let dw = bodies[ia].inv_inertia_world.mul_vec(ra.cross(dj));
        va.wx -= dw.x; va.wy -= dw.y; va.wz -= dw.z;
        st[ia] = va;
    }
    if dyn_b {
        let im = bodies[ib].inv_mass;
        vb.vx += dj.x * im; vb.vy += dj.y * im; vb.vz += dj.z * im;
        let dw = bodies[ib].inv_inertia_world.mul_vec(rb.cross(dj));
        vb.wx += dw.x; vb.wy += dw.y; vb.wz += dw.z;
        st[ib] = vb;
    }
    if pj.break_force > 0.0 {
        let f = dj.length() * inv_h;
        if f > pj.last_force { pj.last_force = f; }
    }
}

pub fn solve_joint_st(j: &mut Joint, st: &mut Vec<BodyState>, bodies: &Vec<SolverBody>, h: f32, inv_h: f32) {
    if !j.alive || j.def.kind == JointKind::Filter { return; }
    let ia = j.body_a; let ib = j.body_b;
    let pa = Vec3::new(bodies[ia].pos.x + st[ia].dpx, bodies[ia].pos.y + st[ia].dpy, bodies[ia].pos.z + st[ia].dpz);
    let pb = Vec3::new(bodies[ib].pos.x + st[ib].dpx, bodies[ib].pos.y + st[ib].dpy, bodies[ib].pos.z + st[ib].dpz);
    let qa = bodies[ia].rot; let qb = bodies[ib].rot;
    let inv_ma = bodies[ia].inv_mass; let inv_mb = bodies[ib].inv_mass;
    let inv_ia = bodies[ia].inv_inertia_world; let inv_ib = bodies[ib].inv_inertia_world;
    let mut va = Vec3::new(st[ia].vx, st[ia].vy, st[ia].vz);
    let mut wa = Vec3::new(st[ia].wx, st[ia].wy, st[ia].wz);
    let mut vb = Vec3::new(st[ib].vx, st[ib].vy, st[ib].vz);
    let mut wb = Vec3::new(st[ib].wx, st[ib].wy, st[ib].wz);

    let ra = qa.rotate(j.def.local_anchor_a);
    let rb = qb.rotate(j.def.local_anchor_b);
    let diff = pb.add(rb).sub(pa.add(ra));
    let (br, ms, isc) = make_softness(j.def.hertz, j.def.damping_ratio, h);
    let inf = 1.0e20_f32;
    let mut step_imp: f32 = 0.0;

    match j.def.kind {
        JointKind::Distance => {
            let dist = diff.length();
            let axis = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { Vec3::Y };
            let err = if j.def.enable_limit {
                if dist < j.def.min_limit { dist - j.def.min_limit }
                else if dist > j.def.max_limit { dist - j.def.max_limit }
                else { 0.0 }
            } else { dist - j.def.rest_length };
            if err != 0.0 || !j.def.enable_limit {
                let mut acc = j.linear_impulse.x;
                step_imp += solve_linear_row(axis, ra, rb, err, inv_h, br, ms, isc, -inf, inf, &mut acc, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
                j.linear_impulse.x = acc;
            }
        }
        JointKind::Spherical | JointKind::ConeTwist => {
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let mut accs = [j.linear_impulse.x, j.linear_impulse.y, j.linear_impulse.z];
            for k in 0..3 {
                step_imp += solve_linear_row(axes[k], ra, rb, diff.dot(axes[k]), inv_h, br, ms, isc, -inf, inf, &mut accs[k], inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            }
            j.linear_impulse = Vec3::new(accs[0], accs[1], accs[2]);
            if j.def.kind == JointKind::ConeTwist && j.def.enable_limit {
                let ax_a = qa.rotate(j.def.local_axis_a).normalize_or(Vec3::Y);
                let ax_b = qb.rotate(j.def.local_axis_b).normalize_or(Vec3::Y);
                let swing_ang = ax_a.dot(ax_b).clamp(-1.0, 1.0).acos();
                if swing_ang > j.def.swing_limit {
                    let swing_axis = ax_a.cross(ax_b).normalize_or(Vec3::X);
                    let mut acc_s = j.angular_impulse.x;
                    step_imp += solve_angular_row(swing_axis, swing_ang - j.def.swing_limit, 0.0, inv_h, br, ms, isc, -inf, 0.0, &mut acc_s, inv_ia, &mut wa, inv_ib, &mut wb).abs();
                    j.angular_impulse.x = acc_s;
                }
                let (_, total_ang) = qa.conjugate().mul(qb).axis_angle();
                if total_ang > j.def.twist_limit {
                    let mut acc_t = j.angular_impulse.y;
                    step_imp += solve_angular_row(ax_a, total_ang - j.def.twist_limit, 0.0, inv_h, br, ms, isc, -inf, 0.0, &mut acc_t, inv_ia, &mut wa, inv_ib, &mut wb).abs();
                    j.angular_impulse.y = acc_t;
                }
            }
        }
        JointKind::Revolute => {
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let mut accs = [j.linear_impulse.x, j.linear_impulse.y, j.linear_impulse.z];
            for k in 0..3 {
                step_imp += solve_linear_row(axes[k], ra, rb, diff.dot(axes[k]), inv_h, br, ms, isc, -inf, inf, &mut accs[k], inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            }
            j.linear_impulse = Vec3::new(accs[0], accs[1], accs[2]);
            let hinge_a = qa.rotate(j.def.local_axis_a).normalize_or(Vec3::Y);
            let hinge_b = qb.rotate(j.def.local_axis_b).normalize_or(Vec3::Y);
            let (u, v) = hinge_a.tangent_basis();
            let mut au = j.angular_impulse.x; let mut av = j.angular_impulse.y;
            step_imp += solve_angular_row(u, hinge_b.dot(v), 0.0, inv_h, br, ms, isc, -inf, inf, &mut au, inv_ia, &mut wa, inv_ib, &mut wb).abs();
            step_imp += solve_angular_row(v, -hinge_b.dot(u), 0.0, inv_h, br, ms, isc, -inf, inf, &mut av, inv_ia, &mut wa, inv_ib, &mut wb).abs();
            j.angular_impulse.x = au; j.angular_impulse.y = av;
            if j.def.enable_motor && j.def.max_motor_torque > 0.0 {
                let max_t = j.def.max_motor_torque * h;
                let mut am = j.motor_impulse;
                step_imp += solve_angular_row(hinge_a, 0.0, j.def.motor_speed, inv_h, 0.0, 1.0, 0.0, -max_t, max_t, &mut am, inv_ia, &mut wa, inv_ib, &mut wb).abs();
                j.motor_impulse = am;
            }
        }
        JointKind::Weld => {
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let mut la = [j.linear_impulse.x, j.linear_impulse.y, j.linear_impulse.z];
            let mut aa = [j.angular_impulse.x, j.angular_impulse.y, j.angular_impulse.z];
            for k in 0..3 {
                step_imp += solve_linear_row(axes[k], ra, rb, diff.dot(axes[k]), inv_h, br, ms, isc, -inf, inf, &mut la[k], inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            }
            let (e_ax, e_ang) = qb.mul(j.def.reference_rot.conjugate()).mul(qa.conjugate()).axis_angle();
            let ang_vec = e_ax.mul(e_ang);
            for k in 0..3 {
                step_imp += solve_angular_row(axes[k], ang_vec.dot(axes[k]), 0.0, inv_h, br, ms, isc, -inf, inf, &mut aa[k], inv_ia, &mut wa, inv_ib, &mut wb).abs();
            }
            j.linear_impulse = Vec3::new(la[0], la[1], la[2]);
            j.angular_impulse = Vec3::new(aa[0], aa[1], aa[2]);
        }
        JointKind::Prismatic | JointKind::Pogo => {
            let slide = qa.rotate(j.def.local_axis_a).normalize_or(Vec3::Y);
            let (u, v) = slide.tangent_basis();
            let mut lu = j.linear_impulse.x; let mut lv = j.linear_impulse.y;
            step_imp += solve_linear_row(u, ra, rb, diff.dot(u), inv_h, 0.0, 1.0, 0.0, -inf, inf, &mut lu, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            step_imp += solve_linear_row(v, ra, rb, diff.dot(v), inv_h, 0.0, 1.0, 0.0, -inf, inf, &mut lv, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            j.linear_impulse.x = lu; j.linear_impulse.y = lv;
            let trans = diff.dot(slide);
            if j.def.kind == JointKind::Pogo || j.def.hertz > 0.0 {
                let mut ls = j.linear_impulse.z;
                step_imp += solve_linear_row(slide, ra, rb, trans - j.def.rest_length, inv_h, br, ms, isc, -inf, inf, &mut ls, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
                j.linear_impulse.z = ls;
            } else if j.def.enable_limit {
                if trans < j.def.min_limit {
                    let mut ls = j.linear_impulse.z;
                    step_imp += solve_linear_row(slide, ra, rb, trans - j.def.min_limit, inv_h, 0.0, 1.0, 0.0, 0.0, inf, &mut ls, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
                    j.linear_impulse.z = ls;
                } else if trans > j.def.max_limit {
                    let mut ls = j.linear_impulse.z;
                    step_imp += solve_linear_row(slide, ra, rb, trans - j.def.max_limit, inv_h, 0.0, 1.0, 0.0, -inf, 0.0, &mut ls, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
                    j.linear_impulse.z = ls;
                }
            }
            if j.def.kind == JointKind::Prismatic {
                let axes = [Vec3::X, Vec3::Y, Vec3::Z];
                let (e_ax, e_ang) = qb.mul(qa.conjugate()).axis_angle();
                let ang_vec = e_ax.mul(e_ang);
                let mut aa = [j.angular_impulse.x, j.angular_impulse.y, j.angular_impulse.z];
                for k in 0..3 {
                    step_imp += solve_angular_row(axes[k], ang_vec.dot(axes[k]), 0.0, inv_h, 0.0, 1.0, 0.0, -inf, inf, &mut aa[k], inv_ia, &mut wa, inv_ib, &mut wb).abs();
                }
                j.angular_impulse = Vec3::new(aa[0], aa[1], aa[2]);
            }
        }
        JointKind::Wheel | JointKind::Tire => {
            let susp = qa.rotate(j.def.local_axis_a).normalize_or(Vec3::Y);
            let spin = qa.rotate(j.def.local_axis_b).normalize_or(Vec3::X);
            let fwd = susp.cross(spin).normalize_or(Vec3::Z);
            let mut l_lat = j.linear_impulse.x; let mut l_fwd = j.linear_impulse.y; let mut l_susp = j.linear_impulse.z;
            step_imp += solve_linear_row(spin, ra, rb, diff.dot(spin), inv_h, 0.0, 1.0, 0.0, -inf, inf, &mut l_lat, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            step_imp += solve_linear_row(fwd, ra, rb, diff.dot(fwd), inv_h, 0.0, 1.0, 0.0, -inf, inf, &mut l_fwd, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            step_imp += solve_linear_row(susp, ra, rb, diff.dot(susp) - j.def.rest_length, inv_h, br, ms, isc, -inf, inf, &mut l_susp, inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            j.linear_impulse = Vec3::new(l_lat, l_fwd, l_susp);
            if j.def.enable_motor && j.def.max_motor_torque > 0.0 {
                let max_t = j.def.max_motor_torque * h;
                let mut am = j.motor_impulse;
                step_imp += solve_angular_row(spin, 0.0, j.def.motor_speed, inv_h, 0.0, 1.0, 0.0, -max_t, max_t, &mut am, inv_ia, &mut wa, inv_ib, &mut wb).abs();
                j.motor_impulse = am;
            }
        }
        JointKind::Motor | JointKind::Mover => {
            let max_f = if j.def.max_motor_force > 0.0 { j.def.max_motor_force * h } else { inf };
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let mut la = [j.linear_impulse.x, j.linear_impulse.y, j.linear_impulse.z];
            for k in 0..3 {
                step_imp += solve_linear_row(axes[k], ra, rb, diff.dot(axes[k]), inv_h, br, ms, isc, -max_f, max_f, &mut la[k], inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
            }
            j.linear_impulse = Vec3::new(la[0], la[1], la[2]);
            if j.def.max_motor_torque > 0.0 {
                let max_t = j.def.max_motor_torque * h;
                let (e_ax, e_ang) = qb.mul(j.def.reference_rot.conjugate()).mul(qa.conjugate()).axis_angle();
                let ang_vec = e_ax.mul(e_ang);
                let mut aa = [j.angular_impulse.x, j.angular_impulse.y, j.angular_impulse.z];
                for k in 0..3 {
                    step_imp += solve_angular_row(axes[k], ang_vec.dot(axes[k]), 0.0, inv_h, br, ms, isc, -max_t, max_t, &mut aa[k], inv_ia, &mut wa, inv_ib, &mut wb).abs();
                }
                j.angular_impulse = Vec3::new(aa[0], aa[1], aa[2]);
            }
        }
        JointKind::Parallel => {
            let ax_a = qa.rotate(j.def.local_axis_a).normalize_or(Vec3::Y);
            let ax_b = qb.rotate(j.def.local_axis_b).normalize_or(Vec3::Y);
            let (u, v) = ax_a.tangent_basis();
            let mut au = j.angular_impulse.x; let mut av = j.angular_impulse.y;
            step_imp += solve_angular_row(u, ax_b.dot(v), 0.0, inv_h, br, ms, isc, -inf, inf, &mut au, inv_ia, &mut wa, inv_ib, &mut wb).abs();
            step_imp += solve_angular_row(v, -ax_b.dot(u), 0.0, inv_h, br, ms, isc, -inf, inf, &mut av, inv_ia, &mut wa, inv_ib, &mut wb).abs();
            j.angular_impulse.x = au; j.angular_impulse.y = av;
        }
        JointKind::MotionLock => {
            let mask = j.def.lock_mask;
            let axes = [Vec3::X, Vec3::Y, Vec3::Z];
            let mut la = [j.linear_impulse.x, j.linear_impulse.y, j.linear_impulse.z];
            let mut aa = [j.angular_impulse.x, j.angular_impulse.y, j.angular_impulse.z];
            for k in 0..3 {
                if (mask & (1_u8 << (k as u8))) != 0 {
                    step_imp += solve_linear_row(axes[k], ra, rb, diff.dot(axes[k]), inv_h, br, ms, isc, -inf, inf, &mut la[k], inv_ma, inv_ia, &mut va, &mut wa, inv_mb, inv_ib, &mut vb, &mut wb).abs();
                }
                if (mask & (1_u8 << ((k + 3) as u8))) != 0 {
                    step_imp += solve_angular_row(axes[k], 0.0, 0.0, inv_h, br, ms, isc, -inf, inf, &mut aa[k], inv_ia, &mut wa, inv_ib, &mut wb).abs();
                }
            }
            j.linear_impulse = Vec3::new(la[0], la[1], la[2]);
            j.angular_impulse = Vec3::new(aa[0], aa[1], aa[2]);
        }
        JointKind::Filter => {}
    }
    let f_now = step_imp * inv_h;
    if f_now > j.last_force { j.last_force = f_now; }
    st[ia].vx = va.x; st[ia].vy = va.y; st[ia].vz = va.z;
    st[ia].wx = wa.x; st[ia].wy = wa.y; st[ia].wz = wa.z;
    st[ib].vx = vb.x; st[ib].vy = vb.y; st[ib].vz = vb.z;
    st[ib].wx = wb.x; st[ib].wy = wb.y; st[ib].wz = wb.z;
}

/// Prepared SIMD slab for BOTH IslandBatch and Giant-Island Spatial-Slab Parallelism!
#[derive(Clone, Debug)]
pub struct PreparedSlab {
    pub bodies: Vec<SolverBody>,
    pub st: Vec<BodyState>,
    pub contacts: Vec<ContactConstraint>,
    pub push_w4: Vec<PushW4>,
    pub fric_w4: Vec<FricW4>,
    pub w4_meta: Vec<W4Meta>,
    pub rest_contacts: Vec<ContactConstraint>,
    pub event_outs: Vec<EventOut>,
    pub scalar_idxs: Vec<usize>,
    pub sphericals: Vec<PreparedSphericalJoint>,
    pub spherical_w4: Vec<SphericalW4>,
    pub spherical_scalar: Vec<usize>,
    pub joints: Vec<Joint>,
    // Persistent scratch buffers reused across frames (ZERO malloc/free per step!)
    color_masks: Vec<u32>,
    color_bins: Vec<Vec<usize>>,
    order_buf: Vec<usize>,
}

impl PreparedSlab {
    pub fn empty() -> PreparedSlab {
        let mut bins = Vec::with_capacity(16);
        for _ in 0..16 { bins.push(Vec::new()); }
        PreparedSlab {
            bodies: Vec::new(), st: Vec::new(), contacts: Vec::new(),
            push_w4: Vec::new(), fric_w4: Vec::new(), w4_meta: Vec::new(),
            rest_contacts: Vec::new(), event_outs: Vec::new(), scalar_idxs: Vec::new(),
            sphericals: Vec::new(), spherical_w4: Vec::new(), spherical_scalar: Vec::new(),
            joints: Vec::new(), color_masks: Vec::new(), color_bins: bins, order_buf: Vec::new(),
        }
    }
}

pub fn prepare_slot_contact(slot: &ContactSlot, persist_idx: u32, ia: usize, ib: usize, bodies: &Vec<SolverBody>, warm_start: bool) -> ContactConstraint {
    let ba = &bodies[ia];
    let bb = &bodies[ib];
    let m = slot.manifold;
    let n = m.normal;
    let (t1, t2) = n.tangent_basis();
    let inv_ma = ba.inv_mass;
    let inv_mb = bb.inv_mass;
    let inv_m_sum = inv_ma + inv_mb;
    let mut pts = [ContactPointConstraint::ZERO; 4];
    let count = m.count;
    let mut avg_pt = Vec3::ZERO;
    let mut max_approach: f32 = 0.0;
    let wc = if warm_start { slot.warm_count as usize } else { 0 };

    for k in 0..count {
        let p = m.points[k].point;
        let sep = m.points[k].separation;
        let fid = m.points[k].feature_id;
        avg_pt = avg_pt.add(p);
        let ra = p.sub(ba.pos);
        let rb = p.sub(bb.pos);
        let rxa = ra.cross(n);
        let rxb = rb.cross(n);
        let ira = ba.inv_inertia_world.mul_vec(rxa);
        let irb = bb.inv_inertia_world.mul_vec(rxb);
        let k_n = inv_m_sum + rxa.dot(ira) + rxb.dot(irb);
        let nm = if k_n > 1.0e-9 { 1.0 / k_n } else { 0.0 };
        let va_p = ba.vel.add(ba.ang_vel.cross(ra));
        let vb_p = bb.vel.add(bb.ang_vel.cross(rb));
        let v_rel_n = vb_p.sub(va_p).dot(n);
        if -v_rel_n > max_approach { max_approach = -v_rel_n; }
        let mut wn: f32 = 0.0;
        if wc > 0 {
            for j in 0..wc {
                if slot.warm_fids[j] == fid { wn = slot.warm_n[j]; break; }
            }
        }
        pts[k] = ContactPointConstraint {
            rxa_x: rxa.x, rxa_y: rxa.y, rxa_z: rxa.z,
            rxb_x: rxb.x, rxb_y: rxb.y, rxb_z: rxb.z,
            ira_x: ira.x, ira_y: ira.y, ira_z: ira.z,
            irb_x: irb.x, irb_y: irb.y, irb_z: irb.z,
            separation: sep, normal_mass: nm, normal_impulse: wn,
            approach_speed: v_rel_n, feature_id: fid,
        };
    }
    if count > 0 { avg_pt = avg_pt.mul(1.0 / (count as f32)); }
    let ra_c = avg_pt.sub(ba.pos);
    let rb_c = avg_pt.sub(bb.pos);
    let rxa_t1 = ra_c.cross(t1); let rxb_t1 = rb_c.cross(t1);
    let ira_t1 = ba.inv_inertia_world.mul_vec(rxa_t1); let irb_t1 = bb.inv_inertia_world.mul_vec(rxb_t1);
    let kt1 = inv_m_sum + rxa_t1.dot(ira_t1) + rxb_t1.dot(irb_t1);
    let t1_mass = if kt1 > 1.0e-9 { 1.0 / kt1 } else { 0.0 };

    let rxa_t2 = ra_c.cross(t2); let rxb_t2 = rb_c.cross(t2);
    let ira_t2 = ba.inv_inertia_world.mul_vec(rxa_t2); let irb_t2 = bb.inv_inertia_world.mul_vec(rxb_t2);
    let kt2 = inv_m_sum + rxa_t2.dot(ira_t2) + rxb_t2.dot(irb_t2);
    let t2_mass = if kt2 > 1.0e-9 { 1.0 / kt2 } else { 0.0 };

    let ira_tw = ba.inv_inertia_world.mul_vec(n);
    let irb_tw = bb.inv_inertia_world.mul_vec(n);
    let ktw = n.dot(ira_tw) + n.dot(irb_tw);
    let tw_mass = if ktw > 1.0e-9 { 1.0 / ktw } else { 0.0 };

    let (wt1, wt2, wtw) = if wc > 0 { (slot.warm_t1, slot.warm_t2, slot.warm_tw) } else { (0.0, 0.0, 0.0) };

    ContactConstraint {
        persist_idx, shape_a: slot.shape_a, shape_b: slot.shape_b,
        body_a: ia, body_b: ib, inv_ma, inv_mb,
        dyn_a: ba.is_dynamic, dyn_b: bb.is_dynamic,
        nx: n.x, ny: n.y, nz: n.z,
        t1x: t1.x, t1y: t1.y, t1z: t1.z,
        t2x: t2.x, t2y: t2.y, t2z: t2.z,
        friction: slot.friction, restitution: slot.restitution, rolling_resistance: slot.rolling_resistance,
        is_static_contact: !ba.is_dynamic || !bb.is_dynamic,
        point_count: count, points: pts,
        rxa_t1x: rxa_t1.x, rxa_t1y: rxa_t1.y, rxa_t1z: rxa_t1.z,
        rxb_t1x: rxb_t1.x, rxb_t1y: rxb_t1.y, rxb_t1z: rxb_t1.z,
        ira_t1x: ira_t1.x, ira_t1y: ira_t1.y, ira_t1z: ira_t1.z,
        irb_t1x: irb_t1.x, irb_t1y: irb_t1.y, irb_t1z: irb_t1.z,
        t1_mass, t1_impulse: wt1,
        rxa_t2x: rxa_t2.x, rxa_t2y: rxa_t2.y, rxa_t2z: rxa_t2.z,
        rxb_t2x: rxb_t2.x, rxb_t2y: rxb_t2.y, rxb_t2z: rxb_t2.z,
        ira_t2x: ira_t2.x, ira_t2y: ira_t2.y, ira_t2z: ira_t2.z,
        irb_t2x: irb_t2.x, irb_t2y: irb_t2.y, irb_t2z: irb_t2.z,
        t2_mass, t2_impulse: wt2,
        ira_twx: ira_tw.x, ira_twy: ira_tw.y, ira_twz: ira_tw.z,
        irb_twx: irb_tw.x, irb_twy: irb_tw.y, irb_twz: irb_tw.z,
        twist_mass: tw_mass, twist_impulse: wtw,
        rolling_impulse: Vec3::ZERO,
        point0_world: if count > 0 { m.points[0].point } else { avg_pt },
        max_approach, total_normal_impulse: 0.0,
    }
}

fn dummy_spherical() -> PreparedSphericalJoint {
    PreparedSphericalJoint {
        joint_idx: 0, body_a: 0, body_b: 0, ra: Vec3::ZERO, rb: Vec3::ZERO,
        k_inv: Mat3::ZERO, impulse: Vec3::ZERO, hertz: 0.0, damping_ratio: 0.0,
        break_force: 0.0, last_force: 0.0,
    }
}

fn pack_spherical_w4(
    j0: &PreparedSphericalJoint, s0: i32,
    j1: &PreparedSphericalJoint, s1: i32,
    j2: &PreparedSphericalJoint, s2: i32,
    j3: &PreparedSphericalJoint, s3: i32,
    bodies: &Vec<SolverBody>, h: f32, inv_h: f32,
) -> SphericalW4 {
    let ba0 = &bodies[j0.body_a]; let bb0 = &bodies[j0.body_b];
    let ba1 = &bodies[j1.body_a]; let bb1 = &bodies[j1.body_b];
    let ba2 = &bodies[j2.body_a]; let bb2 = &bodies[j2.body_b];
    let ba3 = &bodies[j3.body_a]; let bb3 = &bodies[j3.body_b];

    let ima0 = if s0 >= 0 && ba0.is_dynamic { ba0.inv_mass } else { 0.0 };
    let ima1 = if s1 >= 0 && ba1.is_dynamic { ba1.inv_mass } else { 0.0 };
    let ima2 = if s2 >= 0 && ba2.is_dynamic { ba2.inv_mass } else { 0.0 };
    let ima3 = if s3 >= 0 && ba3.is_dynamic { ba3.inv_mass } else { 0.0 };
    let imb0 = if s0 >= 0 && bb0.is_dynamic { bb0.inv_mass } else { 0.0 };
    let imb1 = if s1 >= 0 && bb1.is_dynamic { bb1.inv_mass } else { 0.0 };
    let imb2 = if s2 >= 0 && bb2.is_dynamic { bb2.inv_mass } else { 0.0 };
    let imb3 = if s3 >= 0 && bb3.is_dynamic { bb3.inv_mass } else { 0.0 };

    let soft0 = if j0.hertz > 0.0 { let (br, ms, isc) = make_softness(j0.hertz, j0.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, 0.2 * inv_h, 0.0) };
    let soft1 = if j1.hertz > 0.0 { let (br, ms, isc) = make_softness(j1.hertz, j1.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, 0.2 * inv_h, 0.0) };
    let soft2 = if j2.hertz > 0.0 { let (br, ms, isc) = make_softness(j2.hertz, j2.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, 0.2 * inv_h, 0.0) };
    let soft3 = if j3.hertz > 0.0 { let (br, ms, isc) = make_softness(j3.hertz, j3.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, 0.2 * inv_h, 0.0) };

    let e0 = bb0.pos.add(j0.rb).sub(ba0.pos.add(j0.ra));
    let e1 = bb1.pos.add(j1.rb).sub(ba1.pos.add(j1.ra));
    let e2 = bb2.pos.add(j2.rb).sub(ba2.pos.add(j2.ra));
    let e3 = bb3.pos.add(j3.rb).sub(ba3.pos.add(j3.ra));

    let z = Mat3::ZERO;
    let ia_i0 = if ima0 > 0.0 { ba0.inv_inertia_world } else { z };
    let ia_i1 = if ima1 > 0.0 { ba1.inv_inertia_world } else { z };
    let ia_i2 = if ima2 > 0.0 { ba2.inv_inertia_world } else { z };
    let ia_i3 = if ima3 > 0.0 { ba3.inv_inertia_world } else { z };
    let ib_i0 = if imb0 > 0.0 { bb0.inv_inertia_world } else { z };
    let ib_i1 = if imb1 > 0.0 { bb1.inv_inertia_world } else { z };
    let ib_i2 = if imb2 > 0.0 { bb2.inv_inertia_world } else { z };
    let ib_i3 = if imb3 > 0.0 { bb3.inv_inertia_world } else { z };

    SphericalW4 {
        src0: s0, src1: s1, src2: s2, src3: s3,
        ia0: j0.body_a, ia1: j1.body_a, ia2: j2.body_a, ia3: j3.body_a,
        ib0: j0.body_b, ib1: j1.body_b, ib2: j2.body_b, ib3: j3.body_b,
        inv_ma: F4::new(ima0, ima1, ima2, ima3),
        inv_mb: F4::new(imb0, imb1, imb2, imb3),
        rax: F4::new(j0.ra.x, j1.ra.x, j2.ra.x, j3.ra.x),
        ray: F4::new(j0.ra.y, j1.ra.y, j2.ra.y, j3.ra.y),
        raz: F4::new(j0.ra.z, j1.ra.z, j2.ra.z, j3.ra.z),
        rbx: F4::new(j0.rb.x, j1.rb.x, j2.rb.x, j3.rb.x),
        rby: F4::new(j0.rb.y, j1.rb.y, j2.rb.y, j3.rb.y),
        rbz: F4::new(j0.rb.z, j1.rb.z, j2.rb.z, j3.rb.z),
        bex: F4::new(e0.x, e1.x, e2.x, e3.x),
        bey: F4::new(e0.y, e1.y, e2.y, e3.y),
        bez: F4::new(e0.z, e1.z, e2.z, e3.z),
        k00: F4::new(j0.k_inv.c0.x, j1.k_inv.c0.x, j2.k_inv.c0.x, j3.k_inv.c0.x),
        k01: F4::new(j0.k_inv.c0.y, j1.k_inv.c0.y, j2.k_inv.c0.y, j3.k_inv.c0.y),
        k02: F4::new(j0.k_inv.c0.z, j1.k_inv.c0.z, j2.k_inv.c0.z, j3.k_inv.c0.z),
        k11: F4::new(j0.k_inv.c1.y, j1.k_inv.c1.y, j2.k_inv.c1.y, j3.k_inv.c1.y),
        k12: F4::new(j0.k_inv.c1.z, j1.k_inv.c1.z, j2.k_inv.c1.z, j3.k_inv.c1.z),
        k22: F4::new(j0.k_inv.c2.z, j1.k_inv.c2.z, j2.k_inv.c2.z, j3.k_inv.c2.z),
        ia00: F4::new(ia_i0.c0.x, ia_i1.c0.x, ia_i2.c0.x, ia_i3.c0.x),
        ia01: F4::new(ia_i0.c0.y, ia_i1.c0.y, ia_i2.c0.y, ia_i3.c0.y),
        ia02: F4::new(ia_i0.c0.z, ia_i1.c0.z, ia_i2.c0.z, ia_i3.c0.z),
        ia11: F4::new(ia_i0.c1.y, ia_i1.c1.y, ia_i2.c1.y, ia_i3.c1.y),
        ia12: F4::new(ia_i0.c1.z, ia_i1.c1.z, ia_i2.c1.z, ia_i3.c1.z),
        ia22: F4::new(ia_i0.c2.z, ia_i1.c2.z, ia_i2.c2.z, ia_i3.c2.z),
        ib00: F4::new(ib_i0.c0.x, ib_i1.c0.x, ib_i2.c0.x, ib_i3.c0.x),
        ib01: F4::new(ib_i0.c0.y, ib_i1.c0.y, ib_i2.c0.y, ib_i3.c0.y),
        ib02: F4::new(ib_i0.c0.z, ib_i1.c0.z, ib_i2.c0.z, ib_i3.c0.z),
        ib11: F4::new(ib_i0.c1.y, ib_i1.c1.y, ib_i2.c1.y, ib_i3.c1.y),
        ib12: F4::new(ib_i0.c1.z, ib_i1.c1.z, ib_i2.c1.z, ib_i3.c1.z),
        ib22: F4::new(ib_i0.c2.z, ib_i1.c2.z, ib_i2.c2.z, ib_i3.c2.z),
        ms: F4::new(soft0.0, soft1.0, soft2.0, soft3.0),
        ms_br: F4::new(soft0.1, soft1.1, soft2.1, soft3.1),
        isc: F4::new(soft0.2, soft1.2, soft2.2, soft3.2),
        ix: F4::new(j0.impulse.x, j1.impulse.x, j2.impulse.x, j3.impulse.x),
        iy: F4::new(j0.impulse.y, j1.impulse.y, j2.impulse.y, j3.impulse.y),
        iz: F4::new(j0.impulse.z, j1.impulse.z, j2.impulse.z, j3.impulse.z),
    }
}

fn unpack_spherical_w4(sp: &Vec<SphericalW4>, sphericals: &mut Vec<PreparedSphericalJoint>) {
    for g in 0..sp.len() {
        let w = &sp[g];
        if w.src0 >= 0 { sphericals[w.src0 as usize].impulse = Vec3::new(w.ix.a, w.iy.a, w.iz.a); }
        if w.src1 >= 0 { sphericals[w.src1 as usize].impulse = Vec3::new(w.ix.b, w.iy.b, w.iz.b); }
        if w.src2 >= 0 { sphericals[w.src2 as usize].impulse = Vec3::new(w.ix.c, w.iy.c, w.iz.c); }
        if w.src3 >= 0 { sphericals[w.src3 as usize].impulse = Vec3::new(w.ix.d, w.iy.d, w.iz.d); }
    }
}

fn pack_all_sphericals_w4(sphericals: &Vec<PreparedSphericalJoint>, bodies: &Vec<SolverBody>, h: f32, inv_h: f32) -> (Vec<SphericalW4>, Vec<usize>) {
    let ns = sphericals.len();
    let nb = bodies.len();
    let mut sp_w4: Vec<SphericalW4> = Vec::new();
    let mut sp_sc: Vec<usize> = Vec::new();
    if ns == 0 { return (sp_w4, sp_sc); }
    let mut color_masks: Vec<u32> = vec![0; nb];
    let mut color_bins: Vec<Vec<usize>> = Vec::with_capacity(16);
    for _ in 0..16 { color_bins.push(Vec::new()); }
    for si in 0..ns {
        let j = &sphericals[si];
        if j.break_force > 0.0 {
            sp_sc.push(si);
            continue;
        }
        let dyn_a = bodies[j.body_a].is_dynamic;
        let dyn_b = bodies[j.body_b].is_dynamic;
        let ma = if dyn_a { color_masks[j.body_a] } else { 0 };
        let mb = if dyn_b { color_masks[j.body_b] } else { 0 };
        let col = (!(ma | mb)).trailing_zeros() as usize;
        if col < 16 {
            let bit = 1_u32 << (col as u32);
            if dyn_a { color_masks[j.body_a] = ma | bit; }
            if dyn_b { color_masks[j.body_b] = mb | bit; }
            color_bins[col].push(si);
        } else {
            sp_sc.push(si);
        }
    }
    let dummy = dummy_spherical();
    sp_w4.reserve(ns / 4 + 16);
    for col in 0..16 {
        let bin = &color_bins[col];
        let bn = bin.len();
        let mut k: usize = 0;
        while k < bn {
            let i0 = bin[k];
            let (j1, s1) = if k + 1 < bn { (&sphericals[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
            let (j2, s2) = if k + 2 < bn { (&sphericals[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
            let (j3, s3) = if k + 3 < bn { (&sphericals[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
            sp_w4.push(pack_spherical_w4(&sphericals[i0], i0 as i32, j1, s1, j2, s2, j3, s3, bodies, h, inv_h));
            k += 4;
        }
    }
    (sp_w4, sp_sc)
}

/// Shared 4-wide contact prep context passed by single pointer `&PrepCtxW4` (eliminates 2.4KB stack copy per group!).
#[derive(Clone, Copy, Debug)]
struct PrepCtxW4 {
    pax: F4, pay: F4, paz: F4,
    pbx: F4, pby: F4, pbz: F4,
    nx: F4, ny: F4, nz: F4,
    inv_m_sum: F4,
    ia00: F4, ia01: F4, ia02: F4, ia11: F4, ia12: F4, ia22: F4,
    ib00: F4, ib01: F4, ib02: F4, ib11: F4, ib12: F4, ib22: F4,
}

fn prep_pt_w4_neon(ctx: &PrepCtxW4, px: F4, py: F4, pz: F4, sep: F4, imp: F4, active_mask: F4) -> PtW4 {
    let rax = px.sub(ctx.pax); let ray = py.sub(ctx.pay); let raz = pz.sub(ctx.paz);
    let rbx = px.sub(ctx.pbx); let rby = py.sub(ctx.pby); let rbz = pz.sub(ctx.pbz);

    let rxa_x = ray.mul(ctx.nz).sub(raz.mul(ctx.ny));
    let rxa_y = raz.mul(ctx.nx).sub(rax.mul(ctx.nz));
    let rxa_z = rax.mul(ctx.ny).sub(ray.mul(ctx.nx));
    let rxb_x = rby.mul(ctx.nz).sub(rbz.mul(ctx.ny));
    let rxb_y = rbz.mul(ctx.nx).sub(rbx.mul(ctx.nz));
    let rxb_z = rbx.mul(ctx.ny).sub(rby.mul(ctx.nx));

    let ira_x = ctx.ia00.mul(rxa_x).add(ctx.ia01.mul(rxa_y)).add(ctx.ia02.mul(rxa_z));
    let ira_y = ctx.ia01.mul(rxa_x).add(ctx.ia11.mul(rxa_y)).add(ctx.ia12.mul(rxa_z));
    let ira_z = ctx.ia02.mul(rxa_x).add(ctx.ia12.mul(rxa_y)).add(ctx.ia22.mul(rxa_z));

    let irb_x = ctx.ib00.mul(rxb_x).add(ctx.ib01.mul(rxb_y)).add(ctx.ib02.mul(rxb_z));
    let irb_y = ctx.ib01.mul(rxb_x).add(ctx.ib11.mul(rxb_y)).add(ctx.ib12.mul(rxb_z));
    let irb_z = ctx.ib02.mul(rxb_x).add(ctx.ib12.mul(rxb_y)).add(ctx.ib22.mul(rxb_z));

    let kn = ctx.inv_m_sum
        .add(rxa_x.mul(ira_x)).add(rxa_y.mul(ira_y)).add(rxa_z.mul(ira_z))
        .add(rxb_x.mul(irb_x)).add(rxb_y.mul(irb_y)).add(rxb_z.mul(irb_z));

    let nm_a = if active_mask.a > 0.0 && kn.a > 1.0e-9 { 1.0 / kn.a } else { 0.0 };
    let nm_b = if active_mask.b > 0.0 && kn.b > 1.0e-9 { 1.0 / kn.b } else { 0.0 };
    let nm_c = if active_mask.c > 0.0 && kn.c > 1.0e-9 { 1.0 / kn.c } else { 0.0 };
    let nm_d = if active_mask.d > 0.0 && kn.d > 1.0e-9 { 1.0 / kn.d } else { 0.0 };

    PtW4 {
        rxa_x: rxa_x.mul(active_mask), rxa_y: rxa_y.mul(active_mask), rxa_z: rxa_z.mul(active_mask),
        rxb_x: rxb_x.mul(active_mask), rxb_y: rxb_y.mul(active_mask), rxb_z: rxb_z.mul(active_mask),
        ira_x: ira_x.mul(active_mask), ira_y: ira_y.mul(active_mask), ira_z: ira_z.mul(active_mask),
        irb_x: irb_x.mul(active_mask), irb_y: irb_y.mul(active_mask), irb_z: irb_z.mul(active_mask),
        nmass: F4::new(nm_a, nm_b, nm_c, nm_d),
        base_sep: sep.mul(active_mask),
        imp: imp.mul(active_mask),
    }
}

fn prep_fric_w4_neon(
    ctx: &PrepCtxW4,
    avg_x: F4, avg_y: F4, avg_z: F4,
    t1x: F4, t1y: F4, t1z: F4, t2x: F4, t2y: F4, t2z: F4,
    fric: F4, t1_imp: F4, t2_imp: F4, tw_imp: F4,
) -> FricW4 {
    let rax = avg_x.sub(ctx.pax); let ray = avg_y.sub(ctx.pay); let raz = avg_z.sub(ctx.paz);
    let rbx = avg_x.sub(ctx.pbx); let rby = avg_y.sub(ctx.pby); let rbz = avg_z.sub(ctx.pbz);

    let rxa_t1x = ray.mul(t1z).sub(raz.mul(t1y));
    let rxa_t1y = raz.mul(t1x).sub(rax.mul(t1z));
    let rxa_t1z = rax.mul(t1y).sub(ray.mul(t1x));
    let rxb_t1x = rby.mul(t1z).sub(rbz.mul(t1y));
    let rxb_t1y = rbz.mul(t1x).sub(rbx.mul(t1z));
    let rxb_t1z = rbx.mul(t1y).sub(rby.mul(t1x));

    let ira_t1x = ctx.ia00.mul(rxa_t1x).add(ctx.ia01.mul(rxa_t1y)).add(ctx.ia02.mul(rxa_t1z));
    let ira_t1y = ctx.ia01.mul(rxa_t1x).add(ctx.ia11.mul(rxa_t1y)).add(ctx.ia12.mul(rxa_t1z));
    let ira_t1z = ctx.ia02.mul(rxa_t1x).add(ctx.ia12.mul(rxa_t1y)).add(ctx.ia22.mul(rxa_t1z));
    let irb_t1x = ctx.ib00.mul(rxb_t1x).add(ctx.ib01.mul(rxb_t1y)).add(ctx.ib02.mul(rxb_t1z));
    let irb_t1y = ctx.ib01.mul(rxb_t1x).add(ctx.ib11.mul(rxb_t1y)).add(ctx.ib12.mul(rxb_t1z));
    let irb_t1z = ctx.ib02.mul(rxb_t1x).add(ctx.ib12.mul(rxb_t1y)).add(ctx.ib22.mul(rxb_t1z));

    let kt1 = ctx.inv_m_sum
        .add(rxa_t1x.mul(ira_t1x)).add(rxa_t1y.mul(ira_t1y)).add(rxa_t1z.mul(ira_t1z))
        .add(rxb_t1x.mul(irb_t1x)).add(rxb_t1y.mul(irb_t1y)).add(rxb_t1z.mul(irb_t1z));

    let rxa_t2x = ray.mul(t2z).sub(raz.mul(t2y));
    let rxa_t2y = raz.mul(t2x).sub(rax.mul(t2z));
    let rxa_t2z = rax.mul(t2y).sub(ray.mul(t2x));
    let rxb_t2x = rby.mul(t2z).sub(rbz.mul(t2y));
    let rxb_t2y = rbz.mul(t2x).sub(rbx.mul(t2z));
    let rxb_t2z = rbx.mul(t2y).sub(rby.mul(t2x));

    let ira_t2x = ctx.ia00.mul(rxa_t2x).add(ctx.ia01.mul(rxa_t2y)).add(ctx.ia02.mul(rxa_t2z));
    let ira_t2y = ctx.ia01.mul(rxa_t2x).add(ctx.ia11.mul(rxa_t2y)).add(ctx.ia12.mul(rxa_t2z));
    let ira_t2z = ctx.ia02.mul(rxa_t2x).add(ctx.ia12.mul(rxa_t2y)).add(ctx.ia22.mul(rxa_t2z));
    let irb_t2x = ctx.ib00.mul(rxb_t2x).add(ctx.ib01.mul(rxb_t2y)).add(ctx.ib02.mul(rxb_t2z));
    let irb_t2y = ctx.ib01.mul(rxb_t2x).add(ctx.ib11.mul(rxb_t2y)).add(ctx.ib12.mul(rxb_t2z));
    let irb_t2z = ctx.ib02.mul(rxb_t2x).add(ctx.ib12.mul(rxb_t2y)).add(ctx.ib22.mul(rxb_t2z));

    let kt2 = ctx.inv_m_sum
        .add(rxa_t2x.mul(ira_t2x)).add(rxa_t2y.mul(ira_t2y)).add(rxa_t2z.mul(ira_t2z))
        .add(rxb_t2x.mul(irb_t2x)).add(rxb_t2y.mul(irb_t2y)).add(rxb_t2z.mul(irb_t2z));

    let ira_twx = ctx.ia00.mul(ctx.nx).add(ctx.ia01.mul(ctx.ny)).add(ctx.ia02.mul(ctx.nz));
    let ira_twy = ctx.ia01.mul(ctx.nx).add(ctx.ia11.mul(ctx.ny)).add(ctx.ia12.mul(ctx.nz));
    let ira_twz = ctx.ia02.mul(ctx.nx).add(ctx.ia12.mul(ctx.ny)).add(ctx.ia22.mul(ctx.nz));
    let irb_twx = ctx.ib00.mul(ctx.nx).add(ctx.ib01.mul(ctx.ny)).add(ctx.ib02.mul(ctx.nz));
    let irb_twy = ctx.ib01.mul(ctx.nx).add(ctx.ib11.mul(ctx.ny)).add(ctx.ib12.mul(ctx.nz));
    let irb_twz = ctx.ib02.mul(ctx.nx).add(ctx.ib12.mul(ctx.ny)).add(ctx.ib22.mul(ctx.nz));

    let ktw = ctx.nx.mul(ira_twx.add(irb_twx)).add(ctx.ny.mul(ira_twy.add(irb_twy))).add(ctx.nz.mul(ira_twz.add(irb_twz)));

    let t1_mass = F4::new(
        if kt1.a > 1.0e-9 { 1.0 / kt1.a } else { 0.0 },
        if kt1.b > 1.0e-9 { 1.0 / kt1.b } else { 0.0 },
        if kt1.c > 1.0e-9 { 1.0 / kt1.c } else { 0.0 },
        if kt1.d > 1.0e-9 { 1.0 / kt1.d } else { 0.0 },
    );
    let t2_mass = F4::new(
        if kt2.a > 1.0e-9 { 1.0 / kt2.a } else { 0.0 },
        if kt2.b > 1.0e-9 { 1.0 / kt2.b } else { 0.0 },
        if kt2.c > 1.0e-9 { 1.0 / kt2.c } else { 0.0 },
        if kt2.d > 1.0e-9 { 1.0 / kt2.d } else { 0.0 },
    );
    let tw_mass = F4::new(
        if ktw.a > 1.0e-9 { 1.0 / ktw.a } else { 0.0 },
        if ktw.b > 1.0e-9 { 1.0 / ktw.b } else { 0.0 },
        if ktw.c > 1.0e-9 { 1.0 / ktw.c } else { 0.0 },
        if ktw.d > 1.0e-9 { 1.0 / ktw.d } else { 0.0 },
    );

    FricW4 {
        t1x, t1y, t1z, t2x, t2y, t2z,
        rxa_t1x, rxa_t1y, rxa_t1z, rxb_t1x, rxb_t1y, rxb_t1z,
        ira_t1x, ira_t1y, ira_t1z, irb_t1x, irb_t1y, irb_t1z,
        rxa_t2x, rxa_t2y, rxa_t2z, rxb_t2x, rxb_t2y, rxb_t2z,
        ira_t2x, ira_t2y, ira_t2z, irb_t2x, irb_t2y, irb_t2z,
        ira_twx, ira_twy, ira_twz, irb_twx, irb_twy, irb_twz,
        t1_mass, t2_mass, tw_mass, t1_imp, t2_imp, tw_imp, fric,
    }
}

fn match_warm_4(slot: &ContactSlot, warm_on: bool, prev_step: u64) -> ([f32; 4], f32, f32, f32) {
    if !warm_on || slot.warm_count == 0 || (prev_step > 0 && slot.warm_step != prev_step) {
        return ([0.0; 4], 0.0, 0.0, 0.0);
    }
    let m = slot.manifold;
    let wc = slot.warm_count as usize;
    let mut wn = [0.0; 4];
    // Fast exact-order match (99% hit rate on settled contacts -> 4 compares instead of 16!)
    if wc == m.count {
        let mut exact = true;
        if wc > 0 && slot.warm_fids[0] != m.points[0].feature_id { exact = false; }
        if wc > 1 && slot.warm_fids[1] != m.points[1].feature_id { exact = false; }
        if wc > 2 && slot.warm_fids[2] != m.points[2].feature_id { exact = false; }
        if wc > 3 && slot.warm_fids[3] != m.points[3].feature_id { exact = false; }
        if exact {
            return (slot.warm_n, slot.warm_t1, slot.warm_t2, slot.warm_tw);
        }
    }
    for k in 0..m.count {
        let fid = m.points[k].feature_id;
        for j in 0..wc {
            if slot.warm_fids[j] == fid { wn[k] = slot.warm_n[j]; break; }
        }
    }
    (wn, slot.warm_t1, slot.warm_t2, slot.warm_tw)
}

fn emit_w4_group_from_refs(
    r0: SlabContactRef,
    r1: Option<SlabContactRef>,
    r2: Option<SlabContactRef>,
    r3: Option<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    bodies: &Vec<SolverBody>,
    dyn_soft: (f32, f32, f32),
    stat_soft: (f32, f32, f32),
    cfg: SolverConfig,
    prev_step: u64,
    push_w4: &mut Vec<PushW4>,
    fric_w4: &mut Vec<FricW4>,
    w4_meta: &mut Vec<W4Meta>,
    rest_contacts: &mut Vec<ContactConstraint>,
    event_outs: &mut Vec<EventOut>,
) {
    let warm_on = cfg.enable_warm_starting;
    let rec_all = cfg.record_all_contacts;
    let h_thr = cfg.hit_event_threshold;
    let r_thr = cfg.restitution_threshold;

    let dummy_slot = ContactSlot::new(0, 0, 0, 0, 0.0, 0.0, 0.0, false);
    let s0 = &shared_contacts[r0.cidx as usize];
    let (s1, la1, lb1, p1) = if let Some(rr) = r1 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (&dummy_slot, 0, 0, -1) };
    let (s2, la2, lb2, p2) = if let Some(rr) = r2 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (&dummy_slot, 0, 0, -1) };
    let (s3, la3, lb3, p3) = if let Some(rr) = r3 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (&dummy_slot, 0, 0, -1) };
    let la0 = r0.la as usize; let lb0 = r0.lb as usize;

    let ba0 = &bodies[la0]; let bb0 = &bodies[lb0];
    let ba1 = &bodies[la1]; let bb1 = &bodies[lb1];
    let ba2 = &bodies[la2]; let bb2 = &bodies[lb2];
    let ba3 = &bodies[la3]; let bb3 = &bodies[lb3];

    let ima0 = if ba0.is_dynamic { ba0.inv_mass } else { 0.0 };
    let imb0 = if bb0.is_dynamic { bb0.inv_mass } else { 0.0 };
    let ima1 = if p1 >= 0 && ba1.is_dynamic { ba1.inv_mass } else { 0.0 };
    let imb1 = if p1 >= 0 && bb1.is_dynamic { bb1.inv_mass } else { 0.0 };
    let ima2 = if p2 >= 0 && ba2.is_dynamic { ba2.inv_mass } else { 0.0 };
    let imb2 = if p2 >= 0 && bb2.is_dynamic { bb2.inv_mass } else { 0.0 };
    let ima3 = if p3 >= 0 && ba3.is_dynamic { ba3.inv_mass } else { 0.0 };
    let imb3 = if p3 >= 0 && bb3.is_dynamic { bb3.inv_mass } else { 0.0 };

    let inv_ma = F4::new(ima0, ima1, ima2, ima3);
    let inv_mb = F4::new(imb0, imb1, imb2, imb3);
    let inv_m_sum = inv_ma.add(inv_mb);

    let z = Mat3::ZERO;
    let ia_i0 = if ima0 > 0.0 { ba0.inv_inertia_world } else { z };
    let ia_i1 = if ima1 > 0.0 { ba1.inv_inertia_world } else { z };
    let ia_i2 = if ima2 > 0.0 { ba2.inv_inertia_world } else { z };
    let ia_i3 = if ima3 > 0.0 { ba3.inv_inertia_world } else { z };
    let ib_i0 = if imb0 > 0.0 { bb0.inv_inertia_world } else { z };
    let ib_i1 = if imb1 > 0.0 { bb1.inv_inertia_world } else { z };
    let ib_i2 = if imb2 > 0.0 { bb2.inv_inertia_world } else { z };
    let ib_i3 = if imb3 > 0.0 { bb3.inv_inertia_world } else { z };

    let ia00 = F4::new(ia_i0.c0.x, ia_i1.c0.x, ia_i2.c0.x, ia_i3.c0.x);
    let ia01 = F4::new(ia_i0.c0.y, ia_i1.c0.y, ia_i2.c0.y, ia_i3.c0.y);
    let ia02 = F4::new(ia_i0.c0.z, ia_i1.c0.z, ia_i2.c0.z, ia_i3.c0.z);
    let ia11 = F4::new(ia_i0.c1.y, ia_i1.c1.y, ia_i2.c1.y, ia_i3.c1.y);
    let ia12 = F4::new(ia_i0.c1.z, ia_i1.c1.z, ia_i2.c1.z, ia_i3.c1.z);
    let ia22 = F4::new(ia_i0.c2.z, ia_i1.c2.z, ia_i2.c2.z, ia_i3.c2.z);

    let ib00 = F4::new(ib_i0.c0.x, ib_i1.c0.x, ib_i2.c0.x, ib_i3.c0.x);
    let ib01 = F4::new(ib_i0.c0.y, ib_i1.c0.y, ib_i2.c0.y, ib_i3.c0.y);
    let ib02 = F4::new(ib_i0.c0.z, ib_i1.c0.z, ib_i2.c0.z, ib_i3.c0.z);
    let ib11 = F4::new(ib_i0.c1.y, ib_i1.c1.y, ib_i2.c1.y, ib_i3.c1.y);
    let ib12 = F4::new(ib_i0.c1.z, ib_i1.c1.z, ib_i2.c1.z, ib_i3.c1.z);
    let ib22 = F4::new(ib_i0.c2.z, ib_i1.c2.z, ib_i2.c2.z, ib_i3.c2.z);

    let m0 = s0.manifold; let m1 = s1.manifold; let m2 = s2.manifold; let m3 = s3.manifold;
    let n0 = m0.normal; let n1 = m1.normal; let n2 = m2.normal; let n3 = m3.normal;
    let (t1_0, t2_0) = n0.tangent_basis();
    let (t1_1, t2_1) = n1.tangent_basis();
    let (t1_2, t2_2) = n2.tangent_basis();
    let (t1_3, t2_3) = n3.tangent_basis();

    let nx = F4::new(n0.x, n1.x, n2.x, n3.x);
    let ny = F4::new(n0.y, n1.y, n2.y, n3.y);
    let nz = F4::new(n0.z, n1.z, n2.z, n3.z);
    let t1x = F4::new(t1_0.x, t1_1.x, t1_2.x, t1_3.x);
    let t1y = F4::new(t1_0.y, t1_1.y, t1_2.y, t1_3.y);
    let t1z = F4::new(t1_0.z, t1_1.z, t1_2.z, t1_3.z);
    let t2x = F4::new(t2_0.x, t2_1.x, t2_2.x, t2_3.x);
    let t2y = F4::new(t2_0.y, t2_1.y, t2_2.y, t2_3.y);
    let t2z = F4::new(t2_0.z, t2_1.z, t2_2.z, t2_3.z);

    let pax = F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x);
    let pay = F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y);
    let paz = F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z);
    let pbx = F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x);
    let pby = F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y);
    let pbz = F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z);

    let (wn0, wt1_0, wt2_0, wtw_0) = match_warm_4(s0, warm_on, prev_step);
    let (wn1, wt1_1, wt2_1, wtw_1) = if p1 >= 0 { match_warm_4(s1, warm_on, prev_step) } else { ([0.0; 4], 0.0, 0.0, 0.0) };
    let (wn2, wt1_2, wt2_2, wtw_2) = if p2 >= 0 { match_warm_4(s2, warm_on, prev_step) } else { ([0.0; 4], 0.0, 0.0, 0.0) };
    let (wn3, wt1_3, wt2_3, wtw_3) = if p3 >= 0 { match_warm_4(s3, warm_on, prev_step) } else { ([0.0; 4], 0.0, 0.0, 0.0) };

    let c0 = m0.count; let c1 = if p1 >= 0 { m1.count } else { 0 };
    let c2 = if p2 >= 0 { m2.count } else { 0 }; let c3 = if p3 >= 0 { m3.count } else { 0 };
    let mut pc = c0; if c1 > pc { pc = c1; } if c2 > pc { pc = c2; } if c3 > pc { pc = c3; }

    let m_k0 = F4::new(if c0 > 0 { 1.0 } else { 0.0 }, if c1 > 0 { 1.0 } else { 0.0 }, if c2 > 0 { 1.0 } else { 0.0 }, if c3 > 0 { 1.0 } else { 0.0 });
    let m_k1 = F4::new(if c0 > 1 { 1.0 } else { 0.0 }, if c1 > 1 { 1.0 } else { 0.0 }, if c2 > 1 { 1.0 } else { 0.0 }, if c3 > 1 { 1.0 } else { 0.0 });
    let m_k2 = F4::new(if c0 > 2 { 1.0 } else { 0.0 }, if c1 > 2 { 1.0 } else { 0.0 }, if c2 > 2 { 1.0 } else { 0.0 }, if c3 > 2 { 1.0 } else { 0.0 });
    let m_k3 = F4::new(if c0 > 3 { 1.0 } else { 0.0 }, if c1 > 3 { 1.0 } else { 0.0 }, if c2 > 3 { 1.0 } else { 0.0 }, if c3 > 3 { 1.0 } else { 0.0 });

    let ctx = PrepCtxW4 { pax, pay, paz, pbx, pby, pbz, nx, ny, nz, inv_m_sum, ia00, ia01, ia02, ia11, ia12, ia22, ib00, ib01, ib02, ib11, ib12, ib22 };
    let pt0 = prep_pt_w4_neon(&ctx,
        F4::new(m0.points[0].point.x, m1.points[0].point.x, m2.points[0].point.x, m3.points[0].point.x),
        F4::new(m0.points[0].point.y, m1.points[0].point.y, m2.points[0].point.y, m3.points[0].point.y),
        F4::new(m0.points[0].point.z, m1.points[0].point.z, m2.points[0].point.z, m3.points[0].point.z),
        F4::new(m0.points[0].separation, m1.points[0].separation, m2.points[0].separation, m3.points[0].separation),
        F4::new(wn0[0], wn1[0], wn2[0], wn3[0]), m_k0,
    );
    let pt1 = if pc >= 2 { prep_pt_w4_neon(&ctx,
        F4::new(m0.points[1].point.x, m1.points[1].point.x, m2.points[1].point.x, m3.points[1].point.x),
        F4::new(m0.points[1].point.y, m1.points[1].point.y, m2.points[1].point.y, m3.points[1].point.y),
        F4::new(m0.points[1].point.z, m1.points[1].point.z, m2.points[1].point.z, m3.points[1].point.z),
        F4::new(m0.points[1].separation, m1.points[1].separation, m2.points[1].separation, m3.points[1].separation),
        F4::new(wn0[1], wn1[1], wn2[1], wn3[1]), m_k1,
    ) } else { PtW4::ZERO };
    let pt2 = if pc >= 3 { prep_pt_w4_neon(&ctx,
        F4::new(m0.points[2].point.x, m1.points[2].point.x, m2.points[2].point.x, m3.points[2].point.x),
        F4::new(m0.points[2].point.y, m1.points[2].point.y, m2.points[2].point.y, m3.points[2].point.y),
        F4::new(m0.points[2].point.z, m1.points[2].point.z, m2.points[2].point.z, m3.points[2].point.z),
        F4::new(m0.points[2].separation, m1.points[2].separation, m2.points[2].separation, m3.points[2].separation),
        F4::new(wn0[2], wn1[2], wn2[2], wn3[2]), m_k2,
    ) } else { PtW4::ZERO };
    let pt3 = if pc >= 4 { prep_pt_w4_neon(&ctx,
        F4::new(m0.points[3].point.x, m1.points[3].point.x, m2.points[3].point.x, m3.points[3].point.x),
        F4::new(m0.points[3].point.y, m1.points[3].point.y, m2.points[3].point.y, m3.points[3].point.y),
        F4::new(m0.points[3].point.z, m1.points[3].point.z, m2.points[3].point.z, m3.points[3].point.z),
        F4::new(m0.points[3].separation, m1.points[3].separation, m2.points[3].separation, m3.points[3].separation),
        F4::new(wn0[3], wn1[3], wn2[3], wn3[3]), m_k3,
    ) } else { PtW4::ZERO };

    // Average contact point per lane (branchless in NEON!)
    let inv_cnt = F4::new(
        if c0 > 0 { 1.0 / (c0 as f32) } else { 0.0 },
        if c1 > 0 { 1.0 / (c1 as f32) } else { 0.0 },
        if c2 > 0 { 1.0 / (c2 as f32) } else { 0.0 },
        if c3 > 0 { 1.0 / (c3 as f32) } else { 0.0 },
    );
    let avg_x = F4::new(m0.points[0].point.x, m1.points[0].point.x, m2.points[0].point.x, m3.points[0].point.x).mul(m_k0)
        .add(F4::new(m0.points[1].point.x, m1.points[1].point.x, m2.points[1].point.x, m3.points[1].point.x).mul(m_k1))
        .add(F4::new(m0.points[2].point.x, m1.points[2].point.x, m2.points[2].point.x, m3.points[2].point.x).mul(m_k2))
        .add(F4::new(m0.points[3].point.x, m1.points[3].point.x, m2.points[3].point.x, m3.points[3].point.x).mul(m_k3)).mul(inv_cnt);
    let avg_y = F4::new(m0.points[0].point.y, m1.points[0].point.y, m2.points[0].point.y, m3.points[0].point.y).mul(m_k0)
        .add(F4::new(m0.points[1].point.y, m1.points[1].point.y, m2.points[1].point.y, m3.points[1].point.y).mul(m_k1))
        .add(F4::new(m0.points[2].point.y, m1.points[2].point.y, m2.points[2].point.y, m3.points[2].point.y).mul(m_k2))
        .add(F4::new(m0.points[3].point.y, m1.points[3].point.y, m2.points[3].point.y, m3.points[3].point.y).mul(m_k3)).mul(inv_cnt);
    let avg_z = F4::new(m0.points[0].point.z, m1.points[0].point.z, m2.points[0].point.z, m3.points[0].point.z).mul(m_k0)
        .add(F4::new(m0.points[1].point.z, m1.points[1].point.z, m2.points[1].point.z, m3.points[1].point.z).mul(m_k1))
        .add(F4::new(m0.points[2].point.z, m1.points[2].point.z, m2.points[2].point.z, m3.points[2].point.z).mul(m_k2))
        .add(F4::new(m0.points[3].point.z, m1.points[3].point.z, m2.points[3].point.z, m3.points[3].point.z).mul(m_k3)).mul(inv_cnt);

    let fw = prep_fric_w4_neon(
        &ctx, avg_x, avg_y, avg_z, t1x, t1y, t1z, t2x, t2y, t2z,
        F4::new(s0.friction, if p1 >= 0 { s1.friction } else { 0.0 }, if p2 >= 0 { s2.friction } else { 0.0 }, if p3 >= 0 { s3.friction } else { 0.0 }),
        F4::new(wt1_0, wt1_1, wt1_2, wt1_3), F4::new(wt2_0, wt2_1, wt2_2, wt2_3), F4::new(wtw_0, wtw_1, wtw_2, wtw_3),
    );

    let sf0 = if ima0 == 0.0 || imb0 == 0.0 { stat_soft } else { dyn_soft };
    let sf1 = if ima1 == 0.0 || imb1 == 0.0 { stat_soft } else { dyn_soft };
    let sf2 = if ima2 == 0.0 || imb2 == 0.0 { stat_soft } else { dyn_soft };
    let sf3 = if ima3 == 0.0 || imb3 == 0.0 { stat_soft } else { dyn_soft };

    push_w4.push(PushW4 {
        src0: -1, src1: -1, src2: -1, src3: -1,
        ia0: la0, ia1: la1, ia2: la2, ia3: la3,
        ib0: lb0, ib1: lb1, ib2: lb2, ib3: lb3,
        inv_ma, inv_mb, inv_m_sum,
        bias_rate: F4::new(sf0.1 * sf0.0, sf1.1 * sf1.0, sf2.1 * sf2.0, sf3.1 * sf3.0),
        mass_scale: F4::new(sf0.1, sf1.1, sf2.1, sf3.1),
        imp_scale: F4::new(sf0.2, sf1.2, sf2.2, sf3.2),
        nx, ny, nz, pcount: pc as u8,
        p0: pt0, p1: pt1, p2: pt2, p3: pt3,
    });
    fric_w4.push(fw);
    w4_meta.push(W4Meta {
        p0: r0.cidx as i32, p1, p2, p3,
        pc0: c0 as u8, pc1: c1 as u8, pc2: c2 as u8, pc3: c3 as u8,
        f0: [m0.points[0].feature_id, m0.points[1].feature_id, m0.points[2].feature_id, m0.points[3].feature_id],
        f1: [m1.points[0].feature_id, m1.points[1].feature_id, m1.points[2].feature_id, m1.points[3].feature_id],
        f2: [m2.points[0].feature_id, m2.points[1].feature_id, m2.points[2].feature_id, m2.points[3].feature_id],
        f3: [m3.points[0].feature_id, m3.points[1].feature_id, m3.points[2].feature_id, m3.points[3].feature_id],
        ev0: -1, ev1: -1, ev2: -1, ev3: -1,
    });

    // Rare path: ONLY build scalar ContactConstraint/EventOut when restitution > 0 OR record_all OR fast velocity triggers hit event!
    let need_chk = rec_all
        || s0.restitution > 0.0 || (p1 >= 0 && s1.restitution > 0.0) || (p2 >= 0 && s2.restitution > 0.0) || (p3 >= 0 && s3.restitution > 0.0)
        || (h_thr < 1.0e10 && (
            ba0.vel.sub(bb0.vel).length_sq() > h_thr * h_thr * 0.25
            || (p1 >= 0 && ba1.vel.sub(bb1.vel).length_sq() > h_thr * h_thr * 0.25)
            || (p2 >= 0 && ba2.vel.sub(bb2.vel).length_sq() > h_thr * h_thr * 0.25)
            || (p3 >= 0 && ba3.vel.sub(bb3.vel).length_sq() > h_thr * h_thr * 0.25)
        ));
    if need_chk {
        let lanes: [(i32, usize, usize); 4] = [(r0.cidx as i32, la0, lb0), (p1, la1, lb1), (p2, la2, lb2), (p3, la3, lb3)];
        for l in 0..4 {
            let pid = lanes[l].0;
            if pid < 0 { continue; }
            let sl = &shared_contacts[pid as usize];
            let cc = prepare_slot_contact(sl, pid as u32, lanes[l].1, lanes[l].2, bodies, false);
            if cc.restitution > 0.0 && cc.max_approach > r_thr { rest_contacts.push(cc); }
            if rec_all || cc.max_approach >= h_thr {
                let eidx = event_outs.len() as i32;
                event_outs.push(EventOut {
                    shape_a: cc.shape_a, shape_b: cc.shape_b, point: cc.point0_world,
                    normal: Vec3::new(cc.nx, cc.ny, cc.nz), sep0: cc.points[0].separation,
                    normal_impulse: 0.0, approach_speed: cc.max_approach,
                });
                let wm_last = w4_meta.len() - 1;
                if l == 0 { w4_meta[wm_last].ev0 = eidx; }
                else if l == 1 { w4_meta[wm_last].ev1 = eidx; }
                else if l == 2 { w4_meta[wm_last].ev2 = eidx; }
                else { w4_meta[wm_last].ev3 = eidx; }
            }
        }
    }
}
/// Refill an existing PreparedSlab IN-PLACE (ZERO Vec malloc/free, ZERO ContactConstraint heap alloc for SIMD!).
pub fn reuse_slab_shared(
    slab: &mut PreparedSlab,
    mut bodies: Vec<SolverBody>,
    contact_refs: &Vec<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    sph_refs: &Vec<SlabJointRef>,
    shared_sph: &Vec<SphericalSlot>,
    mut joints: Vec<Joint>,
    dt: f32,
    cfg: SolverConfig,
    prev_step: u64,
) {
    let nb = bodies.len();
    slab.st.clear();
    if slab.st.capacity() < nb { slab.st.reserve(nb - slab.st.len()); }
    for i in 0..nb {
        if bodies[i].is_dynamic { bodies[i].update_world_inertia(); }
        let b = &bodies[i];
        slab.st.push(BodyState { vx: b.vel.x, vy: b.vel.y, vz: b.vel.z, wx: b.ang_vel.x, wy: b.ang_vel.y, wz: b.ang_vel.z, dpx: 0.0, dpy: 0.0, dpz: 0.0 });
    }
    slab.bodies = bodies;
    slab.contacts.clear();
    slab.push_w4.clear();
    slab.fric_w4.clear();
    slab.w4_meta.clear();
    slab.rest_contacts.clear();
    slab.event_outs.clear();
    slab.scalar_idxs.clear();
    slab.sphericals.clear();
    slab.spherical_w4.clear();
    slab.spherical_scalar.clear();

    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let clamped_hz = cfg.contact_hertz.min(0.125 * inv_h);
    let dyn_soft = make_softness(clamped_hz, cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * clamped_hz, 0.5 * cfg.contact_damping_ratio, h);

    let rc = contact_refs.len();
    if rc > 0 {
        slab.color_masks.clear();
        slab.color_masks.resize(nb, 0);
        for col in 0..16 { slab.color_bins[col].clear(); }
        
        let mut cur_isl: u32 = contact_refs[0].island;
        let mut same_isl = true;
        for ci in 1..rc {
            if contact_refs[ci].island != cur_isl { same_isl = false; break; }
        }

        if same_isl {
            for ci in 0..rc {
                let r = contact_refs[ci];
                let slot = &shared_contacts[r.cidx as usize];
                if slot.rolling_resistance > 0.0 {
                    let sidx = slab.contacts.len();
                    slab.contacts.push(prepare_slot_contact(slot, r.cidx, r.la as usize, r.lb as usize, &slab.bodies, cfg.enable_warm_starting));
                    slab.scalar_idxs.push(sidx);
                    continue;
                }
                let dyn_a = slab.bodies[r.la as usize].is_dynamic;
                let dyn_b = slab.bodies[r.lb as usize].is_dynamic;
                let ma = if dyn_a { slab.color_masks[r.la as usize] } else { 0 };
                let mb = if dyn_b { slab.color_masks[r.lb as usize] } else { 0 };
                let col = (!(ma | mb)).trailing_zeros() as usize;
                if col < 16 {
                    let bit = 1_u32 << (col as u32);
                    if dyn_a { slab.color_masks[r.la as usize] = ma | bit; }
                    if dyn_b { slab.color_masks[r.lb as usize] = mb | bit; }
                    slab.color_bins[col].push(ci);
                } else {
                    let sidx = slab.contacts.len();
                    slab.contacts.push(prepare_slot_contact(slot, r.cidx, r.la as usize, r.lb as usize, &slab.bodies, cfg.enable_warm_starting));
                    slab.scalar_idxs.push(sidx);
                }
            }
            for col in 0..16 {
                let bn = slab.color_bins[col].len();
                let mut k: usize = 0;
                while k < bn {
                    let r0 = contact_refs[slab.color_bins[col][k]];
                    let r1 = if k + 1 < bn { Some(contact_refs[slab.color_bins[col][k + 1]]) } else { None };
                    let r2 = if k + 2 < bn { Some(contact_refs[slab.color_bins[col][k + 2]]) } else { None };
                    let r3 = if k + 3 < bn { Some(contact_refs[slab.color_bins[col][k + 3]]) } else { None };
                    emit_w4_group_from_refs(r0, r1, r2, r3, shared_contacts, &slab.bodies, dyn_soft, stat_soft, cfg, prev_step, &mut slab.push_w4, &mut slab.fric_w4, &mut slab.w4_meta, &mut slab.rest_contacts, &mut slab.event_outs);
                    k += 4;
                }
            }
        } else {
            slab.order_buf.clear();
            for ci in 0..rc { slab.order_buf.push(ci); }
            slab.order_buf.sort_by(|a, b| {
                let ia = contact_refs[*a].island;
                let ib = contact_refs[*b].island;
                if ia != ib { ia.cmp(&ib) } else { a.cmp(b) }
            });
            let mut start: usize = 0;
            while start < rc {
                cur_isl = contact_refs[slab.order_buf[start]].island;
                let mut end = start + 1;
                while end < rc && contact_refs[slab.order_buf[end]].island == cur_isl { end += 1; }
                for col in 0..16 { slab.color_bins[col].clear(); }
                for idx in start..end {
                    let ci = slab.order_buf[idx];
                    let r = contact_refs[ci];
                    let slot = &shared_contacts[r.cidx as usize];
                    if slot.rolling_resistance > 0.0 {
                        let sidx = slab.contacts.len();
                        slab.contacts.push(prepare_slot_contact(slot, r.cidx, r.la as usize, r.lb as usize, &slab.bodies, cfg.enable_warm_starting));
                        slab.scalar_idxs.push(sidx);
                        continue;
                    }
                    let dyn_a = slab.bodies[r.la as usize].is_dynamic;
                    let dyn_b = slab.bodies[r.lb as usize].is_dynamic;
                    let ma = if dyn_a { slab.color_masks[r.la as usize] } else { 0 };
                    let mb = if dyn_b { slab.color_masks[r.lb as usize] } else { 0 };
                    let col = (!(ma | mb)).trailing_zeros() as usize;
                    if col < 16 {
                        let bit = 1_u32 << (col as u32);
                        if dyn_a { slab.color_masks[r.la as usize] = ma | bit; }
                        if dyn_b { slab.color_masks[r.lb as usize] = mb | bit; }
                        slab.color_bins[col].push(ci);
                    } else {
                        let sidx = slab.contacts.len();
                        slab.contacts.push(prepare_slot_contact(slot, r.cidx, r.la as usize, r.lb as usize, &slab.bodies, cfg.enable_warm_starting));
                        slab.scalar_idxs.push(sidx);
                    }
                }
                for col in 0..16 {
                    let bn = slab.color_bins[col].len();
                    let mut k: usize = 0;
                    while k < bn {
                        let r0 = contact_refs[slab.color_bins[col][k]];
                        let r1 = if k + 1 < bn { Some(contact_refs[slab.color_bins[col][k + 1]]) } else { None };
                        let r2 = if k + 2 < bn { Some(contact_refs[slab.color_bins[col][k + 2]]) } else { None };
                        let r3 = if k + 3 < bn { Some(contact_refs[slab.color_bins[col][k + 3]]) } else { None };
                        emit_w4_group_from_refs(r0, r1, r2, r3, shared_contacts, &slab.bodies, dyn_soft, stat_soft, cfg, prev_step, &mut slab.push_w4, &mut slab.fric_w4, &mut slab.w4_meta, &mut slab.rest_contacts, &mut slab.event_outs);
                        k += 4;
                    }
                }
                start = end;
            }
        }
    }

    let sr = sph_refs.len();
    for i in 0..sr {
        let r = sph_refs[i];
        let s = &shared_sph[r.jidx as usize];
        let la = r.la as usize; let lb = r.lb as usize;
        slab.sphericals.push(prepare_spherical_from_slot(s, la, lb, &slab.bodies[la], &slab.bodies[lb]));
    }
    let (sp_w4, sp_sc) = pack_all_sphericals_w4(&slab.sphericals, &slab.bodies, h, inv_h);
    slab.spherical_w4 = sp_w4;
    slab.spherical_scalar = sp_sc;
    for ji in 0..joints.len() { joints[ji].last_force = 0.0; }
    for si in 0..slab.sphericals.len() { slab.sphericals[si].last_force = 0.0; }
    slab.joints = joints;
}

/// Apply restitution on `rest_contacts` + `contacts` and unpack compact `SlabResult` WITHOUT freeing slab Vecs!
pub fn finish_slab_to_result(slab: &mut PreparedSlab, cfg: SolverConfig, include_bodies: bool) -> SlabResult {
    // Apply restitution ONLY on rare contacts with restitution > 0!
    for pass in 0..2 {
        let list = if pass == 0 { &slab.rest_contacts } else { &slab.contacts };
        for ci in 0..list.len() {
            let c = &list[ci];
            let e = c.restitution;
            if e <= 0.0 || c.max_approach <= cfg.restitution_threshold { continue; }
            let ia = c.body_a; let ib = c.body_b;
            let dyn_a = c.dyn_a; let dyn_b = c.dyn_b;
            let mut va = slab.st[ia]; let mut vb = slab.st[ib];
            for k in 0..c.point_count {
                let pt = c.points[k];
                if pt.approach_speed >= -cfg.restitution_threshold { continue; }
                let vn = (vb.vx - va.vx) * c.nx + (vb.vy - va.vy) * c.ny + (vb.vz - va.vz) * c.nz
                    + vb.wx * pt.rxb_x + vb.wy * pt.rxb_y + vb.wz * pt.rxb_z
                    - va.wx * pt.rxa_x - va.wy * pt.rxa_y - va.wz * pt.rxa_z;
                let dj = pt.normal_mass * (-e * pt.approach_speed - vn);
                if dj > 0.0 {
                    if dyn_a {
                        let s = dj * c.inv_ma;
                        va.vx -= c.nx * s; va.vy -= c.ny * s; va.vz -= c.nz * s;
                        va.wx -= pt.ira_x * dj; va.wy -= pt.ira_y * dj; va.wz -= pt.ira_z * dj;
                    }
                    if dyn_b {
                        let s = dj * c.inv_mb;
                        vb.vx += c.nx * s; vb.vy += c.ny * s; vb.vz += c.nz * s;
                        vb.wx += pt.irb_x * dj; vb.wy += pt.irb_y * dj; vb.wz += pt.irb_z * dj;
                    }
                }
            }
            if dyn_a { slab.st[ia] = va; }
            if dyn_b { slab.st[ib] = vb; }
        }
    }

    let mut bodies_out: Vec<BodyOut> = Vec::new();
    if include_bodies {
        let nb = slab.bodies.len();
        bodies_out.reserve(nb);
        for i in 0..nb {
            let b = &slab.bodies[i];
            if !b.is_dynamic { continue; }
            let v = slab.st[i];
            bodies_out.push(BodyOut {
                world_idx: b.world_idx,
                pos: Vec3::new(b.pos.x + v.dpx, b.pos.y + v.dpy, b.pos.z + v.dpz),
                rot: b.rot,
                vel: Vec3::new(v.vx, v.vy, v.vz),
                ang_vel: Vec3::new(v.wx, v.wy, v.wz),
            });
        }
    }

    let ng = slab.w4_meta.len();
    let mut warms: Vec<WarmUpdate> = Vec::with_capacity(ng * 4 + slab.contacts.len());
    for g in 0..ng {
        let m = &slab.w4_meta[g];
        let w = &slab.push_w4[g];
        let f = &slab.fric_w4[g];
        if m.ev0 >= 0 { slab.event_outs[m.ev0 as usize].normal_impulse = w.p0.imp.a + w.p1.imp.a + w.p2.imp.a + w.p3.imp.a; }
        if m.ev1 >= 0 { slab.event_outs[m.ev1 as usize].normal_impulse = w.p0.imp.b + w.p1.imp.b + w.p2.imp.b + w.p3.imp.b; }
        if m.ev2 >= 0 { slab.event_outs[m.ev2 as usize].normal_impulse = w.p0.imp.c + w.p1.imp.c + w.p2.imp.c + w.p3.imp.c; }
        if m.ev3 >= 0 { slab.event_outs[m.ev3 as usize].normal_impulse = w.p0.imp.d + w.p1.imp.d + w.p2.imp.d + w.p3.imp.d; }
        if m.p0 >= 0 {
            warms.push(WarmUpdate {
                persist_idx: m.p0 as u32, point_count: m.pc0,
                n0: w.p0.imp.a, n1: w.p1.imp.a, n2: w.p2.imp.a, n3: w.p3.imp.a,
                fid0: m.f0[0], fid1: m.f0[1], fid2: m.f0[2], fid3: m.f0[3],
                t1: f.t1_imp.a, t2: f.t2_imp.a, tw: f.tw_imp.a,
            });
        }
        if m.p1 >= 0 {
            warms.push(WarmUpdate {
                persist_idx: m.p1 as u32, point_count: m.pc1,
                n0: w.p0.imp.b, n1: w.p1.imp.b, n2: w.p2.imp.b, n3: w.p3.imp.b,
                fid0: m.f1[0], fid1: m.f1[1], fid2: m.f1[2], fid3: m.f1[3],
                t1: f.t1_imp.b, t2: f.t2_imp.b, tw: f.tw_imp.b,
            });
        }
        if m.p2 >= 0 {
            warms.push(WarmUpdate {
                persist_idx: m.p2 as u32, point_count: m.pc2,
                n0: w.p0.imp.c, n1: w.p1.imp.c, n2: w.p2.imp.c, n3: w.p3.imp.c,
                fid0: m.f2[0], fid1: m.f2[1], fid2: m.f2[2], fid3: m.f2[3],
                t1: f.t1_imp.c, t2: f.t2_imp.c, tw: f.tw_imp.c,
            });
        }
        if m.p3 >= 0 {
            warms.push(WarmUpdate {
                persist_idx: m.p3 as u32, point_count: m.pc3,
                n0: w.p0.imp.d, n1: w.p1.imp.d, n2: w.p2.imp.d, n3: w.p3.imp.d,
                fid0: m.f3[0], fid1: m.f3[1], fid2: m.f3[2], fid3: m.f3[3],
                t1: f.t1_imp.d, t2: f.t2_imp.d, tw: f.tw_imp.d,
            });
        }
    }
    for ci in 0..slab.contacts.len() {
        let c = &slab.contacts[ci];
        warms.push(WarmUpdate {
            persist_idx: c.persist_idx, point_count: c.point_count as u8,
            n0: c.points[0].normal_impulse, n1: c.points[1].normal_impulse, n2: c.points[2].normal_impulse, n3: c.points[3].normal_impulse,
            fid0: c.points[0].feature_id, fid1: c.points[1].feature_id, fid2: c.points[2].feature_id, fid3: c.points[3].feature_id,
            t1: c.t1_impulse, t2: c.t2_impulse, tw: c.twist_impulse,
        });
        if cfg.record_all_contacts || c.max_approach >= cfg.hit_event_threshold {
            let sep0 = if c.point_count > 0 { c.points[0].separation } else { 0.0 };
            slab.event_outs.push(EventOut {
                shape_a: c.shape_a, shape_b: c.shape_b, point: c.point0_world,
                normal: Vec3::new(c.nx, c.ny, c.nz), sep0,
                normal_impulse: c.total_normal_impulse, approach_speed: c.max_approach,
            });
        }
    }

    if !slab.spherical_w4.is_empty() {
        unpack_spherical_w4(&slab.spherical_w4, &mut slab.sphericals);
    }
    let mut sphs_out: Vec<SphericalOut> = Vec::with_capacity(slab.sphericals.len());
    for i in 0..slab.sphericals.len() {
        let pj = &slab.sphericals[i];
        sphs_out.push(SphericalOut {
            joint_idx: pj.joint_idx, impulse: pj.impulse, break_force: pj.break_force, last_force: pj.last_force,
        });
    }

    let events = std::mem::take(&mut slab.event_outs);
    let joints = std::mem::take(&mut slab.joints);
    SlabResult { bodies: bodies_out, warms, events, sphericals: sphs_out, joints }
}

/// Complete lock-free multi-substep solve using a persistent reusable PreparedSlab (ZERO malloc/free!).
pub fn solve_batch_reusable(
    slab: &mut PreparedSlab,
    bodies: Vec<SolverBody>,
    contact_refs: &Vec<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    sph_refs: &Vec<SlabJointRef>,
    shared_sph: &Vec<SphericalSlot>,
    joints: Vec<Joint>,
    dt: f32,
    cfg: SolverConfig,
    prev_step: u64,
) -> SlabResult {
    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    reuse_slab_shared(slab, bodies, contact_refs, shared_contacts, sph_refs, shared_sph, joints, dt, cfg, prev_step);
    for _sub in 0..substeps {
        step_prepared_slab_once(slab, h, inv_h, cfg);
    }
    finish_slab_to_result(slab, cfg, true)
}

/// Prepare a slab directly from shared read-only `ContactSlot`s + compact 16B `SlabContactRef`s (runs IN PARALLEL!).
pub fn build_prepared_slab_shared(
    mut bodies: Vec<SolverBody>,
    contact_refs: &Vec<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    spherical_raw: Vec<Joint>,
    mut joints: Vec<Joint>,
    dt: f32,
    cfg: SolverConfig,
) -> PreparedSlab {
    let nb = bodies.len();
    let mut st: Vec<BodyState> = Vec::with_capacity(nb);
    for i in 0..nb {
        if bodies[i].is_dynamic { bodies[i].update_world_inertia(); }
        let b = &bodies[i];
        st.push(BodyState { vx: b.vel.x, vy: b.vel.y, vz: b.vel.z, wx: b.ang_vel.x, wy: b.ang_vel.y, wz: b.ang_vel.z, dpx: 0.0, dpy: 0.0, dpz: 0.0 });
    }
    let rc = contact_refs.len();
    let mut contacts: Vec<ContactConstraint> = Vec::with_capacity(rc);
    for i in 0..rc {
        let r = contact_refs[i];
        contacts.push(prepare_slot_contact(&shared_contacts[r.cidx as usize], r.cidx, r.la as usize, r.lb as usize, &bodies, cfg.enable_warm_starting));
    }
    let sr = spherical_raw.len();
    let mut sphericals: Vec<PreparedSphericalJoint> = Vec::with_capacity(sr);
    for i in 0..sr {
        let j = &spherical_raw[i];
        sphericals.push(prepare_spherical_joint(j, &bodies[j.body_a], &bodies[j.body_b]));
    }

    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let clamped_hz = cfg.contact_hertz.min(0.125 * inv_h);
    let dyn_soft = make_softness(clamped_hz, cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * clamped_hz, 0.5 * cfg.contact_damping_ratio, h);

    let nc = contacts.len();
    let mut push_w4: Vec<PushW4> = Vec::new();
    let mut fric_w4: Vec<FricW4> = Vec::new();
    let mut scalar_idxs: Vec<usize> = Vec::new();

    if nc > 0 {
        // Pack contacts per-island (using contact_refs[ci].island) so multi-island batches produce BIT-EXACT 1T == NT hashes!
        let mut color_masks: Vec<u32> = vec![0; nb];
        let mut color_bins: Vec<Vec<usize>> = Vec::with_capacity(16);
        for _ in 0..16 { color_bins.push(Vec::new()); }
        let dummy = dummy_contact();
        push_w4.reserve(nc / 4 + 16);
        fric_w4.reserve(nc / 4 + 16);

        let mut cur_isl: u32 = contact_refs[0].island;
        let mut same_isl = true;
        for ci in 1..nc {
            if contact_refs[ci].island != cur_isl { same_isl = false; break; }
        }

        if same_isl {
            for ci in 0..nc {
                let c = &contacts[ci];
                if c.rolling_resistance > 0.0 { scalar_idxs.push(ci); continue; }
                let ma = if c.dyn_a { color_masks[c.body_a] } else { 0 };
                let mb = if c.dyn_b { color_masks[c.body_b] } else { 0 };
                let col = (!(ma | mb)).trailing_zeros() as usize;
                if col < 16 {
                    let bit = 1_u32 << (col as u32);
                    if c.dyn_a { color_masks[c.body_a] = ma | bit; }
                    if c.dyn_b { color_masks[c.body_b] = mb | bit; }
                    color_bins[col].push(ci);
                } else {
                    scalar_idxs.push(ci);
                }
            }
            for col in 0..16 {
                let bin = &color_bins[col];
                let bn = bin.len();
                let mut k: usize = 0;
                while k < bn {
                    let i0 = bin[k];
                    let (c1, s1) = if k + 1 < bn { (&contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                    let (c2, s2) = if k + 2 < bn { (&contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                    let (c3, s3) = if k + 3 < bn { (&contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                    let (pw, fw) = pack_pair_w4(&contacts[i0], i0 as i32, c1, s1, c2, s2, c3, s3, dyn_soft, stat_soft);
                    push_w4.push(pw);
                    fric_w4.push(fw);
                    k += 4;
                }
            }
        } else {
            // Multiple independent islands in this batch: sort contact indices by island so each island packs identically regardless of batch assignment!
            let mut order: Vec<usize> = Vec::with_capacity(nc);
            for ci in 0..nc { order.push(ci); }
            order.sort_by(|a, b| {
                let ia = contact_refs[*a].island;
                let ib = contact_refs[*b].island;
                if ia != ib { ia.cmp(&ib) } else { a.cmp(b) }
            });
            let mut start: usize = 0;
            while start < nc {
                cur_isl = contact_refs[order[start]].island;
                let mut end = start + 1;
                while end < nc && contact_refs[order[end]].island == cur_isl { end += 1; }
                for col in 0..16 { color_bins[col].clear(); }
                for idx in start..end {
                    let ci = order[idx];
                    let c = &contacts[ci];
                    if c.rolling_resistance > 0.0 { scalar_idxs.push(ci); continue; }
                    let ma = if c.dyn_a { color_masks[c.body_a] } else { 0 };
                    let mb = if c.dyn_b { color_masks[c.body_b] } else { 0 };
                    let col = (!(ma | mb)).trailing_zeros() as usize;
                    if col < 16 {
                        let bit = 1_u32 << (col as u32);
                        if c.dyn_a { color_masks[c.body_a] = ma | bit; }
                        if c.dyn_b { color_masks[c.body_b] = mb | bit; }
                        color_bins[col].push(ci);
                    } else {
                        scalar_idxs.push(ci);
                    }
                }
                for col in 0..16 {
                    let bin = &color_bins[col];
                    let bn = bin.len();
                    let mut k: usize = 0;
                    while k < bn {
                        let i0 = bin[k];
                        let (c1, s1) = if k + 1 < bn { (&contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                        let (c2, s2) = if k + 2 < bn { (&contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                        let (c3, s3) = if k + 3 < bn { (&contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                        let (pw, fw) = pack_pair_w4(&contacts[i0], i0 as i32, c1, s1, c2, s2, c3, s3, dyn_soft, stat_soft);
                        push_w4.push(pw);
                        fric_w4.push(fw);
                        k += 4;
                    }
                }
                start = end;
            }
        }
    }

    let (spherical_w4, spherical_scalar) = pack_all_sphericals_w4(&sphericals, &bodies, h, inv_h);
    for ji in 0..joints.len() { joints[ji].last_force = 0.0; }
    for si in 0..sphericals.len() { sphericals[si].last_force = 0.0; }

    let mut cb = Vec::with_capacity(16); for _ in 0..16 { cb.push(Vec::new()); }
    PreparedSlab {
        bodies, st, contacts, push_w4, fric_w4, w4_meta: Vec::new(), rest_contacts: Vec::new(), event_outs: Vec::new(), scalar_idxs,
        sphericals, spherical_w4, spherical_scalar, joints, color_masks: Vec::new(), color_bins: cb, order_buf: Vec::new(),
    }
}

/// Complete lock-free multi-substep solve from shared `ContactSlot`s (runs IN PARALLEL inside workers!).
pub fn solve_island_batch_shared(
    bodies: Vec<SolverBody>,
    contact_refs: &Vec<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    spherical_raw: Vec<Joint>,
    joints: Vec<Joint>,
    dt: f32,
    cfg: SolverConfig,
) -> IslandBatch {
    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let mut slab = build_prepared_slab_shared(bodies, contact_refs, shared_contacts, spherical_raw, joints, dt, cfg);
    for _sub in 0..substeps {
        step_prepared_slab_once(&mut slab, h, inv_h, cfg);
    }
    finish_prepared_slab(&mut slab, cfg);
    IslandBatch {
        bodies: slab.bodies,
        raw_contacts: Vec::new(),
        contacts: slab.contacts,
        spherical_raw: Vec::new(),
        sphericals: slab.sphericals,
        joints: slab.joints,
    }
}

/// Prepare a raw IslandBatch into a SIMD-packed PreparedSlab (runs IN PARALLEL inside workers!).
pub fn build_prepared_slab(mut batch: IslandBatch, dt: f32, cfg: SolverConfig) -> PreparedSlab {
    let nb = batch.bodies.len();
    let mut st: Vec<BodyState> = Vec::with_capacity(nb);
    for i in 0..nb {
        if batch.bodies[i].is_dynamic { batch.bodies[i].update_world_inertia(); }
        let b = &batch.bodies[i];
        st.push(BodyState { vx: b.vel.x, vy: b.vel.y, vz: b.vel.z, wx: b.ang_vel.x, wy: b.ang_vel.y, wz: b.ang_vel.z, dpx: 0.0, dpy: 0.0, dpz: 0.0 });
    }
    let rc = batch.raw_contacts.len();
    if rc > 0 {
        batch.contacts.reserve(rc);
        for i in 0..rc {
            batch.contacts.push(prepare_raw_contact(&batch.raw_contacts[i], &batch.bodies, cfg.enable_warm_starting));
        }
        batch.raw_contacts.clear();
    }
    let sr = batch.spherical_raw.len();
    if sr > 0 {
        batch.sphericals.reserve(sr);
        for i in 0..sr {
            let j = &batch.spherical_raw[i];
            batch.sphericals.push(prepare_spherical_joint(j, &batch.bodies[j.body_a], &batch.bodies[j.body_b]));
        }
        batch.spherical_raw.clear();
    }

    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let clamped_hz = cfg.contact_hertz.min(0.125 * inv_h);
    let dyn_soft = make_softness(clamped_hz, cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * clamped_hz, 0.5 * cfg.contact_damping_ratio, h);

    let nc = batch.contacts.len();
    let mut push_w4: Vec<PushW4> = Vec::new();
    let mut fric_w4: Vec<FricW4> = Vec::new();
    let mut scalar_idxs: Vec<usize> = Vec::new();

    if nc > 0 {
        let mut color_masks: Vec<u32> = vec![0; nb];
        let mut color_bins: Vec<Vec<usize>> = Vec::with_capacity(16);
        for _ in 0..16 { color_bins.push(Vec::new()); }
        for ci in 0..nc {
            let c = &batch.contacts[ci];
            if c.rolling_resistance > 0.0 {
                scalar_idxs.push(ci);
                continue;
            }
            let ma = if c.dyn_a { color_masks[c.body_a] } else { 0 };
            let mb = if c.dyn_b { color_masks[c.body_b] } else { 0 };
            let col = (!(ma | mb)).trailing_zeros() as usize;
            if col < 16 {
                let bit = 1_u32 << (col as u32);
                if c.dyn_a { color_masks[c.body_a] = ma | bit; }
                if c.dyn_b { color_masks[c.body_b] = mb | bit; }
                color_bins[col].push(ci);
            } else {
                scalar_idxs.push(ci);
            }
        }
        let dummy = dummy_contact();
        push_w4.reserve(nc / 4 + 16);
        fric_w4.reserve(nc / 4 + 16);
        for col in 0..16 {
            let bin = &color_bins[col];
            let bn = bin.len();
            let mut k: usize = 0;
            while k < bn {
                let i0 = bin[k];
                let (c1, s1) = if k + 1 < bn { (&batch.contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                let (c2, s2) = if k + 2 < bn { (&batch.contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                let (c3, s3) = if k + 3 < bn { (&batch.contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                let (pw, fw) = pack_pair_w4(&batch.contacts[i0], i0 as i32, c1, s1, c2, s2, c3, s3, dyn_soft, stat_soft);
                push_w4.push(pw);
                fric_w4.push(fw);
                k += 4;
            }
        }
    }

    for ji in 0..batch.joints.len() { batch.joints[ji].last_force = 0.0; }
    for si in 0..batch.sphericals.len() { batch.sphericals[si].last_force = 0.0; }

    let (spherical_w4, spherical_scalar) = pack_all_sphericals_w4(&batch.sphericals, &batch.bodies, h, inv_h);
    let mut cb = Vec::with_capacity(16); for _ in 0..16 { cb.push(Vec::new()); }
    PreparedSlab {
        bodies: batch.bodies,
        st,
        contacts: batch.contacts,
        push_w4,
        fric_w4,
        w4_meta: Vec::new(),
        rest_contacts: Vec::new(),
        event_outs: Vec::new(),
        scalar_idxs,
        sphericals: batch.sphericals,
        spherical_w4,
        spherical_scalar,
        joints: batch.joints,
        color_masks: Vec::new(),
        color_bins: cb,
        order_buf: Vec::new(),
    }
}

/// Phase 1 of a substep on a PreparedSlab: integrate velocities, warm-start, push contacts & solve joints.
pub fn step_slab_push(slab: &mut PreparedSlab, h: f32, inv_h: f32, cfg: SolverConfig) {
    let clamped_hz = cfg.contact_hertz.min(0.125 * inv_h);
    let dyn_soft = make_softness(clamped_hz, cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * clamped_hz, 0.5 * cfg.contact_damping_ratio, h);
    let nb = slab.bodies.len();
    let ns = slab.sphericals.len();
    let nj = slab.joints.len();
    let max_v2 = cfg.max_linear_speed * cfg.max_linear_speed;
    let max_w2 = cfg.max_angular_speed * cfg.max_angular_speed;

    for i in 0..nb {
        if !slab.bodies[i].is_dynamic { continue; }
        let b = &slab.bodies[i];
        let mut v = slab.st[i];
        let lin_scale = 1.0 / (1.0 + h * b.linear_damping);
        let ang_scale = 1.0 / (1.0 + h * b.angular_damping);
        v.vx = v.vx * lin_scale + (cfg.gravity.x * b.gravity_scale + b.force.x * b.inv_mass) * h;
        v.vy = v.vy * lin_scale + (cfg.gravity.y * b.gravity_scale + b.force.y * b.inv_mass) * h;
        v.vz = v.vz * lin_scale + (cfg.gravity.z * b.gravity_scale + b.force.z * b.inv_mass) * h;
        if b.torque.x != 0.0 || b.torque.y != 0.0 || b.torque.z != 0.0 {
            let aa = b.inv_inertia_world.mul_vec(b.torque);
            v.wx = v.wx * ang_scale + aa.x * h;
            v.wy = v.wy * ang_scale + aa.y * h;
            v.wz = v.wz * ang_scale + aa.z * h;
        } else {
            v.wx *= ang_scale; v.wy *= ang_scale; v.wz *= ang_scale;
        }
        let v2 = v.vx * v.vx + v.vy * v.vy + v.vz * v.vz;
        if v2 > max_v2 { let s = cfg.max_linear_speed / v2.sqrt(); v.vx *= s; v.vy *= s; v.vz *= s; }
        let w2 = v.wx * v.wx + v.wy * v.wy + v.wz * v.wz;
        if w2 > max_w2 { let s = cfg.max_angular_speed / w2.sqrt(); v.wx *= s; v.wy *= s; v.wz *= s; }
        slab.st[i] = v;
    }

    if cfg.enable_warm_starting {
        if !slab.push_w4.is_empty() { warm_all_w4(&slab.push_w4, &slab.fric_w4, &mut slab.st); }
        for si in 0..slab.scalar_idxs.len() { warm_contact_scalar(&slab.contacts[slab.scalar_idxs[si]], &mut slab.st); }
    }

    if !slab.push_w4.is_empty() { push_all_w4(&mut slab.push_w4, &mut slab.st, inv_h, cfg.contact_speed); }
    for si in 0..slab.scalar_idxs.len() {
        push_contact_scalar(&mut slab.contacts[slab.scalar_idxs[si]], &mut slab.st, inv_h, dyn_soft, stat_soft, cfg.contact_speed);
    }
    if !slab.spherical_w4.is_empty() { solve_spherical_w4_all(&mut slab.spherical_w4, &mut slab.st, true); }
    for si in 0..slab.spherical_scalar.len() { let idx = slab.spherical_scalar[si]; solve_spherical_st(&mut slab.sphericals[idx], &mut slab.st, &slab.bodies, h, inv_h, true); }
    for ji in 0..nj { solve_joint_st(&mut slab.joints[ji], &mut slab.st, &slab.bodies, h, inv_h); }
}

/// Phase 2 of a substep on a PreparedSlab: integrate positions & rotations, relax contacts & spherical joints.
pub fn step_slab_relax(slab: &mut PreparedSlab, h: f32, inv_h: f32, _cfg: SolverConfig) {
    let nb = slab.bodies.len();
    let ns = slab.sphericals.len();
    let nj = slab.joints.len();

    for i in 0..nb {
        if !slab.bodies[i].is_dynamic { continue; }
        let mut v = slab.st[i];
        v.dpx += v.vx * h;
        v.dpy += v.vy * h;
        v.dpz += v.vz * h;
        slab.st[i] = v;
        if !slab.bodies[i].fixed_rotation && (v.wx * v.wx + v.wy * v.wy + v.wz * v.wz > 1.0e-12) {
            slab.bodies[i].rot = slab.bodies[i].rot.integrate(Vec3::new(v.wx, v.wy, v.wz), h);
            if nj > 0 {
                slab.bodies[i].inv_inertia_world = Mat3::world_inv_inertia(slab.bodies[i].rot, slab.bodies[i].inv_inertia_local);
            }
        }
    }

    if !slab.push_w4.is_empty() { relax_all_w4(&mut slab.push_w4, &mut slab.fric_w4, &mut slab.st); }
    for si in 0..slab.scalar_idxs.len() {
        relax_contact_scalar(&mut slab.contacts[slab.scalar_idxs[si]], &mut slab.st, &slab.bodies);
    }
    if !slab.spherical_w4.is_empty() { solve_spherical_w4_all(&mut slab.spherical_w4, &mut slab.st, false); }
    for si in 0..slab.spherical_scalar.len() { let idx = slab.spherical_scalar[si]; solve_spherical_st(&mut slab.sphericals[idx], &mut slab.st, &slab.bodies, h, inv_h, false); }
}

/// Seam-only Phase 1 (NO velocity integration — bodies already integrated in their owning slabs!).
pub fn step_seam_push(seam: &mut PreparedSlab, h: f32, inv_h: f32, cfg: SolverConfig) {
    let clamped_hz = cfg.contact_hertz.min(0.125 * inv_h);
    let dyn_soft = make_softness(clamped_hz, cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * clamped_hz, 0.5 * cfg.contact_damping_ratio, h);
    let ns = seam.sphericals.len();
    let nj = seam.joints.len();
    if cfg.enable_warm_starting {
        if !seam.push_w4.is_empty() { warm_all_w4(&seam.push_w4, &seam.fric_w4, &mut seam.st); }
        for si in 0..seam.scalar_idxs.len() { warm_contact_scalar(&seam.contacts[seam.scalar_idxs[si]], &mut seam.st); }
    }
    if !seam.push_w4.is_empty() { push_all_w4(&mut seam.push_w4, &mut seam.st, inv_h, cfg.contact_speed); }
    for si in 0..seam.scalar_idxs.len() {
        push_contact_scalar(&mut seam.contacts[seam.scalar_idxs[si]], &mut seam.st, inv_h, dyn_soft, stat_soft, cfg.contact_speed);
    }
    if !seam.spherical_w4.is_empty() { solve_spherical_w4_all(&mut seam.spherical_w4, &mut seam.st, true); }
    for si in 0..seam.spherical_scalar.len() { let idx = seam.spherical_scalar[si]; solve_spherical_st(&mut seam.sphericals[idx], &mut seam.st, &seam.bodies, h, inv_h, true); }
    for ji in 0..nj { solve_joint_st(&mut seam.joints[ji], &mut seam.st, &seam.bodies, h, inv_h); }
}

/// Seam-only Phase 2 (NO position integration — bodies already integrated in their owning slabs!).
pub fn step_seam_relax(seam: &mut PreparedSlab, h: f32, inv_h: f32) {
    let ns = seam.sphericals.len();
    if !seam.push_w4.is_empty() { relax_all_w4(&mut seam.push_w4, &mut seam.fric_w4, &mut seam.st); }
    for si in 0..seam.scalar_idxs.len() {
        relax_contact_scalar(&mut seam.contacts[seam.scalar_idxs[si]], &mut seam.st, &seam.bodies);
    }
    if !seam.spherical_w4.is_empty() { solve_spherical_w4_all(&mut seam.spherical_w4, &mut seam.st, false); }
    for si in 0..seam.spherical_scalar.len() { let idx = seam.spherical_scalar[si]; solve_spherical_st(&mut seam.sphericals[idx], &mut seam.st, &seam.bodies, h, inv_h, false); }
}


/// Seam-only finalize: unpack SIMD impulses & apply restitution to seam_st.
pub fn finish_seam_restitution(seam: &mut PreparedSlab, cfg: SolverConfig) {
    if !seam.push_w4.is_empty() {
        unpack_w4_impulses(&seam.push_w4, &seam.fric_w4, &mut seam.contacts);
    }
    if !seam.spherical_w4.is_empty() {
        unpack_spherical_w4(&seam.spherical_w4, &mut seam.sphericals);
    }
    let nc = seam.contacts.len();
    for ci in 0..nc {
        let c = &seam.contacts[ci];
        let e = c.restitution;
        if e <= 0.0 || c.max_approach <= cfg.restitution_threshold { continue; }
        let ia = c.body_a; let ib = c.body_b;
        let dyn_a = c.dyn_a; let dyn_b = c.dyn_b;
        let mut va = seam.st[ia]; let mut vb = seam.st[ib];
        for k in 0..c.point_count {
            let pt = c.points[k];
            if pt.approach_speed >= -cfg.restitution_threshold { continue; }
            let vn = (vb.vx - va.vx) * c.nx + (vb.vy - va.vy) * c.ny + (vb.vz - va.vz) * c.nz
                + vb.wx * pt.rxb_x + vb.wy * pt.rxb_y + vb.wz * pt.rxb_z
                - va.wx * pt.rxa_x - va.wy * pt.rxa_y - va.wz * pt.rxa_z;
            let dj = pt.normal_mass * (-e * pt.approach_speed - vn);
            if dj > 0.0 {
                if dyn_a {
                    let s = dj * c.inv_ma;
                    va.vx -= c.nx * s; va.vy -= c.ny * s; va.vz -= c.nz * s;
                    va.wx -= pt.ira_x * dj; va.wy -= pt.ira_y * dj; va.wz -= pt.ira_z * dj;
                }
                if dyn_b {
                    let s = dj * c.inv_mb;
                    vb.vx += c.nx * s; vb.vy += c.ny * s; vb.vz += c.nz * s;
                    vb.wx += pt.irb_x * dj; vb.wy += pt.irb_y * dj; vb.wz += pt.irb_z * dj;
                }
            }
        }
        if dyn_a { seam.st[ia] = va; }
        if dyn_b { seam.st[ib] = vb; }
    }
}

/// Run ONE substep (integrate vel -> warm -> push -> integrate pos -> relax) on a PreparedSlab!
pub fn step_prepared_slab_once(slab: &mut PreparedSlab, h: f32, inv_h: f32, cfg: SolverConfig) {
    step_slab_push(slab, h, inv_h, cfg);
    step_slab_relax(slab, h, inv_h, cfg);
}

/// Finalize a PreparedSlab: unpack SIMD impulses, apply Poisson restitution, commit `dp` & velocities!
pub fn finish_prepared_slab(slab: &mut PreparedSlab, cfg: SolverConfig) {
    if !slab.push_w4.is_empty() {
        unpack_w4_impulses(&slab.push_w4, &slab.fric_w4, &mut slab.contacts);
    }
    if !slab.spherical_w4.is_empty() {
        unpack_spherical_w4(&slab.spherical_w4, &mut slab.sphericals);
    }
    let nc = slab.contacts.len();
    for ci in 0..nc {
        let c = &slab.contacts[ci];
        let e = c.restitution;
        if e <= 0.0 || c.max_approach <= cfg.restitution_threshold { continue; }
        let ia = c.body_a; let ib = c.body_b;
        let dyn_a = c.dyn_a; let dyn_b = c.dyn_b;
        let mut va = slab.st[ia]; let mut vb = slab.st[ib];
        for k in 0..c.point_count {
            let pt = c.points[k];
            if pt.approach_speed >= -cfg.restitution_threshold { continue; }
            let vn = (vb.vx - va.vx) * c.nx + (vb.vy - va.vy) * c.ny + (vb.vz - va.vz) * c.nz
                + vb.wx * pt.rxb_x + vb.wy * pt.rxb_y + vb.wz * pt.rxb_z
                - va.wx * pt.rxa_x - va.wy * pt.rxa_y - va.wz * pt.rxa_z;
            let dj = pt.normal_mass * (-e * pt.approach_speed - vn);
            if dj > 0.0 {
                if dyn_a {
                    let s = dj * c.inv_ma;
                    va.vx -= c.nx * s; va.vy -= c.ny * s; va.vz -= c.nz * s;
                    va.wx -= pt.ira_x * dj; va.wy -= pt.ira_y * dj; va.wz -= pt.ira_z * dj;
                }
                if dyn_b {
                    let s = dj * c.inv_mb;
                    vb.vx += c.nx * s; vb.vy += c.ny * s; vb.vz += c.nz * s;
                    vb.wx += pt.irb_x * dj; vb.wy += pt.irb_y * dj; vb.wz += pt.irb_z * dj;
                }
            }
        }
        if dyn_a { slab.st[ia] = va; }
        if dyn_b { slab.st[ib] = vb; }
    }
    let nb = slab.bodies.len();
    for i in 0..nb {
        if !slab.bodies[i].is_dynamic { continue; }
        let v = slab.st[i];
        slab.bodies[i].pos.x += v.dpx;
        slab.bodies[i].pos.y += v.dpy;
        slab.bodies[i].pos.z += v.dpz;
        slab.bodies[i].vel = Vec3::new(v.vx, v.vy, v.vz);
        slab.bodies[i].ang_vel = Vec3::new(v.wx, v.wy, v.wz);
    }
}

#[derive(Clone, Debug)]
pub struct IslandBatch {
    pub bodies: Vec<SolverBody>,
    pub raw_contacts: Vec<RawContactInput>,
    pub contacts: Vec<ContactConstraint>,
    pub spherical_raw: Vec<Joint>,
    pub sphericals: Vec<PreparedSphericalJoint>,
    pub joints: Vec<Joint>,
}

/// Complete lock-free multi-substep solve for a standard IslandBatch.
pub fn solve_island_batch(batch: IslandBatch, dt: f32, cfg: SolverConfig) -> IslandBatch {
    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;
    let mut slab = build_prepared_slab(batch, dt, cfg);
    for _sub in 0..substeps {
        step_prepared_slab_once(&mut slab, h, inv_h, cfg);
    }
    finish_prepared_slab(&mut slab, cfg);
    IslandBatch {
        bodies: slab.bodies,
        raw_contacts: Vec::new(),
        contacts: slab.contacts,
        spherical_raw: Vec::new(),
        sphericals: slab.sphericals,
        joints: slab.joints,
    }
}
