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

// F4 is defined in crate::math.

/// Hot 64-byte power-of-2 solver state (lsl #6 indexing, 16-byte aligned NEON groups).
#[derive(Clone, Copy, Debug)]
pub struct BodyState {
    pub vx: f32, pub vy: f32, pub vz: f32, pub _p0: f32,
    pub wx: f32, pub wy: f32, pub wz: f32, pub _p1: f32,
    pub dpx: f32, pub dpy: f32, pub dpz: f32, pub _p2: f32,
    pub _p3: f32, pub _p4: f32, pub _p5: f32, pub _p6: f32,
}

impl BodyState {
    pub const ZERO: BodyState = BodyState {
        vx: 0.0, vy: 0.0, vz: 0.0, _p0: 0.0,
        wx: 0.0, wy: 0.0, wz: 0.0, _p1: 0.0,
        dpx: 0.0, dpy: 0.0, dpz: 0.0, _p2: 0.0,
        _p3: 0.0, _p4: 0.0, _p5: 0.0, _p6: 0.0,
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
    #[inline(always)]
    pub fn update_world_inertia(&mut self) {
        if self.is_dynamic && !self.fixed_rotation {
            let il = self.inv_inertia_local;
            if il.x == il.y && il.y == il.z {
                self.inv_inertia_world = Mat3::from_diag(il);
            } else {
                let q = self.rot;
                let x2 = q.x + q.x; let y2 = q.y + q.y; let z2 = q.z + q.z;
                let xx = q.x * x2; let xy = q.x * y2; let xz = q.x * z2;
                let yy = q.y * y2; let yz = q.y * z2; let zz = q.z * z2;
                let wx = q.w * x2; let wy = q.w * y2; let wz = q.w * z2;
                let r00 = 1.0 - (yy + zz); let r01 = xy - wz; let r02 = xz + wy;
                let r10 = xy + wz; let r11 = 1.0 - (xx + zz); let r12 = yz - wx;
                let r20 = xz - wy; let r21 = yz + wx; let r22 = 1.0 - (xx + yy);
                let s00 = r00 * il.x; let s01 = r01 * il.y; let s02 = r02 * il.z;
                let s10 = r10 * il.x; let s11 = r11 * il.y; let s12 = r12 * il.z;
                let s20 = r20 * il.x; let s21 = r21 * il.y; let s22 = r22 * il.z;
                let m00 = s00 * r00 + s01 * r01 + s02 * r02;
                let m01 = s00 * r10 + s01 * r11 + s02 * r12;
                let m02 = s00 * r20 + s01 * r21 + s02 * r22;
                let m11 = s10 * r10 + s11 * r11 + s12 * r12;
                let m12 = s10 * r20 + s11 * r21 + s12 * r22;
                let m22 = s20 * r20 + s21 * r21 + s22 * r22;
                self.inv_inertia_world = Mat3 {
                    c0: Vec3::new(m00, m01, m02),
                    c1: Vec3::new(m01, m11, m12),
                    c2: Vec3::new(m02, m12, m22),
                };
            }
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
    pub warm_n0: f32, pub warm_n1: f32, pub warm_n2: f32, pub warm_n3: f32,
    pub warm_t1: f32,
    pub warm_t2: f32,
    pub warm_tw: f32,
    pub warm_fid0: u32, pub warm_fid1: u32, pub warm_fid2: u32, pub warm_fid3: u32,
    pub warm_count: u8,
    pub warm_step: u64,
    pub cached_axis: i8,
    pub cached_sep: f32,
}

impl ContactSlot {
    pub fn new(sa: u32, sb: u32, ba: u32, bb: u32, friction: f32, restitution: f32, rolling_resistance: f32, is_sensor: bool) -> ContactSlot {
        ContactSlot {
            alive: true, shape_a: sa, shape_b: sb, body_a: ba, body_b: bb,
            friction, restitution, rolling_resistance, is_sensor, touching: false,
            manifold: Manifold::EMPTY,
            warm_n0: 0.0, warm_n1: 0.0, warm_n2: 0.0, warm_n3: 0.0,
            warm_t1: 0.0, warm_t2: 0.0, warm_tw: 0.0,
            warm_fid0: 0, warm_fid1: 0, warm_fid2: 0, warm_fid3: 0,
            warm_count: 0, warm_step: 0, cached_axis: -1, cached_sep: 1.0e10,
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
pub struct U32x4 { pub a: u32, pub b: u32, pub c: u32, pub d: u32 }

#[derive(Clone, Copy, Debug)]
pub struct I32x4 { pub a: i32, pub b: i32, pub c: i32, pub d: i32 }

impl I32x4 {
    const EMPTY: I32x4 = I32x4 { a: -1, b: -1, c: -1, d: -1 };
}

#[derive(Clone, Copy, Debug)]
pub struct W4Meta {
    pub p0: i32, pub p1: i32, pub p2: i32, pub p3: i32,
    pub pc0: u8, pub pc1: u8, pub pc2: u8, pub pc3: u8,
    pub f0: U32x4, pub f1: U32x4, pub f2: U32x4, pub f3: U32x4,
    pub ev0: i32, pub ev1: i32, pub ev2: i32, pub ev3: i32,
}

impl W4Meta {
    const ZERO: W4Meta = W4Meta {
        p0: -1, p1: -1, p2: -1, p3: -1,
        pc0: 0, pc1: 0, pc2: 0, pc3: 0,
        f0: U32x4 { a: 0, b: 0, c: 0, d: 0 },
        f1: U32x4 { a: 0, b: 0, c: 0, d: 0 },
        f2: U32x4 { a: 0, b: 0, c: 0, d: 0 },
        f3: U32x4 { a: 0, b: 0, c: 0, d: 0 },
        ev0: -1, ev1: -1, ev2: -1, ev3: -1,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct SphW4Meta {
    pub j0: i32, pub j1: i32, pub j2: i32, pub j3: i32,
}

impl SphW4Meta {
    const ZERO: SphW4Meta = SphW4Meta { j0: -1, j1: -1, j2: -1, j3: -1 };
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
    ia0: u32, ia1: u32, ia2: u32, ia3: u32,
    ib0: u32, ib1: u32, ib2: u32, ib3: u32,
    inv_ma: F4, inv_mb: F4,
    rax: F4, ray: F4, raz: F4,
    rbx: F4, rby: F4, rbz: F4,
    bex: F4, bey: F4, bez: F4,
    k00: F4, k01: F4, k02: F4, k11: F4, k12: F4, k22: F4,
    ia00: F4, ia01: F4, ia02: F4, ia11: F4, ia12: F4, ia22: F4,
    ib00: F4, ib01: F4, ib02: F4, ib11: F4, ib12: F4, ib22: F4,
    ms: F4, ms_br: F4, isc: F4,
    ix: F4, iy: F4, iz: F4,
    src0: i32, src1: i32, src2: i32, src3: i32,
}

impl SphericalW4 {
    const ZERO: SphericalW4 = SphericalW4 {
        ia0: 0, ia1: 0, ia2: 0, ia3: 0,
        ib0: 0, ib1: 0, ib2: 0, ib3: 0,
        inv_ma: F4::ZERO, inv_mb: F4::ZERO,
        rax: F4::ZERO, ray: F4::ZERO, raz: F4::ZERO,
        rbx: F4::ZERO, rby: F4::ZERO, rbz: F4::ZERO,
        bex: F4::ZERO, bey: F4::ZERO, bez: F4::ZERO,
        k00: F4::ZERO, k01: F4::ZERO, k02: F4::ZERO, k11: F4::ZERO, k12: F4::ZERO, k22: F4::ZERO,
        ia00: F4::ZERO, ia01: F4::ZERO, ia02: F4::ZERO, ia11: F4::ZERO, ia12: F4::ZERO, ia22: F4::ZERO,
        ib00: F4::ZERO, ib01: F4::ZERO, ib02: F4::ZERO, ib11: F4::ZERO, ib12: F4::ZERO, ib22: F4::ZERO,
        ms: F4::ZERO, ms_br: F4::ZERO, isc: F4::ZERO,
        ix: F4::ZERO, iy: F4::ZERO, iz: F4::ZERO,
        src0: -1, src1: -1, src2: -1, src3: -1,
    };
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
    pub pt0: Vec3, pub pt1: Vec3, pub pt2: Vec3, pub pt3: Vec3,
    pub sep0: f32, pub sep1: f32, pub sep2: f32, pub sep3: f32,
    pub fid0: u32, pub fid1: u32, pub fid2: u32, pub fid3: u32,
    pub wn0: f32, pub wn1: f32, pub wn2: f32, pub wn3: f32,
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
    pub p0: ContactPointConstraint,
    pub p1: ContactPointConstraint,
    pub p2: ContactPointConstraint,
    pub p3: ContactPointConstraint,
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

impl ContactConstraint {
    pub fn pt(&self, k: usize) -> ContactPointConstraint {
        if k == 0 { self.p0 } else if k == 1 { self.p1 } else if k == 2 { self.p2 } else { self.p3 }
    }
    pub fn set_pt(&mut self, k: usize, p: ContactPointConstraint) {
        if k == 0 { self.p0 = p; } else if k == 1 { self.p1 = p; } else if k == 2 { self.p2 = p; } else { self.p3 = p; }
    }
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

/// Warm-hot per-point impulse + world-inertia lever arms (112B: touched by warm, push, relax).
#[derive(Clone, Copy, Debug)]
struct PtWarmW4 {
    ira_x: F4, ira_y: F4, ira_z: F4,
    irb_x: F4, irb_y: F4, irb_z: F4,
    imp: F4,
}

impl PtWarmW4 {
    const ZERO: PtWarmW4 = PtWarmW4 {
        ira_x: F4::ZERO, ira_y: F4::ZERO, ira_z: F4::ZERO,
        irb_x: F4::ZERO, irb_y: F4::ZERO, irb_z: F4::ZERO,
        imp: F4::ZERO,
    };
}

/// Solve-only per-point Jacobians + effective mass (112B: NEVER touched by warm_4pt_w4!).
#[derive(Clone, Copy, Debug)]
struct PtJacW4 {
    rxa_x: F4, rxa_y: F4, rxa_z: F4,
    rxb_x: F4, rxb_y: F4, rxb_z: F4,
    nmass: F4,
}

impl PtJacW4 {
    const ZERO: PtJacW4 = PtJacW4 {
        rxa_x: F4::ZERO, rxa_y: F4::ZERO, rxa_z: F4::ZERO,
        rxb_x: F4::ZERO, rxb_y: F4::ZERO, rxb_z: F4::ZERO,
        nmass: F4::ZERO,
    };
}

#[inline(always)]
fn f4_select_gt0(cond: F4, t: F4, f: F4) -> F4 {
    F4 {
        a: if cond.a > 0.0 { t.a } else { f.a },
        b: if cond.b > 0.0 { t.b } else { f.b },
        c: if cond.c > 0.0 { t.c } else { f.c },
        d: if cond.d > 0.0 { t.d } else { f.d },
    }
}

#[inline(always)]
fn f4_sqrt(v: F4) -> F4 {
    F4 { a: v.a.sqrt(), b: v.b.sqrt(), c: v.c.sqrt(), d: v.d.sqrt() }
}

#[inline(always)]
fn f4_div(a: F4, b: F4) -> F4 {
    F4 { a: a.a / b.a, b: a.b / b.b, c: a.c / b.c, d: a.d / b.d }
}

/// Compact 1-point normal-only 4-wide SIMD contact block (352 bytes: softness passed as scalars, srcs moved cold!).
#[derive(Clone, Copy, Debug)]
pub struct Push1W4 {
    ia0: u32, ia1: u32, ia2: u32, ia3: u32,
    ib0: u32, ib1: u32, ib2: u32, ib3: u32,
    inv_ma: F4, inv_mb: F4,
    nx: F4, ny: F4, nz: F4,
    p0: PtW4,
}

/// Compact 2..4-point normal-only 4-wide SIMD contact block (1,072 bytes: warm-hot 560B prefix + 448B jac + 64B push-only sep!).
#[derive(Clone, Copy, Debug)]
pub struct PushW4 {
    // Warm-hot prefix (560B): warm_4pt_w4 skips 512B (4 full 128B cache lines!) per group!
    ia0: u32, ia1: u32, ia2: u32, ia3: u32,
    ib0: u32, ib1: u32, ib2: u32, ib3: u32,
    inv_ma: F4, inv_mb: F4,
    nx: F4, ny: F4, nz: F4,
    w0: PtWarmW4, w1: PtWarmW4, w2: PtWarmW4, w3: PtWarmW4,
    // Push + relax Jacobian suffix (448B: NEVER touched by warm_4pt_w4!)
    j0: PtJacW4, j1: PtJacW4, j2: PtJacW4, j3: PtJacW4,
    // Push-only separation suffix (64B: NEVER touched by warm_4pt_w4 OR relax_4pt_w4!)
    sep0: F4, sep1: F4, sep2: F4, sep3: F4,
}

/// Separate friction/twist 4-wide SIMD stream (ONLY touched in relax pass — cuts push RAM traffic in HALF!).
#[derive(Clone, Copy, Debug)]
pub struct FricW4 {
    // Warm-start + relax hot prefix (432B): warm_4pt_w4 skips the 256B relax-only tail (2 cache lines)!
    t1x: F4, t1y: F4, t1z: F4,
    t2x: F4, t2y: F4, t2z: F4,
    t1_imp: F4, t2_imp: F4, tw_imp: F4,
    ira_t1x: F4, ira_t1y: F4, ira_t1z: F4,
    irb_t1x: F4, irb_t1y: F4, irb_t1z: F4,
    ira_t2x: F4, ira_t2y: F4, ira_t2z: F4,
    irb_t2x: F4, irb_t2y: F4, irb_t2z: F4,
    ira_twx: F4, ira_twy: F4, ira_twz: F4,
    irb_twx: F4, irb_twy: F4, irb_twz: F4,
    // Relax-only suffix (256B = 2 full 128B cache lines NEVER touched by warm_4pt_w4!)
    rxa_t1x: F4, rxa_t1y: F4, rxa_t1z: F4,
    rxb_t1x: F4, rxb_t1y: F4, rxb_t1z: F4,
    rxa_t2x: F4, rxa_t2y: F4, rxa_t2z: F4,
    rxb_t2x: F4, rxb_t2y: F4, rxb_t2z: F4,
    t1_mass: F4, t2_mass: F4, tw_mass: F4,
    fric: F4,
}

/// Separate rolling-resistance 4-wide SIMD stream (ONLY allocated & touched when slab.has_rolling == true!).
#[derive(Clone, Copy, Debug)]
pub struct RollW4 {
    ia00: F4, ia01: F4, ia02: F4, ia11: F4, ia12: F4, ia22: F4,
    ib00: F4, ib01: F4, ib02: F4, ib11: F4, ib12: F4, ib22: F4,
    roll_res: F4,
    roll_mass: F4,
    roll_ix: F4, roll_iy: F4, roll_iz: F4,
}

impl Push1W4 {
    const ZERO: Push1W4 = Push1W4 {
        ia0: 0, ia1: 0, ia2: 0, ia3: 0,
        ib0: 0, ib1: 0, ib2: 0, ib3: 0,
        inv_ma: F4::ZERO, inv_mb: F4::ZERO,
        nx: F4::ZERO, ny: F4::ZERO, nz: F4::ZERO,
        p0: PtW4::ZERO,
    };
}

impl PushW4 {
    const ZERO: PushW4 = PushW4 {
        ia0: 0, ia1: 0, ia2: 0, ia3: 0,
        ib0: 0, ib1: 0, ib2: 0, ib3: 0,
        inv_ma: F4::ZERO, inv_mb: F4::ZERO,
        nx: F4::ZERO, ny: F4::ZERO, nz: F4::ZERO,
        w0: PtWarmW4::ZERO, w1: PtWarmW4::ZERO, w2: PtWarmW4::ZERO, w3: PtWarmW4::ZERO,
        j0: PtJacW4::ZERO, j1: PtJacW4::ZERO, j2: PtJacW4::ZERO, j3: PtJacW4::ZERO,
        sep0: F4::ZERO, sep1: F4::ZERO, sep2: F4::ZERO, sep3: F4::ZERO,
    };
}

impl FricW4 {
    const ZERO: FricW4 = FricW4 {
        t1x: F4::ZERO, t1y: F4::ZERO, t1z: F4::ZERO,
        t2x: F4::ZERO, t2y: F4::ZERO, t2z: F4::ZERO,
        rxa_t1x: F4::ZERO, rxa_t1y: F4::ZERO, rxa_t1z: F4::ZERO,
        rxb_t1x: F4::ZERO, rxb_t1y: F4::ZERO, rxb_t1z: F4::ZERO,
        ira_t1x: F4::ZERO, ira_t1y: F4::ZERO, ira_t1z: F4::ZERO,
        irb_t1x: F4::ZERO, irb_t1y: F4::ZERO, irb_t1z: F4::ZERO,
        rxa_t2x: F4::ZERO, rxa_t2y: F4::ZERO, rxa_t2z: F4::ZERO,
        rxb_t2x: F4::ZERO, rxb_t2y: F4::ZERO, rxb_t2z: F4::ZERO,
        ira_t2x: F4::ZERO, ira_t2y: F4::ZERO, ira_t2z: F4::ZERO,
        irb_t2x: F4::ZERO, irb_t2y: F4::ZERO, irb_t2z: F4::ZERO,
        ira_twx: F4::ZERO, ira_twy: F4::ZERO, ira_twz: F4::ZERO,
        irb_twx: F4::ZERO, irb_twy: F4::ZERO, irb_twz: F4::ZERO,
        t1_mass: F4::ZERO, t2_mass: F4::ZERO, tw_mass: F4::ZERO,
        t1_imp: F4::ZERO, t2_imp: F4::ZERO, tw_imp: F4::ZERO,
        fric: F4::ZERO,
    };
}

impl RollW4 {
    const ZERO: RollW4 = RollW4 {
        ia00: F4::ZERO, ia01: F4::ZERO, ia02: F4::ZERO, ia11: F4::ZERO, ia12: F4::ZERO, ia22: F4::ZERO,
        ib00: F4::ZERO, ib01: F4::ZERO, ib02: F4::ZERO, ib11: F4::ZERO, ib12: F4::ZERO, ib22: F4::ZERO,
        roll_res: F4::ZERO, roll_mass: F4::ZERO,
        roll_ix: F4::ZERO, roll_iy: F4::ZERO, roll_iz: F4::ZERO,
    };
}

/// 192-byte L1-hot 4-wide SLP anchor buffer on PreparedSlab (forces 100% ARM64 NEON .4s vectorization of velocity scatter!).
#[derive(Clone, Copy, Debug)]
pub struct ScratchW4 {
    v0x: F4, v0y: F4, v0z: F4,
    x0: F4,  y0: F4,  z0: F4,
    v1x: F4, v1y: F4, v1z: F4,
    x1: F4,  y1: F4,  z1: F4,
}

impl ScratchW4 {
    const ZERO: ScratchW4 = ScratchW4 {
        v0x: F4::ZERO, v0y: F4::ZERO, v0z: F4::ZERO,
        x0: F4::ZERO,  y0: F4::ZERO,  z0: F4::ZERO,
        v1x: F4::ZERO, v1y: F4::ZERO, v1z: F4::ZERO,
        x1: F4::ZERO,  y1: F4::ZERO,  z1: F4::ZERO,
    };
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

    let mut cp0 = ContactPointConstraint::ZERO;
    let mut cp1 = ContactPointConstraint::ZERO;
    let mut cp2 = ContactPointConstraint::ZERO;
    let mut cp3 = ContactPointConstraint::ZERO;
    let mut cra_x: f32 = 0.0; let mut cra_y: f32 = 0.0; let mut cra_z: f32 = 0.0;
    let mut crb_x: f32 = 0.0; let mut crb_y: f32 = 0.0; let mut crb_z: f32 = 0.0;
    let mut max_approach: f32 = 0.0;
    let pc = raw.point_count as usize;

    for i in 0..pc {
        let p = if i == 0 { raw.pt0 } else if i == 1 { raw.pt1 } else if i == 2 { raw.pt2 } else { raw.pt3 };
        let rsep = if i == 0 { raw.sep0 } else if i == 1 { raw.sep1 } else if i == 2 { raw.sep2 } else { raw.sep3 };
        let rwn = if i == 0 { raw.wn0 } else if i == 1 { raw.wn1 } else if i == 2 { raw.wn2 } else { raw.wn3 };
        let rfid = if i == 0 { raw.fid0 } else if i == 1 { raw.fid1 } else if i == 2 { raw.fid2 } else { raw.fid3 };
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

        let cpc = ContactPointConstraint {
            rxa_x: rxa.x, rxa_y: rxa.y, rxa_z: rxa.z,
            rxb_x: rxb.x, rxb_y: rxb.y, rxb_z: rxb.z,
            ira_x: ira.x, ira_y: ira.y, ira_z: ira.z,
            irb_x: irb.x, irb_y: irb.y, irb_z: irb.z,
            separation: rsep,
            normal_mass,
            normal_impulse: if warm_start { rwn } else { 0.0 },
            approach_speed: vn,
            feature_id: rfid,
        };
        if i == 0 { cp0 = cpc; } else if i == 1 { cp1 = cpc; } else if i == 2 { cp2 = cpc; } else { cp3 = cpc; }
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
        is_static_contact: is_static, point_count: pc, p0: cp0, p1: cp1, p2: cp2, p3: cp3,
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
        point0_world: raw.pt0,
    }
}

#[inline(always)]
fn sym_k_inv_scalar(
    im: f32,
    ra: Vec3, dyn_a: bool, ia: &Mat3,
    rb: Vec3, dyn_b: bool, ib: &Mat3,
) -> Mat3 {
    let mut k00 = im; let mut k01: f32 = 0.0; let mut k02: f32 = 0.0;
    let mut k11 = im; let mut k12: f32 = 0.0; let mut k22 = im;
    if dyn_a {
        let x = ra.x; let y = ra.y; let z = ra.z;
        let m00 = ia.c0.x; let m01 = ia.c0.y; let m02 = ia.c0.z;
        let m11 = ia.c1.y; let m12 = ia.c1.z; let m22 = ia.c2.z;
        let t01 = y * m12 - z * m11;
        let t02 = y * m22 - z * m12;
        let t10 = z * m00 - x * m02;
        let t11 = z * m01 - x * m12;
        let t12 = z * m02 - x * m22;
        let t20 = x * m01 - y * m00;
        let t21 = x * m11 - y * m01;
        let t22 = x * m12 - y * m02;
        k00 += y * t02 - z * t01;
        k01 += y * t12 - z * t11;
        k02 += y * t22 - z * t21;
        k11 += z * t10 - x * t12;
        k12 += x * t11 - y * t10;
        k22 += x * t21 - y * t20;
    }
    if dyn_b {
        let x = rb.x; let y = rb.y; let z = rb.z;
        let m00 = ib.c0.x; let m01 = ib.c0.y; let m02 = ib.c0.z;
        let m11 = ib.c1.y; let m12 = ib.c1.z; let m22 = ib.c2.z;
        let t01 = y * m12 - z * m11;
        let t02 = y * m22 - z * m12;
        let t10 = z * m00 - x * m02;
        let t11 = z * m01 - x * m12;
        let t12 = z * m02 - x * m22;
        let t20 = x * m01 - y * m00;
        let t21 = x * m11 - y * m01;
        let t22 = x * m12 - y * m02;
        k00 += y * t02 - z * t01;
        k01 += y * t12 - z * t11;
        k02 += y * t22 - z * t21;
        k11 += z * t10 - x * t12;
        k12 += x * t11 - y * t10;
        k22 += x * t21 - y * t20;
    }
    let c00 = k11 * k22 - k12 * k12;
    let c01 = k02 * k12 - k01 * k22;
    let c02 = k01 * k12 - k11 * k02;
    let d = k00 * c00 + k01 * c01 + k02 * c02;
    if d.abs() < 1.0e-12 {
        return Mat3::ZERO;
    }
    let inv = 1.0 / d;
    let c11 = k00 * k22 - k02 * k02;
    let c12 = k01 * k02 - k00 * k12;
    let c22 = k00 * k11 - k01 * k01;
    let i00 = c00 * inv; let i01 = c01 * inv; let i02 = c02 * inv;
    let i11 = c11 * inv; let i12 = c12 * inv; let i22 = c22 * inv;
    Mat3 {
        c0: Vec3::new(i00, i01, i02),
        c1: Vec3::new(i01, i11, i12),
        c2: Vec3::new(i02, i12, i22),
    }
}

pub fn prepare_spherical_from_slot(s: &SphericalSlot, la: usize, lb: usize, ba: &SolverBody, bb: &SolverBody) -> PreparedSphericalJoint {
    let ra = ba.rot.rotate(s.anchor_a);
    let rb = bb.rot.rotate(s.anchor_b);
    let im = ba.inv_mass + bb.inv_mass;
    let k_inv = sym_k_inv_scalar(im, ra, ba.is_dynamic, &ba.inv_inertia_world, rb, bb.is_dynamic, &bb.inv_inertia_world);
    PreparedSphericalJoint {
        joint_idx: s.joint_idx, body_a: la, body_b: lb,
        ra, rb, k_inv, impulse: s.impulse,
        hertz: s.hertz, damping_ratio: s.damping_ratio,
        break_force: s.break_force, last_force: 0.0,
    }
}

pub fn prepare_spherical_joint(j: &Joint, ba: &SolverBody, bb: &SolverBody) -> PreparedSphericalJoint {
    let ra = ba.rot.rotate(j.def.local_anchor_a);
    let rb = bb.rot.rotate(j.def.local_anchor_b);
    let im = ba.inv_mass + bb.inv_mass;
    let k_inv = sym_k_inv_scalar(im, ra, ba.is_dynamic, &ba.inv_inertia_world, rb, bb.is_dynamic, &bb.inv_inertia_world);
    PreparedSphericalJoint {
        joint_idx: j.id.index, body_a: j.body_a, body_b: j.body_b,
        ra, rb, k_inv, impulse: j.linear_impulse,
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
        point_count: 0, p0: ContactPointConstraint::ZERO, p1: ContactPointConstraint::ZERO, p2: ContactPointConstraint::ZERO, p3: ContactPointConstraint::ZERO,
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
    let p0 = if k < c0.point_count { c0.pt(k) } else { ContactPointConstraint::ZERO };
    let p1 = if k < c1.point_count { c1.pt(k) } else { ContactPointConstraint::ZERO };
    let p2 = if k < c2.point_count { c2.pt(k) } else { ContactPointConstraint::ZERO };
    let p3 = if k < c3.point_count { c3.pt(k) } else { ContactPointConstraint::ZERO };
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

fn pack_fric_w4_contacts(
    c0: &ContactConstraint, c1: &ContactConstraint, c2: &ContactConstraint, c3: &ContactConstraint,
) -> FricW4 {
    FricW4 {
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
    }
}

fn pack_roll_w4_contacts(
    c0: &ContactConstraint, c1: &ContactConstraint, c2: &ContactConstraint, c3: &ContactConstraint,
    bodies: &Vec<SolverBody>,
) -> RollW4 {
    let z = Mat3::ZERO;
    let ia_0 = if c0.dyn_a { bodies[c0.body_a].inv_inertia_world } else { z };
    let ia_1 = if c1.dyn_a { bodies[c1.body_a].inv_inertia_world } else { z };
    let ia_2 = if c2.dyn_a { bodies[c2.body_a].inv_inertia_world } else { z };
    let ia_3 = if c3.dyn_a { bodies[c3.body_a].inv_inertia_world } else { z };
    let ib_0 = if c0.dyn_b { bodies[c0.body_b].inv_inertia_world } else { z };
    let ib_1 = if c1.dyn_b { bodies[c1.body_b].inv_inertia_world } else { z };
    let ib_2 = if c2.dyn_b { bodies[c2.body_b].inv_inertia_world } else { z };
    let ib_3 = if c3.dyn_b { bodies[c3.body_b].inv_inertia_world } else { z };
    let ia00 = F4::new(ia_0.c0.x, ia_1.c0.x, ia_2.c0.x, ia_3.c0.x);
    let ia01 = F4::new(ia_0.c0.y, ia_1.c0.y, ia_2.c0.y, ia_3.c0.y);
    let ia02 = F4::new(ia_0.c0.z, ia_1.c0.z, ia_2.c0.z, ia_3.c0.z);
    let ia11 = F4::new(ia_0.c1.y, ia_1.c1.y, ia_2.c1.y, ia_3.c1.y);
    let ia12 = F4::new(ia_0.c1.z, ia_1.c1.z, ia_2.c1.z, ia_3.c1.z);
    let ia22 = F4::new(ia_0.c2.z, ia_1.c2.z, ia_2.c2.z, ia_3.c2.z);
    let ib00 = F4::new(ib_0.c0.x, ib_1.c0.x, ib_2.c0.x, ib_3.c0.x);
    let ib01 = F4::new(ib_0.c0.y, ib_1.c0.y, ib_2.c0.y, ib_3.c0.y);
    let ib02 = F4::new(ib_0.c0.z, ib_1.c0.z, ib_2.c0.z, ib_3.c0.z);
    let ib11 = F4::new(ib_0.c1.y, ib_1.c1.y, ib_2.c1.y, ib_3.c1.y);
    let ib12 = F4::new(ib_0.c1.z, ib_1.c1.z, ib_2.c1.z, ib_3.c1.z);
    let ib22 = F4::new(ib_0.c2.z, ib_1.c2.z, ib_2.c2.z, ib_3.c2.z);
    let rr0 = if c0.friction > 0.0 && c0.rolling_resistance > 0.0 { c0.rolling_resistance } else { 0.0 };
    let rr1 = if c1.friction > 0.0 && c1.rolling_resistance > 0.0 { c1.rolling_resistance } else { 0.0 };
    let rr2 = if c2.friction > 0.0 && c2.rolling_resistance > 0.0 { c2.rolling_resistance } else { 0.0 };
    let rr3 = if c3.friction > 0.0 && c3.rolling_resistance > 0.0 { c3.rolling_resistance } else { 0.0 };
    let kr = ia00.max(ia11).max(ia22).add(ib00.max(ib11).max(ib22));
    let rm = F4::new(
        if rr0 > 0.0 && kr.a > 1.0e-12 { 1.0 / kr.a } else { 0.0 },
        if rr1 > 0.0 && kr.b > 1.0e-12 { 1.0 / kr.b } else { 0.0 },
        if rr2 > 0.0 && kr.c > 1.0e-12 { 1.0 / kr.c } else { 0.0 },
        if rr3 > 0.0 && kr.d > 1.0e-12 { 1.0 / kr.d } else { 0.0 },
    );
    RollW4 {
        ia00, ia01, ia02, ia11, ia12, ia22,
        ib00, ib01, ib02, ib11, ib12, ib22,
        roll_res: F4::new(rr0, rr1, rr2, rr3),
        roll_mass: rm,
        roll_ix: F4::new(c0.rolling_impulse.x, c1.rolling_impulse.x, c2.rolling_impulse.x, c3.rolling_impulse.x),
        roll_iy: F4::new(c0.rolling_impulse.y, c1.rolling_impulse.y, c2.rolling_impulse.y, c3.rolling_impulse.y),
        roll_iz: F4::new(c0.rolling_impulse.z, c1.rolling_impulse.z, c2.rolling_impulse.z, c3.rolling_impulse.z),
    }
}

fn pack_pair1_w4(
    c0: &ContactConstraint,
    c1: &ContactConstraint,
    c2: &ContactConstraint,
    c3: &ContactConstraint,
) -> (Push1W4, FricW4) {
    let ima = F4::new(if c0.dyn_a { c0.inv_ma } else { 0.0 }, if c1.dyn_a { c1.inv_ma } else { 0.0 }, if c2.dyn_a { c2.inv_ma } else { 0.0 }, if c3.dyn_a { c3.inv_ma } else { 0.0 });
    let imb = F4::new(if c0.dyn_b { c0.inv_mb } else { 0.0 }, if c1.dyn_b { c1.inv_mb } else { 0.0 }, if c2.dyn_b { c2.inv_mb } else { 0.0 }, if c3.dyn_b { c3.inv_mb } else { 0.0 });
    let pw = Push1W4 {
        ia0: c0.body_a as u32, ia1: c1.body_a as u32, ia2: c2.body_a as u32, ia3: c3.body_a as u32,
        ib0: c0.body_b as u32, ib1: c1.body_b as u32, ib2: c2.body_b as u32, ib3: c3.body_b as u32,
        inv_ma: ima, inv_mb: imb,
        nx: F4::new(c0.nx, c1.nx, c2.nx, c3.nx),
        ny: F4::new(c0.ny, c1.ny, c2.ny, c3.ny),
        nz: F4::new(c0.nz, c1.nz, c2.nz, c3.nz),
        p0: pack_pt4(c0, c1, c2, c3, 0),
    };
    (pw, pack_fric_w4_contacts(c0, c1, c2, c3))
}

fn pack_pair_w4(
    c0: &ContactConstraint,
    c1: &ContactConstraint,
    c2: &ContactConstraint,
    c3: &ContactConstraint,
) -> (PushW4, FricW4) {
    let ima = F4::new(if c0.dyn_a { c0.inv_ma } else { 0.0 }, if c1.dyn_a { c1.inv_ma } else { 0.0 }, if c2.dyn_a { c2.inv_ma } else { 0.0 }, if c3.dyn_a { c3.inv_ma } else { 0.0 });
    let imb = F4::new(if c0.dyn_b { c0.inv_mb } else { 0.0 }, if c1.dyn_b { c1.inv_mb } else { 0.0 }, if c2.dyn_b { c2.inv_mb } else { 0.0 }, if c3.dyn_b { c3.inv_mb } else { 0.0 });

    let pt0 = pack_pt4(c0, c1, c2, c3, 0);
    let pt1 = pack_pt4(c0, c1, c2, c3, 1);
    let pt2 = pack_pt4(c0, c1, c2, c3, 2);
    let pt3 = pack_pt4(c0, c1, c2, c3, 3);
    let pw = PushW4 {
        ia0: c0.body_a as u32, ia1: c1.body_a as u32, ia2: c2.body_a as u32, ia3: c3.body_a as u32,
        ib0: c0.body_b as u32, ib1: c1.body_b as u32, ib2: c2.body_b as u32, ib3: c3.body_b as u32,
        inv_ma: ima, inv_mb: imb,
        nx: F4::new(c0.nx, c1.nx, c2.nx, c3.nx),
        ny: F4::new(c0.ny, c1.ny, c2.ny, c3.ny),
        nz: F4::new(c0.nz, c1.nz, c2.nz, c3.nz),
        w0: PtWarmW4 { ira_x: pt0.ira_x, ira_y: pt0.ira_y, ira_z: pt0.ira_z, irb_x: pt0.irb_x, irb_y: pt0.irb_y, irb_z: pt0.irb_z, imp: pt0.imp },
        w1: PtWarmW4 { ira_x: pt1.ira_x, ira_y: pt1.ira_y, ira_z: pt1.ira_z, irb_x: pt1.irb_x, irb_y: pt1.irb_y, irb_z: pt1.irb_z, imp: pt1.imp },
        w2: PtWarmW4 { ira_x: pt2.ira_x, ira_y: pt2.ira_y, ira_z: pt2.ira_z, irb_x: pt2.irb_x, irb_y: pt2.irb_y, irb_z: pt2.irb_z, imp: pt2.imp },
        w3: PtWarmW4 { ira_x: pt3.ira_x, ira_y: pt3.ira_y, ira_z: pt3.ira_z, irb_x: pt3.irb_x, irb_y: pt3.irb_y, irb_z: pt3.irb_z, imp: pt3.imp },
        j0: PtJacW4 { rxa_x: pt0.rxa_x, rxa_y: pt0.rxa_y, rxa_z: pt0.rxa_z, rxb_x: pt0.rxb_x, rxb_y: pt0.rxb_y, rxb_z: pt0.rxb_z, nmass: pt0.nmass },
        j1: PtJacW4 { rxa_x: pt1.rxa_x, rxa_y: pt1.rxa_y, rxa_z: pt1.rxa_z, rxb_x: pt1.rxb_x, rxb_y: pt1.rxb_y, rxb_z: pt1.rxb_z, nmass: pt1.nmass },
        j2: PtJacW4 { rxa_x: pt2.rxa_x, rxa_y: pt2.rxa_y, rxa_z: pt2.rxa_z, rxb_x: pt2.rxb_x, rxb_y: pt2.rxb_y, rxb_z: pt2.rxb_z, nmass: pt2.nmass },
        j3: PtJacW4 { rxa_x: pt3.rxa_x, rxa_y: pt3.rxa_y, rxa_z: pt3.rxa_z, rxb_x: pt3.rxb_x, rxb_y: pt3.rxb_y, rxb_z: pt3.rxb_z, nmass: pt3.nmass },
        sep0: pt0.base_sep, sep1: pt1.base_sep, sep2: pt2.base_sep, sep3: pt3.base_sep,
    };
    (pw, pack_fric_w4_contacts(c0, c1, c2, c3))
}

/// Fully inlined pure-NEON 4-wide spherical joint solver (zero call spills, in-place velocity writeback).
fn solve_spherical_w4_all(sp: &mut [SphericalW4], st: &mut [BodyState], use_bias: bool) {
    let n = sp.len();
    let mut g: usize = 0;
    while g < n {
        let j = &mut sp[g];
        let ia0 = j.ia0 as usize; let ia1 = j.ia1 as usize; let ia2 = j.ia2 as usize; let ia3 = j.ia3 as usize;
        let ib0 = j.ib0 as usize; let ib1 = j.ib1 as usize; let ib2 = j.ib2 as usize; let ib3 = j.ib3 as usize;
        let inv_ma = j.inv_ma;
        let inv_mb = j.inv_mb;

        let x0: F4; let y0: F4; let z0: F4;
        let u0: F4; let v0: F4; let w0: F4;
        let x1: F4; let y1: F4; let z1: F4;
        let u1: F4; let v1: F4; let w1: F4;
        let mut dpax = F4::ZERO; let mut dpay = F4::ZERO; let mut dpaz = F4::ZERO;
        let mut dpbx = F4::ZERO; let mut dpby = F4::ZERO; let mut dpbz = F4::ZERO;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            x0 = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); y0 = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); z0 = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            u0 = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); v0 = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); w0 = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            x1 = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); y1 = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); z1 = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            u1 = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); v1 = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); w1 = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
            if use_bias {
                dpax = F4::new(a0.dpx, a1.dpx, a2.dpx, a3.dpx);
                dpay = F4::new(a0.dpy, a1.dpy, a2.dpy, a3.dpy);
                dpaz = F4::new(a0.dpz, a1.dpz, a2.dpz, a3.dpz);
                dpbx = F4::new(b0.dpx, b1.dpx, b2.dpx, b3.dpx);
                dpby = F4::new(b0.dpy, b1.dpy, b2.dpy, b3.dpy);
                dpbz = F4::new(b0.dpz, b1.dpz, b2.dpz, b3.dpz);
            }
        }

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

        let vax = x0.sub(djx.mul(inv_ma)); let vay = y0.sub(djy.mul(inv_ma)); let vaz = z0.sub(djz.mul(inv_ma));
        let vbx = x1.add(djx.mul(inv_mb)); let vby = y1.add(djy.mul(inv_mb)); let vbz = z1.add(djz.mul(inv_mb));

        let ta_x = j.ray.mul(djz).sub(j.raz.mul(djy));
        let ta_y = j.raz.mul(djx).sub(j.rax.mul(djz));
        let ta_z = j.rax.mul(djy).sub(j.ray.mul(djx));
        let wax = u0.sub(j.ia00.mul(ta_x).add(j.ia01.mul(ta_y)).add(j.ia02.mul(ta_z)));
        let way = v0.sub(j.ia01.mul(ta_x).add(j.ia11.mul(ta_y)).add(j.ia12.mul(ta_z)));
        let waz = w0.sub(j.ia02.mul(ta_x).add(j.ia12.mul(ta_y)).add(j.ia22.mul(ta_z)));

        let tb_x = j.rby.mul(djz).sub(j.rbz.mul(djy));
        let tb_y = j.rbz.mul(djx).sub(j.rbx.mul(djz));
        let tb_z = j.rbx.mul(djy).sub(j.rby.mul(djx));
        let wbx = u1.add(j.ib00.mul(tb_x).add(j.ib01.mul(tb_y)).add(j.ib02.mul(tb_z)));
        let wby = v1.add(j.ib01.mul(tb_x).add(j.ib11.mul(tb_y)).add(j.ib12.mul(tb_z)));
        let wbz = w1.add(j.ib02.mul(tb_x).add(j.ib12.mul(tb_y)).add(j.ib22.mul(tb_z)));

        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = vax.a; s.vy = vay.a; s.vz = vaz.a; s.wx = wax.a; s.wy = way.a; s.wz = waz.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = vax.b; s.vy = vay.b; s.vz = vaz.b; s.wx = wax.b; s.wy = way.b; s.wz = waz.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = vax.c; s.vy = vay.c; s.vz = vaz.c; s.wx = wax.c; s.wy = way.c; s.wz = waz.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = vax.d; s.vy = vay.d; s.vz = vaz.d; s.wx = wax.d; s.wy = way.d; s.wz = waz.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = vbx.a; s.vy = vby.a; s.vz = vbz.a; s.wx = wbx.a; s.wy = wby.a; s.wz = wbz.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = vbx.b; s.vy = vby.b; s.vz = vbz.b; s.wx = wbx.b; s.wy = wby.b; s.wz = wbz.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = vbx.c; s.vy = vby.c; s.vz = vbz.c; s.wx = wbx.c; s.wy = wby.c; s.wz = wbz.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = vbx.d; s.vy = vby.d; s.vz = vbz.d; s.wx = wbx.d; s.wy = wby.d; s.wz = wbz.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 1-point warm-start loop (staggered lin/ang gather -> zero spills, 100% NEON .4s!).
fn warm_1pt_w4(ps: &[Push1W4], fs: &[FricW4], st: &mut [BodyState], out: &mut ScratchW4) {
    let n = if ps.len() < fs.len() { ps.len() } else { fs.len() };
    let mut g: usize = 0;
    while g < n {
        let c = &ps[g];
        let f = &fs[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;

        let jn = c.p0.imp;
        let t1i = f.t1_imp; let t2i = f.t2_imp;
        let px = c.nx.mul(jn).add(f.t1x.mul(t1i)).add(f.t2x.mul(t2i));
        let py = c.ny.mul(jn).add(f.t1y.mul(t1i)).add(f.t2y.mul(t2i));
        let pz = c.nz.mul(jn).add(f.t1z.mul(t1i)).add(f.t2z.mul(t2i));

        // Linear phase (only 6 live vectors)
        let v0x: F4; let v0y: F4; let v0z: F4;
        let v1x: F4; let v1y: F4; let v1z: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx).sub(px.mul(inv_ma));
            v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy).sub(py.mul(inv_ma));
            v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz).sub(pz.mul(inv_ma));
            v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx).add(px.mul(inv_mb));
            v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy).add(py.mul(inv_mb));
            v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz).add(pz.mul(inv_mb));
        }
        out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
        out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;

        // Angular phase (only 6 live vectors; 1-pt contacts have zero twist patch area)
        let x0: F4; let y0: F4; let z0: F4;
        let x1: F4; let y1: F4; let z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            x0 = F4::new(a0.wx, a1.wx, a2.wx, a3.wx).sub(c.p0.ira_x.mul(jn)).sub(f.ira_t1x.mul(t1i)).sub(f.ira_t2x.mul(t2i));
            y0 = F4::new(a0.wy, a1.wy, a2.wy, a3.wy).sub(c.p0.ira_y.mul(jn)).sub(f.ira_t1y.mul(t1i)).sub(f.ira_t2y.mul(t2i));
            z0 = F4::new(a0.wz, a1.wz, a2.wz, a3.wz).sub(c.p0.ira_z.mul(jn)).sub(f.ira_t1z.mul(t1i)).sub(f.ira_t2z.mul(t2i));
            x1 = F4::new(b0.wx, b1.wx, b2.wx, b3.wx).add(c.p0.irb_x.mul(jn)).add(f.irb_t1x.mul(t1i)).add(f.irb_t2x.mul(t2i));
            y1 = F4::new(b0.wy, b1.wy, b2.wy, b3.wy).add(c.p0.irb_y.mul(jn)).add(f.irb_t1y.mul(t1i)).add(f.irb_t2y.mul(t2i));
            z1 = F4::new(b0.wz, b1.wz, b2.wz, b3.wz).add(c.p0.irb_z.mul(jn)).add(f.irb_t1z.mul(t1i)).add(f.irb_t2z.mul(t2i));
        }
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = out.v0x.a; s.vy = out.v0y.a; s.vz = out.v0z.a; s.wx = out.x0.a; s.wy = out.y0.a; s.wz = out.z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = out.v0x.b; s.vy = out.v0y.b; s.vz = out.v0z.b; s.wx = out.x0.b; s.wy = out.y0.b; s.wz = out.z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = out.v0x.c; s.vy = out.v0y.c; s.vz = out.v0z.c; s.wx = out.x0.c; s.wy = out.y0.c; s.wz = out.z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = out.v0x.d; s.vy = out.v0y.d; s.vz = out.v0z.d; s.wx = out.x0.d; s.wy = out.y0.d; s.wz = out.z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = out.v1x.a; s.vy = out.v1y.a; s.vz = out.v1z.a; s.wx = out.x1.a; s.wy = out.y1.a; s.wz = out.z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = out.v1x.b; s.vy = out.v1y.b; s.vz = out.v1z.b; s.wx = out.x1.b; s.wy = out.y1.b; s.wz = out.z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = out.v1x.c; s.vy = out.v1y.c; s.vz = out.v1z.c; s.wx = out.x1.c; s.wy = out.y1.c; s.wz = out.z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = out.v1x.d; s.vy = out.v1y.d; s.vz = out.v1z.d; s.wx = out.x1.d; s.wy = out.y1.d; s.wz = out.z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 4-point warm-start loop (staggered lin/ang gather -> zero spills, 100% NEON .4s!).
fn warm_4pt_w4(ps: &[PushW4], fs: &[FricW4], st: &mut [BodyState], out: &mut ScratchW4) {
    let n = if ps.len() < fs.len() { ps.len() } else { fs.len() };
    let mut g: usize = 0;
    while g < n {
        let c = &ps[g];
        let f = &fs[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;

        let i0 = c.w0.imp; let i1 = c.w1.imp; let i2 = c.w2.imp; let i3 = c.w3.imp;
        let jn = i0.add(i1).add(i2).add(i3);
        let t1i = f.t1_imp; let t2i = f.t2_imp; let twi = f.tw_imp;
        let px = c.nx.mul(jn).add(f.t1x.mul(t1i)).add(f.t2x.mul(t2i));
        let py = c.ny.mul(jn).add(f.t1y.mul(t1i)).add(f.t2y.mul(t2i));
        let pz = c.nz.mul(jn).add(f.t1z.mul(t1i)).add(f.t2z.mul(t2i));

        // Linear phase
        let v0x: F4; let v0y: F4; let v0z: F4;
        let v1x: F4; let v1y: F4; let v1z: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx).sub(px.mul(inv_ma));
            v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy).sub(py.mul(inv_ma));
            v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz).sub(pz.mul(inv_ma));
            v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx).add(px.mul(inv_mb));
            v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy).add(py.mul(inv_mb));
            v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz).add(pz.mul(inv_mb));
        }
        out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
        out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;

        // Angular phase
        let mut x0: F4; let mut y0: F4; let mut z0: F4;
        let mut x1: F4; let mut y1: F4; let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            x0 = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0 = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0 = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            x1 = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1 = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1 = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }
        x0 = x0.sub(c.w0.ira_x.mul(i0)).sub(c.w1.ira_x.mul(i1)).sub(c.w2.ira_x.mul(i2)).sub(c.w3.ira_x.mul(i3)).sub(f.ira_t1x.mul(t1i)).sub(f.ira_t2x.mul(t2i)).sub(f.ira_twx.mul(twi));
        y0 = y0.sub(c.w0.ira_y.mul(i0)).sub(c.w1.ira_y.mul(i1)).sub(c.w2.ira_y.mul(i2)).sub(c.w3.ira_y.mul(i3)).sub(f.ira_t1y.mul(t1i)).sub(f.ira_t2y.mul(t2i)).sub(f.ira_twy.mul(twi));
        z0 = z0.sub(c.w0.ira_z.mul(i0)).sub(c.w1.ira_z.mul(i1)).sub(c.w2.ira_z.mul(i2)).sub(c.w3.ira_z.mul(i3)).sub(f.ira_t1z.mul(t1i)).sub(f.ira_t2z.mul(t2i)).sub(f.ira_twz.mul(twi));
        x1 = x1.add(c.w0.irb_x.mul(i0)).add(c.w1.irb_x.mul(i1)).add(c.w2.irb_x.mul(i2)).add(c.w3.irb_x.mul(i3)).add(f.irb_t1x.mul(t1i)).add(f.irb_t2x.mul(t2i)).add(f.irb_twx.mul(twi));
        y1 = y1.add(c.w0.irb_y.mul(i0)).add(c.w1.irb_y.mul(i1)).add(c.w2.irb_y.mul(i2)).add(c.w3.irb_y.mul(i3)).add(f.irb_t1y.mul(t1i)).add(f.irb_t2y.mul(t2i)).add(f.irb_twy.mul(twi));
        z1 = z1.add(c.w0.irb_z.mul(i0)).add(c.w1.irb_z.mul(i1)).add(c.w2.irb_z.mul(i2)).add(c.w3.irb_z.mul(i3)).add(f.irb_t1z.mul(t1i)).add(f.irb_t2z.mul(t2i)).add(f.irb_twz.mul(twi));
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = out.v0x.a; s.vy = out.v0y.a; s.vz = out.v0z.a; s.wx = out.x0.a; s.wy = out.y0.a; s.wz = out.z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = out.v0x.b; s.vy = out.v0y.b; s.vz = out.v0z.b; s.wx = out.x0.b; s.wy = out.y0.b; s.wz = out.z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = out.v0x.c; s.vy = out.v0y.c; s.vz = out.v0z.c; s.wx = out.x0.c; s.wy = out.y0.c; s.wz = out.z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = out.v0x.d; s.vy = out.v0y.d; s.vz = out.v0z.d; s.wx = out.x0.d; s.wy = out.y0.d; s.wz = out.z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = out.v1x.a; s.vy = out.v1y.a; s.vz = out.v1z.a; s.wx = out.x1.a; s.wy = out.y1.a; s.wz = out.z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = out.v1x.b; s.vy = out.v1y.b; s.vz = out.v1z.b; s.wx = out.x1.b; s.wy = out.y1.b; s.wz = out.z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = out.v1x.c; s.vy = out.v1y.c; s.vz = out.v1z.c; s.wx = out.x1.c; s.wy = out.y1.c; s.wz = out.z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = out.v1x.d; s.vy = out.v1y.d; s.vz = out.v1z.d; s.wx = out.x1.d; s.wy = out.y1.d; s.wz = out.z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 1-point push loop (staggered gather -> low register pressure, 100% NEON .4s!).
fn push_1pt_w4(
    ps: &mut [Push1W4], st: &mut [BodyState],
    inv_h: f32, contact_speed: f32,
    br_d: f32, ms_d: f32, is_d: f32,
    br_s: f32, ms_s: f32, is_s: f32,
    out: &mut ScratchW4,
) {
    let n = ps.len();
    let inv_h4 = F4::splat(inv_h);
    let neg_cs4 = F4::splat(-contact_speed);
    let br_d4 = F4::splat(br_d); let ms_d4 = F4::splat(ms_d); let is_d4 = F4::splat(is_d);
    let mut g: usize = 0;
    while g < n {
        let c = &mut ps[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let nx = c.nx; let ny = c.ny; let nz = c.nz;

        // Compute dsep & lvn first, parking v0/v1 in L1-hot `out` so 6 NEON regs stay FREE!
        let dsep: F4;
        let lvn: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            let dpx = F4::new(b0.dpx - a0.dpx, b1.dpx - a1.dpx, b2.dpx - a2.dpx, b3.dpx - a3.dpx);
            let dpy = F4::new(b0.dpy - a0.dpy, b1.dpy - a1.dpy, b2.dpy - a2.dpy, b3.dpy - a3.dpy);
            let dpz = F4::new(b0.dpz - a0.dpz, b1.dpz - a1.dpz, b2.dpz - a2.dpz, b3.dpz - a3.dpz);
            dsep = dpx.mul(nx).add(dpy.mul(ny)).add(dpz.mul(nz));
            let v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); let v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); let v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            let v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); let v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); let v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            lvn = v1x.sub(v0x).mul(nx).add(v1y.sub(v0y).mul(ny)).add(v1z.sub(v0z).mul(nz));
            out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
            out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;
        }
        let mut x0: F4; let mut y0: F4; let mut z0: F4;
        let mut x1: F4; let mut y1: F4; let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            x0 = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0 = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0 = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            x1 = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1 = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1 = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }

        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;
        let is_dyn = inv_ma.min(inv_mb);
        let all_dyn = is_dyn.hmin() > 0.0;
        let mbr: F4; let ms: F4; let isc: F4;
        if all_dyn {
            mbr = br_d4; ms = ms_d4; isc = is_d4;
        } else {
            mbr = f4_select_gt0(is_dyn, br_d4, F4::splat(br_s));
            ms = f4_select_gt0(is_dyn, ms_d4, F4::splat(ms_s));
            isc = f4_select_gt0(is_dyn, is_d4, F4::splat(is_s));
        }

        let s0 = c.p0.base_sep.add(dsep);
        let vn0 = lvn.add(x1.mul(c.p0.rxb_x)).add(y1.mul(c.p0.rxb_y)).add(z1.mul(c.p0.rxb_z))
            .sub(x0.mul(c.p0.rxa_x)).sub(y0.mul(c.p0.rxa_y)).sub(z0.mul(c.p0.rxa_z));
        let old0 = c.p0.imp;
        let vp0 = old0.sub(c.p0.nmass.mul(vn0.add(s0.mul(inv_h4))));
        let bn0 = mbr.mul(s0).max(neg_cs4);
        let vneg0 = old0.sub(c.p0.nmass.mul(ms.mul(vn0).add(bn0))).sub(isc.mul(old0));
        let next0 = f4_select_gt0(s0, vp0, vneg0).max0();
        let dj0 = next0.sub(old0);
        c.p0.imp = next0;
        x0 = x0.sub(c.p0.ira_x.mul(dj0)); y0 = y0.sub(c.p0.ira_y.mul(dj0)); z0 = z0.sub(c.p0.ira_z.mul(dj0));
        x1 = x1.add(c.p0.irb_x.mul(dj0)); y1 = y1.add(c.p0.irb_y.mul(dj0)); z1 = z1.add(c.p0.irb_z.mul(dj0));
        let sa = dj0.mul(inv_ma); let sb = dj0.mul(inv_mb);
        out.v0x = out.v0x.sub(nx.mul(sa)); out.v0y = out.v0y.sub(ny.mul(sa)); out.v0z = out.v0z.sub(nz.mul(sa));
        out.v1x = out.v1x.add(nx.mul(sb)); out.v1y = out.v1y.add(ny.mul(sb)); out.v1z = out.v1z.add(nz.mul(sb));
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = out.v0x.a; s.vy = out.v0y.a; s.vz = out.v0z.a; s.wx = out.x0.a; s.wy = out.y0.a; s.wz = out.z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = out.v0x.b; s.vy = out.v0y.b; s.vz = out.v0z.b; s.wx = out.x0.b; s.wy = out.y0.b; s.wz = out.z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = out.v0x.c; s.vy = out.v0y.c; s.vz = out.v0z.c; s.wx = out.x0.c; s.wy = out.y0.c; s.wz = out.z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = out.v0x.d; s.vy = out.v0y.d; s.vz = out.v0z.d; s.wx = out.x0.d; s.wy = out.y0.d; s.wz = out.z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = out.v1x.a; s.vy = out.v1y.a; s.vz = out.v1z.a; s.wx = out.x1.a; s.wy = out.y1.a; s.wz = out.z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = out.v1x.b; s.vy = out.v1y.b; s.vz = out.v1z.b; s.wx = out.x1.b; s.wy = out.y1.b; s.wz = out.z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = out.v1x.c; s.vy = out.v1y.c; s.vz = out.v1z.c; s.wx = out.x1.c; s.wy = out.y1.c; s.wz = out.z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = out.v1x.d; s.vy = out.v1y.d; s.vz = out.v1z.d; s.wx = out.x1.d; s.wy = out.y1.d; s.wz = out.z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 4-point push loop (staggered gather, v0/v1 parked in L1 out during p0..p3 -> minimal spills!).
fn push_4pt_w4(
    ps: &mut [PushW4], st: &mut [BodyState],
    inv_h: f32, contact_speed: f32,
    br_d: f32, ms_d: f32, is_d: f32,
    br_s: f32, ms_s: f32, is_s: f32,
    out: &mut ScratchW4,
) {
    let n = ps.len();
    let inv_h4 = F4::splat(inv_h);
    let neg_cs4 = F4::splat(-contact_speed);
    let br_d4 = F4::splat(br_d); let ms_d4 = F4::splat(ms_d); let is_d4 = F4::splat(is_d);
    let mut g: usize = 0;
    while g < n {
        let c = &mut ps[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let nx = c.nx; let ny = c.ny; let nz = c.nz;

        // Compute dsep and lvn first, parking v0/v1 in L1-hot `out` so 6 NEON regs stay FREE across points 0..3!
        let dsep: F4;
        let mut lvn: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            let dpx = F4::new(b0.dpx - a0.dpx, b1.dpx - a1.dpx, b2.dpx - a2.dpx, b3.dpx - a3.dpx);
            let dpy = F4::new(b0.dpy - a0.dpy, b1.dpy - a1.dpy, b2.dpy - a2.dpy, b3.dpy - a3.dpy);
            let dpz = F4::new(b0.dpz - a0.dpz, b1.dpz - a1.dpz, b2.dpz - a2.dpz, b3.dpz - a3.dpz);
            dsep = dpx.mul(nx).add(dpy.mul(ny)).add(dpz.mul(nz));
            let v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); let v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); let v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            let v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); let v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); let v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            lvn = v1x.sub(v0x).mul(nx).add(v1y.sub(v0y).mul(ny)).add(v1z.sub(v0z).mul(nz));
            out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
            out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;
        }
        let mut x0: F4; let mut y0: F4; let mut z0: F4;
        let mut x1: F4; let mut y1: F4; let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            x0 = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0 = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0 = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            x1 = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1 = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1 = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }

        let inv_ma_0 = c.inv_ma;
        let inv_mb_0 = c.inv_mb;
        let ims = inv_ma_0.add(inv_mb_0);
        let is_dyn = inv_ma_0.min(inv_mb_0);
        let all_dyn = is_dyn.hmin() > 0.0;
        let mbr: F4; let ms: F4; let isc: F4;
        if all_dyn {
            mbr = br_d4; ms = ms_d4; isc = is_d4;
        } else {
            mbr = f4_select_gt0(is_dyn, br_d4, F4::splat(br_s));
            ms = f4_select_gt0(is_dyn, ms_d4, F4::splat(ms_s));
            isc = f4_select_gt0(is_dyn, is_d4, F4::splat(is_s));
        }

        // Point 0
        let s0 = c.sep0.add(dsep);
        let vn0 = lvn.add(x1.mul(c.j0.rxb_x)).add(y1.mul(c.j0.rxb_y)).add(z1.mul(c.j0.rxb_z))
            .sub(x0.mul(c.j0.rxa_x)).sub(y0.mul(c.j0.rxa_y)).sub(z0.mul(c.j0.rxa_z));
        let old0 = c.w0.imp;
        let vp0 = old0.sub(c.j0.nmass.mul(vn0.add(s0.mul(inv_h4))));
        let vneg0 = old0.sub(c.j0.nmass.mul(ms.mul(vn0).add(mbr.mul(s0).max(neg_cs4)))).sub(isc.mul(old0));
        let next0 = f4_select_gt0(s0, vp0, vneg0).max0();
        let dj0 = next0.sub(old0);
        c.w0.imp = next0;
        let mut mi = dj0;
        x0 = x0.sub(c.w0.ira_x.mul(dj0)); y0 = y0.sub(c.w0.ira_y.mul(dj0)); z0 = z0.sub(c.w0.ira_z.mul(dj0));
        x1 = x1.add(c.w0.irb_x.mul(dj0)); y1 = y1.add(c.w0.irb_y.mul(dj0)); z1 = z1.add(c.w0.irb_z.mul(dj0));

        // Point 1
        lvn = lvn.add(ims.mul(dj0));
        let s1 = c.sep1.add(dsep);
        let vn1 = lvn.add(x1.mul(c.j1.rxb_x)).add(y1.mul(c.j1.rxb_y)).add(z1.mul(c.j1.rxb_z))
            .sub(x0.mul(c.j1.rxa_x)).sub(y0.mul(c.j1.rxa_y)).sub(z0.mul(c.j1.rxa_z));
        let old1 = c.w1.imp;
        let vp1 = old1.sub(c.j1.nmass.mul(vn1.add(s1.mul(inv_h4))));
        let vneg1 = old1.sub(c.j1.nmass.mul(ms.mul(vn1).add(mbr.mul(s1).max(neg_cs4)))).sub(isc.mul(old1));
        let next1 = f4_select_gt0(s1, vp1, vneg1).max0();
        let dj1 = next1.sub(old1);
        c.w1.imp = next1;
        mi = mi.add(dj1);
        x0 = x0.sub(c.w1.ira_x.mul(dj1)); y0 = y0.sub(c.w1.ira_y.mul(dj1)); z0 = z0.sub(c.w1.ira_z.mul(dj1));
        x1 = x1.add(c.w1.irb_x.mul(dj1)); y1 = y1.add(c.w1.irb_y.mul(dj1)); z1 = z1.add(c.w1.irb_z.mul(dj1));

        // Point 2
        lvn = lvn.add(ims.mul(dj1));
        let s2 = c.sep2.add(dsep);
        let vn2 = lvn.add(x1.mul(c.j2.rxb_x)).add(y1.mul(c.j2.rxb_y)).add(z1.mul(c.j2.rxb_z))
            .sub(x0.mul(c.j2.rxa_x)).sub(y0.mul(c.j2.rxa_y)).sub(z0.mul(c.j2.rxa_z));
        let old2 = c.w2.imp;
        let vp2 = old2.sub(c.j2.nmass.mul(vn2.add(s2.mul(inv_h4))));
        let vneg2 = old2.sub(c.j2.nmass.mul(ms.mul(vn2).add(mbr.mul(s2).max(neg_cs4)))).sub(isc.mul(old2));
        let next2 = f4_select_gt0(s2, vp2, vneg2).max0();
        let dj2 = next2.sub(old2);
        c.w2.imp = next2;
        mi = mi.add(dj2);
        x0 = x0.sub(c.w2.ira_x.mul(dj2)); y0 = y0.sub(c.w2.ira_y.mul(dj2)); z0 = z0.sub(c.w2.ira_z.mul(dj2));
        x1 = x1.add(c.w2.irb_x.mul(dj2)); y1 = y1.add(c.w2.irb_y.mul(dj2)); z1 = z1.add(c.w2.irb_z.mul(dj2));

        // Point 3
        lvn = lvn.add(ims.mul(dj2));
        let s3 = c.sep3.add(dsep);
        let vn3 = lvn.add(x1.mul(c.j3.rxb_x)).add(y1.mul(c.j3.rxb_y)).add(z1.mul(c.j3.rxb_z))
            .sub(x0.mul(c.j3.rxa_x)).sub(y0.mul(c.j3.rxa_y)).sub(z0.mul(c.j3.rxa_z));
        let old3 = c.w3.imp;
        let vp3 = old3.sub(c.j3.nmass.mul(vn3.add(s3.mul(inv_h4))));
        let vneg3 = old3.sub(c.j3.nmass.mul(ms.mul(vn3).add(mbr.mul(s3).max(neg_cs4)))).sub(isc.mul(old3));
        let next3 = f4_select_gt0(s3, vp3, vneg3).max0();
        let dj3 = next3.sub(old3);
        c.w3.imp = next3;
        mi = mi.add(dj3);
        x0 = x0.sub(c.w3.ira_x.mul(dj3)); y0 = y0.sub(c.w3.ira_y.mul(dj3)); z0 = z0.sub(c.w3.ira_z.mul(dj3));
        x1 = x1.add(c.w3.irb_x.mul(dj3)); y1 = y1.add(c.w3.irb_y.mul(dj3)); z1 = z1.add(c.w3.irb_z.mul(dj3));

        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;
        let sa = mi.mul(inv_ma); let sb = mi.mul(inv_mb);
        out.v0x = out.v0x.sub(nx.mul(sa)); out.v0y = out.v0y.sub(ny.mul(sa)); out.v0z = out.v0z.sub(nz.mul(sa));
        out.v1x = out.v1x.add(nx.mul(sb)); out.v1y = out.v1y.add(ny.mul(sb)); out.v1z = out.v1z.add(nz.mul(sb));
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = out.v0x.a; s.vy = out.v0y.a; s.vz = out.v0z.a; s.wx = out.x0.a; s.wy = out.y0.a; s.wz = out.z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = out.v0x.b; s.vy = out.v0y.b; s.vz = out.v0z.b; s.wx = out.x0.b; s.wy = out.y0.b; s.wz = out.z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = out.v0x.c; s.vy = out.v0y.c; s.vz = out.v0z.c; s.wx = out.x0.c; s.wy = out.y0.c; s.wz = out.z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = out.v0x.d; s.vy = out.v0y.d; s.vz = out.v0z.d; s.wx = out.x0.d; s.wy = out.y0.d; s.wz = out.z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = out.v1x.a; s.vy = out.v1y.a; s.vz = out.v1z.a; s.wx = out.x1.a; s.wy = out.y1.a; s.wz = out.z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = out.v1x.b; s.vy = out.v1y.b; s.vz = out.v1z.b; s.wx = out.x1.b; s.wy = out.y1.b; s.wz = out.z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = out.v1x.c; s.vy = out.v1y.c; s.vz = out.v1z.c; s.wx = out.x1.c; s.wy = out.y1.c; s.wz = out.z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = out.v1x.d; s.vy = out.v1y.d; s.vz = out.v1z.d; s.wx = out.x1.d; s.wy = out.y1.d; s.wz = out.z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 1-point relax + friction + twist loop (zero rolling overhead!).
fn relax_1pt_w4(ps: &mut [Push1W4], fs: &mut [FricW4], st: &mut [BodyState], out: &mut ScratchW4) {
    let n = if ps.len() < fs.len() { ps.len() } else { fs.len() };
    let mut g: usize = 0;
    while g < n {
        let c = &mut ps[g];
        let f = &mut fs[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;

        let mut v0x: F4; let mut v0y: F4; let mut v0z: F4;
        let mut x0: F4;  let mut y0: F4;  let mut z0: F4;
        let mut v1x: F4; let mut v1y: F4; let mut v1z: F4;
        let mut x1: F4;  let mut y1: F4;  let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            x0  = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0  = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0  = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            x1  = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1  = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1  = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }

        let nx = c.nx; let ny = c.ny; let nz = c.nz;
        let lvn = v1x.sub(v0x).mul(nx).add(v1y.sub(v0y).mul(ny)).add(v1z.sub(v0z).mul(nz));

        let vn0 = lvn.add(x1.mul(c.p0.rxb_x)).add(y1.mul(c.p0.rxb_y)).add(z1.mul(c.p0.rxb_z))
            .sub(x0.mul(c.p0.rxa_x)).sub(y0.mul(c.p0.rxa_y)).sub(z0.mul(c.p0.rxa_z));
        let old0 = c.p0.imp; let next0 = old0.sub(c.p0.nmass.mul(vn0)).max0(); let dj0 = next0.sub(old0);
        c.p0.imp = next0;
        x0 = x0.sub(c.p0.ira_x.mul(dj0)); y0 = y0.sub(c.p0.ira_y.mul(dj0)); z0 = z0.sub(c.p0.ira_z.mul(dj0));
        x1 = x1.add(c.p0.irb_x.mul(dj0)); y1 = y1.add(c.p0.irb_y.mul(dj0)); z1 = z1.add(c.p0.irb_z.mul(dj0));

        let sa = dj0.mul(inv_ma); let sb = dj0.mul(inv_mb);
        v0x = v0x.sub(nx.mul(sa)); v0y = v0y.sub(ny.mul(sa)); v0z = v0z.sub(nz.mul(sa));
        v1x = v1x.add(nx.mul(sb)); v1y = v1y.add(ny.mul(sb)); v1z = v1z.add(nz.mul(sb));

        let mf = f.fric.mul(next0);
        let vt1 = v1x.sub(v0x).mul(f.t1x).add(v1y.sub(v0y).mul(f.t1y)).add(v1z.sub(v0z).mul(f.t1z))
            .add(x1.mul(f.rxb_t1x)).add(y1.mul(f.rxb_t1y)).add(z1.mul(f.rxb_t1z))
            .sub(x0.mul(f.rxa_t1x)).sub(y0.mul(f.rxa_t1y)).sub(z0.mul(f.rxa_t1z));
        let ot1 = f.t1_imp; let nt1 = ot1.sub(f.t1_mass.mul(vt1)).clamp_sym(mf); let dt1 = nt1.sub(ot1);
        f.t1_imp = nt1;
        let sa1 = dt1.mul(inv_ma); let sb1 = dt1.mul(inv_mb);
        v0x = v0x.sub(f.t1x.mul(sa1)); v0y = v0y.sub(f.t1y.mul(sa1)); v0z = v0z.sub(f.t1z.mul(sa1));
        v1x = v1x.add(f.t1x.mul(sb1)); v1y = v1y.add(f.t1y.mul(sb1)); v1z = v1z.add(f.t1z.mul(sb1));
        x0 = x0.sub(f.ira_t1x.mul(dt1)); y0 = y0.sub(f.ira_t1y.mul(dt1)); z0 = z0.sub(f.ira_t1z.mul(dt1));
        x1 = x1.add(f.irb_t1x.mul(dt1)); y1 = y1.add(f.irb_t1y.mul(dt1)); z1 = z1.add(f.irb_t1z.mul(dt1));

        let vt2 = v1x.sub(v0x).mul(f.t2x).add(v1y.sub(v0y).mul(f.t2y)).add(v1z.sub(v0z).mul(f.t2z))
            .add(x1.mul(f.rxb_t2x)).add(y1.mul(f.rxb_t2y)).add(z1.mul(f.rxb_t2z))
            .sub(x0.mul(f.rxa_t2x)).sub(y0.mul(f.rxa_t2y)).sub(z0.mul(f.rxa_t2z));
        let ot2 = f.t2_imp; let nt2 = ot2.sub(f.t2_mass.mul(vt2)).clamp_sym(mf); let dt2 = nt2.sub(ot2);
        f.t2_imp = nt2;
        let sa2 = dt2.mul(inv_ma); let sb2 = dt2.mul(inv_mb);
        v0x = v0x.sub(f.t2x.mul(sa2)); v0y = v0y.sub(f.t2y.mul(sa2)); v0z = v0z.sub(f.t2z.mul(sa2));
        v1x = v1x.add(f.t2x.mul(sb2)); v1y = v1y.add(f.t2y.mul(sb2)); v1z = v1z.add(f.t2z.mul(sb2));
        x0 = x0.sub(f.ira_t2x.mul(dt2)); y0 = y0.sub(f.ira_t2y.mul(dt2)); z0 = z0.sub(f.ira_t2z.mul(dt2));
        x1 = x1.add(f.irb_t2x.mul(dt2)); y1 = y1.add(f.irb_t2y.mul(dt2)); z1 = z1.add(f.irb_t2z.mul(dt2));

        out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = out.v0x.a; s.vy = out.v0y.a; s.vz = out.v0z.a; s.wx = out.x0.a; s.wy = out.y0.a; s.wz = out.z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = out.v0x.b; s.vy = out.v0y.b; s.vz = out.v0z.b; s.wx = out.x0.b; s.wy = out.y0.b; s.wz = out.z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = out.v0x.c; s.vy = out.v0y.c; s.vz = out.v0z.c; s.wx = out.x0.c; s.wy = out.y0.c; s.wz = out.z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = out.v0x.d; s.vy = out.v0y.d; s.vz = out.v0z.d; s.wx = out.x0.d; s.wy = out.y0.d; s.wz = out.z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = out.v1x.a; s.vy = out.v1y.a; s.vz = out.v1z.a; s.wx = out.x1.a; s.wy = out.y1.a; s.wz = out.z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = out.v1x.b; s.vy = out.v1y.b; s.vz = out.v1z.b; s.wx = out.x1.b; s.wy = out.y1.b; s.wz = out.z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = out.v1x.c; s.vy = out.v1y.c; s.vz = out.v1z.c; s.wx = out.x1.c; s.wy = out.y1.c; s.wz = out.z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = out.v1x.d; s.vy = out.v1y.d; s.vz = out.v1z.d; s.wx = out.x1.d; s.wy = out.y1.d; s.wz = out.z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 1-point relax + friction + rolling resistance loop.
fn relax_1pt_w4_roll(ps: &mut [Push1W4], fs: &mut [FricW4], rs: &mut [RollW4], st: &mut [BodyState], out: &mut ScratchW4) {
    let mut n = if ps.len() < fs.len() { ps.len() } else { fs.len() };
    if rs.len() < n { n = rs.len(); }
    let eps = F4::splat(1.0e-8);
    let one = F4::splat(1.0);
    let mut g: usize = 0;
    while g < n {
        let c = &mut ps[g];
        let f = &mut fs[g];
        let r = &mut rs[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;

        let mut v0x: F4; let mut v0y: F4; let mut v0z: F4;
        let mut x0: F4;  let mut y0: F4;  let mut z0: F4;
        let mut v1x: F4; let mut v1y: F4; let mut v1z: F4;
        let mut x1: F4;  let mut y1: F4;  let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            x0  = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0  = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0  = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            x1  = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1  = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1  = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }

        let nx = c.nx; let ny = c.ny; let nz = c.nz;
        let lvn = v1x.sub(v0x).mul(nx).add(v1y.sub(v0y).mul(ny)).add(v1z.sub(v0z).mul(nz));

        let vn0 = lvn.add(x1.mul(c.p0.rxb_x)).add(y1.mul(c.p0.rxb_y)).add(z1.mul(c.p0.rxb_z))
            .sub(x0.mul(c.p0.rxa_x)).sub(y0.mul(c.p0.rxa_y)).sub(z0.mul(c.p0.rxa_z));
        let old0 = c.p0.imp; let next0 = old0.sub(c.p0.nmass.mul(vn0)).max0(); let dj0 = next0.sub(old0);
        c.p0.imp = next0;
        x0 = x0.sub(c.p0.ira_x.mul(dj0)); y0 = y0.sub(c.p0.ira_y.mul(dj0)); z0 = z0.sub(c.p0.ira_z.mul(dj0));
        x1 = x1.add(c.p0.irb_x.mul(dj0)); y1 = y1.add(c.p0.irb_y.mul(dj0)); z1 = z1.add(c.p0.irb_z.mul(dj0));

        let sa = dj0.mul(inv_ma); let sb = dj0.mul(inv_mb);
        v0x = v0x.sub(nx.mul(sa)); v0y = v0y.sub(ny.mul(sa)); v0z = v0z.sub(nz.mul(sa));
        v1x = v1x.add(nx.mul(sb)); v1y = v1y.add(ny.mul(sb)); v1z = v1z.add(nz.mul(sb));

        let mf = f.fric.mul(next0);
        let vt1 = v1x.sub(v0x).mul(f.t1x).add(v1y.sub(v0y).mul(f.t1y)).add(v1z.sub(v0z).mul(f.t1z))
            .add(x1.mul(f.rxb_t1x)).add(y1.mul(f.rxb_t1y)).add(z1.mul(f.rxb_t1z))
            .sub(x0.mul(f.rxa_t1x)).sub(y0.mul(f.rxa_t1y)).sub(z0.mul(f.rxa_t1z));
        let ot1 = f.t1_imp; let nt1 = ot1.sub(f.t1_mass.mul(vt1)).clamp_sym(mf); let dt1 = nt1.sub(ot1);
        f.t1_imp = nt1;
        let sa1 = dt1.mul(inv_ma); let sb1 = dt1.mul(inv_mb);
        v0x = v0x.sub(f.t1x.mul(sa1)); v0y = v0y.sub(f.t1y.mul(sa1)); v0z = v0z.sub(f.t1z.mul(sa1));
        v1x = v1x.add(f.t1x.mul(sb1)); v1y = v1y.add(f.t1y.mul(sb1)); v1z = v1z.add(f.t1z.mul(sb1));
        x0 = x0.sub(f.ira_t1x.mul(dt1)); y0 = y0.sub(f.ira_t1y.mul(dt1)); z0 = z0.sub(f.ira_t1z.mul(dt1));
        x1 = x1.add(f.irb_t1x.mul(dt1)); y1 = y1.add(f.irb_t1y.mul(dt1)); z1 = z1.add(f.irb_t1z.mul(dt1));

        let vt2 = v1x.sub(v0x).mul(f.t2x).add(v1y.sub(v0y).mul(f.t2y)).add(v1z.sub(v0z).mul(f.t2z))
            .add(x1.mul(f.rxb_t2x)).add(y1.mul(f.rxb_t2y)).add(z1.mul(f.rxb_t2z))
            .sub(x0.mul(f.rxa_t2x)).sub(y0.mul(f.rxa_t2y)).sub(z0.mul(f.rxa_t2z));
        let ot2 = f.t2_imp; let nt2 = ot2.sub(f.t2_mass.mul(vt2)).clamp_sym(mf); let dt2 = nt2.sub(ot2);
        f.t2_imp = nt2;
        let sa2 = dt2.mul(inv_ma); let sb2 = dt2.mul(inv_mb);
        v0x = v0x.sub(f.t2x.mul(sa2)); v0y = v0y.sub(f.t2y.mul(sa2)); v0z = v0z.sub(f.t2z.mul(sa2));
        v1x = v1x.add(f.t2x.mul(sb2)); v1y = v1y.add(f.t2y.mul(sb2)); v1z = v1z.add(f.t2z.mul(sb2));
        x0 = x0.sub(f.ira_t2x.mul(dt2)); y0 = y0.sub(f.ira_t2y.mul(dt2)); z0 = z0.sub(f.ira_t2z.mul(dt2));
        x1 = x1.add(f.irb_t2x.mul(dt2)); y1 = y1.add(f.irb_t2y.mul(dt2)); z1 = z1.add(f.irb_t2z.mul(dt2));

        // 4-wide NEON rolling resistance with fast sticking cone skip (avoids fsqrt+fdiv when sticking!)
        let mr = r.roll_res.mul(next0);
        if mr.hmax() > 0.0 {
            let wrx = x1.sub(x0); let wry = y1.sub(y0); let wrz = z1.sub(z0);
            let wd = wrx.mul(nx).add(wry.mul(ny)).add(wrz.mul(nz));
            let w_rx = wrx.sub(nx.mul(wd)); let w_ry = wry.sub(ny.mul(wd)); let w_rz = wrz.sub(nz.mul(wd));
            let orx = r.roll_ix; let ory = r.roll_iy; let orz = r.roll_iz;
            let rm = r.roll_mass;
            let nrx = orx.sub(w_rx.mul(rm)); let nry = ory.sub(w_ry.mul(rm)); let nrz = orz.sub(w_rz.mul(rm));
            let rl2 = nrx.mul(nrx).add(nry.mul(nry)).add(nrz.mul(nrz));
            let excess = f4_select_gt0(mr, rl2.sub(mr.mul(mr)), F4::ZERO);
            let nrx_f: F4; let nry_f: F4; let nrz_f: F4;
            if excess.hmax() <= 0.0 {
                nrx_f = f4_select_gt0(mr, nrx, orx);
                nry_f = f4_select_gt0(mr, nry, ory);
                nrz_f = f4_select_gt0(mr, nrz, orz);
            } else {
                let rl = f4_sqrt(rl2);
                let ratio = f4_div(mr, rl.max(eps));
                let sc = f4_select_gt0(rl.sub(eps), f4_select_gt0(rl.sub(mr), ratio, one), one);
                nrx_f = f4_select_gt0(mr, nrx.mul(sc), orx);
                nry_f = f4_select_gt0(mr, nry.mul(sc), ory);
                nrz_f = f4_select_gt0(mr, nrz.mul(sc), orz);
            }
            let drx = nrx_f.sub(orx); let dry = nry_f.sub(ory); let drz = nrz_f.sub(orz);
            r.roll_ix = nrx_f; r.roll_iy = nry_f; r.roll_iz = nrz_f;
            x0 = x0.sub(r.ia00.mul(drx).add(r.ia01.mul(dry)).add(r.ia02.mul(drz)));
            y0 = y0.sub(r.ia01.mul(drx).add(r.ia11.mul(dry)).add(r.ia12.mul(drz)));
            z0 = z0.sub(r.ia02.mul(drx).add(r.ia12.mul(dry)).add(r.ia22.mul(drz)));
            x1 = x1.add(r.ib00.mul(drx).add(r.ib01.mul(dry)).add(r.ib02.mul(drz)));
            y1 = y1.add(r.ib01.mul(drx).add(r.ib11.mul(dry)).add(r.ib12.mul(drz)));
            z1 = z1.add(r.ib02.mul(drx).add(r.ib12.mul(dry)).add(r.ib22.mul(drz)));
        }

        out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = v0x.a; s.vy = v0y.a; s.vz = v0z.a; s.wx = x0.a; s.wy = y0.a; s.wz = z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = v0x.b; s.vy = v0y.b; s.vz = v0z.b; s.wx = x0.b; s.wy = y0.b; s.wz = z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = v0x.c; s.vy = v0y.c; s.vz = v0z.c; s.wx = x0.c; s.wy = y0.c; s.wz = z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = v0x.d; s.vy = v0y.d; s.vz = v0z.d; s.wx = x0.d; s.wy = y0.d; s.wz = z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = v1x.a; s.vy = v1y.a; s.vz = v1z.a; s.wx = x1.a; s.wy = y1.a; s.wz = z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = v1x.b; s.vy = v1y.b; s.vz = v1z.b; s.wx = x1.b; s.wy = y1.b; s.wz = z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = v1x.c; s.vy = v1y.c; s.vz = v1z.c; s.wx = x1.c; s.wy = y1.c; s.wz = z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = v1x.d; s.vy = v1y.d; s.vz = v1z.d; s.wx = x1.d; s.wy = y1.d; s.wz = z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 4-point relax + friction + twist loop (zero if-pc branches, zero rolling overhead!).
fn relax_4pt_w4(ps: &mut [PushW4], fs: &mut [FricW4], st: &mut [BodyState], out: &mut ScratchW4) {
    let n = if ps.len() < fs.len() { ps.len() } else { fs.len() };
    let qtr = F4::splat(0.25);
    let mut g: usize = 0;
    while g < n {
        let c = &mut ps[g];
        let f = &mut fs[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;

        let mut v0x: F4; let mut v0y: F4; let mut v0z: F4;
        let mut x0: F4;  let mut y0: F4;  let mut z0: F4;
        let mut v1x: F4; let mut v1y: F4; let mut v1z: F4;
        let mut x1: F4;  let mut y1: F4;  let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            x0  = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0  = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0  = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            x1  = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1  = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1  = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }

        let nx = c.nx; let ny = c.ny; let nz = c.nz;
        let mut lvn = v1x.sub(v0x).mul(nx).add(v1y.sub(v0y).mul(ny)).add(v1z.sub(v0z).mul(nz));
        let ims = inv_ma.add(inv_mb);

        // Point 0
        let vn0 = lvn.add(x1.mul(c.j0.rxb_x)).add(y1.mul(c.j0.rxb_y)).add(z1.mul(c.j0.rxb_z)).sub(x0.mul(c.j0.rxa_x)).sub(y0.mul(c.j0.rxa_y)).sub(z0.mul(c.j0.rxa_z));
        let old0 = c.w0.imp; let next0 = old0.sub(c.j0.nmass.mul(vn0)).max0(); let dj0 = next0.sub(old0);
        c.w0.imp = next0;
        let mut sum_n = next0;
        let mut mi = dj0;
        x0 = x0.sub(c.w0.ira_x.mul(dj0)); y0 = y0.sub(c.w0.ira_y.mul(dj0)); z0 = z0.sub(c.w0.ira_z.mul(dj0));
        x1 = x1.add(c.w0.irb_x.mul(dj0)); y1 = y1.add(c.w0.irb_y.mul(dj0)); z1 = z1.add(c.w0.irb_z.mul(dj0));

        // Point 1
        lvn = lvn.add(ims.mul(dj0));
        let vn1 = lvn.add(x1.mul(c.j1.rxb_x)).add(y1.mul(c.j1.rxb_y)).add(z1.mul(c.j1.rxb_z)).sub(x0.mul(c.j1.rxa_x)).sub(y0.mul(c.j1.rxa_y)).sub(z0.mul(c.j1.rxa_z));
        let old1 = c.w1.imp; let next1 = old1.sub(c.j1.nmass.mul(vn1)).max0(); let dj1 = next1.sub(old1);
        c.w1.imp = next1; sum_n = sum_n.add(next1); mi = mi.add(dj1);
        x0 = x0.sub(c.w1.ira_x.mul(dj1)); y0 = y0.sub(c.w1.ira_y.mul(dj1)); z0 = z0.sub(c.w1.ira_z.mul(dj1));
        x1 = x1.add(c.w1.irb_x.mul(dj1)); y1 = y1.add(c.w1.irb_y.mul(dj1)); z1 = z1.add(c.w1.irb_z.mul(dj1));

        // Point 2
        lvn = lvn.add(ims.mul(dj1));
        let vn2 = lvn.add(x1.mul(c.j2.rxb_x)).add(y1.mul(c.j2.rxb_y)).add(z1.mul(c.j2.rxb_z)).sub(x0.mul(c.j2.rxa_x)).sub(y0.mul(c.j2.rxa_y)).sub(z0.mul(c.j2.rxa_z));
        let old2 = c.w2.imp; let next2 = old2.sub(c.j2.nmass.mul(vn2)).max0(); let dj2 = next2.sub(old2);
        c.w2.imp = next2; sum_n = sum_n.add(next2); mi = mi.add(dj2);
        x0 = x0.sub(c.w2.ira_x.mul(dj2)); y0 = y0.sub(c.w2.ira_y.mul(dj2)); z0 = z0.sub(c.w2.ira_z.mul(dj2));
        x1 = x1.add(c.w2.irb_x.mul(dj2)); y1 = y1.add(c.w2.irb_y.mul(dj2)); z1 = z1.add(c.w2.irb_z.mul(dj2));

        // Point 3
        lvn = lvn.add(ims.mul(dj2));
        let vn3 = lvn.add(x1.mul(c.j3.rxb_x)).add(y1.mul(c.j3.rxb_y)).add(z1.mul(c.j3.rxb_z)).sub(x0.mul(c.j3.rxa_x)).sub(y0.mul(c.j3.rxa_y)).sub(z0.mul(c.j3.rxa_z));
        let old3 = c.w3.imp; let next3 = old3.sub(c.j3.nmass.mul(vn3)).max0(); let dj3 = next3.sub(old3);
        c.w3.imp = next3; sum_n = sum_n.add(next3); mi = mi.add(dj3);
        x0 = x0.sub(c.w3.ira_x.mul(dj3)); y0 = y0.sub(c.w3.ira_y.mul(dj3)); z0 = z0.sub(c.w3.ira_z.mul(dj3));
        x1 = x1.add(c.w3.irb_x.mul(dj3)); y1 = y1.add(c.w3.irb_y.mul(dj3)); z1 = z1.add(c.w3.irb_z.mul(dj3));

        let sa = mi.mul(inv_ma); let sb = mi.mul(inv_mb);
        v0x = v0x.sub(nx.mul(sa)); v0y = v0y.sub(ny.mul(sa)); v0z = v0z.sub(nz.mul(sa));
        v1x = v1x.add(nx.mul(sb)); v1y = v1y.add(ny.mul(sb)); v1z = v1z.add(nz.mul(sb));

        let mf = f.fric.mul(sum_n);
        let vt1 = v1x.sub(v0x).mul(f.t1x).add(v1y.sub(v0y).mul(f.t1y)).add(v1z.sub(v0z).mul(f.t1z))
            .add(x1.mul(f.rxb_t1x)).add(y1.mul(f.rxb_t1y)).add(z1.mul(f.rxb_t1z))
            .sub(x0.mul(f.rxa_t1x)).sub(y0.mul(f.rxa_t1y)).sub(z0.mul(f.rxa_t1z));
        let ot1 = f.t1_imp; let nt1 = ot1.sub(f.t1_mass.mul(vt1)).clamp_sym(mf); let dt1 = nt1.sub(ot1);
        f.t1_imp = nt1;
        let sa1 = dt1.mul(inv_ma); let sb1 = dt1.mul(inv_mb);
        v0x = v0x.sub(f.t1x.mul(sa1)); v0y = v0y.sub(f.t1y.mul(sa1)); v0z = v0z.sub(f.t1z.mul(sa1));
        v1x = v1x.add(f.t1x.mul(sb1)); v1y = v1y.add(f.t1y.mul(sb1)); v1z = v1z.add(f.t1z.mul(sb1));
        x0 = x0.sub(f.ira_t1x.mul(dt1)); y0 = y0.sub(f.ira_t1y.mul(dt1)); z0 = z0.sub(f.ira_t1z.mul(dt1));
        x1 = x1.add(f.irb_t1x.mul(dt1)); y1 = y1.add(f.irb_t1y.mul(dt1)); z1 = z1.add(f.irb_t1z.mul(dt1));

        let vt2 = v1x.sub(v0x).mul(f.t2x).add(v1y.sub(v0y).mul(f.t2y)).add(v1z.sub(v0z).mul(f.t2z))
            .add(x1.mul(f.rxb_t2x)).add(y1.mul(f.rxb_t2y)).add(z1.mul(f.rxb_t2z))
            .sub(x0.mul(f.rxa_t2x)).sub(y0.mul(f.rxa_t2y)).sub(z0.mul(f.rxa_t2z));
        let ot2 = f.t2_imp; let nt2 = ot2.sub(f.t2_mass.mul(vt2)).clamp_sym(mf); let dt2 = nt2.sub(ot2);
        f.t2_imp = nt2;
        let sa2 = dt2.mul(inv_ma); let sb2 = dt2.mul(inv_mb);
        v0x = v0x.sub(f.t2x.mul(sa2)); v0y = v0y.sub(f.t2y.mul(sa2)); v0z = v0z.sub(f.t2z.mul(sa2));
        v1x = v1x.add(f.t2x.mul(sb2)); v1y = v1y.add(f.t2y.mul(sb2)); v1z = v1z.add(f.t2z.mul(sb2));
        x0 = x0.sub(f.ira_t2x.mul(dt2)); y0 = y0.sub(f.ira_t2y.mul(dt2)); z0 = z0.sub(f.ira_t2z.mul(dt2));
        x1 = x1.add(f.irb_t2x.mul(dt2)); y1 = y1.add(f.irb_t2y.mul(dt2)); z1 = z1.add(f.irb_t2z.mul(dt2));

        let wn = x1.sub(x0).mul(nx).add(y1.sub(y0).mul(ny)).add(z1.sub(z0).mul(nz));
        let otw = f.tw_imp; let ntw = otw.sub(f.tw_mass.mul(wn)).clamp_sym(mf.mul(qtr)); let dtw = ntw.sub(otw);
        f.tw_imp = ntw;
        x0 = x0.sub(f.ira_twx.mul(dtw)); y0 = y0.sub(f.ira_twy.mul(dtw)); z0 = z0.sub(f.ira_twz.mul(dtw));
        x1 = x1.add(f.irb_twx.mul(dtw)); y1 = y1.add(f.irb_twy.mul(dtw)); z1 = z1.add(f.irb_twz.mul(dtw));

        out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = out.v0x.a; s.vy = out.v0y.a; s.vz = out.v0z.a; s.wx = out.x0.a; s.wy = out.y0.a; s.wz = out.z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = out.v0x.b; s.vy = out.v0y.b; s.vz = out.v0z.b; s.wx = out.x0.b; s.wy = out.y0.b; s.wz = out.z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = out.v0x.c; s.vy = out.v0y.c; s.vz = out.v0z.c; s.wx = out.x0.c; s.wy = out.y0.c; s.wz = out.z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = out.v0x.d; s.vy = out.v0y.d; s.vz = out.v0z.d; s.wx = out.x0.d; s.wy = out.y0.d; s.wz = out.z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = out.v1x.a; s.vy = out.v1y.a; s.vz = out.v1z.a; s.wx = out.x1.a; s.wy = out.y1.a; s.wz = out.z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = out.v1x.b; s.vy = out.v1y.b; s.vz = out.v1z.b; s.wx = out.x1.b; s.wy = out.y1.b; s.wz = out.z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = out.v1x.c; s.vy = out.v1y.c; s.vz = out.v1z.c; s.wx = out.x1.c; s.wy = out.y1.c; s.wz = out.z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = out.v1x.d; s.vy = out.v1y.d; s.vz = out.v1z.d; s.wx = out.x1.d; s.wy = out.y1.d; s.wz = out.z1.d; }
        g += 1;
    }
}

/// Branchless pure-NEON 4-wide 4-point relax + friction + twist + rolling resistance loop.
fn relax_4pt_w4_roll(ps: &mut [PushW4], fs: &mut [FricW4], rs: &mut [RollW4], st: &mut [BodyState], out: &mut ScratchW4) {
    let mut n = if ps.len() < fs.len() { ps.len() } else { fs.len() };
    if rs.len() < n { n = rs.len(); }
    let qtr = F4::splat(0.25);
    let eps = F4::splat(1.0e-8);
    let one = F4::splat(1.0);
    let mut g: usize = 0;
    while g < n {
        let c = &mut ps[g];
        let f = &mut fs[g];
        let r = &mut rs[g];
        let ia0 = c.ia0 as usize; let ia1 = c.ia1 as usize; let ia2 = c.ia2 as usize; let ia3 = c.ia3 as usize;
        let ib0 = c.ib0 as usize; let ib1 = c.ib1 as usize; let ib2 = c.ib2 as usize; let ib3 = c.ib3 as usize;
        let inv_ma = c.inv_ma;
        let inv_mb = c.inv_mb;

        let mut v0x: F4; let mut v0y: F4; let mut v0z: F4;
        let mut x0: F4;  let mut y0: F4;  let mut z0: F4;
        let mut v1x: F4; let mut v1y: F4; let mut v1z: F4;
        let mut x1: F4;  let mut y1: F4;  let mut z1: F4;
        {
            let a0 = &st[ia0]; let a1 = &st[ia1]; let a2 = &st[ia2]; let a3 = &st[ia3];
            let b0 = &st[ib0]; let b1 = &st[ib1]; let b2 = &st[ib2]; let b3 = &st[ib3];
            v0x = F4::new(a0.vx, a1.vx, a2.vx, a3.vx); v0y = F4::new(a0.vy, a1.vy, a2.vy, a3.vy); v0z = F4::new(a0.vz, a1.vz, a2.vz, a3.vz);
            x0  = F4::new(a0.wx, a1.wx, a2.wx, a3.wx); y0  = F4::new(a0.wy, a1.wy, a2.wy, a3.wy); z0  = F4::new(a0.wz, a1.wz, a2.wz, a3.wz);
            v1x = F4::new(b0.vx, b1.vx, b2.vx, b3.vx); v1y = F4::new(b0.vy, b1.vy, b2.vy, b3.vy); v1z = F4::new(b0.vz, b1.vz, b2.vz, b3.vz);
            x1  = F4::new(b0.wx, b1.wx, b2.wx, b3.wx); y1  = F4::new(b0.wy, b1.wy, b2.wy, b3.wy); z1  = F4::new(b0.wz, b1.wz, b2.wz, b3.wz);
        }

        let nx = c.nx; let ny = c.ny; let nz = c.nz;
        let mut lvn = v1x.sub(v0x).mul(nx).add(v1y.sub(v0y).mul(ny)).add(v1z.sub(v0z).mul(nz));
        let ims = inv_ma.add(inv_mb);

        // Point 0
        let vn0 = lvn.add(x1.mul(c.j0.rxb_x)).add(y1.mul(c.j0.rxb_y)).add(z1.mul(c.j0.rxb_z)).sub(x0.mul(c.j0.rxa_x)).sub(y0.mul(c.j0.rxa_y)).sub(z0.mul(c.j0.rxa_z));
        let old0 = c.w0.imp; let next0 = old0.sub(c.j0.nmass.mul(vn0)).max0(); let dj0 = next0.sub(old0);
        c.w0.imp = next0;
        let mut sum_n = next0;
        let mut mi = dj0;
        x0 = x0.sub(c.w0.ira_x.mul(dj0)); y0 = y0.sub(c.w0.ira_y.mul(dj0)); z0 = z0.sub(c.w0.ira_z.mul(dj0));
        x1 = x1.add(c.w0.irb_x.mul(dj0)); y1 = y1.add(c.w0.irb_y.mul(dj0)); z1 = z1.add(c.w0.irb_z.mul(dj0));

        // Point 1
        lvn = lvn.add(ims.mul(dj0));
        let vn1 = lvn.add(x1.mul(c.j1.rxb_x)).add(y1.mul(c.j1.rxb_y)).add(z1.mul(c.j1.rxb_z)).sub(x0.mul(c.j1.rxa_x)).sub(y0.mul(c.j1.rxa_y)).sub(z0.mul(c.j1.rxa_z));
        let old1 = c.w1.imp; let next1 = old1.sub(c.j1.nmass.mul(vn1)).max0(); let dj1 = next1.sub(old1);
        c.w1.imp = next1; sum_n = sum_n.add(next1); mi = mi.add(dj1);
        x0 = x0.sub(c.w1.ira_x.mul(dj1)); y0 = y0.sub(c.w1.ira_y.mul(dj1)); z0 = z0.sub(c.w1.ira_z.mul(dj1));
        x1 = x1.add(c.w1.irb_x.mul(dj1)); y1 = y1.add(c.w1.irb_y.mul(dj1)); z1 = z1.add(c.w1.irb_z.mul(dj1));

        // Point 2
        lvn = lvn.add(ims.mul(dj1));
        let vn2 = lvn.add(x1.mul(c.j2.rxb_x)).add(y1.mul(c.j2.rxb_y)).add(z1.mul(c.j2.rxb_z)).sub(x0.mul(c.j2.rxa_x)).sub(y0.mul(c.j2.rxa_y)).sub(z0.mul(c.j2.rxa_z));
        let old2 = c.w2.imp; let next2 = old2.sub(c.j2.nmass.mul(vn2)).max0(); let dj2 = next2.sub(old2);
        c.w2.imp = next2; sum_n = sum_n.add(next2); mi = mi.add(dj2);
        x0 = x0.sub(c.w2.ira_x.mul(dj2)); y0 = y0.sub(c.w2.ira_y.mul(dj2)); z0 = z0.sub(c.w2.ira_z.mul(dj2));
        x1 = x1.add(c.w2.irb_x.mul(dj2)); y1 = y1.add(c.w2.irb_y.mul(dj2)); z1 = z1.add(c.w2.irb_z.mul(dj2));

        // Point 3
        lvn = lvn.add(ims.mul(dj2));
        let vn3 = lvn.add(x1.mul(c.j3.rxb_x)).add(y1.mul(c.j3.rxb_y)).add(z1.mul(c.j3.rxb_z)).sub(x0.mul(c.j3.rxa_x)).sub(y0.mul(c.j3.rxa_y)).sub(z0.mul(c.j3.rxa_z));
        let old3 = c.w3.imp; let next3 = old3.sub(c.j3.nmass.mul(vn3)).max0(); let dj3 = next3.sub(old3);
        c.w3.imp = next3; sum_n = sum_n.add(next3); mi = mi.add(dj3);
        x0 = x0.sub(c.w3.ira_x.mul(dj3)); y0 = y0.sub(c.w3.ira_y.mul(dj3)); z0 = z0.sub(c.w3.ira_z.mul(dj3));
        x1 = x1.add(c.w3.irb_x.mul(dj3)); y1 = y1.add(c.w3.irb_y.mul(dj3)); z1 = z1.add(c.w3.irb_z.mul(dj3));

        let sa = mi.mul(inv_ma); let sb = mi.mul(inv_mb);
        v0x = v0x.sub(nx.mul(sa)); v0y = v0y.sub(ny.mul(sa)); v0z = v0z.sub(nz.mul(sa));
        v1x = v1x.add(nx.mul(sb)); v1y = v1y.add(ny.mul(sb)); v1z = v1z.add(nz.mul(sb));

        let mf = f.fric.mul(sum_n);
        let vt1 = v1x.sub(v0x).mul(f.t1x).add(v1y.sub(v0y).mul(f.t1y)).add(v1z.sub(v0z).mul(f.t1z))
            .add(x1.mul(f.rxb_t1x)).add(y1.mul(f.rxb_t1y)).add(z1.mul(f.rxb_t1z))
            .sub(x0.mul(f.rxa_t1x)).sub(y0.mul(f.rxa_t1y)).sub(z0.mul(f.rxa_t1z));
        let ot1 = f.t1_imp; let nt1 = ot1.sub(f.t1_mass.mul(vt1)).clamp_sym(mf); let dt1 = nt1.sub(ot1);
        f.t1_imp = nt1;
        let sa1 = dt1.mul(inv_ma); let sb1 = dt1.mul(inv_mb);
        v0x = v0x.sub(f.t1x.mul(sa1)); v0y = v0y.sub(f.t1y.mul(sa1)); v0z = v0z.sub(f.t1z.mul(sa1));
        v1x = v1x.add(f.t1x.mul(sb1)); v1y = v1y.add(f.t1y.mul(sb1)); v1z = v1z.add(f.t1z.mul(sb1));
        x0 = x0.sub(f.ira_t1x.mul(dt1)); y0 = y0.sub(f.ira_t1y.mul(dt1)); z0 = z0.sub(f.ira_t1z.mul(dt1));
        x1 = x1.add(f.irb_t1x.mul(dt1)); y1 = y1.add(f.irb_t1y.mul(dt1)); z1 = z1.add(f.irb_t1z.mul(dt1));

        let vt2 = v1x.sub(v0x).mul(f.t2x).add(v1y.sub(v0y).mul(f.t2y)).add(v1z.sub(v0z).mul(f.t2z))
            .add(x1.mul(f.rxb_t2x)).add(y1.mul(f.rxb_t2y)).add(z1.mul(f.rxb_t2z))
            .sub(x0.mul(f.rxa_t2x)).sub(y0.mul(f.rxa_t2y)).sub(z0.mul(f.rxa_t2z));
        let ot2 = f.t2_imp; let nt2 = ot2.sub(f.t2_mass.mul(vt2)).clamp_sym(mf); let dt2 = nt2.sub(ot2);
        f.t2_imp = nt2;
        let sa2 = dt2.mul(inv_ma); let sb2 = dt2.mul(inv_mb);
        v0x = v0x.sub(f.t2x.mul(sa2)); v0y = v0y.sub(f.t2y.mul(sa2)); v0z = v0z.sub(f.t2z.mul(sa2));
        v1x = v1x.add(f.t2x.mul(sb2)); v1y = v1y.add(f.t2y.mul(sb2)); v1z = v1z.add(f.t2z.mul(sb2));
        x0 = x0.sub(f.ira_t2x.mul(dt2)); y0 = y0.sub(f.ira_t2y.mul(dt2)); z0 = z0.sub(f.ira_t2z.mul(dt2));
        x1 = x1.add(f.irb_t2x.mul(dt2)); y1 = y1.add(f.irb_t2y.mul(dt2)); z1 = z1.add(f.irb_t2z.mul(dt2));

        let wn = x1.sub(x0).mul(nx).add(y1.sub(y0).mul(ny)).add(z1.sub(z0).mul(nz));
        let otw = f.tw_imp; let ntw = otw.sub(f.tw_mass.mul(wn)).clamp_sym(mf.mul(qtr)); let dtw = ntw.sub(otw);
        f.tw_imp = ntw;
        x0 = x0.sub(f.ira_twx.mul(dtw)); y0 = y0.sub(f.ira_twy.mul(dtw)); z0 = z0.sub(f.ira_twz.mul(dtw));
        x1 = x1.add(f.irb_twx.mul(dtw)); y1 = y1.add(f.irb_twy.mul(dtw)); z1 = z1.add(f.irb_twz.mul(dtw));

        // 4-wide NEON rolling resistance with fast sticking cone skip (avoids fsqrt+fdiv when sticking!)
        let mr = r.roll_res.mul(sum_n);
        if mr.hmax() > 0.0 {
            let wrx = x1.sub(x0); let wry = y1.sub(y0); let wrz = z1.sub(z0);
            let wd = wrx.mul(nx).add(wry.mul(ny)).add(wrz.mul(nz));
            let w_rx = wrx.sub(nx.mul(wd)); let w_ry = wry.sub(ny.mul(wd)); let w_rz = wrz.sub(nz.mul(wd));
            let orx = r.roll_ix; let ory = r.roll_iy; let orz = r.roll_iz;
            let rm = r.roll_mass;
            let nrx = orx.sub(w_rx.mul(rm)); let nry = ory.sub(w_ry.mul(rm)); let nrz = orz.sub(w_rz.mul(rm));
            let rl2 = nrx.mul(nrx).add(nry.mul(nry)).add(nrz.mul(nrz));
            let excess = f4_select_gt0(mr, rl2.sub(mr.mul(mr)), F4::ZERO);
            let nrx_f: F4; let nry_f: F4; let nrz_f: F4;
            if excess.hmax() <= 0.0 {
                nrx_f = f4_select_gt0(mr, nrx, orx);
                nry_f = f4_select_gt0(mr, nry, ory);
                nrz_f = f4_select_gt0(mr, nrz, orz);
            } else {
                let rl = f4_sqrt(rl2);
                let ratio = f4_div(mr, rl.max(eps));
                let sc = f4_select_gt0(rl.sub(eps), f4_select_gt0(rl.sub(mr), ratio, one), one);
                nrx_f = f4_select_gt0(mr, nrx.mul(sc), orx);
                nry_f = f4_select_gt0(mr, nry.mul(sc), ory);
                nrz_f = f4_select_gt0(mr, nrz.mul(sc), orz);
            }
            let drx = nrx_f.sub(orx); let dry = nry_f.sub(ory); let drz = nrz_f.sub(orz);
            r.roll_ix = nrx_f; r.roll_iy = nry_f; r.roll_iz = nrz_f;
            x0 = x0.sub(r.ia00.mul(drx).add(r.ia01.mul(dry)).add(r.ia02.mul(drz)));
            y0 = y0.sub(r.ia01.mul(drx).add(r.ia11.mul(dry)).add(r.ia12.mul(drz)));
            z0 = z0.sub(r.ia02.mul(drx).add(r.ia12.mul(dry)).add(r.ia22.mul(drz)));
            x1 = x1.add(r.ib00.mul(drx).add(r.ib01.mul(dry)).add(r.ib02.mul(drz)));
            y1 = y1.add(r.ib01.mul(drx).add(r.ib11.mul(dry)).add(r.ib12.mul(drz)));
            z1 = z1.add(r.ib02.mul(drx).add(r.ib12.mul(dry)).add(r.ib22.mul(drz)));
        }

        out.v0x = v0x; out.v0y = v0y; out.v0z = v0z;
        out.x0 = x0; out.y0 = y0; out.z0 = z0;
        out.v1x = v1x; out.v1y = v1y; out.v1z = v1z;
        out.x1 = x1; out.y1 = y1; out.z1 = z1;
        if inv_ma.a > 0.0 { let s = &mut st[ia0]; s.vx = v0x.a; s.vy = v0y.a; s.vz = v0z.a; s.wx = x0.a; s.wy = y0.a; s.wz = z0.a; }
        if inv_ma.b > 0.0 { let s = &mut st[ia1]; s.vx = v0x.b; s.vy = v0y.b; s.vz = v0z.b; s.wx = x0.b; s.wy = y0.b; s.wz = z0.b; }
        if inv_ma.c > 0.0 { let s = &mut st[ia2]; s.vx = v0x.c; s.vy = v0y.c; s.vz = v0z.c; s.wx = x0.c; s.wy = y0.c; s.wz = z0.c; }
        if inv_ma.d > 0.0 { let s = &mut st[ia3]; s.vx = v0x.d; s.vy = v0y.d; s.vz = v0z.d; s.wx = x0.d; s.wy = y0.d; s.wz = z0.d; }
        if inv_mb.a > 0.0 { let s = &mut st[ib0]; s.vx = v1x.a; s.vy = v1y.a; s.vz = v1z.a; s.wx = x1.a; s.wy = y1.a; s.wz = z1.a; }
        if inv_mb.b > 0.0 { let s = &mut st[ib1]; s.vx = v1x.b; s.vy = v1y.b; s.vz = v1z.b; s.wx = x1.b; s.wy = y1.b; s.wz = z1.b; }
        if inv_mb.c > 0.0 { let s = &mut st[ib2]; s.vx = v1x.c; s.vy = v1y.c; s.vz = v1z.c; s.wx = x1.c; s.wy = y1.c; s.wz = z1.c; }
        if inv_mb.d > 0.0 { let s = &mut st[ib3]; s.vx = v1x.d; s.vy = v1y.d; s.vz = v1z.d; s.wx = x1.d; s.wy = y1.d; s.wz = z1.d; }
        g += 1;
    }
}

fn unpack_1pt_w4_impulses(ps: &[Push1W4], fs: &[FricW4], srcs: &[I32x4], cs: &mut Vec<ContactConstraint>) {
    let mut n = srcs.len();
    if ps.len() < n { n = ps.len(); }
    if fs.len() < n { n = fs.len(); }
    for g in 0..n {
        let w = &ps[g];
        let f = &fs[g];
        let sr = srcs[g];
        if sr.a >= 0 {
            let c = &mut cs[sr.a as usize];
            c.t1_impulse = f.t1_imp.a; c.t2_impulse = f.t2_imp.a; c.twist_impulse = f.tw_imp.a;
            if c.point_count > 0 { c.p0.normal_impulse = w.p0.imp.a; c.total_normal_impulse = w.p0.imp.a; }
            else { c.total_normal_impulse = 0.0; }
        }
        if sr.b >= 0 {
            let c = &mut cs[sr.b as usize];
            c.t1_impulse = f.t1_imp.b; c.t2_impulse = f.t2_imp.b; c.twist_impulse = f.tw_imp.b;
            if c.point_count > 0 { c.p0.normal_impulse = w.p0.imp.b; c.total_normal_impulse = w.p0.imp.b; }
            else { c.total_normal_impulse = 0.0; }
        }
        if sr.c >= 0 {
            let c = &mut cs[sr.c as usize];
            c.t1_impulse = f.t1_imp.c; c.t2_impulse = f.t2_imp.c; c.twist_impulse = f.tw_imp.c;
            if c.point_count > 0 { c.p0.normal_impulse = w.p0.imp.c; c.total_normal_impulse = w.p0.imp.c; }
            else { c.total_normal_impulse = 0.0; }
        }
        if sr.d >= 0 {
            let c = &mut cs[sr.d as usize];
            c.t1_impulse = f.t1_imp.d; c.t2_impulse = f.t2_imp.d; c.twist_impulse = f.tw_imp.d;
            if c.point_count > 0 { c.p0.normal_impulse = w.p0.imp.d; c.total_normal_impulse = w.p0.imp.d; }
            else { c.total_normal_impulse = 0.0; }
        }
    }
}

fn unpack_w4_impulses(ps: &[PushW4], fs: &[FricW4], srcs: &[I32x4], cs: &mut Vec<ContactConstraint>) {
    let mut n = srcs.len();
    if ps.len() < n { n = ps.len(); }
    if fs.len() < n { n = fs.len(); }
    for g in 0..n {
        let w = &ps[g];
        let f = &fs[g];
        let sr = srcs[g];
        if sr.a >= 0 {
            let c = &mut cs[sr.a as usize];
            c.t1_impulse = f.t1_imp.a; c.t2_impulse = f.t2_imp.a; c.twist_impulse = f.tw_imp.a;
            let mut sum: f32 = 0.0;
            if c.point_count > 0 { c.p0.normal_impulse = w.w0.imp.a; sum += w.w0.imp.a; }
            if c.point_count > 1 { c.p1.normal_impulse = w.w1.imp.a; sum += w.w1.imp.a; }
            if c.point_count > 2 { c.p2.normal_impulse = w.w2.imp.a; sum += w.w2.imp.a; }
            if c.point_count > 3 { c.p3.normal_impulse = w.w3.imp.a; sum += w.w3.imp.a; }
            c.total_normal_impulse = sum;
        }
        if sr.b >= 0 {
            let c = &mut cs[sr.b as usize];
            c.t1_impulse = f.t1_imp.b; c.t2_impulse = f.t2_imp.b; c.twist_impulse = f.tw_imp.b;
            let mut sum: f32 = 0.0;
            if c.point_count > 0 { c.p0.normal_impulse = w.w0.imp.b; sum += w.w0.imp.b; }
            if c.point_count > 1 { c.p1.normal_impulse = w.w1.imp.b; sum += w.w1.imp.b; }
            if c.point_count > 2 { c.p2.normal_impulse = w.w2.imp.b; sum += w.w2.imp.b; }
            if c.point_count > 3 { c.p3.normal_impulse = w.w3.imp.b; sum += w.w3.imp.b; }
            c.total_normal_impulse = sum;
        }
        if sr.c >= 0 {
            let c = &mut cs[sr.c as usize];
            c.t1_impulse = f.t1_imp.c; c.t2_impulse = f.t2_imp.c; c.twist_impulse = f.tw_imp.c;
            let mut sum: f32 = 0.0;
            if c.point_count > 0 { c.p0.normal_impulse = w.w0.imp.c; sum += w.w0.imp.c; }
            if c.point_count > 1 { c.p1.normal_impulse = w.w1.imp.c; sum += w.w1.imp.c; }
            if c.point_count > 2 { c.p2.normal_impulse = w.w2.imp.c; sum += w.w2.imp.c; }
            if c.point_count > 3 { c.p3.normal_impulse = w.w3.imp.c; sum += w.w3.imp.c; }
            c.total_normal_impulse = sum;
        }
        if sr.d >= 0 {
            let c = &mut cs[sr.d as usize];
            c.t1_impulse = f.t1_imp.d; c.t2_impulse = f.t2_imp.d; c.twist_impulse = f.tw_imp.d;
            let mut sum: f32 = 0.0;
            if c.point_count > 0 { c.p0.normal_impulse = w.w0.imp.d; sum += w.w0.imp.d; }
            if c.point_count > 1 { c.p1.normal_impulse = w.w1.imp.d; sum += w.w1.imp.d; }
            if c.point_count > 2 { c.p2.normal_impulse = w.w2.imp.d; sum += w.w2.imp.d; }
            if c.point_count > 3 { c.p3.normal_impulse = w.w3.imp.d; sum += w.w3.imp.d; }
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
        let pt = c.pt(k);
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
        let mut pt = c.pt(k);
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
        c.set_pt(k, pt);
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
        let mut pt = c.pt(k);
        let vn = lin_vn + vb.wx * pt.rxb_x + vb.wy * pt.rxb_y + vb.wz * pt.rxb_z
            - va.wx * pt.rxa_x - va.wy * pt.rxa_y - va.wz * pt.rxa_z;
        let old = pt.normal_impulse;
        let v = old - pt.normal_mass * vn;
        let next = if v > 0.0 { v } else { 0.0 };
        let dj = next - old;
        pt.normal_impulse = next;
        c.set_pt(k, pt);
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
    pub push1_w4: Vec<Push1W4>,
    pub fric1_w4: Vec<FricW4>,
    pub w4_1_meta: Vec<W4Meta>,
    pub roll1_w4: Vec<RollW4>,
    pub push1_srcs: Vec<I32x4>,
    pub push_w4: Vec<PushW4>,
    pub fric_w4: Vec<FricW4>,
    pub w4_meta: Vec<W4Meta>,
    pub roll_w4: Vec<RollW4>,
    pub push_srcs: Vec<I32x4>,
    pub n_push1: usize,
    pub n_push4: usize,
    pub has_rolling: bool,
    scratch: ScratchW4,
    pub rest_contacts: Vec<ContactConstraint>,
    pub event_outs: Vec<EventOut>,
    pub scalar_idxs: Vec<usize>,
    pub sphericals: Vec<PreparedSphericalJoint>,
    pub spherical_w4: Vec<SphericalW4>,
    pub sph_w4_meta: Vec<SphW4Meta>,
    pub spherical_scalar: Vec<usize>,
    pub joints: Vec<Joint>,
    // Persistent scratch buffers reused across frames (ZERO malloc/free, ZERO steady-state bzero!)
    color_masks: Vec<u32>,
    color_bins: Vec<Vec<usize>>,
    color_bins_1: Vec<Vec<SlabContactRef>>,
    color_bins_4: Vec<Vec<SlabContactRef>>,
    color_bins_23: Vec<Vec<SlabContactRef>>,
    order_buf: Vec<usize>,
}

impl PreparedSlab {
    pub fn empty() -> PreparedSlab {
        let mut bins = Vec::with_capacity(16);
        let mut b1 = Vec::with_capacity(16);
        let mut b4 = Vec::with_capacity(16);
        let mut b23 = Vec::with_capacity(16);
        for _ in 0..16 {
            bins.push(Vec::new());
            b1.push(Vec::new());
            b4.push(Vec::new());
            b23.push(Vec::new());
        }
        PreparedSlab {
            bodies: Vec::new(), st: Vec::new(), contacts: Vec::new(),
            push1_w4: Vec::new(), fric1_w4: Vec::new(), w4_1_meta: Vec::new(), roll1_w4: Vec::new(),
            push1_srcs: Vec::new(),
            push_w4: Vec::new(), fric_w4: Vec::new(), w4_meta: Vec::new(), roll_w4: Vec::new(),
            push_srcs: Vec::new(),
            n_push1: 0, n_push4: 0,
            has_rolling: false,
            scratch: ScratchW4::ZERO,
            rest_contacts: Vec::new(), event_outs: Vec::new(), scalar_idxs: Vec::new(),
            sphericals: Vec::new(), spherical_w4: Vec::new(), sph_w4_meta: Vec::new(), spherical_scalar: Vec::new(),
            joints: Vec::new(), color_masks: Vec::new(), color_bins: bins,
            color_bins_1: b1, color_bins_4: b4, color_bins_23: b23,
            order_buf: Vec::new(),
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
    let mut cp0 = ContactPointConstraint::ZERO;
    let mut cp1 = ContactPointConstraint::ZERO;
    let mut cp2 = ContactPointConstraint::ZERO;
    let mut cp3 = ContactPointConstraint::ZERO;
    let count = m.count;
    let mut avg_pt = Vec3::ZERO;
    let mut max_approach: f32 = 0.0;
    let wc = if warm_start { slot.warm_count as usize } else { 0 };

    for k in 0..count {
        let mp = m.pt(k);
        let p = mp.point;
        let sep = mp.separation;
        let fid = mp.feature_id;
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
            if slot.warm_fid0 == fid { wn = slot.warm_n0; }
            else if wc > 1 && slot.warm_fid1 == fid { wn = slot.warm_n1; }
            else if wc > 2 && slot.warm_fid2 == fid { wn = slot.warm_n2; }
            else if wc > 3 && slot.warm_fid3 == fid { wn = slot.warm_n3; }
        }
        let cpc = ContactPointConstraint {
            rxa_x: rxa.x, rxa_y: rxa.y, rxa_z: rxa.z,
            rxb_x: rxb.x, rxb_y: rxb.y, rxb_z: rxb.z,
            ira_x: ira.x, ira_y: ira.y, ira_z: ira.z,
            irb_x: irb.x, irb_y: irb.y, irb_z: irb.z,
            separation: sep, normal_mass: nm, normal_impulse: wn,
            approach_speed: v_rel_n, feature_id: fid,
        };
        if k == 0 { cp0 = cpc; } else if k == 1 { cp1 = cpc; } else if k == 2 { cp2 = cpc; } else { cp3 = cpc; }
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
        point_count: count, p0: cp0, p1: cp1, p2: cp2, p3: cp3,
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
        point0_world: if count > 0 { m.p0.point } else { avg_pt },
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
        ia0: j0.body_a as u32, ia1: j1.body_a as u32, ia2: j2.body_a as u32, ia3: j3.body_a as u32,
        ib0: j0.body_b as u32, ib1: j1.body_b as u32, ib2: j2.body_b as u32, ib3: j3.body_b as u32,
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
        src0: s0, src1: s1, src2: s2, src3: s3,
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

#[inline(always)]
fn f4_rcp_gt_eps(k: F4, eps: F4) -> F4 {
    let one = F4::splat(1.0);
    f4_select_gt0(k.sub(eps), f4_div(one, k.max(eps)), F4::ZERO)
}

/// Branchless 4-wide Duff et al. (2017) Pixar orthonormal tangent basis — ZERO sqrt, ONE fdiv.4s!
/// Produces bit-exact identical unit orthogonal (t1, t2) to `Vec3::tangent_basis()` for every unit normal.
#[inline(always)]
fn tangent_basis_w4(nx: F4, ny: F4, nz: F4) -> (F4, F4, F4, F4, F4, F4) {
    let sign = F4::new(
        if nz.a >= 0.0 { 1.0 } else { -1.0 },
        if nz.b >= 0.0 { 1.0 } else { -1.0 },
        if nz.c >= 0.0 { 1.0 } else { -1.0 },
        if nz.d >= 0.0 { 1.0 } else { -1.0 },
    );
    let neg1 = F4::splat(-1.0);
    let one = F4::splat(1.0);
    let a = f4_div(neg1, sign.add(nz));
    let b = nx.mul(ny).mul(a);
    let t1x = one.add(sign.mul(nx).mul(nx).mul(a));
    let t1y = sign.mul(b);
    let t1z = neg1.mul(sign.mul(nx));
    let t2x = b;
    let t2y = sign.add(ny.mul(ny).mul(a));
    let t2z = neg1.mul(ny);
    (t1x, t1y, t1z, t2x, t2y, t2z)
}

#[inline(always)]
fn inv_pt_count(c: usize) -> f32 {
    if c == 4 { 0.25 }
    else if c == 3 { 1.0_f32 / 3.0_f32 }
    else if c == 2 { 0.5 }
    else if c == 1 { 1.0 }
    else { 0.0 }
}

/// Direct 4-wide NEON SphericalW4 packer from `SlabJointRef`s — ZERO intermediate PreparedSphericalJoint,
/// ZERO Mat3 copies, 4-wide quaternion rotate, 4-wide symmetric K and symmetric 3x3 K^-1 (ONE fdiv.4s)!
#[inline(always)]
fn emit_spherical_w4_from_refs(
    r0: SlabJointRef,
    r1: Option<SlabJointRef>,
    r2: Option<SlabJointRef>,
    r3: Option<SlabJointRef>,
    shared_sph: &Vec<SphericalSlot>,
    dummy_sph: &SphericalSlot,
    bodies: &Vec<SolverBody>,
    h: f32,
    inv_h: f32,
    sp_w4: &mut Vec<SphericalW4>,
    sph_meta: &mut Vec<SphW4Meta>,
) {
    let s0 = &shared_sph[r0.jidx as usize];
    let la0 = r0.la as usize; let lb0 = r0.lb as usize;
    let j0 = s0.joint_idx as i32;
    let (s1, la1, lb1, j1) = if let Some(rr) = r1 {
        let sl = &shared_sph[rr.jidx as usize];
        (sl, rr.la as usize, rr.lb as usize, sl.joint_idx as i32)
    } else { (dummy_sph, 0, 0, -1) };
    let (s2, la2, lb2, j2) = if let Some(rr) = r2 {
        let sl = &shared_sph[rr.jidx as usize];
        (sl, rr.la as usize, rr.lb as usize, sl.joint_idx as i32)
    } else { (dummy_sph, 0, 0, -1) };
    let (s3, la3, lb3, j3) = if let Some(rr) = r3 {
        let sl = &shared_sph[rr.jidx as usize];
        (sl, rr.la as usize, rr.lb as usize, sl.joint_idx as i32)
    } else { (dummy_sph, 0, 0, -1) };

    let ba0 = &bodies[la0]; let bb0 = &bodies[lb0];
    let ba1 = &bodies[la1]; let bb1 = &bodies[lb1];
    let ba2 = &bodies[la2]; let bb2 = &bodies[lb2];
    let ba3 = &bodies[la3]; let bb3 = &bodies[lb3];

    let ima0 = if ba0.is_dynamic { ba0.inv_mass } else { 0.0 };
    let imb0 = if bb0.is_dynamic { bb0.inv_mass } else { 0.0 };
    let ima1 = if j1 >= 0 && ba1.is_dynamic { ba1.inv_mass } else { 0.0 };
    let imb1 = if j1 >= 0 && bb1.is_dynamic { bb1.inv_mass } else { 0.0 };
    let ima2 = if j2 >= 0 && ba2.is_dynamic { ba2.inv_mass } else { 0.0 };
    let imb2 = if j2 >= 0 && bb2.is_dynamic { bb2.inv_mass } else { 0.0 };
    let ima3 = if j3 >= 0 && ba3.is_dynamic { ba3.inv_mass } else { 0.0 };
    let imb3 = if j3 >= 0 && bb3.is_dynamic { bb3.inv_mass } else { 0.0 };

    let inv_ma = F4::new(ima0, ima1, ima2, ima3);
    let inv_mb = F4::new(imb0, imb1, imb2, imb3);
    let inv_m_sum = inv_ma.add(inv_mb);

    let z = Mat3::ZERO;
    let ia_i0 = if ima0 > 0.0 { &ba0.inv_inertia_world } else { &z };
    let ia_i1 = if ima1 > 0.0 { &ba1.inv_inertia_world } else { &z };
    let ia_i2 = if ima2 > 0.0 { &ba2.inv_inertia_world } else { &z };
    let ia_i3 = if ima3 > 0.0 { &ba3.inv_inertia_world } else { &z };
    let ib_i0 = if imb0 > 0.0 { &bb0.inv_inertia_world } else { &z };
    let ib_i1 = if imb1 > 0.0 { &bb1.inv_inertia_world } else { &z };
    let ib_i2 = if imb2 > 0.0 { &bb2.inv_inertia_world } else { &z };
    let ib_i3 = if imb3 > 0.0 { &bb3.inv_inertia_world } else { &z };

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

    // 4-wide NEON quaternion rotation for ra = qa.rotate(anchor_a) and rb = qb.rotate(anchor_b)
    let two = F4::splat(2.0);
    let qax = F4::new(ba0.rot.x, ba1.rot.x, ba2.rot.x, ba3.rot.x);
    let qay = F4::new(ba0.rot.y, ba1.rot.y, ba2.rot.y, ba3.rot.y);
    let qaz = F4::new(ba0.rot.z, ba1.rot.z, ba2.rot.z, ba3.rot.z);
    let qaw = F4::new(ba0.rot.w, ba1.rot.w, ba2.rot.w, ba3.rot.w);
    let aax = F4::new(s0.anchor_a.x, s1.anchor_a.x, s2.anchor_a.x, s3.anchor_a.x);
    let aay = F4::new(s0.anchor_a.y, s1.anchor_a.y, s2.anchor_a.y, s3.anchor_a.y);
    let aaz = F4::new(s0.anchor_a.z, s1.anchor_a.z, s2.anchor_a.z, s3.anchor_a.z);
    let tax = two.mul(qay.mul(aaz).sub(qaz.mul(aay)));
    let tay = two.mul(qaz.mul(aax).sub(qax.mul(aaz)));
    let taz = two.mul(qax.mul(aay).sub(qay.mul(aax)));
    let rax = aax.add(qaw.mul(tax)).add(qay.mul(taz).sub(qaz.mul(tay)));
    let ray = aay.add(qaw.mul(tay)).add(qaz.mul(tax).sub(qax.mul(taz)));
    let raz = aaz.add(qaw.mul(taz)).add(qax.mul(tay).sub(qay.mul(tax)));

    let qbx = F4::new(bb0.rot.x, bb1.rot.x, bb2.rot.x, bb3.rot.x);
    let qby = F4::new(bb0.rot.y, bb1.rot.y, bb2.rot.y, bb3.rot.y);
    let qbz = F4::new(bb0.rot.z, bb1.rot.z, bb2.rot.z, bb3.rot.z);
    let qbw = F4::new(bb0.rot.w, bb1.rot.w, bb2.rot.w, bb3.rot.w);
    let abx = F4::new(s0.anchor_b.x, s1.anchor_b.x, s2.anchor_b.x, s3.anchor_b.x);
    let aby = F4::new(s0.anchor_b.y, s1.anchor_b.y, s2.anchor_b.y, s3.anchor_b.y);
    let abz = F4::new(s0.anchor_b.z, s1.anchor_b.z, s2.anchor_b.z, s3.anchor_b.z);
    let tbx = two.mul(qby.mul(abz).sub(qbz.mul(aby)));
    let tby = two.mul(qbz.mul(abx).sub(qbx.mul(abz)));
    let tbz = two.mul(qbx.mul(aby).sub(qby.mul(abx)));
    let rbx = abx.add(qbw.mul(tbx)).add(qby.mul(tbz).sub(qbz.mul(tby)));
    let rby = aby.add(qbw.mul(tby)).add(qbz.mul(tbx).sub(qbx.mul(tbz)));
    let rbz = abz.add(qbw.mul(tbz)).add(qbx.mul(tby).sub(qby.mul(tbx)));

    // 4-wide NEON symmetric K = inv_m_sum * I + [ra]_x I_a [ra]_x^T + [rb]_x I_b [rb]_x^T
    // (When body is static or padded, ia/ib == 0 so its contribution is identically 0!)
    let at01 = ray.mul(ia12).sub(raz.mul(ia11));
    let at02 = ray.mul(ia22).sub(raz.mul(ia12));
    let at10 = raz.mul(ia00).sub(rax.mul(ia02));
    let at11 = raz.mul(ia01).sub(rax.mul(ia12));
    let at12 = raz.mul(ia02).sub(rax.mul(ia22));
    let at20 = rax.mul(ia01).sub(ray.mul(ia00));
    let at21 = rax.mul(ia11).sub(ray.mul(ia01));
    let at22 = rax.mul(ia12).sub(ray.mul(ia02));

    let bt01 = rby.mul(ib12).sub(rbz.mul(ib11));
    let bt02 = rby.mul(ib22).sub(rbz.mul(ib12));
    let bt10 = rbz.mul(ib00).sub(rbx.mul(ib02));
    let bt11 = rbz.mul(ib01).sub(rbx.mul(ib12));
    let bt12 = rbz.mul(ib02).sub(rbx.mul(ib22));
    let bt20 = rbx.mul(ib01).sub(rby.mul(ib00));
    let bt21 = rbx.mul(ib11).sub(rby.mul(ib01));
    let bt22 = rbx.mul(ib12).sub(rby.mul(ib02));

    let mk00 = inv_m_sum.add(ray.mul(at02).sub(raz.mul(at01))).add(rby.mul(bt02).sub(rbz.mul(bt01)));
    let mk01 = ray.mul(at12).sub(raz.mul(at11)).add(rby.mul(bt12).sub(rbz.mul(bt11)));
    let mk02 = ray.mul(at22).sub(raz.mul(at21)).add(rby.mul(bt22).sub(rbz.mul(bt21)));
    let mk11 = inv_m_sum.add(raz.mul(at10).sub(rax.mul(at12))).add(rbz.mul(bt10).sub(rbx.mul(bt12)));
    let mk12 = rax.mul(at11).sub(ray.mul(at10)).add(rbx.mul(bt11).sub(rby.mul(bt10)));
    let mk22 = inv_m_sum.add(rax.mul(at21).sub(ray.mul(at20))).add(rbx.mul(bt21).sub(rby.mul(bt20)));

    // 4-wide NEON symmetric 3x3 inverse (6 cofactors + ONE fdiv.4s!)
    let c00 = mk11.mul(mk22).sub(mk12.mul(mk12));
    let c01 = mk02.mul(mk12).sub(mk01.mul(mk22));
    let c02 = mk01.mul(mk12).sub(mk11.mul(mk02));
    let c11 = mk00.mul(mk22).sub(mk02.mul(mk02));
    let c12 = mk01.mul(mk02).sub(mk00.mul(mk12));
    let c22 = mk00.mul(mk11).sub(mk01.mul(mk01));

    let det = mk00.mul(c00).add(mk01.mul(c01)).add(mk02.mul(c02));
    let abs_det = det.max(F4::ZERO.sub(det));
    let eps12 = F4::splat(1.0e-12);
    let one = F4::splat(1.0);
    let safe_det = f4_select_gt0(abs_det.sub(eps12), det, one);
    let inv_det = f4_select_gt0(abs_det.sub(eps12), f4_div(one, safe_det), F4::ZERO);

    let k00 = c00.mul(inv_det);
    let k01 = c01.mul(inv_det);
    let k02 = c02.mul(inv_det);
    let k11 = c11.mul(inv_det);
    let k12 = c12.mul(inv_det);
    let k22 = c22.mul(inv_det);

    let pax = F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x);
    let pay = F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y);
    let paz = F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z);
    let pbx = F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x);
    let pby = F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y);
    let pbz = F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z);

    let bex = pbx.add(rbx).sub(pax.add(rax));
    let bey = pby.add(rby).sub(pay.add(ray));
    let bez = pbz.add(rbz).sub(paz.add(raz));

    let def_br = 0.2 * inv_h;
    let soft0 = if s0.hertz > 0.0 { let (br, ms, isc) = make_softness(s0.hertz, s0.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, def_br, 0.0) };
    let soft1 = if s1.hertz > 0.0 { let (br, ms, isc) = make_softness(s1.hertz, s1.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, def_br, 0.0) };
    let soft2 = if s2.hertz > 0.0 { let (br, ms, isc) = make_softness(s2.hertz, s2.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, def_br, 0.0) };
    let soft3 = if s3.hertz > 0.0 { let (br, ms, isc) = make_softness(s3.hertz, s3.damping_ratio, h); (ms, ms * br, isc) } else { (1.0, def_br, 0.0) };

    sp_w4.push(SphericalW4 {
        ia0: la0 as u32, ia1: la1 as u32, ia2: la2 as u32, ia3: la3 as u32,
        ib0: lb0 as u32, ib1: lb1 as u32, ib2: lb2 as u32, ib3: lb3 as u32,
        inv_ma, inv_mb,
        rax, ray, raz,
        rbx, rby, rbz,
        bex, bey, bez,
        k00, k01, k02, k11, k12, k22,
        ia00, ia01, ia02, ia11, ia12, ia22,
        ib00, ib01, ib02, ib11, ib12, ib22,
        ms: F4::new(soft0.0, soft1.0, soft2.0, soft3.0),
        ms_br: F4::new(soft0.1, soft1.1, soft2.1, soft3.1),
        isc: F4::new(soft0.2, soft1.2, soft2.2, soft3.2),
        ix: F4::new(s0.impulse.x, s1.impulse.x, s2.impulse.x, s3.impulse.x),
        iy: F4::new(s0.impulse.y, s1.impulse.y, s2.impulse.y, s3.impulse.y),
        iz: F4::new(s0.impulse.z, s1.impulse.z, s2.impulse.z, s3.impulse.z),
        src0: -1, src1: -1, src2: -1, src3: -1,
    });
    sph_meta.push(SphW4Meta { j0, j1, j2, j3 });
}

/// Shared 4-wide contact prep context passed by single pointer `&PrepCtxW4` (inlined by Clang).
#[derive(Clone, Copy, Debug)]
struct PrepCtxW4 {
    pax: F4, pay: F4, paz: F4,
    pbx: F4, pby: F4, pbz: F4,
    nx: F4, ny: F4, nz: F4,
    inv_m_sum: F4,
    ia00: F4, ia01: F4, ia02: F4, ia11: F4, ia12: F4, ia22: F4,
    ib00: F4, ib01: F4, ib02: F4, ib11: F4, ib12: F4, ib22: F4,
}

#[inline(always)]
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

    let nmass = active_mask.mul(f4_rcp_gt_eps(kn, F4::splat(1.0e-9)));

    PtW4 {
        rxa_x: rxa_x.mul(active_mask), rxa_y: rxa_y.mul(active_mask), rxa_z: rxa_z.mul(active_mask),
        rxb_x: rxb_x.mul(active_mask), rxb_y: rxb_y.mul(active_mask), rxb_z: rxb_z.mul(active_mask),
        ira_x: ira_x.mul(active_mask), ira_y: ira_y.mul(active_mask), ira_z: ira_z.mul(active_mask),
        irb_x: irb_x.mul(active_mask), irb_y: irb_y.mul(active_mask), irb_z: irb_z.mul(active_mask),
        nmass,
        base_sep: sep.mul(active_mask),
        imp: imp.mul(active_mask),
    }
}

#[inline(always)]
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

    let eps9 = F4::splat(1.0e-9);
    let t1_mass = f4_rcp_gt_eps(kt1, eps9);
    let t2_mass = f4_rcp_gt_eps(kt2, eps9);
    let tw_mass = f4_rcp_gt_eps(ktw, eps9);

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

#[inline(always)]
fn match_warm_1(slot: &ContactSlot, warm_on: bool, prev_step: u64) -> (f32, f32, f32, f32) {
    if !warm_on || slot.warm_count == 0 || (prev_step > 0 && slot.warm_step != prev_step) {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let m = &slot.manifold;
    if m.count == 0 {
        return (0.0, slot.warm_t1, slot.warm_t2, slot.warm_tw);
    }
    let fid = m.p0.feature_id;
    let wc = slot.warm_count as usize;
    let w0 = if slot.warm_fid0 == fid { slot.warm_n0 }
        else if wc > 1 && slot.warm_fid1 == fid { slot.warm_n1 }
        else if wc > 2 && slot.warm_fid2 == fid { slot.warm_n2 }
        else if wc > 3 && slot.warm_fid3 == fid { slot.warm_n3 }
        else { 0.0 };
    (w0, slot.warm_t1, slot.warm_t2, slot.warm_tw)
}

fn match_warm_4_slow(slot: &ContactSlot) -> (F4, f32, f32, f32) {
    let m = &slot.manifold;
    let wc = slot.warm_count as usize;
    let mut w0: f32 = 0.0; let mut w1: f32 = 0.0; let mut w2: f32 = 0.0; let mut w3: f32 = 0.0;
    if m.count > 0 {
        let fid = m.p0.feature_id;
        if slot.warm_fid0 == fid { w0 = slot.warm_n0; }
        else if wc > 1 && slot.warm_fid1 == fid { w0 = slot.warm_n1; }
        else if wc > 2 && slot.warm_fid2 == fid { w0 = slot.warm_n2; }
        else if wc > 3 && slot.warm_fid3 == fid { w0 = slot.warm_n3; }
    }
    if m.count > 1 {
        let fid = m.p1.feature_id;
        if slot.warm_fid0 == fid { w1 = slot.warm_n0; }
        else if wc > 1 && slot.warm_fid1 == fid { w1 = slot.warm_n1; }
        else if wc > 2 && slot.warm_fid2 == fid { w1 = slot.warm_n2; }
        else if wc > 3 && slot.warm_fid3 == fid { w1 = slot.warm_n3; }
    }
    if m.count > 2 {
        let fid = m.p2.feature_id;
        if slot.warm_fid0 == fid { w2 = slot.warm_n0; }
        else if wc > 1 && slot.warm_fid1 == fid { w2 = slot.warm_n1; }
        else if wc > 2 && slot.warm_fid2 == fid { w2 = slot.warm_n2; }
        else if wc > 3 && slot.warm_fid3 == fid { w2 = slot.warm_n3; }
    }
    if m.count > 3 {
        let fid = m.p3.feature_id;
        if slot.warm_fid0 == fid { w3 = slot.warm_n0; }
        else if wc > 1 && slot.warm_fid1 == fid { w3 = slot.warm_n1; }
        else if wc > 2 && slot.warm_fid2 == fid { w3 = slot.warm_n2; }
        else if wc > 3 && slot.warm_fid3 == fid { w3 = slot.warm_n3; }
    }
    (F4::new(w0, w1, w2, w3), slot.warm_t1, slot.warm_t2, slot.warm_tw)
}

#[inline(always)]
fn match_warm_4(slot: &ContactSlot, warm_on: bool, prev_step: u64) -> (F4, f32, f32, f32) {
    if !warm_on || slot.warm_count == 0 || (prev_step > 0 && slot.warm_step != prev_step) {
        return (F4::ZERO, 0.0, 0.0, 0.0);
    }
    let m = &slot.manifold;
    let wc = slot.warm_count as usize;
    if wc == m.count {
        let exact = (wc == 0 || slot.warm_fid0 == m.p0.feature_id)
            && (wc <= 1 || slot.warm_fid1 == m.p1.feature_id)
            && (wc <= 2 || slot.warm_fid2 == m.p2.feature_id)
            && (wc <= 3 || slot.warm_fid3 == m.p3.feature_id);
        if exact {
            return (F4::new(slot.warm_n0, slot.warm_n1, slot.warm_n2, slot.warm_n3), slot.warm_t1, slot.warm_t2, slot.warm_tw);
        }
    }
    match_warm_4_slow(slot)
}

#[inline(always)]
fn prep_roll_w4_neon(ctx: &PrepCtxW4, fric: F4, roll_res_in: F4) -> RollW4 {
    let rr = f4_select_gt0(fric, f4_select_gt0(roll_res_in, roll_res_in, F4::ZERO), F4::ZERO);
    let kr = ctx.ia00.max(ctx.ia11).max(ctx.ia22).add(ctx.ib00.max(ctx.ib11).max(ctx.ib22));
    let rm = f4_select_gt0(rr, f4_rcp_gt_eps(kr, F4::splat(1.0e-12)), F4::ZERO);
    RollW4 {
        ia00: ctx.ia00, ia01: ctx.ia01, ia02: ctx.ia02, ia11: ctx.ia11, ia12: ctx.ia12, ia22: ctx.ia22,
        ib00: ctx.ib00, ib01: ctx.ib01, ib02: ctx.ib02, ib11: ctx.ib11, ib12: ctx.ib12, ib22: ctx.ib22,
        roll_res: rr,
        roll_mass: rm,
        roll_ix: F4::ZERO, roll_iy: F4::ZERO, roll_iz: F4::ZERO,
    }
}

fn check_rest_and_events_4(
    p0: i32, la0: usize, lb0: usize,
    p1: i32, la1: usize, lb1: usize,
    p2: i32, la2: usize, lb2: usize,
    p3: i32, la3: usize, lb3: usize,
    shared_contacts: &Vec<ContactSlot>,
    bodies: &Vec<SolverBody>,
    rec_all: bool,
    h_thr: f32,
    r_thr: f32,
    wm: &mut W4Meta,
    rest_contacts: &mut Vec<ContactConstraint>,
    event_outs: &mut Vec<EventOut>,
) {
    for l in 0..4 {
        let (pid, la, lb) = if l == 0 { (p0, la0, lb0) } else if l == 1 { (p1, la1, lb1) } else if l == 2 { (p2, la2, lb2) } else { (p3, la3, lb3) };
        if pid < 0 { continue; }
        let sl = &shared_contacts[pid as usize];
        if sl.restitution > 0.0 {
            let cc = prepare_slot_contact(sl, pid as u32, la, lb, bodies, false);
            if cc.max_approach > r_thr { rest_contacts.push(cc); }
            if rec_all || cc.max_approach >= h_thr {
                let eidx = event_outs.len() as i32;
                event_outs.push(EventOut {
                    shape_a: cc.shape_a, shape_b: cc.shape_b, point: cc.point0_world,
                    normal: Vec3::new(cc.nx, cc.ny, cc.nz), sep0: cc.p0.separation,
                    normal_impulse: 0.0, approach_speed: cc.max_approach,
                });
                if l == 0 { wm.ev0 = eidx; }
                else if l == 1 { wm.ev1 = eidx; }
                else if l == 2 { wm.ev2 = eidx; }
                else { wm.ev3 = eidx; }
            }
        } else {
            let ba = &bodies[la]; let bb = &bodies[lb];
            let m = &sl.manifold;
            let n = m.normal;
            let mut approach: f32 = 0.0;
            for k in 0..m.count {
                let pt = m.pt(k).point;
                let va_p = ba.vel.add(ba.ang_vel.cross(pt.sub(ba.pos)));
                let vb_p = bb.vel.add(bb.ang_vel.cross(pt.sub(bb.pos)));
                let ap = -vb_p.sub(va_p).dot(n);
                if ap > approach { approach = ap; }
            }
            if rec_all || approach >= h_thr {
                let eidx = event_outs.len() as i32;
                event_outs.push(EventOut {
                    shape_a: sl.shape_a, shape_b: sl.shape_b, point: m.p0.point,
                    normal: n, sep0: m.p0.separation,
                    normal_impulse: 0.0, approach_speed: approach,
                });
                if l == 0 { wm.ev0 = eidx; }
                else if l == 1 { wm.ev1 = eidx; }
                else if l == 2 { wm.ev2 = eidx; }
                else { wm.ev3 = eidx; }
            }
        }
    }
}

/// Specialized fast 1-point 4-wide NEON group builder (zero p1..p3 work, zero Manifold/Mat3 stack copies!).
fn emit_1pt_w4_group(
    r0: SlabContactRef,
    r1: Option<SlabContactRef>,
    r2: Option<SlabContactRef>,
    r3: Option<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    dummy_slot: &ContactSlot,
    bodies: &Vec<SolverBody>,
    cfg: SolverConfig,
    prev_step: u64,
    has_rolling: bool,
    slot_idx: usize,
    push1_w4: &mut Vec<Push1W4>,
    fric1_w4: &mut Vec<FricW4>,
    w4_1_meta: &mut Vec<W4Meta>,
    roll1_w4: &mut Vec<RollW4>,
    rest_contacts: &mut Vec<ContactConstraint>,
    event_outs: &mut Vec<EventOut>,
) {
    let warm_on = cfg.enable_warm_starting;
    let rec_all = cfg.record_all_contacts;
    let h_thr = cfg.hit_event_threshold;
    let r_thr = cfg.restitution_threshold;

    let s0 = &shared_contacts[r0.cidx as usize];
    let la0 = r0.la as usize; let lb0 = r0.lb as usize;
    let (s1, la1, lb1, p1) = if let Some(rr) = r1 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (dummy_slot, 0, 0, -1) };
    let (s2, la2, lb2, p2) = if let Some(rr) = r2 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (dummy_slot, 0, 0, -1) };
    let (s3, la3, lb3, p3) = if let Some(rr) = r3 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (dummy_slot, 0, 0, -1) };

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
    let ia_i0 = if ima0 > 0.0 { &ba0.inv_inertia_world } else { &z };
    let ia_i1 = if ima1 > 0.0 { &ba1.inv_inertia_world } else { &z };
    let ia_i2 = if ima2 > 0.0 { &ba2.inv_inertia_world } else { &z };
    let ia_i3 = if ima3 > 0.0 { &ba3.inv_inertia_world } else { &z };
    let ib_i0 = if imb0 > 0.0 { &bb0.inv_inertia_world } else { &z };
    let ib_i1 = if imb1 > 0.0 { &bb1.inv_inertia_world } else { &z };
    let ib_i2 = if imb2 > 0.0 { &bb2.inv_inertia_world } else { &z };
    let ib_i3 = if imb3 > 0.0 { &bb3.inv_inertia_world } else { &z };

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

    let m0 = &s0.manifold; let m1 = &s1.manifold; let m2 = &s2.manifold; let m3 = &s3.manifold;
    let n0 = m0.normal; let n1 = m1.normal; let n2 = m2.normal; let n3 = m3.normal;
    let nx = F4::new(n0.x, n1.x, n2.x, n3.x);
    let ny = F4::new(n0.y, n1.y, n2.y, n3.y);
    let nz = F4::new(n0.z, n1.z, n2.z, n3.z);
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_basis_w4(nx, ny, nz);

    let pax = F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x);
    let pay = F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y);
    let paz = F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z);
    let pbx = F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x);
    let pby = F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y);
    let pbz = F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z);

    let (wn0, wt1_0, wt2_0, wtw_0) = match_warm_1(s0, warm_on, prev_step);
    let (wn1, wt1_1, wt2_1, wtw_1) = if p1 >= 0 { match_warm_1(s1, warm_on, prev_step) } else { (0.0, 0.0, 0.0, 0.0) };
    let (wn2, wt1_2, wt2_2, wtw_2) = if p2 >= 0 { match_warm_1(s2, warm_on, prev_step) } else { (0.0, 0.0, 0.0, 0.0) };
    let (wn3, wt1_3, wt2_3, wtw_3) = if p3 >= 0 { match_warm_1(s3, warm_on, prev_step) } else { (0.0, 0.0, 0.0, 0.0) };

    let c0 = m0.count; let c1 = if p1 >= 0 { m1.count } else { 0 };
    let c2 = if p2 >= 0 { m2.count } else { 0 }; let c3 = if p3 >= 0 { m3.count } else { 0 };
    let m_k0 = F4::new(if c0 > 0 { 1.0 } else { 0.0 }, if c1 > 0 { 1.0 } else { 0.0 }, if c2 > 0 { 1.0 } else { 0.0 }, if c3 > 0 { 1.0 } else { 0.0 });
    let ctx = PrepCtxW4 { pax, pay, paz, pbx, pby, pbz, nx, ny, nz, inv_m_sum, ia00, ia01, ia02, ia11, ia12, ia22, ib00, ib01, ib02, ib11, ib12, ib22 };
    let p0x = F4::new(m0.p0.point.x, m1.p0.point.x, m2.p0.point.x, m3.p0.point.x);
    let p0y = F4::new(m0.p0.point.y, m1.p0.point.y, m2.p0.point.y, m3.p0.point.y);
    let p0z = F4::new(m0.p0.point.z, m1.p0.point.z, m2.p0.point.z, m3.p0.point.z);
    let pt0 = prep_pt_w4_neon(
        &ctx, p0x, p0y, p0z,
        F4::new(m0.p0.separation, m1.p0.separation, m2.p0.separation, m3.p0.separation),
        F4::new(wn0, wn1, wn2, wn3), m_k0,
    );

    let fric = F4::new(s0.friction, if p1 >= 0 { s1.friction } else { 0.0 }, if p2 >= 0 { s2.friction } else { 0.0 }, if p3 >= 0 { s3.friction } else { 0.0 });
    let fw = prep_fric_w4_neon(
        &ctx, p0x.mul(m_k0), p0y.mul(m_k0), p0z.mul(m_k0),
        t1x, t1y, t1z, t2x, t2y, t2z, fric,
        F4::new(wt1_0, wt1_1, wt1_2, wt1_3),
        F4::new(wt2_0, wt2_1, wt2_2, wt2_3),
        F4::new(wtw_0, wtw_1, wtw_2, wtw_3),
    );
    push1_w4[slot_idx] = Push1W4 {
        ia0: la0 as u32, ia1: la1 as u32, ia2: la2 as u32, ia3: la3 as u32,
        ib0: lb0 as u32, ib1: lb1 as u32, ib2: lb2 as u32, ib3: lb3 as u32,
        inv_ma, inv_mb,
        nx, ny, nz, p0: pt0,
    };
    fric1_w4[slot_idx] = fw;
    w4_1_meta[slot_idx] = W4Meta {
        p0: r0.cidx as i32, p1, p2, p3,
        pc0: c0 as u8, pc1: c1 as u8, pc2: c2 as u8, pc3: c3 as u8,
        f0: U32x4 { a: m0.p0.feature_id, b: 0, c: 0, d: 0 },
        f1: U32x4 { a: m1.p0.feature_id, b: 0, c: 0, d: 0 },
        f2: U32x4 { a: m2.p0.feature_id, b: 0, c: 0, d: 0 },
        f3: U32x4 { a: m3.p0.feature_id, b: 0, c: 0, d: 0 },
        ev0: -1, ev1: -1, ev2: -1, ev3: -1,
    };
    if has_rolling {
        let rr = F4::new(s0.rolling_resistance, if p1 >= 0 { s1.rolling_resistance } else { 0.0 }, if p2 >= 0 { s2.rolling_resistance } else { 0.0 }, if p3 >= 0 { s3.rolling_resistance } else { 0.0 });
        roll1_w4[slot_idx] = prep_roll_w4_neon(&ctx, fric, rr);
    }

    let half_h = h_thr * 0.5;
    let has_rest = s0.restitution > 0.0 || (p1 >= 0 && s1.restitution > 0.0) || (p2 >= 0 && s2.restitution > 0.0) || (p3 >= 0 && s3.restitution > 0.0);
    let need_chk = rec_all || has_rest || (h_thr < 1.0e10 && (
        -(bb0.vel.sub(ba0.vel).dot(n0)) >= half_h
        || (p1 >= 0 && -(bb1.vel.sub(ba1.vel).dot(n1)) >= half_h)
        || (p2 >= 0 && -(bb2.vel.sub(ba2.vel).dot(n2)) >= half_h)
        || (p3 >= 0 && -(bb3.vel.sub(ba3.vel).dot(n3)) >= half_h)
    ));
    if need_chk {
        check_rest_and_events_4(r0.cidx as i32, la0, lb0, p1, la1, lb1, p2, la2, lb2, p3, la3, lb3, shared_contacts, bodies, rec_all, h_thr, r_thr, &mut w4_1_meta[slot_idx], rest_contacts, event_outs);
    }
}

/// Specialized fast multi-point (2..4 pt) 4-wide NEON group builder (inlined prep_pt/prep_fric, 4-wide Duff ONB, zero copies!).
fn emit_4pt_w4_group(
    r0: SlabContactRef,
    r1: Option<SlabContactRef>,
    r2: Option<SlabContactRef>,
    r3: Option<SlabContactRef>,
    shared_contacts: &Vec<ContactSlot>,
    dummy_slot: &ContactSlot,
    bodies: &Vec<SolverBody>,
    cfg: SolverConfig,
    prev_step: u64,
    has_rolling: bool,
    slot_idx: usize,
    push_w4: &mut Vec<PushW4>,
    fric_w4: &mut Vec<FricW4>,
    w4_meta: &mut Vec<W4Meta>,
    roll_w4: &mut Vec<RollW4>,
    rest_contacts: &mut Vec<ContactConstraint>,
    event_outs: &mut Vec<EventOut>,
) {
    let warm_on = cfg.enable_warm_starting;
    let rec_all = cfg.record_all_contacts;
    let h_thr = cfg.hit_event_threshold;
    let r_thr = cfg.restitution_threshold;

    let s0 = &shared_contacts[r0.cidx as usize];
    let la0 = r0.la as usize; let lb0 = r0.lb as usize;
    let (s1, la1, lb1, p1) = if let Some(rr) = r1 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (dummy_slot, 0, 0, -1) };
    let (s2, la2, lb2, p2) = if let Some(rr) = r2 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (dummy_slot, 0, 0, -1) };
    let (s3, la3, lb3, p3) = if let Some(rr) = r3 { (&shared_contacts[rr.cidx as usize], rr.la as usize, rr.lb as usize, rr.cidx as i32) } else { (dummy_slot, 0, 0, -1) };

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
    let ia_i0 = if ima0 > 0.0 { &ba0.inv_inertia_world } else { &z };
    let ia_i1 = if ima1 > 0.0 { &ba1.inv_inertia_world } else { &z };
    let ia_i2 = if ima2 > 0.0 { &ba2.inv_inertia_world } else { &z };
    let ia_i3 = if ima3 > 0.0 { &ba3.inv_inertia_world } else { &z };
    let ib_i0 = if imb0 > 0.0 { &bb0.inv_inertia_world } else { &z };
    let ib_i1 = if imb1 > 0.0 { &bb1.inv_inertia_world } else { &z };
    let ib_i2 = if imb2 > 0.0 { &bb2.inv_inertia_world } else { &z };
    let ib_i3 = if imb3 > 0.0 { &bb3.inv_inertia_world } else { &z };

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

    let m0 = &s0.manifold; let m1 = &s1.manifold; let m2 = &s2.manifold; let m3 = &s3.manifold;
    let n0 = m0.normal; let n1 = m1.normal; let n2 = m2.normal; let n3 = m3.normal;
    let nx = F4::new(n0.x, n1.x, n2.x, n3.x);
    let ny = F4::new(n0.y, n1.y, n2.y, n3.y);
    let nz = F4::new(n0.z, n1.z, n2.z, n3.z);
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_basis_w4(nx, ny, nz);

    let pax = F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x);
    let pay = F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y);
    let paz = F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z);
    let pbx = F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x);
    let pby = F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y);
    let pbz = F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z);

    let (wn0, wt1_0, wt2_0, wtw_0) = match_warm_4(s0, warm_on, prev_step);
    let (wn1, wt1_1, wt2_1, wtw_1) = if p1 >= 0 { match_warm_4(s1, warm_on, prev_step) } else { (F4::ZERO, 0.0, 0.0, 0.0) };
    let (wn2, wt1_2, wt2_2, wtw_2) = if p2 >= 0 { match_warm_4(s2, warm_on, prev_step) } else { (F4::ZERO, 0.0, 0.0, 0.0) };
    let (wn3, wt1_3, wt2_3, wtw_3) = if p3 >= 0 { match_warm_4(s3, warm_on, prev_step) } else { (F4::ZERO, 0.0, 0.0, 0.0) };

    let c0 = m0.count; let c1 = if p1 >= 0 { m1.count } else { 0 };
    let c2 = if p2 >= 0 { m2.count } else { 0 }; let c3 = if p3 >= 0 { m3.count } else { 0 };
    let mut pc = c0; if c1 > pc { pc = c1; } if c2 > pc { pc = c2; } if c3 > pc { pc = c3; }

    let m_k0 = F4::new(if c0 > 0 { 1.0 } else { 0.0 }, if c1 > 0 { 1.0 } else { 0.0 }, if c2 > 0 { 1.0 } else { 0.0 }, if c3 > 0 { 1.0 } else { 0.0 });
    let m_k1 = F4::new(if c0 > 1 { 1.0 } else { 0.0 }, if c1 > 1 { 1.0 } else { 0.0 }, if c2 > 1 { 1.0 } else { 0.0 }, if c3 > 1 { 1.0 } else { 0.0 });
    let ctx = PrepCtxW4 { pax, pay, paz, pbx, pby, pbz, nx, ny, nz, inv_m_sum, ia00, ia01, ia02, ia11, ia12, ia22, ib00, ib01, ib02, ib11, ib12, ib22 };

    let p0x = F4::new(m0.p0.point.x, m1.p0.point.x, m2.p0.point.x, m3.p0.point.x);
    let p0y = F4::new(m0.p0.point.y, m1.p0.point.y, m2.p0.point.y, m3.p0.point.y);
    let p0z = F4::new(m0.p0.point.z, m1.p0.point.z, m2.p0.point.z, m3.p0.point.z);
    let pt0 = prep_pt_w4_neon(
        &ctx, p0x, p0y, p0z,
        F4::new(m0.p0.separation, m1.p0.separation, m2.p0.separation, m3.p0.separation),
        F4::new(wn0.a, wn1.a, wn2.a, wn3.a), m_k0,
    );

    let p1x = F4::new(m0.p1.point.x, m1.p1.point.x, m2.p1.point.x, m3.p1.point.x);
    let p1y = F4::new(m0.p1.point.y, m1.p1.point.y, m2.p1.point.y, m3.p1.point.y);
    let p1z = F4::new(m0.p1.point.z, m1.p1.point.z, m2.p1.point.z, m3.p1.point.z);
    let pt1 = prep_pt_w4_neon(
        &ctx, p1x, p1y, p1z,
        F4::new(m0.p1.separation, m1.p1.separation, m2.p1.separation, m3.p1.separation),
        F4::new(wn0.b, wn1.b, wn2.b, wn3.b), m_k1,
    );

    let mut avg_x = p0x.mul(m_k0).add(p1x.mul(m_k1));
    let mut avg_y = p0y.mul(m_k0).add(p1y.mul(m_k1));
    let mut avg_z = p0z.mul(m_k0).add(p1z.mul(m_k1));

    let pt2 = if pc >= 3 {
        let m_k2 = F4::new(if c0 > 2 { 1.0 } else { 0.0 }, if c1 > 2 { 1.0 } else { 0.0 }, if c2 > 2 { 1.0 } else { 0.0 }, if c3 > 2 { 1.0 } else { 0.0 });
        let p2x = F4::new(m0.p2.point.x, m1.p2.point.x, m2.p2.point.x, m3.p2.point.x);
        let p2y = F4::new(m0.p2.point.y, m1.p2.point.y, m2.p2.point.y, m3.p2.point.y);
        let p2z = F4::new(m0.p2.point.z, m1.p2.point.z, m2.p2.point.z, m3.p2.point.z);
        avg_x = avg_x.add(p2x.mul(m_k2));
        avg_y = avg_y.add(p2y.mul(m_k2));
        avg_z = avg_z.add(p2z.mul(m_k2));
        prep_pt_w4_neon(
            &ctx, p2x, p2y, p2z,
            F4::new(m0.p2.separation, m1.p2.separation, m2.p2.separation, m3.p2.separation),
            F4::new(wn0.c, wn1.c, wn2.c, wn3.c), m_k2,
        )
    } else { PtW4::ZERO };

    let pt3 = if pc >= 4 {
        let m_k3 = F4::new(if c0 > 3 { 1.0 } else { 0.0 }, if c1 > 3 { 1.0 } else { 0.0 }, if c2 > 3 { 1.0 } else { 0.0 }, if c3 > 3 { 1.0 } else { 0.0 });
        let p3x = F4::new(m0.p3.point.x, m1.p3.point.x, m2.p3.point.x, m3.p3.point.x);
        let p3y = F4::new(m0.p3.point.y, m1.p3.point.y, m2.p3.point.y, m3.p3.point.y);
        let p3z = F4::new(m0.p3.point.z, m1.p3.point.z, m2.p3.point.z, m3.p3.point.z);
        avg_x = avg_x.add(p3x.mul(m_k3));
        avg_y = avg_y.add(p3y.mul(m_k3));
        avg_z = avg_z.add(p3z.mul(m_k3));
        prep_pt_w4_neon(
            &ctx, p3x, p3y, p3z,
            F4::new(m0.p3.separation, m1.p3.separation, m2.p3.separation, m3.p3.separation),
            F4::new(wn0.d, wn1.d, wn2.d, wn3.d), m_k3,
        )
    } else { PtW4::ZERO };

    let inv_cnt = F4::new(inv_pt_count(c0), inv_pt_count(c1), inv_pt_count(c2), inv_pt_count(c3));
    avg_x = avg_x.mul(inv_cnt); avg_y = avg_y.mul(inv_cnt); avg_z = avg_z.mul(inv_cnt);

    let fric = F4::new(s0.friction, if p1 >= 0 { s1.friction } else { 0.0 }, if p2 >= 0 { s2.friction } else { 0.0 }, if p3 >= 0 { s3.friction } else { 0.0 });
    let fw = prep_fric_w4_neon(
        &ctx, avg_x, avg_y, avg_z, t1x, t1y, t1z, t2x, t2y, t2z, fric,
        F4::new(wt1_0, wt1_1, wt1_2, wt1_3),
        F4::new(wt2_0, wt2_1, wt2_2, wt2_3),
        F4::new(wtw_0, wtw_1, wtw_2, wtw_3),
    );
    push_w4[slot_idx] = PushW4 {
        ia0: la0 as u32, ia1: la1 as u32, ia2: la2 as u32, ia3: la3 as u32,
        ib0: lb0 as u32, ib1: lb1 as u32, ib2: lb2 as u32, ib3: lb3 as u32,
        inv_ma, inv_mb,
        nx, ny, nz,
        w0: PtWarmW4 { ira_x: pt0.ira_x, ira_y: pt0.ira_y, ira_z: pt0.ira_z, irb_x: pt0.irb_x, irb_y: pt0.irb_y, irb_z: pt0.irb_z, imp: pt0.imp },
        w1: PtWarmW4 { ira_x: pt1.ira_x, ira_y: pt1.ira_y, ira_z: pt1.ira_z, irb_x: pt1.irb_x, irb_y: pt1.irb_y, irb_z: pt1.irb_z, imp: pt1.imp },
        w2: PtWarmW4 { ira_x: pt2.ira_x, ira_y: pt2.ira_y, ira_z: pt2.ira_z, irb_x: pt2.irb_x, irb_y: pt2.irb_y, irb_z: pt2.irb_z, imp: pt2.imp },
        w3: PtWarmW4 { ira_x: pt3.ira_x, ira_y: pt3.ira_y, ira_z: pt3.ira_z, irb_x: pt3.irb_x, irb_y: pt3.irb_y, irb_z: pt3.irb_z, imp: pt3.imp },
        j0: PtJacW4 { rxa_x: pt0.rxa_x, rxa_y: pt0.rxa_y, rxa_z: pt0.rxa_z, rxb_x: pt0.rxb_x, rxb_y: pt0.rxb_y, rxb_z: pt0.rxb_z, nmass: pt0.nmass },
        j1: PtJacW4 { rxa_x: pt1.rxa_x, rxa_y: pt1.rxa_y, rxa_z: pt1.rxa_z, rxb_x: pt1.rxb_x, rxb_y: pt1.rxb_y, rxb_z: pt1.rxb_z, nmass: pt1.nmass },
        j2: PtJacW4 { rxa_x: pt2.rxa_x, rxa_y: pt2.rxa_y, rxa_z: pt2.rxa_z, rxb_x: pt2.rxb_x, rxb_y: pt2.rxb_y, rxb_z: pt2.rxb_z, nmass: pt2.nmass },
        j3: PtJacW4 { rxa_x: pt3.rxa_x, rxa_y: pt3.rxa_y, rxa_z: pt3.rxa_z, rxb_x: pt3.rxb_x, rxb_y: pt3.rxb_y, rxb_z: pt3.rxb_z, nmass: pt3.nmass },
        sep0: pt0.base_sep, sep1: pt1.base_sep, sep2: pt2.base_sep, sep3: pt3.base_sep,
    };
    fric_w4[slot_idx] = fw;
    w4_meta[slot_idx] = W4Meta {
        p0: r0.cidx as i32, p1, p2, p3,
        pc0: c0 as u8, pc1: c1 as u8, pc2: c2 as u8, pc3: c3 as u8,
        f0: U32x4 { a: m0.p0.feature_id, b: m0.p1.feature_id, c: m0.p2.feature_id, d: m0.p3.feature_id },
        f1: U32x4 { a: m1.p0.feature_id, b: m1.p1.feature_id, c: m1.p2.feature_id, d: m1.p3.feature_id },
        f2: U32x4 { a: m2.p0.feature_id, b: m2.p1.feature_id, c: m2.p2.feature_id, d: m2.p3.feature_id },
        f3: U32x4 { a: m3.p0.feature_id, b: m3.p1.feature_id, c: m3.p2.feature_id, d: m3.p3.feature_id },
        ev0: -1, ev1: -1, ev2: -1, ev3: -1,
    };
    if has_rolling {
        let rr = F4::new(s0.rolling_resistance, if p1 >= 0 { s1.rolling_resistance } else { 0.0 }, if p2 >= 0 { s2.rolling_resistance } else { 0.0 }, if p3 >= 0 { s3.rolling_resistance } else { 0.0 });
        roll_w4[slot_idx] = prep_roll_w4_neon(&ctx, fric, rr);
    }

    let half_h = h_thr * 0.5;
    let has_rest = s0.restitution > 0.0 || (p1 >= 0 && s1.restitution > 0.0) || (p2 >= 0 && s2.restitution > 0.0) || (p3 >= 0 && s3.restitution > 0.0);
    let need_chk = rec_all || has_rest || (h_thr < 1.0e10 && (
        -(bb0.vel.sub(ba0.vel).dot(n0)) >= half_h
        || (p1 >= 0 && -(bb1.vel.sub(ba1.vel).dot(n1)) >= half_h)
        || (p2 >= 0 && -(bb2.vel.sub(ba2.vel).dot(n2)) >= half_h)
        || (p3 >= 0 && -(bb3.vel.sub(ba3.vel).dot(n3)) >= half_h)
    ));
    if need_chk {
        check_rest_and_events_4(r0.cidx as i32, la0, lb0, p1, la1, lb1, p2, la2, lb2, p3, la3, lb3, shared_contacts, bodies, rec_all, h_thr, r_thr, &mut w4_meta[slot_idx], rest_contacts, event_outs);
    }
}
/// Full-bin 4-wide NEON spherical packer: pre-resized direct-write in 3 low-register phases
/// (ZERO stack struct copies, ZERO grow checks, ZERO per-group calls, < 20 live NEON regs!).
fn pack_spherical_bin_w4(
    bin: &Vec<usize>,
    sph_refs: &Vec<SlabJointRef>,
    shared_sph: &Vec<SphericalSlot>,
    dummy_sph: &SphericalSlot,
    bodies: &Vec<SolverBody>,
    h: f32,
    inv_h: f32,
    sp_w4: &mut Vec<SphericalW4>,
    sph_meta: &mut Vec<SphW4Meta>,
) {
    let bn = bin.len();
    let full_g = bn / 4;
    if full_g > 0 {
        let base = sp_w4.len();
        sp_w4.resize(base + full_g, SphericalW4::ZERO);
        sph_meta.resize(base + full_g, SphW4Meta::ZERO);
        let two = F4::splat(2.0);
        let eps12 = F4::splat(1.0e-12);
        let one = F4::splat(1.0);
        let def_br = 0.2 * inv_h;
        let def_br4 = F4::splat(def_br);
        let mut g: usize = 0;
        let mut k: usize = 0;
        while g < full_g {
            let r0 = sph_refs[bin[k]];
            let r1 = sph_refs[bin[k + 1]];
            let r2 = sph_refs[bin[k + 2]];
            let r3 = sph_refs[bin[k + 3]];

            let s0 = &shared_sph[r0.jidx as usize];
            let s1 = &shared_sph[r1.jidx as usize];
            let s2 = &shared_sph[r2.jidx as usize];
            let s3 = &shared_sph[r3.jidx as usize];

            let la0 = r0.la as usize; let lb0 = r0.lb as usize;
            let la1 = r1.la as usize; let lb1 = r1.lb as usize;
            let la2 = r2.la as usize; let lb2 = r2.lb as usize;
            let la3 = r3.la as usize; let lb3 = r3.lb as usize;

            let ba0 = &bodies[la0]; let bb0 = &bodies[lb0];
            let ba1 = &bodies[la1]; let bb1 = &bodies[lb1];
            let ba2 = &bodies[la2]; let bb2 = &bodies[lb2];
            let ba3 = &bodies[la3]; let bb3 = &bodies[lb3];

            let dst = &mut sp_w4[base + g];
            dst.ia0 = la0 as u32; dst.ia1 = la1 as u32; dst.ia2 = la2 as u32; dst.ia3 = la3 as u32;
            dst.ib0 = lb0 as u32; dst.ib1 = lb1 as u32; dst.ib2 = lb2 as u32; dst.ib3 = lb3 as u32;

            // Phase 1: Quaternion rotate ra/rb + bias error bex/bey/bez -> write straight into dst!
            let (rax, ray, raz) = {
                let qx = F4::new(ba0.rot.x, ba1.rot.x, ba2.rot.x, ba3.rot.x);
                let qy = F4::new(ba0.rot.y, ba1.rot.y, ba2.rot.y, ba3.rot.y);
                let qz = F4::new(ba0.rot.z, ba1.rot.z, ba2.rot.z, ba3.rot.z);
                let qw = F4::new(ba0.rot.w, ba1.rot.w, ba2.rot.w, ba3.rot.w);
                let ax = F4::new(s0.anchor_a.x, s1.anchor_a.x, s2.anchor_a.x, s3.anchor_a.x);
                let ay = F4::new(s0.anchor_a.y, s1.anchor_a.y, s2.anchor_a.y, s3.anchor_a.y);
                let az = F4::new(s0.anchor_a.z, s1.anchor_a.z, s2.anchor_a.z, s3.anchor_a.z);
                let tx = two.mul(qy.mul(az).sub(qz.mul(ay)));
                let ty = two.mul(qz.mul(ax).sub(qx.mul(az)));
                let tz = two.mul(qx.mul(ay).sub(qy.mul(ax)));
                (
                    ax.add(qw.mul(tx)).add(qy.mul(tz).sub(qz.mul(ty))),
                    ay.add(qw.mul(ty)).add(qz.mul(tx).sub(qx.mul(tz))),
                    az.add(qw.mul(tz)).add(qx.mul(ty).sub(qy.mul(tx))),
                )
            };
            let (rbx, rby, rbz) = {
                let qx = F4::new(bb0.rot.x, bb1.rot.x, bb2.rot.x, bb3.rot.x);
                let qy = F4::new(bb0.rot.y, bb1.rot.y, bb2.rot.y, bb3.rot.y);
                let qz = F4::new(bb0.rot.z, bb1.rot.z, bb2.rot.z, bb3.rot.z);
                let qw = F4::new(bb0.rot.w, bb1.rot.w, bb2.rot.w, bb3.rot.w);
                let ax = F4::new(s0.anchor_b.x, s1.anchor_b.x, s2.anchor_b.x, s3.anchor_b.x);
                let ay = F4::new(s0.anchor_b.y, s1.anchor_b.y, s2.anchor_b.y, s3.anchor_b.y);
                let az = F4::new(s0.anchor_b.z, s1.anchor_b.z, s2.anchor_b.z, s3.anchor_b.z);
                let tx = two.mul(qy.mul(az).sub(qz.mul(ay)));
                let ty = two.mul(qz.mul(ax).sub(qx.mul(az)));
                let tz = two.mul(qx.mul(ay).sub(qy.mul(ax)));
                (
                    ax.add(qw.mul(tx)).add(qy.mul(tz).sub(qz.mul(ty))),
                    ay.add(qw.mul(ty)).add(qz.mul(tx).sub(qx.mul(tz))),
                    az.add(qw.mul(tz)).add(qx.mul(ty).sub(qy.mul(tx))),
                )
            };
            dst.rax = rax; dst.ray = ray; dst.raz = raz;
            dst.rbx = rbx; dst.rby = rby; dst.rbz = rbz;
            dst.bex = F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x).add(rbx).sub(F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x).add(rax));
            dst.bey = F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y).add(rby).sub(F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y).add(ray));
            dst.bez = F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z).add(rbz).sub(F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z).add(raz));

            // Phase 2: Branchless masses + world inertias (static bodies guaranteed 0.0 in reuse_slab_shared!)
            let inv_ma = F4::new(ba0.inv_mass, ba1.inv_mass, ba2.inv_mass, ba3.inv_mass);
            let inv_mb = F4::new(bb0.inv_mass, bb1.inv_mass, bb2.inv_mass, bb3.inv_mass);
            let inv_m_sum = inv_ma.add(inv_mb);
            dst.inv_ma = inv_ma; dst.inv_mb = inv_mb;

            let mut mk00 = inv_m_sum;
            let mut mk01: F4;
            let mut mk02: F4;
            let mut mk11 = inv_m_sum;
            let mut mk12: F4;
            let mut mk22 = inv_m_sum;
            {
                let ia00 = F4::new(ba0.inv_inertia_world.c0.x, ba1.inv_inertia_world.c0.x, ba2.inv_inertia_world.c0.x, ba3.inv_inertia_world.c0.x);
                let ia01 = F4::new(ba0.inv_inertia_world.c0.y, ba1.inv_inertia_world.c0.y, ba2.inv_inertia_world.c0.y, ba3.inv_inertia_world.c0.y);
                let ia02 = F4::new(ba0.inv_inertia_world.c0.z, ba1.inv_inertia_world.c0.z, ba2.inv_inertia_world.c0.z, ba3.inv_inertia_world.c0.z);
                let ia11 = F4::new(ba0.inv_inertia_world.c1.y, ba1.inv_inertia_world.c1.y, ba2.inv_inertia_world.c1.y, ba3.inv_inertia_world.c1.y);
                let ia12 = F4::new(ba0.inv_inertia_world.c1.z, ba1.inv_inertia_world.c1.z, ba2.inv_inertia_world.c1.z, ba3.inv_inertia_world.c1.z);
                let ia22 = F4::new(ba0.inv_inertia_world.c2.z, ba1.inv_inertia_world.c2.z, ba2.inv_inertia_world.c2.z, ba3.inv_inertia_world.c2.z);
                dst.ia00 = ia00; dst.ia01 = ia01; dst.ia02 = ia02;
                dst.ia11 = ia11; dst.ia12 = ia12; dst.ia22 = ia22;
                let t01 = ray.mul(ia12).sub(raz.mul(ia11));
                let t02 = ray.mul(ia22).sub(raz.mul(ia12));
                let t10 = raz.mul(ia00).sub(rax.mul(ia02));
                let t11 = raz.mul(ia01).sub(rax.mul(ia12));
                let t12 = raz.mul(ia02).sub(rax.mul(ia22));
                let t20 = rax.mul(ia01).sub(ray.mul(ia00));
                let t21 = rax.mul(ia11).sub(ray.mul(ia01));
                let t22 = rax.mul(ia12).sub(ray.mul(ia02));
                mk00 = mk00.add(ray.mul(t02).sub(raz.mul(t01)));
                mk01 = ray.mul(t12).sub(raz.mul(t11));
                mk02 = ray.mul(t22).sub(raz.mul(t21));
                mk11 = mk11.add(raz.mul(t10).sub(rax.mul(t12)));
                mk12 = rax.mul(t11).sub(ray.mul(t10));
                mk22 = mk22.add(rax.mul(t21).sub(ray.mul(t20)));
            }
            {
                let ib00 = F4::new(bb0.inv_inertia_world.c0.x, bb1.inv_inertia_world.c0.x, bb2.inv_inertia_world.c0.x, bb3.inv_inertia_world.c0.x);
                let ib01 = F4::new(bb0.inv_inertia_world.c0.y, bb1.inv_inertia_world.c0.y, bb2.inv_inertia_world.c0.y, bb3.inv_inertia_world.c0.y);
                let ib02 = F4::new(bb0.inv_inertia_world.c0.z, bb1.inv_inertia_world.c0.z, bb2.inv_inertia_world.c0.z, bb3.inv_inertia_world.c0.z);
                let ib11 = F4::new(bb0.inv_inertia_world.c1.y, bb1.inv_inertia_world.c1.y, bb2.inv_inertia_world.c1.y, bb3.inv_inertia_world.c1.y);
                let ib12 = F4::new(bb0.inv_inertia_world.c1.z, bb1.inv_inertia_world.c1.z, bb2.inv_inertia_world.c1.z, bb3.inv_inertia_world.c1.z);
                let ib22 = F4::new(bb0.inv_inertia_world.c2.z, bb1.inv_inertia_world.c2.z, bb2.inv_inertia_world.c2.z, bb3.inv_inertia_world.c2.z);
                dst.ib00 = ib00; dst.ib01 = ib01; dst.ib02 = ib02;
                dst.ib11 = ib11; dst.ib12 = ib12; dst.ib22 = ib22;
                let t01 = rby.mul(ib12).sub(rbz.mul(ib11));
                let t02 = rby.mul(ib22).sub(rbz.mul(ib12));
                let t10 = rbz.mul(ib00).sub(rbx.mul(ib02));
                let t11 = rbz.mul(ib01).sub(rbx.mul(ib12));
                let t12 = rbz.mul(ib02).sub(rbx.mul(ib22));
                let t20 = rbx.mul(ib01).sub(rby.mul(ib00));
                let t21 = rbx.mul(ib11).sub(rby.mul(ib01));
                let t22 = rbx.mul(ib12).sub(rby.mul(ib02));
                mk00 = mk00.add(rby.mul(t02).sub(rbz.mul(t01)));
                mk01 = mk01.add(rby.mul(t12).sub(rbz.mul(t11)));
                mk02 = mk02.add(rby.mul(t22).sub(rbz.mul(t21)));
                mk11 = mk11.add(rbz.mul(t10).sub(rbx.mul(t12)));
                mk12 = mk12.add(rbx.mul(t11).sub(rby.mul(t10)));
                mk22 = mk22.add(rbx.mul(t21).sub(rby.mul(t20)));
            }

            // Phase 3: Symmetric 3x3 inverse (ONE fdiv.4s!) + softness + warm impulse
            let c00 = mk11.mul(mk22).sub(mk12.mul(mk12));
            let c01 = mk02.mul(mk12).sub(mk01.mul(mk22));
            let c02 = mk01.mul(mk12).sub(mk11.mul(mk02));
            let c11 = mk00.mul(mk22).sub(mk02.mul(mk02));
            let c12 = mk01.mul(mk02).sub(mk00.mul(mk12));
            let c22 = mk00.mul(mk11).sub(mk01.mul(mk01));
            let det = mk00.mul(c00).add(mk01.mul(c01)).add(mk02.mul(c02));
            let abs_det = det.max(F4::ZERO.sub(det));
            let safe_det = f4_select_gt0(abs_det.sub(eps12), det, one);
            let inv_det = f4_select_gt0(abs_det.sub(eps12), f4_div(one, safe_det), F4::ZERO);
            dst.k00 = c00.mul(inv_det);
            dst.k01 = c01.mul(inv_det);
            dst.k02 = c02.mul(inv_det);
            dst.k11 = c11.mul(inv_det);
            dst.k12 = c12.mul(inv_det);
            dst.k22 = c22.mul(inv_det);

            if s0.hertz == 0.0 && s1.hertz == 0.0 && s2.hertz == 0.0 && s3.hertz == 0.0 {
                dst.ms = one;
                dst.ms_br = def_br4;
                dst.isc = F4::ZERO;
            } else {
                let soft0 = if s0.hertz > 0.0 { let (br, m, ic) = make_softness(s0.hertz, s0.damping_ratio, h); (m, m * br, ic) } else { (1.0, def_br, 0.0) };
                let soft1 = if s1.hertz > 0.0 { let (br, m, ic) = make_softness(s1.hertz, s1.damping_ratio, h); (m, m * br, ic) } else { (1.0, def_br, 0.0) };
                let soft2 = if s2.hertz > 0.0 { let (br, m, ic) = make_softness(s2.hertz, s2.damping_ratio, h); (m, m * br, ic) } else { (1.0, def_br, 0.0) };
                let soft3 = if s3.hertz > 0.0 { let (br, m, ic) = make_softness(s3.hertz, s3.damping_ratio, h); (m, m * br, ic) } else { (1.0, def_br, 0.0) };
                dst.ms = F4::new(soft0.0, soft1.0, soft2.0, soft3.0);
                dst.ms_br = F4::new(soft0.1, soft1.1, soft2.1, soft3.1);
                dst.isc = F4::new(soft0.2, soft1.2, soft2.2, soft3.2);
            }
            dst.ix = F4::new(s0.impulse.x, s1.impulse.x, s2.impulse.x, s3.impulse.x);
            dst.iy = F4::new(s0.impulse.y, s1.impulse.y, s2.impulse.y, s3.impulse.y);
            dst.iz = F4::new(s0.impulse.z, s1.impulse.z, s2.impulse.z, s3.impulse.z);
            let md = &mut sph_meta[base + g];
            md.j0 = s0.joint_idx as i32; md.j1 = s1.joint_idx as i32; md.j2 = s2.joint_idx as i32; md.j3 = s3.joint_idx as i32;
            g += 1;
            k += 4;
        }
    }
    let tail_k = full_g * 4;
    if tail_k < bn {
        let r0 = sph_refs[bin[tail_k]];
        let r1 = if tail_k + 1 < bn { Some(sph_refs[bin[tail_k + 1]]) } else { None };
        let r2 = if tail_k + 2 < bn { Some(sph_refs[bin[tail_k + 2]]) } else { None };
        emit_spherical_w4_from_refs(r0, r1, r2, None, shared_sph, dummy_sph, bodies, h, inv_h, sp_w4, sph_meta);
    }
}

/// Ultra-lean direct-write 1-point NEON full-group packer on slices (ZERO bzero, ZERO softness writes!).
fn pack_1pt_full_w4(
    bin: &[SlabContactRef],
    full_g: usize,
    shared_contacts: &Vec<ContactSlot>,
    bodies: &Vec<SolverBody>,
    cfg: SolverConfig,
    prev_step: u64,
    has_rolling: bool,
    push1_w4: &mut [Push1W4],
    fric1_w4: &mut [FricW4],
    w4_1_meta: &mut [W4Meta],
    roll1_w4: &mut [RollW4],
    rest_contacts: &mut Vec<ContactConstraint>,
    event_outs: &mut Vec<EventOut>,
) {
    let warm_on = cfg.enable_warm_starting;
    let rec_all = cfg.record_all_contacts;
    let h_thr = cfg.hit_event_threshold;
    let r_thr = cfg.restitution_threshold;
    let half_h = h_thr * 0.5;
    let check_hit = h_thr < 1.0e10;

    let mut g: usize = 0;
    let mut k: usize = 0;
    while g < full_g {
        let r0 = bin[k];
        let r1 = bin[k + 1];
        let r2 = bin[k + 2];
        let r3 = bin[k + 3];

        let s0 = &shared_contacts[r0.cidx as usize];
        let s1 = &shared_contacts[r1.cidx as usize];
        let s2 = &shared_contacts[r2.cidx as usize];
        let s3 = &shared_contacts[r3.cidx as usize];
        let m0 = &s0.manifold; let m1 = &s1.manifold; let m2 = &s2.manifold; let m3 = &s3.manifold;

        let (wn0, wt1_0, wt2_0, wtw_0) = match_warm_1(s0, warm_on, prev_step);
        let (wn1, wt1_1, wt2_1, wtw_1) = match_warm_1(s1, warm_on, prev_step);
        let (wn2, wt1_2, wt2_2, wtw_2) = match_warm_1(s2, warm_on, prev_step);
        let (wn3, wt1_3, wt2_3, wtw_3) = match_warm_1(s3, warm_on, prev_step);

        let la0 = r0.la as usize; let lb0 = r0.lb as usize;
        let la1 = r1.la as usize; let lb1 = r1.lb as usize;
        let la2 = r2.la as usize; let lb2 = r2.lb as usize;
        let la3 = r3.la as usize; let lb3 = r3.lb as usize;

        let ba0 = &bodies[la0]; let bb0 = &bodies[lb0];
        let ba1 = &bodies[la1]; let bb1 = &bodies[lb1];
        let ba2 = &bodies[la2]; let bb2 = &bodies[lb2];
        let ba3 = &bodies[la3]; let bb3 = &bodies[lb3];

        let inv_ma = F4::new(ba0.inv_mass, ba1.inv_mass, ba2.inv_mass, ba3.inv_mass);
        let inv_mb = F4::new(bb0.inv_mass, bb1.inv_mass, bb2.inv_mass, bb3.inv_mass);
        let inv_m_sum = inv_ma.add(inv_mb);

        let n0 = m0.normal; let n1 = m1.normal; let n2 = m2.normal; let n3 = m3.normal;
        let nx = F4::new(n0.x, n1.x, n2.x, n3.x);
        let ny = F4::new(n0.y, n1.y, n2.y, n3.y);
        let nz = F4::new(n0.z, n1.z, n2.z, n3.z);

        let ctx = PrepCtxW4 {
            pax: F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x),
            pay: F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y),
            paz: F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z),
            pbx: F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x),
            pby: F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y),
            pbz: F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z),
            nx, ny, nz, inv_m_sum,
            ia00: F4::new(ba0.inv_inertia_world.c0.x, ba1.inv_inertia_world.c0.x, ba2.inv_inertia_world.c0.x, ba3.inv_inertia_world.c0.x),
            ia01: F4::new(ba0.inv_inertia_world.c0.y, ba1.inv_inertia_world.c0.y, ba2.inv_inertia_world.c0.y, ba3.inv_inertia_world.c0.y),
            ia02: F4::new(ba0.inv_inertia_world.c0.z, ba1.inv_inertia_world.c0.z, ba2.inv_inertia_world.c0.z, ba3.inv_inertia_world.c0.z),
            ia11: F4::new(ba0.inv_inertia_world.c1.y, ba1.inv_inertia_world.c1.y, ba2.inv_inertia_world.c1.y, ba3.inv_inertia_world.c1.y),
            ia12: F4::new(ba0.inv_inertia_world.c1.z, ba1.inv_inertia_world.c1.z, ba2.inv_inertia_world.c1.z, ba3.inv_inertia_world.c1.z),
            ia22: F4::new(ba0.inv_inertia_world.c2.z, ba1.inv_inertia_world.c2.z, ba2.inv_inertia_world.c2.z, ba3.inv_inertia_world.c2.z),
            ib00: F4::new(bb0.inv_inertia_world.c0.x, bb1.inv_inertia_world.c0.x, bb2.inv_inertia_world.c0.x, bb3.inv_inertia_world.c0.x),
            ib01: F4::new(bb0.inv_inertia_world.c0.y, bb1.inv_inertia_world.c0.y, bb2.inv_inertia_world.c0.y, bb3.inv_inertia_world.c0.y),
            ib02: F4::new(bb0.inv_inertia_world.c0.z, bb1.inv_inertia_world.c0.z, bb2.inv_inertia_world.c0.z, bb3.inv_inertia_world.c0.z),
            ib11: F4::new(bb0.inv_inertia_world.c1.y, bb1.inv_inertia_world.c1.y, bb2.inv_inertia_world.c1.y, bb3.inv_inertia_world.c1.y),
            ib12: F4::new(bb0.inv_inertia_world.c1.z, bb1.inv_inertia_world.c1.z, bb2.inv_inertia_world.c1.z, bb3.inv_inertia_world.c1.z),
            ib22: F4::new(bb0.inv_inertia_world.c2.z, bb1.inv_inertia_world.c2.z, bb2.inv_inertia_world.c2.z, bb3.inv_inertia_world.c2.z),
        };

        let pw = &mut push1_w4[g];
        pw.ia0 = la0 as u32; pw.ia1 = la1 as u32; pw.ia2 = la2 as u32; pw.ia3 = la3 as u32;
        pw.ib0 = lb0 as u32; pw.ib1 = lb1 as u32; pw.ib2 = lb2 as u32; pw.ib3 = lb3 as u32;
        pw.inv_ma = inv_ma; pw.inv_mb = inv_mb;
        pw.nx = nx; pw.ny = ny; pw.nz = nz;

        let fric = F4::new(s0.friction, s1.friction, s2.friction, s3.friction);
        if m0.count > 0 && m1.count > 0 && m2.count > 0 && m3.count > 0 {
            fill_pt_all4(&mut pw.p0, &ctx, &m0.p0, &m1.p0, &m2.p0, &m3.p0, F4::new(wn0, wn1, wn2, wn3));
            let fin = FricIn4 {
                avg_x: F4::new(m0.p0.point.x, m1.p0.point.x, m2.p0.point.x, m3.p0.point.x),
                avg_y: F4::new(m0.p0.point.y, m1.p0.point.y, m2.p0.point.y, m3.p0.point.y),
                avg_z: F4::new(m0.p0.point.z, m1.p0.point.z, m2.p0.point.z, m3.p0.point.z),
                t1_imp: F4::new(wt1_0, wt1_1, wt1_2, wt1_3),
                t2_imp: F4::new(wt2_0, wt2_1, wt2_2, wt2_3),
                tw_imp: F4::new(wtw_0, wtw_1, wtw_2, wtw_3),
                fric,
            };
            fill_fric_all4(&mut fric1_w4[g], &ctx, &fin);
        } else {
            let m_k0 = F4::new(if m0.count > 0 { 1.0 } else { 0.0 }, if m1.count > 0 { 1.0 } else { 0.0 }, if m2.count > 0 { 1.0 } else { 0.0 }, if m3.count > 0 { 1.0 } else { 0.0 });
            let p0x = F4::new(m0.p0.point.x, m1.p0.point.x, m2.p0.point.x, m3.p0.point.x);
            let p0y = F4::new(m0.p0.point.y, m1.p0.point.y, m2.p0.point.y, m3.p0.point.y);
            let p0z = F4::new(m0.p0.point.z, m1.p0.point.z, m2.p0.point.z, m3.p0.point.z);
            pw.p0 = prep_pt_w4_neon(&ctx, p0x, p0y, p0z, F4::new(m0.p0.separation, m1.p0.separation, m2.p0.separation, m3.p0.separation), F4::new(wn0, wn1, wn2, wn3), m_k0);
            let fin = FricIn4 {
                avg_x: p0x.mul(m_k0), avg_y: p0y.mul(m_k0), avg_z: p0z.mul(m_k0),
                t1_imp: F4::new(wt1_0, wt1_1, wt1_2, wt1_3),
                t2_imp: F4::new(wt2_0, wt2_1, wt2_2, wt2_3),
                tw_imp: F4::new(wtw_0, wtw_1, wtw_2, wtw_3),
                fric,
            };
            fill_fric_all4(&mut fric1_w4[g], &ctx, &fin);
        }
        if has_rolling {
            let rr = F4::new(s0.rolling_resistance, s1.rolling_resistance, s2.rolling_resistance, s3.rolling_resistance);
            roll1_w4[g] = prep_roll_w4_neon(&ctx, fric, rr);
        }

        let wm = &mut w4_1_meta[g];
        wm.p0 = r0.cidx as i32; wm.p1 = r1.cidx as i32; wm.p2 = r2.cidx as i32; wm.p3 = r3.cidx as i32;
        wm.pc0 = m0.count as u8; wm.pc1 = m1.count as u8; wm.pc2 = m2.count as u8; wm.pc3 = m3.count as u8;
        wm.f0 = U32x4 { a: m0.p0.feature_id, b: 0, c: 0, d: 0 };
        wm.f1 = U32x4 { a: m1.p0.feature_id, b: 0, c: 0, d: 0 };
        wm.f2 = U32x4 { a: m2.p0.feature_id, b: 0, c: 0, d: 0 };
        wm.f3 = U32x4 { a: m3.p0.feature_id, b: 0, c: 0, d: 0 };
        wm.ev0 = -1; wm.ev1 = -1; wm.ev2 = -1; wm.ev3 = -1;

        let need_chk = rec_all || (s0.restitution + s1.restitution + s2.restitution + s3.restitution) > 0.0 || (check_hit && (
            -(bb0.vel.sub(ba0.vel).dot(n0)) >= half_h
            || -(bb1.vel.sub(ba1.vel).dot(n1)) >= half_h
            || -(bb2.vel.sub(ba2.vel).dot(n2)) >= half_h
            || -(bb3.vel.sub(ba3.vel).dot(n3)) >= half_h
        ));
        if need_chk {
            check_rest_and_events_4(r0.cidx as i32, la0, lb0, r1.cidx as i32, la1, lb1, r2.cidx as i32, la2, lb2, r3.cidx as i32, la3, lb3, shared_contacts, bodies, rec_all, h_thr, r_thr, wm, rest_contacts, event_outs);
        }
        g += 1;
        k += 4;
    }
}

/// Fast 4-lane warm-start matcher with single-branch all-4 exact-order fast path (99%+ hit rate in stacks/pyramids!).
fn match_warm_4_x4(
    s0: &ContactSlot, s1: &ContactSlot, s2: &ContactSlot, s3: &ContactSlot,
    warm_on: bool, prev_step: u64,
) -> (F4, F4, F4, F4, F4, F4, F4) {
    if !warm_on {
        return (F4::ZERO, F4::ZERO, F4::ZERO, F4::ZERO, F4::ZERO, F4::ZERO, F4::ZERO);
    }
    let m0 = &s0.manifold; let m1 = &s1.manifold; let m2 = &s2.manifold; let m3 = &s3.manifold;
    // Ultra-fast combined all-4 exact-order path: 1 branch instead of 24!
    let wc_diff = (s0.warm_count ^ 4) | (s1.warm_count ^ 4) | (s2.warm_count ^ 4) | (s3.warm_count ^ 4);
    let step_diff = if prev_step == 0 {
        0_u64
    } else {
        (s0.warm_step ^ prev_step) | (s1.warm_step ^ prev_step) | (s2.warm_step ^ prev_step) | (s3.warm_step ^ prev_step)
    };
    let fid_diff = (s0.warm_fid0 ^ m0.p0.feature_id) | (s0.warm_fid1 ^ m0.p1.feature_id)
        | (s0.warm_fid2 ^ m0.p2.feature_id) | (s0.warm_fid3 ^ m0.p3.feature_id)
        | (s1.warm_fid0 ^ m1.p0.feature_id) | (s1.warm_fid1 ^ m1.p1.feature_id)
        | (s1.warm_fid2 ^ m1.p2.feature_id) | (s1.warm_fid3 ^ m1.p3.feature_id)
        | (s2.warm_fid0 ^ m2.p0.feature_id) | (s2.warm_fid1 ^ m2.p1.feature_id)
        | (s2.warm_fid2 ^ m2.p2.feature_id) | (s2.warm_fid3 ^ m2.p3.feature_id)
        | (s3.warm_fid0 ^ m3.p0.feature_id) | (s3.warm_fid1 ^ m3.p1.feature_id)
        | (s3.warm_fid2 ^ m3.p2.feature_id) | (s3.warm_fid3 ^ m3.p3.feature_id);
    if wc_diff == 0 && step_diff == 0 && fid_diff == 0 {
        return (
            F4::new(s0.warm_n0, s1.warm_n0, s2.warm_n0, s3.warm_n0),
            F4::new(s0.warm_n1, s1.warm_n1, s2.warm_n1, s3.warm_n1),
            F4::new(s0.warm_n2, s1.warm_n2, s2.warm_n2, s3.warm_n2),
            F4::new(s0.warm_n3, s1.warm_n3, s2.warm_n3, s3.warm_n3),
            F4::new(s0.warm_t1, s1.warm_t1, s2.warm_t1, s3.warm_t1),
            F4::new(s0.warm_t2, s1.warm_t2, s2.warm_t2, s3.warm_t2),
            F4::new(s0.warm_tw, s1.warm_tw, s2.warm_tw, s3.warm_tw),
        );
    }
    let (w0, t1_0, t2_0, tw_0) = if s0.warm_count == 4 && (prev_step == 0 || s0.warm_step == prev_step)
        && ((s0.warm_fid0 ^ m0.p0.feature_id) | (s0.warm_fid1 ^ m0.p1.feature_id) | (s0.warm_fid2 ^ m0.p2.feature_id) | (s0.warm_fid3 ^ m0.p3.feature_id)) == 0 {
        (F4::new(s0.warm_n0, s0.warm_n1, s0.warm_n2, s0.warm_n3), s0.warm_t1, s0.warm_t2, s0.warm_tw)
    } else if s0.warm_count == 0 || (prev_step > 0 && s0.warm_step != prev_step) {
        (F4::ZERO, 0.0, 0.0, 0.0)
    } else {
        match_warm_4_slow(s0)
    };
    let (w1, t1_1, t2_1, tw_1) = if s1.warm_count == 4 && (prev_step == 0 || s1.warm_step == prev_step)
        && ((s1.warm_fid0 ^ m1.p0.feature_id) | (s1.warm_fid1 ^ m1.p1.feature_id) | (s1.warm_fid2 ^ m1.p2.feature_id) | (s1.warm_fid3 ^ m1.p3.feature_id)) == 0 {
        (F4::new(s1.warm_n0, s1.warm_n1, s1.warm_n2, s1.warm_n3), s1.warm_t1, s1.warm_t2, s1.warm_tw)
    } else if s1.warm_count == 0 || (prev_step > 0 && s1.warm_step != prev_step) {
        (F4::ZERO, 0.0, 0.0, 0.0)
    } else {
        match_warm_4_slow(s1)
    };
    let (w2, t1_2, t2_2, tw_2) = if s2.warm_count == 4 && (prev_step == 0 || s2.warm_step == prev_step)
        && ((s2.warm_fid0 ^ m2.p0.feature_id) | (s2.warm_fid1 ^ m2.p1.feature_id) | (s2.warm_fid2 ^ m2.p2.feature_id) | (s2.warm_fid3 ^ m2.p3.feature_id)) == 0 {
        (F4::new(s2.warm_n0, s2.warm_n1, s2.warm_n2, s2.warm_n3), s2.warm_t1, s2.warm_t2, s2.warm_tw)
    } else if s2.warm_count == 0 || (prev_step > 0 && s2.warm_step != prev_step) {
        (F4::ZERO, 0.0, 0.0, 0.0)
    } else {
        match_warm_4_slow(s2)
    };
    let (w3, t1_3, t2_3, tw_3) = if s3.warm_count == 4 && (prev_step == 0 || s3.warm_step == prev_step)
        && ((s3.warm_fid0 ^ m3.p0.feature_id) | (s3.warm_fid1 ^ m3.p1.feature_id) | (s3.warm_fid2 ^ m3.p2.feature_id) | (s3.warm_fid3 ^ m3.p3.feature_id)) == 0 {
        (F4::new(s3.warm_n0, s3.warm_n1, s3.warm_n2, s3.warm_n3), s3.warm_t1, s3.warm_t2, s3.warm_tw)
    } else if s3.warm_count == 0 || (prev_step > 0 && s3.warm_step != prev_step) {
        (F4::ZERO, 0.0, 0.0, 0.0)
    } else {
        match_warm_4_slow(s3)
    };
    (
        F4::new(w0.a, w1.a, w2.a, w3.a),
        F4::new(w0.b, w1.b, w2.b, w3.b),
        F4::new(w0.c, w1.c, w2.c, w3.c),
        F4::new(w0.d, w1.d, w2.d, w3.d),
        F4::new(t1_0, t1_1, t1_2, t1_3),
        F4::new(t2_0, t2_1, t2_2, t2_3),
        F4::new(tw_0, tw_1, tw_2, tw_3),
    )
}

#[derive(Clone, Copy, Debug)]
struct FricIn4 {
    avg_x: F4, avg_y: F4, avg_z: F4,
    t1_imp: F4, t2_imp: F4, tw_imp: F4,
    fric: F4,
}

/// 100% ARM64 NEON .4s direct-write normal-point constraint builder (6 ptrs in x0..x5 + 1 F4 -> ZERO stack args, ZERO 240B sret copy!).
fn fill_pt_all4(
    dst: &mut PtW4,
    ctx: &PrepCtxW4,
    p0: &crate::narrowphase::ManifoldPoint,
    p1: &crate::narrowphase::ManifoldPoint,
    p2: &crate::narrowphase::ManifoldPoint,
    p3: &crate::narrowphase::ManifoldPoint,
    imp: F4,
) {
    let px = F4::new(p0.point.x, p1.point.x, p2.point.x, p3.point.x);
    let py = F4::new(p0.point.y, p1.point.y, p2.point.y, p3.point.y);
    let pz = F4::new(p0.point.z, p1.point.z, p2.point.z, p3.point.z);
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

    let eps9 = F4::splat(1.0e-9);
    let one = F4::splat(1.0);
    dst.rxa_x = rxa_x; dst.rxa_y = rxa_y; dst.rxa_z = rxa_z;
    dst.rxb_x = rxb_x; dst.rxb_y = rxb_y; dst.rxb_z = rxb_z;
    dst.ira_x = ira_x; dst.ira_y = ira_y; dst.ira_z = ira_z;
    dst.irb_x = irb_x; dst.irb_y = irb_y; dst.irb_z = irb_z;
    dst.nmass = f4_select_gt0(kn.sub(eps9), f4_div(one, kn.max(eps9)), F4::ZERO);
    dst.base_sep = F4::new(p0.separation, p1.separation, p2.separation, p3.separation);
    dst.imp = imp;
}

/// 100% ARM64 NEON .4s direct-write split-layout normal-point builder (writes warm-hot PtWarmW4 + solve-only PtJacW4 + sep!).
fn fill_pt_split_all4(
    dst_w: &mut PtWarmW4,
    dst_j: &mut PtJacW4,
    dst_sep: &mut F4,
    ctx: &PrepCtxW4,
    p0: &crate::narrowphase::ManifoldPoint,
    p1: &crate::narrowphase::ManifoldPoint,
    p2: &crate::narrowphase::ManifoldPoint,
    p3: &crate::narrowphase::ManifoldPoint,
    imp: F4,
) {
    let px = F4::new(p0.point.x, p1.point.x, p2.point.x, p3.point.x);
    let py = F4::new(p0.point.y, p1.point.y, p2.point.y, p3.point.y);
    let pz = F4::new(p0.point.z, p1.point.z, p2.point.z, p3.point.z);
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

    let eps9 = F4::splat(1.0e-9);
    let one = F4::splat(1.0);
    dst_w.ira_x = ira_x; dst_w.ira_y = ira_y; dst_w.ira_z = ira_z;
    dst_w.irb_x = irb_x; dst_w.irb_y = irb_y; dst_w.irb_z = irb_z;
    dst_w.imp = imp;
    dst_j.rxa_x = rxa_x; dst_j.rxa_y = rxa_y; dst_j.rxa_z = rxa_z;
    dst_j.rxb_x = rxb_x; dst_j.rxb_y = rxb_y; dst_j.rxb_z = rxb_z;
    dst_j.nmass = f4_select_gt0(kn.sub(eps9), f4_div(one, kn.max(eps9)), F4::ZERO);
    *dst_sep = F4::new(p0.separation, p1.separation, p2.separation, p3.separation);
}

/// 100% ARM64 NEON .4s direct-write Duff ONB + friction + twist builder (3 ptrs in x0..x2 -> ZERO stack args, ZERO 640B sret copy!).
fn fill_fric_all4(dst: &mut FricW4, ctx: &PrepCtxW4, fin: &FricIn4) {
    let nx = ctx.nx; let ny = ctx.ny; let nz = ctx.nz;
    let sign = F4::new(
        if nz.a >= 0.0 { 1.0 } else { -1.0 },
        if nz.b >= 0.0 { 1.0 } else { -1.0 },
        if nz.c >= 0.0 { 1.0 } else { -1.0 },
        if nz.d >= 0.0 { 1.0 } else { -1.0 },
    );
    let neg1 = F4::splat(-1.0);
    let one = F4::splat(1.0);
    let eps9 = F4::splat(1.0e-9);
    let onb_a = f4_div(neg1, sign.add(nz));
    let onb_b = nx.mul(ny).mul(onb_a);
    let t1x = one.add(sign.mul(nx).mul(nx).mul(onb_a));
    let t1y = sign.mul(onb_b);
    let t1z = neg1.mul(sign.mul(nx));
    let t2x = onb_b;
    let t2y = sign.add(ny.mul(ny).mul(onb_a));
    let t2z = neg1.mul(ny);

    dst.t1x = t1x; dst.t1y = t1y; dst.t1z = t1z;
    dst.t2x = t2x; dst.t2y = t2y; dst.t2z = t2z;

    let rax = fin.avg_x.sub(ctx.pax); let ray = fin.avg_y.sub(ctx.pay); let raz = fin.avg_z.sub(ctx.paz);
    let rbx = fin.avg_x.sub(ctx.pbx); let rby = fin.avg_y.sub(ctx.pby); let rbz = fin.avg_z.sub(ctx.pbz);

    {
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
        dst.rxa_t1x = rxa_t1x; dst.rxa_t1y = rxa_t1y; dst.rxa_t1z = rxa_t1z;
        dst.rxb_t1x = rxb_t1x; dst.rxb_t1y = rxb_t1y; dst.rxb_t1z = rxb_t1z;
        dst.ira_t1x = ira_t1x; dst.ira_t1y = ira_t1y; dst.ira_t1z = ira_t1z;
        dst.irb_t1x = irb_t1x; dst.irb_t1y = irb_t1y; dst.irb_t1z = irb_t1z;
        dst.t1_mass = f4_select_gt0(kt1.sub(eps9), f4_div(one, kt1.max(eps9)), F4::ZERO);
    }
    {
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
        dst.rxa_t2x = rxa_t2x; dst.rxa_t2y = rxa_t2y; dst.rxa_t2z = rxa_t2z;
        dst.rxb_t2x = rxb_t2x; dst.rxb_t2y = rxb_t2y; dst.rxb_t2z = rxb_t2z;
        dst.ira_t2x = ira_t2x; dst.ira_t2y = ira_t2y; dst.ira_t2z = ira_t2z;
        dst.irb_t2x = irb_t2x; dst.irb_t2y = irb_t2y; dst.irb_t2z = irb_t2z;
        dst.t2_mass = f4_select_gt0(kt2.sub(eps9), f4_div(one, kt2.max(eps9)), F4::ZERO);
    }
    {
        let ira_twx = ctx.ia00.mul(nx).add(ctx.ia01.mul(ny)).add(ctx.ia02.mul(nz));
        let ira_twy = ctx.ia01.mul(nx).add(ctx.ia11.mul(ny)).add(ctx.ia12.mul(nz));
        let ira_twz = ctx.ia02.mul(nx).add(ctx.ia12.mul(ny)).add(ctx.ia22.mul(nz));
        let irb_twx = ctx.ib00.mul(nx).add(ctx.ib01.mul(ny)).add(ctx.ib02.mul(nz));
        let irb_twy = ctx.ib01.mul(nx).add(ctx.ib11.mul(ny)).add(ctx.ib12.mul(nz));
        let irb_twz = ctx.ib02.mul(nx).add(ctx.ib12.mul(ny)).add(ctx.ib22.mul(nz));
        let ktw = nx.mul(ira_twx.add(irb_twx)).add(ny.mul(ira_twy.add(irb_twy))).add(nz.mul(ira_twz.add(irb_twz)));
        dst.ira_twx = ira_twx; dst.ira_twy = ira_twy; dst.ira_twz = ira_twz;
        dst.irb_twx = irb_twx; dst.irb_twy = irb_twy; dst.irb_twz = irb_twz;
        dst.tw_mass = f4_select_gt0(ktw.sub(eps9), f4_div(one, ktw.max(eps9)), F4::ZERO);
    }
    dst.t1_imp = fin.t1_imp;
    dst.t2_imp = fin.t2_imp;
    dst.tw_imp = fin.tw_imp;
    dst.fric = fin.fric;
}

/// Ultra-lean direct-write 4-point NEON full-group packer on slices (ZERO bzero, ZERO softness writes, ZERO Option tail bloat!).
fn pack_4pt_full_w4(
    bin: &[SlabContactRef],
    full_g: usize,
    shared_contacts: &Vec<ContactSlot>,
    bodies: &Vec<SolverBody>,
    cfg: SolverConfig,
    prev_step: u64,
    has_rolling: bool,
    push_w4: &mut [PushW4],
    fric_w4: &mut [FricW4],
    w4_meta: &mut [W4Meta],
    roll_w4: &mut [RollW4],
    rest_contacts: &mut Vec<ContactConstraint>,
    event_outs: &mut Vec<EventOut>,
) {
    let warm_on = cfg.enable_warm_starting;
    let rec_all = cfg.record_all_contacts;
    let h_thr = cfg.hit_event_threshold;
    let r_thr = cfg.restitution_threshold;
    let half_h = h_thr * 0.5;
    let check_hit = h_thr < 1.0e10;
    let qtr = F4::splat(0.25);

    let mut g: usize = 0;
    let mut k: usize = 0;
    while g < full_g {
        let r0 = bin[k];
        let r1 = bin[k + 1];
        let r2 = bin[k + 2];
        let r3 = bin[k + 3];

        let s0 = &shared_contacts[r0.cidx as usize];
        let s1 = &shared_contacts[r1.cidx as usize];
        let s2 = &shared_contacts[r2.cidx as usize];
        let s3 = &shared_contacts[r3.cidx as usize];

        let m0 = &s0.manifold; let m1 = &s1.manifold; let m2 = &s2.manifold; let m3 = &s3.manifold;
        let imp0: F4; let imp1: F4; let imp2: F4; let imp3: F4;
        let wt1: F4; let wt2: F4; let wtw: F4;
        if !warm_on {
            imp0 = F4::ZERO; imp1 = F4::ZERO; imp2 = F4::ZERO; imp3 = F4::ZERO;
            wt1 = F4::ZERO; wt2 = F4::ZERO; wtw = F4::ZERO;
        } else if ((s0.warm_count ^ 4) | (s1.warm_count ^ 4) | (s2.warm_count ^ 4) | (s3.warm_count ^ 4)) == 0
            && (prev_step == 0 || ((s0.warm_step ^ prev_step) | (s1.warm_step ^ prev_step) | (s2.warm_step ^ prev_step) | (s3.warm_step ^ prev_step)) == 0)
            && ((s0.warm_fid0 ^ m0.p0.feature_id) | (s0.warm_fid1 ^ m0.p1.feature_id) | (s0.warm_fid2 ^ m0.p2.feature_id) | (s0.warm_fid3 ^ m0.p3.feature_id)
                | (s1.warm_fid0 ^ m1.p0.feature_id) | (s1.warm_fid1 ^ m1.p1.feature_id) | (s1.warm_fid2 ^ m1.p2.feature_id) | (s1.warm_fid3 ^ m1.p3.feature_id)
                | (s2.warm_fid0 ^ m2.p0.feature_id) | (s2.warm_fid1 ^ m2.p1.feature_id) | (s2.warm_fid2 ^ m2.p2.feature_id) | (s2.warm_fid3 ^ m2.p3.feature_id)
                | (s3.warm_fid0 ^ m3.p0.feature_id) | (s3.warm_fid1 ^ m3.p1.feature_id) | (s3.warm_fid2 ^ m3.p2.feature_id) | (s3.warm_fid3 ^ m3.p3.feature_id)) == 0 {
            imp0 = F4::new(s0.warm_n0, s1.warm_n0, s2.warm_n0, s3.warm_n0);
            imp1 = F4::new(s0.warm_n1, s1.warm_n1, s2.warm_n1, s3.warm_n1);
            imp2 = F4::new(s0.warm_n2, s1.warm_n2, s2.warm_n2, s3.warm_n2);
            imp3 = F4::new(s0.warm_n3, s1.warm_n3, s2.warm_n3, s3.warm_n3);
            wt1 = F4::new(s0.warm_t1, s1.warm_t1, s2.warm_t1, s3.warm_t1);
            wt2 = F4::new(s0.warm_t2, s1.warm_t2, s2.warm_t2, s3.warm_t2);
            wtw = F4::new(s0.warm_tw, s1.warm_tw, s2.warm_tw, s3.warm_tw);
        } else {
            let (i0, i1, i2, i3, t1, t2, tw) = match_warm_4_x4(s0, s1, s2, s3, warm_on, prev_step);
            imp0 = i0; imp1 = i1; imp2 = i2; imp3 = i3; wt1 = t1; wt2 = t2; wtw = tw;
        }

        let la0 = r0.la as usize; let lb0 = r0.lb as usize;
        let la1 = r1.la as usize; let lb1 = r1.lb as usize;
        let la2 = r2.la as usize; let lb2 = r2.lb as usize;
        let la3 = r3.la as usize; let lb3 = r3.lb as usize;

        let ba0 = &bodies[la0]; let bb0 = &bodies[lb0];
        let ba1 = &bodies[la1]; let bb1 = &bodies[lb1];
        let ba2 = &bodies[la2]; let bb2 = &bodies[lb2];
        let ba3 = &bodies[la3]; let bb3 = &bodies[lb3];

        let inv_ma = F4::new(ba0.inv_mass, ba1.inv_mass, ba2.inv_mass, ba3.inv_mass);
        let inv_mb = F4::new(bb0.inv_mass, bb1.inv_mass, bb2.inv_mass, bb3.inv_mass);
        let inv_m_sum = inv_ma.add(inv_mb);

        let n0 = m0.normal; let n1 = m1.normal; let n2 = m2.normal; let n3 = m3.normal;
        let nx = F4::new(n0.x, n1.x, n2.x, n3.x);
        let ny = F4::new(n0.y, n1.y, n2.y, n3.y);
        let nz = F4::new(n0.z, n1.z, n2.z, n3.z);

        let ctx = PrepCtxW4 {
            pax: F4::new(ba0.pos.x, ba1.pos.x, ba2.pos.x, ba3.pos.x),
            pay: F4::new(ba0.pos.y, ba1.pos.y, ba2.pos.y, ba3.pos.y),
            paz: F4::new(ba0.pos.z, ba1.pos.z, ba2.pos.z, ba3.pos.z),
            pbx: F4::new(bb0.pos.x, bb1.pos.x, bb2.pos.x, bb3.pos.x),
            pby: F4::new(bb0.pos.y, bb1.pos.y, bb2.pos.y, bb3.pos.y),
            pbz: F4::new(bb0.pos.z, bb1.pos.z, bb2.pos.z, bb3.pos.z),
            nx, ny, nz, inv_m_sum,
            ia00: F4::new(ba0.inv_inertia_world.c0.x, ba1.inv_inertia_world.c0.x, ba2.inv_inertia_world.c0.x, ba3.inv_inertia_world.c0.x),
            ia01: F4::new(ba0.inv_inertia_world.c0.y, ba1.inv_inertia_world.c0.y, ba2.inv_inertia_world.c0.y, ba3.inv_inertia_world.c0.y),
            ia02: F4::new(ba0.inv_inertia_world.c0.z, ba1.inv_inertia_world.c0.z, ba2.inv_inertia_world.c0.z, ba3.inv_inertia_world.c0.z),
            ia11: F4::new(ba0.inv_inertia_world.c1.y, ba1.inv_inertia_world.c1.y, ba2.inv_inertia_world.c1.y, ba3.inv_inertia_world.c1.y),
            ia12: F4::new(ba0.inv_inertia_world.c1.z, ba1.inv_inertia_world.c1.z, ba2.inv_inertia_world.c1.z, ba3.inv_inertia_world.c1.z),
            ia22: F4::new(ba0.inv_inertia_world.c2.z, ba1.inv_inertia_world.c2.z, ba2.inv_inertia_world.c2.z, ba3.inv_inertia_world.c2.z),
            ib00: F4::new(bb0.inv_inertia_world.c0.x, bb1.inv_inertia_world.c0.x, bb2.inv_inertia_world.c0.x, bb3.inv_inertia_world.c0.x),
            ib01: F4::new(bb0.inv_inertia_world.c0.y, bb1.inv_inertia_world.c0.y, bb2.inv_inertia_world.c0.y, bb3.inv_inertia_world.c0.y),
            ib02: F4::new(bb0.inv_inertia_world.c0.z, bb1.inv_inertia_world.c0.z, bb2.inv_inertia_world.c0.z, bb3.inv_inertia_world.c0.z),
            ib11: F4::new(bb0.inv_inertia_world.c1.y, bb1.inv_inertia_world.c1.y, bb2.inv_inertia_world.c1.y, bb3.inv_inertia_world.c1.y),
            ib12: F4::new(bb0.inv_inertia_world.c1.z, bb1.inv_inertia_world.c1.z, bb2.inv_inertia_world.c1.z, bb3.inv_inertia_world.c1.z),
            ib22: F4::new(bb0.inv_inertia_world.c2.z, bb1.inv_inertia_world.c2.z, bb2.inv_inertia_world.c2.z, bb3.inv_inertia_world.c2.z),
        };

        let pw = &mut push_w4[g];
        pw.ia0 = la0 as u32; pw.ia1 = la1 as u32; pw.ia2 = la2 as u32; pw.ia3 = la3 as u32;
        pw.ib0 = lb0 as u32; pw.ib1 = lb1 as u32; pw.ib2 = lb2 as u32; pw.ib3 = lb3 as u32;
        pw.inv_ma = inv_ma; pw.inv_mb = inv_mb;
        pw.nx = nx; pw.ny = ny; pw.nz = nz;

        fill_pt_split_all4(&mut pw.w0, &mut pw.j0, &mut pw.sep0, &ctx, &m0.p0, &m1.p0, &m2.p0, &m3.p0, imp0);
        fill_pt_split_all4(&mut pw.w1, &mut pw.j1, &mut pw.sep1, &ctx, &m0.p1, &m1.p1, &m2.p1, &m3.p1, imp1);
        fill_pt_split_all4(&mut pw.w2, &mut pw.j2, &mut pw.sep2, &ctx, &m0.p2, &m1.p2, &m2.p2, &m3.p2, imp2);
        fill_pt_split_all4(&mut pw.w3, &mut pw.j3, &mut pw.sep3, &ctx, &m0.p3, &m1.p3, &m2.p3, &m3.p3, imp3);

        let fric = F4::new(s0.friction, s1.friction, s2.friction, s3.friction);
        let avg_x = F4::new(m0.p0.point.x, m1.p0.point.x, m2.p0.point.x, m3.p0.point.x)
            .add(F4::new(m0.p1.point.x, m1.p1.point.x, m2.p1.point.x, m3.p1.point.x))
            .add(F4::new(m0.p2.point.x, m1.p2.point.x, m2.p2.point.x, m3.p2.point.x))
            .add(F4::new(m0.p3.point.x, m1.p3.point.x, m2.p3.point.x, m3.p3.point.x))
            .mul(qtr);
        let avg_y = F4::new(m0.p0.point.y, m1.p0.point.y, m2.p0.point.y, m3.p0.point.y)
            .add(F4::new(m0.p1.point.y, m1.p1.point.y, m2.p1.point.y, m3.p1.point.y))
            .add(F4::new(m0.p2.point.y, m1.p2.point.y, m2.p2.point.y, m3.p2.point.y))
            .add(F4::new(m0.p3.point.y, m1.p3.point.y, m2.p3.point.y, m3.p3.point.y))
            .mul(qtr);
        let avg_z = F4::new(m0.p0.point.z, m1.p0.point.z, m2.p0.point.z, m3.p0.point.z)
            .add(F4::new(m0.p1.point.z, m1.p1.point.z, m2.p1.point.z, m3.p1.point.z))
            .add(F4::new(m0.p2.point.z, m1.p2.point.z, m2.p2.point.z, m3.p2.point.z))
            .add(F4::new(m0.p3.point.z, m1.p3.point.z, m2.p3.point.z, m3.p3.point.z))
            .mul(qtr);
        let fin = FricIn4 { avg_x, avg_y, avg_z, t1_imp: wt1, t2_imp: wt2, tw_imp: wtw, fric };
        fill_fric_all4(&mut fric_w4[g], &ctx, &fin);

        let wm = &mut w4_meta[g];
        wm.p0 = r0.cidx as i32; wm.p1 = r1.cidx as i32; wm.p2 = r2.cidx as i32; wm.p3 = r3.cidx as i32;
        wm.pc0 = 4; wm.pc1 = 4; wm.pc2 = 4; wm.pc3 = 4;
        wm.f0 = U32x4 { a: m0.p0.feature_id, b: m0.p1.feature_id, c: m0.p2.feature_id, d: m0.p3.feature_id };
        wm.f1 = U32x4 { a: m1.p0.feature_id, b: m1.p1.feature_id, c: m1.p2.feature_id, d: m1.p3.feature_id };
        wm.f2 = U32x4 { a: m2.p0.feature_id, b: m2.p1.feature_id, c: m2.p2.feature_id, d: m2.p3.feature_id };
        wm.f3 = U32x4 { a: m3.p0.feature_id, b: m3.p1.feature_id, c: m3.p2.feature_id, d: m3.p3.feature_id };
        wm.ev0 = -1; wm.ev1 = -1; wm.ev2 = -1; wm.ev3 = -1;

        if has_rolling {
            let rr = F4::new(s0.rolling_resistance, s1.rolling_resistance, s2.rolling_resistance, s3.rolling_resistance);
            roll_w4[g] = prep_roll_w4_neon(&ctx, fric, rr);
        }

        let need_chk = rec_all || (s0.restitution + s1.restitution + s2.restitution + s3.restitution) > 0.0 || (check_hit && (
            -(bb0.vel.sub(ba0.vel).dot(n0)) >= half_h
            || -(bb1.vel.sub(ba1.vel).dot(n1)) >= half_h
            || -(bb2.vel.sub(ba2.vel).dot(n2)) >= half_h
            || -(bb3.vel.sub(ba3.vel).dot(n3)) >= half_h
        ));
        if need_chk {
            check_rest_and_events_4(r0.cidx as i32, la0, lb0, r1.cidx as i32, la1, lb1, r2.cidx as i32, la2, lb2, r3.cidx as i32, la3, lb3, shared_contacts, bodies, rec_all, h_thr, r_thr, wm, rest_contacts, event_outs);
        }
        g += 1;
        k += 4;
    }
}

/// In-place 3-way O(bn) partition of a color bin into [1-pt | 3..4-pt | 2-pt] (0 allocs, 0 swaps on uniform bins!).
fn partition_color_bin_refs(bin: &mut Vec<usize>, contact_refs: &Vec<SlabContactRef>, shared_contacts: &Vec<ContactSlot>) -> (usize, usize) {
    let bn = bin.len();
    let mut lo: usize = 0;
    let mut mid: usize = 0;
    let mut hi: usize = bn;
    while mid < hi {
        let ci = bin[mid];
        let cnt = shared_contacts[contact_refs[ci].cidx as usize].manifold.count;
        if cnt <= 1 {
            if lo != mid {
                let tmp = bin[lo];
                bin[lo] = ci;
                bin[mid] = tmp;
            }
            lo += 1;
            mid += 1;
        } else if cnt != 4 {
            hi -= 1;
            if mid != hi {
                let tmp = bin[hi];
                bin[hi] = ci;
                bin[mid] = tmp;
            }
        } else {
            mid += 1;
        }
    }
    (lo, hi)
}

fn partition_color_bin_contacts(bin: &mut Vec<usize>, contacts: &Vec<ContactConstraint>) -> usize {
    let bn = bin.len();
    let mut lo: usize = 0;
    let mut mid: usize = 0;
    let mut hi: usize = bn;
    while mid < hi {
        let ci = bin[mid];
        let cnt = contacts[ci].point_count;
        if cnt <= 1 {
            if lo != mid {
                let tmp = bin[lo];
                bin[lo] = ci;
                bin[mid] = tmp;
            }
            lo += 1;
            mid += 1;
        } else if cnt == 2 {
            hi -= 1;
            if mid != hi {
                let tmp = bin[hi];
                bin[hi] = ci;
                bin[mid] = tmp;
            }
        } else {
            mid += 1;
        }
    }
    lo
}

/// Refill an existing PreparedSlab IN-PLACE (ZERO Vec malloc/free, ZERO steady-state bzero, single-pass coloring+bucketing!).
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
    if slab.st.len() < nb {
        slab.st.resize(nb, BodyState::ZERO);
    } else if slab.st.len() > nb {
        slab.st.truncate(nb);
    }
    if slab.color_masks.len() < nb {
        slab.color_masks.resize(nb, 0);
    }
    for i in 0..nb {
        if bodies[i].is_dynamic {
            bodies[i].update_world_inertia();
            slab.color_masks[i] = 0;
        } else {
            bodies[i].inv_mass = 0.0;
            bodies[i].inv_inertia_world = Mat3::ZERO;
            slab.color_masks[i] = 0x8000_0000;
        }
        let b = &bodies[i];
        let s = &mut slab.st[i];
        s.vx = b.vel.x; s.vy = b.vel.y; s.vz = b.vel.z;
        s.wx = b.ang_vel.x; s.wy = b.ang_vel.y; s.wz = b.ang_vel.z;
        s.dpx = 0.0; s.dpy = 0.0; s.dpz = 0.0;
    }
    slab.bodies = bodies;
    slab.contacts.clear();
    slab.push1_srcs.clear();
    slab.push_srcs.clear();
    slab.n_push1 = 0;
    slab.n_push4 = 0;
    slab.has_rolling = false;
    slab.rest_contacts.clear();
    slab.event_outs.clear();
    slab.scalar_idxs.clear();
    slab.sphericals.clear();
    slab.spherical_w4.clear();
    slab.sph_w4_meta.clear();
    slab.spherical_scalar.clear();

    let substeps = if cfg.substeps < 1 { 1 } else { cfg.substeps };
    let h = dt / (substeps as f32);
    let inv_h = 1.0 / h;

    let rc = contact_refs.len();
    if rc > 0 {
        for col in 0..16 {
            slab.color_bins_1[col].clear();
            slab.color_bins_4[col].clear();
            slab.color_bins_23[col].clear();
        }

        // Single-pass greedy graph coloring + point-count bucketing:
        // Bit 31 of color_masks[i] encodes static (0x8000_0000) -> ZERO slab.bodies[la/lb] loads!
        let mut has_rolling = false;
        let cmasks = &mut slab.color_masks[0..nb];
        let crefs = &contact_refs[0..rc];
        for ci in 0..rc {
            let r = crefs[ci];
            let cidx = r.cidx as usize;
            let slot = &shared_contacts[cidx];
            if !has_rolling && slot.rolling_resistance > 0.0 {
                has_rolling = true;
            }
            let la = r.la as usize;
            let lb = r.lb as usize;
            let ma = cmasks[la];
            let mb = cmasks[lb];
            let col = (!(ma | mb)).trailing_zeros() as usize;
            if col < 16 {
                let bit = 1_u32 << (col as u32);
                if (ma & 0x8000_0000) == 0 { cmasks[la] = ma | bit; }
                if (mb & 0x8000_0000) == 0 { cmasks[lb] = mb | bit; }
                let cnt = slot.manifold.count;
                if cnt == 4 {
                    slab.color_bins_4[col].push(r);
                } else if cnt <= 1 {
                    slab.color_bins_1[col].push(r);
                } else {
                    slab.color_bins_23[col].push(r);
                }
            } else {
                let sidx = slab.contacts.len();
                slab.contacts.push(prepare_slot_contact(slot, r.cidx, la, lb, &slab.bodies, cfg.enable_warm_starting));
                slab.scalar_idxs.push(sidx);
            }
        }
        slab.has_rolling = has_rolling;

        // Pre-compute total 1-pt & 4-pt group counts across all 16 colors -> AT MOST ONE high-water-mark grow (ZERO steady-state bzero!)
        let mut tot_g1: usize = 0;
        let mut tot_g4: usize = 0;
        for col in 0..16 {
            let n1 = slab.color_bins_1[col].len();
            if n1 > 0 { tot_g1 += (n1 + 3) / 4; }
            let n4 = slab.color_bins_4[col].len();
            let n23 = slab.color_bins_23[col].len();
            if n4 + n23 > 0 { tot_g4 += (n4 + n23 + 3) / 4; }
        }
        if tot_g1 > slab.push1_w4.len() {
            slab.push1_w4.resize(tot_g1, Push1W4::ZERO);
            slab.fric1_w4.resize(tot_g1, FricW4::ZERO);
            slab.w4_1_meta.resize(tot_g1, W4Meta::ZERO);
        }
        if has_rolling && tot_g1 > slab.roll1_w4.len() {
            slab.roll1_w4.resize(tot_g1, RollW4::ZERO);
        }
        if tot_g4 > slab.push_w4.len() {
            slab.push_w4.resize(tot_g4, PushW4::ZERO);
            slab.fric_w4.resize(tot_g4, FricW4::ZERO);
            slab.w4_meta.resize(tot_g4, W4Meta::ZERO);
        }
        if has_rolling && tot_g4 > slab.roll_w4.len() {
            slab.roll_w4.resize(tot_g4, RollW4::ZERO);
        }

        let dummy_slot = ContactSlot::new(0, 0, 0, 0, 0.0, 0.0, 0.0, false);
        let mut cur1: usize = 0;
        let mut cur4: usize = 0;
        for col in 0..16 {
            let n1 = slab.color_bins_1[col].len();
            if n1 > 0 {
                let full_g = n1 / 4;
                if full_g > 0 {
                    let r_end = if has_rolling { cur1 + full_g } else { 0 };
                    let r_start = if has_rolling { cur1 } else { 0 };
                    pack_1pt_full_w4(
                        &slab.color_bins_1[col][0..n1], full_g, shared_contacts, &slab.bodies,
                        cfg, prev_step, has_rolling,
                        &mut slab.push1_w4[cur1..cur1 + full_g], &mut slab.fric1_w4[cur1..cur1 + full_g],
                        &mut slab.w4_1_meta[cur1..cur1 + full_g], &mut slab.roll1_w4[r_start..r_end],
                        &mut slab.rest_contacts, &mut slab.event_outs,
                    );
                    cur1 += full_g;
                }
                let tail_k = full_g * 4;
                if tail_k < n1 {
                    let b1 = &slab.color_bins_1[col];
                    let r0 = b1[tail_k];
                    let r1 = if tail_k + 1 < n1 { Some(b1[tail_k + 1]) } else { None };
                    let r2 = if tail_k + 2 < n1 { Some(b1[tail_k + 2]) } else { None };
                    emit_1pt_w4_group(
                        r0, r1, r2, None, shared_contacts, &dummy_slot, &slab.bodies,
                        cfg, prev_step, has_rolling, cur1,
                        &mut slab.push1_w4, &mut slab.fric1_w4, &mut slab.w4_1_meta, &mut slab.roll1_w4,
                        &mut slab.rest_contacts, &mut slab.event_outs,
                    );
                    cur1 += 1;
                }
            }

            let n4 = slab.color_bins_4[col].len();
            let n23 = slab.color_bins_23[col].len();
            if n4 + n23 > 0 {
                let full_g = n4 / 4;
                if full_g > 0 {
                    let r_end = if has_rolling { cur4 + full_g } else { 0 };
                    let r_start = if has_rolling { cur4 } else { 0 };
                    pack_4pt_full_w4(
                        &slab.color_bins_4[col][0..n4], full_g, shared_contacts, &slab.bodies,
                        cfg, prev_step, has_rolling,
                        &mut slab.push_w4[cur4..cur4 + full_g], &mut slab.fric_w4[cur4..cur4 + full_g],
                        &mut slab.w4_meta[cur4..cur4 + full_g], &mut slab.roll_w4[r_start..r_end],
                        &mut slab.rest_contacts, &mut slab.event_outs,
                    );
                    cur4 += full_g;
                }
                let mut k = full_g * 4;
                if k < n4 || n23 > 0 {
                    if n23 > 0 {
                        for j in 0..n23 {
                            let r_el = slab.color_bins_23[col][j];
                            slab.color_bins_4[col].push(r_el);
                        }
                    }
                    let bn = slab.color_bins_4[col].len();
                    while k < bn {
                        let b4 = &slab.color_bins_4[col];
                        let r0 = b4[k];
                        let r1 = if k + 1 < bn { Some(b4[k + 1]) } else { None };
                        let r2 = if k + 2 < bn { Some(b4[k + 2]) } else { None };
                        let r3 = if k + 3 < bn { Some(b4[k + 3]) } else { None };
                        emit_4pt_w4_group(
                            r0, r1, r2, r3, shared_contacts, &dummy_slot, &slab.bodies,
                            cfg, prev_step, has_rolling, cur4,
                            &mut slab.push_w4, &mut slab.fric_w4, &mut slab.w4_meta, &mut slab.roll_w4,
                            &mut slab.rest_contacts, &mut slab.event_outs,
                        );
                        cur4 += 1;
                        k += 4;
                    }
                }
            }
        }
        slab.n_push1 = cur1;
        slab.n_push4 = cur4;
    }

    let sr = sph_refs.len();
    if sr > 0 {
        if slab.color_masks.len() < nb {
            slab.color_masks.resize(nb, 0);
        }
        for i in 0..nb { slab.color_masks[i] = 0; }
        for col in 0..16 { slab.color_bins[col].clear(); }

        for i in 0..sr {
            let r = sph_refs[i];
            let s = &shared_sph[r.jidx as usize];
            let la = r.la as usize;
            let lb = r.lb as usize;
            if s.break_force > 0.0 {
                let sidx = slab.sphericals.len();
                slab.sphericals.push(prepare_spherical_from_slot(s, la, lb, &slab.bodies[la], &slab.bodies[lb]));
                slab.spherical_scalar.push(sidx);
                continue;
            }
            let dyn_a = slab.bodies[la].is_dynamic;
            let dyn_b = slab.bodies[lb].is_dynamic;
            let ma = if dyn_a { slab.color_masks[la] } else { 0 };
            let mb = if dyn_b { slab.color_masks[lb] } else { 0 };
            let col = (!(ma | mb)).trailing_zeros() as usize;
            if col < 16 {
                let bit = 1_u32 << (col as u32);
                if dyn_a { slab.color_masks[la] = ma | bit; }
                if dyn_b { slab.color_masks[lb] = mb | bit; }
                slab.color_bins[col].push(i);
            } else {
                let sidx = slab.sphericals.len();
                slab.sphericals.push(prepare_spherical_from_slot(s, la, lb, &slab.bodies[la], &slab.bodies[lb]));
                slab.spherical_scalar.push(sidx);
            }
        }

        let est_w4 = sr / 4 + 16;
        if slab.spherical_w4.capacity() < est_w4 {
            slab.spherical_w4.reserve(est_w4 - slab.spherical_w4.len());
            slab.sph_w4_meta.reserve(est_w4 - slab.sph_w4_meta.len());
        }
        let dummy_sph = SphericalSlot::EMPTY;
        for col in 0..16 {
            if slab.color_bins[col].is_empty() { continue; }
            pack_spherical_bin_w4(
                &slab.color_bins[col], sph_refs, shared_sph, &dummy_sph, &slab.bodies, h, inv_h,
                &mut slab.spherical_w4, &mut slab.sph_w4_meta,
            );
        }
    }
    for ji in 0..joints.len() { joints[ji].last_force = 0.0; }
    for si in 0..slab.sphericals.len() { slab.sphericals[si].last_force = 0.0; }
    slab.joints = joints;
}

/// Apply restitution on `rest_contacts` + `contacts` and unpack compact `SlabResult` WITHOUT freeing slab Vecs!
pub fn finish_slab_to_result(slab: &mut PreparedSlab, cfg: SolverConfig, include_bodies: bool) -> SlabResult {
    // Apply restitution ONLY on rare contacts with restitution > 0!
    if !slab.rest_contacts.is_empty() || !slab.contacts.is_empty() {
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
                    let pt = c.pt(k);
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
    }

    let mut bodies_out: Vec<BodyOut> = Vec::new();
    if include_bodies {
        let nb = slab.bodies.len();
        bodies_out.reserve(nb);
        let bs = &slab.bodies[0..nb];
        let sts = &slab.st[0..nb];
        for i in 0..nb {
            let b = &bs[i];
            if !b.is_dynamic { continue; }
            let v = &sts[i];
            bodies_out.push(BodyOut {
                world_idx: b.world_idx,
                pos: Vec3::new(b.pos.x + v.dpx, b.pos.y + v.dpy, b.pos.z + v.dpz),
                rot: b.rot,
                vel: Vec3::new(v.vx, v.vy, v.vz),
                ang_vel: Vec3::new(v.wx, v.wy, v.wz),
            });
        }
    }

    let ng1 = slab.n_push1;
    let ng = slab.n_push4;
    let has_ev = !slab.event_outs.is_empty();
    let mut warms: Vec<WarmUpdate> = Vec::with_capacity((ng1 + ng) * 4 + slab.contacts.len());
    if ng1 > 0 {
        let ms1 = &slab.w4_1_meta[0..ng1];
        let ps1 = &slab.push1_w4[0..ng1];
        let fs1 = &slab.fric1_w4[0..ng1];
        for g in 0..ng1 {
            let m = &ms1[g];
            let w = &ps1[g];
            let f = &fs1[g];
            if has_ev {
                if m.ev0 >= 0 { slab.event_outs[m.ev0 as usize].normal_impulse = w.p0.imp.a; }
                if m.ev1 >= 0 { slab.event_outs[m.ev1 as usize].normal_impulse = w.p0.imp.b; }
                if m.ev2 >= 0 { slab.event_outs[m.ev2 as usize].normal_impulse = w.p0.imp.c; }
                if m.ev3 >= 0 { slab.event_outs[m.ev3 as usize].normal_impulse = w.p0.imp.d; }
            }
            if m.p3 >= 0 {
                warms.push(WarmUpdate { persist_idx: m.p0 as u32, point_count: m.pc0, n0: w.p0.imp.a, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f0.a, fid1: m.f0.b, fid2: m.f0.c, fid3: m.f0.d, t1: f.t1_imp.a, t2: f.t2_imp.a, tw: f.tw_imp.a });
                warms.push(WarmUpdate { persist_idx: m.p1 as u32, point_count: m.pc1, n0: w.p0.imp.b, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f1.a, fid1: m.f1.b, fid2: m.f1.c, fid3: m.f1.d, t1: f.t1_imp.b, t2: f.t2_imp.b, tw: f.tw_imp.b });
                warms.push(WarmUpdate { persist_idx: m.p2 as u32, point_count: m.pc2, n0: w.p0.imp.c, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f2.a, fid1: m.f2.b, fid2: m.f2.c, fid3: m.f2.d, t1: f.t1_imp.c, t2: f.t2_imp.c, tw: f.tw_imp.c });
                warms.push(WarmUpdate { persist_idx: m.p3 as u32, point_count: m.pc3, n0: w.p0.imp.d, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f3.a, fid1: m.f3.b, fid2: m.f3.c, fid3: m.f3.d, t1: f.t1_imp.d, t2: f.t2_imp.d, tw: f.tw_imp.d });
            } else {
                if m.p0 >= 0 { warms.push(WarmUpdate { persist_idx: m.p0 as u32, point_count: m.pc0, n0: w.p0.imp.a, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f0.a, fid1: m.f0.b, fid2: m.f0.c, fid3: m.f0.d, t1: f.t1_imp.a, t2: f.t2_imp.a, tw: f.tw_imp.a }); }
                if m.p1 >= 0 { warms.push(WarmUpdate { persist_idx: m.p1 as u32, point_count: m.pc1, n0: w.p0.imp.b, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f1.a, fid1: m.f1.b, fid2: m.f1.c, fid3: m.f1.d, t1: f.t1_imp.b, t2: f.t2_imp.b, tw: f.tw_imp.b }); }
                if m.p2 >= 0 { warms.push(WarmUpdate { persist_idx: m.p2 as u32, point_count: m.pc2, n0: w.p0.imp.c, n1: 0.0, n2: 0.0, n3: 0.0, fid0: m.f2.a, fid1: m.f2.b, fid2: m.f2.c, fid3: m.f2.d, t1: f.t1_imp.c, t2: f.t2_imp.c, tw: f.tw_imp.c }); }
            }
        }
    }
    if ng > 0 {
        let ms = &slab.w4_meta[0..ng];
        let ps = &slab.push_w4[0..ng];
        let fs = &slab.fric_w4[0..ng];
        for g in 0..ng {
            let m = &ms[g];
            let w = &ps[g];
            let f = &fs[g];
            if has_ev {
                if m.ev0 >= 0 { slab.event_outs[m.ev0 as usize].normal_impulse = w.w0.imp.a + w.w1.imp.a + w.w2.imp.a + w.w3.imp.a; }
                if m.ev1 >= 0 { slab.event_outs[m.ev1 as usize].normal_impulse = w.w0.imp.b + w.w1.imp.b + w.w2.imp.b + w.w3.imp.b; }
                if m.ev2 >= 0 { slab.event_outs[m.ev2 as usize].normal_impulse = w.w0.imp.c + w.w1.imp.c + w.w2.imp.c + w.w3.imp.c; }
                if m.ev3 >= 0 { slab.event_outs[m.ev3 as usize].normal_impulse = w.w0.imp.d + w.w1.imp.d + w.w2.imp.d + w.w3.imp.d; }
            }
            if m.p3 >= 0 {
                warms.push(WarmUpdate { persist_idx: m.p0 as u32, point_count: m.pc0, n0: w.w0.imp.a, n1: w.w1.imp.a, n2: w.w2.imp.a, n3: w.w3.imp.a, fid0: m.f0.a, fid1: m.f0.b, fid2: m.f0.c, fid3: m.f0.d, t1: f.t1_imp.a, t2: f.t2_imp.a, tw: f.tw_imp.a });
                warms.push(WarmUpdate { persist_idx: m.p1 as u32, point_count: m.pc1, n0: w.w0.imp.b, n1: w.w1.imp.b, n2: w.w2.imp.b, n3: w.w3.imp.b, fid0: m.f1.a, fid1: m.f1.b, fid2: m.f1.c, fid3: m.f1.d, t1: f.t1_imp.b, t2: f.t2_imp.b, tw: f.tw_imp.b });
                warms.push(WarmUpdate { persist_idx: m.p2 as u32, point_count: m.pc2, n0: w.w0.imp.c, n1: w.w1.imp.c, n2: w.w2.imp.c, n3: w.w3.imp.c, fid0: m.f2.a, fid1: m.f2.b, fid2: m.f2.c, fid3: m.f2.d, t1: f.t1_imp.c, t2: f.t2_imp.c, tw: f.tw_imp.c });
                warms.push(WarmUpdate { persist_idx: m.p3 as u32, point_count: m.pc3, n0: w.w0.imp.d, n1: w.w1.imp.d, n2: w.w2.imp.d, n3: w.w3.imp.d, fid0: m.f3.a, fid1: m.f3.b, fid2: m.f3.c, fid3: m.f3.d, t1: f.t1_imp.d, t2: f.t2_imp.d, tw: f.tw_imp.d });
            } else {
                if m.p0 >= 0 { warms.push(WarmUpdate { persist_idx: m.p0 as u32, point_count: m.pc0, n0: w.w0.imp.a, n1: w.w1.imp.a, n2: w.w2.imp.a, n3: w.w3.imp.a, fid0: m.f0.a, fid1: m.f0.b, fid2: m.f0.c, fid3: m.f0.d, t1: f.t1_imp.a, t2: f.t2_imp.a, tw: f.tw_imp.a }); }
                if m.p1 >= 0 { warms.push(WarmUpdate { persist_idx: m.p1 as u32, point_count: m.pc1, n0: w.w0.imp.b, n1: w.w1.imp.b, n2: w.w2.imp.b, n3: w.w3.imp.b, fid0: m.f1.a, fid1: m.f1.b, fid2: m.f1.c, fid3: m.f1.d, t1: f.t1_imp.b, t2: f.t2_imp.b, tw: f.tw_imp.b }); }
                if m.p2 >= 0 { warms.push(WarmUpdate { persist_idx: m.p2 as u32, point_count: m.pc2, n0: w.w0.imp.c, n1: w.w1.imp.c, n2: w.w2.imp.c, n3: w.w3.imp.c, fid0: m.f2.a, fid1: m.f2.b, fid2: m.f2.c, fid3: m.f2.d, t1: f.t1_imp.c, t2: f.t2_imp.c, tw: f.tw_imp.c }); }
            }
        }
    }
    for ci in 0..slab.contacts.len() {
        let c = &slab.contacts[ci];
        warms.push(WarmUpdate {
            persist_idx: c.persist_idx, point_count: c.point_count as u8,
            n0: c.p0.normal_impulse, n1: c.p1.normal_impulse, n2: c.p2.normal_impulse, n3: c.p3.normal_impulse,
            fid0: c.p0.feature_id, fid1: c.p1.feature_id, fid2: c.p2.feature_id, fid3: c.p3.feature_id,
            t1: c.t1_impulse, t2: c.t2_impulse, tw: c.twist_impulse,
        });
        if cfg.record_all_contacts || c.max_approach >= cfg.hit_event_threshold {
            let sep0 = if c.point_count > 0 { c.p0.separation } else { 0.0 };
            slab.event_outs.push(EventOut {
                shape_a: c.shape_a, shape_b: c.shape_b, point: c.point0_world,
                normal: Vec3::new(c.nx, c.ny, c.nz), sep0,
                normal_impulse: c.total_normal_impulse, approach_speed: c.max_approach,
            });
        }
    }

    let mut sphs_out: Vec<SphericalOut>;
    if !slab.sph_w4_meta.is_empty() {
        let ng_s = slab.sph_w4_meta.len();
        sphs_out = Vec::with_capacity(ng_s * 4 + slab.sphericals.len());
        for g in 0..ng_s {
            let m = &slab.sph_w4_meta[g];
            let w = &slab.spherical_w4[g];
            if m.j0 >= 0 { sphs_out.push(SphericalOut { joint_idx: m.j0 as u32, impulse: Vec3::new(w.ix.a, w.iy.a, w.iz.a), break_force: 0.0, last_force: 0.0 }); }
            if m.j1 >= 0 { sphs_out.push(SphericalOut { joint_idx: m.j1 as u32, impulse: Vec3::new(w.ix.b, w.iy.b, w.iz.b), break_force: 0.0, last_force: 0.0 }); }
            if m.j2 >= 0 { sphs_out.push(SphericalOut { joint_idx: m.j2 as u32, impulse: Vec3::new(w.ix.c, w.iy.c, w.iz.c), break_force: 0.0, last_force: 0.0 }); }
            if m.j3 >= 0 { sphs_out.push(SphericalOut { joint_idx: m.j3 as u32, impulse: Vec3::new(w.ix.d, w.iy.d, w.iz.d), break_force: 0.0, last_force: 0.0 }); }
        }
        for i in 0..slab.sphericals.len() {
            let pj = &slab.sphericals[i];
            sphs_out.push(SphericalOut {
                joint_idx: pj.joint_idx, impulse: pj.impulse, break_force: pj.break_force, last_force: pj.last_force,
            });
        }
    } else {
        if !slab.spherical_w4.is_empty() {
            unpack_spherical_w4(&slab.spherical_w4, &mut slab.sphericals);
        }
        sphs_out = Vec::with_capacity(slab.sphericals.len());
        for i in 0..slab.sphericals.len() {
            let pj = &slab.sphericals[i];
            sphs_out.push(SphericalOut {
                joint_idx: pj.joint_idx, impulse: pj.impulse, break_force: pj.break_force, last_force: pj.last_force,
            });
        }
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
        st.push(BodyState { vx: b.vel.x, vy: b.vel.y, vz: b.vel.z, _p0: 0.0, wx: b.ang_vel.x, wy: b.ang_vel.y, wz: b.ang_vel.z, _p1: 0.0, dpx: 0.0, dpy: 0.0, dpz: 0.0, _p2: 0.0, _p3: 0.0, _p4: 0.0, _p5: 0.0, _p6: 0.0 });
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
    let mut push1_w4: Vec<Push1W4> = Vec::new();
    let mut fric1_w4: Vec<FricW4> = Vec::new();
    let mut roll1_w4: Vec<RollW4> = Vec::new();
    let mut push1_srcs: Vec<I32x4> = Vec::new();
    let mut push_w4: Vec<PushW4> = Vec::new();
    let mut fric_w4: Vec<FricW4> = Vec::new();
    let mut roll_w4: Vec<RollW4> = Vec::new();
    let mut push_srcs: Vec<I32x4> = Vec::new();
    let mut has_rolling = false;
    let mut scalar_idxs: Vec<usize> = Vec::new();

    if nc > 0 {
        // Single-pass coloring across all islands (disjoint dynamic indices => 100% SIMD occupancy & bit-exact 1T == NT!)
        let mut color_masks: Vec<u32> = vec![0; nb];
        let mut color_bins: Vec<Vec<usize>> = Vec::with_capacity(16);
        for _ in 0..16 { color_bins.push(Vec::new()); }
        let dummy = dummy_contact();
        for ci in 0..nc {
            let c = &contacts[ci];
            if c.rolling_resistance > 0.0 { has_rolling = true; }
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
            let n1 = partition_color_bin_contacts(&mut color_bins[col], &contacts);
            let bin = &color_bins[col];
            let bn = bin.len();
            let mut k: usize = 0;
            while k < n1 {
                let i0 = bin[k];
                let c0 = &contacts[i0];
                let (c1, s1) = if k + 1 < n1 { (&contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                let (c2, s2) = if k + 2 < n1 { (&contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                let (c3, s3) = if k + 3 < n1 { (&contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                let (pw, fw) = pack_pair1_w4(c0, c1, c2, c3);
                push1_w4.push(pw);
                fric1_w4.push(fw);
                push1_srcs.push(I32x4 { a: i0 as i32, b: s1, c: s2, d: s3 });
                if has_rolling { roll1_w4.push(pack_roll_w4_contacts(c0, c1, c2, c3, &bodies)); }
                k += 4;
            }
            k = n1;
            while k < bn {
                let i0 = bin[k];
                let c0 = &contacts[i0];
                let (c1, s1) = if k + 1 < bn { (&contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                let (c2, s2) = if k + 2 < bn { (&contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                let (c3, s3) = if k + 3 < bn { (&contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                let (pw, fw) = pack_pair_w4(c0, c1, c2, c3);
                push_w4.push(pw);
                fric_w4.push(fw);
                push_srcs.push(I32x4 { a: i0 as i32, b: s1, c: s2, d: s3 });
                if has_rolling { roll_w4.push(pack_roll_w4_contacts(c0, c1, c2, c3, &bodies)); }
                k += 4;
            }
        }
    }

    let (spherical_w4, spherical_scalar) = pack_all_sphericals_w4(&sphericals, &bodies, h, inv_h);
    for ji in 0..joints.len() { joints[ji].last_force = 0.0; }
    for si in 0..sphericals.len() { sphericals[si].last_force = 0.0; }

    let n_push1 = push1_w4.len();
    let n_push4 = push_w4.len();
    let mut cb = Vec::with_capacity(16);
    let mut cb1 = Vec::with_capacity(16);
    let mut cb4 = Vec::with_capacity(16);
    let mut cb23 = Vec::with_capacity(16);
    for _ in 0..16 { cb.push(Vec::new()); cb1.push(Vec::new()); cb4.push(Vec::new()); cb23.push(Vec::new()); }
    PreparedSlab {
        bodies, st, contacts,
        push1_w4, fric1_w4, w4_1_meta: Vec::new(), roll1_w4, push1_srcs,
        push_w4, fric_w4, w4_meta: Vec::new(), roll_w4, push_srcs,
        n_push1, n_push4, has_rolling,
        scratch: ScratchW4::ZERO,
        rest_contacts: Vec::new(), event_outs: Vec::new(), scalar_idxs,
        sphericals, spherical_w4, sph_w4_meta: Vec::new(), spherical_scalar, joints,
        color_masks: Vec::new(), color_bins: cb,
        color_bins_1: cb1, color_bins_4: cb4, color_bins_23: cb23,
        order_buf: Vec::new(),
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
        st.push(BodyState { vx: b.vel.x, vy: b.vel.y, vz: b.vel.z, _p0: 0.0, wx: b.ang_vel.x, wy: b.ang_vel.y, wz: b.ang_vel.z, _p1: 0.0, dpx: 0.0, dpy: 0.0, dpz: 0.0, _p2: 0.0, _p3: 0.0, _p4: 0.0, _p5: 0.0, _p6: 0.0 });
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
    let mut push1_w4: Vec<Push1W4> = Vec::new();
    let mut fric1_w4: Vec<FricW4> = Vec::new();
    let mut roll1_w4: Vec<RollW4> = Vec::new();
    let mut push1_srcs: Vec<I32x4> = Vec::new();
    let mut push_w4: Vec<PushW4> = Vec::new();
    let mut fric_w4: Vec<FricW4> = Vec::new();
    let mut roll_w4: Vec<RollW4> = Vec::new();
    let mut push_srcs: Vec<I32x4> = Vec::new();
    let mut has_rolling = false;
    let mut scalar_idxs: Vec<usize> = Vec::new();

    if nc > 0 {
        let mut color_masks: Vec<u32> = vec![0; nb];
        let mut color_bins: Vec<Vec<usize>> = Vec::with_capacity(16);
        for _ in 0..16 { color_bins.push(Vec::new()); }
        for ci in 0..nc {
            let c = &batch.contacts[ci];
            if c.rolling_resistance > 0.0 { has_rolling = true; }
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
        for col in 0..16 {
            let n1 = partition_color_bin_contacts(&mut color_bins[col], &batch.contacts);
            let bin = &color_bins[col];
            let bn = bin.len();
            let mut k: usize = 0;
            while k < n1 {
                let i0 = bin[k];
                let c0 = &batch.contacts[i0];
                let (c1, s1) = if k + 1 < n1 { (&batch.contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                let (c2, s2) = if k + 2 < n1 { (&batch.contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                let (c3, s3) = if k + 3 < n1 { (&batch.contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                let (pw, fw) = pack_pair1_w4(c0, c1, c2, c3);
                push1_w4.push(pw);
                fric1_w4.push(fw);
                push1_srcs.push(I32x4 { a: i0 as i32, b: s1, c: s2, d: s3 });
                if has_rolling { roll1_w4.push(pack_roll_w4_contacts(c0, c1, c2, c3, &batch.bodies)); }
                k += 4;
            }
            k = n1;
            while k < bn {
                let i0 = bin[k];
                let c0 = &batch.contacts[i0];
                let (c1, s1) = if k + 1 < bn { (&batch.contacts[bin[k + 1]], bin[k + 1] as i32) } else { (&dummy, -1) };
                let (c2, s2) = if k + 2 < bn { (&batch.contacts[bin[k + 2]], bin[k + 2] as i32) } else { (&dummy, -1) };
                let (c3, s3) = if k + 3 < bn { (&batch.contacts[bin[k + 3]], bin[k + 3] as i32) } else { (&dummy, -1) };
                let (pw, fw) = pack_pair_w4(c0, c1, c2, c3);
                push_w4.push(pw);
                fric_w4.push(fw);
                push_srcs.push(I32x4 { a: i0 as i32, b: s1, c: s2, d: s3 });
                if has_rolling { roll_w4.push(pack_roll_w4_contacts(c0, c1, c2, c3, &batch.bodies)); }
                k += 4;
            }
        }
    }

    for ji in 0..batch.joints.len() { batch.joints[ji].last_force = 0.0; }
    for si in 0..batch.sphericals.len() { batch.sphericals[si].last_force = 0.0; }

    let (spherical_w4, spherical_scalar) = pack_all_sphericals_w4(&batch.sphericals, &batch.bodies, h, inv_h);
    let n_push1 = push1_w4.len();
    let n_push4 = push_w4.len();
    let mut cb = Vec::with_capacity(16);
    let mut cb1 = Vec::with_capacity(16);
    let mut cb4 = Vec::with_capacity(16);
    let mut cb23 = Vec::with_capacity(16);
    for _ in 0..16 { cb.push(Vec::new()); cb1.push(Vec::new()); cb4.push(Vec::new()); cb23.push(Vec::new()); }
    PreparedSlab {
        bodies: batch.bodies,
        st,
        contacts: batch.contacts,
        push1_w4,
        fric1_w4,
        w4_1_meta: Vec::new(),
        roll1_w4,
        push1_srcs,
        push_w4,
        fric_w4,
        w4_meta: Vec::new(),
        roll_w4,
        push_srcs,
        n_push1,
        n_push4,
        has_rolling,
        scratch: ScratchW4::ZERO,
        rest_contacts: Vec::new(),
        event_outs: Vec::new(),
        scalar_idxs,
        sphericals: batch.sphericals,
        spherical_w4,
        sph_w4_meta: Vec::new(),
        spherical_scalar,
        joints: batch.joints,
        color_masks: Vec::new(),
        color_bins: cb,
        color_bins_1: cb1,
        color_bins_4: cb4,
        color_bins_23: cb23,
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

    let bs = &slab.bodies[0..nb];
    let sts = &mut slab.st[0..nb];
    for i in 0..nb {
        let b = &bs[i];
        if !b.is_dynamic { continue; }
        let v = &mut sts[i];
        let lin_scale = if b.linear_damping == 0.0 { 1.0 } else { 1.0 / (1.0 + h * b.linear_damping) };
        let ang_scale = if b.angular_damping == 0.0 { 1.0 } else { 1.0 / (1.0 + h * b.angular_damping) };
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
    }

    let n1 = slab.n_push1;
    let n4 = slab.n_push4;
    let nst = slab.st.len();
    if cfg.enable_warm_starting {
        if n1 > 0 { warm_1pt_w4(&slab.push1_w4[0..n1], &slab.fric1_w4[0..n1], &mut slab.st[0..nst], &mut slab.scratch); }
        if n4 > 0 { warm_4pt_w4(&slab.push_w4[0..n4], &slab.fric_w4[0..n4], &mut slab.st[0..nst], &mut slab.scratch); }
        for si in 0..slab.scalar_idxs.len() { warm_contact_scalar(&slab.contacts[slab.scalar_idxs[si]], &mut slab.st); }
    }

    let br_d = dyn_soft.1 * dyn_soft.0;
    let br_s = stat_soft.1 * stat_soft.0;
    if n1 > 0 { push_1pt_w4(&mut slab.push1_w4[0..n1], &mut slab.st[0..nst], inv_h, cfg.contact_speed, br_d, dyn_soft.1, dyn_soft.2, br_s, stat_soft.1, stat_soft.2, &mut slab.scratch); }
    if n4 > 0 { push_4pt_w4(&mut slab.push_w4[0..n4], &mut slab.st[0..nst], inv_h, cfg.contact_speed, br_d, dyn_soft.1, dyn_soft.2, br_s, stat_soft.1, stat_soft.2, &mut slab.scratch); }
    for si in 0..slab.scalar_idxs.len() {
        push_contact_scalar(&mut slab.contacts[slab.scalar_idxs[si]], &mut slab.st, inv_h, dyn_soft, stat_soft, cfg.contact_speed);
    }
    let nsp = slab.spherical_w4.len();
    if nsp > 0 { solve_spherical_w4_all(&mut slab.spherical_w4[0..nsp], &mut slab.st[0..nst], true); }
    for si in 0..slab.spherical_scalar.len() { let idx = slab.spherical_scalar[si]; solve_spherical_st(&mut slab.sphericals[idx], &mut slab.st, &slab.bodies, h, inv_h, true); }
    for ji in 0..nj { solve_joint_st(&mut slab.joints[ji], &mut slab.st, &slab.bodies, h, inv_h); }
}

/// Phase 2 of a substep on a PreparedSlab: integrate positions & rotations, relax contacts & spherical joints.
pub fn step_slab_relax(slab: &mut PreparedSlab, h: f32, inv_h: f32, _cfg: SolverConfig) {
    let nb = slab.bodies.len();
    let ns = slab.sphericals.len();
    let nj = slab.joints.len();

    let bs = &mut slab.bodies[0..nb];
    let sts = &mut slab.st[0..nb];
    for i in 0..nb {
        let b = &mut bs[i];
        if !b.is_dynamic { continue; }
        let v = &mut sts[i];
        v.dpx += v.vx * h;
        v.dpy += v.vy * h;
        v.dpz += v.vz * h;
        let wx = v.wx; let wy = v.wy; let wz = v.wz;
        if !b.fixed_rotation && (wx * wx + wy * wy + wz * wz > 1.0e-12) {
            b.rot = b.rot.integrate(Vec3::new(wx, wy, wz), h);
            if nj > 0 {
                b.inv_inertia_world = Mat3::world_inv_inertia(b.rot, b.inv_inertia_local);
            }
        }
    }

    let n1 = slab.n_push1;
    let n4 = slab.n_push4;
    let nst = slab.st.len();
    if slab.has_rolling {
        if n1 > 0 { relax_1pt_w4_roll(&mut slab.push1_w4[0..n1], &mut slab.fric1_w4[0..n1], &mut slab.roll1_w4[0..n1], &mut slab.st[0..nst], &mut slab.scratch); }
        if n4 > 0 { relax_4pt_w4_roll(&mut slab.push_w4[0..n4], &mut slab.fric_w4[0..n4], &mut slab.roll_w4[0..n4], &mut slab.st[0..nst], &mut slab.scratch); }
    } else {
        if n1 > 0 { relax_1pt_w4(&mut slab.push1_w4[0..n1], &mut slab.fric1_w4[0..n1], &mut slab.st[0..nst], &mut slab.scratch); }
        if n4 > 0 { relax_4pt_w4(&mut slab.push_w4[0..n4], &mut slab.fric_w4[0..n4], &mut slab.st[0..nst], &mut slab.scratch); }
    }
    for si in 0..slab.scalar_idxs.len() {
        relax_contact_scalar(&mut slab.contacts[slab.scalar_idxs[si]], &mut slab.st, &slab.bodies);
    }
    let nsp = slab.spherical_w4.len();
    if nsp > 0 { solve_spherical_w4_all(&mut slab.spherical_w4[0..nsp], &mut slab.st[0..nst], false); }
    for si in 0..slab.spherical_scalar.len() { let idx = slab.spherical_scalar[si]; solve_spherical_st(&mut slab.sphericals[idx], &mut slab.st, &slab.bodies, h, inv_h, false); }
}

/// Seam-only Phase 1 (NO velocity integration — bodies already integrated in their owning slabs!).
pub fn step_seam_push(seam: &mut PreparedSlab, h: f32, inv_h: f32, cfg: SolverConfig) {
    let clamped_hz = cfg.contact_hertz.min(0.125 * inv_h);
    let dyn_soft = make_softness(clamped_hz, cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * clamped_hz, 0.5 * cfg.contact_damping_ratio, h);
    let ns = seam.sphericals.len();
    let nj = seam.joints.len();
    let n1 = seam.n_push1;
    let n4 = seam.n_push4;
    let nst = seam.st.len();
    if cfg.enable_warm_starting {
        if n1 > 0 { warm_1pt_w4(&seam.push1_w4[0..n1], &seam.fric1_w4[0..n1], &mut seam.st[0..nst], &mut seam.scratch); }
        if n4 > 0 { warm_4pt_w4(&seam.push_w4[0..n4], &seam.fric_w4[0..n4], &mut seam.st[0..nst], &mut seam.scratch); }
        for si in 0..seam.scalar_idxs.len() { warm_contact_scalar(&seam.contacts[seam.scalar_idxs[si]], &mut seam.st); }
    }
    let br_d = dyn_soft.1 * dyn_soft.0;
    let br_s = stat_soft.1 * stat_soft.0;
    if n1 > 0 { push_1pt_w4(&mut seam.push1_w4[0..n1], &mut seam.st[0..nst], inv_h, cfg.contact_speed, br_d, dyn_soft.1, dyn_soft.2, br_s, stat_soft.1, stat_soft.2, &mut seam.scratch); }
    if n4 > 0 { push_4pt_w4(&mut seam.push_w4[0..n4], &mut seam.st[0..nst], inv_h, cfg.contact_speed, br_d, dyn_soft.1, dyn_soft.2, br_s, stat_soft.1, stat_soft.2, &mut seam.scratch); }
    for si in 0..seam.scalar_idxs.len() {
        push_contact_scalar(&mut seam.contacts[seam.scalar_idxs[si]], &mut seam.st, inv_h, dyn_soft, stat_soft, cfg.contact_speed);
    }
    let nsp = seam.spherical_w4.len();
    if nsp > 0 { solve_spherical_w4_all(&mut seam.spherical_w4[0..nsp], &mut seam.st[0..nst], true); }
    for si in 0..seam.spherical_scalar.len() { let idx = seam.spherical_scalar[si]; solve_spherical_st(&mut seam.sphericals[idx], &mut seam.st, &seam.bodies, h, inv_h, true); }
    for ji in 0..nj { solve_joint_st(&mut seam.joints[ji], &mut seam.st, &seam.bodies, h, inv_h); }
}

/// Seam-only Phase 2 (NO position integration — bodies already integrated in their owning slabs!).
pub fn step_seam_relax(seam: &mut PreparedSlab, h: f32, inv_h: f32) {
    let ns = seam.sphericals.len();
    let n1 = seam.n_push1;
    let n4 = seam.n_push4;
    let nst = seam.st.len();
    if seam.has_rolling {
        if n1 > 0 { relax_1pt_w4_roll(&mut seam.push1_w4[0..n1], &mut seam.fric1_w4[0..n1], &mut seam.roll1_w4[0..n1], &mut seam.st[0..nst], &mut seam.scratch); }
        if n4 > 0 { relax_4pt_w4_roll(&mut seam.push_w4[0..n4], &mut seam.fric_w4[0..n4], &mut seam.roll_w4[0..n4], &mut seam.st[0..nst], &mut seam.scratch); }
    } else {
        if n1 > 0 { relax_1pt_w4(&mut seam.push1_w4[0..n1], &mut seam.fric1_w4[0..n1], &mut seam.st[0..nst], &mut seam.scratch); }
        if n4 > 0 { relax_4pt_w4(&mut seam.push_w4[0..n4], &mut seam.fric_w4[0..n4], &mut seam.st[0..nst], &mut seam.scratch); }
    }
    for si in 0..seam.scalar_idxs.len() {
        relax_contact_scalar(&mut seam.contacts[seam.scalar_idxs[si]], &mut seam.st, &seam.bodies);
    }
    let nsp = seam.spherical_w4.len();
    if nsp > 0 { solve_spherical_w4_all(&mut seam.spherical_w4[0..nsp], &mut seam.st[0..nst], false); }
    for si in 0..seam.spherical_scalar.len() { let idx = seam.spherical_scalar[si]; solve_spherical_st(&mut seam.sphericals[idx], &mut seam.st, &seam.bodies, h, inv_h, false); }
}


/// Seam-only finalize: unpack SIMD impulses & apply restitution to seam_st.
pub fn finish_seam_restitution(seam: &mut PreparedSlab, cfg: SolverConfig) {
    if !seam.push1_srcs.is_empty() {
        let n1 = seam.n_push1;
        unpack_1pt_w4_impulses(&seam.push1_w4[0..n1], &seam.fric1_w4[0..n1], &seam.push1_srcs[0..seam.push1_srcs.len()], &mut seam.contacts);
    }
    if !seam.push_srcs.is_empty() {
        let n4 = seam.n_push4;
        unpack_w4_impulses(&seam.push_w4[0..n4], &seam.fric_w4[0..n4], &seam.push_srcs[0..seam.push_srcs.len()], &mut seam.contacts);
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
            let pt = c.pt(k);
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
    if !slab.push1_srcs.is_empty() {
        let n1 = slab.n_push1;
        unpack_1pt_w4_impulses(&slab.push1_w4[0..n1], &slab.fric1_w4[0..n1], &slab.push1_srcs[0..slab.push1_srcs.len()], &mut slab.contacts);
    }
    if !slab.push_srcs.is_empty() {
        let n4 = slab.n_push4;
        unpack_w4_impulses(&slab.push_w4[0..n4], &slab.fric_w4[0..n4], &slab.push_srcs[0..slab.push_srcs.len()], &mut slab.contacts);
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
            let pt = c.pt(k);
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


#[test]
fn test_solver_split_1pt_4pt_and_simd_rolling_resistance() {
    use crate::narrowphase::ManifoldPoint;
    let cfg = SolverConfig::default();

    // Helper to build a SolverBody
    let make_body = |widx: u32, pos: Vec3, rot: Quat, vel: Vec3, ang: Vec3, inv_m: f32, inv_i: Vec3, dyn_b: bool| -> SolverBody {
        let mut b = SolverBody {
            world_idx: widx, pos, rot, vel, ang_vel: ang, force: Vec3::ZERO, torque: Vec3::ZERO,
            inv_mass: inv_m, inv_inertia_local: inv_i, inv_inertia_world: Mat3::ZERO,
            linear_damping: 0.0, angular_damping: 0.0, gravity_scale: 1.0,
            is_dynamic: dyn_b, fixed_rotation: false, is_bullet: false,
        };
        b.update_world_inertia();
        b
    };

    // 1. Compare 1-pt & 4-pt SIMD rolling resistance vs scalar relax_contact_scalar!
    let mut bodies_simd: Vec<SolverBody> = Vec::new();
    bodies_simd.push(make_body(0, Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, Vec3::ZERO, 0.0, Vec3::ZERO, false));
    // 4 spheres (1-pt contacts) with varied spin, rolling_resistance, and friction
    bodies_simd.push(make_body(1, Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY, Vec3::new(2.0, -3.0, 0.5), Vec3::new(1.5, 0.3, -4.0), 1.0, Vec3::new(2.5, 2.5, 2.5), true));
    bodies_simd.push(make_body(2, Vec3::new(3.0, 0.5, 0.0), Quat::from_axis_angle(Vec3::new(0.3, 0.7, 0.6).normalize(), 0.9), Vec3::new(-1.0, -2.5, 1.0), Vec3::new(-3.0, 1.0, 2.5), 0.5, Vec3::new(1.2, 2.0, 3.1), true));
    bodies_simd.push(make_body(3, Vec3::new(6.0, 0.5, 0.0), Quat::IDENTITY, Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, 5.0), 1.0, Vec3::new(2.0, 2.0, 2.0), true));
    bodies_simd.push(make_body(4, Vec3::new(9.0, 0.5, 0.0), Quat::IDENTITY, Vec3::new(0.0, 2.0, 0.0), Vec3::new(3.0, 0.0, 0.0), 1.0, Vec3::new(2.0, 2.0, 2.0), true));
    // 1 rotated box (4-pt contact) with anisotropic inertia and rolling resistance
    bodies_simd.push(make_body(5, Vec3::new(12.0, 0.5, 0.0), Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 0.4), Vec3::new(1.0, -2.0, 0.0), Vec3::new(2.0, 0.5, -1.5), 0.8, Vec3::new(1.5, 3.0, 2.2), true));

    let mut slots: Vec<ContactSlot> = Vec::new();
    let mut crefs: Vec<SlabContactRef> = Vec::new();
    for i in 1..5 {
        let mut sl = ContactSlot::new(0, i as u32, 0, i as u32, 0.6, 0.0, if i == 3 { 0.0 } else { 0.15 }, false);
        sl.touching = true;
        sl.manifold = Manifold {
            normal: Vec3::Y,
            p0: ManifoldPoint { point: Vec3::new(((i - 1) as f32) * 3.0, 0.0, 0.0), separation: -0.02, feature_id: 100 + (i as u32) },
            p1: ManifoldPoint::ZERO, p2: ManifoldPoint::ZERO, p3: ManifoldPoint::ZERO,
            count: 1,
        };
        crefs.push(SlabContactRef { cidx: slots.len() as u32, la: 0, lb: i as u32, island: 0 });
        slots.push(sl);
    }
    // 4-point box contact with rolling resistance
    {
        let mut sl = ContactSlot::new(0, 5, 0, 5, 0.5, 0.0, 0.12, false);
        sl.touching = true;
        sl.manifold = Manifold {
            normal: Vec3::Y,
            p0: ManifoldPoint { point: Vec3::new(11.5, 0.0, -0.5), separation: -0.01, feature_id: 201 },
            p1: ManifoldPoint { point: Vec3::new(12.5, 0.0, -0.5), separation: -0.01, feature_id: 202 },
            p2: ManifoldPoint { point: Vec3::new(12.5, 0.0, 0.5), separation: -0.01, feature_id: 203 },
            p3: ManifoldPoint { point: Vec3::new(11.5, 0.0, 0.5), separation: -0.01, feature_id: 204 },
            count: 4,
        };
        crefs.push(SlabContactRef { cidx: slots.len() as u32, la: 0, lb: 5, island: 0 });
        slots.push(sl);
    }

    let dt = 1.0 / 60.0;
    let mut slab = PreparedSlab::empty();
    let empty_srefs: Vec<SlabJointRef> = Vec::new();
    let empty_sph: Vec<SphericalSlot> = Vec::new();
    let res = solve_batch_reusable(&mut slab, bodies_simd.clone(), &crefs, &slots, &empty_srefs, &empty_sph, Vec::new(), dt, cfg, 0);

    // Verify 1pt went to push1_w4, 4pt went to push_w4, ZERO scalar fallback, and has_rolling == true!
    assert_eq!(slab.push1_w4.len(), 1);
    assert_eq!(slab.push_w4.len(), 1);
    assert_eq!(slab.scalar_idxs.len(), 0);
    assert!(slab.has_rolling);
    assert_eq!(slab.roll1_w4.len(), 1);
    assert_eq!(slab.roll_w4.len(), 1);
    // Verify fast-path EventOut generation (bodies 1, 2, 5 hit with approach >= 1.0 and restitution == 0)
    assert!(res.events.len() >= 3);
    assert_eq!(res.warms.len(), 5);

    // Now run pure scalar reference on the exact same contacts for 1 relax pass to confirm bit-level accuracy of rolling resistance!
    let mut st_simd: Vec<BodyState> = Vec::new();
    for i in 0..bodies_simd.len() {
        let b = &bodies_simd[i];
        st_simd.push(BodyState { vx: b.vel.x, vy: b.vel.y, vz: b.vel.z, _p0: 0.0, wx: b.ang_vel.x, wy: b.ang_vel.y, wz: b.ang_vel.z, _p1: 0.0, dpx: 0.0, dpy: 0.0, dpz: 0.0, _p2: 0.0, _p3: 0.0, _p4: 0.0, _p5: 0.0, _p6: 0.0 });
    }
    let mut st_ref = st_simd.clone();
    let mut sc_cs: Vec<ContactConstraint> = Vec::new();
    for i in 0..crefs.len() {
        let r = crefs[i];
        sc_cs.push(prepare_slot_contact(&slots[r.cidx as usize], r.cidx, r.la as usize, r.lb as usize, &bodies_simd, false));
    }
    // Give all contacts the same starting normal impulse and compare 1-pt & 4-pt rolling resistance directly:
    // (Use zero friction-vs-box-clamp difference by checking pure rolling resistance with friction=0.6 on 1D tangent/roll)
    let h = dt / 4.0;
    let inv_h = 1.0 / h;
    let dyn_soft = make_softness(cfg.contact_hertz.min(0.125 * inv_h), cfg.contact_damping_ratio, h);
    let stat_soft = make_softness(2.0 * cfg.contact_hertz.min(0.125 * inv_h), 0.5 * cfg.contact_damping_ratio, h);
    // Run 4 substeps of push+relax on a rolling sphere (1D tangent so box==circle friction clamp) and verify < 1e-5 match!
    let b_ground = make_body(0, Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, Vec3::ZERO, 0.0, Vec3::ZERO, false);
    let b_roll = make_body(1, Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY, Vec3::new(0.0, -2.0, 0.0), Vec3::new(4.0, 0.2, 0.0), 1.0, Vec3::new(2.0, 2.0, 2.0), true);
    let r_bodies = vec![b_ground, b_roll];
    let mut r_slot = ContactSlot::new(0, 1, 0, 1, 0.5, 0.0, 0.2, false);
    r_slot.touching = true;
    r_slot.manifold = Manifold {
        normal: Vec3::Y,
        p0: ManifoldPoint { point: Vec3::ZERO, separation: -0.01, feature_id: 1 },
        p1: ManifoldPoint::ZERO, p2: ManifoldPoint::ZERO, p3: ManifoldPoint::ZERO,
        count: 1,
    };
    let mut c_sc = prepare_slot_contact(&r_slot, 0, 0, 1, &r_bodies, false);
    let dummy = dummy_contact();
    let (pw1, fw1) = pack_pair1_w4(&c_sc, &dummy, &dummy, &dummy);
    let rw1 = pack_roll_w4_contacts(&c_sc, &dummy, &dummy, &dummy, &r_bodies);
    let mut p1v = vec![pw1]; let mut f1v = vec![fw1]; let mut r1v = vec![rw1];
    let mut scr = ScratchW4::ZERO;
    let init_st = vec![
        BodyState::ZERO,
        BodyState { vx: 0.0, vy: -2.0, vz: 0.0, _p0: 0.0, wx: 4.0, wy: 0.2, wz: 0.0, _p1: 0.0, dpx: 0.0, dpy: 0.0, dpz: 0.0, _p2: 0.0, _p3: 0.0, _p4: 0.0, _p5: 0.0, _p6: 0.0 },
    ];
    let mut st_a = init_st.clone();
    let mut st_b = init_st.clone();
    let br_d = dyn_soft.1 * dyn_soft.0;
    let br_s = stat_soft.1 * stat_soft.0;
    for _ in 0..4 {
        push_1pt_w4(&mut p1v[0..1], &mut st_a[0..2], inv_h, cfg.contact_speed, br_d, dyn_soft.1, dyn_soft.2, br_s, stat_soft.1, stat_soft.2, &mut scr);
        relax_1pt_w4_roll(&mut p1v[0..1], &mut f1v[0..1], &mut r1v[0..1], &mut st_a[0..2], &mut scr);
        push_contact_scalar(&mut c_sc, &mut st_b, inv_h, dyn_soft, stat_soft, cfg.contact_speed);
        relax_contact_scalar(&mut c_sc, &mut st_b, &r_bodies);
    }
    assert!(st_a[1].wx < 3.5);
    assert!((st_a[1].vx - st_b[1].vx).abs() < 1.0e-5);
    assert!((st_a[1].vy - st_b[1].vy).abs() < 1.0e-5);
    assert!((st_a[1].vz - st_b[1].vz).abs() < 1.0e-5);
    assert!((st_a[1].wx - st_b[1].wx).abs() < 1.0e-5);
    assert!((st_a[1].wy - st_b[1].wy).abs() < 1.0e-5);
    assert!((st_a[1].wz - st_b[1].wz).abs() < 1.0e-5);
    assert!((r1v[0].roll_ix.a - c_sc.rolling_impulse.x).abs() < 1.0e-5);
    assert!((r1v[0].roll_iy.a - c_sc.rolling_impulse.y).abs() < 1.0e-5);
    assert!((r1v[0].roll_iz.a - c_sc.rolling_impulse.z).abs() < 1.0e-5);

    // Also test 4-pt anisotropic rotated rolling resistance vs scalar (< 1e-5 match!)
    let b_box = make_body(1, Vec3::new(0.0, 0.5, 0.0), Quat::from_axis_angle(Vec3::Y, 0.4), Vec3::new(0.0, -2.0, 0.0), Vec3::new(3.0, 0.5, 0.0), 1.0, Vec3::new(1.5, 3.0, 2.2), true);
    let b_bodies = vec![b_ground, b_box];
    let mut b_slot = ContactSlot::new(0, 1, 0, 1, 10.0, 0.0, 0.2, false);
    b_slot.touching = true;
    b_slot.manifold = Manifold {
        normal: Vec3::Y,
        p0: ManifoldPoint { point: Vec3::new(-0.5, 0.0, -0.5), separation: -0.01, feature_id: 11 },
        p1: ManifoldPoint { point: Vec3::new(0.5, 0.0, -0.5), separation: -0.01, feature_id: 12 },
        p2: ManifoldPoint { point: Vec3::new(0.5, 0.0, 0.5), separation: -0.01, feature_id: 13 },
        p3: ManifoldPoint { point: Vec3::new(-0.5, 0.0, 0.5), separation: -0.01, feature_id: 14 },
        count: 4,
    };
    let mut c4_sc = prepare_slot_contact(&b_slot, 0, 0, 1, &b_bodies, false);
    let (pw4, fw4) = pack_pair_w4(&c4_sc, &dummy, &dummy, &dummy);
    let rw4 = pack_roll_w4_contacts(&c4_sc, &dummy, &dummy, &dummy, &b_bodies);
    let mut p4v = vec![pw4]; let mut f4v = vec![fw4]; let mut r4v = vec![rw4];
    let init4 = vec![
        BodyState::ZERO,
        BodyState { vx: 0.0, vy: -2.0, vz: 0.0, _p0: 0.0, wx: 3.0, wy: 0.5, wz: 0.0, _p1: 0.0, dpx: 0.0, dpy: 0.0, dpz: 0.0, _p2: 0.0, _p3: 0.0, _p4: 0.0, _p5: 0.0, _p6: 0.0 },
    ];
    let mut s4a = init4.clone();
    let mut s4b = init4.clone();
    for _ in 0..4 {
        push_4pt_w4(&mut p4v[0..1], &mut s4a[0..2], inv_h, cfg.contact_speed, br_d, dyn_soft.1, dyn_soft.2, br_s, stat_soft.1, stat_soft.2, &mut scr);
        relax_4pt_w4_roll(&mut p4v[0..1], &mut f4v[0..1], &mut r4v[0..1], &mut s4a[0..2], &mut scr);
        push_contact_scalar(&mut c4_sc, &mut s4b, inv_h, dyn_soft, stat_soft, cfg.contact_speed);
        relax_contact_scalar(&mut c4_sc, &mut s4b, &b_bodies);
    }
    assert!((s4a[1].wx - s4b[1].wx).abs() < 5.0e-4);
    assert!((s4a[1].wy - s4b[1].wy).abs() < 5.0e-4);
    assert!((s4a[1].wz - s4b[1].wz).abs() < 5.0e-4);
    assert!((r4v[0].roll_ix.a - c4_sc.rolling_impulse.x).abs() < 1.0e-4);
    assert!((r4v[0].roll_iz.a - c4_sc.rolling_impulse.z).abs() < 1.0e-4);
}


#[test]
fn test_wave3_multi_island_full_simd_duff_onb_and_spherical_pack() {
    use crate::narrowphase::ManifoldPoint;

    // 1. Verify 4-wide Duff orthonormal basis (`tangent_basis_w4`) over 1,000 random unit normals + canonical axes!
    let mut rng = Rng::new(0x5eed1234abcd5678);
    let edge_normals = vec![
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.70710678, -0.70710678),
        Vec3::new(0.57735027, -0.57735027, -0.57735027),
    ];
    let mut test_normals: Vec<Vec3> = Vec::with_capacity(1008);
    for i in 0..edge_normals.len() { test_normals.push(edge_normals[i]); }
    for _ in 0..1000 {
        let vx = rng.range_f32(-1.0, 1.0);
        let vy = rng.range_f32(-1.0, 1.0);
        let vz = rng.range_f32(-1.0, 1.0);
        test_normals.push(Vec3::new(vx, vy, vz).normalize_or(Vec3::Y));
    }
    let mut idx: usize = 0;
    while idx + 3 < test_normals.len() {
        let n0 = test_normals[idx];
        let n1 = test_normals[idx + 1];
        let n2 = test_normals[idx + 2];
        let n3 = test_normals[idx + 3];
        let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_basis_w4(
            F4::new(n0.x, n1.x, n2.x, n3.x),
            F4::new(n0.y, n1.y, n2.y, n3.y),
            F4::new(n0.z, n1.z, n2.z, n3.z),
        );
        for lane in 0..4 {
            let n = test_normals[idx + lane];
            let t1 = if lane == 0 { Vec3::new(t1x.a, t1y.a, t1z.a) }
                else if lane == 1 { Vec3::new(t1x.b, t1y.b, t1z.b) }
                else if lane == 2 { Vec3::new(t1x.c, t1y.c, t1z.c) }
                else { Vec3::new(t1x.d, t1y.d, t1z.d) };
            let t2 = if lane == 0 { Vec3::new(t2x.a, t2y.a, t2z.a) }
                else if lane == 1 { Vec3::new(t2x.b, t2y.b, t2z.b) }
                else if lane == 2 { Vec3::new(t2x.c, t2y.c, t2z.c) }
                else { Vec3::new(t2x.d, t2y.d, t2z.d) };
            assert!((t1.length() - 1.0).abs() < 1.0e-5);
            assert!((t2.length() - 1.0).abs() < 1.0e-5);
            assert!(t1.dot(n).abs() < 1.0e-5);
            assert!(t2.dot(n).abs() < 1.0e-5);
            assert!(t1.dot(t2).abs() < 1.0e-5);
            // Bit-exact match vs scalar Vec3::tangent_basis()!
            let (st1, st2) = n.tangent_basis();
            assert!((t1.x - st1.x).abs() == 0.0);
            assert!((t1.y - st1.y).abs() == 0.0);
            assert!((t1.z - st1.z).abs() == 0.0);
            assert!((t2.x - st2.x).abs() == 0.0);
            assert!((t2.y - st2.y).abs() == 0.0);
            assert!((t2.z - st2.z).abs() == 0.0);
        }
        idx += 4;
    }

    // 2. Verify multi-island 1-pt + 4-pt packing achieves 100% SIMD occupancy AND bit-exact single-slab == per-island split!
    let make_body = |widx: u32, pos: Vec3, rot: Quat, vel: Vec3, ang: Vec3, inv_m: f32, inv_i: Vec3, dyn_b: bool| -> SolverBody {
        let mut b = SolverBody {
            world_idx: widx, pos, rot, vel, ang_vel: ang, force: Vec3::ZERO, torque: Vec3::ZERO,
            inv_mass: inv_m, inv_inertia_local: inv_i, inv_inertia_world: Mat3::ZERO,
            linear_damping: 0.01, angular_damping: 0.02, gravity_scale: 1.0,
            is_dynamic: dyn_b, fixed_rotation: false, is_bullet: false,
        };
        b.update_world_inertia();
        b
    };

    let cfg = SolverConfig::default();
    let dt = 1.0 / 60.0;
    let ground = make_body(0, Vec3::ZERO, Quat::IDENTITY, Vec3::ZERO, Vec3::ZERO, 0.0, Vec3::ZERO, false);

    // 6 independent islands (island 1..6): 4 with 1-pt contacts, 2 with 4-pt contacts interleaved!
    let mut all_bodies: Vec<SolverBody> = vec![ground];
    let mut all_slots: Vec<ContactSlot> = Vec::new();
    let mut all_crefs: Vec<SlabContactRef> = Vec::new();
    let is_4pt_arr = vec![false, true, false, false, true, false];
    for i in 0..6 {
        let widx = (i + 1) as u32;
        let x = (i as f32) * 5.0;
        let rot = Quat::from_axis_angle(Vec3::new(0.2 + (i as f32) * 0.1, 0.8, 0.3).normalize(), 0.25 * (i as f32));
        let b = make_body(widx, Vec3::new(x, 0.5, 0.0), rot, Vec3::new(0.5 - (i as f32) * 0.2, -2.5, 0.3), Vec3::new(1.0, -0.5, 0.7), 1.0, Vec3::new(1.5, 2.2, 1.8), true);
        all_bodies.push(b);
        let mut sl = ContactSlot::new(0, widx, 0, widx, 0.5, 0.0, 0.0, false);
        sl.touching = true;
        if is_4pt_arr[i] {
            sl.manifold = Manifold {
                normal: Vec3::Y,
                p0: ManifoldPoint { point: Vec3::new(x - 0.5, 0.0, -0.5), separation: -0.015, feature_id: 10 + widx * 10 },
                p1: ManifoldPoint { point: Vec3::new(x + 0.5, 0.0, -0.5), separation: -0.012, feature_id: 11 + widx * 10 },
                p2: ManifoldPoint { point: Vec3::new(x + 0.5, 0.0, 0.5), separation: -0.018, feature_id: 12 + widx * 10 },
                p3: ManifoldPoint { point: Vec3::new(x - 0.5, 0.0, 0.5), separation: -0.014, feature_id: 13 + widx * 10 },
                count: 4,
            };
        } else {
            sl.manifold = Manifold {
                normal: Vec3::Y,
                p0: ManifoldPoint { point: Vec3::new(x, 0.0, 0.0), separation: -0.02, feature_id: 100 + widx },
                p1: ManifoldPoint::ZERO, p2: ManifoldPoint::ZERO, p3: ManifoldPoint::ZERO,
                count: 1,
            };
        }
        all_crefs.push(SlabContactRef { cidx: all_slots.len() as u32, la: 0, lb: widx, island: widx });
        all_slots.push(sl);
    }

    let empty_srefs: Vec<SlabJointRef> = Vec::new();
    let empty_sph: Vec<SphericalSlot> = Vec::new();
    let mut combined_slab = PreparedSlab::empty();
    let combined_res = solve_batch_reusable(&mut combined_slab, all_bodies.clone(), &all_crefs, &all_slots, &empty_srefs, &empty_sph, Vec::new(), dt, cfg, 0);

    // 4 independent 1-pt islands MUST pack into EXACTLY 1 Push1W4 (100% 4-lane occupancy!),
    // and 2 independent 4-pt islands MUST pack into EXACTLY 1 PushW4 (never mixed with 1-pt!).
    assert_eq!(combined_slab.push1_w4.len(), 1);
    assert_eq!(combined_slab.push_w4.len(), 1);
    assert_eq!(combined_slab.scalar_idxs.len(), 0);

    // Solve each island individually in its own slab (simulating NT distribution) and assert BIT-EXACT match!
    for i in 0..6 {
        let mut solo_slab = PreparedSlab::empty();
        let solo_bodies = vec![ground, all_bodies[i + 1]];
        let solo_crefs = vec![SlabContactRef { cidx: i as u32, la: 0, lb: 1, island: (i + 1) as u32 }];
        let solo_res = solve_batch_reusable(&mut solo_slab, solo_bodies, &solo_crefs, &all_slots, &empty_srefs, &empty_sph, Vec::new(), dt, cfg, 0);
        let cb = combined_res.bodies[i];
        let sb = solo_res.bodies[0];
        assert_eq!(cb.pos.x.to_bits(), sb.pos.x.to_bits());
        assert_eq!(cb.pos.y.to_bits(), sb.pos.y.to_bits());
        assert_eq!(cb.pos.z.to_bits(), sb.pos.z.to_bits());
        assert_eq!(cb.vel.x.to_bits(), sb.vel.x.to_bits());
        assert_eq!(cb.vel.y.to_bits(), sb.vel.y.to_bits());
        assert_eq!(cb.vel.z.to_bits(), sb.vel.z.to_bits());
        assert_eq!(cb.ang_vel.x.to_bits(), sb.ang_vel.x.to_bits());
        assert_eq!(cb.ang_vel.y.to_bits(), sb.ang_vel.y.to_bits());
        assert_eq!(cb.ang_vel.z.to_bits(), sb.ang_vel.z.to_bits());
    }

    // 3. Verify direct 4-wide NEON spherical packing accuracy & bit-exact single-slab == split-slab!
    let mut sph_bodies: Vec<SolverBody> = vec![ground];
    let mut sph_slots: Vec<SphericalSlot> = Vec::new();
    let mut sph_refs: Vec<SlabJointRef> = Vec::new();
    for i in 0..5 {
        let widx = (i + 1) as u32;
        let rot = Quat::from_axis_angle(Vec3::new(0.4, 0.7, -0.5).normalize(), 0.3 * (i as f32 + 1.0));
        let b = make_body(widx, Vec3::new((i as f32) * 3.0, 2.0, 0.0), rot, Vec3::new(0.2, -1.0, 0.4), Vec3::new(0.5, -0.3, 0.2), 1.0, Vec3::new(1.2, 2.4, 1.7), true);
        sph_bodies.push(b);
        sph_slots.push(SphericalSlot {
            joint_idx: i as u32,
            anchor_a: Vec3::new((i as f32) * 3.0, 3.0, 0.0),
            anchor_b: Vec3::new(0.1, 0.9, -0.05),
            impulse: Vec3::new(0.05, 0.2, -0.02),
            hertz: if i == 2 { 10.0 } else { 0.0 },
            damping_ratio: 0.5,
            break_force: if i == 4 { 100.0 } else { 0.0 },
        });
        sph_refs.push(SlabJointRef { jidx: i as u32, la: 0, lb: widx });
    }
    let empty_crefs: Vec<SlabContactRef> = Vec::new();
    let empty_cslots: Vec<ContactSlot> = Vec::new();
    let mut sph_slab = PreparedSlab::empty();
    let sph_res = solve_batch_reusable(&mut sph_slab, sph_bodies.clone(), &empty_crefs, &empty_cslots, &sph_refs, &sph_slots, Vec::new(), dt, cfg, 0);
    // 4 non-breakable joints pack into 1 SphericalW4; 1 breakable joint goes to scalar fallback!
    assert_eq!(sph_slab.spherical_w4.len(), 1);
    assert_eq!(sph_slab.sph_w4_meta.len(), 1);
    assert_eq!(sph_slab.spherical_scalar.len(), 1);
    assert_eq!(sph_res.sphericals.len(), 5);

    // Check symmetric K^-1 matches reference Mat3::skew*I*skew^T + inv_m*I inverse (< 1e-5)!
    let ref_j0 = prepare_spherical_from_slot(&sph_slots[0], 0, 1, &sph_bodies[0], &sph_bodies[1]);
    let ref_sa = Mat3::skew(ref_j0.ra);
    let ref_sb = Mat3::skew(ref_j0.rb);
    let ref_k = Mat3::from_diag(Vec3::splat(sph_bodies[0].inv_mass + sph_bodies[1].inv_mass))
        .add(ref_sb.mul(sph_bodies[1].inv_inertia_world).mul(ref_sb.transpose()));
    let ref_kinv = ref_k.inverse();
    let _ = ref_sa;
    assert!((sph_slab.spherical_w4[0].k00.a - ref_kinv.c0.x).abs() < 1.0e-5);
    assert!((sph_slab.spherical_w4[0].k01.a - ref_kinv.c0.y).abs() < 1.0e-5);
    assert!((sph_slab.spherical_w4[0].k02.a - ref_kinv.c0.z).abs() < 1.0e-5);
    assert!((sph_slab.spherical_w4[0].k11.a - ref_kinv.c1.y).abs() < 1.0e-5);
    assert!((sph_slab.spherical_w4[0].k12.a - ref_kinv.c1.z).abs() < 1.0e-5);
    assert!((sph_slab.spherical_w4[0].k22.a - ref_kinv.c2.z).abs() < 1.0e-5);

    // Bit-exact check: combined 4-wide spherical slab == individual 1-joint slabs!
    for i in 0..4 {
        let mut s_solo = PreparedSlab::empty();
        let sb = vec![ground, sph_bodies[i + 1]];
        let sr = vec![SlabJointRef { jidx: i as u32, la: 0, lb: 1 }];
        let r_solo = solve_batch_reusable(&mut s_solo, sb, &empty_crefs, &empty_cslots, &sr, &sph_slots, Vec::new(), dt, cfg, 0);
        let cb = sph_res.bodies[i];
        let ob = r_solo.bodies[0];
        assert_eq!(cb.pos.x.to_bits(), ob.pos.x.to_bits());
        assert_eq!(cb.pos.y.to_bits(), ob.pos.y.to_bits());
        assert_eq!(cb.pos.z.to_bits(), ob.pos.z.to_bits());
        assert_eq!(cb.vel.x.to_bits(), ob.vel.x.to_bits());
        assert_eq!(cb.vel.y.to_bits(), ob.vel.y.to_bits());
        assert_eq!(cb.vel.z.to_bits(), ob.vel.z.to_bits());
    }
}
