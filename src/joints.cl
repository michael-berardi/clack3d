// Clack3D — Complete 14-Type Constraint Joint Suite with Soft-Step Springs, Limits, Motors,
// Impulse Readback, and Automatic Breakable Force/Torque Thresholds.

use crate::handle::{BodyId, JointId};
use crate::math::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JointKind {
    Distance,
    Revolute,
    Prismatic,
    Weld,
    Spherical,
    ConeTwist,
    Motor,
    Wheel,
    Tire,
    Parallel,
    Filter,
    MotionLock,
    Pogo,
    Mover,
}

#[derive(Clone, Copy, Debug)]
pub struct JointDef {
    pub kind: JointKind,
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub local_axis_a: Vec3,
    pub local_axis_b: Vec3,
    pub reference_rot: Quat,
    pub collide_connected: bool,

    // Distance / Prismatic / Wheel / Pogo linear parameters
    pub rest_length: f32,
    pub min_limit: f32,
    pub max_limit: f32,
    pub enable_limit: bool,

    // ConeTwist limits
    pub swing_limit: f32,
    pub twist_limit: f32,

    // Motor parameters
    pub enable_motor: bool,
    pub motor_speed: f32,
    pub max_motor_force: f32,
    pub max_motor_torque: f32,

    // Soft-Step spring parameters (0 = rigid)
    pub hertz: f32,
    pub damping_ratio: f32,

    // MotionLock bitmask (bits 0..2 = lock X/Y/Z linear, bits 3..5 = lock X/Y/Z angular)
    pub lock_mask: u8,

    // Breakable threshold (N); <= 0 means unbreakable
    pub break_force: f32,
    pub user_tag: i64,
}

impl JointDef {
    pub fn base(kind: JointKind, body_a: BodyId, body_b: BodyId) -> JointDef {
        JointDef {
            kind,
            body_a,
            body_b,
            local_anchor_a: Vec3::ZERO,
            local_anchor_b: Vec3::ZERO,
            local_axis_a: Vec3::Y,
            local_axis_b: Vec3::Y,
            reference_rot: Quat::IDENTITY,
            collide_connected: false,
            rest_length: 0.0,
            min_limit: 0.0,
            max_limit: 0.0,
            enable_limit: false,
            swing_limit: PI * 0.25,
            twist_limit: PI * 0.25,
            enable_motor: false,
            motor_speed: 0.0,
            max_motor_force: 0.0,
            max_motor_torque: 0.0,
            hertz: 0.0,
            damping_ratio: 1.0,
            lock_mask: 0,
            break_force: 0.0,
            user_tag: 0,
        }
    }

    pub fn distance(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3, length: f32) -> JointDef {
        let mut d = JointDef::base(JointKind::Distance, body_a, body_b);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d.rest_length = length;
        d
    }

    pub fn revolute(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3, axis: Vec3) -> JointDef {
        let mut d = JointDef::base(JointKind::Revolute, body_a, body_b);
        let ax = axis.normalize_or(Vec3::Y);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d.local_axis_a = ax;
        d.local_axis_b = ax;
        d
    }

    pub fn prismatic(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3, axis: Vec3) -> JointDef {
        let mut d = JointDef::base(JointKind::Prismatic, body_a, body_b);
        let ax = axis.normalize_or(Vec3::Y);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d.local_axis_a = ax;
        d.local_axis_b = ax;
        d
    }

    pub fn weld(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3) -> JointDef {
        let mut d = JointDef::base(JointKind::Weld, body_a, body_b);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d
    }

    pub fn spherical(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3) -> JointDef {
        let mut d = JointDef::base(JointKind::Spherical, body_a, body_b);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d
    }

    pub fn cone_twist(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3, axis: Vec3, swing_rad: f32, twist_rad: f32) -> JointDef {
        let mut d = JointDef::base(JointKind::ConeTwist, body_a, body_b);
        let ax = axis.normalize_or(Vec3::Y);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d.local_axis_a = ax;
        d.local_axis_b = ax;
        d.swing_limit = swing_rad;
        d.twist_limit = twist_rad;
        d.enable_limit = true;
        d
    }

    pub fn wheel(body_a: BodyId, body_b: BodyId, anchor_a: Vec3, anchor_b: Vec3, susp_axis: Vec3, hertz: f32, damping: f32) -> JointDef {
        let mut d = JointDef::base(JointKind::Wheel, body_a, body_b);
        let ax = susp_axis.normalize_or(Vec3::Y);
        d.local_anchor_a = anchor_a;
        d.local_anchor_b = anchor_b;
        d.local_axis_a = ax;
        d.local_axis_b = Vec3::X;
        d.hertz = hertz;
        d.damping_ratio = damping;
        d
    }
}

#[derive(Clone, Debug)]
pub struct Joint {
    pub id: JointId,
    pub alive: bool,
    pub body_a: usize,
    pub body_b: usize,
    pub def: JointDef,
    pub linear_impulse: Vec3,
    pub angular_impulse: Vec3,
    pub motor_impulse: f32,
    pub last_force: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct JointBreakEvent {
    pub joint: JointId,
    pub body_a: BodyId,
    pub body_b: BodyId,
    pub force: f32,
    pub user_tag: i64,
}

/// Compute Soft-Step spring parameters (bias_rate, mass_scale, impulse_scale) matching Erin Catto's Soft Step math.
pub fn make_softness(hertz: f32, damping_ratio: f32, h: f32) -> (f32, f32, f32) {
    if hertz <= 0.0 {
        return (0.0, 1.0, 0.0);
    }
    let omega = TAU * hertz;
    let a1 = 2.0 * damping_ratio + h * omega;
    let a2 = h * omega * a1;
    let a3 = 1.0 / (1.0 + a2);
    (omega / a1, a2 * a3, a3)
}

/// Apply a linear constraint impulse along unit `axis` at offsets `ra`, `rb` for bodies (a, b).
pub fn solve_linear_row(
    axis: Vec3,
    ra: Vec3,
    rb: Vec3,
    error: f32,
    inv_h: f32,
    bias_rate: f32,
    mass_scale: f32,
    impulse_scale: f32,
    min_imp: f32,
    max_imp: f32,
    accum: &mut f32,
    inv_ma: f32,
    inv_ia: Mat3,
    va: &mut Vec3,
    wa: &mut Vec3,
    inv_mb: f32,
    inv_ib: Mat3,
    vb: &mut Vec3,
    wb: &mut Vec3,
) -> f32 {
    let rxa = ra.cross(axis);
    let rxb = rb.cross(axis);
    let ira = inv_ia.mul_vec(rxa);
    let irb = inv_ib.mul_vec(rxb);
    let k = inv_ma + inv_mb + rxa.dot(ira) + rxb.dot(irb);
    if k <= 1.0e-12 { return 0.0; }
    let eff_m = 1.0 / k;

    let va0 = *va;
    let wa0 = *wa;
    let vb0 = *vb;
    let wb0 = *wb;
    let v_rel = vb0.add(wb0.cross(rb)).sub(va0.add(wa0.cross(ra)));
    let vn = v_rel.dot(axis);
    let bias = if bias_rate > 0.0 {
        mass_scale * bias_rate * error
    } else {
        0.2 * inv_h * error
    };
    let mut dj = -eff_m * (mass_scale * vn + bias) - impulse_scale * (*accum);
    let old = *accum;
    let next = (old + dj).clamp(min_imp, max_imp);
    dj = next - old;
    *accum = next;

    let p = axis.mul(dj);
    *va = va0.sub(p.mul(inv_ma));
    *wa = wa0.sub(ira.mul(dj));
    *vb = vb0.add(p.mul(inv_mb));
    *wb = wb0.add(irb.mul(dj));
    dj
}

/// Apply an angular constraint impulse along unit `axis` between bodies (a, b).
pub fn solve_angular_row(
    axis: Vec3,
    ang_error: f32,
    target_w: f32,
    inv_h: f32,
    bias_rate: f32,
    mass_scale: f32,
    impulse_scale: f32,
    min_imp: f32,
    max_imp: f32,
    accum: &mut f32,
    inv_ia: Mat3,
    wa: &mut Vec3,
    inv_ib: Mat3,
    wb: &mut Vec3,
) -> f32 {
    let ia = inv_ia.mul_vec(axis);
    let ib = inv_ib.mul_vec(axis);
    let k = axis.dot(ia) + axis.dot(ib);
    if k <= 1.0e-12 { return 0.0; }
    let eff_m = 1.0 / k;

    let wa0 = *wa;
    let wb0 = *wb;
    let w_rel = wb0.sub(wa0).dot(axis) - target_w;
    let bias = if bias_rate > 0.0 {
        mass_scale * bias_rate * ang_error
    } else {
        0.2 * inv_h * ang_error
    };
    let mut dj = -eff_m * (mass_scale * w_rel + bias) - impulse_scale * (*accum);
    let old = *accum;
    let next = (old + dj).clamp(min_imp, max_imp);
    dj = next - old;
    *accum = next;

    *wa = wa0.sub(ia.mul(dj));
    *wb = wb0.add(ib.mul(dj));
    dj
}
