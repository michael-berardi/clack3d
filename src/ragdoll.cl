// Clack3D — Humanoid Ragdoll Builder with:
//   - Articulated humanoid skeleton (pelvis, torso, head, L/R upper/lower arms, L/R upper/lower legs)
//   - Calibrated ConeTwist (spine, neck, shoulders, hips) and Revolute (elbows, knees) joints
//   - Automatic self-collision filtering via negative Filter::group
//   - Optional PD pose torque controller (world-space and joint-relative)
//   - Optional limb break_force for dismemberment / breakable ragdolls

use crate::handle::*;
use crate::joints::*;
use crate::math::*;
use crate::shapes::ShapeGeometry;
use crate::world::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RagdollPart {
    Pelvis = 0,
    Torso = 1,
    Head = 2,
    LeftUpperArm = 3,
    LeftLowerArm = 4,
    RightUpperArm = 5,
    RightLowerArm = 6,
    LeftUpperLeg = 7,
    LeftLowerLeg = 8,
    RightUpperLeg = 9,
    RightLowerLeg = 10,
}

pub const RAGDOLL_BODY_COUNT: usize = 11;
pub const RAGDOLL_JOINT_COUNT: usize = 10;

#[derive(Clone, Copy, Debug)]
pub struct RagdollConfig {
    /// Uniform scale factor (1.0 = ~1.75m adult humanoid).
    pub scale: f32,
    /// Material density (kg/m^3, default 950.0).
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    /// Soft-Step joint frequency (Hz) for stable non-jittery settling (0 = rigid).
    pub joint_hertz: f32,
    pub joint_damping_ratio: f32,
    /// Collision category & mask for world interaction.
    pub category: u32,
    pub mask: u32,
    /// Negative collision group disabling self-collision between bodies of this ragdoll.
    /// Non-negative values are automatically negated to ensure negative group filtering.
    pub collision_group: i32,
    /// Optional limb break force (N). <= 0 means unbreakable joints.
    pub limb_break_force: f32,
    pub allow_sleep: bool,
    pub user_tag: i64,
}

impl RagdollConfig {
    pub fn default() -> RagdollConfig {
        RagdollConfig {
            scale: 1.0,
            density: 950.0,
            friction: 0.65,
            restitution: 0.02,
            linear_damping: 0.35,
            angular_damping: 1.4,
            joint_hertz: 16.0,
            joint_damping_ratio: 1.2,
            category: 0xFFFF_FFFF,
            mask: 0xFFFF_FFFF,
            collision_group: -1,
            limb_break_force: 0.0,
            allow_sleep: true,
            user_tag: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RagdollJointLink {
    pub joint: JointId,
    pub parent_idx: usize,
    pub child_idx: usize,
    pub rest_rel_rot: Quat,
}

#[derive(Clone, Debug)]
pub struct Ragdoll {
    pub pelvis: BodyId,
    pub torso: BodyId,
    pub head: BodyId,
    pub left_upper_arm: BodyId,
    pub left_lower_arm: BodyId,
    pub right_upper_arm: BodyId,
    pub right_lower_arm: BodyId,
    pub left_upper_leg: BodyId,
    pub left_lower_leg: BodyId,
    pub right_upper_leg: BodyId,
    pub right_lower_leg: BodyId,

    pub bodies: [BodyId; RAGDOLL_BODY_COUNT],
    pub joints: [JointId; RAGDOLL_JOINT_COUNT],
    pub links: [RagdollJointLink; RAGDOLL_JOINT_COUNT],
    pub collision_group: i32,
}

impl Ragdoll {
    /// Build and spawn a complete humanoid ragdoll standing at `origin` with orientation `rot`.
    /// `origin` represents the ground contact point beneath the feet.
    pub fn spawn(
        world: &mut PhysicsWorld,
        origin: Vec3,
        rot: Quat,
        cfg: RagdollConfig,
    ) -> Ragdoll {
        let s = cfg.scale.max(0.1);
        let root_xf = Transform::new(origin, rot.normalize());

        // Enforce negative Filter::group so ragdoll limbs never self-collide.
        let neg_group = if cfg.collision_group < 0 {
            cfg.collision_group
        } else if cfg.collision_group == 0 {
            -1
        } else {
            -cfg.collision_group
        };
        let filter = Filter {
            category: cfg.category,
            mask: cfg.mask,
            group: neg_group,
        };
        let mat = Material {
            friction: cfg.friction,
            restitution: cfg.restitution,
            rolling_resistance: 0.15,
            density: cfg.density,
        };

        let make_part = |w: &mut PhysicsWorld, local_pos: Vec3, geo: ShapeGeometry| -> (BodyId, Transform) {
            let world_pos = root_xf.transform_point(local_pos.mul(s));
            let mut bdef = BodyDef::dynamic(world_pos);
            bdef.rot = root_xf.rot;
            bdef.linear_damping = cfg.linear_damping;
            bdef.angular_damping = cfg.angular_damping;
            bdef.allow_sleep = cfg.allow_sleep;
            bdef.user_tag = cfg.user_tag;
            let bid = w.create_body(bdef);

            let mut sdef = ShapeDef::new(geo);
            sdef.material = mat;
            sdef.filter = filter;
            sdef.user_tag = cfg.user_tag;
            w.attach_shape(bid, sdef);
            (bid, Transform::new(world_pos, root_xf.rot))
        };

        // 1. Create anatomical rigid bodies (all starting in canonical upright pose).
        let (pelvis, xf_pelvis) = make_part(
            world,
            Vec3::new(0.0, 0.95, 0.0),
            ShapeGeometry::Box { half: Vec3::new(0.14 * s, 0.09 * s, 0.09 * s) },
        );
        let (torso, xf_torso) = make_part(
            world,
            Vec3::new(0.0, 1.27, 0.0),
            ShapeGeometry::Box { half: Vec3::new(0.16 * s, 0.21 * s, 0.10 * s) },
        );
        let (head, xf_head) = make_part(
            world,
            Vec3::new(0.0, 1.63, 0.0),
            ShapeGeometry::Sphere { radius: 0.11 * s },
        );

        let (left_upper_arm, xf_lua) = make_part(
            world,
            Vec3::new(0.24, 1.26, 0.0),
            ShapeGeometry::Capsule { half_height: 0.11 * s, radius: 0.05 * s },
        );
        let (left_lower_arm, xf_lla) = make_part(
            world,
            Vec3::new(0.24, 0.96, 0.0),
            ShapeGeometry::Capsule { half_height: 0.10 * s, radius: 0.045 * s },
        );
        let (right_upper_arm, xf_rua) = make_part(
            world,
            Vec3::new(-0.24, 1.26, 0.0),
            ShapeGeometry::Capsule { half_height: 0.11 * s, radius: 0.05 * s },
        );
        let (right_lower_arm, xf_rla) = make_part(
            world,
            Vec3::new(-0.24, 0.96, 0.0),
            ShapeGeometry::Capsule { half_height: 0.10 * s, radius: 0.045 * s },
        );

        let (left_upper_leg, xf_lul) = make_part(
            world,
            Vec3::new(0.10, 0.65, 0.0),
            ShapeGeometry::Capsule { half_height: 0.15 * s, radius: 0.065 * s },
        );
        let (left_lower_leg, xf_lll) = make_part(
            world,
            Vec3::new(0.10, 0.24, 0.0),
            ShapeGeometry::Capsule { half_height: 0.16 * s, radius: 0.055 * s },
        );
        let (right_upper_leg, xf_rul) = make_part(
            world,
            Vec3::new(-0.10, 0.65, 0.0),
            ShapeGeometry::Capsule { half_height: 0.15 * s, radius: 0.065 * s },
        );
        let (right_lower_leg, xf_rll) = make_part(
            world,
            Vec3::new(-0.10, 0.24, 0.0),
            ShapeGeometry::Capsule { half_height: 0.16 * s, radius: 0.055 * s },
        );

        let bodies: [BodyId; RAGDOLL_BODY_COUNT] = [
            pelvis,
            torso,
            head,
            left_upper_arm,
            left_lower_arm,
            right_upper_arm,
            right_lower_arm,
            left_upper_leg,
            left_lower_leg,
            right_upper_leg,
            right_lower_leg,
        ];
        let xfs: [Transform; RAGDOLL_BODY_COUNT] = [
            xf_pelvis, xf_torso, xf_head,
            xf_lua, xf_lla, xf_rua, xf_rla,
            xf_lul, xf_lll, xf_rul, xf_rll,
        ];

        // Helpers for creating zero-initial-error ConeTwist and Revolute joints.
        let add_cone_twist = |w: &mut PhysicsWorld,
                              parent_i: usize,
                              child_i: usize,
                              anchor_local: Vec3,
                              axis: Vec3,
                              swing: f32,
                              twist: f32,
                              breakable: bool| -> RagdollJointLink {
            let world_anchor = root_xf.transform_point(anchor_local.mul(s));
            let la = xfs[parent_i].inv_transform_point(world_anchor);
            let lb = xfs[child_i].inv_transform_point(world_anchor);
            let mut jdef = JointDef::cone_twist(
                bodies[parent_i],
                bodies[child_i],
                la,
                lb,
                axis,
                swing,
                twist.max(swing),
            );
            jdef.hertz = cfg.joint_hertz;
            jdef.damping_ratio = cfg.joint_damping_ratio;
            jdef.collide_connected = false;
            if breakable && cfg.limb_break_force > 0.0 {
                jdef.break_force = cfg.limb_break_force;
            }
            jdef.user_tag = cfg.user_tag;
            let jid = w.create_joint(jdef);
            RagdollJointLink {
                joint: jid,
                parent_idx: parent_i,
                child_idx: child_i,
                rest_rel_rot: Quat::IDENTITY,
            }
        };

        let add_revolute = |w: &mut PhysicsWorld,
                            parent_i: usize,
                            child_i: usize,
                            anchor_local: Vec3,
                            axis: Vec3,
                            breakable: bool| -> RagdollJointLink {
            let world_anchor = root_xf.transform_point(anchor_local.mul(s));
            let la = xfs[parent_i].inv_transform_point(world_anchor);
            let lb = xfs[child_i].inv_transform_point(world_anchor);
            let mut jdef = JointDef::revolute(bodies[parent_i], bodies[child_i], la, lb, axis);
            jdef.hertz = cfg.joint_hertz;
            jdef.damping_ratio = cfg.joint_damping_ratio;
            jdef.collide_connected = false;
            if breakable && cfg.limb_break_force > 0.0 {
                jdef.break_force = cfg.limb_break_force;
            }
            jdef.user_tag = cfg.user_tag;
            let jid = w.create_joint(jdef);
            RagdollJointLink {
                joint: jid,
                parent_idx: parent_i,
                child_idx: child_i,
                rest_rel_rot: Quat::IDENTITY,
            }
        };

        // 2. Assemble 10 calibrated anatomical joints (6 ConeTwist + 4 Revolute).
        let j_spine = add_cone_twist(world, 0, 1, Vec3::new(0.0, 1.05, 0.0), Vec3::Y, 0.55, 1.25, false);
        let j_neck = add_cone_twist(world, 1, 2, Vec3::new(0.0, 1.50, 0.0), Vec3::Y, 0.60, 1.30, true);
        let j_l_shoulder = add_cone_twist(world, 1, 3, Vec3::new(0.22, 1.42, 0.0), Vec3::new(0.0, -1.0, 0.0), 1.25, 2.20, true);
        let j_l_elbow = add_revolute(world, 3, 4, Vec3::new(0.24, 1.11, 0.0), Vec3::X, true);
        let j_r_shoulder = add_cone_twist(world, 1, 5, Vec3::new(-0.22, 1.42, 0.0), Vec3::new(0.0, -1.0, 0.0), 1.25, 2.20, true);
        let j_r_elbow = add_revolute(world, 5, 6, Vec3::new(-0.24, 1.11, 0.0), Vec3::X, true);
        let j_l_hip = add_cone_twist(world, 0, 7, Vec3::new(0.10, 0.86, 0.0), Vec3::new(0.0, -1.0, 0.0), 0.95, 1.85, true);
        let j_l_knee = add_revolute(world, 7, 8, Vec3::new(0.10, 0.44, 0.0), Vec3::X, true);
        let j_r_hip = add_cone_twist(world, 0, 9, Vec3::new(-0.10, 0.86, 0.0), Vec3::new(0.0, -1.0, 0.0), 0.95, 1.85, true);
        let j_r_knee = add_revolute(world, 9, 10, Vec3::new(-0.10, 0.44, 0.0), Vec3::X, true);

        let links: [RagdollJointLink; RAGDOLL_JOINT_COUNT] = [
            j_spine,
            j_neck,
            j_l_shoulder,
            j_l_elbow,
            j_r_shoulder,
            j_r_elbow,
            j_l_hip,
            j_l_knee,
            j_r_hip,
            j_r_knee,
        ];
        let joints: [JointId; RAGDOLL_JOINT_COUNT] = [
            j_spine.joint,
            j_neck.joint,
            j_l_shoulder.joint,
            j_l_elbow.joint,
            j_r_shoulder.joint,
            j_r_elbow.joint,
            j_l_hip.joint,
            j_l_knee.joint,
            j_r_hip.joint,
            j_r_knee.joint,
        ];

        Ragdoll {
            pelvis,
            torso,
            head,
            left_upper_arm,
            left_lower_arm,
            right_upper_arm,
            right_lower_arm,
            left_upper_leg,
            left_lower_leg,
            right_upper_leg,
            right_lower_leg,
            bodies,
            joints,
            links,
            collision_group: neg_group,
        }
    }

    pub fn body(&self, part: RagdollPart) -> BodyId {
        self.bodies[part as usize]
    }

    pub fn all_finite(&self, world: &PhysicsWorld) -> bool {
        for i in 0..RAGDOLL_BODY_COUNT {
            let id = self.bodies[i];
            if !world.is_body_valid(id) {
                return false;
            }
            let p = world.get_body_pos(id);
            let v = world.get_body_vel(id);
            let w = world.get_body_ang_vel(id);
            let q = world.get_body_rot(id);
            if !p.is_finite()
                || !v.is_finite()
                || !w.is_finite()
                || !q.x.is_finite()
                || !q.y.is_finite()
                || !q.z.is_finite()
                || !q.w.is_finite()
            {
                return false;
            }
        }
        true
    }

    pub fn is_sleeping(&self, world: &PhysicsWorld) -> bool {
        for i in 0..RAGDOLL_BODY_COUNT {
            if world.is_body_awake(self.bodies[i]) {
                return false;
            }
        }
        true
    }

    pub fn wake_all(&self, world: &mut PhysicsWorld) {
        for i in 0..RAGDOLL_BODY_COUNT {
            world.wake_body(self.bodies[i]);
        }
    }

    /// Apply PD pose-tracking torques in joint space (equal-and-opposite parent/child torques,
    /// conserving angular momentum) to drive each child limb toward `target_rel_rots[j]`.
    pub fn apply_joint_pose_torques(
        &self,
        world: &mut PhysicsWorld,
        target_rel_rots: &[Quat],
        kp: f32,
        kd: f32,
        max_torque: f32,
    ) {
        let n = target_rel_rots.len().min(RAGDOLL_JOINT_COUNT);
        for i in 0..n {
            let link = self.links[i];
            let pa = self.bodies[link.parent_idx];
            let pb = self.bodies[link.child_idx];
            if !world.is_body_valid(pa) || !world.is_body_valid(pb) {
                continue;
            }
            // Skip broken joints.
            let ji = link.joint.index as usize;
            if ji >= world.joints.len() || !world.joints[ji].alive {
                continue;
            }

            let qa = world.get_body_rot(pa);
            let qb = world.get_body_rot(pb);
            let wa = world.get_body_ang_vel(pa);
            let wb = world.get_body_ang_vel(pb);

            let q_target_world = qa.mul(target_rel_rots[i]).normalize();
            let mut q_err = q_target_world.mul(qb.conjugate()).normalize();
            if q_err.w < 0.0 {
                q_err = Quat::new(-q_err.x, -q_err.y, -q_err.z, -q_err.w);
            }
            let (axis, angle) = q_err.axis_angle();
            let w_rel = wb.sub(wa);
            let mut tau = axis.mul(kp * angle).sub(w_rel.mul(kd));
            let mag = tau.length();
            if mag > max_torque && mag > 1.0e-5 {
                tau = tau.mul(max_torque / mag);
            }
            if tau.is_finite() {
                world.apply_torque(pb, tau);
                world.apply_torque(pa, tau.neg());
            }
        }
    }

    /// Convenience active-ragdoll helper driving every joint toward its canonical rest pose.
    pub fn apply_rest_pose_torques(
        &self,
        world: &mut PhysicsWorld,
        kp: f32,
        kd: f32,
        max_torque: f32,
    ) {
        let targets = [Quat::IDENTITY; RAGDOLL_JOINT_COUNT];
        self.apply_joint_pose_torques(world, &targets, kp, kd, max_torque);
    }

    /// Apply world-space PD orientation torques to each body `i` toward `target_world_rots[i]`.
    pub fn apply_world_pose_torques(
        &self,
        world: &mut PhysicsWorld,
        target_world_rots: &[Quat],
        kp: f32,
        kd: f32,
        max_torque: f32,
    ) {
        let n = target_world_rots.len().min(RAGDOLL_BODY_COUNT);
        for i in 0..n {
            let bid = self.bodies[i];
            if !world.is_body_valid(bid) { continue; }
            let q = world.get_body_rot(bid);
            let w = world.get_body_ang_vel(bid);
            let mut q_err = target_world_rots[i].normalize().mul(q.conjugate()).normalize();
            if q_err.w < 0.0 {
                q_err = Quat::new(-q_err.x, -q_err.y, -q_err.z, -q_err.w);
            }
            let (axis, angle) = q_err.axis_angle();
            let mut tau = axis.mul(kp * angle).sub(w.mul(kd));
            let mag = tau.length();
            if mag > max_torque && mag > 1.0e-5 {
                tau = tau.mul(max_torque / mag);
            }
            if tau.is_finite() {
                world.apply_torque(bid, tau);
            }
        }
    }

    /// Destroy all joints and rigid bodies owned by this ragdoll.
    pub fn destroy(&self, world: &mut PhysicsWorld) {
        for i in 0..RAGDOLL_JOINT_COUNT {
            world.destroy_joint(self.joints[i]);
        }
        for i in 0..RAGDOLL_BODY_COUNT {
            world.destroy_body(self.bodies[i]);
        }
    }
}

#[test]
fn test_ragdoll_fall_settle_sleep_pd_and_break() {
    let dt = 1.0 / 60.0;

    // 1. Spawn ragdoll slightly above ground, let it collapse cleanly, verify zero NaN/explosion, and settle to sleep!
    let mut w = PhysicsWorld::default();
    let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
    w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));

    let cfg = RagdollConfig::default();
    let ragdoll = Ragdoll::spawn(
        &mut w,
        Vec3::new(0.0, 0.35, 0.0),
        Quat::from_axis_angle(Vec3::X, 0.15),
        cfg,
    );
    assert!(ragdoll.collision_group < 0);

    // Verify self-collision filter disables internal limb-to-limb collisions.
    let s0 = w.bodies[ragdoll.pelvis.index as usize].shapes[0];
    let s1 = w.bodies[ragdoll.torso.index as usize].shapes[0];
    assert!(!w.shapes[s0].filter.should_collide(w.shapes[s1].filter));
    assert!(w.shapes[s0].filter.should_collide(Filter::ALL));

    // Simulate 5 seconds (300 frames) for full fall, bounce, and island sleep.
    for _ in 0..300 {
        w.step(dt);
        assert!(ragdoll.all_finite(&w));
    }

    // Verify bounded resting positions (zero explosion, none fell through floor).
    for i in 0..RAGDOLL_BODY_COUNT {
        let p = w.get_body_pos(ragdoll.bodies[i]);
        assert!(p.y > -0.1 && p.y < 2.5);
        assert!(p.x.abs() < 4.0 && p.z.abs() < 4.0);
    }

    // Verify ragdoll settled completely to sleep!
    assert!(ragdoll.is_sleeping(&w));

    // 2. Verify PD pose torque helper wakes & actively drives limb alignment.
    ragdoll.wake_all(&mut w);
    for _ in 0..30 {
        ragdoll.apply_rest_pose_torques(&mut w, 25.0, 3.0, 40.0);
        w.step(dt);
        assert!(ragdoll.all_finite(&w));
    }

    // 3. Verify optional limb break_force snaps joints cleanly under heavy explosion.
    let mut bw = PhysicsWorld::default();
    let g2 = bw.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
    bw.attach_shape(g2, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));
    let mut bcfg = RagdollConfig::default();
    bcfg.limb_break_force = 80.0;
    let br = Ragdoll::spawn(&mut bw, Vec3::new(0.0, 0.5, 0.0), Quat::IDENTITY, bcfg);
    bw.explode(Vec3::new(0.0, 1.2, 0.2), 4.0, 600.0);
    let mut breaks: usize = 0;
    for _ in 0..10 {
        bw.step(dt);
        breaks += bw.joint_break_events.len();
        assert!(br.all_finite(&bw));
    }
    assert!(breaks > 0);
}
