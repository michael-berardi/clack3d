// Clack3D — Kinematic/Swept Capsule Character Controller with:
//   - Capsule shape casting (PhysicsWorld::cast_shape + overlap/raycast verification)
//   - Iterative plane projection up to 8 planes (crease & corner safe)
//   - Slope limit enforcement (walkable slope climb vs. steep slope block)
//   - Automatic stair step-up & ground snapping
//   - Moving platform velocity inheritance (linear + angular)
//   - Dynamic rigid body push impulses

use crate::handle::*;
use crate::math::*;
use crate::narrowphase::collide_shapes;
use crate::shapes::ShapeGeometry;
use crate::solver::BodyType;
use crate::world::*;

pub const MAX_SLIDE_PLANES: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct CharacterConfig {
    pub radius: f32,
    pub half_height: f32,
    pub max_slope_rad: f32,
    pub step_height: f32,
    pub skin_width: f32,
    pub snap_distance: f32,
    pub gravity: Vec3,
    pub up: Vec3,
    pub mass: f32,
    pub push_strength: f32,
    pub max_planes: usize,
    pub filter: Filter,
    pub ignore_body: BodyId,
}

impl CharacterConfig {
    pub fn default() -> CharacterConfig {
        CharacterConfig {
            radius: 0.35,
            half_height: 0.55,
            max_slope_rad: PI * 0.25,
            step_height: 0.35,
            skin_width: 0.015,
            snap_distance: 0.20,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            up: Vec3::Y,
            mass: 75.0,
            push_strength: 1.0,
            max_planes: MAX_SLIDE_PLANES,
            filter: Filter::ALL,
            ignore_body: BodyId::INVALID,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CharacterHit {
    pub body: BodyId,
    pub shape: ShapeId,
    pub point: Vec3,
    pub normal: Vec3,
    pub is_walkable: bool,
    pub pushed: bool,
}

#[derive(Clone, Debug)]
pub struct CharacterMoveResult {
    pub displacement: Vec3,
    pub grounded: bool,
    pub stepped_up: bool,
    pub step_delta_y: f32,
    pub hits: Vec<CharacterHit>,
}

#[derive(Clone, Copy, Debug)]
pub struct CharacterController {
    pub pos: Vec3,
    pub vel: Vec3,
    pub radius: f32,
    pub half_height: f32,
    pub max_slope_rad: f32,
    pub step_height: f32,
    pub skin_width: f32,
    pub snap_distance: f32,
    pub gravity: Vec3,
    pub up: Vec3,
    pub mass: f32,
    pub push_strength: f32,
    pub max_planes: usize,
    pub filter: Filter,
    pub ignore_body: BodyId,

    // Ground & moving platform state
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub ground_body: BodyId,
    pub ground_point: Vec3,
    pub platform_vel: Vec3,
    pub slope_angle: f32,
}

impl CharacterController {
    pub fn new(pos: Vec3, radius: f32, half_height: f32) -> CharacterController {
        let mut cfg = CharacterConfig::default();
        cfg.radius = if radius > 0.01 { radius } else { 0.01 };
        cfg.half_height = if half_height > 0.0 { half_height } else { 0.0 };
        CharacterController::from_config(pos, cfg)
    }

    pub fn from_config(pos: Vec3, cfg: CharacterConfig) -> CharacterController {
        let up = cfg.up.normalize_or(Vec3::Y);
        let max_p = if cfg.max_planes < 1 {
            1
        } else if cfg.max_planes > MAX_SLIDE_PLANES {
            MAX_SLIDE_PLANES
        } else {
            cfg.max_planes
        };
        CharacterController {
            pos,
            vel: Vec3::ZERO,
            radius: cfg.radius.max(0.01),
            half_height: cfg.half_height.max(0.0),
            max_slope_rad: cfg.max_slope_rad.clamp(0.01, PI * 0.49),
            step_height: cfg.step_height.max(0.0),
            skin_width: cfg.skin_width.clamp(0.001, 0.1),
            snap_distance: cfg.snap_distance.max(0.0),
            gravity: cfg.gravity,
            up,
            mass: cfg.mass.max(1.0),
            push_strength: cfg.push_strength.max(0.0),
            max_planes: max_p,
            filter: cfg.filter,
            ignore_body: cfg.ignore_body,
            grounded: false,
            ground_normal: up,
            ground_body: BodyId::INVALID,
            ground_point: pos.sub(up.mul(cfg.half_height.max(0.0) + cfg.radius.max(0.01))),
            platform_vel: Vec3::ZERO,
            slope_angle: 0.0,
        }
    }

    pub fn capsule_geometry(&self) -> ShapeGeometry {
        ShapeGeometry::Capsule {
            half_height: self.half_height,
            radius: self.radius,
        }
    }

    pub fn feet_pos(&self) -> Vec3 {
        self.pos.sub(self.up.mul(self.half_height + self.radius))
    }

    pub fn is_walkable(&self, normal: Vec3) -> bool {
        let min_dot = self.max_slope_rad.cos();
        normal.dot(self.up) >= min_dot - 1.0e-4
    }

    /// Trigger an immediate jump if currently grounded.
    pub fn jump(&mut self, jump_speed: f32) -> bool {
        if !self.grounded || jump_speed <= 0.0 {
            return false;
        }
        let v_up = self.vel.dot(self.up);
        self.vel = self.vel.add(self.up.mul(jump_speed - v_up));
        self.grounded = false;
        self.ground_body = BodyId::INVALID;
        self.slope_angle = 0.0;
        true
    }

    /// Advance the character by one simulation frame using desired horizontal velocity `wish_vel`.
    pub fn move_and_slide(
        &mut self,
        world: &mut PhysicsWorld,
        wish_vel: Vec3,
        dt: f32,
    ) -> CharacterMoveResult {
        let mut hits: Vec<CharacterHit> = Vec::new();
        if dt <= 0.0 {
            return CharacterMoveResult {
                displacement: Vec3::ZERO,
                grounded: self.grounded,
                stepped_up: false,
                step_delta_y: 0.0,
                hits,
            };
        }

        let start_pos = self.pos;
        let was_grounded = self.grounded;

        // 1. Resolve any initial overlap via depenetration.
        self.depenetrate(world);

        // 2. Inherit moving platform velocity if standing on a kinematic/dynamic body.
        self.platform_vel = Vec3::ZERO;
        if was_grounded && world.is_body_valid(self.ground_body) {
            let bi = self.ground_body.index as usize;
            let b_type = world.bodies[bi].body_type;
            if b_type != BodyType::Static {
                let b_pos = world.bodies[bi].pos;
                let b_vel = world.bodies[bi].vel;
                let b_ang = world.bodies[bi].ang_vel;
                let r = self.ground_point.sub(b_pos);
                let p_vel = b_vel.add(b_ang.cross(r));
                self.platform_vel = p_vel;
                let plat_disp = p_vel.mul(dt);
                if plat_disp.length_sq() > 1.0e-10 {
                    let mut dummy_step = false;
                    let mut dummy_dy = 0.0;
                    self.slide_motion(world, plat_disp, false, false, dt, &mut dummy_step, &mut dummy_dy, &mut hits);
                }
            }
        }

        // 3. Separate horizontal desired motion from vertical gravity/jump velocity.
        let wish_horiz = wish_vel.sub(self.up.mul(wish_vel.dot(self.up)));
        let mut v_up = self.vel.dot(self.up);
        let g_up = self.gravity.dot(self.up);

        if was_grounded && v_up <= 0.0 {
            // Stay glued on walkable surfaces without accumulating runaway downward velocity.
            v_up = 0.0;
        } else {
            v_up += g_up * dt;
        }

        self.vel = wish_horiz.add(self.up.mul(v_up));

        // 4. Horizontal move-and-slide with slope projection, steep slope blocking, and stair step-up.
        let mut stepped_up = false;
        let mut step_delta_y: f32 = 0.0;
        let mut horiz_disp = wish_horiz.mul(dt);

        // When grounded on a walkable slope, align horizontal wish motion with the ground plane
        // so walking downhill stays in contact and walking uphill uses smooth tangent motion.
        if was_grounded && self.is_walkable(self.ground_normal) && horiz_disp.length_sq() > 1.0e-10 {
            let gn = self.ground_normal;
            let horiz_len = horiz_disp.length();
            let proj = horiz_disp.sub(gn.mul(horiz_disp.dot(gn)));
            if proj.length_sq() > 1.0e-10 {
                // Only project downhill or onto gentle slopes; preserve horizontal speed magnitude.
                horiz_disp = proj.normalize_or(horiz_disp).mul(horiz_len);
            }
        }

        if horiz_disp.length_sq() > 1.0e-10 {
            self.slide_motion(
                world,
                horiz_disp,
                true,
                was_grounded,
                dt,
                &mut stepped_up,
                &mut step_delta_y,
                &mut hits,
            );
        }

        // 5. Vertical motion (gravity / jump / sliding down steep slopes).
        let cur_v_up = self.vel.dot(self.up);
        let vert_disp = if was_grounded && cur_v_up <= 0.0 && !stepped_up {
            // Small downward probe gravity to maintain contact without sliding down walkable slopes.
            self.up.mul(g_up * dt * dt * 0.5 - self.skin_width)
        } else {
            self.up.mul(cur_v_up * dt)
        };

        if vert_disp.length_sq() > 1.0e-10 {
            let mut v_step = false;
            let mut v_dy = 0.0;
            let pre_v_pos = self.pos;
            self.slide_motion(
                world,
                vert_disp,
                false,
                false,
                dt,
                &mut v_step,
                &mut v_dy,
                &mut hits,
            );
            // If standing on a walkable slope during gravity probe, cancel any downhill drift
            // caused by gravity alone when horizontal wish_vel is near zero.
            if was_grounded && cur_v_up <= 0.0 && wish_horiz.length_sq() < 1.0e-6 {
                let drift = self.pos.sub(pre_v_pos);
                let drift_h = drift.sub(self.up.mul(drift.dot(self.up)));
                if drift_h.length_sq() > 1.0e-10 {
                    // Check if we are still above walkable ground; if so, revert pure gravity lateral drift.
                    let candidate = self.pos.sub(drift_h);
                    if !self.is_overlapping(world, candidate) {
                        self.pos = candidate;
                    }
                }
            }
        }

        // 6. Final depenetration & ground detection (with snap-to-ground on walk-off/downhill).
        self.depenetrate(world);
        self.update_ground_state(world, was_grounded && !stepped_up);

        // Sync final vertical velocity when grounded.
        if self.grounded && self.vel.dot(self.up) < 0.0 {
            let vn = self.vel.dot(self.up);
            self.vel = self.vel.sub(self.up.mul(vn));
        }

        CharacterMoveResult {
            displacement: self.pos.sub(start_pos),
            grounded: self.grounded,
            stepped_up,
            step_delta_y,
            hits,
        }
    }

    // -------------------------------------------------------------------------
    // Internal Sweep, Plane Projection, Stair Step-Up, Push & Ground Probe
    // -------------------------------------------------------------------------

    fn slide_motion(
        &mut self,
        world: &mut PhysicsWorld,
        total_disp: Vec3,
        is_horizontal_pass: bool,
        allow_step_up: bool,
        dt: f32,
        stepped_up: &mut bool,
        step_delta_y: &mut f32,
        hits: &mut Vec<CharacterHit>,
    ) {
        let mut remaining = total_disp;
        let mut planes: [Vec3; MAX_SLIDE_PLANES] = [Vec3::ZERO; MAX_SLIDE_PLANES];
        let mut plane_count: usize = 0;

        for _iter in 0..self.max_planes {
            let rem_len = remaining.length();
            if rem_len < 1.0e-5 {
                break;
            }

            let hit_opt = self.sweep_capsule(world, self.pos, remaining);
            let hit = match hit_opt {
                Some(h) => h,
                None => {
                    self.pos = self.pos.add(remaining);
                    break;
                }
            };

            let walkable = self.is_walkable(hit.normal);

            // Advance up to the contact surface leaving a tiny skin clearance.
            let travel = rem_len * hit.fraction;
            let safe_travel = (travel - self.skin_width * 0.5).max(0.0);
            let dir = remaining.mul(1.0 / rem_len);
            if safe_travel > 0.0 {
                self.pos = self.pos.add(dir.mul(safe_travel));
            }

            // Apply push impulse if we hit a dynamic rigid body.
            let pushed = self.try_push_dynamic(world, hit, remaining.mul(1.0 / dt.max(1.0e-4)));

            hits.push(CharacterHit {
                body: hit.body,
                shape: hit.shape,
                point: hit.point,
                normal: hit.normal,
                is_walkable: walkable,
                pushed,
            });

            // Remaining displacement after moving to hit point.
            let frac_left = (1.0 - hit.fraction).max(0.0);
            let after_hit_rem = remaining.mul(frac_left);

            // Auto-step-up attempt when horizontal pass encounters a steep step riser.
            if is_horizontal_pass
                && allow_step_up
                && self.step_height > 0.0
                && !walkable
                && hit.normal.dot(self.up).abs() < 0.45
                && !pushed
            {
                let horiz_rem = after_hit_rem.sub(self.up.mul(after_hit_rem.dot(self.up)));
                if horiz_rem.length_sq() > 1.0e-8 {
                    if let Some((new_pos, dy, g_hit)) = self.try_step_up(world, horiz_rem) {
                        self.pos = new_pos;
                        *stepped_up = true;
                        *step_delta_y += dy;
                        self.grounded = true;
                        self.ground_normal = g_hit.normal;
                        self.ground_body = g_hit.body;
                        self.ground_point = g_hit.point;
                        self.slope_angle = g_hit.normal.dot(self.up).clamp(-1.0, 1.0).acos();
                        break;
                    }
                }
            }

            // Choose effective slide plane normal:
            // During horizontal movement, steep non-walkable slopes are treated as vertical walls
            // so the character cannot climb above `max_slope_rad`.
            let slide_normal = if is_horizontal_pass && !walkable && hit.normal.dot(self.up) > 0.05 {
                let horiz_n = hit.normal.sub(self.up.mul(hit.normal.dot(self.up)));
                horiz_n.normalize_or(hit.normal)
            } else {
                hit.normal
            };

            // Clip velocity along blocking plane when hitting ceiling or floor vertically.
            if !is_horizontal_pass {
                let vn = self.vel.dot(slide_normal);
                if vn < 0.0 {
                    self.vel = self.vel.sub(slide_normal.mul(vn));
                }
            }

            // Record plane (deduplicate near-identical normals).
            let mut dup = false;
            for pi in 0..plane_count {
                if planes[pi].dot(slide_normal) > 0.995 {
                    dup = true;
                    break;
                }
            }
            if !dup && plane_count < self.max_planes {
                planes[plane_count] = slide_normal;
                plane_count += 1;
            }

            // Iterative multi-plane projection (up to 8 planes).
            remaining = project_against_planes(after_hit_rem, &planes, plane_count);

            // Prevent moving back opposite to original intended displacement.
            if remaining.dot(total_disp) <= 0.0 {
                break;
            }
        }
    }

    fn try_step_up(
        &self,
        world: &PhysicsWorld,
        horiz_rem: Vec3,
    ) -> Option<(Vec3, f32, ShapeCastHit)> {
        let rem_len = horiz_rem.length();
        if rem_len < 1.0e-5 {
            return None;
        }
        let rem_dir = horiz_rem.mul(1.0 / rem_len);

        // 1. Sweep UP by step_height to check ceiling clearance.
        let up_delta = self.up.mul(self.step_height);
        let lift = match self.sweep_capsule(world, self.pos, up_delta) {
            Some(h) => (self.step_height * h.fraction - self.skin_width).max(0.0),
            None => self.step_height,
        };
        if lift < 0.01 {
            return None;
        }
        let raised_pos = self.pos.add(self.up.mul(lift));

        // 2. Sweep FORWARD horizontally from raised position.
        // Probe slightly beyond tiny single-frame displacement if needed to clear riser lip,
        // while keeping actual placement bounded to rem_len (or minimum clearance onto tread).
        let probe_len = rem_len.max(self.skin_width * 2.0);
        let fwd_delta = rem_dir.mul(probe_len);
        let fwd_travel = match self.sweep_capsule(world, raised_pos, fwd_delta) {
            Some(h) => (probe_len * h.fraction - self.skin_width * 0.5).max(0.0),
            None => probe_len,
        };
        if fwd_travel < (rem_len * 0.35).max(0.005) {
            return None;
        }
        let actual_fwd = fwd_travel.min(rem_len.max(0.015));
        let fwd_pos = raised_pos.add(rem_dir.mul(actual_fwd));

        // 3. Sweep DOWN to land on top of the step tread.
        let down_dist = lift + self.skin_width * 2.0;
        let down_delta = self.up.mul(-down_dist);
        let down_hit = self.sweep_capsule(world, fwd_pos, down_delta)?;
        let mut tread_walkable = self.is_walkable(down_hit.normal);
        if !tread_walkable && down_hit.normal.dot(self.up) > 0.15 {
            // Capsule's rounded bottom hemisphere often contacts a stair's front corner first
            // with a tilted sphere normal; probe the actual tread surface ahead via raycast.
            let probe_origin = fwd_pos.add(rem_dir.mul(self.radius * 0.95));
            let ray_len = self.half_height + self.radius + down_dist;
            if let Some(rh) = self.cast_ray_ignoring_self(world, Ray::new(probe_origin, self.up.neg()), ray_len) {
                if self.is_walkable(rh.normal) {
                    tread_walkable = true;
                }
            }
        }
        if !tread_walkable {
            return None;
        }

        let drop = (down_dist * down_hit.fraction - self.skin_width * 0.25).max(0.0);
        let land_pos = fwd_pos.sub(self.up.mul(drop));
        let dy = land_pos.sub(self.pos).dot(self.up);
        if dy <= 0.005 || dy > self.step_height + 0.02 {
            return None;
        }
        if self.is_overlapping(world, land_pos) {
            return None;
        }
        Some((land_pos, dy, down_hit))
    }

    fn try_push_dynamic(&self, world: &mut PhysicsWorld, hit: ShapeCastHit, approach_vel: Vec3) -> bool {
        if self.push_strength <= 0.0 || !world.is_body_valid(hit.body) {
            return false;
        }
        let bi = hit.body.index as usize;
        if world.bodies[bi].body_type != BodyType::Dynamic {
            return false;
        }
        let push_dir = hit.normal.neg().normalize_or(Vec3::Z);
        let body_vel = world.bodies[bi].vel;
        let rel_vn = approach_vel.sub(body_vel).dot(push_dir);
        if rel_vn <= 0.01 {
            return false;
        }
        let body_mass = world.bodies[bi].mass.max(0.01);
        let m_eff = (self.mass * body_mass) / (self.mass + body_mass);
        let impulse = push_dir.mul(m_eff * rel_vn * self.push_strength);
        world.apply_impulse(hit.body, impulse, hit.point);
        true
    }

    fn update_ground_state(&mut self, world: &PhysicsWorld, allow_snap: bool) {
        let probe_extra = if allow_snap && self.vel.dot(self.up) <= 0.05 {
            self.snap_distance.max(self.skin_width * 2.0 + 0.03)
        } else {
            self.skin_width * 2.0 + 0.03
        };

        let down_delta = self.up.mul(-probe_extra);
        let cap_hit = self.sweep_capsule(world, self.pos, down_delta);

        // Complementary downward raycast from capsule center for sharp surface normals.
        let ray_len = self.half_height + self.radius + probe_extra;
        let ray = Ray::new(self.pos, self.up.neg());
        let ray_hit = self.cast_ray_ignoring_self(world, ray, ray_len);

        if let Some(ch) = cap_hit {
            let mut normal = ch.normal;
            let mut point = ch.point;
            let mut body = ch.body;
            // Prefer raycast normal when ray hits the same body near the contact height.
            if let Some(rh) = ray_hit {
                if rh.body == ch.body && rh.normal.dot(self.up) > normal.dot(self.up) - 0.05 {
                    normal = rh.normal;
                    point = rh.point;
                    body = rh.body;
                }
            }
            if self.is_walkable(normal) {
                let dist = probe_extra * ch.fraction;
                if allow_snap && dist > self.skin_width * 0.5 && self.vel.dot(self.up) <= 0.05 {
                    let snap = (dist - self.skin_width * 0.25).max(0.0);
                    self.pos = self.pos.sub(self.up.mul(snap));
                }
                self.grounded = true;
                self.ground_normal = normal;
                self.ground_body = body;
                self.ground_point = point;
                self.slope_angle = normal.dot(self.up).clamp(-1.0, 1.0).acos();
                return;
            }
        }

        // Check static contact directly beneath feet (already touching at t = 0).
        if let Some(rh) = ray_hit {
            let foot_dist = rh.t - (self.half_height + self.radius);
            if foot_dist <= probe_extra && foot_dist >= -self.skin_width * 2.0 && self.is_walkable(rh.normal) {
                if allow_snap && foot_dist > self.skin_width * 0.5 && self.vel.dot(self.up) <= 0.05 {
                    self.pos = self.pos.sub(self.up.mul((foot_dist - self.skin_width * 0.25).max(0.0)));
                }
                self.grounded = true;
                self.ground_normal = rh.normal;
                self.ground_body = rh.body;
                self.ground_point = rh.point;
                self.slope_angle = rh.normal.dot(self.up).clamp(-1.0, 1.0).acos();
                return;
            }
        }

        self.grounded = false;
        self.ground_normal = self.up;
        self.ground_body = BodyId::INVALID;
        self.slope_angle = 0.0;
    }

    fn cast_ray_ignoring_self(&self, world: &PhysicsWorld, ray: Ray, max_t: f32) -> Option<RayHit> {
        // Fast path via PhysicsWorld::cast_ray_closest when no body needs skipping.
        if !self.ignore_body.is_valid() {
            return world.cast_ray_closest(ray, max_t, self.filter);
        }
        let mut best_t = max_t;
        let mut best: Option<RayHit> = None;
        let inv_dir = ray.inv_dir();
        for si in 0..world.shapes.len() {
            let s = &world.shapes[si];
            if !s.alive || !s.enabled || s.is_sensor { continue; }
            if !self.filter.should_collide(s.filter) { continue; }
            let bi = s.body_idx;
            if !world.bodies[bi].alive || world.bodies[bi].id == self.ignore_body { continue; }
            let xf = Transform::new(world.bodies[bi].pos, world.bodies[bi].rot).mul(s.local_transform);
            let aabb = s.geometry.compute_aabb(xf);
            if aabb.ray_intersect(ray.origin, inv_dir, best_t).is_none() { continue; }
            if let Some((t, normal)) = s.geometry.cast_ray(xf, ray, best_t) {
                if t < best_t {
                    best_t = t;
                    best = Some(RayHit {
                        body: world.bodies[bi].id,
                        shape: s.id,
                        user_tag: s.user_tag,
                        body_tag: world.bodies[bi].user_tag,
                        t,
                        point: ray.point_at(t),
                        normal,
                    });
                }
            }
        }
        best
    }

    /// Swept capsule cast combining PhysicsWorld::cast_shape with overlap_aabb + exact narrowphase bisection.
    fn sweep_capsule(&self, world: &PhysicsWorld, start: Vec3, delta: Vec3) -> Option<ShapeCastHit> {
        let dist = delta.length();
        if dist < 1.0e-6 {
            return None;
        }
        let geo = self.capsule_geometry();
        let xf0 = Transform::from_pos(start);
        let xf1 = Transform::from_pos(start.add(delta));
        let sweep_aabb = geo.compute_aabb(xf0).union(geo.compute_aabb(xf1)).expand(self.skin_width + 0.05);

        let mut best_f: f32 = 1.0001;
        let mut best_hit: Option<ShapeCastHit> = None;

        // 1. Leverage PhysicsWorld::cast_shape as an initial fast sweep probe, validating true contact.
        if let Some(ch) = world.cast_shape(&geo, xf0, delta, self.filter) {
            if ch.body != self.ignore_body && ch.fraction > 0.0 && ch.fraction <= 1.0 {
                let si = ch.shape.index as usize;
                if si < world.shapes.len() && world.shapes[si].alive && !world.shapes[si].is_sensor {
                    let bi = world.shapes[si].body_idx;
                    let xf_b = Transform::new(world.bodies[bi].pos, world.bodies[bi].rot)
                        .mul(world.shapes[si].local_transform);
                    let hit_xf = Transform::from_pos(start.add(delta.mul(ch.fraction)));
                    let m = collide_shapes(&geo, hit_xf, &world.shapes[si].geometry, xf_b, self.skin_width);
                    if m.count > 0 {
                        let n = m.normal.neg().normalize_or(ch.normal);
                        if delta.dot(n) < -1.0e-5 {
                            // Verify start was not already penetrating further than hit.
                            let m0 = collide_shapes(&geo, xf0, &world.shapes[si].geometry, xf_b, 0.0);
                            if m0.count == 0 {
                                best_f = ch.fraction;
                                best_hit = Some(ShapeCastHit {
                                    body: ch.body,
                                    shape: ch.shape,
                                    fraction: ch.fraction,
                                    point: m.points[0].point,
                                    normal: n,
                                });
                            }
                        }
                    }
                }
            }
        }

        // 2. Exact swept narrowphase bisection over overlap_aabb candidates.
        let candidates = world.overlap_aabb(sweep_aabb, self.filter);
        let step_size = (self.radius * 0.45).max(0.05);
        let substeps = ((dist / step_size).ceil() as usize).clamp(1, 16);

        for ci in 0..candidates.len() {
            let sid = candidates[ci];
            let si = sid.index as usize;
            if si >= world.shapes.len() { continue; }
            let s = &world.shapes[si];
            if !s.alive || !s.enabled || s.is_sensor { continue; }
            let bi = s.body_idx;
            if !world.bodies[bi].alive || world.bodies[bi].id == self.ignore_body { continue; }
            let xf_b = Transform::new(world.bodies[bi].pos, world.bodies[bi].rot).mul(s.local_transform);

            // Check t = 0 overlap first.
            let m0 = collide_shapes(&geo, xf0, &s.geometry, xf_b, 0.0);
            if m0.count > 0 {
                let (min_sep0, pt0) = deepest_manifold_point(&m0);
                let n0 = m0.normal.neg().normalize_or(delta.neg().normalize_or(self.up));
                if min_sep0 <= 0.0 && delta.dot(n0) < -1.0e-5 {
                    best_f = 0.0;
                    best_hit = Some(ShapeCastHit {
                        body: world.bodies[bi].id,
                        shape: s.id,
                        fraction: 0.0,
                        point: pt0,
                        normal: n0,
                    });
                    break;
                }
            }

            let t_cap = best_f.min(1.0);
            let mut prev_t: f32 = 0.0;
            let mut found_hi: f32 = -1.0;

            for st in 1..=substeps {
                let cur_t = t_cap * ((st as f32) / (substeps as f32));
                let cur_xf = Transform::from_pos(start.add(delta.mul(cur_t)));
                let m = collide_shapes(&geo, cur_xf, &s.geometry, xf_b, 0.0);
                if m.count > 0 {
                    let (min_sep, _) = deepest_manifold_point(&m);
                    let n = m.normal.neg().normalize_or(delta.neg().normalize_or(self.up));
                    if min_sep <= 0.0 && delta.dot(n) < -1.0e-5 {
                        found_hi = cur_t;
                        break;
                    }
                }
                prev_t = cur_t;
            }

            if found_hi >= 0.0 {
                let mut lo = prev_t;
                let mut hi = found_hi;
                for _b in 0..10 {
                    let mid = 0.5 * (lo + hi);
                    let mid_xf = Transform::from_pos(start.add(delta.mul(mid)));
                    let m = collide_shapes(&geo, mid_xf, &s.geometry, xf_b, 0.0);
                    let mut hit_mid = false;
                    if m.count > 0 {
                        let (min_sep, _) = deepest_manifold_point(&m);
                        let n = m.normal.neg().normalize_or(delta.neg().normalize_or(self.up));
                        if min_sep <= 0.0 && delta.dot(n) < -1.0e-5 {
                            hit_mid = true;
                        }
                    }
                    if hit_mid {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                if lo < best_f {
                    let hi_xf = Transform::from_pos(start.add(delta.mul(hi)));
                    let m = collide_shapes(&geo, hi_xf, &s.geometry, xf_b, self.skin_width);
                    if m.count > 0 {
                        let (_, pt) = deepest_manifold_point(&m);
                        let n = m.normal.neg().normalize_or(delta.neg().normalize_or(self.up));
                        best_f = lo;
                        best_hit = Some(ShapeCastHit {
                            body: world.bodies[bi].id,
                            shape: s.id,
                            fraction: lo,
                            point: pt,
                            normal: n,
                        });
                    }
                }
            }
        }

        best_hit
    }

    fn is_overlapping(&self, world: &PhysicsWorld, pos: Vec3) -> bool {
        let geo = self.capsule_geometry();
        let xf = Transform::from_pos(pos);
        let aabb = geo.compute_aabb(xf).expand(0.01);
        let cands = world.overlap_aabb(aabb, self.filter);
        for i in 0..cands.len() {
            let si = cands[i].index as usize;
            if si >= world.shapes.len() { continue; }
            let s = &world.shapes[si];
            if !s.alive || !s.enabled || s.is_sensor { continue; }
            let bi = s.body_idx;
            if !world.bodies[bi].alive || world.bodies[bi].id == self.ignore_body { continue; }
            let xf_b = Transform::new(world.bodies[bi].pos, world.bodies[bi].rot).mul(s.local_transform);
            let m = collide_shapes(&geo, xf, &s.geometry, xf_b, 0.0);
            if m.count > 0 {
                let (min_sep, _) = deepest_manifold_point(&m);
                if min_sep < -0.002 {
                    return true;
                }
            }
        }
        false
    }

    fn depenetrate(&mut self, world: &PhysicsWorld) {
        let geo = self.capsule_geometry();
        for _pass in 0..4 {
            let xf = Transform::from_pos(self.pos);
            let aabb = geo.compute_aabb(xf).expand(self.skin_width + 0.02);
            let cands = world.overlap_aabb(aabb, self.filter);
            let mut deepest: f32 = 0.0;
            let mut push_n = Vec3::ZERO;

            for i in 0..cands.len() {
                let si = cands[i].index as usize;
                if si >= world.shapes.len() { continue; }
                let s = &world.shapes[si];
                if !s.alive || !s.enabled || s.is_sensor { continue; }
                let bi = s.body_idx;
                if !world.bodies[bi].alive || world.bodies[bi].id == self.ignore_body { continue; }
                let xf_b = Transform::new(world.bodies[bi].pos, world.bodies[bi].rot).mul(s.local_transform);
                let m = collide_shapes(&geo, xf, &s.geometry, xf_b, 0.0);
                if m.count > 0 {
                    let (min_sep, _) = deepest_manifold_point(&m);
                    if min_sep < deepest {
                        deepest = min_sep;
                        push_n = m.normal.neg().normalize_or(self.up);
                    }
                }
            }

            if deepest < -1.0e-4 {
                self.pos = self.pos.add(push_n.mul(-deepest + self.skin_width * 0.25));
            } else {
                break;
            }
        }
    }
}

fn deepest_manifold_point(m: &crate::narrowphase::Manifold) -> (f32, Vec3) {
    let mut best_sep: f32 = 1.0e30;
    let mut best_pt = Vec3::ZERO;
    for i in 0..m.count {
        if m.points[i].separation < best_sep {
            best_sep = m.points[i].separation;
            best_pt = m.points[i].point;
        }
    }
    (best_sep, best_pt)
}

/// Project displacement vector `v` against up to `MAX_SLIDE_PLANES` blocking planes.
fn project_against_planes(v: Vec3, planes: &[Vec3; MAX_SLIDE_PLANES], count: usize) -> Vec3 {
    if count == 0 {
        return v;
    }
    let mut out = v;
    for i in 0..count {
        let d = out.dot(planes[i]);
        if d < 0.0 {
            out = out.sub(planes[i].mul(d));
        }
        // Check against all earlier planes for crease / corner locking.
        for j in 0..i {
            if out.dot(planes[j]) < -1.0e-5 {
                let crease = planes[i].cross(planes[j]);
                let c_len_sq = crease.length_sq();
                if c_len_sq > 1.0e-8 {
                    let c_dir = crease.mul(1.0 / c_len_sq.sqrt());
                    out = c_dir.mul(v.dot(c_dir));
                    // Verify third plane doesn't block crease (3-plane corner -> stop).
                    for k in 0..count {
                        if k != i && k != j && out.dot(planes[k]) < -1.0e-5 {
                            return Vec3::ZERO;
                        }
                    }
                } else {
                    return Vec3::ZERO;
                }
            }
        }
    }
    out
}

#[test]
fn test_character_flat_walk_slope_wall_slide_stairs_and_platform() {
    let dt = 1.0 / 60.0;

    // 1. Flat walking + Jump + Ground detection
    {
        let mut w = PhysicsWorld::default();
        let floor = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w.attach_shape(floor, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));

        let mut cc = CharacterController::new(Vec3::new(0.0, 1.2, 0.0), 0.35, 0.55);
        // Let character drop onto ground and settle.
        for _ in 0..45 {
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
        }
        assert!(cc.grounded);
        assert!((cc.feet_pos().y).abs() < 0.05);

        // Walk forward (+X) at 5 m/s for 1 second.
        let x0 = cc.pos.x;
        for _ in 0..60 {
            cc.move_and_slide(&mut w, Vec3::new(5.0, 0.0, 0.0), dt);
        }
        assert!(cc.grounded);
        assert!((cc.pos.x - x0 - 5.0).abs() < 0.25);
        assert!((cc.feet_pos().y).abs() < 0.05);

        // Jump upward and verify airborne peak.
        assert!(cc.jump(6.0));
        assert!(!cc.grounded);
        let mut max_y = cc.pos.y;
        for _ in 0..40 {
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
            if cc.pos.y > max_y { max_y = cc.pos.y; }
        }
        assert!(max_y > 2.2);
    }

    // 2. Slope climb (20 deg <= 45 deg) AND steep slope block (60 deg > 45 deg)
    {
        let mut w = PhysicsWorld::default();
        let floor = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w.attach_shape(floor, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));

        // Gentle 20-degree walkable ramp starting near x = 1.5, ascending toward +X.
        let gentle_angle = 20.0 * PI / 180.0;
        let mut r_def = BodyDef::static_body(Vec3::new(4.5, 0.6, 0.0));
        r_def.rot = Quat::from_axis_angle(Vec3::Z, gentle_angle);
        let gentle_ramp = w.create_body(r_def);
        w.attach_shape(gentle_ramp, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(3.5, 0.2, 3.0) }));

        let mut cc = CharacterController::new(Vec3::new(0.0, 0.92, 0.0), 0.35, 0.55);
        for _ in 0..10 {
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
        }
        let y_start = cc.pos.y;
        for _ in 0..90 {
            cc.move_and_slide(&mut w, Vec3::new(4.0, 0.0, 0.0), dt);
        }
        // Climbed well up the gentle 20-degree ramp!
        assert!(cc.pos.x > 4.0);
        assert!(cc.pos.y > y_start + 0.8);
        assert!(cc.grounded);

        // Steep 60-degree ramp placed in separate scene: must block climbing!
        let mut w2 = PhysicsWorld::default();
        let floor2 = w2.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w2.attach_shape(floor2, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));

        let steep_angle = 60.0 * PI / 180.0;
        let mut s_def = BodyDef::static_body(Vec3::new(2.5, 1.5, 0.0));
        s_def.rot = Quat::from_axis_angle(Vec3::Z, steep_angle);
        let steep_ramp = w2.create_body(s_def);
        w2.attach_shape(steep_ramp, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(2.5, 0.2, 3.0) }));

        let mut cc2 = CharacterController::new(Vec3::new(0.0, 0.92, 0.0), 0.35, 0.55);
        cc2.step_height = 0.0; // Isolate pure slope blocking without stair step-up.
        for _ in 0..10 {
            cc2.move_and_slide(&mut w2, Vec3::ZERO, dt);
        }
        let y_steep_start = cc2.pos.y;
        for _ in 0..90 {
            cc2.move_and_slide(&mut w2, Vec3::new(4.0, 0.0, 0.0), dt);
        }
        // Blocked by steep slope: cannot ascend!
        assert!(cc2.pos.y < y_steep_start + 0.25);
        assert!(cc2.pos.x < 2.2);
    }

    // 3. Wall sliding (moving diagonally into a vertical wall slides cleanly along Z)
    {
        let mut w = PhysicsWorld::default();
        let floor = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w.attach_shape(floor, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));
        // Tall vertical wall at x = 2.0 (front face at x = 1.8)
        let wall = w.create_body(BodyDef::static_body(Vec3::new(2.0, 2.5, 0.0)));
        w.attach_shape(wall, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(0.2, 2.5, 10.0) }));

        let mut cc = CharacterController::new(Vec3::new(0.5, 0.92, 0.0), 0.35, 0.55);
        for _ in 0..10 {
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
        }
        for _ in 0..90 {
            cc.move_and_slide(&mut w, Vec3::new(4.0, 0.0, 3.0), dt);
        }
        // Stopped in X before wall (x <= 1.8 - radius = 1.45), slid smoothly in +Z!
        assert!(cc.pos.x < 1.50);
        assert!(cc.pos.z > 3.5);
    }

    // 4. Auto stair step-up (4 steps, each 0.25m high, 0.6m deep, with step_height = 0.35m)
    {
        let mut w = PhysicsWorld::default();
        let floor = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w.attach_shape(floor, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));

        for i in 0..4 {
            let h = 0.25 * ((i + 1) as f32);
            let step_x = 1.5 + (i as f32) * 0.6;
            let b = w.create_body(BodyDef::static_body(Vec3::new(step_x + 0.3, h * 0.5, 0.0)));
            w.attach_shape(b, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(0.3, h * 0.5, 2.0) }));
        }
        // Top landing at height 1.0m
        let landing = w.create_body(BodyDef::static_body(Vec3::new(5.5, 0.5, 0.0)));
        w.attach_shape(landing, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(1.6, 0.5, 2.0) }));

        let mut cc = CharacterController::new(Vec3::new(0.5, 0.92, 0.0), 0.35, 0.55);
        cc.step_height = 0.35;
        for _ in 0..10 {
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
        }
        let mut total_steps: usize = 0;
        for _ in 0..100 {
            let res = cc.move_and_slide(&mut w, Vec3::new(3.5, 0.0, 0.0), dt);
            if res.stepped_up {
                total_steps += 1;
            }
        }
        assert!(total_steps >= 4);
        assert!(cc.pos.x > 4.0);
        assert!((cc.feet_pos().y - 1.0).abs() < 0.08);
        assert!(cc.grounded);
    }

    // 5. Moving kinematic platform velocity inheritance + dynamic crate push impulse
    {
        let mut w = PhysicsWorld::default();
        let mut p_def = BodyDef::kinematic(Vec3::new(0.0, -0.25, 0.0));
        p_def.vel = Vec3::new(0.0, 0.0, 3.0);
        let plat = w.create_body(p_def);
        w.attach_shape(plat, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(3.0, 0.25, 3.0) }));

        let mut cc = CharacterController::new(Vec3::new(0.0, 0.92, 0.0), 0.35, 0.55);
        for _ in 0..10 {
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
        }
        let z0 = cc.pos.z;
        for _ in 0..30 {
            let p_pos = w.get_body_pos(plat);
            w.set_body_transform(plat, p_pos.add(Vec3::new(0.0, 0.0, 3.0 * dt)), Quat::IDENTITY);
            cc.move_and_slide(&mut w, Vec3::ZERO, dt);
        }
        // Carried along +Z by moving platform with zero wish_vel!
        assert!(cc.pos.z - z0 > 1.2);
        assert!(cc.platform_vel.z > 2.5);

        // Push a dynamic box sitting on a static floor.
        let mut w3 = PhysicsWorld::default();
        let fl = w3.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w3.attach_shape(fl, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));
        let crate_body = w3.create_body(BodyDef::dynamic(Vec3::new(1.2, 0.5, 0.0)));
        let mut sdef = ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) });
        sdef.material.density = 10.0;
        w3.attach_shape(crate_body, sdef);

        let mut cc3 = CharacterController::new(Vec3::new(0.0, 0.92, 0.0), 0.35, 0.55);
        for _ in 0..45 {
            cc3.move_and_slide(&mut w3, Vec3::new(4.0, 0.0, 0.0), dt);
            w3.step(dt);
        }
        assert!(w3.get_body_pos(crate_body).x > 1.4);
    }
}
