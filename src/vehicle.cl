// Clack3D — N-Wheel Raycast Vehicle Controller with:
//   - Per-wheel spring-damper raycast suspension (ignoring chassis body automatically)
//   - Anti-roll bar load transfer between paired axle wheels
//   - Ackermann steering geometry
//   - Simplified Pacejka Magic Formula longitudinal & lateral tire forces + friction circle
//   - Implicit unconditionally-stable wheel spin integration
//   - Throttle, brake, handbrake, automatic/manual transmission, and RPM/gear calculation

use crate::handle::*;
use crate::math::*;
use crate::solver::BodyType;
use crate::world::*;

#[derive(Clone, Copy, Debug)]
pub struct WheelSpec {
    /// Wheel suspension hardpoint in chassis local space.
    pub attachment_point: Vec3,
    /// Suspension rest length (meters).
    pub rest_length: f32,
    /// Tire radius (meters).
    pub radius: f32,
    /// Spring stiffness k (N/m).
    pub stiffness: f32,
    /// Damper coefficient c (N*s/m).
    pub damping: f32,
    /// Maximum steering angle (radians); 0 for non-steerable wheels.
    pub max_steer: f32,
    /// Whether engine drive torque is delivered to this wheel.
    pub driven: bool,
    /// Tire grip multiplier (1.0 = nominal asphalt).
    pub grip_scale: f32,
    /// Local suspension travel axis (default: -Y).
    pub suspension_axis: Vec3,
    /// Index of paired wheel on opposite side of axle for anti-roll bar (-1 = none).
    pub anti_roll_pair: i32,
    /// Anti-roll bar stiffness (N/m).
    pub anti_roll_stiffness: f32,
    /// Whether handbrake locks this wheel (typically rear axle).
    pub handbrake_affected: bool,
}

impl WheelSpec {
    pub fn new(
        attachment_point: Vec3,
        rest_length: f32,
        radius: f32,
        stiffness: f32,
        damping: f32,
        max_steer: f32,
        driven: bool,
        grip_scale: f32,
    ) -> WheelSpec {
        WheelSpec {
            attachment_point,
            rest_length: rest_length.max(0.05),
            radius: radius.max(0.05),
            stiffness: stiffness.max(10.0),
            damping: damping.max(0.0),
            max_steer: max_steer.max(0.0),
            driven,
            grip_scale: grip_scale.max(0.05),
            suspension_axis: Vec3::new(0.0, -1.0, 0.0),
            anti_roll_pair: -1,
            anti_roll_stiffness: 0.0,
            handbrake_affected: max_steer <= 1.0e-4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WheelState {
    pub in_contact: bool,
    pub compression: f32,
    pub prev_compression: f32,
    pub suspension_length: f32,
    pub suspension_force: f32,
    pub steer_angle: f32,
    pub spin_angle: f32,
    pub angular_velocity: f32,
    pub slip_ratio: f32,
    pub slip_angle: f32,
    pub longitudinal_force: f32,
    pub lateral_force: f32,
    pub contact_point: Vec3,
    pub contact_normal: Vec3,
    pub contact_body: BodyId,
}

impl WheelState {
    pub fn default(rest_length: f32) -> WheelState {
        WheelState {
            in_contact: false,
            compression: 0.0,
            prev_compression: 0.0,
            suspension_length: rest_length,
            suspension_force: 0.0,
            steer_angle: 0.0,
            spin_angle: 0.0,
            angular_velocity: 0.0,
            slip_ratio: 0.0,
            slip_angle: 0.0,
            longitudinal_force: 0.0,
            lateral_force: 0.0,
            contact_point: Vec3::ZERO,
            contact_normal: Vec3::Y,
            contact_body: BodyId::INVALID,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VehicleInput {
    /// Throttle in [-1, 1] (negative requests reverse when moving slowly or stopped).
    pub throttle: f32,
    /// Service brake pedal in [0, 1].
    pub brake: f32,
    /// Steering in [-1, 1] (+1 steers left / positive yaw around +Y when forward is +Z).
    pub steer: f32,
    /// Handbrake lock (rear axle lock + reduced rear lateral grip).
    pub handbrake: bool,
}

impl VehicleInput {
    pub const ZERO: VehicleInput = VehicleInput {
        throttle: 0.0,
        brake: 0.0,
        steer: 0.0,
        handbrake: false,
    };
}

#[derive(Clone, Debug)]
pub struct VehicleConfig {
    /// Local forward axis of chassis (default +Z).
    pub forward_axis: Vec3,
    /// Local up axis of chassis (default +Y).
    pub up_axis: Vec3,
    /// Peak engine torque (N*m).
    pub peak_torque: f32,
    /// Maximum brake torque per wheel (N*m).
    pub max_brake_torque: f32,
    /// Handbrake torque per affected wheel (N*m).
    pub handbrake_torque: f32,
    /// Rotational inertia per wheel (kg*m^2).
    pub wheel_inertia: f32,
    /// Base tire friction coefficient mu.
    pub base_friction: f32,
    /// Rolling resistance coefficient.
    pub rolling_resistance: f32,
    /// Aerodynamic drag coefficient (N / (m/s)^2).
    pub aero_drag: f32,
    /// Forward gear ratios (1st..Nth gear).
    pub gear_ratios: Vec<f32>,
    /// Reverse gear ratio (negative magnitude stored as positive).
    pub reverse_ratio: f32,
    /// Differential final drive ratio.
    pub final_drive: f32,
    pub idle_rpm: f32,
    pub max_rpm: f32,
    pub shift_up_rpm: f32,
    pub shift_down_rpm: f32,
    pub auto_transmission: bool,
    pub ray_filter: Filter,
}

impl VehicleConfig {
    pub fn default() -> VehicleConfig {
        VehicleConfig {
            forward_axis: Vec3::Z,
            up_axis: Vec3::Y,
            peak_torque: 420.0,
            max_brake_torque: 2400.0,
            handbrake_torque: 3600.0,
            wheel_inertia: 1.2,
            base_friction: 1.1,
            rolling_resistance: 0.015,
            aero_drag: 0.35,
            gear_ratios: vec![3.4, 2.15, 1.48, 1.12, 0.88],
            reverse_ratio: 3.1,
            final_drive: 3.7,
            idle_rpm: 900.0,
            max_rpm: 7000.0,
            shift_up_rpm: 5800.0,
            shift_down_rpm: 2300.0,
            auto_transmission: true,
            ray_filter: Filter::ALL,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VehicleController {
    pub chassis: BodyId,
    pub config: VehicleConfig,
    pub wheels: Vec<WheelSpec>,
    pub states: Vec<WheelState>,

    // Drivetrain telemetry
    pub rpm: f32,
    /// Current gear: -1 = Reverse, 0 = Neutral, 1..=N = Forward gear.
    pub gear: i32,
    pub forward_speed: f32,
    pub wheelbase: f32,
    pub track_width: f32,
}

impl VehicleController {
    pub fn new(chassis: BodyId, wheels: Vec<WheelSpec>, config: VehicleConfig) -> VehicleController {
        let mut states: Vec<WheelState> = Vec::with_capacity(wheels.len());
        for i in 0..wheels.len() {
            states.push(WheelState::default(wheels[i].rest_length));
        }

        let fwd = config.forward_axis.normalize_or(Vec3::Z);
        let up = config.up_axis.normalize_or(Vec3::Y);
        let left = up.cross(fwd).normalize_or(Vec3::X);

        // Auto-compute wheelbase and steerable track width for Ackermann geometry.
        let mut min_long: f32 = 1.0e30;
        let mut max_long: f32 = -1.0e30;
        let mut min_lat: f32 = 1.0e30;
        let mut max_lat: f32 = -1.0e30;
        for i in 0..wheels.len() {
            let p = wheels[i].attachment_point;
            let lg = p.dot(fwd);
            if lg < min_long { min_long = lg; }
            if lg > max_long { max_long = lg; }
            if wheels[i].max_steer > 1.0e-4 {
                let lt = p.dot(left);
                if lt < min_lat { min_lat = lt; }
                if lt > max_lat { max_lat = lt; }
            }
        }
        let wheelbase = if max_long > min_long { max_long - min_long } else { 2.5 };
        let track_width = if max_lat > min_lat { max_lat - min_lat } else { 1.5 };

        VehicleController {
            chassis,
            config,
            wheels,
            states,
            rpm: 900.0,
            gear: 1,
            forward_speed: 0.0,
            wheelbase,
            track_width,
        }
    }

    /// Build a standard 4-wheel car spec helper (FL, FR, RL, RR) with anti-roll pairs configured.
    pub fn standard_four_wheels(
        half_track: f32,
        front_z: f32,
        rear_z: f32,
        attach_y: f32,
        rest_length: f32,
        radius: f32,
        stiffness: f32,
        damping: f32,
        anti_roll: f32,
    ) -> Vec<WheelSpec> {
        let mut fl = WheelSpec::new(Vec3::new(half_track, attach_y, front_z), rest_length, radius, stiffness, damping, 0.55, false, 1.0);
        let mut fr = WheelSpec::new(Vec3::new(-half_track, attach_y, front_z), rest_length, radius, stiffness, damping, 0.55, false, 1.0);
        let mut rl = WheelSpec::new(Vec3::new(half_track, attach_y, rear_z), rest_length, radius, stiffness, damping, 0.0, true, 1.05);
        let mut rr = WheelSpec::new(Vec3::new(-half_track, attach_y, rear_z), rest_length, radius, stiffness, damping, 0.0, true, 1.05);

        fl.anti_roll_pair = 1;
        fl.anti_roll_stiffness = anti_roll;
        fr.anti_roll_pair = 0;
        fr.anti_roll_stiffness = anti_roll;
        rl.anti_roll_pair = 3;
        rl.anti_roll_stiffness = anti_roll;
        rr.anti_roll_pair = 2;
        rr.anti_roll_stiffness = anti_roll;

        vec![fl, fr, rl, rr]
    }

    pub fn grounded_wheel_count(&self) -> usize {
        let mut count: usize = 0;
        for i in 0..self.states.len() {
            if self.states[i].in_contact {
                count += 1;
            }
        }
        count
    }

    /// Compute suspension, anti-roll, Ackermann steering, RPM/gear, and Pacejka tire forces,
    /// applying net forces & torques to the chassis body. Call once before `world.step(dt)`.
    pub fn update(&mut self, world: &mut PhysicsWorld, input: VehicleInput, dt: f32) {
        if dt <= 0.0 || !world.is_body_valid(self.chassis) {
            return;
        }
        let n_wheels = self.wheels.len();
        if n_wheels == 0 {
            return;
        }

        let xf = world.get_body_transform(self.chassis);
        let chassis_vel = world.get_body_vel(self.chassis);
        let chassis_ang_vel = world.get_body_ang_vel(self.chassis);

        let local_fwd = self.config.forward_axis.normalize_or(Vec3::Z);
        let local_up = self.config.up_axis.normalize_or(Vec3::Y);
        let local_left = local_up.cross(local_fwd).normalize_or(Vec3::X);

        let world_fwd = xf.rot.rotate(local_fwd).normalize_or(Vec3::Z);
        let world_up = xf.rot.rotate(local_up).normalize_or(Vec3::Y);
        let world_left = xf.rot.rotate(local_left).normalize_or(Vec3::X);

        self.forward_speed = chassis_vel.dot(world_fwd);

        let throttle_in = input.throttle.clamp(-1.0, 1.0);
        let brake_in = input.brake.clamp(0.0, 1.0);
        let steer_in = input.steer.clamp(-1.0, 1.0);

        // 1. Ackermann steering angles + per-wheel raycast suspension.
        let mut base_susp_forces: Vec<f32> = vec![0.0; n_wheels];
        let mut world_attach_pts: Vec<Vec3> = vec![Vec3::ZERO; n_wheels];
        let mut world_susp_dirs: Vec<Vec3> = vec![Vec3::new(0.0, -1.0, 0.0); n_wheels];
        let mut driven_count: usize = 0;

        for i in 0..n_wheels {
            let spec = self.wheels[i];
            if spec.driven {
                driven_count += 1;
            }

            // Ackermann geometry for steerable wheels.
            let steer_ang = if spec.max_steer > 1.0e-4 && steer_in.abs() > 1.0e-4 {
                let cmd = steer_in * spec.max_steer;
                let side = spec.attachment_point.dot(local_left);
                compute_ackermann_angle(cmd, side, self.wheelbase, self.track_width)
            } else {
                0.0
            };
            self.states[i].steer_angle = steer_ang;

            // Cast suspension ray from hardpoint along local suspension axis, ignoring chassis.
            let w_attach = xf.transform_point(spec.attachment_point);
            let w_down = xf.rot.rotate(spec.suspension_axis).normalize_or(world_up.neg());
            world_attach_pts[i] = w_attach;
            world_susp_dirs[i] = w_down;

            let ray = Ray::new(w_attach, w_down);
            let max_ray = spec.rest_length + spec.radius;
            let hit_opt = cast_ray_ignore_body(world, ray, max_ray, self.config.ray_filter, self.chassis);

            let prev_comp = self.states[i].compression;
            let was_in_contact = self.states[i].in_contact;
            self.states[i].prev_compression = prev_comp;

            if let Some(hit) = hit_opt {
                let susp_len = (hit.t - spec.radius).clamp(0.0, spec.rest_length);
                let comp = (spec.rest_length - susp_len).max(0.0);

                // Smooth compression velocity: point velocity on initial contact, finite diff once settled.
                let r_attach = w_attach.sub(xf.pos);
                let pt_vel = chassis_vel.add(chassis_ang_vel.cross(r_attach));
                let ground_vel = if world.is_body_valid(hit.body) {
                    world.get_body_vel(hit.body)
                } else {
                    Vec3::ZERO
                };
                let rel_v_down = pt_vel.sub(ground_vel).dot(w_down);
                let comp_vel = if was_in_contact {
                    0.5 * ((comp - prev_comp) / dt) + 0.5 * rel_v_down
                } else {
                    rel_v_down.max(0.0)
                };

                let raw_force = spec.stiffness * comp + spec.damping * comp_vel;
                let max_susp = spec.stiffness * spec.rest_length * 2.5;
                let clamped_force = raw_force.clamp(0.0, max_susp);

                self.states[i].in_contact = true;
                self.states[i].suspension_length = susp_len;
                self.states[i].compression = comp;
                self.states[i].contact_point = hit.point;
                self.states[i].contact_normal = hit.normal;
                self.states[i].contact_body = hit.body;
                base_susp_forces[i] = clamped_force;
            } else {
                self.states[i].in_contact = false;
                self.states[i].suspension_length = spec.rest_length;
                self.states[i].compression = 0.0;
                self.states[i].suspension_force = 0.0;
                self.states[i].longitudinal_force = 0.0;
                self.states[i].lateral_force = 0.0;
                self.states[i].slip_ratio = 0.0;
                self.states[i].slip_angle = 0.0;
                self.states[i].contact_body = BodyId::INVALID;
                base_susp_forces[i] = 0.0;
            }
        }

        // 2. Anti-roll bar load transfer between paired left/right wheels.
        let mut final_susp_forces = base_susp_forces.clone();
        for i in 0..n_wheels {
            let pair_i = self.wheels[i].anti_roll_pair;
            let k_arb = self.wheels[i].anti_roll_stiffness;
            if pair_i >= 0 && (pair_i as usize) > i && (pair_i as usize) < n_wheels && k_arb > 0.0 {
                let j = pair_i as usize;
                let travel_i = self.states[i].compression / self.wheels[i].rest_length.max(0.05);
                let travel_j = self.states[j].compression / self.wheels[j].rest_length.max(0.05);
                let arb_force = (travel_i - travel_j) * k_arb * self.wheels[i].rest_length;
                if self.states[i].in_contact {
                    final_susp_forces[i] = (final_susp_forces[i] + arb_force).max(0.0);
                }
                if self.states[j].in_contact {
                    final_susp_forces[j] = (final_susp_forces[j] - arb_force).max(0.0);
                }
            }
        }

        // 3. Drivetrain: RPM & Gear Calculation + Engine Torque.
        let mut avg_driven_omega: f32 = 0.0;
        if driven_count > 0 {
            for i in 0..n_wheels {
                if self.wheels[i].driven {
                    avg_driven_omega += self.states[i].angular_velocity;
                }
            }
            avg_driven_omega /= driven_count as f32;
        }

        // Automatic gear selection & reverse engagement.
        if self.config.auto_transmission {
            if throttle_in < -0.05 && self.forward_speed < 0.8 {
                self.gear = -1;
            } else if throttle_in > 0.05 && self.gear <= 0 && self.forward_speed > -0.8 {
                self.gear = 1;
            }
        }

        let current_ratio = self.active_gear_ratio();
        let wheel_rpm = avg_driven_omega.abs() * 60.0 / TAU;
        let target_rpm = (self.config.idle_rpm + wheel_rpm * current_ratio.abs() * self.config.final_drive)
            .clamp(self.config.idle_rpm, self.config.max_rpm);
        // Smooth RPM response.
        let rpm_alpha = (12.0 * dt).clamp(0.0, 1.0);
        self.rpm = self.rpm + (target_rpm - self.rpm) * rpm_alpha;

        if self.config.auto_transmission && self.gear >= 1 {
            let max_gear = self.config.gear_ratios.len() as i32;
            if self.rpm >= self.config.shift_up_rpm && self.gear < max_gear {
                self.gear += 1;
            } else if self.rpm <= self.config.shift_down_rpm && self.gear > 1 {
                self.gear -= 1;
            }
        }

        let eff_ratio = self.active_gear_ratio();
        let torque_factor = engine_torque_curve(self.rpm, self.config.idle_rpm, self.config.max_rpm);
        let eff_throttle = if self.gear < 0 {
            (-throttle_in).max(0.0)
        } else {
            throttle_in.max(0.0)
        };
        let total_drive_torque = self.config.peak_torque * torque_factor * eff_throttle * eff_ratio * self.config.final_drive;
        let per_driven_torque = if driven_count > 0 {
            total_drive_torque / (driven_count as f32)
        } else {
            0.0
        };

        // 4. Apply Suspension & Pacejka Tire Forces to Chassis.
        let mut net_force = Vec3::ZERO;
        let mut net_torque = Vec3::ZERO;

        for i in 0..n_wheels {
            let spec = self.wheels[i];
            let fz = final_susp_forces[i];
            self.states[i].suspension_force = fz;

            if !self.states[i].in_contact || fz <= 0.0 {
                // Free-spinning airborne wheel decays slowly.
                let drive_t = if spec.driven { per_driven_torque } else { 0.0 };
                let brake_t = self.config.max_brake_torque * brake_in
                    + if input.handbrake && spec.handbrake_affected { self.config.handbrake_torque } else { 0.0 };
                let mut w = self.states[i].angular_velocity + (drive_t / self.config.wheel_inertia) * dt;
                let w_brake = (brake_t / self.config.wheel_inertia) * dt;
                if w.abs() <= w_brake {
                    w = 0.0;
                } else {
                    w -= w.signum() * w_brake;
                }
                w *= (1.0 - 0.5 * dt).max(0.0);
                self.states[i].angular_velocity = w;
                self.states[i].spin_angle += w * dt;
                continue;
            }

            let normal = self.states[i].contact_normal;
            let contact_pt = self.states[i].contact_point;

            // Suspension force applied along contact normal / inverted suspension axis.
            let susp_dir = world_susp_dirs[i].neg();
            let susp_vec = susp_dir.mul(fz);
            let r_susp = world_attach_pts[i].sub(xf.pos);
            net_force = net_force.add(susp_vec);
            net_torque = net_torque.add(r_susp.cross(susp_vec));

            // Steered wheel forward & lateral axes projected onto contact plane.
            let steer_q = Quat::from_axis_angle(world_up, self.states[i].steer_angle);
            let steered_fwd = steer_q.rotate(world_fwd);
            let w_fwd = steered_fwd.sub(normal.mul(steered_fwd.dot(normal))).normalize_or(world_fwd);
            let w_left = normal.cross(w_fwd).normalize_or(world_left);

            // Ground-relative velocity at tire contact patch.
            let r_patch = contact_pt.sub(xf.pos);
            let mut v_patch = chassis_vel.add(chassis_ang_vel.cross(r_patch));
            if world.is_body_valid(self.states[i].contact_body) {
                let gb = self.states[i].contact_body;
                let g_vel = world.get_body_vel(gb);
                v_patch = v_patch.sub(g_vel);
            }

            let v_long = v_patch.dot(w_fwd);
            let v_lat = v_patch.dot(w_left);

            let mu = self.config.base_friction * spec.grip_scale;
            let max_grip = mu * fz;

            // Drive & brake torques on this wheel.
            let hb_active = input.handbrake && spec.handbrake_affected;
            let drive_t = if spec.driven && !hb_active { per_driven_torque } else { 0.0 };
            let brake_mag = self.config.max_brake_torque * brake_in
                + if hb_active { self.config.handbrake_torque } else { 0.0 };

            // Implicit unconditionally-stable wheel spin update.
            let v_denom = v_long.abs().max(2.0);
            let b_long: f32 = 10.0;
            let c_long: f32 = 1.65;
            let e_long: f32 = 0.4;
            let k_tire = (b_long * c_long * max_grip * spec.radius * spec.radius)
                / (self.config.wheel_inertia * v_denom).max(1.0e-3);

            let mut omega = self.states[i].angular_velocity;
            let omega_target = v_long / spec.radius;
            omega = (omega + (drive_t / self.config.wheel_inertia + k_tire * omega_target) * dt)
                / (1.0 + k_tire * dt);

            // Apply braking torque opposing current spin (never reverses wheel spin).
            let brake_dw = (brake_mag / self.config.wheel_inertia) * dt;
            if omega.abs() <= brake_dw {
                omega = 0.0;
            } else {
                omega -= omega.signum() * brake_dw;
            }

            self.states[i].angular_velocity = omega;
            self.states[i].spin_angle += omega * dt;

            // Longitudinal slip ratio & Pacejka Magic Formula force.
            let slip_ratio = ((omega * spec.radius - v_long) / v_denom).clamp(-1.5, 1.5);
            let mut fx = pacejka_magic(slip_ratio, b_long, c_long, max_grip, e_long);

            // Add rolling resistance and gentle low-speed brake holding.
            let rr_force = -self.config.rolling_resistance * fz * (v_long / v_long.abs().max(0.5));
            fx += rr_force;
            if brake_mag > 1.0 && v_long.abs() < 1.5 {
                let stop_f = (-v_long * max_grip * 1.5).clamp(-max_grip, max_grip);
                fx = (fx + stop_f).clamp(-max_grip, max_grip);
            }

            // Lateral slip angle & Pacejka Magic Formula force.
            let lat_grip = if hb_active { max_grip * 0.35 } else { max_grip };
            let b_lat: f32 = 8.0;
            let c_lat: f32 = 1.3;
            let e_lat: f32 = -0.5;
            let slip_angle = (-v_lat).atan2(v_long.abs().max(0.8));
            // Smooth low-speed taper prevents micro-jitter at rest while keeping steering crisp.
            let low_speed_damp = ((v_long.abs() + v_lat.abs()) * 2.5).clamp(0.0, 1.0);
            let mut fy = pacejka_magic(slip_angle, b_lat, c_lat, lat_grip, e_lat) * low_speed_damp;

            // Combined-slip friction circle clamp.
            let f_mag = (fx * fx + fy * fy).sqrt();
            if f_mag > max_grip && f_mag > 1.0e-5 {
                let scale = max_grip / f_mag;
                fx *= scale;
                fy *= scale;
            }

            self.states[i].slip_ratio = slip_ratio;
            self.states[i].slip_angle = slip_angle;
            self.states[i].longitudinal_force = fx;
            self.states[i].lateral_force = fy;

            // Apply tire forces slightly above contact patch (reduced roll-over leverage like real games).
            let force_pt = contact_pt.lerp(world_attach_pts[i], 0.35);
            let r_tire = force_pt.sub(xf.pos);
            let tire_vec = w_fwd.mul(fx).add(w_left.mul(fy));
            net_force = net_force.add(tire_vec);
            net_torque = net_torque.add(r_tire.cross(tire_vec));
        }

        // 5. Aerodynamic drag opposing velocity.
        let speed_sq = chassis_vel.length_sq();
        if speed_sq > 1.0e-4 && self.config.aero_drag > 0.0 {
            let speed = speed_sq.sqrt();
            let drag = chassis_vel.mul(-self.config.aero_drag * speed);
            net_force = net_force.add(drag);
        }

        if net_force.is_finite() {
            world.apply_force(self.chassis, net_force);
        }
        if net_torque.is_finite() {
            world.apply_torque(self.chassis, net_torque);
        }
    }

    pub fn active_gear_ratio(&self) -> f32 {
        if self.gear < 0 {
            -self.config.reverse_ratio
        } else if self.gear == 0 || self.config.gear_ratios.is_empty() {
            0.0
        } else {
            let idx = ((self.gear - 1) as usize).min(self.config.gear_ratios.len() - 1);
            self.config.gear_ratios[idx]
        }
    }
}

/// Simplified Pacejka Magic Formula: D * sin(C * atan(B * x - E * (B * x - atan(B * x)))).
pub fn pacejka_magic(x: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    let bx = b * x;
    let inner = bx - e * (bx - bx.atan());
    d * (c * inner.atan()).sin()
}

/// Ackermann steering geometry: inner wheel turns sharper than outer wheel.
/// `cmd_rad > 0` steers toward `+left`, so wheels with `side_left > 0` are inner wheels.
pub fn compute_ackermann_angle(cmd_rad: f32, side_left: f32, wheelbase: f32, track_width: f32) -> f32 {
    let abs_cmd = cmd_rad.abs();
    if abs_cmd < 1.0e-4 || wheelbase < 0.05 || track_width < 0.05 {
        return cmd_rad;
    }
    let tan_c = abs_cmd.tan();
    if tan_c < 1.0e-5 {
        return cmd_rad;
    }
    let turn_r = wheelbase / tan_c;
    let half_w = 0.5 * track_width;
    let is_inner = (cmd_rad > 0.0 && side_left > 0.0) || (cmd_rad < 0.0 && side_left < 0.0);
    let eff_r = if is_inner {
        (turn_r - half_w).max(0.2 * track_width)
    } else {
        turn_r + half_w
    };
    let ang = (wheelbase / eff_r).atan();
    if cmd_rad >= 0.0 { ang } else { -ang }
}

/// Smooth normalized engine torque curve in [0.55, 1.0] peaking around 65% of RPM range.
fn engine_torque_curve(rpm: f32, idle_rpm: f32, max_rpm: f32) -> f32 {
    let span = (max_rpm - idle_rpm).max(100.0);
    let norm = ((rpm - idle_rpm) / span).clamp(0.0, 1.0);
    let d = norm - 0.65;
    (1.0 - 0.85 * d * d).clamp(0.55, 1.0)
}

fn cast_ray_ignore_body(
    world: &PhysicsWorld,
    ray: Ray,
    max_t: f32,
    filter: Filter,
    ignore: BodyId,
) -> Option<RayHit> {
    let mut best_t = max_t;
    let mut best: Option<RayHit> = None;
    let inv_dir = ray.inv_dir();

    for si in 0..world.shapes.len() {
        let s = &world.shapes[si];
        if !s.alive || !s.enabled || s.is_sensor { continue; }
        if !filter.should_collide(s.filter) { continue; }
        let bi = s.body_idx;
        if !world.bodies[bi].alive || world.bodies[bi].id == ignore { continue; }
        let xf = Transform::new(world.bodies[bi].pos, world.bodies[bi].rot).mul(s.local_transform);
        let aabb = s.geometry.compute_aabb(xf);
        if aabb.ray_intersect(ray.origin, inv_dir, best_t).is_none() {
            continue;
        }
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

#[test]
fn test_vehicle_settle_throttle_and_steering() {
    let dt = 1.0 / 60.0;

    // Helper building a 1200 kg sedan on flat ground.
    let make_scene = || -> (PhysicsWorld, VehicleController) {
        let mut w = PhysicsWorld::default();
        let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
        w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(250.0, 0.5, 250.0) }));

        let mut c_def = BodyDef::dynamic(Vec3::new(0.0, 1.0, 0.0));
        c_def.linear_damping = 0.05;
        c_def.angular_damping = 0.25;
        c_def.allow_sleep = false;
        let chassis = w.create_body(c_def);

        // Box half (0.9, 0.35, 2.1) -> volume = 1.8 * 0.7 * 4.2 = 5.292 m^3 -> density 226.76 => ~1200 kg
        let mut s_def = ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(0.9, 0.35, 2.1) });
        s_def.material.density = 226.76;
        w.attach_shape(chassis, s_def);

        let wheels = VehicleController::standard_four_wheels(
            0.85,    // half_track
            1.35,    // front_z
            -1.35,   // rear_z
            -0.15,   // attach_y
            0.45,    // rest_length
            0.35,    // radius
            28000.0, // stiffness (~3000 N per wheel at ~0.11m sag)
            4200.0,  // damping
            6000.0,  // anti-roll
        );
        let vehicle = VehicleController::new(chassis, wheels, VehicleConfig::default());
        (w, vehicle)
    };

    // 1. Chassis settles cleanly on all 4 wheels with zero NaN and level attitude.
    let (mut w, mut car) = make_scene();
    for _ in 0..120 {
        car.update(&mut w, VehicleInput::ZERO, dt);
        w.step(dt);
    }
    let pos_settled = w.get_body_pos(car.chassis);
    let rot_settled = w.get_body_rot(car.chassis);
    let vel_settled = w.get_body_vel(car.chassis);
    assert!(pos_settled.is_finite());
    assert_eq!(car.grounded_wheel_count(), 4);
    // Expected equilibrium height: attach_y(-0.15) - susp_len(~0.34) - radius(0.35) => pos.y ~ 0.84
    assert!(pos_settled.y > 0.65 && pos_settled.y < 1.05);
    assert!(vel_settled.length() < 0.15);
    assert!(rot_settled.rotate(Vec3::Y).y > 0.99);

    // 2. Accelerates smoothly forward (+Z) under throttle, RPM rises and gears engage.
    let z0 = pos_settled.z;
    let mut max_rpm = car.rpm;
    for _ in 0..120 {
        let inp = VehicleInput { throttle: 0.9, brake: 0.0, steer: 0.0, handbrake: false };
        car.update(&mut w, inp, dt);
        w.step(dt);
        if car.rpm > max_rpm { max_rpm = car.rpm; }
    }
    let pos_accel = w.get_body_pos(car.chassis);
    assert!(pos_accel.is_finite());
    assert!(pos_accel.z > z0 + 8.0);
    assert!(car.forward_speed > 8.0);
    assert!(max_rpm > 1800.0);
    assert!(car.gear >= 1);

    // Verify braking slows the vehicle cleanly.
    let speed_before_brake = car.forward_speed;
    for _ in 0..60 {
        let inp = VehicleInput { throttle: 0.0, brake: 1.0, steer: 0.0, handbrake: false };
        car.update(&mut w, inp, dt);
        w.step(dt);
    }
    assert!(car.forward_speed < speed_before_brake * 0.45);

    // 3. Turns under steering (Ackermann inner > outer angle + clear lateral & yaw turn).
    let (mut w2, mut car2) = make_scene();
    for _ in 0..60 {
        car2.update(&mut w2, VehicleInput::ZERO, dt);
        w2.step(dt);
    }
    for _ in 0..120 {
        let inp = VehicleInput { throttle: 0.7, brake: 0.0, steer: 0.6, handbrake: false };
        car2.update(&mut w2, inp, dt);
        w2.step(dt);
    }
    let pos_turn = w2.get_body_pos(car2.chassis);
    let fwd_turn = w2.get_body_rot(car2.chassis).rotate(Vec3::Z);
    assert!(pos_turn.is_finite());
    // Positive steer turns left toward +X!
    assert!(car2.states[0].steer_angle > car2.states[1].steer_angle);
    assert!(pos_turn.x > 2.5);
    assert!(fwd_turn.x > 0.25);
}
