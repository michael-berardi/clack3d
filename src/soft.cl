// Clack3D — Two-Way Coupled XPBD Soft Bodies (SoftRope & SoftCloth).
//
// Extended Position Based Dynamics (Macklin et al. 2016) with:
//   - SoftRope: distance + 2-hop bend constraints, world/body pin anchors, gravity, damping,
//     and two-way rigid-body collision & impulse feedback via PhysicsWorld.
//   - SoftCloth: rows x cols grid with structural + shear + bend constraints, pin helpers,
//     aerodynamic triangle wind, and two-way rigid-body collision & impulse feedback.

use crate::handle::*;
use crate::math::*;
use crate::shapes::*;
use crate::solver::BodyType;
use crate::world::*;

/// Single XPBD mass-point particle.
#[derive(Clone, Copy, Debug)]
pub struct SoftParticle {
    pub pos: Vec3,
    pub prev_pos: Vec3,
    pub vel: Vec3,
    /// Inverse mass (`0.0` for world-pinned immovable particles).
    pub inv_mass: f32,
    /// Collision thickness radius.
    pub radius: f32,
}

/// XPBD pairwise distance constraint with compliance and accumulated Lagrange multiplier.
#[derive(Clone, Copy, Debug)]
pub struct DistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_len: f32,
    pub compliance: f32,
    pub lambda: f32,
}

/// Two-way coupled attachment pinning a soft-body particle to a `PhysicsWorld` rigid body.
#[derive(Clone, Copy, Debug)]
pub struct BodyPin {
    pub particle: usize,
    pub body: BodyId,
    pub local_anchor: Vec3,
    pub compliance: f32,
}

// =========================================================================
// Shared XPBD Constraint & Rigid-Body Collision / Feedback Solvers
// =========================================================================

fn solve_distance_xpbd(particles: &mut [SoftParticle], c: &mut DistanceConstraint, inv_dt2: f32) {
    let wa = particles[c.a].inv_mass;
    let wb = particles[c.b].inv_mass;
    let w_sum = wa + wb;
    if w_sum <= 1.0e-12 {
        return;
    }
    let delta = particles[c.a].pos.sub(particles[c.b].pos);
    let len = delta.length();
    if len <= 1.0e-7 {
        return;
    }
    let err = len - c.rest_len;
    let alpha_tilde = c.compliance * inv_dt2;
    let dlambda = (-err - alpha_tilde * c.lambda) / (w_sum + alpha_tilde);
    if !dlambda.is_finite() {
        return;
    }
    c.lambda = c.lambda + dlambda;
    let corr = delta.mul(dlambda / len);
    if wa > 0.0 {
        particles[c.a].pos = particles[c.a].pos.add(corr.mul(wa));
    }
    if wb > 0.0 {
        particles[c.b].pos = particles[c.b].pos.sub(corr.mul(wb));
    }
}

fn solve_constraints_sweep(
    particles: &mut [SoftParticle],
    constraints: &mut [DistanceConstraint],
    inv_dt2: f32,
    reverse: bool,
) {
    let n = constraints.len();
    if reverse {
        let mut i = n;
        while i > 0 {
            i -= 1;
            solve_distance_xpbd(particles, &mut constraints[i], inv_dt2);
        }
    } else {
        for i in 0..n {
            solve_distance_xpbd(particles, &mut constraints[i], inv_dt2);
        }
    }
}

fn is_particle_pinned_to_body(body_pins: &[BodyPin], particle: usize, body: BodyId) -> bool {
    for i in 0..body_pins.len() {
        if body_pins[i].particle == particle && body_pins[i].body == body {
            return true;
        }
    }
    false
}

fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = p.sub(b);
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a.add(ab.mul(v));
    }

    let cp = p.sub(c);
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a.add(ac.mul(w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b.add(c.sub(b).mul(w));
    }

    let denom = 1.0 / (va + vb + vc).max(1.0e-12);
    let v = vb * denom;
    let w = vc * denom;
    a.add(ab.mul(v)).add(ac.mul(w))
}

/// Test a particle sphere `(p_world, p_radius)` against a world-positioned shape.
/// Returns `Some((contact_world, outward_normal_world, penetration))` when overlapping.
fn collide_particle_shape(
    geom: &ShapeGeometry,
    world_xf: Transform,
    p_world: Vec3,
    p_radius: f32,
) -> Option<(Vec3, Vec3, f32)> {
    let local_p = world_xf.inv_transform_point(p_world);

    match geom {
        ShapeGeometry::Sphere { radius } => {
            let dist = local_p.length();
            let min_d = *radius + p_radius;
            if dist < min_d {
                let local_n = if dist > 1.0e-6 { local_p.mul(1.0 / dist) } else { Vec3::Y };
                let world_n = world_xf.rot.rotate(local_n);
                let contact = world_xf.transform_point(local_n.mul(*radius));
                return Some((contact, world_n, min_d - dist));
            }
            None
        }
        ShapeGeometry::Box { half } => {
            let clamped = local_p.clamp(half.neg(), *half);
            let diff = local_p.sub(clamped);
            let d2 = diff.length_sq();
            if d2 > 1.0e-12 {
                let dist = d2.sqrt();
                if dist < p_radius {
                    let local_n = diff.mul(1.0 / dist);
                    let world_n = world_xf.rot.rotate(local_n);
                    let contact = world_xf.transform_point(clamped);
                    return Some((contact, world_n, p_radius - dist));
                }
                return None;
            }
            // Particle center is inside the box: push out along shallowest face.
            let dx = half.x - local_p.x.abs();
            let dy = half.y - local_p.y.abs();
            let dz = half.z - local_p.z.abs();
            let (local_n, surface, pen) = if dx <= dy && dx <= dz {
                let s: f32 = if local_p.x >= 0.0 { 1.0 } else { -1.0 };
                (Vec3::new(s, 0.0, 0.0), Vec3::new(s * half.x, local_p.y, local_p.z), dx + p_radius)
            } else if dy <= dz {
                let s: f32 = if local_p.y >= 0.0 { 1.0 } else { -1.0 };
                (Vec3::new(0.0, s, 0.0), Vec3::new(local_p.x, s * half.y, local_p.z), dy + p_radius)
            } else {
                let s: f32 = if local_p.z >= 0.0 { 1.0 } else { -1.0 };
                (Vec3::new(0.0, 0.0, s), Vec3::new(local_p.x, local_p.y, s * half.z), dz + p_radius)
            };
            let world_n = world_xf.rot.rotate(local_n);
            let contact = world_xf.transform_point(surface);
            Some((contact, world_n, pen))
        }
        ShapeGeometry::Capsule { half_height, radius } => {
            let cy = local_p.y.clamp(-(*half_height), *half_height);
            let axis_p = Vec3::new(0.0, cy, 0.0);
            let diff = local_p.sub(axis_p);
            let dist = diff.length();
            let min_d = *radius + p_radius;
            if dist < min_d {
                let local_n = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { Vec3::X };
                let world_n = world_xf.rot.rotate(local_n);
                let contact = world_xf.transform_point(axis_p.add(local_n.mul(*radius)));
                return Some((contact, world_n, min_d - dist));
            }
            None
        }
        ShapeGeometry::Cylinder { half_height, radius } => {
            let r_xz = (local_p.x * local_p.x + local_p.z * local_p.z).sqrt();
            let cy = local_p.y.clamp(-(*half_height), *half_height);
            let scale = if r_xz > *radius && r_xz > 1.0e-8 { *radius / r_xz } else { 1.0 };
            let clamped = Vec3::new(local_p.x * scale, cy, local_p.z * scale);
            let diff = local_p.sub(clamped);
            let d2 = diff.length_sq();
            if d2 > 1.0e-12 {
                let dist = d2.sqrt();
                if dist < p_radius {
                    let local_n = diff.mul(1.0 / dist);
                    let world_n = world_xf.rot.rotate(local_n);
                    let contact = world_xf.transform_point(clamped);
                    return Some((contact, world_n, p_radius - dist));
                }
                return None;
            }
            let dr = *radius - r_xz;
            let dy = *half_height - local_p.y.abs();
            let (local_n, surface, pen) = if dr <= dy {
                let n = if r_xz > 1.0e-6 {
                    Vec3::new(local_p.x / r_xz, 0.0, local_p.z / r_xz)
                } else {
                    Vec3::X
                };
                (n, Vec3::new(n.x * (*radius), local_p.y, n.z * (*radius)), dr + p_radius)
            } else {
                let s: f32 = if local_p.y >= 0.0 { 1.0 } else { -1.0 };
                (Vec3::new(0.0, s, 0.0), Vec3::new(local_p.x, s * (*half_height), local_p.z), dy + p_radius)
            };
            let world_n = world_xf.rot.rotate(local_n);
            let contact = world_xf.transform_point(surface);
            Some((contact, world_n, pen))
        }
        ShapeGeometry::ConvexHull(hull) => {
            if hull.faces.is_empty() {
                return None;
            }
            let mut max_sd: f32 = -1.0e30;
            let mut best_face: usize = 0;
            for fi in 0..hull.faces.len() {
                let sd = hull.faces[fi].normal.dot(local_p) - hull.faces[fi].d;
                if sd > max_sd {
                    max_sd = sd;
                    best_face = fi;
                }
            }
            if max_sd < p_radius {
                let local_n = hull.faces[best_face].normal;
                let world_n = world_xf.rot.rotate(local_n);
                let contact = world_xf.transform_point(local_p.sub(local_n.mul(max_sd)));
                return Some((contact, world_n, p_radius - max_sd));
            }
            None
        }
        ShapeGeometry::HeightField(hf) => {
            if let Some((h, local_n)) = hf.sample(local_p.x, local_p.z) {
                if local_p.y - p_radius < h && local_p.y > h - 2.0 {
                    let pen = (h + p_radius) - local_p.y;
                    let world_n = world_xf.rot.rotate(local_n);
                    let contact = world_xf.transform_point(Vec3::new(local_p.x, h, local_p.z));
                    return Some((contact, world_n, pen));
                }
            }
            None
        }
        ShapeGeometry::TriangleMesh(mesh) => {
            let query = Aabb::from_center_half(local_p, Vec3::splat(p_radius + 0.01));
            let mut tris: Vec<u32> = Vec::new();
            mesh.query_aabb(query, &mut tris);
            let mut best_d2 = p_radius * p_radius;
            let mut hit: Option<(Vec3, Vec3, f32)> = None;
            for ti in 0..tris.len() {
                let base = (tris[ti] as usize) * 3;
                if base + 2 >= mesh.indices.len() {
                    continue;
                }
                let a = mesh.vertices[mesh.indices[base] as usize];
                let b = mesh.vertices[mesh.indices[base + 1] as usize];
                let c = mesh.vertices[mesh.indices[base + 2] as usize];
                let cp = closest_point_on_triangle(local_p, a, b, c);
                let diff = local_p.sub(cp);
                let d2 = diff.length_sq();
                if d2 < best_d2 {
                    best_d2 = d2;
                    let dist = d2.sqrt();
                    let tri_n = b.sub(a).cross(c.sub(a)).normalize_or(Vec3::Y);
                    let local_n = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { tri_n };
                    hit = Some((
                        world_xf.transform_point(cp),
                        world_xf.rot.rotate(local_n),
                        p_radius - dist,
                    ));
                }
            }
            hit
        }
    }
}

fn particles_aabb(particles: &[SoftParticle]) -> Aabb {
    let mut aabb = Aabb::EMPTY;
    for i in 0..particles.len() {
        let p = particles[i];
        let r = Vec3::splat(p.radius);
        aabb = aabb.include_point(p.pos.sub(r)).include_point(p.pos.add(r));
    }
    aabb
}

/// Collect candidate rigid shapes overlapping the soft body's expanded AABB.
fn collect_candidate_shapes(world: &PhysicsWorld, aabb: Aabb, filter: Filter) -> Vec<usize> {
    let expanded = aabb.expand(0.05);
    let mut out: Vec<usize> = Vec::new();
    for si in 0..world.shapes.len() {
        let s = &world.shapes[si];
        if !s.alive || !s.enabled || s.is_sensor {
            continue;
        }
        if !filter.should_collide(s.filter) {
            continue;
        }
        let b = &world.bodies[s.body_idx];
        if !b.alive {
            continue;
        }
        let body_xf = Transform::new(b.pos, b.rot);
        let shape_aabb = s.geometry.compute_aabb(body_xf.mul(s.local_transform));
        if shape_aabb.overlaps(expanded) {
            out.push(si);
        }
    }
    out
}

/// Project particles out of static/kinematic shapes with Coulomb tangential friction.
fn project_static_collisions(
    particles: &mut [SoftParticle],
    body_pins: &[BodyPin],
    world: &PhysicsWorld,
    candidates: &[usize],
    soft_friction: f32,
    sub_dt: f32,
    apply_friction: bool,
) {
    for ci in 0..candidates.len() {
        let s = &world.shapes[candidates[ci]];
        let b = &world.bodies[s.body_idx];
        if b.body_type == BodyType::Dynamic {
            continue;
        }
        let world_xf = Transform::new(b.pos, b.rot).mul(s.local_transform);
        let shape_aabb = s.geometry.compute_aabb(world_xf);
        let comb_fric = Material::combine_friction(soft_friction, s.material.friction).clamp(0.0, 1.0);

        for pi in 0..particles.len() {
            if particles[pi].inv_mass <= 0.0 || is_particle_pinned_to_body(body_pins, pi, b.id) {
                continue;
            }
            let p_pos = particles[pi].pos;
            let p_rad = particles[pi].radius;
            if !shape_aabb.expand(p_rad).contains_point(p_pos) {
                continue;
            }
            if let Some((contact, normal, pen)) = collide_particle_shape(&s.geometry, world_xf, p_pos, p_rad) {
                if pen <= 0.0 {
                    continue;
                }
                let mut next_pos = p_pos.add(normal.mul(pen));
                if apply_friction && comb_fric > 0.0 {
                    let r = contact.sub(b.pos);
                    let body_disp = b.vel.add(b.ang_vel.cross(r)).mul(sub_dt);
                    let rel_disp = next_pos.sub(particles[pi].prev_pos).sub(body_disp);
                    let rel_t = rel_disp.sub(normal.mul(rel_disp.dot(normal)));
                    let rel_t_len = rel_t.length();
                    if rel_t_len > 1.0e-7 {
                        let max_t = comb_fric * pen;
                        let corr = if rel_t_len <= max_t {
                            rel_t
                        } else {
                            rel_t.mul(max_t / rel_t_len)
                        };
                        next_pos = next_pos.sub(corr);
                    }
                }
                particles[pi].pos = next_pos;
            }
        }
    }
}

/// Resolve collisions between soft particles and dynamic rigid bodies with two-way
/// momentum-conserving impulse feedback (called once per full step `dt`).
fn resolve_dynamic_collisions_two_way(
    particles: &mut [SoftParticle],
    body_pins: &[BodyPin],
    world: &mut PhysicsWorld,
    candidates: &[usize],
    soft_friction: f32,
    dt: f32,
) {
    let mut pending_impulses: Vec<(BodyId, Vec3, Vec3)> = Vec::new();

    for ci in 0..candidates.len() {
        let s_idx = candidates[ci];
        let b_idx = world.shapes[s_idx].body_idx;
        if world.bodies[b_idx].body_type != BodyType::Dynamic {
            continue;
        }
        let b_id = world.bodies[b_idx].id;
        let b_pos = world.bodies[b_idx].pos;
        let b_rot = world.bodies[b_idx].rot;
        let b_vel = world.bodies[b_idx].vel;
        let b_ang = world.bodies[b_idx].ang_vel;
        let b_inv_m = world.bodies[b_idx].inv_mass;
        let b_inv_i = if !world.bodies[b_idx].fixed_rotation {
            Mat3::world_inv_inertia(b_rot, world.bodies[b_idx].inv_inertia_local)
        } else {
            Mat3::ZERO
        };

        let world_xf = Transform::new(b_pos, b_rot).mul(world.shapes[s_idx].local_transform);
        let shape_aabb = world.shapes[s_idx].geometry.compute_aabb(world_xf);
        let comb_fric = Material::combine_friction(soft_friction, world.shapes[s_idx].material.friction).clamp(0.0, 1.0);

        for pi in 0..particles.len() {
            let w_p = particles[pi].inv_mass;
            if w_p <= 0.0 || is_particle_pinned_to_body(body_pins, pi, b_id) {
                continue;
            }
            let p_pos = particles[pi].pos;
            let p_rad = particles[pi].radius;
            if !shape_aabb.expand(p_rad).contains_point(p_pos) {
                continue;
            }
            if let Some((contact, normal, pen)) = collide_particle_shape(&world.shapes[s_idx].geometry, world_xf, p_pos, p_rad) {
                if pen <= 0.0 {
                    continue;
                }
                let r = contact.sub(b_pos);
                let rn = r.cross(normal);
                let w_body = b_inv_m + rn.dot(b_inv_i.mul_vec(rn));
                let w_sum = w_p + w_body;
                if w_sum <= 1.0e-12 {
                    continue;
                }

                // Positional separation split by inverse mass.
                let p_share = w_p / w_sum;
                particles[pi].pos = p_pos.add(normal.mul(pen * p_share));

                // Velocity-level impulse with Baumgarte position bias (stable at full step dt).
                let v_body = b_vel.add(b_ang.cross(r));
                let v_rel = particles[pi].vel.sub(v_body);
                let vn = v_rel.dot(normal);
                let bias = 0.35 * pen / dt;
                let j_n = ((-vn).max(0.0) + bias) / w_sum;

                let mut impulse_on_p = normal.mul(j_n);
                if comb_fric > 0.0 {
                    let vt = v_rel.sub(normal.mul(vn));
                    let vt_len = vt.length();
                    if vt_len > 1.0e-6 {
                        let jt = (vt_len / w_sum).min(comb_fric * j_n);
                        impulse_on_p = impulse_on_p.sub(vt.mul(jt / vt_len));
                    }
                }

                if impulse_on_p.is_finite() {
                    particles[pi].vel = particles[pi].vel.add(impulse_on_p.mul(w_p));
                    pending_impulses.push((b_id, impulse_on_p.neg(), contact));
                }
            }
        }
    }

    for i in 0..pending_impulses.len() {
        let (bid, imp, pt) = pending_impulses[i];
        world.apply_impulse(bid, imp, pt);
    }
}

/// Sync static/kinematic body pins before constraint iterations.
fn sync_kinematic_body_pins(particles: &mut [SoftParticle], body_pins: &[BodyPin], world: &PhysicsWorld) {
    for i in 0..body_pins.len() {
        let pin = body_pins[i];
        if pin.particle >= particles.len() || !world.is_body_valid(pin.body) {
            continue;
        }
        let b_idx = pin.body.index as usize;
        let b = &world.bodies[b_idx];
        if b.body_type != BodyType::Dynamic {
            let anchor_w = Transform::new(b.pos, b.rot).transform_point(pin.local_anchor);
            particles[pin.particle].pos = anchor_w;
            particles[pin.particle].prev_pos = anchor_w;
            let r = anchor_w.sub(b.pos);
            particles[pin.particle].vel = b.vel.add(b.ang_vel.cross(r));
        }
    }
}

/// Gently pull soft particles toward dynamic body pin anchors during XPBD substeps.
fn project_dynamic_body_pins_pos(
    particles: &mut [SoftParticle],
    body_pins: &[BodyPin],
    world: &PhysicsWorld,
    inv_dt2: f32,
) {
    for i in 0..body_pins.len() {
        let pin = body_pins[i];
        if pin.particle >= particles.len() || !world.is_body_valid(pin.body) {
            continue;
        }
        let b_idx = pin.body.index as usize;
        let b = &world.bodies[b_idx];
        if b.body_type != BodyType::Dynamic {
            continue;
        }
        let anchor_w = Transform::new(b.pos, b.rot).transform_point(pin.local_anchor);
        let diff = particles[pin.particle].pos.sub(anchor_w);
        let dist = diff.length();
        if dist <= 1.0e-7 {
            continue;
        }
        let dir = diff.mul(1.0 / dist);
        let w_p = particles[pin.particle].inv_mass;
        if w_p <= 0.0 {
            continue;
        }
        let r = anchor_w.sub(b.pos);
        let rn = r.cross(dir);
        let inv_i = if b.fixed_rotation {
            Mat3::ZERO
        } else {
            Mat3::world_inv_inertia(b.rot, b.inv_inertia_local)
        };
        let w_body = b.inv_mass + rn.dot(inv_i.mul_vec(rn));
        let denom = w_p + w_body + pin.compliance * inv_dt2;
        if denom <= 1.0e-12 {
            continue;
        }
        let dlambda = dist / denom;
        particles[pin.particle].pos = particles[pin.particle].pos.sub(dir.mul(dlambda * w_p));
    }
}

/// Apply momentum-conserving two-way impulse feedback between dynamic rigid bodies
/// and their attached soft-body particles (called once per full step `dt`).
fn resolve_dynamic_body_pins_two_way(
    particles: &mut [SoftParticle],
    body_pins: &[BodyPin],
    world: &mut PhysicsWorld,
    dt: f32,
) {
    let inv_dt = 1.0 / dt;
    let inv_dt2 = inv_dt * inv_dt;

    for i in 0..body_pins.len() {
        let pin = body_pins[i];
        if pin.particle >= particles.len() || !world.is_body_valid(pin.body) {
            continue;
        }
        let b_idx = pin.body.index as usize;
        if world.bodies[b_idx].body_type != BodyType::Dynamic {
            continue;
        }
        let b_pos = world.bodies[b_idx].pos;
        let b_rot = world.bodies[b_idx].rot;
        let b_vel = world.bodies[b_idx].vel;
        let b_ang = world.bodies[b_idx].ang_vel;
        let anchor_w = Transform::new(b_pos, b_rot).transform_point(pin.local_anchor);

        let err = particles[pin.particle].pos.sub(anchor_w);
        let r = anchor_w.sub(b_pos);
        let v_anchor = b_vel.add(b_ang.cross(r));
        let v_rel = particles[pin.particle].vel.sub(v_anchor);

        // Target velocity change combining velocity damping and positional Baumgarte bias.
        let target_dv = v_rel.add(err.mul(0.35 * inv_dt));
        let mag = target_dv.length();
        if mag <= 1.0e-7 {
            continue;
        }
        let dir = target_dv.mul(1.0 / mag);
        let w_p = particles[pin.particle].inv_mass;
        let rn = r.cross(dir);
        let inv_i = if world.bodies[b_idx].fixed_rotation {
            Mat3::ZERO
        } else {
            Mat3::world_inv_inertia(b_rot, world.bodies[b_idx].inv_inertia_local)
        };
        let w_body = world.bodies[b_idx].inv_mass + rn.dot(inv_i.mul_vec(rn));
        let denom = w_p + w_body + pin.compliance * inv_dt2;
        if denom <= 1.0e-12 {
            continue;
        }

        let j = mag / denom;
        let impulse = dir.mul(j);
        if impulse.is_finite() {
            if w_p > 0.0 {
                particles[pin.particle].vel = particles[pin.particle].vel.sub(impulse.mul(w_p));
            }
            world.apply_impulse(pin.body, impulse, anchor_w);
        }
    }
}

// =========================================================================
// SoftRope (1D XPBD Chain with Distance + 2-Hop Bend + Two-Way Coupling)
// =========================================================================

#[derive(Clone, Debug)]
pub struct SoftRope {
    pub particles: Vec<SoftParticle>,
    pub distance_constraints: Vec<DistanceConstraint>,
    pub bend_constraints: Vec<DistanceConstraint>,
    pub body_pins: Vec<BodyPin>,
    pub gravity: Vec3,
    pub damping: f32,
    pub friction: f32,
    pub substeps: usize,
    pub iterations: usize,
    pub filter: Filter,
}

impl SoftRope {
    /// Create a rope chain between `start` and `end` with `segments` links (`segments + 1` particles).
    pub fn new(start: Vec3, end: Vec3, segments: usize, total_mass: f32, radius: f32) -> SoftRope {
        SoftRope::from_endpoints(start, end, segments, total_mass, radius)
    }

    pub fn from_endpoints(
        start: Vec3,
        end: Vec3,
        segments: usize,
        total_mass: f32,
        radius: f32,
    ) -> SoftRope {
        let segs = segments.max(1);
        let count = segs + 1;
        let p_mass = (total_mass.max(1.0e-4)) / (count as f32);
        let inv_m = 1.0 / p_mass;
        let rad = radius.max(1.0e-3);

        let mut particles: Vec<SoftParticle> = Vec::new();
        for i in 0..count {
            let t = (i as f32) / (segs as f32);
            let pos = start.lerp(end, t);
            particles.push(SoftParticle {
                pos,
                prev_pos: pos,
                vel: Vec3::ZERO,
                inv_mass: inv_m,
                radius: rad,
            });
        }

        let mut distance_constraints: Vec<DistanceConstraint> = Vec::new();
        for i in 0..segs {
            let rest = particles[i].pos.distance(particles[i + 1].pos).max(1.0e-5);
            distance_constraints.push(DistanceConstraint {
                a: i,
                b: i + 1,
                rest_len: rest,
                compliance: 1.0e-6,
                lambda: 0.0,
            });
        }

        let mut bend_constraints: Vec<DistanceConstraint> = Vec::new();
        if count >= 3 {
            for i in 0..(count - 2) {
                let rest = particles[i].pos.distance(particles[i + 2].pos).max(1.0e-5);
                bend_constraints.push(DistanceConstraint {
                    a: i,
                    b: i + 2,
                    rest_len: rest,
                    compliance: 5.0e-3,
                    lambda: 0.0,
                });
            }
        }

        SoftRope {
            particles,
            distance_constraints,
            bend_constraints,
            body_pins: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 0.4,
            friction: 0.4,
            substeps: 4,
            iterations: 6,
            filter: Filter::ALL,
        }
    }

    pub fn set_compliance(&mut self, stretch_compliance: f32, bend_compliance: f32) {
        let sc = stretch_compliance.max(0.0);
        let bc = bend_compliance.max(0.0);
        for i in 0..self.distance_constraints.len() {
            self.distance_constraints[i].compliance = sc;
        }
        for i in 0..self.bend_constraints.len() {
            self.bend_constraints[i].compliance = bc;
        }
    }

    /// Pin particle `idx` immovably at `world_pos`.
    pub fn pin_particle(&mut self, idx: usize, world_pos: Vec3) {
        if idx < self.particles.len() {
            self.particles[idx].pos = world_pos;
            self.particles[idx].prev_pos = world_pos;
            self.particles[idx].vel = Vec3::ZERO;
            self.particles[idx].inv_mass = 0.0;
        }
    }

    /// Unpin particle `idx` and assign it `particle_mass`.
    pub fn unpin_particle(&mut self, idx: usize, particle_mass: f32) {
        if idx < self.particles.len() && particle_mass > 1.0e-6 {
            self.particles[idx].inv_mass = 1.0 / particle_mass;
        }
    }

    /// Attach particle `idx` to a rigid body in `PhysicsWorld` (two-way coupled for dynamic bodies).
    pub fn attach_to_body(&mut self, idx: usize, body: BodyId, local_anchor: Vec3, compliance: f32) {
        if idx >= self.particles.len() {
            return;
        }
        self.detach_body_pin(idx);
        self.body_pins.push(BodyPin {
            particle: idx,
            body,
            local_anchor,
            compliance: compliance.max(0.0),
        });
    }

    pub fn detach_body_pin(&mut self, idx: usize) {
        let mut next: Vec<BodyPin> = Vec::new();
        for i in 0..self.body_pins.len() {
            if self.body_pins[i].particle != idx {
                next.push(self.body_pins[i]);
            }
        }
        self.body_pins = next;
    }

    pub fn total_length(&self) -> f32 {
        let mut len: f32 = 0.0;
        for i in 1..self.particles.len() {
            len = len + self.particles[i - 1].pos.distance(self.particles[i].pos);
        }
        len
    }

    pub fn world_aabb(&self) -> Aabb {
        particles_aabb(&self.particles)
    }

    pub fn is_finite(&self) -> bool {
        for i in 0..self.particles.len() {
            if !self.particles[i].pos.is_finite() || !self.particles[i].vel.is_finite() {
                return false;
            }
        }
        true
    }

    /// Advance the XPBD rope simulation by `dt` seconds with two-way `PhysicsWorld` coupling.
    pub fn step(&mut self, world: &mut PhysicsWorld, dt: f32) {
        if dt <= 1.0e-6 || self.particles.is_empty() {
            return;
        }
        let substeps = self.substeps.max(1);
        let iters = self.iterations.max(1);
        let sub_dt = dt / (substeps as f32);
        let inv_dt = 1.0 / sub_dt;
        let inv_dt2 = inv_dt * inv_dt;
        let damp = 1.0 / (1.0 + self.damping.max(0.0) * sub_dt);

        let mut last_candidates: Vec<usize> = Vec::new();

        for _ in 0..substeps {
            sync_kinematic_body_pins(&mut self.particles, &self.body_pins, world);

            // 1. Symplectic Euler prediction.
            for i in 0..self.particles.len() {
                if self.particles[i].inv_mass <= 0.0 {
                    self.particles[i].prev_pos = self.particles[i].pos;
                    continue;
                }
                let v = self.particles[i].vel.add(self.gravity.mul(sub_dt)).mul(damp);
                self.particles[i].prev_pos = self.particles[i].pos;
                self.particles[i].vel = v;
                self.particles[i].pos = self.particles[i].pos.add(v.mul(sub_dt));
            }

            let candidates = collect_candidate_shapes(world, self.world_aabb(), self.filter);

            // Reset per-substep XPBD Lagrange multipliers.
            for i in 0..self.distance_constraints.len() {
                self.distance_constraints[i].lambda = 0.0;
            }
            for i in 0..self.bend_constraints.len() {
                self.bend_constraints[i].lambda = 0.0;
            }

            // 2. Symmetric Gauss-Seidel XPBD constraint projection iterations.
            for it in 0..iters {
                let rev = (it & 1) == 1;
                solve_constraints_sweep(&mut self.particles, &mut self.distance_constraints, inv_dt2, rev);
                solve_constraints_sweep(&mut self.particles, &mut self.bend_constraints, inv_dt2, rev);
                project_dynamic_body_pins_pos(&mut self.particles, &self.body_pins, world, inv_dt2);
                project_static_collisions(
                    &mut self.particles,
                    &self.body_pins,
                    world,
                    &candidates,
                    self.friction,
                    sub_dt,
                    true,
                );
            }

            // 3. Derive post-substep velocities.
            for i in 0..self.particles.len() {
                if self.particles[i].inv_mass <= 0.0 {
                    continue;
                }
                let v = self.particles[i].pos.sub(self.particles[i].prev_pos).mul(inv_dt);
                self.particles[i].vel = if v.is_finite() { v } else { Vec3::ZERO };
            }
            last_candidates = candidates;
        }

        // 4. Two-way dynamic body pins & dynamic rigid-body impulse feedback (once per full dt).
        resolve_dynamic_body_pins_two_way(&mut self.particles, &self.body_pins, world, dt);
        resolve_dynamic_collisions_two_way(
            &mut self.particles,
            &self.body_pins,
            world,
            &last_candidates,
            self.friction,
            dt,
        );
    }
}

// =========================================================================
// SoftCloth (2D XPBD Grid with Structural + Shear + Bend + Wind + Two-Way Coupling)
// =========================================================================

#[derive(Clone, Debug)]
pub struct SoftCloth {
    pub rows: usize,
    pub cols: usize,
    pub particles: Vec<SoftParticle>,
    pub structural: Vec<DistanceConstraint>,
    pub shear: Vec<DistanceConstraint>,
    pub bend: Vec<DistanceConstraint>,
    pub body_pins: Vec<BodyPin>,
    pub gravity: Vec3,
    pub wind: Vec3,
    pub wind_drag: f32,
    pub damping: f32,
    pub friction: f32,
    pub substeps: usize,
    pub iterations: usize,
    pub filter: Filter,
}

impl SoftCloth {
    /// Create a horizontal `rows x cols` cloth grid in the XZ plane centered at `center`.
    pub fn new(center: Vec3, rows: usize, cols: usize, spacing: f32, total_mass: f32) -> SoftCloth {
        let r = rows.max(2);
        let c = cols.max(2);
        let sp = spacing.max(1.0e-3);
        let half_w = 0.5 * ((c - 1) as f32) * sp;
        let half_d = 0.5 * ((r - 1) as f32) * sp;
        let origin = Vec3::new(center.x - half_w, center.y, center.z - half_d);
        SoftCloth::grid(origin, Vec3::X, Vec3::Z, r, c, sp, total_mass, (sp * 0.25).clamp(0.01, 0.06))
    }

    /// Create an arbitrarily oriented `rows x cols` cloth grid starting at `origin` along `axis_u` (cols) and `axis_v` (rows).
    pub fn grid(
        origin: Vec3,
        axis_u: Vec3,
        axis_v: Vec3,
        rows: usize,
        cols: usize,
        spacing: f32,
        total_mass: f32,
        particle_radius: f32,
    ) -> SoftCloth {
        let r_cnt = rows.max(2);
        let c_cnt = cols.max(2);
        let sp = spacing.max(1.0e-3);
        let u = axis_u.normalize_or(Vec3::X);
        let v = axis_v.normalize_or(Vec3::Z);
        let total_pts = r_cnt * c_cnt;
        let p_mass = total_mass.max(1.0e-4) / (total_pts as f32);
        let inv_m = 1.0 / p_mass;
        let rad = particle_radius.max(1.0e-3);

        let mut particles: Vec<SoftParticle> = Vec::new();
        for r in 0..r_cnt {
            for c in 0..c_cnt {
                let pos = origin
                    .add(u.mul((c as f32) * sp))
                    .add(v.mul((r as f32) * sp));
                particles.push(SoftParticle {
                    pos,
                    prev_pos: pos,
                    vel: Vec3::ZERO,
                    inv_mass: inv_m,
                    radius: rad,
                });
            }
        }

        let mut structural: Vec<DistanceConstraint> = Vec::new();
        let mut shear: Vec<DistanceConstraint> = Vec::new();
        let mut bend: Vec<DistanceConstraint> = Vec::new();

        for r in 0..r_cnt {
            for c in 0..c_cnt {
                let idx = r * c_cnt + c;
                // Structural (1-hop orthogonal)
                if c + 1 < c_cnt {
                    let nb = idx + 1;
                    structural.push(DistanceConstraint {
                        a: idx,
                        b: nb,
                        rest_len: particles[idx].pos.distance(particles[nb].pos),
                        compliance: 1.0e-6,
                        lambda: 0.0,
                    });
                }
                if r + 1 < r_cnt {
                    let nb = (r + 1) * c_cnt + c;
                    structural.push(DistanceConstraint {
                        a: idx,
                        b: nb,
                        rest_len: particles[idx].pos.distance(particles[nb].pos),
                        compliance: 1.0e-6,
                        lambda: 0.0,
                    });
                }
                // Shear (diagonals)
                if r + 1 < r_cnt && c + 1 < c_cnt {
                    let d1 = (r + 1) * c_cnt + (c + 1);
                    shear.push(DistanceConstraint {
                        a: idx,
                        b: d1,
                        rest_len: particles[idx].pos.distance(particles[d1].pos),
                        compliance: 2.0e-5,
                        lambda: 0.0,
                    });
                    let top_r = idx + 1;
                    let bot_l = (r + 1) * c_cnt + c;
                    shear.push(DistanceConstraint {
                        a: top_r,
                        b: bot_l,
                        rest_len: particles[top_r].pos.distance(particles[bot_l].pos),
                        compliance: 2.0e-5,
                        lambda: 0.0,
                    });
                }
                // Bend (2-hop orthogonal)
                if c + 2 < c_cnt {
                    let nb = idx + 2;
                    bend.push(DistanceConstraint {
                        a: idx,
                        b: nb,
                        rest_len: particles[idx].pos.distance(particles[nb].pos),
                        compliance: 5.0e-3,
                        lambda: 0.0,
                    });
                }
                if r + 2 < r_cnt {
                    let nb = (r + 2) * c_cnt + c;
                    bend.push(DistanceConstraint {
                        a: idx,
                        b: nb,
                        rest_len: particles[idx].pos.distance(particles[nb].pos),
                        compliance: 5.0e-3,
                        lambda: 0.0,
                    });
                }
            }
        }

        SoftCloth {
            rows: r_cnt,
            cols: c_cnt,
            particles,
            structural,
            shear,
            bend,
            body_pins: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            wind: Vec3::ZERO,
            wind_drag: 0.6,
            damping: 0.6,
            friction: 0.5,
            substeps: 4,
            iterations: 6,
            filter: Filter::ALL,
        }
    }

    pub fn index(&self, r: usize, c: usize) -> usize {
        r * self.cols + c
    }

    pub fn particle_pos(&self, r: usize, c: usize) -> Vec3 {
        self.particles[r * self.cols + c].pos
    }

    pub fn set_compliances(&mut self, structural: f32, shear: f32, bend: f32) {
        let sc = structural.max(0.0);
        let sh = shear.max(0.0);
        let bd = bend.max(0.0);
        for i in 0..self.structural.len() { self.structural[i].compliance = sc; }
        for i in 0..self.shear.len() { self.shear[i].compliance = sh; }
        for i in 0..self.bend.len() { self.bend[i].compliance = bd; }
    }

    pub fn set_wind(&mut self, wind: Vec3, drag: f32) {
        self.wind = wind;
        self.wind_drag = drag.max(0.0);
    }

    pub fn pin_particle(&mut self, r: usize, c: usize) {
        if r < self.rows && c < self.cols {
            let idx = r * self.cols + c;
            self.particles[idx].inv_mass = 0.0;
            self.particles[idx].vel = Vec3::ZERO;
        }
    }

    pub fn pin_particle_at(&mut self, r: usize, c: usize, world_pos: Vec3) {
        if r < self.rows && c < self.cols {
            let idx = r * self.cols + c;
            self.particles[idx].pos = world_pos;
            self.particles[idx].prev_pos = world_pos;
            self.particles[idx].vel = Vec3::ZERO;
            self.particles[idx].inv_mass = 0.0;
        }
    }

    pub fn unpin_particle(&mut self, r: usize, c: usize, particle_mass: f32) {
        if r < self.rows && c < self.cols && particle_mass > 1.0e-6 {
            let idx = r * self.cols + c;
            self.particles[idx].inv_mass = 1.0 / particle_mass;
        }
    }

    /// Pin all 4 corners of the cloth grid.
    pub fn pin_corners(&mut self) {
        let lr = self.rows - 1;
        let lc = self.cols - 1;
        self.pin_particle(0, 0);
        self.pin_particle(0, lc);
        self.pin_particle(lr, 0);
        self.pin_particle(lr, lc);
    }

    /// Pin the two top corners `(0, 0)` and `(0, cols - 1)`.
    pub fn pin_top_corners(&mut self) {
        let lc = self.cols - 1;
        self.pin_particle(0, 0);
        self.pin_particle(0, lc);
    }

    /// Pin the entire first row `(0, 0..cols)`.
    pub fn pin_top_row(&mut self) {
        for c in 0..self.cols {
            self.pin_particle(0, c);
        }
    }

    pub fn attach_to_body(&mut self, r: usize, c: usize, body: BodyId, local_anchor: Vec3, compliance: f32) {
        if r >= self.rows || c >= self.cols {
            return;
        }
        let idx = r * self.cols + c;
        let mut next: Vec<BodyPin> = Vec::new();
        for i in 0..self.body_pins.len() {
            if self.body_pins[i].particle != idx {
                next.push(self.body_pins[i]);
            }
        }
        next.push(BodyPin {
            particle: idx,
            body,
            local_anchor,
            compliance: compliance.max(0.0),
        });
        self.body_pins = next;
    }

    pub fn world_aabb(&self) -> Aabb {
        particles_aabb(&self.particles)
    }

    pub fn is_finite(&self) -> bool {
        for i in 0..self.particles.len() {
            if !self.particles[i].pos.is_finite() || !self.particles[i].vel.is_finite() {
                return false;
            }
        }
        true
    }

    fn apply_wind_triangle(&self, a: usize, b: usize, c: usize, acc: &mut [Vec3]) {
        let pa = self.particles[a].pos;
        let pb = self.particles[b].pos;
        let pc = self.particles[c].pos;
        let cross = pb.sub(pa).cross(pc.sub(pa));
        let twice_area = cross.length();
        if twice_area <= 1.0e-8 {
            return;
        }
        let normal = cross.mul(1.0 / twice_area);
        let area = 0.5 * twice_area;
        let v_tri = self.particles[a].vel
            .add(self.particles[b].vel)
            .add(self.particles[c].vel)
            .mul(1.0 / 3.0);
        let v_rel = self.wind.sub(v_tri);
        let vn = v_rel.dot(normal);
        // Aerodynamic pressure force proportional to area * |v_rel| * (v_rel · n) * n.
        let force = normal.mul(self.wind_drag * area * vn * v_rel.length() * (1.0 / 3.0));
        if force.is_finite() {
            acc[a] = acc[a].add(force);
            acc[b] = acc[b].add(force);
            acc[c] = acc[c].add(force);
        }
    }

    /// Advance the XPBD cloth simulation by `dt` seconds with aerodynamic wind and two-way `PhysicsWorld` coupling.
    pub fn step(&mut self, world: &mut PhysicsWorld, dt: f32) {
        if dt <= 1.0e-6 || self.particles.is_empty() {
            return;
        }
        let substeps = self.substeps.max(1);
        let iters = self.iterations.max(1);
        let sub_dt = dt / (substeps as f32);
        let inv_dt = 1.0 / sub_dt;
        let inv_dt2 = inv_dt * inv_dt;
        let damp = 1.0 / (1.0 + self.damping.max(0.0) * sub_dt);
        let has_wind = self.wind_drag > 0.0 && self.wind.length_sq() > 1.0e-10;
        let n_pts = self.particles.len();

        let mut last_candidates: Vec<usize> = Vec::new();

        for _ in 0..substeps {
            sync_kinematic_body_pins(&mut self.particles, &self.body_pins, world);

            // 1. Optional aerodynamic wind forces per triangle.
            let mut wind_forces: Vec<Vec3> = vec![Vec3::ZERO; n_pts];
            if has_wind {
                for r in 0..(self.rows - 1) {
                    for c in 0..(self.cols - 1) {
                        let i00 = r * self.cols + c;
                        let i10 = i00 + 1;
                        let i01 = (r + 1) * self.cols + c;
                        let i11 = i01 + 1;
                        self.apply_wind_triangle(i00, i10, i11, &mut wind_forces);
                        self.apply_wind_triangle(i00, i11, i01, &mut wind_forces);
                    }
                }
            }

            // 2. Symplectic Euler prediction.
            for i in 0..n_pts {
                let w = self.particles[i].inv_mass;
                if w <= 0.0 {
                    self.particles[i].prev_pos = self.particles[i].pos;
                    continue;
                }
                let accel = self.gravity.add(wind_forces[i].mul(w));
                let v = self.particles[i].vel.add(accel.mul(sub_dt)).mul(damp);
                self.particles[i].prev_pos = self.particles[i].pos;
                self.particles[i].vel = v;
                self.particles[i].pos = self.particles[i].pos.add(v.mul(sub_dt));
            }

            let candidates = collect_candidate_shapes(world, self.world_aabb(), self.filter);

            // Reset per-substep Lagrange multipliers.
            for i in 0..self.structural.len() { self.structural[i].lambda = 0.0; }
            for i in 0..self.shear.len() { self.shear[i].lambda = 0.0; }
            for i in 0..self.bend.len() { self.bend[i].lambda = 0.0; }

            // 3. Symmetric Gauss-Seidel XPBD constraint projection iterations.
            for it in 0..iters {
                let rev = (it & 1) == 1;
                solve_constraints_sweep(&mut self.particles, &mut self.structural, inv_dt2, rev);
                solve_constraints_sweep(&mut self.particles, &mut self.shear, inv_dt2, rev);
                solve_constraints_sweep(&mut self.particles, &mut self.bend, inv_dt2, rev);
                project_dynamic_body_pins_pos(&mut self.particles, &self.body_pins, world, inv_dt2);
                project_static_collisions(
                    &mut self.particles,
                    &self.body_pins,
                    world,
                    &candidates,
                    self.friction,
                    sub_dt,
                    true,
                );
            }

            // 4. Derive velocities.
            for i in 0..n_pts {
                if self.particles[i].inv_mass <= 0.0 {
                    continue;
                }
                let v = self.particles[i].pos.sub(self.particles[i].prev_pos).mul(inv_dt);
                self.particles[i].vel = if v.is_finite() { v } else { Vec3::ZERO };
            }
            last_candidates = candidates;
        }

        // 5. Two-way dynamic body pins & dynamic rigid-body impulse feedback (once per full dt).
        resolve_dynamic_body_pins_two_way(&mut self.particles, &self.body_pins, world, dt);
        resolve_dynamic_collisions_two_way(
            &mut self.particles,
            &self.body_pins,
            world,
            &last_candidates,
            self.friction,
            dt,
        );
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

#[test]
fn test_soft_rope_catenary_hang_and_two_way_feedback() {
    let mut world = PhysicsWorld::default();

    // 1. Pin both ends of a slack rope at y = 5.0 and verify symmetric catenary sag under gravity.
    let mut rope = SoftRope::new(Vec3::new(-2.0, 5.0, 0.0), Vec3::new(2.0, 5.0, 0.0), 12, 2.0, 0.03);
    rope.pin_particle(0, Vec3::new(-1.5, 5.0, 0.0));
    rope.pin_particle(12, Vec3::new(1.5, 5.0, 0.0));
    rope.damping = 1.2;

    for _ in 0..180 {
        rope.step(&mut world, 1.0 / 60.0);
    }

    assert!(rope.is_finite());
    // Endpoints remain pinned.
    assert!(rope.particles[0].pos.distance(Vec3::new(-1.5, 5.0, 0.0)) < 1.0e-5);
    assert!(rope.particles[12].pos.distance(Vec3::new(1.5, 5.0, 0.0)) < 1.0e-5);

    // Midpoint sags significantly below endpoints and is lowest point of symmetric catenary.
    let mid_y = rope.particles[6].pos.y;
    assert!(mid_y < 4.3);
    assert!(mid_y > 2.5);
    assert!(mid_y <= rope.particles[3].pos.y);
    assert!(mid_y <= rope.particles[9].pos.y);
    // Left/right symmetry.
    assert!((rope.particles[3].pos.y - rope.particles[9].pos.y).abs() < 0.02);
    // Rope stays nearly inextensible (rest length = 4.0).
    let len = rope.total_length();
    assert!(len > 3.9 && len < 4.15);

    // 2. Two-way coupling: hang a dynamic rigid body from the free bottom end of a vertical rope.
    let mut world2 = PhysicsWorld::default();
    let ball = world2.create_body(BodyDef::dynamic(Vec3::new(0.0, 3.0, 0.0)));
    world2.attach_shape(ball, ShapeDef::new(ShapeGeometry::Sphere { radius: 0.25 }));

    let mut hang_rope = SoftRope::new(Vec3::new(0.0, 5.0, 0.0), Vec3::new(0.0, 3.0, 0.0), 8, 1.0, 0.02);
    hang_rope.pin_particle(0, Vec3::new(0.0, 5.0, 0.0));
    hang_rope.attach_to_body(8, ball, Vec3::ZERO, 1.0e-5);

    for _ in 0..90 {
        world2.step(1.0 / 60.0);
        hang_rope.step(&mut world2, 1.0 / 60.0);
    }

    assert!(hang_rope.is_finite());
    let ball_pos = world2.get_body_pos(ball);
    assert!(ball_pos.is_finite());
    // Free-falling ball for 1.5s would be at y = -8.04; two-way coupled rope holds it near y ~ 2.5..3.1!
    assert!(ball_pos.y > 2.2 && ball_pos.y < 3.3);
}

#[test]
fn test_soft_cloth_drapes_over_static_sphere_and_wind() {
    let mut world = PhysicsWorld::default();
    let sphere_center = Vec3::new(0.0, 1.0, 0.0);
    let sphere_r: f32 = 0.6;
    let sphere = world.create_body(BodyDef::static_body(sphere_center));
    world.attach_shape(sphere, ShapeDef::new(ShapeGeometry::Sphere { radius: sphere_r }));

    // Horizontal 9x9 cloth hovering just above the sphere.
    let mut cloth = SoftCloth::new(Vec3::new(0.0, 1.85, 0.0), 9, 9, 0.22, 1.5);
    cloth.damping = 0.8;

    for _ in 0..160 {
        cloth.step(&mut world, 1.0 / 60.0);
    }

    assert!(cloth.is_finite());

    // Center particle rests cleanly on top of the sphere; corners drape down below sphere top.
    let center_p = cloth.particle_pos(4, 4);
    let corner_p = cloth.particle_pos(0, 0);
    assert!(center_p.y >= sphere_center.y + sphere_r - 0.02);
    assert!(corner_p.y < center_p.y - 0.25);

    // Every cloth particle stays cleanly outside the static sphere (zero clipping / zero NaN).
    for i in 0..cloth.particles.len() {
        let p = cloth.particles[i].pos;
        assert!(p.is_finite());
        let d = p.distance(sphere_center);
        assert!(d >= sphere_r - 0.015);
    }

    // Wind test on top-pinned curtain cloth: wind in +Z pushes bottom row forward in +Z.
    let mut wind_world = PhysicsWorld::default();
    let mut curtain = SoftCloth::grid(
        Vec3::new(-0.5, 3.0, 0.0),
        Vec3::X,
        Vec3::new(0.0, -1.0, 0.0),
        6,
        6,
        0.2,
        1.0,
        0.02,
    );
    curtain.pin_top_corners();
    curtain.set_wind(Vec3::new(0.0, 0.0, 8.0), 1.0);

    for _ in 0..90 {
        curtain.step(&mut wind_world, 1.0 / 60.0);
    }
    assert!(curtain.is_finite());
    let bottom_mid = curtain.particle_pos(5, 3);
    assert!(bottom_mid.z > 0.15);
}
