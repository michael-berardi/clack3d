// Clack3D — Flat C ABI / WebAssembly FFI Bindings (100% safe pure Clack, zero unsafe).
// Manages PhysicsWorld instances in a static Mutex<Vec<Option<PhysicsWorld>>> handle table.
// Compiles cleanly on native (cdylib / staticlib) and wasm32-unknown-unknown.

use std::sync::Mutex;

use crate::handle::{BodyId, Filter, JointId, Material, ShapeId};
use crate::joints::JointDef;
use crate::math::{Quat, Ray, Vec3};
use crate::shapes::ShapeGeometry;
use crate::solver::SolverConfig;
use crate::world::{BodyDef, PhysicsWorld, ShapeDef};

static WORLDS: Mutex<Vec<Option<PhysicsWorld>>> = Mutex::new(Vec::new());

fn pack_shape_id(id: ShapeId) -> u64 {
    if !id.is_valid() {
        return 0;
    }
    ((id.generation as u64) << 32) | (id.index as u64)
}

fn pack_joint_id(id: JointId) -> u64 {
    if !id.is_valid() {
        return 0;
    }
    ((id.generation as u64) << 32) | (id.index as u64)
}

fn unpack_joint_id(v: u64) -> JointId {
    JointId {
        index: (v & 0xFFFF_FFFF) as u32,
        generation: (v >> 32) as u32,
    }
}

fn make_material(density: f32, friction: f32, restitution: f32) -> Material {
    Material {
        friction: if friction.is_finite() { friction.max(0.0) } else { Material::DEFAULT.friction },
        restitution: if restitution.is_finite() { restitution.clamp(0.0, 1.0) } else { Material::DEFAULT.restitution },
        rolling_resistance: 0.0,
        density: if density.is_finite() { density.max(0.0) } else { Material::DEFAULT.density },
    }
}

fn with_world<R, F: FnOnce(&PhysicsWorld) -> R>(world: u32, default: R, f: F) -> R {
    if world == 0 {
        return default;
    }
    let idx = (world - 1) as usize;
    let guard = match WORLDS.lock() {
        Ok(g) => g,
        Err(_) => return default,
    };
    if idx >= guard.len() {
        return default;
    }
    match &guard[idx] {
        Some(w) => f(w),
        None => default,
    }
}

fn with_world_mut<R, F: FnOnce(&mut PhysicsWorld) -> R>(world: u32, default: R, f: F) -> R {
    if world == 0 {
        return default;
    }
    let idx = (world - 1) as usize;
    let mut guard = match WORLDS.lock() {
        Ok(g) => g,
        Err(_) => return default,
    };
    if idx >= guard.len() {
        return default;
    }
    match &mut guard[idx] {
        Some(w) => f(w),
        None => default,
    }
}

// -----------------------------------------------------------------------------
// World Lifecycle & Simulation
// -----------------------------------------------------------------------------

/// Create a new PhysicsWorld with gravity `(gx, gy, gz)` and return a 1-based handle (0 on error).
#[no_mangle]
pub extern "C" fn clack3d_world_create(gx: f32, gy: f32, gz: f32) -> u32 {
    let mut cfg = SolverConfig::default();
    let g = Vec3::new(gx, gy, gz);
    if g.is_finite() {
        cfg.gravity = g;
    }
    let world = PhysicsWorld::new(cfg);
    let mut guard = match WORLDS.lock() {
        Ok(g) => g,
        Err(_) => return 0,
    };
    for i in 0..guard.len() {
        if guard[i].is_none() {
            guard[i] = Some(world);
            return (i + 1) as u32;
        }
    }
    guard.push(Some(world));
    guard.len() as u32
}

/// Destroy a world handle and release its slot for reuse.
#[no_mangle]
pub extern "C" fn clack3d_world_destroy(world: u32) {
    if world == 0 {
        return;
    }
    let idx = (world - 1) as usize;
    let mut guard = match WORLDS.lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    if idx < guard.len() {
        guard[idx] = None;
    }
}

/// Advance the world simulation by `dt` seconds.
#[no_mangle]
pub extern "C" fn clack3d_world_step(world: u32, dt: f32) {
    if !dt.is_finite() || dt <= 0.0 {
        return;
    }
    with_world_mut(world, (), |w| {
        w.step(dt);
    });
}

/// Return the number of live bodies in the world.
#[no_mangle]
pub extern "C" fn clack3d_world_body_count(world: u32) -> u32 {
    with_world(world, 0, |w| w.stats().body_count as u32)
}

/// Return the number of active contacts recorded in the most recent step.
#[no_mangle]
pub extern "C" fn clack3d_world_contact_count(world: u32) -> u32 {
    with_world(world, 0, |w| w.stats().contact_count as u32)
}

/// Return the deterministic 64-bit FNV-1a state hash of all live dynamic bodies.
#[no_mangle]
pub extern "C" fn clack3d_world_state_hash(world: u32) -> u64 {
    with_world(world, 0, |w| w.state_hash())
}

/// Apply a radial blast impulse centered at `(ox, oy, oz)` with `radius` and `peak_impulse`.
#[no_mangle]
pub extern "C" fn clack3d_world_explode(
    world: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    radius: f32,
    peak_impulse: f32,
) {
    let origin = Vec3::new(ox, oy, oz);
    if !origin.is_finite() || !radius.is_finite() || !peak_impulse.is_finite() || radius <= 0.0 {
        return;
    }
    with_world_mut(world, (), |w| {
        w.explode(origin, radius, peak_impulse);
    });
}

// -----------------------------------------------------------------------------
// Bodies & Shapes
// -----------------------------------------------------------------------------

/// Create a body at `(x, y, z)`. `body_type`: 0 = Static, 1 = Kinematic, 2 = Dynamic.
/// Returns a packed 64-bit generational `BodyId` (0 if invalid world).
#[no_mangle]
pub extern "C" fn clack3d_body_create(
    world: u32,
    body_type: u32,
    x: f32,
    y: f32,
    z: f32,
) -> u64 {
    let pos = Vec3::new(x, y, z);
    let safe_pos = if pos.is_finite() { pos } else { Vec3::ZERO };
    let def = match body_type {
        0 => BodyDef::static_body(safe_pos),
        1 => BodyDef::kinematic(safe_pos),
        _ => BodyDef::dynamic(safe_pos),
    };
    with_world_mut(world, 0, |w| {
        let id = w.create_body(def);
        if id.is_valid() { id.to_u64() } else { 0 }
    })
}

/// Destroy a body and all attached shapes and joints.
#[no_mangle]
pub extern "C" fn clack3d_body_destroy(world: u32, body: u64) {
    let id = BodyId::from_u64(body);
    with_world_mut(world, (), |w| {
        w.destroy_body(id);
    });
}

/// Attach a box collider with half-extents `(hx, hy, hz)` and material properties to `body`.
#[no_mangle]
pub extern "C" fn clack3d_body_add_box(
    world: u32,
    body: u64,
    hx: f32,
    hy: f32,
    hz: f32,
    density: f32,
    friction: f32,
    restitution: f32,
) -> u64 {
    let id = BodyId::from_u64(body);
    let half = Vec3::new(
        if hx.is_finite() { hx.abs().max(1.0e-4) } else { 0.5 },
        if hy.is_finite() { hy.abs().max(1.0e-4) } else { 0.5 },
        if hz.is_finite() { hz.abs().max(1.0e-4) } else { 0.5 },
    );
    let mut def = ShapeDef::new(ShapeGeometry::Box { half });
    def.material = make_material(density, friction, restitution);
    with_world_mut(world, 0, |w| pack_shape_id(w.attach_shape(id, def)))
}

/// Attach a sphere collider with `radius` and material properties to `body`.
#[no_mangle]
pub extern "C" fn clack3d_body_add_sphere(
    world: u32,
    body: u64,
    radius: f32,
    density: f32,
    friction: f32,
    restitution: f32,
) -> u64 {
    let id = BodyId::from_u64(body);
    let r = if radius.is_finite() { radius.abs().max(1.0e-4) } else { 0.5 };
    let mut def = ShapeDef::new(ShapeGeometry::Sphere { radius: r });
    def.material = make_material(density, friction, restitution);
    with_world_mut(world, 0, |w| pack_shape_id(w.attach_shape(id, def)))
}

/// Attach a Y-aligned capsule collider with `half_height`, `radius`, and material properties to `body`.
#[no_mangle]
pub extern "C" fn clack3d_body_add_capsule(
    world: u32,
    body: u64,
    half_height: f32,
    radius: f32,
    density: f32,
    friction: f32,
    restitution: f32,
) -> u64 {
    let id = BodyId::from_u64(body);
    let hh = if half_height.is_finite() { half_height.abs().max(1.0e-4) } else { 0.5 };
    let r = if radius.is_finite() { radius.abs().max(1.0e-4) } else { 0.25 };
    let mut def = ShapeDef::new(ShapeGeometry::Capsule { half_height: hh, radius: r });
    def.material = make_material(density, friction, restitution);
    with_world_mut(world, 0, |w| pack_shape_id(w.attach_shape(id, def)))
}

// -----------------------------------------------------------------------------
// Body Kinematics & Forces
// -----------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn clack3d_body_pos_x(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_pos(id).x)
}

#[no_mangle]
pub extern "C" fn clack3d_body_pos_y(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_pos(id).y)
}

#[no_mangle]
pub extern "C" fn clack3d_body_pos_z(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_pos(id).z)
}

#[no_mangle]
pub extern "C" fn clack3d_body_rot_x(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_rot(id).x)
}

#[no_mangle]
pub extern "C" fn clack3d_body_rot_y(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_rot(id).y)
}

#[no_mangle]
pub extern "C" fn clack3d_body_rot_z(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_rot(id).z)
}

#[no_mangle]
pub extern "C" fn clack3d_body_rot_w(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, Quat::IDENTITY.w, |w| w.get_body_rot(id).w)
}

#[no_mangle]
pub extern "C" fn clack3d_body_vel_x(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_vel(id).x)
}

#[no_mangle]
pub extern "C" fn clack3d_body_vel_y(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_vel(id).y)
}

#[no_mangle]
pub extern "C" fn clack3d_body_vel_z(world: u32, body: u64) -> f32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0.0, |w| w.get_body_vel(id).z)
}

/// Set linear velocity `(vx, vy, vz)` and angular velocity `(wx, wy, wz)` on `body`.
#[no_mangle]
pub extern "C" fn clack3d_body_set_vel(
    world: u32,
    body: u64,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
) {
    let lin = Vec3::new(vx, vy, vz);
    let ang = Vec3::new(wx, wy, wz);
    if !lin.is_finite() || !ang.is_finite() {
        return;
    }
    let id = BodyId::from_u64(body);
    with_world_mut(world, (), |w| {
        w.set_body_velocity(id, lin, ang);
    });
}

/// Apply linear impulse `(ix, iy, iz)` at world-space point `(px, py, pz)`.
#[no_mangle]
pub extern "C" fn clack3d_body_apply_impulse(
    world: u32,
    body: u64,
    ix: f32,
    iy: f32,
    iz: f32,
    px: f32,
    py: f32,
    pz: f32,
) {
    let imp = Vec3::new(ix, iy, iz);
    let pt = Vec3::new(px, py, pz);
    if !imp.is_finite() || !pt.is_finite() {
        return;
    }
    let id = BodyId::from_u64(body);
    with_world_mut(world, (), |w| {
        w.apply_impulse(id, imp, pt);
    });
}

/// Return 1 if the body is alive and awake, 0 otherwise.
#[no_mangle]
pub extern "C" fn clack3d_body_is_awake(world: u32, body: u64) -> u32 {
    let id = BodyId::from_u64(body);
    with_world(world, 0, |w| if w.is_body_awake(id) { 1 } else { 0 })
}

// -----------------------------------------------------------------------------
// Joints
// -----------------------------------------------------------------------------

/// Create a revolute (hinge) joint between `body_a` and `body_b`. Returns packed `JointId` (0 on error).
#[no_mangle]
pub extern "C" fn clack3d_joint_create_revolute(
    world: u32,
    body_a: u64,
    body_b: u64,
    ax: f32,
    ay: f32,
    az: f32,
    bx: f32,
    by: f32,
    bz: f32,
    axis_x: f32,
    axis_y: f32,
    axis_z: f32,
) -> u64 {
    let anchor_a = Vec3::new(ax, ay, az);
    let anchor_b = Vec3::new(bx, by, bz);
    let axis = Vec3::new(axis_x, axis_y, axis_z);
    if !anchor_a.is_finite() || !anchor_b.is_finite() || !axis.is_finite() {
        return 0;
    }
    let def = JointDef::revolute(
        BodyId::from_u64(body_a),
        BodyId::from_u64(body_b),
        anchor_a,
        anchor_b,
        axis,
    );
    with_world_mut(world, 0, |w| pack_joint_id(w.create_joint(def)))
}

/// Create a weld (rigid) joint between `body_a` and `body_b`. Returns packed `JointId` (0 on error).
#[no_mangle]
pub extern "C" fn clack3d_joint_create_weld(
    world: u32,
    body_a: u64,
    body_b: u64,
    ax: f32,
    ay: f32,
    az: f32,
    bx: f32,
    by: f32,
    bz: f32,
) -> u64 {
    let anchor_a = Vec3::new(ax, ay, az);
    let anchor_b = Vec3::new(bx, by, bz);
    if !anchor_a.is_finite() || !anchor_b.is_finite() {
        return 0;
    }
    let def = JointDef::weld(
        BodyId::from_u64(body_a),
        BodyId::from_u64(body_b),
        anchor_a,
        anchor_b,
    );
    with_world_mut(world, 0, |w| pack_joint_id(w.create_joint(def)))
}

/// Create a distance joint between `body_a` and `body_b` with `rest_length`. Returns packed `JointId` (0 on error).
#[no_mangle]
pub extern "C" fn clack3d_joint_create_distance(
    world: u32,
    body_a: u64,
    body_b: u64,
    ax: f32,
    ay: f32,
    az: f32,
    bx: f32,
    by: f32,
    bz: f32,
    rest_length: f32,
) -> u64 {
    let anchor_a = Vec3::new(ax, ay, az);
    let anchor_b = Vec3::new(bx, by, bz);
    if !anchor_a.is_finite() || !anchor_b.is_finite() || !rest_length.is_finite() {
        return 0;
    }
    let def = JointDef::distance(
        BodyId::from_u64(body_a),
        BodyId::from_u64(body_b),
        anchor_a,
        anchor_b,
        rest_length.max(0.0),
    );
    with_world_mut(world, 0, |w| pack_joint_id(w.create_joint(def)))
}

/// Destroy a joint handle.
#[no_mangle]
pub extern "C" fn clack3d_joint_destroy(world: u32, joint: u64) {
    let id = unpack_joint_id(joint);
    with_world_mut(world, (), |w| {
        w.destroy_joint(id);
    });
}

// -----------------------------------------------------------------------------
// Spatial Queries
// -----------------------------------------------------------------------------

/// Cast a ray from `(ox, oy, oz)` in direction `(dx, dy, dz)` up to `max_t`.
/// Returns the closest hit distance `t >= 0.0`, or `-1.0` if no hit or invalid world/input.
#[no_mangle]
pub extern "C" fn clack3d_raycast_hit_t(
    world: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    max_t: f32,
) -> f32 {
    let origin = Vec3::new(ox, oy, oz);
    let dir = Vec3::new(dx, dy, dz);
    if !origin.is_finite() || !dir.is_finite() || !max_t.is_finite() || max_t <= 0.0 || dir.length_sq() <= 1.0e-12 {
        return -1.0;
    }
    let ray = Ray::new(origin, dir);
    with_world(world, -1.0, |w| match w.cast_ray_closest(ray, max_t, Filter::ALL) {
        Some(hit) => hit.t,
        None => -1.0,
    })
}

// -----------------------------------------------------------------------------
// Unit Tests
// -----------------------------------------------------------------------------

#[test]
fn test_c_api_full_lifecycle() {
    // 1. Create world & verify invalid handle safety
    assert_eq!(clack3d_world_body_count(0), 0);
    assert_eq!(clack3d_body_rot_w(0, 0), 1.0);
    assert_eq!(clack3d_raycast_hit_t(0, 0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 10.0), -1.0);

    let w = clack3d_world_create(0.0, -9.81, 0.0);
    assert!(w >= 1);
    assert_eq!(clack3d_world_body_count(w), 0);

    // 2. Static floor box at y = -0.5 (top surface at y = 0.0)
    let floor = clack3d_body_create(w, 0, 0.0, -0.5, 0.0);
    assert_ne!(floor, 0);
    let floor_shape = clack3d_body_add_box(w, floor, 20.0, 0.5, 20.0, 0.0, 0.6, 0.0);
    assert_ne!(floor_shape, 0);
    assert_eq!(clack3d_body_is_awake(w, floor), 0);

    // 3. Dynamic box, sphere, and capsule
    let b_box = clack3d_body_create(w, 2, 0.0, 2.0, 0.0);
    let s_box = clack3d_body_add_box(w, b_box, 0.5, 0.5, 0.5, 1.0, 0.5, 0.1);
    assert_ne!(s_box, 0);
    assert_eq!(clack3d_body_is_awake(w, b_box), 1);

    let b_sphere = clack3d_body_create(w, 2, 3.0, 2.0, 0.0);
    let s_sphere = clack3d_body_add_sphere(w, b_sphere, 0.5, 1.0, 0.5, 0.2);
    assert_ne!(s_sphere, 0);

    let b_capsule = clack3d_body_create(w, 2, -3.0, 2.0, 0.0);
    let s_cap = clack3d_body_add_capsule(w, b_capsule, 0.5, 0.25, 1.0, 0.5, 0.0);
    assert_ne!(s_cap, 0);

    assert_eq!(clack3d_world_body_count(w), 4);

    // 4. Raycast down onto dynamic box at (0, 2, 0) with half-extent 0.5 -> top at y = 2.5
    let hit_t = clack3d_raycast_hit_t(w, 0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 20.0);
    assert!((hit_t - 2.5).abs() < 1.0e-3, "expected raycast hit at t=2.5, got {}", hit_t);
    let miss_t = clack3d_raycast_hit_t(w, 0.0, 5.0, 0.0, 0.0, 1.0, 0.0, 20.0);
    assert_eq!(miss_t, -1.0);

    // 5. Joints: revolute, weld, distance
    let j_anchor = clack3d_body_create(w, 0, 6.0, 4.0, 0.0);
    let j_pendulum = clack3d_body_create(w, 2, 6.0, 2.0, 0.0);
    assert_ne!(clack3d_body_add_sphere(w, j_pendulum, 0.3, 1.0, 0.5, 0.0), 0);
    let j_dist = clack3d_joint_create_distance(w, j_anchor, j_pendulum, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0);
    assert_ne!(j_dist, 0);

    let j_rev_b = clack3d_body_create(w, 2, 8.0, 2.0, 0.0);
    assert_ne!(clack3d_body_add_box(w, j_rev_b, 0.25, 0.25, 0.25, 1.0, 0.5, 0.0), 0);
    let j_rev = clack3d_joint_create_revolute(w, floor, j_rev_b, 8.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    assert_ne!(j_rev, 0);

    let j_weld_b = clack3d_body_create(w, 2, 10.0, 2.0, 0.0);
    assert_ne!(clack3d_body_add_box(w, j_weld_b, 0.25, 0.25, 0.25, 1.0, 0.5, 0.0), 0);
    let j_weld = clack3d_joint_create_weld(w, floor, j_weld_b, 10.0, 2.5, 0.0, 0.0, 0.0, 0.0);
    assert_ne!(j_weld, 0);

    // 6. Step simulation until dynamic box contacts the floor
    let hash_before = clack3d_world_state_hash(w);
    let mut saw_contact = false;
    for _ in 0..90 {
        clack3d_world_step(w, 1.0 / 60.0);
        if clack3d_world_contact_count(w) > 0 {
            saw_contact = true;
        }
    }
    let hash_after = clack3d_world_state_hash(w);
    assert_ne!(hash_before, hash_after);
    assert!(saw_contact, "expected floor contact during drop");

    let by = clack3d_body_pos_y(w, b_box);
    assert!(by > 0.35 && by < 0.75, "box should rest near y=0.5, got {}", by);
    let qlen = (
        clack3d_body_rot_x(w, b_box) * clack3d_body_rot_x(w, b_box) +
        clack3d_body_rot_y(w, b_box) * clack3d_body_rot_y(w, b_box) +
        clack3d_body_rot_z(w, b_box) * clack3d_body_rot_z(w, b_box) +
        clack3d_body_rot_w(w, b_box) * clack3d_body_rot_w(w, b_box)
    ).sqrt();
    assert!((qlen - 1.0).abs() < 1.0e-3);

    // 7. Velocity set, impulse, and explosion
    clack3d_body_set_vel(w, b_sphere, 2.5, 1.0, -0.5, 0.0, 0.0, 0.0);
    assert!((clack3d_body_vel_x(w, b_sphere) - 2.5).abs() < 1.0e-4);
    assert!((clack3d_body_vel_y(w, b_sphere) - 1.0).abs() < 1.0e-4);
    assert!((clack3d_body_vel_z(w, b_sphere) + 0.5).abs() < 1.0e-4);

    let bx = clack3d_body_pos_x(w, b_box);
    let by2 = clack3d_body_pos_y(w, b_box);
    let bz = clack3d_body_pos_z(w, b_box);
    let vy_before = clack3d_body_vel_y(w, b_box);
    clack3d_body_apply_impulse(w, b_box, 0.0, 10.0, 0.0, bx, by2, bz);
    assert!(clack3d_body_vel_y(w, b_box) > vy_before + 1.0);

    let cap_vy_before = clack3d_body_vel_y(w, b_capsule);
    clack3d_world_explode(w, -3.0, 0.0, 0.0, 5.0, 20.0);
    assert!(clack3d_body_vel_y(w, b_capsule) > cap_vy_before + 0.5);

    // 8. Destroy body & joints & world, verify slot cleanup
    let count_before = clack3d_world_body_count(w);
    clack3d_joint_destroy(w, j_dist);
    clack3d_body_destroy(w, b_capsule);
    assert_eq!(clack3d_world_body_count(w), count_before - 1);

    clack3d_world_destroy(w);
    assert_eq!(clack3d_world_body_count(w), 0);
}

#[test]
fn test_c_api_deterministic_hashes() {
    let w1 = clack3d_world_create(0.0, -9.81, 0.0);
    let w2 = clack3d_world_create(0.0, -9.81, 0.0);

    for &w in &[w1, w2] {
        let floor = clack3d_body_create(w, 0, 0.0, -0.5, 0.0);
        clack3d_body_add_box(w, floor, 10.0, 0.5, 10.0, 0.0, 0.6, 0.0);
        let b = clack3d_body_create(w, 2, 0.0, 2.0, 0.0);
        clack3d_body_add_box(w, b, 0.5, 0.5, 0.5, 1.0, 0.5, 0.2);
        clack3d_body_set_vel(w, b, 1.0, 0.0, 0.5, 0.1, 0.2, 0.3);
        for _ in 0..45 {
            clack3d_world_step(w, 1.0 / 60.0);
        }
    }

    assert_eq!(clack3d_world_state_hash(w1), clack3d_world_state_hash(w2));
    clack3d_world_destroy(w1);
    clack3d_world_destroy(w2);
}
