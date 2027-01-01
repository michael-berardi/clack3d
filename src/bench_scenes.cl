// Clack3D — Fair 1:1 Box3D Benchmark Suite (identical body/shape/joint/step counts, 60 Hz, 4 substeps).

use crate::handle::*;
use crate::joints::*;
use crate::math::*;
use crate::shapes::*;
use crate::solver::*;
use crate::world::*;

#[derive(Clone, Debug)]
pub struct BenchResult {
    pub name: String,
    pub steps: usize,
    pub workers: usize,
    pub bodies: usize,
    pub shapes: usize,
    pub contacts: usize,
    pub joints: usize,
    pub min_ms: f64,
    pub avg_step_ms: f64,
    pub state_hash: u64,
}

fn box3d_config(workers: usize, sleep: bool) -> SolverConfig {
    let mut cfg = SolverConfig::default();
    cfg.gravity = Vec3::new(0.0, -10.0, 0.0);
    cfg.substeps = 4;
    cfg.enable_sleep = sleep;
    cfg.worker_count = workers;
    cfg
}

/// 1. large_pyramid: 100-base pyramid (5,050 dynamic boxes + ground = 5,051 bodies), 200 steps, sleep OFF.
pub fn build_large_pyramid(workers: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(box3d_config(workers, false));
    let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -1.0, 0.0)));
    w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(400.0, 1.0, 400.0) }));

    let base_count: usize = 100;
    let h: f32 = 0.5;
    let mut mat = Material::DEFAULT;
    mat.density = 100.0;

    for i in 0..base_count {
        let y = (2.0 * (i as f32) + 1.0) * h;
        for j in i..base_count {
            let x = ((i as f32) + 1.0) * h + 2.0 * ((j - i) as f32) * h - h * (base_count as f32);
            let mut bd = BodyDef::dynamic(Vec3::new(x, y, 0.0));
            bd.allow_sleep = false;
            let bid = w.create_body(bd);
            let mut sd = ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(h) });
            sd.material = mat;
            w.attach_shape(bid, sd);
        }
    }
    w
}

/// 2. many_pyramids: 14x14 grid of 10-base pyramids (10,780 dynamic boxes + ground = 10,781 bodies), 100 steps, sleep OFF.
pub fn build_many_pyramids(workers: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(box3d_config(workers, false));
    let base_count: usize = 10;
    let extent: f32 = 0.5;
    let rows: usize = 14;
    let cols: usize = 14;
    let ground_ext = extent * (cols as f32) * ((base_count as f32) + 1.0);

    let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -1.0, 0.0)));
    w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(ground_ext, 1.0, ground_ext) }));

    let base_width = 2.0 * extent * (base_count as f32);
    let delta_z = 2.0 * (ground_ext - 2.0 * extent) / ((rows - 1) as f32);
    let mut mat = Material::DEFAULT;
    mat.density = 100.0;

    for r in 0..rows {
        let base_z = -ground_ext + 2.0 * extent + (r as f32) * delta_z;
        for c in 0..cols {
            let center_x = -ground_ext + extent + (c as f32) * (base_width + 2.0 * extent);
            for i in 0..base_count {
                let y = (2.0 * (i as f32) + 1.0) * extent;
                for j in i..base_count {
                    let x = ((i as f32) + 1.0) * extent + 2.0 * ((j - i) as f32) * extent + center_x - 0.5;
                    let mut bd = BodyDef::dynamic(Vec3::new(x, y, base_z));
                    bd.allow_sleep = false;
                    let bid = w.create_body(bd);
                    let mut sd = ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(extent) });
                    sd.material = mat;
                    w.attach_shape(bid, sd);
                }
            }
        }
    }
    w
}

/// 3. joint_grid: 100x100 spheres (10,000 bodies, 19,800 spherical joints, no self-collision), 100 steps, sleep OFF.
pub fn build_joint_grid(workers: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(box3d_config(workers, false));
    let n: usize = 100;
    let mut bodies: Vec<BodyId> = Vec::with_capacity(n * n);
    let filter = Filter::new(2, !2_u32);

    for k in 0..n {
        for i in 0..n {
            let pos = Vec3::new(k as f32, -(i as f32), 0.0);
            let mut bd = if i == 0 { BodyDef::static_body(pos) } else { BodyDef::dynamic(pos) };
            bd.allow_sleep = false;
            let bid = w.create_body(bd);
            let mut sd = ShapeDef::new(ShapeGeometry::Sphere { radius: 0.4 });
            sd.filter = filter;
            w.attach_shape(bid, sd);

            let idx = bodies.len();
            if i > 0 {
                w.create_joint(JointDef::spherical(bodies[idx - 1], bid, Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.0, 0.5, 0.0)));
            }
            if k > 0 {
                w.create_joint(JointDef::spherical(bodies[idx - n], bid, Vec3::new(0.5, 0.0, 0.0), Vec3::new(-0.5, 0.0, 0.0)));
            }
            bodies.push(bid);
        }
    }
    w
}

/// 4. sleep: 10 pyramids of base 20 (2,100 dynamic boxes + ground = 2,101 bodies), 300 steps, sleep ON + wake stress.
pub fn build_sleep(workers: usize) -> (PhysicsWorld, Vec<(BodyId, BodyId)>) {
    let mut cfg = box3d_config(workers, true);
    cfg.sleep_linear_tolerance = 1.0;
    let mut w = PhysicsWorld::new(cfg);
    let pyramid_count: usize = 10;
    let base_count: usize = 20;
    let extent: f32 = 0.5;
    let base_width = 2.0 * extent * (base_count as f32);
    let pitch = base_width + 8.0 * extent;
    let span = pitch * ((pyramid_count - 1) as f32);

    let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -1.0, 0.0)));
    w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(0.5 * span + base_width, 1.0, 4.0) }));

    let mut pairs: Vec<(BodyId, BodyId)> = Vec::new();
    for p in 0..pyramid_count {
        let cx = -0.5 * span + (p as f32) * pitch - 0.5 * base_width;
        let mut a = BodyId::INVALID;
        let mut b = BodyId::INVALID;
        for i in 0..base_count {
            let y = (2.0 * (i as f32) + 1.0) * extent;
            for j in i..base_count {
                let x = ((i as f32) + 1.0) * extent + 2.0 * ((j - i) as f32) * extent + cx;
                let bid = w.create_body(BodyDef::dynamic(Vec3::new(x, y, 0.0)));
                w.attach_shape(bid, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(extent) }));
                if i == 0 && j == 0 { a = bid; }
                if i == 1 && j == 1 { b = bid; }
            }
        }
        pairs.push((a, b));
    }
    (w, pairs)
}

/// 5. mesh_drop: 120x120 wave terrain + 10,000 dynamic falling boxes (10,001 bodies), 170 steps.
pub fn build_mesh_drop(workers: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(box3d_config(workers, true));
    let grid: usize = 120;
    let border: usize = 10;
    let cell: f32 = 1.0;

    // Build wave triangle mesh (identical 120x120 wave surface to Box3D b3CreateWaveMesh).
    let mut verts: Vec<Vec3> = Vec::with_capacity((grid + 1) * (grid + 1));
    let mut indices: Vec<u32> = Vec::with_capacity(grid * grid * 6);
    let half_span = 0.5 * (grid as f32) * cell;
    for r in 0..=grid {
        for c in 0..=grid {
            let x = -half_span + (c as f32) * cell;
            let z = -half_span + (r as f32) * cell;
            let y = 0.5 * ((r as f32) * 0.1 * TAU).sin() * ((c as f32) * 0.2 * TAU).cos();
            verts.push(Vec3::new(x, y, z));
        }
    }
    let stride = (grid + 1) as u32;
    for r in 0..(grid as u32) {
        for c in 0..(grid as u32) {
            let v00 = r * stride + c;
            let v10 = v00 + 1;
            let v01 = (r + 1) * stride + c;
            let v11 = v01 + 1;
            indices.push(v00); indices.push(v01); indices.push(v10);
            indices.push(v10); indices.push(v01); indices.push(v11);
        }
    }
    let ground = w.create_body(BodyDef::static_body(Vec3::ZERO));
    let mut gsd = ShapeDef::new(ShapeGeometry::TriangleMesh(TriangleMesh::new(verts, indices)));
    gsd.filter = Filter::new(1, 0xFFFF_FFFF);
    w.attach_shape(ground, gsd);

    let mut rng = Rng::new(3963634789);
    let gc: usize = 100;
    let spacing = cell * ((grid - 2 * border) as f32) / (gc as f32);
    let offset = 0.5 * spacing * (1.0 - (gc as f32));
    let mut mat = Material::DEFAULT;
    mat.rolling_resistance = 0.1;

    for i in 0..gc {
        for j in 0..gc {
            let mut bd = BodyDef::dynamic(Vec3::new(offset + spacing * (i as f32), 5.0, offset + spacing * (j as f32)));
            bd.vel = Vec3::new(rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0));
            bd.ang_vel = Vec3::new(rng.range_f32(-5.0, 5.0), rng.range_f32(-5.0, 5.0), rng.range_f32(-5.0, 5.0));
            let bid = w.create_body(bd);
            let mut sd = ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(0.02, 0.2, 0.04) });
            sd.material = mat;
            sd.filter = Filter::new(2, 1);
            w.attach_shape(bid, sd);
        }
    }
    w
}

/// 6. buoyancy: 5-wall tank (hw=30) + 4,000 mixed shapes (sphere/capsule/box/cylinder/rock), sleep OFF, sloshing water, 600 steps.
pub fn build_buoyancy(workers: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(box3d_config(workers, false));
    let hw: f32 = 30.0;
    let h: f32 = 8.0;
    let wt: f32 = 0.25;
    let outer = hw + wt;
    let ground = w.create_body(BodyDef::static_body(Vec3::ZERO));
    let mut floor = ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(outer, wt, outer) });
    floor.local_transform = Transform::from_pos(Vec3::new(0.0, -wt, 0.0));
    w.attach_shape(ground, floor);

    let walls = [
        (Vec3::new(wt, 0.5 * h, outer), Vec3::new(hw + wt, 0.5 * h, 0.0)),
        (Vec3::new(wt, 0.5 * h, outer), Vec3::new(-hw - wt, 0.5 * h, 0.0)),
        (Vec3::new(outer, 0.5 * h, wt), Vec3::new(0.0, 0.5 * h, hw + wt)),
        (Vec3::new(outer, 0.5 * h, wt), Vec3::new(0.0, 0.5 * h, -hw - wt)),
    ];
    for wi in 0..4 {
        let mut ws = ShapeDef::new(ShapeGeometry::Box { half: walls[wi].0 });
        ws.local_transform = Transform::from_pos(walls[wi].1);
        w.attach_shape(ground, ws);
    }

    let mut rng = Rng::new(12345);
    let mut rocks: Vec<ConvexHull> = Vec::with_capacity(4);
    for ri in 0..4 {
        let rad = 0.25 + 0.05 * (ri as f32);
        let mut rpts: Vec<Vec3> = Vec::with_capacity(16);
        for k in 0..16 {
            let y = 1.0 - 2.0 * ((k as f32) + 0.5) / 16.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = (k as f32) * 2.3999632;
            let jitter = 0.8 + 0.4 * rng.next_f32();
            rpts.push(Vec3::new(r * theta.cos() * rad * jitter, y * rad * jitter, r * theta.sin() * rad * jitter));
        }
        rocks.push(ConvexHull::from_points(&rpts));
    }

    let densities = [0.5_f32, 1.0, 1.5, 3.0];
    let grid_n: usize = 20;
    let layers: usize = 10;
    let spacing = 0.95 * 2.0 * hw / (grid_n as f32);
    let start = -0.5 * spacing * ((grid_n - 1) as f32);

    let mut idx: usize = 0;
    for layer in 0..layers {
        for i in 0..grid_n {
            for j in 0..grid_n {
                let pos = Vec3::new(start + (i as f32) * spacing, 8.0 + (layer as f32) * spacing, start + (j as f32) * spacing);
                let ax = Vec3::new(rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0) + 0.01, rng.range_f32(-1.0, 1.0)).normalize();
                let mut bd = BodyDef::dynamic(pos);
                bd.rot = Quat::from_axis_angle(ax, rng.range_f32(-PI, PI));
                let bid = w.create_body(bd);
                let mut mat = Material::DEFAULT;
                mat.density = densities[idx % 4];
                let scale = rng.range_f32(0.25, 0.5);
                let kind = idx % 5;
                let geo = if kind == 0 {
                    ShapeGeometry::Sphere { radius: scale }
                } else if kind == 1 {
                    ShapeGeometry::Capsule { half_height: scale, radius: 0.5 * scale }
                } else if kind == 2 {
                    ShapeGeometry::Box { half: Vec3::new(1.5 * scale, 0.5 * scale, scale) }
                } else if kind == 3 {
                    ShapeGeometry::Cylinder { half_height: 0.25, radius: 0.5 }
                } else {
                    ShapeGeometry::ConvexHull(rocks[idx % 4].clone())
                };
                let mut sd = ShapeDef::new(geo);
                sd.material = mat;
                w.attach_shape(bid, sd);
                idx += 1;
            }
        }
    }
    w
}

/// 7. convex_pile: 8x8x80 = 5,120 dynamic convex hulls collapsing onto ground (5,121 bodies), 500 steps.
pub fn build_convex_pile(workers: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(box3d_config(workers, true));
    let ground = w.create_body(BodyDef::static_body(Vec3::new(0.0, -1.0, 0.0)));
    w.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(250.0, 1.0, 250.0) }));

    // 32-point convex hull matching Box3D's 32-point b3CreateComplexHull(amplitude=2.0).
    let amp: f32 = 2.0;
    let mut rng_h = Rng::new(777);
    let mut pts: Vec<Vec3> = Vec::with_capacity(32);
    for k in 0..32 {
        let y = 1.0 - 2.0 * ((k as f32) + 0.5) / 32.0;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = (k as f32) * 2.3999632;
        let rad = amp * (0.75 + 0.25 * rng_h.next_f32());
        pts.push(Vec3::new(r * theta.cos() * rad, y * rad, r * theta.sin() * rad));
    }
    let hull = ConvexHull::from_points(&pts);
    let scatter = 2.0 * amp;

    for layer in 0..80 {
        for z in 0..8 {
            for x in 0..8 {
                let px = ((x as f32) - 4.0) * scatter;
                let pz = ((z as f32) - 4.0) * scatter;
                let py = amp + 2.0 * amp * (layer as f32);
                let bid = w.create_body(BodyDef::dynamic(Vec3::new(px, py, pz)));
                w.attach_shape(bid, ShapeDef::new(ShapeGeometry::ConvexHull(hull.clone())));
            }
        }
    }
    w
}

/// Run a named benchmark for `repeats` runs and return the minimum elapsed ms (matching Box3D's benchmark harness).
pub fn run_benchmark(name: &str, workers: usize, repeats: usize) -> BenchResult {
    run_benchmark_opts(name, workers, repeats, false)
}

pub fn run_benchmark_opts(name: &str, workers: usize, repeats: usize, show_profile: bool) -> BenchResult {
    let dt: f32 = 1.0 / 60.0;
    let steps: usize = match name {
        "large_pyramid" => 200,
        "many_pyramids" => 100,
        "joint_grid" => 100,
        "sleep" => 300,
        "mesh_drop" => 170,
        "buoyancy" => 600,
        "convex_pile" => 500,
        _ => 100,
    };

    let mut min_ms: f64 = 1.0e30;
    let mut last_stats = WorldStats {
        body_count: 0, awake_bodies: 0, shape_count: 0, contact_count: 0, joint_count: 0, island_count: 0, step_count: 0,
    };
    let mut last_hash: u64 = 0;

    for _r in 0..repeats {
        if name == "sleep" {
            let (mut w, pairs) = build_sleep(workers);
            w.step(dt); // warm-up step matching Box3D benchmark harness
            let t0 = std::time::monotonic_ns();
            for _s in 0..steps {
                for pi in 0..pairs.len() {
                    if !w.is_body_awake(pairs[pi].0) {
                        let jid = w.create_joint(JointDef::base(JointKind::Filter, pairs[pi].0, pairs[pi].1));
                        w.destroy_joint(jid);
                        break;
                    }
                }
                w.step(dt);
            }
            let ms = ((std::time::monotonic_ns() - t0) as f64) / 1_000_000.0;
            if ms < min_ms { min_ms = ms; }
            last_stats = w.stats();
            last_hash = w.state_hash();
        } else {
            let mut w = match name {
                "large_pyramid" => build_large_pyramid(workers),
                "many_pyramids" => build_many_pyramids(workers),
                "joint_grid" => build_joint_grid(workers),
                "mesh_drop" => build_mesh_drop(workers),
                "buoyancy" => build_buoyancy(workers),
                "convex_pile" => build_convex_pile(workers),
                _ => build_large_pyramid(workers),
            };
            w.step(dt); // warm-up step matching Box3D benchmark harness
            let t0 = std::time::monotonic_ns();
            for step_i in 0..steps {
                if name == "buoyancy" {
                    let time = (step_i as f32) / 60.0;
                    let tilt_x = 0.04 * (0.5 * time).sin();
                    let tilt_z = 0.03 * (0.37 * time + 1.0).sin();
                    let normal = Vec3::new(-tilt_x, 1.0, -tilt_z).normalize();
                    w.apply_buoyancy_tilted_plane(normal, 5.0, 2.0, 4.0, 4.0);
                }
                w.step(dt);
            }
            let ms = ((std::time::monotonic_ns() - t0) as f64) / 1_000_000.0;
            if ms < min_ms { min_ms = ms; }
            last_stats = w.stats();
            last_hash = w.state_hash();
            if show_profile && _r == 0 { eprintln!("  [prof {} w={}] broad={:.1}ms narrow={:.1}ms isl={:.1}ms solve={:.1}ms(bld={:.1} step={:.1} seam={:.1} fin={:.1} scnt={} arc={}) scat={:.1}ms", name, workers, (w.prof_broad_ns as f64)/1e6, (w.prof_narrow_ns as f64)/1e6, (w.prof_island_ns as f64)/1e6, (w.prof_solve_ns as f64)/1e6, (w.prof_build_ns as f64)/1e6, (w.prof_push_ns as f64)/1e6, (w.prof_seam_ns as f64)/1e6, (w.prof_finish_ns as f64)/1e6, w.prof_seam_cnt, w.prof_arc_clones, (w.prof_scatter_ns as f64)/1e6); }
        }
    }

    BenchResult {
        name: name.to_string(),
        steps,
        workers,
        bodies: last_stats.body_count,
        shapes: last_stats.shape_count,
        contacts: last_stats.contact_count,
        joints: last_stats.joint_count,
        min_ms,
        avg_step_ms: min_ms / (steps as f64),
        state_hash: last_hash,
    }
}

/// Verify physical accuracy (stack/pyramid height, zero tunneling, island sleep) and
/// bit-exact 1T == 6T cross-thread determinism across benchmark workloads.
pub fn run_physics_verify() -> bool {
    let dt: f32 = 1.0 / 60.0;
    let mut ok = true;

    // 1. 10-box vertical stack accuracy & sleep
    let mut w_stack = PhysicsWorld::default();
    let g = w_stack.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
    w_stack.attach_shape(g, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(50.0, 0.5, 50.0) }));
    let mut top_id = BodyId::INVALID;
    for i in 0..10 {
        let bid = w_stack.create_body(BodyDef::dynamic(Vec3::new(0.0, 0.5 + (i as f32), 0.0)));
        w_stack.attach_shape(bid, ShapeDef::new(ShapeGeometry::Box { half: Vec3::splat(0.5) }));
        top_id = bid;
    }
    for _ in 0..240 { w_stack.step(dt); }
    let top_y = w_stack.get_body_pos(top_id).y;
    let stack_slept = !w_stack.is_body_awake(top_id);
    let stack_ok = top_y > 9.35 && top_y < 9.55 && stack_slept;
    println!("  stack_10:      top_y={:.4} (expected ~9.50) slept={} [{}]", top_y, stack_slept, if stack_ok { "PASS" } else { "FAIL" });
    if !stack_ok { ok = false; }

    // 1b. mesh_drop zero-tunneling validation (all 10,000 boxes remain above terrain floor y > -1.0)
    {
        let mut wm = build_mesh_drop(6);
        for _ in 0..170 { wm.step(dt); }
        let mut below: usize = 0;
        let mut min_y: f32 = 1.0e9;
        for bi in 1..wm.bodies.len() {
            let y = wm.bodies[bi].pos.y;
            if y < min_y { min_y = y; }
            if y < -1.0 { below += 1; }
        }
        let mesh_ok = below == 0;
        println!("  mesh_drop_int: min_y={:.4} below_terrain={} [{}]", min_y, below, if mesh_ok { "PASS" } else { "FAIL" });
        if !mesh_ok { ok = false; }
    }

    // 2. Bit-exact 1T == 6T determinism across ALL 7 benchmark scenes!
    let scenes = ["large_pyramid", "many_pyramids", "joint_grid", "sleep", "mesh_drop", "buoyancy", "convex_pile"];
    for i in 0..scenes.len() {
        let r1 = run_benchmark_opts(scenes[i], 1, 1, false);
        let r6 = run_benchmark_opts(scenes[i], 6, 1, false);
        let det = r1.state_hash == r6.state_hash && r1.contacts == r6.contacts;
        println!(
            "  {:<14} 1T={:>7.2}ms 6T={:>7.2}ms contacts={:<6} hash={:#018x} [{}]",
            scenes[i], r1.min_ms, r6.min_ms, r6.contacts, r6.state_hash, if det { "BIT-EXACT" } else { "MISMATCH" }
        );
        if !det { ok = false; }
    }
    ok
}
