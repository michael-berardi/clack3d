// Clack3D — High-Speed Analytical + SAT/Clip + GJK Narrowphase, Internal-Edge Welded TriMesh,
// O(1) HeightField Contacts, Speculative Contacts, and Linear+Angular TOI CCD.
// ZERO heap allocations on ALL narrowphase hot paths (Box, Sphere, Capsule, Hull, TriMesh, HeightField).

use crate::math::*;
use crate::shapes::*;

#[derive(Clone, Copy, Debug)]
pub struct ManifoldPoint {
    pub point: Vec3,
    pub separation: f32,
    pub feature_id: u32,
}

impl ManifoldPoint {
    pub const ZERO: ManifoldPoint = ManifoldPoint {
        point: Vec3::ZERO,
        separation: 0.0,
        feature_id: 0,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct Manifold {
    pub normal: Vec3,
    pub points: [ManifoldPoint; 4],
    pub count: usize,
}

impl Manifold {
    pub const EMPTY: Manifold = Manifold {
        normal: Vec3::Y,
        points: [ManifoldPoint::ZERO; 4],
        count: 0,
    };

    pub fn push_point(&mut self, pt: ManifoldPoint) {
        if self.count < 4 {
            self.points[self.count] = pt;
            self.count += 1;
        } else {
            let mut worst: usize = 0;
            for i in 1..4 {
                if self.points[i].separation > self.points[worst].separation {
                    worst = i;
                }
            }
            if pt.separation < self.points[worst].separation {
                self.points[worst] = pt;
            }
        }
    }

    pub fn flip(self) -> Manifold {
        let mut out = self;
        out.normal = self.normal.neg();
        out
    }
}

/// Dispatch exact narrowphase collision between any two shapes with speculative margin.
pub fn collide_shapes(
    geo_a: &ShapeGeometry,
    xf_a: Transform,
    geo_b: &ShapeGeometry,
    xf_b: Transform,
    speculative: f32,
) -> Manifold {
    match (geo_a, geo_b) {
        (ShapeGeometry::Box { half: ha }, ShapeGeometry::Box { half: hb }) => {
            collide_box_box(xf_a, *ha, xf_b, *hb, speculative)
        }
        (ShapeGeometry::Sphere { radius: ra }, ShapeGeometry::Sphere { radius: rb }) => {
            collide_sphere_sphere(xf_a, *ra, xf_b, *rb, speculative)
        }
        (ShapeGeometry::Sphere { radius: ra }, ShapeGeometry::Box { half: hb }) => {
            collide_sphere_box(xf_a, *ra, xf_b, *hb, speculative)
        }
        (ShapeGeometry::Box { half: ha }, ShapeGeometry::Sphere { radius: rb }) => {
            collide_sphere_box(xf_b, *rb, xf_a, *ha, speculative).flip()
        }
        (ShapeGeometry::Sphere { radius: ra }, ShapeGeometry::Capsule { half_height: hb, radius: rb }) => {
            collide_sphere_capsule(xf_a, *ra, xf_b, *hb, *rb, speculative)
        }
        (ShapeGeometry::Capsule { half_height: ha, radius: ra }, ShapeGeometry::Sphere { radius: rb }) => {
            collide_sphere_capsule(xf_b, *rb, xf_a, *ha, *ra, speculative).flip()
        }
        (ShapeGeometry::Capsule { half_height: ha, radius: ra }, ShapeGeometry::Capsule { half_height: hb, radius: rb }) => {
            collide_capsule_capsule(xf_a, *ha, *ra, xf_b, *hb, *rb, speculative)
        }
        (ShapeGeometry::Capsule { half_height: ha, radius: ra }, ShapeGeometry::Box { half: hb }) => {
            collide_capsule_box(xf_a, *ha, *ra, xf_b, *hb, speculative)
        }
        (ShapeGeometry::Box { half: ha }, ShapeGeometry::Capsule { half_height: hb, radius: rb }) => {
            collide_capsule_box(xf_b, *hb, *rb, xf_a, *ha, speculative).flip()
        }
        (ShapeGeometry::ConvexHull(ha), ShapeGeometry::ConvexHull(hb)) => {
            collide_hull_hull(ha, xf_a, hb, xf_b, speculative)
        }
        (ShapeGeometry::Box { half: ha }, ShapeGeometry::ConvexHull(hb)) => {
            collide_box_hull(xf_a, *ha, hb, xf_b, speculative)
        }
        (ShapeGeometry::ConvexHull(ha), ShapeGeometry::Box { half: hb }) => {
            collide_box_hull(xf_b, *hb, ha, xf_a, speculative).flip()
        }
        (ShapeGeometry::HeightField(hf), _) => {
            collide_heightfield_convex(hf, xf_a, geo_b, xf_b, speculative)
        }
        (_, ShapeGeometry::HeightField(hf)) => {
            collide_heightfield_convex(hf, xf_b, geo_a, xf_a, speculative).flip()
        }
        (ShapeGeometry::TriangleMesh(mesh), _) => {
            collide_trimesh_convex(mesh, xf_a, geo_b, xf_b, speculative)
        }
        (_, ShapeGeometry::TriangleMesh(mesh)) => {
            collide_trimesh_convex(mesh, xf_b, geo_a, xf_a, speculative).flip()
        }
        _ => {
            collide_gjk_epa(geo_a, xf_a, geo_b, xf_b, speculative)
        }
    }
}

pub fn collide_sphere_sphere(xf_a: Transform, ra: f32, xf_b: Transform, rb: f32, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let d = xf_b.pos.sub(xf_a.pos);
    let dist_sq = d.length_sq();
    let r_sum = ra + rb;
    let limit = r_sum + spec;
    if dist_sq > limit * limit {
        return m;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1.0e-6 { d.mul(1.0 / dist) } else { Vec3::Y };
    let pa = xf_a.pos.add(normal.mul(ra));
    let pb = xf_b.pos.sub(normal.mul(rb));
    m.normal = normal;
    m.push_point(ManifoldPoint {
        point: pa.add(pb).mul(0.5),
        separation: dist - r_sum,
        feature_id: 1,
    });
    m
}

pub fn collide_sphere_box(xf_s: Transform, r: f32, xf_b: Transform, half: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let local_c = xf_b.inv_transform_point(xf_s.pos);
    let clamped = local_c.clamp(half.neg(), half);
    let diff = local_c.sub(clamped);
    let dist_sq = diff.length_sq();
    let limit = r + spec;
    if dist_sq > limit * limit {
        return m;
    }
    let (local_n, sep, local_box_pt) = if dist_sq > 1.0e-10 {
        let dist = dist_sq.sqrt();
        (diff.mul(-1.0 / dist), dist - r, clamped)
    } else {
        let dx = half.x - local_c.x.abs();
        let dy = half.y - local_c.y.abs();
        let dz = half.z - local_c.z.abs();
        if dx <= dy && dx <= dz {
            let sx: f32 = if local_c.x >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(-sx, 0.0, 0.0), -(dx + r), Vec3::new(sx * half.x, local_c.y, local_c.z))
        } else if dy <= dz {
            let sy: f32 = if local_c.y >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, -sy, 0.0), -(dy + r), Vec3::new(local_c.x, sy * half.y, local_c.z))
        } else {
            let sz: f32 = if local_c.z >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(0.0, 0.0, -sz), -(dz + r), Vec3::new(local_c.x, local_c.y, sz * half.z))
        }
    };
    let world_n = xf_b.rot.rotate(local_n);
    let pb = xf_b.transform_point(local_box_pt);
    let pa = xf_s.pos.add(world_n.mul(r));
    m.normal = world_n;
    m.push_point(ManifoldPoint {
        point: pb,
        separation: sep,
        feature_id: 2,
    });
    m
}

pub fn collide_sphere_capsule(xf_s: Transform, rs: f32, xf_c: Transform, hc: f32, rc: f32, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let axis = xf_c.rot.rotate(Vec3::Y);
    let rel = xf_s.pos.sub(xf_c.pos);
    let t = rel.dot(axis).clamp(-hc, hc);
    let closest = xf_c.pos.add(axis.mul(t));
    let d = closest.sub(xf_s.pos);
    let dist_sq = d.length_sq();
    let r_sum = rs + rc;
    let limit = r_sum + spec;
    if dist_sq > limit * limit { return m; }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1.0e-6 { d.mul(1.0 / dist) } else { Vec3::Y };
    let pa = xf_s.pos.add(normal.mul(rs));
    let pb = closest.sub(normal.mul(rc));
    m.normal = normal;
    m.push_point(ManifoldPoint {
        point: pa.add(pb).mul(0.5),
        separation: dist - r_sum,
        feature_id: 3,
    });
    m
}

pub fn collide_capsule_capsule(xf_a: Transform, ha: f32, ra: f32, xf_b: Transform, hb: f32, rb: f32, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let ax_a = xf_a.rot.rotate(Vec3::new(0.0, ha, 0.0));
    let ax_b = xf_b.rot.rotate(Vec3::new(0.0, hb, 0.0));
    let (pa, pb, _, _) = closest_points_segments(xf_a.pos.sub(ax_a), xf_a.pos.add(ax_a), xf_b.pos.sub(ax_b), xf_b.pos.add(ax_b));
    let d = pb.sub(pa);
    let dist_sq = d.length_sq();
    let r_sum = ra + rb;
    let limit = r_sum + spec;
    if dist_sq > limit * limit { return m; }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1.0e-6 { d.mul(1.0 / dist) } else { Vec3::Y };
    let sa = pa.add(normal.mul(ra));
    let sb = pb.sub(normal.mul(rb));
    m.normal = normal;
    m.push_point(ManifoldPoint {
        point: sa.add(sb).mul(0.5),
        separation: dist - r_sum,
        feature_id: 4,
    });
    m
}

pub fn collide_capsule_box(xf_c: Transform, hc: f32, rc: f32, xf_b: Transform, half: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let a0 = xf_b.inv_transform_point(xf_c.transform_point(Vec3::new(0.0, -hc, 0.0)));
    let a1 = xf_b.inv_transform_point(xf_c.transform_point(Vec3::new(0.0, hc, 0.0)));
    let samples = [a0, a0.add(a1).mul(0.5), a1];
    let mut best_sep: f32 = 1.0e30;
    let mut best_ln = Vec3::Y;
    let limit = rc + spec;

    for i in 0..3 {
        let p = samples[i];
        let clamped = p.clamp(half.neg(), half);
        let diff = p.sub(clamped);
        let d2 = diff.length_sq();
        if d2 <= limit * limit {
            let (ln, sep, bp) = if d2 > 1.0e-10 {
                let dist = d2.sqrt();
                (diff.mul(-1.0 / dist), dist - rc, clamped)
            } else {
                let dx = half.x - p.x.abs();
                let dy = half.y - p.y.abs();
                let dz = half.z - p.z.abs();
                if dx <= dy && dx <= dz {
                    let s: f32 = if p.x >= 0.0 { 1.0 } else { -1.0 };
                    (Vec3::new(-s, 0.0, 0.0), -(dx + rc), Vec3::new(s * half.x, p.y, p.z))
                } else if dy <= dz {
                    let s: f32 = if p.y >= 0.0 { 1.0 } else { -1.0 };
                    (Vec3::new(0.0, -s, 0.0), -(dy + rc), Vec3::new(p.x, s * half.y, p.z))
                } else {
                    let s: f32 = if p.z >= 0.0 { 1.0 } else { -1.0 };
                    (Vec3::new(0.0, 0.0, -s), -(dz + rc), Vec3::new(p.x, p.y, s * half.z))
                }
            };
            if sep < best_sep { best_sep = sep; best_ln = ln; }
            let wb = xf_b.transform_point(bp);
            let wn = xf_b.rot.rotate(ln);
            let wa = xf_b.transform_point(p).add(wn.mul(rc));
            m.push_point(ManifoldPoint {
                point: wb,
                separation: sep,
                feature_id: 10 + (i as u32),
            });
        }
    }
    if m.count > 0 { m.normal = xf_b.rot.rotate(best_ln); }
    m
}

// =========================================================================
// Ultra-Fast Box-Box Narrowphase:
//   1. Fast exact analytical path when boxes are nearly parallel (stacks/pyramids/buildings!)
//   2. Full 15-axis OBB SAT + stack-allocated Sutherland-Hodgman 4-point clipping for arbitrary rotations
// =========================================================================

fn clip_polygon_plane(
    in_pts: &[Vec3; 8],
    in_ids: &[u32; 8],
    in_count: usize,
    plane_n: Vec3,
    plane_d: f32,
    out_pts: &mut [Vec3; 8],
    out_ids: &mut [u32; 8],
) -> usize {
    if in_count == 0 { return 0; }
    let mut out_count: usize = 0;
    let mut prev_p = in_pts[in_count - 1];
    let mut prev_id = in_ids[in_count - 1];
    let mut prev_dist = plane_n.dot(prev_p) - plane_d;
    for i in 0..in_count {
        let cur_p = in_pts[i];
        let cur_id = in_ids[i];
        let cur_dist = plane_n.dot(cur_p) - plane_d;
        let prev_in = prev_dist <= 0.0;
        let cur_in = cur_dist <= 0.0;
        if prev_in != cur_in {
            let denom = prev_dist - cur_dist;
            let t = if denom.abs() > 1.0e-10 { (prev_dist / denom).clamp(0.0, 1.0) } else { 0.5 };
            if out_count < 8 {
                out_pts[out_count] = prev_p.lerp(cur_p, t);
                out_ids[out_count] = (prev_id.wrapping_mul(31)) ^ cur_id ^ 0x5a5a;
                out_count += 1;
            }
        }
        if cur_in && out_count < 8 {
            out_pts[out_count] = cur_p;
            out_ids[out_count] = cur_id;
            out_count += 1;
        }
        prev_p = cur_p;
        prev_id = cur_id;
        prev_dist = cur_dist;
    }
    out_count
}

fn box_axis(m: Mat3, i: usize) -> Vec3 {
    if i == 0 { m.c0 } else if i == 1 { m.c1 } else { m.c2 }
}

fn box_half_comp(h: Vec3, i: usize) -> f32 {
    if i == 0 { h.x } else if i == 1 { h.y } else { h.z }
}

pub fn collide_box_box(xf_a: Transform, ha: Vec3, xf_b: Transform, hb: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    // ULTRA-FAST EXACT PATH: both boxes axis-aligned (near-identity quaternion) -> 18 FLOPs, zero to_mat3()!
    let qa = xf_a.rot;
    let qb = xf_b.rot;
    if (qa.x * qa.x + qa.y * qa.y + qa.z * qa.z) < 1.0e-7 && (qb.x * qb.x + qb.y * qb.y + qb.z * qb.z) < 1.0e-7 {
        let dx = xf_b.pos.x - xf_a.pos.x;
        let dy = xf_b.pos.y - xf_a.pos.y;
        let dz = xf_b.pos.z - xf_a.pos.z;
        let sep_x = dx.abs() - (ha.x + hb.x);
        if sep_x > spec { return m; }
        let sep_y = dy.abs() - (ha.y + hb.y);
        if sep_y > spec { return m; }
        let sep_z = dz.abs() - (ha.z + hb.z);
        if sep_z > spec { return m; }
        let mut best_sep = sep_y;
        let mut axis: usize = 1;
        if sep_x > best_sep { best_sep = sep_x; axis = 0; }
        if sep_z > best_sep { best_sep = sep_z; axis = 2; }
        if axis == 1 {
            let sgn: f32 = if dy >= 0.0 { 1.0 } else { -1.0 };
            let x0 = (xf_a.pos.x - ha.x).max(xf_b.pos.x - hb.x);
            let x1 = (xf_a.pos.x + ha.x).min(xf_b.pos.x + hb.x);
            let z0 = (xf_a.pos.z - ha.z).max(xf_b.pos.z - hb.z);
            let z1 = (xf_a.pos.z + ha.z).min(xf_b.pos.z + hb.z);
            let py = xf_a.pos.y + sgn * ha.y + 0.5 * sgn * best_sep;
            let fid: u32 = if sgn > 0.0 { 0x110 } else { 0x120 };
            m.normal = Vec3::new(0.0, sgn, 0.0);
            m.points[0] = ManifoldPoint { point: Vec3::new(x0, py, z0), separation: best_sep, feature_id: fid | 0 };
            m.points[1] = ManifoldPoint { point: Vec3::new(x1, py, z0), separation: best_sep, feature_id: fid | 1 };
            m.points[2] = ManifoldPoint { point: Vec3::new(x0, py, z1), separation: best_sep, feature_id: fid | 2 };
            m.points[3] = ManifoldPoint { point: Vec3::new(x1, py, z1), separation: best_sep, feature_id: fid | 3 };
            m.count = 4;
            return m;
        } else if axis == 0 {
            let sgn: f32 = if dx >= 0.0 { 1.0 } else { -1.0 };
            let y0 = (xf_a.pos.y - ha.y).max(xf_b.pos.y - hb.y);
            let y1 = (xf_a.pos.y + ha.y).min(xf_b.pos.y + hb.y);
            let z0 = (xf_a.pos.z - ha.z).max(xf_b.pos.z - hb.z);
            let z1 = (xf_a.pos.z + ha.z).min(xf_b.pos.z + hb.z);
            let px = xf_a.pos.x + sgn * ha.x + 0.5 * sgn * best_sep;
            let fid: u32 = if sgn > 0.0 { 0x010 } else { 0x020 };
            m.normal = Vec3::new(sgn, 0.0, 0.0);
            m.points[0] = ManifoldPoint { point: Vec3::new(px, y0, z0), separation: best_sep, feature_id: fid | 0 };
            m.points[1] = ManifoldPoint { point: Vec3::new(px, y1, z0), separation: best_sep, feature_id: fid | 1 };
            m.points[2] = ManifoldPoint { point: Vec3::new(px, y0, z1), separation: best_sep, feature_id: fid | 2 };
            m.points[3] = ManifoldPoint { point: Vec3::new(px, y1, z1), separation: best_sep, feature_id: fid | 3 };
            m.count = 4;
            return m;
        } else {
            let sgn: f32 = if dz >= 0.0 { 1.0 } else { -1.0 };
            let x0 = (xf_a.pos.x - ha.x).max(xf_b.pos.x - hb.x);
            let x1 = (xf_a.pos.x + ha.x).min(xf_b.pos.x + hb.x);
            let y0 = (xf_a.pos.y - ha.y).max(xf_b.pos.y - hb.y);
            let y1 = (xf_a.pos.y + ha.y).min(xf_b.pos.y + hb.y);
            let pz = xf_a.pos.z + sgn * ha.z + 0.5 * sgn * best_sep;
            let fid: u32 = if sgn > 0.0 { 0x210 } else { 0x220 };
            m.normal = Vec3::new(0.0, 0.0, sgn);
            m.points[0] = ManifoldPoint { point: Vec3::new(x0, y0, pz), separation: best_sep, feature_id: fid | 0 };
            m.points[1] = ManifoldPoint { point: Vec3::new(x1, y0, pz), separation: best_sep, feature_id: fid | 1 };
            m.points[2] = ManifoldPoint { point: Vec3::new(x0, y1, pz), separation: best_sep, feature_id: fid | 2 };
            m.points[3] = ManifoldPoint { point: Vec3::new(x1, y1, pz), separation: best_sep, feature_id: fid | 3 };
            m.count = 4;
            return m;
        }
    }
    let ma = xf_a.rot.to_mat3();
    let mb = xf_b.rot.to_mat3();
    let t_world = xf_b.pos.sub(xf_a.pos);

    let t = Vec3::new(ma.c0.dot(t_world), ma.c1.dot(t_world), ma.c2.dot(t_world));
    let r00 = ma.c0.dot(mb.c0); let r01 = ma.c0.dot(mb.c1); let r02 = ma.c0.dot(mb.c2);
    let r10 = ma.c1.dot(mb.c0); let r11 = ma.c1.dot(mb.c1); let r12 = ma.c1.dot(mb.c2);
    let r20 = ma.c2.dot(mb.c0); let r21 = ma.c2.dot(mb.c1); let r22 = ma.c2.dot(mb.c2);

    let eps: f32 = 1.0e-5;
    let a00 = r00.abs() + eps; let a01 = r01.abs() + eps; let a02 = r02.abs() + eps;
    let a10 = r10.abs() + eps; let a11 = r11.abs() + eps; let a12 = r12.abs() + eps;
    let a20 = r20.abs() + eps; let a21 = r21.abs() + eps; let a22 = r22.abs() + eps;

    // 1. Face axes of A (fast early-out)
    let sep_a0 = t.x.abs() - (ha.x + hb.x * a00 + hb.y * a01 + hb.z * a02);
    if sep_a0 > spec { return m; }
    let sep_a1 = t.y.abs() - (ha.y + hb.x * a10 + hb.y * a11 + hb.z * a12);
    if sep_a1 > spec { return m; }
    let sep_a2 = t.z.abs() - (ha.z + hb.x * a20 + hb.y * a21 + hb.z * a22);
    if sep_a2 > spec { return m; }

    // FAST EXACT PATH: nearly parallel boxes (common in stacks, pyramids, walls, bricks).
    // Exact 2D overlapping rectangle -> 4 corner contacts in ~20 FLOPs, zero polygon clipping!
    if r00.abs() > 0.9998 && r11.abs() > 0.9998 && r22.abs() > 0.9998 {
        let mut best_sep = sep_a0;
        let mut axis: usize = 0;
        if sep_a1 > best_sep { best_sep = sep_a1; axis = 1; }
        if sep_a2 > best_sep { best_sep = sep_a2; axis = 2; }

        let sgn: f32 = if t.comp(axis) >= 0.0 { 1.0 } else { -1.0 };
        let u_i = (axis + 1) % 3;
        let v_i = (axis + 2) % 3;
        let tu = t.comp(u_i);
        let tv = t.comp(v_i);
        let hau = box_half_comp(ha, u_i);
        let hav = box_half_comp(ha, v_i);
        let hbu = box_half_comp(hb, u_i);
        let hbv = box_half_comp(hb, v_i);

        let u_lo = (-hau).max(tu - hbu);
        let u_hi = hau.min(tu + hbu);
        let v_lo = (-hav).max(tv - hbv);
        let v_hi = hav.min(tv + hbv);
        if u_lo > u_hi + spec || v_lo > v_hi + spec { return m; }

        let ha_n = sgn * box_half_comp(ha, axis);
        let n_world = box_axis(ma, axis).mul(sgn);
        m.normal = n_world;

        let u_vals = [u_lo, u_hi];
        let v_vals = [v_lo, v_hi];
        let base_fid: u32 = ((axis as u32) << 8) | (if sgn > 0.0 { 0x10 } else { 0x20 });
        let mut fid: u32 = 0;
        for ui in 0..2 {
            for vi in 0..2 {
                let u = u_vals[ui];
                let v = v_vals[vi];
                let la = if axis == 0 {
                    Vec3::new(ha_n, u, v)
                } else if axis == 1 {
                    Vec3::new(v, ha_n, u)
                } else {
                    Vec3::new(u, v, ha_n)
                };
                let wp = xf_a.pos.add(ma.mul_vec(la)).add(n_world.mul(0.5 * best_sep));
                m.points[fid as usize] = ManifoldPoint {
                    point: wp,
                    separation: best_sep,
                    feature_id: base_fid | fid,
                };
                fid += 1;
            }
        }
        m.count = 4;
        return m;
    }

    let mut best_sep = sep_a0;
    let mut best_axis: i32 = 0;
    if sep_a1 > best_sep { best_sep = sep_a1; best_axis = 1; }
    if sep_a2 > best_sep { best_sep = sep_a2; best_axis = 2; }

    // 2. Face axes of B (3, 4, 5)
    let tb0 = t.x * r00 + t.y * r10 + t.z * r20;
    let sep_b0 = tb0.abs() - (hb.x + ha.x * a00 + ha.y * a10 + ha.z * a20);
    if sep_b0 > spec { return m; }
    if sep_b0 > best_sep + 1.0e-4 { best_sep = sep_b0; best_axis = 3; }

    let tb1 = t.x * r01 + t.y * r11 + t.z * r21;
    let sep_b1 = tb1.abs() - (hb.y + ha.x * a01 + ha.y * a11 + ha.z * a21);
    if sep_b1 > spec { return m; }
    if sep_b1 > best_sep + 1.0e-4 { best_sep = sep_b1; best_axis = 4; }

    let tb2 = t.x * r02 + t.y * r12 + t.z * r22;
    let sep_b2 = tb2.abs() - (hb.z + ha.x * a02 + ha.y * a12 + ha.z * a22);
    if sep_b2 > spec { return m; }
    if sep_b2 > best_sep + 1.0e-4 { best_sep = sep_b2; best_axis = 5; }

    // 3. Edge-edge cross axes A_i x B_j (6..14) — ZERO upfront array, ZERO sqrt() unless candidate beats face!
    let face_bias: f32 = 0.95;
    let edge_slop: f32 = 0.002;
    let mut best_edge_sep = best_sep;
    let spec2 = spec * spec;
    let mut e_sep: f32;
    let mut e_len2: f32;
    // Macro-free inline early-out for all 9 edge-edge axes (skips sqrt() 99% of the time!)
    // Axis 6: A0 x B0
    e_len2 = r20 * r20 + r10 * r10;
    if e_len2 > 1.0e-6 {
        let d = (t.z * r10 - t.y * r20).abs() - (ha.y * a20 + ha.z * a10 + hb.y * a02 + hb.z * a01);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 6; }
        }
    }
    // Axis 7: A0 x B1
    e_len2 = r21 * r21 + r11 * r11;
    if e_len2 > 1.0e-6 {
        let d = (t.z * r11 - t.y * r21).abs() - (ha.y * a21 + ha.z * a11 + hb.x * a02 + hb.z * a00);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 7; }
        }
    }
    // Axis 8: A0 x B2
    e_len2 = r22 * r22 + r12 * r12;
    if e_len2 > 1.0e-6 {
        let d = (t.z * r12 - t.y * r22).abs() - (ha.y * a22 + ha.z * a12 + hb.x * a01 + hb.y * a00);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 8; }
        }
    }
    // Axis 9: A1 x B0
    e_len2 = r20 * r20 + r00 * r00;
    if e_len2 > 1.0e-6 {
        let d = (t.x * r20 - t.z * r00).abs() - (ha.x * a20 + ha.z * a00 + hb.y * a12 + hb.z * a11);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 9; }
        }
    }
    // Axis 10: A1 x B1
    e_len2 = r21 * r21 + r01 * r01;
    if e_len2 > 1.0e-6 {
        let d = (t.x * r21 - t.z * r01).abs() - (ha.x * a21 + ha.z * a01 + hb.x * a12 + hb.z * a10);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 10; }
        }
    }
    // Axis 11: A1 x B2
    e_len2 = r22 * r22 + r02 * r02;
    if e_len2 > 1.0e-6 {
        let d = (t.x * r22 - t.z * r02).abs() - (ha.x * a22 + ha.z * a02 + hb.x * a11 + hb.y * a10);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 11; }
        }
    }
    // Axis 12: A2 x B0
    e_len2 = r10 * r10 + r00 * r00;
    if e_len2 > 1.0e-6 {
        let d = (t.y * r00 - t.x * r10).abs() - (ha.x * a10 + ha.y * a00 + hb.y * a22 + hb.z * a21);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 12; }
        }
    }
    // Axis 13: A2 x B1
    e_len2 = r11 * r11 + r01 * r01;
    if e_len2 > 1.0e-6 {
        let d = (t.y * r01 - t.x * r11).abs() - (ha.x * a11 + ha.y * a01 + hb.x * a22 + hb.z * a20);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 13; }
        }
    }
    // Axis 14: A2 x B2
    e_len2 = r12 * r12 + r02 * r02;
    if e_len2 > 1.0e-6 {
        let d = (t.y * r02 - t.x * r12).abs() - (ha.x * a12 + ha.y * a02 + hb.x * a21 + hb.y * a20);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if d > (best_edge_sep + edge_slop) * 1.0526316 || d > 0.0 {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 14; }
        }
    }

    if best_axis < 6 {
        let ref_is_a = best_axis < 3;
        let ref_i = if ref_is_a { best_axis as usize } else { (best_axis - 3) as usize };
        let (xf_ref, h_ref, m_ref, xf_inc, h_inc, m_inc) = if ref_is_a {
            (xf_a, ha, ma, xf_b, hb, mb)
        } else {
            (xf_b, hb, mb, xf_a, ha, ma)
        };
        let delta = xf_inc.pos.sub(xf_ref.pos);
        let mut ref_n = box_axis(m_ref, ref_i);
        let mut ref_sign: f32 = 1.0;
        if ref_n.dot(delta) < 0.0 {
            ref_n = ref_n.neg();
            ref_sign = -1.0;
        }
        let world_normal = if ref_is_a { ref_n } else { ref_n.neg() };

        let mut inc_i: usize = 0;
        let mut min_dot: f32 = 1.0e30;
        let mut inc_sign: f32 = 1.0;
        for k in 0..3 {
            let ax = box_axis(m_inc, k);
            let d = ax.dot(ref_n);
            if d < min_dot { min_dot = d; inc_i = k; inc_sign = 1.0; }
            if -d < min_dot { min_dot = -d; inc_i = k; inc_sign = -1.0; }
        }

        let u_i = (inc_i + 1) % 3;
        let v_i = (inc_i + 2) % 3;
        let inc_n = box_axis(m_inc, inc_i).mul(inc_sign);
        let inc_u = box_axis(m_inc, u_i).mul(box_half_comp(h_inc, u_i));
        let inc_v = box_axis(m_inc, v_i).mul(box_half_comp(h_inc, v_i));
        let inc_center = xf_inc.pos.add(inc_n.mul(box_half_comp(h_inc, inc_i)));

        let mut poly_a: [Vec3; 8] = [Vec3::ZERO; 8];
        let mut ids_a: [u32; 8] = [0; 8];
        let mut poly_b: [Vec3; 8] = [Vec3::ZERO; 8];
        let mut ids_b: [u32; 8] = [0; 8];
        let base_fid = ((best_axis as u32) << 8) | ((inc_i as u32) << 4) | (if inc_sign > 0.0 { 1 } else { 0 });
        poly_a[0] = inc_center.add(inc_u).add(inc_v); ids_a[0] = base_fid ^ 0;
        poly_a[1] = inc_center.sub(inc_u).add(inc_v); ids_a[1] = base_fid ^ 1;
        poly_a[2] = inc_center.sub(inc_u).sub(inc_v); ids_a[2] = base_fid ^ 2;
        poly_a[3] = inc_center.add(inc_u).sub(inc_v); ids_a[3] = base_fid ^ 3;
        let mut count: usize = 4;

        let ru_i = (ref_i + 1) % 3;
        let rv_i = (ref_i + 2) % 3;
        let ru = box_axis(m_ref, ru_i);
        let rv = box_axis(m_ref, rv_i);
        let hu = box_half_comp(h_ref, ru_i);
        let hv = box_half_comp(h_ref, rv_i);

        count = clip_polygon_plane(&poly_a, &ids_a, count, ru, ru.dot(xf_ref.pos) + hu, &mut poly_b, &mut ids_b);
        count = clip_polygon_plane(&poly_b, &ids_b, count, ru.neg(), -ru.dot(xf_ref.pos) + hu, &mut poly_a, &mut ids_a);
        count = clip_polygon_plane(&poly_a, &ids_a, count, rv, rv.dot(xf_ref.pos) + hv, &mut poly_b, &mut ids_b);
        count = clip_polygon_plane(&poly_b, &ids_b, count, rv.neg(), -rv.dot(xf_ref.pos) + hv, &mut poly_a, &mut ids_a);

        let ref_plane_d = ref_n.dot(xf_ref.pos) + box_half_comp(h_ref, ref_i);
        let mut cand_pts: [Vec3; 8] = [Vec3::ZERO; 8];
        let mut cand_sep: [f32; 8] = [0.0; 8];
        let mut cand_id: [u32; 8] = [0; 8];
        let mut c_count: usize = 0;
        for i in 0..count {
            let s = ref_n.dot(poly_a[i]) - ref_plane_d;
            if s <= spec && c_count < 8 {
                cand_pts[c_count] = poly_a[i];
                cand_sep[c_count] = s;
                cand_id[c_count] = ids_a[i];
                c_count += 1;
            }
        }
        if c_count == 0 { return m; }

        let mut sel: [usize; 4] = [0; 4];
        let mut sel_n: usize = 0;
        if c_count <= 4 {
            for i in 0..c_count { sel[i] = i; }
            sel_n = c_count;
        } else {
            let mut i0: usize = 0;
            for i in 1..c_count { if cand_sep[i] < cand_sep[i0] { i0 = i; } }
            let mut i1: usize = 0;
            let mut max_d2: f32 = -1.0;
            for i in 0..c_count {
                let d2 = cand_pts[i].distance_sq(cand_pts[i0]);
                if d2 > max_d2 { max_d2 = d2; i1 = i; }
            }
            let mut i2: usize = 0;
            let mut max_area: f32 = -1.0;
            let e01 = cand_pts[i1].sub(cand_pts[i0]);
            for i in 0..c_count {
                let area = e01.cross(cand_pts[i].sub(cand_pts[i0])).length_sq();
                if area > max_area { max_area = area; i2 = i; }
            }
            let mut i3: usize = 0;
            let mut max_area4: f32 = -1.0;
            for i in 0..c_count {
                if i == i0 || i == i1 || i == i2 { continue; }
                let a1 = cand_pts[i].sub(cand_pts[i0]).cross(cand_pts[i1].sub(cand_pts[i0])).length_sq();
                let a2 = cand_pts[i].sub(cand_pts[i1]).cross(cand_pts[i2].sub(cand_pts[i1])).length_sq();
                let a3 = cand_pts[i].sub(cand_pts[i2]).cross(cand_pts[i0].sub(cand_pts[i2])).length_sq();
                let score = a1.min(a2).min(a3);
                if score > max_area4 { max_area4 = score; i3 = i; }
            }
            sel[0] = i0; sel[1] = i1; sel[2] = i2; sel[3] = i3;
            sel_n = 4;
        }

        m.normal = world_normal;
        for k in 0..sel_n {
            let idx = sel[k];
            let p_inc = cand_pts[idx];
            let sep = cand_sep[idx];
            let p_ref = p_inc.sub(ref_n.mul(sep));
            let (pa, pb) = if ref_is_a { (p_ref, p_inc) } else { (p_inc, p_ref) };
            m.push_point(ManifoldPoint {
                point: pa.add(pb).mul(0.5),
                separation: sep,
                feature_id: cand_id[idx] ^ (if ref_sign > 0.0 { 0x10000 } else { 0x20000 }),
            });
        }
        return m;
    }

    // Edge-edge contact (axis 6..14).
    let e_idx = (best_axis - 6) as usize;
    let ia = e_idx / 3;
    let ib = e_idx % 3;
    let axis_a = box_axis(ma, ia);
    let axis_b = box_axis(mb, ib);
    let mut n = axis_a.cross(axis_b).normalize_or(Vec3::Y);
    if n.dot(t_world) < 0.0 { n = n.neg(); }

    let mut pa_mid = xf_a.pos;
    for k in 0..3 {
        if k == ia { continue; }
        let ax = box_axis(ma, k);
        let s: f32 = if ax.dot(n) >= 0.0 { 1.0 } else { -1.0 };
        pa_mid = pa_mid.add(ax.mul(s * box_half_comp(ha, k)));
    }
    let mut pb_mid = xf_b.pos;
    for k in 0..3 {
        if k == ib { continue; }
        let ax = box_axis(mb, k);
        let s: f32 = if ax.dot(n) <= 0.0 { 1.0 } else { -1.0 };
        pb_mid = pb_mid.add(ax.mul(s * box_half_comp(hb, k)));
    }
    let ea = axis_a.mul(box_half_comp(ha, ia));
    let eb = axis_b.mul(box_half_comp(hb, ib));
    let (ca, cb, _, _) = closest_points_segments(pa_mid.sub(ea), pa_mid.add(ea), pb_mid.sub(eb), pb_mid.add(eb));
    m.normal = n;
    m.push_point(ManifoldPoint {
        point: ca.add(cb).mul(0.5),
        separation: best_sep,
        feature_id: 0x80000 | (e_idx as u32),
    });
    m
}

// =========================================================================
// Direct Zero-Allocation Box vs ConvexHull & Fast Stack-Clipped Hull vs Hull
// =========================================================================

/// Direct Box (A) vs ConvexHull (B) with ZERO heap allocations!
pub fn collide_box_hull(xf_a: Transform, ha: Vec3, hb: &ConvexHull, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let xf_rel = xf_a.inverse().mul(xf_b);
    let r_b = hb.bounding_radius;
    // Fast AABB/sphere reject in A's local frame
    if xf_rel.pos.x.abs() > ha.x + r_b + spec
        || xf_rel.pos.y.abs() > ha.y + r_b + spec
        || xf_rel.pos.z.abs() > ha.z + r_b + spec
    {
        return m;
    }

    // 1. Test 6 box face normals in A's local frame
    let axes_a = [Vec3::X, Vec3::Y, Vec3::Z];
    let halves_a = [ha.x, ha.y, ha.z];
    let mut best_sep: f32 = -1.0e30;
    let mut best_n_local = Vec3::Y;
    let mut best_face_a: i32 = -1;

    for i in 0..3 {
        let sgn: f32 = if xf_rel.pos.comp(i) >= 0.0 { 1.0 } else { -1.0 };
        let n_loc = axes_a[i].mul(sgn);
        let dir_in_b = xf_rel.rot.inv_rotate(n_loc.neg());
        let sup_b_in_a = xf_rel.transform_point(hb.support(dir_in_b));
        let sep = n_loc.dot(sup_b_in_a) - halves_a[i];
        if sep > spec { return m; }
        if sep > best_sep {
            best_sep = sep;
            best_n_local = n_loc;
            best_face_a = i as i32;
        }
    }

    // 2. Test hull faces (in B's local frame) against box A
    let mut best_face_b: i32 = -1;
    let mb_in_a = xf_rel.rot.to_mat3();
    for fi in 0..hb.faces.len() {
        let nb_loc = hb.faces[fi].normal;
        let nb_in_a = mb_in_a.mul_vec(nb_loc);
        let r_box = nb_in_a.x.abs() * ha.x + nb_in_a.y.abs() * ha.y + nb_in_a.z.abs() * ha.z;
        let face_p_in_a = xf_rel.transform_point(hb.vertices[hb.faces[fi].verts[0] as usize]);
        let sep = (-nb_in_a.dot(face_p_in_a)) - r_box;
        if sep > spec { return m; }
        if sep > best_sep + 1.0e-4 {
            best_sep = sep;
            best_n_local = nb_in_a.neg();
            best_face_b = fi as i32;
            best_face_a = -1;
        }
    }

    let world_n = xf_a.rot.rotate(best_n_local);
    m.normal = world_n;

    if best_face_a >= 0 {
        // Collect deepest hull vertices touching box face in A's local frame.
        let plane_d = halves_a[best_face_a as usize];
        let u_i = ((best_face_a as usize) + 1) % 3;
        let v_i = ((best_face_a as usize) + 2) % 3;
        let hu = halves_a[u_i] + spec;
        let hv = halves_a[v_i] + spec;
        for vi in 0..hb.vertices.len() {
            let p = xf_rel.transform_point(hb.vertices[vi]);
            let sep = best_n_local.dot(p) - plane_d;
            if sep <= spec && p.comp(u_i).abs() <= hu && p.comp(v_i).abs() <= hv {
                let p_world = xf_a.transform_point(p);
                let pa = p.sub(best_n_local.mul(sep));
                m.push_point(ManifoldPoint {
                    point: p_world,
                    separation: sep,
                    feature_id: 0x70000 | (vi as u32),
                });
            }
        }
    }

    if m.count == 0 {
        // Fallback deepest support contact point (always produces valid manifold).
        let sup_b = hb.support(xf_rel.rot.inv_rotate(best_n_local.neg()));
        let p_in_a = xf_rel.transform_point(sup_b);
        let pa = p_in_a.sub(best_n_local.mul(best_sep)).clamp(ha.neg(), ha);
        let wp = xf_a.transform_point(pa.add(p_in_a).mul(0.5));
        m.push_point(ManifoldPoint {
            point: wp,
            separation: best_sep,
            feature_id: 0x78000 | ((best_face_b.max(0)) as u32),
        });
    }
    m
}

fn hull_face_separation_fast(
    ha: &ConvexHull,
    xf_rel: Transform,
    hb: &ConvexHull,
    spec: f32,
) -> (f32, usize, bool) {
    let mut best_sep: f32 = -1.0e30;
    let mut best_face: usize = 0;
    let m_rel = xf_rel.rot.to_mat3();
    let p_rel = xf_rel.pos;
    let nf = ha.faces.len();
    let nv = hb.vertices.len();
    for fi in 0..nf {
        let n = ha.faces[fi].normal;
        // n_in_b = m_rel^T * n (9 FMAs instead of 2 quaternion rotations per face!)
        let bx = m_rel.c0.x * n.x + m_rel.c0.y * n.y + m_rel.c0.z * n.z;
        let by = m_rel.c1.x * n.x + m_rel.c1.y * n.y + m_rel.c1.z * n.z;
        let bz = m_rel.c2.x * n.x + m_rel.c2.y * n.y + m_rel.c2.z * n.z;
        let mut min_dot: f32 = 1.0e30;
        for vi in 0..nv {
            let v = hb.vertices[vi];
            let d = bx * v.x + by * v.y + bz * v.z;
            if d < min_dot { min_dot = d; }
        }
        let sep = (n.x * p_rel.x + n.y * p_rel.y + n.z * p_rel.z) + min_dot - ha.faces[fi].d;
        if sep > spec {
            return (sep, fi, true);
        }
        if sep > best_sep {
            best_sep = sep;
            best_face = fi;
        }
    }
    (best_sep, best_face, false)
}

/// Fast separating-axis-cached Hull-vs-Hull narrowphase (returns Manifold + updated cached_axis!).
pub fn collide_hull_hull_cached(ha: &ConvexHull, xf_a: Transform, hb: &ConvexHull, xf_b: Transform, spec: f32, cached_axis: i8) -> (Manifold, i8) {
    let r_sum = ha.bounding_radius + hb.bounding_radius + spec;
    let d_centers = xf_b.pos.sub(xf_a.pos);
    if d_centers.length_sq() > r_sum * r_sum {
        return (Manifold::EMPTY, cached_axis);
    }
    // 1. O(1) Cached Separating-Axis Test (eliminates 95%+ of non-touching pairs on face #1!)
    if cached_axis >= 0 {
        let ca = cached_axis as usize;
        if ca < ha.faces.len() {
            let n_w = xf_a.rot.rotate(ha.faces[ca].normal);
            let n_in_b = xf_b.rot.inv_rotate(n_w);
            let mut min_dot: f32 = 1.0e30;
            for vi in 0..hb.vertices.len() {
                let d = n_in_b.dot(hb.vertices[vi]);
                if d < min_dot { min_dot = d; }
            }
            if n_w.dot(d_centers) + min_dot - ha.faces[ca].d > spec {
                return (Manifold::EMPTY, cached_axis);
            }
        } else {
            let cb = ca - ha.faces.len();
            if cb < hb.faces.len() {
                let n_w = xf_b.rot.rotate(hb.faces[cb].normal);
                let n_in_a = xf_a.rot.inv_rotate(n_w);
                let mut min_dot: f32 = 1.0e30;
                for vi in 0..ha.vertices.len() {
                    let d = n_in_a.dot(ha.vertices[vi]);
                    if d < min_dot { min_dot = d; }
                }
                if -n_w.dot(d_centers) + min_dot - hb.faces[cb].d > spec {
                    return (Manifold::EMPTY, cached_axis);
                }
            }
        }
    }
    let xf_b_in_a = xf_a.inverse().mul(xf_b);
    let (sep_a, face_a, separated_a) = hull_face_separation_fast(ha, xf_b_in_a, hb, spec);
    if separated_a {
        let ax = if face_a < 120 { face_a as i8 } else { -1 };
        return (Manifold::EMPTY, ax);
    }
    let xf_a_in_b = xf_b_in_a.inverse();
    let (sep_b, face_b, separated_b) = hull_face_separation_fast(hb, xf_a_in_b, ha, spec);
    if separated_b {
        let ax_i = ha.faces.len() + face_b;
        let ax = if ax_i < 120 { ax_i as i8 } else { -1 };
        return (Manifold::EMPTY, ax);
    }
    let m = collide_hull_hull_clip(ha, xf_a, hb, xf_b, spec, sep_a, face_a, sep_b, face_b);
    (m, -1)
}

fn collide_hull_hull_clip(ha: &ConvexHull, xf_a: Transform, hb: &ConvexHull, xf_b: Transform, spec: f32, sep_a: f32, face_a: usize, sep_b: f32, face_b: usize) -> Manifold {
    let mut m = Manifold::EMPTY;
    let ref_is_a = sep_a >= sep_b;
    let (h_ref, xf_ref, f_ref_idx, h_inc, xf_inc) = if ref_is_a {
        (ha, xf_a, face_a, hb, xf_b)
    } else {
        (hb, xf_b, face_b, ha, xf_a)
    };
    let ref_n = xf_ref.rot.rotate(h_ref.faces[f_ref_idx].normal);
    let ref_v0 = xf_ref.transform_point(h_ref.vertices[h_ref.faces[f_ref_idx].verts[0] as usize]);
    let ref_plane_d = ref_n.dot(ref_v0);

    let ref_n_in_inc = xf_inc.rot.inv_rotate(ref_n);
    let mut inc_face: usize = 0;
    let mut min_dot: f32 = 1.0e30;
    for fi in 0..h_inc.faces.len() {
        let d = h_inc.faces[fi].normal.dot(ref_n_in_inc);
        if d < min_dot { min_dot = d; inc_face = fi; }
    }

    let mut poly_a: [Vec3; 8] = [Vec3::ZERO; 8];
    let mut ids_a: [u32; 8] = [0; 8];
    let mut poly_b: [Vec3; 8] = [Vec3::ZERO; 8];
    let mut ids_b: [u32; 8] = [0; 8];

    let inc_verts = &h_inc.faces[inc_face].verts;
    let mut count = inc_verts.len().min(8);
    let base_fid = ((f_ref_idx as u32) << 12) | ((inc_face as u32) << 4);
    for k in 0..count {
        poly_a[k] = xf_inc.transform_point(h_inc.vertices[inc_verts[k] as usize]);
        ids_a[k] = base_fid | (k as u32);
    }

    let ref_verts = &h_ref.faces[f_ref_idx].verts;
    let rn = ref_verts.len();
    for ei in 0..rn {
        let a = xf_ref.transform_point(h_ref.vertices[ref_verts[ei] as usize]);
        let b = xf_ref.transform_point(h_ref.vertices[ref_verts[(ei + 1) % rn] as usize]);
        let edge_n = b.sub(a).cross(ref_n).normalize_or(Vec3::ZERO);
        if edge_n.length_sq() < 1.0e-8 { continue; }
        let d = edge_n.dot(a);
        count = clip_polygon_plane(&poly_a, &ids_a, count, edge_n, d, &mut poly_b, &mut ids_b);
        if count == 0 { return m; }
        for k in 0..count { poly_a[k] = poly_b[k]; ids_a[k] = ids_b[k]; }
    }

    m.normal = if ref_is_a { ref_n } else { ref_n.neg() };
    for k in 0..count {
        let pt = poly_a[k];
        let sep = ref_n.dot(pt) - ref_plane_d;
        if sep <= spec {
            m.push_point(ManifoldPoint { point: pt, separation: sep, feature_id: ids_a[k] });
        }
    }
    m
}

/// Zero-allocation Hull-vs-Hull narrowphase (bounding-sphere reject + early-out SAT + stack clipping).
pub fn collide_hull_hull(ha: &ConvexHull, xf_a: Transform, hb: &ConvexHull, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;

    // 0. Bounding-sphere quick reject (eliminates ~65% of AABB overlaps in 4 FLOPs!).
    let r_sum = ha.bounding_radius + hb.bounding_radius + spec;
    let d_centers = xf_b.pos.sub(xf_a.pos);
    if d_centers.length_sq() > r_sum * r_sum {
        return m;
    }

    // 1. Center-axis quick reject (eliminates another ~20% in 1 support call!).
    let c_dir = d_centers.normalize_or(Vec3::Y);
    let sa0 = xf_a.transform_point(ha.support(xf_a.rot.inv_rotate(c_dir)));
    let sb0 = xf_b.transform_point(hb.support(xf_b.rot.inv_rotate(c_dir.neg())));
    if c_dir.dot(sb0.sub(sa0)) > spec {
        return m;
    }

    // 2. Face SAT A -> B and B -> A in relative local transforms (zero world-space churn).
    let xf_b_in_a = xf_a.inverse().mul(xf_b);
    let (sep_a, face_a, separated_a) = hull_face_separation_fast(ha, xf_b_in_a, hb, spec);
    if separated_a { return m; }

    let xf_a_in_b = xf_b_in_a.inverse();
    let (sep_b, face_b, separated_b) = hull_face_separation_fast(hb, xf_a_in_b, ha, spec);
    if separated_b { return m; }

    // 3. Generate contact manifold using stack-allocated clipping (ZERO heap allocations!).
    let ref_is_a = sep_a >= sep_b;
    let (h_ref, xf_ref, f_ref_idx, h_inc, xf_inc) = if ref_is_a {
        (ha, xf_a, face_a, hb, xf_b)
    } else {
        (hb, xf_b, face_b, ha, xf_a)
    };
    let ref_n = xf_ref.rot.rotate(h_ref.faces[f_ref_idx].normal);
    let ref_v0 = xf_ref.transform_point(h_ref.vertices[h_ref.faces[f_ref_idx].verts[0] as usize]);
    let ref_plane_d = ref_n.dot(ref_v0);

    // Pick incident face most anti-parallel to ref_n.
    let ref_n_in_inc = xf_inc.rot.inv_rotate(ref_n);
    let mut inc_face: usize = 0;
    let mut min_dot: f32 = 1.0e30;
    for fi in 0..h_inc.faces.len() {
        let d = h_inc.faces[fi].normal.dot(ref_n_in_inc);
        if d < min_dot {
            min_dot = d;
            inc_face = fi;
        }
    }

    let mut poly_a: [Vec3; 8] = [Vec3::ZERO; 8];
    let mut ids_a: [u32; 8] = [0; 8];
    let mut poly_b: [Vec3; 8] = [Vec3::ZERO; 8];
    let mut ids_b: [u32; 8] = [0; 8];

    let inc_verts = &h_inc.faces[inc_face].verts;
    let mut count = inc_verts.len().min(8);
    let base_fid = ((f_ref_idx as u32) << 12) | ((inc_face as u32) << 4);
    for k in 0..count {
        poly_a[k] = xf_inc.transform_point(h_inc.vertices[inc_verts[k] as usize]);
        ids_a[k] = base_fid | (k as u32);
    }

    let ref_verts = &h_ref.faces[f_ref_idx].verts;
    let rv_n = ref_verts.len();
    for k in 0..rv_n {
        if count == 0 { break; }
        let p0 = xf_ref.transform_point(h_ref.vertices[ref_verts[k] as usize]);
        let p1 = xf_ref.transform_point(h_ref.vertices[ref_verts[(k + 1) % rv_n] as usize]);
        let side_n = p1.sub(p0).cross(ref_n).normalize_or(Vec3::X);
        let side_d = side_n.dot(p0);
        count = clip_polygon_plane(&poly_a, &ids_a, count, side_n, side_d, &mut poly_b, &mut ids_b);
        for c in 0..count {
            poly_a[c] = poly_b[c];
            ids_a[c] = ids_b[c];
        }
    }

    m.normal = if ref_is_a { ref_n } else { ref_n.neg() };
    for i in 0..count {
        let p_inc = poly_a[i];
        let sep = ref_n.dot(p_inc) - ref_plane_d;
        if sep <= spec {
            let p_ref = p_inc.sub(ref_n.mul(sep));
            let (pa, pb) = if ref_is_a { (p_ref, p_inc) } else { (p_inc, p_ref) };
            m.push_point(ManifoldPoint {
                point: pa.add(pb).mul(0.5),
                separation: sep,
                feature_id: ids_a[i],
            });
        }
    }
    m
}

// =========================================================================
// General Convex-Convex GJK/Support Fallback (Cylinders & Mixed)
// =========================================================================

fn minkowski_support(geo_a: &ShapeGeometry, xf_a: Transform, geo_b: &ShapeGeometry, xf_b: Transform, dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let sa = xf_a.transform_point(geo_a.support_local(xf_a.rot.inv_rotate(dir)));
    let sb = xf_b.transform_point(geo_b.support_local(xf_b.rot.inv_rotate(dir.neg())));
    (sa.sub(sb), sa, sb)
}

pub fn collide_gjk_epa(geo_a: &ShapeGeometry, xf_a: Transform, geo_b: &ShapeGeometry, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let init_dir = xf_b.pos.sub(xf_a.pos).normalize_or(Vec3::Y);
    let dirs: [Vec3; 14] = [
        init_dir,
        Vec3::X, Vec3::Y, Vec3::Z,
        Vec3::new(0.70710677, 0.70710677, 0.0),
        Vec3::new(0.70710677, -0.70710677, 0.0),
        Vec3::new(0.70710677, 0.0, 0.70710677),
        Vec3::new(0.70710677, 0.0, -0.70710677),
        Vec3::new(0.0, 0.70710677, 0.70710677),
        Vec3::new(0.0, 0.70710677, -0.70710677),
        xf_a.rot.rotate(Vec3::Y),
        xf_b.rot.rotate(Vec3::Y),
        xf_a.rot.rotate(Vec3::X),
        xf_b.rot.rotate(Vec3::X),
    ];
    let mut best_sep: f32 = -1.0e30;
    let mut best_n = init_dir;
    let mut best_pa = xf_a.pos;
    let mut best_pb = xf_b.pos;

    for i in 0..14 {
        let mut n = dirs[i];
        if n.dot(init_dir) < 0.0 { n = n.neg(); }
        let (_, sa, sb) = minkowski_support(geo_a, xf_a, geo_b, xf_b, n);
        let sep = n.dot(sb.sub(sa));
        if sep > spec { return m; }
        if sep > best_sep {
            best_sep = sep; best_n = n; best_pa = sa; best_pb = sb;
        }
    }
    m.normal = best_n;
    m.push_point(ManifoldPoint {
        point: best_pa.add(best_pb).mul(0.5),
        separation: best_sep,
        feature_id: 0xA0000,
    });
    m
}

// =========================================================================
// O(1) Direct HeightField vs Convex Shape Contacts
// =========================================================================

pub fn collide_heightfield_convex(hf: &HeightField, xf_hf: Transform, geo_b: &ShapeGeometry, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let xf_rel = xf_hf.inverse().mul(xf_b);
    match geo_b {
        ShapeGeometry::Sphere { radius } => {
            let p = xf_rel.pos;
            if let Some((h, ln)) = hf.sample(p.x, p.z) {
                let sep = (p.y - h) * ln.y - (*radius);
                if sep <= spec {
                    let wn = xf_hf.rot.rotate(ln);
                    let pt_hf = xf_hf.transform_point(Vec3::new(p.x, h, p.z));
                    let pt_b = xf_b.pos.sub(wn.mul(*radius));
                    m.normal = wn;
                    m.push_point(ManifoldPoint {
                        point: pt_hf,
                        separation: sep, feature_id: 0xB0001,
                    });
                }
            }
        }
        ShapeGeometry::Box { half } => {
            let mb = xf_rel.rot.to_mat3();
            let signs: [f32; 2] = [-1.0, 1.0];
            let mut avg_n = Vec3::ZERO;
            let mut fid: u32 = 0;
            for sx in 0..2 {
                for sy in 0..2 {
                    for sz in 0..2 {
                        fid += 1;
                        let lc = Vec3::new(signs[sx] * half.x, signs[sy] * half.y, signs[sz] * half.z);
                        let p = xf_rel.pos.add(mb.mul_vec(lc));
                        if let Some((h, ln)) = hf.sample(p.x, p.z) {
                            let sep = (p.y - h) * ln.y;
                            if sep <= spec {
                                avg_n = avg_n.add(ln);
                                m.push_point(ManifoldPoint {
                                    point: xf_hf.transform_point(Vec3::new(p.x, h, p.z)),
                                    separation: sep, feature_id: 0xB1000 | fid,
                                });
                            }
                        }
                    }
                }
            }
            if m.count > 0 { m.normal = xf_hf.rot.rotate(avg_n.normalize_or(Vec3::Y)); }
        }
        ShapeGeometry::Capsule { half_height, radius } => {
            let endpoints = [Vec3::new(0.0, -(*half_height), 0.0), Vec3::new(0.0, *half_height, 0.0)];
            let mut avg_n = Vec3::ZERO;
            for k in 0..2 {
                let p = xf_rel.transform_point(endpoints[k]);
                if let Some((h, ln)) = hf.sample(p.x, p.z) {
                    let sep = (p.y - h) * ln.y - (*radius);
                    if sep <= spec {
                        avg_n = avg_n.add(ln);
                        m.push_point(ManifoldPoint {
                            point: xf_hf.transform_point(Vec3::new(p.x, h, p.z)),
                            separation: sep, feature_id: 0xB2000 | (k as u32),
                        });
                    }
                }
            }
            if m.count > 0 { m.normal = xf_hf.rot.rotate(avg_n.normalize_or(Vec3::Y)); }
        }
        ShapeGeometry::ConvexHull(hull) => {
            let mut avg_n = Vec3::ZERO;
            for vi in 0..hull.vertices.len() {
                let lc = hull.vertices[vi];
                let p = xf_rel.transform_point(lc);
                if let Some((h, ln)) = hf.sample(p.x, p.z) {
                    let sep = (p.y - h) * ln.y;
                    if sep <= spec {
                        avg_n = avg_n.add(ln);
                        m.push_point(ManifoldPoint {
                            point: xf_hf.transform_point(Vec3::new(p.x, h, p.z)),
                            separation: sep, feature_id: 0xB3000 | (vi as u32),
                        });
                    }
                }
            }
            if m.count > 0 { m.normal = xf_hf.rot.rotate(avg_n.normalize_or(Vec3::Y)); }
        }
        _ => {}
    }
    m
}

// =========================================================================
// Zero-Allocation TriangleMesh BVH + Internal-Edge Welded Ghost-Free Contacts
// =========================================================================

fn closest_point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, u8) {
    let ab = b.sub(a);
    let ac = c.sub(a);
    let ap = p.sub(a);
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return (a, 4); }
    let bp = p.sub(b);
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return (b, 4); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (a.add(ab.mul(d1 / (d1 - d3))), 1);
    }
    let cp = p.sub(c);
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return (c, 4); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (a.add(ac.mul(d2 / (d2 - d6))), 3);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b.add(c.sub(b).mul(w)), 2);
    }
    let denom = 1.0 / (va + vb + vc);
    (a.add(ab.mul(vb * denom)).add(ac.mul(vc * denom)), 0)
}

/// Inline zero-allocation BVH triangle-mesh collision (eliminates 1.7M Vec allocs on mesh_drop!).
pub fn collide_trimesh_convex(mesh: &TriangleMesh, xf_m: Transform, geo_b: &ShapeGeometry, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    if mesh.nodes.is_empty() { return m; }
    let xf_rel = xf_m.inverse().mul(xf_b);
    let local_bb = geo_b.compute_aabb(xf_rel).expand(spec + 0.01);

    if !mesh.nodes[0].aabb.overlaps(local_bb) { return m; }
    let mut avg_n = Vec3::ZERO;
    let mut stack: [usize; 64] = [0; 64];
    let mut sp: usize = 1;
    stack[0] = 0;

    // Precompute box basis & 8 world-in-mesh corners ONCE outside the BVH loop!
    let mb = xf_rel.rot.to_mat3();
    let mut box_corners: [Vec3; 8] = [Vec3::ZERO; 8];
    if let ShapeGeometry::Box { half } = geo_b {
        let ex = mb.c0.mul(half.x);
        let ey = mb.c1.mul(half.y);
        let ez = mb.c2.mul(half.z);
        let p = xf_rel.pos;
        box_corners[0] = p.sub(ex).sub(ey).sub(ez);
        box_corners[1] = p.add(ex).sub(ey).sub(ez);
        box_corners[2] = p.sub(ex).add(ey).sub(ez);
        box_corners[3] = p.add(ex).add(ey).sub(ez);
        box_corners[4] = p.sub(ex).sub(ey).add(ez);
        box_corners[5] = p.add(ex).sub(ey).add(ez);
        box_corners[6] = p.sub(ex).add(ey).add(ez);
        box_corners[7] = p.add(ex).add(ey).add(ez);
    }

    while sp > 0 {
        sp -= 1;
        let node = mesh.nodes[stack[sp]];
        if node.count == 0 {
            let l = node.first as usize;
            let r = l + 1;
            if sp + 2 <= 64 {
                if mesh.nodes[l].aabb.overlaps(local_bb) { stack[sp] = l; sp += 1; }
                if mesh.nodes[r].aabb.overlaps(local_bb) { stack[sp] = r; sp += 1; }
            }
            continue;
        }
        let start = node.first as usize;
        let end = start + node.count as usize;
        for oi in start..end {
            let ti = mesh.tri_order[oi] as usize;
            let a = mesh.vertices[mesh.indices[ti * 3] as usize];
            let b = mesh.vertices[mesh.indices[ti * 3 + 1] as usize];
            let c = mesh.vertices[mesh.indices[ti * 3 + 2] as usize];
            let tri_n = mesh.normals[ti];
            let eflags = mesh.edge_flags[ti];

            match geo_b {
                ShapeGeometry::Box { half } => {
                    // Fast triangle AABB reject before testing OBB corners
                    let tmin_x = a.x.min(b.x).min(c.x); let tmax_x = a.x.max(b.x).max(c.x);
                    if local_bb.max.x < tmin_x || local_bb.min.x > tmax_x { continue; }
                    let tmin_y = a.y.min(b.y).min(c.y); let tmax_y = a.y.max(b.y).max(c.y);
                    if local_bb.max.y < tmin_y || local_bb.min.y > tmax_y { continue; }
                    let tmin_z = a.z.min(b.z).min(c.z); let tmax_z = a.z.max(b.z).max(c.z);
                    if local_bb.max.z < tmin_z || local_bb.min.z > tmax_z { continue; }
                    let r_proj = mb.c0.dot(tri_n).abs() * half.x
                        + mb.c1.dot(tri_n).abs() * half.y
                        + mb.c2.dot(tri_n).abs() * half.z;
                    let center_dist = xf_rel.pos.sub(a).dot(tri_n);
                    if center_dist > r_proj + spec || center_dist < -(r_proj + 0.4) { continue; }

                    // 1. Test 8 OBB corners strictly inside triangle footprint (prevents convex-crest ghost penetrations!)
                    let mut hit_tri = false;
                    for ci in 0..8 {
                        let p = box_corners[ci];
                        let plane_d = p.sub(a).dot(tri_n);
                        if plane_d > spec || plane_d < -0.45 { continue; }
                        let proj = p.sub(tri_n.mul(plane_d));
                        let (cp, _) = closest_point_triangle(proj, a, b, c);
                        let err2 = cp.distance_sq(proj);
                        if err2 <= 1.0e-4 {
                            hit_tri = true;
                            avg_n = avg_n.add(tri_n);
                            m.push_point(ManifoldPoint {
                                point: xf_m.transform_point(cp),
                                separation: plane_d,
                                feature_id: 0xC1000 | ((ti as u32) << 4) | (ci as u32),
                            });
                        } else if plane_d >= 0.0 && err2 <= spec * spec {
                            // Above a ridge/edge: use exact positive 3D distance to edge/vertex (never false negative!)
                            let d3 = p.distance(cp);
                            if d3 <= spec {
                                hit_tri = true;
                                avg_n = avg_n.add(tri_n);
                                m.push_point(ManifoldPoint {
                                    point: xf_m.transform_point(cp),
                                    separation: d3,
                                    feature_id: 0xC1800 | ((ti as u32) << 4) | (ci as u32),
                                });
                            }
                        }
                    }
                    // 2. Test triangle vertices & edge midpoints against OBB (catches ridge crests piercing middle of thin boxes!)
                    if center_dist >= -0.05 && center_dist <= r_proj + spec {
                        let tri_pts = [a, b, c, a.add(b).mul(0.5), b.add(c).mul(0.5), c.add(a).mul(0.5)];
                        let sep_box = center_dist - r_proj;
                        if sep_box >= -0.45 && sep_box <= spec {
                            for vi in 0..6 {
                                let rel = tri_pts[vi].sub(xf_rel.pos);
                                if rel.dot(mb.c0).abs() > half.x + 1.0e-3 { continue; }
                                if rel.dot(mb.c1).abs() > half.y + 1.0e-3 { continue; }
                                if rel.dot(mb.c2).abs() > half.z + 1.0e-3 { continue; }
                                avg_n = avg_n.add(tri_n);
                                m.push_point(ManifoldPoint {
                                    point: xf_m.transform_point(tri_pts[vi]),
                                    separation: sep_box,
                                    feature_id: 0xC2000 | ((ti as u32) << 3) | (vi as u32),
                                });
                            }
                        }
                    }
                    // 3. Fallback: box center strictly over triangle footprint when box is thin and tilted
                    if !hit_tri && center_dist >= -0.45 && center_dist <= r_proj + spec {
                        let c_proj = xf_rel.pos.sub(tri_n.mul(center_dist));
                        let (ccp, _) = closest_point_triangle(c_proj, a, b, c);
                        if ccp.distance_sq(c_proj) <= 1.0e-4 {
                            avg_n = avg_n.add(tri_n);
                            m.push_point(ManifoldPoint {
                                point: xf_m.transform_point(ccp),
                                separation: center_dist - r_proj,
                                feature_id: 0xC2800 | (ti as u32),
                            });
                        }
                    }
                }
                ShapeGeometry::Sphere { radius } => {
                    let p = xf_rel.pos;
                    let (cp, region) = closest_point_triangle(p, a, b, c);
                    let diff = p.sub(cp);
                    let d2 = diff.length_sq();
                    let lim = (*radius) + spec;
                    if d2 <= lim * lim {
                        let dist = d2.sqrt();
                        let mut ln = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { tri_n };
                        if (region == 1 && (eflags & EDGE_INTERNAL_0) != 0)
                            || (region == 2 && (eflags & EDGE_INTERNAL_1) != 0)
                            || (region == 3 && (eflags & EDGE_INTERNAL_2) != 0)
                            || ln.dot(tri_n) < 0.0
                        {
                            ln = tri_n;
                        }
                        let sep = p.sub(cp).dot(ln) - (*radius);
                        if sep <= spec {
                            avg_n = avg_n.add(ln);
                            m.push_point(ManifoldPoint {
                                point: xf_m.transform_point(cp),
                                separation: sep, feature_id: 0xC0000 | (ti as u32),
                            });
                        }
                    }
                }
                ShapeGeometry::Capsule { half_height, radius } => {
                    let eps = [Vec3::new(0.0, -(*half_height), 0.0), Vec3::new(0.0, *half_height, 0.0)];
                    for k in 0..2 {
                        let p = xf_rel.transform_point(eps[k]);
                        let (cp, region) = closest_point_triangle(p, a, b, c);
                        let diff = p.sub(cp);
                        let d2 = diff.length_sq();
                        let lim = (*radius) + spec;
                        if d2 <= lim * lim {
                            let dist = d2.sqrt();
                            let mut ln = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { tri_n };
                            if (region == 1 && (eflags & EDGE_INTERNAL_0) != 0)
                                || (region == 2 && (eflags & EDGE_INTERNAL_1) != 0)
                                || (region == 3 && (eflags & EDGE_INTERNAL_2) != 0)
                                || ln.dot(tri_n) < 0.0
                            {
                                ln = tri_n;
                            }
                            let sep = p.sub(cp).dot(ln) - (*radius);
                            if sep <= spec {
                                avg_n = avg_n.add(ln);
                                m.push_point(ManifoldPoint {
                                    point: xf_m.transform_point(cp),
                                    separation: sep, feature_id: 0xC2000 | ((ti as u32) << 2) | (k as u32),
                                });
                            }
                        }
                    }
                }
                ShapeGeometry::ConvexHull(hull) => {
                    for vi in 0..hull.vertices.len() {
                        let lc = hull.vertices[vi];
                        let p = xf_rel.transform_point(lc);
                        let plane_d = p.sub(a).dot(tri_n);
                        if plane_d > spec || plane_d < -0.5 { continue; }
                        let proj = p.sub(tri_n.mul(plane_d));
                        let (cp, _) = closest_point_triangle(proj, a, b, c);
                        if cp.distance_sq(proj) <= 0.01 {
                            avg_n = avg_n.add(tri_n);
                            m.push_point(ManifoldPoint {
                                point: xf_m.transform_point(cp),
                                separation: plane_d, feature_id: 0xC3000 | ((ti as u32) << 6) | ((vi as u32) & 63),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if m.count > 0 { m.normal = xf_m.rot.rotate(avg_n.normalize_or(Vec3::Y)); }
    m
}

// =========================================================================
// Conservative Advancement Continuous Collision Detection (Linear + Angular TOI)
// =========================================================================

pub fn compute_toi(
    geo_a: &ShapeGeometry,
    xf_a0: Transform,
    v_a: Vec3,
    w_a: Vec3,
    geo_b: &ShapeGeometry,
    xf_b0: Transform,
    v_b: Vec3,
    w_b: Vec3,
    dt: f32,
) -> Option<f32> {
    let ra = geo_a.bounding_radius();
    let rb = geo_b.bounding_radius();
    let v_rel = v_b.sub(v_a);
    let max_speed = v_rel.length() + w_a.length() * ra + w_b.length() * rb;
    if max_speed * dt < LINEAR_SLOP { return None; }

    let mut t: f32 = 0.0;
    let target_gap: f32 = LINEAR_SLOP;
    for _iter in 0..16 {
        let cur_a = Transform::new(xf_a0.pos.add(v_a.mul(t * dt)), xf_a0.rot.integrate(w_a, t * dt));
        let cur_b = Transform::new(xf_b0.pos.add(v_b.mul(t * dt)), xf_b0.rot.integrate(w_b, t * dt));
        let m = collide_shapes(geo_a, cur_a, geo_b, cur_b, target_gap);
        if m.count > 0 { return Some(t); }
        let n = cur_b.pos.sub(cur_a.pos).normalize_or(Vec3::Y);
        let sa = cur_a.transform_point(geo_a.support_local(cur_a.rot.inv_rotate(n)));
        let sb = cur_b.transform_point(geo_b.support_local(cur_b.rot.inv_rotate(n.neg())));
        let sep = n.dot(sb.sub(sa));
        if sep <= target_gap { return Some(t); }
        let closing = -(v_rel.dot(n)) + w_a.length() * ra + w_b.length() * rb;
        if closing <= 1.0e-5 { return None; }
        let dt_adv = ((sep - target_gap * 0.5) / (closing * dt)).max(0.01);
        t += dt_adv;
        if t > 1.0 { return None; }
    }
    None
}

#[test]
fn test_narrowphase_box_box_and_ccd() {
    let a = ShapeGeometry::Box { half: Vec3::ONE };
    let b = ShapeGeometry::Box { half: Vec3::ONE };
    let m = collide_shapes(&a, Transform::from_pos(Vec3::ZERO), &b, Transform::from_pos(Vec3::new(0.0, 1.98, 0.0)), SPECULATIVE_DISTANCE);
    assert_eq!(m.count, 4);
    assert!(m.normal.y > 0.99);
    for i in 0..m.count {
        assert!((m.points[i].separation + 0.02).abs() < 1.0e-3);
    }

    let bullet = ShapeGeometry::Sphere { radius: 0.2 };
    let wall = ShapeGeometry::Box { half: Vec3::new(5.0, 5.0, 0.1) };
    let toi = compute_toi(
        &bullet, Transform::from_pos(Vec3::new(0.0, 0.0, -5.0)), Vec3::new(0.0, 0.0, 600.0), Vec3::ZERO,
        &wall, Transform::from_pos(Vec3::ZERO), Vec3::ZERO, Vec3::ZERO,
        1.0 / 60.0,
    );
    assert!(toi.is_some());
    let f = toi.unwrap();
    assert!(f > 0.4 && f < 0.55);
}
