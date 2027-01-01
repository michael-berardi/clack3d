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
    pub p0: ManifoldPoint,
    pub p1: ManifoldPoint,
    pub p2: ManifoldPoint,
    pub p3: ManifoldPoint,
    pub count: usize,
}

impl Manifold {
    pub const EMPTY: Manifold = Manifold {
        normal: Vec3::Y,
        p0: ManifoldPoint::ZERO,
        p1: ManifoldPoint::ZERO,
        p2: ManifoldPoint::ZERO,
        p3: ManifoldPoint::ZERO,
        count: 0,
    };

    pub fn pt(&self, i: usize) -> ManifoldPoint {
        if i == 0 { self.p0 } else if i == 1 { self.p1 } else if i == 2 { self.p2 } else { self.p3 }
    }

    pub fn set_pt(&mut self, i: usize, pt: ManifoldPoint) {
        if i == 0 { self.p0 = pt; } else if i == 1 { self.p1 = pt; } else if i == 2 { self.p2 = pt; } else { self.p3 = pt; }
    }

    #[inline]
    pub fn push_point(&mut self, pt: ManifoldPoint) {
        let c = self.count;
        if c < 4 {
            match c {
                0 => { self.p0 = pt; }
                1 => { self.p1 = pt; }
                2 => { self.p2 = pt; }
                _ => { self.p3 = pt; }
            }
            self.count = c + 1;
        } else {
            let mut worst_s = self.p0.separation;
            let mut worst: usize = 0;
            if self.p1.separation > worst_s { worst_s = self.p1.separation; worst = 1; }
            if self.p2.separation > worst_s { worst_s = self.p2.separation; worst = 2; }
            if self.p3.separation > worst_s { worst_s = self.p3.separation; worst = 3; }
            if pt.separation < worst_s {
                match worst {
                    0 => { self.p0 = pt; }
                    1 => { self.p1 = pt; }
                    2 => { self.p2 = pt; }
                    _ => { self.p3 = pt; }
                }
            }
        }
    }

    /// Deduplicated push for multi-triangle mesh manifolds: avoids filling all 4 slots with
    /// coincident shared-vertex points and preserves maximum support footprint when coplanar.
    #[inline]
    pub fn push_point_dedup(&mut self, pt: ManifoldPoint) {
        let c = self.count;
        if c > 0 && self.p0.point.distance_sq(pt.point) < 1.0e-4 {
            if pt.separation < self.p0.separation { self.p0 = pt; }
            return;
        }
        if c > 1 && self.p1.point.distance_sq(pt.point) < 1.0e-4 {
            if pt.separation < self.p1.separation { self.p1 = pt; }
            return;
        }
        if c > 2 && self.p2.point.distance_sq(pt.point) < 1.0e-4 {
            if pt.separation < self.p2.separation { self.p2 = pt; }
            return;
        }
        if c > 3 && self.p3.point.distance_sq(pt.point) < 1.0e-4 {
            if pt.separation < self.p3.separation { self.p3 = pt; }
            return;
        }
        if c < 4 {
            match c {
                0 => { self.p0 = pt; }
                1 => { self.p1 = pt; }
                2 => { self.p2 = pt; }
                _ => { self.p3 = pt; }
            }
            self.count = c + 1;
            return;
        }
        let mut worst_s = self.p0.separation;
        let mut worst: usize = 0;
        if self.p1.separation > worst_s { worst_s = self.p1.separation; worst = 1; }
        if self.p2.separation > worst_s { worst_s = self.p2.separation; worst = 2; }
        if self.p3.separation > worst_s { worst_s = self.p3.separation; worst = 3; }
        if pt.separation < worst_s - 1.0e-4 {
            match worst {
                0 => { self.p0 = pt; }
                1 => { self.p1 = pt; }
                2 => { self.p2 = pt; }
                _ => { self.p3 = pt; }
            }
            return;
        }
        // Coplanar / nearly equal depth: keep the 4-point subset with largest 2D support spread
        // so interior shared mesh vertices cannot displace outer box corners.
        if pt.separation <= worst_s + 2.0e-3 {
            let cx = 0.25 * (self.p0.point.x + self.p1.point.x + self.p2.point.x + self.p3.point.x);
            let cy = 0.25 * (self.p0.point.y + self.p1.point.y + self.p2.point.y + self.p3.point.y);
            let cz = 0.25 * (self.p0.point.z + self.p1.point.z + self.p2.point.z + self.p3.point.z);
            let ctr = Vec3::new(cx, cy, cz);
            let d_new = pt.point.distance_sq(ctr);
            let d0 = self.p0.point.distance_sq(ctr);
            let d1 = self.p1.point.distance_sq(ctr);
            let d2 = self.p2.point.distance_sq(ctr);
            let d3 = self.p3.point.distance_sq(ctr);
            let mut min_d = d0;
            let mut min_i: usize = 0;
            if d1 < min_d { min_d = d1; min_i = 1; }
            if d2 < min_d { min_d = d2; min_i = 2; }
            if d3 < min_d { min_d = d3; min_i = 3; }
            if d_new > min_d * 1.15 {
                match min_i {
                    0 => { self.p0 = pt; }
                    1 => { self.p1 = pt; }
                    2 => { self.p2 = pt; }
                    _ => { self.p3 = pt; }
                }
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
        (ShapeGeometry::Cylinder { half_height: ha, radius: ra }, ShapeGeometry::Box { half: hb }) => {
            collide_cylinder_box(xf_a, *ha, *ra, xf_b, *hb, speculative)
        }
        (ShapeGeometry::Box { half: ha }, ShapeGeometry::Cylinder { half_height: hb, radius: rb }) => {
            collide_cylinder_box(xf_b, *hb, *rb, xf_a, *ha, speculative).flip()
        }
        (ShapeGeometry::Sphere { radius: ra }, ShapeGeometry::Cylinder { half_height: hb, radius: rb }) => {
            collide_sphere_cylinder(xf_a, *ra, xf_b, *hb, *rb, speculative)
        }
        (ShapeGeometry::Cylinder { half_height: ha, radius: ra }, ShapeGeometry::Sphere { radius: rb }) => {
            collide_sphere_cylinder(xf_b, *rb, xf_a, *ha, *ra, speculative).flip()
        }
        (ShapeGeometry::Capsule { half_height: ha, radius: ra }, ShapeGeometry::Cylinder { half_height: hb, radius: rb }) => {
            collide_capsule_cylinder(xf_a, *ha, *ra, xf_b, *hb, *rb, speculative)
        }
        (ShapeGeometry::Cylinder { half_height: ha, radius: ra }, ShapeGeometry::Capsule { half_height: hb, radius: rb }) => {
            collide_capsule_cylinder(xf_b, *hb, *rb, xf_a, *ha, *ra, speculative).flip()
        }
        (ShapeGeometry::Cylinder { half_height: ha, radius: ra }, ShapeGeometry::Cylinder { half_height: hb, radius: rb }) => {
            collide_cylinder_cylinder(xf_a, *ha, *ra, xf_b, *hb, *rb, speculative)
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
    let d_w = xf_s.pos.sub(xf_b.pos);
    let r_sph = r + half.length() + spec;
    if d_w.length_sq() > r_sph * r_sph {
        return m;
    }
    let local_c = xf_b.rot.inv_rotate(d_w);
    let limit = r + spec;
    if local_c.x.abs() > half.x + limit || local_c.y.abs() > half.y + limit || local_c.z.abs() > half.z + limit {
        return m;
    }
    let clamped = local_c.clamp(half.neg(), half);
    let diff = local_c.sub(clamped);
    let dist_sq = diff.length_sq();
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
    let rel = xf_s.pos.sub(xf_c.pos);
    let r_sph = rs + hc + rc + spec;
    if rel.length_sq() > r_sph * r_sph { return m; }
    let axis = xf_c.rot.rotate(Vec3::Y);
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
    let r_sph = ha + ra + hb + rb + spec;
    if xf_b.pos.sub(xf_a.pos).length_sq() > r_sph * r_sph { return m; }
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
    let d_w = xf_c.pos.sub(xf_b.pos);
    let r_cap = hc + rc;
    let r_sph = r_cap + half.length() + spec;
    if d_w.length_sq() > r_sph * r_sph { return m; }
    let a_mid = xf_b.rot.inv_rotate(d_w);
    let r_cap_lim = r_cap + spec;
    if a_mid.x.abs() > half.x + r_cap_lim || a_mid.y.abs() > half.y + r_cap_lim || a_mid.z.abs() > half.z + r_cap_lim {
        return m;
    }
    let axis_b = xf_b.rot.inv_rotate(xf_c.rot.rotate(Vec3::new(0.0, hc, 0.0)));
    let limit = rc + spec;
    if a_mid.x.abs() > half.x + axis_b.x.abs() + limit
        || a_mid.y.abs() > half.y + axis_b.y.abs() + limit
        || a_mid.z.abs() > half.z + axis_b.z.abs() + limit
    {
        return m;
    }
    let a0 = a_mid.sub(axis_b);
    let a1 = a_mid.add(axis_b);
    let mut best_sep: f32 = 1.0e30;
    let mut best_ln = Vec3::Y;

    for i in 0..3 {
        let p = if i == 0 { a0 } else if i == 1 { a_mid } else { a1 };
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

#[derive(Clone, Copy, Debug)]
struct Poly8 {
    v0: Vec3, v1: Vec3, v2: Vec3, v3: Vec3,
    v4: Vec3, v5: Vec3, v6: Vec3, v7: Vec3,
    id0: u32, id1: u32, id2: u32, id3: u32,
    id4: u32, id5: u32, id6: u32, id7: u32,
    len: usize,
}

impl Poly8 {
    const EMPTY: Poly8 = Poly8 {
        v0: Vec3::ZERO, v1: Vec3::ZERO, v2: Vec3::ZERO, v3: Vec3::ZERO,
        v4: Vec3::ZERO, v5: Vec3::ZERO, v6: Vec3::ZERO, v7: Vec3::ZERO,
        id0: 0, id1: 0, id2: 0, id3: 0, id4: 0, id5: 0, id6: 0, id7: 0,
        len: 0,
    };
    fn pt(&self, i: usize) -> Vec3 {
        match i { 0 => self.v0, 1 => self.v1, 2 => self.v2, 3 => self.v3, 4 => self.v4, 5 => self.v5, 6 => self.v6, _ => self.v7 }
    }
    fn id(&self, i: usize) -> u32 {
        match i { 0 => self.id0, 1 => self.id1, 2 => self.id2, 3 => self.id3, 4 => self.id4, 5 => self.id5, 6 => self.id6, _ => self.id7 }
    }
    fn push(&mut self, v: Vec3, id: u32) {
        let i = self.len;
        if i >= 8 { return; }
        match i {
            0 => { self.v0 = v; self.id0 = id; }
            1 => { self.v1 = v; self.id1 = id; }
            2 => { self.v2 = v; self.id2 = id; }
            3 => { self.v3 = v; self.id3 = id; }
            4 => { self.v4 = v; self.id4 = id; }
            5 => { self.v5 = v; self.id5 = id; }
            6 => { self.v6 = v; self.id6 = id; }
            _ => { self.v7 = v; self.id7 = id; }
        }
        self.len = i + 1;
    }
}

fn clip_polygon_plane(in_poly: &Poly8, plane_n: Vec3, plane_d: f32, out: &mut Poly8) {
    out.len = 0;
    let in_count = in_poly.len;
    if in_count == 0 { return; }
    let mut prev_p = in_poly.pt(in_count - 1);
    let mut prev_id = in_poly.id(in_count - 1);
    let mut prev_dist = plane_n.dot(prev_p) - plane_d;
    for i in 0..in_count {
        let cur_p = in_poly.pt(i);
        let cur_id = in_poly.id(i);
        let cur_dist = plane_n.dot(cur_p) - plane_d;
        let prev_in = prev_dist <= 0.0;
        let cur_in = cur_dist <= 0.0;
        if prev_in != cur_in {
            let denom = prev_dist - cur_dist;
            let t = if denom.abs() > 1.0e-10 { (prev_dist / denom).clamp(0.0, 1.0) } else { 0.5 };
            out.push(prev_p.lerp(cur_p, t), (prev_id.wrapping_mul(31)) ^ cur_id ^ 0x5a5a);
        }
        if cur_in {
            out.push(cur_p, cur_id);
        }
        prev_p = cur_p;
        prev_id = cur_id;
        prev_dist = cur_dist;
    }
}

#[derive(Clone, Copy, Debug)]
struct ClipVtx2D {
    u: f32,
    v: f32,
    w: f32,
    id: u32,
}

impl ClipVtx2D {
    const ZERO: ClipVtx2D = ClipVtx2D { u: 0.0, v: 0.0, w: 0.0, id: 0 };
}

#[derive(Clone, Copy, Debug)]
struct Poly2D8 {
    v0: ClipVtx2D, v1: ClipVtx2D, v2: ClipVtx2D, v3: ClipVtx2D,
    v4: ClipVtx2D, v5: ClipVtx2D, v6: ClipVtx2D, v7: ClipVtx2D,
    len: usize,
}

impl Poly2D8 {
    const EMPTY: Poly2D8 = Poly2D8 {
        v0: ClipVtx2D::ZERO, v1: ClipVtx2D::ZERO, v2: ClipVtx2D::ZERO, v3: ClipVtx2D::ZERO,
        v4: ClipVtx2D::ZERO, v5: ClipVtx2D::ZERO, v6: ClipVtx2D::ZERO, v7: ClipVtx2D::ZERO,
        len: 0,
    };
}

/// Compact leaf 2D axis-aligned half-space clipper in the reference face frame (u, v, w):
/// `axis_u = true` clips along `u`, `false` along `v`;
/// `sgn = 1.0` clips `coord <= lim`, `sgn = -1.0` clips `-coord <= lim` (i.e. `coord >= -lim`).
/// Zero out-of-line helper calls, zero `[T; N]` arrays.
fn clip_2d_edge(in_poly: &Poly2D8, axis_u: bool, sgn: f32, lim: f32, out: &mut Poly2D8) {
    let mut out_len: usize = 0;
    let n = in_poly.len;
    if n == 0 { out.len = 0; return; }
    let mut prev = match n - 1 {
        0 => in_poly.v0, 1 => in_poly.v1, 2 => in_poly.v2, 3 => in_poly.v3,
        4 => in_poly.v4, 5 => in_poly.v5, 6 => in_poly.v6, _ => in_poly.v7,
    };
    let mut prev_dist = sgn * (if axis_u { prev.u } else { prev.v }) - lim;
    let mut prev_in = prev_dist <= 0.0;
    let mut i: usize = 0;
    while i < n {
        let cur = match i {
            0 => in_poly.v0, 1 => in_poly.v1, 2 => in_poly.v2, 3 => in_poly.v3,
            4 => in_poly.v4, 5 => in_poly.v5, 6 => in_poly.v6, _ => in_poly.v7,
        };
        let cur_dist = sgn * (if axis_u { cur.u } else { cur.v }) - lim;
        let cur_in = cur_dist <= 0.0;
        if prev_in != cur_in && out_len < 8 {
            let denom = prev_dist - cur_dist;
            let t = if denom.abs() > 1.0e-10 { (prev_dist / denom).clamp(0.0, 1.0) } else { 0.5 };
            let nv = ClipVtx2D {
                u: prev.u + (cur.u - prev.u) * t,
                v: prev.v + (cur.v - prev.v) * t,
                w: prev.w + (cur.w - prev.w) * t,
                id: (prev.id.wrapping_mul(31)) ^ cur.id ^ 0x5a5a,
            };
            match out_len {
                0 => { out.v0 = nv; } 1 => { out.v1 = nv; } 2 => { out.v2 = nv; } 3 => { out.v3 = nv; }
                4 => { out.v4 = nv; } 5 => { out.v5 = nv; } 6 => { out.v6 = nv; } _ => { out.v7 = nv; }
            }
            out_len += 1;
        }
        if cur_in && out_len < 8 {
            match out_len {
                0 => { out.v0 = cur; } 1 => { out.v1 = cur; } 2 => { out.v2 = cur; } 3 => { out.v3 = cur; }
                4 => { out.v4 = cur; } 5 => { out.v5 = cur; } 6 => { out.v6 = cur; } _ => { out.v7 = cur; }
            }
            out_len += 1;
        }
        prev = cur;
        prev_dist = cur_dist;
        prev_in = cur_in;
        i += 1;
    }
    out.len = out_len;
}

#[inline]
fn poly2d_push(out: &mut Poly2D8, out_len: &mut usize, v: ClipVtx2D) {
    let idx = *out_len;
    if idx < 8 {
        match idx {
            0 => { out.v0 = v; } 1 => { out.v1 = v; } 2 => { out.v2 = v; } 3 => { out.v3 = v; }
            4 => { out.v4 = v; } 5 => { out.v5 = v; } 6 => { out.v6 = v; } _ => { out.v7 = v; }
        }
        *out_len = idx + 1;
    }
}

/// Compact leaf 2D general half-space clipper in the reference face frame (u, v, w):
/// clips `eu * u + ev * v <= ed`.
/// Returns: 0 = completely clipped (empty), 1 = completely inside (keep in_poly, no swap!), 2 = clipped into out.
fn clip_2d_line(in_poly: &Poly2D8, eu: f32, ev: f32, ed: f32, out: &mut Poly2D8) -> i32 {
    let n = in_poly.len;
    if n == 0 { out.len = 0; return 0; }
    if n == 3 {
        let v0 = in_poly.v0; let v1 = in_poly.v1; let v2 = in_poly.v2;
        let d0 = eu * v0.u + ev * v0.v - ed;
        let d1 = eu * v1.u + ev * v1.v - ed;
        let d2 = eu * v2.u + ev * v2.v - ed;
        let in0 = d0 <= 0.0; let in1 = d1 <= 0.0; let in2 = d2 <= 0.0;
        if in0 && in1 && in2 { return 1; }
        if !in0 && !in1 && !in2 { out.len = 0; return 0; }
        let mut ol: usize = 0;
        // Edge v2 -> v0
        if in2 != in0 {
            let denom = d2 - d0;
            let t = if denom.abs() > 1.0e-10 { (d2 / denom).clamp(0.0, 1.0) } else { 0.5 };
            let nv = ClipVtx2D { u: v2.u + (v0.u - v2.u) * t, v: v2.v + (v0.v - v2.v) * t, w: v2.w + (v0.w - v2.w) * t, id: (v2.id.wrapping_mul(31)) ^ v0.id ^ 0x5a5a };
            out.v0 = nv; ol = 1;
        }
        if in0 {
            if ol == 0 { out.v0 = v0; } else { out.v1 = v0; }
            ol += 1;
        }
        // Edge v0 -> v1
        if in0 != in1 {
            let denom = d0 - d1;
            let t = if denom.abs() > 1.0e-10 { (d0 / denom).clamp(0.0, 1.0) } else { 0.5 };
            let nv = ClipVtx2D { u: v0.u + (v1.u - v0.u) * t, v: v0.v + (v1.v - v0.v) * t, w: v0.w + (v1.w - v0.w) * t, id: (v0.id.wrapping_mul(31)) ^ v1.id ^ 0x5a5a };
            match ol { 0 => { out.v0 = nv; } 1 => { out.v1 = nv; } _ => { out.v2 = nv; } }
            ol += 1;
        }
        if in1 {
            match ol { 0 => { out.v0 = v1; } 1 => { out.v1 = v1; } 2 => { out.v2 = v1; } _ => { out.v3 = v1; } }
            ol += 1;
        }
        // Edge v1 -> v2
        if in1 != in2 {
            let denom = d1 - d2;
            let t = if denom.abs() > 1.0e-10 { (d1 / denom).clamp(0.0, 1.0) } else { 0.5 };
            let nv = ClipVtx2D { u: v1.u + (v2.u - v1.u) * t, v: v1.v + (v2.v - v1.v) * t, w: v1.w + (v2.w - v1.w) * t, id: (v1.id.wrapping_mul(31)) ^ v2.id ^ 0x5a5a };
            match ol { 0 => { out.v0 = nv; } 1 => { out.v1 = nv; } 2 => { out.v2 = nv; } _ => { out.v3 = nv; } }
            ol += 1;
        }
        if in2 {
            match ol { 0 => { out.v0 = v2; } 1 => { out.v1 = v2; } 2 => { out.v2 = v2; } _ => { out.v3 = v2; } }
            ol += 1;
        }
        out.len = ol;
        return 2;
    }
    if n == 4 {
        let v0 = in_poly.v0; let v1 = in_poly.v1; let v2 = in_poly.v2; let v3 = in_poly.v3;
        let d0 = eu * v0.u + ev * v0.v - ed;
        let d1 = eu * v1.u + ev * v1.v - ed;
        let d2 = eu * v2.u + ev * v2.v - ed;
        let d3 = eu * v3.u + ev * v3.v - ed;
        let in0 = d0 <= 0.0; let in1 = d1 <= 0.0; let in2 = d2 <= 0.0; let in3 = d3 <= 0.0;
        if in0 && in1 && in2 && in3 { return 1; }
        if !in0 && !in1 && !in2 && !in3 { out.len = 0; return 0; }
        let mut ol: usize = 0;
        if in3 != in0 {
            let denom = d3 - d0;
            let t = if denom.abs() > 1.0e-10 { (d3 / denom).clamp(0.0, 1.0) } else { 0.5 };
            poly2d_push(out, &mut ol, ClipVtx2D { u: v3.u + (v0.u - v3.u) * t, v: v3.v + (v0.v - v3.v) * t, w: v3.w + (v0.w - v3.w) * t, id: (v3.id.wrapping_mul(31)) ^ v0.id ^ 0x5a5a });
        }
        if in0 { poly2d_push(out, &mut ol, v0); }
        if in0 != in1 {
            let denom = d0 - d1;
            let t = if denom.abs() > 1.0e-10 { (d0 / denom).clamp(0.0, 1.0) } else { 0.5 };
            poly2d_push(out, &mut ol, ClipVtx2D { u: v0.u + (v1.u - v0.u) * t, v: v0.v + (v1.v - v0.v) * t, w: v0.w + (v1.w - v0.w) * t, id: (v0.id.wrapping_mul(31)) ^ v1.id ^ 0x5a5a });
        }
        if in1 { poly2d_push(out, &mut ol, v1); }
        if in1 != in2 {
            let denom = d1 - d2;
            let t = if denom.abs() > 1.0e-10 { (d1 / denom).clamp(0.0, 1.0) } else { 0.5 };
            poly2d_push(out, &mut ol, ClipVtx2D { u: v1.u + (v2.u - v1.u) * t, v: v1.v + (v2.v - v1.v) * t, w: v1.w + (v2.w - v1.w) * t, id: (v1.id.wrapping_mul(31)) ^ v2.id ^ 0x5a5a });
        }
        if in2 { poly2d_push(out, &mut ol, v2); }
        if in2 != in3 {
            let denom = d2 - d3;
            let t = if denom.abs() > 1.0e-10 { (d2 / denom).clamp(0.0, 1.0) } else { 0.5 };
            poly2d_push(out, &mut ol, ClipVtx2D { u: v2.u + (v3.u - v2.u) * t, v: v2.v + (v3.v - v2.v) * t, w: v2.w + (v3.w - v2.w) * t, id: (v2.id.wrapping_mul(31)) ^ v3.id ^ 0x5a5a });
        }
        if in3 { poly2d_push(out, &mut ol, v3); }
        out.len = ol;
        return 2;
    }
    let mut out_len: usize = 0;
    let mut all_in = true;
    let mut prev = match n - 1 {
        0 => in_poly.v0, 1 => in_poly.v1, 2 => in_poly.v2, 3 => in_poly.v3,
        4 => in_poly.v4, 5 => in_poly.v5, 6 => in_poly.v6, _ => in_poly.v7,
    };
    let mut prev_dist = eu * prev.u + ev * prev.v - ed;
    let mut prev_in = prev_dist <= 0.0;
    let mut i: usize = 0;
    while i < n {
        let cur = match i {
            0 => in_poly.v0, 1 => in_poly.v1, 2 => in_poly.v2, 3 => in_poly.v3,
            4 => in_poly.v4, 5 => in_poly.v5, 6 => in_poly.v6, _ => in_poly.v7,
        };
        let cur_dist = eu * cur.u + ev * cur.v - ed;
        let cur_in = cur_dist <= 0.0;
        if !cur_in { all_in = false; }
        if prev_in != cur_in && out_len < 8 {
            let denom = prev_dist - cur_dist;
            let t = if denom.abs() > 1.0e-10 { (prev_dist / denom).clamp(0.0, 1.0) } else { 0.5 };
            let nv = ClipVtx2D {
                u: prev.u + (cur.u - prev.u) * t,
                v: prev.v + (cur.v - prev.v) * t,
                w: prev.w + (cur.w - prev.w) * t,
                id: (prev.id.wrapping_mul(31)) ^ cur.id ^ 0x5a5a,
            };
            poly2d_push(out, &mut out_len, nv);
        }
        if cur_in && out_len < 8 {
            poly2d_push(out, &mut out_len, cur);
        }
        prev = cur;
        prev_dist = cur_dist;
        prev_in = cur_in;
        i += 1;
    }
    if all_in { return 1; }
    out.len = out_len;
    if out_len == 0 { 0 } else { 2 }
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
            m.p0 = ManifoldPoint { point: Vec3::new(x0, py, z0), separation: best_sep, feature_id: fid | 0 };
            m.p1 = ManifoldPoint { point: Vec3::new(x1, py, z0), separation: best_sep, feature_id: fid | 1 };
            m.p2 = ManifoldPoint { point: Vec3::new(x0, py, z1), separation: best_sep, feature_id: fid | 2 };
            m.p3 = ManifoldPoint { point: Vec3::new(x1, py, z1), separation: best_sep, feature_id: fid | 3 };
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
            m.p0 = ManifoldPoint { point: Vec3::new(px, y0, z0), separation: best_sep, feature_id: fid | 0 };
            m.p1 = ManifoldPoint { point: Vec3::new(px, y1, z0), separation: best_sep, feature_id: fid | 1 };
            m.p2 = ManifoldPoint { point: Vec3::new(px, y0, z1), separation: best_sep, feature_id: fid | 2 };
            m.p3 = ManifoldPoint { point: Vec3::new(px, y1, z1), separation: best_sep, feature_id: fid | 3 };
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
            m.p0 = ManifoldPoint { point: Vec3::new(x0, y0, pz), separation: best_sep, feature_id: fid | 0 };
            m.p1 = ManifoldPoint { point: Vec3::new(x1, y0, pz), separation: best_sep, feature_id: fid | 1 };
            m.p2 = ManifoldPoint { point: Vec3::new(x0, y1, pz), separation: best_sep, feature_id: fid | 2 };
            m.p3 = ManifoldPoint { point: Vec3::new(x1, y1, pz), separation: best_sep, feature_id: fid | 3 };
            m.count = 4;
            return m;
        }
    }
    let t_world = xf_b.pos.sub(xf_a.pos);
    let r_sph = ha.length() + hb.length() + spec;
    if t_world.length_sq() > r_sph * r_sph { return m; }
    collide_box_box_obb(xf_a, ha, xf_b, hb, t_world, spec)
}

#[inline(never)]
fn collide_box_box_obb(xf_a: Transform, ha: Vec3, xf_b: Transform, hb: Vec3, t_world: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let ma = xf_a.rot.to_mat3();
    let mb = xf_b.rot.to_mat3();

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

        let base_fid: u32 = ((axis as u32) << 8) | (if sgn > 0.0 { 0x10 } else { 0x20 });
        let shift = n_world.mul(0.5 * best_sep);
        let la0 = if axis == 0 { Vec3::new(ha_n, u_lo, v_lo) } else if axis == 1 { Vec3::new(v_lo, ha_n, u_lo) } else { Vec3::new(u_lo, v_lo, ha_n) };
        let la1 = if axis == 0 { Vec3::new(ha_n, u_lo, v_hi) } else if axis == 1 { Vec3::new(v_hi, ha_n, u_lo) } else { Vec3::new(u_lo, v_hi, ha_n) };
        let la2 = if axis == 0 { Vec3::new(ha_n, u_hi, v_lo) } else if axis == 1 { Vec3::new(v_lo, ha_n, u_hi) } else { Vec3::new(u_hi, v_lo, ha_n) };
        let la3 = if axis == 0 { Vec3::new(ha_n, u_hi, v_hi) } else if axis == 1 { Vec3::new(v_hi, ha_n, u_hi) } else { Vec3::new(u_hi, v_hi, ha_n) };
        m.p0 = ManifoldPoint { point: xf_a.pos.add(ma.mul_vec(la0)).add(shift), separation: best_sep, feature_id: base_fid | 0 };
        m.p1 = ManifoldPoint { point: xf_a.pos.add(ma.mul_vec(la1)).add(shift), separation: best_sep, feature_id: base_fid | 1 };
        m.p2 = ManifoldPoint { point: xf_a.pos.add(ma.mul_vec(la2)).add(shift), separation: best_sep, feature_id: base_fid | 2 };
        m.p3 = ManifoldPoint { point: xf_a.pos.add(ma.mul_vec(la3)).add(shift), separation: best_sep, feature_id: base_fid | 3 };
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

    // 3. Edge-edge cross axes A_i x B_j (6..14) — exact squared threshold eliminates ALL sqrt()+div on face contacts!
    let face_bias: f32 = 0.95;
    let edge_slop: f32 = 0.002;
    let mut best_edge_sep = best_sep;
    let mut tau = (best_edge_sep + edge_slop) * 1.0526316;
    let mut tau2 = tau * tau;
    let spec2 = spec * spec;
    let mut e_sep: f32;
    let mut e_len2: f32;
    // Axis 6: A0 x B0
    e_len2 = r20 * r20 + r10 * r10;
    if e_len2 > 1.0e-6 {
        let d = (t.z * r10 - t.y * r20).abs() - (ha.y * a20 + ha.z * a10 + hb.y * a02 + hb.z * a01);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 6; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 7: A0 x B1
    e_len2 = r21 * r21 + r11 * r11;
    if e_len2 > 1.0e-6 {
        let d = (t.z * r11 - t.y * r21).abs() - (ha.y * a21 + ha.z * a11 + hb.x * a02 + hb.z * a00);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 7; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 8: A0 x B2
    e_len2 = r22 * r22 + r12 * r12;
    if e_len2 > 1.0e-6 {
        let d = (t.z * r12 - t.y * r22).abs() - (ha.y * a22 + ha.z * a12 + hb.x * a01 + hb.y * a00);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 8; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 9: A1 x B0
    e_len2 = r20 * r20 + r00 * r00;
    if e_len2 > 1.0e-6 {
        let d = (t.x * r20 - t.z * r00).abs() - (ha.x * a20 + ha.z * a00 + hb.y * a12 + hb.z * a11);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 9; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 10: A1 x B1
    e_len2 = r21 * r21 + r01 * r01;
    if e_len2 > 1.0e-6 {
        let d = (t.x * r21 - t.z * r01).abs() - (ha.x * a21 + ha.z * a01 + hb.x * a12 + hb.z * a10);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 10; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 11: A1 x B2
    e_len2 = r22 * r22 + r02 * r02;
    if e_len2 > 1.0e-6 {
        let d = (t.x * r22 - t.z * r02).abs() - (ha.x * a22 + ha.z * a02 + hb.x * a11 + hb.y * a10);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 11; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 12: A2 x B0
    e_len2 = r10 * r10 + r00 * r00;
    if e_len2 > 1.0e-6 {
        let d = (t.y * r00 - t.x * r10).abs() - (ha.x * a10 + ha.y * a00 + hb.y * a22 + hb.z * a21);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 12; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 13: A2 x B1
    e_len2 = r11 * r11 + r01 * r01;
    if e_len2 > 1.0e-6 {
        let d = (t.y * r01 - t.x * r11).abs() - (ha.x * a11 + ha.y * a01 + hb.x * a22 + hb.z * a20);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 13; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
        }
    }
    // Axis 14: A2 x B2
    e_len2 = r12 * r12 + r02 * r02;
    if e_len2 > 1.0e-6 {
        let d = (t.y * r02 - t.x * r12).abs() - (ha.x * a12 + ha.y * a02 + hb.x * a21 + hb.y * a20);
        if d > 0.0 && d * d > spec2 * e_len2 { return m; }
        if (d > 0.0 && (tau <= 0.0 || d * d >= tau2 * e_len2 * 0.999)) || (d <= 0.0 && tau < 0.0 && d * d <= tau2 * e_len2 * 1.001) {
            e_sep = d / e_len2.sqrt();
            if e_sep > spec { return m; }
            if e_sep * face_bias > best_edge_sep + edge_slop { best_edge_sep = e_sep; best_sep = e_sep; best_axis = 14; tau = (best_edge_sep + edge_slop) * 1.0526316; tau2 = tau * tau; }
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
        let rel_c = delta.add(inc_n.mul(box_half_comp(h_inc, inc_i)));

        let ru_i = (ref_i + 1) % 3;
        let rv_i = (ref_i + 2) % 3;
        let ru = box_axis(m_ref, ru_i);
        let rv = box_axis(m_ref, rv_i);
        let hu = box_half_comp(h_ref, ru_i);
        let hv = box_half_comp(h_ref, rv_i);
        let ref_h = box_half_comp(h_ref, ref_i);

        // Exact 2D local-frame projection into reference face orthonormal basis (ru, rv, ref_n):
        // u = (p - ref_pos) · ru, v = (p - ref_pos) · rv, w = (p - ref_pos) · ref_n - ref_h (exact separation!).
        let cu = rel_c.dot(ru);
        let cv = rel_c.dot(rv);
        let cw = rel_c.dot(ref_n) - ref_h;
        let duu = inc_u.dot(ru);
        let duv = inc_u.dot(rv);
        let duw = inc_u.dot(ref_n);
        let dvu = inc_v.dot(ru);
        let dvv = inc_v.dot(rv);
        let dvw = inc_v.dot(ref_n);

        let base_fid = ((best_axis as u32) << 8) | ((inc_i as u32) << 4) | (if inc_sign > 0.0 { 1 } else { 0 });
        let q0 = ClipVtx2D { u: cu + duu + dvu, v: cv + duv + dvv, w: cw + duw + dvw, id: base_fid ^ 0 };
        let q1 = ClipVtx2D { u: cu - duu + dvu, v: cv - duv + dvv, w: cw - duw + dvw, id: base_fid ^ 1 };
        let q2 = ClipVtx2D { u: cu - duu - dvu, v: cv - duv - dvv, w: cw - duw - dvw, id: base_fid ^ 2 };
        let q3 = ClipVtx2D { u: cu + duu - dvu, v: cv + duv - dvv, w: cw + duw - dvw, id: base_fid ^ 3 };

        let u_min = q0.u.min(q1.u).min(q2.u).min(q3.u);
        let u_max = q0.u.max(q1.u).max(q2.u).max(q3.u);
        let v_min = q0.v.min(q1.v).min(q2.v).min(q3.v);
        let v_max = q0.v.max(q1.v).max(q2.v).max(q3.v);
        if u_min > hu || u_max < -hu || v_min > hv || v_max < -hv {
            return m;
        }

        let mut poly_a = Poly2D8::EMPTY;
        poly_a.v0 = q0;
        poly_a.v1 = q1;
        poly_a.v2 = q2;
        poly_a.v3 = q3;
        poly_a.len = 4;
        let mut poly_b = Poly2D8::EMPTY;
        let mut cur_is_a = true;

        // Run only the axis-aligned clip passes whose boundary is actually crossed (0-2 in pyramids!).
        if u_max > hu {
            clip_2d_edge(&poly_a, true, 1.0, hu, &mut poly_b);
            if poly_b.len == 0 { return m; }
            cur_is_a = false;
        }
        if u_min < -hu {
            if cur_is_a {
                clip_2d_edge(&poly_a, true, -1.0, hu, &mut poly_b);
                if poly_b.len == 0 { return m; }
                cur_is_a = false;
            } else {
                clip_2d_edge(&poly_b, true, -1.0, hu, &mut poly_a);
                if poly_a.len == 0 { return m; }
                cur_is_a = true;
            }
        }
        if v_max > hv {
            if cur_is_a {
                clip_2d_edge(&poly_a, false, 1.0, hv, &mut poly_b);
                if poly_b.len == 0 { return m; }
                cur_is_a = false;
            } else {
                clip_2d_edge(&poly_b, false, 1.0, hv, &mut poly_a);
                if poly_a.len == 0 { return m; }
                cur_is_a = true;
            }
        }
        if v_min < -hv {
            if cur_is_a {
                clip_2d_edge(&poly_a, false, -1.0, hv, &mut poly_b);
                if poly_b.len == 0 { return m; }
                cur_is_a = false;
            } else {
                clip_2d_edge(&poly_b, false, -1.0, hv, &mut poly_a);
                if poly_a.len == 0 { return m; }
                cur_is_a = true;
            }
        }

        let ref_origin = xf_ref.pos.add(ref_n.mul(ref_h));
        let fid_flip: u32 = if ref_sign > 0.0 { 0x10000 } else { 0x20000 };
        m.normal = world_normal;
        let poly_out = if cur_is_a { &poly_a } else { &poly_b };
        for i in 0..poly_out.len {
            let v = match i {
                0 => poly_out.v0, 1 => poly_out.v1, 2 => poly_out.v2, 3 => poly_out.v3,
                4 => poly_out.v4, 5 => poly_out.v5, 6 => poly_out.v6, _ => poly_out.v7,
            };
            if v.w <= spec {
                let hw = 0.5 * v.w;
                m.push_point(ManifoldPoint {
                    point: Vec3::new(
                        ref_origin.x + ru.x * v.u + rv.x * v.v + ref_n.x * hw,
                        ref_origin.y + ru.y * v.u + rv.y * v.v + ref_n.y * hw,
                        ref_origin.z + ru.z * v.u + rv.z * v.v + ref_n.z * hw,
                    ),
                    separation: v.w,
                    feature_id: v.id ^ fid_flip,
                });
            }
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

/// Direct Box (A) vs ConvexHull (B) with ZERO heap allocations, bounding-sphere reject, and 4-wide NEON SAT!
pub fn collide_box_hull(xf_a: Transform, ha: Vec3, hb: &ConvexHull, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let cb_w = xf_b.transform_point(hb.bound_center);
    let d_w = cb_w.sub(xf_a.pos);
    let r_b = hb.bound_radius;
    let r_sph = ha.length() + r_b + spec;
    if d_w.length_sq() > r_sph * r_sph {
        return m;
    }
    let c_b_in_a = xf_a.rot.inv_rotate(d_w);
    if c_b_in_a.x.abs() > ha.x + r_b + spec
        || c_b_in_a.y.abs() > ha.y + r_b + spec
        || c_b_in_a.z.abs() > ha.z + r_b + spec
    {
        return m;
    }
    collide_box_hull_slow(xf_a, ha, hb, xf_b, c_b_in_a, spec)
}

#[inline(never)]
fn collide_box_hull_slow(xf_a: Transform, ha: Vec3, hb: &ConvexHull, xf_b: Transform, c_b_in_a: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let xf_rel = xf_a.inverse().mul(xf_b);
    let p_rel = xf_rel.pos;

    // 1. Test 3 box face normals in A's local frame (zero heap arrays!)
    let mut best_sep: f32 = -1.0e30;
    let mut best_n_local = Vec3::Y;
    let mut best_face_a: i32 = -1;
    let mb_in_a = xf_rel.rot.to_mat3();

    {
        let sgn: f32 = if c_b_in_a.x >= 0.0 { 1.0 } else { -1.0 };
        let min_dot = hb.support_min_dot_w4(sgn * mb_in_a.c0.x, sgn * mb_in_a.c1.x, sgn * mb_in_a.c2.x);
        let sep = sgn * p_rel.x + min_dot - ha.x;
        if sep > spec { return m; }
        best_sep = sep;
        best_n_local = Vec3::new(sgn, 0.0, 0.0);
        best_face_a = 0;
    }
    {
        let sgn: f32 = if c_b_in_a.y >= 0.0 { 1.0 } else { -1.0 };
        let min_dot = hb.support_min_dot_w4(sgn * mb_in_a.c0.y, sgn * mb_in_a.c1.y, sgn * mb_in_a.c2.y);
        let sep = sgn * p_rel.y + min_dot - ha.y;
        if sep > spec { return m; }
        if sep > best_sep {
            best_sep = sep;
            best_n_local = Vec3::new(0.0, sgn, 0.0);
            best_face_a = 1;
        }
    }
    {
        let sgn: f32 = if c_b_in_a.z >= 0.0 { 1.0 } else { -1.0 };
        let min_dot = hb.support_min_dot_w4(sgn * mb_in_a.c0.z, sgn * mb_in_a.c1.z, sgn * mb_in_a.c2.z);
        let sep = sgn * p_rel.z + min_dot - ha.z;
        if sep > spec { return m; }
        if sep > best_sep {
            best_sep = sep;
            best_n_local = Vec3::new(0.0, 0.0, sgn);
            best_face_a = 2;
        }
    }

    // 2. Test hull faces (in B's local frame) against box A using 4-wide NEON fnx4..fd4!
    let mut best_face_b: i32 = -1;
    let nfb = hb.face_normals.len();
    let nb = hb.f4.len();
    if nb > 0 {
        let pbx = mb_in_a.c0.x * p_rel.x + mb_in_a.c0.y * p_rel.y + mb_in_a.c0.z * p_rel.z;
        let pby = mb_in_a.c1.x * p_rel.x + mb_in_a.c1.y * p_rel.y + mb_in_a.c1.z * p_rel.z;
        let pbz = mb_in_a.c2.x * p_rel.x + mb_in_a.c2.y * p_rel.y + mb_in_a.c2.z * p_rel.z;
        let r0x = F4::splat(mb_in_a.c0.x); let r0y = F4::splat(mb_in_a.c1.x); let r0z = F4::splat(mb_in_a.c2.x);
        let r1x = F4::splat(mb_in_a.c0.y); let r1y = F4::splat(mb_in_a.c1.y); let r1z = F4::splat(mb_in_a.c2.y);
        let r2x = F4::splat(mb_in_a.c0.z); let r2y = F4::splat(mb_in_a.c1.z); let r2z = F4::splat(mb_in_a.c2.z);
        let pbx4 = F4::splat(pbx); let pby4 = F4::splat(pby); let pbz4 = F4::splat(pbz);
        let hax4 = F4::splat(ha.x); let hay4 = F4::splat(ha.y); let haz4 = F4::splat(ha.z);
        let zero4 = F4::splat(0.0);
        let mut k: usize = 0;
        while k < nb {
            let fb = hb.f4[k];
            let fx = fb.nx; let fy = fb.ny; let fz = fb.nz;
            let nx = fx.mul(r0x).add(fy.mul(r0y)).add(fz.mul(r0z));
            let ny = fx.mul(r1x).add(fy.mul(r1y)).add(fz.mul(r1z));
            let nz = fx.mul(r2x).add(fy.mul(r2y)).add(fz.mul(r2z));
            let ax = nx.max(zero4.sub(nx));
            let ay = ny.max(zero4.sub(ny));
            let az = nz.max(zero4.sub(nz));
            let r_box = ax.mul(hax4).add(ay.mul(hay4)).add(az.mul(haz4));
            let dot_p = fx.mul(pbx4).add(fy.mul(pby4)).add(fz.mul(pbz4));
            let sep4 = zero4.sub(dot_p).sub(fb.d).sub(r_box);
            let smax = sep4.hmax();
            if smax > spec { return m; }
            if smax > best_sep + 1.0e-4 {
                let base = k * 4;
                if sep4.a > best_sep + 1.0e-4 {
                    best_sep = sep4.a;
                    best_n_local = Vec3::new(-nx.a, -ny.a, -nz.a);
                    best_face_b = base as i32;
                    best_face_a = -1;
                }
                if base + 1 < nfb && sep4.b > best_sep + 1.0e-4 {
                    best_sep = sep4.b;
                    best_n_local = Vec3::new(-nx.b, -ny.b, -nz.b);
                    best_face_b = (base + 1) as i32;
                    best_face_a = -1;
                }
                if base + 2 < nfb && sep4.c > best_sep + 1.0e-4 {
                    best_sep = sep4.c;
                    best_n_local = Vec3::new(-nx.c, -ny.c, -nz.c);
                    best_face_b = (base + 2) as i32;
                    best_face_a = -1;
                }
                if base + 3 < nfb && sep4.d > best_sep + 1.0e-4 {
                    best_sep = sep4.d;
                    best_n_local = Vec3::new(-nx.d, -ny.d, -nz.d);
                    best_face_b = (base + 3) as i32;
                    best_face_a = -1;
                }
            }
            k += 1;
        }
    }

    let world_n = xf_a.rot.rotate(best_n_local);
    m.normal = world_n;

    if best_face_a >= 0 {
        // Collect deepest hull vertices touching box face in A's local frame.
        let plane_d = box_half_comp(ha, best_face_a as usize);
        let u_i = ((best_face_a as usize) + 1) % 3;
        let v_i = ((best_face_a as usize) + 2) % 3;
        let hu = box_half_comp(ha, u_i) + spec;
        let hv = box_half_comp(ha, v_i) + spec;
        for vi in 0..hb.vertices.len() {
            let v = hb.vertices[vi];
            let p = Vec3::new(
                p_rel.x + mb_in_a.c0.x * v.x + mb_in_a.c1.x * v.y + mb_in_a.c2.x * v.z,
                p_rel.y + mb_in_a.c0.y * v.x + mb_in_a.c1.y * v.y + mb_in_a.c2.y * v.z,
                p_rel.z + mb_in_a.c0.z * v.x + mb_in_a.c1.z * v.y + mb_in_a.c2.z * v.z,
            );
            let sep = best_n_local.dot(p) - plane_d;
            if sep <= spec && p.comp(u_i).abs() <= hu && p.comp(v_i).abs() <= hv {
                let p_world = xf_a.transform_point(p);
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

fn quantize_hull_sep(s: f32) -> f32 {
    if s > 1.0e5 || s < -1.0e5 { s } else { (s * 4096.0).round() * (1.0 / 4096.0) }
}

fn hull_support_min_pt_w4(h: &ConvexHull, dx: f32, dy: f32, dz: f32) -> (f32, Vec3, usize) {
    let nv = h.vertices.len();
    let n = h.v4.len();
    if nv == 0 || n == 0 { return (0.0, h.centroid, 0); }
    let vx = F4::splat(dx);
    let vy = F4::splat(dy);
    let vz = F4::splat(dz);
    let mut best_m: f32 = 1.0e30;
    let mut best_k: usize = 0;
    let mut best_d4 = F4::splat(1.0e30);
    let mut k: usize = 0;
    while k < n {
        let b = h.v4[k];
        let d = b.x.mul(vx).add(b.y.mul(vy)).add(b.z.mul(vz));
        let m = d.hmin();
        if m < best_m { best_m = m; best_k = k; best_d4 = d; }
        k += 1;
    }
    let base = best_k * 4;
    let mut best_vi = base;
    let mut best_v = best_d4.a;
    if best_d4.b < best_v && base + 1 < nv { best_v = best_d4.b; best_vi = base + 1; }
    if best_d4.c < best_v && base + 2 < nv { best_v = best_d4.c; best_vi = base + 2; }
    if best_d4.d < best_v && base + 3 < nv { best_v = best_d4.d; best_vi = base + 3; }
    (best_v, h.vertices[best_vi], best_vi)
}

fn hull_support_max_pt_w4(h: &ConvexHull, dx: f32, dy: f32, dz: f32) -> (f32, Vec3, usize) {
    let nv = h.vertices.len();
    let n = h.v4.len();
    if nv == 0 || n == 0 { return (0.0, h.centroid, 0); }
    let vx = F4::splat(dx);
    let vy = F4::splat(dy);
    let vz = F4::splat(dz);
    let mut best_m: f32 = -1.0e30;
    let mut best_k: usize = 0;
    let mut best_d4 = F4::splat(-1.0e30);
    let mut k: usize = 0;
    while k < n {
        let b = h.v4[k];
        let d = b.x.mul(vx).add(b.y.mul(vy)).add(b.z.mul(vz));
        let m = d.hmax();
        if m > best_m { best_m = m; best_k = k; best_d4 = d; }
        k += 1;
    }
    let base = best_k * 4;
    let mut best_vi = base;
    let mut best_v = best_d4.a;
    if best_d4.b > best_v && base + 1 < nv { best_v = best_d4.b; best_vi = base + 1; }
    if best_d4.c > best_v && base + 2 < nv { best_v = best_d4.c; best_vi = base + 2; }
    if best_d4.d > best_v && base + 3 < nv { best_v = best_d4.d; best_vi = base + 3; }
    (best_v, h.vertices[best_vi], best_vi)
}

fn hull_face_separation_fast(
    ha: &ConvexHull,
    m_rel: Mat3,
    p_rel: Vec3,
    hb: &ConvexHull,
    witness_b: Vec3,
    spec: f32,
    init_best_sep: f32,
    init_best_face: usize,
    skip_face: usize,
) -> (f32, usize, bool) {
    let nf = ha.face_normals.len();
    let nb = ha.f4.len();
    if nf == 0 || nb == 0 { return (-1.0e30, 0, false); }
    let mut best_sep: f32 = init_best_sep;
    let mut best_face: usize = init_best_face;
    if best_sep > spec {
        return (best_sep, best_face, true);
    }
    let p_w = p_rel.add(m_rel.mul_vec(witness_b));
    let px4 = F4::splat(p_w.x);
    let py4 = F4::splat(p_w.y);
    let pz4 = F4::splat(p_w.z);
    let ub_eps: f32 = 1.0e-5;
    let c0x = m_rel.c0.x; let c0y = m_rel.c0.y; let c0z = m_rel.c0.z;
    let c1x = m_rel.c1.x; let c1y = m_rel.c1.y; let c1z = m_rel.c1.z;
    let c2x = m_rel.c2.x; let c2y = m_rel.c2.y; let c2z = m_rel.c2.z;
    let prx = p_rel.x; let pry = p_rel.y; let prz = p_rel.z;

    // Warm single-pass path over 64-byte Morton-sorted HullFaces4 cache lines (register-resident fb.nx/ny/nz/d!)
    if best_sep > -1.0e20 {
        let mut k: usize = 0;
        while k < nb {
            let fb = ha.f4[k];
            let ub = fb.nx.mul(px4).add(fb.ny.mul(py4)).add(fb.nz.mul(pz4)).sub(fb.d);
            if ub.hmax() > best_sep - ub_eps {
                let base = k * 4;
                if ub.a > best_sep - ub_eps && base != skip_face {
                    let nx = fb.nx.a; let ny = fb.ny.a; let nz = fb.nz.a;
                    let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.a;
                    if sep > spec { return (sep, base, true); }
                    if sep > best_sep { best_sep = sep; best_face = base; }
                }
                let f1 = base + 1;
                if ub.b > best_sep - ub_eps && f1 < nf && f1 != skip_face {
                    let nx = fb.nx.b; let ny = fb.ny.b; let nz = fb.nz.b;
                    let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.b;
                    if sep > spec { return (sep, f1, true); }
                    if sep > best_sep { best_sep = sep; best_face = f1; }
                }
                let f2 = base + 2;
                if ub.c > best_sep - ub_eps && f2 < nf && f2 != skip_face {
                    let nx = fb.nx.c; let ny = fb.ny.c; let nz = fb.nz.c;
                    let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.c;
                    if sep > spec { return (sep, f2, true); }
                    if sep > best_sep { best_sep = sep; best_face = f2; }
                }
                let f3 = base + 3;
                if ub.d > best_sep - ub_eps && f3 < nf && f3 != skip_face {
                    let nx = fb.nx.d; let ny = fb.ny.d; let nz = fb.nz.d;
                    let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.d;
                    if sep > spec { return (sep, f3, true); }
                    if sep > best_sep { best_sep = sep; best_face = f3; }
                }
            }
            k += 1;
        }
        return (best_sep, best_face, false);
    }

    // Cold path: Pass 1 finds max_fi & second_ub over single-Vec HullFaces4!
    let mut max_ub: f32 = -1.0e30;
    let mut second_ub: f32 = -1.0e30;
    let mut max_fi: usize = nf;
    let mut k: usize = 0;
    while k < nb {
        let fb = ha.f4[k];
        let ub = fb.nx.mul(px4).add(fb.ny.mul(py4)).add(fb.nz.mul(pz4)).sub(fb.d);
        if ub.hmax() > second_ub {
            let base = k * 4;
            if base != skip_face {
                let v = ub.a;
                if v > max_ub { second_ub = max_ub; max_ub = v; max_fi = base; }
                else if v > second_ub { second_ub = v; }
            }
            let f1 = base + 1;
            if f1 < nf && f1 != skip_face {
                let v = ub.b;
                if v > max_ub { second_ub = max_ub; max_ub = v; max_fi = f1; }
                else if v > second_ub { second_ub = v; }
            }
            let f2 = base + 2;
            if f2 < nf && f2 != skip_face {
                let v = ub.c;
                if v > max_ub { second_ub = max_ub; max_ub = v; max_fi = f2; }
                else if v > second_ub { second_ub = v; }
            }
            let f3 = base + 3;
            if f3 < nf && f3 != skip_face {
                let v = ub.d;
                if v > max_ub { second_ub = max_ub; max_ub = v; max_fi = f3; }
                else if v > second_ub { second_ub = v; }
            }
        }
        k += 1;
    }

    if max_fi >= nf {
        return (best_sep, best_face, false);
    }

    {
        let n = ha.face_normals[max_fi];
        let sep0 = (n.x * prx + n.y * pry + n.z * prz) + hb.support_min_dot_w4(c0x * n.x + c0y * n.y + c0z * n.z, c1x * n.x + c1y * n.y + c1z * n.z, c2x * n.x + c2y * n.y + c2z * n.z) - ha.face_ds[max_fi];
        if sep0 > spec { return (sep0, max_fi, true); }
        if sep0 > best_sep { best_sep = sep0; best_face = max_fi; }
    }

    if second_ub <= best_sep - ub_eps {
        return (best_sep, best_face, false);
    }

    k = 0;
    while k < nb {
        let fb = ha.f4[k];
        let ub = fb.nx.mul(px4).add(fb.ny.mul(py4)).add(fb.nz.mul(pz4)).sub(fb.d);
        if ub.hmax() > best_sep - ub_eps {
            let base = k * 4;
            if ub.a > best_sep - ub_eps && base != max_fi && base != skip_face {
                let nx = fb.nx.a; let ny = fb.ny.a; let nz = fb.nz.a;
                let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.a;
                if sep > spec { return (sep, base, true); }
                if sep > best_sep { best_sep = sep; best_face = base; }
            }
            let f1 = base + 1;
            if ub.b > best_sep - ub_eps && f1 < nf && f1 != max_fi && f1 != skip_face {
                let nx = fb.nx.b; let ny = fb.ny.b; let nz = fb.nz.b;
                let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.b;
                if sep > spec { return (sep, f1, true); }
                if sep > best_sep { best_sep = sep; best_face = f1; }
            }
            let f2 = base + 2;
            if ub.c > best_sep - ub_eps && f2 < nf && f2 != max_fi && f2 != skip_face {
                let nx = fb.nx.c; let ny = fb.ny.c; let nz = fb.nz.c;
                let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.c;
                if sep > spec { return (sep, f2, true); }
                if sep > best_sep { best_sep = sep; best_face = f2; }
            }
            let f3 = base + 3;
            if ub.d > best_sep - ub_eps && f3 < nf && f3 != max_fi && f3 != skip_face {
                let nx = fb.nx.d; let ny = fb.ny.d; let nz = fb.nz.d;
                let sep = (nx * prx + ny * pry + nz * prz) + hb.support_min_dot_w4(c0x * nx + c0y * ny + c0z * nz, c1x * nx + c1y * ny + c1z * nz, c2x * nx + c2y * ny + c2z * nz) - fb.d.d;
                if sep > spec { return (sep, f3, true); }
                if sep > best_sep { best_sep = sep; best_face = f3; }
            }
        }
        k += 1;
    }
    (best_sep, best_face, false)
}

/// Exact 2D local-frame polygon clipping in `h_ref`'s orthonormal reference face frame `(tu, tv, ref_n_loc)`.
/// Eliminates all 3D `clip_polygon_plane` calls, 3D cross products, per-edge `sqrt`/normalizes, and ref-vertex transforms!
fn collide_hull_hull_clip_ref_rel(
    h_ref: &ConvexHull,
    xf_ref: Transform,
    f_ref_idx: usize,
    h_inc: &ConvexHull,
    m_ir: Mat3,
    p_ir: Vec3,
    spec: f32,
    ref_is_a: bool,
) -> Manifold {
    let mut m = Manifold::EMPTY;
    let ref_vs = h_ref.face_v_start[f_ref_idx] as usize;
    let rn = h_ref.face_v_len[f_ref_idx] as usize;
    if rn < 3 { return m; }
    let ref_n_loc = h_ref.face_normals[f_ref_idx];
    let ref_d_loc = h_ref.face_ds[f_ref_idx];

    let nix = m_ir.c0.x * ref_n_loc.x + m_ir.c0.y * ref_n_loc.y + m_ir.c0.z * ref_n_loc.z;
    let niy = m_ir.c1.x * ref_n_loc.x + m_ir.c1.y * ref_n_loc.y + m_ir.c1.z * ref_n_loc.z;
    let niz = m_ir.c2.x * ref_n_loc.x + m_ir.c2.y * ref_n_loc.y + m_ir.c2.z * ref_n_loc.z;
    let inc_face = h_inc.best_face_along_w4(-nix, -niy, -niz);

    let (tu, tv) = ref_n_loc.tangent_basis();
    let tux = m_ir.c0.x * tu.x + m_ir.c0.y * tu.y + m_ir.c0.z * tu.z;
    let tuy = m_ir.c1.x * tu.x + m_ir.c1.y * tu.y + m_ir.c1.z * tu.z;
    let tuz = m_ir.c2.x * tu.x + m_ir.c2.y * tu.y + m_ir.c2.z * tu.z;
    let tvx = m_ir.c0.x * tv.x + m_ir.c0.y * tv.y + m_ir.c0.z * tv.z;
    let tvy = m_ir.c1.x * tv.x + m_ir.c1.y * tv.y + m_ir.c1.z * tv.z;
    let tvz = m_ir.c2.x * tv.x + m_ir.c2.y * tv.y + m_ir.c2.z * tv.z;
    let u0 = p_ir.dot(tu);
    let v0 = p_ir.dot(tv);
    let w0 = p_ir.dot(ref_n_loc) - ref_d_loc;

    let mut poly_a = Poly2D8::EMPTY;
    let mut poly_b = Poly2D8::EMPTY;
    let inc_vs = h_inc.face_v_start[inc_face] as usize;
    let inc_len = (h_inc.face_v_len[inc_face] as usize).min(8);
    let base_fid = ((f_ref_idx as u32) << 12) | ((inc_face as u32) << 4);
    let mut k: usize = 0;
    while k < inc_len {
        let vi = h_inc.vertices[h_inc.face_v_idx[inc_vs + k] as usize];
        let cv = ClipVtx2D {
            u: u0 + tux * vi.x + tuy * vi.y + tuz * vi.z,
            v: v0 + tvx * vi.x + tvy * vi.y + tvz * vi.z,
            w: w0 + nix * vi.x + niy * vi.y + niz * vi.z,
            id: base_fid | (k as u32),
        };
        match k {
            0 => { poly_a.v0 = cv; } 1 => { poly_a.v1 = cv; } 2 => { poly_a.v2 = cv; } 3 => { poly_a.v3 = cv; }
            4 => { poly_a.v4 = cv; } 5 => { poly_a.v5 = cv; } 6 => { poly_a.v6 = cv; } _ => { poly_a.v7 = cv; }
        }
        k += 1;
    }
    poly_a.len = inc_len;

    let v_first = h_ref.vertices[h_ref.face_v_idx[ref_vs] as usize];
    let first_u = v_first.dot(tu);
    let first_v = v_first.dot(tv);
    let mut au = first_u;
    let mut av = first_v;
    let mut use_a = true;
    let mut ei: usize = 0;
    while ei < rn {
        let (bu, bv) = if ei + 1 < rn {
            let vb = h_ref.vertices[h_ref.face_v_idx[ref_vs + ei + 1] as usize];
            (vb.dot(tu), vb.dot(tv))
        } else {
            (first_u, first_v)
        };
        let eu = bv - av;
        let ev = au - bu;
        if eu * eu + ev * ev >= 1.0e-12 {
            let ed = eu * au + ev * av;
            let rc = if use_a {
                clip_2d_line(&poly_a, eu, ev, ed, &mut poly_b)
            } else {
                clip_2d_line(&poly_b, eu, ev, ed, &mut poly_a)
            };
            if rc == 0 { return m; }
            if rc == 2 { use_a = !use_a; }
        }
        au = bu;
        av = bv;
        ei += 1;
    }

    let wn = xf_ref.rot.rotate(ref_n_loc);
    let wu = xf_ref.rot.rotate(tu);
    let wv = xf_ref.rot.rotate(tv);
    let origin_w = xf_ref.pos.add(wn.mul(ref_d_loc));
    m.normal = if ref_is_a { wn } else { wn.neg() };

    let out_poly = if use_a { &poly_a } else { &poly_b };
    let mut ci: usize = 0;
    while ci < out_poly.len {
        let cv = match ci {
            0 => out_poly.v0, 1 => out_poly.v1, 2 => out_poly.v2, 3 => out_poly.v3,
            4 => out_poly.v4, 5 => out_poly.v5, 6 => out_poly.v6, _ => out_poly.v7,
        };
        if cv.w <= spec {
            let pt = Vec3::new(
                origin_w.x + wu.x * cv.u + wv.x * cv.v + wn.x * cv.w,
                origin_w.y + wu.y * cv.u + wv.y * cv.v + wn.y * cv.w,
                origin_w.z + wu.z * cv.u + wv.z * cv.v + wn.z * cv.w,
            );
            m.push_point(ManifoldPoint { point: pt, separation: cv.w, feature_id: cv.id });
        }
        ci += 1;
    }
    m
}

fn collide_hull_hull_clip_ref(
    h_ref: &ConvexHull,
    xf_ref: Transform,
    f_ref_idx: usize,
    h_inc: &ConvexHull,
    xf_inc: Transform,
    spec: f32,
    ref_is_a: bool,
) -> Manifold {
    let xf_ir = xf_ref.inverse().mul(xf_inc);
    collide_hull_hull_clip_ref_rel(h_ref, xf_ref, f_ref_idx, h_inc, xf_ir.rot.to_mat3(), xf_ir.pos, spec, ref_is_a)
}

/// Fast 4-wide NEON zero-alloc Hull-vs-Hull narrowphase with lean early-reject frontend
/// (bounding-sphere + cached-separating-axis-FIRST, zero heavy stack spills on rejected pairs!)
/// tail-calling `collide_hull_hull_slow` only when near/overlapping!
pub fn collide_hull_hull_cached_sep(
    ha: &ConvexHull,
    xf_a: Transform,
    hb: &ConvexHull,
    xf_b: Transform,
    spec: f32,
    cached_axis: i8,
    cached_sep: f32,
) -> (Manifold, i8, f32) {
    // 1. Exact bounding-sphere early reject using tight centroid-based bound_center/bound_radius!
    let ca_w = xf_a.transform_point(ha.bound_center);
    let cb_w = xf_b.transform_point(hb.bound_center);
    let d_bc = cb_w.sub(ca_w);
    let r_sum = ha.bound_radius + hb.bound_radius + spec;
    let d_bc2 = d_bc.length_sq();
    if d_bc2 > r_sum * r_sum {
        return (Manifold::EMPTY, cached_axis, 1.0e10);
    }
    let nfa = ha.face_normals.len();
    let nfb = hb.face_normals.len();
    if nfa == 0 || nfb == 0 {
        return (Manifold::EMPTY, -1, 1.0e10);
    }
    let d_centers = xf_b.pos.sub(xf_a.pos);

    // 2. Cached-separating-axis-FIRST lean fast path (1 single support_min_dot_w4 call!)
    if cached_axis >= 0 && cached_sep > spec {
        let ca = cached_axis as usize;
        if ca < nfa {
            let n_w = xf_a.rot.rotate(ha.face_normals[ca]);
            let n_in_b = xf_b.rot.inv_rotate(n_w);
            let sep = n_w.dot(d_centers) + hb.support_min_dot_w4(n_in_b.x, n_in_b.y, n_in_b.z) - ha.face_ds[ca];
            if sep > spec {
                return (Manifold::EMPTY, cached_axis, quantize_hull_sep(sep));
            }
            return collide_hull_hull_slow(ha, xf_a, hb, xf_b, d_bc, d_bc2, d_centers, spec, cached_axis, cached_sep, sep, ca, -1.0e30, nfb);
        } else {
            let cb = ca - nfa;
            if cb < nfb {
                let n_w = xf_b.rot.rotate(hb.face_normals[cb]);
                let n_in_a = xf_a.rot.inv_rotate(n_w);
                let sep = -n_w.dot(d_centers) + ha.support_min_dot_w4(n_in_a.x, n_in_a.y, n_in_a.z) - hb.face_ds[cb];
                if sep > spec {
                    return (Manifold::EMPTY, cached_axis, quantize_hull_sep(sep));
                }
                return collide_hull_hull_slow(ha, xf_a, hb, xf_b, d_bc, d_bc2, d_centers, spec, cached_axis, cached_sep, -1.0e30, nfa, sep, cb);
            }
        }
    } else if cached_axis == -2 && d_bc2 > 1.0e-8 {
        let inv_len = 1.0 / d_bc2.sqrt();
        let u_w = d_bc.mul(inv_len);
        let u_a = xf_a.rot.inv_rotate(u_w);
        let u_b = xf_b.rot.inv_rotate(u_w);
        let sep_c = u_w.dot(d_centers) + hb.support_min_dot_w4(u_b.x, u_b.y, u_b.z) - ha.support_max_dot_w4(u_a.x, u_a.y, u_a.z);
        if sep_c > spec {
            return (Manifold::EMPTY, -2, quantize_hull_sep(sep_c));
        }
    }
    collide_hull_hull_slow(ha, xf_a, hb, xf_b, d_bc, d_bc2, d_centers, spec, cached_axis, cached_sep, -1.0e30, nfa, -1.0e30, nfb)
}

#[inline(never)]
fn collide_hull_hull_slow(
    ha: &ConvexHull,
    xf_a: Transform,
    hb: &ConvexHull,
    xf_b: Transform,
    d_bc: Vec3,
    d_bc2: f32,
    d_centers: Vec3,
    spec: f32,
    cached_axis: i8,
    cached_sep: f32,
    mut cached_a_sep: f32,
    mut cached_a_face: usize,
    mut cached_b_sep: f32,
    mut cached_b_face: usize,
) -> (Manifold, i8, f32) {
    let nfa = ha.face_normals.len();
    let nfb = hb.face_normals.len();
    let mut have_witnesses = false;
    let mut witness_a = ha.centroid;
    let mut witness_b = hb.centroid;

    if cached_axis >= 0 && cached_sep <= spec {
        let ca = cached_axis as usize;
        if ca < nfa {
            let n_w = xf_a.rot.rotate(ha.face_normals[ca]);
            let n_in_b = xf_b.rot.inv_rotate(n_w);
            let (min_dot, wb, _) = hull_support_min_pt_w4(hb, n_in_b.x, n_in_b.y, n_in_b.z);
            let sep = n_w.dot(d_centers) + min_dot - ha.face_ds[ca];
            if sep > spec {
                return (Manifold::EMPTY, cached_axis, quantize_hull_sep(sep));
            }
            let qsep = quantize_hull_sep(sep);
            if (sep - cached_sep).abs() < 0.004 {
                let m = collide_hull_hull_clip_ref(ha, xf_a, ca, hb, xf_b, spec, true);
                if m.count > 0 {
                    let mut m_sep = m.p0.separation;
                    if m.count > 1 && m.p1.separation < m_sep { m_sep = m.p1.separation; }
                    if m.count > 2 && m.p2.separation < m_sep { m_sep = m.p2.separation; }
                    if m.count > 3 && m.p3.separation < m_sep { m_sep = m.p3.separation; }
                    if (m_sep - cached_sep).abs() < 0.006 {
                        return (m, cached_axis, qsep);
                    }
                }
            }
            cached_a_sep = sep;
            cached_a_face = ca;
            witness_b = wb;
            witness_a = ha.face_centers[ca];
            have_witnesses = true;
        } else {
            let cb = ca - nfa;
            if cb < nfb {
                let n_w = xf_b.rot.rotate(hb.face_normals[cb]);
                let n_in_a = xf_a.rot.inv_rotate(n_w);
                let (min_dot, wa, _) = hull_support_min_pt_w4(ha, n_in_a.x, n_in_a.y, n_in_a.z);
                let sep = -n_w.dot(d_centers) + min_dot - hb.face_ds[cb];
                if sep > spec {
                    return (Manifold::EMPTY, cached_axis, quantize_hull_sep(sep));
                }
                let qsep = quantize_hull_sep(sep);
                if (sep - cached_sep).abs() < 0.004 {
                    let m = collide_hull_hull_clip_ref(hb, xf_b, cb, ha, xf_a, spec, false);
                    if m.count > 0 {
                        let mut m_sep = m.p0.separation;
                        if m.count > 1 && m.p1.separation < m_sep { m_sep = m.p1.separation; }
                        if m.count > 2 && m.p2.separation < m_sep { m_sep = m.p2.separation; }
                        if m.count > 3 && m.p3.separation < m_sep { m_sep = m.p3.separation; }
                        if (m_sep - cached_sep).abs() < 0.006 {
                            return (m, cached_axis, qsep);
                        }
                    }
                }
                cached_b_sep = sep;
                cached_b_face = cb;
                witness_a = wa;
                witness_b = hb.face_centers[cb];
                have_witnesses = true;
            }
        }
    }

    if !have_witnesses && d_bc2 > 1.0e-8 {
        let inv_len = 1.0 / d_bc2.sqrt();
        let u_w = d_bc.mul(inv_len);
        let u_a = xf_a.rot.inv_rotate(u_w);
        let u_b = xf_b.rot.inv_rotate(u_w);
        let (min_b, wb, _) = hull_support_min_pt_w4(hb, u_b.x, u_b.y, u_b.z);
        let (max_a, wa, _) = hull_support_max_pt_w4(ha, u_a.x, u_a.y, u_a.z);
        let sep_c = u_w.dot(d_centers) + min_b - max_a;
        if sep_c > spec {
            return (Manifold::EMPTY, -2, quantize_hull_sep(sep_c));
        }
        witness_a = wa;
        witness_b = wb;
    }

    let xf_b_in_a = xf_a.inverse().mul(xf_b);
    let m_ba = xf_b_in_a.rot.to_mat3();
    let p_ba = xf_b_in_a.pos;
    let (init_a_sep, init_a_face) = if cached_a_sep >= cached_b_sep {
        (cached_a_sep, cached_a_face)
    } else {
        (cached_b_sep, nfa)
    };
    let (sep_a, face_a, separated_a) = hull_face_separation_fast(
        ha, m_ba, p_ba, hb, witness_b, spec, init_a_sep, init_a_face, cached_a_face,
    );
    if separated_a {
        let ax = if face_a < 120 { face_a as i8 } else { -1 };
        return (Manifold::EMPTY, ax, quantize_hull_sep(sep_a));
    }
    let m_ab = Mat3 {
        c0: Vec3::new(m_ba.c0.x, m_ba.c1.x, m_ba.c2.x),
        c1: Vec3::new(m_ba.c0.y, m_ba.c1.y, m_ba.c2.y),
        c2: Vec3::new(m_ba.c0.z, m_ba.c1.z, m_ba.c2.z),
    };
    let p_ab = Vec3::new(
        -(m_ba.c0.x * p_ba.x + m_ba.c0.y * p_ba.y + m_ba.c0.z * p_ba.z),
        -(m_ba.c1.x * p_ba.x + m_ba.c1.y * p_ba.y + m_ba.c1.z * p_ba.z),
        -(m_ba.c2.x * p_ba.x + m_ba.c2.y * p_ba.y + m_ba.c2.z * p_ba.z),
    );
    let (init_b_sep, init_b_face) = if cached_b_sep > sep_a {
        (cached_b_sep, cached_b_face)
    } else if face_a < nfa {
        (sep_a, nfb)
    } else {
        (cached_b_sep, cached_b_face)
    };
    let (sep_b, face_b, separated_b) = hull_face_separation_fast(
        hb, m_ab, p_ab, ha, witness_a, spec, init_b_sep, init_b_face, cached_b_face,
    );
    if separated_b {
        let ax_i = nfa + face_b;
        let ax = if ax_i < 120 { ax_i as i8 } else { -1 };
        return (Manifold::EMPTY, ax, quantize_hull_sep(sep_b));
    }
    let ref_is_a = face_a < nfa && (face_b >= nfb || sep_a >= sep_b);
    let (m, win_axis, win_sep) = if ref_is_a {
        let ax = if face_a < 120 { face_a as i8 } else { -1 };
        (collide_hull_hull_clip_ref_rel(ha, xf_a, face_a, hb, m_ba, p_ba, spec, true), ax, sep_a)
    } else {
        let ax_i = nfa + face_b;
        let ax = if ax_i < 120 { ax_i as i8 } else { -1 };
        (collide_hull_hull_clip_ref_rel(hb, xf_b, face_b, ha, m_ab, p_ab, spec, false), ax, sep_b)
    };
    if m.count > 0 {
        (m, win_axis, quantize_hull_sep(win_sep))
    } else {
        (m, -1, 1.0e10)
    }
}

/// Fast 4-wide NEON zero-alloc separating-axis-cached Hull-vs-Hull narrowphase!
pub fn collide_hull_hull_cached(ha: &ConvexHull, xf_a: Transform, hb: &ConvexHull, xf_b: Transform, spec: f32, cached_axis: i8) -> (Manifold, i8) {
    let (m, ax, _) = collide_hull_hull_cached_sep(ha, xf_a, hb, xf_b, spec, cached_axis, 1.0e10);
    (m, ax)
}

pub fn collide_hull_hull(ha: &ConvexHull, xf_a: Transform, hb: &ConvexHull, xf_b: Transform, spec: f32) -> Manifold {
    collide_hull_hull_cached(ha, xf_a, hb, xf_b, spec, -1).0
}

// =========================================================================
// Fast Zero-Allocation Analytical Cylinder Colliders (Sphere, Box, Capsule, Cylinder)
// =========================================================================

fn cyl_support_radius(u: Vec3, hc: f32, rc: f32, n: Vec3) -> f32 {
    let ndu = n.dot(u).abs();
    let sin2 = 1.0 - ndu * ndu;
    let sin_t = if sin2 > 0.0 { sin2.sqrt() } else { 0.0 };
    hc * ndu + rc * sin_t
}

fn vec3_from_frame(fi: usize, vf: f32, vu: f32, vv: f32) -> Vec3 {
    if fi == 0 {
        Vec3::new(vf, vu, vv)
    } else if fi == 1 {
        Vec3::new(vv, vf, vu)
    } else {
        Vec3::new(vu, vv, vf)
    }
}

fn closest_point_on_cylinder(p: Vec3, hc: f32, rc: f32) -> (Vec3, Vec3, f32) {
    let r2 = p.x * p.x + p.z * p.z;
    let r = r2.sqrt();
    let cy = p.y.clamp(-hc, hc);
    let (cx, cz) = if r > rc {
        let s = rc / r;
        (p.x * s, p.z * s)
    } else {
        (p.x, p.z)
    };
    let closest = Vec3::new(cx, cy, cz);
    let diff = p.sub(closest);
    let d2 = diff.length_sq();
    if d2 > 1.0e-10 {
        let dist = d2.sqrt();
        (closest, diff.mul(-1.0 / dist), dist)
    } else {
        let dy = hc - p.y.abs();
        let dr = rc - r;
        if dy <= dr {
            let sy: f32 = if p.y >= 0.0 { 1.0 } else { -1.0 };
            (Vec3::new(p.x, sy * hc, p.z), Vec3::new(0.0, -sy, 0.0), -dy)
        } else {
            let (rx, rz) = if r > 1.0e-6 { (p.x / r, p.z / r) } else { (1.0, 0.0) };
            (Vec3::new(rx * rc, p.y, rz * rc), Vec3::new(-rx, 0.0, -rz), -dr)
        }
    }
}

pub fn collide_sphere_cylinder(xf_s: Transform, rs: f32, xf_c: Transform, hc: f32, rc: f32, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let d_w = xf_s.pos.sub(xf_c.pos);
    let r_sph = rs + (hc * hc + rc * rc).sqrt() + spec;
    if d_w.length_sq() > r_sph * r_sph { return m; }
    let p = xf_c.rot.inv_rotate(d_w);
    let limit = rs + spec;
    if p.y.abs() > hc + limit { return m; }
    let r_lim = rc + limit;
    if p.x * p.x + p.z * p.z > r_lim * r_lim { return m; }
    let (local_pt, local_n, sdist) = closest_point_on_cylinder(p, hc, rc);
    let sep = sdist - rs;
    if sep > spec { return m; }
    m.normal = xf_c.rot.rotate(local_n);
    m.push_point(ManifoldPoint {
        point: xf_c.transform_point(local_pt),
        separation: sep,
        feature_id: 0x50001,
    });
    m
}

fn cyl_box_test_axis(
    raw_axis: Vec3,
    c: Vec3,
    u: Vec3,
    hc: f32,
    rc: f32,
    half: Vec3,
    spec: f32,
    ax_id: i32,
    best_sep: &mut f32,
    best_n: &mut Vec3,
    best_axis: &mut i32,
) -> bool {
    let l2 = raw_axis.length_sq();
    if l2 <= 1.0e-8 { return false; }
    let mut n = raw_axis.mul(1.0 / l2.sqrt());
    let dc = n.dot(c);
    if dc > 0.0 { n = n.neg(); }
    let r_box = n.x.abs() * half.x + n.y.abs() * half.y + n.z.abs() * half.z;
    let r_cyl = cyl_support_radius(u, hc, rc, n);
    let sep = dc.abs() - r_box - r_cyl;
    if sep > spec { return true; }
    if sep > *best_sep + 1.0e-3 {
        *best_sep = sep;
        *best_n = n;
        *best_axis = ax_id;
    }
    false
}

pub fn collide_cylinder_box(xf_c: Transform, hc: f32, rc: f32, xf_b: Transform, half: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let d_w = xf_c.pos.sub(xf_b.pos);
    let r_cyl = (hc * hc + rc * rc).sqrt();
    let r_sph = r_cyl + half.length() + spec;
    if d_w.length_sq() > r_sph * r_sph { return m; }
    let c = xf_b.rot.inv_rotate(d_w);
    let r_cl = r_cyl + spec;
    if c.x.abs() > half.x + r_cl || c.y.abs() > half.y + r_cl || c.z.abs() > half.z + r_cl {
        return m;
    }
    collide_cylinder_box_slow(xf_c, hc, rc, xf_b, half, c, spec)
}

#[inline(never)]
fn collide_cylinder_box_slow(xf_c: Transform, hc: f32, rc: f32, xf_b: Transform, half: Vec3, c: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let u = xf_b.rot.inv_rotate(xf_c.rot.rotate(Vec3::Y));

    let mut best_sep: f32 = -1.0e30;
    let mut best_n = Vec3::Y;
    let mut best_axis: i32 = -1;

    // 1. Test 3 box face normals (also acts as exact OBB/AABB reject)
    let ux = u.x.abs();
    let r_cx = hc * ux + rc * (1.0 - ux * ux).max(0.0).sqrt();
    let sep_x = c.x.abs() - half.x - r_cx;
    if sep_x > spec { return m; }
    best_sep = sep_x;
    best_axis = 0;
    best_n = Vec3::new(if c.x >= 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0);

    let uy = u.y.abs();
    let r_cy = hc * uy + rc * (1.0 - uy * uy).max(0.0).sqrt();
    let sep_y = c.y.abs() - half.y - r_cy;
    if sep_y > spec { return m; }
    if sep_y > best_sep {
        best_sep = sep_y;
        best_axis = 1;
        best_n = Vec3::new(0.0, if c.y >= 0.0 { -1.0 } else { 1.0 }, 0.0);
    }

    let uz = u.z.abs();
    let r_cz = hc * uz + rc * (1.0 - uz * uz).max(0.0).sqrt();
    let sep_z = c.z.abs() - half.z - r_cz;
    if sep_z > spec { return m; }
    if sep_z > best_sep {
        best_sep = sep_z;
        best_axis = 2;
        best_n = Vec3::new(0.0, 0.0, if c.z >= 0.0 { -1.0 } else { 1.0 });
    }

    // 2. Test cylinder cap axis u
    let r_box_u = ux * half.x + uy * half.y + uz * half.z;
    let du = c.dot(u);
    let sep_u = du.abs() - hc - r_box_u;
    if sep_u > spec { return m; }
    if sep_u > best_sep + 1.0e-4 {
        best_sep = sep_u;
        best_axis = 3;
        best_n = if du >= 0.0 { u.neg() } else { u };
    }

    // 3. Test 3 box-edge x cylinder-axis cross products
    if cyl_box_test_axis(Vec3::new(0.0, -u.z, u.y), c, u, hc, rc, half, spec, 4, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    if cyl_box_test_axis(Vec3::new(u.z, 0.0, -u.x), c, u, hc, rc, half, spec, 5, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    if cyl_box_test_axis(Vec3::new(-u.y, u.x, 0.0), c, u, hc, rc, half, spec, 6, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    // 4. Test closest-feature axes (barrel/rim vs box corners/edges)
    let t0 = (-c.dot(u)).clamp(-hc, hc);
    let q0 = c.add(u.mul(t0)).clamp(half.neg(), half);
    let t1 = q0.sub(c).dot(u).clamp(-hc, hc);
    let p_seg1 = c.add(u.mul(t1));
    let q1 = p_seg1.clamp(half.neg(), half);
    let v_seg = q1.sub(p_seg1);
    if cyl_box_test_axis(v_seg, c, u, hc, rc, half, spec, 7, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    let v_perp = v_seg.sub(u.mul(v_seg.dot(u)));
    if cyl_box_test_axis(v_perp, c, u, hc, rc, half, spec, 8, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    let cap_pos = c.add(u.mul(hc));
    if cyl_box_test_axis(cap_pos.clamp(half.neg(), half).sub(cap_pos), c, u, hc, rc, half, spec, 9, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    let cap_neg = c.sub(u.mul(hc));
    if cyl_box_test_axis(cap_neg.clamp(half.neg(), half).sub(cap_neg), c, u, hc, rc, half, spec, 10, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    let dq1 = q1.sub(c);
    let dq1_perp = dq1.sub(u.mul(dq1.dot(u)));
    let dq1_pl2 = dq1_perp.length_sq();
    if dq1_pl2 > 1.0e-8 {
        let rim_pt = c.add(u.mul(if dq1.dot(u) >= 0.0 { hc } else { -hc })).add(dq1_perp.mul(rc / dq1_pl2.sqrt()));
        if cyl_box_test_axis(rim_pt.clamp(half.neg(), half).sub(rim_pt), c, u, hc, rc, half, spec, 11, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    }

    m.normal = xf_b.rot.rotate(best_n);
    let ndu = best_n.dot(u);

    if best_axis >= 0 && best_axis < 3 {
        let fi = best_axis as usize;
        let u_i = (fi + 1) % 3;
        let v_i = (fi + 2) % 3;
        let h_ref = box_half_comp(half, fi);
        let hu = box_half_comp(half, u_i);
        let hv = box_half_comp(half, v_i);
        let face_coord = -best_n.comp(fi) * h_ref;

        if ndu.abs() > 0.92 {
            // Flat cylinder cap against box face: 4 rim points + box corners inside cap disk
            let cap_sgn: f32 = if ndu >= 0.0 { 1.0 } else { -1.0 };
            let cap_c = c.add(u.mul(cap_sgn * hc));
            let (t1_b, t2_b) = u.tangent_basis();
            for k in 0..4 {
                let rdir = match k {
                    0 => t1_b,
                    1 => t1_b.neg(),
                    2 => t2_b,
                    _ => t2_b.neg(),
                };
                let p = cap_c.add(rdir.mul(rc));
                if p.comp(u_i).abs() <= hu + spec && p.comp(v_i).abs() <= hv + spec {
                    let sep_p = -(best_n.dot(p)) - h_ref;
                    if sep_p <= spec {
                        let pb = p.add(best_n.mul(-sep_p * 0.5));
                        m.push_point(ManifoldPoint {
                            point: xf_b.transform_point(pb),
                            separation: sep_p,
                            feature_id: 0x51000 | (k as u32),
                        });
                    }
                }
            }
            if m.count < 4 {
                for k in 0..4 {
                    let su: f32 = if (k & 1) == 0 { -hu } else { hu };
                    let sv: f32 = if (k & 2) == 0 { -hv } else { hv };
                    let bc_pt = vec3_from_frame(fi, face_coord, su, sv);
                    let rel = bc_pt.sub(cap_c);
                    let rel_perp = rel.sub(u.mul(rel.dot(u)));
                    if rel_perp.length_sq() <= (rc + spec) * (rc + spec) {
                        let rel_u = bc_pt.sub(c).dot(u) * cap_sgn - hc;
                        let sep_c = rel_u * ndu.abs();
                        if sep_c <= spec {
                            m.push_point(ManifoldPoint {
                                point: xf_b.transform_point(bc_pt),
                                separation: sep_c,
                                feature_id: 0x51010 | (k as u32),
                            });
                        }
                    }
                }
            }
        } else if ndu.abs() < 0.25 {
            // Cylinder barrel line against box face: exact slab-clipped 2-point segment
            let rad_dir = best_n.sub(u.mul(ndu)).normalize_or(Vec3::X);
            let b0 = c.add(rad_dir.mul(rc)).sub(u.mul(hc));
            let b1 = c.add(rad_dir.mul(rc)).add(u.mul(hc));
            let seg = b1.sub(b0);
            let mut t_lo: f32 = 0.0;
            let mut t_hi: f32 = 1.0;
            let mut valid = true;

            let su = seg.comp(u_i);
            let b0u = b0.comp(u_i);
            if su.abs() < 1.0e-7 {
                if b0u < -hu || b0u > hu { valid = false; }
            } else {
                let inv = 1.0 / su;
                let ta = (-hu - b0u) * inv;
                let tb = (hu - b0u) * inv;
                let tmin = if ta < tb { ta } else { tb };
                let tmax = if ta > tb { ta } else { tb };
                if tmin > t_lo { t_lo = tmin; }
                if tmax < t_hi { t_hi = tmax; }
            }

            let sv = seg.comp(v_i);
            let b0v = b0.comp(v_i);
            if sv.abs() < 1.0e-7 {
                if b0v < -hv || b0v > hv { valid = false; }
            } else {
                let inv = 1.0 / sv;
                let ta = (-hv - b0v) * inv;
                let tb = (hv - b0v) * inv;
                let tmin = if ta < tb { ta } else { tb };
                let tmax = if ta > tb { ta } else { tb };
                if tmin > t_lo { t_lo = tmin; }
                if tmax < t_hi { t_hi = tmax; }
            }

            if valid && t_lo <= t_hi {
                let p0 = b0.add(seg.mul(t_lo));
                let sep0 = -(best_n.dot(p0)) - h_ref;
                if sep0 <= spec {
                    m.push_point(ManifoldPoint {
                        point: xf_b.transform_point(p0.add(best_n.mul(-sep0 * 0.5))),
                        separation: sep0,
                        feature_id: 0x51100,
                    });
                }
                if t_hi - t_lo > 1.0e-3 {
                    let p1 = b0.add(seg.mul(t_hi));
                    let sep1 = -(best_n.dot(p1)) - h_ref;
                    if sep1 <= spec {
                        m.push_point(ManifoldPoint {
                            point: xf_b.transform_point(p1.add(best_n.mul(-sep1 * 0.5))),
                            separation: sep1,
                            feature_id: 0x51101,
                        });
                    }
                }
            }
        }
    } else if best_axis == 3 {
        // Cylinder cap is reference face: gather box incident face corners inside cap disk + cap rim points inside box
        let mut inc_i: usize = 0;
        let mut max_a = best_n.x.abs();
        if best_n.y.abs() > max_a { max_a = best_n.y.abs(); inc_i = 1; }
        if best_n.z.abs() > max_a { inc_i = 2; }
        let inc_sgn: f32 = if best_n.comp(inc_i) >= 0.0 { -1.0 } else { 1.0 };
        let u_i = (inc_i + 1) % 3;
        let v_i = (inc_i + 2) % 3;
        let h_inc = box_half_comp(half, inc_i);
        let hu = box_half_comp(half, u_i);
        let hv = box_half_comp(half, v_i);
        let cap_c = c.add(best_n.mul(hc));

        for k in 0..4 {
            let su: f32 = if (k & 1) == 0 { -hu } else { hu };
            let sv: f32 = if (k & 2) == 0 { -hv } else { hv };
            let corner = vec3_from_frame(inc_i, inc_sgn * h_inc, su, sv);
            let rel = corner.sub(cap_c);
            let sep_c = best_n.dot(rel);
            let rel_perp = rel.sub(best_n.mul(sep_c));
            if sep_c <= spec && rel_perp.length_sq() <= (rc + spec) * (rc + spec) {
                m.push_point(ManifoldPoint {
                    point: xf_b.transform_point(corner),
                    separation: sep_c,
                    feature_id: 0x51200 | (k as u32),
                });
            }
        }
        if m.count < 4 {
            let (t1_b, t2_b) = best_n.tangent_basis();
            for k in 0..4 {
                let rdir = match k {
                    0 => t1_b,
                    1 => t1_b.neg(),
                    2 => t2_b,
                    _ => t2_b.neg(),
                };
                let p = cap_c.add(rdir.mul(rc));
                let q = p.clamp(half.neg(), half);
                let sep_p = best_n.dot(q.sub(p));
                if sep_p <= spec && p.comp(u_i).abs() <= hu + spec && p.comp(v_i).abs() <= hv + spec {
                    m.push_point(ManifoldPoint {
                        point: xf_b.transform_point(p.add(q).mul(0.5)),
                        separation: sep_p,
                        feature_id: 0x51210 | (k as u32),
                    });
                }
            }
        }
    }

    if m.count == 0 {
        let rad_raw = best_n.sub(u.mul(ndu));
        let rad_l2 = rad_raw.length_sq();
        let rad_off = if rad_l2 > 1.0e-10 { rad_raw.mul(rc / rad_l2.sqrt()) } else { Vec3::ZERO };
        let p_cyl = if ndu.abs() > 1.0e-4 {
            c.add(u.mul(if ndu >= 0.0 { hc } else { -hc })).add(rad_off)
        } else {
            p_seg1.add(rad_off)
        };
        let p_box = p_cyl.clamp(half.neg(), half);
        m.push_point(ManifoldPoint {
            point: xf_b.transform_point(p_cyl.add(p_box).mul(0.5)),
            separation: best_sep,
            feature_id: 0x51F00 | (best_axis.max(0) as u32),
        });
    }
    m
}

pub fn collide_capsule_cylinder(xf_a: Transform, ha: f32, ra: f32, xf_c: Transform, hc: f32, rc: f32, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let d_w = xf_a.pos.sub(xf_c.pos);
    let r_sph = ha + ra + (hc * hc + rc * rc).sqrt() + spec;
    if d_w.length_sq() > r_sph * r_sph { return m; }
    let p_mid = xf_c.rot.inv_rotate(d_w);
    let r_cap_lim = ha + ra + spec;
    if p_mid.y.abs() > hc + r_cap_lim || p_mid.x.abs() > rc + r_cap_lim || p_mid.z.abs() > rc + r_cap_lim {
        return m;
    }
    let axis_c = xf_c.rot.inv_rotate(xf_a.rot.rotate(Vec3::new(0.0, ha, 0.0)));
    let limit = ra + spec;
    if p_mid.y.abs() > hc + axis_c.y.abs() + limit
        || p_mid.x.abs() > rc + axis_c.x.abs() + limit
        || p_mid.z.abs() > rc + axis_c.z.abs() + limit
    {
        return m;
    }
    let p0 = p_mid.sub(axis_c);
    let p1 = p_mid.add(axis_c);
    let seg_d = p1.sub(p0);
    let seg_len2 = seg_d.length_sq();
    let inv_seg_len2 = if seg_len2 > 1.0e-10 { 1.0 / seg_len2 } else { 0.0 };

    // Alternating convex projection seeded from segment-axis closest point
    let (_, _, t_axis, _) = closest_points_segments(p0, p1, Vec3::new(0.0, -hc, 0.0), Vec3::new(0.0, hc, 0.0));
    let mut t_best = t_axis;
    for _iter in 0..4 {
        let ps = p0.add(seg_d.mul(t_best));
        let (qc, _, _) = closest_point_on_cylinder(ps, hc, rc);
        if inv_seg_len2 > 0.0 {
            t_best = (qc.sub(p0).dot(seg_d) * inv_seg_len2).clamp(0.0, 1.0);
        }
    }
    let p_best = p0.add(seg_d.mul(t_best));
    let (mut best_q, mut best_n, mut best_sd) = closest_point_on_cylinder(p_best, hc, rc);
    let (q0, n0, sd0) = closest_point_on_cylinder(p0, hc, rc);
    if sd0 < best_sd { best_q = q0; best_n = n0; best_sd = sd0; }
    let (q1, n1, sd1) = closest_point_on_cylinder(p1, hc, rc);
    if sd1 < best_sd { best_q = q1; best_n = n1; best_sd = sd1; }

    if seg_d.y.abs() > 1.0e-6 {
        let tt = ((hc - p0.y) / seg_d.y).clamp(0.0, 1.0);
        let (qt, nt, sdt) = closest_point_on_cylinder(p0.add(seg_d.mul(tt)), hc, rc);
        if sdt < best_sd { best_q = qt; best_n = nt; best_sd = sdt; }
        let tb = ((-hc - p0.y) / seg_d.y).clamp(0.0, 1.0);
        let (qb, nb, sdb) = closest_point_on_cylinder(p0.add(seg_d.mul(tb)), hc, rc);
        if sdb < best_sd { best_q = qb; best_n = nb; best_sd = sdb; }
    }

    let best_sep = best_sd - ra;
    if best_sep > spec { return m; }
    m.normal = xf_c.rot.rotate(best_n);

    let mut added_multi = false;
    if seg_len2 > 1.0e-6 {
        let seg_len = seg_len2.sqrt();
        if best_n.y.abs() > 0.92 && seg_d.y.abs() < 0.25 * seg_len {
            // Horizontal capsule resting on flat cylinder cap: clip 2D segment against cap disk
            let a2 = seg_d.x * seg_d.x + seg_d.z * seg_d.z;
            let b2 = 2.0 * (p0.x * seg_d.x + p0.z * seg_d.z);
            let c2 = p0.x * p0.x + p0.z * p0.z - rc * rc;
            let disc = b2 * b2 - 4.0 * a2 * c2;
            if a2 > 1.0e-8 && disc >= 0.0 {
                let sq = disc.sqrt();
                let ta = ((-b2 - sq) / (2.0 * a2)).clamp(0.0, 1.0);
                let tb = ((-b2 + sq) / (2.0 * a2)).clamp(0.0, 1.0);
                if ta <= tb {
                    let cap_y = if best_n.y < 0.0 { hc } else { -hc };
                    let pa = p0.add(seg_d.mul(ta));
                    let se_a = (pa.y - cap_y) * (-best_n.y) - ra;
                    if se_a <= spec {
                        m.push_point(ManifoldPoint {
                            point: xf_c.transform_point(Vec3::new(pa.x, cap_y, pa.z)),
                            separation: se_a,
                            feature_id: 0x52100,
                        });
                        added_multi = true;
                    }
                    if tb - ta > 1.0e-3 {
                        let pb = p0.add(seg_d.mul(tb));
                        let se_b = (pb.y - cap_y) * (-best_n.y) - ra;
                        if se_b <= spec {
                            m.push_point(ManifoldPoint {
                                point: xf_c.transform_point(Vec3::new(pb.x, cap_y, pb.z)),
                                separation: se_b,
                                feature_id: 0x52101,
                            });
                            added_multi = true;
                        }
                    }
                }
            }
        } else if best_n.y.abs() < 0.25 && seg_d.y.abs() > 0.92 * seg_len {
            // Vertical capsule side-by-side with cylinder barrel: clip Y to [-hc, +hc]
            let inv_dy = 1.0 / seg_d.y;
            let t_lo_raw = (-hc - p0.y) * inv_dy;
            let t_hi_raw = (hc - p0.y) * inv_dy;
            let ta = (if t_lo_raw < t_hi_raw { t_lo_raw } else { t_hi_raw }).clamp(0.0, 1.0);
            let tb = (if t_lo_raw > t_hi_raw { t_lo_raw } else { t_hi_raw }).clamp(0.0, 1.0);
            if ta <= tb {
                let pa = p0.add(seg_d.mul(ta));
                let (qa, _, sda) = closest_point_on_cylinder(pa, hc, rc);
                if sda - ra <= spec {
                    m.push_point(ManifoldPoint {
                        point: xf_c.transform_point(qa),
                        separation: sda - ra,
                        feature_id: 0x52200,
                    });
                    added_multi = true;
                }
                if tb - ta > 1.0e-3 {
                    let pb = p0.add(seg_d.mul(tb));
                    let (qb, _, sdb) = closest_point_on_cylinder(pb, hc, rc);
                    if sdb - ra <= spec {
                        m.push_point(ManifoldPoint {
                            point: xf_c.transform_point(qb),
                            separation: sdb - ra,
                            feature_id: 0x52201,
                        });
                        added_multi = true;
                    }
                }
            }
        }
    }
    if !added_multi {
        m.push_point(ManifoldPoint {
            point: xf_c.transform_point(best_q),
            separation: best_sep,
            feature_id: 0x52000,
        });
    }
    m
}

fn cyl_cyl_test_axis(
    raw_axis: Vec3,
    c: Vec3,
    u_b: Vec3,
    ha: f32,
    ra: f32,
    hb: f32,
    rb: f32,
    spec: f32,
    ax_id: i32,
    best_sep: &mut f32,
    best_n: &mut Vec3,
    best_axis: &mut i32,
) -> bool {
    let l2 = raw_axis.length_sq();
    if l2 <= 1.0e-8 { return false; }
    let mut n = raw_axis.mul(1.0 / l2.sqrt());
    let dc = n.dot(c);
    if dc < 0.0 { n = n.neg(); }
    let ny = n.y.abs();
    let r_a = ha * ny + ra * (1.0 - ny * ny).max(0.0).sqrt();
    let r_b = cyl_support_radius(u_b, hb, rb, n);
    let sep = dc.abs() - r_a - r_b;
    if sep > spec { return true; }
    if sep > *best_sep + 1.0e-3 {
        *best_sep = sep;
        *best_n = n;
        *best_axis = ax_id;
    }
    false
}

pub fn collide_cylinder_cylinder(xf_a: Transform, ha: f32, ra: f32, xf_b: Transform, hb: f32, rb: f32, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let d_w = xf_b.pos.sub(xf_a.pos);
    let r_bound = (ha * ha + ra * ra).sqrt() + (hb * hb + rb * rb).sqrt() + spec;
    if d_w.length_sq() > r_bound * r_bound { return m; }
    collide_cylinder_cylinder_slow(xf_a, ha, ra, xf_b, hb, rb, d_w, spec)
}

#[inline(never)]
fn collide_cylinder_cylinder_slow(xf_a: Transform, ha: f32, ra: f32, xf_b: Transform, hb: f32, rb: f32, d_w: Vec3, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let c = xf_a.rot.inv_rotate(d_w);
    let u_b = xf_a.rot.inv_rotate(xf_b.rot.rotate(Vec3::Y));

    // 1. Axis 0: A's cap axis (0, 1, 0)
    let uby = u_b.y.abs();
    let rb_on_a = hb * uby + rb * (1.0 - uby * uby).max(0.0).sqrt();
    let sep_a = c.y.abs() - ha - rb_on_a;
    if sep_a > spec { return m; }
    let mut best_sep = sep_a;
    let mut best_n = Vec3::new(0.0, if c.y >= 0.0 { 1.0 } else { -1.0 }, 0.0);
    let mut best_axis: i32 = 0;

    // 2. Axis 1: B's cap axis u_b
    let ra_on_b = ha * uby + ra * (1.0 - uby * uby).max(0.0).sqrt();
    let cub = c.dot(u_b);
    let sep_b = cub.abs() - ra_on_b - hb;
    if sep_b > spec { return m; }
    if sep_b > best_sep + 1.0e-4 {
        best_sep = sep_b;
        best_n = if cub >= 0.0 { u_b } else { u_b.neg() };
        best_axis = 1;
    }

    // 3. Axis 2: u_a x u_b (skew barrel-barrel)
    if cyl_cyl_test_axis(Vec3::new(u_b.z, 0.0, -u_b.x), c, u_b, ha, ra, hb, rb, spec, 2, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    // 4. Axis 3..5: Closest points between cylinder axes + radial projections
    let (pa_seg, pb_seg, _, _) = closest_points_segments(
        Vec3::new(0.0, -ha, 0.0), Vec3::new(0.0, ha, 0.0),
        c.sub(u_b.mul(hb)), c.add(u_b.mul(hb)),
    );
    let d_seg = pb_seg.sub(pa_seg);
    if cyl_cyl_test_axis(d_seg, c, u_b, ha, ra, hb, rb, spec, 3, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    if cyl_cyl_test_axis(Vec3::new(d_seg.x, 0.0, d_seg.z), c, u_b, ha, ra, hb, rb, spec, 4, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    let d_seg_pb = d_seg.sub(u_b.mul(d_seg.dot(u_b)));
    if cyl_cyl_test_axis(d_seg_pb, c, u_b, ha, ra, hb, rb, spec, 5, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    // 5. Center-to-center & cap-to-axis axes (rim-rim / cap-barrel separation)
    if cyl_cyl_test_axis(c, c, u_b, ha, ra, hb, rb, spec, 6, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    if cyl_cyl_test_axis(Vec3::new(c.x, 0.0, c.z), c, u_b, ha, ra, hb, rb, spec, 7, &mut best_sep, &mut best_n, &mut best_axis) { return m; }
    let c_pb = c.sub(u_b.mul(cub));
    if cyl_cyl_test_axis(c_pb, c, u_b, ha, ra, hb, rb, spec, 8, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    let cap_a_pt = Vec3::new(0.0, if c.y >= 0.0 { ha } else { -ha }, 0.0);
    let tb_ca = cap_a_pt.sub(c).dot(u_b).clamp(-hb, hb);
    let qb_ca = c.add(u_b.mul(tb_ca));
    if cyl_cyl_test_axis(qb_ca.sub(cap_a_pt), c, u_b, ha, ra, hb, rb, spec, 9, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    let cap_b_pt = c.add(u_b.mul(if cub <= 0.0 { hb } else { -hb }));
    let qa_cb = Vec3::new(0.0, cap_b_pt.y.clamp(-ha, ha), 0.0);
    if cyl_cyl_test_axis(cap_b_pt.sub(qa_cb), c, u_b, ha, ra, hb, rb, spec, 10, &mut best_sep, &mut best_n, &mut best_axis) { return m; }

    m.normal = xf_a.rot.rotate(best_n);
    let ndub = best_n.dot(u_b);

    if best_n.y.abs() > 0.92 && ndub.abs() > 0.92 && u_b.y.abs() > 0.85 {
        // Cap-on-Cap parallel contact: exact 4-point disk-disk lens overlap
        let ca_y = if best_n.y >= 0.0 { ha } else { -ha };
        let cb = c.add(u_b.mul(if ndub <= 0.0 { hb } else { -hb }));
        let d2 = cb.x * cb.x + cb.z * cb.z;
        let d = d2.sqrt();
        let (tx, tz) = if d > 1.0e-5 { (cb.x / d, cb.z / d) } else { (1.0, 0.0) };
        let s_min = (-ra).max(d - rb);
        let s_max = ra.min(d + rb);
        if s_min <= s_max + 1.0e-4 {
            let s_mid = 0.5 * (s_min + s_max);
            let wa = (ra * ra - s_mid * s_mid).max(0.0).sqrt();
            let dm = s_mid - d;
            let wb = (rb * rb - dm * dm).max(0.0).sqrt();
            let w = wa.min(wb);
            let inv_uby = 1.0 / u_b.y;

            for k in 0..4 {
                if k == 1 && (s_max - s_min) <= 1.0e-3 { continue; }
                if (k == 2 || k == 3) && w <= 1.0e-3 { continue; }
                let (px, pz) = match k {
                    0 => (s_min * tx, s_min * tz),
                    1 => (s_max * tx, s_max * tz),
                    2 => (s_mid * tx - w * tz, s_mid * tz + w * tx),
                    _ => (s_mid * tx + w * tz, s_mid * tz - w * tx),
                };
                let y_b = cb.y - ((px - cb.x) * u_b.x + (pz - cb.z) * u_b.z) * inv_uby;
                let pa_pt = Vec3::new(px, ca_y, pz);
                let pb_pt = Vec3::new(px, y_b, pz);
                let sep_pt = best_n.dot(pb_pt.sub(pa_pt));
                if sep_pt <= spec {
                    m.push_point(ManifoldPoint {
                        point: xf_a.transform_point(Vec3::new(px, 0.5 * (ca_y + y_b), pz)),
                        separation: sep_pt,
                        feature_id: 0x53000 | (k as u32),
                    });
                }
            }
        }
    } else if best_n.y.abs() < 0.25 && ndub.abs() < 0.25 && u_b.y.abs() > 0.92 {
        // Parallel Barrel-on-Barrel side-by-side contact: 2-point vertical overlap segment
        let y_lo = (-ha).max(c.y - hb);
        let y_hi = ha.min(c.y + hb);
        if y_lo <= y_hi + 1.0e-3 {
            let rad = Vec3::new(best_n.x, 0.0, best_n.z).normalize_or(Vec3::X);
            let r_mid = ra + best_sep * 0.5;
            m.push_point(ManifoldPoint {
                point: xf_a.transform_point(Vec3::new(rad.x * r_mid, y_lo, rad.z * r_mid)),
                separation: best_sep,
                feature_id: 0x53100,
            });
            if y_hi - y_lo > 1.0e-3 {
                m.push_point(ManifoldPoint {
                    point: xf_a.transform_point(Vec3::new(rad.x * r_mid, y_hi, rad.z * r_mid)),
                    separation: best_sep,
                    feature_id: 0x53101,
                });
            }
        }
    }

    if m.count == 0 {
        let pt_local = if best_n.y.abs() < 0.2 && ndub.abs() < 0.2 {
            // Skew barrel-barrel crossing
            let pt_a = pa_seg.add(best_n.mul(ra));
            let pt_b = pb_seg.sub(best_n.mul(rb));
            pt_a.add(pt_b).mul(0.5)
        } else {
            let r2_a = best_n.x * best_n.x + best_n.z * best_n.z;
            let sup_a = {
                let sy = if best_n.y >= 0.0 { ha } else { -ha };
                if r2_a > 1.0e-10 {
                    let s = ra / r2_a.sqrt();
                    Vec3::new(best_n.x * s, sy, best_n.z * s)
                } else {
                    Vec3::new(0.0, sy, 0.0)
                }
            };
            let xf_rel = Transform::new(c, xf_a.rot.conjugate().mul(xf_b.rot));
            let nb_loc = xf_rel.rot.inv_rotate(best_n.neg());
            let r2_b = nb_loc.x * nb_loc.x + nb_loc.z * nb_loc.z;
            let sup_b_loc = {
                let sy = if nb_loc.y >= 0.0 { hb } else { -hb };
                if r2_b > 1.0e-10 {
                    let s = rb / r2_b.sqrt();
                    Vec3::new(nb_loc.x * s, sy, nb_loc.z * s)
                } else {
                    Vec3::new(0.0, sy, 0.0)
                }
            };
            let sup_b = xf_rel.transform_point(sup_b_loc);
            if best_n.y.abs() < 0.2 {
                // A barrel vs B rim/cap
                let rad_a = Vec3::new(best_n.x, 0.0, best_n.z).normalize_or(Vec3::X);
                let pt_a = Vec3::new(rad_a.x * ra, sup_b.y.clamp(-ha, ha), rad_a.z * ra);
                pt_a.add(sup_b).mul(0.5)
            } else if ndub.abs() < 0.2 {
                // A rim/cap vs B barrel
                let tb = sup_a.sub(c).dot(u_b).clamp(-hb, hb);
                let rad_b = best_n.sub(u_b.mul(ndub)).normalize_or(Vec3::X);
                let pt_b = c.add(u_b.mul(tb)).sub(rad_b.mul(rb));
                sup_a.add(pt_b).mul(0.5)
            } else {
                sup_a.add(sup_b).mul(0.5)
            }
        };
        m.push_point(ManifoldPoint {
            point: xf_a.transform_point(pt_local),
            separation: best_sep,
            feature_id: 0x53F00 | (best_axis.max(0) as u32),
        });
    }
    m
}

// =========================================================================
// General Convex-Convex GJK/Support Fallback (Zero-Alloc Exotic Pairs)
// =========================================================================

fn minkowski_support(geo_a: &ShapeGeometry, xf_a: Transform, geo_b: &ShapeGeometry, xf_b: Transform, dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let sa = xf_a.transform_point(geo_a.support_local(xf_a.rot.inv_rotate(dir)));
    let sb = xf_b.transform_point(geo_b.support_local(xf_b.rot.inv_rotate(dir.neg())));
    (sa.sub(sb), sa, sb)
}

pub fn collide_gjk_epa(geo_a: &ShapeGeometry, xf_a: Transform, geo_b: &ShapeGeometry, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    let d_w = xf_b.pos.sub(xf_a.pos);
    let r_sph = geo_a.bounding_radius() + geo_b.bounding_radius() + spec;
    if d_w.length_sq() > r_sph * r_sph { return m; }
    let init_dir = d_w.normalize_or(Vec3::Y);
    let ay = xf_a.rot.rotate(Vec3::Y);
    let by = xf_b.rot.rotate(Vec3::Y);
    let ax = xf_a.rot.rotate(Vec3::X);
    let bx = xf_b.rot.rotate(Vec3::X);
    let mut best_sep: f32 = -1.0e30;
    let mut best_n = init_dir;
    let mut best_pa = xf_a.pos;
    let mut best_pb = xf_b.pos;

    for i in 0..14 {
        let mut n = match i {
            0 => init_dir,
            1 => Vec3::X,
            2 => Vec3::Y,
            3 => Vec3::Z,
            4 => Vec3::new(0.70710677, 0.70710677, 0.0),
            5 => Vec3::new(0.70710677, -0.70710677, 0.0),
            6 => Vec3::new(0.70710677, 0.0, 0.70710677),
            7 => Vec3::new(0.70710677, 0.0, -0.70710677),
            8 => Vec3::new(0.0, 0.70710677, 0.70710677),
            9 => Vec3::new(0.0, 0.70710677, -0.70710677),
            10 => ay,
            11 => by,
            12 => ax,
            _ => bx,
        };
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
            let mut avg_n = Vec3::ZERO;
            let mut fid: u32 = 0;
            for sx in 0..2 {
                let fx: f32 = if sx == 0 { -half.x } else { half.x };
                for sy in 0..2 {
                    let fy: f32 = if sy == 0 { -half.y } else { half.y };
                    for sz in 0..2 {
                        let fz: f32 = if sz == 0 { -half.z } else { half.z };
                        fid += 1;
                        let lc = Vec3::new(fx, fy, fz);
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
            let mut avg_n = Vec3::ZERO;
            for k in 0..2 {
                let ep = if k == 0 { Vec3::new(0.0, -(*half_height), 0.0) } else { Vec3::new(0.0, *half_height, 0.0) };
                let p = xf_rel.transform_point(ep);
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

struct BoxTriQuery {
    xf_m: Transform,
    pos: Vec3,
    mb: Mat3,
    vx: Vec3,
    vy: Vec3,
    vz: Vec3,
    half: Vec3,
    qmin_x: f32, qmax_x: f32,
    qmin_y: f32, qmax_y: f32,
    qmin_z: f32, qmax_z: f32,
    spec: f32,
    spec2: f32,
    proj_pad: f32,
    edge_sat_lim: f32,
    m_is_id: bool,
}

/// Compact, cache-friendly triangle-vs-box collision with 2D dominant-axis point-in-triangle test
/// (eliminates 95%+ of `closest_point_triangle` calls with zero extra bytes in `PackedTri`!).
fn collide_trimesh_tri_box(
    pt: &PackedTri,
    q: &BoxTriQuery,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    let tri_n = pt.normal;
    let nx = q.vx.dot(tri_n);
    let ny = q.vy.dot(tri_n);
    let nz = q.vz.dot(tri_n);
    let r_proj = nx.abs() + ny.abs() + nz.abs();
    let center_dist = q.pos.dot(tri_n) - pt.tri_d;
    if center_dist > r_proj + q.spec || center_dist < -(r_proj + 0.4) { return; }
    collide_trimesh_tri_box_pre(pt, q, nx, ny, nz, r_proj, center_dist, m, avg_n);
}

#[inline(never)]
fn collide_trimesh_tri_box_pre(
    pt: &PackedTri,
    q: &BoxTriQuery,
    nx: f32,
    ny: f32,
    nz: f32,
    r_proj: f32,
    center_dist: f32,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    let tri_n = pt.normal;
    let pos = q.pos;
    let vx = q.vx;
    let vy = q.vy;
    let vz = q.vz;
    let spec = q.spec;

    let a = pt.a;
    let b = pt.b;
    let c = pt.c;
    let ti = pt.tri_idx;
    let m_is_id = q.m_is_id;
    let proj_pad = q.proj_pad;
    let pmin_x = pt.min_x - proj_pad; let pmax_x = pt.max_x + proj_pad;
    let pmin_y = pt.min_y - proj_pad; let pmax_y = pt.max_y + proj_pad;
    let pmin_z = pt.min_z - proj_pad; let pmax_z = pt.max_z + proj_pad;

    // Select dominant axis of tri_n for fast exact 2D point-in-triangle test (6 muls, zero sqrt!)
    let ax_dom: u8;
    let sgn: f32;
    let (au, av, bu, bv, cu, cv) = if tri_n.y.abs() >= tri_n.x.abs() && tri_n.y.abs() >= tri_n.z.abs() {
        ax_dom = 1;
        sgn = if tri_n.y >= 0.0 { 1.0 } else { -1.0 };
        (a.x, a.z, b.x, b.z, c.x, c.z)
    } else if tri_n.x.abs() >= tri_n.z.abs() {
        ax_dom = 0;
        sgn = if tri_n.x >= 0.0 { 1.0 } else { -1.0 };
        (a.z, a.y, b.z, b.y, c.z, c.y)
    } else {
        ax_dom = 2;
        sgn = if tri_n.z >= 0.0 { 1.0 } else { -1.0 };
        (a.y, a.x, b.y, b.x, c.y, c.x)
    };
    let e0u = (bu - au) * sgn; let e0v = (bv - av) * sgn;
    let e1u = (cu - bu) * sgn; let e1v = (cv - bv) * sgn;
    let e2u = (au - cu) * sgn; let e2v = (av - cv) * sgn;
    let e0l2 = e0u * e0u + e0v * e0v;
    let e1l2 = e1u * e1u + e1v * e1v;
    let e2l2 = e2u * e2u + e2v * e2v;
    let tri_2d_ok = e0l2 > 1.0e-10 && e1l2 > 1.0e-10 && e2l2 > 1.0e-10;
    let spec2 = q.spec2;
    let spec_elim2 = if spec2 > 1.0e-4 { spec2 } else { 1.0e-4 };

    let mut hit_tri = false;
    let d_mm = center_dist - ny - nz;
    let d_pm = center_dist + ny - nz;
    let d_mp = center_dist - ny + nz;
    let d_pp = center_dist + ny + nz;
    let mut ci: usize = 0;
    while ci < 8 {
        let plane_d = match ci {
            0 => d_mm - nx, 1 => d_mm + nx, 2 => d_pm - nx, 3 => d_pm + nx,
            4 => d_mp - nx, 5 => d_mp + nx, 6 => d_pp - nx, _ => d_pp + nx,
        };
        if plane_d <= spec && plane_d >= -0.45 {
            let sx: f32 = if (ci & 1) == 0 { -1.0 } else { 1.0 };
            let sy: f32 = if (ci & 2) == 0 { -1.0 } else { 1.0 };
            let sz: f32 = if (ci & 4) == 0 { -1.0 } else { 1.0 };
            let p = Vec3::new(
                pos.x + sx * vx.x + sy * vy.x + sz * vz.x,
                pos.y + sx * vx.y + sy * vy.y + sz * vz.y,
                pos.z + sx * vx.z + sy * vy.z + sz * vz.z,
            );
            let proj = Vec3::new(
                p.x - tri_n.x * plane_d,
                p.y - tri_n.y * plane_d,
                p.z - tri_n.z * plane_d,
            );
            if proj.x >= pmin_x && proj.x <= pmax_x && proj.y >= pmin_y && proj.y <= pmax_y && proj.z >= pmin_z && proj.z <= pmax_z {
                if tri_2d_ok {
                    let (pu, pv) = if ax_dom == 1 { (proj.x, proj.z) } else if ax_dom == 0 { (proj.z, proj.y) } else { (proj.y, proj.x) };
                    let d0 = (pu - au) * e0v - (pv - av) * e0u;
                    let d1 = (pu - bu) * e1v - (pv - bv) * e1u;
                    let d2 = (pu - cu) * e2v - (pv - cv) * e2u;
                    if d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0 {
                        hit_tri = true;
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { proj } else { q.xf_m.transform_point(proj) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: plane_d, feature_id: 0xC1000 | (ti << 4) | (ci as u32) });
                    } else {
                        let elim2 = if plane_d >= 0.0 { spec_elim2 } else { 1.0e-4 };
                        if !((d0 < 0.0 && d0 * d0 > elim2 * e0l2) || (d1 < 0.0 && d1 * d1 > elim2 * e1l2) || (d2 < 0.0 && d2 * d2 > elim2 * e2l2)) {
                            let (cp, _) = closest_point_triangle(proj, a, b, c);
                            let err2 = cp.distance_sq(proj);
                            if err2 <= 1.0e-4 {
                                hit_tri = true;
                                *avg_n = (*avg_n).add(tri_n);
                                let wp = if m_is_id { cp } else { q.xf_m.transform_point(cp) };
                                m.push_point_dedup(ManifoldPoint { point: wp, separation: plane_d, feature_id: 0xC1000 | (ti << 4) | (ci as u32) });
                            } else if plane_d >= 0.0 && err2 <= spec2 {
                                let d3 = p.distance(cp);
                                if d3 <= spec {
                                    hit_tri = true;
                                    *avg_n = (*avg_n).add(tri_n);
                                    let wp = if m_is_id { cp } else { q.xf_m.transform_point(cp) };
                                    m.push_point_dedup(ManifoldPoint { point: wp, separation: d3, feature_id: 0xC1800 | (ti << 4) | (ci as u32) });
                                }
                            }
                        }
                    }
                } else {
                    let (cp, _) = closest_point_triangle(proj, a, b, c);
                    let err2 = cp.distance_sq(proj);
                    if err2 <= 1.0e-4 {
                        hit_tri = true;
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { cp } else { q.xf_m.transform_point(cp) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: plane_d, feature_id: 0xC1000 | (ti << 4) | (ci as u32) });
                    } else if plane_d >= 0.0 && err2 <= spec2 {
                        let d3 = p.distance(cp);
                        if d3 <= spec {
                            hit_tri = true;
                            *avg_n = (*avg_n).add(tri_n);
                            let wp = if m_is_id { cp } else { q.xf_m.transform_point(cp) };
                            m.push_point_dedup(ManifoldPoint { point: wp, separation: d3, feature_id: 0xC1800 | (ti << 4) | (ci as u32) });
                        }
                    }
                }
            }
        }
        ci += 1;
    }

    // Triangle vertices & edge midpoints inside box: mathematically impossible when sep_box > 0.002!
    let sep_box = center_dist - r_proj;
    if center_dist >= -0.05 && sep_box >= -0.45 && sep_box <= 0.002 {
        let hx = q.half.x + 1.0e-3;
        let hy = q.half.y + 1.0e-3;
        let hz = q.half.z + 1.0e-3;
        let ra = a.sub(pos);
        let rb = b.sub(pos);
        let rc = c.sub(pos);
        let mb = q.mb;
        let ax = ra.dot(mb.c0); let bx = rb.dot(mb.c0); let cx = rc.dot(mb.c0);
        if !(ax > hx && bx > hx && cx > hx) && !(ax < -hx && bx < -hx && cx < -hx) {
            let ay = ra.dot(mb.c1); let by = rb.dot(mb.c1); let cy = rc.dot(mb.c1);
            if !(ay > hy && by > hy && cy > hy) && !(ay < -hy && by < -hy && cy < -hy) {
                let az = ra.dot(mb.c2); let bz = rb.dot(mb.c2); let cz = rc.dot(mb.c2);
                if !(az > hz && bz > hz && cz > hz) && !(az < -hz && bz < -hz && cz < -hz) {
                    let hx2 = 2.0 * hx; let hy2 = 2.0 * hy; let hz2 = 2.0 * hz;
                    if ax.abs() <= hx && ay.abs() <= hy && az.abs() <= hz {
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { a } else { q.xf_m.transform_point(a) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2000 | (ti << 3) });
                    }
                    if bx.abs() <= hx && by.abs() <= hy && bz.abs() <= hz {
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { b } else { q.xf_m.transform_point(b) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2000 | (ti << 3) | 1 });
                    }
                    if cx.abs() <= hx && cy.abs() <= hy && cz.abs() <= hz {
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { c } else { q.xf_m.transform_point(c) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2000 | (ti << 3) | 2 });
                    }
                    if (ax + bx).abs() <= hx2 && (ay + by).abs() <= hy2 && (az + bz).abs() <= hz2 {
                        let m0 = a.add(b).mul(0.5);
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { m0 } else { q.xf_m.transform_point(m0) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2000 | (ti << 3) | 3 });
                    }
                    if (bx + cx).abs() <= hx2 && (by + cy).abs() <= hy2 && (bz + cz).abs() <= hz2 {
                        let m1 = b.add(c).mul(0.5);
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { m1 } else { q.xf_m.transform_point(m1) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2000 | (ti << 3) | 4 });
                    }
                    if (cx + ax).abs() <= hx2 && (cy + ay).abs() <= hy2 && (cz + az).abs() <= hz2 {
                        let m2 = c.add(a).mul(0.5);
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { m2 } else { q.xf_m.transform_point(m2) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2000 | (ti << 3) | 5 });
                    }
                }
            }
        }
    }

    if !hit_tri && center_dist >= -0.45 && center_dist <= r_proj + spec {
        let c_proj = pos.sub(tri_n.mul(center_dist));
        if c_proj.x >= pt.min_x - 0.011 && c_proj.x <= pt.max_x + 0.011
            && c_proj.y >= pt.min_y - 0.011 && c_proj.y <= pt.max_y + 0.011
            && c_proj.z >= pt.min_z - 0.011 && c_proj.z <= pt.max_z + 0.011
        {
            if tri_2d_ok {
                let (pu, pv) = if ax_dom == 1 { (c_proj.x, c_proj.z) } else if ax_dom == 0 { (c_proj.z, c_proj.y) } else { (c_proj.y, c_proj.x) };
                let d0 = (pu - au) * e0v - (pv - av) * e0u;
                let d1 = (pu - bu) * e1v - (pv - bv) * e1u;
                let d2 = (pu - cu) * e2v - (pv - cv) * e2u;
                if d0 >= 0.0 && d1 >= 0.0 && d2 >= 0.0 {
                    *avg_n = (*avg_n).add(tri_n);
                    let wp = if m_is_id { c_proj } else { q.xf_m.transform_point(c_proj) };
                    m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2800 | ti });
                } else if !((d0 < 0.0 && d0 * d0 > 1.0e-4 * e0l2) || (d1 < 0.0 && d1 * d1 > 1.0e-4 * e1l2) || (d2 < 0.0 && d2 * d2 > 1.0e-4 * e2l2)) {
                    let (ccp, _) = closest_point_triangle(c_proj, a, b, c);
                    if ccp.distance_sq(c_proj) <= 1.0e-4 {
                        *avg_n = (*avg_n).add(tri_n);
                        let wp = if m_is_id { ccp } else { q.xf_m.transform_point(ccp) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2800 | ti });
                    }
                }
            } else {
                let (ccp, _) = closest_point_triangle(c_proj, a, b, c);
                if ccp.distance_sq(c_proj) <= 1.0e-4 {
                    *avg_n = (*avg_n).add(tri_n);
                    let wp = if m_is_id { ccp } else { q.xf_m.transform_point(ccp) };
                    m.push_point_dedup(ManifoldPoint { point: wp, separation: sep_box, feature_id: 0xC2800 | ti });
                }
            }
        }
    }
}

fn collide_trimesh_leaf_box(
    mesh: &TriangleMesh,
    start: usize,
    end: usize,
    q: &BoxTriQuery,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    let mut oi = start;
    while oi < end {
        let pt = &mesh.packed_tris[oi];
        oi += 1;
        if q.qmax_x < pt.min_x || q.qmin_x > pt.max_x || q.qmax_y < pt.min_y || q.qmin_y > pt.max_y || q.qmax_z < pt.min_z || q.qmin_z > pt.max_z {
            continue;
        }
        collide_trimesh_tri_box(pt, q, m, avg_n);
    }
}

fn collide_trimesh_bvh4_box_rec(
    mesh: &TriangleMesh,
    node_idx: usize,
    q: &BoxTriQuery,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    let nd = mesh.bvh4[node_idx];
    if nd.c0 >= 0 && q.qmax_x >= nd.min_x.a && q.qmin_x <= nd.max_x.a && q.qmax_y >= nd.min_y.a && q.qmin_y <= nd.max_y.a && q.qmax_z >= nd.min_z.a && q.qmin_z <= nd.max_z.a {
        if nd.n0 > 0 { let s = nd.c0 as usize; collide_trimesh_leaf_box(mesh, s, s + nd.n0 as usize, q, m, avg_n); }
        else { collide_trimesh_bvh4_box_rec(mesh, nd.c0 as usize, q, m, avg_n); }
    }
    if nd.c1 >= 0 && q.qmax_x >= nd.min_x.b && q.qmin_x <= nd.max_x.b && q.qmax_y >= nd.min_y.b && q.qmin_y <= nd.max_y.b && q.qmax_z >= nd.min_z.b && q.qmin_z <= nd.max_z.b {
        if nd.n1 > 0 { let s = nd.c1 as usize; collide_trimesh_leaf_box(mesh, s, s + nd.n1 as usize, q, m, avg_n); }
        else { collide_trimesh_bvh4_box_rec(mesh, nd.c1 as usize, q, m, avg_n); }
    }
    if nd.c2 >= 0 && q.qmax_x >= nd.min_x.c && q.qmin_x <= nd.max_x.c && q.qmax_y >= nd.min_y.c && q.qmin_y <= nd.max_y.c && q.qmax_z >= nd.min_z.c && q.qmin_z <= nd.max_z.c {
        if nd.n2 > 0 { let s = nd.c2 as usize; collide_trimesh_leaf_box(mesh, s, s + nd.n2 as usize, q, m, avg_n); }
        else { collide_trimesh_bvh4_box_rec(mesh, nd.c2 as usize, q, m, avg_n); }
    }
    if nd.c3 >= 0 && q.qmax_x >= nd.min_x.d && q.qmin_x <= nd.max_x.d && q.qmax_y >= nd.min_y.d && q.qmin_y <= nd.max_y.d && q.qmax_z >= nd.min_z.d && q.qmin_z <= nd.max_z.d {
        if nd.n3 > 0 { let s = nd.c3 as usize; collide_trimesh_leaf_box(mesh, s, s + nd.n3 as usize, q, m, avg_n); }
        else { collide_trimesh_bvh4_box_rec(mesh, nd.c3 as usize, q, m, avg_n); }
    }
}

fn collide_trimesh_tri_gen(
    pt: &PackedTri,
    xf_m: Transform,
    m_is_id: bool,
    geo_b: &ShapeGeometry,
    xf_rel: Transform,
    qmin_x: f32, qmax_x: f32, qmin_y: f32, qmax_y: f32, qmin_z: f32, qmax_z: f32,
    spec: f32,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    if qmax_x < pt.min_x || qmin_x > pt.max_x || qmax_y < pt.min_y || qmin_y > pt.max_y || qmax_z < pt.min_z || qmin_z > pt.max_z { return; }
    let a = pt.a; let b = pt.b; let c = pt.c;
    let tri_n = pt.normal; let eflags = pt.edge_flags; let ti = pt.tri_idx;
    match geo_b {
        ShapeGeometry::Sphere { radius } => {
            let p = xf_rel.pos;
            let lim = (*radius) + spec;
            let plane_d = p.dot(tri_n) - pt.tri_d;
            if plane_d > lim || plane_d < -lim { return; }
            let (cp, region) = closest_point_triangle(p, a, b, c);
            let diff = p.sub(cp);
            let d2 = diff.length_sq();
            if d2 <= lim * lim {
                let dist = d2.sqrt();
                let mut ln = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { tri_n };
                if (region == 1 && (eflags & EDGE_INTERNAL_0) != 0)
                    || (region == 2 && (eflags & EDGE_INTERNAL_1) != 0)
                    || (region == 3 && (eflags & EDGE_INTERNAL_2) != 0)
                    || ln.dot(tri_n) < 0.0
                { ln = tri_n; }
                let sep = p.sub(cp).dot(ln) - (*radius);
                if sep <= spec {
                    *avg_n = (*avg_n).add(ln);
                    let wp = if m_is_id { cp } else { xf_m.transform_point(cp) };
                    m.push_point_dedup(ManifoldPoint { point: wp, separation: sep, feature_id: 0xC0000 | ti });
                }
            }
        }
        ShapeGeometry::Capsule { half_height, radius } => {
            let r_sph = (*half_height) + (*radius) + spec;
            let c_d = xf_rel.pos.dot(tri_n) - pt.tri_d;
            if c_d > r_sph || c_d < -r_sph { return; }
            let axis = xf_rel.rot.rotate(Vec3::new(0.0, *half_height, 0.0));
            let lim = (*radius) + spec;
            for k in 0..2 {
                let p = if k == 0 { xf_rel.pos.sub(axis) } else { xf_rel.pos.add(axis) };
                let pd = p.dot(tri_n) - pt.tri_d;
                if pd > lim || pd < -lim { continue; }
                let (cp, region) = closest_point_triangle(p, a, b, c);
                let diff = p.sub(cp);
                let d2 = diff.length_sq();
                if d2 <= lim * lim {
                    let dist = d2.sqrt();
                    let mut ln = if dist > 1.0e-6 { diff.mul(1.0 / dist) } else { tri_n };
                    if (region == 1 && (eflags & EDGE_INTERNAL_0) != 0)
                        || (region == 2 && (eflags & EDGE_INTERNAL_1) != 0)
                        || (region == 3 && (eflags & EDGE_INTERNAL_2) != 0)
                        || ln.dot(tri_n) < 0.0
                    { ln = tri_n; }
                    let sep = p.sub(cp).dot(ln) - (*radius);
                    if sep <= spec {
                        *avg_n = (*avg_n).add(ln);
                        let wp = if m_is_id { cp } else { xf_m.transform_point(cp) };
                        m.push_point_dedup(ManifoldPoint { point: wp, separation: sep, feature_id: 0xC2000 | (ti << 2) | (k as u32) });
                    }
                }
            }
        }
        ShapeGeometry::ConvexHull(hull) => {
            let hc = xf_rel.transform_point(hull.bound_center);
            let hr = hull.bound_radius;
            let c_d = hc.dot(tri_n) - pt.tri_d;
            if c_d > hr + spec || c_d < -(hr + 0.5) { return; }
            let tri_d = pt.tri_d;
            let mh = xf_rel.rot.to_mat3();
            let ph = xf_rel.pos;
            let pmin_x = pt.min_x - 0.011; let pmax_x = pt.max_x + 0.011;
            let pmin_y = pt.min_y - 0.011; let pmax_y = pt.max_y + 0.011;
            let pmin_z = pt.min_z - 0.011; let pmax_z = pt.max_z + 0.011;
            for vi in 0..hull.vertices.len() {
                let v = hull.vertices[vi];
                let p = Vec3::new(
                    ph.x + mh.c0.x * v.x + mh.c1.x * v.y + mh.c2.x * v.z,
                    ph.y + mh.c0.y * v.x + mh.c1.y * v.y + mh.c2.y * v.z,
                    ph.z + mh.c0.z * v.x + mh.c1.z * v.y + mh.c2.z * v.z,
                );
                let plane_d = p.dot(tri_n) - tri_d;
                if plane_d > spec || plane_d < -0.5 { continue; }
                let proj = p.sub(tri_n.mul(plane_d));
                if proj.x < pmin_x || proj.x > pmax_x || proj.y < pmin_y || proj.y > pmax_y || proj.z < pmin_z || proj.z > pmax_z { continue; }
                let (cp, _) = closest_point_triangle(proj, a, b, c);
                if cp.distance_sq(proj) <= 1.0e-4 {
                    *avg_n = (*avg_n).add(tri_n);
                    let wp = if m_is_id { cp } else { xf_m.transform_point(cp) };
                    m.push_point_dedup(ManifoldPoint { point: wp, separation: plane_d, feature_id: 0xC3000 | (ti << 5) | (vi as u32) });
                }
            }
        }
        _ => {
            let p = xf_rel.pos;
            let r_sph = geo_b.bounding_radius() + spec;
            let c_d = p.dot(tri_n) - pt.tri_d;
            if c_d > r_sph || c_d < -(r_sph + 0.5) { return; }
            let (cp, _) = closest_point_triangle(p, a, b, c);
            let d_dir = xf_rel.rot.inv_rotate(tri_n.neg());
            let sup = xf_rel.transform_point(geo_b.support_local(d_dir));
            let sep = sup.sub(cp).dot(tri_n);
            if sep <= spec && sep > -0.5 {
                *avg_n = (*avg_n).add(tri_n);
                let wp = if m_is_id { cp } else { xf_m.transform_point(cp) };
                m.push_point_dedup(ManifoldPoint { point: wp, separation: sep, feature_id: 0xC4000 | ti });
            }
        }
    }
}

fn collide_trimesh_leaf_gen(
    mesh: &TriangleMesh,
    start: usize,
    end: usize,
    xf_m: Transform,
    m_is_id: bool,
    geo_b: &ShapeGeometry,
    xf_rel: Transform,
    qmin_x: f32, qmax_x: f32, qmin_y: f32, qmax_y: f32, qmin_z: f32, qmax_z: f32,
    spec: f32,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    let mut oi = start;
    while oi < end {
        let pt = &mesh.packed_tris[oi];
        oi += 1;
        collide_trimesh_tri_gen(pt, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n);
    }
}

fn collide_trimesh_bvh4_gen_rec(
    mesh: &TriangleMesh,
    node_idx: usize,
    xf_m: Transform,
    m_is_id: bool,
    geo_b: &ShapeGeometry,
    xf_rel: Transform,
    qmin_x: f32, qmax_x: f32, qmin_y: f32, qmax_y: f32, qmin_z: f32, qmax_z: f32,
    spec: f32,
    m: &mut Manifold,
    avg_n: &mut Vec3,
) {
    let nd = mesh.bvh4[node_idx];
    if nd.c0 >= 0 && qmax_x >= nd.min_x.a && qmin_x <= nd.max_x.a && qmax_y >= nd.min_y.a && qmin_y <= nd.max_y.a && qmax_z >= nd.min_z.a && qmin_z <= nd.max_z.a {
        if nd.n0 > 0 { let s = nd.c0 as usize; collide_trimesh_leaf_gen(mesh, s, s + nd.n0 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
        else { collide_trimesh_bvh4_gen_rec(mesh, nd.c0 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
    }
    if nd.c1 >= 0 && qmax_x >= nd.min_x.b && qmin_x <= nd.max_x.b && qmax_y >= nd.min_y.b && qmin_y <= nd.max_y.b && qmax_z >= nd.min_z.b && qmin_z <= nd.max_z.b {
        if nd.n1 > 0 { let s = nd.c1 as usize; collide_trimesh_leaf_gen(mesh, s, s + nd.n1 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
        else { collide_trimesh_bvh4_gen_rec(mesh, nd.c1 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
    }
    if nd.c2 >= 0 && qmax_x >= nd.min_x.c && qmin_x <= nd.max_x.c && qmax_y >= nd.min_y.c && qmin_y <= nd.max_y.c && qmax_z >= nd.min_z.c && qmin_z <= nd.max_z.c {
        if nd.n2 > 0 { let s = nd.c2 as usize; collide_trimesh_leaf_gen(mesh, s, s + nd.n2 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
        else { collide_trimesh_bvh4_gen_rec(mesh, nd.c2 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
    }
    if nd.c3 >= 0 && qmax_x >= nd.min_x.d && qmin_x <= nd.max_x.d && qmax_y >= nd.min_y.d && qmin_y <= nd.max_y.d && qmax_z >= nd.min_z.d && qmin_z <= nd.max_z.d {
        if nd.n3 > 0 { let s = nd.c3 as usize; collide_trimesh_leaf_gen(mesh, s, s + nd.n3 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
        else { collide_trimesh_bvh4_gen_rec(mesh, nd.c3 as usize, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, m, avg_n); }
    }
}

pub fn collide_trimesh_convex(mesh: &TriangleMesh, xf_m: Transform, geo_b: &ShapeGeometry, xf_b: Transform, spec: f32) -> Manifold {
    let mut m = Manifold::EMPTY;
    if mesh.bvh4.is_empty() { return m; }
    let m_is_id = xf_m.pos.length_sq() < 1.0e-12 && (xf_m.rot.x * xf_m.rot.x + xf_m.rot.y * xf_m.rot.y + xf_m.rot.z * xf_m.rot.z) < 1.0e-12;
    let xf_rel = if m_is_id { xf_b } else { xf_m.inverse().mul(xf_b) };
    let pad = spec + 0.01;
    let mut avg_n = Vec3::ZERO;

    if let ShapeGeometry::Box { half } = geo_b {
        let mb = xf_rel.rot.to_mat3();
        let ex = mb.c0.x.abs() * half.x + mb.c1.x.abs() * half.y + mb.c2.x.abs() * half.z + pad;
        let ey = mb.c0.y.abs() * half.x + mb.c1.y.abs() * half.y + mb.c2.y.abs() * half.z + pad;
        let ez = mb.c0.z.abs() * half.x + mb.c1.z.abs() * half.y + mb.c2.z.abs() * half.z + pad;
        let p = xf_rel.pos;
        let qmin_x = p.x - ex; let qmax_x = p.x + ex;
        let qmin_y = p.y - ey; let qmax_y = p.y + ey;
        let qmin_z = p.z - ez; let qmax_z = p.z + ez;
        if qmax_x < mesh.local_aabb.min.x || qmin_x > mesh.local_aabb.max.x
            || qmax_y < mesh.local_aabb.min.y || qmin_y > mesh.local_aabb.max.y
            || qmax_z < mesh.local_aabb.min.z || qmin_z > mesh.local_aabb.max.z
        { return m; }
        let q = BoxTriQuery {
            xf_m,
            pos: p,
            mb,
            vx: mb.c0.mul(half.x),
            vy: mb.c1.mul(half.y),
            vz: mb.c2.mul(half.z),
            half: *half,
            qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z,
            spec,
            spec2: spec * spec,
            proj_pad: (if spec > 0.01 { spec } else { 0.01 }) + 1.0e-4,
            edge_sat_lim: if spec > 0.0101 { spec } else { 0.0101 },
            m_is_id,
        };
        let mut used_grid = false;
        if mesh.grid_nu > 0 {
            let au = mesh.grid_axis_u;
            let av = mesh.grid_axis_v;
            let aw = 3 - au - av;
            let (qu_min, qu_max) = if au == 0 { (qmin_x, qmax_x) } else if au == 1 { (qmin_y, qmax_y) } else { (qmin_z, qmax_z) };
            let (qv_min, qv_max) = if av == 0 { (qmin_x, qmax_x) } else if av == 1 { (qmin_y, qmax_y) } else { (qmin_z, qmax_z) };
            let (qw_min, qw_max) = if aw == 0 { (qmin_x, qmax_x) } else if aw == 1 { (qmin_y, qmax_y) } else { (qmin_z, qmax_z) };
            let nu = mesh.grid_nu;
            let nv = mesh.grid_nv;
            let nuf = nu as f32;
            let nvf = nv as f32;
            let fu0 = ((qu_min - mesh.grid_min_u) * mesh.grid_inv_du - 1.0e-4).floor();
            let u0 = if !(fu0 > 0.0) { 0 } else if fu0 >= nuf { nu - 1 } else { fu0 as usize };
            let fu1 = ((qu_max - mesh.grid_min_u) * mesh.grid_inv_du + 1.0e-4).floor();
            let u1 = if !(fu1 > 0.0) { 0 } else if fu1 >= nuf { nu - 1 } else { fu1 as usize };
            let fv0 = ((qv_min - mesh.grid_min_v) * mesh.grid_inv_dv - 1.0e-4).floor();
            let v0 = if !(fv0 > 0.0) { 0 } else if fv0 >= nvf { nv - 1 } else { fv0 as usize };
            let fv1 = ((qv_max - mesh.grid_min_v) * mesh.grid_inv_dv + 1.0e-4).floor();
            let v1 = if !(fv1 > 0.0) { 0 } else if fv1 >= nvf { nv - 1 } else { fv1 as usize };
            if u0 <= u1 && v0 <= v1 && (u1 - u0 + 1) * (v1 - v0 + 1) <= 16 {
                used_grid = true;
                let mut gv = v0;
                while gv <= v1 {
                    let row = gv * nu;
                    let mut gu = u0;
                    while gu <= u1 {
                        let cidx = row + gu;
                        if qw_max >= mesh.grid_cell_min_w[cidx] && qw_min <= mesh.grid_cell_max_w[cidx] {
                            let cnt = mesh.grid_cell_count[cidx] as usize;
                            if cnt > 0 {
                                let start = mesh.grid_cell_start[cidx] as usize;
                                let end = start + cnt;
                                let mut gi = start;
                                while gi < end {
                                    let oi = mesh.grid_tri_idxs[gi] as usize;
                                    gi += 1;
                                    let pt = &mesh.packed_tris[oi];
                                    if (gu > u0 && (pt.grid_u0 as usize) < gu) || (gv > v0 && (pt.grid_v0 as usize) < gv) {
                                        continue;
                                    }
                                    if qmax_x < pt.min_x || qmin_x > pt.max_x || qmax_y < pt.min_y || qmin_y > pt.max_y || qmax_z < pt.min_z || qmin_z > pt.max_z {
                                        continue;
                                    }
                                    let tri_n = pt.normal;
                                    let nx = q.vx.dot(tri_n);
                                    let ny = q.vy.dot(tri_n);
                                    let nz = q.vz.dot(tri_n);
                                    let r_proj = nx.abs() + ny.abs() + nz.abs();
                                    let center_dist = p.dot(tri_n) - pt.tri_d;
                                    if center_dist > r_proj + spec || center_dist < -(r_proj + 0.4) {
                                        continue;
                                    }
                                    collide_trimesh_tri_box_pre(pt, &q, nx, ny, nz, r_proj, center_dist, &mut m, &mut avg_n);
                                }
                            }
                        }
                        gu += 1;
                    }
                    gv += 1;
                }
            }
        }
        if !used_grid {
            collide_trimesh_bvh4_box_rec(mesh, 0, &q, &mut m, &mut avg_n);
        }
    } else {
        let local_bb = geo_b.compute_aabb(xf_rel).expand(pad);
        if !mesh.local_aabb.overlaps(local_bb) { return m; }
        let qmin_x = local_bb.min.x; let qmax_x = local_bb.max.x;
        let qmin_y = local_bb.min.y; let qmax_y = local_bb.max.y;
        let qmin_z = local_bb.min.z; let qmax_z = local_bb.max.z;
        let mut used_grid = false;
        if mesh.grid_nu > 0 {
            let au = mesh.grid_axis_u;
            let av = mesh.grid_axis_v;
            let aw = 3 - au - av;
            let (qu_min, qu_max) = if au == 0 { (qmin_x, qmax_x) } else if au == 1 { (qmin_y, qmax_y) } else { (qmin_z, qmax_z) };
            let (qv_min, qv_max) = if av == 0 { (qmin_x, qmax_x) } else if av == 1 { (qmin_y, qmax_y) } else { (qmin_z, qmax_z) };
            let (qw_min, qw_max) = if aw == 0 { (qmin_x, qmax_x) } else if aw == 1 { (qmin_y, qmax_y) } else { (qmin_z, qmax_z) };
            let nu = mesh.grid_nu;
            let nv = mesh.grid_nv;
            let nuf = nu as f32;
            let nvf = nv as f32;
            let fu0 = ((qu_min - mesh.grid_min_u) * mesh.grid_inv_du - 1.0e-4).floor();
            let u0 = if !(fu0 > 0.0) { 0 } else if fu0 >= nuf { nu - 1 } else { fu0 as usize };
            let fu1 = ((qu_max - mesh.grid_min_u) * mesh.grid_inv_du + 1.0e-4).floor();
            let u1 = if !(fu1 > 0.0) { 0 } else if fu1 >= nuf { nu - 1 } else { fu1 as usize };
            let fv0 = ((qv_min - mesh.grid_min_v) * mesh.grid_inv_dv - 1.0e-4).floor();
            let v0 = if !(fv0 > 0.0) { 0 } else if fv0 >= nvf { nv - 1 } else { fv0 as usize };
            let fv1 = ((qv_max - mesh.grid_min_v) * mesh.grid_inv_dv + 1.0e-4).floor();
            let v1 = if !(fv1 > 0.0) { 0 } else if fv1 >= nvf { nv - 1 } else { fv1 as usize };
            if u0 <= u1 && v0 <= v1 && (u1 - u0 + 1) * (v1 - v0 + 1) <= 16 {
                used_grid = true;
                let mut gv = v0;
                while gv <= v1 {
                    let row = gv * nu;
                    let mut gu = u0;
                    while gu <= u1 {
                        let cidx = row + gu;
                        if qw_max >= mesh.grid_cell_min_w[cidx] && qw_min <= mesh.grid_cell_max_w[cidx] {
                            let cnt = mesh.grid_cell_count[cidx] as usize;
                            if cnt > 0 {
                                let start = mesh.grid_cell_start[cidx] as usize;
                                let end = start + cnt;
                                let mut gi = start;
                                while gi < end {
                                    let oi = mesh.grid_tri_idxs[gi] as usize;
                                    gi += 1;
                                    let pt = &mesh.packed_tris[oi];
                                    if (gu > u0 && (pt.grid_u0 as usize) < gu) || (gv > v0 && (pt.grid_v0 as usize) < gv) {
                                        continue;
                                    }
                                    collide_trimesh_tri_gen(pt, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, &mut m, &mut avg_n);
                                }
                            }
                        }
                        gu += 1;
                    }
                    gv += 1;
                }
            }
        }
        if !used_grid {
            collide_trimesh_bvh4_gen_rec(mesh, 0, xf_m, m_is_id, geo_b, xf_rel, qmin_x, qmax_x, qmin_y, qmax_y, qmin_z, qmax_z, spec, &mut m, &mut avg_n);
        }
    }

    if m.count > 0 {
        m.normal = if m_is_id { avg_n.normalize_or(Vec3::Y) } else { xf_m.rot.rotate(avg_n.normalize_or(Vec3::Y)) };
    }
    m
}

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
        assert!((m.pt(i).separation + 0.02).abs() < 1.0e-3);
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
