// Clack3D — Full 3D collision shape suite, 3D Quickhull, BVH-welded TriangleMesh,
// O(1) HeightField, Baked Compounds, and exact mass/inertia tensor computation.

use crate::math::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MassData {
    pub mass: f32,
    pub center: Vec3,
    /// Principal / diagonal local inertia (around center of mass).
    pub inertia: Vec3,
}

impl MassData {
    pub const ZERO: MassData = MassData {
        mass: 0.0,
        center: Vec3::ZERO,
        inertia: Vec3::ZERO,
    };
}

/// Face of a convex hull (arbitrary vertex count — no 128-vertex Box3D cap).
#[derive(Clone, Debug)]
pub struct HullFace {
    pub normal: Vec3,
    pub d: f32,
    pub verts: Vec<u32>,
}

/// Packed 4-wide NEON vertex block (48 bytes contiguous, 1 Vec length -> zero cross-vec bounds checks!).
#[derive(Clone, Copy, Debug)]
pub struct HullVerts4 {
    pub x: F4,
    pub y: F4,
    pub z: F4,
}

/// Packed 4-wide NEON face block (64 bytes = 1 cache line, 1 Vec length -> zero cross-vec bounds checks!).
#[derive(Clone, Copy, Debug)]
pub struct HullFaces4 {
    pub nx: F4,
    pub ny: F4,
    pub nz: F4,
    pub d: F4,
}

#[derive(Clone, Debug)]
pub struct ConvexHull {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<HullFace>,
    pub edge_dirs: Vec<Vec3>,
    pub centroid: Vec3,
    pub local_aabb: Aabb,
    pub bounding_radius: f32,
    pub bound_center: Vec3,
    pub bound_radius: f32,
    pub face_centers: Vec<Vec3>,
    // Zero-allocation POD face & 4-wide SIMD vertex/face arrays (avoids HullFace Vec<u16> clone!)
    pub face_normals: Vec<Vec3>,
    pub face_ds: Vec<f32>,
    pub face_v_start: Vec<u32>,
    pub face_v_len: Vec<u8>,
    pub face_v_idx: Vec<u16>,
    pub vx4: Vec<F4>,
    pub vy4: Vec<F4>,
    pub vz4: Vec<F4>,
    pub fnx4: Vec<F4>,
    pub fny4: Vec<F4>,
    pub fnz4: Vec<F4>,
    pub fd4: Vec<F4>,
    pub v4: Vec<HullVerts4>,
    pub f4: Vec<HullFaces4>,
}

impl ConvexHull {
    /// Build a convex hull from an arbitrary 3D point cloud (incremental gift-wrap/Quickhull).
    pub fn from_points(raw: &[Vec3]) -> ConvexHull {
        // Deduplicate near-identical points.
        let mut pts: Vec<Vec3> = Vec::new();
        for i in 0..raw.len() {
            let p = raw[i];
            let mut dup = false;
            for j in 0..pts.len() {
                if p.distance_sq(pts[j]) < 1.0e-8 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                pts.push(p);
            }
        }
        if pts.len() < 4 {
            // Degenerate fallback: tiny box around points.
            let c = if pts.is_empty() { Vec3::ZERO } else { pts[0] };
            return ConvexHull::from_box(Vec3::splat(0.05)).translated(c);
        }

        // Find initial tetrahedron maximizing volume.
        let mut i0: usize = 0;
        let mut i1: usize = 0;
        for i in 1..pts.len() {
            if pts[i].x < pts[i0].x { i0 = i; }
            if pts[i].x > pts[i1].x { i1 = i; }
        }
        if i0 == i1 { i1 = 1; }

        let line = pts[i1].sub(pts[i0]);
        let line_len_sq = line.length_sq().max(1.0e-12);
        let mut i2: usize = 0;
        let mut best_d2: f32 = -1.0;
        for i in 0..pts.len() {
            if i == i0 || i == i1 { continue; }
            let cross = pts[i].sub(pts[i0]).cross(line);
            let d2 = cross.length_sq() / line_len_sq;
            if d2 > best_d2 {
                best_d2 = d2;
                i2 = i;
            }
        }
        let tri_n = pts[i1].sub(pts[i0]).cross(pts[i2].sub(pts[i0])).normalize_or(Vec3::Y);
        let mut i3: usize = 0;
        let mut best_d3: f32 = -1.0;
        for i in 0..pts.len() {
            if i == i0 || i == i1 || i == i2 { continue; }
            let d = pts[i].sub(pts[i0]).dot(tri_n).abs();
            if d > best_d3 {
                best_d3 = d;
                i3 = i;
            }
        }
        if best_d3 < 1.0e-6 {
            // Coplanar points: extrude slightly along tri_n.
            let mut aabb = Aabb::EMPTY;
            for i in 0..pts.len() { aabb = aabb.include_point(pts[i]); }
            let half = aabb.extents().mul(0.5).max(Vec3::splat(0.01));
            return ConvexHull::from_box(half).translated(aabb.center());
        }

        // Orient initial tetrahedron outward.
        let mut t0 = i0;
        let mut t1 = i1;
        let mut t2 = i2;
        let t3 = i3;
        if pts[t3].sub(pts[t0]).dot(tri_n) > 0.0 {
            let tmp = t1;
            t1 = t2;
            t2 = tmp;
        }
        // Active triangular faces: (a, b, c, normal, d, alive)
        let mut tris: Vec<(usize, usize, usize, Vec3, f32, bool)> = Vec::new();
        let make_tri = |a: usize, b: usize, c: usize, p: &Vec<Vec3>| -> (usize, usize, usize, Vec3, f32, bool) {
            let n = p[b].sub(p[a]).cross(p[c].sub(p[a])).normalize_or(Vec3::Y);
            let d = n.dot(p[a]);
            (a, b, c, n, d, true)
        };
        tris.push(make_tri(t0, t1, t2, &pts));
        tris.push(make_tri(t0, t3, t1, &pts));
        tris.push(make_tri(t1, t3, t2, &pts));
        tris.push(make_tri(t2, t3, t0, &pts));

        // Incremental hull expansion (conflict list / horizon edges).
        for p_idx in 0..pts.len() {
            if p_idx == t0 || p_idx == t1 || p_idx == t2 || p_idx == t3 { continue; }
            let p = pts[p_idx];
            let mut visible: Vec<usize> = Vec::new();
            for fi in 0..tris.len() {
                if !tris[fi].5 { continue; }
                let dist = tris[fi].3.dot(p) - tris[fi].4;
                if dist > 1.0e-5 {
                    visible.push(fi);
                }
            }
            if visible.is_empty() { continue; }

            for k in 0..visible.len() {
                tris[visible[k]].5 = false;
            }

            // Collect directed edges of visible faces; horizon edges appear once without reverse.
            let mut vis_edges: Vec<(usize, usize)> = Vec::new();
            for k in 0..visible.len() {
                let (a, b, c, _, _, _) = tris[visible[k]];
                vis_edges.push((a, b));
                vis_edges.push((b, c));
                vis_edges.push((c, a));
            }
            for ei in 0..vis_edges.len() {
                let (u, v) = vis_edges[ei];
                let mut shared = false;
                for ej in 0..vis_edges.len() {
                    if vis_edges[ej].0 == v && vis_edges[ej].1 == u {
                        shared = true;
                        break;
                    }
                }
                if !shared {
                    let n = pts[v].sub(pts[u]).cross(pts[p_idx].sub(pts[u]));
                    if n.length_sq() > 1.0e-12 {
                        let nn = n.normalize();
                        tris.push((u, v, p_idx, nn, nn.dot(pts[u]), true));
                    }
                }
            }
        }

        // Compact hull vertices referenced by surviving faces.
        let mut remap: Vec<i32> = vec![-1; pts.len()];
        let mut verts: Vec<Vec3> = Vec::new();
        let mut faces: Vec<HullFace> = Vec::new();
        for fi in 0..tris.len() {
            if !tris[fi].5 { continue; }
            let (a, b, c, n, d, _) = tris[fi];
            let idxs = [a, b, c];
            let mut fverts: Vec<u32> = Vec::new();
            for k in 0..3 {
                let orig = idxs[k];
                if remap[orig] < 0 {
                    remap[orig] = verts.len() as i32;
                    verts.push(pts[orig]);
                }
                fverts.push(remap[orig] as u32);
            }
            // Merge coplanar faces with same normal into single polygon face where adjacent,
            // or keep clean triangles with deduplicated normals for SAT.
            faces.push(HullFace { normal: n, d, verts: fverts });
        }

        ConvexHull::finalize(verts, faces)
    }

    /// Fast analytical convex hull for a box (6 quad faces, 8 verts, 3 unique edge axes).
    pub fn from_box(half: Vec3) -> ConvexHull {
        let hx = half.x;
        let hy = half.y;
        let hz = half.z;
        let verts = vec![
            Vec3::new(-hx, -hy, -hz),
            Vec3::new( hx, -hy, -hz),
            Vec3::new( hx,  hy, -hz),
            Vec3::new(-hx,  hy, -hz),
            Vec3::new(-hx, -hy,  hz),
            Vec3::new( hx, -hy,  hz),
            Vec3::new( hx,  hy,  hz),
            Vec3::new(-hx,  hy,  hz),
        ];
        // All faces strictly CCW when viewed from outside (+normal).
        let faces = vec![
            HullFace { normal: Vec3::new( 1.0,  0.0,  0.0), d: hx, verts: vec![1, 2, 6, 5] },
            HullFace { normal: Vec3::new(-1.0,  0.0,  0.0), d: hx, verts: vec![4, 7, 3, 0] },
            HullFace { normal: Vec3::new( 0.0,  1.0,  0.0), d: hy, verts: vec![3, 7, 6, 2] },
            HullFace { normal: Vec3::new( 0.0, -1.0,  0.0), d: hy, verts: vec![4, 0, 1, 5] },
            HullFace { normal: Vec3::new( 0.0,  0.0,  1.0), d: hz, verts: vec![4, 5, 6, 7] },
            HullFace { normal: Vec3::new( 0.0,  0.0, -1.0), d: hz, verts: vec![0, 3, 2, 1] },
        ];
        ConvexHull::finalize(verts, faces)
    }

    pub fn translated(self, offset: Vec3) -> ConvexHull {
        let mut verts = self.vertices;
        for i in 0..verts.len() {
            verts[i] = verts[i].add(offset);
        }
        let mut faces = self.faces;
        for i in 0..faces.len() {
            faces[i].d = faces[i].d + faces[i].normal.dot(offset);
        }
        ConvexHull::finalize(verts, faces)
    }

    fn finalize(verts: Vec<Vec3>, faces: Vec<HullFace>) -> ConvexHull {
        let mut aabb = Aabb::EMPTY;
        let mut sum = Vec3::ZERO;
        for i in 0..verts.len() {
            aabb = aabb.include_point(verts[i]);
            sum = sum.add(verts[i]);
        }
        let centroid = if verts.is_empty() { Vec3::ZERO } else { sum.mul(1.0 / (verts.len() as f32)) };
        let mut max_r2: f32 = 0.0;
        for i in 0..verts.len() {
            let r2 = verts[i].length_sq();
            if r2 > max_r2 { max_r2 = r2; }
        }
        // Collect deduplicated unit edge directions for SAT edge-edge tests.
        let mut edge_dirs: Vec<Vec3> = Vec::new();
        for fi in 0..faces.len() {
            let fv = &faces[fi].verts;
            let n = fv.len();
            for k in 0..n {
                let a = verts[fv[k] as usize];
                let b = verts[fv[(k + 1) % n] as usize];
                let dir = b.sub(a).normalize();
                if dir.length_sq() < 0.5 { continue; }
                let mut exists = false;
                for ei in 0..edge_dirs.len() {
                    if edge_dirs[ei].dot(dir).abs() > 0.9995 {
                        exists = true;
                        break;
                    }
                }
                if !exists {
                    edge_dirs.push(dir);
                }
            }
        }
        ConvexHull::from_parts(verts, faces, edge_dirs, centroid, aabb, max_r2.sqrt())
    }

    pub fn from_parts(
        vertices: Vec<Vec3>,
        mut faces: Vec<HullFace>,
        edge_dirs: Vec<Vec3>,
        centroid: Vec3,
        local_aabb: Aabb,
        bounding_radius: f32,
    ) -> ConvexHull {
        // Spatially sort faces by normal Morton code so adjacent faces pack into the same 4-wide cache line!
        if faces.len() > 4 {
            let nf0 = faces.len();
            let mut order: Vec<(u32, usize)> = Vec::with_capacity(nf0);
            for fi in 0..nf0 {
                let n = faces[fi].normal;
                let mc = morton3d((n.x + 1.0) * 0.5, (n.y + 1.0) * 0.5, (n.z + 1.0) * 0.5);
                order.push((mc, fi));
            }
            order.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted_faces: Vec<HullFace> = Vec::with_capacity(nf0);
            for i in 0..nf0 {
                sorted_faces.push(faces[order[i].1].clone());
            }
            faces = sorted_faces;
        }
        let nv = vertices.len();
        let nb4 = (nv + 3) / 4;
        let mut vx4 = Vec::with_capacity(nb4);
        let mut vy4 = Vec::with_capacity(nb4);
        let mut vz4 = Vec::with_capacity(nb4);
        let mut v4: Vec<HullVerts4> = Vec::with_capacity(nb4);
        if nv > 0 {
            let v_pad = vertices[0];
            let mut i: usize = 0;
            while i < nv {
                let v0 = vertices[i];
                let v1 = if i + 1 < nv { vertices[i + 1] } else { v_pad };
                let v2 = if i + 2 < nv { vertices[i + 2] } else { v_pad };
                let v3 = if i + 3 < nv { vertices[i + 3] } else { v_pad };
                let fx = F4::new(v0.x, v1.x, v2.x, v3.x);
                let fy = F4::new(v0.y, v1.y, v2.y, v3.y);
                let fz = F4::new(v0.z, v1.z, v2.z, v3.z);
                vx4.push(fx);
                vy4.push(fy);
                vz4.push(fz);
                v4.push(HullVerts4 { x: fx, y: fy, z: fz });
                i += 4;
            }
        }
        let nf = faces.len();
        let mut face_normals = Vec::with_capacity(nf);
        let mut face_ds = Vec::with_capacity(nf);
        let mut face_v_start = Vec::with_capacity(nf);
        let mut face_v_len = Vec::with_capacity(nf);
        let mut face_v_idx: Vec<u16> = Vec::with_capacity(nf * 4);
        for fi in 0..nf {
            let f = &faces[fi];
            face_normals.push(f.normal);
            face_ds.push(f.d);
            face_v_start.push(face_v_idx.len() as u32);
            face_v_len.push(f.verts.len() as u8);
            for k in 0..f.verts.len() {
                face_v_idx.push(f.verts[k] as u16);
            }
        }
        let fb4 = (nf + 3) / 4;
        let mut fnx4 = Vec::with_capacity(fb4);
        let mut fny4 = Vec::with_capacity(fb4);
        let mut fnz4 = Vec::with_capacity(fb4);
        let mut fd4 = Vec::with_capacity(fb4);
        let mut f4: Vec<HullFaces4> = Vec::with_capacity(fb4);
        if nf > 0 {
            let n_pad = face_normals[0];
            let d_pad = face_ds[0];
            let mut i: usize = 0;
            while i < nf {
                let n0 = face_normals[i]; let d0 = face_ds[i];
                let (n1, d1) = if i + 1 < nf { (face_normals[i + 1], face_ds[i + 1]) } else { (n_pad, d_pad) };
                let (n2, d2) = if i + 2 < nf { (face_normals[i + 2], face_ds[i + 2]) } else { (n_pad, d_pad) };
                let (n3, d3) = if i + 3 < nf { (face_normals[i + 3], face_ds[i + 3]) } else { (n_pad, d_pad) };
                let nx = F4::new(n0.x, n1.x, n2.x, n3.x);
                let ny = F4::new(n0.y, n1.y, n2.y, n3.y);
                let nz = F4::new(n0.z, n1.z, n2.z, n3.z);
                let fd = F4::new(d0, d1, d2, d3);
                fnx4.push(nx);
                fny4.push(ny);
                fnz4.push(nz);
                fd4.push(fd);
                f4.push(HullFaces4 { nx, ny, nz, d: fd });
                i += 4;
            }
        }
        let bound_center = centroid;
        let mut max_bc_r2: f32 = 0.0;
        for i in 0..nv {
            let r2 = vertices[i].sub(bound_center).length_sq();
            if r2 > max_bc_r2 { max_bc_r2 = r2; }
        }
        let bound_radius = max_bc_r2.sqrt() * 1.0001;
        let mut face_centers: Vec<Vec3> = Vec::with_capacity(nf);
        for fi in 0..nf {
            let vs = face_v_start[fi] as usize;
            let vl = face_v_len[fi] as usize;
            if vl > 0 {
                let mut fsum = Vec3::ZERO;
                for k in 0..vl {
                    fsum = fsum.add(vertices[face_v_idx[vs + k] as usize]);
                }
                face_centers.push(fsum.mul(1.0 / (vl as f32)));
            } else {
                face_centers.push(bound_center);
            }
        }
        ConvexHull {
            vertices,
            faces,
            edge_dirs,
            centroid,
            local_aabb,
            bounding_radius,
            bound_center,
            bound_radius,
            face_centers,
            face_normals, face_ds, face_v_start, face_v_len, face_v_idx,
            vx4, vy4, vz4,
            fnx4, fny4, fnz4, fd4,
            v4, f4,
        }
    }

    /// 4-wide NEON SIMD exact world AABB over packed `v4` (`HullVerts4` SoA, zero cross-vec bounds checks!).
    pub fn compute_aabb_w4(&self, xf: Transform) -> Aabb {
        let n = self.v4.len();
        if n == 0 {
            return Aabb::from_center_half(xf.pos, Vec3::ZERO);
        }
        let m = xf.rot.to_mat3();
        let rx0 = F4::splat(m.c0.x); let rx1 = F4::splat(m.c1.x); let rx2 = F4::splat(m.c2.x);
        let ry0 = F4::splat(m.c0.y); let ry1 = F4::splat(m.c1.y); let ry2 = F4::splat(m.c2.y);
        let rz0 = F4::splat(m.c0.z); let rz1 = F4::splat(m.c1.z); let rz2 = F4::splat(m.c2.z);
        let b0 = self.v4[0];
        let mut min_x = b0.x.mul(rx0).add(b0.y.mul(rx1)).add(b0.z.mul(rx2));
        let mut max_x = min_x;
        let mut min_y = b0.x.mul(ry0).add(b0.y.mul(ry1)).add(b0.z.mul(ry2));
        let mut max_y = min_y;
        let mut min_z = b0.x.mul(rz0).add(b0.y.mul(rz1)).add(b0.z.mul(rz2));
        let mut max_z = min_z;
        let mut k: usize = 1;
        while k < n {
            let b = self.v4[k];
            let wx = b.x.mul(rx0).add(b.y.mul(rx1)).add(b.z.mul(rx2));
            let wy = b.x.mul(ry0).add(b.y.mul(ry1)).add(b.z.mul(ry2));
            let wz = b.x.mul(rz0).add(b.y.mul(rz1)).add(b.z.mul(rz2));
            min_x = min_x.min(wx); max_x = max_x.max(wx);
            min_y = min_y.min(wy); max_y = max_y.max(wy);
            min_z = min_z.min(wz); max_z = max_z.max(wz);
            k += 1;
        }
        Aabb::new(
            Vec3::new(xf.pos.x + min_x.hmin(), xf.pos.y + min_y.hmin(), xf.pos.z + min_z.hmin()),
            Vec3::new(xf.pos.x + max_x.hmax(), xf.pos.y + max_y.hmax(), xf.pos.z + max_z.hmax()),
        )
    }

    /// 4-wide NEON SIMD minimum vertex dot product along local direction (dx, dy, dz) — single-Vec `v4` zero-spill!
    pub fn support_min_dot_w4(&self, dx: f32, dy: f32, dz: f32) -> f32 {
        let n = self.v4.len();
        if n == 0 { return 0.0; }
        let vx = F4::splat(dx);
        let vy = F4::splat(dy);
        let vz = F4::splat(dz);
        let b0 = self.v4[0];
        let mut best = b0.x.mul(vx).add(b0.y.mul(vy)).add(b0.z.mul(vz));
        let mut k: usize = 1;
        while k < n {
            let b = self.v4[k];
            let d = b.x.mul(vx).add(b.y.mul(vy)).add(b.z.mul(vz));
            best = best.min(d);
            k += 1;
        }
        best.hmin()
    }

    /// 4-wide NEON SIMD maximum vertex dot product along local direction (dx, dy, dz) — single-Vec `v4` zero-spill!
    pub fn support_max_dot_w4(&self, dx: f32, dy: f32, dz: f32) -> f32 {
        let n = self.v4.len();
        if n == 0 { return 0.0; }
        let vx = F4::splat(dx);
        let vy = F4::splat(dy);
        let vz = F4::splat(dz);
        let b0 = self.v4[0];
        let mut best = b0.x.mul(vx).add(b0.y.mul(vy)).add(b0.z.mul(vz));
        let mut k: usize = 1;
        while k < n {
            let b = self.v4[k];
            let d = b.x.mul(vx).add(b.y.mul(vy)).add(b.z.mul(vz));
            best = best.max(d);
            k += 1;
        }
        best.hmax()
    }

    /// 4-wide NEON SIMD scan for the face whose normal is most aligned with local direction (dx, dy, dz).
    /// Clean single loop over 64-byte `f4` cache lines -> zero bounds checks, zero register spills!
    pub fn best_face_along_w4(&self, dx: f32, dy: f32, dz: f32) -> usize {
        let nf = self.face_normals.len();
        let nb = self.f4.len();
        if nb == 0 { return 0; }
        let vx = F4::splat(dx);
        let vy = F4::splat(dy);
        let vz = F4::splat(dz);
        let mut best_m: f32 = -1.0e30;
        let mut best_k: usize = 0;
        let mut best_d4 = F4::splat(-1.0e30);
        let mut k: usize = 0;
        while k < nb {
            let f = self.f4[k];
            let d = f.nx.mul(vx).add(f.ny.mul(vy)).add(f.nz.mul(vz));
            let m = d.hmax();
            if m > best_m {
                best_m = m;
                best_k = k;
                best_d4 = d;
            }
            k += 1;
        }
        let base = best_k * 4;
        let mut best_fi = base;
        let mut best_v = best_d4.a;
        if best_d4.b > best_v && base + 1 < nf { best_v = best_d4.b; best_fi = base + 1; }
        if best_d4.c > best_v && base + 2 < nf { best_v = best_d4.c; best_fi = base + 2; }
        if best_d4.d > best_v && base + 3 < nf { best_fi = base + 3; }
        best_fi
    }

    /// Extreme vertex along local direction `dir` (4-wide NEON over `v4`, zero bounds checks!).
    pub fn support(&self, dir: Vec3) -> Vec3 {
        let nv = self.vertices.len();
        let n = self.v4.len();
        if nv == 0 || n == 0 { return self.centroid; }
        let vx = F4::splat(dir.x);
        let vy = F4::splat(dir.y);
        let vz = F4::splat(dir.z);
        let mut best_m: f32 = -1.0e30;
        let mut best_k: usize = 0;
        let mut best_d4 = F4::splat(-1.0e30);
        let mut k: usize = 0;
        while k < n {
            let b = self.v4[k];
            let d = b.x.mul(vx).add(b.y.mul(vy)).add(b.z.mul(vz));
            let m = d.hmax();
            if m > best_m {
                best_m = m;
                best_k = k;
                best_d4 = d;
            }
            k += 1;
        }
        let base = best_k * 4;
        let mut best_vi = base;
        let mut best_v = best_d4.a;
        if best_d4.b > best_v && base + 1 < nv { best_v = best_d4.b; best_vi = base + 1; }
        if best_d4.c > best_v && base + 2 < nv { best_v = best_d4.c; best_vi = base + 2; }
        if best_d4.d > best_v && base + 3 < nv { best_vi = base + 3; }
        self.vertices[best_vi]
    }

    /// Exact polyhedral mass & inertia via tetrahedral decomposition around centroid.
    pub fn compute_mass(&self, density: f32) -> MassData {
        if density <= 0.0 || self.faces.is_empty() {
            return MassData::ZERO;
        }
        let mut vol6: f32 = 0.0;
        let mut com_num = Vec3::ZERO;
        let ref_p = self.centroid;
        for fi in 0..self.faces.len() {
            let fv = &self.faces[fi].verts;
            if fv.len() < 3 { continue; }
            let v0 = self.vertices[fv[0] as usize].sub(ref_p);
            for k in 1..(fv.len() - 1) {
                let v1 = self.vertices[fv[k] as usize].sub(ref_p);
                let v2 = self.vertices[fv[k + 1] as usize].sub(ref_p);
                let dv6 = v0.dot(v1.cross(v2));
                vol6 = vol6 + dv6;
                com_num = com_num.add(v0.add(v1).add(v2).mul(dv6 * 0.25));
            }
        }
        let volume = (vol6 / 6.0).abs();
        if volume < 1.0e-9 {
            let ext = self.local_aabb.extents().max(Vec3::splat(0.02));
            let m = density * ext.x * ext.y * ext.z;
            let k = m / 12.0;
            return MassData {
                mass: m,
                center: self.local_aabb.center(),
                inertia: Vec3::new(k * (ext.y * ext.y + ext.z * ext.z), k * (ext.x * ext.x + ext.z * ext.z), k * (ext.x * ext.x + ext.y * ext.y)),
            };
        }
        let com = ref_p.add(com_num.mul(1.0 / vol6));
        let mass = density * volume;

        // Second pass: diagonal inertia moments around COM.
        let mut ixx: f32 = 0.0;
        let mut iyy: f32 = 0.0;
        let mut izz: f32 = 0.0;
        for fi in 0..self.faces.len() {
            let fv = &self.faces[fi].verts;
            if fv.len() < 3 { continue; }
            let a = self.vertices[fv[0] as usize].sub(com);
            for k in 1..(fv.len() - 1) {
                let b = self.vertices[fv[k] as usize].sub(com);
                let c = self.vertices[fv[k + 1] as usize].sub(com);
                let dv = a.dot(b.cross(c)).abs() / 6.0;
                let cx = a.x * a.x + b.x * b.x + c.x * c.x + a.x * b.x + b.x * c.x + c.x * a.x;
                let cy = a.y * a.y + b.y * b.y + c.y * c.y + a.y * b.y + b.y * c.y + c.y * a.y;
                let cz = a.z * a.z + b.z * b.z + c.z * c.z + a.z * b.z + b.z * c.z + c.z * a.z;
                ixx = ixx + dv * (cy + cz) * 0.1;
                iyy = iyy + dv * (cx + cz) * 0.1;
                izz = izz + dv * (cx + cy) * 0.1;
            }
        }
        let min_i = mass * 1.0e-4;
        MassData {
            mass,
            center: com,
            inertia: Vec3::new((density * ixx).max(min_i), (density * iyy).max(min_i), (density * izz).max(min_i)),
        }
    }
}

/// Flat SAH-optimized BVH node for static triangle meshes.
#[derive(Clone, Copy, Debug)]
pub struct MeshBvhNode {
    pub aabb: Aabb,
    /// For internal node: left child index; right is left + 1. For leaf: start index into `tri_order`.
    pub first: u32,
    /// 0 = internal node; >0 = leaf triangle count.
    pub count: u32,
}

/// Edge flags for ghost-collision suppression on triangle meshes:
/// bit 0..2 = edge (0-1, 1-2, 2-0) is an internal flat/concave seam (suppress edge-normal snagging).
pub const EDGE_INTERNAL_0: u8 = 1;
pub const EDGE_INTERNAL_1: u8 = 2;
pub const EDGE_INTERNAL_2: u8 = 4;

/// Monotonic cell coordinate mapping for 2D TriangleMesh spatial grid (immune to float overflow/NaN).
pub fn trimesh_grid_cell(x: f32, min_c: f32, inv_d: f32, n: usize) -> usize {
    let f = ((x - min_c) * inv_d).floor();
    if !(f > 0.0) {
        0
    } else if f >= (n as f32) {
        n - 1
    } else {
        f as usize
    }
}

/// Exact half-open upper cell index for a triangle AABB max coordinate (prevents boundary-aligned triangles spilling 4x).
pub fn trimesh_grid_cell_tri_max(x: f32, min_c: f32, inv_d: f32, n: usize, u0: usize) -> usize {
    let f = ((x - min_c) * inv_d - 1.0e-5).ceil() - 1.0;
    let c = if !(f > 0.0) {
        0
    } else if f >= (n as f32) {
        n - 1
    } else {
        f as usize
    };
    if c < u0 { u0 } else { c }
}

/// Conservative query lower cell index (guarantees qlo <= tri_u1 whenever qmin <= pmax).
pub fn trimesh_grid_cell_qlo(x: f32, min_c: f32, inv_d: f32, n: usize) -> usize {
    let f = ((x - min_c) * inv_d - 1.0e-4).floor();
    if !(f > 0.0) {
        0
    } else if f >= (n as f32) {
        n - 1
    } else {
        f as usize
    }
}

/// Conservative query upper cell index (guarantees qhi >= tri_u0 whenever qmax >= pmin).
pub fn trimesh_grid_cell_qhi(x: f32, min_c: f32, inv_d: f32, n: usize) -> usize {
    let f = ((x - min_c) * inv_d + 1.0e-4).floor();
    if !(f > 0.0) {
        0
    } else if f >= (n as f32) {
        n - 1
    } else {
        f as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PackedTri {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    pub normal: Vec3,
    pub tri_d: f32,
    pub min_x: f32, pub max_x: f32,
    pub min_y: f32, pub max_y: f32,
    pub min_z: f32, pub max_z: f32,
    pub tri_idx: u32,
    pub edge_flags: u8,
    pub grid_u0: u16,
    pub grid_v0: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct Bvh4Node {
    pub min_x: F4, pub max_x: F4,
    pub min_y: F4, pub max_y: F4,
    pub min_z: F4, pub max_z: F4,
    pub c0: i32, pub c1: i32, pub c2: i32, pub c3: i32,
    pub n0: u32, pub n1: u32, pub n2: u32, pub n3: u32,
}

#[derive(Clone, Debug)]
pub struct TriangleMesh {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub normals: Vec<Vec3>,
    pub edge_flags: Vec<u8>,
    pub nodes: Vec<MeshBvhNode>,
    pub tri_order: Vec<u32>,
    pub packed_tris: Vec<PackedTri>,
    pub bvh4: Vec<Bvh4Node>,
    pub local_aabb: Aabb,
    pub grid_axis_u: u8,
    pub grid_axis_v: u8,
    pub grid_nu: usize,
    pub grid_nv: usize,
    pub grid_min_u: f32,
    pub grid_min_v: f32,
    pub grid_inv_du: f32,
    pub grid_inv_dv: f32,
    pub grid_cell_start: Vec<u32>,
    pub grid_cell_count: Vec<u16>,
    pub grid_cell_min_w: Vec<f32>,
    pub grid_cell_max_w: Vec<f32>,
    pub grid_tri_idxs: Vec<u32>,
}

impl TriangleMesh {
    pub fn new(vertices: Vec<Vec3>, indices: Vec<u32>) -> TriangleMesh {
        let tri_count = indices.len() / 3;
        let mut normals: Vec<Vec3> = Vec::with_capacity(tri_count);
        let mut tri_aabbs: Vec<Aabb> = Vec::with_capacity(tri_count);
        let mut tri_centers: Vec<Vec3> = Vec::with_capacity(tri_count);
        let mut local_aabb = Aabb::EMPTY;

        for t in 0..tri_count {
            let a = vertices[indices[t * 3] as usize];
            let b = vertices[indices[t * 3 + 1] as usize];
            let c = vertices[indices[t * 3 + 2] as usize];
            let n = b.sub(a).cross(c.sub(a)).normalize_or(Vec3::Y);
            normals.push(n);
            let bb = Aabb::new(a.min(b).min(c), a.max(b).max(c));
            tri_aabbs.push(bb);
            tri_centers.push(a.add(b).add(c).mul(1.0 / 3.0));
            local_aabb = local_aabb.union(bb);
        }

        // Identify shared internal edges for ghost-collision suppression.
        let mut edge_flags: Vec<u8> = vec![0; tri_count];
        // Map quantized edge endpoints -> (tri_idx, local_edge_idx) via sorted edge list (O(E log E)).
        if tri_count > 1 && tri_count <= 200_000 {
            let mut edges: Vec<(u64, u32, u8)> = Vec::with_capacity(tri_count * 3);
            for t in 0..tri_count {
                let i0 = indices[t * 3];
                let i1 = indices[t * 3 + 1];
                let i2 = indices[t * 3 + 2];
                let pairs = [(i0, i1, 0_u8), (i1, i2, 1_u8), (i2, i0, 2_u8)];
                for k in 0..3 {
                    let (u, v, eidx) = pairs[k];
                    let lo = if u < v { u } else { v };
                    let hi = if u < v { v } else { u };
                    let key = ((lo as u64) << 32) | (hi as u64);
                    edges.push((key, t as u32, eidx));
                }
            }
            edges.sort_by(|a, b| a.0.cmp(&b.0));
            let mut i: usize = 0;
            while i + 1 < edges.len() {
                if edges[i].0 == edges[i + 1].0 {
                    let t_a = edges[i].1 as usize;
                    let e_a = edges[i].2;
                    let t_b = edges[i + 1].1 as usize;
                    let e_b = edges[i + 1].2;
                    // Suppress snagging when triangles are nearly coplanar or concave (dot > 0.7).
                    if normals[t_a].dot(normals[t_b]) > 0.7 {
                        edge_flags[t_a] = edge_flags[t_a] | (1_u8 << e_a);
                        edge_flags[t_b] = edge_flags[t_b] | (1_u8 << e_b);
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }

        // Build flat BVH (median/centroid longest-axis split, leaf size <= 4).
        let mut tri_order: Vec<u32> = Vec::with_capacity(tri_count);
        for t in 0..tri_count { tri_order.push(t as u32); }
        let mut nodes: Vec<MeshBvhNode> = Vec::new();
        if tri_count > 0 {
            nodes.push(MeshBvhNode { aabb: local_aabb, first: 0, count: tri_count as u32 });
            TriangleMesh::subdivide(&mut nodes, &mut tri_order, &tri_aabbs, &tri_centers, 0);
        }

        let mut packed_tris: Vec<PackedTri> = Vec::with_capacity(tri_count);
        for oi in 0..tri_order.len() {
            let ti = tri_order[oi] as usize;
            let a = vertices[indices[ti * 3] as usize];
            let b = vertices[indices[ti * 3 + 1] as usize];
            let c = vertices[indices[ti * 3 + 2] as usize];
            let bb = tri_aabbs[ti];
            let tn = normals[ti];
            let tri_d = a.dot(tn);
            packed_tris.push(PackedTri {
                a, b, c,
                normal: tn,
                tri_d,
                min_x: bb.min.x, max_x: bb.max.x,
                min_y: bb.min.y, max_y: bb.max.y,
                min_z: bb.min.z, max_z: bb.max.z,
                tri_idx: ti as u32,
                edge_flags: edge_flags[ti],
                grid_u0: 0,
                grid_v0: 0,
            });
        }
        let mut bvh4: Vec<Bvh4Node> = Vec::new();
        if !nodes.is_empty() {
            TriangleMesh::build_bvh4(&nodes, 0, &mut bvh4);
        }

        // Build general 2D spatial acceleration grid on the 2 largest-extent axes of local_aabb.
        let mut grid_axis_u: u8 = 0;
        let mut grid_axis_v: u8 = 2;
        let mut grid_nu: usize = 0;
        let mut grid_nv: usize = 0;
        let mut grid_min_u: f32 = 0.0;
        let mut grid_min_v: f32 = 0.0;
        let mut grid_inv_du: f32 = 0.0;
        let mut grid_inv_dv: f32 = 0.0;
        let mut grid_cell_start: Vec<u32> = Vec::new();
        let mut grid_cell_count: Vec<u16> = Vec::new();
        let mut grid_cell_min_w: Vec<f32> = Vec::new();
        let mut grid_cell_max_w: Vec<f32> = Vec::new();
        let mut grid_tri_idxs: Vec<u32> = Vec::new();

        if tri_count >= 128 {
            let ext = local_aabb.extents();
            let (au, av): (u8, u8) = if ext.x <= ext.y && ext.x <= ext.z {
                (1, 2)
            } else if ext.y <= ext.x && ext.y <= ext.z {
                (0, 2)
            } else {
                (0, 1)
            };
            let ext_u = ext.comp(au as usize);
            let ext_v = ext.comp(av as usize);
            if ext_u > 1.0e-4 && ext_v > 1.0e-4 {
                let target_cells = (tri_count as f32) * 0.5;
                let ratio = ext_u / ext_v;
                let nu_f = ((target_cells * ratio).sqrt() + 0.5).floor();
                let nv_f = ((target_cells / ratio).sqrt() + 0.5).floor();
                let nu = if nu_f < 8.0 { 8 } else if nu_f > 128.0 { 128 } else { nu_f as usize };
                let nv = if nv_f < 8.0 { 8 } else if nv_f > 128.0 { 128 } else { nv_f as usize };
                let min_u = local_aabb.min.comp(au as usize);
                let min_v = local_aabb.min.comp(av as usize);
                let inv_du = (nu as f32) / ext_u;
                let inv_dv = (nv as f32) / ext_v;

                let num_cells = nu * nv;
                let mut counts: Vec<u32> = vec![0; num_cells];
                let mut cell_min_w: Vec<f32> = vec![1.0e30; num_cells];
                let mut cell_max_w: Vec<f32> = vec![-1.0e30; num_cells];
                let au_i = au as usize;
                let av_i = av as usize;
                let aw_i = 3 - au_i - av_i;
                let mut total_refs: usize = 0;
                let mut overflow = false;

                // Pass 1: compute packed_tris grid_u0/grid_v0, per-cell 3rd-axis bounds, and triangle counts.
                for oi in 0..packed_tris.len() {
                    let pt = packed_tris[oi];
                    let (pmin_u, pmax_u) = if au_i == 0 { (pt.min_x, pt.max_x) } else if au_i == 1 { (pt.min_y, pt.max_y) } else { (pt.min_z, pt.max_z) };
                    let (pmin_v, pmax_v) = if av_i == 0 { (pt.min_x, pt.max_x) } else if av_i == 1 { (pt.min_y, pt.max_y) } else { (pt.min_z, pt.max_z) };
                    let (pmin_w, pmax_w) = if aw_i == 0 { (pt.min_x, pt.max_x) } else if aw_i == 1 { (pt.min_y, pt.max_y) } else { (pt.min_z, pt.max_z) };
                    let u0 = trimesh_grid_cell(pmin_u, min_u, inv_du, nu);
                    let u1 = trimesh_grid_cell_tri_max(pmax_u, min_u, inv_du, nu, u0);
                    let v0 = trimesh_grid_cell(pmin_v, min_v, inv_dv, nv);
                    let v1 = trimesh_grid_cell_tri_max(pmax_v, min_v, inv_dv, nv, v0);
                    packed_tris[oi].grid_u0 = u0 as u16;
                    packed_tris[oi].grid_v0 = v0 as u16;
                    let mut gv = v0;
                    while gv <= v1 {
                        let row = gv * nu;
                        let mut gu = u0;
                        while gu <= u1 {
                            let cidx = row + gu;
                            let nc = counts[cidx] + 1;
                            counts[cidx] = nc;
                            if pmin_w < cell_min_w[cidx] { cell_min_w[cidx] = pmin_w; }
                            if pmax_w > cell_max_w[cidx] { cell_max_w[cidx] = pmax_w; }
                            if nc > 65535 { overflow = true; }
                            total_refs += 1;
                            gu += 1;
                        }
                        gv += 1;
                    }
                }

                if !overflow && total_refs <= 4_000_000 {
                    grid_axis_u = au;
                    grid_axis_v = av;
                    grid_nu = nu;
                    grid_nv = nv;
                    grid_min_u = min_u;
                    grid_min_v = min_v;
                    grid_inv_du = inv_du;
                    grid_inv_dv = inv_dv;

                    grid_cell_min_w = cell_min_w;
                    grid_cell_max_w = cell_max_w;
                    grid_cell_start = Vec::with_capacity(num_cells);
                    grid_cell_count = Vec::with_capacity(num_cells);
                    let mut cursor: Vec<u32> = Vec::with_capacity(num_cells);
                    let mut acc: u32 = 0;
                    for ci in 0..num_cells {
                        grid_cell_start.push(acc);
                        cursor.push(acc);
                        let cnt = counts[ci];
                        grid_cell_count.push(cnt as u16);
                        acc += cnt;
                    }

                    // Pass 2: scatter packed_tris indices into grid_tri_idxs.
                    grid_tri_idxs = vec![0; total_refs];
                    for oi in 0..packed_tris.len() {
                        let pt = packed_tris[oi];
                        let pmax_u = if au_i == 0 { pt.max_x } else if au_i == 1 { pt.max_y } else { pt.max_z };
                        let pmax_v = if av_i == 0 { pt.max_x } else if av_i == 1 { pt.max_y } else { pt.max_z };
                        let u0 = pt.grid_u0 as usize;
                        let u1 = trimesh_grid_cell_tri_max(pmax_u, min_u, inv_du, nu, u0);
                        let v0 = pt.grid_v0 as usize;
                        let v1 = trimesh_grid_cell_tri_max(pmax_v, min_v, inv_dv, nv, v0);
                        let mut gv = v0;
                        while gv <= v1 {
                            let row = gv * nu;
                            let mut gu = u0;
                            while gu <= u1 {
                                let cidx = row + gu;
                                let dst = cursor[cidx] as usize;
                                grid_tri_idxs[dst] = oi as u32;
                                cursor[cidx] = (dst + 1) as u32;
                                gu += 1;
                            }
                            gv += 1;
                        }
                    }
                }
            }
        }

        TriangleMesh {
            vertices,
            indices,
            normals,
            edge_flags,
            nodes,
            tri_order,
            packed_tris,
            bvh4,
            local_aabb,
            grid_axis_u,
            grid_axis_v,
            grid_nu,
            grid_nv,
            grid_min_u,
            grid_min_v,
            grid_inv_du,
            grid_inv_dv,
            grid_cell_start,
            grid_cell_count,
            grid_cell_min_w,
            grid_cell_max_w,
            grid_tri_idxs,
        }
    }

    fn build_bvh4(bin: &Vec<MeshBvhNode>, bin_idx: usize, out: &mut Vec<Bvh4Node>) -> i32 {
        let my_idx = out.len();
        out.push(Bvh4Node {
            min_x: F4::splat(1.0e30), max_x: F4::splat(-1.0e30),
            min_y: F4::splat(1.0e30), max_y: F4::splat(-1.0e30),
            min_z: F4::splat(1.0e30), max_z: F4::splat(-1.0e30),
            c0: -1, c1: -1, c2: -1, c3: -1,
            n0: 0, n1: 0, n2: 0, n3: 0,
        });
        let n = bin[bin_idx];
        let mut cands: [usize; 4] = [0; 4];
        let mut cn: usize = 0;
        if n.count > 0 {
            cands[0] = bin_idx;
            cn = 1;
        } else {
            let l = n.first as usize;
            let r = l + 1;
            let nl = bin[l];
            if nl.count == 0 {
                cands[cn] = nl.first as usize; cn += 1;
                cands[cn] = (nl.first as usize) + 1; cn += 1;
            } else {
                cands[cn] = l; cn += 1;
            }
            let nr = bin[r];
            if nr.count == 0 {
                cands[cn] = nr.first as usize; cn += 1;
                cands[cn] = (nr.first as usize) + 1; cn += 1;
            } else {
                cands[cn] = r; cn += 1;
            }
        }
        let mut min_x = [1.0e30_f32; 4]; let mut max_x = [-1.0e30_f32; 4];
        let mut min_y = [1.0e30_f32; 4]; let mut max_y = [-1.0e30_f32; 4];
        let mut min_z = [1.0e30_f32; 4]; let mut max_z = [-1.0e30_f32; 4];
        let mut child = [-1_i32; 4];
        let mut count = [0_u32; 4];
        for k in 0..cn {
            let ci = cands[k];
            let cn_node = bin[ci];
            min_x[k] = cn_node.aabb.min.x; max_x[k] = cn_node.aabb.max.x;
            min_y[k] = cn_node.aabb.min.y; max_y[k] = cn_node.aabb.max.y;
            min_z[k] = cn_node.aabb.min.z; max_z[k] = cn_node.aabb.max.z;
            if cn_node.count > 0 {
                child[k] = cn_node.first as i32;
                count[k] = cn_node.count;
            } else {
                child[k] = TriangleMesh::build_bvh4(bin, ci, out);
                count[k] = 0;
            }
        }
        out[my_idx] = Bvh4Node {
            min_x: F4::new(min_x[0], min_x[1], min_x[2], min_x[3]),
            max_x: F4::new(max_x[0], max_x[1], max_x[2], max_x[3]),
            min_y: F4::new(min_y[0], min_y[1], min_y[2], min_y[3]),
            max_y: F4::new(max_y[0], max_y[1], max_y[2], max_y[3]),
            min_z: F4::new(min_z[0], min_z[1], min_z[2], min_z[3]),
            max_z: F4::new(max_z[0], max_z[1], max_z[2], max_z[3]),
            c0: child[0], c1: child[1], c2: child[2], c3: child[3],
            n0: count[0], n1: count[1], n2: count[2], n3: count[3],
        };
        my_idx as i32
    }

    fn subdivide(
        nodes: &mut Vec<MeshBvhNode>,
        order: &mut Vec<u32>,
        aabbs: &Vec<Aabb>,
        centers: &Vec<Vec3>,
        node_idx: usize,
    ) {
        let first = nodes[node_idx].first as usize;
        let count = nodes[node_idx].count as usize;
        if count <= 4 {
            return;
        }
        // Compute centroid bounds for split axis selection.
        let mut cbounds = Aabb::EMPTY;
        for i in first..(first + count) {
            cbounds = cbounds.include_point(centers[order[i] as usize]);
        }
        let ext = cbounds.extents();
        let axis: usize = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        if ext.comp(axis) < 1.0e-6 {
            return;
        }
        let split = cbounds.min.comp(axis) + 0.5 * ext.comp(axis);
        let mut left_end = first;
        for i in first..(first + count) {
            if centers[order[i] as usize].comp(axis) < split {
                order.swap(i, left_end);
                left_end += 1;
            }
        }
        let left_count = left_end - first;
        if left_count == 0 || left_count == count {
            // Fallback midpoint split.
            left_end = first + count / 2;
        }
        let lcount = left_end - first;
        let rcount = count - lcount;

        let mut laabb = Aabb::EMPTY;
        for i in first..left_end { laabb = laabb.union(aabbs[order[i] as usize]); }
        let mut raabb = Aabb::EMPTY;
        for i in left_end..(first + count) { raabb = raabb.union(aabbs[order[i] as usize]); }

        let left_idx = nodes.len();
        nodes.push(MeshBvhNode { aabb: laabb, first: first as u32, count: lcount as u32 });
        nodes.push(MeshBvhNode { aabb: raabb, first: left_end as u32, count: rcount as u32 });
        nodes[node_idx].first = left_idx as u32;
        nodes[node_idx].count = 0;

        TriangleMesh::subdivide(nodes, order, aabbs, centers, left_idx);
        TriangleMesh::subdivide(nodes, order, aabbs, centers, left_idx + 1);
    }

    /// Collect all triangle indices whose AABBs overlap `query_aabb` (in mesh local space).
    pub fn query_aabb(&self, query_aabb: Aabb, out: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        let mut stack: [usize; 64] = [0; 64];
        let mut sp: usize = 1;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = self.nodes[idx];
            if !node.aabb.overlaps(query_aabb) { continue; }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for i in start..end {
                    out.push(self.tri_order[i]);
                }
            } else {
                let l = node.first as usize;
                if sp + 2 <= 64 {
                    stack[sp] = l;
                    stack[sp + 1] = l + 1;
                    sp += 2;
                }
            }
        }
    }

    /// Closest ray hit against triangle mesh in local space. Returns Option<(t, normal, tri_idx)>.
    pub fn cast_ray(&self, ray: Ray, max_t: f32) -> Option<(f32, Vec3, u32)> {
        if self.nodes.is_empty() { return None; }
        let inv_dir = ray.inv_dir();
        let mut best_t = max_t;
        let mut best_n = Vec3::Y;
        let mut best_tri: u32 = 0;
        let mut hit = false;

        let mut stack: [usize; 64] = [0; 64];
        let mut sp: usize = 1;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            let Some(t_box) = node.aabb.ray_intersect(ray.origin, inv_dir, best_t) else { continue; };
            if t_box > best_t { continue; }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for i in start..end {
                    let ti = self.tri_order[i] as usize;
                    let a = self.vertices[self.indices[ti * 3] as usize];
                    let b = self.vertices[self.indices[ti * 3 + 1] as usize];
                    let c = self.vertices[self.indices[ti * 3 + 2] as usize];
                    if let Some(t) = ray_triangle(ray, a, b, c, best_t) {
                        best_t = t;
                        best_n = self.normals[ti];
                        best_tri = ti as u32;
                        hit = true;
                    }
                }
            } else {
                let l = node.first as usize;
                if sp + 2 <= 64 {
                    stack[sp] = l;
                    stack[sp + 1] = l + 1;
                    sp += 2;
                }
            }
        }
        if hit { Some((best_t, best_n, best_tri)) } else { None }
    }
}

/// Möller–Trumbore ray-triangle intersection (front- or double-sided).
pub fn ray_triangle(ray: Ray, a: Vec3, b: Vec3, c: Vec3, max_t: f32) -> Option<f32> {
    let e1 = b.sub(a);
    let e2 = c.sub(a);
    let h = ray.dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1.0e-8 { return None; }
    let inv_det = 1.0 / det;
    let s = ray.origin.sub(a);
    let u = inv_det * s.dot(h);
    if u < 0.0 || u > 1.0 { return None; }
    let q = s.cross(e1);
    let v = inv_det * ray.dir.dot(q);
    if v < 0.0 || u + v > 1.0 { return None; }
    let t = inv_det * e2.dot(q);
    if t >= 0.0 && t <= max_t { Some(t) } else { None }
}

/// O(1) HeightField shape with live height mutation (craters/terrain digging).
#[derive(Clone, Debug)]
pub struct HeightField {
    pub rows: usize,
    pub cols: usize,
    pub cell_x: f32,
    pub cell_z: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub heights: Vec<f32>,
    pub min_y: f32,
    pub max_y: f32,
}

impl HeightField {
    pub fn new(rows: usize, cols: usize, cell_x: f32, cell_z: f32, heights: Vec<f32>) -> HeightField
    {
        let mut min_y: f32 = 1.0e30;
        let mut max_y: f32 = -1.0e30;
        for i in 0..heights.len() {
            if heights[i] < min_y { min_y = heights[i]; }
            if heights[i] > max_y { max_y = heights[i]; }
        }
        if heights.is_empty() { min_y = 0.0; max_y = 0.0; }
        let ox = -0.5 * ((cols - 1) as f32) * cell_x;
        let oz = -0.5 * ((rows - 1) as f32) * cell_z;
        HeightField {
            rows,
            cols,
            cell_x,
            cell_z,
            origin_x: ox,
            origin_z: oz,
            heights,
            min_y,
            max_y,
        }
    }

    pub fn local_aabb(&self) -> Aabb {
        let max_x = self.origin_x + ((self.cols - 1) as f32) * self.cell_x;
        let max_z = self.origin_z + ((self.rows - 1) as f32) * self.cell_z;
        Aabb::new(
            Vec3::new(self.origin_x, self.min_y - 1.0, self.origin_z),
            Vec3::new(max_x, self.max_y + 0.1, max_z),
        )
    }

    pub fn grid_height(&self, r: usize, c: usize) -> f32 {
        let rr = if r >= self.rows { self.rows - 1 } else { r };
        let cc = if c >= self.cols { self.cols - 1 } else { c };
        self.heights[rr * self.cols + cc]
    }

    /// Live height edit (e.g. crater excavation) updating bounds in O(1).
    pub fn set_height(&mut self, r: usize, c: usize, h: f32) {
        if r < self.rows && c < self.cols {
            self.heights[r * self.cols + c] = h;
            if h < self.min_y { self.min_y = h; }
            if h > self.max_y { self.max_y = h; }
        }
    }

    /// O(1) bilinear-triangulated surface height & outward normal at local (x, z).
    pub fn sample(&self, x: f32, z: f32) -> Option<(f32, Vec3)> {
        let fx = (x - self.origin_x) / self.cell_x;
        let fz = (z - self.origin_z) / self.cell_z;
        if fx < 0.0 || fz < 0.0 { return None; }
        let c = fx.floor() as usize;
        let r = fz.floor() as usize;
        if c + 1 >= self.cols || r + 1 >= self.rows { return None; }
        let u = fx - (c as f32);
        let v = fz - (r as f32);

        let h00 = self.grid_height(r, c);
        let h10 = self.grid_height(r, c + 1);
        let h01 = self.grid_height(r + 1, c);
        let h11 = self.grid_height(r + 1, c + 1);

        if u + v <= 1.0 {
            let h = h00 + u * (h10 - h00) + v * (h01 - h00);
            let dh_dx = (h10 - h00) / self.cell_x;
            let dh_dz = (h01 - h00) / self.cell_z;
            let n = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize();
            Some((h, n))
        } else {
            let h = h11 + (1.0 - u) * (h01 - h11) + (1.0 - v) * (h10 - h11);
            let dh_dx = (h11 - h01) / self.cell_x;
            let dh_dz = (h11 - h10) / self.cell_z;
            let n = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize();
            Some((h, n))
        }
    }
}

#[derive(Clone, Debug)]
pub enum ShapeGeometry {
    Sphere { radius: f32 },
    Box { half: Vec3 },
    /// Capsule along local Y axis from (0, -half_height, 0) to (0, +half_height, 0) with `radius`.
    Capsule { half_height: f32, radius: f32 },
    /// Cylinder along local Y axis with `half_height` and `radius`.
    Cylinder { half_height: f32, radius: f32 },
    ConvexHull(ConvexHull),
    TriangleMesh(TriangleMesh),
    HeightField(HeightField),
}

impl ShapeGeometry {
    pub fn compute_aabb(&self, xf: Transform) -> Aabb {
        match self {
            ShapeGeometry::Sphere { radius } => {
                let r = *radius;
                Aabb::from_center_half(xf.pos, Vec3::splat(r))
            }
            ShapeGeometry::Box { half } => {
                let m = xf.rot.to_mat3();
                let ex = m.c0.x.abs() * half.x + m.c1.x.abs() * half.y + m.c2.x.abs() * half.z;
                let ey = m.c0.y.abs() * half.x + m.c1.y.abs() * half.y + m.c2.y.abs() * half.z;
                let ez = m.c0.z.abs() * half.x + m.c1.z.abs() * half.y + m.c2.z.abs() * half.z;
                Aabb::from_center_half(xf.pos, Vec3::new(ex, ey, ez))
            }
            ShapeGeometry::Capsule { half_height, radius } => {
                let axis = xf.rot.rotate(Vec3::new(0.0, *half_height, 0.0));
                let a = xf.pos.sub(axis);
                let b = xf.pos.add(axis);
                let r = Vec3::splat(*radius);
                Aabb::new(a.min(b).sub(r), a.max(b).add(r))
            }
            ShapeGeometry::Cylinder { half_height, radius } => {
                let axis = xf.rot.rotate(Vec3::Y);
                let kx = (1.0 - axis.x * axis.x).max(0.0).sqrt();
                let ky = (1.0 - axis.y * axis.y).max(0.0).sqrt();
                let kz = (1.0 - axis.z * axis.z).max(0.0).sqrt();
                let e = Vec3::new(
                    axis.x.abs() * (*half_height) + (*radius) * kx,
                    axis.y.abs() * (*half_height) + (*radius) * ky,
                    axis.z.abs() * (*half_height) + (*radius) * kz,
                );
                Aabb::from_center_half(xf.pos, e)
            }
            ShapeGeometry::ConvexHull(hull) => {
                hull.compute_aabb_w4(xf)
            }
            ShapeGeometry::TriangleMesh(mesh) => {
                let b = mesh.local_aabb;
                let half = b.extents().mul(0.5);
                let center = xf.transform_point(b.center());
                let m = xf.rot.to_mat3();
                let ex = m.c0.x.abs() * half.x + m.c1.x.abs() * half.y + m.c2.x.abs() * half.z;
                let ey = m.c0.y.abs() * half.x + m.c1.y.abs() * half.y + m.c2.y.abs() * half.z;
                let ez = m.c0.z.abs() * half.x + m.c1.z.abs() * half.y + m.c2.z.abs() * half.z;
                Aabb::from_center_half(center, Vec3::new(ex, ey, ez))
            }
            ShapeGeometry::HeightField(hf) => {
                let b = hf.local_aabb();
                let half = b.extents().mul(0.5);
                let center = xf.transform_point(b.center());
                let m = xf.rot.to_mat3();
                let ex = m.c0.x.abs() * half.x + m.c1.x.abs() * half.y + m.c2.x.abs() * half.z;
                let ey = m.c0.y.abs() * half.x + m.c1.y.abs() * half.y + m.c2.y.abs() * half.z;
                let ez = m.c0.z.abs() * half.x + m.c1.z.abs() * half.y + m.c2.z.abs() * half.z;
                Aabb::from_center_half(center, Vec3::new(ex, ey, ez))
            }
        }
    }

    pub fn bounding_radius(&self) -> f32 {
        match self {
            ShapeGeometry::Sphere { radius } => *radius,
            ShapeGeometry::Box { half } => half.length(),
            ShapeGeometry::Capsule { half_height, radius } => *half_height + *radius,
            ShapeGeometry::Cylinder { half_height, radius } => ((*half_height) * (*half_height) + (*radius) * (*radius)).sqrt(),
            ShapeGeometry::ConvexHull(h) => h.bounding_radius,
            ShapeGeometry::TriangleMesh(m) => m.local_aabb.extents().length() * 0.5,
            ShapeGeometry::HeightField(hf) => hf.local_aabb().extents().length() * 0.5,
        }
    }

    /// Support point in local space for GJK/EPA/CCD sweeps.
    pub fn support_local(&self, dir: Vec3) -> Vec3 {
        match self {
            ShapeGeometry::Sphere { radius } => dir.normalize_or(Vec3::Y).mul(*radius),
            ShapeGeometry::Box { half } => Vec3::new(
                if dir.x >= 0.0 { half.x } else { -half.x },
                if dir.y >= 0.0 { half.y } else { -half.y },
                if dir.z >= 0.0 { half.z } else { -half.z },
            ),
            ShapeGeometry::Capsule { half_height, radius } => {
                let cap = Vec3::new(0.0, if dir.y >= 0.0 { *half_height } else { -(*half_height) }, 0.0);
                cap.add(dir.normalize_or(Vec3::Y).mul(*radius))
            }
            ShapeGeometry::Cylinder { half_height, radius } => {
                let y = if dir.y >= 0.0 { *half_height } else { -(*half_height) };
                let r2 = dir.x * dir.x + dir.z * dir.z;
                if r2 > 1.0e-12 {
                    let s = (*radius) / r2.sqrt();
                    Vec3::new(dir.x * s, y, dir.z * s)
                } else {
                    Vec3::new(*radius, y, 0.0)
                }
            }
            ShapeGeometry::ConvexHull(h) => h.support(dir),
            ShapeGeometry::TriangleMesh(m) => m.local_aabb.center(),
            ShapeGeometry::HeightField(hf) => hf.local_aabb().center(),
        }
    }

    /// Exact analytical mass & local inertia around shape center.
    pub fn compute_mass(&self, density: f32) -> MassData {
        if density <= 0.0 {
            return MassData::ZERO;
        }
        match self {
            ShapeGeometry::Sphere { radius } => {
                let r = *radius;
                let m = density * (4.0 / 3.0) * PI * r * r * r;
                let i = 0.4 * m * r * r;
                MassData { mass: m, center: Vec3::ZERO, inertia: Vec3::splat(i) }
            }
            ShapeGeometry::Box { half } => {
                let sx = 2.0 * half.x;
                let sy = 2.0 * half.y;
                let sz = 2.0 * half.z;
                let m = density * sx * sy * sz;
                let k = m / 12.0;
                MassData {
                    mass: m,
                    center: Vec3::ZERO,
                    inertia: Vec3::new(k * (sy * sy + sz * sz), k * (sx * sx + sz * sz), k * (sx * sx + sy * sy)),
                }
            }
            ShapeGeometry::Capsule { half_height, radius } => {
                let r = *radius;
                let h = 2.0 * (*half_height);
                let cyl_v = PI * r * r * h;
                let sph_v = (4.0 / 3.0) * PI * r * r * r;
                let cyl_m = density * cyl_v;
                let sph_m = density * sph_v;
                let m = cyl_m + sph_m;
                let iy = cyl_m * 0.5 * r * r + sph_m * 0.4 * r * r;
                let ix = cyl_m * (h * h / 12.0 + r * r * 0.25)
                    + sph_m * (0.4 * r * r + (*half_height) * (*half_height) + 0.75 * r * (*half_height));
                MassData { mass: m, center: Vec3::ZERO, inertia: Vec3::new(ix, iy, ix) }
            }
            ShapeGeometry::Cylinder { half_height, radius } => {
                let r = *radius;
                let h = 2.0 * (*half_height);
                let m = density * PI * r * r * h;
                let iy = 0.5 * m * r * r;
                let ix = m * (3.0 * r * r + h * h) / 12.0;
                MassData { mass: m, center: Vec3::ZERO, inertia: Vec3::new(ix, iy, ix) }
            }
            ShapeGeometry::ConvexHull(hull) => hull.compute_mass(density),
            ShapeGeometry::TriangleMesh(_) => MassData::ZERO,
            ShapeGeometry::HeightField(_) => MassData::ZERO,
        }
    }

    /// Analytical ray intersection in world space. Returns Option<(t, world_normal)>.
    pub fn cast_ray(&self, xf: Transform, ray: Ray, max_t: f32) -> Option<(f32, Vec3)> {
        let local_o = xf.inv_transform_point(ray.origin);
        let local_d = xf.rot.inv_rotate(ray.dir);
        let local_ray = Ray { origin: local_o, dir: local_d };
        match self {
            ShapeGeometry::Sphere { radius } => {
                let b = local_o.dot(local_d);
                let c = local_o.dot(local_o) - (*radius) * (*radius);
                let disc = b * b - c;
                if disc < 0.0 { return None; }
                let t = -b - disc.sqrt();
                if t >= 0.0 && t <= max_t {
                    let hit_p = local_o.add(local_d.mul(t));
                    Some((t, xf.rot.rotate(hit_p.normalize_or(Vec3::Y))))
                } else {
                    None
                }
            }
            ShapeGeometry::Box { half } => {
                let inv = local_ray.inv_dir();
                let mut tmin: f32 = 0.0;
                let mut tmax: f32 = max_t;
                let mut hit_axis: usize = 0;
                let mut hit_sign: f32 = 1.0;

                for axis in 0..3 {
                    if axis >= 3 { break; }
                    let o = local_o.comp(axis);
                    let id = inv.comp(axis);
                    let h = half.comp(axis);
                    let mut t1 = (-h - o) * id;
                    let mut t2 = (h - o) * id;
                    let mut s: f32 = -1.0;
                    if t1 > t2 {
                        let tmp = t1; t1 = t2; t2 = tmp;
                        s = 1.0;
                    }
                    if t1 > tmin {
                        tmin = t1;
                        hit_axis = axis;
                        hit_sign = s;
                    }
                    if t2 < tmax { tmax = t2; }
                    if tmin > tmax { return None; }
                }
                let ln = if hit_axis == 0 {
                    Vec3::new(hit_sign, 0.0, 0.0)
                } else if hit_axis == 1 {
                    Vec3::new(0.0, hit_sign, 0.0)
                } else {
                    Vec3::new(0.0, 0.0, hit_sign)
                };
                Some((tmin, xf.rot.rotate(ln)))
            }
            ShapeGeometry::Capsule { half_height, radius } => {
                // Ray vs cylinder body + 2 hemispherical caps along local Y.
                let mut best_t = max_t + 1.0;
                let mut best_n = Vec3::Y;
                let hh = *half_height;
                let r = *radius;
                let a = local_d.x * local_d.x + local_d.z * local_d.z;
                let b = local_o.x * local_d.x + local_o.z * local_d.z;
                let c = local_o.x * local_o.x + local_o.z * local_o.z - r * r;
                let disc = b * b - a * c;
                if a > 1.0e-10 && disc >= 0.0 {
                    let t = (-b - disc.sqrt()) / a;
                    if t >= 0.0 && t < best_t {
                        let py = local_o.y + local_d.y * t;
                        if py >= -hh && py <= hh {
                            best_t = t;
                            let p = local_o.add(local_d.mul(t));
                            best_n = Vec3::new(p.x, 0.0, p.z).normalize_or(Vec3::X);
                        }
                    }
                }
                let caps = [-hh, hh];
                for ci in 0..2 {
                    let oc = Vec3::new(local_o.x, local_o.y - caps[ci], local_o.z);
                    let cb = oc.dot(local_d);
                    let cc = oc.dot(oc) - r * r;
                    let cd = cb * cb - cc;
                    if cd >= 0.0 {
                        let t = -cb - cd.sqrt();
                        if t >= 0.0 && t < best_t {
                            best_t = t;
                            let p = oc.add(local_d.mul(t));
                            best_n = p.normalize_or(Vec3::Y);
                        }
                    }
                }
                if best_t <= max_t {
                    Some((best_t, xf.rot.rotate(best_n)))
                } else {
                    None
                }
            }
            ShapeGeometry::Cylinder { half_height, radius } => {
                let mut best_t = max_t + 1.0;
                let mut best_n = Vec3::Y;
                let hh = *half_height;
                let r = *radius;
                let a = local_d.x * local_d.x + local_d.z * local_d.z;
                let b = local_o.x * local_d.x + local_o.z * local_d.z;
                let c = local_o.x * local_o.x + local_o.z * local_o.z - r * r;
                let disc = b * b - a * c;
                if a > 1.0e-10 && disc >= 0.0 {
                    let t = (-b - disc.sqrt()) / a;
                    if t >= 0.0 && t < best_t {
                        let py = local_o.y + local_d.y * t;
                        if py >= -hh && py <= hh {
                            best_t = t;
                            let p = local_o.add(local_d.mul(t));
                            best_n = Vec3::new(p.x, 0.0, p.z).normalize_or(Vec3::X);
                        }
                    }
                }
                if local_d.y.abs() > 1.0e-8 {
                    let caps = [(-hh, -1.0_f32), (hh, 1.0_f32)];
                    for ci in 0..2 {
                        let t = (caps[ci].0 - local_o.y) / local_d.y;
                        if t >= 0.0 && t < best_t {
                            let px = local_o.x + local_d.x * t;
                            let pz = local_o.z + local_d.z * t;
                            if px * px + pz * pz <= r * r {
                                best_t = t;
                                best_n = Vec3::new(0.0, caps[ci].1, 0.0);
                            }
                        }
                    }
                }
                if best_t <= max_t {
                    Some((best_t, xf.rot.rotate(best_n)))
                } else {
                    None
                }
            }
            ShapeGeometry::ConvexHull(hull) => {
                // Slab clipping against all convex hull face half-spaces.
                let mut tmin: f32 = 0.0;
                let mut tmax: f32 = max_t;
                let mut hit_n = Vec3::Y;
                for fi in 0..hull.faces.len() {
                    let n = hull.faces[fi].normal;
                    let d = hull.faces[fi].d;
                    let numer = d - n.dot(local_o);
                    let denom = n.dot(local_d);
                    if denom.abs() < 1.0e-9 {
                        if numer < 0.0 { return None; }
                    } else {
                        let t = numer / denom;
                        if denom < 0.0 {
                            if t > tmin {
                                tmin = t;
                                hit_n = n;
                            }
                        } else if t < tmax {
                            tmax = t;
                        }
                        if tmin > tmax { return None; }
                    }
                }
                Some((tmin, xf.rot.rotate(hit_n)))
            }
            ShapeGeometry::TriangleMesh(mesh) => {
                if let Some((t, ln, _)) = mesh.cast_ray(local_ray, max_t) {
                    Some((t, xf.rot.rotate(ln)))
                } else {
                    None
                }
            }
            ShapeGeometry::HeightField(hf) => {
                // DDA grid traversal across heightfield cells.
                let b = hf.local_aabb();
                let inv = local_ray.inv_dir();
                let Some(t_enter) = b.ray_intersect(local_o, inv, max_t) else { return None; };
                let step_len = (hf.cell_x.min(hf.cell_z)) * 0.5;
                let mut t = t_enter;
                let mut prev_above = true;
                while t <= max_t {
                    let p = local_o.add(local_d.mul(t));
                    if let Some((h, n)) = hf.sample(p.x, p.z) {
                        if p.y <= h {
                            if !prev_above {
                                return Some((t, xf.rot.rotate(n)));
                            }
                            // Binary refine inside [max(0, t - step_len), t]
                            let mut lo = (t - step_len).max(0.0);
                            let mut hi = t;
                            for _ in 0..8 {
                                let mid = 0.5 * (lo + hi);
                                let mp = local_o.add(local_d.mul(mid));
                                if let Some((mh, _)) = hf.sample(mp.x, mp.z) {
                                    if mp.y <= mh { hi = mid; } else { lo = mid; }
                                } else {
                                    lo = mid;
                                }
                            }
                            let fp = local_o.add(local_d.mul(hi));
                            let fn_vec = if let Some((_, nn)) = hf.sample(fp.x, fp.z) { nn } else { n };
                            return Some((hi, xf.rot.rotate(fn_vec)));
                        }
                        prev_above = true;
                    } else {
                        prev_above = true;
                    }
                    t += step_len;
                }
                None
            }
        }
    }
}

#[test]
fn test_shapes_hull_mesh_hf_mass() {
    // 1. Box mass check: 2x2x2 cube of density 1 => mass 8, I = 8*(4+4)/12 = 5.3333
    let box_geo = ShapeGeometry::Box { half: Vec3::ONE };
    let bm = box_geo.compute_mass(1.0);
    assert!((bm.mass - 8.0).abs() < 1.0e-4);
    assert!((bm.inertia.x - 16.0 / 3.0).abs() < 1.0e-3);

    // 2. Quickhull from 200 points on a sphere (exceeds Box3D's 128-vertex hard cap!)
    let mut rng = Rng::new(42);
    let mut pts: Vec<Vec3> = Vec::new();
    for _ in 0..200 {
        let v = Vec3::new(rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0), rng.range_f32(-1.0, 1.0)).normalize();
        pts.push(v);
    }
    let hull = ConvexHull::from_points(&pts);
    assert!(hull.vertices.len() > 128);
    let hm = hull.compute_mass(1.0);
    // Unit sphere volume is ~4.188; 200-vert hull should be ~3.9-4.18
    assert!(hm.mass > 3.5 && hm.mass < 4.25);

    // 3. HeightField O(1) sample and crater dig
    let mut hf = HeightField::new(5, 5, 2.0, 2.0, vec![0.0; 25]);
    hf.set_height(2, 2, -2.0);
    let (h, _) = hf.sample(0.0, 0.0).unwrap();
    assert!((h + 2.0).abs() < 1.0e-4);

    // 4. TriangleMesh BVH + internal edge welding on 2-triangle quad
    let verts = vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 0.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(0.0, 0.0, 2.0),
    ];
    let mesh = TriangleMesh::new(verts, vec![0, 2, 1, 0, 3, 2]);
    // Diagonal edge (0-2) is shared and coplanar => welded internal edge!
    assert!((mesh.edge_flags[0] | mesh.edge_flags[1]) != 0);
    let ray = Ray::new(Vec3::new(0.5, 5.0, 0.5), Vec3::new(0.0, -1.0, 0.0));
    let (t, n, _) = mesh.cast_ray(ray, 20.0).unwrap();
    assert!((t - 5.0).abs() < 1.0e-4);
    assert!(n.y > 0.99);
}
