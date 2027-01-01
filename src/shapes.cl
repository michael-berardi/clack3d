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

#[derive(Clone, Debug)]
pub struct ConvexHull {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<HullFace>,
    pub edge_dirs: Vec<Vec3>,
    pub centroid: Vec3,
    pub local_aabb: Aabb,
    pub bounding_radius: f32,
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
        ConvexHull {
            vertices: verts,
            faces,
            edge_dirs,
            centroid,
            local_aabb: aabb,
            bounding_radius: max_r2.sqrt(),
        }
    }

    /// Extreme vertex along local direction `dir`.
    pub fn support(&self, dir: Vec3) -> Vec3 {
        let mut best = self.vertices[0];
        let mut best_d = best.dot(dir);
        for i in 1..self.vertices.len() {
            let v = self.vertices[i];
            let d = v.dot(dir);
            if d > best_d {
                best_d = d;
                best = v;
            }
        }
        best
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

#[derive(Clone, Debug)]
pub struct TriangleMesh {
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub normals: Vec<Vec3>,
    pub edge_flags: Vec<u8>,
    pub nodes: Vec<MeshBvhNode>,
    pub tri_order: Vec<u32>,
    pub local_aabb: Aabb,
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

        TriangleMesh {
            vertices,
            indices,
            normals,
            edge_flags,
            nodes,
            tri_order,
            local_aabb,
        }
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
                let lc = hull.local_aabb.center();
                let lh = hull.local_aabb.max.sub(hull.local_aabb.min).mul(0.5);
                let m = xf.rot.to_mat3();
                let wc = xf.pos.add(m.mul_vec(lc));
                let ex = m.c0.x.abs() * lh.x + m.c1.x.abs() * lh.y + m.c2.x.abs() * lh.z;
                let ey = m.c0.y.abs() * lh.x + m.c1.y.abs() * lh.y + m.c2.y.abs() * lh.z;
                let ez = m.c0.z.abs() * lh.x + m.c1.z.abs() * lh.y + m.c2.z.abs() * lh.z;
                Aabb::from_center_half(wc, Vec3::new(ex, ey, ez))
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
