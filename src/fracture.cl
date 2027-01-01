// Clack3D — 3D Voronoi Convex Fracture & Structural Support Graph.
//
// Exact 3D convex polyhedron half-space clipping (Sutherland-Hodgman on 3D polyhedron faces)
// producing watertight, centered ConvexHull shards with material-specific fracture styles
// (Concrete, Masonry, Timber, Glass, Steel), plus a topological/vertical-load SupportGraph.

use crate::handle::*;
use crate::math::*;
use crate::shapes::*;
use crate::world::*;

/// Material fracture pattern controlling Voronoi seed layout and anisotropy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MaterialFractureStyle {
    /// Isotropic chunks moderately clustered around the impact point.
    Concrete,
    /// Layered horizontal courses with staggered block-like mortar lines.
    Masonry,
    /// Anisotropic grain-aligned fibrous splinters elongated along the longest box axis.
    Timber,
    /// Sharp radial and concentric spiderweb shards radiating from the impact point.
    Glass,
    /// Fewer, heavier, mildly elongated ductile tear chunks with wider seed spacing.
    Steel,
}

/// Single convex polyhedral shard produced by 3D Voronoi fracture.
#[derive(Clone, Debug)]
pub struct FractureShard {
    /// Local-space convex hull centered around the shard's center of mass.
    pub hull: ConvexHull,
    /// Shard center of mass offset in the original unfractured box's local frame.
    pub center_offset: Vec3,
    /// Exact polyhedral volume of the shard.
    pub volume: f32,
    /// Fraction of the original box volume in (0, 1].
    pub volume_fraction: f32,
}

// =========================================================================
// Internal Exact 3D Convex Polyhedron Representation & Half-Space Clipper
// =========================================================================

#[derive(Clone, Debug)]
struct PolyFace {
    normal: Vec3,
    verts: Vec<Vec3>,
}

#[derive(Clone, Debug)]
struct ConvexPoly {
    faces: Vec<PolyFace>,
}

fn poly_area_sq(verts: &[Vec3]) -> f32 {
    if verts.len() < 3 {
        return 0.0;
    }
    let v0 = verts[0];
    let mut sum = Vec3::ZERO;
    for k in 1..(verts.len() - 1) {
        let e1 = verts[k].sub(v0);
        let e2 = verts[k + 1].sub(v0);
        sum = sum.add(e1.cross(e2));
    }
    0.25 * sum.length_sq()
}

fn dedup_ring(raw: Vec<Vec3>, eps_sq: f32) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::new();
    for i in 0..raw.len() {
        let p = raw[i];
        if out.is_empty() || out[out.len() - 1].distance_sq(p) > eps_sq {
            out.push(p);
        }
    }
    while out.len() > 1 && out[0].distance_sq(out[out.len() - 1]) <= eps_sq {
        out.pop();
    }
    out
}

fn push_unique_pt(pts: &mut Vec<Vec3>, p: Vec3, eps_sq: f32) {
    for i in 0..pts.len() {
        if pts[i].distance_sq(p) <= eps_sq {
            return;
        }
    }
    pts.push(p);
}

impl ConvexPoly {
    /// Build an exact 6-face CCW outward-oriented box polyhedron for `[-half, +half]`.
    fn from_box(half: Vec3) -> ConvexPoly {
        let hx = half.x;
        let hy = half.y;
        let hz = half.z;
        let v0 = Vec3::new(-hx, -hy, -hz);
        let v1 = Vec3::new( hx, -hy, -hz);
        let v2 = Vec3::new( hx,  hy, -hz);
        let v3 = Vec3::new(-hx,  hy, -hz);
        let v4 = Vec3::new(-hx, -hy,  hz);
        let v5 = Vec3::new( hx, -hy,  hz);
        let v6 = Vec3::new( hx,  hy,  hz);
        let v7 = Vec3::new(-hx,  hy,  hz);

        // Every face is strictly CCW when viewed from outside (+normal).
        let faces = vec![
            PolyFace { normal: Vec3::new( 1.0,  0.0,  0.0), verts: vec![v1, v2, v6, v5] },
            PolyFace { normal: Vec3::new(-1.0,  0.0,  0.0), verts: vec![v0, v4, v7, v3] },
            PolyFace { normal: Vec3::new( 0.0,  1.0,  0.0), verts: vec![v3, v7, v6, v2] },
            PolyFace { normal: Vec3::new( 0.0, -1.0,  0.0), verts: vec![v0, v1, v5, v4] },
            PolyFace { normal: Vec3::new( 0.0,  0.0,  1.0), verts: vec![v4, v5, v6, v7] },
            PolyFace { normal: Vec3::new( 0.0,  0.0, -1.0), verts: vec![v0, v3, v2, v1] },
        ];
        ConvexPoly { faces }
    }

    /// Maximum Euclidean distance from `origin` to any vertex in this polyhedron.
    fn max_radius_from(&self, origin: Vec3) -> f32 {
        let mut max_r2: f32 = 0.0;
        for fi in 0..self.faces.len() {
            let fv = &self.faces[fi].verts;
            for vi in 0..fv.len() {
                let d2 = fv[vi].distance_sq(origin);
                if d2 > max_r2 {
                    max_r2 = d2;
                }
            }
        }
        max_r2.sqrt()
    }

    /// Exact 3D Sutherland-Hodgman half-space clip retaining `normal.dot(p) <= d`.
    /// Returns `false` if the clipped polyhedron is empty or degenerate.
    fn clip_half_space(&mut self, normal: Vec3, d: f32, scale_eps: f32) -> bool {
        if self.faces.len() < 4 {
            return false;
        }
        let mut min_dist: f32 = 1.0e30;
        let mut max_dist: f32 = -1.0e30;
        for fi in 0..self.faces.len() {
            let fv = &self.faces[fi].verts;
            for vi in 0..fv.len() {
                let sd = normal.dot(fv[vi]) - d;
                if sd < min_dist { min_dist = sd; }
                if sd > max_dist { max_dist = sd; }
            }
        }

        // Completely inside half-space -> unchanged.
        if max_dist <= scale_eps {
            return true;
        }
        // Completely outside or tangent on outside -> empty.
        if min_dist >= -scale_eps {
            self.faces.clear();
            return false;
        }

        let weld_eps_sq = (scale_eps * 2.0) * (scale_eps * 2.0);
        let plane_tol = scale_eps * 4.0;
        let min_area_sq = scale_eps * scale_eps * 1.0e-2;

        let mut next_faces: Vec<PolyFace> = Vec::new();
        let mut cap_pts: Vec<Vec3> = Vec::new();

        for fi in 0..self.faces.len() {
            let face_n = self.faces[fi].normal;
            let fv = &self.faces[fi].verts;
            let n = fv.len();
            if n < 3 {
                continue;
            }
            let mut clipped: Vec<Vec3> = Vec::new();
            let mut prev = fv[n - 1];
            let mut prev_d = normal.dot(prev) - d;

            for vi in 0..n {
                let cur = fv[vi];
                let cur_d = normal.dot(cur) - d;
                let prev_in = prev_d <= 0.0;
                let cur_in = cur_d <= 0.0;

                if prev_in != cur_in {
                    let denom = prev_d - cur_d;
                    let t = if denom.abs() > 1.0e-12 {
                        (prev_d / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let hit = prev.lerp(cur, t);
                    clipped.push(hit);
                    push_unique_pt(&mut cap_pts, hit, weld_eps_sq);
                }
                if cur_in {
                    clipped.push(cur);
                    if cur_d.abs() <= plane_tol {
                        push_unique_pt(&mut cap_pts, cur, weld_eps_sq);
                    }
                }
                prev = cur;
                prev_d = cur_d;
            }

            let clean = dedup_ring(clipped, weld_eps_sq);
            if clean.len() >= 3 && poly_area_sq(&clean) > min_area_sq {
                next_faces.push(PolyFace { normal: face_n, verts: clean });
            }
        }

        // Build exact CCW cap polygon on the cutting plane.
        if cap_pts.len() >= 3 {
            let mut c = Vec3::ZERO;
            for i in 0..cap_pts.len() {
                c = c.add(cap_pts[i]);
            }
            c = c.mul(1.0 / (cap_pts.len() as f32));

            let (t1, raw_t2) = normal.tangent_basis();
            // Ensure (t1, t2, normal) is strictly right-handed so ascending atan2 is CCW around +normal.
            let t2 = if t1.cross(raw_t2).dot(normal) < 0.0 { raw_t2.neg() } else { raw_t2 };

            let mut indexed: Vec<(f32, usize)> = Vec::new();
            for i in 0..cap_pts.len() {
                let rel = cap_pts[i].sub(c);
                let ang = rel.dot(t2).atan2(rel.dot(t1));
                indexed.push((ang, i));
            }
            indexed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut ordered: Vec<Vec3> = Vec::new();
            for i in 0..indexed.len() {
                ordered.push(cap_pts[indexed[i].1]);
            }
            let cap_clean = dedup_ring(ordered, weld_eps_sq);
            if cap_clean.len() >= 3 && poly_area_sq(&cap_clean) > min_area_sq {
                next_faces.push(PolyFace { normal, verts: cap_clean });
            }
        }

        self.faces = next_faces;
        self.faces.len() >= 4
    }

    /// Unscale from anisotropic Voronoi metric back to world/box local space and
    /// convert into a COM-centered `ConvexHull`, returning `(hull, com_offset, volume)`.
    fn into_centered_hull(self, inv_scale: Vec3, weld_eps: f32) -> Option<(ConvexHull, Vec3, f32)> {
        if self.faces.len() < 4 {
            return None;
        }
        let weld_sq = weld_eps * weld_eps;

        // 1. Apply inverse scale to all face polygons and weld shared vertices.
        let mut raw_verts: Vec<Vec3> = Vec::new();
        let mut face_indices: Vec<Vec<u32>> = Vec::new();
        for fi in 0..self.faces.len() {
            let fv = &self.faces[fi].verts;
            if fv.len() < 3 {
                continue;
            }
            let mut ring: Vec<u32> = Vec::new();
            for vi in 0..fv.len() {
                let p = fv[vi].mul_vec(inv_scale);
                let mut found: i32 = -1;
                for ri in 0..raw_verts.len() {
                    if raw_verts[ri].distance_sq(p) <= weld_sq {
                        found = ri as i32;
                        break;
                    }
                }
                let idx = if found >= 0 {
                    found as u32
                } else {
                    let id = raw_verts.len() as u32;
                    raw_verts.push(p);
                    id
                };
                if ring.is_empty() || ring[ring.len() - 1] != idx {
                    ring.push(idx);
                }
            }
            while ring.len() > 1 && ring[0] == ring[ring.len() - 1] {
                ring.pop();
            }
            if ring.len() >= 3 {
                face_indices.push(ring);
            }
        }

        if raw_verts.len() < 4 || face_indices.len() < 4 {
            return None;
        }

        // 2. Compute vertex average as interior reference point, then exact volume and COM.
        let mut ref_p = Vec3::ZERO;
        for i in 0..raw_verts.len() {
            ref_p = ref_p.add(raw_verts[i]);
        }
        ref_p = ref_p.mul(1.0 / (raw_verts.len() as f32));

        let mut vol6: f32 = 0.0;
        let mut com_num = Vec3::ZERO;
        let mut oriented_faces: Vec<(Vec3, Vec<u32>)> = Vec::new();

        for fi in 0..face_indices.len() {
            let mut ring = face_indices[fi].clone();
            let p0 = raw_verts[ring[0] as usize];
            let mut area_vec = Vec3::ZERO;
            for k in 1..(ring.len() - 1) {
                let e1 = raw_verts[ring[k] as usize].sub(p0);
                let e2 = raw_verts[ring[k + 1] as usize].sub(p0);
                area_vec = area_vec.add(e1.cross(e2));
            }
            let len_sq = area_vec.length_sq();
            if len_sq <= 1.0e-14 {
                continue;
            }
            let mut n = area_vec.mul(1.0 / len_sq.sqrt());
            // Ensure outward orientation away from interior reference point.
            if n.dot(p0.sub(ref_p)) < 0.0 {
                n = n.neg();
                ring.reverse();
            }
            let v0 = raw_verts[ring[0] as usize].sub(ref_p);
            for k in 1..(ring.len() - 1) {
                let v1 = raw_verts[ring[k] as usize].sub(ref_p);
                let v2 = raw_verts[ring[k + 1] as usize].sub(ref_p);
                let dv6 = v0.dot(v1.cross(v2));
                vol6 = vol6 + dv6;
                com_num = com_num.add(v0.add(v1).add(v2).mul(dv6 * 0.25));
            }
            oriented_faces.push((n, ring));
        }

        let volume = vol6 / 6.0;
        if !volume.is_finite() || volume <= 1.0e-9 || oriented_faces.len() < 4 {
            return None;
        }
        let com = ref_p.add(com_num.mul(1.0 / vol6));

        // 3. Center vertices around COM and build finalized ConvexHull.
        let mut verts: Vec<Vec3> = Vec::new();
        let mut aabb = Aabb::EMPTY;
        let mut sum = Vec3::ZERO;
        let mut max_r2: f32 = 0.0;
        for i in 0..raw_verts.len() {
            let lv = raw_verts[i].sub(com);
            aabb = aabb.include_point(lv);
            sum = sum.add(lv);
            let r2 = lv.length_sq();
            if r2 > max_r2 {
                max_r2 = r2;
            }
            verts.push(lv);
        }
        let centroid = sum.mul(1.0 / (verts.len() as f32));

        let mut faces: Vec<HullFace> = Vec::new();
        let mut edge_dirs: Vec<Vec3> = Vec::new();
        for fi in 0..oriented_faces.len() {
            let n = oriented_faces[fi].0;
            let fv = oriented_faces[fi].1.clone();
            // Compute average plane offset across face vertices for numerical tightness.
            let mut d_sum: f32 = 0.0;
            for k in 0..fv.len() {
                d_sum = d_sum + n.dot(verts[fv[k] as usize]);
            }
            let d = d_sum / (fv.len() as f32);

            let fn_len = fv.len();
            for k in 0..fn_len {
                let a = verts[fv[k] as usize];
                let b = verts[fv[(k + 1) % fn_len] as usize];
                let dir = b.sub(a).normalize();
                if dir.length_sq() < 0.5 {
                    continue;
                }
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
            faces.push(HullFace { normal: n, d, verts: fv });
        }

        let hull = ConvexHull {
            vertices: verts,
            faces,
            edge_dirs,
            centroid,
            local_aabb: aabb,
            bounding_radius: max_r2.sqrt(),
        };
        Some((hull, com, volume))
    }
}

// =========================================================================
// Style-Driven Voronoi Seed Generation
// =========================================================================

fn style_anisotropy_scale(half: Vec3, style: MaterialFractureStyle) -> Vec3 {
    match style {
        MaterialFractureStyle::Concrete => Vec3::ONE,
        MaterialFractureStyle::Masonry => Vec3::new(0.85, 1.35, 0.85),
        MaterialFractureStyle::Timber => {
            // Compress longest axis in Voronoi space so unscaled shards elongate into splinters.
            if half.x >= half.y && half.x >= half.z {
                Vec3::new(0.24, 1.0, 1.0)
            } else if half.y >= half.x && half.y >= half.z {
                Vec3::new(1.0, 0.24, 1.0)
            } else {
                Vec3::new(1.0, 1.0, 0.24)
            }
        }
        MaterialFractureStyle::Glass => Vec3::ONE,
        MaterialFractureStyle::Steel => {
            if half.x >= half.y && half.x >= half.z {
                Vec3::new(0.65, 1.0, 1.0)
            } else if half.y >= half.x && half.y >= half.z {
                Vec3::new(1.0, 0.65, 1.0)
            } else {
                Vec3::new(1.0, 1.0, 0.65)
            }
        }
    }
}

fn rand_unit_vec(rng: &mut Rng) -> Vec3 {
    let u = rng.range_f32(-1.0, 1.0);
    let phi = rng.range_f32(0.0, TAU);
    let s = (1.0 - u * u).max(0.0).sqrt();
    Vec3::new(s * phi.cos(), u, s * phi.sin())
}

fn generate_voronoi_sites(
    scaled_half: Vec3,
    count: usize,
    style: MaterialFractureStyle,
    scaled_impact: Vec3,
    seed: u64,
) -> Vec<Vec3> {
    let mut rng = Rng::new(seed ^ 0x517cc1b727220a95);
    let margin = scaled_half.mul(0.96);
    let diag = scaled_half.length() * 2.0;
    let min_sep_sq = (diag * 1.0e-3).max(1.0e-4) * (diag * 1.0e-3).max(1.0e-4);

    let mut sites: Vec<Vec3> = Vec::new();
    let mut attempts: usize = 0;
    let max_attempts = count * 24 + 64;

    // Precompute masonry course count if needed.
    let courses = ((count as f32).cbrt().ceil() as usize).max(2);

    while sites.len() < count && attempts < max_attempts {
        let idx = sites.len();
        attempts += 1;

        let candidate = match style {
            MaterialFractureStyle::Concrete => {
                // Half clustered around impact with power falloff, half uniform across volume.
                if idx * 2 < count {
                    let r = rng.next_f32() * rng.next_f32() * diag * 0.45;
                    let dir = rand_unit_vec(&mut rng);
                    scaled_impact.add(dir.mul(r))
                } else {
                    Vec3::new(
                        rng.range_f32(-margin.x, margin.x),
                        rng.range_f32(-margin.y, margin.y),
                        rng.range_f32(-margin.z, margin.z),
                    )
                }
            }
            MaterialFractureStyle::Masonry => {
                // Stratified horizontal courses with brick-like staggered X offsets.
                let layer = idx % courses;
                let y_norm = ((layer as f32) + 0.5) / (courses as f32);
                let y = -margin.y + y_norm * (2.0 * margin.y) + rng.range_f32(-0.08, 0.08) * (2.0 * margin.y / (courses as f32));
                let stagger = if (layer % 2) == 1 { 0.25 } else { 0.0 };
                let x_raw = rng.next_f32() + stagger;
                let x_wrapped = if x_raw > 1.0 { x_raw - 1.0 } else { x_raw };
                let x = -margin.x + x_wrapped * (2.0 * margin.x);
                let z = rng.range_f32(-margin.z, margin.z);
                Vec3::new(x, y, z)
            }
            MaterialFractureStyle::Timber => {
                // Slight clustering near impact plus fibrous random positions.
                let p = Vec3::new(
                    rng.range_f32(-margin.x, margin.x),
                    rng.range_f32(-margin.y, margin.y),
                    rng.range_f32(-margin.z, margin.z),
                );
                if idx * 3 < count {
                    p.lerp(scaled_impact, 0.35 * rng.next_f32())
                } else {
                    p
                }
            }
            MaterialFractureStyle::Glass => {
                // Radial spiderweb: concentric rings and angular rays around impact point.
                if idx == 0 {
                    scaled_impact.add(rand_unit_vec(&mut rng).mul(diag * 0.02))
                } else {
                    let rays = ((count as f32).sqrt().ceil() as usize).max(4);
                    let ring = (idx - 1) / rays;
                    let ray = (idx - 1) % rays;
                    let ring_count = ((count - 1) / rays + 1) as f32;
                    let r_frac = (((ring as f32) + 0.55) / ring_count).clamp(0.08, 1.0);
                    let r = r_frac * r_frac * diag * 0.55 + rng.range_f32(-0.03, 0.03) * diag;
                    let theta = ((ray as f32) / (rays as f32)) * TAU + rng.range_f32(-0.18, 0.18);
                    // Build radial plane perpendicular to thinnest box axis (ideal for glass panes)
                    // or impact normal.
                    let (u_ax, v_ax, w_ax) = if scaled_half.z <= scaled_half.x && scaled_half.z <= scaled_half.y {
                        (Vec3::X, Vec3::Y, Vec3::Z)
                    } else if scaled_half.x <= scaled_half.y {
                        (Vec3::Y, Vec3::Z, Vec3::X)
                    } else {
                        (Vec3::X, Vec3::Z, Vec3::Y)
                    };
                    let offset = u_ax.mul(r * theta.cos())
                        .add(v_ax.mul(r * theta.sin()))
                        .add(w_ax.mul(rng.range_f32(-0.35, 0.35) * scaled_half.dot(w_ax).abs()));
                    scaled_impact.add(offset)
                }
            }
            MaterialFractureStyle::Steel => {
                // Well-spaced ductile chunks: pick farthest of 3 random candidates (Mitchell's best-candidate).
                let mut best_p = Vec3::new(
                    rng.range_f32(-margin.x, margin.x),
                    rng.range_f32(-margin.y, margin.y),
                    rng.range_f32(-margin.z, margin.z),
                );
                if !sites.is_empty() {
                    let mut best_min_d2: f32 = -1.0;
                    for _ in 0..4 {
                        let cand = Vec3::new(
                            rng.range_f32(-margin.x, margin.x),
                            rng.range_f32(-margin.y, margin.y),
                            rng.range_f32(-margin.z, margin.z),
                        );
                        let mut min_d2: f32 = 1.0e30;
                        for j in 0..sites.len() {
                            let d2 = cand.distance_sq(sites[j]);
                            if d2 < min_d2 { min_d2 = d2; }
                        }
                        if min_d2 > best_min_d2 {
                            best_min_d2 = min_d2;
                            best_p = cand;
                        }
                    }
                }
                best_p
            }
        };

        let clamped = candidate.clamp(margin.neg(), margin);
        let mut too_close = false;
        for j in 0..sites.len() {
            if clamped.distance_sq(sites[j]) < min_sep_sq {
                too_close = true;
                break;
            }
        }
        if !too_close {
            sites.push(clamped);
        }
    }

    // Fallback if site rejection stopped short.
    while sites.len() < count {
        let p = Vec3::new(
            rng.range_f32(-margin.x, margin.x),
            rng.range_f32(-margin.y, margin.y),
            rng.range_f32(-margin.z, margin.z),
        );
        sites.push(p);
    }

    sites
}

// =========================================================================
// Public 3D Voronoi Fracture API
// =========================================================================

/// Fracture an axis-aligned box `[-half, +half]` into up to `count` exact 3D Voronoi convex shards.
///
/// Uses exact Sutherland-Hodgman 3D polyhedron half-space clipping in a style-dependent
/// Voronoi metric space, conserving total box volume to within numerical precision (<< 1%).
pub fn fracture_box(
    half: Vec3,
    count: usize,
    style: MaterialFractureStyle,
    impact_local: Vec3,
    seed: u64,
) -> Vec<FractureShard> {
    let safe_half = Vec3::new(
        half.x.abs().max(1.0e-3),
        half.y.abs().max(1.0e-3),
        half.z.abs().max(1.0e-3),
    );
    let total_vol = 8.0 * safe_half.x * safe_half.y * safe_half.z;

    if count <= 1 {
        let poly = ConvexPoly::from_box(safe_half);
        if let Some((hull, com, vol)) = poly.into_centered_hull(Vec3::ONE, 1.0e-5) {
            return vec![FractureShard {
                hull,
                center_offset: com,
                volume: vol,
                volume_fraction: (vol / total_vol).clamp(0.0, 1.0),
            }];
        }
        return Vec::new();
    }

    let scale = style_anisotropy_scale(safe_half, style);
    let inv_scale = Vec3::new(1.0 / scale.x, 1.0 / scale.y, 1.0 / scale.z);
    let scaled_half = safe_half.mul_vec(scale);
    let clamped_impact = impact_local.clamp(safe_half.neg(), safe_half);
    let scaled_impact = clamped_impact.mul_vec(scale);

    let sites = generate_voronoi_sites(scaled_half, count, style, scaled_impact, seed);
    let n_sites = sites.len();
    let base_diag = scaled_half.length() * 2.0;
    let clip_eps = (base_diag * 1.0e-5).max(1.0e-6);
    let weld_eps = (safe_half.length() * 2.0e-4).max(1.0e-5);

    let mut shards: Vec<FractureShard> = Vec::new();

    for i in 0..n_sites {
        let si = sites[i];
        // Sort neighbor sites by squared distance from site i so tight cells form early
        // and distant half-spaces can be skipped with an exact radius bound.
        let mut neighbors: Vec<(f32, usize)> = Vec::new();
        for j in 0..n_sites {
            if j == i { continue; }
            neighbors.push((si.distance_sq(sites[j]), j));
        }
        neighbors.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut poly = ConvexPoly::from_box(scaled_half);
        let mut max_r = poly.max_radius_from(si);
        let mut alive = true;

        for ni in 0..neighbors.len() {
            let d2 = neighbors[ni].0;
            let dist = d2.sqrt();
            if dist <= 1.0e-7 {
                continue;
            }
            // Exact early-out: if half-distance exceeds current max vertex radius from site i,
            // neither this plane nor any farther plane can intersect the polyhedron.
            if 0.5 * dist > max_r + clip_eps * 2.0 {
                break;
            }
            let sj = sites[neighbors[ni].1];
            let plane_n = sj.sub(si).mul(1.0 / dist);
            let mid = si.add(sj).mul(0.5);
            let plane_d = plane_n.dot(mid);

            if !poly.clip_half_space(plane_n, plane_d, clip_eps) {
                alive = false;
                break;
            }
            max_r = poly.max_radius_from(si);
        }

        if !alive {
            continue;
        }

        if let Some((hull, com, vol)) = poly.into_centered_hull(inv_scale, weld_eps) {
            let frac = vol / total_vol;
            if frac > 1.0e-5 {
                shards.push(FractureShard {
                    hull,
                    center_offset: com,
                    volume: vol,
                    volume_fraction: frac,
                });
            }
        }
    }

    shards
}

/// Spawn precomputed fracture shards into a `PhysicsWorld` as dynamic ConvexHull bodies.
pub fn spawn_fracture_shards(
    world: &mut PhysicsWorld,
    parent_transform: Transform,
    shards: &[FractureShard],
    material: Material,
    base_vel: Vec3,
    base_ang_vel: Vec3,
    impact_world: Vec3,
    radial_impulse: f32,
) -> Vec<BodyId> {
    let mut ids: Vec<BodyId> = Vec::new();
    for i in 0..shards.len() {
        let shard = &shards[i];
        let world_pos = parent_transform.transform_point(shard.center_offset);
        let rel = world_pos.sub(parent_transform.pos);
        let vel = base_vel.add(base_ang_vel.cross(rel));

        let mut bdef = BodyDef::dynamic(world_pos);
        bdef.rot = parent_transform.rot;
        bdef.vel = vel;
        bdef.ang_vel = base_ang_vel;
        let bid = world.create_body(bdef);

        let mut sdef = ShapeDef::new(ShapeGeometry::ConvexHull(shard.hull.clone()));
        sdef.material = material;
        world.attach_shape(bid, sdef);

        if radial_impulse > 0.0 {
            let away = world_pos.sub(impact_world);
            let dist = away.length();
            let dir = if dist > 1.0e-5 {
                away.mul(1.0 / dist)
            } else {
                Vec3::Y
            };
            let falloff = 1.0 / (1.0 + dist);
            let imp = dir.mul(radial_impulse * shard.volume_fraction * falloff);
            world.apply_impulse(bid, imp, world_pos);
        }

        ids.push(bid);
    }
    ids
}

/// Fracture a box in world space and spawn all Voronoi convex shards into `PhysicsWorld`.
pub fn spawn_fractured_box(
    world: &mut PhysicsWorld,
    transform: Transform,
    half: Vec3,
    count: usize,
    style: MaterialFractureStyle,
    impact_world: Vec3,
    material: Material,
    base_vel: Vec3,
    radial_impulse: f32,
    seed: u64,
) -> Vec<BodyId> {
    let impact_local = transform.inv_transform_point(impact_world);
    let shards = fracture_box(half, count, style, impact_local, seed);
    spawn_fracture_shards(
        world,
        transform,
        &shards,
        material,
        base_vel,
        Vec3::ZERO,
        impact_world,
        radial_impulse,
    )
}

// =========================================================================
// Structural Support Graph (Connectivity + Vertical Load Crushing)
// =========================================================================

/// Structural piece in a `SupportGraph`.
#[derive(Clone, Copy, Debug)]
pub struct SupportNode {
    /// World or structure-local position (Y-up used for vertical load distribution).
    pub pos: Vec3,
    /// Mass of the piece in kg.
    pub mass: f32,
    /// True if this node is grounded / anchored to immovable foundation.
    pub anchored: bool,
    /// Maximum vertical crushing load this node can carry (in Newtons, i.e., mass * gravity).
    pub capacity: f32,
    /// Active flag (false once removed or destroyed).
    pub alive: bool,
}

/// Undirected structural graph tracking anchor connectivity and vertical load transfer.
#[derive(Clone, Debug)]
pub struct SupportGraph {
    pub nodes: Vec<SupportNode>,
    pub adj: Vec<Vec<usize>>,
    pub gravity: f32,
}

impl SupportGraph {
    pub fn new() -> SupportGraph {
        SupportGraph {
            nodes: Vec::new(),
            adj: Vec::new(),
            gravity: 9.81,
        }
    }

    pub fn with_gravity(gravity: f32) -> SupportGraph {
        SupportGraph {
            nodes: Vec::new(),
            adj: Vec::new(),
            gravity: gravity.abs(),
        }
    }

    pub fn add_node(&mut self, pos: Vec3, mass: f32, anchored: bool, capacity: f32) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(SupportNode {
            pos,
            mass: mass.max(0.0),
            anchored,
            capacity: capacity.max(0.0),
            alive: true,
        });
        self.adj.push(Vec::new());
        idx
    }

    /// Add an undirected structural bond between nodes `a` and `b`.
    pub fn add_edge(&mut self, a: usize, b: usize) {
        if a == b || a >= self.nodes.len() || b >= self.nodes.len() {
            return;
        }
        let mut has_b = false;
        for i in 0..self.adj[a].len() {
            if self.adj[a][i] == b {
                has_b = true;
                break;
            }
        }
        if !has_b {
            self.adj[a].push(b);
            self.adj[b].push(a);
        }
    }

    /// Remove a structural node (e.g., when a column is destroyed or fractured).
    pub fn remove_node(&mut self, idx: usize) {
        if idx < self.nodes.len() {
            self.nodes[idx].alive = false;
        }
    }

    /// Remove an undirected bond between nodes `a` and `b`.
    pub fn remove_edge(&mut self, a: usize, b: usize) {
        if a >= self.nodes.len() || b >= self.nodes.len() {
            return;
        }
        let mut next_a: Vec<usize> = Vec::new();
        for i in 0..self.adj[a].len() {
            if self.adj[a][i] != b {
                next_a.push(self.adj[a][i]);
            }
        }
        self.adj[a] = next_a;

        let mut next_b: Vec<usize> = Vec::new();
        for i in 0..self.adj[b].len() {
            if self.adj[b][i] != a {
                next_b.push(self.adj[b][i]);
            }
        }
        self.adj[b] = next_b;
    }

    pub fn set_anchored(&mut self, idx: usize, anchored: bool) {
        if idx < self.nodes.len() {
            self.nodes[idx].anchored = anchored;
        }
    }

    /// Multi-source BFS from all alive anchored nodes.
    /// Returns shortest hop distance to an anchor, or `-1` if dead or unsupported.
    pub fn distances_to_anchors(&self) -> Vec<i32> {
        let n = self.nodes.len();
        let mut dist: Vec<i32> = vec![-1; n];
        let mut queue: Vec<usize> = Vec::new();

        for i in 0..n {
            if self.nodes[i].alive && self.nodes[i].anchored {
                dist[i] = 0;
                queue.push(i);
            }
        }

        let mut head: usize = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let next_d = dist[u] + 1;
            let nbrs = &self.adj[u];
            for k in 0..nbrs.len() {
                let v = nbrs[k];
                if self.nodes[v].alive && dist[v] < 0 {
                    dist[v] = next_d;
                    queue.push(v);
                }
            }
        }

        dist
    }

    /// Find all alive nodes disconnected from every anchor (via BFS from anchors),
    /// grouped into deterministic sorted connected components.
    pub fn disconnected_components(&self) -> Vec<Vec<usize>> {
        let n = self.nodes.len();
        let dist = self.distances_to_anchors();
        let mut visited: Vec<bool> = vec![false; n];
        let mut comps: Vec<Vec<usize>> = Vec::new();

        for start in 0..n {
            if !self.nodes[start].alive || dist[start] >= 0 || visited[start] {
                continue;
            }
            let mut comp: Vec<usize> = Vec::new();
            let mut queue: Vec<usize> = Vec::new();
            visited[start] = true;
            queue.push(start);

            let mut head: usize = 0;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                comp.push(u);
                let nbrs = &self.adj[u];
                for k in 0..nbrs.len() {
                    let v = nbrs[k];
                    if self.nodes[v].alive && dist[v] < 0 && !visited[v] {
                        visited[v] = true;
                        queue.push(v);
                    }
                }
            }
            comp.sort_by(|a, b| a.cmp(b));
            comps.push(comp);
        }

        comps
    }

    /// Compute vertical compressive load (in Newtons) carried by each node.
    ///
    /// Supported non-anchored nodes distribute their accumulated weight downward along
    /// the shortest-path DAG toward anchors, preferring lower-elevation supporting neighbors.
    /// Total weight across all anchored nodes equals the total weight of all supported nodes.
    pub fn compute_vertical_loads(&self) -> Vec<f32> {
        let n = self.nodes.len();
        let dist = self.distances_to_anchors();
        let mut loads: Vec<f32> = vec![0.0; n];
        let mut order: Vec<usize> = Vec::new();

        for i in 0..n {
            if self.nodes[i].alive && dist[i] >= 0 {
                loads[i] = self.nodes[i].mass * self.gravity;
                if dist[i] > 0 {
                    order.push(i);
                }
            }
        }

        // Process farthest from anchors first (descending distance, then descending Y).
        order.sort_by(|&a, &b| {
            dist[b].cmp(&dist[a])
                .then_with(|| self.nodes[b].pos.y.total_cmp(&self.nodes[a].pos.y))
                .then_with(|| a.cmp(&b))
        });

        for oi in 0..order.len() {
            let u = order[oi];
            let du = dist[u];
            let uy = self.nodes[u].pos.y;
            let nbrs = &self.adj[u];

            let mut sup_ids: Vec<usize> = Vec::new();
            let mut sup_weights: Vec<f32> = Vec::new();
            let mut w_sum: f32 = 0.0;

            for k in 0..nbrs.len() {
                let v = nbrs[k];
                if self.nodes[v].alive && dist[v] >= 0 && dist[v] < du {
                    let dy = uy - self.nodes[v].pos.y;
                    let w = if dy >= -1.0e-4 {
                        1.0 + dy.max(0.0)
                    } else {
                        0.25
                    };
                    sup_ids.push(v);
                    sup_weights.push(w);
                    w_sum = w_sum + w;
                }
            }

            if w_sum > 1.0e-12 {
                let lu = loads[u];
                for k in 0..sup_ids.len() {
                    loads[sup_ids[k]] = loads[sup_ids[k]] + lu * (sup_weights[k] / w_sum);
                }
            }
        }

        loads
    }

    /// Return sorted indices of all alive supported nodes whose vertical load exceeds `capacity`.
    pub fn overloaded_nodes(&self) -> Vec<usize> {
        let loads = self.compute_vertical_loads();
        let mut over: Vec<usize> = Vec::new();
        for i in 0..self.nodes.len() {
            if self.nodes[i].alive && loads[i] > self.nodes[i].capacity {
                over.push(i);
            }
        }
        over
    }

    /// Iteratively crush overloaded nodes until the remaining supported graph is stable,
    /// returning `(crushed_nodes, disconnected_components)`.
    pub fn simulate_collapse(&mut self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let mut crushed: Vec<usize> = Vec::new();
        let max_iters = self.nodes.len() + 1;
        for _ in 0..max_iters {
            let over = self.overloaded_nodes();
            if over.is_empty() {
                break;
            }
            for i in 0..over.len() {
                let idx = over[i];
                self.remove_node(idx);
                crushed.push(idx);
            }
        }
        let disconnected = self.disconnected_components();
        (crushed, disconnected)
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

#[test]
fn test_voronoi_fracture_volume_conservation_and_valid_hulls() {
    let half = Vec3::new(1.5, 0.8, 0.6);
    let expected_vol = 8.0 * half.x * half.y * half.z;
    let styles = [
        MaterialFractureStyle::Concrete,
        MaterialFractureStyle::Masonry,
        MaterialFractureStyle::Timber,
        MaterialFractureStyle::Glass,
        MaterialFractureStyle::Steel,
    ];

    for si in 0..styles.len() {
        let style = styles[si];
        let shards = fracture_box(half, 14, style, Vec3::new(0.2, 0.1, 0.0), 1337 + (si as u64));
        assert!(shards.len() >= 4);

        let mut total_vol: f32 = 0.0;
        let mut total_frac: f32 = 0.0;

        for i in 0..shards.len() {
            let s = &shards[i];
            assert!(s.volume > 0.0 && s.volume.is_finite());
            assert!(s.volume_fraction > 0.0 && s.volume_fraction <= 1.01);
            assert!(s.center_offset.is_finite());
            total_vol = total_vol + s.volume;
            total_frac = total_frac + s.volume_fraction;

            // Validate ConvexHull topology, convexity, and finite positive mass.
            let h = &s.hull;
            assert!(h.vertices.len() >= 4);
            assert!(h.faces.len() >= 4);
            assert!(h.bounding_radius > 0.0 && h.bounding_radius.is_finite());

            // Every vertex must lie on or inside every face plane (convexity check).
            for fi in 0..h.faces.len() {
                let f = &h.faces[fi];
                assert!(f.verts.len() >= 3);
                assert!((f.normal.length() - 1.0).abs() < 1.0e-3);
                for vi in 0..h.vertices.len() {
                    let sd = f.normal.dot(h.vertices[vi]) - f.d;
                    assert!(sd <= 2.0e-2);
                }
            }

            // Mass computation must agree with shard volume within 2%.
            let md = h.compute_mass(1.0);
            assert!(md.mass > 0.0 && md.mass.is_finite());
            assert!((md.mass - s.volume).abs() <= s.volume * 0.02 + 1.0e-4);
        }

        // Strict volume conservation: well within the 5% requirement.
        let rel_err = (total_vol - expected_vol).abs() / expected_vol;
        assert!(rel_err < 0.05);
        assert!((total_frac - 1.0).abs() < 0.05);
    }

    // Determinism check: identical seeds produce identical shard counts and volumes.
    let a = fracture_box(half, 10, MaterialFractureStyle::Concrete, Vec3::ZERO, 4242);
    let b = fracture_box(half, 10, MaterialFractureStyle::Concrete, Vec3::ZERO, 4242);
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert!((a[i].volume - b[i].volume).abs() < 1.0e-6);
        assert!(a[i].center_offset.distance(b[i].center_offset) < 1.0e-6);
    }
}

#[test]
fn test_spawn_fractured_box_into_world() {
    let mut world = PhysicsWorld::default();
    let ground = world.create_body(BodyDef::static_body(Vec3::new(0.0, -0.5, 0.0)));
    world.attach_shape(ground, ShapeDef::new(ShapeGeometry::Box { half: Vec3::new(20.0, 0.5, 20.0) }));

    let ids = spawn_fractured_box(
        &mut world,
        Transform::from_pos(Vec3::new(0.0, 2.0, 0.0)),
        Vec3::new(0.8, 0.8, 0.8),
        8,
        MaterialFractureStyle::Glass,
        Vec3::new(0.0, 2.0, 0.8),
        Material::DEFAULT,
        Vec3::ZERO,
        25.0,
        99,
    );
    assert!(ids.len() >= 4);

    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    for i in 0..ids.len() {
        let p = world.get_body_pos(ids[i]);
        assert!(p.is_finite());
    }
}

#[test]
fn test_support_graph_column_removal_and_overload_collapse() {
    // Build a portal structure: 2 anchored columns carrying a heavy roof slab.
    // Gravity = 10.0 so numbers are exact and readable.
    let mut g = SupportGraph::with_gravity(10.0);
    let col_l = g.add_node(Vec3::new(-2.0, 0.0, 0.0), 10.0, true, 750.0);
    let col_r = g.add_node(Vec3::new( 2.0, 0.0, 0.0), 10.0, true, 750.0);
    let beam_l = g.add_node(Vec3::new(-1.0, 3.0, 0.0), 40.0, false, 1000.0);
    let beam_r = g.add_node(Vec3::new( 1.0, 3.0, 0.0), 40.0, false, 1000.0);
    let spire = g.add_node(Vec3::new( 0.0, 5.0, 0.0), 20.0, false, 500.0);

    g.add_edge(col_l, beam_l);
    g.add_edge(col_r, beam_r);
    g.add_edge(beam_l, beam_r);
    g.add_edge(beam_l, spire);
    g.add_edge(beam_r, spire);

    // Intact structure: each column carries 100 (self) + 400 (beam) + 100 (half spire) = 600 N <= 750 N.
    assert!(g.disconnected_components().is_empty());
    assert!(g.overloaded_nodes().is_empty());
    let loads_intact = g.compute_vertical_loads();
    assert!((loads_intact[col_l] - 600.0).abs() < 1.0e-3);
    assert!((loads_intact[col_r] - 600.0).abs() < 1.0e-3);

    // Destroy the right column: all load shifts onto left column (1100 N > 750 N capacity)!
    g.remove_node(col_r);
    assert!(g.disconnected_components().is_empty()); // Still connected through beam_l -> col_l.
    let over = g.overloaded_nodes();
    assert_eq!(over, vec![col_l]);

    // Propagate collapse: col_l crushes, leaving [beam_l, beam_r, spire] as 1 disconnected component!
    let (crushed, comps) = g.simulate_collapse();
    assert_eq!(crushed, vec![col_l]);
    assert_eq!(comps.len(), 1);
    assert_eq!(comps[0], vec![beam_l, beam_r, spire]);
}
