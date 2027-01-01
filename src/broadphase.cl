// Clack3D — Hybrid Adaptive Broadphase:
//   - Static SAH BVH (zero per-step cost when static geometry is unchanged)
//   - Dynamic O(N) 3D Spatial Hash Grid (zero heap allocs, eliminates 1D SAP false positives in 3D piles/tanks!)
//   - Exact collision-filter bitmask pruning (O(1) skip when dynamic layers are mutually disjoint)

use crate::handle::Filter;
use crate::math::*;

#[derive(Clone, Copy, Debug)]
pub struct BroadProxy {
    pub shape_idx: u32,
    pub body_idx: u32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
    pub filter: Filter,
    pub is_awake: bool,
    pub is_sensor: bool,
}

impl BroadProxy {
    pub fn aabb(self) -> Aabb {
        Aabb::new(
            Vec3::new(self.min_x, self.min_y, self.min_z),
            Vec3::new(self.max_x, self.max_y, self.max_z),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BroadPair {
    pub shape_a: u32,
    pub shape_b: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct BvhNode {
    pub min_x: f32,
    pub min_y: f32,
    pub min_z: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
    pub first: u32,
    pub count: u32,
}

impl BvhNode {
    pub fn aabb(self) -> Aabb {
        Aabb::new(
            Vec3::new(self.min_x, self.min_y, self.min_z),
            Vec3::new(self.max_x, self.max_y, self.max_z),
        )
    }
}

#[derive(Clone, Debug)]
pub struct StaticBvh {
    pub proxies: Vec<BroadProxy>,
    pub nodes: Vec<BvhNode>,
    pub order: Vec<u32>,
    pub dirty: bool,
}

impl StaticBvh {
    pub fn new() -> StaticBvh {
        StaticBvh {
            proxies: Vec::new(),
            nodes: Vec::new(),
            order: Vec::new(),
            dirty: true,
        }
    }

    pub fn rebuild(&mut self, proxies: Vec<BroadProxy>) {
        self.proxies = proxies;
        self.nodes.clear();
        self.order.clear();
        let n = self.proxies.len();
        if n == 0 {
            self.dirty = false;
            return;
        }
        self.order.reserve(n);
        let mut root_bb = Aabb::EMPTY;
        for i in 0..n {
            self.order.push(i as u32);
            root_bb = root_bb.union(self.proxies[i].aabb());
        }
        self.nodes.reserve(n * 2);
        self.nodes.push(BvhNode {
            min_x: root_bb.min.x, min_y: root_bb.min.y, min_z: root_bb.min.z,
            max_x: root_bb.max.x, max_y: root_bb.max.y, max_z: root_bb.max.z,
            first: 0,
            count: n as u32,
        });
        Self::subdivide(&mut self.nodes, &mut self.order, &self.proxies, 0);
        self.dirty = false;
    }

    fn subdivide(nodes: &mut Vec<BvhNode>, order: &mut Vec<u32>, proxies: &Vec<BroadProxy>, idx: usize) {
        let first = nodes[idx].first as usize;
        let count = nodes[idx].count as usize;
        if count <= 4 { return; }

        let mut cmin = Vec3::splat(1.0e30);
        let mut cmax = Vec3::splat(-1.0e30);
        for i in first..(first + count) {
            let p = proxies[order[i] as usize];
            let cx = 0.5 * (p.min_x + p.max_x);
            let cy = 0.5 * (p.min_y + p.max_y);
            let cz = 0.5 * (p.min_z + p.max_z);
            if cx < cmin.x { cmin.x = cx; }
            if cy < cmin.y { cmin.y = cy; }
            if cz < cmin.z { cmin.z = cz; }
            if cx > cmax.x { cmax.x = cx; }
            if cy > cmax.y { cmax.y = cy; }
            if cz > cmax.z { cmax.z = cz; }
        }
        let ex = cmax.x - cmin.x;
        let ey = cmax.y - cmin.y;
        let ez = cmax.z - cmin.z;
        let axis: usize = if ex >= ey && ex >= ez { 0 } else if ey >= ez { 1 } else { 2 };
        let span = if axis == 0 { ex } else if axis == 1 { ey } else { ez };
        if span < 1.0e-6 { return; }

        let split = if axis == 0 { cmin.x + 0.5 * ex } else if axis == 1 { cmin.y + 0.5 * ey } else { cmin.z + 0.5 * ez };
        let mut mid = first;
        for i in first..(first + count) {
            let p = proxies[order[i] as usize];
            let c = if axis == 0 { 0.5 * (p.min_x + p.max_x) } else if axis == 1 { 0.5 * (p.min_y + p.max_y) } else { 0.5 * (p.min_z + p.max_z) };
            if c < split {
                order.swap(i, mid);
                mid += 1;
            }
        }
        if mid == first || mid == first + count { mid = first + count / 2; }
        let lcount = mid - first;
        let rcount = count - lcount;

        let mut lbb = Aabb::EMPTY;
        for i in first..mid { lbb = lbb.union(proxies[order[i] as usize].aabb()); }
        let mut rbb = Aabb::EMPTY;
        for i in mid..(first + count) { rbb = rbb.union(proxies[order[i] as usize].aabb()); }

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            min_x: lbb.min.x, min_y: lbb.min.y, min_z: lbb.min.z,
            max_x: lbb.max.x, max_y: lbb.max.y, max_z: lbb.max.z,
            first: first as u32, count: lcount as u32,
        });
        nodes.push(BvhNode {
            min_x: rbb.min.x, min_y: rbb.min.y, min_z: rbb.min.z,
            max_x: rbb.max.x, max_y: rbb.max.y, max_z: rbb.max.z,
            first: mid as u32, count: rcount as u32,
        });
        nodes[idx].first = left_idx as u32;
        nodes[idx].count = 0;

        Self::subdivide(nodes, order, proxies, left_idx);
        Self::subdivide(nodes, order, proxies, left_idx + 1);
    }

    pub fn query_aabb(&self, aabb: Aabb, filter: Filter, out_shapes: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        let mut stack: [usize; 64] = [0; 64];
        let mut sp: usize = 1;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if aabb.max.x < node.min_x || aabb.min.x > node.max_x
                || aabb.max.y < node.min_y || aabb.min.y > node.max_y
                || aabb.max.z < node.min_z || aabb.min.z > node.max_z
            {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for i in start..end {
                    let p = self.proxies[self.order[i] as usize];
                    if !filter.should_collide(p.filter) { continue; }
                    if aabb.max.x >= p.min_x && aabb.min.x <= p.max_x
                        && aabb.max.y >= p.min_y && aabb.min.y <= p.max_y
                        && aabb.max.z >= p.min_z && aabb.min.z <= p.max_z
                    {
                        out_shapes.push(p.shape_idx);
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
    }

    pub fn query_ray(&self, ray: Ray, max_t: f32, filter: Filter, out_shapes: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        let inv_dir = ray.inv_dir();
        let mut stack: [usize; 64] = [0; 64];
        let mut sp: usize = 1;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if node.aabb().ray_intersect(ray.origin, inv_dir, max_t).is_none() { continue; }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for i in start..end {
                    let p = self.proxies[self.order[i] as usize];
                    if !filter.should_collide(p.filter) { continue; }
                    if p.aabb().ray_intersect(ray.origin, inv_dir, max_t).is_some() {
                        out_shapes.push(p.shape_idx);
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
    }
}

const GRID_BUCKETS: usize = 65536;
const GRID_MASK: usize = GRID_BUCKETS - 1;

fn hash_cell(x: i32, y: i32, z: i32) -> usize {
    let h = ((x as u32).wrapping_mul(73856093))
        ^ ((y as u32).wrapping_mul(19349663))
        ^ ((z as u32).wrapping_mul(83492791));
    (h as usize) & GRID_MASK
}

#[derive(Clone, Copy, Debug)]
pub struct IncProxy {
    pub shape_idx: u32,
    pub body_idx: u32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
    pub filter: Filter,
    pub alive: bool,
}

impl IncProxy {
    pub const EMPTY: IncProxy = IncProxy {
        shape_idx: 0, body_idx: 0,
        min_x: 0.0, max_x: 0.0, min_y: 0.0, max_y: 0.0, min_z: 0.0, max_z: 0.0,
        filter: Filter::ALL, alive: false,
    };
}

/// Hybrid Broadphase combining Static SAH BVH + Fat-AABB Lazy-Delete Incremental 3D Spatial Hash Grid.
#[derive(Clone, Debug)]
pub struct BroadPhase {
    pub static_bvh: StaticBvh,
    pub dyn_proxies: Vec<BroadProxy>,
    pub frame_count: u64,
    // Persistent O(N) spatial hash buffers (zero per-step heap allocations!)
    cell_head: Vec<i32>,
    cell_stamp: Vec<u32>,
    cur_stamp: u32,
    entry_proxy: Vec<u32>,
    entry_next: Vec<i32>,
    // Per-proxy duplicate-pair stamp (eliminates hash-set pair deduplication in O(1)!)
    seen_stamp: Vec<u32>,
    seen_cur: u32,
    oversized: Vec<u32>,
    hits_scratch: Vec<u32>,
    // Incremental Fat-AABB Lazy-Delete 3D Spatial Hash state
    inc_proxies: Vec<IncProxy>,
    inc_gen: Vec<u32>,
    inc_entry_shape: Vec<u32>,
    inc_entry_gen: Vec<u32>,
    inc_entry_next: Vec<i32>,
    inc_oversized: Vec<u32>,
    inc_cell_size: f32,
    inc_inv_cell: f32,
    inc_active_count: usize,
    inc_cat_union: u32,
    inc_mask_union: u32,
    inc_any_pos_group: bool,
    inc_ready: bool,
    sap_order: Vec<(f32, u32)>,
}

impl BroadPhase {
    pub fn new() -> BroadPhase {
        BroadPhase {
            static_bvh: StaticBvh::new(),
            dyn_proxies: Vec::new(),
            frame_count: 0,
            cell_head: vec![-1; GRID_BUCKETS],
            cell_stamp: vec![0; GRID_BUCKETS],
            cur_stamp: 1,
            entry_proxy: Vec::new(),
            entry_next: Vec::new(),
            seen_stamp: Vec::new(),
            seen_cur: 1,
            oversized: Vec::new(),
            hits_scratch: Vec::new(),
            inc_proxies: Vec::new(),
            inc_gen: Vec::new(),
            inc_entry_shape: Vec::new(),
            inc_entry_gen: Vec::new(),
            inc_entry_next: Vec::new(),
            inc_oversized: Vec::new(),
            inc_cell_size: 1.5,
            inc_inv_cell: 1.0 / 1.5,
            inc_active_count: 0,
            inc_cat_union: 0,
            inc_mask_union: 0,
            inc_any_pos_group: false,
            inc_ready: false,
            sap_order: Vec::new(),
        }
    }

    /// Reset incremental broadphase state (e.g. after snapshot restore).
    pub fn reset_incremental(&mut self) {
        self.inc_ready = false;
        self.inc_active_count = 0;
        self.inc_cat_union = 0;
        self.inc_mask_union = 0;
        self.inc_any_pos_group = false;
        self.inc_entry_shape.clear();
        self.inc_entry_gen.clear();
        self.inc_entry_next.clear();
        self.inc_oversized.clear();
        for i in 0..self.inc_proxies.len() { self.inc_proxies[i].alive = false; }
        for i in 0..self.inc_gen.len() { self.inc_gen[i] = 0; }
    }

    /// Mark a dynamic shape dead/disabled in O(1) lazy-delete time.
    pub fn invalidate_shape(&mut self, shape_idx: usize) {
        if shape_idx < self.inc_proxies.len() && self.inc_proxies[shape_idx].alive {
            self.inc_proxies[shape_idx].alive = false;
            self.inc_gen[shape_idx] = self.inc_gen[shape_idx].wrapping_add(1).max(1);
            if self.inc_active_count > 0 { self.inc_active_count -= 1; }
        }
    }

    /// Compact/rebuild incremental spatial hash from live `inc_proxies` (rare: only when lazy garbage > 16*N).
    fn compact_incremental(&mut self) {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.cur_stamp = 1;
            for i in 0..GRID_BUCKETS { self.cell_stamp[i] = 0; }
        }
        let gstamp = self.cur_stamp;
        self.inc_entry_shape.clear();
        self.inc_entry_gen.clear();
        self.inc_entry_next.clear();
        self.inc_oversized.clear();

        let mut sum_ext: f32 = 0.0;
        let mut live_n: usize = 0;
        for si in 0..self.inc_proxies.len() {
            let p = self.inc_proxies[si];
            if !p.alive { continue; }
            live_n += 1;
            let ex = p.max_x - p.min_x;
            let ey = p.max_y - p.min_y;
            let ez = p.max_z - p.min_z;
            let mx = if ex > ey { if ex > ez { ex } else { ez } } else if ey > ez { ey } else { ez };
            sum_ext += mx;
        }
        self.inc_active_count = live_n;
        if live_n == 0 { return; }
        let avg_ext = (sum_ext / (live_n as f32)).max(0.1);
        self.inc_cell_size = (avg_ext * 1.5).clamp(0.4, 16.0);
        self.inc_inv_cell = 1.0 / self.inc_cell_size;
        let inv_cell = self.inc_inv_cell;

        for si in 0..self.inc_proxies.len() {
            let p = self.inc_proxies[si];
            if !p.alive { continue; }
            let gen = self.inc_gen[si];
            let ix0 = (p.min_x * inv_cell).floor() as i32;
            let ix1 = (p.max_x * inv_cell).floor() as i32;
            let iy0 = (p.min_y * inv_cell).floor() as i32;
            let iy1 = (p.max_y * inv_cell).floor() as i32;
            let iz0 = (p.min_z * inv_cell).floor() as i32;
            let iz1 = (p.max_z * inv_cell).floor() as i32;
            let span = ((ix1 - ix0 + 1) as i64) * ((iy1 - iy0 + 1) as i64) * ((iz1 - iz0 + 1) as i64);
            if span <= 0 || span > 64 {
                self.inc_oversized.push(si as u32);
                continue;
            }
            for gx in ix0..=ix1 {
                for gy in iy0..=iy1 {
                    for gz in iz0..=iz1 {
                        let b = hash_cell(gx, gy, gz);
                        let head = if self.cell_stamp[b] == gstamp { self.cell_head[b] } else { -1 };
                        let eidx = self.inc_entry_shape.len() as i32;
                        self.inc_entry_shape.push(si as u32);
                        self.inc_entry_gen.push(gen);
                        self.inc_entry_next.push(head);
                        self.cell_head[b] = eidx;
                        self.cell_stamp[b] = gstamp;
                    }
                }
            }
        }
    }

    /// Update ONLY moved dynamic shapes in O(|moved|) time and emit candidate new overlapping pairs!
    pub fn update_incremental(&mut self, moved: &Vec<BroadProxy>, total_shapes: usize, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        let nm = moved.len();
        if nm == 0 { return; }

        if self.inc_proxies.len() < total_shapes {
            self.inc_proxies.resize(total_shapes, IncProxy::EMPTY);
            self.inc_gen.resize(total_shapes, 0);
        }
        if self.seen_stamp.len() < total_shapes {
            self.seen_stamp.resize(total_shapes, 0);
        }

        // First-time init: choose optimal cell_size from initial shapes & clear hash stamp.
        if !self.inc_ready {
            self.cur_stamp = self.cur_stamp.wrapping_add(1);
            if self.cur_stamp == 0 {
                self.cur_stamp = 1;
                for i in 0..GRID_BUCKETS { self.cell_stamp[i] = 0; }
            }
            self.inc_entry_shape.clear();
            self.inc_entry_gen.clear();
            self.inc_entry_next.clear();
            self.inc_oversized.clear();
            let mut sum_ext: f32 = 0.0;
            for i in 0..nm {
                let p = moved[i];
                let ex = p.max_x - p.min_x;
                let ey = p.max_y - p.min_y;
                let ez = p.max_z - p.min_z;
                let mx = if ex > ey { if ex > ez { ex } else { ez } } else if ey > ez { ey } else { ez };
                sum_ext += mx;
            }
            let avg_ext = (sum_ext / (nm as f32)).max(0.1);
            self.inc_cell_size = (avg_ext * 1.5).clamp(0.4, 16.0);
            self.inc_inv_cell = 1.0 / self.inc_cell_size;
            self.inc_ready = true;
        }

        // Update filter unions & proxy metadata first.
        for i in 0..nm {
            let p = moved[i];
            let si = p.shape_idx as usize;
            if !self.inc_proxies[si].alive {
                self.inc_active_count += 1;
            }
            self.inc_cat_union = self.inc_cat_union | p.filter.category;
            self.inc_mask_union = self.inc_mask_union | p.filter.mask;
            if p.filter.group > 0 { self.inc_any_pos_group = true; }
            self.inc_proxies[si] = IncProxy {
                shape_idx: p.shape_idx, body_idx: p.body_idx,
                min_x: p.min_x, max_x: p.max_x, min_y: p.min_y, max_y: p.max_y, min_z: p.min_z, max_z: p.max_z,
                filter: p.filter, alive: true,
            };
        }

        // When a large fraction of shapes moved (>25%), do ONE single-pass zero-tombstone insert-and-query (ZERO duplicates!)
        if self.inc_active_count > 64 && nm * 4 >= self.inc_active_count {
            self.cur_stamp = self.cur_stamp.wrapping_add(1);
            if self.cur_stamp == 0 {
                self.cur_stamp = 1;
                for i in 0..GRID_BUCKETS { self.cell_stamp[i] = 0; }
            }
            let gstamp = self.cur_stamp;
            self.inc_entry_shape.clear();
            self.inc_entry_gen.clear();
            self.inc_entry_next.clear();
            self.inc_oversized.clear();

            let mut sum_ext: f32 = 0.0;
            let mut live_n: usize = 0;
            for si in 0..self.inc_proxies.len() {
                let p = self.inc_proxies[si];
                if !p.alive { continue; }
                live_n += 1;
                let ex = p.max_x - p.min_x;
                let ey = p.max_y - p.min_y;
                let ez = p.max_z - p.min_z;
                let mx = if ex > ey { if ex > ez { ex } else { ez } } else if ey > ez { ey } else { ez };
                sum_ext += mx;
            }
            self.inc_active_count = live_n;
            if live_n > 0 {
                let avg_ext = (sum_ext / (live_n as f32)).max(0.1);
                self.inc_cell_size = (avg_ext * 1.15).clamp(0.4, 16.0);
                self.inc_inv_cell = 1.0 / self.inc_cell_size;
            }
            let need_dd = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);
            if need_dd {
                let inv_cell = self.inc_inv_cell;
                for si in 0..self.inc_proxies.len() {
                    let a = self.inc_proxies[si];
                    if !a.alive { continue; }
                    let gen = self.inc_gen[si].wrapping_add(1).max(1);
                    self.inc_gen[si] = gen;
                    self.seen_cur = self.seen_cur.wrapping_add(1);
                    if self.seen_cur == 0 {
                        self.seen_cur = 1;
                        for k in 0..self.seen_stamp.len() { self.seen_stamp[k] = 0; }
                    }
                    let s_cur = self.seen_cur;
                    self.seen_stamp[si] = s_cur;

                    let ix0 = (a.min_x * inv_cell).floor() as i32;
                    let ix1 = (a.max_x * inv_cell).floor() as i32;
                    let iy0 = (a.min_y * inv_cell).floor() as i32;
                    let iy1 = (a.max_y * inv_cell).floor() as i32;
                    let iz0 = (a.min_z * inv_cell).floor() as i32;
                    let iz1 = (a.max_z * inv_cell).floor() as i32;
                    let span = ((ix1 - ix0 + 1) as i64) * ((iy1 - iy0 + 1) as i64) * ((iz1 - iz0 + 1) as i64);
                    if span <= 0 || span > 64 {
                        self.inc_oversized.push(si as u32);
                        continue;
                    }
                    for gx in ix0..=ix1 {
                        for gy in iy0..=iy1 {
                            for gz in iz0..=iz1 {
                                let b_idx = hash_cell(gx, gy, gz);
                                let head = if self.cell_stamp[b_idx] == gstamp { self.cell_head[b_idx] } else { -1 };
                                let mut e = head;
                                while e >= 0 {
                                    let eu = e as usize;
                                    let o_si = self.inc_entry_shape[eu] as usize;
                                    e = self.inc_entry_next[eu];
                                    if self.seen_stamp[o_si] == s_cur { continue; }
                                    self.seen_stamp[o_si] = s_cur;
                                    let b = self.inc_proxies[o_si];
                                    if b.body_idx == a.body_idx { continue; }
                                    if a.max_x >= b.min_x && a.min_x <= b.max_x
                                        && a.max_y >= b.min_y && a.min_y <= b.max_y
                                        && a.max_z >= b.min_z && a.min_z <= b.max_z
                                        && a.filter.should_collide(b.filter)
                                    {
                                        let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                                        out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                                    }
                                }
                                let eidx = self.inc_entry_shape.len() as i32;
                                self.inc_entry_shape.push(a.shape_idx);
                                self.inc_entry_gen.push(gen);
                                self.inc_entry_next.push(head);
                                self.cell_head[b_idx] = eidx;
                                self.cell_stamp[b_idx] = gstamp;
                            }
                        }
                    }
                }
            }
            // Static BVH pairs for moved shapes!
            let s_count = self.static_bvh.proxies.len();
            if s_count > 0 && s_count <= 8 {
                for i in 0..nm {
                    let a = moved[i];
                    for si in 0..s_count {
                        let s = self.static_bvh.proxies[si];
                        if a.max_x >= s.min_x && a.min_x <= s.max_x && a.max_y >= s.min_y && a.min_y <= s.max_y && a.max_z >= s.min_z && a.min_z <= s.max_z && a.filter.should_collide(s.filter) {
                            let (sa, sb) = if s.shape_idx < a.shape_idx { (s.shape_idx, a.shape_idx) } else { (a.shape_idx, s.shape_idx) };
                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                        }
                    }
                }
            } else if s_count > 8 {
                for i in 0..nm {
                    let a = moved[i];
                    self.hits_scratch.clear();
                    self.static_bvh.query_aabb(a.aabb(), a.filter, &mut self.hits_scratch);
                    for hi in 0..self.hits_scratch.len() {
                        let sid = self.hits_scratch[hi];
                        let (sa, sb) = if sid < a.shape_idx { (sid, a.shape_idx) } else { (a.shape_idx, sid) };
                        out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                    }
                }
            }
            self.frame_count += 1;
            return;
        }
        if self.inc_entry_shape.is_empty() || self.inc_entry_shape.len() > 2 * self.inc_active_count + 8192 {
            self.compact_incremental();
        }

        let need_dyn_dyn = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);
        let gstamp = self.cur_stamp;
        let inv_cell = self.inc_inv_cell;

        if need_dyn_dyn {
            for i in 0..nm {
                let a = moved[i];
                let si = a.shape_idx as usize;
                let new_gen = self.inc_gen[si].wrapping_add(1).max(1);
                self.inc_gen[si] = new_gen;

                self.seen_cur = self.seen_cur.wrapping_add(1);
                if self.seen_cur == 0 {
                    self.seen_cur = 1;
                    for k in 0..self.seen_stamp.len() { self.seen_stamp[k] = 0; }
                }
                let s_cur = self.seen_cur;
                self.seen_stamp[si] = s_cur;

                let ix0 = (a.min_x * inv_cell).floor() as i32;
                let ix1 = (a.max_x * inv_cell).floor() as i32;
                let iy0 = (a.min_y * inv_cell).floor() as i32;
                let iy1 = (a.max_y * inv_cell).floor() as i32;
                let iz0 = (a.min_z * inv_cell).floor() as i32;
                let iz1 = (a.max_z * inv_cell).floor() as i32;
                let span = ((ix1 - ix0 + 1) as i64) * ((iy1 - iy0 + 1) as i64) * ((iz1 - iz0 + 1) as i64);

                if span <= 0 || span > 64 {
                    // Add to oversized list (dedup) and test against all live proxies.
                    let mut already = false;
                    for oi in 0..self.inc_oversized.len() {
                        if self.inc_oversized[oi] == a.shape_idx { already = true; break; }
                    }
                    if !already { self.inc_oversized.push(a.shape_idx); }
                    for oi in 0..self.inc_proxies.len() {
                        if oi == si { continue; }
                        let b = self.inc_proxies[oi];
                        if !b.alive || b.body_idx == a.body_idx { continue; }
                        if a.max_x >= b.min_x && a.min_x <= b.max_x
                            && a.max_y >= b.min_y && a.min_y <= b.max_y
                            && a.max_z >= b.min_z && a.min_z <= b.max_z
                            && a.filter.should_collide(b.filter)
                        {
                            let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                        }
                    }
                } else {
                    for gx in ix0..=ix1 {
                        for gy in iy0..=iy1 {
                            for gz in iz0..=iz1 {
                                let b_idx = hash_cell(gx, gy, gz);
                                let head = if self.cell_stamp[b_idx] == gstamp { self.cell_head[b_idx] } else { -1 };
                                let mut e = head;
                                while e >= 0 {
                                    let eu = e as usize;
                                    let o_si = self.inc_entry_shape[eu] as usize;
                                    let o_gen = self.inc_entry_gen[eu];
                                    e = self.inc_entry_next[eu];
                                    if o_gen != self.inc_gen[o_si] { continue; }
                                    if self.seen_stamp[o_si] == s_cur { continue; }
                                    self.seen_stamp[o_si] = s_cur;
                                    let b = self.inc_proxies[o_si];
                                    if b.body_idx == a.body_idx { continue; }
                                    if a.max_x >= b.min_x && a.min_x <= b.max_x
                                        && a.max_y >= b.min_y && a.min_y <= b.max_y
                                        && a.max_z >= b.min_z && a.min_z <= b.max_z
                                        && a.filter.should_collide(b.filter)
                                    {
                                        let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                                        out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                                    }
                                }
                                let eidx = self.inc_entry_shape.len() as i32;
                                self.inc_entry_shape.push(a.shape_idx);
                                self.inc_entry_gen.push(new_gen);
                                self.inc_entry_next.push(head);
                                self.cell_head[b_idx] = eidx;
                                self.cell_stamp[b_idx] = gstamp;
                            }
                        }
                    }
                    // Also check against any oversized dynamic shapes.
                    for oi in 0..self.inc_oversized.len() {
                        let o_si = self.inc_oversized[oi] as usize;
                        if self.seen_stamp[o_si] == s_cur { continue; }
                        let b = self.inc_proxies[o_si];
                        if !b.alive || b.body_idx == a.body_idx { continue; }
                        self.seen_stamp[o_si] = s_cur;
                        if a.max_x >= b.min_x && a.min_x <= b.max_x
                            && a.max_y >= b.min_y && a.min_y <= b.max_y
                            && a.max_z >= b.min_z && a.min_z <= b.max_z
                            && a.filter.should_collide(b.filter)
                        {
                            let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                        }
                    }
                }
            }
        }

        // Static BVH pairs for moved shapes!
        let s_count = self.static_bvh.proxies.len();
        if s_count > 0 && s_count <= 8 {
            for i in 0..nm {
                let a = moved[i];
                for si in 0..s_count {
                    let s = self.static_bvh.proxies[si];
                    if a.max_x >= s.min_x && a.min_x <= s.max_x
                        && a.max_y >= s.min_y && a.min_y <= s.max_y
                        && a.max_z >= s.min_z && a.min_z <= s.max_z
                        && a.filter.should_collide(s.filter)
                    {
                        let (sa, sb) = if s.shape_idx < a.shape_idx { (s.shape_idx, a.shape_idx) } else { (a.shape_idx, s.shape_idx) };
                        out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                    }
                }
            }
        } else if s_count > 8 {
            for i in 0..nm {
                let a = moved[i];
                self.hits_scratch.clear();
                self.static_bvh.query_aabb(a.aabb(), a.filter, &mut self.hits_scratch);
                for hi in 0..self.hits_scratch.len() {
                    let sid = self.hits_scratch[hi];
                    let (sa, sb) = if sid < a.shape_idx { (sid, a.shape_idx) } else { (a.shape_idx, sid) };
                    out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }
        self.frame_count += 1;
    }

    /// Generate all candidate overlapping shape pairs in O(N) time with deterministic output order!
    pub fn find_pairs(&mut self, dyn_list: Vec<BroadProxy>, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        let n = dyn_list.len();
        if n == 0 {
            self.dyn_proxies.clear();
            return;
        }

        // Exact filter-bitmask union check: O(1) skip when no dynamic layer collides with any dynamic layer.
        let mut cat_union: u32 = 0;
        let mut mask_union: u32 = 0;
        let mut any_pos_group = false;
        let mut sum_ext: f32 = 0.0;
        for i in 0..n {
            let p = dyn_list[i];
            let f = p.filter;
            cat_union = cat_union | f.category;
            mask_union = mask_union | f.mask;
            if f.group > 0 { any_pos_group = true; }
            let ex = p.max_x - p.min_x;
            let ey = p.max_y - p.min_y;
            let ez = p.max_z - p.min_z;
            let mx = if ex > ey { if ex > ez { ex } else { ez } } else if ey > ez { ey } else { ez };
            sum_ext += mx;
        }
        let need_dyn_dyn = any_pos_group || ((cat_union & mask_union) != 0);

        if need_dyn_dyn {
            if n <= 48 {
                // Direct O(N^2) register scan for tiny worlds (zero grid overhead).
                for i in 0..n {
                    let a = dyn_list[i];
                    for j in (i + 1)..n {
                        let b = dyn_list[j];
                        if (a.is_awake || b.is_awake)
                            && a.body_idx != b.body_idx
                            && a.max_x >= b.min_x && a.min_x <= b.max_x
                            && a.max_y >= b.min_y && a.min_y <= b.max_y
                            && a.max_z >= b.min_z && a.min_z <= b.max_z
                            && a.filter.should_collide(b.filter)
                        {
                            let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                        }
                    }
                }
            } else {
                // O(N) 3D Spatial Hash Grid with O(1) stamp-based cell reset & pair deduplication!
                let avg_ext = (sum_ext / (n as f32)).max(0.1);
                let cell_size = (avg_ext * 1.5).max(0.25);
                let inv_cell = 1.0 / cell_size;

                self.cur_stamp = self.cur_stamp.wrapping_add(1);
                if self.cur_stamp == 0 {
                    self.cur_stamp = 1;
                    for i in 0..GRID_BUCKETS { self.cell_stamp[i] = 0; }
                }
                let gstamp = self.cur_stamp;

                self.entry_proxy.clear();
                self.entry_next.clear();
                self.oversized.clear();
                if self.seen_stamp.len() < n {
                    self.seen_stamp.resize(n, 0);
                }

                // Pass 1: Insert every proxy into its overlapped 3D grid cells AND emit pairs against
                // already-inserted proxies in the same cells (guarantees each pair tested once, O(N) total!).
                for i in 0..n {
                    let a = dyn_list[i];
                    let ix0 = (a.min_x * inv_cell).floor() as i32;
                    let ix1 = (a.max_x * inv_cell).floor() as i32;
                    let iy0 = (a.min_y * inv_cell).floor() as i32;
                    let iy1 = (a.max_y * inv_cell).floor() as i32;
                    let iz0 = (a.min_z * inv_cell).floor() as i32;
                    let iz1 = (a.max_z * inv_cell).floor() as i32;

                    let span_cells = ((ix1 - ix0 + 1) as i64) * ((iy1 - iy0 + 1) as i64) * ((iz1 - iz0 + 1) as i64);
                    if span_cells > 27 {
                        self.oversized.push(i as u32);
                        continue;
                    }

                    // Advance seen_cur once per proxy for O(1) duplicate suppression across multi-cell overlaps!
                    self.seen_cur = self.seen_cur.wrapping_add(1);
                    if self.seen_cur == 0 {
                        self.seen_cur = 1;
                        for k in 0..n { self.seen_stamp[k] = 0; }
                    }
                    let my_stamp = self.seen_cur;

                    let mut cx = ix0;
                    while cx <= ix1 {
                        let mut cy = iy0;
                        while cy <= iy1 {
                            let mut cz = iz0;
                            while cz <= iz1 {
                                let bucket = hash_cell(cx, cy, cz);
                                let mut cur = if self.cell_stamp[bucket] == gstamp {
                                    self.cell_head[bucket]
                                } else {
                                    -1
                                };
                                while cur >= 0 {
                                    let j = self.entry_proxy[cur as usize] as usize;
                                    if self.seen_stamp[j] != my_stamp {
                                        self.seen_stamp[j] = my_stamp;
                                        let b = dyn_list[j];
                                        if (a.is_awake || b.is_awake)
                                            && a.body_idx != b.body_idx
                                            && a.max_x >= b.min_x && a.min_x <= b.max_x
                                            && a.max_y >= b.min_y && a.min_y <= b.max_y
                                            && a.max_z >= b.min_z && a.min_z <= b.max_z
                                            && a.filter.should_collide(b.filter)
                                        {
                                            let (sa, sb) = if a.shape_idx < b.shape_idx {
                                                (a.shape_idx, b.shape_idx)
                                            } else {
                                                (b.shape_idx, a.shape_idx)
                                            };
                                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                                        }
                                    }
                                    cur = self.entry_next[cur as usize];
                                }
                                // Push proxy i to head of bucket
                                let eid = self.entry_proxy.len() as i32;
                                let prev = if self.cell_stamp[bucket] == gstamp { self.cell_head[bucket] } else { -1 };
                                self.entry_proxy.push(i as u32);
                                self.entry_next.push(prev);
                                self.cell_head[bucket] = eid;
                                self.cell_stamp[bucket] = gstamp;

                                cz += 1;
                            }
                            cy += 1;
                        }
                        cx += 1;
                    }
                }

                // Pass 2: Handle any rare oversized dynamic proxies (>27 cells) cleanly against all proxies.
                for oi in 0..self.oversized.len() {
                    let idx_a = self.oversized[oi] as usize;
                    let a = dyn_list[idx_a];
                    for j in 0..n {
                        if j == idx_a { continue; }
                        let b = dyn_list[j];
                        if (a.is_awake || b.is_awake)
                            && a.body_idx != b.body_idx
                            && a.max_x >= b.min_x && a.min_x <= b.max_x
                            && a.max_y >= b.min_y && a.min_y <= b.max_y
                            && a.max_z >= b.min_z && a.min_z <= b.max_z
                            && a.filter.should_collide(b.filter)
                        {
                            // Avoid double-emitting oversized-vs-oversized pairs.
                            if j < idx_a {
                                let mut j_over = false;
                                for ok in 0..oi { if (self.oversized[ok] as usize) == j { j_over = true; break; } }
                                if j_over { continue; }
                            }
                            let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                        }
                    }
                }
            }
        }
        self.frame_count += 1;

        // 2. Awake-Dynamic vs Static pairs.
        let s_count = self.static_bvh.proxies.len();
        if s_count > 0 && s_count <= 8 {
            for i in 0..n {
                let a = dyn_list[i];
                if !a.is_awake { continue; }
                for si in 0..s_count {
                    let s = self.static_bvh.proxies[si];
                    if a.max_x >= s.min_x && a.min_x <= s.max_x
                        && a.max_y >= s.min_y && a.min_y <= s.max_y
                        && a.max_z >= s.min_z && a.min_z <= s.max_z
                        && a.filter.should_collide(s.filter)
                    {
                        let (sa, sb) = if s.shape_idx < a.shape_idx { (s.shape_idx, a.shape_idx) } else { (a.shape_idx, s.shape_idx) };
                        out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                    }
                }
            }
        } else if s_count > 8 {
            for i in 0..n {
                let a = dyn_list[i];
                if !a.is_awake { continue; }
                self.hits_scratch.clear();
                self.static_bvh.query_aabb(a.aabb(), a.filter, &mut self.hits_scratch);
                for hi in 0..self.hits_scratch.len() {
                    let sid = self.hits_scratch[hi];
                    let (sa, sb) = if sid < a.shape_idx { (sid, a.shape_idx) } else { (a.shape_idx, sid) };
                    out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }

        self.dyn_proxies = dyn_list;
    }

    pub fn query_aabb(&self, aabb: Aabb, filter: Filter, out_shapes: &mut Vec<u32>) {
        self.static_bvh.query_aabb(aabb, filter, out_shapes);
        for i in 0..self.dyn_proxies.len() {
            let p = self.dyn_proxies[i];
            if !filter.should_collide(p.filter) { continue; }
            if aabb.max.x >= p.min_x && aabb.min.x <= p.max_x
                && aabb.max.y >= p.min_y && aabb.min.y <= p.max_y
                && aabb.max.z >= p.min_z && aabb.min.z <= p.max_z
            {
                out_shapes.push(p.shape_idx);
            }
        }
    }

    pub fn query_ray(&self, ray: Ray, max_t: f32, filter: Filter, out_shapes: &mut Vec<u32>) {
        self.static_bvh.query_ray(ray, max_t, filter, out_shapes);
        let inv_dir = ray.inv_dir();
        for i in 0..self.dyn_proxies.len() {
            let p = self.dyn_proxies[i];
            if !filter.should_collide(p.filter) { continue; }
            if p.aabb().ray_intersect(ray.origin, inv_dir, max_t).is_some() {
                out_shapes.push(p.shape_idx);
            }
        }
    }
}

#[test]
fn test_broadphase_sap_and_bvh() {
    let mut bp = BroadPhase::new();
    let mut statics: Vec<BroadProxy> = Vec::new();
    for i in 0..20 {
        let x = (i as f32) * 3.0;
        statics.push(BroadProxy {
            shape_idx: i as u32, body_idx: 0,
            min_x: x - 1.0, max_x: x + 1.0, min_y: -1.0, max_y: 0.0, min_z: -1.0, max_z: 1.0,
            filter: Filter::ALL, is_awake: false, is_sensor: false,
        });
    }
    bp.static_bvh.rebuild(statics);

    let dyns = vec![
        BroadProxy {
            shape_idx: 100, body_idx: 1,
            min_x: -0.5, max_x: 0.5, min_y: -0.2, max_y: 0.8, min_z: -0.5, max_z: 0.5,
            filter: Filter::ALL, is_awake: true, is_sensor: false,
        },
        BroadProxy {
            shape_idx: 101, body_idx: 2,
            min_x: 0.2, max_x: 1.2, min_y: 0.0, max_y: 1.0, min_z: -0.5, max_z: 0.5,
            filter: Filter::ALL, is_awake: true, is_sensor: false,
        },
    ];
    let mut pairs = Vec::new();
    bp.find_pairs(dyns, &mut pairs);
    assert_eq!(pairs.len(), 3);
}
