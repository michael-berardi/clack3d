// Clack3D — Flat 4-Wide Dynamic BVH4 + Auto-Axis SAP + Static SAH BVH Broadphase:
//   - Static SAH BVH with zero-allocation recursive queries (zero fixed-size stack arrays)
//   - Flat 4-wide Dynamic BVH4 (`DynBvh4`, 128-byte POD nodes with `F4` SIMD bounds, fast midpoint
//     top-down build, O(N) bottom-up refit, O(1) stamp dedup, parallel chunked query API)
//   - Legacy Auto-Axis 1D Sweep-and-Prune (`SapItem`, `prepare_incremental_sap`, `sweep_sap_range`)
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

// ============================================================================
// FastPairSet — Open-Addressed Power-of-2 u64 Pair Set (load factor <= 0.55)
// ============================================================================

const FAST_PAIR_EMPTY: u64 = 0xFFFF_FFFF_FFFF_FFFF;
const FAST_PAIR_TOMB: u64 = 0xFFFF_FFFF_FFFF_FFFE;

#[derive(Clone, Debug)]
pub struct FastPairSet {
    slots: Vec<u64>,
    mask: usize,
    shift: u32,
    count: usize,
    used: usize,
}

impl FastPairSet {
    pub fn new(cap: usize) -> FastPairSet {
        let target = if cap == 0 { 16 } else { (cap * 20 + 10) / 11 + 1 };
        let mut table_cap: usize = 16;
        let mut bits: u32 = 4;
        while table_cap < target && bits < 30 {
            table_cap = table_cap << 1;
            bits += 1;
        }
        let mut slots: Vec<u64> = Vec::new();
        slots.resize(table_cap, FAST_PAIR_EMPTY);
        FastPairSet {
            slots,
            mask: table_cap - 1,
            shift: 64 - bits,
            count: 0,
            used: 0,
        }
    }

    fn mix(key: u64) -> u64 {
        (key ^ (key >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn clear(&mut self) {
        if self.used == 0 { return; }
        let n = self.slots.len();
        let mut i: usize = 0;
        while i < n {
            self.slots[i] = FAST_PAIR_EMPTY;
            i += 1;
        }
        self.count = 0;
        self.used = 0;
    }

    pub fn contains(&self, key: u64) -> bool {
        if self.count == 0 || key >= FAST_PAIR_TOMB {
            return false;
        }
        let mask = self.mask;
        let mut idx = (Self::mix(key) >> self.shift) as usize;
        loop {
            let slot = self.slots[idx];
            if slot == key {
                return true;
            }
            if slot == FAST_PAIR_EMPTY {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn rehash(&mut self) {
        let old_cap = self.slots.len();
        let mut new_cap = old_cap;
        let mut new_bits = 64 - self.shift;
        if (self.count + 1) * 40 > old_cap * 11 && new_bits < 30 {
            new_cap = old_cap << 1;
            new_bits += 1;
        }
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_bits;
        let mut new_slots: Vec<u64> = Vec::new();
        new_slots.resize(new_cap, FAST_PAIR_EMPTY);
        let mut i: usize = 0;
        while i < old_cap {
            let k = self.slots[i];
            if k < FAST_PAIR_TOMB {
                let mut idx = (Self::mix(k) >> new_shift) as usize;
                loop {
                    if new_slots[idx] == FAST_PAIR_EMPTY {
                        new_slots[idx] = k;
                        break;
                    }
                    idx = (idx + 1) & new_mask;
                }
            }
            i += 1;
        }
        self.slots = new_slots;
        self.mask = new_mask;
        self.shift = new_shift;
        self.used = self.count;
    }

    pub fn insert(&mut self, key: u64) -> bool {
        if key >= FAST_PAIR_TOMB {
            return false;
        }
        if (self.used + 1) * 20 > self.slots.len() * 11 {
            self.rehash();
        }
        let mask = self.mask;
        let cap = self.slots.len();
        let mut idx = (Self::mix(key) >> self.shift) as usize;
        let mut first_tomb: usize = cap;
        loop {
            let slot = self.slots[idx];
            if slot == key {
                return false;
            }
            if slot == FAST_PAIR_EMPTY {
                if first_tomb < cap {
                    self.slots[first_tomb] = key;
                } else {
                    self.slots[idx] = key;
                    self.used += 1;
                }
                self.count += 1;
                return true;
            }
            if slot == FAST_PAIR_TOMB && first_tomb == cap {
                first_tomb = idx;
            }
            idx = (idx + 1) & mask;
        }
    }

    pub fn remove(&mut self, key: u64) -> bool {
        if self.count == 0 || key >= FAST_PAIR_TOMB {
            return false;
        }
        let mask = self.mask;
        let mut idx = (Self::mix(key) >> self.shift) as usize;
        loop {
            let slot = self.slots[idx];
            if slot == key {
                self.slots[idx] = FAST_PAIR_TOMB;
                self.count -= 1;
                return true;
            }
            if slot == FAST_PAIR_EMPTY {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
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
        Self::subdivide(&mut self.nodes, &mut self.order, &self.proxies, 0, 0);
        self.dirty = false;
    }

    fn subdivide(
        nodes: &mut Vec<BvhNode>,
        order: &mut Vec<u32>,
        proxies: &Vec<BroadProxy>,
        idx: usize,
        depth: usize,
    ) {
        let first = nodes[idx].first as usize;
        let count = nodes[idx].count as usize;
        if count <= 4 || depth >= 48 { return; }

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

        let split = if axis == 0 {
            cmin.x + 0.5 * ex
        } else if axis == 1 {
            cmin.y + 0.5 * ey
        } else {
            cmin.z + 0.5 * ez
        };
        let mut mid = first;
        for i in first..(first + count) {
            let p = proxies[order[i] as usize];
            let c = if axis == 0 {
                0.5 * (p.min_x + p.max_x)
            } else if axis == 1 {
                0.5 * (p.min_y + p.max_y)
            } else {
                0.5 * (p.min_z + p.max_z)
            };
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

        Self::subdivide(nodes, order, proxies, left_idx, depth + 1);
        Self::subdivide(nodes, order, proxies, left_idx + 1, depth + 1);
    }

    pub fn query_aabb(&self, aabb: Aabb, filter: Filter, out_shapes: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        self.query_aabb_rec(0, aabb, filter, out_shapes);
    }

    fn query_aabb_rec(&self, node_idx: usize, aabb: Aabb, filter: Filter, out_shapes: &mut Vec<u32>) {
        let node = self.nodes[node_idx];
        if aabb.max.x < node.min_x || aabb.min.x > node.max_x
            || aabb.max.y < node.min_y || aabb.min.y > node.max_y
            || aabb.max.z < node.min_z || aabb.min.z > node.max_z
        {
            return;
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
            self.query_aabb_rec(l, aabb, filter, out_shapes);
            self.query_aabb_rec(l + 1, aabb, filter, out_shapes);
        }
    }

    pub fn query_ray(&self, ray: Ray, max_t: f32, filter: Filter, out_shapes: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        let inv_dir = ray.inv_dir();
        self.query_ray_rec(0, ray.origin, inv_dir, max_t, filter, out_shapes);
    }

    fn query_ray_rec(
        &self,
        node_idx: usize,
        origin: Vec3,
        inv_dir: Vec3,
        max_t: f32,
        filter: Filter,
        out_shapes: &mut Vec<u32>,
    ) {
        let node = self.nodes[node_idx];
        if node.aabb().ray_intersect(origin, inv_dir, max_t).is_none() { return; }
        if node.count > 0 {
            let start = node.first as usize;
            let end = start + node.count as usize;
            for i in start..end {
                let p = self.proxies[self.order[i] as usize];
                if !filter.should_collide(p.filter) { continue; }
                if p.aabb().ray_intersect(origin, inv_dir, max_t).is_some() {
                    out_shapes.push(p.shape_idx);
                }
            }
        } else {
            let l = node.first as usize;
            self.query_ray_rec(l, origin, inv_dir, max_t, filter, out_shapes);
            self.query_ray_rec(l + 1, origin, inv_dir, max_t, filter, out_shapes);
        }
    }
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

/// Compact cache-linear POD proxy projected onto the active SAP axes `(a, b, c)`.
/// Axis mapping:
///   - `sap_axis == 0`: `(a, b, c) = (X, Y, Z)`
///   - `sap_axis == 1`: `(a, b, c) = (Y, X, Z)`
///   - `sap_axis == 2`: `(a, b, c) = (Z, X, Y)`
#[derive(Clone, Copy, Debug)]
pub struct SapItem {
    pub min_a: f32,
    pub max_a: f32,
    pub min_b: f32,
    pub max_b: f32,
    pub min_c: f32,
    pub max_c: f32,
    pub shape_idx: u32,
    pub body_idx: u32,
    pub filter: Filter,
    pub is_awake: bool,
}

fn project_proxy(axis: u8, p: BroadProxy) -> SapItem {
    if axis == 0 {
        SapItem {
            min_a: p.min_x, max_a: p.max_x,
            min_b: p.min_y, max_b: p.max_y,
            min_c: p.min_z, max_c: p.max_z,
            shape_idx: p.shape_idx,
            body_idx: p.body_idx,
            filter: p.filter,
            is_awake: p.is_awake,
        }
    } else if axis == 1 {
        SapItem {
            min_a: p.min_y, max_a: p.max_y,
            min_b: p.min_x, max_b: p.max_x,
            min_c: p.min_z, max_c: p.max_z,
            shape_idx: p.shape_idx,
            body_idx: p.body_idx,
            filter: p.filter,
            is_awake: p.is_awake,
        }
    } else {
        SapItem {
            min_a: p.min_z, max_a: p.max_z,
            min_b: p.min_x, max_b: p.max_x,
            min_c: p.min_y, max_c: p.max_y,
            shape_idx: p.shape_idx,
            body_idx: p.body_idx,
            filter: p.filter,
            is_awake: p.is_awake,
        }
    }
}

fn reproject_item(old_axis: u8, new_axis: u8, it: SapItem) -> SapItem {
    let (min_x, max_x, min_y, max_y, min_z, max_z) = if old_axis == 0 {
        (it.min_a, it.max_a, it.min_b, it.max_b, it.min_c, it.max_c)
    } else if old_axis == 1 {
        (it.min_b, it.max_b, it.min_a, it.max_a, it.min_c, it.max_c)
    } else {
        (it.min_b, it.max_b, it.min_c, it.max_c, it.min_a, it.max_a)
    };
    if new_axis == 0 {
        SapItem {
            min_a: min_x, max_a: max_x,
            min_b: min_y, max_b: max_y,
            min_c: min_z, max_c: max_z,
            shape_idx: it.shape_idx,
            body_idx: it.body_idx,
            filter: it.filter,
            is_awake: it.is_awake,
        }
    } else if new_axis == 1 {
        SapItem {
            min_a: min_y, max_a: max_y,
            min_b: min_x, max_b: max_x,
            min_c: min_z, max_c: max_z,
            shape_idx: it.shape_idx,
            body_idx: it.body_idx,
            filter: it.filter,
            is_awake: it.is_awake,
        }
    } else {
        SapItem {
            min_a: min_z, max_a: max_z,
            min_b: min_x, max_b: max_x,
            min_c: min_y, max_c: max_y,
            shape_idx: it.shape_idx,
            body_idx: it.body_idx,
            filter: it.filter,
            is_awake: it.is_awake,
        }
    }
}

fn project_vec3(axis: u8, v: Vec3) -> Vec3 {
    if axis == 0 {
        v
    } else if axis == 1 {
        Vec3::new(v.y, v.x, v.z)
    } else {
        Vec3::new(v.z, v.x, v.y)
    }
}

fn choose_axis_from_proxies(proxies: &Vec<BroadProxy>) -> u8 {
    let n = proxies.len();
    if n <= 1 { return 0; }
    let mut sx: f32 = 0.0;
    let mut sy: f32 = 0.0;
    let mut sz: f32 = 0.0;
    for i in 0..n {
        let p = proxies[i];
        sx += 0.5 * (p.min_x + p.max_x);
        sy += 0.5 * (p.min_y + p.max_y);
        sz += 0.5 * (p.min_z + p.max_z);
    }
    let inv_n = 1.0 / (n as f32);
    let mx = sx * inv_n;
    let my = sy * inv_n;
    let mz = sz * inv_n;
    let mut vx: f32 = 0.0;
    let mut vy: f32 = 0.0;
    let mut vz: f32 = 0.0;
    for i in 0..n {
        let p = proxies[i];
        let dx = 0.5 * (p.min_x + p.max_x) - mx;
        let dy = 0.5 * (p.min_y + p.max_y) - my;
        let dz = 0.5 * (p.min_z + p.max_z) - mz;
        vx += dx * dx;
        vy += dy * dy;
        vz += dz * dz;
    }
    if vx >= vy && vx >= vz {
        0
    } else if vy >= vz {
        1
    } else {
        2
    }
}

// ============================================================================
// Flat 4-Wide Dynamic BVH4 (zero fixed-size arrays, 128-byte cache-line POD nodes)
// ============================================================================

const BVH4_EMPTY_MIN: f32 = 1.0e30;
const BVH4_EMPTY_MAX: f32 = -1.0e30;

#[derive(Clone, Copy, Debug)]
pub struct DynBvh4Node {
    pub min_x: F4,
    pub max_x: F4,
    pub min_y: F4,
    pub max_y: F4,
    pub min_z: F4,
    pub max_z: F4,
    pub c0: i32,
    pub c1: i32,
    pub c2: i32,
    pub c3: i32,
    pub n0: u32,
    pub n1: u32,
    pub n2: u32,
    pub n3: u32,
}

impl DynBvh4Node {
    pub const EMPTY: DynBvh4Node = DynBvh4Node {
        min_x: F4 { a: BVH4_EMPTY_MIN, b: BVH4_EMPTY_MIN, c: BVH4_EMPTY_MIN, d: BVH4_EMPTY_MIN },
        max_x: F4 { a: BVH4_EMPTY_MAX, b: BVH4_EMPTY_MAX, c: BVH4_EMPTY_MAX, d: BVH4_EMPTY_MAX },
        min_y: F4 { a: BVH4_EMPTY_MIN, b: BVH4_EMPTY_MIN, c: BVH4_EMPTY_MIN, d: BVH4_EMPTY_MIN },
        max_y: F4 { a: BVH4_EMPTY_MAX, b: BVH4_EMPTY_MAX, c: BVH4_EMPTY_MAX, d: BVH4_EMPTY_MAX },
        min_z: F4 { a: BVH4_EMPTY_MIN, b: BVH4_EMPTY_MIN, c: BVH4_EMPTY_MIN, d: BVH4_EMPTY_MIN },
        max_z: F4 { a: BVH4_EMPTY_MAX, b: BVH4_EMPTY_MAX, c: BVH4_EMPTY_MAX, d: BVH4_EMPTY_MAX },
        c0: -1, c1: -1, c2: -1, c3: -1,
        n0: 0, n1: 0, n2: 0, n3: 0,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct DynLeaf {
    pub shape_idx: u32,
    pub body_idx: u32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub min_z: f32,
    pub max_z: f32,
    pub filter: Filter,
}

#[derive(Clone, Copy, Debug)]
pub struct DynLeaf4 {
    pub min_x: F4,
    pub max_x: F4,
    pub min_y: F4,
    pub max_y: F4,
    pub min_z: F4,
    pub max_z: F4,
    pub s0: u32,
    pub s1: u32,
    pub s2: u32,
    pub s3: u32,
    pub b0: u32,
    pub b1: u32,
    pub b2: u32,
    pub b3: u32,
    pub f0: Filter,
    pub f1: Filter,
    pub f2: Filter,
    pub f3: Filter,
    pub count: u8,
}

impl DynLeaf4 {
    pub const EMPTY: DynLeaf4 = DynLeaf4 {
        min_x: F4 { a: BVH4_EMPTY_MIN, b: BVH4_EMPTY_MIN, c: BVH4_EMPTY_MIN, d: BVH4_EMPTY_MIN },
        max_x: F4 { a: BVH4_EMPTY_MAX, b: BVH4_EMPTY_MAX, c: BVH4_EMPTY_MAX, d: BVH4_EMPTY_MAX },
        min_y: F4 { a: BVH4_EMPTY_MIN, b: BVH4_EMPTY_MIN, c: BVH4_EMPTY_MIN, d: BVH4_EMPTY_MIN },
        max_y: F4 { a: BVH4_EMPTY_MAX, b: BVH4_EMPTY_MAX, c: BVH4_EMPTY_MAX, d: BVH4_EMPTY_MAX },
        min_z: F4 { a: BVH4_EMPTY_MIN, b: BVH4_EMPTY_MIN, c: BVH4_EMPTY_MIN, d: BVH4_EMPTY_MIN },
        max_z: F4 { a: BVH4_EMPTY_MAX, b: BVH4_EMPTY_MAX, c: BVH4_EMPTY_MAX, d: BVH4_EMPTY_MAX },
        s0: 0, s1: 0, s2: 0, s3: 0,
        b0: 0, b1: 0, b2: 0, b3: 0,
        f0: Filter { category: 0, mask: 0, group: 0 },
        f1: Filter { category: 0, mask: 0, group: 0 },
        f2: Filter { category: 0, mask: 0, group: 0 },
        f3: Filter { category: 0, mask: 0, group: 0 },
        count: 0,
    };

    fn set_lane_proxy(&mut self, lane: usize, p: BroadProxy) {
        if lane == 0 {
            self.min_x.a = p.min_x; self.max_x.a = p.max_x;
            self.min_y.a = p.min_y; self.max_y.a = p.max_y;
            self.min_z.a = p.min_z; self.max_z.a = p.max_z;
            self.s0 = p.shape_idx; self.b0 = p.body_idx; self.f0 = p.filter;
        } else if lane == 1 {
            self.min_x.b = p.min_x; self.max_x.b = p.max_x;
            self.min_y.b = p.min_y; self.max_y.b = p.max_y;
            self.min_z.b = p.min_z; self.max_z.b = p.max_z;
            self.s1 = p.shape_idx; self.b1 = p.body_idx; self.f1 = p.filter;
        } else if lane == 2 {
            self.min_x.c = p.min_x; self.max_x.c = p.max_x;
            self.min_y.c = p.min_y; self.max_y.c = p.max_y;
            self.min_z.c = p.min_z; self.max_z.c = p.max_z;
            self.s2 = p.shape_idx; self.b2 = p.body_idx; self.f2 = p.filter;
        } else {
            self.min_x.d = p.min_x; self.max_x.d = p.max_x;
            self.min_y.d = p.min_y; self.max_y.d = p.max_y;
            self.min_z.d = p.min_z; self.max_z.d = p.max_z;
            self.s3 = p.shape_idx; self.b3 = p.body_idx; self.f3 = p.filter;
        }
    }

    fn tombstone_lane(&mut self, lane: usize) {
        let empty_f = Filter { category: 0, mask: 0, group: 0 };
        if lane == 0 {
            self.min_x.a = BVH4_EMPTY_MIN; self.max_x.a = BVH4_EMPTY_MAX;
            self.min_y.a = BVH4_EMPTY_MIN; self.max_y.a = BVH4_EMPTY_MAX;
            self.min_z.a = BVH4_EMPTY_MIN; self.max_z.a = BVH4_EMPTY_MAX;
            self.f0 = empty_f;
        } else if lane == 1 {
            self.min_x.b = BVH4_EMPTY_MIN; self.max_x.b = BVH4_EMPTY_MAX;
            self.min_y.b = BVH4_EMPTY_MIN; self.max_y.b = BVH4_EMPTY_MAX;
            self.min_z.b = BVH4_EMPTY_MIN; self.max_z.b = BVH4_EMPTY_MAX;
            self.f1 = empty_f;
        } else if lane == 2 {
            self.min_x.c = BVH4_EMPTY_MIN; self.max_x.c = BVH4_EMPTY_MAX;
            self.min_y.c = BVH4_EMPTY_MIN; self.max_y.c = BVH4_EMPTY_MAX;
            self.min_z.c = BVH4_EMPTY_MIN; self.max_z.c = BVH4_EMPTY_MAX;
            self.f2 = empty_f;
        } else {
            self.min_x.d = BVH4_EMPTY_MIN; self.max_x.d = BVH4_EMPTY_MAX;
            self.min_y.d = BVH4_EMPTY_MIN; self.max_y.d = BVH4_EMPTY_MAX;
            self.min_z.d = BVH4_EMPTY_MIN; self.max_z.d = BVH4_EMPTY_MAX;
            self.f3 = empty_f;
        }
    }
}

#[derive(Clone, Debug)]
pub struct DynBvh4 {
    pub nodes: Vec<DynBvh4Node>,
    pub leaves: Vec<DynLeaf>,
    pub leaf_blocks: Vec<DynLeaf4>,
    leaf_block_first: Vec<u32>,
    leaf_to_block_lane: Vec<u32>,
    pub shape_to_leaf: Vec<i32>,
    pub root_aabb: Aabb,
}

fn dyn_leaf4_range_bounds(blocks: &Vec<DynLeaf4>, start: usize, count: usize) -> (f32, f32, f32, f32, f32, f32) {
    let b0 = &blocks[start];
    if count == 1 {
        return (
            b0.min_x.hmin(), b0.max_x.hmax(),
            b0.min_y.hmin(), b0.max_y.hmax(),
            b0.min_z.hmin(), b0.max_z.hmax(),
        );
    }
    let mut min_x = b0.min_x;
    let mut max_x = b0.max_x;
    let mut min_y = b0.min_y;
    let mut max_y = b0.max_y;
    let mut min_z = b0.min_z;
    let mut max_z = b0.max_z;
    let end = start + count;
    let mut bi = start + 1;
    while bi < end {
        let blk = &blocks[bi];
        min_x = min_x.min(blk.min_x);
        max_x = max_x.max(blk.max_x);
        min_y = min_y.min(blk.min_y);
        max_y = max_y.max(blk.max_y);
        min_z = min_z.min(blk.min_z);
        max_z = max_z.max(blk.max_z);
        bi += 1;
    }
    (
        min_x.hmin(), max_x.hmax(),
        min_y.hmin(), max_y.hmax(),
        min_z.hmin(), max_z.hmax(),
    )
}

#[derive(Clone, Copy, Debug)]
struct BvhBuildItem {
    cx: f32,
    cy: f32,
    cz: f32,
    shape_idx: u32,
}

fn subdivide_bvh_items(
    bin_nodes: &mut Vec<BvhNode>,
    items: &mut Vec<BvhBuildItem>,
    idx: usize,
    depth: usize,
    cmin_x: f32, cmin_y: f32, cmin_z: f32,
    cmax_x: f32, cmax_y: f32, cmax_z: f32,
) {
    let first = bin_nodes[idx].first as usize;
    let count = bin_nodes[idx].count as usize;
    if count <= 4 || depth >= 48 { return; }

    let ex = cmax_x - cmin_x;
    let ey = cmax_y - cmin_y;
    let ez = cmax_z - cmin_z;
    let axis: usize = if ex >= ey && ex >= ez { 0 } else if ey >= ez { 1 } else { 2 };
    let span = if axis == 0 { ex } else if axis == 1 { ey } else { ez };
    if span < 1.0e-6 { return; }

    let split2 = if axis == 0 {
        0.5 * (cmin_x + cmax_x)
    } else if axis == 1 {
        0.5 * (cmin_y + cmax_y)
    } else {
        0.5 * (cmin_z + cmax_z)
    };

    let end = first + count;
    let mut lcmin_x = BVH4_EMPTY_MIN; let mut lcmax_x = BVH4_EMPTY_MAX;
    let mut lcmin_y = BVH4_EMPTY_MIN; let mut lcmax_y = BVH4_EMPTY_MAX;
    let mut lcmin_z = BVH4_EMPTY_MIN; let mut lcmax_z = BVH4_EMPTY_MAX;

    let mut rcmin_x = BVH4_EMPTY_MIN; let mut rcmax_x = BVH4_EMPTY_MAX;
    let mut rcmin_y = BVH4_EMPTY_MIN; let mut rcmax_y = BVH4_EMPTY_MAX;
    let mut rcmin_z = BVH4_EMPTY_MIN; let mut rcmax_z = BVH4_EMPTY_MAX;

    let mut i = first;
    let mut j = end;
    while i < j {
        let p = items[i];
        let c = if axis == 0 { p.cx } else if axis == 1 { p.cy } else { p.cz };
        if c < split2 {
            if p.cx < lcmin_x { lcmin_x = p.cx; }
            if p.cx > lcmax_x { lcmax_x = p.cx; }
            if p.cy < lcmin_y { lcmin_y = p.cy; }
            if p.cy > lcmax_y { lcmax_y = p.cy; }
            if p.cz < lcmin_z { lcmin_z = p.cz; }
            if p.cz > lcmax_z { lcmax_z = p.cz; }
            i += 1;
        } else {
            if p.cx < rcmin_x { rcmin_x = p.cx; }
            if p.cx > rcmax_x { rcmax_x = p.cx; }
            if p.cy < rcmin_y { rcmin_y = p.cy; }
            if p.cy > rcmax_y { rcmax_y = p.cy; }
            if p.cz < rcmin_z { rcmin_z = p.cz; }
            if p.cz > rcmax_z { rcmax_z = p.cz; }
            j -= 1;
            items.swap(i, j);
        }
    }

    let mut mid = i;
    if mid == first || mid == end {
        mid = first + (count >> 1);
        lcmin_x = BVH4_EMPTY_MIN; lcmax_x = BVH4_EMPTY_MAX;
        lcmin_y = BVH4_EMPTY_MIN; lcmax_y = BVH4_EMPTY_MAX;
        lcmin_z = BVH4_EMPTY_MIN; lcmax_z = BVH4_EMPTY_MAX;
        let mut k = first;
        while k < mid {
            let p = items[k];
            if p.cx < lcmin_x { lcmin_x = p.cx; }
            if p.cx > lcmax_x { lcmax_x = p.cx; }
            if p.cy < lcmin_y { lcmin_y = p.cy; }
            if p.cy > lcmax_y { lcmax_y = p.cy; }
            if p.cz < lcmin_z { lcmin_z = p.cz; }
            if p.cz > lcmax_z { lcmax_z = p.cz; }
            k += 1;
        }
        rcmin_x = BVH4_EMPTY_MIN; rcmax_x = BVH4_EMPTY_MAX;
        rcmin_y = BVH4_EMPTY_MIN; rcmax_y = BVH4_EMPTY_MAX;
        rcmin_z = BVH4_EMPTY_MIN; rcmax_z = BVH4_EMPTY_MAX;
        while k < end {
            let p = items[k];
            if p.cx < rcmin_x { rcmin_x = p.cx; }
            if p.cx > rcmax_x { rcmax_x = p.cx; }
            if p.cy < rcmin_y { rcmin_y = p.cy; }
            if p.cy > rcmax_y { rcmax_y = p.cy; }
            if p.cz < rcmin_z { rcmin_z = p.cz; }
            if p.cz > rcmax_z { rcmax_z = p.cz; }
            k += 1;
        }
    }

    let lcount = mid - first;
    let rcount = end - mid;
    let left_idx = bin_nodes.len();
    bin_nodes.push(BvhNode {
        min_x: 0.0, min_y: 0.0, min_z: 0.0,
        max_x: 0.0, max_y: 0.0, max_z: 0.0,
        first: first as u32, count: lcount as u32,
    });
    bin_nodes.push(BvhNode {
        min_x: 0.0, min_y: 0.0, min_z: 0.0,
        max_x: 0.0, max_y: 0.0, max_z: 0.0,
        first: mid as u32, count: rcount as u32,
    });
    bin_nodes[idx].first = left_idx as u32;
    bin_nodes[idx].count = 0;

    subdivide_bvh_items(bin_nodes, items, left_idx, depth + 1, lcmin_x, lcmin_y, lcmin_z, lcmax_x, lcmax_y, lcmax_z);
    subdivide_bvh_items(bin_nodes, items, left_idx + 1, depth + 1, rcmin_x, rcmin_y, rcmin_z, rcmax_x, rcmax_y, rcmax_z);
}

/// Collapse 2 binary BVH levels into 1 flat 4-wide `DynBvh4Node` topology in pre-order.
/// Guarantees `child_idx > parent_idx` for every internal child; bounds are filled by `refit_bottom_up`.
fn collapse_bin_to_bvh4(
    bin_nodes: &Vec<BvhNode>,
    bvh4_nodes: &mut Vec<DynBvh4Node>,
    bin_idx: usize,
) -> i32 {
    let my_idx = bvh4_nodes.len();
    bvh4_nodes.push(DynBvh4Node::EMPTY);

    let bn = bin_nodes[bin_idx];
    if bn.count > 0 {
        let mut out = DynBvh4Node::EMPTY;
        out.c0 = bn.first as i32;
        out.n0 = bn.count;
        bvh4_nodes[my_idx] = out;
        return my_idx as i32;
    }

    let l = bn.first as usize;
    let r = l + 1;
    let bl = bin_nodes[l];
    let br = bin_nodes[r];

    let b0: i32;
    let mut b1: i32 = -1;
    let mut b2: i32 = -1;
    let mut b3: i32 = -1;
    let cnt: usize;

    if bl.count > 0 {
        b0 = l as i32;
        cnt = 1;
    } else {
        b0 = bl.first as i32;
        b1 = (bl.first + 1) as i32;
        cnt = 2;
    }

    if br.count > 0 {
        if cnt == 1 { b1 = r as i32; } else { b2 = r as i32; }
    } else {
        if cnt == 1 {
            b1 = br.first as i32;
            b2 = (br.first + 1) as i32;
        } else {
            b2 = br.first as i32;
            b3 = (br.first + 1) as i32;
        }
    }

    let mut out = DynBvh4Node::EMPTY;
    if b0 >= 0 {
        let ch = bin_nodes[b0 as usize];
        if ch.count > 0 {
            out.c0 = ch.first as i32; out.n0 = ch.count;
        } else {
            out.c0 = collapse_bin_to_bvh4(bin_nodes, bvh4_nodes, b0 as usize); out.n0 = 0;
        }
    }
    if b1 >= 0 {
        let ch = bin_nodes[b1 as usize];
        if ch.count > 0 {
            out.c1 = ch.first as i32; out.n1 = ch.count;
        } else {
            out.c1 = collapse_bin_to_bvh4(bin_nodes, bvh4_nodes, b1 as usize); out.n1 = 0;
        }
    }
    if b2 >= 0 {
        let ch = bin_nodes[b2 as usize];
        if ch.count > 0 {
            out.c2 = ch.first as i32; out.n2 = ch.count;
        } else {
            out.c2 = collapse_bin_to_bvh4(bin_nodes, bvh4_nodes, b2 as usize); out.n2 = 0;
        }
    }
    if b3 >= 0 {
        let ch = bin_nodes[b3 as usize];
        if ch.count > 0 {
            out.c3 = ch.first as i32; out.n3 = ch.count;
        } else {
            out.c3 = collapse_bin_to_bvh4(bin_nodes, bvh4_nodes, b3 as usize); out.n3 = 0;
        }
    }

    bvh4_nodes[my_idx] = out;
    my_idx as i32
}

impl DynBvh4 {
    pub fn new() -> DynBvh4 {
        DynBvh4 {
            nodes: Vec::new(),
            leaves: Vec::new(),
            leaf_blocks: Vec::new(),
            leaf_block_first: Vec::new(),
            leaf_to_block_lane: Vec::new(),
            shape_to_leaf: Vec::new(),
            root_aabb: Aabb::EMPTY,
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.leaves.clear();
        self.leaf_blocks.clear();
        self.leaf_block_first.clear();
        self.leaf_to_block_lane.clear();
        for i in 0..self.shape_to_leaf.len() {
            self.shape_to_leaf[i] = -1;
        }
        self.root_aabb = Aabb::EMPTY;
    }

    fn pack_leaf_range(&mut self, first: usize, count: usize) -> (usize, usize) {
        let block_start = self.leaf_blocks.len();
        let mut off: usize = 0;
        while off < count {
            let rem = count - off;
            let cnt = if rem >= 4 { 4 } else { rem };
            let bi = self.leaf_blocks.len();
            let mut blk = DynLeaf4::EMPTY;
            blk.count = cnt as u8;
            let base = first + off;
            let l0 = self.leaves[base];
            blk.min_x.a = l0.min_x; blk.max_x.a = l0.max_x;
            blk.min_y.a = l0.min_y; blk.max_y.a = l0.max_y;
            blk.min_z.a = l0.min_z; blk.max_z.a = l0.max_z;
            blk.s0 = l0.shape_idx; blk.b0 = l0.body_idx; blk.f0 = l0.filter;
            self.leaf_to_block_lane[base] = (bi as u32) << 2;
            if cnt >= 2 {
                let l1 = self.leaves[base + 1];
                blk.min_x.b = l1.min_x; blk.max_x.b = l1.max_x;
                blk.min_y.b = l1.min_y; blk.max_y.b = l1.max_y;
                blk.min_z.b = l1.min_z; blk.max_z.b = l1.max_z;
                blk.s1 = l1.shape_idx; blk.b1 = l1.body_idx; blk.f1 = l1.filter;
                self.leaf_to_block_lane[base + 1] = ((bi as u32) << 2) | 1;
            }
            if cnt >= 3 {
                let l2 = self.leaves[base + 2];
                blk.min_x.c = l2.min_x; blk.max_x.c = l2.max_x;
                blk.min_y.c = l2.min_y; blk.max_y.c = l2.max_y;
                blk.min_z.c = l2.min_z; blk.max_z.c = l2.max_z;
                blk.s2 = l2.shape_idx; blk.b2 = l2.body_idx; blk.f2 = l2.filter;
                self.leaf_to_block_lane[base + 2] = ((bi as u32) << 2) | 2;
            }
            if cnt >= 4 {
                let l3 = self.leaves[base + 3];
                blk.min_x.d = l3.min_x; blk.max_x.d = l3.max_x;
                blk.min_y.d = l3.min_y; blk.max_y.d = l3.max_y;
                blk.min_z.d = l3.min_z; blk.max_z.d = l3.max_z;
                blk.s3 = l3.shape_idx; blk.b3 = l3.body_idx; blk.f3 = l3.filter;
                self.leaf_to_block_lane[base + 3] = ((bi as u32) << 2) | 3;
            }
            self.leaf_blocks.push(blk);
            self.leaf_block_first.push(base as u32);
            off += 4;
        }
        (block_start, self.leaf_blocks.len() - block_start)
    }

    /// Rebuild the 4-wide BVH from all live `IncProxy` records reusing scratch buffers (zero steady-state allocs).
    fn rebuild_from_inc_items(
        &mut self,
        inc_proxies: &Vec<IncProxy>,
        tmp_nodes: &mut Vec<BvhNode>,
        tmp_items: &mut Vec<BvhBuildItem>,
    ) {
        self.nodes.clear();
        self.leaves.clear();
        self.leaf_blocks.clear();
        self.leaf_block_first.clear();
        self.leaf_to_block_lane.clear();
        tmp_items.clear();
        let cap_shapes = inc_proxies.len();
        if self.shape_to_leaf.len() < cap_shapes {
            self.shape_to_leaf.resize(cap_shapes, -1);
        }
        for i in 0..self.shape_to_leaf.len() {
            self.shape_to_leaf[i] = -1;
        }

        let mut cmin_x = BVH4_EMPTY_MIN; let mut cmax_x = BVH4_EMPTY_MAX;
        let mut cmin_y = BVH4_EMPTY_MIN; let mut cmax_y = BVH4_EMPTY_MAX;
        let mut cmin_z = BVH4_EMPTY_MIN; let mut cmax_z = BVH4_EMPTY_MAX;

        let mut si: usize = 0;
        while si < cap_shapes {
            let p = inc_proxies[si];
            if p.alive {
                let cx = p.min_x + p.max_x;
                let cy = p.min_y + p.max_y;
                let cz = p.min_z + p.max_z;
                if cx < cmin_x { cmin_x = cx; }
                if cx > cmax_x { cmax_x = cx; }
                if cy < cmin_y { cmin_y = cy; }
                if cy > cmax_y { cmax_y = cy; }
                if cz < cmin_z { cmin_z = cz; }
                if cz > cmax_z { cmax_z = cz; }
                tmp_items.push(BvhBuildItem { cx, cy, cz, shape_idx: p.shape_idx });
            }
            si += 1;
        }

        let n = tmp_items.len();
        if n == 0 {
            self.root_aabb = Aabb::EMPTY;
            return;
        }

        if self.leaves.capacity() < n {
            self.leaves.reserve(n - self.leaves.len());
        }

        if n <= 4 {
            let mut root = DynBvh4Node::EMPTY;
            root.c0 = 0;
            root.n0 = n as u32;
            self.nodes.push(root);
        } else {
            tmp_nodes.clear();
            let est_bin = n + (n >> 1);
            if tmp_nodes.capacity() < est_bin {
                tmp_nodes.reserve(est_bin - tmp_nodes.len());
            }
            tmp_nodes.push(BvhNode {
                min_x: 0.0, min_y: 0.0, min_z: 0.0,
                max_x: 0.0, max_y: 0.0, max_z: 0.0,
                first: 0, count: n as u32,
            });
            subdivide_bvh_items(
                tmp_nodes, tmp_items, 0, 0,
                cmin_x, cmin_y, cmin_z, cmax_x, cmax_y, cmax_z,
            );
            let est_bvh4 = (tmp_nodes.len() >> 1) + 4;
            if self.nodes.capacity() < est_bvh4 {
                self.nodes.reserve(est_bvh4 - self.nodes.len());
            }
            let _ = collapse_bin_to_bvh4(tmp_nodes, &mut self.nodes, 0);
        }

        let mut li: usize = 0;
        while li < n {
            let s_idx = tmp_items[li].shape_idx as usize;
            let p = inc_proxies[s_idx];
            self.leaves.push(DynLeaf {
                shape_idx: p.shape_idx,
                body_idx: p.body_idx,
                min_x: p.min_x, max_x: p.max_x,
                min_y: p.min_y, max_y: p.max_y,
                min_z: p.min_z, max_z: p.max_z,
                filter: p.filter,
            });
            self.shape_to_leaf[s_idx] = li as i32;
            li += 1;
        }

        self.leaf_to_block_lane.resize(n, 0);
        let est_blocks = (n >> 1) + 4;
        if self.leaf_blocks.capacity() < est_blocks {
            self.leaf_blocks.reserve(est_blocks - self.leaf_blocks.len());
        }
        if self.leaf_block_first.capacity() < est_blocks {
            self.leaf_block_first.reserve(est_blocks - self.leaf_block_first.len());
        }

        let num_nodes = self.nodes.len();
        let mut ni: usize = 0;
        while ni < num_nodes {
            let mut nd = self.nodes[ni];
            if nd.n0 > 0 {
                let (bs, bc) = self.pack_leaf_range(nd.c0 as usize, nd.n0 as usize);
                nd.c0 = bs as i32; nd.n0 = bc as u32;
            }
            if nd.n1 > 0 {
                let (bs, bc) = self.pack_leaf_range(nd.c1 as usize, nd.n1 as usize);
                nd.c1 = bs as i32; nd.n1 = bc as u32;
            }
            if nd.n2 > 0 {
                let (bs, bc) = self.pack_leaf_range(nd.c2 as usize, nd.n2 as usize);
                nd.c2 = bs as i32; nd.n2 = bc as u32;
            }
            if nd.n3 > 0 {
                let (bs, bc) = self.pack_leaf_range(nd.c3 as usize, nd.n3 as usize);
                nd.c3 = bs as i32; nd.n3 = bc as u32;
            }
            self.nodes[ni] = nd;
            ni += 1;
        }

        self.refit_nodes_bottom_up();
    }

    fn sync_leaf_blocks_from_leaves(&mut self) {
        let num_blocks = self.leaf_blocks.len();
        let mut bi: usize = 0;
        while bi < num_blocks {
            let first = self.leaf_block_first[bi] as usize;
            let mut blk = self.leaf_blocks[bi];
            let cnt = blk.count;
            if cnt >= 1 {
                let l0 = self.leaves[first];
                blk.min_x.a = l0.min_x; blk.max_x.a = l0.max_x;
                blk.min_y.a = l0.min_y; blk.max_y.a = l0.max_y;
                blk.min_z.a = l0.min_z; blk.max_z.a = l0.max_z;
                blk.s0 = l0.shape_idx; blk.b0 = l0.body_idx; blk.f0 = l0.filter;
            }
            if cnt >= 2 {
                let l1 = self.leaves[first + 1];
                blk.min_x.b = l1.min_x; blk.max_x.b = l1.max_x;
                blk.min_y.b = l1.min_y; blk.max_y.b = l1.max_y;
                blk.min_z.b = l1.min_z; blk.max_z.b = l1.max_z;
                blk.s1 = l1.shape_idx; blk.b1 = l1.body_idx; blk.f1 = l1.filter;
            }
            if cnt >= 3 {
                let l2 = self.leaves[first + 2];
                blk.min_x.c = l2.min_x; blk.max_x.c = l2.max_x;
                blk.min_y.c = l2.min_y; blk.max_y.c = l2.max_y;
                blk.min_z.c = l2.min_z; blk.max_z.c = l2.max_z;
                blk.s2 = l2.shape_idx; blk.b2 = l2.body_idx; blk.f2 = l2.filter;
            }
            if cnt >= 4 {
                let l3 = self.leaves[first + 3];
                blk.min_x.d = l3.min_x; blk.max_x.d = l3.max_x;
                blk.min_y.d = l3.min_y; blk.max_y.d = l3.max_y;
                blk.min_z.d = l3.min_z; blk.max_z.d = l3.max_z;
                blk.s3 = l3.shape_idx; blk.b3 = l3.body_idx; blk.f3 = l3.filter;
            }
            self.leaf_blocks[bi] = blk;
            bi += 1;
        }
    }

    fn refit_nodes_bottom_up(&mut self) {
        let num_nodes = self.nodes.len();
        if num_nodes == 0 {
            self.root_aabb = Aabb::EMPTY;
            return;
        }
        let mut i = num_nodes;
        while i > 0 {
            i -= 1;
            let mut node = self.nodes[i];
            if node.n0 > 0 {
                let (lx, hx, ly, hy, lz, hz) = dyn_leaf4_range_bounds(&self.leaf_blocks, node.c0 as usize, node.n0 as usize);
                node.min_x.a = lx; node.max_x.a = hx;
                node.min_y.a = ly; node.max_y.a = hy;
                node.min_z.a = lz; node.max_z.a = hz;
            } else if node.c0 >= 0 {
                let ch = &self.nodes[node.c0 as usize];
                node.min_x.a = ch.min_x.hmin(); node.max_x.a = ch.max_x.hmax();
                node.min_y.a = ch.min_y.hmin(); node.max_y.a = ch.max_y.hmax();
                node.min_z.a = ch.min_z.hmin(); node.max_z.a = ch.max_z.hmax();
            }
            if node.n1 > 0 {
                let (lx, hx, ly, hy, lz, hz) = dyn_leaf4_range_bounds(&self.leaf_blocks, node.c1 as usize, node.n1 as usize);
                node.min_x.b = lx; node.max_x.b = hx;
                node.min_y.b = ly; node.max_y.b = hy;
                node.min_z.b = lz; node.max_z.b = hz;
            } else if node.c1 >= 0 {
                let ch = &self.nodes[node.c1 as usize];
                node.min_x.b = ch.min_x.hmin(); node.max_x.b = ch.max_x.hmax();
                node.min_y.b = ch.min_y.hmin(); node.max_y.b = ch.max_y.hmax();
                node.min_z.b = ch.min_z.hmin(); node.max_z.b = ch.max_z.hmax();
            }
            if node.n2 > 0 {
                let (lx, hx, ly, hy, lz, hz) = dyn_leaf4_range_bounds(&self.leaf_blocks, node.c2 as usize, node.n2 as usize);
                node.min_x.c = lx; node.max_x.c = hx;
                node.min_y.c = ly; node.max_y.c = hy;
                node.min_z.c = lz; node.max_z.c = hz;
            } else if node.c2 >= 0 {
                let ch = &self.nodes[node.c2 as usize];
                node.min_x.c = ch.min_x.hmin(); node.max_x.c = ch.max_x.hmax();
                node.min_y.c = ch.min_y.hmin(); node.max_y.c = ch.max_y.hmax();
                node.min_z.c = ch.min_z.hmin(); node.max_z.c = ch.max_z.hmax();
            }
            if node.n3 > 0 {
                let (lx, hx, ly, hy, lz, hz) = dyn_leaf4_range_bounds(&self.leaf_blocks, node.c3 as usize, node.n3 as usize);
                node.min_x.d = lx; node.max_x.d = hx;
                node.min_y.d = ly; node.max_y.d = hy;
                node.min_z.d = lz; node.max_z.d = hz;
            } else if node.c3 >= 0 {
                let ch = &self.nodes[node.c3 as usize];
                node.min_x.d = ch.min_x.hmin(); node.max_x.d = ch.max_x.hmax();
                node.min_y.d = ch.min_y.hmin(); node.max_y.d = ch.max_y.hmax();
                node.min_z.d = ch.min_z.hmin(); node.max_z.d = ch.max_z.hmax();
            }
            self.nodes[i] = node;
        }
        let root = &self.nodes[0];
        self.root_aabb = Aabb::new(
            Vec3::new(root.min_x.hmin(), root.min_y.hmin(), root.min_z.hmin()),
            Vec3::new(root.max_x.hmax(), root.max_y.hmax(), root.max_z.hmax()),
        );
    }

    /// O(N) bottom-up refit of all `DynLeaf4` blocks and `DynBvh4Node` bounds after in-place leaf AABB updates.
    /// Relies on the pre-order invariant `child_idx > parent_idx` for all internal children. Zero allocations.
    pub fn refit_bottom_up(&mut self) {
        self.sync_leaf_blocks_from_leaves();
        self.refit_nodes_bottom_up();
    }

    pub fn query_aabb(&self, aabb: Aabb, filter: Filter, out_shapes: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        if !self.root_aabb.overlaps(aabb) { return; }
        let qx0 = F4::splat(aabb.min.x); let qx1 = F4::splat(aabb.max.x);
        let qy0 = F4::splat(aabb.min.y); let qy1 = F4::splat(aabb.max.y);
        let qz0 = F4::splat(aabb.min.z); let qz1 = F4::splat(aabb.max.z);
        self.query_aabb_rec(0, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes);
    }

    fn query_aabb_leaf(
        &self,
        start: usize,
        count: usize,
        qx0: F4, qx1: F4, qy0: F4, qy1: F4, qz0: F4, qz1: F4,
        filter: Filter,
        out_shapes: &mut Vec<u32>,
    ) {
        let end = start + count;
        let mut bi = start;
        while bi < end {
            let blk = &self.leaf_blocks[bi];
            let dx = qx1.min(blk.max_x).sub(qx0.max(blk.min_x));
            let dy = qy1.min(blk.max_y).sub(qy0.max(blk.min_y));
            let dz = qz1.min(blk.max_z).sub(qz0.max(blk.min_z));
            let m = dx.min(dy).min(dz);
            let mask: u32 = ((m.a >= 0.0) as u32)
                | (((m.b >= 0.0) as u32) << 1)
                | (((m.c >= 0.0) as u32) << 2)
                | (((m.d >= 0.0) as u32) << 3);
            if mask == 0 { bi += 1; continue; }
            if (mask & 1) != 0 && filter.should_collide(blk.f0) { out_shapes.push(blk.s0); }
            if (mask & 2) != 0 && filter.should_collide(blk.f1) { out_shapes.push(blk.s1); }
            if (mask & 4) != 0 && filter.should_collide(blk.f2) { out_shapes.push(blk.s2); }
            if (mask & 8) != 0 && filter.should_collide(blk.f3) { out_shapes.push(blk.s3); }
            bi += 1;
        }
    }

    fn query_aabb_rec(
        &self,
        node_idx: usize,
        qx0: F4, qx1: F4, qy0: F4, qy1: F4, qz0: F4, qz1: F4,
        filter: Filter,
        out_shapes: &mut Vec<u32>,
    ) {
        let node = &self.nodes[node_idx];
        let dx = qx1.min(node.max_x).sub(qx0.max(node.min_x));
        let dy = qy1.min(node.max_y).sub(qy0.max(node.min_y));
        let dz = qz1.min(node.max_z).sub(qz0.max(node.min_z));
        let m = dx.min(dy).min(dz);
        let mask: u32 = ((m.a >= 0.0) as u32)
            | (((m.b >= 0.0) as u32) << 1)
            | (((m.c >= 0.0) as u32) << 2)
            | (((m.d >= 0.0) as u32) << 3);
        if mask == 0 { return; }
        if (mask & 1) != 0 {
            if node.n0 > 0 { self.query_aabb_leaf(node.c0 as usize, node.n0 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
            else if node.c0 >= 0 { self.query_aabb_rec(node.c0 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
        }
        if (mask & 2) != 0 {
            if node.n1 > 0 { self.query_aabb_leaf(node.c1 as usize, node.n1 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
            else if node.c1 >= 0 { self.query_aabb_rec(node.c1 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
        }
        if (mask & 4) != 0 {
            if node.n2 > 0 { self.query_aabb_leaf(node.c2 as usize, node.n2 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
            else if node.c2 >= 0 { self.query_aabb_rec(node.c2 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
        }
        if (mask & 8) != 0 {
            if node.n3 > 0 { self.query_aabb_leaf(node.c3 as usize, node.n3 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
            else if node.c3 >= 0 { self.query_aabb_rec(node.c3 as usize, qx0, qx1, qy0, qy1, qz0, qz1, filter, out_shapes); }
        }
    }

    pub fn query_ray(&self, ray: Ray, max_t: f32, filter: Filter, out_shapes: &mut Vec<u32>) {
        if self.nodes.is_empty() { return; }
        let inv_dir = ray.inv_dir();
        if self.root_aabb.ray_intersect(ray.origin, inv_dir, max_t).is_none() { return; }
        self.query_ray_rec(0, ray.origin, inv_dir, max_t, filter, out_shapes);
    }

    fn query_ray_leaf(&self, start: usize, count: usize, origin: Vec3, inv_dir: Vec3, max_t: f32, filter: Filter, out_shapes: &mut Vec<u32>) {
        let end = start + count;
        let mut bi = start;
        while bi < end {
            let blk = &self.leaf_blocks[bi];
            let cnt = blk.count;
            if cnt >= 1 && filter.should_collide(blk.f0) {
                let bb = Aabb::new(Vec3::new(blk.min_x.a, blk.min_y.a, blk.min_z.a), Vec3::new(blk.max_x.a, blk.max_y.a, blk.max_z.a));
                if bb.ray_intersect(origin, inv_dir, max_t).is_some() { out_shapes.push(blk.s0); }
            }
            if cnt >= 2 && filter.should_collide(blk.f1) {
                let bb = Aabb::new(Vec3::new(blk.min_x.b, blk.min_y.b, blk.min_z.b), Vec3::new(blk.max_x.b, blk.max_y.b, blk.max_z.b));
                if bb.ray_intersect(origin, inv_dir, max_t).is_some() { out_shapes.push(blk.s1); }
            }
            if cnt >= 3 && filter.should_collide(blk.f2) {
                let bb = Aabb::new(Vec3::new(blk.min_x.c, blk.min_y.c, blk.min_z.c), Vec3::new(blk.max_x.c, blk.max_y.c, blk.max_z.c));
                if bb.ray_intersect(origin, inv_dir, max_t).is_some() { out_shapes.push(blk.s2); }
            }
            if cnt >= 4 && filter.should_collide(blk.f3) {
                let bb = Aabb::new(Vec3::new(blk.min_x.d, blk.min_y.d, blk.min_z.d), Vec3::new(blk.max_x.d, blk.max_y.d, blk.max_z.d));
                if bb.ray_intersect(origin, inv_dir, max_t).is_some() { out_shapes.push(blk.s3); }
            }
            bi += 1;
        }
    }

    fn query_ray_rec(&self, node_idx: usize, origin: Vec3, inv_dir: Vec3, max_t: f32, filter: Filter, out_shapes: &mut Vec<u32>) {
        let node = &self.nodes[node_idx];
        if node.c0 >= 0 && Aabb::new(Vec3::new(node.min_x.a, node.min_y.a, node.min_z.a), Vec3::new(node.max_x.a, node.max_y.a, node.max_z.a)).ray_intersect(origin, inv_dir, max_t).is_some() {
            if node.n0 > 0 { self.query_ray_leaf(node.c0 as usize, node.n0 as usize, origin, inv_dir, max_t, filter, out_shapes); }
            else { self.query_ray_rec(node.c0 as usize, origin, inv_dir, max_t, filter, out_shapes); }
        }
        if node.c1 >= 0 && Aabb::new(Vec3::new(node.min_x.b, node.min_y.b, node.min_z.b), Vec3::new(node.max_x.b, node.max_y.b, node.max_z.b)).ray_intersect(origin, inv_dir, max_t).is_some() {
            if node.n1 > 0 { self.query_ray_leaf(node.c1 as usize, node.n1 as usize, origin, inv_dir, max_t, filter, out_shapes); }
            else { self.query_ray_rec(node.c1 as usize, origin, inv_dir, max_t, filter, out_shapes); }
        }
        if node.c2 >= 0 && Aabb::new(Vec3::new(node.min_x.c, node.min_y.c, node.min_z.c), Vec3::new(node.max_x.c, node.max_y.c, node.max_z.c)).ray_intersect(origin, inv_dir, max_t).is_some() {
            if node.n2 > 0 { self.query_ray_leaf(node.c2 as usize, node.n2 as usize, origin, inv_dir, max_t, filter, out_shapes); }
            else { self.query_ray_rec(node.c2 as usize, origin, inv_dir, max_t, filter, out_shapes); }
        }
        if node.c3 >= 0 && Aabb::new(Vec3::new(node.min_x.d, node.min_y.d, node.min_z.d), Vec3::new(node.max_x.d, node.max_y.d, node.max_z.d)).ray_intersect(origin, inv_dir, max_t).is_some() {
            if node.n3 > 0 { self.query_ray_leaf(node.c3 as usize, node.n3 as usize, origin, inv_dir, max_t, filter, out_shapes); }
            else { self.query_ray_rec(node.c3 as usize, origin, inv_dir, max_t, filter, out_shapes); }
        }
    }
}

struct Bvh4QueryCtx {
    min_x: F4,
    max_x: F4,
    min_y: F4,
    max_y: F4,
    min_z: F4,
    max_z: F4,
    shape_idx: u32,
    body_idx: u32,
    filter: Filter,
    cur_stamp: u32,
}

fn check_bvh4_leaf_ctx(
    bvh: &DynBvh4,
    start: usize,
    count: usize,
    ctx: &Bvh4QueryCtx,
    moved_stamp: &Vec<u32>,
    out: &mut Vec<BroadPair>,
) {
    let end = start + count;
    let mut bi = start;
    let a_shape = ctx.shape_idx;
    let a_body = ctx.body_idx;
    let a_filter = ctx.filter;
    let cur_stamp = ctx.cur_stamp;
    while bi < end {
        let blk = &bvh.leaf_blocks[bi];
        let dx = ctx.max_x.min(blk.max_x).sub(ctx.min_x.max(blk.min_x));
        let dy = ctx.max_y.min(blk.max_y).sub(ctx.min_y.max(blk.min_y));
        let dz = ctx.max_z.min(blk.max_z).sub(ctx.min_z.max(blk.min_z));
        let m = dx.min(dy).min(dz);
        let mask: u32 = ((m.a >= 0.0) as u32)
            | (((m.b >= 0.0) as u32) << 1)
            | (((m.c >= 0.0) as u32) << 2)
            | (((m.d >= 0.0) as u32) << 3);
        if mask == 0 { bi += 1; continue; }
        if (mask & 1) != 0 && blk.b0 != a_body && a_filter.should_collide(blk.f0) {
            let b_shape = blk.s0;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                out.push(BroadPair { shape_a: sa, shape_b: sb });
            }
        }
        if (mask & 2) != 0 && blk.b1 != a_body && a_filter.should_collide(blk.f1) {
            let b_shape = blk.s1;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                out.push(BroadPair { shape_a: sa, shape_b: sb });
            }
        }
        if (mask & 4) != 0 && blk.b2 != a_body && a_filter.should_collide(blk.f2) {
            let b_shape = blk.s2;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                out.push(BroadPair { shape_a: sa, shape_b: sb });
            }
        }
        if (mask & 8) != 0 && blk.b3 != a_body && a_filter.should_collide(blk.f3) {
            let b_shape = blk.s3;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                out.push(BroadPair { shape_a: sa, shape_b: sb });
            }
        }
        bi += 1;
    }
}

fn query_bvh4_rec(
    bvh: &DynBvh4,
    node_idx: usize,
    ctx: &Bvh4QueryCtx,
    moved_stamp: &Vec<u32>,
    out: &mut Vec<BroadPair>,
) {
    let node = &bvh.nodes[node_idx];
    let dx = ctx.max_x.min(node.max_x).sub(ctx.min_x.max(node.min_x));
    let dy = ctx.max_y.min(node.max_y).sub(ctx.min_y.max(node.min_y));
    let dz = ctx.max_z.min(node.max_z).sub(ctx.min_z.max(node.min_z));
    let m = dx.min(dy).min(dz);
    let mask: u32 = ((m.a >= 0.0) as u32)
        | (((m.b >= 0.0) as u32) << 1)
        | (((m.c >= 0.0) as u32) << 2)
        | (((m.d >= 0.0) as u32) << 3);
    if mask == 0 { return; }

    if (mask & 1) != 0 {
        let n0 = node.n0;
        if n0 > 0 {
            check_bvh4_leaf_ctx(bvh, node.c0 as usize, n0 as usize, ctx, moved_stamp, out);
        } else if node.c0 >= 0 {
            query_bvh4_rec(bvh, node.c0 as usize, ctx, moved_stamp, out);
        }
    }
    if (mask & 2) != 0 {
        let n1 = node.n1;
        if n1 > 0 {
            check_bvh4_leaf_ctx(bvh, node.c1 as usize, n1 as usize, ctx, moved_stamp, out);
        } else if node.c1 >= 0 {
            query_bvh4_rec(bvh, node.c1 as usize, ctx, moved_stamp, out);
        }
    }
    if (mask & 4) != 0 {
        let n2 = node.n2;
        if n2 > 0 {
            check_bvh4_leaf_ctx(bvh, node.c2 as usize, n2 as usize, ctx, moved_stamp, out);
        } else if node.c2 >= 0 {
            query_bvh4_rec(bvh, node.c2 as usize, ctx, moved_stamp, out);
        }
    }
    if (mask & 8) != 0 {
        let n3 = node.n3;
        if n3 > 0 {
            check_bvh4_leaf_ctx(bvh, node.c3 as usize, n3 as usize, ctx, moved_stamp, out);
        } else if node.c3 >= 0 {
            query_bvh4_rec(bvh, node.c3 as usize, ctx, moved_stamp, out);
        }
    }
}

fn check_bvh4_leaf_ctx_filtered(
    bvh: &DynBvh4,
    start: usize,
    count: usize,
    ctx: &Bvh4QueryCtx,
    moved_stamp: &Vec<u32>,
    existing: &FastPairSet,
    out: &mut Vec<BroadPair>,
) {
    let end = start + count;
    let mut bi = start;
    let a_shape = ctx.shape_idx;
    let a_body = ctx.body_idx;
    let a_filter = ctx.filter;
    let cur_stamp = ctx.cur_stamp;
    while bi < end {
        let blk = &bvh.leaf_blocks[bi];
        let dx = ctx.max_x.min(blk.max_x).sub(ctx.min_x.max(blk.min_x));
        let dy = ctx.max_y.min(blk.max_y).sub(ctx.min_y.max(blk.min_y));
        let dz = ctx.max_z.min(blk.max_z).sub(ctx.min_z.max(blk.min_z));
        let m = dx.min(dy).min(dz);
        let mask: u32 = ((m.a >= 0.0) as u32)
            | (((m.b >= 0.0) as u32) << 1)
            | (((m.c >= 0.0) as u32) << 2)
            | (((m.d >= 0.0) as u32) << 3);
        if mask == 0 { bi += 1; continue; }
        if (mask & 1) != 0 && blk.b0 != a_body && a_filter.should_collide(blk.f0) {
            let b_shape = blk.s0;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                let key = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(key) {
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }
        if (mask & 2) != 0 && blk.b1 != a_body && a_filter.should_collide(blk.f1) {
            let b_shape = blk.s1;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                let key = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(key) {
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }
        if (mask & 4) != 0 && blk.b2 != a_body && a_filter.should_collide(blk.f2) {
            let b_shape = blk.s2;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                let key = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(key) {
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }
        if (mask & 8) != 0 && blk.b3 != a_body && a_filter.should_collide(blk.f3) {
            let b_shape = blk.s3;
            if b_shape > a_shape || moved_stamp[b_shape as usize] != cur_stamp {
                let (sa, sb) = if a_shape < b_shape { (a_shape, b_shape) } else { (b_shape, a_shape) };
                let key = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(key) {
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }
        bi += 1;
    }
}

fn query_bvh4_rec_filtered(
    bvh: &DynBvh4,
    node_idx: usize,
    ctx: &Bvh4QueryCtx,
    moved_stamp: &Vec<u32>,
    existing: &FastPairSet,
    out: &mut Vec<BroadPair>,
) {
    let node = &bvh.nodes[node_idx];
    let dx = ctx.max_x.min(node.max_x).sub(ctx.min_x.max(node.min_x));
    let dy = ctx.max_y.min(node.max_y).sub(ctx.min_y.max(node.min_y));
    let dz = ctx.max_z.min(node.max_z).sub(ctx.min_z.max(node.min_z));
    let m = dx.min(dy).min(dz);
    let mask: u32 = ((m.a >= 0.0) as u32)
        | (((m.b >= 0.0) as u32) << 1)
        | (((m.c >= 0.0) as u32) << 2)
        | (((m.d >= 0.0) as u32) << 3);
    if mask == 0 { return; }

    if (mask & 1) != 0 {
        let n0 = node.n0;
        if n0 > 0 {
            check_bvh4_leaf_ctx_filtered(bvh, node.c0 as usize, n0 as usize, ctx, moved_stamp, existing, out);
        } else if node.c0 >= 0 {
            query_bvh4_rec_filtered(bvh, node.c0 as usize, ctx, moved_stamp, existing, out);
        }
    }
    if (mask & 2) != 0 {
        let n1 = node.n1;
        if n1 > 0 {
            check_bvh4_leaf_ctx_filtered(bvh, node.c1 as usize, n1 as usize, ctx, moved_stamp, existing, out);
        } else if node.c1 >= 0 {
            query_bvh4_rec_filtered(bvh, node.c1 as usize, ctx, moved_stamp, existing, out);
        }
    }
    if (mask & 4) != 0 {
        let n2 = node.n2;
        if n2 > 0 {
            check_bvh4_leaf_ctx_filtered(bvh, node.c2 as usize, n2 as usize, ctx, moved_stamp, existing, out);
        } else if node.c2 >= 0 {
            query_bvh4_rec_filtered(bvh, node.c2 as usize, ctx, moved_stamp, existing, out);
        }
    }
    if (mask & 8) != 0 {
        let n3 = node.n3;
        if n3 > 0 {
            check_bvh4_leaf_ctx_filtered(bvh, node.c3 as usize, n3 as usize, ctx, moved_stamp, existing, out);
        } else if node.c3 >= 0 {
            query_bvh4_rec_filtered(bvh, node.c3 as usize, ctx, moved_stamp, existing, out);
        }
    }
}

/// Query `moved[lo..hi]` against a flat 4-wide `DynBvh4` with O(1) moved-vs-moved deduplication.
/// Emits canonical `(min, max)` pairs in deterministic order (parallelizable across disjoint ranges).
pub fn query_dyn_bvh_range(
    bvh: &DynBvh4,
    moved: &Vec<BroadProxy>,
    moved_stamp: &Vec<u32>,
    cur_stamp: u32,
    lo: usize,
    hi: usize,
    out: &mut Vec<BroadPair>,
) {
    if bvh.nodes.is_empty() { return; }
    let nm = moved.len();
    let start = if lo < nm { lo } else { nm };
    let end = if hi < nm { hi } else { nm };
    if start >= end { return; }

    let mut i = start;
    while i < end {
        let a = &moved[i];
        let ctx = Bvh4QueryCtx {
            min_x: F4::splat(a.min_x),
            max_x: F4::splat(a.max_x),
            min_y: F4::splat(a.min_y),
            max_y: F4::splat(a.max_y),
            min_z: F4::splat(a.min_z),
            max_z: F4::splat(a.max_z),
            shape_idx: a.shape_idx,
            body_idx: a.body_idx,
            filter: a.filter,
            cur_stamp,
        };
        query_bvh4_rec(bvh, 0, &ctx, moved_stamp, out);
        i += 1;
    }
}

/// Query `moved[lo..hi]` against a flat 4-wide `DynBvh4`, skipping any pair already present in `existing`.
/// Parallelizable read-only across disjoint `moved[lo..hi]` ranges with deterministic output order.
pub fn query_dyn_bvh_range_filtered(
    bvh: &DynBvh4,
    moved: &Vec<BroadProxy>,
    moved_stamp: &Vec<u32>,
    cur_stamp: u32,
    existing: &FastPairSet,
    lo: usize,
    hi: usize,
    out: &mut Vec<BroadPair>,
) {
    if bvh.nodes.is_empty() { return; }
    let nm = moved.len();
    let start = if lo < nm { lo } else { nm };
    let end = if hi < nm { hi } else { nm };
    if start >= end { return; }

    let mut i = start;
    while i < end {
        let a = &moved[i];
        let ctx = Bvh4QueryCtx {
            min_x: F4::splat(a.min_x),
            max_x: F4::splat(a.max_x),
            min_y: F4::splat(a.min_y),
            max_y: F4::splat(a.max_y),
            min_z: F4::splat(a.min_z),
            max_z: F4::splat(a.max_z),
            shape_idx: a.shape_idx,
            body_idx: a.body_idx,
            filter: a.filter,
            cur_stamp,
        };
        query_bvh4_rec_filtered(bvh, 0, &ctx, moved_stamp, existing, out);
        i += 1;
    }
}

/// Query `moved[lo..hi]` against `statics`, skipping any pair already present in `existing`.
pub fn query_static_range_filtered(
    statics: &Vec<BroadProxy>,
    moved: &Vec<BroadProxy>,
    existing: &FastPairSet,
    lo: usize,
    hi: usize,
    out: &mut Vec<BroadPair>,
) {
    let s_count = statics.len();
    if s_count == 0 { return; }
    let nm = moved.len();
    let start = if lo < nm { lo } else { nm };
    let end = if hi < nm { hi } else { nm };
    if start >= end { return; }

    if s_count == 1 {
        let s = statics[0];
        let s_min_x = s.min_x; let s_max_x = s.max_x;
        let s_min_y = s.min_y; let s_max_y = s.max_y;
        let s_min_z = s.min_z; let s_max_z = s.max_z;
        let s_shape = s.shape_idx;
        let s_filter = s.filter;
        let mut i = start;
        while i < end {
            let a = &moved[i];
            if a.max_x >= s_min_x && a.min_x <= s_max_x
                && a.max_y >= s_min_y && a.min_y <= s_max_y
                && a.max_z >= s_min_z && a.min_z <= s_max_z
                && a.filter.should_collide(s_filter)
            {
                let (sa, sb) = if s_shape < a.shape_idx {
                    (s_shape, a.shape_idx)
                } else {
                    (a.shape_idx, s_shape)
                };
                let key = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(key) {
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
            i += 1;
        }
        return;
    }

    let mut i = start;
    while i < end {
        let a = &moved[i];
        let a_min_x = a.min_x; let a_max_x = a.max_x;
        let a_min_y = a.min_y; let a_max_y = a.max_y;
        let a_min_z = a.min_z; let a_max_z = a.max_z;
        let a_shape = a.shape_idx;
        let a_filter = a.filter;
        let mut si: usize = 0;
        while si < s_count {
            let s = &statics[si];
            if a_max_x >= s.min_x && a_min_x <= s.max_x
                && a_max_y >= s.min_y && a_min_y <= s.max_y
                && a_max_z >= s.min_z && a_min_z <= s.max_z
                && a_filter.should_collide(s.filter)
            {
                let (sa, sb) = if s.shape_idx < a_shape {
                    (s.shape_idx, a_shape)
                } else {
                    (a_shape, s.shape_idx)
                };
                let key = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(key) {
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
            si += 1;
        }
        i += 1;
    }
}

/// Hybrid Broadphase combining Static SAH BVH + Cache-Linear Auto-Axis 1D Sweep-and-Prune (SAP).
#[derive(Clone, Debug)]
pub struct BroadPhase {
    pub static_bvh: StaticBvh,
    pub dyn_bvh: DynBvh4,
    pub dyn_proxies: Vec<BroadProxy>,
    pub frame_count: u64,
    // Persistent dense Auto-Axis SAP state (public for zero-copy Arc sharing across parallel workers).
    pub sap_items: Vec<SapItem>,
    sap_prefix_max: Vec<f32>,
    shape_to_sap: Vec<i32>,
    sap_axis: u8,
    full_sweep_count: u32,
    last_bulk_mode: bool,
    // Per-shape stamp for O(1) moved-vs-moved deduplication in incremental / DynBvh4 mode.
    pub moved_stamp: Vec<u32>,
    pub cur_moved_stamp: u32,
    // Dynamic BVH4 incremental tracking & scratch buffers (zero steady-state allocs).
    bvh_tmp_nodes: Vec<BvhNode>,
    bvh_tmp_items: Vec<BvhBuildItem>,
    bvh_dirty_moves: usize,
    bvh_frame_since_rebuild: usize,
    bvh_needs_rebuild: bool,
    // World-space proxy metadata and filter unions.
    inc_proxies: Vec<IncProxy>,
    inc_active_count: usize,
    inc_cat_union: u32,
    inc_mask_union: u32,
    inc_any_pos_group: bool,
    inc_ready: bool,
    hits_scratch: Vec<u32>,
}

impl BroadPhase {
    pub fn new() -> BroadPhase {
        BroadPhase {
            static_bvh: StaticBvh::new(),
            dyn_bvh: DynBvh4::new(),
            dyn_proxies: Vec::new(),
            frame_count: 0,
            sap_items: Vec::new(),
            sap_prefix_max: Vec::new(),
            shape_to_sap: Vec::new(),
            sap_axis: 0,
            full_sweep_count: 0,
            last_bulk_mode: false,
            moved_stamp: Vec::new(),
            cur_moved_stamp: 1,
            bvh_tmp_nodes: Vec::new(),
            bvh_tmp_items: Vec::new(),
            bvh_dirty_moves: 0,
            bvh_frame_since_rebuild: 0,
            bvh_needs_rebuild: true,
            inc_proxies: Vec::new(),
            inc_active_count: 0,
            inc_cat_union: 0,
            inc_mask_union: 0,
            inc_any_pos_group: false,
            inc_ready: false,
            hits_scratch: Vec::new(),
        }
    }

    /// Reset incremental broadphase state (e.g. after snapshot restore).
    pub fn reset_incremental(&mut self) {
        self.inc_ready = false;
        self.inc_active_count = 0;
        self.inc_cat_union = 0;
        self.inc_mask_union = 0;
        self.inc_any_pos_group = false;
        self.dyn_bvh.clear();
        self.bvh_dirty_moves = 0;
        self.bvh_frame_since_rebuild = 0;
        self.bvh_needs_rebuild = true;
        self.sap_items.clear();
        self.sap_prefix_max.clear();
        self.sap_axis = 0;
        self.full_sweep_count = 0;
        self.last_bulk_mode = false;
        self.cur_moved_stamp = 1;
        for i in 0..self.shape_to_sap.len() { self.shape_to_sap[i] = -1; }
        for i in 0..self.inc_proxies.len() { self.inc_proxies[i].alive = false; }
        for i in 0..self.moved_stamp.len() { self.moved_stamp[i] = 0; }
    }

    /// Remove a dynamic shape in O(1) time (tombstones DynBvh4 leaf + swap-removes SAP item).
    pub fn invalidate_shape(&mut self, shape_idx: usize) {
        if shape_idx < self.inc_proxies.len() && self.inc_proxies[shape_idx].alive {
            self.inc_proxies[shape_idx].alive = false;
            if self.inc_active_count > 0 { self.inc_active_count -= 1; }
            self.bvh_needs_rebuild = true;
        }
        if shape_idx < self.dyn_bvh.shape_to_leaf.len() {
            let li = self.dyn_bvh.shape_to_leaf[shape_idx];
            if li >= 0 {
                let u = li as usize;
                self.dyn_bvh.shape_to_leaf[shape_idx] = -1;
                if u < self.dyn_bvh.leaves.len() {
                    self.dyn_bvh.leaves[u].min_x = BVH4_EMPTY_MIN;
                    self.dyn_bvh.leaves[u].max_x = BVH4_EMPTY_MAX;
                    self.dyn_bvh.leaves[u].min_y = BVH4_EMPTY_MIN;
                    self.dyn_bvh.leaves[u].max_y = BVH4_EMPTY_MAX;
                    self.dyn_bvh.leaves[u].min_z = BVH4_EMPTY_MIN;
                    self.dyn_bvh.leaves[u].max_z = BVH4_EMPTY_MAX;
                    self.dyn_bvh.leaves[u].filter = Filter { category: 0, mask: 0, group: 0 };
                    if u < self.dyn_bvh.leaf_to_block_lane.len() {
                        let bl = self.dyn_bvh.leaf_to_block_lane[u] as usize;
                        let bi = bl >> 2;
                        if bi < self.dyn_bvh.leaf_blocks.len() {
                            self.dyn_bvh.leaf_blocks[bi].tombstone_lane(bl & 3);
                        }
                    }
                }
                self.bvh_needs_rebuild = true;
            }
        }
        if shape_idx < self.shape_to_sap.len() {
            let idx = self.shape_to_sap[shape_idx];
            if idx >= 0 {
                let u = idx as usize;
                self.shape_to_sap[shape_idx] = -1;
                let last = self.sap_items.len() - 1;
                if u < last {
                    let moved_item = self.sap_items[last];
                    self.sap_items[u] = moved_item;
                    let msi = moved_item.shape_idx as usize;
                    if msi < self.shape_to_sap.len() {
                        self.shape_to_sap[msi] = u as i32;
                    }
                }
                self.sap_items.pop();
                // Mark prefix_max invalid until next sort/rebuild so query_aabb uses linear fallback.
                self.sap_prefix_max.clear();
            }
        }
    }

    /// Zero-copy move of `dyn_bvh` out of `BroadPhase` for `Arc` sharing across parallel workers.
    pub fn take_dyn_bvh(&mut self) -> DynBvh4 {
        let root_aabb = self.dyn_bvh.root_aabb;
        self.dyn_bvh.root_aabb = Aabb::EMPTY;
        DynBvh4 {
            nodes: std::mem::take(&mut self.dyn_bvh.nodes),
            leaves: std::mem::take(&mut self.dyn_bvh.leaves),
            leaf_blocks: std::mem::take(&mut self.dyn_bvh.leaf_blocks),
            leaf_block_first: std::mem::take(&mut self.dyn_bvh.leaf_block_first),
            leaf_to_block_lane: std::mem::take(&mut self.dyn_bvh.leaf_to_block_lane),
            shape_to_leaf: std::mem::take(&mut self.dyn_bvh.shape_to_leaf),
            root_aabb,
        }
    }

    /// Restore `dyn_bvh` after parallel query completes (zero copy, preserves capacity).
    pub fn restore_dyn_bvh(&mut self, bvh: DynBvh4) {
        self.dyn_bvh = bvh;
    }

    /// Zero-copy move of `moved_stamp` out of `BroadPhase` for `Arc` sharing across parallel workers.
    pub fn take_moved_stamp(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.moved_stamp)
    }

    /// Restore `moved_stamp` after parallel query completes (zero copy, preserves capacity).
    pub fn restore_moved_stamp(&mut self, st: Vec<u32>) {
        self.moved_stamp = st;
    }

    /// Current stamp value written to `moved_stamp[m.shape_idx]` by `prepare_dyn_bvh`.
    pub fn cur_moved_stamp(&self) -> u32 {
        self.cur_moved_stamp
    }

    /// Associated wrapper for `query_dyn_bvh_range`.
    pub fn query_dyn_bvh_range(
        bvh: &DynBvh4,
        moved: &Vec<BroadProxy>,
        moved_stamp: &Vec<u32>,
        cur_stamp: u32,
        lo: usize,
        hi: usize,
        out: &mut Vec<BroadPair>,
    ) {
        query_dyn_bvh_range(bvh, moved, moved_stamp, cur_stamp, lo, hi, out);
    }

    /// Associated wrapper for `query_dyn_bvh_range_filtered`.
    pub fn query_dyn_bvh_range_filtered(
        bvh: &DynBvh4,
        moved: &Vec<BroadProxy>,
        moved_stamp: &Vec<u32>,
        cur_stamp: u32,
        existing: &FastPairSet,
        lo: usize,
        hi: usize,
        out: &mut Vec<BroadPair>,
    ) {
        query_dyn_bvh_range_filtered(bvh, moved, moved_stamp, cur_stamp, existing, lo, hi, out);
    }

    /// Associated wrapper for `query_static_range_filtered`.
    pub fn query_static_range_filtered(
        statics: &Vec<BroadProxy>,
        moved: &Vec<BroadProxy>,
        existing: &FastPairSet,
        lo: usize,
        hi: usize,
        out: &mut Vec<BroadPair>,
    ) {
        query_static_range_filtered(statics, moved, existing, lo, hi, out);
    }

    /// Borrow static proxy list.
    pub fn static_proxies(&self) -> &Vec<BroadProxy> {
        &self.static_bvh.proxies
    }

    /// Zero-copy move of static proxies out of `BroadPhase` for `Arc` sharing across parallel workers.
    pub fn take_static_proxies(&mut self) -> Vec<BroadProxy> {
        std::mem::take(&mut self.static_bvh.proxies)
    }

    /// Restore static proxies after parallel query completes (zero copy, preserves capacity).
    pub fn restore_static_proxies(&mut self, s: Vec<BroadProxy>) {
        self.static_bvh.proxies = s;
    }

    /// Upsert `moved` proxies into `inc_proxies`, stamp `moved_stamp`, and rebuild or refit `dyn_bvh`.
    /// Returns `true` when parallel chunked `query_dyn_bvh_range` is recommended
    /// (`need_dyn_dyn && moved.len() >= 128 && self.dyn_bvh.leaves.len() >= 256`).
    pub fn prepare_dyn_bvh(&mut self, moved: &Vec<BroadProxy>, total_shapes: usize) -> bool {
        let nm = moved.len();
        if nm == 0 {
            return false;
        }

        if self.inc_proxies.len() < total_shapes {
            self.inc_proxies.resize(total_shapes, IncProxy::EMPTY);
        }
        if self.moved_stamp.len() < total_shapes {
            self.moved_stamp.resize(total_shapes, 0);
        }
        if self.dyn_bvh.shape_to_leaf.len() < total_shapes {
            self.dyn_bvh.shape_to_leaf.resize(total_shapes, -1);
        }

        self.inc_ready = true;
        if !self.sap_items.is_empty() {
            self.sap_items.clear();
            self.sap_prefix_max.clear();
            for i in 0..self.shape_to_sap.len() { self.shape_to_sap[i] = -1; }
        }

        if self.cur_moved_stamp >= 0xFFFF_FFFC {
            self.cur_moved_stamp = 1;
            for k in 0..self.moved_stamp.len() { self.moved_stamp[k] = 0; }
        }
        self.cur_moved_stamp += 1;
        let stamp = self.cur_moved_stamp;

        let mut any_new = false;
        let mut i: usize = 0;
        while i < nm {
            let p = moved[i];
            let si = p.shape_idx as usize;
            if si >= self.inc_proxies.len() {
                let req = si + 1;
                self.inc_proxies.resize(req, IncProxy::EMPTY);
                self.moved_stamp.resize(req, 0);
                self.dyn_bvh.shape_to_leaf.resize(req, -1);
            }
            if !self.inc_proxies[si].alive {
                self.inc_active_count += 1;
                any_new = true;
            } else if self.dyn_bvh.shape_to_leaf[si] < 0 {
                any_new = true;
            }
            self.inc_cat_union = self.inc_cat_union | p.filter.category;
            self.inc_mask_union = self.inc_mask_union | p.filter.mask;
            if p.filter.group > 0 {
                self.inc_any_pos_group = true;
            }
            self.inc_proxies[si] = IncProxy {
                shape_idx: p.shape_idx,
                body_idx: p.body_idx,
                min_x: p.min_x, max_x: p.max_x,
                min_y: p.min_y, max_y: p.max_y,
                min_z: p.min_z, max_z: p.max_z,
                filter: p.filter,
                alive: true,
            };
            self.moved_stamp[si] = stamp;
            i += 1;
        }

        let live_count = self.inc_active_count;
        let need_rebuild = self.dyn_bvh.nodes.is_empty()
            || self.bvh_needs_rebuild
            || any_new
            || (self.bvh_frame_since_rebuild >= 16)
            || (self.bvh_dirty_moves >= live_count * 2 && self.bvh_frame_since_rebuild >= 4);

        if need_rebuild {
            self.dyn_bvh.rebuild_from_inc_items(&self.inc_proxies, &mut self.bvh_tmp_nodes, &mut self.bvh_tmp_items);
            self.bvh_dirty_moves = 0;
            self.bvh_frame_since_rebuild = 0;
            self.bvh_needs_rebuild = false;
        } else {
            let mut j: usize = 0;
            while j < nm {
                let p = moved[j];
                let li = self.dyn_bvh.shape_to_leaf[p.shape_idx as usize];
                if li >= 0 {
                    let u = li as usize;
                    self.dyn_bvh.leaves[u] = DynLeaf {
                        shape_idx: p.shape_idx,
                        body_idx: p.body_idx,
                        min_x: p.min_x, max_x: p.max_x,
                        min_y: p.min_y, max_y: p.max_y,
                        min_z: p.min_z, max_z: p.max_z,
                        filter: p.filter,
                    };
                    let bl = self.dyn_bvh.leaf_to_block_lane[u] as usize;
                    self.dyn_bvh.leaf_blocks[bl >> 2].set_lane_proxy(bl & 3, p);
                }
                j += 1;
            }
            self.dyn_bvh.refit_nodes_bottom_up();
            self.bvh_dirty_moves += nm;
            self.bvh_frame_since_rebuild += 1;
        }

        let need_dyn_dyn = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);
        need_dyn_dyn && nm >= 128 && self.dyn_bvh.leaves.len() >= 256
    }

    /// Run single-threaded DynBvh4 query for `0..moved.len()` + static pairs after `prepare_dyn_bvh`.
    pub fn query_dyn_bvh_serial(&mut self, moved: &Vec<BroadProxy>, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        let nm = moved.len();
        if nm == 0 { return; }

        let need_dyn_dyn = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);
        if need_dyn_dyn && self.dyn_bvh.leaves.len() > 1 && !self.dyn_bvh.nodes.is_empty() {
            query_dyn_bvh_range(
                &self.dyn_bvh,
                moved,
                &self.moved_stamp,
                self.cur_moved_stamp,
                0,
                nm,
                out_pairs,
            );
        }

        self.append_static_pairs(moved, out_pairs);
    }

    pub fn query_dyn_bvh_serial_filtered(&self, moved: &Vec<BroadProxy>, existing: &FastPairSet, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        let nm = moved.len();
        if nm == 0 { return; }
        let need_dyn_dyn = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);
        if need_dyn_dyn && self.dyn_bvh.leaves.len() > 1 && !self.dyn_bvh.nodes.is_empty() {
            query_dyn_bvh_range_filtered(
                &self.dyn_bvh,
                moved,
                &self.moved_stamp,
                self.cur_moved_stamp,
                existing,
                0,
                nm,
                out_pairs,
            );
        }
        if !self.static_bvh.proxies.is_empty() {
            query_static_range_filtered(&self.static_bvh.proxies, moved, existing, 0, nm, out_pairs);
        }
    }

    /// Number of live dynamic proxies in the dense SAP array.
    pub fn sap_len(&self) -> usize {
        self.sap_items.len()
    }

    /// Zero-copy move of `sap_items` out of `BroadPhase` for `Arc` sharing across parallel workers.
    pub fn take_sap_items(&mut self) -> Vec<SapItem> {
        std::mem::take(&mut self.sap_items)
    }

    /// Restore `sap_items` after parallel sweep completes (zero copy, preserves capacity).
    pub fn restore_sap_items(&mut self, items: Vec<SapItem>) {
        self.sap_items = items;
    }

    /// Sweep `i in lo..hi` against `j = i + 1..` while `items[j].min_a <= items[i].max_a`.
    /// Appends canonical `(min(sa, sb), max(sa, sb))` pairs with zero duplicates and deterministic order.
    pub fn sweep_sap_range(items: &Vec<SapItem>, lo: usize, hi: usize, out: &mut Vec<BroadPair>) {
        let n = items.len();
        let start = if lo < n { lo } else { n };
        let end = if hi < n { hi } else { n };
        if start >= end { return; }

        let mut i = start;
        while i < end {
            let a = items[i];
            let max_a = a.max_a;
            let min_b = a.min_b;
            let max_b = a.max_b;
            let min_c = a.min_c;
            let max_c = a.max_c;
            let a_body = a.body_idx;
            let a_shape = a.shape_idx;
            let a_filter = a.filter;
            let mut j = i + 1;
            while j < n {
                let b = items[j];
                if b.min_a > max_a {
                    break;
                }
                if max_b >= b.min_b
                    && min_b <= b.max_b
                    && max_c >= b.min_c
                    && min_c <= b.max_c
                    && b.body_idx != a_body
                    && a_filter.should_collide(b.filter)
                {
                    let (sa, sb) = if a_shape < b.shape_idx {
                        (a_shape, b.shape_idx)
                    } else {
                        (b.shape_idx, a_shape)
                    };
                    out.push(BroadPair { shape_a: sa, shape_b: sb });
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// Append dynamic-vs-static candidate pairs for `moved` shapes and advance `frame_count`.
    pub fn append_static_pairs(&mut self, moved: &Vec<BroadProxy>, out_pairs: &mut Vec<BroadPair>) {
        let nm = moved.len();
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
                        let (sa, sb) = if s.shape_idx < a.shape_idx {
                            (s.shape_idx, a.shape_idx)
                        } else {
                            (a.shape_idx, s.shape_idx)
                        };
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
                    let (sa, sb) = if sid < a.shape_idx {
                        (sid, a.shape_idx)
                    } else {
                        (a.shape_idx, sid)
                    };
                    out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }
        self.frame_count += 1;
    }

    fn sort_sap_items(&mut self, force_full_sort: bool) {
        let n = self.sap_items.len();
        if n <= 1 { return; }

        if !force_full_sort {
            let mut swaps: usize = 0;
            let limit = 4 * n + 64;
            let mut fallback = false;
            let mut i: usize = 1;
            while i < n {
                let key = self.sap_items[i];
                let prev = self.sap_items[i - 1];
                if key.min_a > prev.min_a || (key.min_a == prev.min_a && key.shape_idx >= prev.shape_idx) {
                    i += 1;
                    continue;
                }
                let mut j = i;
                while j > 0 {
                    let pj = self.sap_items[j - 1];
                    if key.min_a < pj.min_a || (key.min_a == pj.min_a && key.shape_idx < pj.shape_idx) {
                        self.sap_items[j] = pj;
                        self.shape_to_sap[pj.shape_idx as usize] = j as i32;
                        j -= 1;
                        swaps += 1;
                        if swaps > limit {
                            self.sap_items[j] = key;
                            fallback = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if fallback {
                    break;
                }
                self.sap_items[j] = key;
                self.shape_to_sap[key.shape_idx as usize] = j as i32;
                i += 1;
            }
            if !fallback {
                return;
            }
        }

        // O(N log N) fallback for first frame, axis switches, or heavily scrambled updates.
        self.sap_items.sort_by(|a, b| {
            let c = a.min_a.total_cmp(&b.min_a);
            if c != std::cmp::Ordering::Equal {
                c
            } else {
                a.shape_idx.cmp(&b.shape_idx)
            }
        });
        for idx in 0..n {
            self.shape_to_sap[self.sap_items[idx].shape_idx as usize] = idx as i32;
        }
    }

    fn rebuild_prefix_max(&mut self) {
        let n = self.sap_items.len();
        if self.sap_prefix_max.len() != n {
            self.sap_prefix_max.resize(n, 0.0);
        }
        if n == 0 { return; }
        let mut rmax = self.sap_items[0].max_a;
        self.sap_prefix_max[0] = rmax;
        let mut i: usize = 1;
        while i < n {
            let m = self.sap_items[i].max_a;
            if m > rmax { rmax = m; }
            self.sap_prefix_max[i] = rmax;
            i += 1;
        }
    }

    /// Re-evaluate axis variance directly on `sap_items`; switch axis only when another axis
    /// exceeds the current axis variance by >25% (hysteresis prevents flip-flopping).
    fn maybe_reselect_axis(&mut self) -> bool {
        let n = self.sap_items.len();
        if n <= 1 { return false; }
        let mut sa: f32 = 0.0;
        let mut sb: f32 = 0.0;
        let mut sc: f32 = 0.0;
        for i in 0..n {
            let it = self.sap_items[i];
            sa += 0.5 * (it.min_a + it.max_a);
            sb += 0.5 * (it.min_b + it.max_b);
            sc += 0.5 * (it.min_c + it.max_c);
        }
        let inv_n = 1.0 / (n as f32);
        let ma = sa * inv_n;
        let mb = sb * inv_n;
        let mc = sc * inv_n;
        let mut va: f32 = 0.0;
        let mut vb: f32 = 0.0;
        let mut vc: f32 = 0.0;
        for i in 0..n {
            let it = self.sap_items[i];
            let da = 0.5 * (it.min_a + it.max_a) - ma;
            let db = 0.5 * (it.min_b + it.max_b) - mb;
            let dc = 0.5 * (it.min_c + it.max_c) - mc;
            va += da * da;
            vb += db * db;
            vc += dc * dc;
        }
        let thresh = va * 1.25;
        let old_axis = self.sap_axis;
        let new_axis = if vb > thresh && vb >= vc {
            // b corresponds to Y (if old==0) or X (if old==1 or old==2)
            if old_axis == 0 { 1 } else { 0 }
        } else if vc > thresh {
            // c corresponds to Z (if old==0 or old==1) or Y (if old==2)
            if old_axis == 2 { 1 } else { 2 }
        } else {
            old_axis
        };
        if new_axis == old_axis {
            return false;
        }
        for i in 0..n {
            self.sap_items[i] = reproject_item(old_axis, new_axis, self.sap_items[i]);
        }
        self.sap_axis = new_axis;
        true
    }

    /// Update `sap_items` with `moved`, keep sorted by `min_a`, and refresh `sap_prefix_max`.
    /// Returns `true` when a parallel bulk SAP sweep is recommended (`bulk_mode && need_dyn_dyn && sap_len >= 512`).
    pub fn prepare_incremental_sap(&mut self, moved: &Vec<BroadProxy>, total_shapes: usize) -> bool {
        let nm = moved.len();
        if nm == 0 {
            self.last_bulk_mode = false;
            return false;
        }
        if !self.dyn_bvh.nodes.is_empty() {
            self.dyn_bvh.clear();
            self.bvh_needs_rebuild = true;
        }

        if self.inc_proxies.len() < total_shapes {
            self.inc_proxies.resize(total_shapes, IncProxy::EMPTY);
        }
        if self.shape_to_sap.len() < total_shapes {
            self.shape_to_sap.resize(total_shapes, -1);
        }
        if self.moved_stamp.len() < total_shapes {
            self.moved_stamp.resize(total_shapes, 0);
        }

        let mut first_frame = false;
        let mut force_full_sort = false;
        if !self.inc_ready {
            self.sap_axis = choose_axis_from_proxies(moved);
            self.sap_items.clear();
            for i in 0..self.shape_to_sap.len() { self.shape_to_sap[i] = -1; }
            self.inc_ready = true;
            first_frame = true;
            force_full_sort = true;
        }

        let axis = self.sap_axis;
        for i in 0..nm {
            let p = moved[i];
            let si = p.shape_idx as usize;
            if si >= self.inc_proxies.len() {
                let req = si + 1;
                self.inc_proxies.resize(req, IncProxy::EMPTY);
                self.shape_to_sap.resize(req, -1);
                self.moved_stamp.resize(req, 0);
            }
            if !self.inc_proxies[si].alive {
                self.inc_active_count += 1;
            }
            self.inc_cat_union = self.inc_cat_union | p.filter.category;
            self.inc_mask_union = self.inc_mask_union | p.filter.mask;
            if p.filter.group > 0 {
                self.inc_any_pos_group = true;
            }
            self.inc_proxies[si] = IncProxy {
                shape_idx: p.shape_idx,
                body_idx: p.body_idx,
                min_x: p.min_x, max_x: p.max_x,
                min_y: p.min_y, max_y: p.max_y,
                min_z: p.min_z, max_z: p.max_z,
                filter: p.filter,
                alive: true,
            };
            let item = project_proxy(axis, p);
            let cur_idx = self.shape_to_sap[si];
            if cur_idx >= 0 {
                self.sap_items[cur_idx as usize] = item;
            } else {
                let new_idx = self.sap_items.len();
                self.sap_items.push(item);
                self.shape_to_sap[si] = new_idx as i32;
            }
        }

        let n = self.sap_items.len();
        let mut is_bulk = first_frame || (nm * 6 >= n);

        if !first_frame && is_bulk && n > 1 {
            self.full_sweep_count += 1;
            if self.full_sweep_count >= 32 {
                self.full_sweep_count = 0;
                if self.maybe_reselect_axis() {
                    force_full_sort = true;
                    is_bulk = true;
                }
            }
        }

        self.sort_sap_items(force_full_sort);
        self.rebuild_prefix_max();
        self.last_bulk_mode = is_bulk;

        let need_dyn_dyn = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);
        is_bulk && need_dyn_dyn && n >= 512
    }

    /// Run single-threaded dyn-dyn sweep (bulk or incremental) + static pairs after `prepare_incremental_sap`.
    pub fn sweep_incremental_prepared(&mut self, moved: &Vec<BroadProxy>, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        let nm = moved.len();
        if nm == 0 { return; }

        let n = self.sap_items.len();
        let need_dyn_dyn = self.inc_any_pos_group || ((self.inc_cat_union & self.inc_mask_union) != 0);

        if need_dyn_dyn && n > 1 {
            if self.last_bulk_mode {
                Self::sweep_sap_range(&self.sap_items, 0, n, out_pairs);
            } else {
                // Incremental mode: binary search `sap_prefix_max` per moved shape with O(1) stamp dedup.
                if self.cur_moved_stamp >= 0xFFFF_FFFC {
                    self.cur_moved_stamp = 1;
                    for k in 0..self.moved_stamp.len() { self.moved_stamp[k] = 0; }
                }
                let stamp = self.cur_moved_stamp;
                self.cur_moved_stamp += 2;

                for i in 0..nm {
                    let si = moved[i].shape_idx as usize;
                    self.moved_stamp[si] = stamp;
                }

                for i in 0..nm {
                    let si = moved[i].shape_idx as usize;
                    if self.moved_stamp[si] != stamp { continue; }
                    self.moved_stamp[si] = stamp + 1;

                    let sap_idx = self.shape_to_sap[si];
                    if sap_idx < 0 { continue; }
                    let a = self.sap_items[sap_idx as usize];
                    let a_min_a = a.min_a;
                    let a_max_a = a.max_a;
                    let a_min_b = a.min_b;
                    let a_max_b = a.max_b;
                    let a_min_c = a.min_c;
                    let a_max_c = a.max_c;
                    let a_body = a.body_idx;
                    let a_shape = a.shape_idx;
                    let a_filter = a.filter;

                    // Binary search for first j where sap_prefix_max[j] >= a_min_a.
                    let mut lo: usize = 0;
                    let mut hi: usize = n;
                    while lo < hi {
                        let mid = lo + ((hi - lo) >> 1);
                        if self.sap_prefix_max[mid] < a_min_a {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }

                    let mut j = lo;
                    while j < n {
                        let b = self.sap_items[j];
                        if b.min_a > a_max_a {
                            break;
                        }
                        if b.max_a >= a_min_a
                            && a_max_b >= b.min_b
                            && a_min_b <= b.max_b
                            && a_max_c >= b.min_c
                            && a_min_c <= b.max_c
                            && b.body_idx != a_body
                            && a_filter.should_collide(b.filter)
                        {
                            let o_si = b.shape_idx as usize;
                            let b_moved = self.moved_stamp[o_si] >= stamp;
                            if !b_moved || a_shape < b.shape_idx {
                                let (sa, sb) = if a_shape < b.shape_idx {
                                    (a_shape, b.shape_idx)
                                } else {
                                    (b.shape_idx, a_shape)
                                };
                                out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                            }
                        }
                        j += 1;
                    }
                }
            }
        }

        self.append_static_pairs(moved, out_pairs);
    }

    /// Update moved dynamic shapes and emit candidate overlapping pairs using flat 4-wide DynBvh4.
    pub fn update_incremental(&mut self, moved: &Vec<BroadProxy>, total_shapes: usize, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        if moved.is_empty() { return; }
        let _ = self.prepare_dyn_bvh(moved, total_shapes);
        self.query_dyn_bvh_serial(moved, out_pairs);
    }

    /// Generate all candidate overlapping shape pairs with Auto-Axis 1D SAP and deterministic output order.
    pub fn find_pairs(&mut self, dyn_list: Vec<BroadProxy>, out_pairs: &mut Vec<BroadPair>) {
        out_pairs.clear();
        if self.inc_ready {
            self.reset_incremental();
        }
        let n = dyn_list.len();
        if n == 0 {
            self.dyn_proxies.clear();
            self.sap_items.clear();
            self.sap_prefix_max.clear();
            return;
        }

        let mut cat_union: u32 = 0;
        let mut mask_union: u32 = 0;
        let mut any_pos_group = false;
        for i in 0..n {
            let f = dyn_list[i].filter;
            cat_union = cat_union | f.category;
            mask_union = mask_union | f.mask;
            if f.group > 0 { any_pos_group = true; }
        }
        let need_dyn_dyn = any_pos_group || ((cat_union & mask_union) != 0);

        let axis = choose_axis_from_proxies(&dyn_list);
        self.sap_axis = axis;
        self.sap_items.clear();
        if self.sap_items.capacity() < n {
            self.sap_items.reserve(n - self.sap_items.len());
        }
        for i in 0..n {
            self.sap_items.push(project_proxy(axis, dyn_list[i]));
        }

        if need_dyn_dyn {
            if n <= 32 {
                for i in 0..n {
                    let a = self.sap_items[i];
                    for j in (i + 1)..n {
                        let b = self.sap_items[j];
                        if (a.is_awake || b.is_awake)
                            && a.max_a >= b.min_a && a.min_a <= b.max_a
                            && a.max_b >= b.min_b && a.min_b <= b.max_b
                            && a.max_c >= b.min_c && a.min_c <= b.max_c
                            && a.body_idx != b.body_idx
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
                }
                self.sap_prefix_max.clear();
            } else {
                self.sap_items.sort_by(|a, b| {
                    let c = a.min_a.total_cmp(&b.min_a);
                    if c != std::cmp::Ordering::Equal {
                        c
                    } else {
                        a.shape_idx.cmp(&b.shape_idx)
                    }
                });
                self.rebuild_prefix_max();

                let mut i: usize = 0;
                while i < n {
                    let a = self.sap_items[i];
                    let max_a = a.max_a;
                    let min_b = a.min_b;
                    let max_b = a.max_b;
                    let min_c = a.min_c;
                    let max_c = a.max_c;
                    let a_awake = a.is_awake;
                    let a_body = a.body_idx;
                    let a_shape = a.shape_idx;
                    let a_filter = a.filter;
                    let mut j = i + 1;
                    while j < n {
                        let b = self.sap_items[j];
                        if b.min_a > max_a {
                            break;
                        }
                        if (a_awake || b.is_awake)
                            && max_b >= b.min_b
                            && min_b <= b.max_b
                            && max_c >= b.min_c
                            && min_c <= b.max_c
                            && b.body_idx != a_body
                            && a_filter.should_collide(b.filter)
                        {
                            let (sa, sb) = if a_shape < b.shape_idx {
                                (a_shape, b.shape_idx)
                            } else {
                                (b.shape_idx, a_shape)
                            };
                            out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                        }
                        j += 1;
                    }
                    i += 1;
                }
            }
        } else {
            self.sap_prefix_max.clear();
        }
        self.frame_count += 1;

        // Awake-Dynamic vs Static pairs.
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
                        let (sa, sb) = if s.shape_idx < a.shape_idx {
                            (s.shape_idx, a.shape_idx)
                        } else {
                            (a.shape_idx, s.shape_idx)
                        };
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
                    let (sa, sb) = if sid < a.shape_idx {
                        (sid, a.shape_idx)
                    } else {
                        (a.shape_idx, sid)
                    };
                    out_pairs.push(BroadPair { shape_a: sa, shape_b: sb });
                }
            }
        }

        self.dyn_proxies = dyn_list;
    }

    pub fn query_aabb(&self, aabb: Aabb, filter: Filter, out_shapes: &mut Vec<u32>) {
        self.static_bvh.query_aabb(aabb, filter, out_shapes);
        if !self.dyn_bvh.nodes.is_empty() {
            self.dyn_bvh.query_aabb(aabb, filter, out_shapes);
            return;
        }
        let n = self.sap_items.len();
        if n > 0 {
            let qmin = project_vec3(self.sap_axis, aabb.min);
            let qmax = project_vec3(self.sap_axis, aabb.max);
            if self.sap_prefix_max.len() == n {
                let mut lo: usize = 0;
                let mut hi: usize = n;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if self.sap_prefix_max[mid] < qmin.x {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let mut j = lo;
                while j < n {
                    let p = self.sap_items[j];
                    if p.min_a > qmax.x { break; }
                    if p.max_a >= qmin.x
                        && qmax.y >= p.min_b && qmin.y <= p.max_b
                        && qmax.z >= p.min_c && qmin.z <= p.max_c
                        && filter.should_collide(p.filter)
                    {
                        out_shapes.push(p.shape_idx);
                    }
                    j += 1;
                }
            } else {
                for i in 0..n {
                    let p = self.sap_items[i];
                    if !filter.should_collide(p.filter) { continue; }
                    if qmax.x >= p.min_a && qmin.x <= p.max_a
                        && qmax.y >= p.min_b && qmin.y <= p.max_b
                        && qmax.z >= p.min_c && qmin.z <= p.max_c
                    {
                        out_shapes.push(p.shape_idx);
                    }
                }
            }
            return;
        }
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
        if !self.dyn_bvh.nodes.is_empty() {
            self.dyn_bvh.query_ray(ray, max_t, filter, out_shapes);
            return;
        }
        let inv_dir = ray.inv_dir();
        let n = self.sap_items.len();
        if n > 0 {
            let orig_abc = project_vec3(self.sap_axis, ray.origin);
            let dir_abc = project_vec3(self.sap_axis, ray.dir);
            let inv_abc = project_vec3(self.sap_axis, inv_dir);
            if self.sap_prefix_max.len() == n && max_t.is_finite() && max_t >= 0.0 && max_t < 1.0e15 {
                let a0 = orig_abc.x;
                let a1 = a0 + dir_abc.x * max_t;
                let pad = 1.0e-3 + 1.0e-5 * (a0.abs() + a1.abs());
                let rmin_a = (if a0 < a1 { a0 } else { a1 }) - pad;
                let rmax_a = (if a0 > a1 { a0 } else { a1 }) + pad;
                let mut lo: usize = 0;
                let mut hi: usize = n;
                while lo < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if self.sap_prefix_max[mid] < rmin_a {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let mut j = lo;
                while j < n {
                    let p = self.sap_items[j];
                    if p.min_a > rmax_a { break; }
                    if p.max_a >= rmin_a && filter.should_collide(p.filter) {
                        let bb = Aabb::new(
                            Vec3::new(p.min_a, p.min_b, p.min_c),
                            Vec3::new(p.max_a, p.max_b, p.max_c),
                        );
                        if bb.ray_intersect(orig_abc, inv_abc, max_t).is_some() {
                            out_shapes.push(p.shape_idx);
                        }
                    }
                    j += 1;
                }
            } else {
                for i in 0..n {
                    let p = self.sap_items[i];
                    if !filter.should_collide(p.filter) { continue; }
                    let bb = Aabb::new(
                        Vec3::new(p.min_a, p.min_b, p.min_c),
                        Vec3::new(p.max_a, p.max_b, p.max_c),
                    );
                    if bb.ray_intersect(orig_abc, inv_abc, max_t).is_some() {
                        out_shapes.push(p.shape_idx);
                    }
                }
            }
            return;
        }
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

#[test]
fn test_dyn_bvh4_incremental_and_parallel() {
    let mut bp = BroadPhase::new();
    let mut rng = Rng::new(2026);
    let n: usize = 256;
    let mut all: Vec<BroadProxy> = Vec::with_capacity(n);
    for i in 0..n {
        let cx = rng.range_f32(-6.0, 6.0);
        let cy = rng.range_f32(0.0, 3.0);
        let cz = rng.range_f32(-6.0, 6.0);
        all.push(BroadProxy {
            shape_idx: i as u32,
            body_idx: i as u32,
            min_x: cx - 0.5, max_x: cx + 0.5,
            min_y: cy - 0.5, max_y: cy + 0.5,
            min_z: cz - 0.5, max_z: cz + 0.5,
            filter: Filter::ALL,
            is_awake: true,
            is_sensor: false,
        });
    }

    let par = bp.prepare_dyn_bvh(&all, n);
    assert!(par);
    let mut pairs_serial = Vec::new();
    bp.query_dyn_bvh_serial(&all, &mut pairs_serial);

    // Parallel chunked bit-for-bit equality
    let bvh = bp.take_dyn_bvh();
    let st = bp.take_moved_stamp();
    let stamp = bp.cur_moved_stamp();
    let mut pairs_chunked = Vec::new();
    query_dyn_bvh_range(&bvh, &all, &st, stamp, 0, 128, &mut pairs_chunked);
    query_dyn_bvh_range(&bvh, &all, &st, stamp, 128, 256, &mut pairs_chunked);
    bp.restore_dyn_bvh(bvh);
    bp.restore_moved_stamp(st);
    assert_eq!(pairs_chunked, pairs_serial);

    // Verify pre-order invariant child_idx > parent_idx
    for i in 0..bp.dyn_bvh.nodes.len() {
        let nd = bp.dyn_bvh.nodes[i];
        if nd.n0 == 0 && nd.c0 >= 0 { assert!((nd.c0 as usize) > i); }
        if nd.n1 == 0 && nd.c1 >= 0 { assert!((nd.c1 as usize) > i); }
        if nd.n2 == 0 && nd.c2 >= 0 { assert!((nd.c2 as usize) > i); }
        if nd.n3 == 0 && nd.c3 >= 0 { assert!((nd.c3 as usize) > i); }
    }

    // Brute-force oracle check on full set
    let mut got: Vec<u64> = Vec::with_capacity(pairs_serial.len());
    for i in 0..pairs_serial.len() {
        let p = pairs_serial[i];
        assert!(p.shape_a < p.shape_b);
        got.push(((p.shape_a as u64) << 32) | (p.shape_b as u64));
    }
    got.sort();
    for i in 1..got.len() { assert!(got[i] != got[i - 1]); }

    let mut exp: Vec<u64> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let a = all[i];
            let b = all[j];
            if a.max_x >= b.min_x && a.min_x <= b.max_x
                && a.max_y >= b.min_y && a.min_y <= b.max_y
                && a.max_z >= b.min_z && a.min_z <= b.max_z
            {
                exp.push(((a.shape_idx as u64) << 32) | (b.shape_idx as u64));
            }
        }
    }
    exp.sort();
    assert_eq!(got, exp);

    // Small incremental move exercises in-place refit
    let mut moved = Vec::new();
    for k in 0..20 {
        let idx = k * 7;
        all[idx].min_x += 0.2; all[idx].max_x += 0.2;
        moved.push(all[idx]);
    }
    bp.update_incremental(&moved, n, &mut pairs_serial);
    let mut got_inc: Vec<u64> = Vec::new();
    for i in 0..pairs_serial.len() {
        let p = pairs_serial[i];
        got_inc.push(((p.shape_a as u64) << 32) | (p.shape_b as u64));
    }
    got_inc.sort();
    let mut is_moved: Vec<bool> = Vec::new();
    is_moved.resize(n, false);
    for i in 0..moved.len() { is_moved[moved[i].shape_idx as usize] = true; }
    let mut exp_inc: Vec<u64> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if !is_moved[i] && !is_moved[j] { continue; }
            let a = all[i]; let b = all[j];
            if a.max_x >= b.min_x && a.min_x <= b.max_x
                && a.max_y >= b.min_y && a.min_y <= b.max_y
                && a.max_z >= b.min_z && a.min_z <= b.max_z
            {
                exp_inc.push(((a.shape_idx as u64) << 32) | (b.shape_idx as u64));
            }
        }
    }
    exp_inc.sort();
    assert_eq!(got_inc, exp_inc);
}

#[test]
fn test_fast_pair_set_ops_and_churn() {
    let mut set = FastPairSet::new(0);
    assert_eq!(set.len(), 0);
    assert!(set.is_empty());
    assert!(!set.contains(0));
    assert!(!set.contains(u64::MAX));
    assert!(!set.contains(u64::MAX - 1));
    assert!(!set.insert(u64::MAX));
    assert!(!set.insert(u64::MAX - 1));

    // Insert 2000 packed (shape_a << 32) | shape_b keys, triggering multiple rehashes
    let mut keys: Vec<u64> = Vec::with_capacity(2000);
    for a in 0u32..50 {
        for b in (a + 1)..(a + 41) {
            let k = ((a as u64) << 32) | (b as u64);
            keys.push(k);
            assert!(set.insert(k));
            assert!(!set.insert(k));
        }
    }
    assert_eq!(set.len(), keys.len());
    for i in 0..keys.len() {
        assert!(set.contains(keys[i]));
    }
    // Check absent keys
    for a in 100u32..140 {
        let k = ((a as u64) << 32) | ((a + 1) as u64);
        assert!(!set.contains(k));
        assert!(!set.remove(k));
    }
    // Remove half, verify remaining + tombstone reuse under heavy churn
    let mut removed = 0usize;
    for i in 0..keys.len() {
        if i % 2 == 0 {
            assert!(set.remove(keys[i]));
            assert!(!set.remove(keys[i]));
            assert!(!set.contains(keys[i]));
            removed += 1;
        }
    }
    assert_eq!(set.len(), keys.len() - removed);
    for i in 0..keys.len() {
        assert_eq!(set.contains(keys[i]), i % 2 != 0);
    }
    // Heavy tombstone churn (insert & delete 4000 keys to test in-place tombstone purge)
    for round in 0u32..4 {
        for t in 0u32..1000 {
            let k = ((500u64 + (round as u64)) << 32) | (t as u64);
            assert!(set.insert(k));
        }
        for t in 0u32..1000 {
            let k = ((500u64 + (round as u64)) << 32) | (t as u64);
            assert!(set.remove(k));
        }
    }
    assert_eq!(set.len(), keys.len() - removed);
    for i in 0..keys.len() {
        assert_eq!(set.contains(keys[i]), i % 2 != 0);
    }
    // Clear and reuse
    set.clear();
    assert_eq!(set.len(), 0);
    assert!(set.is_empty());
    assert!(!set.contains(keys[1]));
    assert!(set.insert(keys[1]));
    assert!(set.contains(keys[1]));
    assert_eq!(set.len(), 1);
}

#[test]
fn test_query_dyn_bvh_and_static_range_filtered() {
    let mut bp = BroadPhase::new();
    let mut rng = Rng::new(9001);
    let n: usize = 300;
    let mut all: Vec<BroadProxy> = Vec::with_capacity(n);
    for i in 0..n {
        let cx = rng.range_f32(-5.0, 5.0);
        let cy = rng.range_f32(-0.5, 2.5);
        let cz = rng.range_f32(-5.0, 5.0);
        all.push(BroadProxy {
            shape_idx: (i + 10) as u32,
            body_idx: (i + 10) as u32,
            min_x: cx - 0.6, max_x: cx + 0.6,
            min_y: cy - 0.6, max_y: cy + 0.6,
            min_z: cz - 0.6, max_z: cz + 0.6,
            filter: Filter::ALL,
            is_awake: true,
            is_sensor: false,
        });
    }

    // Add 3 static proxies (floor + 2 walls)
    let statics = vec![
        BroadProxy {
            shape_idx: 0, body_idx: 0,
            min_x: -10.0, max_x: 10.0, min_y: -2.0, max_y: 0.0, min_z: -10.0, max_z: 10.0,
            filter: Filter::ALL, is_awake: false, is_sensor: false,
        },
        BroadProxy {
            shape_idx: 1, body_idx: 1,
            min_x: -10.0, max_x: -3.0, min_y: -2.0, max_y: 5.0, min_z: -10.0, max_z: 10.0,
            filter: Filter::ALL, is_awake: false, is_sensor: false,
        },
        BroadProxy {
            shape_idx: 2, body_idx: 2,
            min_x: 3.0, max_x: 10.0, min_y: -2.0, max_y: 5.0, min_z: -10.0, max_z: 10.0,
            filter: Filter::ALL, is_awake: false, is_sensor: false,
        },
    ];
    bp.static_bvh.rebuild(statics);
    assert_eq!(bp.static_proxies().len(), 3);

    let _ = bp.prepare_dyn_bvh(&all, n + 10);

    // Compute full brute-force dyn-dyn and dyn-static pairs
    let mut all_dyn_keys: Vec<u64> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let a = all[i]; let b = all[j];
            if a.max_x >= b.min_x && a.min_x <= b.max_x
                && a.max_y >= b.min_y && a.min_y <= b.max_y
                && a.max_z >= b.min_z && a.min_z <= b.max_z
            {
                let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                all_dyn_keys.push(((sa as u64) << 32) | (sb as u64));
            }
        }
    }
    all_dyn_keys.sort();

    let mut all_stat_keys: Vec<u64> = Vec::new();
    for i in 0..n {
        let a = all[i];
        for s_i in 0..bp.static_proxies().len() {
            let s = bp.static_proxies()[s_i];
            if a.max_x >= s.min_x && a.min_x <= s.max_x
                && a.max_y >= s.min_y && a.min_y <= s.max_y
                && a.max_z >= s.min_z && a.min_z <= s.max_z
            {
                let (sa, sb) = if s.shape_idx < a.shape_idx { (s.shape_idx, a.shape_idx) } else { (a.shape_idx, s.shape_idx) };
                all_stat_keys.push(((sa as u64) << 32) | (sb as u64));
            }
        }
    }
    all_stat_keys.sort();

    // Seed FastPairSet with ~80% of dyn pairs and ~75% of static pairs
    let mut existing = FastPairSet::new(all_dyn_keys.len() + all_stat_keys.len());
    let mut exp_dyn_new: Vec<u64> = Vec::new();
    for i in 0..all_dyn_keys.len() {
        if i % 5 != 0 {
            existing.insert(all_dyn_keys[i]);
        } else {
            exp_dyn_new.push(all_dyn_keys[i]);
        }
    }
    let mut exp_stat_new: Vec<u64> = Vec::new();
    for i in 0..all_stat_keys.len() {
        if i % 4 != 0 {
            existing.insert(all_stat_keys[i]);
        } else {
            exp_stat_new.push(all_stat_keys[i]);
        }
    }

    // Parallel-chunked filtered dyn BVH query
    let bvh = bp.take_dyn_bvh();
    let st = bp.take_moved_stamp();
    let stamp = bp.cur_moved_stamp();
    let mut got_dyn_pairs: Vec<BroadPair> = Vec::new();
    BroadPhase::query_dyn_bvh_range_filtered(&bvh, &all, &st, stamp, &existing, 0, 100, &mut got_dyn_pairs);
    query_dyn_bvh_range_filtered(&bvh, &all, &st, stamp, &existing, 100, 200, &mut got_dyn_pairs);
    query_dyn_bvh_range_filtered(&bvh, &all, &st, stamp, &existing, 200, n, &mut got_dyn_pairs);
    bp.restore_dyn_bvh(bvh);
    bp.restore_moved_stamp(st);

    let mut got_dyn_keys: Vec<u64> = Vec::with_capacity(got_dyn_pairs.len());
    for i in 0..got_dyn_pairs.len() {
        let p = got_dyn_pairs[i];
        assert!(p.shape_a < p.shape_b);
        got_dyn_keys.push(((p.shape_a as u64) << 32) | (p.shape_b as u64));
    }
    got_dyn_keys.sort();
    for i in 1..got_dyn_keys.len() { assert!(got_dyn_keys[i] != got_dyn_keys[i - 1]); }
    assert_eq!(got_dyn_keys, exp_dyn_new);

    // Parallel-chunked filtered static query via take_static_proxies / restore_static_proxies
    let sp = bp.take_static_proxies();
    assert_eq!(bp.static_proxies().len(), 0);
    let mut got_stat_pairs: Vec<BroadPair> = Vec::new();
    query_static_range_filtered(&sp, &all, &existing, 0, 150, &mut got_stat_pairs);
    query_static_range_filtered(&sp, &all, &existing, 150, n, &mut got_stat_pairs);
    bp.restore_static_proxies(sp);
    assert_eq!(bp.static_proxies().len(), 3);

    let mut got_stat_keys: Vec<u64> = Vec::with_capacity(got_stat_pairs.len());
    for i in 0..got_stat_pairs.len() {
        let p = got_stat_pairs[i];
        assert!(p.shape_a < p.shape_b);
        got_stat_keys.push(((p.shape_a as u64) << 32) | (p.shape_b as u64));
    }
    got_stat_keys.sort();
    assert_eq!(got_stat_keys, exp_stat_new);

    // Verify 3 consecutive full-move frames refit cleanly without rebuild, and still match brute-force oracle
    for _frame in 0..3 {
        for i in 0..n {
            let dx = rng.range_f32(-0.08, 0.08);
            all[i].min_x += dx; all[i].max_x += dx;
        }
        let _ = bp.prepare_dyn_bvh(&all, n + 10);
    }
    // Also exercise direct refit_bottom_up() after mutating a leaf directly
    bp.dyn_bvh.refit_bottom_up();

    let mut after_pairs: Vec<BroadPair> = Vec::new();
    query_dyn_bvh_range_filtered(&bp.dyn_bvh, &all, &bp.moved_stamp, bp.cur_moved_stamp(), &existing, 0, n, &mut after_pairs);
    let mut got_after: Vec<u64> = Vec::new();
    for i in 0..after_pairs.len() {
        let p = after_pairs[i];
        got_after.push(((p.shape_a as u64) << 32) | (p.shape_b as u64));
    }
    got_after.sort();

    let mut exp_after: Vec<u64> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let a = all[i]; let b = all[j];
            if a.max_x >= b.min_x && a.min_x <= b.max_x
                && a.max_y >= b.min_y && a.min_y <= b.max_y
                && a.max_z >= b.min_z && a.min_z <= b.max_z
            {
                let (sa, sb) = if a.shape_idx < b.shape_idx { (a.shape_idx, b.shape_idx) } else { (b.shape_idx, a.shape_idx) };
                let k = ((sa as u64) << 32) | (sb as u64);
                if !existing.contains(k) {
                    exp_after.push(k);
                }
            }
        }
    }
    exp_after.sort();
    assert_eq!(got_after, exp_after);
}

#[test]
fn test_dyn_leaf4_multiblock_invalidate_and_queries() {
    let mut bp = BroadPhase::new();
    // 10 coincident shapes force a multi-block DynLeaf4 leaf (count = 10 -> 3 blocks: 4 + 4 + 2)
    let mut shapes: Vec<BroadProxy> = Vec::new();
    for i in 0..10 {
        shapes.push(BroadProxy {
            shape_idx: (i + 1) as u32,
            body_idx: (i + 1) as u32,
            min_x: 0.0, max_x: 1.0,
            min_y: 0.0, max_y: 1.0,
            min_z: 0.0, max_z: 1.0,
            filter: Filter::ALL,
            is_awake: true,
            is_sensor: false,
        });
    }
    let _ = bp.prepare_dyn_bvh(&shapes, 12);
    assert!(bp.dyn_bvh.leaf_blocks.len() >= 3);

    // Unfiltered query must find all C(10, 2) = 45 pairs
    let mut pairs: Vec<BroadPair> = Vec::new();
    query_dyn_bvh_range(&bp.dyn_bvh, &shapes, &bp.moved_stamp, bp.cur_moved_stamp(), 0, shapes.len(), &mut pairs);
    assert_eq!(pairs.len(), 45);

    // query_aabb and query_ray hit all 10 shapes
    let mut hits: Vec<u32> = Vec::new();
    bp.query_aabb(Aabb::new(Vec3::new(0.2, 0.2, 0.2), Vec3::new(0.8, 0.8, 0.8)), Filter::ALL, &mut hits);
    assert_eq!(hits.len(), 10);

    hits.clear();
    let ray = Ray { origin: Vec3::new(-1.0, 0.5, 0.5), dir: Vec3::new(1.0, 0.0, 0.0) };
    bp.query_ray(ray, 10.0, Filter::ALL, &mut hits);
    assert_eq!(hits.len(), 10);

    // Invalidate shape 5: immediately excluded from query_aabb and query_ray
    bp.invalidate_shape(5);
    hits.clear();
    bp.query_aabb(Aabb::new(Vec3::new(0.2, 0.2, 0.2), Vec3::new(0.8, 0.8, 0.8)), Filter::ALL, &mut hits);
    assert_eq!(hits.len(), 9);
    for i in 0..hits.len() { assert!(hits[i] != 5); }

    hits.clear();
    bp.query_ray(ray, 10.0, Filter::ALL, &mut hits);
    assert_eq!(hits.len(), 9);
    for i in 0..hits.len() { assert!(hits[i] != 5); }

    // Single-static fast path in query_static_range_filtered
    let floor = vec![BroadProxy {
        shape_idx: 0, body_idx: 0,
        min_x: -5.0, max_x: 5.0, min_y: -1.0, max_y: 0.5, min_z: -5.0, max_z: 5.0,
        filter: Filter::ALL, is_awake: false, is_sensor: false,
    }];
    let mut existing = FastPairSet::new(16);
    existing.insert(1); // (0 << 32) | 1
    existing.insert(3); // (0 << 32) | 3
    let mut spairs: Vec<BroadPair> = Vec::new();
    BroadPhase::query_static_range_filtered(&floor, &shapes, &existing, 0, shapes.len(), &mut spairs);
    assert_eq!(spairs.len(), 8);
    for i in 0..spairs.len() {
        assert_eq!(spairs[i].shape_a, 0);
        assert!(spairs[i].shape_b != 1 && spairs[i].shape_b != 3);
    }
}
