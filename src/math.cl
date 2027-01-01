// Clack3D — 3D linear algebra, spatial primitives, Morton encoding, and deterministic PRNG.

pub const PI: f32 = 3.14159265358979323846;
pub const TAU: f32 = 6.28318530717958647692;
pub const EPSILON: f32 = 1.0e-6;
pub const LINEAR_SLOP: f32 = 0.005;
pub const SPECULATIVE_DISTANCE: f32 = 0.02;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Vec3 = Vec3 { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Vec3 = Vec3 { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Vec3 = Vec3 { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 1.0 };

    pub fn new(x: f32, y: f32, z: f32) -> Vec3 {
        Vec3 { x, y, z }
    }

    pub fn splat(v: f32) -> Vec3 {
        Vec3 { x: v, y: v, z: v }
    }

    pub fn add(self, o: Vec3) -> Vec3 {
        Vec3 { x: self.x + o.x, y: self.y + o.y, z: self.z + o.z }
    }

    pub fn sub(self, o: Vec3) -> Vec3 {
        Vec3 { x: self.x - o.x, y: self.y - o.y, z: self.z - o.z }
    }

    pub fn mul(self, s: f32) -> Vec3 {
        Vec3 { x: self.x * s, y: self.y * s, z: self.z * s }
    }

    pub fn mul_vec(self, o: Vec3) -> Vec3 {
        Vec3 { x: self.x * o.x, y: self.y * o.y, z: self.z * o.z }
    }

    pub fn neg(self) -> Vec3 {
        Vec3 { x: -self.x, y: -self.y, z: -self.z }
    }

    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3 {
            x: self.y * o.z - self.z * o.y,
            y: self.z * o.x - self.x * o.z,
            z: self.x * o.y - self.y * o.x,
        }
    }

    pub fn length_sq(self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    pub fn distance(self, o: Vec3) -> f32 {
        self.sub(o).length()
    }

    pub fn distance_sq(self, o: Vec3) -> f32 {
        self.sub(o).length_sq()
    }

    pub fn normalize(self) -> Vec3 {
        let len_sq = self.length_sq();
        if len_sq > 1.0e-14 {
            let inv = 1.0 / len_sq.sqrt();
            Vec3 { x: self.x * inv, y: self.y * inv, z: self.z * inv }
        } else {
            Vec3::ZERO
        }
    }

    pub fn normalize_or(self, fallback: Vec3) -> Vec3 {
        let len_sq = self.length_sq();
        if len_sq > 1.0e-14 {
            let inv = 1.0 / len_sq.sqrt();
            Vec3 { x: self.x * inv, y: self.y * inv, z: self.z * inv }
        } else {
            fallback
        }
    }

    pub fn abs(self) -> Vec3 {
        Vec3 { x: self.x.abs(), y: self.y.abs(), z: self.z.abs() }
    }

    pub fn min(self, o: Vec3) -> Vec3 {
        Vec3 {
            x: if self.x < o.x { self.x } else { o.x },
            y: if self.y < o.y { self.y } else { o.y },
            z: if self.z < o.z { self.z } else { o.z },
        }
    }

    pub fn max(self, o: Vec3) -> Vec3 {
        Vec3 {
            x: if self.x > o.x { self.x } else { o.x },
            y: if self.y > o.y { self.y } else { o.y },
            z: if self.z > o.z { self.z } else { o.z },
        }
    }

    pub fn clamp(self, lo: Vec3, hi: Vec3) -> Vec3 {
        self.max(lo).min(hi)
    }

    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        Vec3 {
            x: self.x + (o.x - self.x) * t,
            y: self.y + (o.y - self.y) * t,
            z: self.z + (o.z - self.z) * t,
        }
    }

    pub fn comp(self, axis: usize) -> f32 {
        if axis == 0 { self.x } else if axis == 1 { self.y } else { self.z }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Construct an orthonormal tangent basis (t1, t2) perpendicular to unit normal `self`.
    pub fn tangent_basis(self) -> (Vec3, Vec3) {
        // Duff et al. (2017) branchless Pixar ONB — zero discontinuities.
        let sign: f32 = if self.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + self.z);
        let b = self.x * self.y * a;
        let t1 = Vec3::new(1.0 + sign * self.x * self.x * a, sign * b, -sign * self.x);
        let t2 = Vec3::new(b, sign + self.y * self.y * a, -self.y);
        (t1, t2)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
        Vec4 { x, y, z, w }
    }
    pub fn dot(self, o: Vec4) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }
    pub fn xyz(self) -> Vec3 {
        Vec3 { x: self.x, y: self.y, z: self.z }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quat {
    pub const IDENTITY: Quat = Quat { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Quat {
        Quat { x, y, z, w }
    }

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Quat {
        let n = axis.normalize_or(Vec3::Y);
        let half = 0.5 * angle;
        let s = half.sin();
        let c = half.cos();
        Quat { x: n.x * s, y: n.y * s, z: n.z * s, w: c }
    }

    pub fn from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> Quat {
        let qy = Quat::from_axis_angle(Vec3::Y, yaw);
        let qx = Quat::from_axis_angle(Vec3::X, pitch);
        let qz = Quat::from_axis_angle(Vec3::Z, roll);
        qy.mul(qx).mul(qz).normalize()
    }

    pub fn normalize(self) -> Quat {
        let len_sq = self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        if len_sq > 1.0e-14 {
            let inv = 1.0 / len_sq.sqrt();
            Quat { x: self.x * inv, y: self.y * inv, z: self.z * inv, w: self.w * inv }
        } else {
            Quat::IDENTITY
        }
    }

    pub fn conjugate(self) -> Quat {
        Quat { x: -self.x, y: -self.y, z: -self.z, w: self.w }
    }

    pub fn mul(self, b: Quat) -> Quat {
        Quat {
            x: self.w * b.x + self.x * b.w + self.y * b.z - self.z * b.y,
            y: self.w * b.y - self.x * b.z + self.y * b.w + self.z * b.x,
            z: self.w * b.z + self.x * b.y - self.y * b.x + self.z * b.w,
            w: self.w * b.w - self.x * b.x - self.y * b.y - self.z * b.z,
        }
    }

    pub fn rotate(self, v: Vec3) -> Vec3 {
        let tx = 2.0 * (self.y * v.z - self.z * v.y);
        let ty = 2.0 * (self.z * v.x - self.x * v.z);
        let tz = 2.0 * (self.x * v.y - self.y * v.x);
        Vec3 {
            x: v.x + self.w * tx + (self.y * tz - self.z * ty),
            y: v.y + self.w * ty + (self.z * tx - self.x * tz),
            z: v.z + self.w * tz + (self.x * ty - self.y * tx),
        }
    }

    pub fn inv_rotate(self, v: Vec3) -> Vec3 {
        self.conjugate().rotate(v)
    }

    /// Exponential map quaternion integration: q' = normalize(q + 0.5 * h * (0, w) * q).
    pub fn integrate(self, omega: Vec3, dt: f32) -> Quat {
        let hx = 0.5 * dt * omega.x;
        let hy = 0.5 * dt * omega.y;
        let hz = 0.5 * dt * omega.z;
        let q = Quat {
            x: self.x + (hx * self.w + hy * self.z - hz * self.y),
            y: self.y + (hy * self.w + hz * self.x - hx * self.z),
            z: self.z + (hz * self.w + hx * self.y - hy * self.x),
            w: self.w - (hx * self.x + hy * self.y + hz * self.z),
        };
        q.normalize()
    }

    pub fn to_mat3(self) -> Mat3 {
        let xx = self.x * self.x;
        let yy = self.y * self.y;
        let zz = self.z * self.z;
        let xy = self.x * self.y;
        let xz = self.x * self.z;
        let yz = self.y * self.z;
        let wx = self.w * self.x;
        let wy = self.w * self.y;
        let wz = self.w * self.z;
        Mat3 {
            c0: Vec3::new(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
            c1: Vec3::new(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
            c2: Vec3::new(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
        }
    }

    pub fn slerp(self, mut b: Quat, t: f32) -> Quat {
        let mut dot = self.x * b.x + self.y * b.y + self.z * b.z + self.w * b.w;
        if dot < 0.0 {
            dot = -dot;
            b = Quat { x: -b.x, y: -b.y, z: -b.z, w: -b.w };
        }
        if dot > 0.9995 {
            return Quat {
                x: self.x + (b.x - self.x) * t,
                y: self.y + (b.y - self.y) * t,
                z: self.z + (b.z - self.z) * t,
                w: self.w + (b.w - self.w) * t,
            }.normalize();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_t = theta.sin();
        let s0 = ((1.0 - t) * theta).sin() / sin_t;
        let s1 = (t * theta).sin() / sin_t;
        Quat {
            x: self.x * s0 + b.x * s1,
            y: self.y * s0 + b.y * s1,
            z: self.z * s0 + b.z * s1,
            w: self.w * s0 + b.w * s1,
        }
    }

    pub fn axis_angle(self) -> (Vec3, f32) {
        let q = if self.w < 0.0 {
            Quat { x: -self.x, y: -self.y, z: -self.z, w: -self.w }
        } else {
            self
        };
        let v = Vec3::new(q.x, q.y, q.z);
        let len = v.length();
        if len < 1.0e-7 {
            (Vec3::Y, 0.0)
        } else {
            (v.mul(1.0 / len), 2.0 * len.atan2(q.w))
        }
    }
}

/// Column-major 3x3 matrix.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mat3 {
    pub c0: Vec3,
    pub c1: Vec3,
    pub c2: Vec3,
}

impl Mat3 {
    pub const ZERO: Mat3 = Mat3 { c0: Vec3::ZERO, c1: Vec3::ZERO, c2: Vec3::ZERO };
    pub const IDENTITY: Mat3 = Mat3 { c0: Vec3::X, c1: Vec3::Y, c2: Vec3::Z };

    pub fn from_diag(d: Vec3) -> Mat3 {
        Mat3 {
            c0: Vec3::new(d.x, 0.0, 0.0),
            c1: Vec3::new(0.0, d.y, 0.0),
            c2: Vec3::new(0.0, 0.0, d.z),
        }
    }

    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        Vec3 {
            x: self.c0.x * v.x + self.c1.x * v.y + self.c2.x * v.z,
            y: self.c0.y * v.x + self.c1.y * v.y + self.c2.y * v.z,
            z: self.c0.z * v.x + self.c1.z * v.y + self.c2.z * v.z,
        }
    }

    pub fn transpose(self) -> Mat3 {
        Mat3 {
            c0: Vec3::new(self.c0.x, self.c1.x, self.c2.x),
            c1: Vec3::new(self.c0.y, self.c1.y, self.c2.y),
            c2: Vec3::new(self.c0.z, self.c1.z, self.c2.z),
        }
    }

    pub fn mul(self, o: Mat3) -> Mat3 {
        Mat3 {
            c0: self.mul_vec(o.c0),
            c1: self.mul_vec(o.c1),
            c2: self.mul_vec(o.c2),
        }
    }

    pub fn add(self, o: Mat3) -> Mat3 {
        Mat3 {
            c0: self.c0.add(o.c0),
            c1: self.c1.add(o.c1),
            c2: self.c2.add(o.c2),
        }
    }

    pub fn skew(v: Vec3) -> Mat3 {
        Mat3 {
            c0: Vec3::new(0.0, v.z, -v.y),
            c1: Vec3::new(-v.z, 0.0, v.x),
            c2: Vec3::new(v.y, -v.x, 0.0),
        }
    }

    pub fn det(self) -> f32 {
        self.c0.dot(self.c1.cross(self.c2))
    }

    pub fn inverse(self) -> Mat3 {
        let r0 = self.c1.cross(self.c2);
        let r1 = self.c2.cross(self.c0);
        let r2 = self.c0.cross(self.c1);
        let d = self.c0.dot(r0);
        if d.abs() < 1.0e-12 {
            return Mat3::ZERO;
        }
        let inv = 1.0 / d;
        Mat3 {
            c0: Vec3::new(r0.x * inv, r1.x * inv, r2.x * inv),
            c1: Vec3::new(r0.y * inv, r1.y * inv, r2.y * inv),
            c2: Vec3::new(r0.z * inv, r1.z * inv, r2.z * inv),
        }
    }

    /// World-space inverse inertia tensor R * diag(inv_local) * R^T.
    pub fn world_inv_inertia(rot: Quat, inv_local: Vec3) -> Mat3 {
        let r = rot.to_mat3();
        let scaled = Mat3 {
            c0: r.c0.mul(inv_local.x),
            c1: r.c1.mul(inv_local.y),
            c2: r.c2.mul(inv_local.z),
        };
        scaled.mul(r.transpose())
    }
}

/// Column-major 4x4 matrix for rendering / camera pipelines.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mat4 {
    pub cols: [Vec4; 4],
}

impl Mat4 {
    pub const IDENTITY: Mat4 = Mat4 {
        cols: [
            Vec4 { x: 1.0, y: 0.0, z: 0.0, w: 0.0 },
            Vec4 { x: 0.0, y: 1.0, z: 0.0, w: 0.0 },
            Vec4 { x: 0.0, y: 0.0, z: 1.0, w: 0.0 },
            Vec4 { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
        ],
    };

    pub fn from_transform(t: Transform) -> Mat4 {
        let m = t.rot.to_mat3();
        Mat4 {
            cols: [
                Vec4::new(m.c0.x, m.c0.y, m.c0.z, 0.0),
                Vec4::new(m.c1.x, m.c1.y, m.c1.z, 0.0),
                Vec4::new(m.c2.x, m.c2.y, m.c2.z, 0.0),
                Vec4::new(t.pos.x, t.pos.y, t.pos.z, 1.0),
            ],
        }
    }

    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4
    requires { near > 0.0 && far > near && aspect > 0.0 }
    {
        let f = 1.0 / (0.5 * fov_y_rad).tan();
        let inv_nf = 1.0 / (near - far);
        Mat4 {
            cols: [
                Vec4::new(f / aspect, 0.0, 0.0, 0.0),
                Vec4::new(0.0, f, 0.0, 0.0),
                Vec4::new(0.0, 0.0, far * inv_nf, -1.0),
                Vec4::new(0.0, 0.0, near * far * inv_nf, 0.0),
            ],
        }
    }

    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
        let f = target.sub(eye).normalize_or(Vec3::new(0.0, 0.0, -1.0));
        let s = f.cross(up).normalize_or(Vec3::X);
        let u = s.cross(f);
        Mat4 {
            cols: [
                Vec4::new(s.x, u.x, -f.x, 0.0),
                Vec4::new(s.y, u.y, -f.y, 0.0),
                Vec4::new(s.z, u.z, -f.z, 0.0),
                Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
            ],
        }
    }

    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        Vec4 {
            x: self.cols[0].x * v.x + self.cols[1].x * v.y + self.cols[2].x * v.z + self.cols[3].x * v.w,
            y: self.cols[0].y * v.x + self.cols[1].y * v.y + self.cols[2].y * v.z + self.cols[3].y * v.w,
            z: self.cols[0].z * v.x + self.cols[1].z * v.y + self.cols[2].z * v.z + self.cols[3].z * v.w,
            w: self.cols[0].w * v.x + self.cols[1].w * v.y + self.cols[2].w * v.z + self.cols[3].w * v.w,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Transform {
    pub pos: Vec3,
    pub rot: Quat,
}

impl Transform {
    pub const IDENTITY: Transform = Transform { pos: Vec3::ZERO, rot: Quat::IDENTITY };

    pub fn new(pos: Vec3, rot: Quat) -> Transform {
        Transform { pos, rot }
    }

    pub fn from_pos(pos: Vec3) -> Transform {
        Transform { pos, rot: Quat::IDENTITY }
    }

    pub fn transform_point(self, p: Vec3) -> Vec3 {
        self.rot.rotate(p).add(self.pos)
    }

    pub fn inv_transform_point(self, p: Vec3) -> Vec3 {
        self.rot.inv_rotate(p.sub(self.pos))
    }

    pub fn mul(self, child: Transform) -> Transform {
        Transform {
            pos: self.pos.add(self.rot.rotate(child.pos)),
            rot: self.rot.mul(child.rot).normalize(),
        }
    }

    pub fn inverse(self) -> Transform {
        let inv_r = self.rot.conjugate();
        Transform {
            pos: inv_r.rotate(self.pos.neg()),
            rot: inv_r,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3 { x: 1.0e30, y: 1.0e30, z: 1.0e30 },
        max: Vec3 { x: -1.0e30, y: -1.0e30, z: -1.0e30 },
    };

    pub fn new(min: Vec3, max: Vec3) -> Aabb {
        Aabb { min, max }
    }

    pub fn from_center_half(center: Vec3, half: Vec3) -> Aabb {
        Aabb { min: center.sub(half), max: center.add(half) }
    }

    pub fn overlaps(self, o: Aabb) -> bool {
        self.min.x <= o.max.x && self.max.x >= o.min.x
            && self.min.y <= o.max.y && self.max.y >= o.min.y
            && self.min.z <= o.max.z && self.max.z >= o.min.z
    }

    pub fn contains_point(self, p: Vec3) -> bool {
        p.x >= self.min.x && p.x <= self.max.x
            && p.y >= self.min.y && p.y <= self.max.y
            && p.z >= self.min.z && p.z <= self.max.z
    }

    pub fn expand(self, margin: f32) -> Aabb {
        let m = Vec3::splat(margin);
        Aabb { min: self.min.sub(m), max: self.max.add(m) }
    }

    pub fn union(self, o: Aabb) -> Aabb {
        Aabb { min: self.min.min(o.min), max: self.max.max(o.max) }
    }

    pub fn include_point(self, p: Vec3) -> Aabb {
        Aabb { min: self.min.min(p), max: self.max.max(p) }
    }

    pub fn center(self) -> Vec3 {
        self.min.add(self.max).mul(0.5)
    }

    pub fn extents(self) -> Vec3 {
        self.max.sub(self.min)
    }

    pub fn surface_area(self) -> f32 {
        let d = self.max.sub(self.min);
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Slab ray-AABB test returning Some(t_enter) in [0, max_t] on hit.
    pub fn ray_intersect(self, origin: Vec3, inv_dir: Vec3, max_t: f32) -> Option<f32> {
        let tx1 = (self.min.x - origin.x) * inv_dir.x;
        let tx2 = (self.max.x - origin.x) * inv_dir.x;
        let mut tmin = if tx1 < tx2 { tx1 } else { tx2 };
        let mut tmax = if tx1 > tx2 { tx1 } else { tx2 };

        let ty1 = (self.min.y - origin.y) * inv_dir.y;
        let ty2 = (self.max.y - origin.y) * inv_dir.y;
        let tymin = if ty1 < ty2 { ty1 } else { ty2 };
        let tymax = if ty1 > ty2 { ty1 } else { ty2 };
        if tymin > tmin { tmin = tymin; }
        if tymax < tmax { tmax = tymax; }

        let tz1 = (self.min.z - origin.z) * inv_dir.z;
        let tz2 = (self.max.z - origin.z) * inv_dir.z;
        let tzmin = if tz1 < tz2 { tz1 } else { tz2 };
        let tzmax = if tz1 > tz2 { tz1 } else { tz2 };
        if tzmin > tmin { tmin = tzmin; }
        if tzmax < tmax { tmax = tzmax; }

        if tmax >= 0.0 && tmin <= tmax && tmin <= max_t {
            Some(if tmin > 0.0 { tmin } else { 0.0 })
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, dir: Vec3) -> Ray {
        Ray { origin, dir: dir.normalize_or(Vec3::Z) }
    }

    pub fn point_at(self, t: f32) -> Vec3 {
        self.origin.add(self.dir.mul(t))
    }

    pub fn inv_dir(self) -> Vec3 {
        Vec3::new(
            if self.dir.x.abs() > 1.0e-12 { 1.0 / self.dir.x } else { 1.0e12 },
            if self.dir.y.abs() > 1.0e-12 { 1.0 / self.dir.y } else { 1.0e12 },
            if self.dir.z.abs() > 1.0e-12 { 1.0 / self.dir.z } else { 1.0e12 },
        )
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

impl Plane {
    pub fn from_point_normal(point: Vec3, normal: Vec3) -> Plane {
        let n = normal.normalize_or(Vec3::Y);
        Plane { normal: n, d: n.dot(point) }
    }

    pub fn signed_distance(self, p: Vec3) -> f32 {
        self.normal.dot(p) - self.d
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Frustum {
    pub planes: [Plane; 6],
}

impl Frustum {
    pub fn contains_aabb(self, b: Aabb) -> bool {
        for i in 0..6 {
            let n = self.planes[i].normal;
            let p = Vec3::new(
                if n.x >= 0.0 { b.max.x } else { b.min.x },
                if n.y >= 0.0 { b.max.y } else { b.min.y },
                if n.z >= 0.0 { b.max.z } else { b.min.z },
            );
            if self.planes[i].signed_distance(p) < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Expand 10-bit integer into 30 bits with 2-bit gaps for 3D Morton Z-order curve.
pub fn expand_bits_10(v: u32) -> u32
requires { v < 1024 }
{
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    x = (x | (x << 2)) & 0x09249249;
    x
}

/// Compute 30-bit 3D Morton code for normalized coordinates in [0, 1]^3.
pub fn morton3d(nx: f32, ny: f32, nz: f32) -> u32 {
    let x = (nx.clamp(0.0, 1.0) * 1023.0) as u32;
    let y = (ny.clamp(0.0, 1.0) * 1023.0) as u32;
    let z = (nz.clamp(0.0, 1.0) * 1023.0) as u32;
    let cx = if x > 1023 { 1023 } else { x };
    let cy = if y > 1023 { 1023 } else { y };
    let cz = if z > 1023 { 1023 } else { z };
    (expand_bits_10(cx) << 2) | (expand_bits_10(cy) << 1) | expand_bits_10(cz)
}

/// Deterministic XorShift64* PRNG for reproducible tests, fracture, and benchmarks.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng { state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed } }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x = x ^ (x >> 12);
        x = x ^ (x << 25);
        x = x ^ (x >> 27);
        self.state = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / 16777216.0
    }

    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

/// Deterministic FNV-1a 64-bit hash accumulator for bit-exact world state hashing.
pub fn fnv_mix_u64(hash: u64, val: u64) -> u64 {
    let mut h = hash ^ val;
    h = h.wrapping_mul(0x100000001b3);
    h
}

pub fn fnv_mix_f32(hash: u64, v: f32) -> u64 {
    // Normalize -0.0 to +0.0 so bit hashes stay canonical across ISAs.
    let clean = if v == 0.0 { 0.0_f32 } else { v };
    fnv_mix_u64(hash, clean.to_bits() as u64)
}

/// Closest points between two line segments P0-P1 and Q0-Q1. Returns (p_closest, q_closest, s, t).
pub fn closest_points_segments(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3) -> (Vec3, Vec3, f32, f32) {
    let d1 = p1.sub(p0);
    let d2 = q1.sub(q0);
    let r = p0.sub(q0);
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let mut s: f32 = 0.0;
    let mut t: f32 = 0.0;

    if a <= 1.0e-12 && e <= 1.0e-12 {
        return (p0, q0, 0.0, 0.0);
    }
    if a <= 1.0e-12 {
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= 1.0e-12 {
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            if denom > 1.0e-12 {
                s = ((b * f - c * e) / denom).clamp(0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (p0.add(d1.mul(s)), q0.add(d2.mul(t)), s, t)
}


/// 4-wide SIMD float vector (auto-vectorized to ARM64 NEON .4s / x86 SSE/AVX).
#[derive(Clone, Copy, Debug)]
pub struct F4 {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
}

impl F4 {
    pub const ZERO: F4 = F4 { a: 0.0, b: 0.0, c: 0.0, d: 0.0 };
    pub fn splat(v: f32) -> F4 { F4 { a: v, b: v, c: v, d: v } }
    pub fn new(a: f32, b: f32, c: f32, d: f32) -> F4 { F4 { a, b, c, d } }
    pub fn add(self, o: F4) -> F4 { F4 { a: self.a + o.a, b: self.b + o.b, c: self.c + o.c, d: self.d + o.d } }
    pub fn sub(self, o: F4) -> F4 { F4 { a: self.a - o.a, b: self.b - o.b, c: self.c - o.c, d: self.d - o.d } }
    pub fn mul(self, o: F4) -> F4 { F4 { a: self.a * o.a, b: self.b * o.b, c: self.c * o.c, d: self.d * o.d } }
    pub fn min(self, o: F4) -> F4 {
        F4 {
            a: if self.a < o.a { self.a } else { o.a },
            b: if self.b < o.b { self.b } else { o.b },
            c: if self.c < o.c { self.c } else { o.c },
            d: if self.d < o.d { self.d } else { o.d },
        }
    }
    pub fn max(self, o: F4) -> F4 {
        F4 {
            a: if self.a > o.a { self.a } else { o.a },
            b: if self.b > o.b { self.b } else { o.b },
            c: if self.c > o.c { self.c } else { o.c },
            d: if self.d > o.d { self.d } else { o.d },
        }
    }
    pub fn hmin(self) -> f32 {
        let ab = if self.a < self.b { self.a } else { self.b };
        let cd = if self.c < self.d { self.c } else { self.d };
        if ab < cd { ab } else { cd }
    }
    pub fn hmax(self) -> f32 {
        let ab = if self.a > self.b { self.a } else { self.b };
        let cd = if self.c > self.d { self.c } else { self.d };
        if ab > cd { ab } else { cd }
    }
    pub fn max0(self) -> F4 {
        F4 {
            a: if self.a > 0.0 { self.a } else { 0.0 },
            b: if self.b > 0.0 { self.b } else { 0.0 },
            c: if self.c > 0.0 { self.c } else { 0.0 },
            d: if self.d > 0.0 { self.d } else { 0.0 },
        }
    }
    pub fn clamp_sym(self, lim: F4) -> F4 {
        F4 {
            a: if self.a > lim.a { lim.a } else if self.a < -lim.a { -lim.a } else { self.a },
            b: if self.b > lim.b { lim.b } else if self.b < -lim.b { -lim.b } else { self.b },
            c: if self.c > lim.c { lim.c } else if self.c < -lim.c { -lim.c } else { self.c },
            d: if self.d > lim.d { lim.d } else if self.d < -lim.d { -lim.d } else { self.d },
        }
    }
}

#[test]
fn test_math_quat_and_morton() {
    let q = Quat::from_axis_angle(Vec3::Y, PI * 0.5);
    let v = q.rotate(Vec3::X);
    assert!((v.x).abs() < 1.0e-5);
    assert!((v.z + 1.0).abs() < 1.0e-5);

    let m = q.to_mat3();
    let v2 = m.mul_vec(Vec3::X);
    assert!(v.distance(v2) < 1.0e-5);

    let m0 = morton3d(0.0, 0.0, 0.0);
    let m1 = morton3d(1.0, 1.0, 1.0);
    assert_eq!(m0, 0);
    assert!(m1 > m0);

    let (t1, t2) = Vec3::new(0.3, 0.8, -0.5).normalize().tangent_basis();
    let n = Vec3::new(0.3, 0.8, -0.5).normalize();
    assert!(n.dot(t1).abs() < 1.0e-5);
    assert!(n.dot(t2).abs() < 1.0e-5);
    assert!(t1.dot(t2).abs() < 1.0e-5);
}
