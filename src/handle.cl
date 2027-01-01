// Generational handles and collision filter masks (zero dangling references).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BodyId {
    pub index: u32,
    pub generation: u32,
}

impl BodyId {
    pub const INVALID: BodyId = BodyId { index: 0xFFFF_FFFF, generation: 0 };

    pub fn is_valid(self) -> bool {
        self.index != 0xFFFF_FFFF && self.generation != 0
    }

    pub fn to_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    pub fn from_u64(v: u64) -> BodyId {
        BodyId {
            index: (v & 0xFFFF_FFFF) as u32,
            generation: (v >> 32) as u32,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ShapeId {
    pub index: u32,
    pub generation: u32,
}

impl ShapeId {
    pub const INVALID: ShapeId = ShapeId { index: 0xFFFF_FFFF, generation: 0 };

    pub fn is_valid(self) -> bool {
        self.index != 0xFFFF_FFFF && self.generation != 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct JointId {
    pub index: u32,
    pub generation: u32,
}

impl JointId {
    pub const INVALID: JointId = JointId { index: 0xFFFF_FFFF, generation: 0 };

    pub fn is_valid(self) -> bool {
        self.index != 0xFFFF_FFFF && self.generation != 0
    }
}

/// Collision filter using 32-bit category & mask bitfields plus optional group index.
/// Matches both Box3D (category/mask/group) and Rapier/Castles packed 16-bit+16-bit groups.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Filter {
    pub category: u32,
    pub mask: u32,
    pub group: i32,
}

impl Filter {
    pub const ALL: Filter = Filter { category: 0xFFFF_FFFF, mask: 0xFFFF_FFFF, group: 0 };

    pub fn new(category: u32, mask: u32) -> Filter {
        Filter { category, mask, group: 0 }
    }

    /// Unpack a 32-bit packed group word: upper 16 bits = membership, lower 16 bits = filter.
    pub fn from_packed_16(packed: u32) -> Filter {
        Filter {
            category: (packed >> 16) & 0xFFFF,
            mask: packed & 0xFFFF,
            group: 0,
        }
    }

    pub fn should_collide(self, other: Filter) -> bool {
        if self.group != 0 && self.group == other.group {
            return self.group > 0;
        }
        (self.category & other.mask) != 0 && (other.category & self.mask) != 0
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Material {
    pub friction: f32,
    pub restitution: f32,
    pub rolling_resistance: f32,
    pub density: f32,
}

impl Material {
    pub const DEFAULT: Material = Material {
        friction: 0.6,
        restitution: 0.0,
        rolling_resistance: 0.0,
        density: 1.0,
    };

    pub fn combine_friction(a: f32, b: f32) -> f32 {
        (a * b).max(0.0).sqrt()
    }

    pub fn combine_restitution(a: f32, b: f32) -> f32 {
        if a > b { a } else { b }
    }

    pub fn combine_rolling(a: f32, b: f32) -> f32 {
        if a > b { a } else { b }
    }
}

#[test]
fn test_filter_and_handles() {
    let a = Filter::from_packed_16(0x0002_000F);
    let b = Filter::from_packed_16(0x0001_FFFF);
    assert!(a.should_collide(b));
    let c = Filter::from_packed_16(0x0010_0008);
    assert!(!a.should_collide(c));

    let id = BodyId { index: 42, generation: 7 };
    assert_eq!(BodyId::from_u64(id.to_u64()), id);
}
