#![forbid(unsafe_code)]

pub mod math;
pub mod handle;
pub mod shapes;
pub mod broadphase;
pub mod narrowphase;
pub mod joints;
pub mod solver;
pub mod world;
pub mod character;
pub mod vehicle;
pub mod ragdoll;
pub mod fracture;
pub mod soft;
#[cfg(not(target_arch = "wasm32"))]
pub mod bench_scenes;
pub mod c_api;
#[cfg(not(target_arch = "wasm32"))]
pub mod update;
