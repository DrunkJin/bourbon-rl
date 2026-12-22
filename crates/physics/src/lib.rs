//! From-scratch articulated rigid-body physics. No dependencies.

pub mod collide;
mod convex;
pub mod hull;
pub mod math;
pub mod model;
pub mod par;
pub mod sim;
pub mod terrain;

pub use convex::KEPT;
pub use hull::Hull;
pub use math::*;
pub use model::*;
pub use par::parallel;
pub use sim::*;
pub use terrain::Terrain;
