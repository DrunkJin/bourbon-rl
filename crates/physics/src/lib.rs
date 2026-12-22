//! From-scratch articulated rigid-body physics. No dependencies.

pub mod collide;
pub mod math;
pub mod model;
pub mod par;
pub mod sim;
pub mod terrain;

pub use math::*;
pub use model::*;
pub use par::parallel;
pub use sim::*;
pub use terrain::Terrain;
