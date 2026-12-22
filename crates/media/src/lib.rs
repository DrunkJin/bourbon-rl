//! Watchable output without a GPU, a display, or ffmpeg: record poses, then write
//! an MP4 (CPU ray caster and H.264 encoder) or a self-contained 3D HTML replay.

mod cavlc;
pub mod draw;
mod font;
pub mod h264;
pub mod html;
pub mod mp4;
pub mod recording;

pub use recording::{Recording, VideoOptions};
