//! Compact pose history of one simulation, the common source for video and replay.

use crate::{draw, h264, html, mp4};
use physics::*;
use std::io;
use std::path::Path;
use std::sync::Arc;

pub struct Recording {
    pub model: Arc<Model>,
    pub title: String,
    pub fps: f64,
    /// Body poses per frame.
    pub frames: Vec<Vec<Pose>>,
    pub goals: Vec<Option<V3>>,
    /// Point of interest per frame, already smoothed.
    pub focus: Vec<V3>,
    /// Camera distance a viewer should start with (m), and its angles (rad).
    pub distance: f64,
    pub yaw: f64,
    pub pitch: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct VideoOptions {
    pub width: usize,
    pub height: usize,
    /// H.264 quantizer: lower looks better and makes larger files.
    pub quality: i32,
    pub threads: usize,
    /// Camera angles in radians and distance in meters.
    pub yaw: f64,
    pub pitch: f64,
    pub distance: f64,
}

impl Default for VideoOptions {
    fn default() -> Self {
        VideoOptions {
            width: 640,
            height: 360,
            quality: 25,
            threads: std::thread::available_parallelism().map_or(2, |n| n.get()),
            yaw: -1.0,
            pitch: 0.3,
            distance: 2.6,
        }
    }
}

impl Recording {
    pub fn new(sim: &Sim, fps: f64, title: &str) -> Recording {
        Recording {
            model: sim.model.clone(),
            title: title.to_string(),
            fps,
            frames: vec![],
            goals: vec![],
            focus: vec![],
            distance: 2.6,
            yaw: -1.0,
            pitch: 0.3,
        }
    }

    pub fn push(&mut self, sim: &Sim, focus: V3, goal: Option<V3>) {
        self.frames.push(sim.pose.clone());
        self.goals.push(goal);
        let smooth = match self.focus.last() {
            // Follow gently, but cut when the subject jumps (a new episode).
            Some(&last) if (focus - last).norm() < 1.5 => {
                last + (focus - last) * (1.0 - (-6.0 / self.fps).exp())
            }
            _ => focus,
        };
        self.focus.push(smooth);
    }

    pub fn to_mp4(&self, o: &VideoOptions) -> Result<Vec<u8>, String> {
        if self.frames.is_empty() {
            return Err("the recording has no frames".into());
        }
        if o.width < 32 || o.height < 32 || o.width > 4096 || o.height > 4096 {
            return Err(format!("unsupported video size {}x{}", o.width, o.height));
        }
        if o.width % 2 != 0 || o.height % 2 != 0 {
            return Err("video width and height must be even".into());
        }
        let mut encoder = h264::Encoder::new(o.width, o.height, o.quality);
        let mut samples = vec![];
        let scene = draw::Scene::new(self);
        // Draw a few frames at a time so long clips do not need much memory.
        let all: Vec<usize> = (0..self.frames.len()).collect();
        for group in all.chunks(o.threads.max(1) * 2) {
            let images = parallel(group.iter(), o.threads, |&i| scene.draw(i, o));
            for rgb in images {
                samples.push(encoder.encode(&rgb));
            }
        }
        Ok(mp4::mux(&encoder, &samples, self.fps))
    }

    pub fn save_mp4(&self, path: &Path, o: &VideoOptions) -> io::Result<()> {
        let bytes = self.to_mp4(o).map_err(io::Error::other)?;
        write(path, &bytes)
    }

    pub fn save_html(&self, path: &Path) -> io::Result<()> {
        write(path, html::page(self).as_bytes())
    }
}

/// Write through a temporary file, so a half-written clip is never downloaded.
fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(tmp, path)
}
