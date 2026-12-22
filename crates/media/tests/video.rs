use media::h264::Encoder;
use media::{Recording, VideoOptions};
use physics::*;
use std::process::Command;
use std::sync::Arc;

fn scene(frames: usize) -> Recording {
    let mut m = Model::new();
    m.ground();
    for (i, shape) in [
        Shape::Sphere { r: 0.15 },
        Shape::Capsule { r: 0.08, half: 0.15 },
        Shape::Box { half: v3(0.15, 0.1, 0.1) },
    ]
    .into_iter()
    .enumerate()
    {
        let b = m.body(WORLD, v3(0.0, 0.5 * i as f64 - 0.5, 0.8));
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(shape, 1.0).color([0.9, 0.3 * i as f32, 0.2]));
    }
    let mut sim = Sim::new(Arc::new(m.finalize()));
    sim.v[3] = 3.0;
    sim.v[9] = -4.0;
    let mut r = Recording::new(&sim, 30.0, "encoder test");
    for i in 0..frames {
        // A moving camera target exercises motion search.
        r.push(&sim, v3(0.02 * i as f64, 0.0, 0.3), Some(v3(0.4, 0.0, 0.5)));
        for _ in 0..16 {
            sim.step();
        }
    }
    r
}

/// Decode with ffmpeg and require bit-exact agreement with the encoder's own reconstruction.
/// Skipped (with a message) on machines without ffmpeg.
#[test]
fn an_independent_decoder_agrees_bit_for_bit() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("ffmpeg not found: skipping");
        return;
    }
    let rec = scene(75);
    let shots = media::draw::Scene::new(&rec);
    for (w, h, q) in [(320, 180, 25), (176, 100, 14), (208, 96, 44)] {
        let o = VideoOptions { width: w, height: h, quality: q, ..Default::default() };
        let mut encoder = Encoder::new(w, h, q);
        let (mut samples, mut expected) = (vec![], vec![]);
        for i in 0..rec.frames.len() {
            samples.push(encoder.encode(&shots.draw(i, &o)));
            expected.extend(encoder.decoded());
        }
        let file = std::env::temp_dir().join(format!("bourbon-{}-{w}.mp4", std::process::id()));
        std::fs::write(&file, media::mp4::mux(&encoder, &samples, 30.0)).unwrap();
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-xerror", "-i"])
            .arg(&file)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
            .output()
            .unwrap();
        std::fs::remove_file(&file).unwrap();
        assert!(out.stderr.is_empty(), "{w}x{h}: {}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.stdout.len(), expected.len(), "{w}x{h}: frame count or size");
        let bad = out.stdout.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(bad, None, "{w}x{h}: first difference, frame size {}", w * h * 3 / 2);
    }
}

#[test]
fn noise_survives_the_encoder() {
    // Worst case for coefficient coding; must not panic or overflow.
    let mut e = Encoder::new(64, 64, 12);
    let mut x = 1u32;
    for _ in 0..4 {
        let rgb: Vec<u8> = (0..64 * 64 * 3)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                if x >> 31 == 1 { 255 } else { 0 }
            })
            .collect();
        assert!(!e.encode(&rgb).data.is_empty());
    }
}

#[test]
fn bad_sizes_are_errors() {
    let r = scene(2);
    for (width, height) in [(0, 100), (101, 100), (9000, 100)] {
        assert!(r.to_mp4(&VideoOptions { width, height, ..Default::default() }).is_err());
    }
    let empty = Recording { frames: vec![], ..scene(1) };
    assert!(empty.to_mp4(&VideoOptions::default()).is_err());
}

#[test]
fn replay_page_is_self_contained() {
    let dir = std::env::temp_dir().join(format!("bourbon-html-{}", std::process::id()));
    let path = dir.join("clip.html");
    scene(5).save_html(&path).unwrap();
    let page = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(!page.contains("__DATA__") && !page.contains("http"), "no external resources");
}
