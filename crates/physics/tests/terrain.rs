use physics::*;
use std::sync::Arc;

fn field(n: usize, cell: f64, f: impl Fn(f64, f64) -> f64) -> Arc<Terrain> {
    let half = 0.5 * (n - 1) as f64 * cell;
    let at = |i: usize| i as f64 * cell - half;
    let h = (0..n * n).map(|k| f(at(k % n), at(k / n)) as f32).collect();
    Arc::new(Terrain::new(n, n, cell, (-half, -half), h))
}

fn drop_on(t: Arc<Terrain>, shape: Shape, p: V3, mu: f64, seconds: f64) -> Sim {
    let mut m = Model::new();
    let g = m.add_terrain(t);
    m.geoms[g].friction = mu;
    let b = m.body(WORLD, p);
    m.joint(b, Joint::free());
    m.geom(b, Geom::new(shape, 1.0).friction(mu));
    let mut s = Sim::new(Arc::new(m.finalize()));
    for _ in 0..(seconds / s.model.dt) as usize {
        s.step();
        assert!(s.is_finite());
    }
    s
}

const SHAPES: [(Shape, f64); 3] = [
    (Shape::Sphere { r: 0.1 }, 0.1),
    (Shape::Capsule { r: 0.05, half: 0.1 }, 0.15),
    (Shape::Box { half: V3 { x: 0.1, y: 0.05, z: 0.02 } }, 0.02),
];

#[test]
fn sampling_is_exact_on_a_plane() {
    let t = field(21, 0.1, |x, y| 0.3 * x - 0.2 * y + 0.1);
    for (x, y) in [(0.0, 0.0), (0.333, -0.721), (-0.95, 0.44)] {
        let (h, n) = t.sample(x, y);
        assert!((h - (0.3 * x - 0.2 * y + 0.1)).abs() < 1e-6);
        assert!((n - v3(-0.3, 0.2, 1.0).unit_or(V3::Z)).norm() < 1e-5);
    }
}

#[test]
fn flat_terrain_matches_the_plane() {
    for (shape, rest) in SHAPES {
        let s = drop_on(field(41, 0.05, |_, _| 0.0), shape.clone(), v3(0.013, 0.02, rest + 0.1), 0.8, 1.5);
        assert!((s.pose[1].p.z - rest).abs() < 2e-3, "{shape:?} rests at {}", s.pose[1].p.z);
        let f: f64 = s.contacts.iter().map(|c| c.impulse[0]).sum::<f64>() / s.model.dt;
        assert!((f - 9.81).abs() < 0.1, "{shape:?} force {f}");
    }
}

#[test]
fn box_slides_down_a_slope_at_the_right_rate() {
    let a = 20f64.to_radians();
    for (mu, slides) in [(0.6, false), (0.2, true)] {
        let mut m = Model::new();
        let g = m.add_terrain(field(161, 0.05, |x, _| -x * a.tan()));
        m.geoms[g].friction = mu;
        let b = m.body(WORLD, V3::ZERO);
        m.joint(b, Joint::free());
        m.geom(b, Geom::new(Shape::Box { half: v3(0.2, 0.2, 0.05) }, 1.0).friction(mu));
        let mut s = Sim::new(Arc::new(m.finalize()));
        let q = Quat::axis_angle(V3::Y, a);
        s.set_free_pose(0, Pose { p: q.rotate(V3::Z) * 0.05, q });
        for _ in 0..500 {
            s.step();
        }
        let moved = (s.pose[1].p - q.rotate(V3::Z) * 0.05).norm();
        if slides {
            let theory = 0.5 * 9.81 * (a.sin() - mu * a.cos());
            assert!((moved - theory).abs() < 0.03, "{moved} vs {theory}");
        } else {
            assert!(moved < 0.01, "crept {moved}");
        }
    }
}

#[test]
fn nothing_tunnels_through_rough_ground() {
    let rough = |x: f64, y: f64| 0.05 * ((13.0 * x).sin() + (17.0 * y).cos());
    for (shape, _) in SHAPES {
        for k in 0..10 {
            let p = v3(0.13 * k as f64 - 0.6, 0.4 - 0.07 * k as f64, 0.6);
            let t = field(121, 0.05, rough);
            let s = drop_on(t.clone(), shape.clone(), p, 0.8, 1.5);
            let c = s.pose[1].p;
            assert!(c.z > t.height(c.x, c.y), "{shape:?} case {k} sank to {c:?}");
            let deepest = s.contacts.iter().map(|c| c.gap).fold(0.0, f64::min);
            assert!(deepest > -0.01, "{shape:?} case {k} penetrates {deepest}");
        }
    }
}

#[test]
fn a_peak_under_the_middle_of_a_box_holds_it() {
    // One raised node, away from every corner of the box.
    let t = field(21, 0.1, |x, y| if x.abs() < 0.01 && y.abs() < 0.01 { 0.05 } else { 0.0 });
    let s = drop_on(t, Shape::Box { half: v3(0.25, 0.25, 0.02) }, v3(0.0, 0.0, 0.075), 0.8, 0.05);
    assert!(s.pose[1].p.z > 0.065, "fell to {}", s.pose[1].p.z);
}
