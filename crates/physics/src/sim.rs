//! Articulated rigid-body dynamics in generalized coordinates.
//!
//! One step: forward kinematics, mass matrix (composite rigid body), bias forces
//! (recursive Newton-Euler), sparse LTDL factorization, collision detection,
//! projected Gauss-Seidel on contacts and joint limits, semi-implicit Euler.

use std::borrow::BorrowMut;
use std::sync::Arc;

use crate::collide::{first_touch, collide, collide_between, collide_sunk, Path, apart_for, gap_between, Before, Hit, Sunk};
use crate::math::*;
use crate::model::*;
use crate::lanes::{Lanes, Real, WIDTH};
use crate::tree::{Landed, row, Tree, unit_impulse, SPIN_SPARE};

/// Fraction of position error corrected per step.
const ERP: f64 = 0.2;
/// Slower impacts do not bounce (m/s).
const BOUNCE_SPEED: f64 = 0.2;
/// Sweeps that still change a speed by more than this many tolerances, without getting closer, go in circles.
const ROUND: f64 = 100.0;
/// At most as many sweeps with a part of their way then.
const PARTS: usize = 40;
/// Penetration left uncorrected so resting contacts persist.
const SLOP: f64 = 5e-4;
/// Cap on the separation speed used to correct penetration (m/s).
const MAX_PUSH: f64 = 1.0;
/// How bodies that sank into each other move apart is known once a sweep changes no speed by more than
/// this part of the largest one, or moves nothing further than this (m).
pub const PUSH_ERROR: f64 = 0.01;
pub const PUSH_LEAST: f64 = SLOP / 100.0;
/// So far may joints turn in a step for that (rad), and slides move, in units of the largest overlap to undo.
pub const PUSH_TURN: f64 = 0.1;
pub const PUSH_SLIDE: f64 = 4.0;
/// Contacts are solved once a pass changes no contact speed by more than this part of what gravity
/// adds in a step.
const SOLVED: f64 = 1e-5;
/// So many times that change of speed is still too small to matter where bodies hit each other.
const SMALL: f64 = 100.0;
/// Gaps that stay open, as a multiple of the distance that the largest accepted error moves a body in
/// one time step.
const REST_GAP: f64 = 100.0;
/// Passes over the contacts before Newton steps take over.
const SWEEPS: usize = 3;
/// Where bodies do not rest on whole faces, Newton steps come after so many sweeps, if a contact speed still changes by
/// this many tolerances.
const LATE: usize = 48;
const FAR: f64 = 3e3;
/// Most constraints for which it pays to work out how each acts on all others.
const MOST_INFLUENCE: usize = 48;
/// How hard contacts push back in Newton steps, relative to what stops one body.
const STIFF: f64 = 2.5e4;
/// Newton steps begin when more sweeps are left than this many times the price of one.
const NEWTON_PAYS: f64 = 3.0;
/// The bodies are put in a better order where factors take this many times the work of the matrix.
const ORDER_PAYS: usize = 4;
/// Jumps that may fail before a time step goes on without.
const REFUSALS: usize = 2;
/// Newton steps in a row, at most.
const NEWTON_STEPS: usize = 8;
/// Contacts are created slightly before touching.
pub(crate) const MARGIN: f64 = 0.01;
/// Bodies with edges that move less than this in a time step touch where they were (m). Looking at the end costs
/// time in heaps, and gains nothing for slow bodies.
const STILL: f64 = 5e-3;
/// Solve again if fast bodies sink further than this into each other in a step (m), and so often at most.
const SUNK: f64 = 1e-4;
/// Bodies that sink into each other by more than this part of the thinner one stop where they meet.
const CUT: f64 = 0.25;
/// They go on for at least this part of the step, so that the next step is not the same again.
const GO_ON: f64 = 1.0 / 16.0;
const LOOKS: usize = 3;
/// Marks the name of a contact that was found at the end of a step, where the name was taken already.
const AGAIN: u32 = 1 << 31;

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub geom_a: usize,
    pub geom_b: usize,
    pub p: V3,
    /// Unit normal from A to B.
    pub n: V3,
    pub gap: f64,
    pub friction: f64,
    pub bounce: f64,
    /// Impulse of the last step: normal, tangent 1, tangent 2 (N s).
    pub impulse: [f64; 3],
    /// How fast the surfaces approached each other before the last step (m/s).
    pub approach: f64,
    held: Held<3>,
    /// Did it push before the last step already?
    lasting: bool,
    feature: u32,
}

/// What a contact or a joint remembers of its impulses.
///
/// Small errors of the speeds may stay, and add up in the velocities until they are worth solving for. That
/// step finds impulses that also stop what the quiet steps before it left behind, so it is a bad start for the
/// next one: it would make the same errors again, the other way round, and nothing at rest would ever be left
/// alone. But over all steps since the last time, velocities began and ended near zero. So the mean of the
/// impulses in between is what the load needs.
#[derive(Clone, Copy, Debug)]
struct Held<const N: usize> {
    /// Impulse that the next step starts from.
    start: [f64; N],
    /// Mean of the impulses of the quiet steps since the last one that was solved, and their number.
    mean: [f64; N],
    quiet: u32,
}

impl<const N: usize> Default for Held<N> {
    fn default() -> Self {
        Held { start: [0.0; N], mean: [0.0; N], quiet: 0 }
    }
}

impl<const N: usize> Held<N> {
    /// After a step with these impulses, whose first sweep changed speeds by `first` tolerances.
    #[inline(always)]
    fn note(&mut self, new: [f64; N], first: f64) {
        // A steady load leaves at most two tolerances. Anything larger is a new one.
        if self.quiet == 0 && first > 1.0 || first > 2.0 || !first.is_finite() {
            *self = Held { start: new, ..Held::default() };
            return;
        }
        let part = 1.0 / (self.quiet as f64 + 1.0);
        let mean = std::array::from_fn(|k| self.mean[k] + (new[k] - self.mean[k]) * part);
        *self = match first <= 1.0 {
            true => Held { start: new, mean, quiet: self.quiet.saturating_add(1) },
            false => Held { start: mean, ..Held::default() },
        };
    }
}

impl Contact {
    /// What it held, for the tangents of the normal `n`, which is near its own.
    #[inline(always)]
    fn held_for(&self, n: V3) -> Held<3> {
        if self.n.has_tangents_like(n) {
            return self.held;
        }
        let ((a, b), (c, d)) = (self.n.tangents(), n.tangents());
        let turn = |x: [f64; 3]| {
            let f = a * x[1] + b * x[2];
            [x[0], f.dot(c), f.dot(d)]
        };
        Held { start: turn(self.held.start), mean: turn(self.held.mean), ..self.held }
    }
}

/// What a solution of a step consists of, and how far fast bodies sink into each other with it.
#[derive(Clone, Default)]
struct Best {
    sunk: f64,
    v: Vec<f64>,
    contacts: Vec<Contact>,
    joint_held: Vec<[Held<1>; 3]>,
    shift: Vec<f64>,
    shifted: bool,
    late: bool,
    too_deep: bool,
}

#[derive(Clone)]
pub struct Sim {
    pub model: Arc<Model>,
    pub time: f64,
    /// Joint coordinates and all that follows from them. Its fields can be used as if they were
    /// fields of `Sim`.
    pub tree: Tree,
    /// Velocity (of the origin, angular) of still bodies that are being moved, now and wanted.
    glide: Vec<(V3, V3)>,
    glide_next: Vec<(V3, V3)>,
    /// Their acceleration during the current step.
    surge: Vec<(V3, V3)>,
    /// Twice the energy of each tree after the impulses of this step, if any joint is fast then.
    struck: Vec<f64>,
    /// Twice the work of all impulses of this step on each tree, for `Tree::limit`. Empty if there were none.
    work: Vec<f64>,
    /// Which trees any contact, limit, or dry friction pushed in this step, and which hang on a base that changes its velocity.
    pushed: Vec<bool>,
    jolted: Vec<bool>,
    /// Does any base move, or is about to?
    gliding: bool,
    pub contacts: Vec<Contact>,

    /// Entries of `Model::pairs` that are close enough to look at.
    near: Vec<u32>,
    hits: Vec<Hit>,
    /// Contacts that bounce in this step, their target speeds without that, and how fast the wall seems to move: see `solve_constraints`.
    bounces: Vec<(usize, f64, f64)>,
    /// Near pairs of `Model::pair_flies` that move fast.
    fast: Vec<u32>,
    /// How far each of them was apart at least at the start of the step.
    fast_apart: Vec<f64>,
    /// Those of them whose contacts `forget_missed` dropped.
    missed: Vec<u32>,
    /// Do geoms of moving bases have a `way` from the last step?
    carried: bool,
    /// Velocities before the solver changed them, and as it sees them.
    start: (Vec<f64>, Vec<f64>),
    /// How far each geom of a free body goes, as far as that is known now.
    goes: Vec<f64>,
    /// The same in two parts: the way of the center of mass, and how much further turning takes any point of the geom.
    course: Vec<(V3, f64)>,
    /// Contacts that `find_sunk` found, and the best solution so far while a step is solved again.
    found: Vec<Contact>,
    best: Best,
    /// Where free bodies come to, and for which look at them that was found.
    landed: Vec<(u32, Landed)>,
    /// Where free bodies stop that would go through others, and their velocities there.
    cut: Vec<(usize, ([f64; 7], [f64; 6]))>,
    look: u32,
    old_contacts: Vec<Contact>,
    sleep: Sleep,
    /// Limits and dry friction of joints, and the numbers of their rows.
    limits: Vec<Row>,
    column: Vec<f64>,
    column_dof: Vec<u32>,
    /// Contacts as the solver sees them, and the numbers of their rows.
    touches: Vec<Touch>,
    packed: Vec<[f64; 4]>,
    packed_dof: Vec<u32>,
    /// Work space of `arrange`.
    blocks: Vec<Block>,
    levels: Vec<(u32, u32)>,
    next_level: Vec<u32>,
    /// For contacts that share bodies and normal: rows of the relative turning, and where the rows of the
    /// first contact are and its point.
    turn: Vec<[f64; 4]>,
    /// Velocities that moved the bodies out of each other in the last step, if any did.
    shift: Vec<f64>,
    shifted: bool,
    /// Is that because a body bounced within the step? See `take_back`.
    late: bool,
    /// Groups of trees, and sums over each: room for `weaken`.
    groups: Vec<u32>,
    sums: Vec<[f64; 2]>,
    /// Did `find_sunk` find a pair that is worth stopping?
    too_deep: bool,
    /// Was the last step solved more than once?
    again: bool,
    parts: Vec<Part>,
    anchor: (usize, V3),
    /// On each joint: dry friction, lower limit, upper limit.
    joint_held: Vec<[Held<1>; 3]>,
    /// Velocities as the solver sees them, see `solve_constraints`. Then their conjugate search
    /// direction, and before the current sweep.
    w: Vec<f64>,
    search_w: Vec<f64>,
    start_w: Vec<f64>,
    /// How fast each constraint moves: joint limits and dry friction, then three numbers for each
    /// contact. `influence` says how an impulse on one changes the speeds of all, one after the
    /// other, see `count_influence`.
    speeds: Vec<f64>,
    influence: Vec<f64>,
    dense_touch: Vec<[f64; 4]>,
    jump: Jump,
    newton: Newton,
    /// `q` and `v` of the last `forward`, and whether anything else changed since.
    seen: (Vec<f64>, Vec<f64>),
    stale: bool,
}

impl std::ops::Deref for Sim {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.tree
    }
}
impl std::ops::DerefMut for Sim {
    fn deref_mut(&mut self) -> &mut Tree {
        &mut self.tree
    }
}

/// Loose bodies that sleep (see `Model::sleep_speed`).
#[derive(Clone, Default)]
struct Sleep {
    /// By tree: is it asleep, for how many steps has it been slow, and did it fall asleep in this step, so that
    /// its place is not known yet?
    asleep: Vec<bool>,
    slow: Vec<u32>,
    /// Asleep, with its contacts put away: no more are looked for between two of these.
    settled: Vec<bool>,
    /// Is any asleep? Did any fall asleep since contacts were last looked for?
    any: bool,
    settling: bool,
    /// The impulses of these contacts in a step, added up by pair of bodies.
    pressed: Vec<(usize, usize, V3)>,
    /// Where each loose body sleeps: its seven coordinates.
    bed: Vec<[f64; 7]>,
    /// The six speeds of each loose body after the step before. Not numbers where that is not known.
    was: Vec<[f64; 6]>,
    /// By group of `hold`: does it press on something that never moves?
    based: Vec<bool>,
    /// The group of each tree if only the contacts that press count.
    hold: Vec<u32>,
    /// The contacts that sleepers had with each other and with what never moves, with their impulses.
    contacts: Vec<Contact>,
    /// The tree of each geom, and the loose body that each tree is. `NONE` where there is none.
    geom_tree: Vec<u32>,
    spin_of: Vec<u32>,
    /// How far each loose body reaches from its center of mass.
    reach: Vec<f64>,
    /// Room for groups of trees and for those that wake up.
    group: Vec<u32>,
    woken: Vec<bool>,
}

const NONE: u32 = u32::MAX;

/// A body that sleeps may gain at most this part of the speed that free fall would give it in a step.
const CALM: f64 = 0.01;

impl Sleep {
    fn new(model: &Model) -> Sleep {
        let tree = |body: usize| model.body_last_dof[body].map_or(NONE, |d| model.dof_tree[d]);
        let mut spin_of = vec![NONE; model.trees];
        let mut reach = vec![0.0f64; model.spins.len()];
        for (k, spin) in model.spins.iter().enumerate() {
            spin_of[model.dof_tree[model.joints[spin.joint].vadr] as usize] = k as u32;
        }
        // From the origin of the body, whose velocity the first three speeds are.
        for (g, flight) in model.geoms.iter().zip(&model.geom_flight) {
            if let Some((k, pose)) = flight {
                reach[*k] = reach[*k].max(pose.p.norm() + g.shape.bounding_radius());
            }
        }
        // Masses without shapes turn as well: no mass is further from an axis through its center than this.
        for (b, body) in model.bodies.iter().enumerate().filter(|(b, body)| model.spinning[*b] && body.mass > 0.0) {
            let (Some(d), mut at, mut to) = (model.body_last_dof[b], b, Pose::default()) else { continue };
            let k = spin_of[model.dof_tree[d] as usize];
            if k == NONE {
                continue;
            }
            let root = model.joints[model.spins[k as usize].joint].body;
            while at != root {
                to = model.bodies[at].local * to;
                at = model.bodies[at].parent;
            }
            let moments = body.inertia.c[0].x + body.inertia.c[1].y + body.inertia.c[2].z;
            reach[k as usize] = reach[k as usize].max(to.apply(body.com).norm() + (moments / body.mass).max(0.0).sqrt());
        }
        Sleep {
            asleep: vec![false; model.trees],
            settled: vec![false; model.trees],
            slow: vec![0; model.trees],
            bed: vec![[0.0; 7]; model.spins.len()],
            was: vec![[f64::NAN; 6]; model.spins.len()],
            based: Vec::new(),
            hold: Vec::new(),
            geom_tree: model.geoms.iter().map(|g| tree(g.body)).collect(),
            spin_of,
            reach,
            ..Sleep::default()
        }
    }

    /// Sleepers stay where they fell asleep, without any velocity. `place` returns a coordinate, after it has set
    /// it to a new value if there is one, and `stop` sets a velocity to zero.
    fn tuck_in(&mut self, model: &Model, mut place: impl FnMut(usize, Option<f64>) -> f64, mut stop: impl FnMut(usize)) {
        for (spin, bed) in model.spins.iter().zip(&self.bed) {
            let j = &model.joints[spin.joint];
            let t = model.dof_tree[j.vadr] as usize;
            if !self.asleep[t] {
                continue;
            }
            for (k, x) in bed.iter().enumerate() {
                place(j.qadr + k, Some(*x));
            }
            (j.vadr..j.vadr + 6).for_each(&mut stop);
        }
    }

    /// Does nothing happen between these geoms, as both sleep or never move, and are their contacts put away?
    #[inline(always)]
    fn dozes(&self, a: usize, b: usize) -> bool {
        let rests = |g: usize| self.geom_tree[g] == NONE || self.settled[self.geom_tree[g] as usize];
        rests(a) && rests(b)
    }

    /// Put away the contacts of those who just fell asleep, with other sleepers and with what never moves. They lie
    /// where these contacts were found and solved in their last step awake, so the contacts hold until they wake,
    /// and what they pressed with then is what they are said to press with while they sleep.
    fn settle_in(&mut self, solved: &[Contact], model: &Model) {
        let (asleep, settled, tree) = (&self.asleep, &self.settled, &self.geom_tree);
        let lies = |c: &Contact| [c.geom_a, c.geom_b].iter().all(|&g| tree[g] == NONE || asleep[tree[g] as usize]);
        let new = |c: &Contact| [c.geom_a, c.geom_b].iter().any(|&g| tree[g] != NONE && !settled[tree[g] as usize]);
        for c in solved.iter().filter(|c| lies(c) && new(c)) {
            self.contacts.push(*c);
            if c.impulse[0] > 0.0 {
                let (t1, t2) = c.n.tangents();
                let p = c.n * c.impulse[0] + t1 * c.impulse[1] + t2 * c.impulse[2];
                let (a, b) = (model.geoms[c.geom_a].body, model.geoms[c.geom_b].body);
                match self.pressed.iter_mut().find(|t| (t.0, t.1) == (a, b)) {
                    Some(t) => t.2 += p,
                    None => self.pressed.push((a, b, p)),
                }
            }
        }
        self.settled.copy_from_slice(&self.asleep);
        self.settling = false;
    }

    /// Nobody sleeps, and nothing is known of what sleepers touched.
    fn forget(&mut self) {
        self.asleep.fill(false);
        self.settled.fill(false);
        self.slow.fill(0);
        self.was.fill([f64::NAN; 6]);
        (self.any, self.settling) = (false, false);
        self.contacts.clear();
        self.pressed.clear();
    }

    /// Mark the sleepers in `woken` that these contacts reach. Is there any?
    fn touched(&mut self, contacts: &[Contact]) -> bool {
        self.woken.clear();
        self.woken.resize(self.asleep.len(), false);
        let mut any = false;
        for c in contacts {
            for t in [c.geom_a, c.geom_b].map(|g| self.geom_tree[g]) {
                if t != NONE && self.asleep[t as usize] {
                    self.woken[t as usize] = true;
                    any = true;
                }
            }
        }
        any
    }

    /// Wake the trees marked in `woken` and all sleepers that lie with them, through any number of others. Their
    /// contacts go to `to`, which is kept in the order of pairs.
    fn wake(&mut self, to: &mut Vec<Contact>) {
        let (woken, tree) = (&mut self.woken, &self.geom_tree);
        let wakes = |woken: &[bool], g: usize| tree[g] != NONE && woken[tree[g] as usize];
        loop {
            let mut more = false;
            for c in &self.contacts {
                if wakes(woken, c.geom_a) != wakes(woken, c.geom_b) {
                    for g in [c.geom_a, c.geom_b] {
                        if tree[g] != NONE && !woken[tree[g] as usize] {
                            woken[tree[g] as usize] = true;
                            more = true;
                        }
                    }
                }
            }
            if !more {
                break;
            }
        }
        let before = to.len();
        to.extend(self.contacts.iter().filter(|c| wakes(woken, c.geom_a) || wakes(woken, c.geom_b)));
        self.contacts.retain(|c| !(wakes(woken, c.geom_a) || wakes(woken, c.geom_b)));
        if to.len() > before {
            to.sort_by_key(|c| (c.geom_a, c.geom_b));
        }
        for t in (0..woken.len()).filter(|&t| woken[t]) {
            (self.asleep[t], self.settled[t], self.slow[t]) = (false, false, 0);
        }
        self.any = self.asleep.contains(&true);
    }

    /// Those marked in `woken` press as the solver says again.
    fn lift(&mut self, model: &Model) {
        let woken = &self.woken;
        let wakes = |b: usize| model.body_last_dof[b].is_some_and(|d| woken[model.dof_tree[d] as usize]);
        self.pressed.retain(|&(a, b, _)| !(wakes(a) || wakes(b)));
    }
}

/// One contact in the solver: a normal and two tangents. The fourth lanes are padding, so that
/// vector units fit.
#[derive(Clone, Copy)]
struct Touch {
    /// First entry in `packed`, and their number.
    at: usize,
    len: usize,
    friction: f64,
    lambda: [f64; 4],
    /// Desired velocities.
    target: [f64; 4],
    /// Velocity change per impulse, and its inverse.
    diag: [f64; 4],
    inv_diag: [f64; 4],
    /// One such inverse for both tangents, for the direction that gives way most.
    slide: f64,
    /// Effect of the normal impulse on the two tangent velocities.
    cross: [f64; 2],
    /// What the last sweep added to `lambda`, and the conjugate search direction.
    step: [f64; 4],
    search: [f64; 4],
}

#[inline(always)]
fn madd(a: f64, b: f64, c: f64) -> f64 {
    Real::madd(a, b, c)
}

impl Touch {
    /// Set the impulses that are right at this speed, as if the contact were alone. Returns what
    /// was added to the old ones.
    #[inline(always)]
    fn update(&mut self, speed: [f64; 4]) -> [f64; 4] {
        let mut normal = (self.lambda[0] + (self.target[0] - speed[0]) * self.inv_diag[0]).max(0.0);
        let dn = normal - self.lambda[0];
        // Friction: solve both tangents, then project onto the cone.
        let mut t1 = self.lambda[1] + (self.target[1] - speed[1] - self.cross[0] * dn) * self.inv_diag[1];
        let mut t2 = self.lambda[2] + (self.target[2] - speed[2] - self.cross[1] * dn) * self.inv_diag[2];
        let (square, max) = (t1 * t1 + t2 * t2, self.friction * normal);
        if square > max * max {
            // It slides. Friction then acts against the velocity, so both tangents need the same
            // scale: with their own, the direction would depend on where the tangents point.
            let k = self.slide;
            let tangents = |normal: f64| {
                let dn = normal - self.lambda[0];
                let t1 = self.lambda[1] + (self.target[1] - speed[1] - self.cross[0] * dn) * k;
                let t2 = self.lambda[2] + (self.target[2] - speed[2] - self.cross[1] * dn) * k;
                (t1, t2, t1 * t1 + t2 * t2)
            };
            let mut square;
            (t1, t2, square) = tangents(normal);
            // Friction grows with the normal impulse, and also acts along the normal: it presses the foot of
            // a leaning leg into the ground, or lifts it. If it lifts more than the normal impulse itself, the
            // two chase each other forever, even for a single contact. So where it lifts by at least half
            // as much, look for the normal impulse with the friction that comes with it.
            if square > 0.0 && self.inv_diag[0] > 0.0 {
                let along = (self.cross[0] * t1 + self.cross[1] * t2) / square.sqrt();
                let felt = self.diag[0] + self.friction * along;
                if felt > 1.5 * self.diag[0] {
                    let had = self.diag[0] * self.lambda[0] + self.cross[0] * self.lambda[1] + self.cross[1] * self.lambda[2];
                    normal = ((self.target[0] - speed[0] + had) / felt).max(0.0);
                    (t1, t2, square) = tangents(normal);
                }
            }
            let max = self.friction * normal;
            let s = if square > max * max { max / square.sqrt() } else { 1.0 };
            t1 *= s;
            t2 *= s;
        }
        self.step = [normal - self.lambda[0], t1 - self.lambda[1], t2 - self.lambda[2], 0.0];
        self.lambda = [normal, t1, t2, 0.0];
        self.step
    }
    /// Is the friction of this pushing contact at its limit?
    #[inline(always)]
    fn slides(&self) -> bool {
        let (size, max) = (self.lambda[1].powi(2) + self.lambda[2].powi(2), self.friction * self.lambda[0]);
        size >= max * max * (1.0 - 1e-9)
    }
    /// Add the energy that the change `d` of the impulses moved, and note the largest change of a
    /// speed (m/s).
    #[inline(always)]
    fn count(&self, d: [f64; 4], energy: &mut f64, change: &mut f64) {
        for k in 0..3 {
            let speed = d[k] * self.diag[k];
            *energy += d[k] * speed;
            *change = change.max(speed.abs());
        }
    }
    /// Velocity along the normal and the tangents.
    #[inline(always)]
    fn velocity(&self, packed: &[[f64; 4]], dofs: &[u32], w: &[f64]) -> [f64; 4] {
        let (packed, dofs) = (&packed[self.at..self.at + self.len], &dofs[self.at..self.at + self.len]);
        // Two sums side by side, as each addition has to wait for the one before.
        let mut sum = [[0.0; 4]; 2];
        let half = self.len / 2;
        let ((p0, p1), (d0, d1)) = (packed.split_at(half), dofs.split_at(half));
        for ((a, &i), (b, &j)) in p0.iter().zip(d0).zip(p1.iter().zip(d1)) {
            let (x, y) = (w[i as usize], w[j as usize]);
            for k in 0..4 {
                sum[0][k] = madd(a[k], x, sum[0][k]);
                sum[1][k] = madd(b[k], y, sum[1][k]);
            }
        }
        if self.len % 2 == 1 {
            let (a, x) = (packed[self.len - 1], w[dofs[self.len - 1] as usize]);
            for k in 0..4 {
                sum[0][k] = madd(a[k], x, sum[0][k]);
            }
        }
        std::array::from_fn(|k| sum[0][k] + sum[1][k])
    }
    /// Apply three impulses to the velocities.
    #[inline(always)]
    fn push(&self, d: [f64; 4], packed: &[[f64; 4]], dofs: &[u32], w: &mut [f64]) {
        let range = self.at..self.at + self.len;
        for (p, &i) in packed[range.clone()].iter().zip(&dofs[range]) {
            let w = &mut w[i as usize];
            *w = madd(p[0], d[0], madd(p[1], d[1], madd(p[2], d[2], *w)));
        }
    }
}

/// What `part` knows of one contact or joint limit.
#[derive(Clone, Copy, Default)]
struct Part {
    /// Speed at which it still has to open. If negative, it may close as fast.
    need: f64,
    lambda: f64,
    step: f64,
    search: f64,
}

/// Speed at which a gap has to open. It may close completely in this step, but where bodies sank into
/// each other they are pushed out gently.
fn apart(gap: f64, dt: f64) -> f64 {
    if gap >= 0.0 { -gap / dt } else { (ERP * (-gap - SLOP).max(0.0) / dt).min(MAX_PUSH) }
}

/// The rows of a contact between loose bodies, for `sweep_blocks`. Each body has six coordinates in a row,
/// so its velocities are three pairs that go in and out of vector registers whole.
#[derive(Clone, Copy)]
struct Block {
    /// By body, direction, and pair of coordinates.
    rows: [[[[f64; 2]; 3]; 3]; 2],
    /// First coordinate of each body.
    at: [u32; 2],
    /// Number of bodies that move. 0 for all other contacts, which `Touch` knows how to solve.
    bodies: u32,
    touch: u32,
}

impl Block {
    fn new(touch: u32, packed: &[[f64; 4]], dofs: &[u32], tree: &[u32]) -> Block {
        let mut b = Block { rows: [[[[0.0; 2]; 3]; 3]; 2], at: [0; 2], bodies: 0, touch };
        // Six coordinates in a row, of one tree: then they stay in a row in any order of the trees.
        let loose = |d: &[u32]| d.iter().zip(d[0]..).all(|(a, b)| *a == b) && tree[d[0] as usize] == tree[d[5] as usize];
        if !matches!(dofs.len(), 6 | 12) || !dofs.chunks_exact(6).all(loose) {
            return b;
        }
        for (body, (rows, dofs)) in packed.chunks_exact(6).zip(dofs.chunks_exact(6)).enumerate() {
            b.at[body] = dofs[0];
            b.rows[body] = std::array::from_fn(|k| std::array::from_fn(|i| [rows[2 * i][k], rows[2 * i + 1][k]]));
            b.bodies += 1;
        }
        b
    }

    /// Add J^T K J to the lower triangle of the matrix of `newton_steps`, for the stiffness K of the normal
    /// and the tangents. What it adds above the diagonal means nothing.
    #[inline(never)]
    fn stiffen(&self, &[kn, k11, k12, k22]: &[f64; 4], place: &[u32], n: usize, h: &mut [f64]) {
        let bodies = self.bodies as usize;
        let at: [usize; 2] = self.at.map(|d| place[d as usize] as usize);
        for a in 0..bodies {
            let r = &self.rows[a];
            for i in 0..6 {
                let p = [r[0][i / 2][i % 2], r[1][i / 2][i % 2], r[2][i / 2][i % 2]];
                let y = [kn * p[0], k11 * p[1] + k12 * p[2], k12 * p[1] + k22 * p[2]];
                let row = &mut h[(at[a] + i) * n..][..n];
                for b in 0..bodies {
                    if at[b] > at[a] {
                        continue;
                    }
                    let (h, q): (&mut [f64; 6], _) = ((&mut row[at[b]..at[b] + 6]).try_into().unwrap(), &self.rows[b]);
                    for j in 0..3 {
                        for l in 0..2 {
                            let h = &mut h[2 * j + l];
                            *h = madd(y[0], q[0][j][l], madd(y[1], q[1][j][l], madd(y[2], q[2][j][l], *h)));
                        }
                    }
                }
            }
        }
    }

    /// Set the impulses of the contact and return what was added to them.
    #[inline(always)]
    fn sweep<const BODIES: usize>(&self, t: &mut Touch, w: &mut [f64]) -> [f64; 4] {
        let add = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| [madd(a[0], b[0], c[0]), madd(a[1], b[1], c[1])];
        let of: [[[f64; 2]; 3]; BODIES] = std::array::from_fn(|b| {
            let w: &[f64; 6] = w[self.at[b] as usize..][..6].try_into().unwrap();
            [[w[0], w[1]], [w[2], w[3]], [w[4], w[5]]]
        });
        let mut speed = [0.0; 4];
        for (k, speed) in speed[..3].iter_mut().enumerate() {
            let sums: [[f64; 2]; BODIES] = std::array::from_fn(|b| {
                let (r, w) = (&self.rows[b][k], &of[b]);
                add(r[2], w[2], add(r[1], w[1], [r[0][0] * w[0][0], r[0][1] * w[0][1]]))
            });
            let sum = sums[1..].iter().fold(sums[0], |s, x| [s[0] + x[0], s[1] + x[1]]);
            *speed = sum[0] + sum[1];
        }
        let d = t.update(speed);
        if d != [0.0; 4] {
            for b in 0..BODIES {
                let w: &mut [f64; 6] = (&mut w[self.at[b] as usize..][..6]).try_into().unwrap();
                let r = &self.rows[b];
                for i in 0..3 {
                    let x = add(r[0][i], [d[0]; 2], add(r[1][i], [d[1]; 2], add(r[2][i], [d[2]; 2], of[b][i])));
                    (w[2 * i], w[2 * i + 1]) = (x[0], x[1]);
                }
            }
        }
        d
    }
}

/// Work space of `jump`.
#[derive(Clone, Default)]
struct Jump {
    /// The unknown impulses, by number of their constraint.
    rows: Vec<usize>,
    /// Linear equations for their changes: coefficients, right side.
    a: Vec<f64>,
    step: Vec<f64>,
    /// Impulses of contacts and limits, and speeds, before the last jump.
    old: (Vec<[f64; 4]>, Vec<f64>, Vec<f64>),
}

impl Jump {
    fn save(&mut self, touches: &[Touch], limits: &[Row], speeds: &[f64]) {
        let (a, b, c) = &mut self.old;
        a.clear();
        a.extend(touches.iter().map(|t| t.lambda));
        b.clear();
        b.extend(limits.iter().map(|r| r.lambda));
        c.clear();
        c.extend_from_slice(speeds);
    }
    fn restore(&self, touches: &mut [Touch], limits: &mut [Row], speeds: &mut [f64]) {
        let (a, b, c) = &self.old;
        touches.iter_mut().zip(a).for_each(|(t, a)| t.lambda = *a);
        limits.iter_mut().zip(b).for_each(|(r, b)| r.lambda = *b);
        speeds.copy_from_slice(c);
    }
}

/// Work space of the Newton steps of the contact solver.
#[derive(Clone, Default)]
struct Newton {
    order: Order,
    /// Time steps to go without, and how many the last failure cost.
    rest: u32,
    failed: u32,
    /// Lower triangle by rows; row `i` starts to be nonzero at column `first[i]`.
    h: Vec<f64>,
    first: Vec<usize>,
    /// Force and stiffness of the springs of contacts and limits.
    springs: Vec<[f64; 4]>,
    limit_springs: Vec<f64>,
    stiff: Vec<[f64; 4]>,
    /// Impulses on the way. They may pull, and leave the friction cones.
    trial: Vec<[f64; 4]>,
    limit_trial: Vec<f64>,
    /// Velocities on the way, before, and the step.
    x: Vec<f64>,
    old: Vec<f64>,
    /// Impulses before.
    kept: Vec<[f64; 4]>,
    kept_limits: Vec<f64>,
    d: Vec<f64>,
    /// Speeds of contacts and limits at `x`, and their change along `d`.
    speed: Vec<([f64; 4], [f64; 4])>,
    limit_speed: Vec<(f64, f64)>,
}

/// A joint limit or dry friction in the solver.
#[derive(Clone, Copy)]
struct Row {
    /// First entry in `column`, and their number.
    at: usize,
    len: usize,
    /// Direction in which it pushes.
    sign: f64,
    diag: f64,
    inv_diag: f64,
    /// Desired velocity.
    target: f64,
    lambda: f64,
    held: Held<1>,
    /// Dry friction pushes either way, up to this impulse. 0 for limits: those only push.
    bound: f64,
    step: f64,
    search: f64,
    /// Where `joint_held` keeps its impulse.
    joint: usize,
    kind: usize,
    /// Its place in `Model::dry`.
    known: Option<usize>,
}

fn is_round(s: &Shape) -> bool {
    matches!(s, Shape::Sphere { .. } | Shape::Capsule { .. })
}

impl Sim {
    pub fn new(model: Arc<Model>) -> Sim {
        assert!(!model.body_joints.is_empty(), "call Model::finalize before simulating");
        let (nb, nv) = (model.bodies.len(), model.nv);
        let mut sim = Sim {
            time: 0.0,
            tree: Tree::new(&model),
            glide: vec![(V3::ZERO, V3::ZERO); nb],
            glide_next: vec![(V3::ZERO, V3::ZERO); nb],
            surge: vec![(V3::ZERO, V3::ZERO); nb],
            struck: vec![],
            work: vec![],
            pushed: vec![],
            jolted: vec![],
            gliding: false,
            contacts: vec![],
            near: vec![],
            hits: vec![],
            bounces: vec![],
            fast: vec![],
            fast_apart: vec![],
            missed: vec![],
            carried: false,
            start: (vec![], vec![]),
            goes: vec![0.0; model.geoms.len()],
            course: vec![(V3::ZERO, 0.0); model.geoms.len()],
            found: vec![],
            best: Best::default(),
            landed: vec![Default::default(); model.spins.len()],
            cut: vec![],
            look: 0,
            old_contacts: vec![],
            sleep: Sleep::new(&model),
            limits: vec![],
            column: vec![],
            column_dof: vec![],
            touches: vec![],
            packed: vec![],
            blocks: Vec::new(),
            levels: Vec::new(),
            next_level: Vec::new(),
            packed_dof: vec![],
            turn: vec![],
            parts: Vec::new(),
            shift: vec![],
            groups: vec![],
            sums: vec![],
            too_deep: false,
            shifted: false,
            late: false,
            again: false,
            anchor: (0, V3::ZERO),
            joint_held: vec![Default::default(); model.joints.len()],
            w: vec![0.0; nv],
            search_w: vec![0.0; nv],
            start_w: vec![0.0; nv],
            speeds: vec![],
            influence: vec![],
            dense_touch: vec![],
            jump: Jump::default(),
            newton: Newton::default(),
            seen: (vec![], vec![]),
            stale: true,
            model,
        };
        sim.reset();
        sim
    }

    /// The model, without holding a borrow of `self`. Cloning the Arc instead would make all
    /// threads fight over its reference count in every step.
    fn shared_model<'a>(&self) -> &'a Model {
        // SAFETY: private, and callers do not replace `self.model` while they use the result, so
        // the Arc keeps the model alive. A Model behind an Arc is never changed.
        unsafe { &*Arc::as_ptr(&self.model) }
    }

    /// Return to the model's default configuration at rest.
    pub fn reset(&mut self) {
        let model = self.shared_model();
        self.time = 0.0;
        self.tree.q.fill(0.0);
        self.tree.v.fill(0.0);
        self.tree.ctrl.fill(0.0);
        self.tree.qfrc.fill(0.0);
        self.tree.xfrc.fill((V3::ZERO, V3::ZERO));
        self.contacts.clear();
        self.sleep.forget();
        self.joint_held.fill(Default::default());
        (self.newton.rest, self.newton.failed) = (0, 0);
        for (own, b) in self.tree.local.iter_mut().zip(&model.bodies) {
            *own = b.local;
        }
        for x in [&mut self.glide, &mut self.glide_next, &mut self.surge] {
            x.fill((V3::ZERO, V3::ZERO));
        }
        (self.gliding, self.carried) = (false, false);
        self.tree.way.fill(0.0);
        self.goes.fill(0.0);
        self.course.fill((V3::ZERO, 0.0));
        for j in &model.joints {
            if j.kind == JointKind::Free {
                let local = model.bodies[j.body].local;
                self.set_free(j, local);
            }
        }
        self.forward();
    }

    fn set_free(&mut self, j: &Joint, pose: Pose) {
        let (p, q) = (pose.p, pose.q);
        self.tree.q[j.qadr..j.qadr + 7].copy_from_slice(&[p.x, p.y, p.z, q.w, q.v.x, q.v.y, q.v.z]);
    }

    /// Place a free body. Call `forward` afterwards to refresh derived poses.
    pub fn set_free_pose(&mut self, joint: usize, pose: Pose) {
        let j = self.model.joints[joint];
        assert!(j.kind == JointKind::Free, "joint {joint} is not free");
        self.set_free(&j, pose);
    }

    /// Move a body that has no joints and is attached to the world, along with everything
    /// attached to it, until the next `reset`. Call `forward` afterwards.
    pub fn place(&mut self, body: usize, pose: Pose) {
        assert!(self.model.stands_still(body), "body {body} is not a still body of the world");
        self.tree.local[body] = pose;
        self.stale = true;
        // What lay on it may lie in the air now.
        self.wake_all();
    }

    /// Move a still body (see `place`) with this velocity of its origin and angular velocity,
    /// both in the world frame, until changed. Nothing it touches or carries slows it down.
    pub fn glide(&mut self, body: usize, linear: V3, angular: V3) {
        assert!(self.model.stands_still(body), "body {body} is not a still body of the world");
        self.glide_next[body] = (linear, angular);
        self.gliding |= self.glide_next[body] != (V3::ZERO, V3::ZERO);
        if self.gliding {
            self.wake_all();
        }
    }

    /// Velocity that the point `p` of `body` has from the moving base it is attached to: its mean
    /// over the coming step, so that turning bases do not fling their load outward.
    fn base_velocity(&self, body: usize, p: V3) -> V3 {
        if body == WORLD {
            return V3::ZERO;
        }
        let root = self.model.root_of(body);
        let (linear, angular) = self.glide[root];
        if angular == V3::ZERO {
            return linear;
        }
        let (r, dt) = (p - self.tree.pose[root].p, self.model.dt);
        linear + (Quat::from_rotvec(angular * dt).rotate(r) - r) * (1.0 / dt)
    }

    /// Velocities of a geom of a moving base.
    fn base_twist(&self, geom: usize) -> Sv {
        let body = self.model.geoms[geom].body;
        if self.is_link(geom) {
            return self.tree.twists[body];
        }
        if !self.gliding || body == WORLD {
            return Sv::default();
        }
        let root = self.model.root_of(body);
        let (linear, angular) = self.glide[root];
        Sv { a: angular, l: linear - angular.cross(self.tree.pose[root].p) }
    }

    /// Pose of a geom of the world or a moving base after the part `t` of the step.
    fn carried_pose(&self, geom: usize, t: f64) -> Pose {
        let (body, at) = (self.model.geoms[geom].body, self.tree.geom_pose[geom]);
        if self.is_link(geom) {
            return self.along_arc(body, at, t);
        }
        if !self.gliding || body == WORLD {
            return at;
        }
        let root = self.model.root_of(body);
        let (linear, angular) = self.glide[root];
        let (from, dt) = (self.tree.pose[root].p, self.model.dt * t);
        let turn = Quat::from_rotvec(angular * dt);
        Pose { p: from + linear * dt + turn.rotate(at.p - from), q: turn * at.q }
    }

    /// Is this geom on a body with joints, but not loose?
    fn is_link(&self, geom: usize) -> bool {
        self.model.geom_flight[geom].is_none() && !self.model.chain(self.model.geoms[geom].body).is_empty()
    }

    /// Velocities of the bodies on joints as the solver left them. See `Tree::find_twists`.
    fn find_twists(&mut self) {
        let model = self.shared_model();
        if !self.gliding {
            return self.tree.find_twists(model, |_, _| Sv::default());
        }
        let (glide, pose) = (&self.glide, self.tree.pose.clone());
        self.tree.find_twists(model, |b, _| {
            let (linear, angular) = glide[model.root_of(b)];
            Sv { a: angular, l: linear - angular.cross(pose[model.root_of(b)].p) }
        });
    }

    /// The motion of a body on joints over a step, as if its velocities stayed the same: it turns about an axis and goes
    /// along it. That is exact for a single joint, and good to second order for a chain of them. Returns a point of the
    /// axis, and the way and the turn in a whole step.
    fn screw(&self, body: usize, near: V3) -> (V3, V3, V3) {
        let (Sv { a: w, l }, dt) = (self.tree.twists[body], self.model.dt);
        let square = w.dot(w);
        if square * dt * dt < 1e-18 {
            return (near, self.tree.twists[body].velocity_at(near) * dt, V3::ZERO);
        }
        (w.cross(l) * (1.0 / square), w * (w.dot(l) / square * dt), w * dt)
    }

    /// Where a pose comes to that moves with a body on joints for the part `t` of the step.
    fn along_arc(&self, body: usize, pose: Pose, t: f64) -> Pose {
        let (center, way, turn) = self.screw(body, pose.p);
        let q = Quat::from_rotvec(turn * t);
        Pose { p: center + way * t + q.rotate(pose.p - center), q: q * pose.q }
    }

    /// Velocity of a point of a geom that is not loose: of a base as contacts feel it, or of a body on joints.
    fn point_velocity(&self, geom: usize, p: V3) -> V3 {
        if self.is_link(geom) { self.tree.twists[self.model.geoms[geom].body].velocity_at(p) } else { self.base_velocity(self.model.geoms[geom].body, p) }
    }

    /// Where a pose comes to that a geom carries along from the part `from` of the step to the part `to`: one of a moving
    /// base or of a body on joints.
    fn carry(&self, geom: usize, pose: Pose, from: f64, to: f64) -> Pose {
        let body = self.model.geoms[geom].body;
        if self.is_link(geom) {
            return self.along_arc(body, pose, to - from);
        }
        let root = self.model.root_of(body);
        let (linear, angular) = self.glide[root];
        let (at, dt) = (self.tree.pose[root].p, self.model.dt);
        let turn = Quat::from_rotvec(angular * (dt * (to - from)));
        Pose { p: at + linear * (dt * to) + turn.rotate(pose.p - at - linear * (dt * from)), q: turn * pose.q }
    }

    /// Carry moving bases along for `dt`.
    fn advance_bases(&mut self, dt: f64) {
        if self.gliding {
            for (pose, (linear, angular)) in self.tree.local.iter_mut().zip(&self.glide) {
                pose.p += *linear * dt;
                if *angular != V3::ZERO {
                    pose.q = (Quat::from_rotvec(*angular * dt) * pose.q).normalized();
                }
            }
        }
    }

    pub fn joint_q(&self, joint: usize) -> f64 {
        self.tree.q[self.model.joints[joint].qadr]
    }
    pub fn joint_v(&self, joint: usize) -> f64 {
        self.tree.v[self.model.joints[joint].vadr]
    }
    pub fn angular_velocity(&self, body: usize) -> V3 {
        self.tree.body_v[body].a
    }
    /// World velocity of a world point attached to `body`.
    pub fn velocity_at(&self, body: usize, p: V3) -> V3 {
        self.tree.body_v[body].velocity_at(p)
    }

    /// Recompute poses and body velocities from `q` and `v`.
    pub fn forward(&mut self) {
        // Whoever changed positions or velocities by hand ends the sleep of all.
        if self.model.sleep_speed > 0.0 && (self.tree.q != self.seen.0 || self.tree.v != self.seen.1) {
            self.wake_all();
        }
        self.refresh();
    }

    fn refresh(&mut self) {
        let bases = self.gliding.then_some((&self.glide[..], &self.surge[..]));
        self.tree.forward(&self.model, bases);
        self.seen.0.clone_from(&self.tree.q);
        self.seen.1.clone_from(&self.tree.v);
        self.stale = false;
    }

    pub fn step(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        // A new velocity of a moving base is reached within this step, by steady acceleration.
        let steady = !self.gliding || self.glide == self.glide_next;
        if !steady {
            for (a, (new, old)) in self.surge.iter_mut().zip(self.glide_next.iter().zip(&self.glide)) {
                *a = ((new.0 - old.0) * (1.0 / dt), (new.1 - old.1) * (1.0 / dt));
            }
        }
        self.rouse();
        // The last step ended with this, so it is needed only after a change from outside.
        if self.stale || self.gliding || self.tree.q != self.seen.0 || self.tree.v != self.seen.1 {
            self.refresh();
        }
        if model.integrator == Integrator::Rk4 && steady {
            let limits = self.near_limit();
            // `detect` asks how far free bodies fly in this step.
            let v = model.any_fast().then(|| self.tree.v.clone());
            if v.is_some() {
                self.tree.predict(model, false);
            }
            self.look_around();
            self.detect();
            let alone = !limits && self.contacts.is_empty() && !self.meets_fast();
            if let Some(v) = v {
                self.tree.v = v;
            }
            if alone && self.step_rk4() {
                self.joint_held.fill(Default::default());
                return;
            }
        }
        // The mean velocity used there would lag behind a turning base.
        let turning = self.gliding && self.glide.iter().any(|g| g.1 != V3::ZERO);
        let start = (model.integrator == Integrator::Rk4 && steady && !turning).then(|| self.tree.v.clone());
        self.tree.carried.clear();
        self.jolted.clear();
        if self.gliding {
            self.tree.carried.resize(model.trees, false);
            self.jolted.resize(model.trees, false);
            let still = (V3::ZERO, V3::ZERO);
            for b in 1..model.bodies.len() {
                if let Some(d) = model.body_last_dof[b] {
                    let root = model.root_of(b);
                    self.tree.carried[model.tree_of(d)] |= self.glide[root] != still || self.glide_next[root] != still;
                    self.jolted[model.tree_of(d)] |= self.glide[root] != self.glide_next[root];
                }
            }
        }
        self.tree.predict(model, model.integrator == Integrator::SemiImplicit);
        if !steady {
            self.glide.copy_from_slice(&self.glide_next);
            self.surge.fill((V3::ZERO, V3::ZERO));
            self.gliding = self.glide.iter().any(|g| *g != (V3::ZERO, V3::ZERO));
            // `predict` did not know the new velocities of bases.
            if !model.links.is_empty() && self.jolted.contains(&true) {
                self.find_twists();
                for &(g, radius) in &model.links {
                    self.tree.way[g] = self.tree.link_course(model, g, radius).0;
                }
            }
        }

        self.look_around();
        self.detect();
        if self.needs_solver() {
            self.tree.prepare(model);
            self.settle(|_| ());
        } else {
            self.work.clear();
            self.shifted = false;
            self.again = false;
            self.touches.clear();
            self.limits.clear();
            self.joint_held.fill(Default::default());
        }
        self.nod();
        // Where forces are nearly constant over the step, the mean velocity makes the position second-order accurate.
        let start = start.filter(|v0| !self.again && self.is_smooth(v0, &self.tree.v));
        self.tree.land(model, start.as_deref());
        self.cut_flights();
        if self.shifted {
            self.shift_bodies();
        }
        if !self.struck.is_empty() {
            self.keep_struck();
        }
        if self.sleep.any {
            let (q, v) = (&mut self.tree.q, &mut self.tree.v);
            self.sleep.tuck_in(model, |k, x| x.map_or(q[k], |x| std::mem::replace(&mut q[k], x)), |k| v[k] = 0.0);
        }
        self.advance_bases(dt);
        self.time += dt;
        self.refresh();
        self.tree.restore_flight(model, u32::MAX);
        self.seen.1.clone_from(&self.tree.v);
        let push = (self.tree.budgeting && self.shifted).then(|| self.shift.iter().map(|x| x * dt).collect());
        if self.tree.budgeting && self.tree.limit(model, |t| self.work.get(t).copied().unwrap_or(0.0), push) {
            self.refresh();
        }
    }

    /// Wake sleepers after a change from outside: all of them if positions or velocities were written or a base
    /// moves, and those that a force acts on, with all that lie with them.
    fn rouse(&mut self) {
        let model = self.shared_model();
        if !(model.sleep_speed > 0.0) {
            return;
        }
        // Also while nobody sleeps: the time that a body has been still for ends here.
        if self.stale || self.gliding || self.tree.q != self.seen.0 || self.tree.v != self.seen.1 {
            return self.wake_all();
        }
        if !self.sleep.any {
            return;
        }
        self.sleep.woken.clear();
        self.sleep.woken.resize(model.trees, false);
        let mut any = false;
        for t in self.forced().filter(|&t| self.sleep.asleep[t]).collect::<Vec<_>>() {
            self.sleep.woken[t] = true;
            any = true;
        }
        if any {
            self.sleep.wake(&mut self.contacts);
            self.sleep.lift(&model);
        }
    }

    fn wake_all(&mut self) {
        // Whatever made this necessary may have taken away what the others lay on as well, and the speeds of the
        // last step say nothing about what was written since.
        self.sleep.slow.fill(0);
        self.sleep.was.fill([f64::NAN; 6]);
        if self.sleep.any {
            self.sleep.woken.clear();
            self.sleep.woken.extend_from_slice(&self.sleep.asleep);
            self.sleep.wake(&mut self.contacts);
            self.sleep.pressed.clear();
        }
    }

    /// The trees that a force from outside acts on.
    fn forced(&self) -> impl Iterator<Item = usize> + '_ {
        let model = &*self.model;
        let pushed = self.tree.xfrc.iter().enumerate().filter(|(_, f)| **f != (V3::ZERO, V3::ZERO));
        let by_body = pushed.filter_map(|(b, _)| model.body_last_dof[b].map(|d| model.dof_tree[d] as usize));
        by_body.chain(self.tree.qfrc.iter().enumerate().filter(|(_, f)| **f != 0.0).map(|(d, _)| model.dof_tree[d] as usize))
    }

    /// Let loose bodies fall asleep that have been slow for long enough, if all that they touch are as well. Then
    /// nothing can change for any of them until something comes from outside. Called with the velocities of
    /// the end of a step and its contacts.
    fn nod(&mut self) {
        let model = self.shared_model();
        if !(model.sleep_speed > 0.0) || model.integrator != Integrator::SemiImplicit {
            return;
        }
        if self.gliding {
            // Nobody counts as still next to a base that moves, and not for the time before it either.
            self.sleep.was.fill([f64::NAN; 6]);
            return self.sleep.slow.fill(0);
        }
        let steps = ((model.sleep_time / model.dt).ceil() as u32).max(1);
        // The change of speed in a step that free fall gives, and the part of it that rest allows.
        let fall = model.gravity.norm() * model.dt;
        let calm = if fall > 0.0 { CALM * fall } else { f64::INFINITY };
        let sleep = &mut self.sleep;
        let mut ready = false;
        for (k, (spin, reach)) in model.spins.iter().zip(&sleep.reach).enumerate() {
            let at = model.joints[spin.joint].vadr;
            let (t, v) = (model.dof_tree[at] as usize, &self.tree.v[at..at + 6]);
            if sleep.asleep[t] {
                sleep.was[k] = [0.0; 6];
                continue;
            }
            // What is moved out of another body goes on without any velocity.
            let u: [f64; 6] = std::array::from_fn(|k| if self.shifted { v[k] + self.shift[at + k] } else { v[k] });
            let d: [f64; 6] = std::array::from_fn(|i| u[i] - sleep.was[k][i]);
            sleep.was[k] = u;
            let size = |u: &[f64; 6]| v3(u[0], u[1], u[2]).norm() + v3(u[3], u[4], u[5]).norm() * reach;
            // Still is what is slow and would be slow yet after the time to wait, if it went on gaining speed as in
            // this step: what has just lost its support is slow, but falls. Nor is anything still that gains a
            // hundredth of the speed of free fall, however slow that is: in weak gravity, or with long steps and a
            // high limit, what falls, what a contact brakes before it touches, and what slides down a smooth wall
            // are all slow. Not a number is not still.
            let still = size(&u) + size(&d) * steps as f64 <= model.sleep_speed && size(&d) <= calm;
            sleep.slow[t] = if still { sleep.slow[t].saturating_add(1) } else { 0 };
        }
        // Nor is anything still that a force from outside holds or pushes.
        for (b, _) in self.tree.xfrc.iter().enumerate().filter(|(_, f)| **f != (V3::ZERO, V3::ZERO)) {
            if let Some(d) = model.body_last_dof[b] {
                sleep.slow[model.dof_tree[d] as usize] = 0;
            }
        }
        for (d, _) in self.tree.qfrc.iter().enumerate().filter(|(_, f)| **f != 0.0) {
            sleep.slow[model.dof_tree[d] as usize] = 0;
        }
        for (t, slow) in sleep.slow.iter().enumerate() {
            ready |= *slow >= steps && !sleep.asleep[t];
        }
        if !ready {
            return;
        }
        let group = &mut sleep.group;
        group.clear();
        group.extend(0..model.trees as u32);
        let find = |group: &[u32], mut t: u32| {
            while group[t as usize] != t {
                t = group[t as usize];
            }
            t
        };
        for c in &self.contacts {
            let (a, b) = (sleep.geom_tree[c.geom_a], sleep.geom_tree[c.geom_b]);
            if a != NONE && b != NONE {
                let (a, b) = (find(group, a), find(group, b));
                group[a.max(b) as usize] = a.min(b);
            }
        }
        (0..model.trees).for_each(|t| group[t] = find(group, t as u32));
        // A group sleeps as a whole or not at all.
        let may = &mut sleep.woken;
        may.clear();
        may.resize(model.trees, true);
        for t in 0..model.trees {
            if !(sleep.spin_of[t] != NONE && (sleep.asleep[t] || sleep.slow[t] >= steps)) {
                may[group[t] as usize] = false;
            }
        }
        // Where there is gravity, only what something that never moves holds up can be at rest: a group that
        // presses on nothing of that kind falls, however slowly it does so yet.
        // It has to reach every one of them through contacts that press: what is only near another, within the
        // margin of contacts, belongs to its group, but is not held by it. Nor does a contact hold that presses
        // across a gap, to brake what comes: the body would sleep above what it was about to land on. At rest,
        // gaps are as wide as the solver leaves them (see `solve_constraints`).
        if fall > 0.0 {
            let closed = 1.5 * REST_GAP * SOLVED * fall.max(1e-3) * model.dt;
            let holds = |c: &&Contact| c.impulse[0] > 0.0 && c.gap <= closed;
            let (hold, based) = (&mut sleep.hold, &mut sleep.based);
            hold.clear();
            hold.extend(0..model.trees as u32);
            based.clear();
            based.resize(model.trees, false);
            for c in self.contacts.iter().filter(holds) {
                let (a, b) = (sleep.geom_tree[c.geom_a], sleep.geom_tree[c.geom_b]);
                if a != NONE && b != NONE {
                    let (a, b) = (find(hold, a), find(hold, b));
                    hold[a.max(b) as usize] = a.min(b);
                }
            }
            (0..model.trees).for_each(|t| hold[t] = find(hold, t as u32));
            for c in self.contacts.iter().filter(holds) {
                let (a, b) = (sleep.geom_tree[c.geom_a], sleep.geom_tree[c.geom_b]);
                if (a == NONE) != (b == NONE) {
                    based[hold[if a == NONE { b } else { a } as usize] as usize] = true;
                }
            }
            for t in 0..model.trees {
                if !based[hold[t] as usize] {
                    may[group[t] as usize] = false;
                }
            }
        }
        for t in 0..model.trees {
            if may[group[t] as usize] && !sleep.asleep[t] {
                sleep.asleep[t] = true;
                (sleep.any, sleep.settling) = (true, true);
                // It sleeps where this step began: that is where the solver found what holds it. The little
                // way that it would still go in this step is not gone.
                let (k, q) = (sleep.spin_of[t] as usize, model.joints[model.spins[sleep.spin_of[t] as usize].joint].qadr);
                sleep.bed[k].copy_from_slice(&self.tree.q[q..q + 7]);
            }
        }
    }

    /// Find the pairs that `detect` has to look at.
    fn look_around(&mut self) {
        if self.gliding || self.carried {
            self.carried = self.gliding;
            let model = self.shared_model();
            for (g, geom) in model.geoms.iter().enumerate() {
                if model.geom_flight[g].is_none() && !matches!(geom.shape, Shape::Plane) && !self.is_link(g) {
                    let way = if self.glides(g) {
                        // Along the arc, not straight to its end: a turn may take back what a glide does.
                        let root = model.root_of(geom.body);
                        let (linear, turn) = self.glide[root];
                        let arm = (self.tree.geom_pose[g].p - self.tree.pose[root].p).norm() + geom.shape.bounding_radius();
                        (linear.norm() + turn.norm() * arm) * model.dt
                    } else {
                        0.0
                    };
                    (self.tree.way[g], self.goes[g], self.course[g]) = (way, way, (V3::ZERO, way));
                }
            }
        }
        self.near.clear();
        self.tree.near_pairs(&self.model, |_, pair| self.near.push(pair));
    }

    /// No contact or limit changed its normal speed by more than steady forces would, and none that only
    /// began to push would be closed too far by the mean velocity. Then the step holds no impact.
    fn is_smooth(&self, v0: &[f64], v1: &[f64]) -> bool {
        let dt = self.model.dt;
        let (mut w0, mut w1) = (v0.to_vec(), v1.to_vec());
        self.whiten(&mut w0);
        self.whiten(&mut w1);
        let smooth = |a: f64, b: f64, lasting: bool, gap: f64| {
            (a - b).abs() < 40.0 * dt && (lasting || gap.max(0.0) + 0.5 * dt * (a + b) > -1e-9)
        };
        let speed = |t: &Touch, w: &[f64]| t.velocity(&self.packed, &self.packed_dof, w)[0];
        self.touches
            .iter()
            .zip(&self.contacts)
            .all(|(t, c)| t.lambda[0] == 0.0 || smooth(speed(t, &w0), speed(t, &w1), c.lasting, c.gap))
            && self.limits.iter().all(|r| {
                let speed = |w: &[f64]| r.velocity(&self.column, &self.column_dof, w);
                r.lambda == 0.0 || smooth(speed(&w0), speed(&w1), r.bound > 0.0 || r.held.start[0] > 0.0, -r.target * dt)
            })
    }

    /// Constraint-free acceleration at the current state. Expects fresh kinematics.
    fn acceleration(&mut self) -> Vec<f64> {
        let model = self.shared_model();
        self.tree.compute_bias(model, false, true);
        self.tree.compute_mass(model);
        let mut f: Vec<f64> = self.tree.qfrc.iter().zip(&self.tree.bias).map(|(a, b)| a - b).collect();
        for j in &self.model.joints {
            for d in j.vadr..j.vadr + j.nv() {
                f[d] -= j.damping * self.tree.v[d];
            }
            if j.kind != JointKind::Free {
                f[j.vadr] -= j.stiffness * (self.tree.q[j.qadr] - j.rest);
            }
        }
        self.tree.add_drives(model, &mut f, 1.0);
        self.tree.factor(model);
        self.tree.solve(model, &mut f);
        f
    }

    /// Could any joint limit act within this step, or does any joint have dry friction?
    fn near_limit(&self) -> bool {
        self.model.joints.iter().any(|j| {
            j.kind != JointKind::Free
                && (j.friction > 0.0
                    || j.limit.is_some_and(|(lo, hi)| {
                        let (q, reach) = (self.tree.q[j.qadr], 2.0 * self.model.dt * self.tree.v[j.vadr].abs());
                        q - lo < 1e-3 + reach || hi - q < 1e-3 + reach
                    }))
        })
    }

    /// Returns whether it took the step: not if that would lead a joint past its limits.
    fn step_rk4(&mut self) -> bool {
        let dt = self.model.dt;
        let (q0, v0) = (self.tree.q.clone(), self.tree.v.clone());
        let bases = self.gliding.then(|| self.tree.local.clone());
        let (mut dq, mut dv) = (vec![0.0; v0.len()], vec![0.0; v0.len()]);
        let mut offset = vec![0.0; v0.len()];
        // (weight of this stage, time offset of the next stage)
        for (w, next) in [(1.0, 0.5), (2.0, 0.5), (2.0, 1.0), (1.0, 0.0)] {
            let a = self.acceleration();
            // Rates of the displacement coordinates; rotations do not commute, so free
            // joints need the inverse exponential-map derivative to keep fourth order.
            let mut rate = std::mem::replace(&mut self.tree.v, v0.clone());
            for j in self.model.joints.iter().filter(|j| j.kind == JointKind::Free) {
                let r = j.vadr + 3..j.vadr + 6;
                let get = |x: &[f64]| v3(x[r.start], x[r.start + 1], x[r.start + 2]);
                let (th, w) = (get(&offset), get(&rate));
                let c = th.cross(w);
                let fixed = w - c * 0.5 + th.cross(c) * (1.0 / 12.0);
                rate[r].copy_from_slice(&fixed.array());
            }
            axpy(w / 6.0, &rate, &mut dq);
            axpy(w / 6.0, &a, &mut dv);
            if next > 0.0 {
                axpy(next * dt, &a, &mut self.tree.v);
                offset.fill(0.0);
                axpy(next * dt, &rate, &mut offset);
                self.tree.q.copy_from_slice(&q0);
                self.advance(&rate, next * dt);
                if let Some(bases) = &bases {
                    self.tree.local.copy_from_slice(bases);
                    self.advance_bases(next * dt);
                }
                self.refresh();
            }
        }
        self.tree.q.copy_from_slice(&q0);
        self.advance(&dq, dt);
        if let Some(bases) = &bases {
            self.tree.local.copy_from_slice(bases);
        }
        self.tree.v = v0;
        let past = |j: &Joint| j.kind != JointKind::Free && j.limit.is_some_and(|(lo, hi)| !(lo..=hi).contains(&self.tree.q[j.qadr]));
        if self.model.joints.iter().any(past) {
            self.tree.q.copy_from_slice(&q0);
            self.refresh();
            return false;
        }
        if bases.is_some() {
            self.advance_bases(dt);
        }
        axpy(dt, &dv, &mut self.tree.v);
        self.time += dt;
        self.refresh();
        true
    }

    fn detect(&mut self) {
        std::mem::swap(&mut self.contacts, &mut self.old_contacts);
        if self.sleep.settling {
            let model = self.shared_model();
            self.sleep.settle_in(&self.old_contacts, model);
        }
        self.find_contacts();
        if !self.sleep.any {
            return;
        }
        // What touches a sleeper wakes it and all that lie with it. The contacts that they have among each other
        // were not looked for, so look again.
        while self.sleep.touched(&self.contacts) {
            self.sleep.wake(&mut self.old_contacts);
            self.sleep.lift(&self.model);
            self.find_contacts();
        }
    }

    fn find_contacts(&mut self) {
        let model = &*self.model;
        self.contacts.clear();
        self.fast.clear();
        self.fast_apart.clear();
        self.missed.clear();
        let mut old = 0; // Both lists follow the order of `pairs`.
        let sleeping = self.sleep.any;
        for &pair in &self.near {
            let ((a, b), friction) = (model.pairs[pair as usize], model.pair_friction[pair as usize]);
            if sleeping && self.sleep.dozes(a, b) {
                continue;
            }
            let (pa, pb) = (&self.tree.geom_pose[a], &self.tree.geom_pose[b]);
            let (ga, gb) = (&model.geoms[a], &model.geoms[b]);
            // What hangs on a moving base has a `way` that knows of it.
            let still = !self.gliding || !self.glides(a) && (!self.glides(b) || self.is_link(b));
            self.hits.clear();
            let mut apart = 0.0;
            match (&model.terrain, &ga.shape, &gb.shape) {
                (Some(t), Shape::Terrain, other) => t.collide(other, pb, MARGIN, &mut self.hits),
                (Some(t), other, Shape::Terrain) => {
                    t.collide(other, pa, MARGIN, &mut self.hits);
                    self.hits.iter_mut().for_each(|h| h.n = -h.n);
                }
                // A plane has no edge that something could get past: look as far ahead as it falls in this step.
                (_, Shape::Plane, _) if self.tree.way[b] > MARGIN && still => {
                    collide(&ga.shape, pa, &gb.shape, pb, self.tree.way[b], &mut self.hits);
                    if let Some((k, _)) = model.geom_flight[b] {
                        let (at, f) = (&self.tree.q[model.joints[model.spins[k].joint].qadr..], &self.tree.flights[k]);
                        let com = v3(at[0], at[1], at[2]) + f.arm;
                        self.hits.retain(|h| h.gap + h.n.dot(f.speed + f.w.cross(h.p - com)) * model.dt < MARGIN);
                    }
                }
                _ => apart = collide(&ga.shape, pa, &gb.shape, pb, MARGIN, &mut self.hits),
            }
            let way = self.tree.way[a] + self.tree.way[b];
            // Balls and capsules stay on their side of the contacts that they have within the margin.
            // So does what is slow of two robots, or at least it did not get far.
            let robots = model.geom_flight[a].is_none() && model.geom_flight[b].is_none();
            let slow = if robots || is_round(&ga.shape) || is_round(&gb.shape) { MARGIN } else { STILL };
            if way >= slow.max(apart) && model.pair_flies[pair as usize] == Flies::Yes {
                self.fast.push(pair);
                self.fast_apart.push(apart);
            }
            if self.hits.is_empty() {
                continue;
            }
            while self.old_contacts.get(old).is_some_and(|c| (c.geom_a, c.geom_b) < (a, b)) {
                old += 1;
            }
            for h in &self.hits {
                let held = self.old_contacts[old..]
                    .iter()
                    .take_while(|c| c.geom_a == a && c.geom_b == b)
                    .find(|c| c.feature == h.feature)
                    .map_or_else(Held::default, |c| c.held_for(h.n));
                self.contacts.push(Contact {
                    geom_a: a,
                    geom_b: b,
                    p: h.p,
                    n: h.n,
                    gap: h.gap,
                    friction,
                    bounce: ga.bounce.max(gb.bounce),
                    impulse: held.start,
                    approach: 0.0,
                    held,
                    lasting: false,
                    feature: h.feature,
                });
            }
        }
    }

    /// Velocities as the solver sees them: w = sqrt(D) L v, with the mass matrix M = L^T D L.
    fn whiten(&self, v: &mut [f64]) {
        for d in (0..v.len()).rev() {
            let x = row(&self.tree.mass, &self.model, d).fold(v[d], |x, (l, i)| madd(l, v[i], x));
            v[d] = x * self.tree.root[d];
        }
    }

    /// Append what an impulse on `body` along `dirs` does to the solver's velocities. `part` tells which
    /// velocity it acts on, from the motion of the body by each coordinate. Only the coordinates that
    /// move the body are reached.
    #[inline(always)]
    fn pack(&mut self, body: usize, part: impl Fn(Sv) -> V3, dirs: &[V3; 3], sign: f64) {
        let model = self.shared_model();
        let (chain, at) = (model.chain(body), self.packed.len());
        for &d in chain {
            let v = part(self.tree.s[d as usize]) * sign;
            self.packed.push([dirs[0].dot(v), dirs[1].dot(v), dirs[2].dot(v), 0.0]);
        }
        self.packed_dof.extend_from_slice(chain);
        let x = &mut self.packed[at..];
        for (i, &d) in chain.iter().enumerate().rev() {
            let (before, own) = x.split_at_mut(i);
            let (own, d) = (&mut own[0], d as usize);
            for (to, l) in before.iter_mut().zip(&self.tree.mass[model.row_at[d]..]) {
                for k in 0..4 {
                    to[k] = madd(-l, own[k], to[k]);
                }
            }
            *own = own.map(|x| x * self.tree.inv_root[d]);
        }
    }

    /// `pack` for the velocity of B against A.
    #[inline(always)]
    fn pack_pair(&mut self, body_a: usize, body_b: usize, part: impl Fn(Sv) -> V3, dirs: &[V3; 3]) {
        let at = self.packed.len();
        self.pack(body_a, &part, dirs, -1.0);
        let middle = self.packed.len();
        self.pack(body_b, &part, dirs, 1.0);
        // Bodies of one tree share the coordinates nearest to its root.
        let (a, b) = self.packed_dof[at..].split_at(middle - at);
        let shared = a.iter().zip(b).take_while(|(a, b)| a == b).count();
        if shared > 0 {
            let (a, b) = self.packed[at..].split_at_mut(middle - at);
            for (a, b) in a.iter_mut().zip(&b[..shared]) {
                for k in 0..4 {
                    a[k] += b[k];
                }
            }
            self.packed.drain(middle..middle + shared);
            self.packed_dof.drain(middle..middle + shared);
        }
    }

    /// Append the rows for the relative velocity of B against A along `dirs` at `p`. Returns
    /// the part of that velocity that comes from moving bases, which the rows do not see.
    /// `same` counts the contacts before this one between the same bodies with the same `dirs`, and
    /// `more` those after it.
    fn touch(
        &mut self,
        (body_a, body_b): (usize, usize),
        p: V3,
        dirs: [V3; 3],
        friction: f64,
        impulse: [f64; 3],
        (same, more): (usize, usize),
    ) -> [f64; 3] {
        let at = self.packed.len();
        if same + more < 2 {
            self.pack_pair(body_a, body_b, |s| s.velocity_at(p), &dirs);
        } else if same == 0 {
            // The velocity at another point is that at this one plus a turn times the way between them.
            self.pack_pair(body_a, body_b, |s| s.a, &dirs);
            self.turn.clear();
            self.turn.extend_from_slice(&self.packed[at..]);
            self.packed.truncate(at);
            self.packed_dof.truncate(at);
            self.pack_pair(body_a, body_b, |s| s.velocity_at(p), &dirs);
            self.anchor = (at, p);
        } else {
            let (first, from) = self.anchor;
            let (n, way) = (self.turn.len(), dirs.map(|d| d.dot(p - from)));
            self.packed.extend_from_within(first..first + n);
            self.packed_dof.extend_from_within(first..first + n);
            for (x, b) in self.packed[at..].iter_mut().zip(&self.turn) {
                x[0] = madd(b[1], way[2], madd(-b[2], way[1], x[0]));
                x[1] = madd(b[2], way[0], madd(-b[0], way[2], x[1]));
                x[2] = madd(b[0], way[1], madd(-b[1], way[0], x[2]));
            }
        }
        let (mut diag, mut cross) = ([0.0; 4], [0.0; 2]);
        for x in &self.packed[at..] {
            for k in 0..4 {
                diag[k] = madd(x[k], x[k], diag[k]);
            }
            cross[0] = madd(x[1], x[0], cross[0]);
            cross[1] = madd(x[2], x[0], cross[1]);
        }
        let inv_diag = diag.map(inverse);
        // Where nothing can move, no sweep would correct what the last step left.
        let start = |k: usize| if inv_diag[k] > 0.0 { impulse[k] } else { 0.0 };
        let mut drift = [0.0; 3];
        if self.gliding {
            let v = self.base_velocity(body_b, p) - self.base_velocity(body_a, p);
            drift = dirs.map(|d| d.dot(v));
        }
        self.touches.push(Touch {
            at,
            len: self.packed.len() - at,
            friction,
            lambda: [start(0), start(1), start(2), 0.0],
            target: [-drift[0], -drift[1], -drift[2], 0.0],
            diag,
            inv_diag,
            // Not the smaller inverse: that is 0 where a mechanism cannot move along one tangent.
            slide: inverse(diag[1].max(diag[2])),
            cross,
            step: [0.0; 4],
            search: [0.0; 4],
        });
        drift
    }

    /// Append what an impulse on coordinate `d` alone does to the solver's velocities.
    /// Returns where it starts, its length, and the velocity change of `d` per impulse.
    fn joint_column(&mut self, d: usize) -> (usize, usize, f64) {
        let model = self.shared_model();
        let at = self.column.len();
        let chain = &model.row_dofs[model.row_at[d]..model.row_at[d + 1]];
        self.column_dof.extend_from_slice(chain);
        self.column.resize(at + chain.len(), 0.0);
        let x = &mut self.column[at..];
        unit_impulse(&self.tree.mass, &self.tree.inv_root, model, d, x);
        let diag = x.iter().fold(0.0, |sum, x| madd(*x, *x, sum));
        (at, x.len(), diag)
    }

    /// Is a joint limit so close that it could act in this step?
    #[inline(always)]
    fn limit_acts(&self, j: &Joint, gap: f64, sign: f64) -> bool {
        gap + sign * self.tree.v[j.vadr] * self.model.dt < 0.05
    }

    /// Does `settle` have anything to do?
    fn needs_solver(&mut self) -> bool {
        !self.contacts.is_empty()
            || self.model.joints.iter().any(|j| {
                j.friction > 0.0
                    || j.limit.is_some_and(|(lo, hi)| {
                        let q = self.tree.q[j.qadr];
                        self.limit_acts(j, q - lo, 1.0) || self.limit_acts(j, hi - q, -1.0)
                    })
            })
            || self.meets_fast()
    }

    /// Without any contact so far, does a fast body with edges meet another one within the step?
    fn meets_fast(&mut self) -> bool {
        !self.fast.is_empty() && {
            self.find_ways();
            self.find_sunk() > SUNK
        }
    }

    /// Is this geom part of a moving base, or of something on it?
    fn glides(&self, geom: usize) -> bool {
        let body = self.model.geoms[geom].body;
        self.gliding && body != WORLD && self.glide[self.model.root_of(body)] != (V3::ZERO, V3::ZERO)
    }

    /// May a free body reach another one that is not near enough for a contact? Says so rather too often.
    fn may_be_fast(&mut self) -> bool {
        let model = self.shared_model();
        // No part is faster than all the energy could make it. Moving bases add speed of their own.
        let square = self.w.iter().map(|w| w * w).sum::<f64>() * model.links_agile * model.dt * model.dt;
        if !model.links.is_empty() && (self.gliding || !(square < 0.5 * MARGIN * MARGIN)) {
            self.find_twists();
            // Found already unless something made it faster.
            if model.links.iter().any(|&(g, radius)| self.tree.link_course(model, g, radius).0 > MARGIN.max(self.tree.way[g] + 1e-9)) {
                return true;
            }
        }
        model.flying.iter().any(|&(_, k, radius)| {
            let spin = &model.spins[k];
            if self.sleep.any && self.sleep.asleep[model.dof_tree[model.joints[spin.joint].vadr] as usize] {
                return false;
            }
            let v = &self.tree.v[model.joints[spin.joint].vadr..];
            let (u, w) = (v3(v[0], v[1], v[2]), v3(v[3], v[4], v[5]));
            let r = radius + spin.com.norm();
            // (a + b)^2 <= 2 a^2 + 2 b^2
            2.0 * (u.dot(u) + w.dot(w) * r * r) * model.dt * model.dt > 0.5 * MARGIN * MARGIN
        })
    }

    /// Find how far geoms of free bodies go with the present velocities. If something made a body so much faster in this
    /// step that it may reach others than those `detect` looked at, add these pairs.
    fn find_ways(&mut self) {
        let model = self.shared_model();
        if !model.links.is_empty() {
            self.find_twists();
        }
        for &(g, radius) in &model.links {
            let (way, course) = self.tree.link_course(model, g, radius);
            (self.goes[g], self.course[g]) = (way, course);
            if way > MARGIN.max(self.tree.way[g] + 1e-9) {
                self.meet_more(g, way);
            }
        }
        for &(g, k, radius) in &model.flying {
            let j = &model.joints[model.spins[k].joint];
            if self.sleep.any && self.sleep.asleep[model.dof_tree[j.vadr] as usize] {
                (self.goes[g], self.course[g]) = (0.0, (V3::ZERO, 0.0));
                continue;
            }
            let v = &self.tree.v[j.vadr..j.vadr + 6];
            let (u, w) = (v3(v[0], v[1], v[2]), v3(v[3], v[4], v[5]));
            let f = &self.tree.flights[k];
            let (speed, start) = (u + w.cross(f.arm), f.kick + w - f.w);
            let spin = w.dot(w).max(start.dot(start)).sqrt();
            let way = (speed.norm() + spin * SPIN_SPARE * radius) * model.dt;
            self.goes[g] = way;
            // Balls look the same however they turn.
            let wide = if let Shape::Sphere { r } = model.geoms[g].shape { radius - r } else { radius };
            self.course[g] = (speed * model.dt, spin * SPIN_SPARE * wide * model.dt);
            // Everything within the margin is among the contacts already.
            if way <= MARGIN {
                continue;
            }
            if way <= self.tree.way[g] {
                // Balls and capsules may have turned back to a plane that they were leaving.
                for &i in &model.pairs_when_hit {
                    let (a, b) = model.pairs[i as usize];
                    if b != g || self.fast.contains(&i) || self.glides(a) {
                        continue;
                    }
                    let (pa, pb) = (self.geom_at_start(a), self.geom_at_start(b));
                    let (up, from) = (pa.q.rotate(V3::Z), v3(self.tree.q[j.qadr], self.tree.q[j.qadr + 1], self.tree.q[j.qadr + 2]));
                    let down = up.dot(pb.p - pa.p + (u + w.cross(pb.p - from)) * model.dt) - model.geoms[b].shape.bounding_radius();
                    // The middle of the geom goes along an arc.
                    if down < 0.5 * (spin * model.dt).powi(2) * (pb.p - from - f.arm).norm() - SUNK {
                        self.fast.push(i);
                        self.fast_apart.push(0.0);
                    }
                }
                continue;
            }
            self.meet_more(g, way);
        }
    }

    /// Add the pairs of a geom that goes further than it was thought to.
    fn meet_more(&mut self, g: usize, way: f64) {
        let model = self.shared_model();
        self.tree.way[g] = way;
        for &i in &model.pairs_of[g] {
            let (a, b) = model.pairs[i as usize];
            if self.fast.contains(&i) {
                continue;
            }
            let (pa, pb) = (self.geom_at_start(a), self.geom_at_start(b));
            let reach = self.tree.way[a] + self.tree.way[b] + model.pair_reach[i as usize];
            let near = match model.geoms[a].shape {
                Shape::Plane => pa.q.rotate(V3::Z).dot(pb.p - pa.p) < model.geoms[b].shape.bounding_radius() + way,
                _ => (pb.p - pa.p).norm() < reach,
            };
            if near {
                self.fast.push(i);
                self.fast_apart.push(0.0);
            }
        }
    }

    /// Where a loose body is at the end of the step if nothing stops it. A sleeper stays where it is: the speed that
    /// gravity has given it in this step is taken away again unless it wakes.
    fn lands(&self, k: usize) -> Landed {
        let model = &*self.model;
        let (spin, j) = (&model.spins[k], &model.joints[model.spins[k].joint]);
        if !(self.sleep.any && self.sleep.asleep[model.dof_tree[j.vadr] as usize]) {
            return self.tree.landed(model, k);
        }
        let q = &self.tree.q[j.qadr..j.qadr + 7];
        let pose = Pose { p: v3(q[0], q[1], q[2]), q: Quat { w: q[3], v: v3(q[4], q[5], q[6]) } };
        Landed { pose, v: Sv::default(), from: pose.apply(spin.com), way: V3::ZERO }
    }

    /// Pose of a geom at the start of the step, from the coordinates of its body if that is free.
    fn geom_at_start(&self, g: usize) -> Pose {
        let model = &*self.model;
        match model.geom_flight[g] {
            Some((k, local)) => {
                let q = &self.tree.q[model.joints[model.spins[k].joint].qadr..];
                Pose { p: v3(q[0], q[1], q[2]), q: Quat { w: q[3], v: v3(q[4], q[5], q[6]) } } * local
            }
            None => self.tree.geom_pose[g],
        }
    }

    /// Solve the constraints, and see where fast bodies with edges come to. If they sank into each other nevertheless,
    /// other edges touch there than those that were nearest before, or the contacts themselves made them turn: add
    /// the contacts found there, and solve again.
    ///
    /// `flights` fills `Tree::flights`, if that was not done before.
    fn settle(&mut self, flights: impl Fn(&mut Tree)) {
        let free = self.tree.coasting.then(|| self.tree.v.clone());
        let model = self.shared_model();
        let energy = |s: &mut Self, sign: f64| {
            let mut w = std::mem::take(&mut s.search_w);
            w.clone_from(&s.tree.v);
            s.whiten(&mut w);
            w.iter().zip(&model.dof_tree).for_each(|(w, &t)| s.work[t as usize] += sign * w * w);
            s.search_w = w;
        };
        self.work.clear();
        self.pushed.clear();
        self.pushed.resize(model.trees, false);
        if self.tree.budgeting {
            self.work.resize(model.trees, 0.0);
            energy(self, -1.0);
        }
        self.settle_all(flights);
        if self.tree.budgeting {
            energy(self, 1.0);
        }
        self.struck.clear();
        // Impulses change the velocities of a chain in the pose at the start of the step. In the one at its end the same
        // velocities have another energy, and fast light links up to many times as much: see `keep_struck`.
        let quick = |s: &Self, d: usize| s.tree.v[d] * s.tree.v[d] > model.hurry && s.pushed[model.dof_tree[d] as usize];
        if model.chained && model.turning.iter().any(|&d| quick(self, d)) {
            self.struck.resize(model.trees, 0.0);
            for j in model.joints.iter().filter(|j| !model.spinning[j.body]) {
                // The solver counts damping as mass.
                let drag = model.dt * j.damping;
                (j.vadr..j.vadr + j.nv()).for_each(|d| self.struck[model.dof_tree[d] as usize] -= drag * self.tree.v[d] * self.tree.v[d]);
            }
            for (d, held) in self.tree.held.iter().enumerate().filter(|(d, _)| !model.spinning[model.dof_body[*d]]) {
                self.struck[model.dof_tree[d] as usize] -= held * self.tree.v[d] * self.tree.v[d];
            }
            let mut w = std::mem::take(&mut self.search_w);
            w.clone_from(&self.tree.v);
            self.whiten(&mut w);
            w.iter().zip(&model.dof_tree).for_each(|(w, &t)| self.struck[t as usize] += w * w);
            if let Some(mut free) = free {
                // What the motion by itself changes is no change of the energy.
                w.clone_from(&self.tree.own);
                self.whiten(&mut w);
                self.whiten(&mut free);
                for ((own, free), &t) in w.iter().zip(&free).zip(&model.dof_tree) {
                    self.struck[t as usize] += own * (own - 2.0 * free);
                }
                // Where that is most of the energy it may leave less than nothing. Then no more than without impulses.
                for t in 0..model.trees {
                    if self.struck[t] <= 0.0 {
                        let of = w.iter().zip(&free).zip(&model.dof_tree).filter(|(_, d)| **d as usize == t);
                        self.struck[t] = of.map(|((own, free), _)| (free - own) * (free - own)).sum();
                    }
                }
            }
            // One robot must not slow down another.
            for t in 0..model.trees {
                if !model.turning.iter().any(|&d| model.dof_tree[d] as usize == t && quick(self, d)) {
                    self.struck[t] = 0.0;
                }
            }
            self.search_w = w;
        }
    }

    /// Chains that were struck keep the energy that they had then. Expects the pose at the end of the step.
    fn keep_struck(&mut self) {
        let model = self.shared_model();
        // The solver sees velocities of joints, so that bases stand still here.
        self.tree.forward(model, None);
        self.tree.restore_flight(model, u32::MAX);
        let mut has = vec![0.0; model.trees];
        self.tree.energy_of_trees(model, &mut has);
        if (0..model.trees).any(|t| self.struck[t] > 0.0 && has[t] > self.struck[t]) {
            let (part, own) = self.tree.part_about_center(model, &has);
            for (d, part) in part.iter().enumerate() {
                let t = model.dof_tree[d] as usize;
                if self.struck[t] > 0.0 && has[t] > self.struck[t] {
                    // A chain that only flies has nothing to give, but may seem to by the last bit.
                    let keep = ((self.struck[t] - (has[t] - own[t])).max(0.0) / own[t].max(1e-300)).min(1.0).sqrt();
                    self.tree.v[d] -= (1.0 - keep) * part;
                }
            }
        }
        self.struck.clear();
    }

    fn settle_all(&mut self, flights: impl Fn(&mut Tree)) {
        self.shifted = false;
        self.again = false;
        self.cut.clear();
        let model = self.shared_model();
        if !model.any_fast() {
            return self.solve_constraints();
        }
        self.start.0.clone_from(&self.tree.v);
        self.start.1.clone_from(&self.tree.free_w);
        if !self.fast.is_empty() {
            self.forget_missed();
        }
        self.solve_constraints();
        if self.fast.is_empty() && !self.may_be_fast() {
            return;
        }
        flights(&mut self.tree);
        let mut last = f64::INFINITY;
        self.best.sunk = f64::INFINITY;
        for look in 0..=LOOKS {
            self.find_ways();
            if self.fast.is_empty() {
                return;
            }
            let sunk = self.find_sunk();
            if sunk <= SUNK {
                return;
            }
            // The contacts found there need not fit where the new velocities lead, and may make it worse.
            let better = sunk < self.best.sunk;
            // Small depths that hardly shrink are not worth more: they are errors of the solver.
            if look == LOOKS || self.found.is_empty() || sunk > 0.5 * last && sunk < 10.0 * SUNK {
                if !better && self.best.sunk.is_finite() {
                    self.take_best();
                }
                if self.too_deep {
                    self.stop_at_hits();
                }
                return;
            }
            last = sunk;
            if better {
                self.best.sunk = sunk;
                self.best.too_deep = self.too_deep;
                self.best.v.clone_from(&self.tree.v);
                self.best.contacts.clone_from(&self.contacts);
                self.best.joint_held.clone_from(&self.joint_held);
                self.best.shift.clone_from(&self.shift);
                (self.best.shifted, self.best.late) = (self.shifted, self.late);
            }
            self.again = true;
            self.add_found();
            // A fast body reached a sleeper from further away than `detect` looks. The contacts that the sleeper
            // was put away with were found and solved where it lies: they are solved again with the others.
            if self.sleep.any && self.sleep.touched(&self.contacts) {
                self.sleep.wake(&mut self.contacts);
                self.sleep.lift(model);
                // What was kept as the best so far had them asleep, without the contacts that hold them.
                (self.best.sunk, last) = (f64::INFINITY, f64::INFINITY);
            }
            self.tree.v.copy_from_slice(&self.start.0);
            self.tree.free_w.copy_from_slice(&self.start.1);
            for c in &mut self.contacts {
                (c.lasting, c.held) = (false, Held { start: c.impulse, ..Held::default() });
            }
            self.shifted = false;
            self.solve_constraints();
        }
    }

    /// Bodies that sink far into each other or go through each other, whatever contacts were added, stop where they meet
    /// and go on in the next step. They lose time, but neither momentum nor energy: a free flight has as much of them
    /// anywhere on its way as at its end.
    fn stop_at_hits(&mut self) {
        let model = self.shared_model();
        self.find_ways();
        self.look = self.look.wrapping_add(1);
        for &(_, k, _) in &model.flying {
            self.landed[k] = (self.look, self.lands(k));
        }
        let mut hits = std::mem::take(&mut self.hits);
        let mut parts = vec![1.0f64; model.spins.len()];
        // The geoms of moving bases and of bodies on joints that carry along what stopped at them.
        let mut rides = vec![None; model.spins.len()];
        // What stops may be in the way of others, and those of others again.
        for _ in 0..model.spins.len().clamp(4, 256) {
            let mut done = true;
            for &pair in &self.fast {
                let (a, b) = model.pairs[pair as usize];
                let (sa, sb) = (&model.geoms[a].shape, &model.geoms[b].shape);
                let flies = [a, b].map(|g| model.geom_flight[g].map(|(k, _)| k));
                let thin = sa.inner_radius().min(sb.inner_radius());
                if matches!(sa, Shape::Plane | Shape::Terrain) || flies == [None; 2] {
                    continue;
                }
                let part = flies.map(|k| k.map_or(1.0, |k| parts[k]));
                let ride = flies.map(|k| k.and_then(|k| rides[k]));
                let pose = |sim: &Sim, i: usize, t: f64| {
                    let stopped = sim.flown_pose([a, b][i], t.min(part[i]));
                    ride[i].map_or(stopped, |on| if t > part[i] { sim.carry(on, stopped, part[i], t) } else { stopped })
                };
                let mut deep = |t: f64| {
                    let (pa, pb) = (pose(self, 0, t), pose(self, 1, t));
                    if (pb.p - pa.p).norm() > sa.bounding_radius() + sb.bounding_radius() {
                        return 0.0;
                    }
                    hits.clear();
                    collide(sa, &pa, sb, &pb, 0.0, &mut hits);
                    hits.iter().fold(0.0f64, |deep, h| deep.max(-h.gap))
                };
                let steps = ((self.goes[a] + self.goes[b]) / thin).ceil().clamp(1.0, 1000.0) as usize;
                let at = |i: usize| i as f64 / steps as f64;
                // What overlaps already may stay so.
                let before = deep(0.0);
                if !(1..=steps).any(|i| deep(at(i)) > before + CUT * thin) {
                    continue;
                }
                let Some(i) = (1..=steps).find(|&i| deep(at(i)) > before + SUNK) else { continue };
                let (mut lo, mut hi) = (at(i - 1), at(i));
                for _ in 0..12 {
                    let t = 0.5 * (lo + hi);
                    if deep(t) > before + SUNK { hi = t } else { lo = t }
                }
                let lo = lo.max(GO_ON);
                let base = [a, b].into_iter().find(|&g| self.glides(g) || self.is_link(g));
                let base = base.or_else(|| (0..2).find(|&i| part[i] <= lo).and_then(|i| ride[i]));
                for k in flies.into_iter().flatten() {
                    if parts[k] > lo {
                        (parts[k], rides[k], done) = (lo, base, false);
                    }
                }
            }
            if done {
                break;
            }
        }
        self.hits = hits;
        for (k, &t) in parts.iter().enumerate().filter(|(_, t)| **t < 1.0) {
            let (mut q, v) = self.tree.stopped(model, k, t);
            if let Some(on) = rides[k] {
                let pose = Pose { p: v3(q[0], q[1], q[2]), q: Quat { w: q[3], v: v3(q[4], q[5], q[6]) } };
                let Pose { p, q: turn } = self.carry(on, pose, t, 1.0);
                q = [p.x, p.y, p.z, turn.w, turn.v.x, turn.v.y, turn.v.z];
            }
            self.cut.push((k, (q, v)));
        }
    }

    /// See `stop_at_hits`.
    fn cut_flights(&mut self) {
        for (k, (q, v)) in self.cut.drain(..) {
            let j = &self.model.joints[self.model.spins[k].joint];
            self.tree.q[j.qadr..j.qadr + 7].copy_from_slice(&q);
            self.tree.v[j.vadr..j.vadr + 6].copy_from_slice(&v);
        }
    }

    fn take_best(&mut self) {
        let best = &mut self.best;
        std::mem::swap(&mut self.tree.v, &mut best.v);
        std::mem::swap(&mut self.contacts, &mut best.contacts);
        std::mem::swap(&mut self.joint_held, &mut best.joint_held);
        std::mem::swap(&mut self.shift, &mut best.shift);
        (self.shifted, self.late) = (best.shifted, best.late);
        self.too_deep = best.too_deep;
    }

    /// How far a loose body sinks into the height map until the end of the step. That is never past it: the ground has no
    /// other side.
    fn find_sunk_ground(&mut self, pair: usize, hits: &mut Vec<Hit>) -> f64 {
        let model = self.shared_model();
        let (a, b) = model.pairs[pair];
        let (g, side) = if matches!(model.geoms[a].shape, Shape::Terrain) { (b, 1.0) } else { (a, -1.0) };
        let (Some(ground), Some((k, local))) = (&model.terrain, model.geom_flight[g]) else { return 0.0 };
        let mut deep = |pose: &Pose| {
            hits.clear();
            ground.collide(&model.geoms[g].shape, pose, MARGIN, hits);
            hits.iter().fold(0.0f64, |deep, h| deep.max(-h.gap))
        };
        if self.landed[k].0 != self.look {
            self.landed[k] = (self.look, self.lands(k));
        }
        let end = self.landed[k].1;
        let there = end.pose * local;
        // What is in the ground already may stay so.
        if deep(&there) <= SUNK {
            return 0.0;
        }
        let before = deep(&self.geom_at_start(g));
        let sunk = deep(&there) - before;
        if sunk <= SUNK {
            return 0.0;
        }
        for h in hits {
            // As in `find_sunk_hits`: seen from where the body is now.
            let p = h.p - end.way;
            self.found.push(Contact {
                geom_a: a,
                geom_b: b,
                p,
                n: h.n * side,
                gap: h.gap - h.n.dot(end.v.velocity_at(p)) * model.dt,
                friction: model.pair_friction[pair],
                bounce: model.geoms[a].bounce.max(model.geoms[b].bounce),
                impulse: [0.0; 3],
                approach: 0.0,
                held: Held::default(),
                lasting: false,
                feature: h.feature,
            });
        }
        sunk
    }

    /// Put the contacts that `find_sunk` found among the others.
    fn add_found(&mut self) {
        for mut new in std::mem::take(&mut self.found) {
            let pair = (new.geom_a, new.geom_b);
            let at = self.contacts.partition_point(|c| (c.geom_a, c.geom_b) < pair);
            // The same name may stand for another place: all pairs of edges share two names. Then both count.
            let name = new.feature;
            let mut known = None;
            for c in self.contacts[at..].iter_mut().take_while(|c| (c.geom_a, c.geom_b) == pair) {
                if c.feature & !AGAIN == name {
                    new.feature |= AGAIN;
                    if (c.p - new.p).norm() < MARGIN {
                        known = Some(c);
                        break;
                    }
                }
            }
            match known {
                Some(c) => (c.p, c.n, c.gap) = (new.p, new.n, new.gap),
                None => self.contacts.insert(at, new),
            }
        }
    }

    /// Contacts are found where bodies are close before the step. Fast ones may pass beside each other instead: forget the
    /// contacts of those that would not meet if nothing touched them. If something does, `settle` finds that later.
    fn forget_missed(&mut self) {
        let model = self.shared_model();
        self.find_ways();
        self.look = self.look.wrapping_add(1);
        for i in 0..self.fast.len() {
            let (a, b) = model.pairs[self.fast[i] as usize];
            let at = self.contacts.partition_point(|c| (c.geom_a, c.geom_b) < (a, b));
            let n = self.contacts[at..].iter().take_while(|c| (c.geom_a, c.geom_b) == (a, b)).count();
            // Planes have no side. What touches already or does not come near needs no look.
            if n == 0 || [a, b].iter().any(|g| matches!(model.geoms[*g].shape, Shape::Plane | Shape::Terrain)) || self.contacts[at..at + n].iter().any(|c| c.gap <= SUNK) {
                continue;
            }
            let v = [a, b].map(|g| model.geom_flight[g].map_or_else(|| self.base_twist(g), |(k, _)| {
                let j = &model.joints[model.spins[k].joint];
                let (q, v) = (&self.tree.q[j.qadr..], &self.tree.v[j.vadr..]);
                let (from, w) = (v3(q[0], q[1], q[2]), v3(v[3], v[4], v[5]));
                Sv { a: w, l: v3(v[0], v[1], v[2]) - w.cross(from) }
            }));
            let v = Sv { a: v[1].a - v[0].a, l: v[1].l - v[0].l };
            if self.contacts[at..at + n].iter().all(|c| c.gap + c.n.dot(v.velocity_at(c.p)) * model.dt > 0.0) {
                continue;
            }
            self.found.clear();
            let round = is_round(&model.geoms[a].shape) || is_round(&model.geoms[b].shape);
            if self.find_sunk_pair(i) <= SUNK && (round || !self.just_meet(at..at + n, v)) {
                self.contacts.drain(at..at + n);
                self.missed.push(self.fast[i]);
            }
        }
        self.found.clear();
    }

    /// Do the bodies of these contacts touch within the step on the sides that face each other now? That may be less, or
    /// shorter, than what `find_sunk_pair` looks for. `v` is how the second one moves, seen from the first one.
    fn just_meet(&mut self, contacts: std::ops::Range<usize>, v: Sv) -> bool {
        let model = self.shared_model();
        let (a, b) = (self.contacts[contacts.start].geom_a, self.contacts[contacts.start].geom_b);
        let (sa, sb) = (&model.geoms[a].shape, &model.geoms[b].shape);
        let mut hits = std::mem::take(&mut self.hits);
        let mut touch = |pa: &Pose, pb: &Pose| {
            hits.clear();
            collide(sa, pa, sb, pb, 0.0, &mut hits);
            hits.retain(|h| h.gap < 0.0);
            (!hits.is_empty(), hits.iter().any(|h| self.contacts[contacts.clone()].iter().any(|c| h.n.dot(c.n) > 0.5)))
        };
        // Most do so when the first contact closes, if nothing turned.
        let closed = self.contacts[contacts.clone()].iter().map(|c| c.gap / (-c.n.dot(v.velocity_at(c.p)) * model.dt));
        let first = closed.filter(|t| (0.0..=1.0).contains(t)).fold(1.0, f64::min);
        let soon = (first + 1e-3).min(1.0);
        let mut meet = touch(&self.flown_pose(a, soon), &self.flown_pose(b, soon)).1;
        // The turn is taken as even over each of so many parts of the step.
        let parts = [a, b].map(|g| self.turns(g)).into_iter().max().unwrap() as f64;
        let mut paths = [a, b].map(|g| self.path(g, 0.0, 1.0 / parts));
        let mut end = 1.0 / parts;
        let mut looks = 0;
        let mut t = 0.0;
        while !meet {
            let (pa, pb) = (paths[0].at(t), paths[1].at(t));
            let (gap, along) = gap_between(sa, &pa, sb, &pb);
            // Contacts have the last word.
            if gap < 0.0 {
                let (hit, facing) = touch(&pa, &pb);
                if hit {
                    meet = facing;
                    break;
                }
            }
            if t >= 1.0 {
                break;
            }
            // They pass each other so closely for so long that they count as touching.
            looks += 1;
            if looks == 128 {
                meet = true;
            }
            let free = along.map_or(0.0, |n| apart_for(sa, &paths[0], sb, &paths[1], t, n, end - t));
            t = (t + free.max(1.0 / 2048.0)).min(end);
            if t >= end && end < 1.0 {
                end = (((end * parts).round() + 1.0) / parts).min(1.0);
                paths = [a, b].map(|g| self.path(g, t, end));
            }
        }
        self.hits = hits;
        meet
    }

    /// Into how many parts of a step the turn of a geom has to be cut to be even in each to 0.05 mrad or so, and less than
    /// half a turn. A body with different moments of inertia tumbles.
    fn turns(&self, geom: usize) -> usize {
        let Some((k, _)) = self.model.geom_flight[geom] else { return 1 };
        let (f, spin) = (&self.tree.flights[k], &self.model.spins[k]);
        let w = f.kick + self.landed[k].1.v.a - f.w;
        let turn = w.norm() * self.model.dt;
        // An even turn between both ends of a time t is wrong by t^2 / 8 times the angular acceleration in between.
        let x = (self.tree.turned(&self.model, k, 0.0) * spin.axes).conj().rotate(w * self.model.dt);
        let bend = v3(spin.rates.x * x.y * x.z, spin.rates.y * x.z * x.x, spin.rates.z * x.x * x.y).norm();
        (0.5 * turn).max((bend * (1.0 / (8.0 * 5e-5))).sqrt()).ceil().clamp(1.0, 64.0) as usize
    }

    /// The way of a geom between two parts of the step with an even turn, as `find_sunk_pair` saw it last.
    fn path(&self, geom: usize, from: f64, to: f64) -> Path {
        if let Some((k, _)) = self.model.geom_flight[geom] {
            let (flight, start) = (&self.landed[k].1, self.flown_pose(geom, from));
            let turn = (self.flown_pose(geom, to).q * start.q.conj()).to_rotvec() * (1.0 / (to - from));
            return Path { from, start, center: flight.from + flight.way * from, way: flight.way, turn };
        }
        let (body, start) = (self.model.geoms[geom].body, self.carried_pose(geom, from));
        if self.is_link(geom) {
            let (center, way, turn) = self.screw(body, self.tree.geom_pose[geom].p);
            return Path { from, start, center: center + way * from, way, turn };
        }
        if !self.gliding || body == WORLD {
            return Path { from, start, center: start.p, way: V3::ZERO, turn: V3::ZERO };
        }
        let root = self.model.root_of(body);
        let (way, turn) = (self.glide[root].0 * self.model.dt, self.glide[root].1 * self.model.dt);
        Path { from, start, center: self.tree.pose[root].p + way * from, way, turn }
    }

    /// Pose of a geom after the part `t` of the step, as `find_sunk_pair` saw it last. The center of mass of a free body
    /// goes straight on.
    fn flown_pose(&self, geom: usize, t: f64) -> Pose {
        let Some((k, local)) = self.model.geom_flight[geom] else { return self.carried_pose(geom, t) };
        let end = &self.landed[k].1;
        if t == 1.0 {
            return end.pose * local;
        }
        let q = self.tree.turned(&self.model, k, t);
        Pose { p: end.from + end.way * t - q.rotate(self.model.spins[k].com), q } * local
    }

    /// Find contacts where fast bodies sink into each other within the step. Returns how far they do at most.
    fn find_sunk(&mut self) -> f64 {
        self.look = self.look.wrapping_add(1);
        self.found.clear();
        self.too_deep = false;
        let mut sunk = 0.0f64;
        for i in 0..self.fast.len() {
            let deep = self.find_sunk_pair(i);
            let (a, b) = self.model.pairs[self.fast[i] as usize];
            let thin = self.model.geoms[a].shape.inner_radius().min(self.model.geoms[b].shape.inner_radius());
            // The deepest place may be on the way, not at its end.
            self.too_deep |= deep > 0.25 * CUT * thin;
            sunk = sunk.max(deep);
        }
        sunk
    }

    fn find_sunk_pair(&mut self, i: usize) -> f64 {
        let mut hits = std::mem::take(&mut self.hits);
        let sunk = self.find_sunk_hits(i, &mut hits);
        self.hits = hits;
        sunk
    }

    fn find_sunk_hits(&mut self, i: usize, hits: &mut Vec<Hit>) -> f64 {
        let model = self.shared_model();
        let look = self.look;
        let mut sunk = 0.0f64;
        let pair = self.fast[i] as usize;
        let (a, b) = model.pairs[pair];
        let round = is_round(&model.geoms[a].shape) || is_round(&model.geoms[b].shape);
        // What stopped may have done so where it still touches something that it would have left behind.
        let robots = model.geom_flight[a].is_none() && model.geom_flight[b].is_none();
        if self.goes[a] + self.goes[b] < if robots || round { MARGIN } else { STILL } && !self.missed.contains(&self.fast[i]) {
            return 0.0;
        }
        if [a, b].iter().any(|g| matches!(model.geoms[*g].shape, Shape::Terrain)) {
            return self.find_sunk_ground(pair, hits);
        }
        // Balls and capsules stay on their side of the contacts that they have within the margin.
        let closer = self.course[b].0 - self.course[a].0;
        let least = MARGIN.max(self.fast_apart[i]) - self.course[a].1 - self.course[b].1;
        if round && least > 0.0 && closer.dot(closer) < least * least && !self.missed.contains(&self.fast[i]) {
            return 0.0;
        }
        let (ga, gb) = (&model.geoms[a], &model.geoms[b]);
        let start = [a, b].map(|g| self.geom_at_start(g));
        let end = [a, b].map(|g| match model.geom_flight[g] {
            Some((k, local)) => {
                if self.landed[k].0 != look {
                    self.landed[k] = (look, self.lands(k));
                }
                let to = &self.landed[k];
                Landed { pose: to.1.pose * local, ..to.1 }
            }
            None => {
                let pose = self.carried_pose(g, 1.0);
                let (from, way) = if self.is_link(g) { (self.tree.geom_pose[g].p, pose.p - self.tree.geom_pose[g].p) } else { (V3::ZERO, V3::ZERO) };
                Landed { pose, v: self.base_twist(g), from, way }
            }
        });
        let between = |i: usize, t: f64| self.flown_pose([a, b][i], t);
        // How much further a corner may be in the middle of its turn than on the straight line.
        let bulge = |i: usize| {
            let (turn, radius) = ((end[i].v.a * model.dt).norm(), model.geoms[[a, b][i]].shape.bounding_radius());
            // Bodies on joints go along an arc themselves.
            let arc = if model.geom_flight[[a, b][i]].is_none() { end[i].way.norm() } else { 0.0 };
            0.125 * turn * (turn * radius + arc)
        };
        let way = self.tree.way[a] + self.tree.way[b];
        let radii = ga.shape.bounding_radius() + gb.shape.bounding_radius();
        let far = (end[1].pose.p - end[0].pose.p).norm() > radii;
        let before = Before { a: start[0], b: start[1], way };
        hits.clear();
        let found = if far || round { Sunk::No } else { collide_sunk(&ga.shape, &end[0].pose, &gb.shape, &end[1].pose, before, SUNK, MARGIN, hits) };
        // The part of the way after which the contacts are what was found.
        let part = match found {
            // What turns far may reach further in between than at both ends.
            Sunk::Never if bulge(0) + bulge(1) < 10.0 * SUNK => return 0.0,
            Sunk::By(deep) => {
                sunk = sunk.max(deep);
                1.0
            }
            Sunk::Through => {
                sunk = sunk.max(way);
                0.0
            }
            // The gap between a ball or a capsule and another shape is known everywhere on the way.
            _ if round => {
                let turn = self.course[a].1 + self.course[b].1;
                let thin = ga.shape.inner_radius().min(gb.shape.inner_radius());
                let poses = |t: f64| match t {
                    0.0 => (start[0], start[1]),
                    1.0 => (end[0].pose, end[1].pose),
                    _ => (between(0, t), between(1, t)),
                };
                let least = |t: f64, hits: &mut Vec<Hit>| {
                    hits.clear();
                    let (a, b) = poses(t);
                    collide(&ga.shape, &a, &gb.shape, &b, MARGIN, hits);
                    hits.iter().fold(0.0f64, |least, h| least.min(h.gap))
                };
                // Nearly all go so little that the end tells everything.
                if 2.0 * (closer.norm() + turn) <= thin {
                    let last = least(1.0, hits);
                    // Unless they were closer to each other on the way, and part again.
                    let parting = !hits.is_empty() && hits.iter().all(|h| h.n.dot(closer) > 0.0);
                    if (last >= -SUNK || last >= least(0.0, hits) - SUNK)
                        && !(parting && self.fast_apart[i] > SUNK && least(1.0 - 1e-3, hits) < last)
                    {
                        return 0.0;
                    }
                }
                hits.clear();
                let Some(t) = first_touch(&ga.shape, &gb.shape, poses, closer, turn, MARGIN, hits) else { return 0.0 };
                let rest = 1.0 - t;
                // How much deeper than there do they get into each other, in steps that no thin part can hide in?
                let old = least(t, hits);
                let parts = (2.0 * rest * (closer.norm() + turn) / thin).ceil().clamp(1.0, 256.0);
                let at = |i: usize| if i as f64 == parts { 1.0 } else { t + rest * i as f64 / parts };
                let most = (1..=parts as usize).map(|i| least(at(i), hits)).fold(old, f64::min);
                let mut deep = old - most;
                let mut until = None;
                if deep <= SUNK {
                    // They may graze each other between two looks. On a straight way the gap of convex shapes has one valley.
                    // A ball of radius r that another surface cuts along x reaches x^2 / 8r into it at most.
                    let (mut lo, mut hi) = (t, at(1));
                    let along = (hi - lo) * (closer.norm() + turn);
                    if along * along < 8.0 * thin * SUNK || least(t + 0.01 * (hi - t), hits) >= old {
                        return 0.0;
                    }
                    for _ in 0..10 {
                        let (x, y) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                        if least(x, hits) <= least(y, hits) { hi = y } else { lo = x }
                    }
                    until = Some(0.5 * (lo + hi));
                    deep = old - least(0.5 * (lo + hi), hits);
                    if deep <= SUNK {
                        return 0.0;
                    }
                }
                sunk = sunk.max(deep);
                // The contact at the end is good if they were apart across its plane at the start. Else they have passed
                // each other already, and it would let them go on.
                let stops = until.is_none() && deep < CUT * thin && least(1.0, hits) == most && {
                    let v = |i: usize, p: V3| match model.geom_flight[[a, b][i]] {
                        Some(_) => end[i].v.velocity_at(p),
                        None => self.point_velocity([a, b][i], p),
                    };
                    hits.iter().filter(|h| h.gap < -SUNK).all(|h| h.gap - h.n.dot(v(1, h.p) - v(0, h.p)) * model.dt > -SUNK)
                };
                if stops {
                    1.0
                } else {
                    // The side that they meet is clear only soon after they do. Where a capsule turns, a little later tells
                    // more about where that leads.
                    let turns = matches!(ga.shape, Shape::Capsule { .. }) || matches!(gb.shape, Shape::Capsule { .. });
                    let enough = old - if turns { SUNK.max((CUT * thin).min(0.5 * deep)) } else { SUNK };
                    let (mut lo, mut hi) = match until {
                        Some(end) => (t, end),
                        None => {
                            let i = (1..=parts as usize).find(|&i| least(at(i), hits) < enough).unwrap_or(1);
                            (at(i - 1), at(i))
                        }
                    };
                    for _ in 0..8 {
                        let middle = 0.5 * (lo + hi);
                        if least(middle, hits) < enough { hi = middle } else { lo = middle }
                    }
                    least(hi, hits);
                    hi
                }
            }
            // Did they pass through each other and come out again?
            Sunk::Never | Sunk::No => {
                if way <= ga.shape.inner_radius() + gb.shape.inner_radius() {
                    return 0.0;
                }
                let Some((t, deep)) = collide_between(&ga.shape, &gb.shape, &before, |t| (between(0, t), between(1, t)), SUNK, hits) else {
                    return 0.0;
                };
                sunk = sunk.max(deep);
                t
            }
        };
        let moves = [a, b].map(|g| model.geom_flight[g].is_some() || self.is_link(g));
        let back = match moves {
            [true, true] => (end[0].way + end[1].way) * 0.5,
            _ => end[0].way + end[1].way,
        };
        for h in hits {
            // Seen from where the bodies are now. The gap is what it would have to be now, so that the velocities
            // that lead there leave what was found there.
            let p = h.p - back * part;
            let v = |i: usize| match model.geom_flight[[a, b][i]] {
                Some(_) => end[i].v.velocity_at(p),
                None => self.point_velocity([a, b][i], p),
            };
            let gap = h.gap - h.n.dot(v(1) - v(0)) * (model.dt * part);
            self.found.push(Contact {
                geom_a: a,
                geom_b: b,
                p,
                n: h.n,
                gap,
                friction: model.pair_friction[pair],
                bounce: ga.bounce.max(gb.bounce),
                impulse: [0.0; 3],
                approach: 0.0,
                held: Held::default(),
                lasting: false,
                feature: h.feature,
            });
        }
        sunk
    }

    /// Find the impulses of contacts, joint limits, and dry friction, and apply them to `v`.
    ///
    /// The solver works on w = sqrt(D) L v, where M = L^T D L is the factored mass matrix. There
    /// the mass matrix is the identity: the same numbers tell how fast the velocities move a
    /// contact and what its impulse does to them, and only the coordinates between a contact and
    /// the root of its tree take part.
    fn solve_constraints(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        self.limits.clear();
        self.column.clear();
        self.column_dof.clear();
        self.touches.clear();
        self.packed.clear();
        self.packed_dof.clear();
        self.column.extend_from_slice(&self.tree.dry_column);
        self.column_dof.extend_from_slice(&model.dry_dofs);
        let mut dry = 0;

        // Gaps as small as the solver's own errors stay open. Closing them would move the bodies, and
        // the next time step would have to solve for stopping them again, without end.
        let rest_gap = REST_GAP * SOLVED * (model.gravity.norm() * dt).max(1e-3) * dt;
        // Positive gap: may close it exactly this step. Negative gap: push out gently.
        let target = |gap: f64| -(gap - rest_gap).max(0.0) / dt;
        let mut pushed = false;
        for (joint, j) in model.joints.iter().enumerate() {
            if j.kind == JointKind::Free {
                continue;
            }
            let old = std::mem::take(&mut self.joint_held[joint]);
            // Columns of joints with dry friction are there already.
            let known = (j.friction > 0.0).then_some(dry);
            let mut column = known.map(|i| {
                dry += 1;
                let at = model.dry_at[i];
                (at, model.dry_at[i + 1] - at, self.tree.dry_influence[i * model.dry.len() + i])
            });
            let mut row = |sim: &mut Sim, kind: usize, sign: f64, target: f64, bound: f64| {
                let (at, len, diag) = *column.get_or_insert_with(|| sim.joint_column(j.vadr));
                let inv_diag = inverse(diag);
                let mut held = old[kind];
                let lambda = if bound > 0.0 { held.start[0].clamp(-bound, bound) } else { held.start[0] };
                held.start[0] = lambda;
                sim.limits.push(Row {
                    at, len, sign, diag, inv_diag, target, lambda, held, bound, step: 0.0, search: 0.0, joint, kind, known,
                });
            };
            if j.friction > 0.0 {
                row(self, 0, 1.0, 0.0, j.friction * dt);
            }
            let Some((lo, hi)) = j.limit else { continue };
            let q = self.tree.q[j.qadr];
            for (kind, gap, sign) in [(1, q - lo, 1.0), (2, hi - q, -1.0)] {
                if self.limit_acts(j, gap, sign) {
                    row(self, kind, sign, target(gap), 0.0);
                    pushed |= apart(gap, dt) > 0.0;
                }
            }
        }
        if self.limits.is_empty() && self.contacts.is_empty() {
            return;
        }
        self.w.copy_from_slice(&self.tree.free_w);
        self.bounces.clear();
        // Contacts between the same bodies with the same normal follow each other.
        let (mut same, mut more) = (0, 0);
        for i in 0..self.contacts.len() {
            let c = self.contacts[i];
            let (a, b) = (model.geoms[c.geom_a].body, model.geoms[c.geom_b].body);
            if more > 0 {
                (same, more) = (same + 1, more - 1);
            } else {
                same = 0;
                more = self.contacts[i + 1..]
                    .iter()
                    .take_while(|o| (o.geom_a, o.geom_b, o.n) == (c.geom_a, c.geom_b, c.n))
                    .count();
            }
            let (t1, t2) = c.n.tangents();
            let drift = self.touch((a, b), c.p, [c.n, t1, t2], c.friction, c.impulse, (same, more))[0];
            let t = &mut self.touches[i];
            t.target[0] += target(c.gap);
            pushed |= apart(c.gap, dt) > 0.0;
            let speed = t.velocity(&self.packed, &self.packed_dof, &self.w)[0] + drift;
            self.contacts[i].approach = -speed;
            // Hits this step, and fast enough to leave again: resting contacts stay quiet.
            if c.bounce > 0.0 && c.gap + speed * dt < 0.0 && speed < -BOUNCE_SPEED {
                if self.bounces.is_empty() {
                    let mut gain = std::mem::take(&mut self.search_w);
                    gain.clone_from(&self.tree.bias);
                    // A base that starts or stops does so at once, not as forces do it that act through the step.
                    for (x, &t) in gain.iter_mut().zip(&model.dof_tree) {
                        if self.jolted.get(t as usize).is_some_and(|j| *j) {
                            *x = 0.0;
                        }
                    }
                    self.whiten(&mut gain);
                    self.search_w = gain;
                }
                // Velocities are those in the middle of a step. A body that touches after the part t of it has gained only
                // what forces give until then, and gets the rest after the bounce: as if the wall moved at this speed.
                // But the own motion of what whirls is no force that gives energy.
                let trees = [a, b].map(|b| model.body_last_dof[b].map(|d| model.dof_tree[d]));
                let whirls = model.chained && self.whirls(&trees);
                let t = &mut self.touches[i];
                let lead = (0.5 - (c.gap / (-speed * dt)).max(0.0)) * t.velocity(&self.packed, &self.packed_dof, &self.search_w)[0];
                self.bounces.push((i, t.target[0], if whirls { 0.0 } else { lead }));
                t.target[0] = t.target[0].max(-c.bounce * speed + (1.0 + c.bounce) * lead - drift);
            }
        }

        if !self.bounces.is_empty() {
            self.leave_the_rest();
        }
        let mut first = self.solve_from_last();
        if !self.bounces.is_empty() {
            first = first.max(self.tame_bounces());
        }
        for (c, t) in self.contacts.iter_mut().zip(&self.touches) {
            c.lasting = c.impulse[0] > 0.0;
            c.impulse = [t.lambda[0], t.lambda[1], t.lambda[2]];
            c.held.note(c.impulse, first);
        }
        if self.gliding {
            self.turn_held();
        }
        for r in &mut self.limits {
            r.held.note([r.lambda], first);
            self.joint_held[r.joint][r.kind] = r.held;
        }
        // Back to the velocities of the coordinates. Those that nothing touched stay as they were.
        for i in 0..model.nv {
            let x = (self.w[i] - self.tree.free_w[i]) * self.tree.inv_root[i];
            self.pushed[model.dof_tree[i] as usize] |= x != 0.0;
            let x = row(&self.tree.mass, model, i).fold(x, |x, (l, j)| madd(-l, self.tree.free_w[j], x));
            self.tree.free_w[i] = x;
            self.tree.v[i] += x;
        }
        self.shifted = false;
        if pushed {
            self.part();
        }
        self.late = false;
        if !self.shifted && !self.bounces.is_empty() {
            self.take_back();
        }
    }

    /// The pairs of geoms with contacts that bounce: the range of their contacts, the part of the step after which the first
    /// one touches, and the trees that move. Not those on moving bases, which go on while something bounces off.
    fn bouncing_pairs(&self) -> Vec<(std::ops::Range<usize>, f64, [Option<u32>; 2])> {
        let (model, dt) = (&self.model, self.model.dt);
        let pair = |c: &Contact| (c.geom_a, c.geom_b);
        let mut out: Vec<(std::ops::Range<usize>, f64, [Option<u32>; 2])> = vec![];
        for &(i, ..) in &self.bounces {
            let c = &self.contacts[i];
            let t = (c.gap / (c.approach * dt)).max(0.0);
            if let Some(last) = out.last_mut().filter(|x| x.0.contains(&i)) {
                last.1 = last.1.min(t);
                continue;
            }
            let bodies = [c.geom_a, c.geom_b].map(|g| model.geoms[g].body);
            let trees = bodies.map(|b| model.body_last_dof[b].map(|d| model.dof_tree[d]));
            let loose = |b: usize| model.body_last_dof[b].is_none() || model.spinning[b];
            if bodies.iter().all(|&b| loose(b)) || !self.glides(c.geom_a) && !self.glides(c.geom_b) && trees[0] != trees[1] {
                let first = self.contacts.partition_point(|x| pair(x) < pair(c));
                out.push((first..first + self.contacts[first..].iter().take_while(|x| pair(x) == pair(c)).count(), t, trees));
            }
        }
        out
    }

    /// Does contact `i`, not one of these, touch one of these trees?
    fn meets(&self, i: usize, own: &std::ops::Range<usize>, trees: &[Option<u32>; 2]) -> bool {
        let (c, model) = (&self.contacts[i], &self.model);
        let tree = |g: usize| model.body_last_dof[model.geoms[g].body].map(|d| model.dof_tree[d]);
        !own.contains(&i) && [c.geom_a, c.geom_b].iter().any(|&g| tree(g).is_some_and(|t| trees.contains(&Some(t))))
    }

    /// Does a joint of these trees turn so far in this step that ways do not add up any more? Loose bodies may.
    fn whirls(&self, trees: &[Option<u32>; 2]) -> bool {
        let model = &self.model;
        model.turning.iter().any(|&d| self.tree.v[d] * self.tree.v[d] > model.hurry && trees.contains(&Some(model.dof_tree[d])))
    }

    /// Does a limit or dry friction hold a joint of these trees?
    fn holds(&self, trees: &[Option<u32>; 2]) -> bool {
        self.limits.iter().any(|r| r.lambda != 0.0 && trees.contains(&Some(self.model.dof_tree[self.column_dof[r.at] as usize])))
    }

    /// A corner that bounces turns the body, and others come down. They have only the rest of the step for that, from where
    /// they are when the first one touches: see `take_back`.
    fn leave_the_rest(&mut self) {
        let dt = self.model.dt;
        let rest_gap = REST_GAP * SOLVED * (self.model.gravity.norm() * dt).max(1e-3) * dt;
        let closing = |gap: f64| (gap - rest_gap).max(0.0);
        for (own, t, trees) in self.bouncing_pairs() {
            if own.len() == 1 || (0..self.contacts.len()).any(|i| self.meets(i, &own, &trees)) {
                continue;
            }
            for i in own {
                let c = &self.contacts[i];
                let gap = c.gap - t * dt * c.approach;
                if gap > 0.0 && !self.bounces.iter().any(|b| b.0 == i) {
                    let x = &mut self.touches[i].target[0];
                    // The start of the target is the drift of moving bases.
                    *x = x.min(*x + closing(c.gap) / dt - closing(gap) / ((1.0 - t).max(1e-3) * dt));
                }
            }
        }
    }

    /// What bounces does so when it touches, within the step, and not from the start of it: it would rise too high by that.
    /// Take back the way that its impulses add before. Only for a body or a robot that touches one other thing: impulses of
    /// several that cancel out would no longer do so if they acted at different times.
    fn take_back(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        self.shift.clear();
        self.shift.resize(model.nv, 0.0);
        for (own, mut t, trees) in self.bouncing_pairs() {
            if t == 0.0 || self.holds(&trees) || self.whirls(&trees) || (0..self.contacts.len()).any(|i| self.contacts[i].impulse[0] != 0.0 && self.meets(i, &own, &trees)) {
                continue;
            }
            let mut back = std::mem::take(&mut self.search_w);
            back.clear();
            back.resize(model.nv, 0.0);
            for t in &self.touches[own.clone()] {
                t.push(t.lambda, &self.packed, &self.packed_dof, &mut back);
            }
            // No other corner may sink in by that.
            for k in own {
                let speed = |w: &[f64]| self.touches[k].velocity(&self.packed, &self.packed_dof, w)[0];
                let c = &self.contacts[k];
                let drift = if self.gliding {
                    let [a, b] = [c.geom_a, c.geom_b].map(|g| self.base_velocity(model.geoms[g].body, c.p));
                    c.n.dot(b - a)
                } else {
                    0.0
                };
                let (room, takes) = (c.gap + dt * (speed(&self.w) + drift), dt * speed(&back));
                if takes > 0.0 && takes * t > room.max(0.0) {
                    t = room.max(0.0) / takes;
                }
            }
            self.shift.iter_mut().zip(&back).for_each(|(x, b)| *x -= t * b);
            self.search_w = back;
            self.late = true;
        }
        self.shifted = self.late;
        if self.late {
            self.unwhiten_shift();
        }
    }

    /// From what the solver keeps to velocities of the coordinates.
    fn unwhiten_shift(&mut self) {
        for i in 0..self.shift.len() {
            let x = self.shift[i] * self.tree.inv_root[i];
            self.shift[i] = row(&self.tree.mass, &self.model, i).fold(x, |x, (l, j)| madd(-l, self.shift[j], x));
        }
    }

    /// Bodies that turn together, as on a turntable, take the friction between them along. The tangents of a contact stay
    /// where they are. Only for worlds with moving bases: in a `Team` the others have no fresh `body_v` here.
    fn turn_held(&mut self) {
        let mut contacts = std::mem::take(&mut self.contacts);
        for c in contacts.iter_mut().filter(|c| c.impulse[1] != 0.0 || c.impulse[2] != 0.0) {
            let [a, b] = [c.geom_a, c.geom_b].map(|g| {
                let body = self.model.geoms[g].body;
                if body == WORLD { 0.0 } else { self.angular_velocity(body).dot(c.n) }
            });
            if a * b > 0.0 {
                let turn = if a.abs() < b.abs() { a } else { b };
                let (sin, cos) = (turn * self.model.dt).sin_cos();
                let along = |x: [f64; 3]| [x[0], cos * x[1] - sin * x[2], sin * x[1] + cos * x[2]];
                (c.held.start, c.held.mean) = (along(c.held.start), along(c.held.mean));
            }
        }
        self.contacts = contacts;
    }

    /// Bodies that hit several others at once cannot always leave each of them as fast as they came. In a narrow slot
    /// nothing solves all contacts, and in a chain of balls the speeds add up to more energy than there was. Then take
    /// a mean of two solutions, the one with bounces and one without. Both push within the friction cones, which are
    /// convex, and none of their contacts closes further than it may, so this holds for each mean of them. The energy
    /// is a quadratic function of their shares: bounce as much as it allows. Bodies that do not touch each other
    /// have shares of their own. Moving bases may give as much as the work that they do. Returns the same as `solve`, or 0 if all bounces are fine.
    fn tame_bounces(&mut self) -> f64 {
        let model = self.shared_model();
        // Bodies that hang together, by the least number of their trees.
        let mut group: Vec<u32> = (0..model.trees as u32).collect();
        let find = |group: &[u32], mut t: u32| {
            while group[t as usize] != t {
                t = group[t as usize];
            }
            t
        };
        let tree = |t: &Touch, dofs: &[u32]| dofs[t.at..t.at + t.len].iter().map(|&d| model.dof_tree[d as usize]).fold((u32::MAX, 0), |(lo, hi), t| (lo.min(t), hi.max(t)));
        for t in &self.touches {
            if t.len > 0 {
                let (a, b) = tree(t, &self.packed_dof);
                let (a, b) = (find(&group, a), find(&group, b));
                group[a.max(b) as usize] = a.min(b);
            }
        }
        let group: Vec<usize> = (0..model.trees as u32).map(|t| find(&group, t) as usize).collect();
        let of = |d: usize| group[model.dof_tree[d] as usize];
        // Impulses act before the bodies turn by themselves in this step, and so they change the energy.
        let mut before = vec![0.0; model.nv];
        for (spin, f) in model.spins.iter().zip(&self.tree.flights) {
            let at = model.joints[spin.joint].vadr;
            let turn = f.kick - f.w;
            let shift = -turn.cross(f.arm);
            before[at..at + 6].copy_from_slice(&[shift.x, shift.y, shift.z, turn.x, turn.y, turn.z]);
        }
        self.whiten(&mut before);
        let energy = |w: &[f64]| {
            let mut sum = vec![0.0; model.trees];
            for (d, (w, b)) in w.iter().zip(&before).enumerate() {
                sum[of(d)] += (w + b) * (w + b);
            }
            sum
        };
        let (free, full) = (energy(&self.tree.free_w), energy(&self.w));
        // Moving bases do work on those they push, and only as much as that may be added.
        let work = |sim: &Sim| {
            let mut sum = vec![0.0; model.trees];
            if sim.gliding {
                for (t, c) in sim.touches.iter().zip(&sim.contacts).filter(|(t, _)| t.len > 0) {
                    let [a, b] = [c.geom_a, c.geom_b].map(|g| sim.base_velocity(model.geoms[g].body, c.p));
                    let ((t1, t2), l) = (c.n.tangents(), t.lambda);
                    sum[of(sim.packed_dof[t.at] as usize)] += 2.0 * (c.n * l[0] + t1 * l[1] + t2 * l[2]).dot(a - b);
                }
            }
            for &(i, _, lead) in &sim.bounces {
                let t = &sim.touches[i];
                if t.len > 0 {
                    sum[of(sim.packed_dof[t.at] as usize)] += 2.0 * t.lambda[0] * lead;
                }
            }
            sum
        };
        let given = work(self);
        let more = |g: usize| full[g] - free[g] - given[g] > 1e-6 * (free[g] + given[g].abs());
        let mut bad: Vec<bool> = (0..model.trees).map(|g| more(g) || full[g].is_nan()).collect();
        let mut unsolved = vec![false; model.trees];
        for &(i, plain, _) in &self.bounces {
            let t = &self.touches[i];
            let speed = t.velocity(&self.packed, &self.packed_dof, &self.w)[0];
            if t.len > 0 && !(speed >= plain - 0.01 * t.target[0].abs()) {
                let g = of(self.packed_dof[t.at] as usize);
                (bad[g], unsolved[g]) = (true, true);
            }
        }
        // Contacts on both sides of a body may also press against each other without end, with fine speeds.
        let mut change = vec![0.0; model.trees];
        for (d, (w, free)) in self.w.iter().zip(&self.tree.free_w).enumerate() {
            change[of(d)] += (w - free) * (w - free);
        }
        for t in self.touches.iter().filter(|t| t.len > 0) {
            let g = of(self.packed_dof[t.at] as usize);
            if t.lambda[0] * t.lambda[0] * t.diag[0] > 1e4 * change[g].max(1e-12) {
                (bad[g], unsolved[g]) = (true, true);
            }
        }
        let bounced = |i: usize| of(self.packed_dof[self.touches[i].at] as usize);
        if !self.bounces.iter().any(|&(i, ..)| self.touches[i].len > 0 && bad[bounced(i)]) {
            return 0.0;
        }
        let bouncing = (self.w.clone(), self.touches.iter().map(|t| t.lambda).collect::<Vec<_>>(), self.limits.iter().map(|r| r.lambda).collect::<Vec<_>>());
        for &(i, target, _) in &self.bounces {
            self.touches[i].target[0] = target;
        }
        for (c, t) in self.contacts.iter().zip(&mut self.touches) {
            let start = |k: usize| if t.inv_diag[k] > 0.0 { c.impulse[k] } else { 0.0 };
            (t.lambda, t.step, t.search) = ([start(0), start(1), start(2), 0.0], [0.0; 4], [0.0; 4]);
        }
        for r in &mut self.limits {
            (r.lambda, r.step, r.search) = (r.held.start[0], 0.0, 0.0);
        }
        let first = self.solve_from_last();
        // The largest share s with |w0 + s d|^2 no larger than before and what bases gave, or than without bounces.
        let none = energy(&self.w);
        let least = work(self);
        let (mut cross, mut square) = (vec![0.0; model.trees], vec![0.0; model.trees]);
        for (d, ((w0, w1), b)) in self.w.iter().zip(&bouncing.0).zip(&before).enumerate() {
            cross[of(d)] += (w0 + b) * (w1 - w0);
            square[of(d)] += (w1 - w0) * (w1 - w0);
        }
        let share: Vec<f64> = (0..model.trees)
            .map(|g| {
                if !bad[g] || unsolved[g] {
                    return if bad[g] { 0.0 } else { 1.0 };
                }
                let room = (free[g] + least[g] - none[g]).max(0.0);
                let cross = cross[g] - 0.5 * (given[g] - least[g]);
                let s = (room + cross * cross / square[g]).sqrt() / square[g].sqrt() - cross / square[g];
                if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 }
            })
            .collect();
        for (d, (w0, w1)) in self.w.iter_mut().zip(&bouncing.0).enumerate() {
            *w0 += share[of(d)] * (w1 - *w0);
        }
        for (t, with) in self.touches.iter_mut().zip(&bouncing.1) {
            if t.len > 0 {
                let s = share[of(self.packed_dof[t.at] as usize)];
                for (x, with) in t.lambda.iter_mut().zip(with) {
                    *x += s * (with - *x);
                }
            }
        }
        for (r, with) in self.limits.iter_mut().zip(&bouncing.2) {
            r.lambda += share[of(self.column_dof[r.at] as usize)] * (with - r.lambda);
        }
        first
    }

    /// Find the impulses, starting from those of the last step. Returns the same as `solve`.
    fn solve_from_last(&mut self) -> f64 {
        self.w.copy_from_slice(&self.tree.free_w);
        for t in &self.touches {
            if t.lambda[0] != 0.0 {
                t.push(t.lambda, &self.packed, &self.packed_dof, &mut self.w);
            }
        }
        for r in &self.limits {
            if r.lambda != 0.0 {
                r.push(r.lambda, &self.column, &self.column_dof, &mut self.w);
            }
        }
        let by_influence = self.count_influence();
        let first = self.solve(by_influence);
        // What was nearly solved from the start needs no check.
        if first > SMALL {
            self.weaken();
        }
        first
    }

    /// With the impulses l and the velocities w = f + d that they lead to, the solution has
    /// d^2 / 2 + f d - l (target speeds) < 0, whatever the friction, bounces and moving bases: otherwise the impulses do
    /// more work than there is to do. Those of the last step may be far too strong after a hit, and the solver may stop
    /// before it has made them good. Then take the part of them for which this is least.
    fn weaken(&mut self) {
        let model = self.shared_model();
        let free = &self.tree.free_w;
        // Work and square of the change of each tree.
        let mut sums = std::mem::take(&mut self.sums);
        sums.clear();
        sums.resize(model.trees, [0.0; 2]);
        let mut at = 0;
        for dofs in model.dof_tree.chunk_by(|a, b| a == b) {
            let both = self.w[at..at + dofs.len()].iter().zip(&free[at..]);
            let sum = &mut sums[dofs[0] as usize];
            *sum = both.fold(*sum, |[work, square], (w, f)| {
                let d = w - f;
                [work + f * d, square + d * d]
            });
            at += dofs.len();
        }
        let tree = |dof: u32| model.dof_tree[dof as usize];
        for t in self.touches.iter().filter(|t| t.lambda[0] != 0.0) {
            sums[tree(self.packed_dof[t.at]) as usize][0] -= (0..4).map(|k| t.target[k] * t.lambda[k]).sum::<f64>();
        }
        for r in &self.limits {
            sums[tree(self.column_dof[r.at]) as usize][0] -= r.target * r.lambda;
        }
        let too_much = |s: &[f64; 2]| s[0] + 0.5 * s[1] > 0.0;
        // What holds for each tree holds for those that touch each other.
        if sums.iter().any(too_much) {
            // Bodies that hang together, by the least number of their trees.
            let mut group = std::mem::take(&mut self.groups);
            group.clear();
            group.extend(0..sums.len() as u32);
            let find = |group: &[u32], mut t: u32| {
                while group[t as usize] != t {
                    t = group[t as usize];
                }
                t
            };
            for t in self.touches.iter().filter(|t| t.lambda[0] != 0.0) {
                let ends = [t.at, t.at + t.len - 1].map(|at| find(&group, tree(self.packed_dof[at])));
                group[ends[0].max(ends[1]) as usize] = ends[0].min(ends[1]);
            }
            for t in 0..sums.len() {
                let g = find(&group, t as u32);
                group[t] = g;
                if g as usize != t {
                    let sum = sums[t];
                    (0..2).for_each(|k| sums[g as usize][k] += sum[k]);
                }
            }
            if (0..sums.len()).any(|t| group[t] as usize == t && too_much(&sums[t])) {
                let part = |dof: u32| {
                    let sum = sums[group[tree(dof) as usize] as usize];
                    if too_much(&sum) { (-sum[0] / sum[1]).clamp(0.0, 1.0) } else { 1.0 }
                };
                for t in self.touches.iter_mut().filter(|t| t.lambda[0] != 0.0) {
                    let part = part(self.packed_dof[t.at]);
                    t.lambda.iter_mut().for_each(|l| *l *= part);
                }
                for r in &mut self.limits {
                    r.lambda *= part(self.column_dof[r.at]);
                }
                for (dof, (w, f)) in self.w.iter_mut().zip(free).enumerate() {
                    let part = part(dof as u32);
                    // Going there and back would round what stays as it is.
                    if part != 1.0 {
                        *w = f + part * (*w - f);
                    }
                }
            }
            self.groups = group;
        }
        self.sums = sums;
    }

    /// Move bodies that sank into each other apart, by the smallest motion that opens each contact and
    /// joint limit at some speed if this time step does not do so already, and closes none further than
    /// its gap. There is no friction in it, and only positions change: as velocities it would be energy
    /// from nowhere.
    fn part(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        self.parts.clear();
        let mut largest = 0.0f64;
        for (t, c) in self.touches.iter().zip(&self.contacts) {
            let drift = if self.gliding {
                let body = |g: usize| model.geoms[g].body;
                c.n.dot(self.base_velocity(body(c.geom_b), c.p) - self.base_velocity(body(c.geom_a), c.p))
            } else {
                0.0
            };
            let need = apart(c.gap, dt) - drift - t.velocity(&self.packed, &self.packed_dof, &self.w)[0];
            largest = largest.max(need);
            self.parts.push(Part { need, ..Part::default() });
        }
        for r in &self.limits {
            let mut need = f64::NEG_INFINITY;
            if let (1.., Some((lo, hi)), q) = (r.kind, model.joints[r.joint].limit, self.tree.q[model.joints[r.joint].qadr]) {
                let gap = if r.kind == 1 { q - lo } else { hi - q };
                need = apart(gap, dt) - r.velocity(&self.column, &self.column_dof, &self.w);
            }
            largest = largest.max(need);
            self.parts.push(Part { need, ..Part::default() });
        }
        let tolerance = (PUSH_ERROR * largest).max(PUSH_LEAST / dt);
        self.shifted = largest > tolerance;
        if !self.shifted {
            return;
        }
        // The same accelerated sweeps as in `iterate`, with one row for each contact.
        let n = model.nv;
        self.shift.clear();
        self.shift.resize(n, 0.0);
        self.search_w.clear();
        self.search_w.resize(n, 0.0);
        self.start_w.clear();
        self.start_w.resize(n, 0.0);
        let mut last_energy = f64::INFINITY;
        let sweeps = model.solver_iterations;
        let u = &mut self.shift;
        for k in 0..sweeps {
            let (mut energy, mut change) = (0.0, 0.0f64);
            let (touching, limits) = self.parts.split_at_mut(self.touches.len());
            for (p, r) in limits.iter_mut().zip(&self.limits) {
                let speed = r.velocity(&self.column, &self.column_dof, u);
                let new = (p.lambda + (p.need - speed) * r.inv_diag).max(0.0);
                p.step = new - p.lambda;
                p.lambda = new;
                if p.step != 0.0 {
                    r.push(p.step, &self.column, &self.column_dof, u);
                    energy += p.step * p.step * r.diag;
                    change = change.max((p.step * r.diag).abs());
                }
            }
            for (p, t) in touching.iter_mut().zip(&self.touches) {
                let range = t.at..t.at + t.len;
                let (rows, dofs) = (&self.packed[range.clone()], &self.packed_dof[range]);
                let speed = rows.iter().zip(dofs).fold(0.0, |s, (x, &i)| madd(x[0], u[i as usize], s));
                let new = (p.lambda + (p.need - speed) * t.inv_diag[0]).max(0.0);
                p.step = new - p.lambda;
                p.lambda = new;
                if p.step != 0.0 {
                    for (x, &i) in rows.iter().zip(dofs) {
                        u[i as usize] = madd(x[0], p.step, u[i as usize]);
                    }
                    energy += p.step * p.step * t.diag[0];
                    change = change.max((p.step * t.diag[0]).abs());
                }
            }
            if change <= tolerance || k + 1 == sweeps {
                break;
            }
            let beta = energy / last_energy;
            last_energy = energy;
            let beta = if k > 0 && beta <= 1.0 { beta } else { 0.0 };
            let keep = if k > 0 && beta == 0.0 { 0.0 } else { 1.0 };
            for p in &mut self.parts {
                let jump = beta * p.search;
                p.lambda += jump;
                p.search = keep * (jump + p.step);
            }
            for ((v, p), old) in u.iter_mut().zip(&mut self.search_w).zip(&mut self.start_w) {
                let (step, jump) = (*v - *old, beta * *p);
                *v += jump;
                *p = keep * (jump + step);
                *old = *v;
            }
        }
        self.unwhiten_shift();
        self.bound_shift(largest);
    }

    /// A contact with hardly any lever on a joint opens only by turns that its slope at the start of the step says
    /// nothing about. Trees move apart by no more than what holds for their joints: the rest is left to the next steps.
    fn bound_shift(&mut self, largest: f64) {
        let model = &self.model;
        self.sums.clear();
        self.sums.resize(model.trees, [0.0; 2]);
        for j in model.joints.iter().filter(|j| !model.spinning[j.body]) {
            let most = &mut self.sums[model.dof_tree[j.vadr] as usize][0];
            match j.kind {
                JointKind::Hinge => *most = most.max(self.shift[j.vadr].abs() * model.dt / PUSH_TURN),
                JointKind::Slide => *most = most.max(self.shift[j.vadr].abs() / (PUSH_SLIDE * largest)),
                JointKind::Free => {
                    let turn = v3(self.shift[j.vadr + 3], self.shift[j.vadr + 4], self.shift[j.vadr + 5]);
                    *most = most.max(turn.norm() * model.dt / PUSH_TURN);
                }
            }
        }
        for (u, &tree) in self.shift.iter_mut().zip(&model.dof_tree) {
            let most = self.sums[tree as usize][0];
            if most > 1.0 {
                *u /= most;
            }
        }
    }

    /// Move the bodies by what `part` found.
    fn shift_bodies(&mut self) {
        let model = self.shared_model();
        let dt = model.dt;
        // A loose body keeps the velocity of its center of mass, and its spin turns with it: then neither
        // its momentum nor its energy changes.
        for (&i, com) in model.loose.iter().zip(&model.loose_com) {
            let j = &model.joints[i];
            let at = |x: &[f64], k: usize| v3(x[k], x[k + 1], x[k + 2]);
            let (a, q) = (j.vadr, &self.tree.q[j.qadr + 3..]);
            let (turn, w) = (at(&self.shift, a + 3), at(&self.tree.v, a + 3));
            if turn == V3::ZERO || w == V3::ZERO {
                continue;
            }
            let turn = Quat::from_rotvec(turn * dt);
            let arm = Quat { w: q[0], v: at(q, 1) }.rotate(*com);
            let out = w.cross(arm);
            let mut spin = turn.rotate(w);
            if self.late {
                // After a hit it is the direction of the angular momentum that stays, and the energy.
                let now = Quat { w: q[0], v: at(q, 1) };
                let (axes, moments) = model.bodies[j.body].inertia.principal();
                let (now, then) = (now * axes, turn * now * axes);
                let x = now.conj().rotate(w);
                let momentum = now.rotate(v3(x.x * moments.x, x.y * moments.y, x.z * moments.z));
                let x = then.conj().rotate(momentum);
                let next = then.rotate(v3(x.x / moments.x, x.y / moments.y, x.z / moments.z));
                spin = next * (momentum.dot(w) / momentum.dot(next)).sqrt();
            }
            let v = at(&self.tree.v, a) + out - spin.cross(turn.rotate(arm));
            self.tree.v[a..a + 3].copy_from_slice(&v.array());
            self.tree.v[a + 3..a + 6].copy_from_slice(&spin.array());
        }
        let shift = std::mem::take(&mut self.shift);
        self.advance(&shift, dt);
        self.shift = shift;
    }

    /// Find the impulses, and the velocities `w` they lead to. Returns the largest change of a speed in the
    /// first sweep, in units of the tolerance: up to 1 nothing else was done.
    fn solve(&mut self, by_influence: bool) -> f64 {
        if !by_influence {
            return self.iterate(false);
        }
        // The solver only looks at speeds of constraints. Put them where it keeps velocities.
        std::mem::swap(&mut self.w, &mut self.speeds);
        let first = self.iterate(true);
        std::mem::swap(&mut self.w, &mut self.speeds);
        self.w.copy_from_slice(&self.tree.free_w);
        for t in &self.touches {
            if t.lambda[0] != 0.0 {
                t.push(t.lambda, &self.packed, &self.packed_dof, &mut self.w);
            }
        }
        for r in &self.limits {
            if r.lambda != 0.0 {
                r.push(r.lambda, &self.column, &self.column_dof, &mut self.w);
            }
        }
        first
    }

    /// Projected Gauss-Seidel sweeps, accelerated by a nonlinear conjugate gradient step
    /// between them (Silcowitz et al. 2010). Plain sweeps need far more iterations to carry
    /// weight through tall stacks or large mass ratios.
    fn iterate(&mut self, by_influence: bool) -> f64 {
        let model = self.shared_model();
        // More sweeps than this seldom help stacks: they need Newton steps.
        let faces = !by_influence && self.rests_on_faces();
        let sweeps = if faces { model.solver_iterations } else { model.solver_iterations.saturating_mul(2) };
        let mut last_energy = f64::INFINITY;
        let tolerance = SOLVED * (model.gravity.norm() * model.dt).max(1e-3);
        self.search_w.clear();
        self.search_w.resize(self.w.len(), 0.0);
        self.start_w.clone_from(&self.w);
        let (mut first, mut most) = (0.0, 0.0);
        // Bodies that hit each other in a heap need not come out as exact as bodies at rest: a hundredth of
        // the first change will do, and at most 40 um/s for 4 ms steps on earth. The time is better spent on
        // the few time steps that are far from solved.
        let mut goal = tolerance;
        let mut last_newton = f64::INFINITY;
        let mut stuck = 0;
        // Energies of the last sweeps.
        let mut past = [f64::INFINITY; 8];
        let mut refused = 0;
        let mut states = !0;
        // Error before the last jump, until the next sweep judges it.
        let mut jumped = None;
        // Number of sweeps at which Newton steps are worth a try.
        let mut due = match () {
            _ if by_influence => usize::MAX,
            _ if faces => SWEEPS - 1,
            // Without whole faces, sweeps alone are mostly faster and as exact.
            _ => usize::MAX,
        };
        self.newton.rest = self.newton.rest.saturating_sub(1);
        // Sweeps that Newton steps may still cost.
        let mut budget = sweeps as f64;
        for k in 0..sweeps {
            if k == 1 && !by_influence {
                self.arrange();
            }
            let (energy, change) = match by_influence {
                true => self.sweep_influence(),
                false if k > 0 => self.sweep_blocks(),
                false => self.sweep(),
            };
            if k == 0 {
                first = change / tolerance;
                most = energy;
                if !by_influence && !faces {
                    goal = (0.01 * change).clamp(tolerance, SMALL * tolerance);
                }
            }
            if let Some(before) = jumped.take() {
                // A jump supposed that no contact changes its state. Where that is far off, it may
                // land anywhere: go back unless the error fell.
                if !(energy < before || change <= tolerance && energy.is_finite()) {
                    self.jump.restore(&mut self.touches, &mut self.limits, &mut self.w);
                    if k + 1 == sweeps {
                        break;
                    }
                    self.start_w.copy_from_slice(&self.w);
                    refused += 1;
                    continue;
                }
            }
            // Nothing will come of constraints that contradict each other, like a body stuck in a gap
            // that is too small: each sweep pushes as hard as the one before.
            stuck = if (energy - last_energy).abs() < 1e-9 * energy { stuck + 1 } else { 0 };
            // Where many contacts hold a body with speeds that differ by less than anyone can see, they shift
            // their load among each other by the same little amount in each sweep. More sweeps gain nothing.
            let before = std::mem::replace(&mut past[k % 8], energy);
            let idle = change <= SMALL * tolerance && energy > 0.7 * before;
            // The last operation must be a sweep, which leaves every impulse in its cone.
            let enough = change <= if k < past.len() { tolerance } else { goal };
            if enough || k + 1 == sweeps || stuck == 3 || idle {
                if !enough && !idle && change > ROUND * tolerance && energy > 1e-4 * most {
                    self.go_slowly(by_influence, tolerance);
                }
                if last_newton.is_finite() && due != usize::MAX && change <= tolerance {
                    self.newton.failed = 0;
                }
                break;
            }
            if by_influence && refused < REFUSALS && energy < 0.3 * last_newton {
                // Newton steps, once two sweeps in a row leave all contacts in the same state.
                let now = self.states();
                if now == states {
                    last_newton = energy;
                    states = !0;
                    self.jump.save(&self.touches, &self.limits, &self.w);
                    if self.jump() {
                        jumped = Some(energy);
                        last_energy = f64::INFINITY;
                        self.touches.iter_mut().for_each(|t| t.search = [0.0; 4]);
                        self.limits.iter_mut().for_each(|r| r.search = 0.0);
                        self.search_w.fill(0.0);
                        self.start_w.copy_from_slice(&self.w);
                        continue;
                    }
                }
                states = now;
            }
            // Unless they leave far too much, as where heavy bodies lie on towers of light ones.
            if k + 1 == LATE && !by_influence && !faces && self.newton.rest == 0 && change > FAR * tolerance {
                due = LATE;
            }
            if k + 1 >= due {
                // Sweeps take off about the same part of the error each time. Newton steps only pay if
                // many more of them would be needed.
                let falls = -0.5 * (energy / last_energy).ln();
                let left = (change / tolerance).ln() / falls.max(1e-3);
                if last_newton.is_infinite() && left < NEWTON_PAYS * self.newton_price() {
                    due = k + 2;
                }
            }
            if k + 1 >= due {
                // Worth its price only while each time takes most of the error away. Otherwise the
                // contacts are changing state: leave them to the sweeps, for some time steps too. In a stack
                // of faces one failure says little about the next step.
                let w = &mut self.newton;
                if energy > 0.3 * last_newton || budget < 0.0 {
                    due = usize::MAX;
                    w.failed = if faces { 0 } else { (2 * w.failed).clamp(1, 32) };
                    w.rest = w.failed;
                    continue;
                }
                last_newton = energy;
                budget -= self.newton_steps(tolerance, budget);
                last_energy = f64::INFINITY;
                self.touches.iter_mut().for_each(|t| t.search = [0.0; 4]);
                self.limits.iter_mut().for_each(|r| r.search = 0.0);
                self.search_w.fill(0.0);
                self.start_w.copy_from_slice(&self.w);
                continue;
            }
            let beta = energy / last_energy;
            last_energy = energy;
            let beta = if k > 0 && beta <= 1.0 { beta } else { 0.0 };
            let keep = if k > 0 && beta == 0.0 { 0.0 } else { 1.0 };
            for t in &mut self.touches {
                for k in 0..4 {
                    let jump = beta * t.search[k];
                    t.lambda[k] += jump;
                    t.search[k] = keep * (jump + t.step[k]);
                }
            }
            for r in &mut self.limits {
                let jump = beta * r.search;
                r.lambda += jump;
                r.search = keep * (jump + r.step);
            }
            for ((v, p), old) in self.w.iter_mut().zip(&mut self.search_w).zip(&mut self.start_w) {
                let (step, jump) = (*v - *old, beta * *p);
                *v += jump;
                *p = keep * (jump + step);
                *old = *v;
            }
        }
        first
    }

    /// Sweeps go in circles where the friction of one contact presses on another and back, as for a ball that spins in a
    /// corner with more friction than 1: each one is solved exactly and spoils the other. Then go only a part
    /// of the way that a sweep leads, which stays in the cones as well: half, and less where that does not help.
    fn go_slowly(&mut self, by_influence: bool, tolerance: f64) {
        let (mut part, mut last) = (0.5, f64::INFINITY);
        let before: Vec<[f64; 4]> = self.touches.iter().map(|t| t.step).collect();
        for k in 0..PARTS {
            self.jump.save(&self.touches, &self.limits, &self.w);
            let (energy, change) = if by_influence { self.sweep_influence() } else { self.sweep() };
            if k == 0 {
                // Others get there by themselves, only late: a sweep in a circle takes back what the last one did.
                let along = |t: &Touch, a: &[f64; 4]| (0..4).map(|k| t.diag[k] * t.step[k] * a[k]).sum::<f64>();
                let turn: f64 = self.touches.iter().zip(&before).map(|(t, old)| along(t, old)).sum();
                if turn > -0.5 * energy {
                    return;
                }
            }
            let (touches, limits, w) = &self.jump.old;
            if change > 0.9 * last {
                part *= 0.5;
            }
            last = change;
            let go = |x: &mut f64, old: f64| *x = part * *x + (1.0 - part) * old;
            for (t, old) in self.touches.iter_mut().zip(touches) {
                t.lambda.iter_mut().zip(old).for_each(|(x, old)| go(x, *old));
            }
            self.limits.iter_mut().zip(limits).for_each(|(r, old)| go(&mut r.lambda, *old));
            self.w.iter_mut().zip(w).for_each(|(x, old)| go(x, *old));
            if change <= tolerance {
                break;
            }
        }
    }

    /// Do most bodies touch with whole faces, like boxes in a stack? Then sweeps take long, and Newton
    /// steps mostly work.
    fn rests_on_faces(&self) -> bool {
        let same = |c: &[Contact]| (c[0].geom_a, c[0].geom_b) == (c[1].geom_a, c[1].geom_b) && c[0].n == c[1].n;
        let n = self.contacts.len();
        n >= 3 * self.model.trees && 3 * self.contacts.windows(2).filter(|c| same(c)).count() >= 2 * n
    }

    /// How many sweeps take about as long as one Newton step. Also finds the shape of its matrix.
    fn newton_price(&mut self) -> f64 {
        let n = self.model.nv;
        let (dofs, column_dof) = (&self.packed_dof, &self.column_dof);
        let w = &mut self.newton;
        let spans = self.touches.iter().map(|t| &dofs[t.at..t.at + t.len]);
        let all = spans.clone().chain(self.limits.iter().map(|r| &column_dof[r.at..r.at + r.len]));
        // Work of the factorization in the present order.
        let mut fill = |place: &[u32]| {
            w.first.clear();
            w.first.extend(0..n);
            for dofs in all.clone() {
                let low = dofs.iter().map(|&d| place[d as usize]).min().unwrap_or(0);
                for &d in dofs {
                    let f = &mut w.first[place[d as usize] as usize];
                    *f = (*f).min(low as usize);
                }
            }
            w.first.iter().enumerate().map(|(i, f)| (i - f + 1).pow(2) / 2).sum::<usize>()
        };
        let sweep: usize = self.touches.iter().map(|t| 12 * t.len).sum();
        let build: usize = self.touches.iter().map(|t| 2 * t.len * t.len).sum();
        w.order.reset(&self.model);
        let mut solve = fill(&w.order.place);
        if solve > ORDER_PAYS * build && w.order.arrange(&self.model, spans) {
            let other = fill(&w.order.place);
            if other >= solve {
                w.order.reset(&self.model);
                fill(&w.order.place);
            }
            solve = solve.min(other);
        }
        // Measured on an M1, in nanoseconds. Contacts that wait for each other make sweeps slower. Only the
        // ratio counts, and it has to be the same on all computers: so nothing is timed here.
        let levels = self.levels.last().map_or(0, |l| l.0 + 1);
        let of_sweep = 7.0 * self.touches.len() as f64 + 18.0 * levels as f64 + 5.0 * self.limits.len() as f64;
        let of_step = 300.0 + 0.5 * sweep as f64 + 0.36 * build as f64 + 0.09 * solve as f64;
        of_step / of_sweep.max(1.0)
    }

    /// Solve for all contacts together, for problems with many of them. Sweeps pass a load on from
    /// contact to contact, while this sees a whole stack at once.
    ///
    /// A primal-dual active set method. As if springs held each contact to its target speed, on top of the
    /// impulses found so far, starting with the present ones: each step solves for the velocities, and what
    /// the springs then push are the next impulses. So they need not be very hard, `STIFF` times what stops
    /// one body. Which contacts are open or slide is judged with what stops one body exactly: a contact
    /// alone is then judged right whatever its impulse, while with the hard springs the smallest error of a
    /// speed would open contacts that carry a load. Friction is limited by the normal impulse of the step
    /// before.
    ///
    /// Returns how many sweeps would have taken as long, at most little more than `budget`.
    #[inline(never)]
    fn newton_steps(&mut self, tolerance: f64, budget: f64) -> f64 {
        let price = self.newton_price();
        let n = self.model.nv;
        let (packed, dofs) = (&self.packed, &self.packed_dof);
        let (column, column_dof) = (&self.column, &self.column_dof);
        let w = &mut self.newton;
        let mut spent = 0.0;
        w.h.resize(n * n, 0.0);
        w.x.clone_from(&self.w);
        w.old.clone_from(&self.w);
        w.speed.clear();
        w.speed.extend(self.touches.iter().map(|t| (t.velocity(packed, dofs, &w.x), [0.0; 4])));
        w.limit_speed.clear();
        w.limit_speed.extend(self.limits.iter().map(|r| (r.velocity(column, column_dof, &w.x), 0.0)));
        w.trial.clear();
        w.trial.extend(self.touches.iter().map(|t| t.lambda));
        w.limit_trial.clear();
        w.limit_trial.extend(self.limits.iter().map(|r| r.lambda));
        for step in 0..NEWTON_STEPS {
            if step > 0 && spent > budget {
                break;
            }
            spent += price;
            // The second derivative depends on the springs alone. Often no contact changed its state since
            // the step before, and the factors of that one still hold.
            let mut same = step > 0;
            w.stiff.resize(self.touches.len() + self.limits.len(), [f64::NAN; 4]);
            let (stiff, stiff_limits) = w.stiff.split_at_mut(self.touches.len());
            w.springs.clear();
            for (((t, (speed, _)), trial), old) in self.touches.iter().zip(&w.speed).zip(&w.trial).zip(stiff) {
                let spring = Spring::new(t, *trial, *speed);
                let [k11, k12, k22] = spring.tangent;
                let now = [spring.normal, k11, k12, k22];
                same &= now == *old;
                *old = now;
                w.springs.push(spring.force);
            }
            w.limit_springs.clear();
            for (((r, (speed, _)), trial), old) in self.limits.iter().zip(&w.limit_speed).zip(&w.limit_trial).zip(stiff_limits) {
                let off = r.inv_diag * (speed - r.target);
                let judged = trial - off;
                let most = r.clip(judged);
                let holds = most == judged;
                let now = [if holds { STIFF * r.inv_diag } else { 0.0 }, 0.0, 0.0, 0.0];
                same &= now == *old;
                *old = now;
                w.limit_springs.push(if holds { trial - STIFF * off } else { most });
            }
            // It is the mass matrix, here the identity, and the springs.
            if !same {
                for i in 0..n {
                    w.h[i * n + w.first[i]..i * n + i].fill(0.0);
                    w.h[i * n + i] = 1.0;
                }
            }
            // Downhill: free velocities, plus what the impulses add, minus the velocities.
            w.d.clear();
            w.d.extend(self.tree.free_w.iter().zip(&w.x).map(|(f, x)| f - x));
            let (stiff, stiff_limits) = w.stiff.split_at(self.touches.len());
            for (t, force) in self.touches.iter().zip(&w.springs) {
                if *force != [0.0; 4] {
                    t.push(*force, packed, dofs, &mut w.d);
                }
            }
            let of_touches = if same { &[][..] } else { &self.blocks };
            for b in of_touches {
                let k = &stiff[b.touch as usize];
                if *k == [0.0; 4] {
                    continue;
                }
                if b.bodies > 0 {
                    b.stiffen(k, &w.order.place, n, &mut w.h);
                    continue;
                }
                let [kn, k11, k12, k22] = *k;
                let t = &self.touches[b.touch as usize];
                let (packed, dofs) = (&packed[t.at..t.at + t.len], &dofs[t.at..t.at + t.len]);
                let place = |d: &u32| w.order.place[*d as usize] as usize;
                for (p, gi) in packed.iter().zip(dofs.iter().map(place)) {
                    let y = [kn * p[0], k11 * p[1] + k12 * p[2], k12 * p[1] + k22 * p[2]];
                    let row = &mut w.h[gi * n..(gi + 1) * n];
                    for (q, gj) in packed.iter().zip(dofs.iter().map(place)) {
                        if gj <= gi {
                            let h = &mut row[gj];
                            *h = madd(y[0], q[0], madd(y[1], q[1], madd(y[2], q[2], *h)));
                        }
                    }
                }
            }
            for ((r, force), [k, ..]) in self.limits.iter().zip(&w.limit_springs).zip(stiff_limits) {
                r.push(*force, column, column_dof, &mut w.d);
                if same || *k == 0.0 {
                    continue;
                }
                let (column, dofs) = (&column[r.at..r.at + r.len], &column_dof[r.at..r.at + r.len]);
                let place = |d: &u32| w.order.place[*d as usize] as usize;
                for (i, (p, gi)) in column.iter().zip(dofs.iter().map(place)).enumerate() {
                    for (q, gj) in column[..=i].iter().zip(dofs.iter().map(place)) {
                        w.h[gi * n + gj] += k * p * q;
                    }
                }
            }
            let downhill: f64 = dot(&w.d, &w.d);
            if !same {
                factor_envelope(&mut w.h, &w.first);
            }
            w.order.solve(&w.h, &w.first, &mut w.d);

            for (t, (_, change)) in self.touches.iter().zip(&mut w.speed) {
                *change = t.velocity(packed, dofs, &w.d);
            }
            for (r, (_, change)) in self.limits.iter().zip(&mut w.limit_speed) {
                *change = r.velocity(column, column_dof, &w.d);
            }
            axpy(1.0, &w.d, &mut w.x);
            let mut most = 0.0f64;
            // The springs give way as the speeds change. Impulses that pull are kept for now: with others,
            // the velocities would not belong to them.
            let changes = w.speed.iter_mut().zip(w.trial.iter_mut().zip(&w.springs)).zip(&w.stiff);
            for (((v, d), (trial, f)), [kn, k11, k12, k22]) in changes {
                *trial = [f[0] - kn * d[0], f[1] - k11 * d[1] - k12 * d[2], f[2] - k12 * d[1] - k22 * d[2], 0.0];
                for k in 0..3 {
                    v[k] += d[k];
                    most = most.max(d[k].abs());
                }
            }
            let changes = w.limit_speed.iter_mut().zip(w.limit_trial.iter_mut().zip(&w.limit_springs));
            for (((v, d), (trial, f)), [k, ..]) in changes.zip(&w.stiff[self.touches.len()..]) {
                *trial = f - k * *d;
                *v += *d;
                most = most.max(d.abs());
            }
            if !downhill.is_finite() || step > 0 && most < tolerance {
                break;
            }
        }

        // These impulses inside their cones, and the velocities that belong to exactly those. `slope` and
        // `curve` compare them with the old ones.
        self.w.copy_from_slice(&self.tree.free_w);
        let mut slope = 0.0;
        w.kept.clear();
        w.kept.extend(self.touches.iter().map(|t| t.lambda));
        w.kept_limits.clear();
        w.kept_limits.extend(self.limits.iter().map(|r| r.lambda));
        for ((t, old), trial) in self.touches.iter_mut().zip(&w.kept).zip(&w.trial) {
            let mut new = *trial;
            new[0] = new[0].max(0.0);
            // Its friction was limited by the normal impulse before. Only within the cone of the new one
            // is every mix with the old impulse allowed.
            let (size, max) = ((new[1] * new[1] + new[2] * new[2]).sqrt(), t.friction * new[0]);
            if size > max {
                (new[1], new[2]) = (new[1] * (max / size), new[2] * (max / size));
            }
            for k in 0..3 {
                slope -= (new[k] - old[k]) * t.target[k];
            }
            t.lambda = new;
            if new != [0.0; 4] {
                t.push(new, packed, dofs, &mut self.w);
            }
        }
        for (r, trial) in self.limits.iter_mut().zip(&w.limit_trial) {
            let new = r.clip(*trial);
            slope -= (new - r.lambda) * r.target;
            r.lambda = new;
            r.push(new, column, column_dof, &mut self.w);
        }
        // The steps may end before the contacts have found their states, and the impulses are then far off. But
        // all those between the old and the new ones are allowed too, as friction cones are convex. Go
        // as far as the energy that the impulses minimize keeps falling.
        let mut curve = 0.0;
        for (new, old) in self.w.iter().zip(&w.old) {
            slope += old * (new - old);
            curve += (new - old) * (new - old);
        }
        let part = if !curve.is_finite() || !slope.is_finite() {
            0.0
        } else if curve > 0.0 {
            (-slope / curve).clamp(0.0, 1.0)
        } else {
            // Contacts only share the load in another way. That still counts where they aim at different speeds.
            (slope < 0.0) as usize as f64
        };
        if part == 0.0 {
            // Exactly the old state, also if the new one is not even a number.
            self.touches.iter_mut().zip(&w.kept).for_each(|(t, old)| t.lambda = *old);
            self.limits.iter_mut().zip(&w.kept_limits).for_each(|(r, old)| r.lambda = *old);
            self.w.copy_from_slice(&w.old);
        } else if part < 1.0 {
            let mix = |new: f64, old: f64| old + part * (new - old);
            for (t, old) in self.touches.iter_mut().zip(&w.kept) {
                t.lambda = std::array::from_fn(|k| mix(t.lambda[k], old[k]));
            }
            self.limits.iter_mut().zip(&w.kept_limits).for_each(|(r, old)| r.lambda = mix(r.lambda, *old));
            self.w.iter_mut().zip(&w.old).for_each(|(new, old)| *new = mix(*new, *old));
        }
        spent
    }

    /// For few constraints, find out how an impulse on each changes the speeds of all. Sweeps then
    /// need no sums over coordinates to know a speed, and they add numbers that lie side by side.
    /// Returns false if that is not worth it.
    fn count_influence(&mut self) -> bool {
        let first = self.limits.len();
        let size = (first + 3 * self.touches.len()).next_multiple_of(4);
        if size > MOST_INFLUENCE {
            return false;
        }
        self.speeds.clear();
        self.speeds.resize(size, 0.0);
        self.influence.clear();
        self.influence.resize(size * size, 0.0);
        let (packed, dofs) = (&self.packed, &self.packed_dof);
        let (column, column_dof) = (&self.column, &self.column_dof);
        for (r, u) in self.limits.iter().zip(&mut self.speeds) {
            *u = r.velocity(column, column_dof, &self.w);
        }
        for (t, u) in self.touches.iter().zip(self.speeds[first..].chunks_exact_mut(3)) {
            u.copy_from_slice(&t.velocity(packed, dofs, &self.w)[..3]);
        }
        let known = self.model.dry.len();
        // Constraint `i` on all from itself on, and the same numbers the other way around.
        let a = &mut self.influence;
        let mut own = std::mem::take(&mut self.search_w);
        own.clear();
        own.resize(self.tree.free_w.len(), 0.0);
        for (i, r) in self.limits.iter().enumerate() {
            r.push(1.0, column, column_dof, &mut own);
            for (j, q) in self.limits.iter().enumerate().skip(i) {
                let x = match (r.known, q.known) {
                    (Some(a), Some(b)) => r.sign * q.sign * self.tree.dry_influence[a * known + b],
                    _ => q.velocity(column, column_dof, &own),
                };
                (a[i * size + j], a[j * size + i]) = (x, x);
            }
            for (j, t) in self.touches.iter().enumerate() {
                let x = t.velocity(packed, dofs, &own);
                for (k, x) in x[..3].iter().enumerate() {
                    let j = first + 3 * j + k;
                    (a[i * size + j], a[j * size + i]) = (*x, *x);
                }
            }
            for &d in &column_dof[r.at..r.at + r.len] {
                own[d as usize] = 0.0;
            }
        }
        self.search_w = own;
        let own = &mut self.dense_touch;
        own.clear();
        own.resize(self.tree.free_w.len(), [0.0; 4]);
        for (i, t) in self.touches.iter().enumerate() {
            let range = t.at..t.at + t.len;
            for (p, &d) in packed[range.clone()].iter().zip(&dofs[range.clone()]) {
                own[d as usize] = *p;
            }
            for (j, q) in self.touches.iter().enumerate().skip(i) {
                let mut x = [[0.0; 4]; 3];
                let other = q.at..q.at + q.len;
                for (p, &d) in packed[other.clone()].iter().zip(&dofs[other]) {
                    let own = &own[d as usize];
                    for (x, own) in x.iter_mut().zip(own) {
                        for k in 0..4 {
                            x[k] = madd(*own, p[k], x[k]);
                        }
                    }
                }
                for (m, x) in x.iter().enumerate() {
                    for (k, x) in x[..3].iter().enumerate() {
                        let (m, k) = (first + 3 * i + m, first + 3 * j + k);
                        (a[m * size + k], a[k * size + m]) = (*x, *x);
                    }
                }
            }
            for &d in &dofs[range] {
                own[d as usize] = [0.0; 4];
            }
        }
        true
    }

    /// What each constraint does, two bits for each: nothing, hold, or slide.
    fn states(&self) -> u128 {
        let limits = self.limits.iter().map(|r| r.holds() as u128);
        let touches = self.touches.iter().map(|t| {
            if t.lambda[0] <= 0.0 {
                0
            } else if t.slides() {
                2
            } else {
                1
            }
        });
        limits.chain(touches).fold(0, |all, x| all << 2 | x)
    }

    /// Newton step on impulses, for a problem that `count_influence` has prepared: solve for all
    /// of them together, supposing that each constraint goes on doing what it does. Constraints that
    /// hold end at their target speed. Sliding contacts keep the friction of their cone, against the
    /// new velocity. Returns false if there is no solution.
    fn jump(&mut self) -> bool {
        let speeds = &mut self.w[..];
        let (size, first) = (speeds.len(), self.limits.len());
        let influence = &self.influence;
        let Jump { rows, a, step, .. } = &mut self.jump;
        rows.clear();
        rows.extend(self.limits.iter().enumerate().filter(|(_, r)| r.holds()).map(|(i, _)| i));
        let holding = rows.len();
        // Sliding contacts come last: up to there the matrix is symmetric.
        let mut even = holding;
        for slides in [false, true] {
            even = rows.len();
            for (i, t) in self.touches.iter().enumerate() {
                if t.lambda[0] > 0.0 && t.slides() == slides {
                    let at = first + 3 * i;
                    rows.extend([at, at + 1, at + 2]);
                }
            }
        }
        let n = rows.len();
        if n == 0 {
            return false;
        }
        a.clear();
        a.resize(n * n, 0.0);
        step.clear();
        for (i, &r) in rows.iter().enumerate() {
            let from = &influence[r * size..(r + 1) * size];
            let left = if i < even { i } else { 0 };
            for (a, &c) in a[i * n + left..(i + 1) * n].iter_mut().zip(&rows[left..]) {
                *a = from[c];
            }
            // Contacts can share a load in many ways. A trace of softness picks the nearest one. It
            // slows the approach to the solution a little, but does not move the solution.
            a[i * n + i] *= 1.0 + 1e-7;
            if a[i * n + i] <= 1e-12 {
                // Nothing moves this way: keep its impulse.
                a[i * n..(i + 1) * n].fill(0.0);
                a[i * n + i] = 1.0;
                step.push(0.0);
                continue;
            }
            step.push(match r.checked_sub(first) {
                None => self.limits[r].target,
                Some(k) => self.touches[k / 3].target[k % 3],
            } - speeds[r]);
        }
        for i in (even..n).step_by(3) {
            let t = &self.touches[(rows[i] - first) / 3];
            // Friction is `max` times the direction of z = lambda + k (target - speed).
            let k = t.slide;
            let z = [t.lambda[1] + k * step[i + 1], t.lambda[2] + k * step[i + 2]];
            let len = (z[0] * z[0] + z[1] * z[1]).sqrt();
            let max = t.friction * t.lambda[0];
            // Turning z turns the friction by this much. Written for the change of the impulses.
            let (x, y, turn) =
                if len > 1e-300 { (z[0] / len, z[1] / len, (max / len).min(1.0)) } else { (0.0, 0.0, 0.0) };
            let (xx, xy, yy) = (turn * y * y, -turn * x * y, turn * x * x);
            let (b, c) = a[(i + 1) * n..(i + 3) * n].split_at_mut(n);
            for (b, c) in b.iter_mut().zip(c) {
                (*b, *c) = (k * (xx * *b + xy * *c), k * (xy * *b + yy * *c));
            }
            b[i + 1] += 1.0 - xx;
            b[i + 2] -= xy;
            b[i] -= t.friction * x;
            let c = &mut a[(i + 2) * n..(i + 3) * n];
            c[i + 1] -= xy;
            c[i + 2] += 1.0 - yy;
            c[i] -= t.friction * y;
            step[i + 1] = max * x - t.lambda[1];
            step[i + 2] = max * y - t.lambda[2];
        }
        if !eliminate(a, step, even) {
            return false;
        }
        let mut change = |r: usize, d: f64| {
            if d != 0.0 {
                axpy(d, &influence[r * size..(r + 1) * size], speeds);
            }
        };
        for (&r, d) in rows.iter().zip(&*step).take(holding) {
            let row = &mut self.limits[r];
            let new = row.clip(row.lambda + d);
            change(r, new - row.lambda);
            row.lambda = new;
        }
        for (r, d) in rows[holding..].chunks_exact(3).zip(step[holding..].chunks_exact(3)) {
            let t = &mut self.touches[(r[0] - first) / 3];
            let normal = (t.lambda[0] + d[0]).max(0.0);
            let (t1, t2) = (t.lambda[1] + d[1], t.lambda[2] + d[2]);
            let (len, max) = ((t1 * t1 + t2 * t2).sqrt(), t.friction * normal);
            let s = if len > max { max / len } else { 1.0 };
            let new = [normal, t1 * s, t2 * s, 0.0];
            for k in 0..3 {
                change(r[k], new[k] - t.lambda[k]);
            }
            t.lambda = new;
        }
        true
    }

    /// `sweep` on speeds of constraints instead of velocities.
    fn sweep_influence(&mut self) -> (f64, f64) {
        let (mut energy, mut change) = (0.0, 0.0f64);
        let speeds = &mut self.w[..];
        let size = speeds.len();
        let first = self.limits.len();
        for (i, r) in self.limits.iter_mut().enumerate() {
            let old = r.lambda;
            r.lambda = r.clip(old + (r.target - speeds[i]) * r.inv_diag);
            r.step = r.lambda - old;
            if r.step != 0.0 {
                axpy(r.step, &self.influence[i * size..(i + 1) * size], speeds);
                energy += r.step * r.step * r.diag;
                change = change.max((r.step * r.diag).abs());
            }
        }
        for (i, t) in self.touches.iter_mut().enumerate() {
            let at = first + 3 * i;
            let d = t.update([speeds[at], speeds[at + 1], speeds[at + 2], 0.0]);
            if d != [0.0; 4] {
                let (a, rest) = self.influence[at * size..(at + 3) * size].split_at(size);
                let (b, c) = rest.split_at(size);
                for (((u, a), b), c) in speeds.iter_mut().zip(a).zip(b).zip(c) {
                    *u = madd(*a, d[0], madd(*b, d[1], madd(*c, d[2], *u)));
                }
                t.count(d, &mut energy, &mut change);
            }
        }
        (energy, change)
    }

    /// One Gauss-Seidel pass: joint limits and dry friction, then each contact with its friction
    /// cone. Returns the energy it moved, and the largest change of a velocity (m/s).
    fn sweep(&mut self) -> (f64, f64) {
        let (mut energy, mut change) = self.sweep_limits();
        for t in &mut self.touches {
            let speed = t.velocity(&self.packed, &self.packed_dof, &self.w);
            let d = t.update(speed);
            if d != [0.0; 4] {
                t.push(d, &self.packed, &self.packed_dof, &mut self.w);
                t.count(d, &mut energy, &mut change);
            }
        }
        (energy, change)
    }

    fn sweep_limits(&mut self) -> (f64, f64) {
        let (mut energy, mut change) = (0.0, 0.0f64);
        for r in &mut self.limits {
            let speed = r.velocity(&self.column, &self.column_dof, &self.w);
            let old = r.lambda;
            let new = r.clip(old + (r.target - speed) * r.inv_diag);
            r.set(new, &self.column, &self.column_dof, &mut self.w);
            r.step = new - old;
            energy += r.step * r.step * r.diag;
            change = change.max((r.step * r.diag).abs());
        }
        (energy, change)
    }

    /// Prepare the contacts for many sweeps. Mostly a sweep waits for numbers, as a contact needs the
    /// velocities that the one before left. So contacts go by levels: each comes after all earlier ones
    /// that share a coordinate with it. Neighbors then have nothing to do with each other and the processor
    /// works on several, while the result is the same as in the old order.
    fn arrange(&mut self) {
        self.next_level.clear();
        self.next_level.resize(self.w.len(), 0);
        self.levels.clear();
        for (i, t) in self.touches.iter().enumerate() {
            let dofs = &self.packed_dof[t.at..t.at + t.len];
            let level = dofs.iter().map(|&d| self.next_level[d as usize]).max().unwrap_or(0);
            dofs.iter().for_each(|&d| self.next_level[d as usize] = level + 1);
            self.levels.push((level, i as u32));
        }
        self.levels.sort_unstable();
        self.blocks.clear();
        self.blocks.extend(self.levels.iter().map(|&(_, i)| {
            let t = &self.touches[i as usize];
            Block::new(i, &self.packed[t.at..t.at + t.len], &self.packed_dof[t.at..t.at + t.len], &self.model.dof_tree)
        }));
    }

    /// `sweep` over what `arrange` has prepared.
    fn sweep_blocks(&mut self) -> (f64, f64) {
        let (mut energy, mut change) = self.sweep_limits();
        for b in &self.blocks {
            let t = &mut self.touches[b.touch as usize];
            let d = match b.bodies {
                0 => {
                    let d = t.update(t.velocity(&self.packed, &self.packed_dof, &self.w));
                    if d != [0.0; 4] {
                        t.push(d, &self.packed, &self.packed_dof, &mut self.w);
                    }
                    d
                }
                1 => b.sweep::<1>(t, &mut self.w),
                _ => b.sweep::<2>(t, &mut self.w),
            };
            if d != [0.0; 4] {
                t.count(d, &mut energy, &mut change);
            }
        }
        (energy, change)
    }

    /// Move `q` along velocity `v` for `dt`.
    fn advance(&mut self, v: &[f64], dt: f64) {
        Tree::advance(&mut self.tree.q, v, &self.model, dt);
    }

    /// Kinetic plus gravitational energy (armature and springs excluded).
    pub fn energy(&self) -> f64 {
        (1..self.model.bodies.len())
            .map(|b| {
                let v = self.tree.body_v[b];
                let i = &self.tree.inertia[b];
                0.5 * v.dot(i.apply(v)) - self.model.gravity.dot(i.mc)
            })
            .sum()
    }

    /// Total linear momentum and angular momentum about the world origin.
    pub fn momentum(&self) -> (V3, V3) {
        let h = (1..self.model.bodies.len())
            .fold(Sv::default(), |s, b| s + self.tree.inertia[b].apply(self.tree.body_v[b]));
        (h.l, h.a)
    }

    /// What bodies that sleep press on each other and on the ground with: the two bodies and the impulse of a step,
    /// as it was when they fell asleep.
    pub fn sleeping_weights(&self) -> &[(usize, usize, V3)] {
        &self.sleep.pressed
    }

    /// Which trees are asleep.
    pub fn asleep(&self) -> &[bool] {
        &self.sleep.asleep
    }

    pub fn is_finite(&self) -> bool {
        self.tree.q.iter().chain(&self.tree.v).all(|x| x.is_finite())
    }
}

/// Steps several copies of one model together, so that vector units do the part that goes the same
/// way in all of them. Each copy gets the same bits as from `Sim::step`.
#[derive(Clone)]
pub struct Team {
    tree: Tree<Lanes>,
}

impl Team {
    pub fn new(model: &Model) -> Team {
        Team { tree: Tree::new(model) }
    }

    /// Advance all of `sims`, copies of the model given to `new`, by `steps`. Calls
    /// `after(index, sim)` after each step. There, `sim` has fresh contacts, but the rest of its
    /// state may be old.
    pub fn step<S: BorrowMut<Sim>>(&mut self, sims: &mut [S], steps: usize, mut after: impl FnMut(usize, &Sim)) {
        let mut groups = sims.chunks_exact_mut(WIDTH);
        let mut at = 0;
        for group in &mut groups {
            let model = group[0].borrow().model.clone();
            if group.iter().map(|s| s.borrow()).any(|s| {
                s.gliding || s.model.integrator != Integrator::SemiImplicit || !Arc::ptr_eq(&s.model, &model)
            }) {
                step_alone(group, steps, |i, s| after(at + i, s));
            } else {
                let mut group = group.iter_mut().map(|s| s.borrow_mut());
                let mut group: [&mut Sim; WIDTH] = std::array::from_fn(|_| group.next().unwrap());
                self.step_group(&mut group, steps, |i, s| after(at + i, s));
            }
            at += WIDTH;
        }
        step_alone(groups.into_remainder(), steps, |i, s| after(at + i, s));
    }

    fn step_group(&mut self, sims: &mut [&mut Sim; WIDTH], steps: usize, mut after: impl FnMut(usize, &Sim)) {
        let t = &mut self.tree;
        let model = sims[0].shared_model();
        fn gather(to: &mut [Lanes], sims: &[&mut Sim; WIDTH], from: impl Fn(&Tree) -> &[f64]) {
            for (k, x) in to.iter_mut().enumerate() {
                *x = Lanes::from_lanes(|i| from(&sims[i].tree)[k]);
            }
        }
        fn scatter<A: Copy, B>(to: &mut [B], from: &[A], lane: impl Fn(A) -> B) {
            to.iter_mut().zip(from).for_each(|(to, x)| *to = lane(*x));
        }
        gather(&mut t.q, sims, |s| &s.q);
        gather(&mut t.v, sims, |s| &s.v);
        gather(&mut t.ctrl, sims, |s| &s.ctrl);
        gather(&mut t.qfrc, sims, |s| &s.qfrc);
        for b in 0..model.bodies.len() {
            let get = |f: &dyn Fn(&(V3, V3)) -> f64| Lanes::from_lanes(|i| f(&sims[i].tree.xfrc[b]));
            t.xfrc[b] = (
                v3(get(&|x| x.0.x), get(&|x| x.0.y), get(&|x| x.0.z)),
                v3(get(&|x| x.1.x), get(&|x| x.1.y), get(&|x| x.1.z)),
            );
            t.local[b] = Pose::from_lanes(|i| sims[i].tree.local[b]);
        }
        sims.iter_mut().for_each(|s| s.rouse());
        t.forward(model, None);
        let mut needed = [false; WIDTH];
        // Which of `sims` have the flights of this step?
        let mut known = [false; WIDTH];
        let bouncy = model.geoms.iter().any(|g| g.bounce > 0.0);
        for _ in 0..steps {
            t.predict(model, true);
            sims.iter_mut().for_each(|s| s.near.clear());
            t.near_pairs(model, |i, pair| sims[i].near.push(pair));
            for (i, s) in sims.iter_mut().enumerate() {
                scatter(&mut s.tree.q, &t.q, |x| x.lane(i));
                scatter(&mut s.tree.v, &t.v, |x| x.lane(i));
                // What `detect` asks about fast bodies.
                known[i] = bouncy;
                for &(g, ..) in &model.flying {
                    s.tree.way[g] = t.way[g].lane(i);
                    known[i] |= s.tree.way[g] >= 0.5 * STILL;
                }
                for &(g, _) in &model.links {
                    s.tree.way[g] = t.way[g].lane(i);
                }
                if bouncy {
                    scatter(&mut s.tree.bias, &t.bias, |x| x.lane(i));
                }
                if known[i] {
                    scatter(&mut s.tree.flights, &t.flights, |f| f.lane(i));
                }
                if 2 * s.near.len() > t.geom_pose.len() {
                    scatter(&mut s.tree.geom_pose, &t.geom_pose, |x| x.lane(i));
                } else {
                    for &pair in &s.near {
                        let (a, b) = model.pairs[pair as usize];
                        s.tree.geom_pose[a] = t.geom_pose[a].lane(i);
                        s.tree.geom_pose[b] = t.geom_pose[b].lane(i);
                    }
                }
                s.detect();
            }
            for (i, s) in sims.iter_mut().enumerate() {
                if !model.links.is_empty() && !s.fast.is_empty() {
                    scatter(&mut s.tree.s, &t.s, |x| Sv { a: x.a.lane(i), l: x.l.lane(i) });
                    model.links.iter().for_each(|&(g, _)| s.tree.geom_pose[g] = t.geom_pose[g].lane(i));
                }
                // Whether a fast body meets a loose one is asked with the flight of that one, also if it is still.
                if !known[i] && !s.fast.is_empty() {
                    scatter(&mut s.tree.flights, &t.flights, |f| f.lane(i));
                    known[i] = true;
                }
                needed[i] = s.needs_solver();
                s.shifted = false;
            }
            if needed.contains(&true) {
                t.prepare(model);
            }
            for (i, s) in sims.iter_mut().enumerate() {
                if needed[i] {
                    scatter(&mut s.tree.root, &t.root, |x| x.lane(i));
                    scatter(&mut s.tree.inv_root, &t.inv_root, |x| x.lane(i));
                    scatter(&mut s.tree.free_w, &t.free_w, |x| x.lane(i));
                    scatter(&mut s.tree.dry_column, &t.dry_column, |x| x.lane(i));
                    scatter(&mut s.tree.dry_influence, &t.dry_influence, |x| x.lane(i));
                    scatter(&mut s.tree.mass, &t.mass, |x| x.lane(i));
                    scatter(&mut s.tree.inv_diag, &t.inv_diag, |x| x.lane(i));
                    if !s.contacts.is_empty() || model.any_fast() {
                        scatter(&mut s.tree.s, &t.s, |x| Sv { a: x.a.lane(i), l: x.l.lane(i) });
                        model.links.iter().for_each(|&(g, _)| s.tree.geom_pose[g] = t.geom_pose[g].lane(i));
                    }
                    s.tree.held.resize(t.held.len(), 0.0);
                    scatter(&mut s.tree.held, &t.held, |x| x.lane(i));
                    s.tree.coasting = t.coasting;
                    if t.coasting {
                        scatter(&mut s.tree.own, &t.own, |x| x.lane(i));
                    }
                    s.tree.budgeting = t.budgeting;
                    s.settle(|tree| if !known[i] { scatter(&mut tree.flights, &t.flights, |f| f.lane(i)) });
                    s.tree.budgeting = false;
                } else {
                    s.work.clear();
                    s.joint_held.fill(Default::default());
                }
                s.nod();
                s.time += model.dt;
                after(i, s);
            }
            gather(&mut t.v, sims, |s| &s.v);
            t.land(model, None);
            for (i, s) in sims.iter_mut().enumerate().filter(|(_, s)| s.shifted || !s.cut.is_empty() || !s.struck.is_empty()) {
                scatter(&mut s.tree.q, &t.q, |x| x.lane(i));
                scatter(&mut s.tree.v, &t.v, |x| x.lane(i));
                s.tree.flight.resize(t.flight.len(), V3::ZERO);
                scatter(&mut s.tree.flight, &t.flight, |x| v3(x.x.lane(i), x.y.lane(i), x.z.lane(i)));
                s.cut_flights();
                if s.shifted {
                    s.shift_bodies();
                }
                if !s.struck.is_empty() {
                    s.keep_struck();
                }
                t.q.iter_mut().zip(&s.tree.q).for_each(|(to, x)| to.set_lane(i, *x));
                t.v.iter_mut().zip(&s.tree.v).for_each(|(to, x)| to.set_lane(i, *x));
            }
            for (i, s) in sims.iter_mut().enumerate().filter(|(_, s)| s.sleep.any) {
                let (q, v) = (&mut t.q, &mut t.v);
                let place = |k: usize, x: Option<f64>| {
                    let old = q[k].lane(i);
                    if let Some(x) = x {
                        q[k].set_lane(i, x);
                    }
                    old
                };
                s.sleep.tuck_in(model, place, |k| v[k].set_lane(i, 0.0));
            }
            t.forward(model, None);
            t.restore_flight(model, u32::MAX);
            let push = (t.budgeting && sims.iter().any(|s| s.shifted)).then(|| {
                let of = |s: &Sim, d: usize| if s.shifted { s.shift[d] * model.dt } else { 0.0 };
                (0..model.nv).map(|d| Lanes::from_lanes(|i| sims.get(i).map_or(0.0, |s| of(s, d)))).collect()
            });
            if t.budgeting && t.limit(model, |k| Lanes::from_lanes(|i| sims.get(i).and_then(|s| s.work.get(k)).copied().unwrap_or(0.0)), push) {
                t.forward(model, None);
            }
        }
        for (i, s) in sims.iter_mut().enumerate() {
            let to = &mut s.tree;
            let sv = |x: Sv<Lanes>| Sv { a: x.a.lane(i), l: x.l.lane(i) };
            scatter(&mut to.q, &t.q, |x| x.lane(i));
            scatter(&mut to.v, &t.v, |x| x.lane(i));
            scatter(&mut to.pose, &t.pose, |x| x.lane(i));
            scatter(&mut to.turn, &t.turn, |x| M3 { c: x.c.map(|c| c.lane(i)) });
            scatter(&mut to.s, &t.s, sv);
            scatter(&mut to.body_v, &t.body_v, sv);
            scatter(&mut to.body_a, &t.body_a, sv);
            scatter(&mut to.inertia, &t.inertia, |x| SpatialInertia {
                m: x.m.lane(i),
                mc: x.mc.lane(i),
                i: S3 { d: x.i.d.lane(i), o: x.i.o.lane(i) },
            });
            for &g in &model.live_geoms {
                to.geom_pose[g] = t.geom_pose[g].lane(i);
            }
            s.seen.0.clone_from(&s.tree.q);
            s.seen.1.clone_from(&s.tree.v);
            s.stale = false;
        }
    }
}

fn step_alone<S: BorrowMut<Sim>>(sims: &mut [S], steps: usize, mut after: impl FnMut(usize, &Sim)) {
    for (i, s) in sims.iter_mut().enumerate() {
        let s = s.borrow_mut();
        for _ in 0..steps {
            s.step();
            after(i, s);
        }
    }
}

/// What holds a contact in `newton_steps`: its impulse at the present speed, and how fast that falls with
/// the speed, for the normal and as a symmetric 2x2 matrix for the tangents.
struct Spring {
    force: [f64; 4],
    normal: f64,
    tangent: [f64; 3],
}

impl Spring {
    #[inline(always)]
    fn new(t: &Touch, impulse: [f64; 4], speed: [f64; 4]) -> Spring {
        let [n, f1, f2, _] = impulse;
        let [v, s1, s2, _] = std::array::from_fn(|i| speed[i] - t.target[i]);
        if n - t.inv_diag[0] * v <= 0.0 {
            return Spring { force: [0.0; 4], normal: 0.0, tangent: [0.0; 3] };
        }
        let (normal, k) = (STIFF * t.inv_diag[0], STIFF * t.slide);
        let push = n - normal * v;
        if t.friction == 0.0 {
            return Spring { force: [push, 0.0, 0.0, 0.0], normal, tangent: [0.0; 3] };
        }
        let (t1, t2) = (f1 - t.slide * s1, f2 - t.slide * s2);
        let (size, max) = ((t1 * t1 + t2 * t2).sqrt(), t.friction * n.max(0.0));
        if size <= max {
            return Spring { force: [push, f1 - k * s1, f2 - k * s2, 0.0], normal, tangent: [k, 0.0, k] };
        }
        // It slides. Along the friction force nothing gives way. Across it the force turns: its projection on
        // the cone has the derivative max / size, and a spring of stiffness k in series.
        let (u1, u2) = (t1 / size, t2 / size);
        let part = max / (max + STIFF * (size - max));
        let turn = part * ((f1 - k * s1) * u2 - (f2 - k * s2) * u1);
        Spring {
            force: [push, max * u1 + turn * u2, max * u2 - turn * u1, 0.0],
            normal,
            tangent: [part * k * u2 * u2, -part * k * u1 * u2, part * k * u1 * u1],
        }
    }
}

/// The order of the coordinates in the matrix of `newton_steps`. Its factors fill each row from the first
/// entry on, so bodies that touch should be near each other. The order they were made in says nothing about
/// that in a heap, where this one (reverse Cuthill-McKee) takes a tenth of the work.
#[derive(Clone, Default)]
struct Order {
    /// Row of each coordinate. Those of one tree stay together, in their order.
    place: Vec<u32>,
    /// Trees that touch: `ends[i]..ends[i + 1]` of `others` for tree `i`.
    pairs: Vec<(u32, u32)>,
    ends: Vec<u32>,
    others: Vec<u32>,
    seen: Vec<u32>,
    queue: Vec<u32>,
    x: Vec<f64>,
}

impl Order {
    /// The order of the coordinates themselves.
    fn reset(&mut self, model: &Model) {
        self.place.clear();
        self.place.extend(0..model.nv as u32);
    }

    /// Find a better order. `spans` holds the coordinates of each contact.
    fn arrange<'a>(&mut self, model: &Model, spans: impl Iterator<Item = &'a [u32]>) -> bool {
        let n = model.trees;
        if n < 3 {
            return false;
        }
        // Coordinates of the first body come first, so the ends of a span show both trees.
        self.pairs.clear();
        for s in spans.filter(|s| !s.is_empty()) {
            let (a, b) = (model.dof_tree[s[0] as usize], model.dof_tree[s[s.len() - 1] as usize]);
            if a != b && self.pairs.last() != Some(&(a, b)) {
                self.pairs.push((a, b));
            }
        }
        self.ends.clear();
        self.ends.resize(n + 2, 0);
        for &(a, b) in &self.pairs {
            self.ends[a as usize + 2] += 1;
            self.ends[b as usize + 2] += 1;
        }
        for i in 2..n + 2 {
            self.ends[i] += self.ends[i - 1];
        }
        self.others.resize(2 * self.pairs.len(), 0);
        for &(a, b) in &self.pairs {
            for (a, b) in [(a, b), (b, a)] {
                let at = &mut self.ends[a as usize + 1];
                self.others[*at as usize] = b;
                *at += 1;
            }
        }
        let degree = |ends: &[u32], i: u32| ends[i as usize + 1] - ends[i as usize];
        // Walks from tree to tree, nearest first. The last one found is far out: start there.
        self.seen.clear();
        self.seen.resize(n, 0);
        self.queue.clear();
        for tree in 0..n as u32 {
            if self.seen[tree as usize] == u32::MAX {
                continue;
            }
            let from = self.queue.len();
            let mut start = tree;
            for mark in [1, 2, u32::MAX] {
                self.queue.truncate(from);
                self.queue.push(start);
                self.seen[start as usize] = mark;
                let mut i = from;
                while i < self.queue.len() {
                    let t = self.queue[i] as usize;
                    let found = self.queue.len();
                    for &o in &self.others[self.ends[t] as usize..self.ends[t + 1] as usize] {
                        if self.seen[o as usize] != mark {
                            self.seen[o as usize] = mark;
                            self.queue.push(o);
                        }
                    }
                    self.queue[found..].sort_unstable_by_key(|&o| (degree(&self.ends, o), o));
                    i += 1;
                }
                start = self.queue[self.queue.len() - 1];
            }
        }
        // Where each tree starts, then each coordinate.
        for (i, &t) in self.queue.iter().rev().enumerate() {
            self.seen[t as usize] = i as u32;
        }
        self.ends.clear();
        self.ends.resize(n + 1, 0);
        for &t in &model.dof_tree {
            self.ends[self.seen[t as usize] as usize + 1] += 1;
        }
        for i in 1..=n {
            self.ends[i] += self.ends[i - 1];
        }
        for (place, &t) in self.place.iter_mut().zip(&model.dof_tree) {
            let next = &mut self.ends[self.seen[t as usize] as usize];
            *place = *next;
            *next += 1;
        }
        true
    }

    /// Solve H x = b for `x`, which holds b at first, with H in this order.
    fn solve(&mut self, h: &[f64], first: &[usize], x: &mut [f64]) {
        self.x.resize(x.len(), 0.0);
        for (x, &i) in x.iter().zip(&self.place) {
            self.x[i as usize] = *x;
        }
        solve_envelope(h, first, &mut self.x);
        for (x, &i) in x.iter_mut().zip(&self.place) {
            *x = self.x[i as usize];
        }
    }
}

/// Factor H = L L^T in place, where only the lower triangle of H is given, by rows. Row `i` starts to be
/// nonzero at column `first[i]`. The diagonal of L is stored as its inverse.
#[inline(never)]
fn factor_envelope(h: &mut [f64], first: &[usize]) {
    let n = first.len();
    for i in 0..n {
        let fi = first[i];
        let (above, row) = h.split_at_mut(i * n);
        let mut sum = row[i];
        for j in fi..i {
            let from = fi.max(first[j]);
            let other = &above[j * n..j * n + j + 1];
            let x = if from < j { row[j] - wide_dot(&row[from..j], &other[from..j]) } else { row[j] };
            let x = x * other[j];
            row[j] = x;
            sum -= x * x;
        }
        row[i] = 1.0 / sum.max(1e-300).sqrt();
    }
}
/// Solve H x = b with the factors of `factor_envelope`. `x` holds b at first.
#[inline(never)]
fn solve_envelope(h: &[f64], first: &[usize], x: &mut [f64]) {
    let n = x.len();
    for i in 0..n {
        let row = &h[i * n..i * n + i + 1];
        x[i] = (x[i] - dot(&row[first[i]..i], &x[first[i]..i])) * row[i];
    }
    for i in (0..n).rev() {
        let row = &h[i * n..i * n + i + 1];
        let own = x[i] * row[i];
        x[i] = own;
        axpy(-own, &row[first[i]..i], &mut x[first[i]..i]);
    }
}

impl Row {
    #[inline(always)]
    fn velocity(&self, column: &[f64], dofs: &[u32], w: &[f64]) -> f64 {
        let range = self.at..self.at + self.len;
        let mut sum = 0.0;
        for (x, &i) in column[range.clone()].iter().zip(&dofs[range]) {
            sum = madd(*x, w[i as usize], sum);
        }
        self.sign * sum
    }
    /// Apply impulse `d` to the velocities.
    #[inline(always)]
    fn push(&self, d: f64, column: &[f64], dofs: &[u32], w: &mut [f64]) {
        let (range, d) = (self.at..self.at + self.len, self.sign * d);
        for (x, &i) in column[range.clone()].iter().zip(&dofs[range]) {
            let w = &mut w[i as usize];
            *w = madd(*x, d, *w);
        }
    }
    #[inline]
    fn clip(&self, lambda: f64) -> f64 {
        if self.bound > 0.0 { lambda.clamp(-self.bound, self.bound) } else { lambda.max(0.0) }
    }
    /// Does it keep the target velocity, instead of being open or sliding?
    #[inline]
    fn holds(&self) -> bool {
        if self.bound > 0.0 { self.lambda.abs() < self.bound } else { self.lambda > 0.0 }
    }
    #[inline(always)]
    fn set(&mut self, lambda: f64, column: &[f64], dofs: &[u32], w: &mut [f64]) {
        let d = lambda - self.lambda;
        self.lambda = lambda;
        if d != 0.0 {
            self.push(d, column, dofs, w);
        }
    }
}

/// Impulse per velocity change, or 0 where nothing gives way.
#[inline(always)]
fn inverse(diag: f64) -> f64 {
    if diag > 1e-12 { 1.0 / diag } else { 0.0 }
}

/// Solve A x = b in place, with A by rows. The first `even` rows and columns are symmetric and positive;
/// of those rows, only the entries from the diagonal on are read. Returns false if a pivot is not positive.
fn eliminate(a: &mut [f64], b: &mut [f64], even: usize) -> bool {
    let n = b.len();
    for i in 0..n {
        let (above, below) = a.split_at_mut((i + 1) * n);
        let row = &mut above[i * n..];
        // Not only small, but also infinite or not a number.
        if !(row[i] > 1e-14 && row[i].is_finite()) {
            return false;
        }
        let inv = 1.0 / row[i];
        row[i] = inv;
        for (r, other) in (i + 1..n).zip(below.chunks_exact_mut(n)) {
            // What is left stays symmetric.
            let (from, f) = if r < even { (r, row[r] * inv) } else { (i + 1, other[i] * inv) };
            if f != 0.0 {
                axpy(-f, &row[from..], &mut other[from..]);
                b[r] -= f * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        let row = &a[i * n..(i + 1) * n];
        b[i] = (b[i] - dot(&row[i + 1..], &b[i + 1..])) * row[i];
    }
    true
}

/// `dot` for longer vectors: four sums side by side.
#[inline(always)]
fn wide_dot(a: &[f64], b: &[f64]) -> f64 {
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let rest = dot(ca.remainder(), cb.remainder());
    let mut s = [0.0; 4];
    for (a, b) in ca.zip(cb) {
        for k in 0..4 {
            s[k] = madd(a[k], b[k], s[k]);
        }
    }
    s[0] + s[1] + s[2] + s[3] + rest
}
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn axpy(s: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y = madd(s, *x, *y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pendulum mounted off-center on a turntable: a base spun by a heavy flywheel joint, or
    /// a still body that is moved.
    fn turntable(moved: bool, dt: f64, integrator: Integrator) -> f64 {
        let mut m = Model::new();
        (m.dt, m.integrator) = (dt, integrator);
        let base = m.body(WORLD, V3::ZERO);
        if !moved {
            m.joint(base, Joint::hinge(V3::Z));
            m.geom(base, Geom::new(Shape::Sphere { r: 1.0 }, 1e9).visual_only());
        }
        let rod = m.body(base, v3(0.5, 0.0, 0.0));
        m.joint(rod, Joint::hinge(V3::Y));
        let end = v3(0.0, 0.0, -0.4);
        m.geom(rod, Geom::capsule_between(V3::ZERO, end, 0.03, 1.0).visual_only());
        let mut s = Sim::new(Arc::new(m.finalize()));
        let spin = 3.0;
        if moved {
            s.glide(base, V3::ZERO, V3::Z * spin);
            s.glide.copy_from_slice(&s.glide_next); // Already spinning at the start.
        } else {
            s.v[0] = spin;
        }
        s.forward();
        for _ in 0..(1.5 / dt).round() as usize {
            s.step();
        }
        assert!((s.pose[base].q.rotate(V3::X) - v3(4.5f64.cos(), 4.5f64.sin(), 0.0)).norm() < 1e-6);
        *s.q.last().unwrap()
    }

    /// A contact whose normal cannot move stays out of it, however easily its tangents move.
    #[test]
    fn friction_does_not_push_through_a_normal_that_cannot_move() {
        let mut t = Touch {
            at: 0,
            len: 0,
            friction: 1.0,
            lambda: [0.0; 4],
            target: [0.0; 4],
            diag: [1e-14, 1.0, 1.0, 0.0],
            inv_diag: [inverse(1e-14), 1.0, 1.0, 0.0],
            slide: 1.0,
            cross: [1e-7, 0.0],
            step: [0.0; 4],
            search: [0.0; 4],
        };
        assert_eq!(t.update([-1.0, -1.0, 0.0, 0.0]), [0.0; 4]);
    }

    /// Without friction nothing holds the tangents, also not in Newton steps from rest.
    #[test]
    fn no_friction_means_no_tangent_springs() {
        let t = Touch {
            at: 0,
            len: 0,
            friction: 0.0,
            lambda: [1.0, 0.0, 0.0, 0.0],
            target: [0.0; 4],
            diag: [1.0, 1.0, 1.0, 0.0],
            inv_diag: [1.0, 1.0, 1.0, 0.0],
            slide: 1.0,
            cross: [0.0; 2],
            step: [0.0; 4],
            search: [0.0; 4],
        };
        for slip in [0.0, 0.1] {
            let s = Spring::new(&t, t.lambda, [0.0, slip, 0.0, 0.0]);
            assert_eq!((s.force, s.tangent), ([1.0, 0.0, 0.0, 0.0], [0.0; 3]));
        }
    }

    /// What pressed on a contact in the last step does not rub if nothing can press on it now.
    #[test]
    fn an_impulse_without_effect_is_forgotten() {
        let mut m = Model::new();
        (m.dt, m.gravity) = (0.004, V3::ZERO);
        m.ground();
        let b = m.body(WORLD, v3(0.0, 0.0, 0.1));
        m.joint(b, Joint::slide(V3::X));
        m.geom(b, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
        let mut s = Sim::new(Arc::new(m.finalize()));
        s.v[0] = 1.0;
        s.step();
        assert_eq!(s.contacts.len(), 1);
        s.contacts[0].held.start[0] = 1.0;
        s.step();
        assert_eq!(s.v[0], 1.0);
    }

    /// Friction that lifts a sliding foot more than its normal impulse does.
    #[test]
    fn normal_impulse_and_friction_do_not_chase_each_other() {
        let a = [[1.0, 1.2, 0.0], [1.2, 3.0, 0.0], [0.0, 0.0, 3.0]];
        let mut t = Touch {
            at: 0,
            len: 0,
            friction: 1.0,
            lambda: [0.0; 4],
            target: [0.0; 4],
            diag: [1.0, 3.0, 3.0, 0.0],
            inv_diag: [1.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            slide: 1.0 / 3.0,
            cross: [1.2, 0.0],
            step: [0.0; 4],
            search: [0.0; 4],
        };
        let mut speed = [-0.3, -5.0, 0.0, 0.0];
        for _ in 0..20 {
            let d = t.update(speed);
            for (s, a) in speed.iter_mut().zip(a) {
                *s += a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
            }
        }
        assert!(speed[0].abs() < 1e-12 && (t.lambda[0] - 0.3 / 2.2).abs() < 1e-12, "{speed:?} {:?}", t.lambda);
        assert!((t.lambda[1] - t.lambda[0]).abs() < 1e-12 && speed[1] < 0.0);
    }

    /// What was learned from quiet steps says nothing about a load that is new.
    #[test]
    fn a_new_load_after_a_long_rest_is_taken_whole() {
        let mut m = Model::new();
        (m.dt, m.gravity, m.solver_iterations) = (0.004, V3::ZERO, 1);
        let mut at = WORLD;
        for i in 0..2 {
            at = m.body(at, v3(0.0, 0.0, i as f64));
            let mut j = Joint::slide(V3::X);
            j.friction = 10.0;
            m.joint(at, j);
            m.geom(at, Geom::new(Shape::Sphere { r: 0.1 }, 1.0));
        }
        let m = Arc::new(m.finalize());
        let after = |rest: usize| {
            let mut s = Sim::new(m.clone());
            for _ in 0..rest {
                s.step();
            }
            s.qfrc.copy_from_slice(&[-2.0, -1.0]);
            for _ in 0..3 {
                s.step();
            }
            s.v.clone()
        };
        assert!(after(0)[0] != 0.0, "one sweep should not be enough here");
        assert_eq!(after(0), after(500));
    }

    #[test]
    fn six_coordinates_of_two_trees_are_no_block() {
        // Two sliding boxes that touch, and a long chain that makes another order of the coordinates pay.
        let mut m = Model::new();
        (m.dt, m.gravity) = (0.004, v3(0.0, 0.0, -9.81));
        m.ground();
        let slide = |m: &mut Model, b| {
            for axis in [V3::X, V3::Y, V3::Z] {
                m.joint(b, Joint::slide(axis));
            }
        };
        for i in 0..2 {
            let b = m.body(WORLD, v3(0.0, 0.0, 0.099 + 0.199 * i as f64));
            slide(&mut m, b);
            m.geom(b, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
        }
        let mut at = WORLD;
        for i in 0..60 {
            at = m.body(at, if i == 0 { v3(5.0, 0.0, 5.0) } else { v3(0.05, 0.0, 0.0) });
            let mut j = Joint::hinge(V3::Y);
            j.friction = 0.01;
            m.joint(at, j);
            let mut g = Geom::new(Shape::Sphere { r: 0.01 }, 0.1);
            g.friction = 0.0;
            m.geom(at, g);
        }
        let mut s = Sim::new(Arc::new(m.finalize()));
        for _ in 0..300 {
            s.step();
        }
        assert!(s.is_finite() && s.pose[2].p.z > 0.29, "{:?}", s.pose[2].p);
    }

    /// Small errors may stay for some time. But solving for them must not be the cause of the next ones.
    #[test]
    fn a_resting_tower_is_left_alone() {
        for boxes in [5, 8, 10] {
            let mut m = Model::new();
            m.dt = 0.004;
            m.ground();
            for i in 0..boxes {
                let b = m.body(WORLD, v3(0.0, 0.0, 0.1 + 0.2 * i as f64));
                m.joint(b, Joint::free());
                m.geom(b, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
            }
            let mut s = Sim::new(Arc::new(m.finalize()));
            for (i, v) in s.v.iter_mut().enumerate() {
                *v = 0.03 * (12.9898 * (i + 1) as f64).sin();
            }
            let mut solved = 0;
            for i in 0..2000 {
                s.step();
                solved += (i >= 1000 && s.contacts.iter().any(|c| c.held.quiet == 0)) as usize;
            }
            assert!(solved < 100, "{boxes} boxes: {solved} of 1000 steps had to be solved for");
            let top = s.v.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            assert!(top < 5e-5, "{boxes} boxes still move at {top} m/s");
        }
    }

    /// The friction in a tower that turns with its base turns along, and is no news for the solver. On a faster table
    /// (0.05 rad/s) other errors are large enough to solve for.
    #[test]
    fn a_tower_on_a_turntable_is_left_alone() {
        for turn in [0.005, -0.005, 0.02, -0.02] {
            let mut m = Model::new();
            m.dt = 0.004;
            let table = m.body(WORLD, v3(0.0, 0.0, 0.1));
            m.geom(table, Geom::new(Shape::Box { half: v3(1.0, 1.0, 0.1) }, 0.0));
            for i in 0..5 {
                let b = m.body(WORLD, v3(0.2, 0.01 * (i % 2) as f64, 0.3 + 0.2 * i as f64));
                m.joint(b, Joint::free());
                m.geom(b, Geom::new(Shape::Box { half: v3(0.1, 0.1, 0.1) }, 1.0));
            }
            let mut s = Sim::new(Arc::new(m.finalize()));
            s.glide(table, V3::ZERO, V3::Z * turn);
            let mut solved = 0;
            for i in 0..1500 {
                s.step();
                solved += (i >= 1000 && s.contacts.iter().any(|c| c.held.quiet == 0)) as usize;
            }
            assert!(solved < 50, "{turn} rad/s: {solved} of 500 steps had to be solved for");
        }
    }

    #[test]
    fn parts_on_a_spinning_base_feel_its_motion() {
        let truth = turntable(false, 1e-3, Integrator::Rk4);
        assert!(truth.abs() > 0.05, "the pendulum should swing outward: {truth}");
        let rk4 = turntable(true, 4e-3, Integrator::Rk4);
        assert!((rk4 - truth).abs() < 1e-7, "rk4 {rk4} vs {truth}");
        let simple = turntable(true, 1e-3, Integrator::SemiImplicit);
        assert!((simple - truth).abs() < 3e-3, "semi-implicit {simple} vs {truth}");
    }
}
