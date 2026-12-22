//! Small H.264 Constrained Baseline encoder: I16x16, P16x16 with whole-pixel motion,
//! P_Skip, CAVLC, constant quantizer. Output plays in browsers, QuickTime, and phones.

use crate::cavlc::{residual, Bits, Context};

/// Frames between key frames, so players can seek.
const KEY_INTERVAL: usize = 60;
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
/// Raster position (x, y) of each 4x4 luma block in coding order.
const BLOCKS: [(usize, usize); 16] = [
    (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1),
    (0, 2), (1, 2), (0, 3), (1, 3), (2, 2), (3, 2), (2, 3), (3, 3),
];
/// Quantizer multipliers and scales for positions (both even, both odd, mixed).
const MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066], [11916, 4660, 7490], [10082, 4194, 6554],
    [9362, 3647, 5825], [8192, 3355, 5243], [7282, 2893, 4559],
];
const SCALE: [[i32; 3]; 6] =
    [[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]];
const CHROMA_QP: [i32; 22] =
    [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39];
/// coded_block_pattern by code number, for inter macroblocks.
const INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44,
    33, 34, 36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

#[derive(Clone)]
struct Plane {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Plane {
    fn new(w: usize, h: usize) -> Plane {
        Plane { w, h, px: vec![0; w * h] }
    }
    /// Copy a block, repeating border pixels outside the plane.
    fn fetch(&self, x: i32, y: i32, size: usize, out: &mut [i32]) {
        let inside = x >= 0
            && y >= 0
            && x as usize + size <= self.w
            && y as usize + size <= self.h;
        for j in 0..size {
            let row = (y + j as i32).clamp(0, self.h as i32 - 1) as usize * self.w;
            for i in 0..size {
                let col = if inside {
                    x as usize + i
                } else {
                    (x + i as i32).clamp(0, self.w as i32 - 1) as usize
                };
                out[j * size + i] = self.px[row + col] as i32;
            }
        }
    }
}

#[derive(Clone)]
struct Frame {
    p: [Plane; 3],
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Unavailable,
    Intra,
    Inter,
}

pub struct Sample {
    /// Length-prefixed NAL units.
    pub data: Vec<u8>,
    pub key: bool,
}

pub struct Encoder {
    pub width: usize,
    pub height: usize,
    mbw: usize,
    mbh: usize,
    qp: i32,
    count: usize,
    reference: Frame,
    /// Nonzero counts of 4x4 blocks per plane, for CAVLC contexts.
    nnz: [Vec<u8>; 3],
    kind: Vec<Kind>,
    mv: Vec<(i32, i32)>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
}

/// Quantized macroblock residual plus its reconstruction.
struct Coded {
    luma_dc: [i32; 16],
    luma: [[i32; 16]; 16],
    chroma_dc: [[i32; 4]; 2],
    chroma: [[[i32; 16]; 4]; 2],
    recon: [Vec<u8>; 3],
}

impl Encoder {
    pub fn new(width: usize, height: usize, qp: i32) -> Encoder {
        let (mbw, mbh) = (width.div_ceil(16), height.div_ceil(16));
        let mbs = mbw * mbh;
        let qp = qp.clamp(12, 48);
        let frame = Frame {
            p: [
                Plane::new(mbw * 16, mbh * 16),
                Plane::new(mbw * 8, mbh * 8),
                Plane::new(mbw * 8, mbh * 8),
            ],
        };
        let level = if mbs <= 1620 { 30 } else if mbs <= 3600 { 31 } else if mbs <= 8192 { 41 } else { 52 };
        Encoder {
            width,
            height,
            mbw,
            mbh,
            qp,
            count: 0,
            reference: frame,
            nnz: [vec![0; mbs * 16], vec![0; mbs * 4], vec![0; mbs * 4]],
            kind: vec![Kind::Unavailable; mbs],
            mv: vec![(0, 0); mbs],
            sps: sps(width, height, mbw, mbh, level),
            pps: pps(qp),
        }
    }

    /// Encode one packed RGB image.
    pub fn encode(&mut self, rgb: &[u8]) -> Sample {
        assert_eq!(rgb.len(), self.width * self.height * 3);
        let source = self.convert(rgb);
        let key = self.count % KEY_INTERVAL == 0;
        let frame_num = (self.count % KEY_INTERVAL) as u32;
        let mut b = Bits::default();
        b.u(if key { 0x65 } else { 0x41 }, 8);
        b.ue(0);
        b.ue(if key { 7 } else { 5 });
        b.ue(0);
        b.u(frame_num, 8);
        if key {
            b.ue((self.count / KEY_INTERVAL % 2) as u32);
            b.u(0, 2);
        } else {
            b.u(0, 3);
        }
        b.se(0);
        b.ue(1); // deblocking off

        self.kind.fill(Kind::Unavailable);
        self.nnz.iter_mut().for_each(|n| n.fill(0));
        let mut recon = self.reference.clone();
        let mut skipped = 0;
        for my in 0..self.mbh {
            for mx in 0..self.mbw {
                self.macroblock(&mut b, &source, &mut recon, mx, my, key, &mut skipped);
            }
        }
        if skipped > 0 {
            b.ue(skipped);
        }
        self.reference = recon;
        self.count += 1;
        let nal = escape(&b.finish());
        let mut data = (nal.len() as u32).to_be_bytes().to_vec();
        data.extend(nal);
        Sample { data, key }
    }

    /// The decoder's view of the last frame: Y, U, V planes cropped to the image size.
    pub fn decoded(&self) -> Vec<u8> {
        let mut out = vec![];
        for (k, p) in self.reference.p.iter().enumerate() {
            let s = if k == 0 { 1 } else { 2 };
            for row in p.px.chunks_exact(p.w).take(self.height / s) {
                out.extend_from_slice(&row[..self.width / s]);
            }
        }
        out
    }

    /// RGB to BT.709 limited range, 4:2:0, padded to whole macroblocks.
    fn convert(&self, rgb: &[u8]) -> Frame {
        let mut f = self.reference.clone();
        let at = |x: usize, y: usize| {
            let i = 3 * (y.min(self.height - 1) * self.width + x.min(self.width - 1));
            [rgb[i] as i32, rgb[i + 1] as i32, rgb[i + 2] as i32]
        };
        let (w, h) = (f.p[0].w, f.p[0].h);
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = at(x, y);
                f.p[0].px[y * w + x] = ((11966 * r + 40254 * g + 4064 * b + 32768 >> 16) + 16) as u8;
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let mut s = [0; 3];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let c = at(2 * x + dx, 2 * y + dy);
                    (0..3).for_each(|k| s[k] += c[k]);
                }
                let [r, g, b] = s;
                let i = y * w / 2 + x;
                f.p[1].px[i] = ((-6596 * r - 22189 * g + 28784 * b + (1 << 17) >> 18) + 128) as u8;
                f.p[2].px[i] = ((28784 * r - 26145 * g - 2639 * b + (1 << 17) >> 18) + 128) as u8;
            }
        }
        f
    }

    #[allow(clippy::too_many_arguments)]
    fn macroblock(
        &mut self,
        b: &mut Bits,
        source: &Frame,
        recon: &mut Frame,
        mx: usize,
        my: usize,
        key: bool,
        skipped: &mut u32,
    ) {
        let mb = my * self.mbw + mx;
        let (x, y) = (mx as i32 * 16, my as i32 * 16);
        let mut src = [vec![0; 256], vec![0; 64], vec![0; 64]];
        source.p[0].fetch(x, y, 16, &mut src[0]);
        source.p[1].fetch(x / 2, y / 2, 8, &mut src[1]);
        source.p[2].fetch(x / 2, y / 2, 8, &mut src[2]);

        if !key {
            // Try skip first: in mostly static scenes it covers the majority of blocks.
            let skip_mv = self.skip_mv(mx, my);
            let pred = self.predict_inter(x, y, skip_mv);
            let c = self.code(&src, &pred, false);
            if c.is_zero() {
                *skipped += 1;
                store(recon, x as usize, y as usize, &c.recon);
                self.kind[mb] = Kind::Inter;
                self.mv[mb] = skip_mv;
                return;
            }
            let guess = self.predict_mv(mx, my);
            let (mv, cost) = self.search(&src[0], x, y, mx, my, guess);
            let (mode, intra_pred, intra_cost) = self.predict_luma(recon, &src[0], mx, my);
            if cost <= intra_cost + 200 {
                let pred = self.predict_inter(x, y, mv);
                let c = self.code(&src, &pred, false);
                b.ue(*skipped);
                *skipped = 0;
                self.write_inter(b, &c, mx, my, mv, guess);
                store(recon, x as usize, y as usize, &c.recon);
                self.kind[mb] = Kind::Inter;
                self.mv[mb] = mv;
                return;
            }
            b.ue(*skipped);
            *skipped = 0;
            self.intra(b, recon, &src, mx, my, mode, intra_pred, 5);
        } else {
            let (mode, pred, _) = self.predict_luma(recon, &src[0], mx, my);
            self.intra(b, recon, &src, mx, my, mode, pred, 0);
        }
        self.kind[mb] = Kind::Intra;
        self.mv[mb] = (0, 0);
    }

    #[allow(clippy::too_many_arguments)]
    fn intra(
        &mut self,
        b: &mut Bits,
        recon: &mut Frame,
        src: &[Vec<i32>; 3],
        mx: usize,
        my: usize,
        mode: u32,
        luma: Vec<i32>,
        type_offset: u32,
    ) {
        let chroma = |p: &Plane| predict_chroma(p, mx, my);
        let pred = [luma, chroma(&recon.p[1]), chroma(&recon.p[2])];
        let c = self.code(src, &pred, true);
        let has_ac = c.luma.iter().any(|l| l.iter().any(|&v| v != 0));
        let cc = c.chroma_level();
        b.ue(type_offset + 1 + mode + 4 * cc + if has_ac { 12 } else { 0 });
        b.ue(0); // chroma prediction: DC
        b.se(0); // quantizer change
        residual(b, &ZIGZAG.map(|i| c.luma_dc[i]), self.context(0, mx, my, 0, 0));
        if has_ac {
            for (k, (bx, by)) in BLOCKS.into_iter().enumerate() {
                self.write_block(b, 0, mx, my, bx, by, &c.luma[k], true);
            }
        }
        self.write_chroma(b, &c, mx, my, cc);
        store(recon, mx * 16, my * 16, &c.recon);
    }

    fn write_inter(&mut self, b: &mut Bits, c: &Coded, mx: usize, my: usize, mv: (i32, i32), guess: (i32, i32)) {
        b.ue(0); // P_L0_16x16
        b.se(mv.0 - guess.0);
        b.se(mv.1 - guess.1);
        let mut cbp = 0;
        for (k, block) in c.luma.iter().enumerate() {
            if block.iter().any(|&v| v != 0) {
                cbp |= 1 << (k / 4);
            }
        }
        let cc = c.chroma_level();
        let code = cbp | (cc << 4) as u8;
        b.ue(INTER_CBP.iter().position(|&v| v == code).unwrap() as u32);
        if code != 0 {
            b.se(0);
        }
        for (k, (bx, by)) in BLOCKS.into_iter().enumerate() {
            if cbp >> (k / 4) & 1 == 1 {
                self.write_block(b, 0, mx, my, bx, by, &c.luma[k], false);
            }
        }
        self.write_chroma(b, c, mx, my, cc);
    }

    fn write_chroma(&mut self, b: &mut Bits, c: &Coded, mx: usize, my: usize, level: u32) {
        if level > 0 {
            for dc in &c.chroma_dc {
                residual(b, dc, Context::ChromaDc);
            }
        }
        if level == 2 {
            for p in 0..2 {
                for k in 0..4 {
                    self.write_block(b, p + 1, mx, my, k % 2, k / 2, &c.chroma[p][k], true);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_block(
        &mut self,
        b: &mut Bits,
        plane: usize,
        mx: usize,
        my: usize,
        bx: usize,
        by: usize,
        coeffs: &[i32; 16],
        skip_dc: bool,
    ) {
        let scan = ZIGZAG.map(|i| coeffs[i]);
        let context = self.context(plane, mx, my, bx, by);
        let n = residual(b, &scan[skip_dc as usize..], context);
        let per = if plane == 0 { 4 } else { 2 };
        self.nnz[plane][(my * self.mbw + mx) * per * per + by * per + bx] = n;
    }

    /// Expected coefficient count from the left and upper blocks.
    fn context(&self, plane: usize, mx: usize, my: usize, bx: usize, by: usize) -> Context {
        let per = if plane == 0 { 4 } else { 2 };
        let at = |mx: usize, my: usize, bx: usize, by: usize| {
            self.nnz[plane][(my * self.mbw + mx) * per * per + by * per + bx] as u32
        };
        let left = if bx > 0 {
            Some(at(mx, my, bx - 1, by))
        } else {
            (mx > 0).then(|| at(mx - 1, my, per - 1, by))
        };
        let up = if by > 0 {
            Some(at(mx, my, bx, by - 1))
        } else {
            (my > 0).then(|| at(mx, my - 1, bx, per - 1))
        };
        Context::Count(match (left, up) {
            (Some(a), Some(b)) => (a + b + 1) / 2,
            (a, b) => a.or(b).unwrap_or(0),
        })
    }

    fn neighbor(&self, mx: i32, my: i32) -> (Kind, (i32, i32)) {
        if mx < 0 || my < 0 || mx >= self.mbw as i32 {
            return (Kind::Unavailable, (0, 0));
        }
        let mb = my as usize * self.mbw + mx as usize;
        (self.kind[mb], self.mv[mb])
    }

    /// Median motion vector prediction (clause 8.4.1.3).
    fn predict_mv(&self, mx: usize, my: usize) -> (i32, i32) {
        let (mx, my) = (mx as i32, my as i32);
        let a = self.neighbor(mx - 1, my);
        let b = self.neighbor(mx, my - 1);
        let mut c = self.neighbor(mx + 1, my - 1);
        if c.0 == Kind::Unavailable {
            c = self.neighbor(mx - 1, my - 1);
        }
        if b.0 == Kind::Unavailable && c.0 == Kind::Unavailable && a.0 != Kind::Unavailable {
            return a.1;
        }
        let all = [a, b, c];
        let mut inter = all.iter().filter(|n| n.0 == Kind::Inter);
        if let (Some(only), None) = (inter.next(), inter.next()) {
            return only.1;
        }
        let median = |x: i32, y: i32, z: i32| x.max(y).min(x.min(y).max(z));
        (median(a.1 .0, b.1 .0, c.1 .0), median(a.1 .1, b.1 .1, c.1 .1))
    }

    fn skip_mv(&self, mx: usize, my: usize) -> (i32, i32) {
        let a = self.neighbor(mx as i32 - 1, my as i32);
        let b = self.neighbor(mx as i32, my as i32 - 1);
        let still = |n: (Kind, (i32, i32))| n.0 == Kind::Inter && n.1 == (0, 0);
        if a.0 == Kind::Unavailable || b.0 == Kind::Unavailable || still(a) || still(b) {
            (0, 0)
        } else {
            self.predict_mv(mx, my)
        }
    }

    /// Whole-pixel search from likely vectors, then a shrinking diamond.
    fn search(&self, src: &[i32], x: i32, y: i32, mx: usize, my: usize, guess: (i32, i32)) -> ((i32, i32), i32) {
        let reference = &self.reference.p[0];
        let mut block = [0i32; 256];
        let mut cost = |mv: (i32, i32)| {
            // Stay near the picture: far outside it every pixel is border.
            let (px, py) = (x + mv.0 / 4, y + mv.1 / 4);
            if px < -16 || py < -16 || px > reference.w as i32 || py > reference.h as i32 {
                return i32::MAX;
            }
            reference.fetch(px, py, 16, &mut block);
            let sad: i32 = src.iter().zip(&block).map(|(a, b)| (a - b).abs()).sum();
            sad + 2 * ((mv.0 - guess.0).abs().min(64) + (mv.1 - guess.1).abs().min(64)) / 4 * 4
        };
        let whole = |v: (i32, i32)| (v.0 / 4 * 4, v.1 / 4 * 4);
        let up = self.neighbor(mx as i32, my as i32 - 1).1;
        let mut best = ((0, 0), cost((0, 0)));
        for v in [whole(guess), up] {
            let c = cost(v);
            if c < best.1 {
                best = (v, c);
            }
        }
        for step in [32, 16, 8, 4] {
            for _ in 0..4 {
                let center = best.0;
                for (dx, dy) in [(step, 0), (-step, 0), (0, step), (0, -step)] {
                    let v = (center.0 + dx, center.1 + dy);
                    let c = cost(v);
                    if c < best.1 {
                        best = (v, c);
                    }
                }
                if best.0 == center {
                    break;
                }
            }
        }
        best
    }

    /// Motion-compensated prediction. Whole-pixel luma still gives half-pixel chroma.
    fn predict_inter(&self, x: i32, y: i32, mv: (i32, i32)) -> [Vec<i32>; 3] {
        let mut out = [vec![0; 256], vec![0; 64], vec![0; 64]];
        self.reference.p[0].fetch(x + (mv.0 >> 2), y + (mv.1 >> 2), 16, &mut out[0]);
        let (fx, fy) = (mv.0 & 7, mv.1 & 7);
        for k in 1..3 {
            let mut wide = [0i32; 81];
            self.reference.p[k].fetch(x / 2 + (mv.0 >> 3), y / 2 + (mv.1 >> 3), 9, &mut wide);
            for j in 0..8 {
                for i in 0..8 {
                    let p = |dx: usize, dy: usize| wide[(j + dy) * 9 + i + dx];
                    out[k][j * 8 + i] = ((8 - fx) * (8 - fy) * p(0, 0)
                        + fx * (8 - fy) * p(1, 0)
                        + (8 - fx) * fy * p(0, 1)
                        + fx * fy * p(1, 1)
                        + 32)
                        >> 6;
                }
            }
        }
        out
    }

    /// Best of vertical, horizontal, and DC prediction: (mode, block, cost).
    fn predict_luma(&self, recon: &Frame, src: &[i32], mx: usize, my: usize) -> (u32, Vec<i32>, i32) {
        let p = &recon.p[0];
        let at = |x: usize, y: usize| p.px[y * p.w + x] as i32;
        let (x, y) = (mx * 16, my * 16);
        let up: Option<Vec<i32>> = (my > 0).then(|| (0..16).map(|i| at(x + i, y - 1)).collect());
        let left: Option<Vec<i32>> = (mx > 0).then(|| (0..16).map(|j| at(x - 1, y + j)).collect());
        let sum = |v: &Option<Vec<i32>>| v.as_ref().map(|v| v.iter().sum::<i32>());
        let dc = match (sum(&up), sum(&left)) {
            (Some(a), Some(b)) => (a + b + 16) >> 5,
            (Some(a), None) | (None, Some(a)) => (a + 8) >> 4,
            _ => 128,
        };
        let mut options = vec![(2, vec![dc; 256])];
        if let Some(u) = up {
            options.push((0, u.repeat(16)));
        }
        if let Some(l) = left {
            options.push((1, l.iter().flat_map(|&v| [v; 16]).collect()));
        }
        options
            .into_iter()
            .map(|(m, b)| {
                let sad = src.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<i32>();
                (m, b, sad)
            })
            .min_by_key(|o| o.2)
            .unwrap()
    }

    /// Transform, quantize, and reconstruct one macroblock.
    fn code(&self, src: &[Vec<i32>; 3], pred: &[Vec<i32>; 3], intra: bool) -> Coded {
        let qp = self.qp;
        let qpc = if qp < 30 { qp } else { CHROMA_QP[qp as usize - 30] };
        let mut out = Coded {
            luma_dc: [0; 16],
            luma: [[0; 16]; 16],
            chroma_dc: [[0; 4]; 2],
            chroma: [[[0; 16]; 4]; 2],
            recon: [vec![0; 256], vec![0; 64], vec![0; 64]],
        };
        let mut dc = [0; 16];
        for (k, (bx, by)) in BLOCKS.into_iter().enumerate() {
            let mut t = forward(&src[0], &pred[0], 16, bx, by);
            if intra {
                dc[by * 4 + bx] = t[0];
                t[0] = 0;
            }
            out.luma[k] = quantize(&t, qp, intra);
        }
        let mut dc_back = [0; 16];
        if intra {
            let h = hadamard4(&dc).map(|v| (v + 1) >> 1);
            out.luma_dc = h.map(|v| quantize_dc(v, qp, true));
            let f = hadamard4(&out.luma_dc);
            let s = SCALE[qp as usize % 6][0];
            // qp >= 12 is guaranteed by the constructor.
            dc_back = f.map(|v| (v * s) << (qp / 6 - 2));
        }
        for (k, (bx, by)) in BLOCKS.into_iter().enumerate() {
            let mut d = dequantize(&out.luma[k], qp);
            if intra {
                d[0] = dc_back[by * 4 + bx];
            }
            inverse(&d, &pred[0], &mut out.recon[0], 16, bx, by);
        }
        for p in 0..2 {
            let mut dc = [0; 4];
            for k in 0..4 {
                let mut t = forward(&src[p + 1], &pred[p + 1], 8, k % 2, k / 2);
                dc[k] = t[0];
                t[0] = 0;
                out.chroma[p][k] = quantize(&t, qpc, intra);
            }
            out.chroma_dc[p] = hadamard2(&dc).map(|v| quantize_dc(v, qpc, intra));
            let s = SCALE[qpc as usize % 6][0];
            let back = hadamard2(&out.chroma_dc[p]).map(|v| ((v * s) << (qpc / 6)) >> 1);
            for k in 0..4 {
                let mut d = dequantize(&out.chroma[p][k], qpc);
                d[0] = back[k];
                inverse(&d, &pred[p + 1], &mut out.recon[p + 1], 8, k % 2, k / 2);
            }
        }
        out
    }
}

impl Coded {
    fn is_zero(&self) -> bool {
        self.luma.iter().flatten().all(|&v| v == 0) && self.chroma_level() == 0
    }
    /// 0: none, 1: DC only, 2: DC and AC.
    fn chroma_level(&self) -> u32 {
        if self.chroma.iter().flatten().flatten().any(|&v| v != 0) {
            2
        } else {
            self.chroma_dc.iter().flatten().any(|&v| v != 0) as u32
        }
    }
}

fn store(f: &mut Frame, x: usize, y: usize, recon: &[Vec<u8>; 3]) {
    for (k, block) in recon.iter().enumerate() {
        let (size, x, y) = if k == 0 { (16, x, y) } else { (8, x / 2, y / 2) };
        let p = &mut f.p[k];
        for (j, row) in block.chunks_exact(size).enumerate() {
            p.px[(y + j) * p.w + x..][..size].copy_from_slice(row);
        }
    }
}

/// Chroma DC prediction, separately for each 4x4 block.
fn predict_chroma(p: &Plane, mx: usize, my: usize) -> Vec<i32> {
    let (x, y) = (mx * 8, my * 8);
    let mut out = vec![0; 64];
    for k in 0..4 {
        let (bx, by) = (k % 2, k / 2);
        let up = (my > 0)
            .then(|| (0..4).map(|i| p.px[(y - 1) * p.w + x + bx * 4 + i] as i32).sum::<i32>());
        let left = (mx > 0)
            .then(|| (0..4).map(|j| p.px[(y + by * 4 + j) * p.w + x - 1] as i32).sum::<i32>());
        let one = |s: i32| (s + 2) >> 2;
        let dc = match (up, left, bx == by) {
            (Some(a), Some(b), true) => (a + b + 4) >> 3,
            (Some(a), _, _) if bx == 1 || left.is_none() => one(a),
            (_, Some(b), _) => one(b),
            (Some(a), None, _) => one(a),
            (None, None, _) => 128,
        };
        for j in 0..4 {
            out[(by * 4 + j) * 8 + bx * 4..][..4].fill(dc);
        }
    }
    out
}

fn class(i: usize) -> usize {
    match (i % 4 % 2, i / 4 % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

fn quantize(t: &[i32; 16], qp: i32, intra: bool) -> [i32; 16] {
    let bits = 15 + qp / 6;
    let round = (1 << bits) / if intra { 3 } else { 6 };
    std::array::from_fn(|i| {
        let q = (t[i].abs() * MF[qp as usize % 6][class(i)] + round) >> bits;
        q * t[i].signum()
    })
}

fn quantize_dc(v: i32, qp: i32, intra: bool) -> i32 {
    let bits = 16 + qp / 6;
    let round = (1i64 << bits) / if intra { 3 } else { 6 };
    let q = (v.abs() as i64 * MF[qp as usize % 6][0] as i64 + round) >> bits;
    q as i32 * v.signum()
}

fn dequantize(c: &[i32; 16], qp: i32) -> [i32; 16] {
    std::array::from_fn(|i| (c[i] * SCALE[qp as usize % 6][class(i)]) << (qp / 6))
}

/// Integer DCT of the prediction error of one 4x4 block.
fn forward(src: &[i32], pred: &[i32], stride: usize, bx: usize, by: usize) -> [i32; 16] {
    let at = |i: usize| (by * 4 + i / 4) * stride + bx * 4 + i % 4;
    let mut m: [i32; 16] = std::array::from_fn(|i| src[at(i)] - pred[at(i)]);
    for pass in 0..2 {
        let (step, skip) = if pass == 0 { (1, 4) } else { (4, 1) };
        for k in 0..4 {
            let i = |n: usize| k * skip + n * step;
            let (a, b, c, d) = (m[i(0)], m[i(1)], m[i(2)], m[i(3)]);
            let (s0, s1, d0, d1) = (a + d, b + c, a - d, b - c);
            m[i(0)] = s0 + s1;
            m[i(1)] = 2 * d0 + d1;
            m[i(2)] = s0 - s1;
            m[i(3)] = d0 - 2 * d1;
        }
    }
    m
}

fn inverse(c: &[i32; 16], pred: &[i32], out: &mut [u8], stride: usize, bx: usize, by: usize) {
    let mut m = *c;
    for pass in 0..2 {
        let (step, skip) = if pass == 0 { (1, 4) } else { (4, 1) };
        for k in 0..4 {
            let i = |n: usize| k * skip + n * step;
            let (a, b, c, d) = (m[i(0)], m[i(1)], m[i(2)], m[i(3)]);
            let (e, f, g, h) = (a + c, a - c, (b >> 1) - d, b + (d >> 1));
            m[i(0)] = e + h;
            m[i(1)] = f + g;
            m[i(2)] = f - g;
            m[i(3)] = e - h;
        }
    }
    for (i, v) in m.iter().enumerate() {
        let at = (by * 4 + i / 4) * stride + bx * 4 + i % 4;
        out[at] = (pred[at] + ((v + 32) >> 6)).clamp(0, 255) as u8;
    }
}

fn hadamard4(x: &[i32; 16]) -> [i32; 16] {
    let mut m = *x;
    for pass in 0..2 {
        let (step, skip) = if pass == 0 { (1, 4) } else { (4, 1) };
        for k in 0..4 {
            let i = |n: usize| k * skip + n * step;
            let (a, b, c, d) = (m[i(0)], m[i(1)], m[i(2)], m[i(3)]);
            m[i(0)] = a + b + c + d;
            m[i(1)] = a + b - c - d;
            m[i(2)] = a - b - c + d;
            m[i(3)] = a - b + c - d;
        }
    }
    m
}

fn hadamard2(x: &[i32; 4]) -> [i32; 4] {
    let [a, b, c, d] = *x;
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
}

fn sps(width: usize, height: usize, mbw: usize, mbh: usize, level: u32) -> Vec<u8> {
    let mut b = Bits::default();
    b.u(0x67, 8);
    b.u(66, 8); // Baseline
    b.u(0xC0, 8); // constrained
    b.u(level, 8);
    b.ue(0);
    b.ue(4); // frame_num has 8 bits
    b.ue(2); // output order equals decoding order
    b.ue(1); // one reference frame
    b.u(0, 1);
    b.ue(mbw as u32 - 1);
    b.ue(mbh as u32 - 1);
    b.u(1, 1);
    b.u(1, 1);
    let crop = ((mbw * 16 - width) / 2, (mbh * 16 - height) / 2);
    b.u((crop != (0, 0)) as u32, 1);
    if crop != (0, 0) {
        b.ue(0);
        b.ue(crop.0 as u32);
        b.ue(0);
        b.ue(crop.1 as u32);
    }
    b.u(1, 1); // VUI
    b.u(0, 2);
    b.u(1, 1); // video signal type
    b.u(5, 3);
    b.u(0, 1); // limited range
    b.u(1, 1);
    b.u(1, 8); // BT.709 primaries, transfer, matrix
    b.u(1, 8);
    b.u(1, 8);
    b.u(0, 5); // no chroma location, timing, HRD, or picture structure
    b.u(1, 1); // bitstream restriction: no reordering
    b.u(1, 1);
    for v in [0, 0, 16, 16, 0, 1] {
        b.ue(v);
    }
    escape(&b.finish())
}

fn pps(qp: i32) -> Vec<u8> {
    let mut b = Bits::default();
    b.u(0x68, 8);
    b.ue(0);
    b.ue(0);
    b.u(0, 2); // CAVLC
    b.ue(0);
    b.ue(0);
    b.ue(0);
    b.u(0, 3);
    b.se(qp - 26);
    b.se(0);
    b.se(0);
    b.u(1, 1); // deblocking control present
    b.u(0, 2);
    escape(&b.finish())
}

/// Insert emulation prevention bytes.
fn escape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len() + 8);
    let mut zeros = 0;
    for &v in nal {
        if zeros >= 2 && v <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if v == 0 { zeros + 1 } else { 0 };
        out.push(v);
    }
    out
}
