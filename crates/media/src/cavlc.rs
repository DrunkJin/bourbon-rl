//! Bit writer and CAVLC residual coding (ITU-T H.264, clause 9.2).

#[derive(Default)]
pub struct Bits {
    bytes: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    pub fn u(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32 && (count == 32 || value >> count == 0));
        self.acc = self.acc << count | value as u64;
        self.n += count;
        while self.n >= 8 {
            self.n -= 8;
            self.bytes.push((self.acc >> self.n) as u8);
        }
    }
    /// Unsigned Exp-Golomb.
    pub fn ue(&mut self, v: u32) {
        let len = 32 - (v + 1).leading_zeros();
        self.u(0, len - 1);
        self.u(v + 1, len);
    }
    /// Signed Exp-Golomb.
    pub fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { 2 * v.unsigned_abs() });
    }
    /// Stop bit and byte alignment.
    pub fn finish(mut self) -> Vec<u8> {
        self.u(1, 1);
        if self.n > 0 {
            self.u(0, 8 - self.n);
        }
        self.bytes
    }
}

// coeff_token (length, code), indexed by [table][4 * total + trailing ones].
#[rustfmt::skip]
const TOKEN_LEN: [[u8; 68]; 3] = [
    [1,0,0,0, 6,2,0,0, 8,6,3,0, 9,8,7,5, 10,9,8,6, 11,10,9,7, 13,11,10,8, 13,13,11,9, 13,13,13,10,
     14,14,13,11, 14,14,14,13, 15,15,14,14, 15,15,15,14, 16,15,15,15, 16,16,16,15, 16,16,16,16, 16,16,16,16],
    [2,0,0,0, 6,2,0,0, 6,5,3,0, 7,6,6,4, 8,6,6,4, 8,7,7,5, 9,8,8,6, 11,9,9,6, 11,11,11,7,
     12,11,11,9, 12,12,12,11, 12,12,12,11, 13,13,13,12, 13,13,13,13, 13,14,13,13, 14,14,14,13, 14,14,14,14],
    [4,0,0,0, 6,4,0,0, 6,5,4,0, 6,5,5,4, 7,5,5,4, 7,5,5,4, 7,6,6,4, 7,6,6,4, 8,7,7,5,
     8,8,7,6, 9,8,8,7, 9,9,8,8, 9,9,9,8, 10,9,9,9, 10,10,10,10, 10,10,10,10, 10,10,10,10],
];
#[rustfmt::skip]
const TOKEN_CODE: [[u8; 68]; 3] = [
    [1,0,0,0, 5,1,0,0, 7,4,1,0, 7,6,5,3, 7,6,5,3, 7,6,5,4, 15,6,5,4, 11,14,5,4, 8,10,13,4,
     15,14,9,4, 11,10,13,12, 15,14,9,12, 11,10,13,8, 15,1,9,12, 11,14,13,8, 7,10,9,12, 4,6,5,8],
    [3,0,0,0, 11,2,0,0, 7,7,3,0, 7,10,9,5, 7,6,5,4, 4,6,5,6, 7,6,5,8, 15,6,5,4, 11,14,13,4,
     15,10,9,4, 11,14,13,12, 8,10,9,8, 15,14,13,12, 11,10,9,12, 7,11,6,8, 9,8,10,1, 7,6,5,4],
    [15,0,0,0, 15,14,0,0, 11,15,13,0, 8,12,14,12, 15,10,11,11, 11,8,9,10, 9,14,13,9, 8,10,9,8, 15,14,13,13,
     11,14,10,12, 15,10,13,12, 11,14,9,12, 8,10,13,8, 13,7,9,12, 9,12,11,10, 5,8,7,6, 1,4,3,2],
];
const DC_TOKEN_LEN: [u8; 20] = [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7];
const DC_TOKEN_CODE: [u8; 20] = [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0];

const ZEROS_LEN: [&[u8]; 15] = [
    &[1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9],
    &[3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6],
    &[4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6],
    &[5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5],
    &[4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5],
    &[6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6],
    &[6, 5, 3, 3, 3, 2, 3, 4, 3, 6],
    &[6, 4, 5, 3, 2, 2, 3, 3, 6],
    &[6, 6, 4, 2, 2, 3, 2, 5],
    &[5, 5, 3, 2, 2, 2, 4],
    &[4, 4, 3, 3, 1, 3],
    &[4, 4, 2, 1, 3],
    &[3, 3, 1, 2],
    &[2, 2, 1],
    &[1, 1],
];
const ZEROS_CODE: [&[u8]; 15] = [
    &[1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1],
    &[7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0],
    &[5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0],
    &[3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0],
    &[5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    &[1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0],
    &[1, 1, 5, 4, 3, 3, 2, 1, 1, 0],
    &[1, 1, 1, 3, 3, 2, 2, 1, 0],
    &[1, 0, 1, 3, 2, 1, 1, 1],
    &[1, 0, 1, 3, 2, 1, 1],
    &[0, 1, 1, 2, 1, 3],
    &[0, 1, 1, 1, 1],
    &[0, 1, 1, 1],
    &[0, 1, 1],
    &[0, 1],
];
const DC_ZEROS_LEN: [&[u8]; 3] = [&[1, 2, 3, 3], &[1, 2, 2], &[1, 1]];
const DC_ZEROS_CODE: [&[u8]; 3] = [&[1, 1, 1, 0], &[1, 1, 0], &[1, 0]];
const RUN_LEN: [&[u8]; 7] = [
    &[1, 1],
    &[1, 2, 2],
    &[2, 2, 2, 2],
    &[2, 2, 2, 3, 3],
    &[2, 2, 3, 3, 3, 3],
    &[2, 3, 3, 3, 3, 3, 3],
    &[3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11],
];
const RUN_CODE: [&[u8]; 7] = [
    &[1, 0],
    &[1, 1, 0],
    &[3, 2, 1, 0],
    &[3, 2, 1, 1, 0],
    &[3, 2, 3, 2, 1, 0],
    &[3, 0, 1, 3, 2, 5, 4],
    &[7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
];

/// Neighbor context for `coeff_token`.
#[derive(Clone, Copy)]
pub enum Context {
    ChromaDc,
    /// Predicted number of coefficients (nC).
    Count(u32),
}

/// Write one block of coefficients in scan order. Returns the nonzero count.
pub fn residual(b: &mut Bits, coeffs: &[i32], context: Context) -> u8 {
    let mut levels = [0i32; 16];
    let mut runs = [0usize; 16];
    let (mut total, mut run) = (0, 0);
    // Collected from high to low frequency below; first walk up to find runs.
    for &c in coeffs {
        if c == 0 {
            run += 1;
        } else {
            levels[total] = c;
            runs[total] = run;
            total += 1;
            run = 0;
        }
    }
    let ones = levels[..total].iter().rev().take(3).take_while(|l| l.abs() == 1).count();
    let at = 4 * total + ones;
    match context {
        Context::ChromaDc => b.u(DC_TOKEN_CODE[at] as u32, DC_TOKEN_LEN[at] as u32),
        Context::Count(n) if n >= 8 => {
            let code = if total == 0 { 3 } else { 4 * (total - 1) + ones };
            b.u(code as u32, 6);
        }
        Context::Count(n) => {
            let t = if n < 2 { 0 } else if n < 4 { 1 } else { 2 };
            b.u(TOKEN_CODE[t][at] as u32, TOKEN_LEN[t][at] as u32);
        }
    }
    if total == 0 {
        return 0;
    }
    for &l in levels[..total].iter().rev().take(ones) {
        b.u((l < 0) as u32, 1);
    }
    let mut suffix = if total > 10 && ones < 3 { 1 } else { 0 };
    for (i, &l) in levels[..total].iter().rev().enumerate().skip(ones) {
        let mut code = if l > 0 { 2 * l - 2 } else { -2 * l - 1 } as u32;
        if i == ones && ones < 3 {
            code -= 2;
        }
        let prefix = |b: &mut Bits, zeros: u32| b.u(1, zeros + 1);
        if suffix == 0 && code < 14 {
            prefix(b, code);
        } else if suffix == 0 && code < 30 {
            prefix(b, 14);
            b.u(code - 14, 4);
        } else if suffix > 0 && code < 15 << suffix {
            prefix(b, code >> suffix);
            b.u(code & ((1 << suffix) - 1), suffix);
        } else {
            let base = if suffix == 0 { 30 } else { 15 << suffix };
            prefix(b, 15);
            b.u((code - base).min(4095), 12);
        }
        if suffix == 0 {
            suffix = 1;
        }
        if l.unsigned_abs() > 3 << (suffix - 1) && suffix < 6 {
            suffix += 1;
        }
    }
    let mut zeros: usize = runs[..total].iter().sum();
    if total < coeffs.len() {
        let (len, code) = match context {
            Context::ChromaDc => (DC_ZEROS_LEN[total - 1], DC_ZEROS_CODE[total - 1]),
            _ => (ZEROS_LEN[total - 1], ZEROS_CODE[total - 1]),
        };
        b.u(code[zeros] as u32, len[zeros] as u32);
    }
    for i in (1..total).rev() {
        if zeros == 0 {
            break;
        }
        let t = zeros.min(7) - 1;
        b.u(RUN_CODE[t][runs[i]] as u32, RUN_LEN[t][runs[i]] as u32);
        zeros -= runs[i];
    }
    total as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No code may be a prefix of another one in the same table.
    fn prefix_free(codes: Vec<(u32, u32)>) {
        for (i, &(la, a)) in codes.iter().enumerate() {
            for &(lb, b) in &codes[i + 1..] {
                let l = la.min(lb);
                assert!(a >> (la - l) != b >> (lb - l), "({la},{a}) and ({lb},{b})");
            }
        }
    }

    #[test]
    fn tables_are_prefix_free() {
        let pair = |l: &[u8], c: &[u8]| {
            let all = l.iter().zip(c).filter(|(l, _)| **l > 0);
            prefix_free(all.map(|(&l, &c)| (l as u32, c as u32)).collect());
        };
        (0..3).for_each(|t| pair(&TOKEN_LEN[t], &TOKEN_CODE[t]));
        pair(&DC_TOKEN_LEN, &DC_TOKEN_CODE);
        (0..15).for_each(|t| pair(ZEROS_LEN[t], ZEROS_CODE[t]));
        (0..3).for_each(|t| pair(DC_ZEROS_LEN[t], DC_ZEROS_CODE[t]));
        (0..7).for_each(|t| pair(RUN_LEN[t], RUN_CODE[t]));
    }
}
