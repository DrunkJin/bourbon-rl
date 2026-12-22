//! Minimal MP4 container for one H.264 track, with the index first so clips stream.

use crate::h264::{Encoder, Sample};

fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(body);
    out
}

fn join(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_be_bytes()).collect()
}

pub fn mux(e: &Encoder, samples: &[Sample], fps: f64) -> Vec<u8> {
    const TICK: u32 = 90_000;
    let step = (TICK as f64 / fps).round() as u32;
    let n = samples.len() as u32;
    let duration = n * step;
    let (w, h) = (e.width as u16, e.height as u16);
    let matrix = words(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000]);

    let ftyp = atom(b"ftyp", &join(&[b"isom", &words(&[512]), b"isomiso2avc1mp41"]));
    let mvhd = atom(
        b"mvhd",
        &join(&[&words(&[0, 0, 0, TICK, duration, 0x10000, 0x0100_0000, 0, 0]), &matrix, &[0; 24], &words(&[2])]),
    );
    let tkhd = atom(
        b"tkhd",
        &join(&[
            &words(&[3, 0, 0, 1, 0, duration, 0, 0, 0, 0]),
            &matrix,
            &words(&[(w as u32) << 16, (h as u32) << 16]),
        ]),
    );
    let mdhd = atom(b"mdhd", &words(&[0, 0, 0, TICK, duration, 0x55C4_0000]));
    let hdlr = atom(b"hdlr", &join(&[&words(&[0, 0]), b"vide", &[0; 12], b"bourbon\0"]));
    let vmhd = atom(b"vmhd", &words(&[1, 0, 0]));
    let dref = atom(b"dref", &join(&[&words(&[0, 1]), &atom(b"url ", &words(&[1]))]));
    let avcc = {
        let (s, p) = (&e.sps, &e.pps);
        let head = [1, s[1], s[2], s[3], 0xFF, 0xE1];
        atom(
            b"avcC",
            &join(&[
                &head,
                &(s.len() as u16).to_be_bytes(),
                s,
                &[1],
                &(p.len() as u16).to_be_bytes(),
                p,
            ]),
        )
    };
    let avc1 = atom(
        b"avc1",
        &join(&[
            &[0, 0, 0, 0, 0, 0, 0, 1],
            &[0; 16],
            &w.to_be_bytes(),
            &h.to_be_bytes(),
            &words(&[0x48_0000, 0x48_0000, 0]),
            &1u16.to_be_bytes(),
            &[0; 32],
            &24u16.to_be_bytes(),
            &[0xFF, 0xFF],
            &avcc,
        ]),
    );
    let stsd = atom(b"stsd", &join(&[&words(&[0, 1]), &avc1]));
    let stts = atom(b"stts", &words(&[0, 1, n, step]));
    let keys: Vec<u32> =
        samples.iter().enumerate().filter(|(_, s)| s.key).map(|(i, _)| i as u32 + 1).collect();
    let stss = atom(b"stss", &join(&[&words(&[0, keys.len() as u32]), &words(&keys)]));
    let stsc = atom(b"stsc", &words(&[0, 1, 1, n, 1]));
    let sizes: Vec<u32> = samples.iter().map(|s| s.data.len() as u32).collect();
    let stsz = atom(b"stsz", &join(&[&words(&[0, 0, n]), &words(&sizes)]));

    let moov = |offset: u32| {
        let stco = atom(b"stco", &words(&[0, 1, offset]));
        let stbl = atom(b"stbl", &join(&[&stsd, &stts, &stss, &stsc, &stsz, &stco]));
        let minf = atom(b"minf", &join(&[&vmhd, &atom(b"dinf", &dref), &stbl]));
        let mdia = atom(b"mdia", &join(&[&mdhd, &hdlr, &minf]));
        atom(b"moov", &join(&[&mvhd, &atom(b"trak", &join(&[&tkhd, &mdia]))]))
    };
    let offset = ftyp.len() + moov(0).len() + 8;
    let mut out = join(&[&ftyp, &moov(offset as u32)]);
    out.extend(((sizes.iter().sum::<u32>()) + 8).to_be_bytes());
    out.extend(b"mdat");
    for s in samples {
        out.extend(&s.data);
    }
    out
}
