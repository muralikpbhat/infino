//! Q2 (planning cost) and Q6 (table-wide per-path summary), on synthetic
//! per-file path dictionaries.
//!
//! F files, D distinct paths. Each file holds K = min(D, 2000) paths drawn
//! Zipf-like from the D (popular paths are in most files, the tail in few),
//! with real-looking stats. Each file's dictionary is encoded as the footer
//! stores it (zstd + base64). Measured:
//!   decode    decode every file's dictionary (what a cold planner does after
//!             fetching footers), and the heap the decoded dictionaries hold
//!   plan      resolve one path in every file: absent / min-max skip / typed
//!   rollup    the table-wide summary path → (types, rows, files, min, max),
//!             from every file's dictionary (full rebuild), and the cost to
//!             fold one new file into an existing summary

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use crate::arg;
use crate::paths::{Bound, PathDict, PathEntry, Ty};
use crate::synth::{Rng, Zipf};

const TYPED_PER_FILE: usize = 1024;
const REPEATS: usize = 5;

fn path_name(i: usize) -> String {
    // Two-to-four level paths, like `.tool.result.k12_3`.
    format!(".svc{}.result.f{}.v{}", i % 97, i / 97 % 53, i)
}

fn make_dict(file: usize, d: usize, z: &Zipf, per_file: usize) -> PathDict {
    let mut rng = Rng::new(file as u64 * 7919 + d as u64);
    let k = per_file.min(d);
    let mut ids = std::collections::HashSet::with_capacity(k);
    while ids.len() < k {
        ids.insert(z.sample(&mut rng));
    }
    let mut ids: Vec<usize> = ids.into_iter().collect();
    ids.sort();
    let mut entries: Vec<PathEntry> = ids
        .iter()
        .map(|&i| {
            let ty = match i % 4 {
                0 => Ty::Int,
                1 => Ty::Float,
                2 => Ty::Bool,
                _ => Ty::Str,
            };
            let rows = 1 + (5000.0 / (1.0 + i as f64).sqrt()) as u32;
            let (min, max) = match ty {
                Ty::Int => {
                    let a = rng.below(1000) as i64;
                    (Bound::I(a), Bound::I(a + rng.below(100_000) as i64))
                }
                Ty::Float => (Bound::F(rng.f64()), Bound::F(1.0 + rng.f64() * 1000.0)),
                Ty::Str => (Bound::S(format!("a{}", rng.below(100))), Bound::S(format!("z{}", rng.below(100)))),
                _ => (Bound::None, Bound::None),
            };
            PathEntry {
                path: path_name(i),
                ty,
                rows,
                values: rows,
                nulls: 0,
                conflicts: if rng.chance(0.02) { 1 } else { 0 },
                min,
                max,
                col: None,
            }
        })
        .collect();
    // Type the most-valued paths, up to the cap.
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by(|&a, &b| entries[b].values.cmp(&entries[a].values));
    for (c, &i) in order.iter().take(TYPED_PER_FILE).enumerate() {
        entries[i].col = Some(c as u32 + 2);
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    PathDict { entries }
}

#[derive(Default, Clone)]
struct Summary {
    types: u8,
    rows: u64,
    files: u32,
    typed_files: u32,
    min: f64,
    max: f64,
}

fn fold(s: &mut HashMap<String, Summary>, d: &PathDict) {
    for e in &d.entries {
        let x = match s.get_mut(e.path.as_str()) {
            Some(x) => x,
            None => s.entry(e.path.clone()).or_insert(Summary { min: f64::INFINITY, max: f64::NEG_INFINITY, ..Default::default() }),
        };
        x.types |= 1 << (e.ty as u8);
        x.rows += e.rows as u64;
        x.files += 1;
        x.typed_files += e.col.is_some() as u32;
        match (&e.min, &e.max) {
            (Bound::I(a), Bound::I(b)) => {
                x.min = x.min.min(*a as f64);
                x.max = x.max.max(*b as f64);
            }
            (Bound::F(a), Bound::F(b)) => {
                x.min = x.min.min(*a);
                x.max = x.max.max(*b);
            }
            _ => {}
        }
    }
}

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `plan --files 100,1000,10000 --paths 1000,10000,50000`
pub fn plan(args: &[String]) {
    let fs: Vec<usize> = arg(args, "--files", "100,1000,10000").split(',').map(|x| x.parse().expect("f")).collect();
    let ds: Vec<usize> = arg(args, "--paths", "1000,10000,50000").split(',').map(|x| x.parse().expect("d")).collect();
    let per_file: usize = arg(args, "--per-file", "2000").parse().expect("k");
    println!("PLAN\tper_file\tfiles\tpaths\tdict_KB_per_file\tdecode_ms\tdecoded_heap_MB\tplan_common_ms\tplan_rare_ms\tplan_absent_ms\trollup_ms\trollup_1thread_ms\trollup_heap_MB\trollup_paths\tfold_one_file_ms");
    for &d in &ds {
        let z = Zipf::new(d, 1.0);
        let max_f = *fs.iter().max().expect("f");
        let encoded: Vec<String> = (0..max_f).into_par_iter().map(|f| make_dict(f, d, &z, per_file).encode_b64()).collect();
        for &f in &fs {
            let enc = &encoded[..f];
            let kb = enc.iter().map(|e| e.len()).sum::<usize>() as f64 / f as f64 / 1e3;
            // decode (parallel, as a cold planner would after fetching footers)
            let mut dts = Vec::new();
            let mut heap = 0;
            let mut dicts: Vec<Arc<PathDict>> = Vec::new();
            for _ in 0..REPEATS {
                drop(std::mem::take(&mut dicts));
                let l0 = crate::alloc::live();
                let t = Instant::now();
                dicts = enc.par_iter().map(|e| Arc::new(PathDict::decode_b64(e))).collect();
                dts.push(t.elapsed().as_secs_f64() * 1e3);
                heap = crate::alloc::live().saturating_sub(l0);
            }
            // plan: resolve one path per file (warm: dictionaries decoded)
            let plan_for = |p: &str| {
                let mut v = Vec::new();
                for _ in 0..REPEATS {
                    let t = Instant::now();
                    let mut typed = 0usize;
                    let mut skip = 0usize;
                    for dct in &dicts {
                        match dct.get(p) {
                            None => skip += 1,
                            Some(e) => match (&e.max, e.col) {
                                (Bound::I(mx), _) if *mx < 50 => skip += 1,
                                (_, Some(_)) => typed += 1,
                                _ => {}
                            },
                        }
                    }
                    std::hint::black_box((typed, skip));
                    v.push(t.elapsed().as_secs_f64() * 1e3);
                }
                med(v)
            };
            let pc = plan_for(&path_name(0));
            let pr = plan_for(&path_name(d * 3 / 4));
            let pa = plan_for(".no.such.path");
            // rollup: full rebuild (parallel fold + reduce), and single thread
            let mut rts = Vec::new();
            let mut rheap = 0;
            let mut rpaths = 0;
            for _ in 0..REPEATS {
                let l0 = crate::alloc::live();
                let t = Instant::now();
                let s = dicts
                    .par_chunks(64)
                    .map(|ch| {
                        let mut s = HashMap::new();
                        for dct in ch {
                            fold(&mut s, dct);
                        }
                        s
                    })
                    .reduce(HashMap::new, |mut a, b| {
                        for (k, v) in b {
                            let x = a.entry(k).or_insert(Summary { min: f64::INFINITY, max: f64::NEG_INFINITY, ..Default::default() });
                            x.types |= v.types;
                            x.rows += v.rows;
                            x.files += v.files;
                            x.typed_files += v.typed_files;
                            x.min = x.min.min(v.min);
                            x.max = x.max.max(v.max);
                        }
                        a
                    });
                rts.push(t.elapsed().as_secs_f64() * 1e3);
                rheap = crate::alloc::live().saturating_sub(l0);
                rpaths = s.len();
            }
            let t = Instant::now();
            let mut s1 = HashMap::new();
            for dct in &dicts {
                fold(&mut s1, dct);
            }
            let r1 = t.elapsed().as_secs_f64() * 1e3;
            let mut one = Vec::new();
            for dct in dicts.iter().take(20) {
                let t = Instant::now();
                fold(&mut s1, dct);
                one.push(t.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "PLAN\t{per_file}\t{f}\t{d}\t{kb:.1}\t{:.1}\t{:.1}\t{pc:.3}\t{pr:.3}\t{pa:.3}\t{:.1}\t{r1:.1}\t{:.1}\t{rpaths}\t{:.3}",
                med(dts),
                heap as f64 / 1e6,
                med(rts),
                rheap as f64 / 1e6,
                med(one),
            );
        }
    }
}
