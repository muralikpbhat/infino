//! Q3: how many typed path columns one file can hold.
//!
//! One file of R rows whose rows each hold 50 leaves drawn uniformly from N
//! paths (a quarter each Int64 / Float64 / Boolean / short Utf8), so the
//! file has exactly N typed columns. Single-threaded, measured one file at a
//! time: shred time, Parquet write time, peak heap, file and footer size, and
//! per-file read overhead (footer decode, Arrow schema, path dictionary,
//! reading one column).

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::ParquetMetaDataReader;

use crate::arg;
use crate::paths::{PathDict, shred};
use crate::synth::Rng;

const LEAVES_PER_ROW: usize = 50;
const READ_REPEATS: usize = 10;

fn rows(n_paths: usize, n_rows: usize, seed: u64) -> Vec<String> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n_rows);
    let mut picked = Vec::with_capacity(LEAVES_PER_ROW);
    for _ in 0..n_rows {
        picked.clear();
        while picked.len() < LEAVES_PER_ROW.min(n_paths) {
            let p = rng.below(n_paths);
            if !picked.contains(&p) {
                picked.push(p);
            }
        }
        picked.sort();
        let mut s = String::with_capacity(LEAVES_PER_ROW * 24);
        s.push('{');
        let mut group = usize::MAX;
        for (i, &p) in picked.iter().enumerate() {
            let g = p / 100;
            if g != group {
                if group != usize::MAX {
                    s.push_str("},");
                } else if i > 0 {
                    s.push(',');
                }
                let _ = write!(s, "\"g{g}\":{{");
                group = g;
            } else {
                s.push(',');
            }
            let _ = match p % 4 {
                0 => write!(s, "\"p{p}\":{}", rng.below(1_000_000)),
                1 => write!(s, "\"p{p}\":{:.3}", rng.f64() * 1000.0),
                2 => write!(s, "\"p{p}\":{}", rng.chance(0.5)),
                _ => write!(s, "\"p{p}\":\"v{}\"", rng.below(1000)),
            };
        }
        s.push_str("}}");
        out.push(s);
    }
    out
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `sweep --n 64,256,1024,4096,10000 --rows 5000,100000`
pub fn sweep(args: &[String]) {
    let ns: Vec<usize> = arg(args, "--n", "64,256,1024,4096,10000")
        .split(',')
        .map(|x| x.parse().expect("n"))
        .collect();
    let rs: Vec<usize> = arg(args, "--rows", "5000,100000")
        .split(',')
        .map(|x| x.parse().expect("r"))
        .collect();
    println!(
        "SWEEP\tN\trows\tshred_ms\twrite_ms\tpeak_heap_MB\tacc_MB\tfile_MB\ttext_only_MB\tfooter_KB\tdict_KB\tfooter_decode_ms\tarrow_schema_ms\tdict_decode_ms\tmeta_heap_MB\tread1col_ms\tread_payload_ms"
    );
    for &r in &rs {
        for &n in &ns {
            let docs = rows(n, r, 7 + n as u64);
            // Text-only file of the same rows, for the size baseline.
            let text = shred(0, &docs, 0, None);
            let text_w = crate::write::write(&text, &docs, false);
            drop(text);

            let base = crate::alloc::reset_peak();
            let t = Instant::now();
            let s = shred(0, &docs, usize::MAX, None);
            let shred_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let w = crate::write::write(&s, &docs, true);
            let write_ms = t.elapsed().as_secs_f64() * 1e3;
            let peak = crate::alloc::peak().saturating_sub(base);
            let _typed = s.cols.len();
            let acc = s.acc_bytes;
            let first_col = 2usize;
            drop(s);

            let bytes: Bytes = w.bytes.clone();
            let mut fd = Vec::new();
            let mut asch = Vec::new();
            let mut dd = Vec::new();
            let mut r1 = Vec::new();
            let mut rp = Vec::new();
            let mut meta_heap = 0usize;
            for _ in 0..READ_REPEATS {
                let live0 = crate::alloc::live();
                let t = Instant::now();
                let m = ParquetMetaDataReader::new().parse_and_finish(&bytes).expect("meta");
                fd.push(t.elapsed().as_secs_f64() * 1e3);
                let m = Arc::new(m);
                let t = Instant::now();
                let arm = ArrowReaderMetadata::try_new(m.clone(), ArrowReaderOptions::new()).expect("arm");
                asch.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                let kv = m.file_metadata().key_value_metadata().expect("kv");
                let d = PathDict::decode_b64(kv[0].value.as_deref().expect("dict"));
                dd.push(t.elapsed().as_secs_f64() * 1e3);
                meta_heap = crate::alloc::live().saturating_sub(live0);
                let t = Instant::now();
                let mask = ProjectionMask::leaves(arm.metadata().file_metadata().schema_descr(), [first_col]);
                let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes.clone(), arm.clone())
                    .with_projection(mask)
                    .build()
                    .expect("rd");
                let mut cnt = 0;
                for b in rd {
                    cnt += b.expect("b").num_rows();
                }
                assert_eq!(cnt, r);
                r1.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                let mask = ProjectionMask::leaves(arm.metadata().file_metadata().schema_descr(), [1]);
                let rd = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes.clone(), arm)
                    .with_projection(mask)
                    .build()
                    .expect("rd");
                for b in rd {
                    let _ = b.expect("b");
                }
                rp.push(t.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "SWEEP\t{n}\t{r}\t{shred_ms:.1}\t{write_ms:.1}\t{:.1}\t{:.1}\t{:.2}\t{:.2}\t{:.1}\t{:.1}\t{:.2}\t{:.2}\t{:.2}\t{:.1}\t{:.2}\t{:.2}",
                peak as f64 / 1e6,
                acc as f64 / 1e6,
                w.bytes.len() as f64 / 1e6,
                text_w.bytes.len() as f64 / 1e6,
                w.footer_len as f64 / 1e3,
                w.dict_len as f64 / 1e3,
                median(fd),
                median(asch),
                median(dd),
                meta_heap as f64 / 1e6,
                median(r1),
                median(rp),
            );
        }
    }
}
