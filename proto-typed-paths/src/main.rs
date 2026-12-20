mod alloc;
mod cmd;
mod engine;
mod flatten;
mod paths;
mod merge;
mod plan;
mod read;
mod sweep;
mod synth;
mod variant;
mod write;

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;

use crate::flatten::{FlattenVisitor, JsonNode, flatten as walk};
use crate::synth::Corpus;

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

pub const SEED: u64 = 1750;

pub fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("stats") => stats(&args),
        Some("write") => cmd::write_layout(&args),
        Some("upload") => cmd::upload(&args),
        Some("query") => cmd::query(&args),
        Some("sweep") => sweep::sweep(&args),
        Some("plan") => plan::plan(&args),
        Some("variant") => variant::run(&args),
        Some("merge-sim") => merge::sim(&args),
        Some("merge-real") => merge::real(&args),
        Some("engine-load") => engine::load(&args),
        Some("engine-query") => engine::query(&args),
        _ => eprintln!("usage: proto <stats|...>"),
    }
}

/// Shape of the synthetic data: leaves per row, bytes per row, distinct
/// paths, and path frequencies (to pick the rare and the common path).
fn stats(args: &[String]) {
    let commits: usize = arg(args, "--commits", "200").parse().expect("n");
    let rows: usize = arg(args, "--rows", "5000").parse().expect("n");
    let corpus = Corpus::new(SEED);
    let t = Instant::now();
    struct V {
        leaves: usize,
        seen: HashMap<String, (u64, [u64; 6])>,
        row_paths: Vec<String>,
    }
    impl FlattenVisitor for V {
        fn node(&mut self, path: &str, node: JsonNode<'_>) {
            let k = match node {
                JsonNode::Object | JsonNode::Array => 5,
                JsonNode::Null => 4,
                JsonNode::Bool(_) => 2,
                JsonNode::String(_) => 3,
                JsonNode::Number(r) => {
                    if r.iter().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                        1
                    } else {
                        0
                    }
                }
            };
            if k != 5 {
                self.leaves += 1;
            }
            self.row_paths.push(path.to_owned());
            let e = self.seen.entry(path.to_owned()).or_default();
            e.1[k] += 1;
        }
    }
    let parts: Vec<(Vec<usize>, u64, HashMap<String, (u64, [u64; 6])>)> = (0..commits)
        .into_par_iter()
        .map(|c| {
            let rs = corpus.commit_rows(c, rows);
            let mut v = V { leaves: 0, seen: HashMap::new(), row_paths: Vec::new() };
            let mut leaves = Vec::with_capacity(rs.len());
            let mut bytes = 0u64;
            for r in &rs {
                bytes += r.len() as u64;
                v.leaves = 0;
                v.row_paths.clear();
                walk(r, &mut v);
                leaves.push(v.leaves);
                let mut rp = std::mem::take(&mut v.row_paths);
                rp.sort();
                rp.dedup();
                for p in &rp {
                    v.seen.get_mut(p).expect("seen").0 += 1;
                }
                v.row_paths = rp;
            }
            // seen.1 counted per node; .0 per row
            (leaves, bytes, v.seen)
        })
        .collect();
    let mut leaves: Vec<usize> = Vec::new();
    let mut bytes = 0u64;
    let mut seen: HashMap<String, (u64, [u64; 6])> = HashMap::new();
    let mut per_file_paths = Vec::new();
    for (l, b, s) in parts {
        leaves.extend(l);
        bytes += b;
        per_file_paths.push(s.len());
        for (k, v) in s {
            let e = seen.entry(k).or_default();
            e.0 += v.0;
            for i in 0..6 {
                e.1[i] += v.1[i];
            }
        }
    }
    leaves.sort();
    let n = leaves.len();
    println!("rows={n} gen+flatten={:?}", t.elapsed());
    println!(
        "leaves/row: min={} p50={} mean={:.1} p99={} max={}",
        leaves[0],
        leaves[n / 2],
        leaves.iter().sum::<usize>() as f64 / n as f64,
        leaves[n * 99 / 100],
        leaves[n - 1]
    );
    println!("bytes/row mean={:.0}", bytes as f64 / n as f64);
    println!("distinct paths={}", seen.len());
    per_file_paths.sort();
    println!(
        "paths per {rows}-row file: min={} p50={} max={}",
        per_file_paths[0],
        per_file_paths[per_file_paths.len() / 2],
        per_file_paths[per_file_paths.len() - 1]
    );
    let conflicted = seen.values().filter(|v| v.1[..4].iter().filter(|&&c| c > 0).count() > 1).count();
    println!("paths with >1 leaf type: {conflicted}");
    // candidates: int-only-ish paths near 0.3% of rows, and the most common int paths
    let mut ints: Vec<(&String, f64)> = seen
        .iter()
        .filter(|(p, v)| v.1[0] > 0 && v.1[0] >= v.1[3] && !p.contains("[]") && !p.contains("seg_"))
        .map(|(p, v)| (p, v.0 as f64 / n as f64))
        .collect();
    ints.sort_by(|a, b| (a.1 - 0.003).abs().total_cmp(&(b.1 - 0.003).abs()));
    println!("int paths near 0.3%:");
    for (p, s) in ints.iter().take(8) {
        println!("  {p}  {:.4}%  types={:?}", s * 100.0, seen[*p].1);
    }
    ints.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("most common int paths:");
    for (p, s) in ints.iter().take(5) {
        println!("  {p}  {:.2}%", s * 100.0);
    }
}
