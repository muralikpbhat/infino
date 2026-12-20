//! Q4: merge policies, simulated on real per-file path statistics.
//!
//! Path statistics (values per path and type) are collected from the real
//! generated rows, per L0 file and per (L0 file, primary tool) partition.
//! A merge's output holds the union of its inputs' paths; with a cap of N it
//! types the N paths with most values. Policies:
//!   l0        no merges (each commit file, capped at write)
//!   time      cap only: time-ordered packing to the target size (the
//!             engine's current optimize order)
//!   aware     path-aware grouping + cap: greedy grouping by path-set
//!             overlap (MinHash Jaccard) to the target size
//!   bound     bounding merges only: time order, never letting a merge's
//!             typeable-path union exceed N
//!   cluster   row clustering: a merge splits its rows by primary tool and
//!             packs tools into output files (a row-level path-aware merge)
//! Memory per merge is measured separately on real merges (`merge-real`).

use std::collections::HashMap;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::arg;
use crate::flatten::{FlattenVisitor, JsonNode, flatten};
use crate::synth::{Corpus, Producers};

const MINHASH: usize = 64;
/// Average string length above which a string path is not typed (as in paths.rs).
const MAX_TYPED_AVG_STR: u64 = 256;

#[derive(Clone, Copy, Default)]
struct PS {
    by_ty: [u32; 4],
    str_bytes: u64,
    container: bool,
    rows: u32,
}
impl PS {
    fn add(&mut self, o: &PS) {
        for i in 0..4 {
            self.by_ty[i] += o.by_ty[i];
        }
        self.str_bytes += o.str_bytes;
        self.container |= o.container;
        self.rows += o.rows;
    }
    fn total(&self) -> u64 {
        self.by_ty.iter().map(|&x| x as u64).sum()
    }
    /// (typeable, values of the chosen type)
    fn typed(&self) -> (bool, u64) {
        if self.container {
            return (false, 0);
        }
        let (i, &v) = self.by_ty.iter().enumerate().max_by_key(|x| x.1).expect("4");
        if v == 0 {
            return (false, 0);
        }
        if i == 3 && self.str_bytes / v as u64 > MAX_TYPED_AVG_STR {
            return (false, 0);
        }
        (true, v as u64)
    }
}

/// One partition: (file, tool) or a whole file. Paths interned as u32.
struct Part {
    file: usize,
    tool: usize,
    rows: u32,
    paths: Vec<(u32, PS)>,
}

struct V<'a> {
    row: u32,
    cur: &'a mut HashMap<String, (PS, u32)>,
}
impl FlattenVisitor for V<'_> {
    fn node(&mut self, path: &str, node: JsonNode<'_>) {
        let e = match self.cur.get_mut(path) {
            Some(e) => e,
            None => self.cur.entry(path.to_owned()).or_insert((PS::default(), u32::MAX)),
        };
        if e.1 == self.row {
            return;
        }
        e.1 = self.row;
        e.0.rows += 1;
        if path.contains("[]") {
            e.0.container = true;
            return;
        }
        match node {
            JsonNode::Object | JsonNode::Array => e.0.container = true,
            JsonNode::Null => {}
            JsonNode::Bool(_) => e.0.by_ty[2] += 1,
            JsonNode::String(s) => {
                e.0.by_ty[3] += 1;
                e.0.str_bytes += s.len() as u64;
            }
            JsonNode::Number(r) => {
                if r.iter().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                    e.0.by_ty[1] += 1
                } else {
                    e.0.by_ty[0] += 1
                }
            }
        }
    }
}

fn collect(corpus: &Corpus, prod: Option<&Producers>, files: usize, rows: usize) -> (Vec<Part>, Vec<String>) {
    let intern: Mutex<(HashMap<String, u32>, Vec<String>)> = Mutex::new((HashMap::new(), Vec::new()));
    let parts: Vec<Vec<Part>> = (0..files)
        .into_par_iter()
        .map(|f| {
            let rs = corpus.commit_rows_tagged(f, rows, prod);
            let mut by_tool: HashMap<usize, (HashMap<String, (PS, u32)>, u32)> = HashMap::new();
            for (i, (doc, tool)) in rs.iter().enumerate() {
                let e = by_tool.entry(*tool).or_default();
                e.1 += 1;
                let mut v = V { row: i as u32, cur: &mut e.0 };
                flatten(doc, &mut v);
            }
            let mut g = intern.lock().expect("lock");
            let mut out = Vec::new();
            for (tool, (m, n)) in by_tool {
                let mut paths: Vec<(u32, PS)> = m
                    .into_iter()
                    .map(|(p, (ps, _))| {
                        let id = match g.0.get(&p) {
                            Some(&id) => id,
                            None => {
                                let id = g.1.len() as u32;
                                g.0.insert(p.clone(), id);
                                g.1.push(p);
                                id
                            }
                        };
                        (id, ps)
                    })
                    .collect();
                paths.sort_by_key(|x| x.0);
                out.push(Part { file: f, tool, rows: n, paths });
            }
            out
        })
        .collect();
    let names = intern.into_inner().expect("intern").1;
    (parts.into_iter().flatten().collect(), names)
}

/// An output file: the union of some partitions.
struct OutFile {
    rows: u64,
    paths: HashMap<u32, PS>,
}

#[derive(Default)]
struct Metrics {
    files: usize,
    typeable_values: u64,
    typed_values: u64,
    /// Typed share over values of paths present in >= 10% of rows.
    common_typed: u64,
    common_total: u64,
    rare_typed: u64,
    rare_total: u64,
    rare_files_typed: usize,
    rare_files_holding: usize,
    union_paths: Vec<usize>,
    typed_cols: Vec<usize>,
    merges: usize,
    max_merge_rows: u64,
    max_merge_union: usize,
}

fn evaluate(outs: &[OutFile], cap: usize, common: &HashMap<u32, bool>, rare: u32) -> Metrics {
    let mut m = Metrics { files: outs.len(), ..Default::default() };
    for o in outs {
        let mut cands: Vec<(u64, u32)> = o
            .paths
            .iter()
            .filter_map(|(&p, ps)| {
                let (ok, v) = ps.typed();
                ok.then_some((v, p))
            })
            .collect();
        let tv: u64 = cands.iter().map(|c| c.0).sum();
        m.typeable_values += tv;
        m.union_paths.push(cands.len());
        cands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let keep = cands.len().min(cap);
        m.typed_cols.push(keep);
        let mut typed_set = std::collections::HashSet::with_capacity(keep);
        for c in &cands[..keep] {
            m.typed_values += c.0;
            typed_set.insert(c.1);
        }
        for c in &cands {
            if common.contains_key(&c.1) {
                m.common_total += c.0;
                if typed_set.contains(&c.1) {
                    m.common_typed += c.0;
                }
            }
            if c.1 == rare {
                m.rare_total += c.0;
                m.rare_files_holding += 1;
                if typed_set.contains(&c.1) {
                    m.rare_typed += c.0;
                    m.rare_files_typed += 1;
                }
            }
        }
    }
    m
}

fn union(parts: &[&Part]) -> OutFile {
    let mut o = OutFile { rows: 0, paths: HashMap::new() };
    for p in parts {
        o.rows += p.rows as u64;
        for (id, ps) in &p.paths {
            o.paths.entry(*id).or_default().add(ps);
        }
    }
    o
}

fn typeable_count(o: &OutFile) -> usize {
    o.paths.values().filter(|ps| ps.typed().0).count()
}

fn minhash(ids: impl Iterator<Item = u32>) -> [u64; MINHASH] {
    let mut h = [u64::MAX; MINHASH];
    for id in ids {
        for (k, slot) in h.iter_mut().enumerate() {
            let mut z = (id as u64) ^ ((k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            if z < *slot {
                *slot = z;
            }
        }
    }
    h
}

fn jaccard(a: &[u64; MINHASH], b: &[u64; MINHASH]) -> f64 {
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / MINHASH as f64
}

/// `merge-sim --scenario mixed|producer --files 2000 --rows 5000 --caps 1024,4096 --target 1000000`
pub fn sim(args: &[String]) {
    let scenario = arg(args, "--scenario", "mixed");
    let files: usize = arg(args, "--files", "2000").parse().expect("n");
    let rows: usize = arg(args, "--rows", "5000").parse().expect("n");
    let target: u64 = arg(args, "--target", "1000000").parse().expect("n");
    let caps: Vec<usize> = arg(args, "--caps", "256,1024,4096")
        .split(',')
        .map(|x| x.parse().expect("cap"))
        .collect();
    let corpus = Corpus::new(crate::SEED);
    let prod = (scenario == "producer").then(|| Producers::new(&corpus));
    let t = std::time::Instant::now();
    let (parts, names) = collect(&corpus, prod.as_ref(), files, rows);
    eprintln!("collected {} partitions, {} paths in {:?}", parts.len(), names.len(), t.elapsed());

    // Whole-file views.
    let mut by_file: Vec<Vec<&Part>> = vec![Vec::new(); files];
    for p in &parts {
        by_file[p.file].push(p);
    }
    let l0: Vec<OutFile> = by_file.par_iter().map(|ps| union(ps)).collect();
    let total_rows: u64 = l0.iter().map(|o| o.rows).sum();
    // Common paths (>= 10% of rows) and the rare path (closest to 0.3%).
    let mut table: HashMap<u32, u64> = HashMap::new();
    for o in &l0 {
        for (id, ps) in &o.paths {
            *table.entry(*id).or_default() += ps.rows as u64;
        }
    }
    let common: HashMap<u32, bool> = table
        .iter()
        .filter(|(_, r)| **r * 10 >= total_rows)
        .map(|(id, _)| (*id, true))
        .collect();
    let rare_name = ".tool.result.meta.k38_42";
    let rare = names.iter().position(|n| n == rare_name).map(|x| x as u32).unwrap_or(u32::MAX);
    eprintln!(
        "rows={total_rows} distinct_paths={} common_paths={} rare={rare_name} rare_rows={:.3}%",
        names.len(),
        common.len(),
        table.get(&rare).copied().unwrap_or(0) as f64 * 100.0 / total_rows as f64
    );
    let sigs: Vec<[u64; MINHASH]> = l0.par_iter().map(|o| minhash(o.paths.keys().copied())).collect();
    {
        // How similar are L0 files' path sets?
        let mut js = Vec::new();
        for i in (0..files).step_by((files / 50).max(1)) {
            for j in (0..files).step_by((files / 37).max(1)) {
                if i != j {
                    js.push(jaccard(&sigs[i], &sigs[j]));
                }
            }
        }
        js.sort_by(f64::total_cmp);
        eprintln!("L0 path-set Jaccard: p10={:.2} p50={:.2} p90={:.2}", js[js.len() / 10], js[js.len() / 2], js[js.len() * 9 / 10]);
    }

    println!("MERGE\tscenario\tpolicy\tcap\tfiles\ttyped_share\tcommon_typed_share\trare_typed_share\trare_files_typed/holding\tunion_paths_p50\tunion_paths_max\ttyped_cols_p50\tmax_merge_rows\tmax_merge_union\tmerges");
    for &cap in &caps {
        let report = |policy: &str, outs: &[OutFile], merges: usize, max_rows: u64, max_union: usize| {
            let mut m = evaluate(outs, cap, &common, rare);
            m.merges = merges;
            m.max_merge_rows = max_rows;
            m.max_merge_union = max_union;
            m.union_paths.sort();
            m.typed_cols.sort();
            println!(
                "MERGE\t{scenario}\t{policy}\t{cap}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}/{}\t{}\t{}\t{}\t{}\t{}\t{}",
                m.files,
                m.typed_values as f64 / m.typeable_values.max(1) as f64,
                m.common_typed as f64 / m.common_total.max(1) as f64,
                m.rare_typed as f64 / m.rare_total.max(1) as f64,
                m.rare_files_typed,
                m.rare_files_holding,
                m.union_paths[m.union_paths.len() / 2],
                m.union_paths[m.union_paths.len() - 1],
                m.typed_cols[m.typed_cols.len() / 2],
                m.max_merge_rows,
                m.max_merge_union,
                m.merges,
            );
        };
        report("l0", &l0, 0, 0, 0);

        // (a) time order, pack to target rows.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut cur = Vec::new();
        let mut r = 0;
        for (f, o) in l0.iter().enumerate() {
            cur.push(f);
            r += o.rows;
            if r >= target {
                groups.push(std::mem::take(&mut cur));
                r = 0;
            }
        }
        if !cur.is_empty() {
            groups.push(cur);
        }
        let outs: Vec<OutFile> = groups
            .par_iter()
            .map(|g| union(&g.iter().flat_map(|&f| by_file[f].iter().copied()).collect::<Vec<_>>()))
            .collect();
        let mu = outs.iter().map(typeable_count).max().unwrap_or(0);
        let mr = outs.iter().map(|o| o.rows).max().unwrap_or(0);
        report("time", &outs, groups.len(), mr, mu);

        // (b) path-aware: seed with the oldest unassigned file, add the most
        // similar unassigned files until the target is reached.
        let mut left: Vec<usize> = (0..files).collect();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        while let Some(seed) = left.first().copied() {
            left.remove(0);
            let mut g = vec![seed];
            let mut r = l0[seed].rows;
            let mut scored: Vec<(f64, usize)> = left.iter().map(|&f| (jaccard(&sigs[seed], &sigs[f]), f)).collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (_, f) in scored {
                if r >= target {
                    break;
                }
                g.push(f);
                r += l0[f].rows;
            }
            left.retain(|f| !g.contains(f));
            groups.push(g);
        }
        let outs: Vec<OutFile> = groups
            .par_iter()
            .map(|g| union(&g.iter().flat_map(|&f| by_file[f].iter().copied()).collect::<Vec<_>>()))
            .collect();
        let mu = outs.iter().map(typeable_count).max().unwrap_or(0);
        let mr = outs.iter().map(|o| o.rows).max().unwrap_or(0);
        report("aware", &outs, groups.len(), mr, mu);

        // (c) bound only: time order, but stop a group before its typeable
        // union passes N. A file already past N at L0 never merges.
        let mut outs: Vec<OutFile> = Vec::new();
        let mut cur: Option<OutFile> = None;
        let mut merges = 0;
        for f in 0..files {
            let next = union(&by_file[f]);
            cur = match cur.take() {
                None => Some(next),
                Some(c) => {
                    let joined = union_two(&c, &next);
                    if c.rows < target && typeable_count(&joined) <= cap {
                        Some(joined)
                    } else {
                        if c.rows > l0[0].rows {
                            merges += 1;
                        }
                        outs.push(c);
                        Some(next)
                    }
                }
            };
        }
        outs.extend(cur);
        let mu = outs.iter().map(typeable_count).max().unwrap_or(0);
        let mr = outs.iter().map(|o| o.rows).max().unwrap_or(0);
        report("bound", &outs, merges, mr, mu);

        // (d) row clustering by primary tool: tools sorted by rows; each
        // big tool gets its own files; small tools are packed together in
        // popularity order until the target is reached.
        let mut tool_parts: HashMap<usize, Vec<&Part>> = HashMap::new();
        for p in &parts {
            tool_parts.entry(p.tool).or_default().push(p);
        }
        let mut tools: Vec<(u64, usize)> = tool_parts
            .iter()
            .map(|(t, ps)| (ps.iter().map(|p| p.rows as u64).sum(), *t))
            .collect();
        tools.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut groups: Vec<Vec<&Part>> = Vec::new();
        let mut cur: Vec<&Part> = Vec::new();
        let mut r = 0u64;
        for (_, t) in tools {
            let mut ps = tool_parts[&t].clone();
            ps.sort_by_key(|p| p.file);
            for p in ps {
                cur.push(p);
                r += p.rows as u64;
                if r >= target {
                    groups.push(std::mem::take(&mut cur));
                    r = 0;
                }
            }
        }
        if !cur.is_empty() {
            groups.push(cur);
        }
        let outs: Vec<OutFile> = groups.par_iter().map(|g| union(g)).collect();
        let mu = outs.iter().map(typeable_count).max().unwrap_or(0);
        let mr = outs.iter().map(|o| o.rows).max().unwrap_or(0);
        report("cluster", &outs, groups.len(), mr, mu);
    }
}

fn union_two(a: &OutFile, b: &OutFile) -> OutFile {
    let mut o = OutFile { rows: a.rows + b.rows, paths: a.paths.clone() };
    for (id, ps) in &b.paths {
        o.paths.entry(*id).or_default().add(ps);
    }
    o
}

/// `merge-real --scenario mixed --first F --count K --cap N [--tools t1,t2]`
/// One real merge: regenerate the K input commits' rows, re-shred them as
/// one file with cap N, write it; report time and peak heap (single thread).
pub fn real(args: &[String]) {
    let scenario = arg(args, "--scenario", "mixed");
    let first: usize = arg(args, "--first", "0").parse().expect("n");
    let count: usize = arg(args, "--count", "200").parse().expect("n");
    let rows: usize = arg(args, "--rows", "5000").parse().expect("n");
    let cap: usize = arg(args, "--cap", "1024").parse().expect("n");
    let corpus = Corpus::new(crate::SEED);
    let prod = (scenario == "producer").then(|| Producers::new(&corpus));
    let mut docs: Vec<String> = Vec::new();
    for c in first..first + count {
        docs.extend(corpus.commit_rows_tagged(c, rows, prod.as_ref()).into_iter().map(|x| x.0));
    }
    let text_bytes: usize = docs.iter().map(|d| d.capacity()).sum();
    let base = crate::alloc::reset_peak();
    let t = std::time::Instant::now();
    let s = crate::paths::shred(0, &docs, cap, None);
    let shred_ms = t.elapsed().as_secs_f64() * 1e3;
    let shred_peak = crate::alloc::peak().saturating_sub(base);
    let t = std::time::Instant::now();
    let w = crate::write::write(&s, &docs, true);
    let write_ms = t.elapsed().as_secs_f64() * 1e3;
    let peak = crate::alloc::peak().saturating_sub(base);
    println!(
        "MERGEREAL\t{scenario}\tinputs={count}\trows={}\tcap={cap}\ttyped_cols={}\ttypeable_paths={}\ttyped_share={:.3}\tinput_text_MB={:.0}\tacc_MB={:.0}\tshred_peak_MB={:.0}\tpeak_heap_MB={:.0}\tshred_ms={shred_ms:.0}\twrite_ms={write_ms:.0}\tfile_MB={:.0}\tfooter_KB={:.0}",
        docs.len(),
        s.cols.len(),
        s.typeable_paths,
        s.typed_values as f64 / s.leaf_values.max(1) as f64,
        text_bytes as f64 / 1e6,
        s.acc_bytes as f64 / 1e6,
        shred_peak as f64 / 1e6,
        peak as f64 / 1e6,
        w.bytes.len() as f64 / 1e6,
        w.footer_len as f64 / 1e3,
    );
}
