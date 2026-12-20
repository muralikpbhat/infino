//! Deterministic synthetic agent-trace JSON.
//!
//! - 200 tools with a Zipf-like frequency (rank r has weight 1/r).
//! - Each tool owns 5-50 leaf paths of mixed types under `tool.args` /
//!   `tool.result`; ~20% of a tool's keys are generic names shared across
//!   tools (`count`, `query`, ...) whose type can differ by tool, so the same
//!   path is an int in one tool and a string in another (type conflicts).
//! - ~5% of tool paths sit 6-9 levels deep; ~5% are long strings
//!   (200-2000 chars); ~4% of numeric paths sometimes hold a string.
//! - Shared top-level paths on every row (ts, trace_id, agent, latency_ms,
//!   status, cost_usd, ...) and on some rows (tokens.*, user.tier, error.*).
//! - 0-3 secondary tool calls per row under `sub.<tool>`.
//! - An ID-keyed map on 10% of rows (`scores.by_segment.seg_<id>`, Zipf over
//!   20,000 ids): the open-ended-keys case that explodes distinct paths.
//!
//! Rows are generated per commit from (seed, commit index), so any commit can
//! be regenerated independently and in parallel.

use std::fmt::Write as _;

pub const N_TOOLS: usize = 200;
const N_AGENTS: usize = 50;
const N_SEGMENTS: usize = 20_000;
const MAP_ROW_SHARE: f64 = 0.10;
const GENERIC_KEYS: &[&str] = &[
    "count", "query", "status", "id", "name", "score", "total", "limit", "offset", "url",
    "duration", "size", "type", "value", "error", "items", "page", "lang", "model", "region",
    "user", "ok", "rows", "bytes", "path", "kind", "level", "code", "label", "rank",
];
const WORDS: &[&str] = &[
    "the", "agent", "called", "search", "returned", "results", "for", "query", "about", "renewal",
    "account", "invoice", "error", "timeout", "retry", "summary", "document", "table", "user",
    "request", "payment", "shipping", "order", "status", "pending", "approved", "declined",
    "latency", "token", "context", "window", "model", "response", "stream", "chunk", "vector",
];

/// SplitMix64: tiny, fast, deterministic.
#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn range(&mut self, lo: usize, hi_incl: usize) -> usize {
        lo + self.below(hi_incl - lo + 1)
    }
    pub fn chance(&mut self, p: f64) -> bool {
        self.f64() < p
    }
}

/// Zipf sampler (weights 1/r^s) via a CDF table.
pub struct Zipf {
    cdf: Vec<f64>,
}
impl Zipf {
    pub fn new(n: usize, s: f64) -> Self {
        let mut cdf = Vec::with_capacity(n);
        let mut acc = 0.0;
        for r in 1..=n {
            acc += 1.0 / (r as f64).powf(s);
            cdf.push(acc);
        }
        for c in &mut cdf {
            *c /= acc;
        }
        Zipf { cdf }
    }
    pub fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.f64();
        self.cdf.partition_point(|&c| c < u).min(self.cdf.len() - 1)
    }
    pub fn share(&self, i: usize) -> f64 {
        self.cdf[i] - if i == 0 { 0.0 } else { self.cdf[i - 1] }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Int,
    Float,
    Bool,
    Str,
    LongStr,
    IntArray,
}

#[derive(Clone, Debug)]
pub struct ToolPath {
    /// Keys below `tool` (e.g. ["result", "k17_3"]).
    pub keys: Vec<String>,
    pub kind: Kind,
    /// Sometimes a string instead of a number.
    pub conflicting: bool,
    /// Value scale for numbers.
    pub scale: f64,
}

pub struct Tool {
    pub name: String,
    pub paths: Vec<ToolPath>,
}

pub struct Corpus {
    pub seed: u64,
    pub tools: Vec<Tool>,
    pub tool_zipf: Zipf,
    pub seg_zipf: Zipf,
}

impl Corpus {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut tools = Vec::with_capacity(N_TOOLS);
        for t in 0..N_TOOLS {
            let n = rng.range(5, 50);
            let mut paths = Vec::with_capacity(n);
            for j in 0..n {
                let section = if rng.chance(0.4) { "args" } else { "result" };
                let leaf = if rng.chance(0.2) {
                    GENERIC_KEYS[rng.below(GENERIC_KEYS.len())].to_string()
                } else {
                    format!("k{t}_{j}")
                };
                let mut keys = vec![section.to_string()];
                if rng.chance(0.05) {
                    for d in 0..rng.range(4, 7) {
                        keys.push(format!("n{d}"));
                    }
                } else if rng.chance(0.3) {
                    keys.push(["meta", "data", "stats", "page"][rng.below(4)].to_string());
                }
                keys.push(leaf);
                let u = rng.f64();
                let kind = if u < 0.35 {
                    Kind::Int
                } else if u < 0.55 {
                    Kind::Float
                } else if u < 0.65 {
                    Kind::Bool
                } else if u < 0.92 {
                    Kind::Str
                } else if u < 0.95 {
                    Kind::LongStr
                } else {
                    Kind::IntArray
                };
                let conflicting = matches!(kind, Kind::Int | Kind::Float) && rng.chance(0.04);
                let scale = [10.0, 1_000.0, 100_000.0][rng.below(3)];
                paths.push(ToolPath { keys, kind, conflicting, scale });
            }
            // dedupe keys within a tool (a generic key may repeat)
            let mut seen = std::collections::HashSet::new();
            paths.retain(|p| seen.insert(p.keys.clone()));
            tools.push(Tool { name: format!("tool_{t:03}"), paths });
        }
        Corpus {
            seed,
            tools,
            tool_zipf: Zipf::new(N_TOOLS, 1.0),
            seg_zipf: Zipf::new(N_SEGMENTS, 1.1),
        }
    }

    /// Rows of commit `c` (rows `c*rows .. (c+1)*rows`), as JSON text.
    pub fn commit_rows(&self, c: usize, rows: usize) -> Vec<String> {
        self.commit_rows_tagged(c, rows, None).into_iter().map(|r| r.0).collect()
    }

    /// Rows of commit `c` with each row's primary tool. `producers`: commits
    /// come from one producer each (the "per-producer" ingest scenario).
    pub fn commit_rows_tagged(
        &self,
        c: usize,
        rows: usize,
        producers: Option<&Producers>,
    ) -> Vec<(String, usize)> {
        let mut rng = Rng::new(self.seed.wrapping_mul(1_000_003).wrapping_add(c as u64 + 1));
        let base = (c * rows) as i64;
        let prod = producers.map(|p| p.of_commit(c));
        (0..rows)
            .map(|i| {
                let pick = |rng: &mut Rng| match prod {
                    Some((set, z)) => set[z.sample(rng)],
                    None => self.tool_zipf.sample(rng),
                };
                self.row(&mut rng, base + i as i64, &pick)
            })
            .collect()
    }

    fn row(&self, rng: &mut Rng, id: i64, pick: &dyn Fn(&mut Rng) -> usize) -> (String, usize) {
        let mut s = String::with_capacity(1024);
        let t = pick(rng);
        let tool = &self.tools[t];
        let _ = write!(
            s,
            "{{\"ts\":{},\"trace_id\":\"{:016x}\",\"span_id\":\"{:08x}\",\"agent\":\"agent_{:02}\",\"latency_ms\":{},\"status\":\"{}\",\"cost_usd\":{:.6}",
            1_750_000_000_000i64 + id * 7,
            rng.next_u64(),
            rng.next_u64() as u32,
            rng.below(N_AGENTS),
            (rng.f64().powi(3) * 20_000.0) as i64 + 1,
            ["ok", "ok", "ok", "error", "timeout", "retry"][rng.below(6)],
            rng.f64() * 0.05
        );
        if rng.chance(0.6) {
            let _ = write!(
                s,
                ",\"tokens\":{{\"input\":{},\"output\":{}}}",
                rng.below(100_000),
                rng.below(8_000)
            );
        }
        if rng.chance(0.3) {
            let _ = write!(s, ",\"user\":{{\"tier\":\"{}\"}}", ["free", "pro", "team", "enterprise"][rng.below(4)]);
        }
        if rng.chance(0.03) {
            s.push_str(",\"error\":{\"message\":");
            long_string(rng, &mut s, 200, 1200);
            s.push('}');
        }
        s.push_str(",\"tool\":");
        self.tool_object(rng, tool, &mut s, true);
        let extra = [0, 0, 0, 1, 1, 2, 3][rng.below(7)];
        if extra > 0 {
            s.push_str(",\"sub\":{");
            let mut used = vec![t];
            let mut first = true;
            for _ in 0..extra {
                let u = pick(rng);
                if used.contains(&u) {
                    continue;
                }
                used.push(u);
                if !first {
                    s.push(',');
                }
                first = false;
                let _ = write!(s, "\"{}\":", self.tools[u].name);
                self.tool_object(rng, &self.tools[u], &mut s, false);
            }
            s.push('}');
        }
        if rng.chance(MAP_ROW_SHARE) {
            s.push_str(",\"scores\":{\"by_segment\":{");
            let k = rng.range(1, 5);
            let mut used = Vec::with_capacity(k);
            for _ in 0..k {
                let seg = self.seg_zipf.sample(rng);
                if used.contains(&seg) {
                    continue;
                }
                if !used.is_empty() {
                    s.push(',');
                }
                used.push(seg);
                let _ = write!(s, "\"seg_{seg}\":{:.4}", rng.f64());
            }
            s.push_str("}}");
        }
        s.push('}');
        (s, t)
    }

    /// `{"name":..,"args":{..},"result":{..}}` holding ~70% of the tool's paths.
    fn tool_object(&self, rng: &mut Rng, tool: &Tool, s: &mut String, with_name: bool) {
        // Build a small tree of the chosen paths, then serialize.
        let mut root = Tree::default();
        for p in &tool.paths {
            if rng.chance(0.7) {
                root.insert(&p.keys, value(rng, p));
            }
        }
        s.push('{');
        if with_name {
            let _ = write!(s, "\"name\":\"{}\"", tool.name);
            if !root.children.is_empty() {
                s.push(',');
            }
        }
        root.write_members(s);
        s.push('}');
    }
}

fn value(rng: &mut Rng, p: &ToolPath) -> String {
    if p.conflicting && rng.chance(0.05) {
        return "\"n/a\"".to_string();
    }
    match p.kind {
        Kind::Int => format!("{}", (rng.f64() * p.scale) as i64),
        Kind::Float => format!("{:.3}", rng.f64() * p.scale),
        Kind::Bool => (if rng.chance(0.5) { "true" } else { "false" }).to_string(),
        Kind::Str => format!("\"{}_{}\"", WORDS[rng.below(WORDS.len())], rng.below(500)),
        Kind::LongStr => {
            let mut s = String::new();
            long_string(rng, &mut s, 100, 1200);
            s
        }
        Kind::IntArray => {
            let n = rng.range(1, 5);
            let v: Vec<String> = (0..n).map(|_| rng.below(1000).to_string()).collect();
            format!("[{}]", v.join(","))
        }
    }
}

fn long_string(rng: &mut Rng, s: &mut String, lo: usize, hi: usize) {
    let target = rng.range(lo, hi);
    s.push('"');
    let start = s.len();
    while s.len() - start < target {
        s.push_str(WORDS[rng.below(WORDS.len())]);
        s.push(' ');
    }
    s.push('"');
}

#[derive(Default)]
struct Tree {
    children: Vec<(String, Node)>,
}
enum Node {
    Leaf(String),
    Obj(Tree),
}
impl Tree {
    fn insert(&mut self, keys: &[String], v: String) {
        let k = &keys[0];
        if keys.len() == 1 {
            if !self.children.iter().any(|(kk, _)| kk == k) {
                self.children.push((k.clone(), Node::Leaf(v)));
            }
            return;
        }
        let pos = self.children.iter().position(|(kk, _)| kk == k);
        let idx = match pos {
            Some(i) => i,
            None => {
                self.children.push((k.clone(), Node::Obj(Tree::default())));
                self.children.len() - 1
            }
        };
        if let Node::Obj(t) = &mut self.children[idx].1 {
            t.insert(&keys[1..], v);
        }
    }
    fn write_members(&self, s: &mut String) {
        for (i, (k, n)) in self.children.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "\"{k}\":");
            match n {
                Node::Leaf(v) => s.push_str(v),
                Node::Obj(t) => {
                    s.push('{');
                    t.write_members(s);
                    s.push('}');
                }
            }
        }
    }
}

/// The per-producer ingest scenario: 50 producers (agents or services), each
/// calling its own 3-10 tools (popular tools are shared by many producers;
/// every tool belongs to at least one). Each commit comes from one producer,
/// chosen Zipf-like, so files differ in their path sets.
pub struct Producers {
    sets: Vec<(Vec<usize>, Zipf)>,
    pick: Zipf,
    seed: u64,
}

pub const N_PRODUCERS: usize = 50;

impl Producers {
    pub fn new(c: &Corpus) -> Self {
        let mut rng = Rng::new(c.seed ^ 0xABCD);
        let mut sets: Vec<Vec<usize>> = (0..N_PRODUCERS).map(|_| Vec::new()).collect();
        for t in 0..N_TOOLS {
            sets[t % N_PRODUCERS].push(t);
        }
        for s in &mut sets {
            let extra = rng.range(1, 6);
            for _ in 0..extra {
                let t = c.tool_zipf.sample(&mut rng);
                if !s.contains(&t) {
                    s.push(t);
                }
            }
            s.sort();
        }
        let sets = sets
            .into_iter()
            .map(|s| {
                let z = Zipf::new(s.len(), 1.0);
                (s, z)
            })
            .collect();
        Producers { sets, pick: Zipf::new(N_PRODUCERS, 0.8), seed: c.seed }
    }
    pub fn of_commit(&self, c: usize) -> (&[usize], &Zipf) {
        let mut rng = Rng::new(self.seed ^ (c as u64).wrapping_mul(0x51_7CC1));
        let p = self.pick.sample(&mut rng);
        (&self.sets[p].0, &self.sets[p].1)
    }
}
