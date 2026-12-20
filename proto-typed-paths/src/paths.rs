//! Per-file path statistics ("path dictionary") and the typed-column writer.
//!
//! A file holds `_id` (Int64), `payload` (Utf8, the JSON text, always whole),
//! and up to `cap` typed columns named by encoded path. Every path the file's
//! rows hold, typed or not, gets one entry in the path dictionary: type,
//! rows holding it, nulls, values of other types (conflicts), min/max, and
//! the typed column it lives in, if any. The dictionary is stored in the
//! Parquet footer's key-value metadata (base64), so it arrives with the
//! footer read, and it never goes into table-level manifest summaries.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int64Array, Int64Builder, StringArray, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use base64::Engine as _;

use crate::flatten::{FlattenVisitor, JsonNode, flatten};

/// Footer key the path dictionary is stored under.
pub const DICT_KEY: &str = "infino.json_paths";
/// Strings longer than this on average are not typed (they stay JSON-only):
/// typing them doubles their bytes and serves no range or aggregate.
const MAX_TYPED_AVG_STR: usize = 256;
/// Bytes of a string kept for min/max.
const STR_STAT_BYTES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Ty {
    Int = 0,
    Float = 1,
    Bool = 2,
    Str = 3,
    /// Object, array, or a value under an array step: never typed.
    Container = 4,
    /// Only nulls.
    Null = 5,
}
impl Ty {
    fn from_u8(v: u8) -> Ty {
        match v {
            0 => Ty::Int,
            1 => Ty::Float,
            2 => Ty::Bool,
            3 => Ty::Str,
            4 => Ty::Container,
            _ => Ty::Null,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Bound {
    None,
    I(i64),
    F(f64),
    S(String),
}

#[derive(Clone, Debug)]
pub struct PathEntry {
    pub path: String,
    pub ty: Ty,
    /// Rows holding the path (any type).
    pub rows: u32,
    /// Values of the chosen type.
    pub values: u32,
    pub nulls: u32,
    /// Values of another type: stay JSON-only, never in the typed column.
    pub conflicts: u32,
    pub min: Bound,
    pub max: Bound,
    /// Index of the typed column in the Parquet schema, if typed.
    pub col: Option<u32>,
}

/// The per-file path dictionary, sorted by path.
#[derive(Clone, Debug, Default)]
pub struct PathDict {
    pub entries: Vec<PathEntry>,
}

impl PathDict {
    pub fn get(&self, path: &str) -> Option<&PathEntry> {
        self.entries
            .binary_search_by(|e| e.path.as_str().cmp(path))
            .ok()
            .map(|i| &self.entries[i])
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.entries.len() * 48);
        put_var(&mut b, self.entries.len() as u64);
        for e in &self.entries {
            put_var(&mut b, e.path.len() as u64);
            b.extend_from_slice(e.path.as_bytes());
            b.push(e.ty as u8);
            put_var(&mut b, e.rows as u64);
            put_var(&mut b, e.values as u64);
            put_var(&mut b, e.nulls as u64);
            put_var(&mut b, e.conflicts as u64);
            put_var(&mut b, e.col.map(|c| c as u64 + 1).unwrap_or(0));
            put_bound(&mut b, &e.min);
            put_bound(&mut b, &e.max);
        }
        b
    }

    pub fn decode(mut b: &[u8]) -> PathDict {
        let n = get_var(&mut b) as usize;
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let l = get_var(&mut b) as usize;
            let path = String::from_utf8(b[..l].to_vec()).expect("utf8 path");
            b = &b[l..];
            let ty = Ty::from_u8(b[0]);
            b = &b[1..];
            let rows = get_var(&mut b) as u32;
            let values = get_var(&mut b) as u32;
            let nulls = get_var(&mut b) as u32;
            let conflicts = get_var(&mut b) as u32;
            let c = get_var(&mut b);
            let col = if c == 0 { None } else { Some((c - 1) as u32) };
            let min = get_bound(&mut b);
            let max = get_bound(&mut b);
            entries.push(PathEntry { path, ty, rows, values, nulls, conflicts, min, max, col });
        }
        PathDict { entries }
    }

    /// zstd + base64, as stored in the footer's key-value metadata.
    pub fn encode_b64(&self) -> String {
        let z = zstd::bulk::compress(&self.encode(), 3).expect("zstd");
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(z)
    }
    pub fn decode_b64(s: &str) -> PathDict {
        let z = base64::engine::general_purpose::STANDARD_NO_PAD
            .decode(s)
            .expect("base64 dict");
        let raw = zstd::stream::decode_all(&z[..]).expect("zstd");
        PathDict::decode(&raw)
    }
    /// Keep only typed paths (the variant where presence of the others is
    /// left to the path index).
    pub fn typed_only(&self) -> PathDict {
        PathDict { entries: self.entries.iter().filter(|e| e.col.is_some()).cloned().collect() }
    }
}

fn put_var(b: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        b.push((v as u8) | 0x80);
        v >>= 7;
    }
    b.push(v as u8);
}
fn get_var(b: &mut &[u8]) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let x = b[0];
        *b = &b[1..];
        v |= ((x & 0x7f) as u64) << shift;
        if x < 0x80 {
            return v;
        }
        shift += 7;
    }
}
fn put_bound(b: &mut Vec<u8>, x: &Bound) {
    match x {
        Bound::None => b.push(0),
        Bound::I(i) => {
            b.push(1);
            b.extend_from_slice(&i.to_le_bytes());
        }
        Bound::F(f) => {
            b.push(2);
            b.extend_from_slice(&f.to_le_bytes());
        }
        Bound::S(s) => {
            b.push(3);
            put_var(b, s.len() as u64);
            b.extend_from_slice(s.as_bytes());
        }
    }
}
fn get_bound(b: &mut &[u8]) -> Bound {
    let t = b[0];
    *b = &b[1..];
    match t {
        1 => {
            let v = i64::from_le_bytes(b[..8].try_into().expect("8"));
            *b = &b[8..];
            Bound::I(v)
        }
        2 => {
            let v = f64::from_le_bytes(b[..8].try_into().expect("8"));
            *b = &b[8..];
            Bound::F(v)
        }
        3 => {
            let l = get_var(b) as usize;
            let s = String::from_utf8_lossy(&b[..l]).into_owned();
            *b = &b[l..];
            Bound::S(s)
        }
        _ => Bound::None,
    }
}

/// Values of one type at one path, kept sparse: (row, value) pairs, so a
/// file with many rare paths costs memory per value, not per row × path.
pub enum Vals {
    I(Vec<i64>),
    F(Vec<f64>),
    B(Vec<bool>),
    S(Vec<String>),
}

pub struct SparseCol {
    pub rows: Vec<u32>,
    pub vals: Vals,
}

impl SparseCol {
    fn len(&self) -> u32 {
        self.rows.len() as u32
    }
    fn mem(&self) -> usize {
        self.rows.capacity() * 4
            + match &self.vals {
                Vals::I(v) => v.capacity() * 8,
                Vals::F(v) => v.capacity() * 8,
                Vals::B(v) => v.capacity(),
                Vals::S(v) => v.iter().map(|s| s.capacity() + 24).sum(),
            }
    }

    /// Dense Arrow array for rows `lo..hi`, starting the scan at `*cur`.
    pub fn slice(&self, lo: u32, hi: u32, cur: &mut usize) -> ArrayRef {
        let n = (hi - lo) as usize;
        let start = *cur;
        let mut end = start;
        while end < self.rows.len() && self.rows[end] < hi {
            end += 1;
        }
        *cur = end;
        let rows = &self.rows[start..end];
        macro_rules! dense {
            ($b:expr, $v:expr) => {{
                let mut b = $b;
                let mut at = lo;
                for (k, &r) in rows.iter().enumerate() {
                    if r > at {
                        b.append_nulls((r - at) as usize);
                    }
                    b.append_value($v[start + k].clone());
                    at = r + 1;
                }
                if hi > at {
                    b.append_nulls((hi - at) as usize);
                }
                Arc::new(b.finish()) as ArrayRef
            }};
        }
        match &self.vals {
            Vals::I(v) => dense!(Int64Builder::with_capacity(n), v),
            Vals::F(v) => dense!(Float64Builder::with_capacity(n), v),
            Vals::B(v) => dense!(BooleanBuilder::with_capacity(n), v),
            Vals::S(v) => dense!(StringBuilder::new(), v),
        }
    }
}

#[derive(Default)]
struct Acc {
    rows: u32,
    nulls: u32,
    last_row: i64,
    container: bool,
    ints: Option<SparseCol>,
    floats: Option<SparseCol>,
    bools: Option<SparseCol>,
    strs: Option<SparseCol>,
    str_bytes: u64,
    imin: i64,
    imax: i64,
    fmin: f64,
    fmax: f64,
    smin: Option<String>,
    smax: Option<String>,
}

fn push(c: &mut Option<SparseCol>, row: u32, mk: fn() -> Vals) -> &mut SparseCol {
    let c = c.get_or_insert_with(|| SparseCol { rows: Vec::new(), vals: mk() });
    c.rows.push(row);
    c
}

struct Collector {
    row: usize,
    accs: HashMap<String, Acc>,
}

impl FlattenVisitor for Collector {
    fn node(&mut self, path: &str, node: JsonNode<'_>) {
        let acc = match self.accs.get_mut(path) {
            Some(a) => a,
            None => self.accs.entry(path.to_owned()).or_insert_with(|| Acc {
                last_row: -1,
                imin: i64::MAX,
                imax: i64::MIN,
                fmin: f64::INFINITY,
                fmax: f64::NEG_INFINITY,
                ..Default::default()
            }),
        };
        let row = self.row as u32;
        if acc.last_row == row as i64 {
            // Duplicate key or a repeated array element: count the row once
            // and type nothing more for it.
            if path.contains("[]") {
                acc.container = true;
            }
            return;
        }
        acc.last_row = row as i64;
        acc.rows += 1;
        if path.contains("[]") {
            acc.container = true;
            return;
        }
        match node {
            JsonNode::Object | JsonNode::Array => acc.container = true,
            JsonNode::Null => acc.nulls += 1,
            JsonNode::Bool(v) => {
                if let Vals::B(x) = &mut push(&mut acc.bools, row, || Vals::B(Vec::new())).vals {
                    x.push(v);
                }
            }
            JsonNode::String(s) => {
                if let Vals::S(x) = &mut push(&mut acc.strs, row, || Vals::S(Vec::new())).vals {
                    x.push(s.to_owned());
                }
                acc.str_bytes += s.len() as u64;
                let head = &s[..floor_char(s, STR_STAT_BYTES)];
                if acc.smin.as_deref().is_none_or(|m| head < m) {
                    acc.smin = Some(head.to_owned());
                }
                if acc.smax.as_deref().is_none_or(|m| head > m) {
                    acc.smax = Some(head.to_owned());
                }
            }
            JsonNode::Number(raw) => {
                let t = std::str::from_utf8(raw).unwrap_or("");
                if let Ok(i) = t.parse::<i64>() {
                    if let Vals::I(x) = &mut push(&mut acc.ints, row, || Vals::I(Vec::new())).vals {
                        x.push(i);
                    }
                    acc.imin = acc.imin.min(i);
                    acc.imax = acc.imax.max(i);
                } else if let Ok(f) = t.parse::<f64>() {
                    if let Vals::F(x) = &mut push(&mut acc.floats, row, || Vals::F(Vec::new())).vals {
                        x.push(f);
                    }
                    acc.fmin = acc.fmin.min(f);
                    acc.fmax = acc.fmax.max(f);
                }
            }
        }
    }
}

fn floor_char(s: &str, n: usize) -> usize {
    if s.len() <= n {
        return s.len();
    }
    let mut e = n;
    while !s.is_char_boundary(e) {
        e -= 1;
    }
    e
}

/// A file's rows, shredded: the typed columns (sparse), and the dictionary.
pub struct Shredded {
    pub schema: Arc<Schema>,
    pub first_id: i64,
    pub n_rows: usize,
    /// Typed columns in schema order (after `_id`, `payload`).
    pub cols: Vec<SparseCol>,
    pub dict: PathDict,
    /// Leaf values (non-container, non-null) in the file.
    pub leaf_values: u64,
    /// Leaf values stored in a typed column.
    pub typed_values: u64,
    /// Distinct typeable paths in the file (before the cap).
    pub typeable_paths: usize,
    /// Heap held by the accumulators at their largest (bytes, estimated).
    pub acc_bytes: usize,
}

/// Shred `rows` (JSON text, ids `first_id..`) into at most `cap` typed
/// columns, chosen by value count. `wide`: instead of choosing per file,
/// use exactly these (path, type) columns, as a wide table would.
pub fn shred(
    first_id: i64,
    rows: &[String],
    cap: usize,
    wide: Option<&[(String, Ty)]>,
) -> Shredded {
    let mut c = Collector { row: 0, accs: HashMap::new() };
    for (i, r) in rows.iter().enumerate() {
        c.row = i;
        flatten(r, &mut c);
    }
    let acc_bytes: usize = c
        .accs
        .iter()
        .map(|(k, a)| {
            k.capacity()
                + 160
                + [&a.ints, &a.floats, &a.bools, &a.strs]
                    .iter()
                    .map(|x| x.as_ref().map_or(0, |s| s.mem()))
                    .sum::<usize>()
        })
        .sum();
    struct Cand {
        path: String,
        ty: Ty,
        values: u32,
    }
    let mut cands = Vec::new();
    let mut leaf_values = 0u64;
    let mut entries: Vec<PathEntry> = Vec::with_capacity(c.accs.len());
    for (path, a) in &c.accs {
        let counts = [
            (Ty::Int, a.ints.as_ref().map_or(0, SparseCol::len)),
            (Ty::Float, a.floats.as_ref().map_or(0, SparseCol::len)),
            (Ty::Bool, a.bools.as_ref().map_or(0, SparseCol::len)),
            (Ty::Str, a.strs.as_ref().map_or(0, SparseCol::len)),
        ];
        let total: u32 = counts.iter().map(|c| c.1).sum();
        leaf_values += total as u64;
        let (ty, values) = if a.container {
            (Ty::Container, 0)
        } else if total == 0 {
            (Ty::Null, 0)
        } else {
            *counts.iter().max_by_key(|c| c.1).expect("4")
        };
        let typeable = match ty {
            Ty::Int | Ty::Float | Ty::Bool => true,
            Ty::Str => a.str_bytes / values.max(1) as u64 <= MAX_TYPED_AVG_STR as u64,
            _ => false,
        };
        if typeable {
            cands.push(Cand { path: path.clone(), ty, values });
        }
        let (min, max) = match ty {
            Ty::Int => (Bound::I(a.imin), Bound::I(a.imax)),
            Ty::Float => (Bound::F(a.fmin), Bound::F(a.fmax)),
            Ty::Str => (
                a.smin.clone().map_or(Bound::None, Bound::S),
                a.smax.clone().map_or(Bound::None, Bound::S),
            ),
            _ => (Bound::None, Bound::None),
        };
        entries.push(PathEntry {
            path: path.clone(),
            ty,
            rows: a.rows,
            values,
            nulls: a.nulls,
            conflicts: total - values,
            min,
            max,
            col: None,
        });
    }
    let typeable_paths = cands.len();
    let chosen: Vec<(String, Ty)> = match wide {
        Some(cols) => cols.to_vec(),
        None => {
            cands.sort_by(|a, b| b.values.cmp(&a.values).then_with(|| a.path.cmp(&b.path)));
            cands.truncate(cap);
            cands.sort_by(|a, b| a.path.cmp(&b.path));
            cands.into_iter().map(|c| (c.path, c.ty)).collect()
        }
    };
    let mut fields = vec![
        Field::new("_id", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ];
    let mut cols = Vec::with_capacity(chosen.len());
    let mut col_of: HashMap<String, u32> = HashMap::new();
    let mut typed_values = 0u64;
    for (path, ty) in chosen {
        let a = c.accs.get_mut(path.as_str());
        let (dt, col) = match ty {
            Ty::Int => (DataType::Int64, a.and_then(|a| a.ints.take())),
            Ty::Float => (DataType::Float64, a.and_then(|a| a.floats.take())),
            Ty::Bool => (DataType::Boolean, a.and_then(|a| a.bools.take())),
            _ => (DataType::Utf8, a.and_then(|a| a.strs.take())),
        };
        let col = col.unwrap_or_else(|| SparseCol {
            rows: Vec::new(),
            vals: match dt {
                DataType::Int64 => Vals::I(Vec::new()),
                DataType::Float64 => Vals::F(Vec::new()),
                DataType::Boolean => Vals::B(Vec::new()),
                _ => Vals::S(Vec::new()),
            },
        });
        typed_values += col.rows.len() as u64;
        col_of.insert(path.clone(), (cols.len() + 2) as u32);
        fields.push(Field::new(path, dt, true));
        cols.push(col);
    }
    drop(c);
    for e in &mut entries {
        if let Some(&ci) = col_of.get(&e.path) {
            e.col = Some(ci);
        }
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Shredded {
        schema: Arc::new(Schema::new(fields)),
        first_id,
        n_rows: rows.len(),
        cols,
        dict: PathDict { entries },
        leaf_values,
        typed_values,
        typeable_paths,
        acc_bytes,
    }
}

/// Rows per dense slice handed to the Parquet writer: enough to amortize the
/// per-batch cost, few enough that `columns × rows × 9 B` stays near this.
const SLICE_BYTES: usize = 64 << 20;
const MIN_SLICE_ROWS: usize = 512;
const MAX_SLICE_ROWS: usize = 8192;

pub fn slice_rows(n_cols: usize) -> usize {
    (SLICE_BYTES / (n_cols.max(1) * 9)).clamp(MIN_SLICE_ROWS, MAX_SLICE_ROWS)
}

/// The dense batches of a shredded file, `slice_rows` rows at a time.
pub fn batches<'a>(s: &'a Shredded, rows: &'a [String]) -> impl Iterator<Item = RecordBatch> + 'a {
    let k = slice_rows(s.cols.len());
    let mut cursors = vec![0usize; s.cols.len()];
    (0..s.n_rows).step_by(k).map(move |lo| {
        let hi = (lo + k).min(s.n_rows);
        let ids: Int64Array = (s.first_id + lo as i64..s.first_id + hi as i64).collect();
        let payload = StringArray::from_iter_values(rows[lo..hi].iter());
        let mut arrs: Vec<ArrayRef> = vec![Arc::new(ids), Arc::new(payload)];
        for (i, c) in s.cols.iter().enumerate() {
            arrs.push(c.slice(lo as u32, hi as u32, &mut cursors[i]));
        }
        RecordBatch::try_new(s.schema.clone(), arrs).expect("batch")
    })
}
