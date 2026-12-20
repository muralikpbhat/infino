//! A minimal reader for one JSON path across many files.
//!
//! Per file: load the Parquet footer (and the path dictionary in it), then
//! either skip the file (path absent, or min/max excludes the predicate),
//! read the path's typed column, or parse the JSON text as `json_get_*` does.
//! I/O and decode run as one tokio task per file on the multi-thread runtime
//! (the prototype does not split CPU onto a rayon pool; every mode shares the
//! same machinery, so the comparison between modes is like for like).

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use arrow::array::{Array, AsArray, RecordBatch};
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::ObjectStore;
use object_store::path::Path;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use parquet::file::statistics::Statistics;
use tokio::sync::OnceCell;

use crate::flatten::{Got, encode_keys, json_get};
use crate::paths::{Bound, DICT_KEY, PathDict, Ty};

/// Footer prefetch: one suffix read normally covers the footer.
const FOOTER_PREFETCH: usize = 64 * 1024;
/// Decode batch size.
const BATCH_ROWS: usize = 8192;
/// Files in flight at once.
pub const FILES_IN_FLIGHT: usize = 256;

#[derive(Default)]
pub struct Counters {
    pub requests: AtomicU64,
    pub bytes: AtomicU64,
}

/// One file's byte source: counts requests and bytes, and optionally adds a
/// fixed latency per request (a stand-in for object-store first-byte time).
struct Src {
    store: Arc<dyn ObjectStore>,
    path: Path,
    size: u64,
    latency: Duration,
    c: Arc<Counters>,
}

impl Src {
    async fn fetch(&self, ranges: Vec<Range<u64>>) -> parquet::errors::Result<Vec<Bytes>> {
        if !self.latency.is_zero() {
            tokio::time::sleep(self.latency).await;
        }
        self.c.requests.fetch_add(1, Ordering::Relaxed);
        let n: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.c.bytes.fetch_add(n, Ordering::Relaxed);
        self.store
            .get_ranges(&self.path, &ranges)
            .await
            .map_err(|e| parquet::errors::ParquetError::External(Box::new(e)))
    }
}

impl AsyncFileReader for Src {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move { Ok(self.fetch(vec![range]).await?.remove(0)) }.boxed()
    }
    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        async move { self.fetch(ranges).await }.boxed()
    }
    fn get_metadata<'a>(
        &'a mut self,
        _o: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        async move {
            let size = self.size;
            let m = ParquetMetaDataReader::new()
                .with_prefetch_hint(Some(FOOTER_PREFETCH))
                .load_and_finish(&mut *self, size)
                .await?;
            Ok(Arc::new(m))
        }
        .boxed()
    }
}

/// A file and, once opened, its footer and path dictionary (cached: warm
/// runs reuse them, cold runs build fresh handles).
pub struct FileHandle {
    pub path: Path,
    pub size: u64,
    meta: OnceCell<(ArrowReaderMetadata, Option<Arc<PathDict>>)>,
}

impl FileHandle {
    pub fn new(path: Path, size: u64) -> Self {
        FileHandle { path, size, meta: OnceCell::new() }
    }
}

pub struct Ctx {
    pub store: Arc<dyn ObjectStore>,
    pub latency: Duration,
    pub c: Arc<Counters>,
}

impl Ctx {
    fn src(&self, f: &FileHandle) -> Src {
        Src {
            store: self.store.clone(),
            path: f.path.clone(),
            size: f.size,
            latency: self.latency,
            c: self.c.clone(),
        }
    }

    async fn open<'a>(
        &self,
        f: &'a FileHandle,
    ) -> &'a (ArrowReaderMetadata, Option<Arc<PathDict>>) {
        f.meta
            .get_or_init(|| async {
                let mut s = self.src(f);
                let m = s.get_metadata(None).await.expect("footer");
                let dict = m
                    .file_metadata()
                    .key_value_metadata()
                    .and_then(|kv| kv.iter().find(|k| k.key == DICT_KEY))
                    .and_then(|k| k.value.as_deref())
                    .map(|v| Arc::new(PathDict::decode_b64(v)));
                let arm = ArrowReaderMetadata::try_new(m, ArrowReaderOptions::new())
                    .expect("arrow meta");
                (arm, dict)
            })
            .await
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Parse the JSON text in every file (today's `json_get_*`).
    Parse,
    /// Use the per-file typed column where present; skip on absence and
    /// min/max; parse elsewhere.
    Typed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QTy {
    Int,
    Float,
}

#[derive(Clone, Debug)]
pub struct Query {
    pub name: String,
    pub keys: Vec<String>,
    pub ty: QTy,
    /// Inclusive range on the value; `None` = every non-null value.
    pub range: Option<(f64, f64)>,
    /// Group by this string path's value.
    pub group: Option<Vec<String>>,
}

#[derive(Default, Debug, Clone)]
pub struct Out {
    pub count: u64,
    pub sum: f64,
    pub groups: HashMap<Option<String>, (u64, f64)>,
    pub files_skipped_absent: u64,
    pub files_skipped_minmax: u64,
    pub files_typed: u64,
    pub files_parsed: u64,
    pub row_groups_pruned: u64,
}

impl Out {
    fn merge(&mut self, o: Out) {
        self.count += o.count;
        self.sum += o.sum;
        for (k, (c, s)) in o.groups {
            let e = self.groups.entry(k).or_default();
            e.0 += c;
            e.1 += s;
        }
        self.files_skipped_absent += o.files_skipped_absent;
        self.files_skipped_minmax += o.files_skipped_minmax;
        self.files_typed += o.files_typed;
        self.files_parsed += o.files_parsed;
        self.row_groups_pruned += o.row_groups_pruned;
    }
    fn add(&mut self, v: f64, g: Option<Option<String>>, q: &Query) {
        if let Some((lo, hi)) = q.range {
            if v < lo || v > hi {
                return;
            }
        }
        self.count += 1;
        self.sum += v;
        if let Some(g) = g {
            let e = self.groups.entry(g).or_default();
            e.0 += 1;
            e.1 += v;
        }
    }
}

pub struct Run {
    pub out: Out,
    pub wall: Duration,
    pub open_wall: Duration,
    pub requests: u64,
    pub bytes: u64,
    pub peak_heap: usize,
}

/// Run `q` over `files`. Opening (footers) is timed as its own phase, then
/// the per-file plan + read.
pub async fn run(ctx: Arc<Ctx>, files: Arc<Vec<FileHandle>>, q: Arc<Query>, mode: Mode) -> Run {
    let base = crate::alloc::reset_peak();
    let r0 = ctx.c.requests.load(Ordering::Relaxed);
    let b0 = ctx.c.bytes.load(Ordering::Relaxed);
    let t = Instant::now();
    // Phase 1: footers (a no-op when warm).
    futures::stream::iter(0..files.len())
        .map(|i| {
            let ctx = ctx.clone();
            let files = files.clone();
            tokio::spawn(async move {
                ctx.open(&files[i]).await;
            })
        })
        .buffer_unordered(FILES_IN_FLIGHT)
        .try_collect::<Vec<_>>()
        .await
        .expect("open");
    let open_wall = t.elapsed();
    let outs: Vec<Out> = futures::stream::iter(0..files.len())
        .map(|i| {
            let ctx = ctx.clone();
            let files = files.clone();
            let q = q.clone();
            tokio::spawn(async move { one_file(&ctx, &files[i], &q, mode).await })
        })
        .buffer_unordered(FILES_IN_FLIGHT)
        .try_collect()
        .await
        .expect("files");
    let wall = t.elapsed();
    let mut out = Out::default();
    for o in outs {
        out.merge(o);
    }
    Run {
        out,
        wall,
        open_wall,
        requests: ctx.c.requests.load(Ordering::Relaxed) - r0,
        bytes: ctx.c.bytes.load(Ordering::Relaxed) - b0,
        peak_heap: crate::alloc::peak().saturating_sub(base),
    }
}

/// What a file's dictionary says about a path for this query.
enum Plan {
    Skip,
    Typed(usize),
    Parse,
}

fn plan_path(dict: &PathDict, path: &str, q: &Query, need_range: bool) -> (Plan, bool) {
    let Some(e) = dict.get(path) else {
        return (Plan::Skip, false);
    };
    // Min/max skip (on the file-level stats in the dictionary).
    if need_range {
        if let Some((lo, hi)) = q.range {
            let (mn, mx) = match (&e.min, &e.max) {
                (Bound::I(a), Bound::I(b)) => (Some(*a as f64), Some(*b as f64)),
                (Bound::F(a), Bound::F(b)) => (Some(*a), Some(*b)),
                _ => (None, None),
            };
            // Only exact when every numeric value of the query's type is in
            // the stats: the path's chosen type covers the query type and no
            // other-typed values exist.
            let covers = match (q.ty, e.ty) {
                (QTy::Int, Ty::Int) => true,
                (QTy::Float, Ty::Float) => e.conflicts == 0,
                _ => false,
            };
            if let (Some(mn), Some(mx), true) = (mn, mx, covers) {
                if mx < lo || mn > hi {
                    return (Plan::Skip, true);
                }
            }
            // A file whose values are all of another type answers nothing.
            if matches!((q.ty, e.ty), (QTy::Int, Ty::Str | Ty::Bool)) && e.conflicts == 0 {
                return (Plan::Skip, false);
            }
        }
    }
    let exact = match (q.ty, e.ty) {
        (QTy::Int, Ty::Int) => true,
        (QTy::Float, Ty::Float) | (QTy::Float, Ty::Int) => e.conflicts == 0,
        _ => false,
    };
    match e.col {
        Some(c) if exact => (Plan::Typed(c as usize), false),
        _ => (Plan::Parse, false),
    }
}

async fn one_file(ctx: &Ctx, f: &FileHandle, q: &Query, mode: Mode) -> Out {
    let (arm, dict) = ctx.open(f).await;
    let mut out = Out::default();
    let target = encode_keys(&q.keys.iter().map(String::as_str).collect::<Vec<_>>());
    let gpath = q
        .group
        .as_ref()
        .map(|g| encode_keys(&g.iter().map(String::as_str).collect::<Vec<_>>()));
    let mut typed_cols: Option<(usize, Option<usize>)> = None;
    if mode == Mode::Typed {
        let dict = dict.as_ref().expect("typed file has a dictionary");
        let (p, by_minmax) = plan_path(dict, &target, q, true);
        match p {
            Plan::Skip => {
                if by_minmax {
                    out.files_skipped_minmax += 1;
                } else {
                    out.files_skipped_absent += 1;
                }
                return out;
            }
            Plan::Typed(c) => {
                let g = match &gpath {
                    None => Some(None),
                    Some(gp) => match dict.get(gp) {
                        // Absent: every row's group is NULL.
                        None => Some(None),
                        Some(e) if e.ty == Ty::Str && e.conflicts == 0 => e.col.map(|c| Some(c as usize)),
                        _ => None,
                    },
                };
                if let Some(g) = g {
                    if gpath.is_some() && g.is_none() {
                        // group path absent in this file: group key NULL
                        typed_cols = Some((c, None));
                    } else {
                        typed_cols = Some((c, g));
                    }
                }
            }
            Plan::Parse => {}
        }
    }
    let schema_descr = arm.metadata().file_metadata().schema_descr_ptr();
    match typed_cols {
        Some((c, g)) => {
            out.files_typed += 1;
            // Row-group pruning on the column chunk statistics.
            let md = arm.metadata();
            let mut rgs = Vec::new();
            for i in 0..md.num_row_groups() {
                let keep = match (q.range, md.row_group(i).column(c).statistics()) {
                    (Some((lo, hi)), Some(Statistics::Int64(s))) => match (s.min_opt(), s.max_opt()) {
                        (Some(a), Some(b)) => !((*b as f64) < lo || (*a as f64) > hi),
                        _ => s.null_count_opt() != Some(md.row_group(i).num_rows() as u64),
                    },
                    (Some((lo, hi)), Some(Statistics::Double(s))) => match (s.min_opt(), s.max_opt()) {
                        (Some(a), Some(b)) => !(*b < lo || *a > hi),
                        _ => s.null_count_opt() != Some(md.row_group(i).num_rows() as u64),
                    },
                    _ => true,
                };
                if keep {
                    rgs.push(i);
                } else {
                    out.row_groups_pruned += 1;
                }
            }
            if rgs.is_empty() {
                return out;
            }
            let mut leaves = vec![c];
            if let Some(g) = g {
                leaves.push(g);
            }
            let mask = ProjectionMask::leaves(&schema_descr, leaves);
            let mut s = ParquetRecordBatchStreamBuilder::new_with_metadata(ctx.src(f), arm.clone())
                .with_projection(mask)
                .with_row_groups(rgs)
                .with_batch_size(BATCH_ROWS)
                .build()
                .expect("stream");
            let has_group = q.group.is_some();
            // Projected columns come back in file order, not request order.
            let value_first = g.is_none_or(|g| c < g);
            while let Some(b) = s.next().await {
                let b = b.expect("batch");
                let b = if value_first { b } else { b.project(&[1, 0]).expect("swap") };
                typed_batch(&b, g.is_some(), has_group, q, &mut out);
            }
        }
        None => {
            out.files_parsed += 1;
            let mask = ProjectionMask::leaves(&schema_descr, [1]);
            let mut s = ParquetRecordBatchStreamBuilder::new_with_metadata(ctx.src(f), arm.clone())
                .with_projection(mask)
                .with_batch_size(BATCH_ROWS)
                .build()
                .expect("stream");
            let keys: Vec<&str> = q.keys.iter().map(String::as_str).collect();
            let gkeys: Option<Vec<&str>> =
                q.group.as_ref().map(|g| g.iter().map(String::as_str).collect());
            while let Some(b) = s.next().await {
                let b = b.expect("batch");
                let col = b.column(0).as_string::<i32>();
                for i in 0..col.len() {
                    let doc = col.value(i);
                    let v = match (json_get(doc, &keys), q.ty) {
                        (Some(Got::Int(x)), QTy::Int) => x as f64,
                        (Some(Got::Int(x)), QTy::Float) => x as f64,
                        (Some(Got::Float(x)), QTy::Float) => x,
                        _ => continue,
                    };
                    let g = gkeys.as_ref().map(|gk| match json_get(doc, gk) {
                        Some(Got::Str(s)) => Some(s.into_owned()),
                        _ => None,
                    });
                    out.add(v, g, q);
                }
            }
        }
    }
    out
}

fn typed_batch(b: &RecordBatch, has_gcol: bool, has_group: bool, q: &Query, out: &mut Out) {
    let col = b.column(0);
    let gcol = has_gcol.then(|| b.column(1).as_string::<i32>());
    let group = |i: usize| -> Option<Option<String>> {
        if !has_group {
            return None;
        }
        Some(gcol.and_then(|g| (!g.is_null(i)).then(|| g.value(i).to_owned())))
    };
    match col.data_type() {
        DataType::Int64 => {
            let a = col.as_primitive::<Int64Type>();
            if a.null_count() == a.len() {
                return;
            }
            for i in 0..a.len() {
                if a.is_valid(i) {
                    out.add(a.value(i) as f64, group(i), q);
                }
            }
        }
        DataType::Float64 => {
            let a = col.as_primitive::<Float64Type>();
            for i in 0..a.len() {
                if a.is_valid(i) {
                    out.add(a.value(i), group(i), q);
                }
            }
        }
        _ => {}
    }
}
