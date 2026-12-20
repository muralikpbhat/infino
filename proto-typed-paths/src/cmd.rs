//! Dataset writing, upload, and the query runs.

use std::io::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use object_store::{ObjectStore, ObjectStoreExt};
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use rayon::prelude::*;

use crate::paths::{Ty, shred};
use crate::read::{Counters, Ctx, FileHandle, Mode, QTy, Query, run};
use crate::synth::Corpus;
use crate::{SEED, arg};

pub const S3_ENDPOINT: &str = "http://127.0.0.1:19123";
pub const S3_BUCKET: &str = "tpp";

pub fn s3() -> Arc<dyn ObjectStore> {
    Arc::new(
        AmazonS3Builder::new()
            .with_endpoint(S3_ENDPOINT)
            .with_allow_http(true)
            .with_bucket_name(S3_BUCKET)
            .with_access_key_id("tppadmin")
            .with_secret_access_key("tppsecret123")
            .with_region("us-east-1")
            .with_virtual_hosted_style_request(false)
            .build()
            .expect("s3"),
    )
}

/// The real columns of the "narrow" layout (a path promoted to a real column).
pub fn narrow_cols() -> Vec<(String, Ty)> {
    vec![
        (".latency_ms".into(), Ty::Int),
        (".tool.result.meta.k38_42".into(), Ty::Int),
        (".status".into(), Ty::Str),
        (".tokens.output".into(), Ty::Int),
    ]
}

/// Write one layout: `commits` files of `rows` rows.
///   text   — `_id` + `payload` only (today)
///   typed  — plus up to `cap` typed path columns per file, path dictionary in the footer
///   narrow — plus the `narrow_cols` paths as real columns
pub fn write_layout(args: &[String]) {
    let layout = arg(args, "--layout", "typed");
    let cap: usize = arg(args, "--cap", "1024").parse().expect("cap");
    let rows: usize = arg(args, "--rows", "5000").parse().expect("rows");
    let commits: usize = arg(args, "--commits", "2000").parse().expect("commits");
    let out = arg(args, "--out", "");
    let dict_mode = arg(args, "--dict", "all");
    std::fs::create_dir_all(&out).expect("mkdir");
    let corpus = Corpus::new(SEED);
    let narrow = narrow_cols();
    let t = Instant::now();
    let totals: Vec<AtomicU64> = (0..8).map(|_| AtomicU64::new(0)).collect();
    let lines: Vec<String> = (0..commits)
        .into_par_iter()
        .map(|c| {
            let rs = corpus.commit_rows(c, rows);
            let tw = Instant::now();
            let (cap, wide) = match layout.as_str() {
                "text" => (0, None),
                "narrow" => (0, Some(narrow.as_slice())),
                _ => (cap, None),
            };
            let mut s = shred((c * rows) as i64, &rs, cap, wide);
            if layout == "narrow" || dict_mode == "typed" {
                s.dict = s.dict.typed_only();
            }
            let w = crate::write::write(&s, &rs, layout != "text");
            let write_ms = tw.elapsed().as_secs_f64() * 1e3;
            std::fs::write(format!("{out}/f{c:05}.parquet"), &w.bytes).expect("write");
            let typed_cols = s.cols.len();
            for (i, v) in [
                rs.len() as u64,
                w.bytes.len() as u64,
                w.footer_len as u64,
                w.dict_len as u64,
                s.leaf_values,
                s.typed_values,
                typed_cols as u64,
                s.typeable_paths as u64,
            ]
            .into_iter()
            .enumerate()
            {
                totals[i].fetch_add(v, Ordering::Relaxed);
            }
            format!(
                "{c}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{write_ms:.1}\n",
                rs.len(),
                w.bytes.len(),
                w.footer_len,
                w.dict_len,
                s.leaf_values,
                s.typed_values,
                typed_cols,
                s.typeable_paths
            )
        })
        .collect();
    let mut f = std::fs::File::create(format!("{out}/summary.tsv")).expect("summary");
    writeln!(f, "file\trows\tbytes\tfooter\tdict\tleaf_values\ttyped_values\ttyped_cols\ttypeable_paths\twrite_ms").ok();
    for l in lines {
        f.write_all(l.as_bytes()).ok();
    }
    let g = |i: usize| totals[i].load(Ordering::Relaxed);
    println!(
        "layout={layout} cap={cap} files={commits} rows={} wall={:?} bytes={:.2}GB footer_mean={:.0}KB dict_mean={:.0}KB typed_share={:.3} typed_cols_mean={:.0} typeable_paths_mean={:.0}",
        g(0),
        t.elapsed(),
        g(1) as f64 / 1e9,
        g(2) as f64 / commits as f64 / 1e3,
        g(3) as f64 / commits as f64 / 1e3,
        g(5) as f64 / g(4).max(1) as f64,
        g(6) as f64 / commits as f64,
        g(7) as f64 / commits as f64,
    );
}

pub fn upload(args: &[String]) {
    let dir = arg(args, "--dir", "");
    let prefix = arg(args, "--prefix", "");
    let rt = tokio::runtime::Runtime::new().expect("rt");
    let store = s3();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".parquet"))
        .collect();
    names.sort();
    let t = Instant::now();
    rt.block_on(async {
        use futures::StreamExt;
        futures::stream::iter(names)
            .map(|n| {
                let store = store.clone();
                let dir = dir.clone();
                let prefix = prefix.clone();
                async move {
                    let b = tokio::fs::read(format!("{dir}/{n}")).await.expect("read");
                    store
                        .put(&Path::from(format!("{prefix}/{n}")), b.into())
                        .await
                        .expect("put");
                }
            })
            .buffer_unordered(32)
            .collect::<Vec<_>>()
            .await;
    });
    println!("uploaded {dir} -> {prefix} in {:?}", t.elapsed());
}

pub fn queries() -> Vec<Query> {
    let k = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    vec![
        // Q1: one path, every value.
        Query { name: "common_sum".into(), keys: k(&["latency_ms"]), ty: QTy::Int, range: None, group: None },
        Query { name: "rare_sum".into(), keys: k(&["tool", "result", "meta", "k38_42"]), ty: QTy::Int, range: None, group: None },
        // Q5: ranges and aggregation.
        Query { name: "common_gt".into(), keys: k(&["latency_ms"]), ty: QTy::Int, range: Some((15_000.0, f64::MAX)), group: None },
        Query { name: "common_between".into(), keys: k(&["latency_ms"]), ty: QTy::Int, range: Some((1_000.0, 2_000.0)), group: None },
        Query { name: "common_groupby".into(), keys: k(&["latency_ms"]), ty: QTy::Int, range: None, group: Some(k(&["status"])) },
        Query { name: "rare_gt".into(), keys: k(&["tool", "result", "meta", "k38_42"]), ty: QTy::Int, range: Some((90_000.0, f64::MAX)), group: None },
        Query { name: "rare_between".into(), keys: k(&["tool", "result", "meta", "k38_42"]), ty: QTy::Int, range: Some((10_000.0, 20_000.0)), group: None },
        Query { name: "rare_groupby".into(), keys: k(&["tool", "result", "meta", "k38_42"]), ty: QTy::Int, range: None, group: Some(k(&["status"])) },
        // A selective range: values above the path's max in nearly every file.
        Query { name: "common_gt_selective".into(), keys: k(&["latency_ms"]), ty: QTy::Int, range: Some((19_990.0, f64::MAX)), group: None },
    ]
}

/// List a layout's files (local dir or s3 prefix).
async fn list(store: &Arc<dyn ObjectStore>, prefix: &str) -> Vec<FileHandle> {
    use futures::TryStreamExt;
    let mut v: Vec<FileHandle> = store
        .list(Some(&Path::from(prefix)))
        .try_collect::<Vec<_>>()
        .await
        .expect("list")
        .into_iter()
        .filter(|m| m.location.as_ref().ends_with(".parquet"))
        .map(|m| FileHandle::new(m.location, m.size))
        .collect();
    v.sort_by(|a, b| a.path.cmp(&b.path));
    v
}

/// `query --src local|s3 --prefix P --mode parse|typed --q a,b --runs K --latency-ms X --cold`
/// Warm: one set of handles, K runs (the first opens footers). Cold: fresh
/// client and handles every run.
pub fn query(args: &[String]) {
    let src = arg(args, "--src", "local");
    let prefix = arg(args, "--prefix", "");
    let mode = if arg(args, "--mode", "typed") == "parse" { Mode::Parse } else { Mode::Typed };
    let qnames = arg(args, "--q", "common_sum");
    let runs: usize = arg(args, "--runs", "3").parse().expect("runs");
    let latency = Duration::from_millis(arg(args, "--latency-ms", "0").parse().expect("ms"));
    let cold = args.iter().any(|a| a == "--cold");
    let label = arg(args, "--label", &prefix);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("rt");
    let all = queries();
    rt.block_on(async {
        let mk_store = || -> Arc<dyn ObjectStore> {
            if src == "s3" {
                s3()
            } else {
                Arc::new(LocalFileSystem::new_with_prefix("tpp-data/local").expect("fs"))
            }
        };
        let mut store = mk_store();
        let mut files = Arc::new(list(&store, &prefix).await);
        for qn in qnames.split(',') {
            let q = Arc::new(all.iter().find(|q| q.name == qn).expect("query").clone());
            for r in 0..runs {
                if cold {
                    store = mk_store();
                    files = Arc::new(list(&store, &prefix).await);
                }
                let ctx = Arc::new(Ctx { store: store.clone(), latency, c: Arc::new(Counters::default()) });
                let res = run(ctx, files.clone(), q.clone(), mode).await;
                let o = &res.out;
                let mut groups: Vec<_> = o.groups.iter().map(|(k, v)| (k.clone(), v.0)).collect();
                groups.sort();
                println!(
                    "RESULT\t{label}\t{:?}\t{}\t{}\t{}\trun={r}\twall_ms={:.1}\topen_ms={:.1}\treq={}\tMB={:.1}\tpeak_heap_MB={:.1}\tcount={}\tsum={:.0}\tfiles={}\tskip_absent={}\tskip_minmax={}\ttyped={}\tparsed={}\trg_pruned={}\tgroups={}",
                    mode,
                    q.name,
                    if cold { "cold" } else { "warm" },
                    latency.as_millis(),
                    res.wall.as_secs_f64() * 1e3,
                    res.open_wall.as_secs_f64() * 1e3,
                    res.requests,
                    res.bytes as f64 / 1e6,
                    res.peak_heap as f64 / 1e6,
                    o.count,
                    o.sum,
                    files.len(),
                    o.files_skipped_absent,
                    o.files_skipped_minmax,
                    o.files_typed,
                    o.files_parsed,
                    o.row_groups_pruned,
                    groups.len()
                );
            }
        }
    });
}
