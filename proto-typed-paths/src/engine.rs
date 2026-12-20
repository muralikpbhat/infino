//! Real-engine baselines: the same rows loaded into Infino tables through
//! the public API (`connect_with` → `create_table` → `hydrate`), queried with
//! `query_sql`:
//!   - `text`: `payload` (Utf8) only; queries use `json_get_int` (today).
//!   - `narrow`: `payload` plus the query paths as real columns.

use std::sync::Arc;
use std::time::Instant;

use arrow::array::{RecordBatch, RecordBatchIterator};
use arrow::datatypes::{DataType, Field, Schema};
use infino::{ConnectOptions, Connection, IndexSpec, connect_with};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::arg;
use crate::cmd::{S3_BUCKET, S3_ENDPOINT};

fn conn(cache: &str) -> Connection {
    let opts = ConnectOptions::new()
        .with_storage_option("endpoint", S3_ENDPOINT)
        .with_storage_option("access_key_id", "tppadmin")
        .with_storage_option("secret_access_key", "tppsecret123")
        .with_storage_option("region", "us-east-1")
        .with_storage_option("allow_http", "true")
        .with_allow_http(true)
        .with_cache_dir(cache);
    connect_with(&format!("s3://{S3_BUCKET}/engine"), opts).expect("connect")
}

/// `engine-load --layout text|narrow --dir LOCALDIR --table NAME --target-rows R`
pub fn load(args: &[String]) {
    let layout = arg(args, "--layout", "text");
    let dir = arg(args, "--dir", "");
    let table = arg(args, "--table", "");
    let target: usize = arg(args, "--target-rows", "5000").parse().expect("n");
    let cache = arg(args, "--cache", "tpp-data/engine-cache-load");
    let c = conn(&cache);
    let mut fields = vec![Field::new("payload", DataType::Utf8, false)];
    // Narrow files hold these real columns (see cmd::narrow_cols).
    let narrow = [
        (".latency_ms", "latency_ms", DataType::Int64),
        (".tool.result.meta.k38_42", "rare", DataType::Int64),
        (".status", "status", DataType::Utf8),
    ];
    if layout == "narrow" {
        for (_, n, t) in &narrow {
            fields.push(Field::new(*n, t.clone(), true));
        }
    }
    let schema = Arc::new(Schema::new(fields));
    let _ = c.drop_table(&table, true);
    let t = c.create_table(&table, schema.clone(), IndexSpec::new()).expect("create");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .expect("dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
        .collect();
    names.sort();
    let t0 = Instant::now();
    let schema2 = schema.clone();
    let layout2 = layout.clone();
    let batches = names.into_iter().flat_map(move |p| {
        let f = std::fs::File::open(&p).expect("open");
        let b = ParquetRecordBatchReaderBuilder::try_new(f).expect("pq");
        let pschema = b.schema().clone();
        let mut idx = vec![pschema.index_of("payload").expect("payload")];
        if layout2 == "narrow" {
            for (src, _, _) in &narrow {
                idx.push(pschema.index_of(src).expect("narrow col"));
            }
        }
        let mask = ProjectionMask::roots(b.parquet_schema(), idx);
        let schema3 = schema2.clone();
        b.with_projection(mask)
            .with_batch_size(5000)
            .build()
            .expect("reader")
            .map(move |r| {
                let r = r.expect("batch");
                RecordBatch::try_new(schema3.clone(), r.columns().to_vec()).expect("rebatch")
            })
    });
    let reader = RecordBatchIterator::new(batches.map(Ok), schema);
    let n = t.hydrate(reader, target).expect("hydrate");
    println!("engine-load table={table} rows={n} wall={:?}", t0.elapsed());
}

/// `engine-query --table NAME --q common_sum,... --runs K [--cold]`
/// Cold: a fresh connection with an empty cache dir per run.
pub fn query(args: &[String]) {
    let table = arg(args, "--table", "");
    let runs: usize = arg(args, "--runs", "3").parse().expect("n");
    let cold = args.iter().any(|a| a == "--cold");
    let real = args.iter().any(|a| a == "--real-columns");
    let qs = arg(args, "--q", "common_sum");
    let base = "tpp-data/engine-cache";
    let mut c = conn(&format!("{base}-warm"));
    for qn in qs.split(',') {
        let (lat, rare) = if real {
            ("latency_ms".to_string(), "rare".to_string())
        } else {
            (
                "json_get_int(payload, 'latency_ms')".to_string(),
                "json_get_int(payload, 'tool', 'result', 'meta', 'k38_42')".to_string(),
            )
        };
        let status = if real { "status".to_string() } else { "json_get_str(payload, 'status')".to_string() };
        let sql = match qn {
            "common_sum" => format!("SELECT count({lat}), sum({lat}) FROM {table}"),
            "rare_sum" => format!("SELECT count({rare}), sum({rare}) FROM {table}"),
            "common_gt" => format!("SELECT count(*), sum({lat}) FROM {table} WHERE {lat} >= 15000"),
            "common_between" => format!("SELECT count(*), sum({lat}) FROM {table} WHERE {lat} BETWEEN 1000 AND 2000"),
            "common_gt_selective" => format!("SELECT count(*), sum({lat}) FROM {table} WHERE {lat} >= 19990"),
            "common_groupby" => format!("SELECT {status} AS s, count({lat}), avg({lat}) FROM {table} GROUP BY s"),
            "rare_gt" => format!("SELECT count(*), sum({rare}) FROM {table} WHERE {rare} >= 90000"),
            "rare_between" => format!("SELECT count(*), sum({rare}) FROM {table} WHERE {rare} BETWEEN 10000 AND 20000"),
            "rare_groupby" => format!("SELECT {status} AS s, count({rare}), avg({rare}) FROM {table} WHERE {rare} IS NOT NULL GROUP BY s"),
            _ => panic!("query {qn}"),
        };
        for r in 0..runs {
            if cold {
                let dir = format!("{base}-cold");
                let _ = std::fs::remove_dir_all(&dir);
                c = conn(&dir);
            }
            let base_heap = crate::alloc::reset_peak();
            let t = Instant::now();
            let out = c.query_sql(&sql).expect("sql");
            let wall = t.elapsed();
            let peak = crate::alloc::peak().saturating_sub(base_heap);
            let first = arrow::util::pretty::pretty_format_batches(&out)
                .map(|s| s.to_string().lines().skip(3).take(1).collect::<String>())
                .unwrap_or_default();
            println!(
                "ENGINE\t{table}\t{qn}\t{}\trun={r}\twall_ms={:.1}\tpeak_heap_MB={:.1}\trows={}\t{first}",
                if cold { "cold" } else { "warm" },
                wall.as_secs_f64() * 1e3,
                peak as f64 / 1e6,
                out.iter().map(|b| b.num_rows()).sum::<usize>(),
            );
        }
    }
}
