//! Parquet VARIANT with shredding (arrow-rs 58, `variant_experimental`) on
//! one commit's rows, beside the direct typed columns of the same rows:
//! write time, file and footer size, and reading one path.

use std::sync::Arc;
use std::time::Instant;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Int64Type, Schema};
use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::variant::{
    GetOptions, ShreddedSchemaBuilder, VariantArray, VariantPath, VariantPathElement, json_to_variant,
    shred_variant, variant_get,
};

use crate::arg;
use crate::paths::{Ty, shred};
use crate::synth::Corpus;

/// Split an encoded path (`.a.b\.c`) into its keys; `None` if it has an array step.
fn keys(path: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = path.chars().peekable();
    let mut started = false;
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            }
            '.' => {
                if started {
                    out.push(std::mem::take(&mut cur));
                }
                started = true;
            }
            '[' => return None,
            c => cur.push(c),
        }
    }
    out.push(cur);
    Some(out)
}

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `variant --n 64,1024,4096 --rows 5000`
pub fn run(args: &[String]) {
    let ns: Vec<usize> = arg(args, "--n", "64,1024,4096").split(',').map(|x| x.parse().expect("n")).collect();
    let rows: usize = arg(args, "--rows", "5000").parse().expect("rows");
    let corpus = Corpus::new(crate::SEED);
    let docs = corpus.commit_rows(0, rows);
    let text: ArrayRef = Arc::new(StringArray::from_iter_values(docs.iter()));
    println!("VARIANT\tN\trows\tshred_paths\tdirect_write_ms\tdirect_MB\tdirect_footer_KB\tvariant_encode_ms\tvariant_shred_ms\tvariant_write_ms\tvariant_MB\tvariant_footer_KB\tdirect_read_ms\tvariant_read_ms\tsame_result");
    for &n in &ns {
        // Direct typed columns (what this prototype writes), text kept whole.
        let t = Instant::now();
        let s = shred(0, &docs, n, None);
        let w = crate::write::write(&s, &docs, false);
        let direct_ms = t.elapsed().as_secs_f64() * 1e3;
        // The same N paths as a VARIANT shredding schema (no array paths).
        let mut b = ShreddedSchemaBuilder::default();
        let mut used = 0;
        for e in s.dict.entries.iter().filter(|e| e.col.is_some()) {
            let Some(k) = keys(&e.path) else { continue };
            let dt = match e.ty {
                Ty::Int => DataType::Int64,
                Ty::Float => DataType::Float64,
                Ty::Bool => DataType::Boolean,
                _ => DataType::Utf8,
            };
            let p = VariantPath::from_iter(k.iter().map(|x| VariantPathElement::from(x.as_str())));
            match b.with_path(p, &dt) {
                Ok(nb) => {
                    b = nb;
                    used += 1;
                }
                Err(_) => b = ShreddedSchemaBuilder::default(), // unreachable in practice
            }
        }
        let as_type = b.build();
        let t = Instant::now();
        let v = json_to_variant(&text).expect("json_to_variant");
        let enc_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let sv = shred_variant(&v, &as_type).expect("shred");
        let shred_ms = t.elapsed().as_secs_f64() * 1e3;
        let field = sv.field("payload");
        let arr: ArrayRef = ArrayRef::from(sv);
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![arr]).expect("batch");
        let t = Instant::now();
        let mut buf = Vec::new();
        let mut wr = ArrowWriter::try_new(&mut buf, schema, Some(crate::write::props(None))).expect("w");
        wr.write(&batch).expect("write");
        wr.close().expect("close");
        let vwrite_ms = t.elapsed().as_secs_f64() * 1e3;
        let vfooter = u32::from_le_bytes(buf[buf.len() - 8..buf.len() - 4].try_into().expect("4")) as usize;
        let vbytes = Bytes::from(buf);

        // Read `.latency_ms` as Int64: direct = one typed column; variant =
        // metadata + the path's leaves, then variant_get.
        let mut dr = Vec::new();
        let mut vr = Vec::new();
        let mut dsum = 0i64;
        let mut vsum = 0i64;
        let lat_col = s.dict.get(".latency_ms").and_then(|e| e.col).expect("typed") as usize;
        for _ in 0..5 {
            let t = Instant::now();
            let bld = ParquetRecordBatchReaderBuilder::try_new(w.bytes.clone()).expect("r");
            let mask = ProjectionMask::leaves(bld.parquet_schema(), [lat_col]);
            dsum = 0;
            for rb in bld.with_projection(mask).build().expect("r") {
                let rb = rb.expect("b");
                let a = rb.column(0).as_primitive::<Int64Type>();
                dsum += a.iter().flatten().sum::<i64>();
            }
            dr.push(t.elapsed().as_secs_f64() * 1e3);

            let t = Instant::now();
            let bld = ParquetRecordBatchReaderBuilder::try_new(vbytes.clone()).expect("r");
            let sd = bld.parquet_schema();
            let leaves: Vec<usize> = (0..sd.num_columns())
                .filter(|&i| {
                    let p = sd.column(i).path().string();
                    p == "payload.metadata" || p.starts_with("payload.typed_value.latency_ms.") || p == "payload.value"
                })
                .collect();
            let mask = ProjectionMask::leaves(sd, leaves);
            vsum = 0;
            for rb in bld.with_projection(mask).build().expect("r") {
                let rb = rb.expect("b");
                let col = rb.column(0).clone();
                let got = variant_get(
                    &col,
                    GetOptions::new_with_path(VariantPath::from_iter([VariantPathElement::from("latency_ms")]))
                        .with_as_type(Some(Arc::new(arrow::datatypes::Field::new("x", DataType::Int64, true)))),
                )
                .expect("variant_get");
                let a = got.as_primitive::<Int64Type>();
                vsum += a.iter().flatten().sum::<i64>();
            }
            vr.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let _ = VariantArray::try_new(batch.column(0)).map(|a| a.len());
        println!(
            "VARIANT\t{n}\t{rows}\t{used}\t{direct_ms:.1}\t{:.2}\t{:.0}\t{enc_ms:.1}\t{shred_ms:.1}\t{vwrite_ms:.1}\t{:.2}\t{:.0}\t{:.2}\t{:.2}\t{}",
            w.bytes.len() as f64 / 1e6,
            w.footer_len as f64 / 1e3,
            vbytes.len() as f64 / 1e6,
            vfooter as f64 / 1e3,
            med(dr),
            med(vr),
            dsum == vsum
        );
    }
}
