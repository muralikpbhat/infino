# Per-file typed JSON paths: measurement prototype

Throwaway prototype behind the measurements on infino-ai/infino#1760. It is not engine code: it writes Parquet files with the engine's writer settings, reads them with its own per-file planner, and uses the engine only for the `json_get_*` baseline (`engine-load`, `engine-query`).

Build with `cargo build --release` from this directory. Data goes under `./tpp-data` (relative to the working directory).

| file | what |
| --- | --- |
| `synth.rs` | deterministic synthetic agent traces (seed 1750) |
| `flatten.rs` | the path walk from the #1750 branch, plus a `json_get_*`-style key walk |
| `paths.rs` | shredding, per-file type choice, cap, per-file path dictionary |
| `write.rs` | Parquet with the engine's superfile writer settings |
| `read.rs` | per-file reader and planner (skip by absence / min-max, typed read, or parse) |
| `cmd.rs` | `write`, `upload`, `query` |
| `sweep.rs` | Q3: one file with N typed columns |
| `plan.rs` | Q2: planning; the table-wide path rollup |
| `merge.rs` | Q4: merge policies (`merge-sim`) and real merges (`merge-real`) |
| `variant.rs` | arrow-rs `VARIANT` shredding vs direct typed columns |
| `engine.rs` | real-engine baseline on a RustFS endpoint |

Runs used for the write-up:

```sh
P=target/release/proto-typed-paths
for spec in "text 0" "narrow 0" "typed 1024" "typed 4096" "typed 100000"; do
  set -- ${=spec}; $P write --layout $1 --cap $2 --commits 2000 --rows 5000 --out tpp-data/local/$1_$2
done
Q=common_sum,rare_sum,common_gt,common_between,common_gt_selective,common_groupby,rare_gt,rare_between,rare_groupby
$P query --src local --prefix text_0 --mode parse --q $Q --runs 3
for l in narrow_0 typed_1024 typed_4096 typed_100000; do $P query --src local --prefix $l --mode typed --q $Q --runs 3; done
$P sweep --n 64,256,1024,4096,10000 --rows 5000,100000
$P sweep --n 1024,4096,10000 --rows 1000000
$P variant --n 64,256,1024,4096 --rows 5000
$P merge-sim --scenario mixed
$P merge-sim --scenario producer
for cap in 1024 4096 100000; do $P merge-real --scenario mixed --first 0 --count 200 --cap $cap; done
$P plan --files 100,1000,10000 --paths 1000,10000,50000 --per-file 2000
$P plan --files 100,1000 --paths 50000 --per-file 20000
```
