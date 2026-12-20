//! Parquet writing with the engine's superfile writer settings
//! (`superfile/format/footer.rs::writer_properties`): ZSTD(3), 65,536-row
//! row groups, 4,096-row data pages, dictionary on, default statistics
//! (page level, with column and offset indexes).

use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::paths::{DICT_KEY, Shredded, batches};

/// Engine default row group size.
pub const ROW_GROUP_ROWS: usize = 65_536;
/// Engine default data-page row limit.
const DATA_PAGE_ROWS: usize = 4096;
/// Engine default ZSTD level.
const ZSTD_LEVEL: i32 = 3;

pub fn props(with_dict: Option<String>) -> WriterProperties {
    let mut b = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(ZSTD_LEVEL).expect("lvl")))
        .set_max_row_group_row_count(Some(ROW_GROUP_ROWS))
        .set_data_page_row_count_limit(DATA_PAGE_ROWS);
    if let Some(d) = with_dict {
        b = b.set_key_value_metadata(Some(vec![KeyValue::new(DICT_KEY.to_string(), d)]));
    }
    b.build()
}

pub struct Written {
    pub bytes: Bytes,
    /// Parquet footer (FileMetaData) length, from the file tail.
    pub footer_len: usize,
    pub dict_len: usize,
}

/// Write a shredded batch. `with_dict`: store the path dictionary in the footer.
pub fn write(s: &Shredded, rows: &[String], with_dict: bool) -> Written {
    let dict = with_dict.then(|| s.dict.encode_b64());
    let dict_len = dict.as_ref().map_or(0, String::len);
    let mut buf = Vec::new();
    let mut w = ArrowWriter::try_new(&mut buf, s.schema.clone(), Some(props(dict))).expect("writer");
    for b in batches(s, rows) {
        w.write(&b).expect("write");
    }
    w.close().expect("close");
    let n = buf.len();
    let footer_len = u32::from_le_bytes(buf[n - 8..n - 4].try_into().expect("4")) as usize;
    Written { bytes: Bytes::from(buf), footer_len, dict_len }
}
