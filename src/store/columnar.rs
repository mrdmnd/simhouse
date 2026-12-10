//! Typed Parquet I/O: rows of [`Value`]s in, rows of [`Value`]s out, via Arrow record batches.
//!
//! Timestamps are stored as `Timestamp(Microsecond, "UTC")` (`TIMESTAMPTZ` to `DuckDB`,
//! `timestamp[us, tz=UTC]` to pyarrow); files are zstd-compressed.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{
    ArrayBuilder, BooleanBuilder, Float64Builder, Int64Builder, StringBuilder, TimestampMicrosecondBuilder,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema, SchemaRef, TimeUnit};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;

use crate::error::{Result, invalid};
use crate::store::schema::{ColumnType, Value};
use crate::time::Ts;

/// A column name and its type.
pub type ColumnSpec = (String, ColumnType);

const BATCH_ROWS: usize = 64 * 1024;
const UTC: &str = "UTC";

fn arrow_type(dtype: ColumnType) -> DataType {
    match dtype {
        ColumnType::Int => DataType::Int64,
        ColumnType::Float => DataType::Float64,
        ColumnType::String => DataType::Utf8,
        ColumnType::Bool => DataType::Boolean,
        ColumnType::Timestamp => DataType::Timestamp(TimeUnit::Microsecond, Some(UTC.into())),
    }
}

enum Builder {
    Int(Int64Builder),
    Float(Float64Builder),
    Str(StringBuilder),
    Bool(BooleanBuilder),
    Ts(TimestampMicrosecondBuilder),
}

impl Builder {
    fn new(dtype: ColumnType) -> Builder {
        match dtype {
            ColumnType::Int => Builder::Int(Int64Builder::new()),
            ColumnType::Float => Builder::Float(Float64Builder::new()),
            ColumnType::String => Builder::Str(StringBuilder::new()),
            ColumnType::Bool => Builder::Bool(BooleanBuilder::new()),
            ColumnType::Timestamp => Builder::Ts(TimestampMicrosecondBuilder::new().with_timezone(UTC)),
        }
    }

    fn append(&mut self, value: &Value) -> bool {
        match (self, value) {
            (Builder::Int(b), Value::Null) => b.append_null(),
            (Builder::Float(b), Value::Null) => b.append_null(),
            (Builder::Str(b), Value::Null) => b.append_null(),
            (Builder::Bool(b), Value::Null) => b.append_null(),
            (Builder::Ts(b), Value::Null) => b.append_null(),
            (Builder::Int(b), Value::Int(x)) => b.append_value(*x),
            (Builder::Float(b), Value::Float(x)) => b.append_value(*x),
            (Builder::Str(b), Value::Str(s)) => b.append_value(s),
            (Builder::Bool(b), Value::Bool(x)) => b.append_value(*x),
            (Builder::Ts(b), Value::Ts(t)) => b.append_value(t.0),
            _ => return false,
        }
        true
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Builder::Int(b) => Arc::new(b.finish()),
            Builder::Float(b) => Arc::new(b.finish()),
            Builder::Str(b) => Arc::new(b.finish()),
            Builder::Bool(b) => Arc::new(b.finish()),
            Builder::Ts(b) => Arc::new(b.finish()),
        }
    }

    fn len(&self) -> usize {
        match self {
            Builder::Int(b) => b.len(),
            Builder::Float(b) => b.len(),
            Builder::Str(b) => b.len(),
            Builder::Bool(b) => b.len(),
            Builder::Ts(b) => b.len(),
        }
    }
}

/// Streams rows into a Parquet file in record batches.
pub struct TableWriter {
    columns: Vec<ColumnSpec>,
    schema: SchemaRef,
    builders: Vec<Builder>,
    writer: ArrowWriter<File>,
}

impl TableWriter {
    pub fn create(path: &Path, columns: &[ColumnSpec]) -> Result<TableWriter> {
        let fields: Vec<Field> =
            columns.iter().map(|(name, dtype)| Field::new(name, arrow_type(*dtype), true)).collect();
        let schema: SchemaRef = Arc::new(ArrowSchema::new(fields));
        let props =
            WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::default())).build();
        let writer = ArrowWriter::try_new(File::create(path)?, Arc::clone(&schema), Some(props))?;
        Ok(TableWriter {
            columns: columns.to_vec(),
            schema,
            builders: columns.iter().map(|(_, dtype)| Builder::new(*dtype)).collect(),
            writer,
        })
    }

    /// Append one row; `cells` must yield exactly one value per column, in order.
    pub fn push<'a>(&mut self, cells: impl IntoIterator<Item = &'a Value>) -> Result<()> {
        let mut n = 0;
        for (cell, (builder, (name, dtype))) in
            cells.into_iter().zip(self.builders.iter_mut().zip(&self.columns))
        {
            if !builder.append(cell) {
                return invalid(format!("Cannot write {cell:?} to {name} ({dtype:?})"));
            }
            n += 1;
        }
        if n != self.columns.len() || self.builders.iter().any(|b| b.len() != self.builders[0].len()) {
            return invalid(format!("Expected {} cells per row", self.columns.len()));
        }
        if self.builders[0].len() >= BATCH_ROWS {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.builders.first().is_none_or(|b| b.len() == 0) {
            return Ok(());
        }
        let arrays: Vec<ArrayRef> = self.builders.iter_mut().map(Builder::finish).collect();
        self.writer.write(&RecordBatch::try_new(Arc::clone(&self.schema), arrays)?)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.flush()?;
        self.writer.close()?;
        Ok(())
    }
}

/// Build an Arrow [`RecordBatch`] in memory from typed [`Value`] rows (supports 0-row tables).
pub fn rows_to_record_batch(columns: &[ColumnSpec], rows: &[Vec<Value>]) -> Result<RecordBatch> {
    let fields: Vec<Field> =
        columns.iter().map(|(name, dtype)| Field::new(name, arrow_type(*dtype), true)).collect();
    let schema: SchemaRef = Arc::new(ArrowSchema::new(fields));
    let mut builders: Vec<Builder> = columns.iter().map(|(_, dtype)| Builder::new(*dtype)).collect();
    for row in rows {
        if row.len() != columns.len() {
            return invalid(format!("Expected {} cells per row", columns.len()));
        }
        for (cell, (builder, (name, dtype))) in row.iter().zip(builders.iter_mut().zip(columns)) {
            if !builder.append(cell) {
                return invalid(format!("Cannot write {cell:?} to {name} ({dtype:?})"));
            }
        }
    }
    let arrays: Vec<ArrayRef> = builders.iter_mut().map(Builder::finish).collect();
    Ok(RecordBatch::try_new(schema, arrays)?)
}

/// Write `rows` (each aligned with `columns`) to a new Parquet file.
pub fn write_rows<R: AsRef<[Value]>>(path: &Path, columns: &[ColumnSpec], rows: &[R]) -> Result<()> {
    let mut writer = TableWriter::create(path, columns)?;
    for row in rows {
        writer.push(row.as_ref())?;
    }
    writer.finish()
}

fn decode(array: &dyn Array, dtype: ColumnType, name: &str, out: &mut [Vec<Value>]) -> Result<()> {
    macro_rules! fill {
        ($ty:ty, $wrap:expr) => {{
            let Some(typed) = array.as_any().downcast_ref::<$ty>() else {
                return invalid(format!("Column {name} is {:?}, expected {dtype:?}", array.data_type()));
            };
            for (i, row) in out.iter_mut().enumerate() {
                row.push(if typed.is_null(i) { Value::Null } else { $wrap(typed.value(i)) });
            }
        }};
    }
    match dtype {
        ColumnType::Int => fill!(Int64Array, Value::Int),
        ColumnType::Float => fill!(Float64Array, Value::Float),
        ColumnType::String => fill!(StringArray, |s: &str| Value::Str(s.to_owned())),
        ColumnType::Bool => fill!(BooleanArray, Value::Bool),
        ColumnType::Timestamp => fill!(TimestampMicrosecondArray, |t| Value::Ts(Ts(t))),
    }
    Ok(())
}

/// Read the named `columns` of a Parquet file as rows (in file order).
pub fn read_rows(path: &Path, columns: &[ColumnSpec]) -> Result<Vec<Vec<Value>>> {
    let reader =
        ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.with_batch_size(BATCH_ROWS).build()?;
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch?;
        let mut chunk: Vec<Vec<Value>> =
            (0..batch.num_rows()).map(|_| Vec::with_capacity(columns.len())).collect();
        for (name, dtype) in columns {
            let Some(array) = batch.column_by_name(name) else {
                return invalid(format!("{} has no column {name}", path.display()));
            };
            decode(array.as_ref(), *dtype, name, &mut chunk)?;
        }
        rows.extend(chunk);
    }
    Ok(rows)
}

/// Column names and Arrow types of a Parquet file, in order.
pub fn file_columns(path: &Path) -> Result<Vec<(String, DataType)>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    Ok(builder.schema().fields().iter().map(|f| (f.name().clone(), f.data_type().clone())).collect())
}
