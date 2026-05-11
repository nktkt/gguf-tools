//! Read-only GGUF file parser backed by a memory map.
//!
//! Ported from antirez/gguf-tools (gguflib.c, read side).

use std::fs::File;
use std::io;
use std::path::Path;

use memmap2::Mmap;

use crate::types::{
    alignment_padding, tensor_type_features, TensorType, ValueType, TENSOR_MAX_DIM,
    TENSOR_TYPE_COUNT,
};

/// Fixed-size header at the start of a GGUF file.
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub magic: u32,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

pub const HEADER_SIZE: usize = 24;
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// A key-value pair returned by `Reader::next_key`. `name` borrows from the mmap.
#[derive(Debug, Clone)]
pub struct Key<'a> {
    pub name: &'a [u8],
    pub value_type: u32,
    /// Offset in the file where the value bytes start.
    pub value_off: usize,
}

/// Tensor descriptor produced by `Reader::next_tensor`. `name` borrows from the mmap.
#[derive(Debug, Clone)]
pub struct Tensor<'a> {
    pub name: &'a [u8],
    pub type_id: u32,
    pub ndim: u32,
    pub dim: [u64; TENSOR_MAX_DIM],
    /// Absolute byte offset (from the start of the file) of the tensor's weight data.
    pub offset: u64,
    /// Total byte size of the on-disk tensor data.
    pub bsize: u64,
    /// Product of dimensions.
    pub num_weights: u64,
    /// Slice over the mmapped weight bytes.
    pub weights: &'a [u8],
}

impl<'a> Tensor<'a> {
    pub fn name_str(&self) -> &'a str {
        std::str::from_utf8(self.name).unwrap_or("<invalid utf8>")
    }
    pub fn type_enum(&self) -> Option<TensorType> {
        TensorType::from_u32(self.type_id)
    }
}

impl<'a> Key<'a> {
    pub fn name_str(&self) -> &'a str {
        std::str::from_utf8(self.name).unwrap_or("<invalid utf8>")
    }
}

/// GGUF reader backed by an mmap. Mirrors the C `gguf_ctx` parsing state machine.
pub struct Reader {
    _file: File,
    map: Mmap,
    pub header: Header,
    pub left_kv: u64,
    pub left_tensors: u64,
    /// Current parse offset within the mapped file.
    pub off: usize,
    /// Where tensor data begins (absolute offset). Filled in lazily on the first
    /// `next_tensor` call.
    pub data_off: u64,
    pub alignment: u64,
}

impl Reader {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(&path)?;
        // SAFETY: the file is opened read-only; we hold the File for the
        // lifetime of the Mmap so it's not closed underneath us.
        let map = unsafe { Mmap::map(&file)? };
        if map.len() < HEADER_SIZE || &map[0..4] != b"GGUF" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a GGUF file",
            ));
        }
        let header = Header {
            magic: u32::from_le_bytes(map[0..4].try_into().unwrap()),
            version: u32::from_le_bytes(map[4..8].try_into().unwrap()),
            tensor_count: u64::from_le_bytes(map[8..16].try_into().unwrap()),
            metadata_kv_count: u64::from_le_bytes(map[16..24].try_into().unwrap()),
        };
        Ok(Self {
            _file: file,
            map,
            header,
            left_kv: header.metadata_kv_count,
            left_tensors: header.tensor_count,
            off: HEADER_SIZE,
            data_off: 0,
            alignment: DEFAULT_ALIGNMENT,
        })
    }

    /// Resets the read cursor to the first key. Useful when scanning twice.
    pub fn rewind(&mut self) {
        self.off = HEADER_SIZE;
        self.left_kv = self.header.metadata_kv_count;
        self.left_tensors = self.header.tensor_count;
    }

    /// Returns the entire mapped file as a byte slice.
    pub fn data(&self) -> &[u8] {
        &self.map[..]
    }

    /// Parse and return the next key. Returns `None` when no keys remain.
    /// As a side effect, updates `self.alignment` if the key is `general.alignment`.
    pub fn next_key(&mut self) -> Option<Key<'_>> {
        if self.left_kv == 0 {
            return None;
        }
        self.left_kv -= 1;

        let data = &self.map[..];
        let name_len =
            u64::from_le_bytes(data[self.off..self.off + 8].try_into().unwrap()) as usize;
        let name_start = self.off + 8;
        let name_end = name_start + name_len;
        let type_off = name_end;
        let value_type = u32::from_le_bytes(data[type_off..type_off + 4].try_into().unwrap());
        let value_off = type_off + 4;
        self.off = value_off;

        // Capture borrowed name. Bind name first since we mutate `self.alignment` below.
        let name: &[u8] = &data[name_start..name_end];

        // Detect general.alignment override.
        if value_type == ValueType::UInt32 as u32 && name == b"general.alignment" {
            let v = u32::from_le_bytes(data[value_off..value_off + 4].try_into().unwrap());
            self.alignment = v as u64;
        }

        Some(Key {
            name,
            value_type,
            value_off,
        })
    }

    /// Consume the value at the current offset, advancing past it. Mirrors
    /// `gguf_do_with_value(ctx, type, val, NULL, ...)`.
    pub fn skip_value(&mut self, value_type: u32) {
        self.off = skip_value_at(&self.map, self.off, value_type);
    }

    /// Skip every remaining key-value pair so the cursor lands at the first tensor.
    pub fn skip_kv_section(&mut self) {
        while let Some(k) = self.next_key() {
            let vt = k.value_type;
            self.skip_value(vt);
        }
    }

    /// Walk the value at the current offset and invoke `cb` for every leaf
    /// (and array start/end). Mirrors `gguf_do_with_value`.
    ///
    /// `cb` receives the value type, the byte offset of the value, the 1-based
    /// index within the surrounding array (0 if not in one), and the array length.
    pub fn walk_value<F: FnMut(u32, usize, u64, u64)>(&mut self, value_type: u32, cb: &mut F) {
        self.off = walk_value_at(&self.map, self.off, value_type, 0, 0, cb);
    }

    /// Walk a value without firing a callback (just advance the offset). Returns
    /// the byte range `[start, end)` of the consumed value.
    pub fn consume_value(&mut self, value_type: u32) -> (usize, usize) {
        let start = self.off;
        self.skip_value(value_type);
        (start, self.off)
    }

    /// Parse the next tensor record. The first call computes the data section offset.
    pub fn next_tensor(&mut self) -> Option<Tensor<'_>> {
        if self.left_tensors == 0 || self.left_kv != 0 {
            return None;
        }
        if self.data_off == 0 {
            self.compute_data_offset();
        }
        self.left_tensors -= 1;

        let data = &self.map[..];
        let name_len =
            u64::from_le_bytes(data[self.off..self.off + 8].try_into().unwrap()) as usize;
        let name_start = self.off + 8;
        let name_end = name_start + name_len;
        self.off = name_end;

        let ndim = u32::from_le_bytes(data[self.off..self.off + 4].try_into().unwrap());
        self.off += 4;
        debug_assert!((ndim as usize) <= TENSOR_MAX_DIM);

        let mut dim = [0u64; TENSOR_MAX_DIM];
        let mut num_weights: u64 = 1;
        for slot in dim.iter_mut().take(ndim as usize) {
            let d = u64::from_le_bytes(data[self.off..self.off + 8].try_into().unwrap());
            self.off += 8;
            *slot = d;
            num_weights *= d;
        }

        let type_id = u32::from_le_bytes(data[self.off..self.off + 4].try_into().unwrap());
        if type_id >= TENSOR_TYPE_COUNT {
            return None;
        }
        self.off += 4;

        let rel_offset = u64::from_le_bytes(data[self.off..self.off + 8].try_into().unwrap());
        self.off += 8;

        let abs_offset = self.data_off + rel_offset;

        // Compute the on-disk byte size of the tensor, accounting for block padding.
        let tf = tensor_type_features(type_id).expect("tensor type within table");
        let weights_padding = alignment_padding(tf.items_per_block as u64, num_weights);
        let bsize = ((num_weights + weights_padding) / tf.items_per_block as u64)
            * tf.bytes_per_block as u64;

        let w_start = abs_offset as usize;
        let w_end = w_start + bsize as usize;
        let weights = &data[w_start..w_end.min(data.len())];
        let name: &[u8] = &data[name_start..name_end];

        Some(Tensor {
            name,
            type_id,
            ndim,
            dim,
            offset: abs_offset,
            bsize,
            num_weights,
            weights,
        })
    }

    /// Walk through the tensor info records (without consuming them from the
    /// reader's own cursor) to figure out where the tensor data starts.
    fn compute_data_offset(&mut self) {
        let data = &self.map[..];
        let mut offset = self.off;
        for _ in 0..self.left_tensors {
            let name_len =
                u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap()) as usize;
            offset += 8 + name_len;
            let num_dim = u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            offset += 8 * num_dim;
            offset += 4; // tensor type
            offset += 8; // tensor offset
        }
        let pad = alignment_padding(self.alignment, offset as u64);
        self.data_off = offset as u64 + pad;
    }
}

/// Compute the on-disk byte length of a single value of `value_type` at `off`.
/// Arrays advance recursively.
fn skip_value_at(data: &[u8], mut off: usize, value_type: u32) -> usize {
    match value_type {
        v if v == ValueType::Bool as u32
            || v == ValueType::UInt8 as u32
            || v == ValueType::Int8 as u32 =>
        {
            off + 1
        }
        v if v == ValueType::UInt16 as u32 || v == ValueType::Int16 as u32 => off + 2,
        v if v == ValueType::UInt32 as u32
            || v == ValueType::Int32 as u32
            || v == ValueType::Float32 as u32 =>
        {
            off + 4
        }
        v if v == ValueType::UInt64 as u32
            || v == ValueType::Int64 as u32
            || v == ValueType::Float64 as u32 =>
        {
            off + 8
        }
        v if v == ValueType::String as u32 => {
            let len = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize;
            off + 8 + len
        }
        v if v == ValueType::Array as u32 => {
            let inner = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            let len = u64::from_le_bytes(data[off + 4..off + 12].try_into().unwrap());
            off += 12;
            for _ in 0..len {
                off = skip_value_at(data, off, inner);
            }
            off
        }
        _ => off, // unknown: best-effort, don't advance
    }
}

pub const ARRAY_START: u32 = 100;
pub const ARRAY_END: u32 = 101;

/// Mirror of `gguf_do_with_value` callbacks: walks a value tree and invokes
/// `cb(value_type, value_offset, in_array, array_len)` for every leaf and for
/// synthetic `ARRAY_START` / `ARRAY_END` markers around arrays.
fn walk_value_at<F: FnMut(u32, usize, u64, u64)>(
    data: &[u8],
    mut off: usize,
    value_type: u32,
    in_array: u64,
    array_len: u64,
    cb: &mut F,
) -> usize {
    if value_type == ValueType::Array as u32 {
        let inner = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let len = u64::from_le_bytes(data[off + 4..off + 12].try_into().unwrap());
        off += 12;
        cb(ARRAY_START, 0, in_array, len);
        for j in 0..len {
            off = walk_value_at(data, off, inner, j + 1, len, cb);
        }
        cb(ARRAY_END, 0, in_array, len);
        off
    } else {
        cb(value_type, off, in_array, array_len);
        skip_value_at(data, off, value_type)
    }
}

/// Format the value at `off` as text. If `full` is false, large arrays are truncated.
pub fn format_value(data: &[u8], off: usize, value_type: u32, full: bool) -> String {
    let max_array_items: u64 = if full { 0 } else { 30 };
    let mut out = String::new();
    let mut cur = off;
    fmt_value_at(data, &mut cur, value_type, 0, 0, max_array_items, &mut out);
    out
}

fn fmt_value_at(
    data: &[u8],
    off: &mut usize,
    value_type: u32,
    in_array: u64,
    _array_len: u64,
    max_items: u64,
    out: &mut String,
) {
    use std::fmt::Write as _;

    if value_type == ValueType::Array as u32 {
        let inner = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
        let len = u64::from_le_bytes(data[*off + 4..*off + 12].try_into().unwrap());
        *off += 12;
        out.push('[');
        for j in 0..len {
            let idx = j + 1;
            if max_items != 0 && idx > max_items {
                if idx - 1 == max_items {
                    let _ = write!(out, "... {} more items of {}", len - idx + 1, len);
                }
                // still need to advance the cursor past this element
                *off = skip_value_at(data, *off, inner);
                continue;
            }
            fmt_value_at(data, off, inner, idx, len, max_items, out);
            if idx != len {
                out.push_str(", ");
            }
        }
        out.push(']');
        return;
    }

    if max_items != 0 && in_array > max_items {
        // We've already printed the truncation marker above; just advance.
        *off = skip_value_at(data, *off, value_type);
        return;
    }

    match value_type {
        v if v == ValueType::UInt8 as u32 => {
            let _ = write!(out, "{}", data[*off]);
            *off += 1;
        }
        v if v == ValueType::Int8 as u32 => {
            let _ = write!(out, "{}", data[*off] as i8);
            *off += 1;
        }
        v if v == ValueType::UInt16 as u32 => {
            let val = u16::from_le_bytes(data[*off..*off + 2].try_into().unwrap());
            let _ = write!(out, "{}", val);
            *off += 2;
        }
        v if v == ValueType::Int16 as u32 => {
            let val = i16::from_le_bytes(data[*off..*off + 2].try_into().unwrap());
            let _ = write!(out, "{}", val);
            *off += 2;
        }
        v if v == ValueType::UInt32 as u32 => {
            let val = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
            let _ = write!(out, "{}", val);
            *off += 4;
        }
        v if v == ValueType::Int32 as u32 => {
            let val = i32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
            let _ = write!(out, "{}", val);
            *off += 4;
        }
        v if v == ValueType::Float32 as u32 => {
            let val = f32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
            // Match printf("%f", ...) which is six fraction digits
            let _ = write!(out, "{:.6}", val);
            *off += 4;
        }
        v if v == ValueType::Bool as u32 => {
            let b = data[*off];
            match b {
                0 => out.push_str("false"),
                1 => out.push_str("true"),
                _ => {
                    let _ = write!(out, "Invalid boolean value {}", b);
                }
            }
            *off += 1;
        }
        v if v == ValueType::String as u32 => {
            let len = u64::from_le_bytes(data[*off..*off + 8].try_into().unwrap()) as usize;
            let s = &data[*off + 8..*off + 8 + len];
            out.push_str(&String::from_utf8_lossy(s));
            *off += 8 + len;
        }
        v if v == ValueType::UInt64 as u32 => {
            let val = u64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
            let _ = write!(out, "{}", val);
            *off += 8;
        }
        v if v == ValueType::Int64 as u32 => {
            let val = i64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
            let _ = write!(out, "{}", val);
            *off += 8;
        }
        v if v == ValueType::Float64 as u32 => {
            let val = f64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
            let _ = write!(out, "{:.6}", val);
            *off += 8;
        }
        _ => {
            out.push_str("Unknown type");
        }
    }
}
