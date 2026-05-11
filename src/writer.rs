//! GGUF write API. Used by `split-mixtral` to build a new file by appending
//! header + KV section + tensor info section + (aligned) tensor data.

use std::fs::{File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;

use crate::types::alignment_padding;

pub const GGUF_NONE: u32 = 0;
pub const GGUF_OVERWRITE: u32 = 1 << 0;

pub struct Writer {
    file: File,
    /// Number of bytes written so far (header + everything else).
    pub size: u64,
    pub alignment: u64,
    pub kv_count: u64,
    pub tensor_count: u64,
}

impl Writer {
    /// Create a new GGUF file with the standard 24-byte header (zero kv/tensor counts).
    pub fn create<P: AsRef<Path>>(path: P, flags: u32) -> io::Result<Self> {
        let mut opts = OpenOptions::new();
        opts.write(true).read(true);
        if flags & GGUF_OVERWRITE != 0 {
            opts.create(true).truncate(true);
        } else {
            opts.create_new(true);
        }
        let mut file = opts.open(&path)?;

        let mut hdr = [0u8; 24];
        hdr[0..4].copy_from_slice(b"GGUF");
        hdr[4..8].copy_from_slice(&3u32.to_le_bytes());
        // tensor_count + metadata_kv_count remain zero until we append.
        file.write_all(&hdr)?;
        Ok(Self {
            file,
            size: 24,
            alignment: 32,
            kv_count: 0,
            tensor_count: 0,
        })
    }

    /// Append a key-value pair. `value_bytes` must be the raw on-disk encoding
    /// of a value of the given type (so the caller is responsible for the
    /// length prefix on strings, etc.).
    pub fn append_kv(
        &mut self,
        key: &[u8],
        value_type: u32,
        value_bytes: &[u8],
    ) -> io::Result<()> {
        if self.tensor_count != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot append KV after tensors",
            ));
        }
        let key_len: u64 = key.len() as u64;
        self.file.write_all(&key_len.to_le_bytes())?;
        self.file.write_all(key)?;
        self.file.write_all(&value_type.to_le_bytes())?;
        self.file.write_all(value_bytes)?;
        self.size += 8 + key.len() as u64 + 4 + value_bytes.len() as u64;
        self.kv_count += 1;
        self.update_header()?;
        Ok(())
    }

    /// Append a tensor info record (name, dims, type, offset-within-data-section).
    pub fn append_tensor_info(
        &mut self,
        name: &[u8],
        dims: &[u64],
        type_id: u32,
        offset: u64,
    ) -> io::Result<()> {
        let name_len: u64 = name.len() as u64;
        let ndim: u32 = dims.len() as u32;
        self.file.write_all(&name_len.to_le_bytes())?;
        self.file.write_all(name)?;
        self.file.write_all(&ndim.to_le_bytes())?;
        for d in dims {
            self.file.write_all(&d.to_le_bytes())?;
        }
        self.file.write_all(&type_id.to_le_bytes())?;
        self.file.write_all(&offset.to_le_bytes())?;
        self.size += 8 + name.len() as u64 + 4 + 8 * dims.len() as u64 + 4 + 8;
        self.tensor_count += 1;
        self.update_header()?;
        Ok(())
    }

    /// Append tensor data, taking care of the leading alignment padding so the
    /// data starts at a multiple of `self.alignment`.
    pub fn append_tensor_data(&mut self, bytes: &[u8]) -> io::Result<()> {
        let padding = alignment_padding(self.alignment, self.size);
        if padding > 0 {
            let zeros = vec![0u8; padding as usize];
            self.file.write_all(&zeros)?;
            self.size += padding;
        }
        self.file.write_all(bytes)?;
        self.size += bytes.len() as u64;
        Ok(())
    }

    /// Rewrite the tensor_count + kv_count fields in the file header. Cheap
    /// enough to do after every append.
    fn update_header(&mut self) -> io::Result<()> {
        let pos = self.file.stream_position()?;
        self.file.seek(SeekFrom::Start(8))?;
        self.file.write_all(&self.tensor_count.to_le_bytes())?;
        self.file.write_all(&self.kv_count.to_le_bytes())?;
        self.file.seek(SeekFrom::Start(pos))?;
        Ok(())
    }
}
