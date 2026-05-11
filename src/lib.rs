//! Rust port of antirez/gguf-tools — a small library for reading, inspecting,
//! and (re)writing GGUF model files used by llama.cpp.
//!
//! The crate is organised mirroring the original C source:
//!
//! - [`half`]    — IEEE 754 fp16 + bfloat16 conversions
//! - [`types`]   — value/tensor enums and the per-type block size table
//! - [`reader`]  — mmap-backed read parser
//! - [`writer`]  — append-only writer
//! - [`dequant`] — block-quantized tensor → f32 / fp16 / bf16 decoders

pub mod dequant;
pub mod half;
pub mod reader;
pub mod types;
pub mod writer;

pub use reader::{Header, Key, Reader, Tensor};
pub use types::{
    alignment_padding, tensor_type_features, tensor_type_name, value_type_name, TensorType,
    TensorTypeFeatures, ValueType, TENSOR_MAX_DIM,
};
pub use writer::{Writer, GGUF_NONE, GGUF_OVERWRITE};
