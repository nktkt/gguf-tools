//! GGUF type enums (metadata value types + tensor element types) and the
//! tensor type feature table used to compute on-disk block sizes.

/// Tensor element types as defined in the GGUF specification.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum TensorType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    // 4, 5 deprecated (Q4_2, Q4_3)
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
}

pub const TENSOR_TYPE_COUNT: u32 = 31;

/// Per-type properties used to compute on-disk size of a tensor.
#[derive(Debug, Clone, Copy)]
pub struct TensorTypeFeatures {
    pub name: &'static str,
    pub items_per_block: u32,
    pub bytes_per_block: u32,
}

/// Lookup table indexed by tensor type ID. Order matches the C `gguf_tensor_type_features`.
pub const TENSOR_TYPE_FEATURES: &[TensorTypeFeatures] = &[
    TensorTypeFeatures {
        name: "f32",
        items_per_block: 1,
        bytes_per_block: 4,
    },
    TensorTypeFeatures {
        name: "f16",
        items_per_block: 1,
        bytes_per_block: 2,
    },
    TensorTypeFeatures {
        name: "q4_0",
        items_per_block: 32,
        bytes_per_block: 18,
    },
    TensorTypeFeatures {
        name: "q4_1",
        items_per_block: 32,
        bytes_per_block: 20,
    },
    TensorTypeFeatures {
        name: "q4_2 deprecated",
        items_per_block: 0,
        bytes_per_block: 0,
    },
    TensorTypeFeatures {
        name: "q4_3 deprecated",
        items_per_block: 0,
        bytes_per_block: 0,
    },
    TensorTypeFeatures {
        name: "q5_0",
        items_per_block: 32,
        bytes_per_block: 22,
    },
    TensorTypeFeatures {
        name: "q5_1",
        items_per_block: 32,
        bytes_per_block: 24,
    },
    TensorTypeFeatures {
        name: "q8_0",
        items_per_block: 32,
        bytes_per_block: 34,
    },
    // Q8_1 layout per llama.cpp ggml-common.h is: fp16 d + fp16 s + 32 int8 quants
    // = 36 bytes. The antirez table reports 40 (off by 4); we use the correct
    // ggml value so tensor-on-disk size math is right.
    TensorTypeFeatures {
        name: "q8_1",
        items_per_block: 32,
        bytes_per_block: 36,
    },
    TensorTypeFeatures {
        name: "q2_k",
        items_per_block: 256,
        bytes_per_block: 82,
    },
    TensorTypeFeatures {
        name: "q3_k",
        items_per_block: 256,
        bytes_per_block: 110,
    },
    TensorTypeFeatures {
        name: "q4_k",
        items_per_block: 256,
        bytes_per_block: 144,
    },
    TensorTypeFeatures {
        name: "q5_k",
        items_per_block: 256,
        bytes_per_block: 176,
    },
    TensorTypeFeatures {
        name: "q6_k",
        items_per_block: 256,
        bytes_per_block: 210,
    },
    TensorTypeFeatures {
        name: "q8_k",
        items_per_block: 256,
        bytes_per_block: 292,
    },
    TensorTypeFeatures {
        name: "iq2_xxs",
        items_per_block: 256,
        bytes_per_block: 66,
    },
    TensorTypeFeatures {
        name: "iq2_xs",
        items_per_block: 256,
        bytes_per_block: 74,
    },
    TensorTypeFeatures {
        name: "iq3_xxs",
        items_per_block: 256,
        bytes_per_block: 98,
    },
    TensorTypeFeatures {
        name: "iq1_s",
        items_per_block: 256,
        bytes_per_block: 110,
    },
    TensorTypeFeatures {
        name: "iq4_nl",
        items_per_block: 256,
        bytes_per_block: 50,
    },
    TensorTypeFeatures {
        name: "iq3_s",
        items_per_block: 256,
        bytes_per_block: 110,
    },
    TensorTypeFeatures {
        name: "iq2_s",
        items_per_block: 256,
        bytes_per_block: 82,
    },
    TensorTypeFeatures {
        name: "iq4_xs",
        items_per_block: 256,
        bytes_per_block: 136,
    },
    TensorTypeFeatures {
        name: "i8",
        items_per_block: 1,
        bytes_per_block: 1,
    },
    TensorTypeFeatures {
        name: "i16",
        items_per_block: 1,
        bytes_per_block: 2,
    },
    TensorTypeFeatures {
        name: "i32",
        items_per_block: 1,
        bytes_per_block: 4,
    },
    TensorTypeFeatures {
        name: "i64",
        items_per_block: 1,
        bytes_per_block: 8,
    },
    TensorTypeFeatures {
        name: "f64",
        items_per_block: 1,
        bytes_per_block: 8,
    },
    TensorTypeFeatures {
        name: "iq1_m",
        items_per_block: 256,
        bytes_per_block: 56,
    },
    TensorTypeFeatures {
        name: "bf16",
        items_per_block: 1,
        bytes_per_block: 2,
    },
];

pub fn tensor_type_name(type_id: u32) -> &'static str {
    TENSOR_TYPE_FEATURES
        .get(type_id as usize)
        .map(|f| f.name)
        .unwrap_or("unknown")
}

pub fn tensor_type_features(type_id: u32) -> Option<&'static TensorTypeFeatures> {
    TENSOR_TYPE_FEATURES.get(type_id as usize)
}

impl TensorType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2_K),
            11 => Some(Self::Q3_K),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            15 => Some(Self::Q8_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            19 => Some(Self::IQ1_S),
            20 => Some(Self::IQ4_NL),
            21 => Some(Self::IQ3_S),
            22 => Some(Self::IQ2_S),
            23 => Some(Self::IQ4_XS),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::IQ1_M),
            30 => Some(Self::BF16),
            _ => None,
        }
    }
}

/// GGUF metadata value types.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

const VALUE_TYPE_NAMES: &[&str] = &[
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "bool", "string", "array",
    "uint64", "int64", "float64",
];

pub fn value_type_name(type_id: u32) -> &'static str {
    VALUE_TYPE_NAMES
        .get(type_id as usize)
        .copied()
        .unwrap_or("unknown")
}

/// Maximum number of tensor dimensions handled (matches the C library).
pub const TENSOR_MAX_DIM: usize = 8;

/// Return `(alignment - (offset % alignment)) % alignment`.
#[inline]
pub fn alignment_padding(alignment: u64, offset: u64) -> u64 {
    (alignment - (offset % alignment)) % alignment
}
