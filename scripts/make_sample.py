"""Regenerate tests/fixtures/sample.gguf.

Writes a minimal GGUF file with a handful of metadata key-value pairs covering
several value types (string, uint32, float32, bool, an array of strings, and an
array of int32s), plus two tiny tensors (one F32, one Q8_0). The byte-for-byte
output of this file was used to author the `expected/*.txt` golden files.

Usage:
    python3 scripts/make_sample.py tests/fixtures/sample.gguf
"""
import struct
import sys

ALIGN = 32

# GGUF value type IDs
VT_UINT8   = 0
VT_INT8    = 1
VT_UINT16  = 2
VT_INT16   = 3
VT_UINT32  = 4
VT_INT32   = 5
VT_FLOAT32 = 6
VT_BOOL    = 7
VT_STRING  = 8
VT_ARRAY   = 9
VT_UINT64  = 10
VT_INT64   = 11
VT_FLOAT64 = 12

# Tensor type IDs
TT_F32  = 0
TT_F16  = 1
TT_Q8_0 = 8

def pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def pack_value(t: int, v) -> bytes:
    if t == VT_UINT32:  return struct.pack("<I", v)
    if t == VT_INT32:   return struct.pack("<i", v)
    if t == VT_FLOAT32: return struct.pack("<f", v)
    if t == VT_BOOL:    return bytes([1 if v else 0])
    if t == VT_STRING:  return pack_string(v)
    if t == VT_UINT64:  return struct.pack("<Q", v)
    raise ValueError(f"unsupported leaf type {t}")

def pack_kv(key: str, t: int, v) -> bytes:
    return pack_string(key) + struct.pack("<I", t) + pack_value(t, v)

def pack_array(key: str, inner_type: int, values) -> bytes:
    body = struct.pack("<I", inner_type) + struct.pack("<Q", len(values))
    for v in values:
        body += pack_value(inner_type, v)
    return pack_string(key) + struct.pack("<I", VT_ARRAY) + body

def fp32_to_fp16(f):
    # Use struct half precision (IEEE 754 binary16)
    return struct.pack("<e", f)

def encode_q8_0_block(weights32):
    """Encode 32 float weights as one Q8_0 block: fp16 scale + 32 int8 quantized."""
    assert len(weights32) == 32
    amax = max(abs(w) for w in weights32)
    if amax == 0:
        scale = 0.0
    else:
        scale = amax / 127.0
    block = bytearray()
    block += fp32_to_fp16(scale)
    for w in weights32:
        if scale == 0:
            q = 0
        else:
            q = max(-127, min(127, round(w / scale)))
        block += struct.pack("<b", q)
    return bytes(block)

def make_fixture(path: str):
    out = bytearray()
    # Reserve room for the header; we'll fill it in once we know counts.
    out += b"\x00" * 24

    # ---- KV section ----
    kv_count = 0
    out += pack_kv("general.architecture", VT_STRING, "test")
    kv_count += 1
    out += pack_kv("general.name", VT_STRING, "fixture")
    kv_count += 1
    out += pack_kv("test.context_length", VT_UINT32, 1024)
    kv_count += 1
    out += pack_kv("test.head_count", VT_UINT32, 16)
    kv_count += 1
    out += pack_kv("test.eps", VT_FLOAT32, 1e-5)
    kv_count += 1
    out += pack_kv("test.flag_on", VT_BOOL, True)
    kv_count += 1
    out += pack_array("test.tokens", VT_STRING, ["a", "b", "c", "d"])
    kv_count += 1
    out += pack_array("test.ints", VT_INT32, [-1, 0, 1, 2, 3])
    kv_count += 1

    # ---- Tensor info section ----
    # Tensor 1: F32, shape [4], 16 bytes
    # Tensor 2: Q8_0, shape [64], 2 blocks of 34 bytes = 68 bytes
    tensor_info_section_start = len(out)

    def tensor_info(name: str, dims, type_id, rel_offset):
        b = pack_string(name)
        b += struct.pack("<I", len(dims))
        for d in dims:
            b += struct.pack("<Q", d)
        b += struct.pack("<I", type_id)
        b += struct.pack("<Q", rel_offset)
        return b

    # Compute offsets relative to data section start.
    t1_off = 0
    t1_bytes = 4 * 4  # 4 f32 weights
    pad1 = (ALIGN - (t1_off + t1_bytes) % ALIGN) % ALIGN
    t2_off = t1_off + t1_bytes + pad1
    # t2 has 64 weights → 2 blocks of 34 bytes
    t2_bytes = 2 * 34

    tensor_count = 0
    out += tensor_info("tensor_a", [4], TT_F32, t1_off)
    tensor_count += 1
    out += tensor_info("tensor_b", [64], TT_Q8_0, t2_off)
    tensor_count += 1

    # Pad to alignment for the start of the tensor data section.
    data_pad = (ALIGN - len(out) % ALIGN) % ALIGN
    out += b"\x00" * data_pad

    # ---- Tensor data ----
    # tensor_a: deterministic small values
    t1_vals = [1.0, -2.0, 3.5, -0.25]
    for v in t1_vals:
        out += struct.pack("<f", v)
    # pad inside data section (between tensors)
    out += b"\x00" * pad1

    # tensor_b: 64 values 0..63 scaled
    t2_vals = [((i - 32) / 32.0) for i in range(64)]
    out += encode_q8_0_block(t2_vals[:32])
    out += encode_q8_0_block(t2_vals[32:])

    # ---- Fill in the header ----
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", tensor_count) + struct.pack("<Q", kv_count)
    out[0:24] = header

    with open(path, "wb") as f:
        f.write(out)

if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fixture.gguf"
    make_fixture(out_path)
    print(f"wrote {out_path}")
