# gguf-tools (Rust port)

[![CI](https://github.com/nktkt/gguf-tools/actions/workflows/ci.yml/badge.svg)](https://github.com/nktkt/gguf-tools/actions/workflows/ci.yml)

A Rust port of [antirez/gguf-tools](https://github.com/antirez/gguf-tools): a small library and CLI for inspecting and manipulating [GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) model files used by [llama.cpp](https://github.com/ggerganov/llama.cpp).

The crate keeps the original library API surface (read, walk, dequantize, append) while using idiomatic Rust: a memory-mapped reader that hands out borrowed views, an append-only writer, and `f32` / `fp16` / `bf16` dequantization helpers.

## Features

The CLI implements the same four subcommands as the upstream C project:

- `show <file.gguf>` — print every metadata key-value pair and tensor (name, type, dims, offset, byte size).
- `inspect-tensor <file.gguf> <tensor.name> [count]` — dequantize a tensor and print weight values.
- `compare <file1.gguf> <file2.gguf>` — for each matching tensor name, print the average percentage difference between the two weight sets (useful for spotting fine-tunes / frozen layers).
- `split-mixtral <expert-ids> mixtral.gguf out.gguf` — extract a single dense 7B model out of a Mixtral MoE checkpoint by picking one expert per layer.

Reader value types covered: `uint8/16/32/64`, `int8/16/32/64`, `float32/64`, `bool`, `string`, and nested `array`.

Tensor element types ported for dequantization: `F32`, `F16`, `BF16`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`. The Q4_K decoder uses the ggml-canonical per-sub-block scale assignment (the upstream C `gguf-tools` reuses the same scale for both halves of a byte, which is a latent bug when the two sub-blocks differ). Other GGUF tensor types are recognised in the header (so `show` works) but not yet dequantized.

## Install

From source via Cargo (MSRV: Rust 1.91):

```sh
cargo install --git https://github.com/nktkt/gguf-tools
```

Or build locally:

```sh
git clone https://github.com/nktkt/gguf-tools
cd gguf-tools
cargo build --release
# Binary lands at target/release/gguf-tools
```

Pre-built binaries for Linux (x86_64, aarch64), macOS (x86_64, arm64), and
Windows (x86_64) are attached to each GitHub release.

There is exactly one runtime dependency: [`memmap2`](https://crates.io/crates/memmap2).

## Usage examples

```sh
# Show metadata + tensors
gguf-tools show models/phi-2.Q8_0.gguf | head -20

# Dump the first 16 values of a tensor
gguf-tools inspect-tensor models/phi-2.Q8_0.gguf token_embd.weight 16

# Compare two checkpoints (e.g. a base vs. a fine-tune)
gguf-tools compare mistral-7b.Q8_0.gguf mistral-7b-instruct.Q8_0.gguf

# Pick one expert per layer out of Mixtral 8x7B
gguf-tools split-mixtral 65230776370407150546470161412165 mixtral.gguf out.gguf
```

Global flags:

- `--verbose` — print full arrays in `show` (e.g. the tokenizer vocab) instead of truncating after 30 items.
- `--diffable` — omit per-tensor file offsets and byte sizes in `show`, so the output of two related files is easier to diff.

## Library

The crate is published as `gguflib`:

```rust
use gguflib::{Reader, dequant::tensor_to_float, types::TensorType};

let mut r = Reader::open("model.gguf")?;
while let Some(k) = r.next_key() {
    let vt = k.value_type;
    println!("{}", std::str::from_utf8(k.name).unwrap_or(""));
    r.skip_value(vt);
}
while let Some(t) = r.next_tensor() {
    if let Some(ty) = TensorType::from_u32(t.type_id) {
        let _floats = tensor_to_float(ty, t.weights, t.num_weights);
    }
}
```

Modules:

| Module              | Purpose                                                                 |
|---------------------|-------------------------------------------------------------------------|
| `gguflib::reader`   | `Reader` (mmap-backed parser), key/tensor iteration, value formatting    |
| `gguflib::writer`   | `Writer` (append-only) for building new GGUF files                       |
| `gguflib::types`    | GGUF enums and the per-type block size table (`TENSOR_TYPE_FEATURES`)    |
| `gguflib::half`     | IEEE 754 `fp16` and `bf16` ↔ `f32` conversions                           |
| `gguflib::dequant`  | Dequantization to `Vec<f32>` / `Vec<u16>` (`f16` / `bf16`)               |

## Cross-checking against the C original

The Rust port was verified by generating a synthetic GGUF file (string / `uint32` / `float32` / `bool` / string-array / int32-array key-values, plus an `F32` tensor and a `Q8_0` tensor) and diffing every subcommand byte-for-byte against the upstream C binary:

- `show`, `show --verbose`, `show --diffable` → identical
- `inspect-tensor` for `F32` and `Q8_0` (full + truncated) → identical
- `compare self self` → identical (`0.000000%`)

## Status / limitations

- Same dequantization coverage as the C original (no `Q3_K`, `Q5_*`, `Q8_1`, `IQ*`, integer, or `F64`).
- `split-mixtral` is intentionally an experimental demo of the writer API; the resulting model is not expected to be useful — see the upstream README for context.

## License

MIT, matching the [upstream project](https://github.com/antirez/gguf-tools/blob/main/LICENSE).
