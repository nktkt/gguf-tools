//! gguf-tools CLI: `show`, `inspect-tensor`, `compare`, `split-mixtral`.

use std::process::ExitCode;

use gguflib::dequant::tensor_to_float;
use gguflib::reader::{format_value, Reader};
use gguflib::types::{alignment_padding, tensor_type_name, value_type_name, TensorType};
use gguflib::writer::{Writer, GGUF_NONE};

#[derive(Default, Clone, Copy)]
struct Options {
    verbose: bool,
    diffable: bool,
}

fn usage(prog: &str) -> ! {
    eprintln!(
        "Usage: {prog} <subcommand> [arguments...] [options...]
Subcommands:
  show <filename> -- show GGUF model keys and tensors.
  inspect-tensor <filename> <tensor-name> [count] -- show tensor weights.
  compare <file1> <file2> -- avg weights diff for matching tensor names.
  split-mixtral <ids...> mixtral.gguf out.gguf -- extract expert.
Options:
  --verbose       :With 'show', print full arrays (e.g. token lists)
  --diffable      :Don't show tensor file offsets and sizes
Example:
  split-mixtral 65230776370407150546470161412165 mixtral.gguf out.gguf"
    );
    std::process::exit(1);
}

/* ============================== show ============================== */

fn cmd_show(filename: &str, opt: Options) -> std::io::Result<()> {
    let mut r = Reader::open(filename)?;

    println!(
        "{} (ver {}): {} key-value pairs, {} tensors",
        filename, r.header.version, r.header.metadata_kv_count, r.header.tensor_count
    );

    // Borrow checker dance: we want to print each key+value while still being
    // able to advance the parser. Collect (name_off, name_end, value_type,
    // value_off) for each key first, then walk again.
    //
    // Cleaner: just print as we go, using `format_value` which only reads from
    // the data slice (no &mut borrow), and then ask the parser to skip the value.
    let data_ptr = r.data().as_ptr();
    let data_len = r.data().len();

    while let Some(k) = r.next_key() {
        // SAFETY: data() returns a slice borrowed from self.map which lives as
        // long as the Reader. Re-borrowing via a raw pointer here avoids the
        // double-borrow with `r.skip_value()` below.
        let data: &[u8] = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };
        let name = std::str::from_utf8(k.name).unwrap_or("<invalid utf8>");
        let formatted = format_value(data, k.value_off, k.value_type, opt.verbose);
        println!(
            "{}: [{}] {}",
            name,
            value_type_name(k.value_type),
            formatted
        );

        let vt = k.value_type;
        r.skip_value(vt);
    }

    let mut params: u64 = 0;
    while let Some(t) = r.next_tensor() {
        let name = std::str::from_utf8(t.name).unwrap_or("<invalid utf8>");
        let type_name = tensor_type_name(t.type_id);
        print!("{} tensor {}", type_name, name);
        if !opt.diffable {
            print!(" @{}", t.offset);
        }
        print!(", {} weights, dims ", t.num_weights);
        for j in 0..t.ndim as usize {
            print!("{}{}", if j == 0 { "[" } else { "," }, t.dim[j]);
        }
        print!("]");
        if !opt.diffable {
            print!(", {} bytes", t.bsize);
        }
        println!();
        params += t.num_weights;
    }
    println!(
        "gguf-tools.info.parameters: {:.02}B",
        params as f64 / 1_000_000_000.0
    );
    Ok(())
}

/* ========================== inspect-tensor ========================== */

struct TensorSnapshot {
    type_enum: TensorType,
    weights: Vec<u8>,
    num_weights: u64,
    ndim: u32,
    dim: [u64; gguflib::TENSOR_MAX_DIM],
}

fn cmd_inspect_tensor(filename: &str, tname: &str, count: u64) -> std::io::Result<()> {
    let mut r = Reader::open(filename)?;
    r.skip_kv_section();

    let mut found: Option<TensorSnapshot> = None;
    while let Some(t) = r.next_tensor() {
        if t.name == tname.as_bytes() {
            let type_enum = match t.type_enum() {
                Some(x) => x,
                None => {
                    eprintln!("Unsupported tensor type id {}", t.type_id);
                    std::process::exit(1);
                }
            };
            found = Some(TensorSnapshot {
                type_enum,
                weights: t.weights.to_vec(),
                num_weights: t.num_weights,
                ndim: t.ndim,
                dim: t.dim,
            });
            break;
        }
    }

    let TensorSnapshot {
        type_enum,
        weights,
        num_weights,
        ndim,
        dim,
    } = match found {
        Some(v) => v,
        None => {
            eprintln!("A tensor with the specified name was not found");
            std::process::exit(1);
        }
    };

    let floats = match tensor_to_float(type_enum, &weights, num_weights) {
        Some(f) => f,
        None => {
            eprintln!(
                "Unsupported tensor type: {}",
                tensor_type_name(type_enum as u32)
            );
            std::process::exit(1);
        }
    };

    // Compute strides exactly the way the C version does (note: the row-major
    // formula in the C source uses dim[ndim - 2 - j], which we mirror).
    let ndim_usize = ndim as usize;
    let mut strides = [0u64; gguflib::TENSOR_MAX_DIM];
    strides[ndim_usize - 1] = 1;
    if ndim_usize >= 2 {
        for j in (0..ndim_usize - 1).rev() {
            // C: strides[j] = tensor.dim[tensor.ndim - 2 - j] * strides[j + 1];
            let from_dim = dim[ndim_usize - 2 - j];
            strides[j] = from_dim * strides[j + 1];
        }
    }

    let ident: usize = 4;
    let mut j: u64 = 0;
    let mut broke = true;
    let limit = if count == 0 { num_weights } else { count };
    while j < num_weights {
        let last = j + 1 == num_weights;
        for k in 0..ndim as i64 - 1 {
            if strides[k as usize] != 0 && j.is_multiple_of(strides[k as usize]) {
                println!("{:>width$}", "[", width = (k as usize) * ident + 1);
            }
        }
        if broke {
            print!("{:width$}", "", width = ndim_usize * ident);
        }
        print!("{:.6}{}", floats[j as usize], if last { "" } else { ", " });
        broke = false;
        j += 1;
        for k in (0..ndim as i64 - 1).rev() {
            if strides[k as usize] != 0 && j.is_multiple_of(strides[k as usize]) {
                if !broke {
                    broke = true;
                    println!();
                }
                println!(
                    "{:>width$}{}",
                    "]",
                    if last { "" } else { "," },
                    width = (k as usize) * ident + 1
                );
            }
        }
        if !broke && j.is_multiple_of(4) {
            broke = true;
            println!();
        }
        if j == limit {
            break;
        }
    }
    if !broke {
        println!();
    }
    Ok(())
}

/* ============================ compare ============================ */

fn tensors_avg_diff(
    t1_type: TensorType,
    t1_weights: &[u8],
    t1_num: u64,
    t2_type: TensorType,
    t2_weights: &[u8],
    t2_num: u64,
) -> Option<f64> {
    let w1 = tensor_to_float(t1_type, t1_weights, t1_num)?;
    let w2 = tensor_to_float(t2_type, t2_weights, t2_num)?;
    let mut tot_mag: f64 = 0.0;
    for j in 0..t1_num as usize {
        tot_mag += (w1[j].abs() as f64) + (w2[j].abs() as f64);
    }
    let avg_mag = tot_mag / (t1_num as f64 * 2.0);
    let mut tot_diff: f64 = 0.0;
    for j in 0..t1_num as usize {
        tot_diff += (w1[j] - w2[j]).abs() as f64;
    }
    let avg_diff = tot_diff / t1_num as f64;
    Some(avg_diff / avg_mag * 75.0)
}

fn cmd_compare(file1: &str, file2: &str) -> std::io::Result<()> {
    let mut r1 = Reader::open(file1)?;
    let mut r2 = Reader::open(file2)?;

    r1.skip_kv_section();

    while let Some(t1) = r1.next_tensor() {
        // Snapshot t1 fields we need; we'll reopen r2 to search by name.
        let t1_name: Vec<u8> = t1.name.to_vec();
        let t1_type_id = t1.type_id;
        let t1_num = t1.num_weights;
        let t1_weights: Vec<u8> = t1.weights.to_vec();

        r2.rewind();
        r2.skip_kv_section();
        while let Some(t2) = r2.next_tensor() {
            if t2.name == t1_name.as_slice() {
                let name = std::str::from_utf8(&t1_name).unwrap_or("<invalid utf8>");
                print!("[{}]: ", name);
                use std::io::Write as _;
                std::io::stdout().flush().ok();
                if t1_num != t2.num_weights {
                    println!("size mismatch");
                } else {
                    let t1_enum = match TensorType::from_u32(t1_type_id) {
                        Some(x) => x,
                        None => {
                            println!("unsupported tensor type id {}", t1_type_id);
                            break;
                        }
                    };
                    let t2_enum = match t2.type_enum() {
                        Some(x) => x,
                        None => {
                            println!("unsupported tensor type id {}", t2.type_id);
                            break;
                        }
                    };
                    let t2_weights = t2.weights;
                    let t2_num = t2.num_weights;
                    match tensors_avg_diff(
                        t1_enum,
                        &t1_weights,
                        t1_num,
                        t2_enum,
                        t2_weights,
                        t2_num,
                    ) {
                        Some(diff) => println!("avg weights difference: {:.6}%", diff),
                        None => println!("dequantization function missing..."),
                    }
                }
                break;
            }
        }
    }
    Ok(())
}

/* ========================== split-mixtral ========================== */

#[derive(Clone)]
struct TensorToCopy {
    dest_name: Vec<u8>,
    src_offset: u64,
    bsize: u64,
    ndim: u32,
    dim: [u64; gguflib::TENSOR_MAX_DIM],
    type_id: u32,
}

fn cmd_split_mixtral(experts: &[i32; 32], src: &str, out: &str) -> std::io::Result<()> {
    let mut mixtral = Reader::open(src)?;
    let mut output = Writer::create(out, GGUF_NONE)?;

    // Snapshot mixtral data pointer for copying raw key-value blobs out.
    let mixtral_data_ptr = mixtral.data().as_ptr();
    let mixtral_data_len = mixtral.data().len();

    // Copy KV pairs, skipping any whose key name contains "llama.expert_".
    while let Some(k) = mixtral.next_key() {
        let name_owned: Vec<u8> = k.name.to_vec();
        let skip = contains(&name_owned, b"llama.expert_");
        let vt = k.value_type;
        let (val_start, val_end) = mixtral.consume_value(vt);
        if !skip {
            // SAFETY: the slice lives as long as `mixtral` which we still hold.
            let data: &[u8] =
                unsafe { std::slice::from_raw_parts(mixtral_data_ptr, mixtral_data_len) };
            let value_bytes = &data[val_start..val_end];
            println!("Copying {}", String::from_utf8_lossy(&name_owned));
            output.append_kv(&name_owned, vt, value_bytes)?;
        }
    }

    // Walk tensors and select the ones we want, rewriting expert-specific
    // names to drop the ".<id>" infix.
    let mut tensors: Vec<TensorToCopy> = Vec::new();
    while let Some(t) = mixtral.next_tensor() {
        let mut name: Vec<u8> = t.name.to_vec();
        let is_ffn = contains(&name, b".ffn_") && !contains(&name, b".ffn_norm");
        if is_ffn {
            assert!(name.starts_with(b"blk."));
            // Find the '.' after "blk.<num>"
            let after_blk = 4;
            let dot_after_num = name[after_blk..]
                .iter()
                .position(|&c| c == b'.')
                .expect("block delimiter")
                + after_blk;
            let block: i32 = std::str::from_utf8(&name[after_blk..dot_after_num])
                .unwrap()
                .parse()
                .expect("block index parses");
            assert!((0..32).contains(&block));
            let expert_id = experts[block as usize];
            let needle = format!(".{}.weight", expert_id);
            let match_pos = find_subslice(&name, needle.as_bytes());
            let match_pos = match match_pos {
                Some(p) => p,
                None => {
                    println!("Skipping tensor {}", String::from_utf8_lossy(&name));
                    continue;
                }
            };
            // Remove the ".<id>" prefix from match_pos: drain name[match_pos..match_pos+2].
            name.drain(match_pos..match_pos + 2);
        }

        tensors.push(TensorToCopy {
            dest_name: name,
            src_offset: t.offset,
            bsize: t.bsize,
            ndim: t.ndim,
            dim: t.dim,
            type_id: t.type_id,
        });
    }

    // Now write tensor info with proper destination offsets (relative to
    // the tensor data section).
    let mut tensor_off: u64 = 0;
    for t in tensors.iter_mut() {
        tensor_off += alignment_padding(mixtral.alignment, tensor_off);
        output.append_tensor_info(
            &t.dest_name,
            &t.dim[..t.ndim as usize],
            t.type_id,
            tensor_off,
        )?;
        tensor_off += t.bsize;
    }
    println!(
        "Output file: after writing tensors info, file size is: {}",
        output.size
    );

    // Finally, copy tensor data.
    let mixtral_data: &[u8] =
        unsafe { std::slice::from_raw_parts(mixtral_data_ptr, mixtral_data_len) };
    for t in tensors.iter() {
        println!("Writing tensor {}", String::from_utf8_lossy(&t.dest_name));
        let start = t.src_offset as usize;
        let end = start + t.bsize as usize;
        output.append_tensor_data(&mixtral_data[start..end])?;
    }
    Ok(())
}

/* ============================ helpers ============================ */

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_subslice(haystack, needle).is_some()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if haystack.len() < needle.len() {
        return None;
    }
    for i in 0..=haystack.len() - needle.len() {
        if &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
    }
    None
}

/* ============================== main ============================== */

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.len() < 3 {
        usage(&raw_args[0]);
    }

    let mut opt = Options::default();
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    args.push(raw_args[0].clone());
    for a in &raw_args[1..] {
        match a.as_str() {
            "--verbose" => opt.verbose = true,
            "--diffable" => opt.diffable = true,
            _ => args.push(a.clone()),
        }
    }

    let prog = args[0].clone();
    let result: std::io::Result<()> = match (args.get(1).map(String::as_str), args.len()) {
        (Some("show"), 3) => cmd_show(&args[2], opt),
        (Some("compare"), 4) => cmd_compare(&args[2], &args[3]),
        (Some("inspect-tensor"), 4) => cmd_inspect_tensor(&args[2], &args[3], 0),
        (Some("inspect-tensor"), 5) => {
            let n: u64 = args[4].parse().unwrap_or(0);
            cmd_inspect_tensor(&args[2], &args[3], n)
        }
        (Some("split-mixtral"), 5) => {
            let mut experts = [0i32; 32];
            let bytes = args[2].as_bytes();
            for j in 0..32 {
                if j < bytes.len() {
                    let d = bytes[j] as i32 - b'0' as i32;
                    if !(0..=7).contains(&d) {
                        eprintln!("Invalid expert ID: {}", d);
                        return ExitCode::from(1);
                    }
                    experts[j] = d;
                } else {
                    experts[j] = if j > 1 { experts[j - 1] } else { 0 };
                }
            }
            cmd_split_mixtral(&experts, &args[3], &args[4])
        }
        _ => usage(&prog),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e);
            ExitCode::from(1)
        }
    }
}
