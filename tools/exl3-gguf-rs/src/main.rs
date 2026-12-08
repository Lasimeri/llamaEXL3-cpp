use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

// GGML tensor type IDs matching ggml/include/ggml.h
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_BF16: u32 = 30;
const GGML_TYPE_EXL3_2: u32 = 51;
const GGML_TYPE_EXL3_MCG_2: u32 = 60;

// GGUF value type IDs
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

const GGUF_ALIGNMENT: u64 = 32;
const MCG_MULT: u32 = 0xCBAC1FED;

#[derive(Clone, Debug)]
struct StEntry {
    shard_idx: usize,
    _dtype: String,
    shape: Vec<usize>,
    abs_offset: u64,
    byte_len: u64,
}

struct StIndex {
    shards: Vec<PathBuf>,
    map: HashMap<String, StEntry>,
}

impl StIndex {
    fn open_dir(dir: &Path) -> io::Result<Self> {
        let mut shards: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no .safetensors shards found"));
        }
        let mut map = HashMap::with_capacity(131072);
        for (idx, path) in shards.iter().enumerate() {
            let mut f = File::open(path)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hlen = u64::from_le_bytes(len_buf);
            let mut hdr = vec![0u8; hlen as usize];
            f.read_exact(&mut hdr)?;
            let s = String::from_utf8(hdr)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            parse_st_header(&s, idx, 8 + hlen, &mut map)?;
        }
        Ok(Self { shards, map })
    }

    fn read_bytes(&self, key: &str, handles: &mut [Option<File>]) -> io::Result<Vec<u8>> {
        let e = self.map.get(key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing safetensors key: {key}"))
        })?;
        let f = match &mut handles[e.shard_idx] {
            Some(f) => f,
            slot => {
                *slot = Some(File::open(&self.shards[e.shard_idx])?);
                slot.as_mut().unwrap()
            }
        };
        f.seek(SeekFrom::Start(e.abs_offset))?;
        let mut buf = vec![0u8; e.byte_len as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn entry(&self, key: &str) -> io::Result<&StEntry> {
        self.map.get(key).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing safetensors key: {key}"))
        })
    }
}

fn parse_st_header(s: &str, shard_idx: usize, data_base: u64, map: &mut HashMap<String, StEntry>) -> io::Result<()> {
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let skip_ws = |i: &mut usize| {
        while *i < n && matches!(bytes[*i], b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
    };
    let read_str = |i: &mut usize| -> io::Result<String> {
        skip_ws(i);
        if *i >= n || bytes[*i] != b'"' {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected '\"'"));
        }
        *i += 1;
        let start = *i;
        let mut out = Vec::new();
        while *i < n {
            let b = bytes[*i];
            if b == b'\\' {
                *i += 1;
                if *i < n { out.push(bytes[*i]); *i += 1; }
            } else if b == b'"' {
                *i += 1;
                return Ok(String::from_utf8_lossy(&out).into_owned());
            } else {
                out.push(b);
                *i += 1;
            }
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, format!("unterminated string at {start}")))
    };
    let read_u64 = |i: &mut usize| -> io::Result<u64> {
        skip_ws(i);
        let start = *i;
        while *i < n && bytes[*i].is_ascii_digit() { *i += 1; }
        std::str::from_utf8(&bytes[start..*i])
            .ok()
            .and_then(|t| t.parse::<u64>().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expected u64"))
    };
    let skip_value = |i: &mut usize| -> io::Result<()> {
        skip_ws(i);
        if *i >= n { return Err(io::Error::new(io::ErrorKind::InvalidData, "eof")); }
        match bytes[*i] {
            b'{' => {
                let mut depth = 0usize;
                let mut in_str = false;
                while *i < n {
                    let b = bytes[*i];
                    if in_str {
                        if b == b'\\' { *i += 2; continue; }
                        if b == b'"' { in_str = false; }
                    } else {
                        if b == b'"' { in_str = true; }
                        else if b == b'{' { depth += 1; }
                        else if b == b'}' { depth -= 1; *i += 1; if depth == 0 { return Ok(()); } continue; }
                    }
                    *i += 1;
                }
                Err(io::Error::new(io::ErrorKind::InvalidData, "unclosed object"))
            }
            b'[' => {
                let mut depth = 0usize;
                while *i < n {
                    if bytes[*i] == b'[' { depth += 1; }
                    else if bytes[*i] == b']' { depth -= 1; *i += 1; if depth == 0 { return Ok(()); } continue; }
                    *i += 1;
                }
                Err(io::Error::new(io::ErrorKind::InvalidData, "unclosed array"))
            }
            b'"' => { let _ = read_str(i)?; Ok(()) }
            _ => {
                while *i < n && !matches!(bytes[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') { *i += 1; }
                Ok(())
            }
        }
    };

    skip_ws(&mut i);
    if i >= n || bytes[i] != b'{' { return Err(io::Error::new(io::ErrorKind::InvalidData, "expected '{'")); }
    i += 1;
    loop {
        skip_ws(&mut i);
        if i < n && bytes[i] == b'}' { break; }
        let key = read_str(&mut i)?;
        skip_ws(&mut i);
        if i >= n || bytes[i] != b':' { return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ':'")); }
        i += 1;
        if key == "__metadata__" {
            skip_value(&mut i)?;
        } else {
            skip_ws(&mut i);
            if i >= n || bytes[i] != b'{' { return Err(io::Error::new(io::ErrorKind::InvalidData, "expected entry '{'")); }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut off0 = 0u64;
            let mut off1 = 0u64;
            loop {
                skip_ws(&mut i);
                if i < n && bytes[i] == b'}' { i += 1; break; }
                let field = read_str(&mut i)?;
                skip_ws(&mut i);
                i += 1; // ':'
                match field.as_str() {
                    "dtype" => { dtype = read_str(&mut i)?; }
                    "shape" => {
                        skip_ws(&mut i);
                        i += 1; // '['
                        loop {
                            skip_ws(&mut i);
                            if i < n && bytes[i] == b']' { i += 1; break; }
                            shape.push(read_u64(&mut i)? as usize);
                            skip_ws(&mut i);
                            if i < n && bytes[i] == b',' { i += 1; }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(&mut i);
                        i += 1; // '['
                        off0 = read_u64(&mut i)?;
                        skip_ws(&mut i);
                        if i < n && bytes[i] == b',' { i += 1; }
                        off1 = read_u64(&mut i)?;
                        skip_ws(&mut i);
                        if i < n && bytes[i] == b']' { i += 1; }
                    }
                    _ => { skip_value(&mut i)?; }
                }
                skip_ws(&mut i);
                if i < n && bytes[i] == b',' { i += 1; }
            }
            map.insert(key, StEntry {
                shard_idx,
                _dtype: dtype,
                shape,
                abs_offset: data_base + off0,
                byte_len: off1 - off0,
            });
        }
        skip_ws(&mut i);
        if i < n && bytes[i] == b',' { i += 1; }
    }
    Ok(())
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let mut e = ((h >> 10) & 0x1f) as u32;
    let mut m = (h & 0x03ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            e = 1;
            while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
            m &= 0x03ff;
            s | ((e + 112) << 23) | (m << 13)
        }
    } else if e == 31 {
        s | 0x7f800000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn bytes_bf16_to_f32(raw: &[u8]) -> Vec<f32> {
    assert!(raw.len() % 2 == 0);
    raw.chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn bytes_f16_to_f32(raw: &[u8]) -> Vec<f32> {
    assert!(raw.len() % 2 == 0);
    raw.chunks_exact(2)
        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

// V-head reorder for Qwen4 GDN: [16 k-heads, 2 v-per-k, chunk] -> [2 v-per-k, 16 k-heads, chunk]
// out_head = g * 16 + k  reads  in_head = k * 2 + g  (g in 0..2, k in 0..16)
fn permute_v_heads_chunks(src: &[u8], chunk_bytes: usize) -> Vec<u8> {
    assert_eq!(src.len(), 32 * chunk_bytes);
    let mut dst = vec![0u8; src.len()];
    for g in 0..2usize {
        for k in 0..16usize {
            let dst_h = g * 16 + k;
            let src_h = k * 2 + g;
            dst[dst_h * chunk_bytes..(dst_h + 1) * chunk_bytes]
                .copy_from_slice(&src[src_h * chunk_bytes..(src_h + 1) * chunk_bytes]);
        }
    }
    dst
}

// Raw GGUF KV preservation from verified template GGUF
struct RawKv {
    key: String,
    vtype: u32,
    payload: Vec<u8>,
}

fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b))
}
fn read_u64_le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b))
}
fn read_gguf_str<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u64_le(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
fn read_raw_val<R: Read>(r: &mut R, vtype: u32, out: &mut Vec<u8>) -> io::Result<()> {
    match vtype {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => {
            let mut b = [0u8; 1]; r.read_exact(&mut b)?; out.extend_from_slice(&b);
        }
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => {
            let mut b = [0u8; 2]; r.read_exact(&mut b)?; out.extend_from_slice(&b);
        }
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => {
            let mut b = [0u8; 4]; r.read_exact(&mut b)?; out.extend_from_slice(&b);
        }
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => {
            let mut b = [0u8; 8]; r.read_exact(&mut b)?; out.extend_from_slice(&b);
        }
        GGUF_TYPE_STRING => {
            let len = read_u64_le(r)?;
            out.extend_from_slice(&len.to_le_bytes());
            let old = out.len();
            out.resize(old + len as usize, 0);
            r.read_exact(&mut out[old..])?;
        }
        GGUF_TYPE_ARRAY => {
            let et = read_u32_le(r)?;
            let len = read_u64_le(r)?;
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            for _ in 0..len {
                read_raw_val(r, et, out)?;
            }
        }
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("bad gguf type {vtype}"))),
    }
    Ok(())
}

fn load_template_kvs(path: &Path, drop_mtp: bool, model_name: &str) -> io::Result<Vec<RawKv>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "template is not GGUF"));
    }
    let _ver = read_u32_le(&mut r)?;
    let _nt = read_u64_le(&mut r)?;
    let nkv = read_u64_le(&mut r)?;
    let mut kvs = Vec::with_capacity(nkv as usize + 4);
    for _ in 0..nkv {
        let key = read_gguf_str(&mut r)?;
        let vtype = read_u32_le(&mut r)?;
        let mut payload = Vec::new();
        read_raw_val(&mut r, vtype, &mut payload)?;
        if key.starts_with("split.") {
            continue;
        }
        if key == "general.file_type" {
            payload = 60u32.to_le_bytes().to_vec(); // LLAMA_FTYPE_MOSTLY_EXL3_MCG
        } else if key == "general.name" {
            let mut p = Vec::new();
            p.extend_from_slice(&(model_name.len() as u64).to_le_bytes());
            p.extend_from_slice(model_name.as_bytes());
            payload = p;
        } else if drop_mtp && key == "qwen4exp.block_count" {
            payload = 40u32.to_le_bytes().to_vec();
        } else if drop_mtp && key == "qwen4exp.nextn_predict_layers" {
            payload = 0u32.to_le_bytes().to_vec();
        } else if drop_mtp && key == "qwen4exp.attention.recurrent_layers" {
            // Array of bool (1 byte each): truncate 41 -> 40
            let et = u32::from_le_bytes(payload[0..4].try_into().unwrap());
            assert_eq!(et, GGUF_TYPE_BOOL);
            let mut p = Vec::with_capacity(12 + 40);
            p.extend_from_slice(&et.to_le_bytes());
            p.extend_from_slice(&40u64.to_le_bytes());
            p.extend_from_slice(&payload[12..12 + 40]);
            payload = p;
        } else if drop_mtp && key == "qwen4exp.attention.compress_ratios" {
            // Array of i32 (4 bytes each): truncate 41 -> 40
            let et = u32::from_le_bytes(payload[0..4].try_into().unwrap());
            let mut p = Vec::with_capacity(12 + 40 * 4);
            p.extend_from_slice(&et.to_le_bytes());
            p.extend_from_slice(&40u64.to_le_bytes());
            p.extend_from_slice(&payload[12..12 + 40 * 4]);
            payload = p;
        }
        kvs.push(RawKv { key, vtype, payload });
    }
    // Append EXL3 provenance metadata
    let push_str = |kvs: &mut Vec<RawKv>, k: &str, v: &str| {
        let mut p = Vec::new();
        p.extend_from_slice(&(v.len() as u64).to_le_bytes());
        p.extend_from_slice(v.as_bytes());
        kvs.push(RawKv { key: k.to_string(), vtype: GGUF_TYPE_STRING, payload: p });
    };
    let push_u32 = |kvs: &mut Vec<RawKv>, k: &str, v: u32| {
        kvs.push(RawKv { key: k.to_string(), vtype: GGUF_TYPE_UINT32, payload: v.to_le_bytes().to_vec() });
    };
    push_str(&mut kvs, "qwen4exp.exl3.codebook", "mcg");
    push_u32(&mut kvs, "qwen4exp.exl3.mcg_multiplier", MCG_MULT);
    push_u32(&mut kvs, "qwen4exp.exl3.hadamard_block", 128);
    push_u32(&mut kvs, "qwen4exp.exl3.version", 1);
    Ok(kvs)
}

enum TensorSpec {
    // Raw copy (BF16)
    CopyBf16 { st_key: String },
    // BF16 -> F32 with optional +1.0
    Bf16ToF32 { st_key: String, add_one: bool },
    // GDN A_log: BF16 [32] -> V-reorder + (-exp(x)) -> F32 [32]
    GdnALog { st_key: String },
    // GDN dt_bias: BF16 [32] -> V-reorder -> F32 [32]
    GdnDtBias { st_key: String },
    // GDN conv1d: BF16 [8192,1,4] -> V-reorder channels 4096..8192 -> F32 [4,8192]
    GdnConv1d { st_key: String },
    // GDN in_proj_a / in_proj_b: BF16 [32,2048] -> V-reorder rows -> BF16 [2048,32]
    GdnGateProj { st_key: String },
    // Standard 2D EXL3 trellis (no reorder)
    Exl3Trellis2d { st_prefix: String },
    // Standard 2D EXL3 suh/svh (F16 -> F32)
    Exl3SideF32 { st_key: String },
    // GDN in_proj_qkv trellis: V-reorder N=4096..8192 (ni=256..511, 32 blocks of 8 tiles)
    Exl3GdnQkvTrellis { st_prefix: String, kt: usize, nt: usize, bits: usize },
    Exl3GdnQkvSvhF32 { st_key: String },
    // GDN in_proj_z trellis: V-reorder N=0..4096 (ni=0..255, 32 blocks of 8 tiles)
    Exl3GdnZTrellis { st_prefix: String, kt: usize, nt: usize, bits: usize },
    Exl3GdnZSvhF32 { st_key: String },
    // GDN out_proj trellis: V-reorder K=0..4096 (ki=0..255, 32 blocks of 8 k-tile rows)
    Exl3GdnOutTrellis { st_prefix: String, nt: usize, bits: usize },
    Exl3GdnOutSuhF32 { st_key: String },
    // Indexer index_qk_proj [2048,640] split along N into q_proj [2048,512] (ni=0..32) and k_proj [2048,128] (ni=32..40)
    Exl3SliceNTrellis { st_prefix: String, kt: usize, nt_src: usize, ni_start: usize, ni_count: usize, bits: usize },
    Exl3SliceSvhF32 { st_key: String, n_start: usize, n_count: usize },
    // Stacked 3D MoE experts [K, N, 256] (EXL3 trellis) and 2D [K/N, 256] (F16 side)
    Exl3ExpertsTrellis { layer: usize, proj: &'static str, n_exp: usize },
    Exl3ExpertsSideF16 { layer: usize, proj: &'static str, side: &'static str, n_exp: usize },
    // Shared 128x128 Sylvester Hadamard / sqrt(128) F32
    Had128,
}

struct OutputTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    byte_len: u64,
    offset: u64,
    spec: TensorSpec,
}

fn exl3_ggml_type(is_mcg: bool, bits: usize) -> u32 {
    assert!((2..=8).contains(&bits), "unsupported EXL3 bitrate {bits}");
    (if is_mcg { GGML_TYPE_EXL3_MCG_2 } else { GGML_TYPE_EXL3_2 }) + (bits as u32 - 2)
}

fn inspect_exl3_prefix(st: &StIndex, prefix: &str, handles: &mut [Option<File>]) -> io::Result<(usize, usize, usize, bool)> {
    let tr_key = format!("{prefix}.trellis");
    let e = st.entry(&tr_key)?;
    assert_eq!(e.shape.len(), 3, "expected 3D trellis for {tr_key}, got {:?}", e.shape);
    let kt = e.shape[0];
    let nt = e.shape[1];
    let w16 = e.shape[2];
    assert_eq!(w16 % 16, 0);
    let bits = w16 / 16;
    let k = kt * 16;
    let n = nt * 16;
    assert_eq!(k % 128, 0, "K not 128-aligned for {prefix}: {k}");
    assert_eq!(n % 128, 0, "N not 128-aligned for {prefix}: {n}");
    assert_eq!(e.byte_len as usize, kt * nt * 32 * bits);
    let mcg_key = format!("{prefix}.mcg");
    let is_mcg = if st.map.contains_key(&mcg_key) {
        let mb = st.read_bytes(&mcg_key, handles)?;
        assert_eq!(mb.len(), 4);
        let mult = u32::from_le_bytes(mb.try_into().unwrap());
        assert_eq!(mult, MCG_MULT, "unexpected MCG multiplier 0x{mult:08x} for {prefix}");
        true
    } else {
        false
    };
    Ok((k, n, bits, is_mcg))
}

fn push_exl3_2d(
    outs: &mut Vec<OutputTensor>,
    st: &StIndex,
    handles: &mut [Option<File>],
    st_prefix: String,
    gguf_base: String,
) -> io::Result<()> {
    let (k, n, bits, is_mcg) = inspect_exl3_prefix(st, &st_prefix, handles)?;
    let byte_len = ((k / 16) * (n / 16) * 32 * bits) as u64;
    outs.push(OutputTensor {
        name: format!("{gguf_base}.weight"),
        dims: vec![k as u64, n as u64],
        ggml_type: exl3_ggml_type(is_mcg, bits),
        byte_len,
        offset: 0,
        spec: TensorSpec::Exl3Trellis2d { st_prefix: st_prefix.clone() },
    });
    outs.push(OutputTensor {
        name: format!("{gguf_base}.suh"),
        dims: vec![k as u64],
        ggml_type: GGML_TYPE_F32,
        byte_len: (k * 4) as u64,
        offset: 0,
        spec: TensorSpec::Exl3SideF32 { st_key: format!("{st_prefix}.suh") },
    });
    outs.push(OutputTensor {
        name: format!("{gguf_base}.svh"),
        dims: vec![n as u64],
        ggml_type: GGML_TYPE_F32,
        byte_len: (n * 4) as u64,
        offset: 0,
        spec: TensorSpec::Exl3SideF32 { st_key: format!("{st_prefix}.svh") },
    });
    Ok(())
}

fn build_had128_bytes() -> Vec<u8> {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut out = Vec::with_capacity(128 * 128 * 4);
    for r in 0..128u32 {
        for c in 0..128u32 {
            let sign = if ((r & c).count_ones() & 1) == 0 { 1.0f32 } else { -1.0f32 };
            out.extend_from_slice(&(sign * scale).to_le_bytes());
        }
    }
    out
}

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn pad_to(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: exl3-gguf-rs <exl3_st_dir> <template_bf16_gguf> <output.EXL3GGUF>");
        std::process::exit(2);
    }
    let st_dir = PathBuf::from(&args[1]);
    let tpl_gguf = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);

    eprintln!("[exl3-gguf-rs] Indexing safetensors in {} ...", st_dir.display());
    let st = StIndex::open_dir(&st_dir)?;
    eprintln!("[exl3-gguf-rs] Indexed {} shards, {} tensors", st.shards.len(), st.map.len());
    let mut handles: Vec<Option<File>> = (0..st.shards.len()).map(|_| None).collect();

    let model_name = out_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Qwen4-35B-A3B-EXL3-4bpw");
    let kvs = load_template_kvs(&tpl_gguf, true, model_name)?;
    eprintln!("[exl3-gguf-rs] Loaded {} metadata KVs from template (MTP dropped -> 40 trunk layers)", kvs.len());

    let mut outs: Vec<OutputTensor> = Vec::with_capacity(1200);

    // 1. Top-level weights
    {
        let e = st.entry("model.language_model.embed_tokens.weight")?;
        outs.push(OutputTensor {
            name: "token_embd.weight".into(),
            dims: vec![e.shape[1] as u64, e.shape[0] as u64],
            ggml_type: GGML_TYPE_BF16,
            byte_len: e.byte_len,
            offset: 0,
            spec: TensorSpec::CopyBf16 { st_key: "model.language_model.embed_tokens.weight".into() },
        });
        let n_hc = st.entry("model.language_model.hyper_connection_mixer.hc_norm.weight")?.shape[0];
        outs.push(OutputTensor {
            name: "output_hc_norm.weight".into(),
            dims: vec![n_hc as u64],
            ggml_type: GGML_TYPE_F32,
            byte_len: (n_hc * 4) as u64,
            offset: 0,
            spec: TensorSpec::Bf16ToF32 {
                st_key: "model.language_model.hyper_connection_mixer.hc_norm.weight".into(),
                add_one: true,
            },
        });
        let e_down = st.entry("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")?;
        outs.push(OutputTensor {
            name: "output_hc_down.weight".into(),
            dims: vec![e_down.shape[1] as u64, e_down.shape[0] as u64],
            ggml_type: GGML_TYPE_BF16,
            byte_len: e_down.byte_len,
            offset: 0,
            spec: TensorSpec::CopyBf16 { st_key: "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into() },
        });
        let e_up = st.entry("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")?;
        outs.push(OutputTensor {
            name: "output_hc_up.weight".into(),
            dims: vec![e_up.shape[1] as u64, e_up.shape[0] as u64],
            ggml_type: GGML_TYPE_BF16,
            byte_len: e_up.byte_len,
            offset: 0,
            spec: TensorSpec::CopyBf16 { st_key: "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into() },
        });
        push_exl3_2d(&mut outs, &st, &mut handles, "lm_head".into(), "output".into())?;
        outs.push(OutputTensor {
            name: "exl3_had128.weight".into(),
            dims: vec![128, 128],
            ggml_type: GGML_TYPE_F32,
            byte_len: 128 * 128 * 4,
            offset: 0,
            spec: TensorSpec::Had128,
        });
    }

    // 2. All 40 trunk layers
    for il in 0..40usize {
        let lp = format!("model.language_model.layers.{il}");
        let is_full_attn = st.map.contains_key(&format!("{lp}.self_attn.q_proj.trellis"));

        // Hyper-connections (attn & ffn)
        for (hc_st, hc_gg) in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")] {
            let norm_k = format!("{lp}.{hc_st}.hc_norm.weight");
            let n_hc = st.entry(&norm_k)?.shape[0];
            outs.push(OutputTensor {
                name: format!("blk.{il}.{hc_gg}_norm.weight"),
                dims: vec![n_hc as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (n_hc * 4) as u64,
                offset: 0,
                spec: TensorSpec::Bf16ToF32 { st_key: norm_k, add_one: true },
            });
            let inj_k = format!("{lp}.{hc_st}.block_inject_weight.weight");
            let e_inj = st.entry(&inj_k)?;
            outs.push(OutputTensor {
                name: format!("blk.{il}.{hc_gg}_inject.weight"),
                dims: vec![e_inj.shape[1] as u64, e_inj.shape[0] as u64],
                ggml_type: GGML_TYPE_BF16,
                byte_len: e_inj.byte_len,
                offset: 0,
                spec: TensorSpec::CopyBf16 { st_key: inj_k },
            });
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.{hc_st}.input_mix_weight_down"), format!("blk.{il}.{hc_gg}_down"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.{hc_st}.input_mix_weight_up"), format!("blk.{il}.{hc_gg}_up"))?;
        }

        if is_full_attn {
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.self_attn.q_proj"), format!("blk.{il}.attn_q"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.self_attn.k_proj"), format!("blk.{il}.attn_k"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.self_attn.v_proj"), format!("blk.{il}.attn_v"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.self_attn.o_proj"), format!("blk.{il}.attn_output"))?;
            for (st_n, gg_n) in [
                ("self_attn.q_norm.weight", "attn_q_norm.weight"),
                ("self_attn.k_norm.weight", "attn_k_norm.weight"),
                ("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"),
                ("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"),
            ] {
                let k = format!("{lp}.{st_n}");
                let len = st.entry(&k)?.shape[0];
                outs.push(OutputTensor {
                    name: format!("blk.{il}.{gg_n}"),
                    dims: vec![len as u64],
                    ggml_type: GGML_TYPE_F32,
                    byte_len: (len * 4) as u64,
                    offset: 0,
                    spec: TensorSpec::Bf16ToF32 { st_key: k, add_one: true },
                });
            }
            // Lossless 128-boundary split of index_qk_proj [2048, 640] -> q_proj [2048, 512] + k_proj [2048, 128]
            let idx_pref = format!("{lp}.self_attn.indexer.index_qk_proj");
            let (k, n, bits, is_mcg) = inspect_exl3_prefix(&st, &idx_pref, &mut handles)?;
            assert_eq!(k, 2048);
            assert_eq!(n, 640);
            let kt = k / 16;
            let nt = n / 16;
            let gtype = exl3_ggml_type(is_mcg, bits);
            // q_proj: N=512 (ni=0..32)
            outs.push(OutputTensor {
                name: format!("blk.{il}.indexer.q_proj.weight"),
                dims: vec![2048, 512],
                ggml_type: gtype,
                byte_len: (kt * 32 * 32 * bits) as u64,
                offset: 0,
                spec: TensorSpec::Exl3SliceNTrellis { st_prefix: idx_pref.clone(), kt, nt_src: nt, ni_start: 0, ni_count: 32, bits },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.indexer.q_proj.suh"),
                dims: vec![2048],
                ggml_type: GGML_TYPE_F32,
                byte_len: 2048 * 4,
                offset: 0,
                spec: TensorSpec::Exl3SideF32 { st_key: format!("{idx_pref}.suh") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.indexer.q_proj.svh"),
                dims: vec![512],
                ggml_type: GGML_TYPE_F32,
                byte_len: 512 * 4,
                offset: 0,
                spec: TensorSpec::Exl3SliceSvhF32 { st_key: format!("{idx_pref}.svh"), n_start: 0, n_count: 512 },
            });
            // k_proj: N=128 (ni=32..40)
            outs.push(OutputTensor {
                name: format!("blk.{il}.indexer.k_proj.weight"),
                dims: vec![2048, 128],
                ggml_type: gtype,
                byte_len: (kt * 8 * 32 * bits) as u64,
                offset: 0,
                spec: TensorSpec::Exl3SliceNTrellis { st_prefix: idx_pref.clone(), kt, nt_src: nt, ni_start: 32, ni_count: 8, bits },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.indexer.k_proj.suh"),
                dims: vec![2048],
                ggml_type: GGML_TYPE_F32,
                byte_len: 2048 * 4,
                offset: 0,
                spec: TensorSpec::Exl3SideF32 { st_key: format!("{idx_pref}.suh") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.indexer.k_proj.svh"),
                dims: vec![128],
                ggml_type: GGML_TYPE_F32,
                byte_len: 128 * 4,
                offset: 0,
                spec: TensorSpec::Exl3SliceSvhF32 { st_key: format!("{idx_pref}.svh"), n_start: 512, n_count: 128 },
            });
        } else {
            // Gated Delta Net (linear_attn) with EXACT 128-block V-head permutation [16,2,128] -> [2,16,128]
            let qkv_p = format!("{lp}.linear_attn.in_proj_qkv");
            let (kq, nq, bq, mq) = inspect_exl3_prefix(&st, &qkv_p, &mut handles)?;
            assert_eq!((kq, nq), (2048, 8192));
            outs.push(OutputTensor {
                name: format!("blk.{il}.attn_qkv.weight"),
                dims: vec![kq as u64, nq as u64],
                ggml_type: exl3_ggml_type(mq, bq),
                byte_len: ((kq / 16) * (nq / 16) * 32 * bq) as u64,
                offset: 0,
                spec: TensorSpec::Exl3GdnQkvTrellis { st_prefix: qkv_p.clone(), kt: kq / 16, nt: nq / 16, bits: bq },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.attn_qkv.suh"),
                dims: vec![kq as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (kq * 4) as u64,
                offset: 0,
                spec: TensorSpec::Exl3SideF32 { st_key: format!("{qkv_p}.suh") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.attn_qkv.svh"),
                dims: vec![nq as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (nq * 4) as u64,
                offset: 0,
                spec: TensorSpec::Exl3GdnQkvSvhF32 { st_key: format!("{qkv_p}.svh") },
            });

            let z_p = format!("{lp}.linear_attn.in_proj_z");
            let (kz, nz, bz, mz) = inspect_exl3_prefix(&st, &z_p, &mut handles)?;
            assert_eq!((kz, nz), (2048, 4096));
            outs.push(OutputTensor {
                name: format!("blk.{il}.attn_gate.weight"),
                dims: vec![kz as u64, nz as u64],
                ggml_type: exl3_ggml_type(mz, bz),
                byte_len: ((kz / 16) * (nz / 16) * 32 * bz) as u64,
                offset: 0,
                spec: TensorSpec::Exl3GdnZTrellis { st_prefix: z_p.clone(), kt: kz / 16, nt: nz / 16, bits: bz },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.attn_gate.suh"),
                dims: vec![kz as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (kz * 4) as u64,
                offset: 0,
                spec: TensorSpec::Exl3SideF32 { st_key: format!("{z_p}.suh") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.attn_gate.svh"),
                dims: vec![nz as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (nz * 4) as u64,
                offset: 0,
                spec: TensorSpec::Exl3GdnZSvhF32 { st_key: format!("{z_p}.svh") },
            });

            let o_p = format!("{lp}.linear_attn.out_proj");
            let (ko, no, bo, mo) = inspect_exl3_prefix(&st, &o_p, &mut handles)?;
            assert_eq!((ko, no), (4096, 2048));
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_out.weight"),
                dims: vec![ko as u64, no as u64],
                ggml_type: exl3_ggml_type(mo, bo),
                byte_len: ((ko / 16) * (no / 16) * 32 * bo) as u64,
                offset: 0,
                spec: TensorSpec::Exl3GdnOutTrellis { st_prefix: o_p.clone(), nt: no / 16, bits: bo },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_out.suh"),
                dims: vec![ko as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (ko * 4) as u64,
                offset: 0,
                spec: TensorSpec::Exl3GdnOutSuhF32 { st_key: format!("{o_p}.suh") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_out.svh"),
                dims: vec![no as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (no * 4) as u64,
                offset: 0,
                spec: TensorSpec::Exl3SideF32 { st_key: format!("{o_p}.svh") },
            });

            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_a"),
                dims: vec![32],
                ggml_type: GGML_TYPE_F32,
                byte_len: 32 * 4,
                offset: 0,
                spec: TensorSpec::GdnALog { st_key: format!("{lp}.linear_attn.A_log") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_dt.bias"),
                dims: vec![32],
                ggml_type: GGML_TYPE_F32,
                byte_len: 32 * 4,
                offset: 0,
                spec: TensorSpec::GdnDtBias { st_key: format!("{lp}.linear_attn.dt_bias") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_conv1d.weight"),
                dims: vec![4, 8192],
                ggml_type: GGML_TYPE_F32,
                byte_len: 4 * 8192 * 4,
                offset: 0,
                spec: TensorSpec::GdnConv1d { st_key: format!("{lp}.linear_attn.conv1d.weight") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_norm.weight"),
                dims: vec![128],
                ggml_type: GGML_TYPE_F32,
                byte_len: 128 * 4,
                offset: 0,
                spec: TensorSpec::Bf16ToF32 { st_key: format!("{lp}.linear_attn.norm.weight"), add_one: false },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_alpha.weight"),
                dims: vec![2048, 32],
                ggml_type: GGML_TYPE_BF16,
                byte_len: 2048 * 32 * 2,
                offset: 0,
                spec: TensorSpec::GdnGateProj { st_key: format!("{lp}.linear_attn.in_proj_a.weight") },
            });
            outs.push(OutputTensor {
                name: format!("blk.{il}.ssm_beta.weight"),
                dims: vec![2048, 32],
                ggml_type: GGML_TYPE_BF16,
                byte_len: 2048 * 32 * 2,
                offset: 0,
                spec: TensorSpec::GdnGateProj { st_key: format!("{lp}.linear_attn.in_proj_b.weight") },
            });
        }

        // PLE layer (layer 1 in Qwen4-35B-A3B)
        if st.map.contains_key(&format!("{lp}.ple.key_proj.trellis")) {
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.ple.key_proj"), format!("blk.{il}.ple_key"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.ple.value_proj"), format!("blk.{il}.ple_value"))?;
            for (st_n, gg_n) in [
                ("ple.norm_key.weight", "ple_norm_key.weight"),
                ("ple.norm_query.weight", "ple_norm_query.weight"),
                ("ple.norm_conv.weight", "ple_norm_conv.weight"),
            ] {
                let k = format!("{lp}.{st_n}");
                let len = st.entry(&k)?.shape[0];
                outs.push(OutputTensor {
                    name: format!("blk.{il}.{gg_n}"),
                    dims: vec![len as u64],
                    ggml_type: GGML_TYPE_F32,
                    byte_len: (len * 4) as u64,
                    offset: 0,
                    spec: TensorSpec::Bf16ToF32 { st_key: k, add_one: true },
                });
            }
            let cv_k = format!("{lp}.ple.conv1d.weight");
            let e_cv = st.entry(&cv_k)?;
            let ch = e_cv.shape[0];
            let ks = e_cv.shape[2];
            outs.push(OutputTensor {
                name: format!("blk.{il}.ple_conv1d.weight"),
                dims: vec![ks as u64, ch as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (ks * ch * 4) as u64,
                offset: 0,
                spec: TensorSpec::Bf16ToF32 { st_key: cv_k, add_one: false },
            });
        }

        // MoE router + shared expert + 256 routed experts
        {
            let rk = format!("{lp}.mlp.gate.weight");
            let er = st.entry(&rk)?;
            outs.push(OutputTensor {
                name: format!("blk.{il}.ffn_gate_inp.weight"),
                dims: vec![er.shape[1] as u64, er.shape[0] as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (er.shape[0] * er.shape[1] * 4) as u64,
                offset: 0,
                spec: TensorSpec::Bf16ToF32 { st_key: rk, add_one: false },
            });
            let sg_k = format!("{lp}.mlp.shared_expert_gate.weight");
            let esg = st.entry(&sg_k)?;
            outs.push(OutputTensor {
                name: format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                dims: vec![esg.shape[1] as u64],
                ggml_type: GGML_TYPE_F32,
                byte_len: (esg.shape[1] * 4) as u64,
                offset: 0,
                spec: TensorSpec::Bf16ToF32 { st_key: sg_k, add_one: false },
            });
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.mlp.shared_expert.gate_proj"), format!("blk.{il}.ffn_gate_shexp"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.mlp.shared_expert.up_proj"), format!("blk.{il}.ffn_up_shexp"))?;
            push_exl3_2d(&mut outs, &st, &mut handles, format!("{lp}.mlp.shared_expert.down_proj"), format!("blk.{il}.ffn_down_shexp"))?;

            for (proj, gg_proj) in [("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")] {
                let p0 = format!("{lp}.mlp.experts.0.{proj}");
                let (k, n, bits, is_mcg) = inspect_exl3_prefix(&st, &p0, &mut handles)?;
                let n_exp = 256usize;
                let one_bytes = ((k / 16) * (n / 16) * 32 * bits) as u64;
                outs.push(OutputTensor {
                    name: format!("blk.{il}.{gg_proj}.weight"),
                    dims: vec![k as u64, n as u64, n_exp as u64],
                    ggml_type: exl3_ggml_type(is_mcg, bits),
                    byte_len: one_bytes * n_exp as u64,
                    offset: 0,
                    spec: TensorSpec::Exl3ExpertsTrellis { layer: il, proj, n_exp },
                });
                outs.push(OutputTensor {
                    name: format!("blk.{il}.{gg_proj}.suh"),
                    dims: vec![k as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_F16,
                    byte_len: (k * n_exp * 2) as u64,
                    offset: 0,
                    spec: TensorSpec::Exl3ExpertsSideF16 { layer: il, proj, side: "suh", n_exp },
                });
                outs.push(OutputTensor {
                    name: format!("blk.{il}.{gg_proj}.svh"),
                    dims: vec![n as u64, n_exp as u64],
                    ggml_type: GGML_TYPE_F16,
                    byte_len: (n * n_exp * 2) as u64,
                    offset: 0,
                    spec: TensorSpec::Exl3ExpertsSideF16 { layer: il, proj, side: "svh", n_exp },
                });
            }
        }
    }

    // Assign 32-byte-aligned offsets
    let mut cur_off = 0u64;
    let mut type_counts: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    for t in &mut outs {
        t.offset = cur_off;
        cur_off = pad_to(cur_off + t.byte_len, GGUF_ALIGNMENT);
        let entry = type_counts.entry(t.ggml_type).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.byte_len;
    }

    eprintln!("[exl3-gguf-rs] Planned {} output tensors, total data payload = {:.2} GiB",
        outs.len(), cur_off as f64 / (1024.0 * 1024.0 * 1024.0));
    for (tt, (cnt, bytes)) in &type_counts {
        eprintln!("  type={:2}: {:4} tensors, {:.2} MiB", tt, cnt, *bytes as f64 / (1024.0 * 1024.0));
    }

    // Write GGUF header + KV + tensor table + aligned tensor payloads
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, File::create(&out_path)?);
    let mut pos = 0u64;
    let write_tracked = |w: &mut BufWriter<File>, buf: &[u8], pos: &mut u64| -> io::Result<()> {
        w.write_all(buf)?;
        *pos += buf.len() as u64;
        Ok(())
    };

    write_tracked(&mut w, b"GGUF", &mut pos)?;
    write_tracked(&mut w, &3u32.to_le_bytes(), &mut pos)?;
    write_tracked(&mut w, &(outs.len() as u64).to_le_bytes(), &mut pos)?;
    write_tracked(&mut w, &(kvs.len() as u64).to_le_bytes(), &mut pos)?;

    for kv in &kvs {
        let mut hdr = Vec::with_capacity(kv.key.len() + 12);
        write_gguf_str(&mut hdr, &kv.key)?;
        hdr.extend_from_slice(&kv.vtype.to_le_bytes());
        write_tracked(&mut w, &hdr, &mut pos)?;
        write_tracked(&mut w, &kv.payload, &mut pos)?;
    }

    for t in &outs {
        let mut meta = Vec::with_capacity(t.name.len() + 64);
        write_gguf_str(&mut meta, &t.name)?;
        meta.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            meta.extend_from_slice(&d.to_le_bytes());
        }
        meta.extend_from_slice(&t.ggml_type.to_le_bytes());
        meta.extend_from_slice(&t.offset.to_le_bytes());
        write_tracked(&mut w, &meta, &mut pos)?;
    }

    let data_start = pad_to(pos, GGUF_ALIGNMENT);
    if data_start > pos {
        let zeros = vec![0u8; (data_start - pos) as usize];
        write_tracked(&mut w, &zeros, &mut pos)?;
    }

    let mut total_exl3_bytes = 0u64;
    for (idx, t) in outs.iter().enumerate() {
        let expected_pos = data_start + t.offset;
        if pos < expected_pos {
            let zeros = vec![0u8; (expected_pos - pos) as usize];
            write_tracked(&mut w, &zeros, &mut pos)?;
        }
        assert_eq!(pos, expected_pos, "offset drift at tensor {}", t.name);

        let bytes_written: u64 = match &t.spec {
            TensorSpec::CopyBf16 { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                write_tracked(&mut w, &raw, &mut pos)?;
                raw.len() as u64
            }
            TensorSpec::Bf16ToF32 { st_key, add_one } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let mut f = bytes_bf16_to_f32(&raw);
                if *add_one { for x in &mut f { *x += 1.0; } }
                let b = f32_slice_to_bytes(&f);
                write_tracked(&mut w, &b, &mut pos)?;
                b.len() as u64
            }
            TensorSpec::GdnALog { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_bf16_to_f32(&raw);
                let mut out_f = vec![0.0f32; 32];
                for g in 0..2 { for k in 0..16 { out_f[g * 16 + k] = -f[k * 2 + g].exp(); } }
                let b = f32_slice_to_bytes(&out_f);
                write_tracked(&mut w, &b, &mut pos)?;
                b.len() as u64
            }
            TensorSpec::GdnDtBias { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_bf16_to_f32(&raw);
                let mut out_f = vec![0.0f32; 32];
                for g in 0..2 { for k in 0..16 { out_f[g * 16 + k] = f[k * 2 + g]; } }
                let b = f32_slice_to_bytes(&out_f);
                write_tracked(&mut w, &b, &mut pos)?;
                b.len() as u64
            }
            TensorSpec::GdnConv1d { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_bf16_to_f32(&raw);
                let b_all = f32_slice_to_bytes(&f);
                assert_eq!(b_all.len(), 8192 * 4 * 4);
                let qk_bytes = 4096 * 4 * 4;
                write_tracked(&mut w, &b_all[..qk_bytes], &mut pos)?;
                let v_reord = permute_v_heads_chunks(&b_all[qk_bytes..], 128 * 4 * 4);
                write_tracked(&mut w, &v_reord, &mut pos)?;
                b_all.len() as u64
            }
            TensorSpec::GdnGateProj { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let reord = permute_v_heads_chunks(&raw, 2048 * 2);
                write_tracked(&mut w, &reord, &mut pos)?;
                reord.len() as u64
            }
            TensorSpec::Exl3Trellis2d { st_prefix } => {
                let raw = st.read_bytes(&format!("{st_prefix}.trellis"), &mut handles)?;
                write_tracked(&mut w, &raw, &mut pos)?;
                total_exl3_bytes += raw.len() as u64;
                raw.len() as u64
            }
            TensorSpec::Exl3SideF32 { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_f16_to_f32(&raw);
                let b = f32_slice_to_bytes(&f);
                write_tracked(&mut w, &b, &mut pos)?;
                b.len() as u64
            }
            TensorSpec::Exl3GdnQkvTrellis { st_prefix, kt, nt, bits } => {
                let raw = st.read_bytes(&format!("{st_prefix}.trellis"), &mut handles)?;
                let tb = 32 * *bits;
                let row_b = *nt * tb;
                let qk_b = 256 * tb;
                let head_b = 8 * tb;
                let mut out_b = vec![0u8; raw.len()];
                for ki in 0..*kt {
                    let srow = &raw[ki * row_b..(ki + 1) * row_b];
                    let drow = &mut out_b[ki * row_b..(ki + 1) * row_b];
                    drow[..qk_b].copy_from_slice(&srow[..qk_b]);
                    let v_reord = permute_v_heads_chunks(&srow[qk_b..], head_b);
                    drow[qk_b..].copy_from_slice(&v_reord);
                }
                write_tracked(&mut w, &out_b, &mut pos)?;
                total_exl3_bytes += out_b.len() as u64;
                out_b.len() as u64
            }
            TensorSpec::Exl3GdnQkvSvhF32 { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_f16_to_f32(&raw);
                let b_all = f32_slice_to_bytes(&f);
                let qk_b = 4096 * 4;
                write_tracked(&mut w, &b_all[..qk_b], &mut pos)?;
                let v_reord = permute_v_heads_chunks(&b_all[qk_b..], 128 * 4);
                write_tracked(&mut w, &v_reord, &mut pos)?;
                b_all.len() as u64
            }
            TensorSpec::Exl3GdnZTrellis { st_prefix, kt, nt, bits } => {
                let raw = st.read_bytes(&format!("{st_prefix}.trellis"), &mut handles)?;
                let tb = 32 * *bits;
                let row_b = *nt * tb;
                let head_b = 8 * tb;
                let mut out_b = vec![0u8; raw.len()];
                for ki in 0..*kt {
                    let srow = &raw[ki * row_b..(ki + 1) * row_b];
                    let v_reord = permute_v_heads_chunks(srow, head_b);
                    out_b[ki * row_b..(ki + 1) * row_b].copy_from_slice(&v_reord);
                }
                write_tracked(&mut w, &out_b, &mut pos)?;
                total_exl3_bytes += out_b.len() as u64;
                out_b.len() as u64
            }
            TensorSpec::Exl3GdnZSvhF32 { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_f16_to_f32(&raw);
                let b_all = f32_slice_to_bytes(&f);
                let v_reord = permute_v_heads_chunks(&b_all, 128 * 4);
                write_tracked(&mut w, &v_reord, &mut pos)?;
                v_reord.len() as u64
            }
            TensorSpec::Exl3GdnOutTrellis { st_prefix, nt, bits } => {
                let raw = st.read_bytes(&format!("{st_prefix}.trellis"), &mut handles)?;
                let head_k_bytes = 8 * (*nt) * 32 * (*bits);
                let reord = permute_v_heads_chunks(&raw, head_k_bytes);
                write_tracked(&mut w, &reord, &mut pos)?;
                total_exl3_bytes += reord.len() as u64;
                reord.len() as u64
            }
            TensorSpec::Exl3GdnOutSuhF32 { st_key } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_f16_to_f32(&raw);
                let b_all = f32_slice_to_bytes(&f);
                let reord = permute_v_heads_chunks(&b_all, 128 * 4);
                write_tracked(&mut w, &reord, &mut pos)?;
                reord.len() as u64
            }
            TensorSpec::Exl3SliceNTrellis { st_prefix, kt, nt_src, ni_start, ni_count, bits } => {
                let raw = st.read_bytes(&format!("{st_prefix}.trellis"), &mut handles)?;
                let tb = 32 * *bits;
                let src_row = *nt_src * tb;
                let dst_row = *ni_count * tb;
                let mut out_b = Vec::with_capacity(*kt * dst_row);
                for ki in 0..*kt {
                    let a = ki * src_row + (*ni_start) * tb;
                    out_b.extend_from_slice(&raw[a..a + dst_row]);
                }
                write_tracked(&mut w, &out_b, &mut pos)?;
                total_exl3_bytes += out_b.len() as u64;
                out_b.len() as u64
            }
            TensorSpec::Exl3SliceSvhF32 { st_key, n_start, n_count } => {
                let raw = st.read_bytes(st_key, &mut handles)?;
                let f = bytes_f16_to_f32(&raw);
                let b = f32_slice_to_bytes(&f[*n_start..*n_start + *n_count]);
                write_tracked(&mut w, &b, &mut pos)?;
                b.len() as u64
            }
            TensorSpec::Exl3ExpertsTrellis { layer, proj, n_exp } => {
                let mut written = 0u64;
                for xid in 0..*n_exp {
                    let k = format!("model.language_model.layers.{layer}.mlp.experts.{xid}.{proj}.trellis");
                    let raw = st.read_bytes(&k, &mut handles)?;
                    write_tracked(&mut w, &raw, &mut pos)?;
                    written += raw.len() as u64;
                }
                total_exl3_bytes += written;
                written
            }
            TensorSpec::Exl3ExpertsSideF16 { layer, proj, side, n_exp } => {
                let mut written = 0u64;
                for xid in 0..*n_exp {
                    let k = format!("model.language_model.layers.{layer}.mlp.experts.{xid}.{proj}.{side}");
                    let raw = st.read_bytes(&k, &mut handles)?;
                    write_tracked(&mut w, &raw, &mut pos)?;
                    written += raw.len() as u64;
                }
                written
            }
            TensorSpec::Had128 => {
                let b = build_had128_bytes();
                write_tracked(&mut w, &b, &mut pos)?;
                b.len() as u64
            }
        };
        assert_eq!(bytes_written, t.byte_len, "byte count mismatch on {}", t.name);
        if (idx + 1) % 200 == 0 || idx + 1 == outs.len() {
            eprintln!("[exl3-gguf-rs] Wrote {}/{} tensors ({:.2} GiB) ...",
                idx + 1, outs.len(), pos as f64 / (1024.0 * 1024.0 * 1024.0));
        }
    }

    w.flush()?;
    eprintln!("[exl3-gguf-rs] DONE -> {} ({} bytes = {:.2} GiB, lossless EXL3 trellis bytes = {})",
        out_path.display(), pos, pos as f64 / (1024.0 * 1024.0 * 1024.0), total_exl3_bytes);
    Ok(())
}
