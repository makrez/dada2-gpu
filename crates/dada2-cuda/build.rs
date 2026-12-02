use std::path::{Path, PathBuf};
use std::process::Command;

const PTX_TARGETS: &[(&str, &str)] = &[
    ("sm_70", "homo_align_sm70.ptx"),
    ("sm_75", "homo_align_sm75.ptx"),
    ("sm_80", "homo_align_sm80.ptx"),
    ("sm_86", "homo_align_sm86.ptx"),
    ("sm_89", "homo_align_sm89.ptx"),
    ("compute_80", "homo_align_compute80.ptx"),
];

fn main() {
    println!("cargo:rerun-if-changed=kernels/homo_align.cu");
    println!("cargo:rerun-if-changed=ptx");
    println!("cargo:rerun-if-changed=ptx/SOURCE_SHA256");
    println!("cargo:rerun-if-env-changed=DADA2_CUDA_USE_PREBUILT_PTX");
    println!("cargo:rerun-if-env-changed=NVCC");

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
    let use_prebuilt_env =
        std::env::var("DADA2_CUDA_USE_PREBUILT_PTX").ok().as_deref() == Some("1");

    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());

    if use_prebuilt_env {
        use_prebuilt_ptx(&out_dir, "DADA2_CUDA_USE_PREBUILT_PTX=1");
        return;
    }

    match detect_nvcc(&nvcc) {
        Ok((major, minor)) if (major, minor) >= (11, 8) => {
            println!(
                "cargo:warning=dada2-cuda: compiling CUDA kernels from source using {} (CUDA {}.{})",
                nvcc, major, minor
            );
            compile_from_source(&nvcc, &out_dir);
        }
        Ok((major, minor)) => {
            use_prebuilt_ptx(
                &out_dir,
                &format!("{} version {}.{} < 11.8", nvcc, major, minor),
            );
        }
        Err(reason) => {
            use_prebuilt_ptx(&out_dir, &reason);
        }
    }
}

fn detect_nvcc(nvcc: &str) -> Result<(u32, u32), String> {
    let output = Command::new(nvcc)
        .arg("--version")
        .output()
        .map_err(|e| format!("{} unavailable ({})", nvcc, e))?;

    if !output.status.success() {
        return Err(format!("{} --version exited with {}", nvcc, output.status));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_nvcc_release(&stdout)
        .ok_or_else(|| format!("could not parse release version from {} --version", nvcc))
}

fn parse_nvcc_release(stdout: &str) -> Option<(u32, u32)> {
    let idx = stdout.find("release ")?;
    let rest = &stdout[idx + "release ".len()..];
    let ver_str = rest
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .next()?;
    let mut parts = ver_str.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn compile_from_source(nvcc: &str, out_dir: &Path) {
    for &(arch, name) in PTX_TARGETS {
        let out_ptx = out_dir.join(name);
        let status = Command::new(nvcc)
            .args([
                "-O3",
                "-ptx",
                &format!("-arch={}", arch),
                "kernels/homo_align.cu",
                "-o",
            ])
            .arg(&out_ptx)
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke {} for {}: {}", nvcc, arch, e));
        if !status.success() {
            panic!("nvcc failed for {} with status {}", arch, status);
        }
    }
}

fn use_prebuilt_ptx(out_dir: &Path, reason: &str) {
    let cu_bytes = std::fs::read("kernels/homo_align.cu")
        .expect("failed to read kernels/homo_align.cu");
    let actual_sha256 = sha256_hex(&cu_bytes);
    let expected_sha256 = std::fs::read_to_string("ptx/SOURCE_SHA256")
        .expect("failed to read ptx/SOURCE_SHA256")
        .trim()
        .to_string();

    if actual_sha256 != expected_sha256 {
        panic!("kernel source changed; run scripts/gpu/build_ptx.sh");
    }

    println!(
        "cargo:warning=dada2-cuda: using prebuilt PTX from crates/dada2-cuda/ptx/ ({})",
        reason
    );

    for &(_, name) in PTX_TARGETS {
        let src = Path::new("ptx").join(name);
        let dst = out_dir.join(name);
        std::fs::copy(&src, &dst)
            .unwrap_or_else(|e| panic!("failed to copy prebuilt PTX {}: {}", src.display(), e));
    }
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{:08x}", word));
    }
    out
}
