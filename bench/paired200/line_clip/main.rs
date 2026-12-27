struct Buffer<T>(Vec<T>);
type Ints = Buffer<i64>;
impl<T> std::ops::Index<i64> for Buffer<T> {
    type Output = T;
    fn index(&self, i: i64) -> &T {
        &self.0[i as usize]
    }
}
impl<T> std::ops::IndexMut<i64> for Buffer<T> {
    fn index_mut(&mut self, i: i64) -> &mut T {
        &mut self.0[i as usize]
    }
}

fn ints(n: i64, v: i64) -> Ints {
    Buffer(vec![v; n as usize])
}

fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

// Liang-Barsky clipping to a square, hashing surviving parameter intervals.
fn case_line_clip(seed: i64) -> i64 {
    let n = 16384;
    let p = samples(seed, 4 * n, 1024);
    let mut h = 0;
    for i in 0..n {
        let mut a = 0.0;
        let mut b = 1.0;
        for j in 0..2 {
            let u = p[4 * i + j];
            let delta = p[4 * i + j + 2] - u;
            if delta == 0 {
                if u < 256 || u > 768 {
                    a = 2.0;
                }
            } else {
                let low = if delta > 0 { 256 } else { 768 };
                let enter = real(low - u) / real(delta);
                let exit = real(1024 - low - u) / real(delta);
                if enter > a {
                    a = enter;
                }
                if exit < b {
                    b = exit;
                }
            }
        }
        if a <= b {
            h = mix(mix(h, bits(a)), bits(b));
        } else {
            h = mix(h, -1);
        }
    }
    h
}

fn main() {
    let args: Vec<i64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let seed = args.first().copied().unwrap_or(17);
    let repeat = args.get(1).copied().unwrap_or(1);
    let start = std::time::Instant::now();
    let mut result = 0;
    for k in 0..repeat {
        result = mix(result, case_line_clip(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
