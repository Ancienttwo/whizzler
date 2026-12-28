struct Buffer<T>(Vec<T>);
type Floats = Buffer<f64>;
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

fn floats(n: i64, v: f64) -> Floats {
    Buffer(vec![v; n as usize])
}

fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

fn root(v: f64) -> f64 {
    v.sqrt()
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

fn noise(seed: i64, n: i64) -> Floats {
    let mut a = floats(n, 0.0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = unit(s);
    }
    a
}

fn square(x: f64) -> f64 {
    x * x
}

// Arc length of cubic Bezier curves by de Casteljau subdivision samples.
fn case_bezier_length(seed: i64) -> i64 {
    let p = noise(seed, 4096);
    let mut h = 0;
    for i in 0..512 {
        let mut last_x = p[8 * i];
        let mut last_y = p[8 * i + 1];
        let mut length = 0.0;
        for k in 1..65 {
            let t = real(k) / 64.0;
            let s = 1.0 - t;
            let mut ds = 0.0;
            for j in 0..2 {
                let q = i * 8 + j;
                let a = s * p[q] + t * p[q + 2];
                let b = s * p[q + 2] + t * p[q + 4];
                let c = s * p[q + 4] + t * p[q + 6];
                let pos = s * (s * a + t * b) + t * (s * b + t * c);
                if j == 0 {
                    ds += square(pos - last_x);
                    last_x = pos;
                } else {
                    ds += square(pos - last_y);
                    last_y = pos;
                }
            }
            length += root(ds);
        }
        h = mix(h, bits(length));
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
        result = mix(result, case_bezier_length(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
