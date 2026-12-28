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

fn trunc(v: f64) -> i64 {
    v as i64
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

// Shared range reduction and Taylor series keep libm out of the comparison.
fn sinus(x: f64) -> f64 {
    let pi = 3.141592653589793;
    let mut a = x - real(trunc(x / (2.0 * pi))) * 2.0 * pi;
    if a > pi {
        a -= 2.0 * pi;
    }
    if a < -pi {
        a += 2.0 * pi;
    }
    if a > pi * 0.5 {
        a = pi - a;
    }
    if a < -pi * 0.5 {
        a = -pi - a;
    }
    let mut term = a;
    let mut sum = a;
    for i in 1..11 {
        term *= -a * a / real(2 * i * (2 * i + 1));
        sum += term;
    }
    sum
}

// Estimate a noisy tone period by minimum squared difference in short windows.
fn case_pitch_lag(seed: i64) -> i64 {
    let n = 4096;
    let mut x = noise(seed, n);
    let period = real(37 + next(seed) % 31);
    for i in 0..n {
        x[i] = sinus(real(i) * 6.283185307179586 / period) + x[i] * 0.2;
    }
    let mut h = 0;
    for frame in 0..16 {
        let mut lag = 0;
        let mut best = 100000.0;
        for k in 24..73 {
            let mut err = 0.0;
            for i in 0..176 {
                let j = frame * 256 + i;
                err += square(x[j] - x[j + k]);
            }
            if err < best {
                lag = k;
                best = err;
            }
        }
        h = mix(mix(h, lag), bits(best));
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
        result = mix(result, case_pitch_lag(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
