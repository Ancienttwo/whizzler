struct Buffer<T>(Vec<T>);
type Ints = Buffer<i64>;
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

fn ints(n: i64, v: i64) -> Ints {
    Buffer(vec![v; n as usize])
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

fn absf(a: f64) -> f64 {
    if a < 0.0 {
        -a
    } else {
        a
    }
}

fn fingerprint(a: &Floats, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, bits(a[i]));
    }
    h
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

fn case_bee_colony(seed: i64) -> i64 {
    let mut x = noise(seed, 64);
    let mut age = ints(64, 0);
    let mut s = seed;
    for _step in 0..200 {
        for k in 0..128 {
            s = next(s);
            let i = if k < 64 { k } else { s % 64 };
            s = next(s);
            if k < 64 || unit(s) < 1.0 / (1.0 + square(x[i])) {
                s = next(s);
                let j = (i + 1 + s % 63) % 64;
                s = next(s);
                let v = x[i] + (2.0 * unit(s) - 1.0) * (x[i] - x[j]);
                if absf(v) < absf(x[i]) {
                    x[i] = v;
                    age[i] = 0;
                } else {
                    age[i] += 1;
                }
                if age[i] > 25 {
                    s = next(s);
                    x[i] = unit(s);
                    age[i] = 0;
                }
            }
        }
    }
    fingerprint(&x, 64)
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
        result = mix(result, case_bee_colony(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
