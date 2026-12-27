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

fn lo(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

fn mag(a: i64) -> i64 {
    if a < 0 { -a } else { a }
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

// Train a one-dimensional self-organizing map on two-dimensional points.
fn case_som(seed: i64) -> i64 {
    let mut w = noise(seed, 64);
    let p = noise(seed + 1, 8192);
    for i in 0..4096 {
        let mut winner = 0;
        let mut best = 3.0;
        let x = p[2 * i];
        let y = p[2 * i + 1];
        for j in 0..32 {
            let dist = square(w[j * 2] - x) + square(w[j * 2 + 1] - y);
            if dist < best {
                best = dist;
                winner = j;
            }
        }
        let radius = 4 - i / 1024;
        for j in hi(0, winner - radius)..lo(32, winner + radius + 1) {
            let alpha = 0.2 / real(1 + mag(j - winner));
            w[j * 2] = w[j * 2] + alpha * (x - w[j * 2]);
            w[j * 2 + 1] = w[j * 2 + 1] + alpha * (y - w[j * 2 + 1]);
        }
    }
    fingerprint(&w, 64)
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
        result = mix(result, case_som(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
