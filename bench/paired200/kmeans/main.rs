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

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
    }
    h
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

// Lloyd iterations with six centers, retaining any temporarily empty center.
fn case_kmeans(seed: i64) -> i64 {
    let n = 2048;
    let p = noise(seed, 2 * n);
    let mut centers = floats(12, 0.0);
    for i in 0..12 {
        centers[i] = p[i];
    }
    let mut labels = ints(n, 0);
    let mut sums = floats(12, 0.0);
    let mut counts = ints(6, 0);
    for _epoch in 0..12 {
        for j in 0..12 {
            sums[j] = 0.0;
        }
        for j in 0..6 {
            counts[j] = 0;
        }
        for i in 0..n {
            let x = p[2 * i];
            let y = p[2 * i + 1];
            let mut best = 3.0;
            let mut id = 0;
            for j in 0..6 {
                let d = square(x - centers[2 * j]) + square(y - centers[2 * j + 1]);
                if d < best {
                    best = d;
                    id = j;
                }
            }
            labels[i] = id;
            sums[2 * id] += x;
            sums[2 * id + 1] += y;
            counts[id] += 1;
        }
        for j in 0..12 {
            if counts[j / 2] > 0 {
                centers[j] = sums[j] / real(counts[j / 2]);
            }
        }
    }
    mix(fingerprint(&centers, 12), digest(&labels, n))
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
        result = mix(result, case_kmeans(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
