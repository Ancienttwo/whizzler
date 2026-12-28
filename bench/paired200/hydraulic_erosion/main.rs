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

fn step4(i: i64, d: i64, n: i64) -> i64 {
    if d == 0 && i % n < n - 1 {
        return i + 1;
    }
    if d == 1 && i < n * n - n {
        return i + n;
    }
    if d == 2 && i % n > 0 {
        return i - 1;
    }
    if d == 3 && i >= n {
        return i - n;
    }
    -1
}

fn case_hydraulic_erosion(seed: i64) -> i64 {
    let mut a = noise(seed, 4096);
    let mut s = seed;
    for _t in 0..20000 {
        s = next(s);
        let mut i = s % 4096;
        let mut water = 1.0;
        let mut sediment = 0.0;
        for _step in 0..32 {
            let mut k = i;
            for d in 0..4 {
                let j = step4(i, d, 64);
                if j >= 0 && a[j] < a[k] {
                    k = j;
                }
            }
            if k == i {
                break;
            }
            let capacity = (a[i] - a[k]) * water;
            let delta = 0.25 * (capacity - sediment);
            a[i] -= delta;
            sediment += delta;
            water *= 0.93;
            i = k;
        }
        a[i] += sediment;
    }
    fingerprint(&a, 4096)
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
        result = mix(result, case_hydraulic_erosion(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
