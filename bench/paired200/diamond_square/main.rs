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

fn case_diamond_square(seed: i64) -> i64 {
    let mut a = floats(66049, 0.0);
    let mut s = seed;
    for k in 0..4 {
        s = next(s);
        a[(k / 2) * 65792 + (k % 2) * 256] = unit(s);
    }
    let mut size = 256;
    let mut scale = 1.0;
    while size > 1 {
        let d = size / 2;
        let mut y = d;
        while y < 256 {
            let mut x = d;
            while x < 256 {
                let i = y * 257 + x;
                s = next(s);
                a[i] = (a[i - d * 258] + a[i - d * 256] + a[i + d * 256] + a[i + d * 258]) * 0.25
                    + scale * (unit(s) - 0.5);
                x += size;
            }
            y += size;
        }
        y = 0;
        while y <= 256 {
            let mut x = (y + d) % size;
            while x <= 256 {
                let i = y * 257 + x;
                let mut sum = 0.0;
                let mut n = 0;
                if x >= d {
                    sum += a[i - d];
                    n += 1;
                }
                if x + d <= 256 {
                    sum += a[i + d];
                    n += 1;
                }
                if y >= d {
                    sum += a[i - d * 257];
                    n += 1;
                }
                if y + d <= 256 {
                    sum += a[i + d * 257];
                    n += 1;
                }
                s = next(s);
                a[i] = sum / real(n) + scale * (unit(s) - 0.5);
                x += size;
            }
            y += d;
        }
        size = d;
        scale *= 0.5;
    }
    fingerprint(&a, 66049)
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
        result = mix(result, case_diamond_square(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
