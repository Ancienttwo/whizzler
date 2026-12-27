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

fn square(x: f64) -> f64 {
    x * x
}

// Conjugate gradient for a symmetric positive definite tridiagonal system.
fn case_conjugate_gradient(seed: i64) -> i64 {
    let n = 2048;
    let mut r = noise(seed, n);
    let mut p = floats(n + 2, 0.0);
    let mut ap = floats(n, 0.0);
    let mut x = floats(n, 0.0);
    let mut rr = 0.0;
    for i in 0..n {
        p[i + 1] = r[i];
        rr += square(r[i]);
    }
    for _pass in 0..36 {
        if rr < 0.0000000000000001 {
            break;
        }
        let mut pap = 0.0;
        for i in 0..n {
            ap[i] = 2.2 * p[i + 1] - p[i] - p[i + 2];
            pap += ap[i] * p[i + 1];
        }
        let alpha = rr / pap;
        let mut norm = 0.0;
        for i in 0..n {
            x[i] += alpha * p[i + 1];
            r[i] -= alpha * ap[i];
            norm += square(r[i]);
        }
        let beta = norm / rr;
        for i in 0..n {
            p[i + 1] = r[i] + beta * p[i + 1];
        }
        rr = norm;
    }
    fingerprint(&x, n)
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
        result = mix(result, case_conjugate_gradient(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
