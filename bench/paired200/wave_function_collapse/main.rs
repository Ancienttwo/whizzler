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

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
    }
    h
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

// Three tiles with equal weights. Adjacent tiles must differ by at most one.
fn case_wave_function_collapse(seed: i64) -> i64 {
    let mut a = ints(1024, 7);
    let mut s = seed;
    let mut q = ints(4096, 0);
    for _t in 0..1024 {
        let mut best = 4;
        let mut p = -1;
        for i in 0..1024 {
            let n = (a[i] & 1) + ((a[i] >> 1) & 1) + (a[i] >> 2);
            if n > 1 && n < best {
                p = i;
                best = n;
            }
        }
        if p < 0 {
            break;
        }
        s = next(s);
        let mut k = s % best;
        for j in 0..3 {
            if a[p] & (1 << j) != 0 {
                if k == 0 {
                    a[p] = 1 << j;
                    break;
                }
                k -= 1;
            }
        }
        let mut head = 0;
        let mut tail = 1;
        q[0] = p;
        while head < tail {
            let i = q[head];
            head += 1;
            let allowed = a[i] | (a[i] << 1) | (a[i] >> 1);
            for d in 0..4 {
                let j = step4(i, d, 32);
                if j >= 0 && a[j] & allowed != a[j] {
                    a[j] &= allowed;
                    q[tail] = j;
                    tail += 1;
                }
            }
        }
    }
    digest(&a, 1024)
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
        result = mix(result, case_wave_function_collapse(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
