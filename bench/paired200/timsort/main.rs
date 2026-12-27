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

fn lo(a: i64, b: i64) -> i64 {
    if a < b {
        a
    } else {
        b
    }
}

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
    }
    h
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

fn exchange(a: &mut Ints, i: i64, j: i64) {
    let v = a[i];
    a[i] = a[j];
    a[j] = v;
}

fn merge(a: &mut Ints, tmp: &mut Ints, l: i64, m: i64, r: i64) {
    let mut i = l;
    let mut j = m;
    for k in l..r {
        if i < m && (j == r || a[i] <= a[j]) {
            tmp[k] = a[i];
            i += 1;
        } else {
            tmp[k] = a[j];
            j += 1;
        }
    }
    for k in l..r {
        a[k] = tmp[k];
    }
}

// Natural runs with minimum length 32, stable insertion and stack collapse.
fn case_timsort(seed: i64) -> i64 {
    let mut a = samples(seed, 8192, 65536);
    let mut tmp = ints(8192, 0);
    let mut runs = ints(258, 0);
    let mut top = 0;
    let mut l = 0;
    while l < 8192 {
        let mut r = l + 1;
        if r < 8192 && a[r] < a[l] {
            while r < 8192 && a[r] < a[r - 1] {
                r += 1;
            }
            for i in 0..(r - l) / 2 {
                exchange(&mut a, l + i, r - i - 1);
            }
        } else {
            while r < 8192 && a[r] >= a[r - 1] {
                r += 1;
            }
        }
        while r < lo(8192, l + 32) {
            let mut i = r;
            let v = a[r];
            while i > l && a[i - 1] > v {
                a[i] = a[i - 1];
                i -= 1;
            }
            a[i] = v;
            r += 1;
        }
        top += 1;
        runs[top] = r;
        l = r;
        while top >= 2 {
            let mut k = top - 1;
            let z = runs[top] - runs[k];
            let y = runs[k] - runs[k - 1];
            let x = if k > 1 {
                runs[k - 1] - runs[k - 2]
            } else {
                99999
            };
            let w = if k > 2 {
                runs[k - 2] - runs[k - 3]
            } else {
                99999
            };
            if x <= y + z || (k > 2 && w <= x + y) || l == 8192 {
                if x < z {
                    k -= 1;
                }
            } else if y > z {
                break;
            }
            merge(&mut a, &mut tmp, runs[k - 1], runs[k], runs[k + 1]);
            for j in k..top {
                runs[j] = runs[j + 1];
            }
            top -= 1;
        }
    }
    digest(&a, 8192)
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
        result = mix(result, case_timsort(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
