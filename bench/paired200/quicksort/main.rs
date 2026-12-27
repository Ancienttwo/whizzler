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

fn partition(a: &mut Ints, l: i64, r: i64) -> i64 {
    let mid = (l + r) / 2;
    exchange(&mut *a, mid, r - 1);
    let v = a[r - 1];
    let mut k = l;
    for i in l..r - 1 {
        if a[i] < v {
            exchange(&mut *a, i, k);
            k += 1;
        }
    }
    exchange(&mut *a, k, r - 1);
    k
}

fn quick(a: &mut Ints, l: i64, r: i64) {
    if r - l > 1 {
        let p = partition(&mut *a, l, r);
        quick(&mut *a, l, p);
        quick(&mut *a, p + 1, r);
    }
}

fn case_quicksort(seed: i64) -> i64 {
    let mut a = samples(seed, 8192, 65536);
    quick(&mut a, 0, 8192);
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
        result = mix(result, case_quicksort(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
