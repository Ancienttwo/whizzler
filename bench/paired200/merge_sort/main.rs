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

fn mergesort(a: &mut Ints, tmp: &mut Ints, l: i64, r: i64) {
    if r - l > 1 {
        let m = (l + r) / 2;
        mergesort(&mut *a, &mut *tmp, l, m);
        mergesort(&mut *a, &mut *tmp, m, r);
        merge(&mut *a, &mut *tmp, l, m, r);
    }
}

fn case_merge_sort(seed: i64) -> i64 {
    let mut a = samples(seed, 8192, 65536);
    let mut tmp = ints(8192, 0);
    mergesort(&mut a, &mut tmp, 0, 8192);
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
        result = mix(result, case_merge_sort(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
