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

fn samples(seed: i64, n: i64, limit: i64) -> Ints {
    let mut a = ints(n, 0);
    let mut s = seed;
    for i in 0..n {
        s = next(s);
        a[i] = s % limit;
    }
    a
}

// PackBits signed control bytes followed by the packet payload.
fn case_packbits(seed: i64) -> i64 {
    let mut a = samples(seed, 16384, 256);
    for j in 1..16384 {
        if a[j] < 104 {
            a[j] = a[j - 1];
        }
    }
    let mut i = 0;
    let mut h = 0;
    while i < 16384 {
        let start = i;
        i += 1;
        if i + 1 < 16384 && a[i] == a[start] && a[i + 1] == a[start] {
            while i < 16384 && i - start < 128 && a[i] == a[start] {
                i += 1;
            }
            h = mix(mix(h, 1 - (i - start)), a[start]);
        } else {
            while i < 16384 && i - start < 128 {
                if i + 2 < 16384 && a[i] == a[i + 1] && a[i] == a[i + 2] {
                    break;
                }
                i += 1;
            }
            h = mix(h, i - start - 1);
            for j in start..i {
                h = mix(h, a[j]);
            }
        }
    }
    h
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
        result = mix(result, case_packbits(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
