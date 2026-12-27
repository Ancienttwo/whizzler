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

// Decode a stream with malformed sequences, consuming one byte on an error.
fn case_utf8_decode(seed: i64) -> i64 {
    let a = samples(seed, 32768, 256);
    let mut i = 0;
    let mut h = 0;
    while i < 32768 {
        let c = a[i];
        let mut x = c;
        let mut need = 0;
        let mut minval = 0;
        if c >= 240 && c <= 244 {
            x = c & 7;
            need = 3;
            minval = 65536;
        } else if c >= 224 && c < 240 {
            x = c & 15;
            need = 2;
            minval = 2048;
        } else if c >= 194 && c < 224 {
            x = c & 31;
            need = 1;
            minval = 128;
        } else if c >= 128 {
            x = 65533;
        }
        i += 1;
        let mut k = 0;
        while k < need && i + k < 32768 && a[i + k] >= 128 && a[i + k] < 192 {
            x = x * 64 + a[i + k] - 128;
            k += 1;
        }
        if k != need || x < minval || x > 1114111 || (x >= 55296 && x <= 57343) {
            x = 65533;
        } else {
            i += k;
        }
        h = mix(h, x);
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
        result = mix(result, case_utf8_decode(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
