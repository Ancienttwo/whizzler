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
    if a < b { a } else { b }
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

fn mag(a: i64) -> i64 {
    if a < 0 { -a } else { a }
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

// Four-bit adaptive differential PCM with a saturating predictor.
fn case_adpcm(seed: i64) -> i64 {
    let n = 16384;
    let x = samples(seed, n, 65536);
    let mut step = 128;
    let mut predictor = 0;
    let mut h = 0;
    for i in 0..n {
        let delta = x[i] - 32768 - predictor;
        let code = lo(7, mag(delta) * 4 / step);
        let d = (2 * code + 1) * step / 8;
        if delta < 0 {
            predictor -= d;
            h = mix(h, code + 8);
        } else {
            predictor += d;
            h = mix(h, code);
        }
        predictor = hi(-32768, lo(32767, predictor));
        if code < 4 {
            step = hi(16, step * 7 / 8);
        } else {
            step = lo(32768, step * (code + 5) / 8);
        }
    }
    mix(h, predictor)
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
        result = mix(result, case_adpcm(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
