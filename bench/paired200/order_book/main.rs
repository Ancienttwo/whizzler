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

fn digest(a: &Ints, n: i64) -> i64 {
    let mut h = 0;
    for i in 0..n {
        h = mix(h, a[i]);
    }
    h
}

// Price-level book. Cross incoming limit orders at the best resting price.
fn case_order_book(seed: i64) -> i64 {
    let mut bid = ints(128, 0);
    let mut ask = ints(128, 0);
    let mut high = -1;
    let mut low = 128;
    let mut s = seed;
    let mut h = 0;
    for _j in 0..16384 {
        s = next(s);
        let price = s % 128;
        s = next(s);
        let mut size = 1 + s % 50;
        if s % 2 == 0 {
            while size > 0 && low <= price {
                let fill = lo(ask[low], size);
                size -= fill;
                ask[low] -= fill;
                h = mix(h, low * 100 + fill);
                while low < 128 && ask[low] == 0 {
                    low += 1;
                }
            }
            if size > 0 {
                bid[price] += size;
                high = hi(high, price);
            }
        } else {
            while size > 0 && high >= price {
                let fill = lo(bid[high], size);
                size -= fill;
                bid[high] -= fill;
                h = mix(h, high * 100 + fill);
                while high >= 0 && bid[high] == 0 {
                    high -= 1;
                }
            }
            if size > 0 {
                ask[price] += size;
                low = lo(low, price);
            }
        }
    }
    mix(mix(h, digest(&bid, 128)), digest(&ask, 128))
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
        result = mix(result, case_order_book(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
