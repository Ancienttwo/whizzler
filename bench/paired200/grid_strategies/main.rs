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

// Parallel independent inventory strategies on a single shared price path.
fn case_grid_strategies(seed: i64) -> i64 {
    let mut anchor = ints(64, 100000);
    let mut pos = ints(64, 0);
    let mut cash = ints(64, 0);
    let mut s = seed;
    let mut price = 100000;
    for _i in 0..4096 {
        s = next(s);
        price += s % 81 - 40;
        for k in 0..64 {
            let gap = k + 12;
            if price >= anchor[k] + gap && pos[k] > -10 {
                pos[k] -= 1;
                cash[k] += price - 1;
                anchor[k] = price;
            } else if price <= anchor[k] - gap && pos[k] < 10 {
                pos[k] += 1;
                cash[k] -= price + 1;
                anchor[k] = price;
            }
        }
    }
    let mut h = 0;
    for j in 0..64 {
        h = mix(h, cash[j] + pos[j] * price);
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
        result = mix(result, case_grid_strategies(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
