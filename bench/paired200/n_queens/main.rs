// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn queens(mask: i64, cols: i64, left: i64, right: i64) -> i64 {
    if cols == mask {
        return 1;
    }
    let mut free = mask & (-1 ^ (cols | left | right));
    let mut total = 0;
    while free != 0 {
        let bit = free & (-free);
        free -= bit;
        total += queens(mask, cols | bit, (left | bit) << 1, (right | bit) >> 1);
    }
    total
}

fn case_n_queens(seed: i64) -> i64 {
    queens((1 << (10 + seed % 2)) - 1, 0, 0, 0)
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
        result = mix(result, case_n_queens(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
