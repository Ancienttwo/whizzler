"""Directly indexable A64 structure transfers and deterministic boundary fuzzing."""
ARR = ("8b", "4h", "2s", "1d", "16b", "8h", "4s", "2d")
# ld1 / st1 have 7 list spellings (single, 2..4 explicit or range), and
# 33 writebacks including none, the implicit byte count and x0..x30.
MULTIPLE = 32 * 32 * 8 * 7 * 33 * 2
LANES = 32 * 32 * (16 + 8 + 4 + 2) * 33 * 2
PERIOD = MULTIPLE + LANES


def address(reg):
    return "sp" if reg == 31 else f"x{reg}"


def transfer(rank):
    rank, vt = divmod(rank, 32)
    rank, rn = divmod(rank, 32)
    rank, store = divmod(rank, 2)
    rank, post = divmod(rank, 33)
    mnemonic = "st1" if store else "ld1"
    lane = ""
    if rank < 8 * 7:
        form, arr = divmod(rank, 8)
        count = form + 1 if form < 4 else form - 2
        regs = [f"v{(vt + i) % 32}.{ARR[arr]}" for i in range(count)]
        reglist = ", ".join(regs) if form < 4 else f"{regs[0]}-{regs[-1]}"
        size = (8 if arr < 4 else 16) * count
    else:
        index = rank - 8 * 7
        for width, element in enumerate("bhsd"):
            if index < 16 >> width:
                break
            index -= 16 >> width
        reglist = f"v{vt}.{element}"
        lane = f"[{index}]"
        size = 1 << width
    suffix = ("", f", #{size}")[post] if post < 2 else f", x{post - 2}"
    return f"{mnemonic} {{{reglist}}}{lane}, [{address(rn)}]{suffix}"


def mutate(n):
    """Deliberately straddle legal limits. Only the oracle decides validity."""
    v, x = n % 32, (n >> 5) % 32
    size = (n >> 10) % 4
    addr = address(x)
    elem = "bhsd"[size]
    bound = 16 >> size
    k = (n >> 12) % 4
    which = (n >> 14) % 8
    if which == 0:
        return "Base", f"add x{v % 31}, x{x % 31}, #{(-2, 0, 4095, 4097)[k]}"
    if which == 1:
        return "Base", f"lsl w{v % 31}, w{x % 31}, #{(-1, 0, 31, 32)[k]}"
    if which == 2:
        return "NEON", f"ld1 {{v{v}.{elem}}}[{(-1, 0, bound-1, bound)[k]}], [{addr}]"
    if which == 3:
        return "NEON", f"st1 {{v{v}.16b}}, [{addr}], #{(0, 15, 16, 17)[k]}"
    if which == 4:
        return "NEON", f"ld1 {{v{v}.8h, v{(v+k)%32}.8h}}, [{addr}]"
    if which == 5:
        return "NEON", f"ld1 {{v{v}.4s}}, [{addr}], {('sp', 'xzr', 'x30', 'w2')[k]}"
    if which == 6:
        return "NEON", f"st1 {{v{v}.2d}}, [w{x}]"
    return "NEON", f"ld1 {{v{v}.16b-v{(v+k+2)%32}.16b}}, [{addr}]"


def generated(count, seed, start=0):
    # Multiplication by a unit modulo PERIOD permutes the entire space.
    # Every eighth slot is a separate seeded mutation, independent of chunking.
    for i in range(start, start + count):
        block, slot = divmod(i, 8)
        if slot == 7:
            n = ((block + seed) * 2654435761) & 0xffffffff
            yield mutate(n ^ (n >> 16))
        else:
            yield "NEON", transfer(((block * 7 + slot) * 104729 + seed) % PERIOD)
