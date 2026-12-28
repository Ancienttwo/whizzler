// Independent checksum oracle. No timers or code shared with either kernel.
#include <cstdint>
#include <iostream>

int main() {
    std::int64_t a, b, c;
    while (std::cin >> a >> b >> c) {
        const double cx = double(a) / 1e17, cy = double(b) / 1e17, step = double(c) / 1e17;
        std::uint32_t h = 0;
        for (int row = 0; row < 360; ++row) {
            for (int col = 0; col < 640; ++col) {
                const double re = cx + (col - 319.5) * step;
                const double im = cy - (row - 179.5) * step;
                double u = 0, v = 0;
                unsigned k = 0;
                for (; k < 192; ++k) {
                    if (u * u + v * v > 4.0) break;
                    const double uv = u * v;
                    u = u * u - v * v + re;
                    v = uv + uv + im;
                }
                h = (h * 1000003U) ^ k;
            }
        }
        std::cout << h << '\n';
    }
}
