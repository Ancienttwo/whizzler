// Linked only into the correctness check, never into a timed executable.
#include <assert.h>
#include <stdint.h>
#include <string.h>

extern size_t paired_terms(const uint8_t *, size_t, uint8_t *, size_t);
extern size_t paired_pcm(const int16_t *, size_t, float *, size_t);

int main(void) {
    static int16_t pcm[65536];
    static float out[65536];
    for (int i = 0; i < 65536; ++i) pcm[i] = (int16_t)(i - 32768);
    assert(paired_pcm(pcm, 65536, out, 65535) == 0);
    for (size_t n = 0; n < 40; ++n) {
        assert(paired_pcm(pcm, n, out, n) == n);
        for (size_t i = 0; i < n; ++i) assert(out[i] == pcm[i] / 32768.0f);
    }
    assert(paired_pcm(pcm, 65536, out, 65536) == 65536);
    for (int i = 0; i < 65536; ++i) assert(out[i] == pcm[i] / 32768.0f);

    uint8_t terms[64];
    for (int c = 0; c < 256; ++c) {
        const uint8_t query[] = {'A', (uint8_t)c, '9'};
        const int part = c >= 128 || c == '_' || (c >= 'A' && c <= 'Z') ||
                         (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        const uint8_t joined[] = {'"', 'A', (uint8_t)c, '9', '"', '*'};
        const uint8_t split[] = "\"A\"* \"9\"*";
        const size_t size = part ? sizeof(joined) : sizeof(split) - 1;
        assert(paired_terms(query, sizeof(query), terms, sizeof(terms)) == size);
        assert(!memcmp(terms, part ? joined : split, size));
        assert(!paired_terms(query, sizeof(query), terms, 1));
    }
    assert(!paired_terms((const uint8_t *)"...", 3, terms, sizeof(terms)));
}
