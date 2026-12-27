// The exact same host object is linked into all three component benchmarks.
// The language-specific objects implement only FTS prefix quoting and PCM conversion.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sqlite3.h>

extern size_t paired_terms(const uint8_t *, size_t, uint8_t *, size_t);
extern size_t paired_pcm(const int16_t *, size_t, float *, size_t);

// Hex ASR shim ABI at 45a1083032b7. No vocabulary, timestamps, language or context.
extern uint64_t hex_asr_shim_load(const char *, size_t, uint64_t, uint64_t,
                                  uint64_t *, size_t, uint8_t *, size_t);
extern int64_t hex_asr_shim_transcribe(
    uint64_t, const float *, size_t, const char *, size_t, uint32_t, uint32_t,
    const char *, size_t, const int32_t *, size_t, const int32_t *, size_t,
    const int32_t *, size_t, const int32_t *, size_t, uint64_t *, size_t, uint8_t *, size_t);
extern void hex_asr_shim_free(uint64_t);

#define CHECK(ok) do { if (!(ok)) { fprintf(stderr, "failed at %d: %s\n", __LINE__, #ok); exit(1); } } while (0)

static void history(const char *path, const char *query) {
    sqlite3 *db = NULL;
    sqlite3_stmt *q = NULL;
    size_t len = strlen(query);
    CHECK(len <= 16384);
    uint8_t terms[5 * 16384];
    size_t n = paired_terms((const uint8_t *)query, len, terms, sizeof(terms));
    CHECK(n <= sizeof(terms));
    CHECK(sqlite3_libversion_number() == 3055000);
    CHECK(sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW, NULL) == SQLITE_OK);
    CHECK(sqlite3_busy_timeout(db, 5000) == SQLITE_OK);
    CHECK(sqlite3_exec(db, "PRAGMA trusted_schema=OFF; PRAGMA foreign_keys=ON;", NULL, NULL, NULL) == SQLITE_OK);
    CHECK(sqlite3_prepare_v2(db, "PRAGMA user_version", -1, &q, NULL) == SQLITE_OK);
    CHECK(sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int(q, 0) == 3);
    CHECK(sqlite3_finalize(q) == SQLITE_OK);
    CHECK(sqlite3_prepare_v2(db, "SELECT total_dictations, total_words, total_audio_ms, total_audio_bytes "
                                  "FROM transcript_stats WHERE id=1", -1, &q, NULL) == SQLITE_OK);
    CHECK(sqlite3_step(q) == SQLITE_ROW);
    printf("Hex history: %lld dictations, %lld words (%s)\n",
           sqlite3_column_int64(q, 0), sqlite3_column_int64(q, 1), path);
    CHECK(sqlite3_finalize(q) == SQLITE_OK);
    const char *join = n ? "JOIN transcripts_fts f ON t.id=f.rowid WHERE transcripts_fts MATCH ?1" : "";
    char sql[512];
    int count = snprintf(sql, sizeof(sql), "SELECT t.id,t.created_ms,t.raw_text,t.final_text,t.app_bundle,"
        "t.model_name,t.duration_ms,t.asr_ms,t.word_count,t.audio_path,t.audio_bytes,t.prev_final_text,"
        "t.cleanup_ms FROM transcripts t %s ORDER BY t.created_ms DESC,t.id DESC LIMIT 25", join);
    CHECK(count > 0 && (size_t)count < sizeof(sql));
    CHECK(sqlite3_prepare_v2(db, sql, -1, &q, NULL) == SQLITE_OK);
    if (n) CHECK(sqlite3_bind_text(q, 1, (const char *)terms, (int)n, SQLITE_STATIC) == SQLITE_OK);
    int rc;
    while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
        const unsigned char *app = sqlite3_column_text(q, 4), *text = sqlite3_column_text(q, 3);
        CHECK(app && text);
        printf("  #%lld [%s] %lldw %lldms->%lldms | %s\n", sqlite3_column_int64(q, 0), app,
               sqlite3_column_int64(q, 8), sqlite3_column_int64(q, 6), sqlite3_column_int64(q, 7), text);
    }
    CHECK(rc == SQLITE_DONE);
    CHECK(sqlite3_finalize(q) == SQLITE_OK);
    CHECK(sqlite3_close(db) == SQLITE_OK);
}

static void transcribe(const char *path) {
    // The benchmark extracts the identical mono PCM16 payload once, outside the timer.
    FILE *f = fopen(path, "rb");
    CHECK(f && fseek(f, 0, SEEK_END) == 0);
    long size = ftell(f);
    CHECK(size > 0 && size % 2 == 0 && size <= 32000 * 600);
    rewind(f);
    size_t n = (size_t)size / 2;
    int16_t *raw = malloc(n * sizeof(*raw));
    float *pcm = malloc(n * sizeof(*pcm));
    CHECK(raw && pcm && fread(raw, sizeof(*raw), n, f) == n);
    CHECK(fclose(f) == 0);
    CHECK(paired_pcm(raw, n, pcm, n) == n);
    free(raw);
    const char *model = getenv("BLOOD_HEX_MODEL");
    CHECK(model && *model);
    uint8_t out[16384] = {0};
    uint64_t caps[7] = {0}, meta = 0;
    uint64_t handle = hex_asr_shim_load(model, strlen(model), 1, 0, caps, 7, out, sizeof(out));
    CHECK(handle && caps[6] == 1);
    int64_t len = hex_asr_shim_transcribe(handle, pcm, n, NULL, 0, 0, 0, NULL, 0, NULL, 0,
                                         NULL, 0, NULL, 0, NULL, 0, &meta, 1, out, sizeof(out));
    hex_asr_shim_free(handle);
    free(pcm);
    CHECK(len > 0 && (size_t)len <= sizeof(out));
    CHECK(fwrite(out, 1, (size_t)len, stdout) == (size_t)len);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        printf("Hex component benchmark (SQLite %s, transcribe 7547c1c)\n", sqlite3_libversion());
    } else if (argc == 6 && !strcmp(argv[1], "history") && !strcmp(argv[2], "--search")
               && !strcmp(argv[4], "--indexed-db")) {
        history(argv[5], argv[3]);
    } else if (argc == 3 && !strcmp(argv[1], "transcribe")) {
        transcribe(argv[2]);
    } else {
        return 2;
    }
    return 0;
}
