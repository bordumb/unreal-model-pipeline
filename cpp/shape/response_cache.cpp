// Cache factored system responses in SQLite.
// Cached unit responses depend only on the elastic operator, never a photo.
// One SQLite file per operator digest. Each batch is committed atomically.
#include "core/core.h"
#include <sqlite3.h>
#include <zlib.h>
#include <cstring>
#include <vector>
#include <memory>
#include <algorithm>

namespace {
using DB = std::unique_ptr<sqlite3, decltype(&sqlite3_close)>;
using Stmt = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;
void check(sqlite3 *db, int status) {
    if (status != SQLITE_OK)
        throw std::runtime_error(db ? sqlite3_errmsg(db) : "cannot open response cache");
}
Stmt prepare(sqlite3 *db, const char *sql) {
    sqlite3_stmt *s = nullptr;
    check(db, sqlite3_prepare_v2(db, sql, -1, &s, nullptr));
    return Stmt(s, sqlite3_finalize);
}
unsigned long checksum(int id, const void *data, int bytes) {
    auto seed = crc32(0, reinterpret_cast<const Bytef *>(&id), sizeof(id));
    return crc32(seed, static_cast<const Bytef *>(data), bytes);
}
} // namespace

extern "C" int ll_cached(void *handle, const char *file, int n, int count, const int *indices, float *dest,
                         int *hits) {
    return checked([&] {
        require(n > 0 && n < INT32_MAX / 4 && count > 0 && indices && dest && hits && file,
                "invalid response cache");
        int bytes = n * 4;
        sqlite3 *raw = nullptr;
        int rc = sqlite3_open_v2(file, &raw, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr);
        DB db(raw, sqlite3_close);
        check(raw, rc);
        check(raw, sqlite3_busy_timeout(raw, 30000));
        auto sql = [&](const char *text) { check(raw, sqlite3_exec(raw, text, nullptr, nullptr, nullptr)); };
        sql("CREATE TABLE IF NOT EXISTS responses(id INTEGER PRIMARY KEY, data BLOB NOT NULL, crc INTEGER "
            "NOT NULL)");
        auto find = prepare(raw, "SELECT data,crc FROM responses WHERE id=?");
        std::vector<int> missing, slots;
        *hits = 0;
        for (int j = 0; j < count; j++) {
            int id = indices[j];
            require(id >= 0 && id < n, "invalid cache vertex");
            check(raw, sqlite3_bind_int(find.get(), 1, id));
            int row = sqlite3_step(find.get());
            if (row != SQLITE_ROW && row != SQLITE_DONE)
                check(raw, row);
            auto data = row == SQLITE_ROW ? sqlite3_column_blob(find.get(), 0) : nullptr;
            if (data && sqlite3_column_bytes(find.get(), 0) == bytes &&
                checksum(id, data, bytes) ==
                    static_cast<unsigned long>(sqlite3_column_int64(find.get(), 1))) {
                memcpy(dest + size_t(j) * n, data, bytes);
                ++*hits;
            } else {
                missing.push_back(id);
                slots.push_back(j);
            }
            check(raw, sqlite3_reset(find.get()));
        }
        if (missing.empty())
            return;
        auto insert = prepare(raw, "INSERT OR REPLACE INTO responses VALUES(?,?,?)");
        constexpr int block = 128;
        std::vector<float> buffer(size_t(n) * std::min<int>(block, missing.size()));
        for (int start = 0; start < int(missing.size()); start += block) {
            int width = std::min<int>(block, int(missing.size()) - start);
            if (ll_solve(handle, width, missing.data() + start, buffer.data()))
                throw std::runtime_error(ll_error());
            sql("BEGIN IMMEDIATE");
            for (int k = 0; k < width; k++) {
                int id = missing[start + k];
                float *data = buffer.data() + size_t(k) * n;
                memcpy(dest + size_t(slots[start + k]) * n, data, bytes);
                check(raw, sqlite3_bind_int(insert.get(), 1, id));
                check(raw, sqlite3_bind_blob(insert.get(), 2, data, bytes, SQLITE_TRANSIENT));
                check(raw, sqlite3_bind_int64(insert.get(), 3, checksum(id, data, bytes)));
                int row = sqlite3_step(insert.get());
                if (row != SQLITE_DONE)
                    check(raw, row);
                check(raw, sqlite3_reset(insert.get()));
            }
            sql("COMMIT");
        }
    });
}
