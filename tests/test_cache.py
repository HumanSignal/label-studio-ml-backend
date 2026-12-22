import sqlite3
from label_studio_ml.cache import SqliteCache


def test_sqlite_cache_sees_writes_from_other_process(tmp_path):
    cache = SqliteCache(str(tmp_path))
    cache['1', 'model_version'] = '0.0.1'
    assert cache['1', 'model_version'] == '0.0.1'

    # Another worker process writes to the same SQLite file
    with sqlite3.connect(cache.db_name) as conn:
        conn.execute('REPLACE INTO cache (project_id, key, value) VALUES (?, ?, ?);',
                     ('1', 'model_version', '0.0.2'))

    assert cache['1', 'model_version'] == '0.0.2'
