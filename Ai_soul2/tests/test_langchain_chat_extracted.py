import os
import sys
import pymysql
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from langchain_chat import DatabaseManager
def test_vector_store_and_dialogue_tables(
    host: str = '116.62.169.49',
    port: int = 3306,
    user: str = 'AI_soul',
    password: str = 'AI_soul123',
    database: str = 'AI_soul',
    charset: str = 'utf8mb4'
):
    print("=== 开始测试 vector_store 和 dialogue 表连通性 ===")
    dbm = DatabaseManager(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        charset=charset,
        use_existing_tables=True
    )
    conn = dbm._get_connection()
    cursor = conn.cursor()
    results = {}
    try:
        cursor.execute("SELECT DATABASE()")
        current_db = cursor.fetchone()
        current_db = current_db[0] if current_db else None
        print(f" 当前连接的数据库: {current_db}")
        results['current_database'] = current_db
    except Exception as e:
        print(f" 无法获取当前数据库: {e}")
        results['current_database'] = None
    try:
        cursor.execute("SELECT * FROM vector_store LIMIT 5")
        rows = cursor.fetchall()
        print(f" vector_store 查询成功, 返回 {len(rows)} 行")
        results['vector_store'] = rows
    except Exception as e:
        print(f" vector_store 查询失败: {e}")
        results['vector_store'] = None
    try:
        cursor.execute("SELECT COUNT(1) FROM information_schema.tables WHERE table_schema = DATABASE() AND table_name = 'dialogue_id'")
        exists = cursor.fetchone()
        exists_flag = bool(exists and exists[0])
        print(f"ℹ dialogue_id 表存在: {exists_flag}")
        results['dialogue_id_exists'] = exists_flag
    except Exception as e:
        print(f" 检查 dialogue_id 表失败: {e}")
        results['dialogue_id_exists'] = False
    try:
        cursor.execute("SELECT COUNT(1) FROM information_schema.tables WHERE table_schema = DATABASE() AND table_name = 'dialogue_record'")
        exists = cursor.fetchone()
        exists_flag = bool(exists and exists[0])
        print(f"ℹ dialogue_record 表存在: {exists_flag}")
        results['dialogue_record_exists'] = exists_flag
    except Exception as e:
        print(f" 检查 dialogue_record 表失败: {e}")
        results['dialogue_record_exists'] = False
    cursor.close()
    conn.close()
    print("=== 测试结束 ===")
    assert results.get('vector_store') is not None
if __name__ == '__main__':
    test_vector_store_and_dialogue_tables()
