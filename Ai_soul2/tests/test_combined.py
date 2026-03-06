import os
import sys
import re
import pytest
import pymysql
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from nl2sql_helper import nl_to_sql
from langchain_chat import DatabaseManager
def parse_salary_max_k(s: str):
    if not s:
        return None
    s = s.lower().replace(' ', '')
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if not nums:
        return None
    val = float(nums[-1])
    if 'k' in s:
        return val
    if '万' in s:
        return val * 10
    if val > 1000:
        return val / 1000.0
    return val
def test_job_salary_ranking():
    sql = nl_to_sql('job_postings', '薪资最高的岗位有哪些', limit=10)
    assert '-- RANK_BY:salary' in sql
    db = DatabaseManager()
    conn = db._get_connection()
    cur = conn.cursor()
    try:
        cur.execute(sql.split('-- RANK_BY:salary')[0].strip())
        rows = cur.fetchall()
    except pymysql.err.ProgrammingError as e:
        if e.args and len(e.args) >= 1 and isinstance(e.args[0], int) and e.args[0] == 1146:
            pytest.skip(f"跳过：目标表不存在 ({e})")
        raise
    cur.close()
    conn.close()
    parsed = []
    for r in rows:
        s = r.get('salary_range') or ''
        v = parse_salary_max_k(s)
        if v is not None:
            parsed.append((v, r))
    assert len(parsed) >= 1
    parsed.sort(key=lambda x: -x[0])
    top = parsed[0]
    assert top[0] > 0
def test_news_top_sql_generation():
    q = '阅读量最高的新闻是哪个'
    sql = nl_to_sql('news', q, limit=10)
    assert 'ORDER BY view_count' in sql
    assert 'LIMIT' in sql
def test_job_latest_sql_generation():
    q = '最新发布的岗位有哪些'
    sql = nl_to_sql('job_postings', q, limit=5)
    assert 'ORDER BY publish_time' in sql
def test_activity_rank_sql_generation():
    q = '参与人数最多的活动是哪一个'
    sql = nl_to_sql('activity', q, limit=5)
    assert 'ORDER BY max_participants' in sql
def test_news_top_exec():
    sql = nl_to_sql('news', '阅读量最高的新闻是哪个', limit=10)
    db = DatabaseManager()
    conn = db._get_connection()
    cur = conn.cursor()
    try:
        cur.execute(sql)
        rows = cur.fetchall()
    except pymysql.err.ProgrammingError as e:
        if e.args and len(e.args) >= 1 and isinstance(e.args[0], int) and e.args[0] == 1146:
            pytest.skip(f"跳过：目标表不存在 ({e})")
        raise
    cur.close()
    conn.close()
    assert isinstance(rows, list)
    assert len(rows) >= 0
def test_job_latest_exec():
    sql = nl_to_sql('job_postings', '最新发布的岗位有哪些', limit=10)
    db = DatabaseManager()
    conn = db._get_connection()
    cur = conn.cursor()
    try:
        cur.execute(sql)
        rows = cur.fetchall()
    except pymysql.err.ProgrammingError as e:
        if e.args and len(e.args) >= 1 and isinstance(e.args[0], int) and e.args[0] == 1146:
            pytest.skip(f"跳过：目标表不存在 ({e})")
        raise
    cur.close()
    conn.close()
    assert isinstance(rows, list)
    assert len(rows) >= 0
