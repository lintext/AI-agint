import sys
import os
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from nl2sql_helper import nl_to_sql
from langchain_chat import DatabaseManager, LangChainChatSystem
from apikey import qwen_api_key, qwen_api_base_url
def run_news_top_test():
    print('\n=== news top test ===')
    query = '阅读量最高的新闻是哪个'
    sql = nl_to_sql('news', query, limit=10)
    print('Generated SQL:\n', sql)
    db = DatabaseManager()
    rows = db.execute_sql(sql)
    print('Returned', len(rows), 'rows')
    if rows:
        print(rows[0])
def run_nl2sql_rules_test():
    print('\n=== nl2sql rules test ===')
    examples = [
        ('news', '阅读量最高的新闻是哪个'),
        ('job_postings', '最新发布的岗位有哪些'),
        ('job_postings', '薪资最高的岗位有哪些'),
        ('activity', '参与人数最多的活动是哪一个')
    ]
    for table, q in examples:
        print('\n---')
        print('table:', table)
        print('query:', q)
        print(nl_to_sql(table, q, limit=10))
def run_job_salary_test():
    print('\n=== job salary ranking test ===')
    try:
        chat = LangChainChatSystem(api_key=qwen_api_key, api_base_url=qwen_api_base_url)
    except Exception as e:
        print('Failed to init LangChainChatSystem:', e)
        return
    query = '薪资最高的岗位有哪些'
    resp, has = chat._query_table_direct('job_postings', query)
    print('Has data:', has)
    print('Response:\n', resp)
def run_all_tests():
    run_news_top_test()
    run_nl2sql_rules_test()
    run_job_salary_test()
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='App core CLI')
    parser.add_argument('--run-tests', action='store_true', help='Run internal tests (pytest)')
    parser.add_argument('--interactive', action='store_true', help='Start interactive LangChain chat')
    args = parser.parse_args()

    if args.run_tests:
        # invoke pytest programmatically
        import subprocess
        subprocess.run([sys.executable, '-m', 'pytest', '-q'])
    elif args.interactive:
        # start interactive chat
        from langchain_chat import interactive_chat
        try:
            from apikey import qwen_api_key, qwen_api_base_url
        except Exception:
            qwen_api_key, qwen_api_base_url = None, None
        if qwen_api_key and qwen_api_base_url:
            interactive_chat(qwen_api_key, qwen_api_base_url)
        else:
            print('API key not configured in apikey.py; cannot start interactive mode.')
    else:
        run_all_tests()
