import os
os.environ['SKIP_CHAT_INIT']='1'
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app import app
import json
def run_test():
    client = app.test_client()
    payload = {
        'query': '播放测试音频',
        'conversation_id': 'testconv',
        'user_id': 0,
        'voice_param': None
    }
    rv = client.post('/api/chat', data=json.dumps(payload), content_type='application/json')
    print('STATUS:', rv.status_code)
    print(rv.get_data(as_text=True))
if __name__ == '__main__':
    run_test()
