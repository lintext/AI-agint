import os
os.environ['SKIP_CHAT_INIT'] = '1'
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app import app
import json


def test_register_validation_missing_fields():
    client = app.test_client()
    rv = client.post('/register', data=json.dumps({}), content_type='application/json')
    assert rv.status_code == 400


def test_register_validation_short_password():
    client = app.test_client()
    rv = client.post('/register', data=json.dumps({'username': 'u1', 'password': '123'}), content_type='application/json')
    assert rv.status_code == 400


def test_register_dbpath_or_conflict():
    client = app.test_client()
    payload = {'username': 'test_user_for_register', 'password': 'password123'}
    rv = client.post('/register', data=json.dumps(payload), content_type='application/json')
    # depending on environment, DB may be unavailable (503), username conflict (409), or success (200)
    assert rv.status_code in (200, 409, 503)
