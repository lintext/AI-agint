import os
MYSQL_CONFIG = {
    'host': os.environ.get('DB_HOST', '116.62.169.49'),
    'port': int(os.environ.get('DB_PORT', 3306)),
    'user': os.environ.get('DB_USER', 'AI_soul'),
    'password': os.environ.get('DB_PASSWORD', 'AI_soul123'),
    'database': os.environ.get('DB_NAME', 'AI_soul'),
    'charset': os.environ.get('DB_CHARSET', 'utf8mb4'),
}
LLM_CONFIG = {
    "api_key": os.environ.get("QWEN_API_KEY", ""),
    "api_base_url": os.environ.get("QWEN_API_BASE_URL", ""),
    "model_name": os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3-8B"),
}
TTS_CONFIG = {
    "dashscope_api_key": os.environ.get("DASH_SCOPE_API_KEY", ""),
}
if __name__ == '__main__':
    print('MYSQL_CONFIG:', MYSQL_CONFIG)
    print('LLM_CONFIG:', {**LLM_CONFIG, "api_key": f"len={len(LLM_CONFIG.get('api_key',''))}"})
    print('TTS_CONFIG:', {"dashscope_api_key": f"len={len(TTS_CONFIG.get('dashscope_api_key',''))}"})
