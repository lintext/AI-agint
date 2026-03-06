qwen_api_key = 'sk-odxjpbdgtdidimrzdfqzympizuswfyanpvlidayatrkpqkfa'  # Qwen API密钥
qwen_api_base_url = 'https://api.siliconflow.cn/v1'  # API服务地址，根据实际API服务提供商调整
mdstt_api_key = 'ms-6873f236-7b80-4629-afd0-617ac347b89d'
DASH_SCOPE_API_KEY = "sk-3bb655d974084678beac1f957b1dc61b"
try:
	import dashscope
	dashscope.api_key = DASH_SCOPE_API_KEY
except Exception:
	pass