# LangChain多轮对话系统

基于LangChain的智能对话系统，支持多轮对话、知识库检索、SQL查询和网络搜索。

## 功能特性

1. **多轮对话管理** - 支持上下文连贯的多轮对话
2. **对话记录查询** - 可以查询历史对话记录
3. **智能检索** - 优先从向量数据库检索，无结果时进行SQL查询或网络搜索
4. **SQL查询** - 查询数据库信息（查询范围不包括敏感表）
5. **网络搜索** - 知识库和SQL查询都没有时自动搜索网络
6. **自动学习** - 网络搜索后自动保存到知识库并向量化
7. **问题分类** - 自动对用户问题进行分类
8. **回答分类** - 自动对AI回答进行分类
9. **学校关联** - 默认关联"湖北职业技术学院"

## 文件说明

- `langchain_chat.py` - 核心对话系统（命令行界面）
- `app.py` - Web应用（Flask）
- `apikey.py` - API密钥配置
- `requirements_langchain.txt` - 依赖包列表
- `templates/index.html` - Web界面模板
- `项目需求.md` - 项目需求文档

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements_langchain.txt
```

### 2. 配置API密钥

编辑 `apikey.py`，填入您的API密钥：

```python
qwen_api_key = 'your-api-key'
qwen_api_base_url = 'https://api.siliconflow.cn/v1'
```

### 3. 运行方式

#### 方式1：命令行界面

```bash
python langchain_chat.py
```

#### 方式2：Web界面

```bash
python app.py
```

然后在浏览器中访问：`http://127.0.0.1:5000`

## 数据库配置

系统使用MySQL数据库，推荐通过 `db_config.py` 或环境变量进行统一配置。

方法1（推荐）：编辑 `db_config.py`（项目根目录）中的 `MYSQL_CONFIG`：

```python
MYSQL_CONFIG = {
	'host': '116.62.169.49',
	'port': 3306,
	'user': 'AI_soul',
	'password': 'AI_soul123',
	'database': 'AI_soul',
	'charset': 'utf8mb4',
}
```

方法2（安全）：使用环境变量覆盖：

```powershell
$env:DB_HOST='116.62.169.49'
$env:DB_PORT='3306'
$env:DB_USER='AI_soul'
$env:DB_PASSWORD='AI_soul123'
$env:DB_NAME='AI_soul'
$env:DB_CHARSET='utf8mb4'
```

说明：`langchain_chat.py` 中的 `DatabaseManager` 会优先读取 `db_config.MYSQL_CONFIG`（若存在），然后再使用函数参数或默认值。推荐使用 `db_config.py` 或环境变量来统一项目配置。

## 分类说明

### 问题分类
1. 学术问题
2. 生活咨询
3. 技术问题
4. 学校相关
5. 其他

### 回答分类
1. 知识性回答
2. 指导性回答
3. 建议性回答
4. 信息查询
5. 其他

## 技术栈

- LangChain - 对话框架
- Qwen/Qwen3-8B - 语言模型
- ChromaDB - 向量数据库
- MySQL - 关系数据库
- Flask - Web框架

## 注意事项

1. 确保MySQL数据库已启动并配置正确
2. 首次运行可能需要下载模型，请耐心等待
3. API密钥请妥善保管，不要提交到代码仓库

