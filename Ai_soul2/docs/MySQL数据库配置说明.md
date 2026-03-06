# MySQL数据库配置说明
本文档详细说明如何配置和使用MySQL数据库。
## 目录
1. [安装MySQL](#安装mysql)
2. [安装Python依赖](#安装python依赖)
3. [配置数据库连接](#配置数据库连接)
4. [创建数据库](#创建数据库)
5. [使用示例](#使用示例)
6. [常见问题](#常见问题)
---
## 安装MySQL
### Windows系统
1. 下载MySQL安装包：https://dev.mysql.com/downloads/mysql/
2. 运行安装程序，选择"Developer Default"或"Server only"
3. 设置root用户密码
4. 完成安装
---
## 安装Python依赖
安装MySQL连接库（二选一）：
```bash
# 方式1：使用pymysql（推荐）
pip install pymysql
# 方式2：使用mysql-connector-python
pip install mysql-connector-python
# 或安装所有依赖
pip install -r requirements_langchain.txt
```
---
## 配置数据库连接
### 方法1：使用配置文件（推荐）
编辑 `db_config.py` 文件：
```python
MYSQL_CONFIG = {
    'host': 'localhost',        # MySQL服务器地址
    'port': 3306,               # MySQL端口
    'user': 'root',             # MySQL用户名
    'password': 'your_password', # MySQL密码
    'database': 'chat_db',       # 数据库名称
    'charset': 'utf8mb4',       # 字符集
}
```
### 方法2：使用环境变量（更安全）
在系统环境变量中设置：
```bash
# Windows PowerShell
$env:MYSQL_HOST="localhost"
$env:MYSQL_PORT="3306"
$env:MYSQL_USER="root"
$env:MYSQL_PASSWORD="root123"
$env:MYSQL_DATABASE="natural scienceb"
```
### 方法3：直接在代码中配置
```python
from langchain_chat import LangChainChatSystem
chat_system = LangChainChatSystem(
    db_host='localhost',
    db_port=3306,
    db_user='root',
    db_password='your_password',
    db_database='chat_db',
    db_charset='utf8mb4'
)
```
---
## 创建数据库
### 方法1：使用MySQL命令行
```bash
# 登录MySQL
mysql -u root -p
# 创建数据库
CREATE DATABASE chat_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
# 退出
EXIT;
```
### 方法2：使用代码自动创建
系统会在首次运行时自动创建表结构，但需要先手动创建数据库：
```python
import pymysql
# 连接到MySQL服务器（不指定数据库）
conn = pymysql.connect(
    host='localhost',
    port=3306,
    user='root',
    password='your_password',
    charset='utf8mb4'
)
cursor = conn.cursor()
# 创建数据库
cursor.execute("CREATE DATABASE IF NOT EXISTS chat_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
cursor.close()
conn.close()
```
---
## 使用示例
### 示例1：使用配置文件
```python
from langchain_chat import LangChainChatSystem
from db_config import MYSQL_CONFIG
# 使用配置文件中的设置
chat_system = LangChainChatSystem(
    model_name="qwen2.5:8b",
    db_config=MYSQL_CONFIG
)
# 进行对话
result = chat_system.chat("你好")
print(result['response'])
```
### 示例2：直接指定参数
```python
from langchain_chat import LangChainChatSystem
chat_system = LangChainChatSystem(
    model_name="qwen2.5:8b",
    db_host='localhost',
    db_port=3306,
    db_user='root',
    db_password='your_password',
    db_database='chat_db'
)
result = chat_system.chat("你好")
print(result['response'])
```
### 示例3：使用环境变量
```python
import os
from langchain_chat import LangChainChatSystem
# 从环境变量读取配置
db_config = {
    'host': os.getenv('MYSQL_HOST', 'localhost'),
    'port': int(os.getenv('MYSQL_PORT', 3306)),
    'user': os.getenv('MYSQL_USER', 'root'),
    'password': os.getenv('MYSQL_PASSWORD', ''),
    'database': os.getenv('MYSQL_DATABASE', 'chat_db'),
    'charset': 'utf8mb4'
}
chat_system = LangChainChatSystem(
    model_name="qwen2.5:8b",
    db_config=db_config
)
```
---
## 数据库表结构
系统会自动创建 `conversations` 表，结构如下：
```sql
CREATE TABLE conversations (
    id INT AUTO_INCREMENT PRIMARY KEY,
    conversation_id VARCHAR(255) NOT NULL,
    query TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    metadata JSON,
    INDEX idx_conversation_id (conversation_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```
### 字段说明
- `id`: 主键，自增整数
- `conversation_id`: 对话ID，用于标识不同的对话会话
- `query`: 用户问题
- `response`: AI回复
- `created_at`: 创建时间，自动更新
- `metadata`: 元数据，JSON格式
---
## 常见问题
### Q1: 连接MySQL失败
**错误信息**：`(2003, "Can't connect to MySQL server")`
**解决方法**：
1. 检查MySQL服务是否启动
   ```bash
   # Windows
   net start MySQL
   # Linux
   sudo systemctl start mysql
   # Mac
   brew services start mysql
   ```
2. 检查防火墙设置
3. 确认host、port、user、password是否正确
### Q2: 数据库不存在
**错误信息**：`(1049, "Unknown database 'chat_db'")`
**解决方法**：
```sql
CREATE DATABASE chat_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```
### Q3: 权限不足
**错误信息**：`(1045, "Access denied for user")`
**解决方法**：
```sql
-- 授予权限
GRANT ALL PRIVILEGES ON chat_db.* TO 'your_user'@'localhost';
FLUSH PRIVILEGES;
```
### Q4: 字符编码问题
**解决方法**：
- 确保数据库使用 `utf8mb4` 字符集
- 确保连接时指定 `charset='utf8mb4'`
### Q5: JSON类型不支持（MySQL 5.6及以下）
**解决方法**：
系统会自动检测并使用TEXT类型替代JSON类型，兼容旧版本MySQL。
### Q6: 如何查看数据库中的数据？
```python
from langchain_chat import DatabaseManager
from db_config import MYSQL_CONFIG
db_manager = DatabaseManager(db_config=MYSQL_CONFIG)
# 执行SQL查询
results = db_manager.execute_sql("SELECT * FROM conversations LIMIT 10")
for row in results:
    print(row)
```
### Q7: 如何备份数据库？
```bash
# 使用mysqldump
mysqldump -u root -p chat_db > chat_db_backup.sql
# 恢复数据库
mysql -u root -p chat_db < chat_db_backup.sql
```
### Q8: 如何迁移数据？
如果需要从SQLite迁移到MySQL：
1. 导出SQLite数据
2. 转换为MySQL格式
3. 导入到MySQL
或使用数据迁移工具。
---
## 性能优化建议
1. **索引优化**：系统已自动在 `conversation_id` 字段创建索引
2. **连接池**：对于高并发场景，建议使用连接池
3. **定期清理**：定期清理旧的对话记录
4. **分区表**：对于大量数据，可以考虑使用分区表
---
## 安全建议
1. **不要将密码硬编码在代码中**：使用环境变量或配置文件
2. **使用专用数据库用户**：不要使用root用户
3. **限制数据库权限**：只授予必要的权限
4. **使用SSL连接**：生产环境建议启用SSL
5. **定期备份**：定期备份数据库
---
## 相关文件
- `db_config.py` - MySQL配置文件
- `langchain_chat.py` - 主程序文件，包含 `DatabaseManager` 类
- `requirements_langchain.txt` - 依赖包列表
---
## 技术支持
如有问题，请查看：
- 代码注释：`langchain_chat.py` 中的 `DatabaseManager` 类
- 使用示例：`example_usage.py`
- README文档：`README_langchain.md`
