# 项目概览（简洁版）
此文件为项目主要功能的精简说明，便于快速上手与测试。
## 核心功能
- 多轮对话系统（LangChain + Qwen）
- 向量数据库检索（ChromaDB）与知识库同步
- 结构化表直连查询（activity、job_postings、news）
- 自然语言→SQL 生成（启发式规则与关键词抽取）
- 排行/聚合类查询支持（如阅读量最高、参与人数最多、薪资最高）
## 常用位置
- 主入口（交互式）：`langchain_chat.py`
- NL→SQL 辅助：`nl2sql_helper.py`
- 集成测试入口：`app_core.py`
- 测试（pytest）：`tests/` 目录
- 文档主摘要：`docs/OVERVIEW.md`
## 运行测试
1. 激活虚拟环境
```powershell
& ".venv\Scripts\Activate.ps1"
```
2. 安装依赖（开发）
```powershell
pip install -r requirements_langchain.txt
pip install -r requirements_dev.txt
```
3. 运行 pytest
```powershell
pytest -q
```
## 说明与建议
- 为了减少文档噪声，完整文档已汇总到 `docs/OVERVIEW.md`，更详细的历史文档保留在 `docs/` 下的各文件中。
- 若需将薪资字段标准化以便 SQL 层直接排序，建议新增数据库字段 `min_salary_k` / `max_salary_k` 并做一次离线迁移。
