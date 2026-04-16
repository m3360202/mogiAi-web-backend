# CareerFace API（后端）

**Mogi / CareerFace** 的 HTTP API 服务：基于 **FastAPI** 的日语在线模拟面试与测评后端，负责面试会话、评估、语音与存储等业务能力，数据层默认对接 **PostgreSQL（含 Supabase）**。

## 功能概览

- **面试**：分段问答、会话与时间轴、实时房间（WebSocket）等能力（以当前路由实现为准）。
- **评估**：多维度评分与反馈、与面试流程对接的评估管线。
- **认证**：可与 **Supabase Auth**、JWT 等组合使用（见环境变量与 `app/core`）。
- **语音与媒体**：阿里云 NLS / OpenAI 等 ASR 策略、Google Cloud TTS（可选）、对象存储（Supabase Storage 等）。

## 技术栈

| 类别 | 选型 |
|------|------|
| 运行时 | Python **3.11**（推荐）或 **3.12**（须低于 3.14） |
| Web | FastAPI、Uvicorn |
| ORM | SQLAlchemy 2.x（Async） |
| 数据库 | PostgreSQL（`asyncpg`）；可与 Supabase 托管库共用 |
| 迁移 | Alembic |
| 缓存 / 限流 | Redis（可选） |
| 配置 | Pydantic Settings、`.env` |

> **重要**：请勿使用 **Python 3.14** 安装依赖。部分原生依赖（如 `numba`、`pillow` 等）在 3.14 上可能无可用预编译包，且与当前锁定版本不兼容。

## 环境要求

- Python **3.11+**（**&lt; 3.14**）
- PostgreSQL（或使用 Supabase 提供的连接串）
- **Redis**（可选，用于会话存储、限流等）
- 各 AI / 云服务 API Key（按功能按需配置）

## 快速开始

```bash
cd web-backend

python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

python -m pip install -U pip
python -m pip install -r requirements.txt
```

从示例环境文件复制并编辑：

```bash
cp .env.example .env
```

初始化数据库结构（需已配置 `DATABASE_URL`）：

```bash
python -m alembic upgrade head
```

启动开发服务（热重载、监听所有网卡）：

```bash
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

或直接：

```bash
python main.py
```

### 文档与健康检查

| 用途 | URL |
|------|-----|
| Swagger | http://localhost:8000/api/v1/docs |
| ReDoc | http://localhost:8000/api/v1/redoc |
| 健康检查 | http://localhost:8000/health |

## 本地开发说明（精简环境）

以下情况允许**不完整**填写云服务，便于仅验证进程与部分接口（**不代表生产可用**）：

- **Supabase**：若未配置 `SUPABASE_URL` / `SUPABASE_KEY`，服务会跳过 Supabase 客户端初始化；依赖 Supabase 数据库外表、存储或 Auth 的功能将不可用或降级。
- **Google Cloud TTS**：若未配置 `GOOGLE_APPLICATION_CREDENTIALS` 等有效凭证，TTS 客户端可能为空，相关接口在调用合成时会报错；进程仍可启动。

完整联调与上线前，请补齐 **数据库、Supabase（若使用）、ASR/TTS、各 LLM Key** 等配置。

## 环境变量（摘要）

详细说明见 `.env.example` 与下表。生产环境务必使用强随机 `SECRET_KEY` / `JWT_SECRET`，并限制 CORS 来源。

| 变量 | 说明 |
|------|------|
| `DATABASE_URL` | 异步 PostgreSQL 连接串，如 `postgresql+asyncpg://...` |
| `SECRET_KEY` / `JWT_SECRET` | 应用与 JWT 相关密钥 |
| `SUPABASE_URL` / `SUPABASE_KEY` 等 | Supabase 项目与密钥（按需） |
| `SUPABASE_JWT_SECRET` | 校验 Supabase 签发 JWT 时使用 |
| `REDIS_URL` | Redis 连接串（可选） |
| `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 等 | 各 AI 能力按需配置 |
| `ALIYUN_NLS_*` | 阿里云语音（按需） |
| `GOOGLE_APPLICATION_CREDENTIALS` | Google TTS 等服务账号 JSON 路径（按需） |
| `CORS_ALLOW_ORIGINS` | 允许的浏览器来源（逗号分隔）；与凭证模式需匹配浏览器规则 |

## 阿里云语音（NLS）

在阿里云控制台创建项目、获取 AppKey 与临时 Token，并写入环境变量。详细步骤以阿里云官方文档与团队运维说明为准。

## 分段面试 API（示例）

以下为历史文档中常见端点示例，**以运行中的 OpenAPI（`/api/v1/docs`）为准**。

**开始面试**

```http
POST /api/v1/interview/start
Content-Type: application/x-www-form-urlencoded

role=面试官-后端开发&system_message=你是一名专业的后端开发面试官...
```

**提交回答**（音频等多部分表单，字段名以实际 API 为准）

```http
POST /api/v1/interview/submit-answer/{session_id}
Content-Type: multipart/form-data
```

更多设计说明见仓库内 `docs/`（例如 `docs/EXECUTION_FLOW.md`、`docs/project_structure.md`）。

## 数据库迁移

```bash
python -m alembic current
python -m alembic upgrade head
python -m alembic revision --autogenerate -m "describe_change"
```

若版本不一致，需在了解数据影响的前提下使用 `stamp` 等命令，详见 Alembic 文档。

## 部署提示

- **容器**：使用项目内 `Dockerfile` / `cloudbuild.yaml`（若有）时，镜像名与标签请使用 **无空格** 的合法名称，例如 `careerface-backend:latest`。
- **进程**：生产环境可使用 **Gunicorn + UvicornWorker** 多 worker，并配置超时、日志与反向代理 HTTPS。
- **密钥**：通过密钥管理服务或编排平台注入环境变量，避免将 `.env` 提交到仓库。

## 常见问题

- **依赖编译失败**：确认 Python 版本为 3.11/3.12，并升级 `pip` 后重试。
- **前端无法访问 API**：后端需 `--host 0.0.0.0`；检查本机防火墙与前端 `publicConfig` / 环境变量中的 API 基地址。
- **阿里云 NLS Token 过期**：按控制台流程刷新 Token 并更新环境变量。

## 相关仓库

- 前端：`../web-frontend`

## 许可证

Copyright © 2024 Mogi / CareerFace. All rights reserved.
