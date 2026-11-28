<div align="center">

**MULTIMODAL E-COMMERCE / EXPERIMENT / MERGE BASELINE**

# Generate × Retrieve · Merge Lab

### 让内容生成与商品检索，在同一个工程中协作

![Stage](https://img.shields.io/badge/Stage-Merge_Experiment-2563eb?style=flat-square)
![Generation](https://img.shields.io/badge/Generation-Qwen3.5--4B-7c3aed?style=flat-square)
![Retrieval](https://img.shields.io/badge/Retrieval-Qwen3--VL-059669?style=flat-square)

[能力地图](#能力地图) · [架构与数据流](#架构与数据流) · [快速开始](#快速开始) · [验证与边界](#验证与边界) · [下一步](#下一步)

</div>

---

以模块 2 的检索与网页工程为底座，接入模块 1 的 **Qwen 文案生成、事实检查、局部修复与单元测试**。保留双方 Git 历史，在隔离配置下建立后续功能集成的基线。

| 源码合并 | 独立环境 | 合并回归 |
| :--- | :--- | :--- |
| **183 项**模块 1 单元测试通过记录 | **Python 3.11 / 3.12** 分别管理 | **639 项 + 54 个子测试**通过记录（2026-11-16） |

> 当前分支：`experiment/module1-module2-merge`。源码与工具已接入；模块 2 网页中的文案生成入口、任务服务和真实模型联调仍待完成。

## 能力地图

| 能力 | 当前交付 | 工程入口 |
| :--- | :--- | :--- |
| 商品文案生成 | 官方商品属性 → 标题、详情、核心卖点；事实检查与有限修复 | [生成脚本](scripts/test_copywriting_batch.py) |
| 品类适配 | 支持 3C 数码、服饰穿搭、家居日用，控制风格和长度 | [模块 1 规则与生成逻辑](scripts/test_copywriting_batch.py) |
| 多模态商品检索 | 图搜、文搜、候选精排与现有展示页 | [本地展示服务](scripts/serve_showcase.py) |
| 工程配置隔离 | 保留模块 2 根配置，模块 1 检查显式使用独立配置 | [生成检查配置](configs/copywriting-quality.toml) · [Flake8](configs/copywriting.flake8) |
| 冲突解决与复核 | 4 个冲突文件、5 个冲突块；真实合并复核及回归记录 | [合并实验记录](docs/module12-merge-experiment.md) |

## 架构与数据流

实线表示已具备的独立链路；虚线表示下一步的统一网页集成。

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#eff6ff","primaryTextColor":"#172554","primaryBorderColor":"#60a5fa","lineColor":"#64748b","fontFamily":"sans-serif"},"flowchart":{"curve":"basis","nodeSpacing":30,"rankSpacing":40}}}%%
flowchart TB
 subgraph GEN["01 · 商品内容生成 / Python 3.11"]
  A["商品 JSON<br/>title · label · pv"] --> B["Qwen3.5-4B<br/>品类提示词 + 事实约束"]
  B --> C["校验与局部修复"] --> D["标题 / 详情 / 卖点<br/>逐商品 JSON 与运行记录"]
 end
 subgraph RET["02 · 多模态商品检索 / Python 3.12"]
  Q["中文需求 / 商品照片"] --> E["图文编码与候选召回"]
  E --> F["候选精排与排序规则"] --> G["现有检索展示页"]
 end
 D -. "待接入任务服务" .-> W["统一网页中的文案生成入口<br/>输入 / 任务进度 / 结果展示"]
 G -. "待增加导航" .-> W
 classDef generation fill:#eff6ff,stroke:#60a5fa,color:#1e3a8a;
 classDef retrieval fill:#f5f3ff,stroke:#a78bfa,color:#4c1d95;
 classDef future fill:#fff7ed,stroke:#fb923c,color:#7c2d12,stroke-dasharray:5 5;
 class A,B,C,D generation;
 class Q,E,F,G retrieval;
 class W future;
 style GEN fill:#f8fafc,stroke:#cbd5e1
 style RET fill:#faf5ff,stroke:#ddd6fe
```

### 为什么分别管理环境

| 项目 | 模块 1 · 生成 | 模块 2 · 检索 |
| :--- | :--- | :--- |
| Python | 3.11 生成环境 | 3.12 检索环境 |
| 核心模型 | Qwen3.5-4B | Qwen3-VL-Embedding-2B / Reranker-2B |
| Transformers | 5.3.0 | 4.57.1 |
| 工程配置 | `configs/copywriting-quality.toml`、`configs/copywriting.flake8` | 根 `pyproject.toml`、`.flake8` |
| 交付形式 | 脚本、逐商品 JSON | 检索脚本、网页展示与相关证据 |

两个模块依赖版本不同。合并源码后继续分别安装模型环境；统一网页将通过独立任务服务调用生成环境，避免覆盖检索依赖。模型权重、原始数据和完整本地索引需要另行准备。

## 快速开始

所有命令在当前分支根目录执行。先进入对应虚拟环境；下面的 `python` 应指向该模块的解释器。

### 1. 无需模型：检查模块 1 逻辑

```bash
python -m pip install -r requirements-copywriting-dev.txt
python scripts/test_copywriting_logic.py
```

### 2. 准备模型后：生成商品文案

准备官方格式商品 JSON 与 `models/Qwen3.5-4B/`，在生成环境执行：

```bash
python scripts/test_copywriting_batch.py run \
  --samples path/to/products.json \
  --model-dir models/Qwen3.5-4B \
  --quantization 4bit --compact-prompt --use-cache --limit 1
```

输入顶层以商品 ID 为键，商品保留 `title`、`label`、`pv`、`url`、`video`；当前生成主要使用文本属性。结果的 `result` 字段包含 `title`、`description`、`selling_points`，校验与生成记录另行保存。

### 3. 在检索环境启动现有展示页

已准备模块 2 本地环境、Ollama、模型权重、商品图片和索引后执行：

```bash
python scripts/serve_showcase.py --open
```

默认访问 `http://127.0.0.1:8766`。该地址仅供运行服务的本机使用，现有检索服务不会自动提供文案生成窗口。[检索环境与运行说明](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/README.md)

## 验证与边界

| 验证层 | 已记录结果 | 范围 |
| :--- | :--- | :--- |
| 实际 Git 合并 | **4 个冲突文件 / 5 个冲突块，已解决** | `.flake8`、`.gitignore`、`README.md`、`pyproject.toml` |
| 模块 1 逻辑 | **183 项单元测试通过** | 无模型测试 |
| 合并工程回归 | **639 项通过 + 54 个子测试通过** | 2026-11-16 补齐三个前端辅助文件后的本地记录 |
| 模型生成与网页联调 | **尚未验收** | 测试通过不代表生成窗口已接通 |

配置冲突以保留模块 2 根配置、隔离模块 1 工具配置解决；README 使用实验说明。三个前端辅助文件的缺失已在基线复核中补齐。完整过程见[合并实验记录](docs/module12-merge-experiment.md)。

以上是已有验证记录，本次 README 润色不重新运行模型或业务验收。质量成绩、开发结果和工程测试按各自样本与版本阅读。

## 下一步

| 阶段 | 需要交付什么 | 当前状态 |
| :--- | :--- | :--- |
| 源码与配置共存 | 保留检索工程，接入生成逻辑与独立检查配置 | 已具备 |
| 统一网页入口 | 在检索页增加文案生成导航、输入表单与结果区 | 待开发 |
| 本地生成任务服务 | 参数白名单、状态查询、错误展示、独立环境调用 | 待开发 |
| 资源与端到端验证 | 模型加载 / GPU 资源互斥、真实生成与检索回归 | 待验证 |

## 代码与分支导航

| 入口 | 内容 |
| :--- | :--- |
| [生成主流程](scripts/test_copywriting_batch.py) | 属性解析、模型生成、规则校验与有限修复 |
| [模块 1 测试入口](scripts/test_copywriting_logic.py) | 发现并运行生成逻辑测试 |
| [检索展示服务](scripts/serve_showcase.py) | 模型与图库加载、本机 HTTP 展示 |
| [合并实验记录](docs/module12-merge-experiment.md) | 原始提交、冲突处理、历史回归与下一步 |
| [模块 1 编码规范](docs/copywriting-code-standard.md) | 生成代码约定 |
| [另一集成阶段](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/integrate/module1-update) | 模块 1 增量更新 |

---

[项目首页](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/main) · [模块 1](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev) · [模块 2](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) · [模块 3](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev) · [MIT License](LICENSE)
