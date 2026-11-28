<div align="center">
<sub><b>MULTIMODAL E-COMMERCE &nbsp; / &nbsp; INTEGRATION / MODULE 1 UPDATE</b></sub>

# Content Generation Integration

**生成、独立展示与人工评测，进入同一工程工作流**

<samp>Qwen3.5-4B + Qwen3-VL · Python 3.11 / 3.12 · Isolated Environments</samp>

<p><a href="#delivery">当前交付</a> · <a href="#quickstart">开始验证</a> · <a href="#architecture">架构</a> · <a href="#validation">验证记录</a> · <a href="#roadmap">下一步</a></p>
</div>

---


基于模块 1 + 2 的合并工程，更新原标题编辑、完整型号保留、材质与功能声明校验，并增加**人工评测工具与离线 HTML 展示**。

| 工程快照 | 工具与逻辑 | 交付记录 |
| :--- | :--- | :--- |
| **267 项**模块 1 单元测试记录 | **20 → 30 条**试评 / 冻结流程 | **离线 HTML**结果展示 |

> [!IMPORTANT]
> 当前分支为 `integrate/module1-update`。检索展示页已存在；统一网页中的文案生成入口、任务服务与真实模型联调仍待完成。离线 HTML 可独立打开。

<a id="delivery"></a>

## 这一分支增加了什么

| 相对原始合并基线 | 当前能力 |
| :--- | :--- |
| 事实约束更细 | 编辑有依据的原题片段，保留完整型号，核验材质与功能声明 |
| 结果可以独立查看 | 终端查看与离线 HTML 导出 |
| 人工评测可执行 | 20 条开发试评 → 三品类各 10 条冻结样本 → 相关度 / 通顺度评分 |

[对照原始合并基线](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge)；30 条正式评分与增量后的完整合并回归仍需单独完成。


## 能力地图

| 能力 | 当前交付 | 工程入口 |
| :--- | :--- | :--- |
| 商品文案生成 | 官方商品属性 → 标题、详情、核心卖点；事实检查与有限修复 | [生成脚本](scripts/test_copywriting_batch.py) |
| 原标题编辑与声明校验 | 优先保留有依据的原题表达与显示器完整型号，检查材质和功能声明 | [模块 1 规则与生成逻辑](scripts/test_copywriting_batch.py) |
| 多模态商品检索 | 图搜、文搜、候选精排与现有展示页 | [本地展示服务](scripts/serve_showcase.py) |
| 工程配置隔离 | 保留模块 2 根配置，模块 1 检查显式使用独立配置 | [生成检查配置](configs/copywriting-quality.toml) · [Flake8](configs/copywriting.flake8) |
| 两维人工评测 | 开发试评、冻结样本、评分模板与汇总 | [评测工具](scripts/evaluate_copywriting.py) |
| 文案独立展示 | 终端查看、离线 HTML 导出 | [展示工具](scripts/show_copywriting_results.py) |



<a id="quickstart"></a>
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

### 3. 独立展示与人工试评

将 `<实际运行目录>` 替换为生成结果目录。以下 HTML 可以独立打开，尚未嵌入模块 2 的网页：

```bash
python scripts/show_copywriting_results.py "<实际运行目录>" \
  --html outputs/copywriting_preview.html

python scripts/evaluate_copywriting.py --help
```

评测采用“**20 条开发试评 → 三品类各 10 条冻结样本 → 两维人工评分**”流程，包含历史样本排除、冻结文件校验与未评分状态保留。[完整操作说明](docs/copywriting_human_evaluation.md)

### 4. 在检索环境启动现有展示页

已准备模块 2 本地环境、Ollama、模型权重、商品图片和索引后执行：

```bash
python scripts/serve_showcase.py --open
```

默认访问 `http://127.0.0.1:8766`。该地址仅供运行服务的本机使用，现有检索服务不会自动提供文案生成窗口。[检索环境与运行说明](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/blob/module2-dev/README.md)



<a id="architecture"></a>
<details>
<summary><strong>展开：两条独立链路、计划中的统一入口与依赖版本</strong></summary>

## 架构与数据流

实线表示已具备的独立链路；虚线表示下一步的统一网页集成。

```mermaid
%%{init: {"theme":"base","themeVariables":{"primaryColor":"#eff6ff","primaryTextColor":"#172554","primaryBorderColor":"#60a5fa","lineColor":"#64748b","fontFamily":"sans-serif"},"flowchart":{"curve":"basis","nodeSpacing":30,"rankSpacing":40}}}%%
flowchart TB
 subgraph GEN["01 · 商品内容生成 / Python 3.11"]
  A["商品 JSON<br/>title · label · pv"] --> B["Qwen3.5-4B<br/>品类提示词 + 事实约束"]
  B --> C["校验与局部修复"] --> D["标题 / 详情 / 卖点<br/>逐商品 JSON 与运行记录"]
  D --> H["离线 HTML 展示"]
  D --> V["人工评测<br/>相关度 / 通顺度"]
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
 class A,B,C,D,H,V generation;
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
| 交付形式 | 脚本、逐商品 JSON、评测文件、离线 HTML | 检索脚本、网页展示与相关证据 |

两个模块依赖版本不同。合并源码后继续分别安装模型环境；统一网页将通过独立任务服务调用生成环境，避免覆盖检索依赖。模型权重、原始数据和完整本地索引需要另行准备。

</details>

<a id="validation"></a>
## 验证与边界

| 验证层 | 已记录结果 | 范围 |
| :--- | :--- | :--- |
| 本分支模块 1 增量 | **267 项单元测试通过** | 历史本地验证记录；不等于全工程回归 |
| 原始合并基线 | 183 项模块 1 测试；639 项完整回归 + 54 个子测试 | 2026-11-16 合并基线记录，不能直接作为本次增量的完整验证 |
| 内容质量目标 | 相关度 **≥80%**；通顺度 **≥85%** | 30 条冻结样本分别至少 24 条 / 26 条通过 |
| 最终人工验收 | **待完成** | 自动规则和单元测试不代替人工质量评分 |
| 完整合并回归 / 真实模型联调 | **需单独确认** | 267 项仅对应模块 1 单元测试 |

以上是已有验证记录。质量成绩、开发结果和工程测试按各自样本与版本阅读。



<a id="roadmap"></a>
## 下一步

| 阶段 | 需要交付什么 | 当前状态 |
| :--- | :--- | :--- |
| 源码与配置共存 | 保留检索工程，接入生成逻辑与独立检查配置 | 已具备 |
| 模块 1 增量工具 | 原题编辑、声明校验、人工评测和离线 HTML | 已接入 |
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
| [两维评测流程](docs/copywriting_human_evaluation.md) | 环境、人工试评、冻结样本与评分汇总 |
| [HTML 展示工具](scripts/show_copywriting_results.py) | 单独查看与导出生成结果 |
| [另一集成阶段](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge) | 原始合并基线 |


---

[项目首页](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/main) · [内容生成](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/shz-dev) · [商品检索](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module2-dev) · [服饰理解](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/module3-dev) · [合并实验](https://github.com/Zicheng-Xie/E-commerce-Multimodal-Intelligent-Content-and-Retrieval-System/tree/experiment/module1-module2-merge) · [MIT License](LICENSE)
