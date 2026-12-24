# Pet RAG KB

本地 8GB 显卡可用的宠物问诊向量检索框架：**Qwen3-VL-Embedding-2B**（图文共享向量）+ **Qwen3-Reranker-0.6B**（重排）+ **Qdrant 本地文件模式** + 零额外依赖的 Web UI。

> **本仓库只开源代码。** 不包含任何数据集、问答语料、病例图片、翻译文本、模型权重或向量库文件。使用前请自行获取数据源并遵守各自许可，详见 [NOTICE](NOTICE) 与下方「许可边界」。

## 许可边界（重要）

**代码部分采用 Apache-2.0，可商用、可修改。开源这些代码不违反所涉数据集的许可：**

| 数据源 | 许可 | 对代码的影响 |
|---|---|---|
| `humane-lab/PetQA` | CC BY-NC-ND 4.0（禁商用、禁衍生） | 仅提供读取字段的适配代码，不复制/改编数据内容，不构成 ND 所禁止的「改编作品」 |
| `Mxode/Chinese-QA-Agriculture_Forestry_Animal_Husbandry_Fishery` | CC BY-SA 4.0 | 同上；SA 只约束数据及其改编作品，不传染纯工具代码 |
| `mlfoundations-dev/stackexchange_pets` | 源自 StackExchange（CC BY-SA 4.0） | 同上 |
| `SparkleDark/Everything_about_dogs` | MIT | 无限制 |
| `Qwen/Qwen3-VL-Embedding-2B`、`Qwen/Qwen3-Reranker-0.6B` | Apache-2.0 | 可商用，模型权重需自行下载 |

**但以下红线必须遵守**，一旦越界就不再属于"只开源代码"：

1. **不要把向量库目录（`qdrant_data/`）提交到仓库**——其中 payload 存有原始问答文本与派生向量，属于数据复制/改编，PetQA 的 ND 条款明确禁止再分发。
2. **不要提交样本问答、中文译文、病例图片、缩略图、含真实问答的运行日志或截图**作 demo/fixture。
3. **不要基于含 PetQA 的库做商业部署**（例如直播问诊、付费产品）；CC BY-NC-ND 4.0 对「入库向量化 + 检索输出」同样生效。商用请换授权数据或自采中文兽医问诊数据。
4. 若发布翻译/改写后的问答语料，须按对应数据源许可（CC BY-SA 4.0 需相同方式共享；PetQA 需另行获得授权）。

`.gitignore` 已默认排除数据、模型、向量库、缩略图与日志目录。

## 特性

- **8GB 显存友好**：FP16 下嵌入模型约 4GB、重排模型约 1.1GB，常驻合计约 5–6.4GB。
- **规避 sentence-transformers 权重陷阱**：ST 加载 `Qwen3-VL-Embedding-2B` 会把 `Qwen3VLForConditionalGeneration` 映射到 `Qwen3VLModel`，`model.` 前缀不匹配导致全随机初始化；本项目直接调用官方 `scripts/qwen3_vl_embedding.py` 中的 `Qwen3VLEmbedder`。
- **两阶段检索**：稠密召回 + 中文重排，分时加载模型释放显存。
- **文本编码 + payload 保留病例图路径**：RTX 2070 上纯文本约 0.4–0.7s/条，图文约 20s/张（ViT 瓶颈）。默认只对文本编码，命中后 Web 页面按需展示原图；需要以图搜图时单条传图约 20s。
- **纯标准库 Web UI**：`http.server` 实现，绑定 `127.0.0.1`，`/image` 路径限制在 `PET_RAG_IMG_ROOT` 内。

## 快速开始

### 1. 安装依赖

需要 Python 3.10+ 与 CUDA PyTorch。

```bash
pip install -r requirements.txt
```

### 2. 下载模型（不在本仓库内）

推荐从 ModelScope 下载（实测约 5MB/s，明显快于 hf-mirror）：

- `Qwen/Qwen3-VL-Embedding-2B`
- `Qwen/Qwen3-Reranker-0.6B`

### 3. 配置路径

```bash
cp .env.example .env
```

编辑 `.env`，填入本机路径：

```ini
PET_RAG_MODEL_DIR=D:/models/Qwen3-VL-Embedding-2B
PET_RAG_RERANK_DIR=D:/models/Qwen3-Reranker-0.6B
PET_RAG_DATA_DIR=D:/datasets/pet
PET_RAG_KB_DIR=./qdrant_data
PET_RAG_IMG_ROOT=D:/datasets/pet
```

`config.py` 会自动读取 `.env` 与同名环境变量（环境变量优先）。

### 4. 构建向量库

按 `adapters.py` 中的目录结构把数据集放到 `PET_RAG_DATA_DIR` 下，然后：

```bash
python -m pet_rag.build_kb --recreate --limit 3000 --sources petqa_zh_vl,petqa_zh_text,mxode_zh
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--recreate` | 重建 collection |
| `--sources` | 逗号分隔的数据源，可选：`petqa_zh_vl,petqa_zh_text,petqa_ko,stackexchange,mxode_zh,dogs_kb` |
| `--limit` | 每个来源的条数上限 |
| `--with-images` | 同时编码图片（约 20s/条，慎用） |
| `--batch` | 编码批大小，默认 8 |

也可以自己写 adapter 加入 `ADAPTERS`，只要 yield `({"text": ..., "image": ...}, payload)`。

### 5. 检索

```bash
# 命令行
python -m pet_rag.query_kb "小狗皮肤发红脱毛怎么办"
python -m pet_rag.query_kb "小狗皮肤发红" --image ./pet.jpg

# Web UI（默认 http://127.0.0.1:8765）
python -m pet_rag.web_ui --port 8765
```

Windows 下可直接双击 `start.bat`（纯 ASCII，读取 `.env` 后启动 Web UI）。

## 目录结构

```
pet_rag/
├── config.py       # 环境变量 / .env 配置
├── models.py       # 官方 Qwen3VLEmbedder + CrossEncoder 加载
├── adapters.py     # 数据集字段映射（仅代码，无数据）
├── img_util.py     # 图片头校验 + 缩略图缓存
├── build_kb.py     # 增量/重建 Qdrant 索引
├── query_kb.py     # 命令行两阶段检索
└── web_ui.py       # 本地 Web 检索界面
```

## 免责声明

宠物健康检索结果仅供信息参考，不构成兽医诊断或治疗建议。请遵守各数据集与模型许可；涉及商业用途前务必完成授权合规审查。
