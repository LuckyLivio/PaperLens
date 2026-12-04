# PaperLens 产品审计

## 修改前实测

基线 `893e131`。在 Windows 上用本机 Edge 和真实 FastAPI 服务分别打开 ACL Anthology 的 BLEU 与 ROUGE。两组各通过 13 项用例。采用冻结并比对哈希的既有 MinerU 解析结果，使用真实 Qwen 与 PaperRank 权重检索。两组接受测试中的浏览器异常和外部请求均为零。单独在 1366×768 重启 BLEU 服务并检查缓存和损坏文件提示。[BLEU 记录](artifacts/release/before/bleu-steps.json) · [ROUGE 记录](artifacts/release/before/rouge-steps.json) · [补充记录](artifacts/release/before/supplemental.json)

- BLEU Standard 验证了上传及缓存、搜索和同候选排序、PDF 缩放与旋转、公式、可绘制数值表格，以及 CSV、JSON、Markdown 导出。ROUGE Basic 验证了真实跨页证据在第 7、8 页分别高亮。该 ROUGE 解析层输出缺少一致的数值列，回归检查了 CSV 和不可绘图状态。
- 1366×768 重启后 BLEU 保持 Ready。带有效文件头但内容损坏的 `invalid.pdf` 被显示为 `Local server returned 500.`。服务器追踪定位到 PyMuPDF 打开失败后，Windows 在清理被占用的临时上传时产生 WinError 32，掩盖了格式错误。
- 截图保存在 `artifacts/release/before/`，包含 [工作台](artifacts/release/before/evidence.png)、[公式](artifacts/release/before/formulas.png)、[表格](artifacts/release/before/table.png)、[跨页 7](artifacts/release/before/cross-page-7.png)、[跨页 8](artifacts/release/before/cross-page-8.png) 和 [损坏文件](artifacts/release/before/invalid-pdf-1366.png)。图片在本机保留。

## 发现与处置

| 类型 | 基线观察 | 定版处理 |
|---|---|---|
| 功能缺陷 | Windows 损坏 PDF 返回 500，掩盖具体输入问题。 | 在已限制大小的字节缓冲上验证 PDF，保留 415 与可读提示，增加回归。 |
| 交互 | 左栏有上传和目录。查找既有文献、恢复最近状态及管理名称需要额外操作。 | 在现有栏内加入拖放、搜索、最近、重命名、移除确认、失败重试和已缓存公开示例。 |
| 视觉 | 1920 基线能同时阅读三栏。固定宽度压缩 1366 下的阅读和结果空间。旧工作台提供浅色。 | 使用可调栏宽、紧凑状态和浅深主题，小窗口可以切换工作区。 |
| 交互 | 排序切换及精确定位可用。默认与实验版本藏在一个列表，训练证据位于右侧窄面板。 | 保留真实比较与来源几何，区分稳定／基线／实验方法，加入独立实验室和可恢复偏好。 |
| 功能 | 公式、表格与导出可用。缺少公式检索、识别与编辑区分、数值差异控制。 | 在原模块上加入查找、识别原文回退、数字列与类别列、单位检查及可追溯表格编辑。 |
| 性能 | 向量与 PDF 缓存可复用。重复请求仍要读取解析 JSON、组装同一候选并排序。长任务的停止路径会等待工作进程。 | 复用同文献、同配置的最近检索结果，显示是否命中；正常停止保留队列恢复语义。 |
| 范围 | 本地英文文本证据检索已有明确边界。 | 延续现有解析、训练权重和冻结数据，不引入聊天、云端服务或大模型重训。 |

基线两组复用了解析缓存，因此其上传页面用时不用于估计冷解析。Phase 09 的冷解析、错误状态与最终视觉矩阵单独归档。[最终验收](PHASE09_REPORT.md)
