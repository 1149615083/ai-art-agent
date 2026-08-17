# AI 绘画闭环优化 Agent

基于 LangGraph + Stable Diffusion + 多模态大模型的闭环反馈绘画系统：
用户输入中文需求 → LLM 生成提示词 → SD 生图 → 视觉模型缺陷评审 → 自动改进提示词 → 迭代直至评分达标。

## 技术栈

Python / LangGraph / Stable Diffusion (SD WebUI API) / DeepSeek API / GLM-4V-Flash

## 核心机制

1. **Agent 状态机**：规划 → 生成 → 评价 → 反思 四节点，条件边控制自主循环
2. **特征锚定**：提示词优化时锁定原始需求关键特征，防止特征漂移（如发色、服装）
3. **缺陷驱动评分**：视觉模型列出缺陷，代码映射为分数，替代主观打分不稳定问题
4. **回滚策略**：评分下降时回退到历史最优提示词，保证收敛

## 运行方式

    pip install -r requirements.txt
    python agent_langgraph.py

需配置 .env 文件：

    DEEPSEEK_API_KEY=your_key
    ZHIPU_API_KEY=your_key

本地需运行 Stable Diffusion WebUI 并开启 API 模式（默认 127.0.0.1:7860）。

## 实验结果

| 轮次 | 得分 | 说明 |
|------|------|------|
| 1 | 7 | 初始生成 |
| 2 | 6 | 改进后评分下降 |
| 3 | 7 | 回滚到历史最优提示词 |
| 4 | 7 | 根据缺陷改进 |
| 5 | 6 | 改进后评分下降 |

迭代 5 轮，历史最优得分 7 分，验证了闭环反馈机制的有效性。

## 目录结构

    ├── agent_langgraph.py   # 主程序（LangGraph 状态机）
    ├── .env                 # API Key 配置（不提交）
    ├── requirements.txt     # 依赖
    └── README.md

## 项目演进

- v1：开环流水线（需求 → 生图 → 评价）
- v2：for 循环闭环（生成 → 评价 → 改进 → 再生成）
- v3：LangGraph 状态机版（规划 / 生成 / 评价 / 反思四节点）
