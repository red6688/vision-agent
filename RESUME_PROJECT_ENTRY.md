202X.XX - 202X.XX       基于 Qwen2.5 与 SigLIP 的多模态 Agent 系统 (VisionAgent)
背景：针对端到端多模态大模型（LMM）在细粒度视觉理解（如密集文本提取）和复杂逻辑推理任务中存在的幻觉与能力瓶颈。
方案：
• 	 架构设计与优化：自主构建基于 SigLIP 视觉编码器与 Qwen2.5 语言基座的 VLM 架构；设计 2x2 Patch Merging 策略，将视觉 Token 序列长度压缩 75% (196→49)，在保持特征表达的同时显著降低显存占用与推理延迟。
• 	 全流程训练流水线：搭建从“图文对齐预训练”到“多模态指令微调 (SFT)”的完整 Pipeline；基于 Hugging Face Trainer 实现混合精度训练 (FP16) 与梯度累积，有效适配消费级显卡算力。
• 	 Agent 智能体机制：引入 ReAct (Reasoning + Acting) 范式，设计 Agent Planner 实现“自主规划-工具调用-结果综合”闭环；开发 Tool Registry 机制集成 PaddleOCR 与 Self-Caption 工具，解决模型在 OCR 场景下的幻觉问题。
• 	 工程化与部署：重构实现高可扩展的模块化代码库 (Configs/VLM/Agent)，开发基于 Gradio 的交互式 Web Demo，支持“纯 VLM 对话”与“Agent 工具增强”双模式实时推理。
成果：构建了一个轻量级、模块化的开源多模态 Agent 框架，通过工具增强显著提升了模型在文档理解与复杂指令跟随任务上的准确性与鲁棒性。
