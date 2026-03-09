# VisionAgent

Training and Building Vision-Language Agents with Qwen2.5 and SigLIP.

---

## Overview

VisionAgent is a lightweight framework for training vision-language models
and building multimodal agents capable of understanding images and
using external tools.

---

## Features

• Vision-Language Model training (Qwen2.5 + SigLIP)  
• Image-text alignment pretraining  
• Multimodal instruction tuning  
• Tool-using multimodal agent  
• Interactive demo system  

---

## Architecture

![Architecture Diagram](docs/architecture_diagram.png) 
*(See `docs/architecture.md` for detailed diagram)*

```mermaid
graph TD
    UserQuery[User Query: Image + Question] --> VisionEncoder
    VisionEncoder[Vision Encoder: SigLIP] --> Projection
    Projection[Projection Layer: Visual -> Language] --> LLM
    LLM[LLM Backbone: Qwen2.5] --> MultimodalReasoning
    MultimodalReasoning[Multimodal Reasoning: VLM Inference] --> AgentPlanner
    AgentPlanner[Agent Planner: LLM-based planning] --> ToolUse
    ToolUse --> OCR[OCR Tool: PaddleOCR]
    ToolUse --> Caption[Caption Tool: VLM Caption]
    OCR --> FinalAnswer
    Caption --> FinalAnswer
    FinalAnswer[Final Answer: Text Response]
```

### Core Modules

1. **VLM Training Module** (`training/`)
   - Pretraining: Image-text alignment
   - SFT: Multimodal instruction tuning
   - Dataset pipeline

2. **Agent Module** (`agent/`)
   - Planner: LLM-based planning
   - Tool Selection
   - Execution
   - LLM Answer Generation

3. **Tools Module** (`tools/`)
   - OCR: PaddleOCR wrapper
   - Caption: VLM-based captioning

4. **Demo Module** (`demo/`)
   - Gradio Interface
   - Interactive Chat

---

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training
1. **Pretraining**:
   ```bash
   bash scripts/train_pretrain.sh
   ```
2. **Supervised Fine-Tuning**:
   ```bash
   bash scripts/train_sft.sh
   ```

### Demo
Run the interactive demo:
```bash
python demo/app.py
```

---

## Future Work

• Multimodal RAG  
• Multi-agent collaboration  
• Object detection tools  

---

## License

This project is licensed under the MIT License.
