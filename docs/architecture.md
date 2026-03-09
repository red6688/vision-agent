# VisionAgent Architecture

## Overview
VisionAgent combines a Vision Encoder (SigLIP) with a Large Language Model (Qwen2.5) to create a powerful multimodal agent capable of understanding images and using external tools.

## System Architecture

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

## Components

### 1. Vision Encoder (SigLIP)
- Responsible for extracting high-level visual features from input images.
- Uses `siglip-so400m-patch14-384` for robust visual understanding.
- Frozen during initial stages, can be fine-tuned.

### 2. Projection Layer
- Bridges the gap between visual features and language embeddings.
- Consists of linear layers to project visual tokens into the LLM's embedding space.
- Implements spatial pooling (2x2 patch merging) to reduce token count (e.g., from 196 to 49 tokens).

### 3. LLM Backbone (Qwen2.5)
- The core reasoning engine.
- `Qwen2.5-0.5B-Instruct` provides strong instruction following capabilities in a compact size.
- Handles both multimodal understanding and agent planning.

### 4. Agent Planner
- Analyzes the user's request and the image context.
- Decomposes complex tasks into steps.
- Selects appropriate tools (OCR, Captioning, etc.) to gather more information.

### 5. Tools
- **OCR Tool**: Extracts text from images using PaddleOCR.
- **Caption Tool**: Generates detailed descriptions using the VLM itself.
- Extensible design allows adding more tools (e.g., Object Detection, Search).
