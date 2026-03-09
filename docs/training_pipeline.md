# Training Pipeline

## Overview
VisionAgent is trained using a two-stage process: Pretraining and Supervised Fine-Tuning (SFT).

## 1. Pretraining
The goal of pretraining is to align the visual encoder with the language model.
We freeze the LLM and the Vision Encoder, and only train the projection layer (MLP).

- **Objective**: Learn to map visual features to language embeddings.
- **Dataset**: `LLaVA-CC3M-Pretrain-595K` (Image-Text Pairs).
- **Architecture**:
    - Vision Encoder: SigLIP (Frozen)
    - Projector: Trainable
    - LLM: Qwen2.5 (Frozen)
- **Configuration**:
    - Batch Size: 8
    - Epochs: 5
    - Learning Rate: 1e-4

## 2. Supervised Fine-Tuning (SFT)
The second stage involves fine-tuning the model on multimodal instruction data to improve its ability to follow instructions and reason about images.

- **Objective**: Improve instruction following and reasoning capabilities.
- **Dataset**: `LLaVA-Instruct-150K` (Multimodal Conversations).
- **Architecture**:
    - Vision Encoder: SigLIP (Frozen)
    - Projector: Frozen (or Trainable)
    - LLM: Qwen2.5 (Trainable via LoRA or Full Fine-Tuning)
- **Configuration**:
    - Batch Size: 2
    - Epochs: 5
    - Learning Rate: 1e-4

## Data Processing
- Images are processed using `AutoProcessor` (SigLIP).
- Text is tokenized using `AutoTokenizer` (Qwen2.5).
- Chat templates are applied to format the conversation history.
- Special tokens `<|image_pad|>` are inserted to represent image features.
