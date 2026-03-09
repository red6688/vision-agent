import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoProcessor, AutoModelForCausalLM, AutoConfig
from vlm.vlm_model import VLMConfig, VLM
from vlm.inference import VLMInference
from agent.agent_core import VisionAgent
from tools.tool_registry import ToolRegistry
from tools.ocr_tool import OCRTool
from tools.caption_tool import CaptionTool

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load Configuration & Model
# We assume the model is saved in 'save/sft' or 'save/pretrain'
# For demo, let's try to load 'save/sft' first, else 'save/pretrain', else initialize new
model_path = 'save/sft'
if not os.path.exists(model_path):
    model_path = 'save/pretrain'

print(f"Loading model from {model_path}...")

# Register
AutoConfig.register("vlm_model", VLMConfig)
AutoModelForCausalLM.register(VLMConfig, VLM)

try:
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
except Exception as e:
    print(f"Error loading model: {e}")
    # Fallback to initializing from config (random weights) for structure testing
    config = VLMConfig(vision_model_path='/home/user/Downloads/siglip-so400m-patch14-384', 
                       llm_model_path='/home/user/Downloads/Qwen2.5-0.5B-Instruct')
    model = VLM(config)

model.to(device)

# Load Processor & Tokenizer
# These paths should match what was used during training
vision_model_path = model.config.vision_model_path
llm_model_path = model.config.llm_model_path

try:
    processor = AutoProcessor.from_pretrained(vision_model_path)
    tokenizer = AutoTokenizer.from_pretrained(llm_model_path)
except:
    # Fallback paths if local paths are not found (e.g. running in a different env)
    print("Warning: Could not load processor/tokenizer from config paths. Using defaults.")
    processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# Initialize Components
inference_engine = VLMInference(model, processor, tokenizer, device)

# Setup Tools
registry = ToolRegistry()
registry.register_tool("OCR", OCRTool())
# Caption tool uses the same inference engine (or could be a separate model)
registry.register_tool("Caption", CaptionTool(inference_engine))

agent = VisionAgent(inference_engine, registry)

def process_input(image, text, mode):
    if mode == "Agent":
        return agent.chat(image, text) # Agent handles planning and tool use
    else:
        # Direct VLM Chat
        return inference_engine.generate(image, text)

with gr.Blocks() as demo:
    gr.Markdown("# VisionAgent Demo")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Image")
            text_input = gr.Textbox(label="Question")
            mode = gr.Radio(["VLM Chat", "Agent"], label="Mode", value="Agent")
            submit_btn = gr.Button("Submit")
        
        with gr.Column():
            output_text = gr.Textbox(label="Response")
            
    submit_btn.click(process_input, inputs=[image_input, text_input, mode], outputs=output_text)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
