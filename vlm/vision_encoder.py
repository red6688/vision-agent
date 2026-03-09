import torch.nn as nn
from transformers import AutoModel, AutoProcessor

class VisionEncoder(nn.Module):
    def __init__(self, model_path, freeze=True):
        super().__init__()
        self.vision_model = AutoModel.from_pretrained(model_path)
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        if freeze:
            for param in self.vision_model.parameters():
                param.requires_grad = False
                
    def forward(self, pixel_values):
        return self.vision_model.vision_model(pixel_values).last_hidden_state
    
    @property
    def config(self):
        return self.vision_model.config
