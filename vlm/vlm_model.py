from transformers import PreTrainedModel, PretrainedConfig, AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast
from .vision_encoder import VisionEncoder
from .projector import Projector

class VLMConfig(PretrainedConfig):
    model_type = "vlm_model"
    def __init__(self, llm_model_path=None, vision_model_path=None, freeze_vision_model=True, image_pad_num=49, **kwargs):
        self.vision_model_path = vision_model_path
        self.llm_model_path = llm_model_path
        self.freeze_vision_model = freeze_vision_model
        self.image_pad_num = image_pad_num
        super().__init__(**kwargs)

class VLM(PreTrainedModel):
    config_class = VLMConfig
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        # Initialize Vision Encoder
        self.vision_encoder = VisionEncoder(self.config.vision_model_path, freeze=self.config.freeze_vision_model)
        
        # Initialize LLM
        self.llm_model = AutoModelForCausalLM.from_pretrained(self.config.llm_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_path)
        
        # Initialize Projector
        # Vision hidden size * 4 because of the patching strategy (2x2 pooling/concatenation)
        vision_hidden_size = self.vision_encoder.config.vision_config.hidden_size
        self.projector = Projector(vision_hidden_size * 4, self.llm_model.config.hidden_size)
        
        if self.config.freeze_vision_model:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
        
        for param in self.llm_model.parameters():
            param.requires_grad = False # Default to false, can be enabled for SFT
            
    def get_vision_encoder(self):
        return self.vision_encoder
        
    def get_llm_model(self):
        return self.llm_model
            
    def forward(self, input_ids, labels=None, pixel_values=None, attention_mask=None):
        # 1. Get Text Embeddings
        text_embeds = self.llm_model.get_input_embeddings()(input_ids)
        
        # 2. Get Image Embeddings
        # The VisionEncoder wrapper returns last_hidden_state
        image_embeds = self.vision_encoder(pixel_values)
        
        # 3. Process Image Embeddings (Spatial Merging)
        b, s, d = image_embeds.shape
        # Merge 2x2 patches: (b, s, d) -> (b, s/4, d*4)
        # s is typically 196 (14x14), becomes 49 (7x7)
        image_embeds = image_embeds.view(b, -1, d*4) 
        
        # 4. Project to LLM space
        image_features = self.projector(image_embeds)
        
        # 5. Merge
        text_embeds = text_embeds.to(image_features.dtype)
        inputs_embeds = self.merge_input_ids_with_image_features(image_features, text_embeds, input_ids)
        
        # 6. LLM Forward
        outputs = self.llm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = outputs[0]
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)
            loss = loss_fct(
                logits.view(-1, logits.size(-1)), labels.view(-1).to(logits.device)
            )
            
        return CausalLMOutputWithPast(loss=loss, logits=logits)
        
    def merge_input_ids_with_image_features(self, image_features, inputs_embeds, input_ids):
        num_images, num_image_patches, embed_dim = image_features.shape
        # Find where <|image_pad|> tokens are
        # We assume <|image_pad|> is handled by tokenizer and inserted into input_ids
        # In the original code: self.tokenizer('<|image_pad|>')['input_ids'][0]
        image_pad_token_id = self.tokenizer('<|image_pad|>')['input_ids'][0]
        
        batch_indices, image_indices = torch.where(input_ids == image_pad_token_id)
        
        # This assumes exact match in count. 
        # If there are multiple images or batching issues, this might need more robust handling
        # But for now we stick to the original logic
        
        # We need to ensure shapes match. 
        # The original code: inputs_embeds[batch_indices, image_indices] = image_features.view(-1, embed_dim)
        # This flattens image_features to (total_patches, dim) and assigns to the masked positions.
        
        inputs_embeds[batch_indices, image_indices] = image_features.view(-1, embed_dim)
        
        return inputs_embeds
