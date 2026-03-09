import torch
import torch.nn.functional as F
from PIL import Image

class VLMInference:
    def __init__(self, model, processor, tokenizer, device='cuda'):
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    def generate(self, image_input, text_input, max_new_tokens=100, temperature=0.0, top_k=None):
        # Prepare inputs
        # We need to format the input text with the chat template and <image> placeholder
        # The original code hardcoded the template. We should reuse it or make it configurable.
        # For now, replicate the logic.
        
        # image_pad_num should be from config
        image_pad_num = self.model.config.image_pad_num if hasattr(self.model.config, 'image_pad_num') else 49
        
        q_text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": 'You are a helpful assistant.'}, 
             {"role": "user", "content": f'{text_input}\n<image>'}],
            tokenize=False,
            add_generation_prompt=True
        ).replace('<image>', '<|image_pad|>' * image_pad_num)
        
        input_ids = self.tokenizer(q_text, return_tensors='pt')['input_ids']
        input_ids = input_ids.to(self.device)
        
        # Process image
        if isinstance(image_input, str):
            image = Image.open(image_input).convert("RGB")
        else:
            image = image_input.convert("RGB")
            
        pixel_values = self.processor(text=None, images=image).pixel_values
        pixel_values = pixel_values.to(self.device)
        
        # Generation loop
        eos = self.tokenizer.eos_token_id
        s = input_ids.shape[1]
        
        with torch.no_grad():
            while input_ids.shape[1] < s + max_new_tokens - 1:
                outputs = self.model(input_ids=input_ids, pixel_values=pixel_values)
                logits = outputs.logits
                logits = logits[:, -1, :]

                # Avoid generating tokens that are already in the input (simple repetition penalty? No, this loop just prevents immediate repetition of the *same* token if needed, but here it's just standard decoding)
                # The original code had: for token in set(input_ids.tolist()[0]): logits[:, token] /= 1.0 
                # That line does nothing if it divides by 1.0. I'll ignore it unless it was meant to be a penalty.
                
                if temperature == 0.0:
                    _, idx_next = torch.topk(logits, k=1, dim=-1)
                else:
                    logits = logits / temperature
                    if top_k is not None:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float('Inf')
                    
                    probs = F.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                
                if idx_next == eos:
                    break
                
                input_ids = torch.cat((input_ids, idx_next), dim=1)
                
        return self.tokenizer.decode(input_ids[:, s:][0], skip_special_tokens=True)
