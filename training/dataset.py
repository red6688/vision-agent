from torch.utils.data import Dataset
import json
import os
from PIL import Image
import torch
from typing import List, Dict, Any

class PretrainDataset(Dataset):
    def __init__(self, images_path, data_path, tokenizer, processor, config):
        super().__init__()
        self.data_path = data_path
        self.images_path = images_path
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.datas = json.load(f)
            
    def __len__(self):
        return len(self.datas)
    
    def __getitem__(self, index):
        sample = self.datas[index]
        try:
            image_name = sample['image']
            conversations = sample['conversations']
            q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":conversations[0]['value']}], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', '<|image_pad|>'*self.config.image_pad_num)
            a_text = conversations[1]['value'] + self.tokenizer.eos_token
            q_input_ids = self.tokenizer(q_text)['input_ids']
            a_input_ids = self.tokenizer(a_text)['input_ids']
            input_ids = q_input_ids + a_input_ids
            labels = [self.tokenizer.pad_token_id] * len(q_input_ids) + a_input_ids
            input_ids = input_ids[:-1]
            labels = labels[1:]
        
            
            image = Image.open(os.path.join(self.images_path, image_name)).convert("RGB")
            pixel_values = self.processor(text=None, images=image)['pixel_values']
        except:
            default_image = Image.new('RGB', (224, 224), color='white')
            pixel_values = self.processor(text=None, images=default_image)['pixel_values']
            q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":"图片内容是什么\n<image>"}], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', '<|image_pad|>'*self.config.image_pad_num)
            a_text = '图片内容为空' + self.tokenizer.eos_token
            q_input_ids = self.tokenizer(q_text)['input_ids']
            a_input_ids = self.tokenizer(a_text)['input_ids']
            input_ids = q_input_ids + a_input_ids
            labels = [self.tokenizer.pad_token_id] * len(q_input_ids) + a_input_ids
            input_ids = input_ids[:-1]
            labels = labels[1:]
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'pixel_values': pixel_values
        }

def find_assistant_tokens(tokenizer, target):
    result = []
    start_index = 0
    end_index = 0
    while start_index <= len(target)-1:
        if target[start_index] != tokenizer.convert_tokens_to_ids('assistant'): 
            # Note: Assuming tokenizer handles special tokens correctly. 
            # Original code used tokenizer('assistant')['input_ids'][0] which might be safer depending on tokenizer.
            # But let's stick to original logic if possible.
            # Original: if target[start_index]!=tokenizer('assistant')['input_ids'][0]:
            pass
            
        # Re-implementing with original logic to be safe
        assistant_id = tokenizer('assistant')['input_ids'][0]
        im_end_id = tokenizer('<|im_end|>')['input_ids'][0]
        
        if target[start_index] != assistant_id:
            start_index += 1
            end_index += 1
        else:
            end_index += 1
            if target[end_index] == im_end_id:
                result.append((start_index+1, end_index+1))
                start_index = end_index + 1
    return result

class SFTDataset(Dataset):
    def __init__(self, images_path, data_path, tokenizer, processor, config):
        super().__init__()
        self.data_path = data_path
        self.images_path = images_path
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.datas = json.load(f)
            
    def __len__(self):
        return len(self.datas)
    
    def __getitem__(self, index):
        sample = self.datas[index]
        try:
            image_name = 'COCO_train2014_' + str(sample['image'])
            conversations = sample['conversations']
            messages = [{"role":"system", "content":'You are a helpful assistant.'}]
            for conversation in conversations:
                if conversation['from'] == 'human':
                    messages.append({"role":"user", "content":conversation['value']})
                else:
                    messages.append({"role":"assistant", "content":conversation['value']})
            text = self.tokenizer.apply_chat_template(messages, \
                tokenize=False, \
                ).replace('<image>', '<|image_pad|>'*self.config.image_pad_num)
            
            input_ids = self.tokenizer(text)['input_ids']
            
            # Helper to find assistant tokens
            def find_assistant_tokens_local(tokenizer, target):
                result = []
                start_index = 0
                end_index = 0
                assistant_id = tokenizer('assistant')['input_ids'][0]
                im_end_id = tokenizer('<|im_end|>')['input_ids'][0]
                
                while start_index <= len(target)-1:
                    if target[start_index] != assistant_id:
                        start_index += 1
                        end_index += 1
                    else:
                        end_index += 1
                        if end_index < len(target) and target[end_index] == im_end_id:
                            result.append((start_index+1, end_index+1))
                            start_index = end_index + 1
                        elif end_index >= len(target):
                             break
                        else:
                             # Continue searching if not match
                             start_index += 1 # prevent infinite loop if mismatch
                             end_index = start_index

                return result

            indexs = find_assistant_tokens_local(self.tokenizer, input_ids)
            labels = [self.tokenizer.pad_token_id] * len(input_ids)
            for start, end in indexs:
                labels[start:end] = input_ids[start:end]
            
            input_ids = input_ids[:-1]
            labels = labels[1:]
        
            image = Image.open(os.path.join(self.images_path, image_name)).convert('RGB')
            pixel_values = self.processor(text=None, images=image)['pixel_values']
        except Exception as e:
            # Fallback
            default_image = Image.new('RGB', (224, 224), color='white')
            pixel_values = self.processor(text=None, images=default_image)['pixel_values']
            q_text = self.tokenizer.apply_chat_template([{"role":"system", "content":'You are a helpful assistant.'}, {"role":"user", "content":"图片内容是什么\n<image>"}], \
                tokenize=False, \
                add_generation_prompt=True).replace('<image>', '<|image_pad|>'*self.config.image_pad_num)
            a_text = '图片内容为空' + self.tokenizer.eos_token
            q_input_ids = self.tokenizer(q_text)['input_ids']
            a_input_ids = self.tokenizer(a_text)['input_ids']
            input_ids = q_input_ids + a_input_ids
            labels = [self.tokenizer.pad_token_id] * len(q_input_ids) + a_input_ids
            input_ids = input_ids[:-1]
            labels = labels[1:]
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'pixel_values': pixel_values
        }

class DataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(feature['input_ids']) for feature in features)
        input_ids = []
        labels = []
        pixel_values = []
        for feature in features:
            input_ids.append(feature['input_ids'] + [self.tokenizer.pad_token_id] * (max_len - len(feature['input_ids'])))
            labels.append(feature['labels'] + [self.tokenizer.pad_token_id] * (max_len - len(feature['labels'])))
            pixel_values.append(feature['pixel_values'])
            
        return {'input_ids': torch.tensor(input_ids, dtype=torch.long),
                'labels': torch.tensor(labels, dtype=torch.long),
                'pixel_values': torch.cat(pixel_values, dim=0)}
