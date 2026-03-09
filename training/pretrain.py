import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from transformers import Trainer, TrainingArguments, AutoTokenizer, AutoProcessor
import yaml
from vlm.vlm_model import VLMConfig, VLM
from training.dataset import PretrainDataset, DataCollator

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

if __name__ == '__main__':
    # Load configs
    model_config_dict = load_config('configs/model_config.yaml')
    train_config_dict = load_config('configs/train_config.yaml')
    
    config = VLMConfig(**model_config_dict)
    model = VLM(config).cuda()
    
    print(model)
    print(f'Model Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}')
    
    # Paths (Should be in config but for now hardcoded or from original script)
    images_path = './dataset/LLaVA-CC3M-Pretrain-595K/images'
    data_path = './dataset/Chinese-LLaVA-Vision-Instructions/LLaVA-CC3M-Pretrain-595K/chat-translated.json'
    
    tokenizer = AutoTokenizer.from_pretrained(config.llm_model_path)
    processor = AutoProcessor.from_pretrained(config.vision_model_path)
    
    args = TrainingArguments(
        output_dir=train_config_dict['output_dir'],
        do_train=True,
        per_device_train_batch_size=train_config_dict['per_device_train_batch_size'],
        learning_rate=float(train_config_dict['learning_rate']),
        num_train_epochs=train_config_dict['num_train_epochs'],
        save_steps=train_config_dict['save_steps'],
        save_total_limit=train_config_dict['save_total_limit'],
        fp16=train_config_dict['fp16'],
        gradient_accumulation_steps=train_config_dict['gradient_accumulation_steps'],
        logging_steps=train_config_dict['logging_steps'],
        report_to=train_config_dict['report_to'],
        dataloader_pin_memory=train_config_dict['dataloader_pin_memory'],
        dataloader_num_workers=train_config_dict['dataloader_num_workers']
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=PretrainDataset(images_path, data_path, tokenizer, processor, config),
        data_collator=DataCollator(tokenizer)  
    )
    
    trainer.train(resume_from_checkpoint=False)
    trainer.save_model(train_config_dict['output_dir'])
    trainer.save_state()
