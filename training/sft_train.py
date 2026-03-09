import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from transformers import Trainer, TrainingArguments, AutoTokenizer, AutoProcessor, AutoConfig, AutoModelForCausalLM
import yaml
from vlm.vlm_model import VLMConfig, VLM
from training.dataset import SFTDataset, DataCollator

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

if __name__ == '__main__':
    model_config_dict = load_config('configs/model_config.yaml')
    train_config_dict = load_config('configs/train_config.yaml') # Reuse or create sft_config.yaml
    
    # Register for AutoModel
    AutoConfig.register("vlm_model", VLMConfig)
    AutoModelForCausalLM.register(VLMConfig, VLM)
    
    # Load pretrained model
    # Assuming pretrain path is in configs or hardcoded
    pretrain_path = 'save/pretrain' # Or from config
    
    try:
        model = AutoModelForCausalLM.from_pretrained(pretrain_path)
    except:
        print(f"Could not load from {pretrain_path}, initializing new model")
        config = VLMConfig(**model_config_dict)
        model = VLM(config)
        
    model = model.cuda()
    
    # Freeze/Unfreeze
    for name, param in model.named_parameters():
        if 'linear' in name or 'vision_model':
            param.requires_grad = False
        if 'llm_model' in name:
            param.requires_grad = True
            
    print(f'Total Parameters: {sum(p.numel() for p in model.parameters())}') 
    print(f'Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}') 
    
    tokenizer = AutoTokenizer.from_pretrained(model_config_dict['llm_model_path'])
    processor = AutoProcessor.from_pretrained(model_config_dict['vision_model_path'])
    
    images_path = './sft_images'
    data_path = './dataset/llava_instruct_230k.json'
    output_dir = 'save/sft' 
    
    args = TrainingArguments(
        output_dir=output_dir,
        do_train=True,
        per_device_train_batch_size=2, # SFT usually needs smaller batch or different settings
        learning_rate=1e-4,
        num_train_epochs=5,
        save_steps=500,
        save_total_limit=2,
        fp16=True,
        gradient_accumulation_steps=8,
        logging_steps=100,
        report_to='tensorboard',
        dataloader_pin_memory=True,
        dataloader_num_workers=1
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=SFTDataset(images_path, data_path, tokenizer, processor, model.config),
        data_collator=DataCollator(tokenizer)  
    )
    
    trainer.train(resume_from_checkpoint=True)
    trainer.save_model(output_dir)
    trainer.save_state()
