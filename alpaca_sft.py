import torch
import wandb
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

cache_dir = "/scratch/gilbreth/rai53/hf_cache"

wandb.init(
    project="sft-training",
    entity="aakarshnrai-purdue-university",
    name="llama3.2-3b-alpaca-sft-lora",
)

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B", cache_dir=cache_dir)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
tokenizer.chat_template = (
    "{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' }}"
    "{% if message['role'] == 'assistant' %}"
    "{% generation %}"
    "{{ message['content'] | trim + '<|eot_id|>' }}"
    "{% endgeneration %}"
    "{% else %}"
    "{{ message['content'] | trim + '<|eot_id|>' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B",
    cache_dir=cache_dir,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

#tokenizer.chat_template = (
#    "{% for message in messages %}"
#    "{{ message['content'] }}"
#    "{% endfor %}"
#)
dataset = load_dataset("tatsu-lab/alpaca", cache_dir=cache_dir)

def format_alpaca(example):
    user_content = example['instruction']
    if example.get("input", "").strip():
        user_content += f"\n{example['input']}"
    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": example['output']},
        ]
    }
dataset = dataset["train"].map(
    format_alpaca,
    remove_columns=["instruction", "input", "output", "text"]
)

training_args = SFTConfig(
    output_dir="./llama3-alpaca-sft-lora",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    max_length=512,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="adamw_torch",
    report_to="wandb",
    assistant_only_loss=True
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,
    processing_class=tokenizer,
)
# after trainer is created, before trainer.train()
dataloader = trainer.get_train_dataloader()
batch = next(iter(dataloader))
# batch['labels'] should exist; if not, your processing step didn't create labels
print("keys in batch:", batch.keys())
print("labels shape:", batch["labels"].shape)
print("non-masked tokens per sample:", (batch["labels"] != -100).sum(dim=1))
# inspect first sample's tokens/labels
print("input_ids[0]:", batch["input_ids"][0][:50])
print("labels[0]   :", batch["labels"][0][:50])

trainer.train()
trainer.save_model("./llama3-alpaca-sft-lora/final")
tokenizer.save_pretrained("./llama3-alpaca-sft-lora/final")
wandb.finish()
