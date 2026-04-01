import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
import os
os.environ.setdefault("HF_HOME", "/scratch/gilbreth/rai53/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("HF_DATASETS_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("HF_MODULES_CACHE", os.environ["HF_HOME"])
os.environ.setdefault("HF_HUB_CACHE", os.environ["HF_HOME"])
os.environ["SAFETENSORS_FAST"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/scratch/gilbreth/rai53/triton_cache"
os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)

import time
from types import SimpleNamespace
import copy
from functools import partial
import sys
from tqdm import tqdm
import numpy as np
import math
from collections import deque
import random
import wandb

from peft import LoraConfig, get_peft_model, PeftModel, TaskType

from transformers import AutoTokenizer, AutoModelForCausalLM, get_scheduler
from datasets import load_dataset

from langdetect import detect, LangDetectException

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_mem_efficient_sdp(True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_batch_logps(logits: torch.FloatTensor, labels: torch.LongTensor, average_log_prob: bool = False) -> torch.FloatTensor:
    assert logits.shape[:-1] == labels.shape
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = (labels != -100)
    labels[labels == -100] = 0
    per_token_logps = torch.gather(logits.float().log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
    if average_log_prob:
        return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
    else:
        return (per_token_logps * loss_mask).sum(-1)


ema_logits = 0.0
EMA_ALPHA = 0.05

def preference_loss(
    policy_chosen_logps, policy_rejected_logps,
    reference_chosen_logps, reference_rejected_logps,
    beta, label_smoothing=0.0, reference_free=False, training=True
):
    global ema_logits
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    reference_logratios = reference_chosen_logps - reference_rejected_logps
    if reference_free:
        reference_logratios = 0
    logits = policy_logratios - reference_logratios

    unnorm_mean = logits.mean().item()
    current_ema = ema_logits
    if training:
        logits = logits - ema_logits
        ema_logits = EMA_ALPHA * unnorm_mean + (1 - EMA_ALPHA) * ema_logits

    if label_smoothing > 0:
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) - F.logsigmoid(-beta * logits) * label_smoothing
    else:
        losses = -F.logsigmoid(beta * logits)

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()
    return losses.mean(), chosen_rewards, rejected_rewards, unnorm_mean, current_ema


def upcast_trainable_params_to_fp32(model):
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class DPOTrainer:
    def __init__(self, config, policy_model, reference_model, optimizer, scheduler,
                 dataloader, eval_dataloader, device, tokenizer, scaler,
                 margin_mean=0, margin_std=0):
        self.config = config
        self.policy_model = policy_model
        self.reference_model = reference_model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.dataloader = dataloader
        self.eval_dataloader = eval_dataloader
        self.device = device
        self.tokenizer = tokenizer
        self.scaler = scaler
        self.batch_counter = 0
        self.example_counter = 0
        self.margin_mean = margin_mean
        self.margin_std = margin_std

    def _concatenated_forward(self, model, batch):
        concatenated_input_ids = torch.cat([batch['chosen_input_ids'], batch['rejected_input_ids']], dim=0).to(self.device)
        concatenated_attention_mask = torch.cat([batch['chosen_attention_mask'], batch['rejected_attention_mask']], dim=0).to(self.device)
        concatenated_labels = torch.cat([batch['chosen_labels'], batch['rejected_labels']], dim=0).to(self.device)

        with torch.amp.autocast('cuda', dtype=torch.float16):
            all_logits = model(concatenated_input_ids, attention_mask=concatenated_attention_mask).logits

        all_logps = _get_batch_logps(all_logits, concatenated_labels, average_log_prob=False)
        batch_size = batch['chosen_input_ids'].shape[0]
        return all_logps[:batch_size], all_logps[batch_size:]

    def _add_noise_to_lora_params(self, model, noise_scale=0.01):
        noise_dict = []
        for name, param in model.named_parameters():
            if 'lora' in name.lower():
                noise = torch.randn_like(param) * noise_scale
                param.data.add_(noise)
                noise_dict.append((param, noise))
        return noise_dict

    def _remove_noise_from_lora_params(self, noise_dict):
        for param, noise in noise_dict:
            param.data.sub_(noise)

    def _filter_batch(self, batch):
        with torch.no_grad():
            policy_chosen_logps, policy_rejected_logps = self._concatenated_forward(self.policy_model, batch)
        margins = policy_chosen_logps - policy_rejected_logps
        probs = (1.0 / (math.sqrt(2 * math.pi) * self.margin_std)) * torch.exp(-((margins - self.margin_mean)**2) / (2 * self.margin_std**2))
        probs /= probs.sum()
        num_to_select = int(len(batch['chosen_input_ids']) * self.config.filter_selection_ratio)
        if num_to_select == 0:
            return None, None
        selected_indices = torch.multinomial(probs, num_samples=num_to_select, replacement=False)
        filtered_batch = {key: batch[key][selected_indices] for key in batch}
        return filtered_batch, margins[selected_indices]

    def _get_batch_metrics(self, batch):
        policy_chosen_logps, policy_rejected_logps = self._concatenated_forward(self.policy_model, batch)
        with torch.no_grad():
            noise_dict = self._add_noise_to_lora_params(self.reference_model, noise_scale=self.config.reference_noise_scale)
            reference_chosen_logps, reference_rejected_logps = self._concatenated_forward(self.reference_model, batch)
            self._remove_noise_from_lora_params(noise_dict)

        loss, chosen_rewards, rejected_rewards, unnorm_mean, reward_ema = preference_loss(
            policy_chosen_logps, policy_rejected_logps,
            reference_chosen_logps, reference_rejected_logps,
            beta=self.config.beta, label_smoothing=self.config.label_smoothing,
            training=self.policy_model.training
        )

        policy_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        accuracy = (policy_logratios > ref_logratios).float().mean()

        metrics = {
            'accuracy': accuracy.item(),
            'chosen_rewards_mean': chosen_rewards.mean().item(),
            'rejected_rewards_mean': rejected_rewards.mean().item(),
            'reward_margin': (chosen_rewards - rejected_rewards).mean().item(),
            'unnorm_reward_margin': unnorm_mean,
            'reward_ema': reward_ema,
        }
        return loss, metrics

    def _save_checkpoint(self, msg):
        checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint-{msg}")
        print(f"Saving checkpoint to {checkpoint_dir}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.policy_model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

    def train(self):
        print("Starting DPO training...")
        self.policy_model.train()
        torch.cuda.empty_cache()
        print(torch.cuda.memory_summary())

        for epoch in range(self.config.num_epochs):
            print(f"--- Epoch {epoch+1}/{self.config.num_epochs} ---")
            for batch in tqdm(self.dataloader):
                if batch is None:
                    continue
                assert self.policy_model.training

                if self.config.use_probabilistic_filter:
                    filtered_batch, batch_margins = self._filter_batch(batch)
                    if filtered_batch is None:
                        continue
                    active_batch = filtered_batch
                else:
                    active_batch = batch

                start_time = time.time()
                self.optimizer.zero_grad()
                loss, metrics = self._get_batch_metrics(active_batch)
                if loss is None:
                    continue

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)

                if self.batch_counter > 0:
                    grad_vecs, mom_vecs = [], []
                    for group in self.optimizer.param_groups:
                        for p in group['params']:
                            if p.grad is not None and p in self.optimizer.state:
                                state = self.optimizer.state[p]
                                if 'exp_avg' in state:
                                    grad_vecs.append(p.grad.detach().flatten().float())
                                    mom_vecs.append(state['exp_avg'].detach().flatten().float())
                    if grad_vecs:
                        g = torch.cat(grad_vecs)
                        mom = torch.cat(mom_vecs)
                        metrics['grad_momentum_cosine'] = F.cosine_similarity(g.unsqueeze(0), mom.unsqueeze(0)).item()

                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()

                if self.config.use_probabilistic_filter:
                    m = 0.9
                    self.margin_mean = m * self.margin_mean + (1 - m) * batch_margins.mean().item()
                    self.margin_std = m * self.margin_std + (1 - m) * batch_margins.std().item()

                self.batch_counter += 1
                self.example_counter += self.config.batch_size

                if self.example_counter % self.config.log_interval_steps == 0:
                    step_time = time.time() - start_time
                    metrics['loss'] = loss.item()
                    metrics['epoch'] = epoch + 1
                    metrics['example_counter'] = self.example_counter
                    metrics['grad_scale'] = self.scaler.get_scale()
                    wandb.log(metrics, step=self.batch_counter)
                    print(f"Update {self.batch_counter} | Examples {self.example_counter} | Metrics: {metrics}")
                    self._save_checkpoint(f"step-{self.batch_counter}")

                if self.example_counter % self.config.eval_interval_steps == 0:
                    self.evaluate(self.eval_dataloader)

                del loss

            if self.config.output_dir and self.config.save_every_epochs and (epoch + 1) % self.config.save_every_epochs == 0:
                self._save_checkpoint(f"epoch-{epoch + 1}")

        print("Training finished.")
        if self.config.output_dir:
            self._save_checkpoint("final")
            print("Final model saved.")

    def evaluate(self, eval_dataloader):
        self.policy_model.eval()
        all_losses, all_metrics = [], {'accuracy': [], 'chosen_rewards_mean': [], 'rejected_rewards_mean': [], 'reward_margin': []}
        with torch.no_grad():
            for batch in eval_dataloader:
                if batch is None:
                    continue
                loss, metrics = self._get_batch_metrics(batch)
                if loss is None:
                    continue
                all_losses.append(loss.item())
                for k in all_metrics:
                    all_metrics[k].append(metrics[k])

        avg_loss = np.mean(all_losses)
        avg_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
        eval_log = {'eval_loss': avg_loss}
        eval_log.update({f'eval_{k}': v for k, v in avg_metrics.items()})
        wandb.log(eval_log, step=self.batch_counter)
        print(f"Eval | Loss: {avg_loss:.4f} | Metrics: {avg_metrics}")
        self.policy_model.train()
        return avg_loss, avg_metrics


# ---------------------------------------------------------------------------
# Data preprocessing — uses the SAME chat template as SFT
# ---------------------------------------------------------------------------

def encode_dpo_example(example, tokenizer, max_length):
    """
    Tokenize an ultrafeedback_binarized example so the format matches
    the Alpaca-style chat template used during SFT.

    The dataset has:
      - prompt: str (the user query)
      - chosen: list[dict]  e.g. [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]
      - rejected: list[dict]

    We use tokenizer.apply_chat_template to produce text that matches SFT,
    then mask the prompt portion in labels so loss is only on the response.
    """
    try:
        chosen_messages = example["chosen"]   # list of {role, content} dicts
        rejected_messages = example["rejected"]

        # --- Build full text with the chat template (matches SFT) ---
        chosen_text = tokenizer.apply_chat_template(chosen_messages, tokenize=False, add_generation_prompt=False)
        rejected_text = tokenizer.apply_chat_template(rejected_messages, tokenize=False, add_generation_prompt=False)

        # --- Build prompt-only text to figure out how many tokens to mask ---
        # Take only the user message(s) and add the generation prompt
        prompt_messages = [m for m in chosen_messages if m["role"] != "assistant"]
        prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tokenizer(prompt_text, truncation=True, max_length=max_length)
        prompt_len = len(prompt_tokens["input_ids"])

        # --- Tokenize full chosen / rejected ---
        chosen_enc = tokenizer(chosen_text, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
        rejected_enc = tokenizer(rejected_text, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")

        # --- Build labels: mask prompt + padding ---
        chosen_labels = chosen_enc["input_ids"].clone().squeeze(0)
        chosen_labels[:prompt_len] = -100
        chosen_labels[chosen_enc["attention_mask"].squeeze(0) == 0] = -100

        rejected_labels = rejected_enc["input_ids"].clone().squeeze(0)
        rejected_labels[:prompt_len] = -100
        rejected_labels[rejected_enc["attention_mask"].squeeze(0) == 0] = -100

        # Skip examples where there are no response tokens to learn from
        if (chosen_labels != -100).sum() == 0 or (rejected_labels != -100).sum() == 0:
            return None

        return {
            "chosen_input_ids": chosen_enc.input_ids.squeeze(0),
            "chosen_attention_mask": chosen_enc.attention_mask.squeeze(0),
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_enc.input_ids.squeeze(0),
            "rejected_attention_mask": rejected_enc.attention_mask.squeeze(0),
            "rejected_labels": rejected_labels,
        }
    except Exception as e:
        return None


def collate_fn(batch, device):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    collated = {}
    for key in ["chosen_input_ids", "chosen_attention_mask", "chosen_labels",
                "rejected_input_ids", "rejected_attention_mask", "rejected_labels"]:
        collated[key] = torch.stack([item[key] for item in batch]).to(device)
    return collated
#def collate_fn(batch, device):
#    batch = [item for item in batch if item is not None and all(item[k] is not None for k in item)]
#    if not batch:
#        return None
#    collated = {}
#    for key in batch[0].keys():
#        collated[key] = torch.stack([item[key].to(device) for item in batch]).to(device)
#    return collated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    cache_dir = "/scratch/gilbreth/rai53/hf_cache"

    # Path where SFT trainer saved the LoRA adapter + tokenizer
    SFT_ADAPTER_PATH = "/scratch/gilbreth/rai53/ultrabin/llama3-alpaca-sft-lora/final"
    BASE_MODEL_NAME = "meta-llama/Llama-3.2-3B"

    config = SimpleNamespace(
        # --- Model & Data ---
        base_model_name=BASE_MODEL_NAME,
        sft_adapter_path=SFT_ADAPTER_PATH,
        dataset_name="HuggingFaceH4/ultrafeedback_binarized",
        output_dir="/scratch/gilbreth/rai53/simple/dpo-output",

        # --- General Training ---
        batch_size=16,
        max_length=512,
        learning_rate=1e-5,
        beta=0.1,
        label_smoothing=0.0,
        max_grad_norm=1.0,

        # --- LoRA for DPO (new adapter on top of merged SFT weights) ---
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,

        # --- Reference Model Noise ---
        reference_noise_scale=0.0,

        # --- Logging & Saving ---
        log_interval_steps=100,
        eval_interval_steps=500,
        save_every_epochs=1,
        num_epochs=3,

        # --- Filtering ---
        subset_size=None,
        use_probabilistic_filter=False,
        filter_selection_ratio=0.8,
    )

    wandb.init(
        project="dpo-training",
        entity="aakarshnrai-purdue-university",
        name="llama3.2-3b-alpaca-sft-dpo-lora-normalized",
        config=vars(config),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # =========================================================================
    # 1. Load tokenizer from the SFT checkpoint (has the custom chat template)
    # =========================================================================
    tokenizer = AutoTokenizer.from_pretrained(SFT_ADAPTER_PATH, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"Loaded tokenizer from {SFT_ADAPTER_PATH}")
    print(f"Chat template present: {tokenizer.chat_template is not None}")

    # =========================================================================
    # 2. Load base model + merge SFT LoRA → full SFT weights in fp16
    #    This merged model serves as the REFERENCE (frozen).
    #    We also clone it for the POLICY and attach a fresh LoRA for DPO.
    # =========================================================================
    model_dtype = torch.float16

    print(f"Loading base model: {BASE_MODEL_NAME}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME, cache_dir=cache_dir,
        torch_dtype=model_dtype, device_map="auto",
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    print(f"Loading SFT LoRA adapter from: {SFT_ADAPTER_PATH}")
    sft_model = PeftModel.from_pretrained(base_model, SFT_ADAPTER_PATH)

    print("Merging SFT adapter into base weights...")
    sft_model = sft_model.merge_and_unload()  # now a plain HF model with SFT weights baked in

    # --- Reference model: frozen copy of the merged SFT model ---
    print("Creating reference model (frozen copy of SFT)...")
    reference_model = copy.deepcopy(sft_model)
    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()

    # --- Policy model: merged SFT model + fresh LoRA adapter for DPO ---
    policy_model = sft_model  # reuse in-place

    if config.use_lora:
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        policy_model = get_peft_model(policy_model, lora_config)
        policy_model.print_trainable_parameters()
        print(f"Fresh DPO LoRA applied: r={config.lora_r}, alpha={config.lora_alpha}")

    upcast_trainable_params_to_fp32(policy_model)
    print("Upcast trainable LoRA parameters to float32.")

    policy_model.gradient_checkpointing_enable()
    policy_model.enable_input_require_grads()
    print("Gradient checkpointing enabled.")

    # =========================================================================
    # 3. Prepare dataset
    # =========================================================================
    print(f"Loading dataset: {config.dataset_name}")
    dataset = load_dataset(config.dataset_name, split="train_prefs", cache_dir=cache_dir)

    if config.subset_size:
        dataset = dataset.select(range(min(config.subset_size, len(dataset))))

    def is_english(example):
        try:
            return detect(example["prompt"]) == "en"
        except LangDetectException:
            return False

    print(f"Filtering to English-only from {len(dataset)} samples...")
    dataset = dataset.filter(is_english, num_proc=4)
    print(f"English samples: {len(dataset)}")

    eval_size = 5000
    eval_dataset = dataset.select(range(len(dataset) - eval_size, len(dataset)))
    dataset = dataset.select(range(len(dataset) - eval_size))

    encode_fn = partial(encode_dpo_example, tokenizer=tokenizer, max_length=config.max_length)

    print("Tokenizing train set...")
    original_size = len(dataset)
    tokenized_dataset = dataset.map(encode_fn, batched=False, remove_columns=dataset.column_names, num_proc=4)
    tokenized_dataset = tokenized_dataset.filter(lambda x: x is not None and x.get("chosen_input_ids") is not None)
    #tokenized_dataset = tokenized_dataset.filter(
    #    lambda x: x is not None and all(x.get(k) is not None for k in
    #    ["chosen_input_ids", "chosen_attention_mask", "chosen_labels", "rejected_input_ids", "rejected_attention_mask", "rejected_labels"])
    #)
    print(f"Train: {len(tokenized_dataset)} kept, {original_size - len(tokenized_dataset)} filtered out.")
    tokenized_dataset.set_format(type="torch")
    # --- Debug: verify masking boundary on a few samples ---
    print("\n=== CHECKING TOKENIZATION BOUNDARIES ===")
    for i in range(20):
        sample = tokenized_dataset[i]
        chosen_labels = sample["chosen_labels"]
        rejected_labels = sample["rejected_labels"]

        chosen_unmasked = chosen_labels[chosen_labels != -100]
        rejected_unmasked = rejected_labels[rejected_labels != -100]

        print(f"\n--- Sample {i} ---")
        print(f"CHOSEN TARGET:   {tokenizer.decode(chosen_unmasked)[:200]}")
        print(f"REJECTED TARGET: {tokenizer.decode(rejected_unmasked)[:200]}")

        # Also show the boundary tokens
        mask = chosen_labels != -100
        first_unmasked_idx = mask.nonzero()[0].item()
        print(f"Last masked token:    '{tokenizer.decode(sample['chosen_input_ids'][first_unmasked_idx - 1])}'")
        print(f"First unmasked token: '{tokenizer.decode(sample['chosen_input_ids'][first_unmasked_idx])}'")
    print("=== END CHECK ===\n")

    print("Tokenizing eval set...")
    original_size = len(eval_dataset)
    eval_tokenized = eval_dataset.map(encode_fn, batched=False, remove_columns=eval_dataset.column_names, num_proc=4)
    eval_tokenized = eval_tokenized.filter(lambda example: example['chosen_input_ids'] is not None)
    #eval_tokenized = eval_tokenized.filter(lambda x: x is not None and all(x.get(k) is not None for k in
    #["chosen_input_ids", "chosen_attention_mask", "chosen_labels",
    # "rejected_input_ids", "rejected_attention_mask", "rejected_labels"]))

    print(f"Eval: {len(eval_tokenized)} kept, {original_size - len(eval_tokenized)} filtered out.")
    eval_tokenized.set_format(type="torch")

    collate_with_device = partial(collate_fn, device=device)
    dataloader = DataLoader(tokenized_dataset, batch_size=config.batch_size, collate_fn=collate_with_device, shuffle=True)
    eval_dataloader = DataLoader(eval_tokenized, batch_size=config.batch_size, collate_fn=collate_with_device, shuffle=False)

    # =========================================================================
    # 4. Optimizer, scheduler, scaler
    # =========================================================================
    optimizer = AdamW(
        [p for p in policy_model.parameters() if p.requires_grad],
        lr=config.learning_rate,
    )
    num_training_steps = config.num_epochs * len(dataloader)
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=int(0.1 * num_training_steps),
        num_training_steps=num_training_steps,
    )
    scaler = torch.amp.GradScaler("cuda")

    # =========================================================================
    # 5. Train
    # =========================================================================
    trainer = DPOTrainer(
        config=config,
        policy_model=policy_model,
        reference_model=reference_model,
        optimizer=optimizer,
        scheduler=scheduler,
        dataloader=dataloader,
        eval_dataloader=eval_dataloader,
        device=device,
        tokenizer=tokenizer,
        scaler=scaler,
    )
    trainer.train()
    wandb.finish()
    print("Training complete.")
